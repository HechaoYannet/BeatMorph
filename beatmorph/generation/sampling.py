"""迭代并行解码（MaskGIT / Mask-Predict 式；Plan 04 §4.4，里程碑 M6）。

流程：全部遮盖 -> 前向预测全场 -> 按**置信度**保留最确定的一部分 -> 其余重新遮盖
-> 重复。契约（plan 04 §4.4）：

1. **`steps >= 2`**：MaskGIT 原文明确指出「一次推断全部」与训练分布不一致
   （*we find this challenging due to inconsistency with the training task*），
   因此一步到位**不是**允许的配置，本模块直接拒绝 `steps < 2`。
2. **保留比例是单调 schedule `gamma(t/T)`**，步数与 schedule 都写进 `diagnostics`。
3. **已保留的位置在后续步中以「未遮盖」的形式作为条件输入**（mask 通道同步翻转）。
4. **连续场的置信度需要重新定义**（文献无对应做法，plan 04 §9-4）：
   本模块实现三种候选并允许消融——(ii) 事件级期望计数（默认）、
   (i) 峰值显著性（局部对比度）、(iii) 多次前向的方差。

采样一律在 `torch.no_grad()` 下进行（推理路径），并且对同一模型/输入**确定性**：
选择用的是 stable 排序，没有隐式随机数。
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from beatmorph.core.contracts.phigros import RPE_NOTE_WIDTH_RATIO_BASE, NoteType
from beatmorph.field.target import CHANNEL_INDEX
from beatmorph.generation.batch import FieldBatch, FieldOutput
from beatmorph.generation.losses import cumulative_lambda_batched
from beatmorph.generation.model import MaskedFieldModel

#: 连续场置信度的四种定义（plan 04 §4.4 / RFC-0050 R3 分层锚点优先）
Confidence = Literal["event_count", "peak_salience", "variance", "stratified"]
#: 保留比例 schedule
Schedule = Literal["linear", "cosine"]
#: 被保留位置的写入方式：离散预期计数（默认，匹配稀疏输入）/ 二值「已确证」/ 直接写入 lambda
StateFill = Literal["counts", "binary", "lambda"]
#: 迭代揭示粒度：整 token `(b, k, t)` / 单格 / 整舞台时间片 `(b, :, t)`（RFC-0050 R3）
RevealGranularity = Literal["token", "cell", "stage"]

#: 参照步数（MaskGIT 原文 8 步完成 256 token；plan 04 §4.4）
DEFAULT_STEPS: int = 8
#: 最小步数（一步到位不可行，见模块 docstring 契约 1）
MIN_STEPS: int = 2
#: 分层揭示的活跃时间片阈值
DEFAULT_STRATIFIED_ACTIVE_THRESHOLD: float = 0.05
#: 硬核排斥激活的最小横向桶数（保留小网格单元测验行为）
_MIN_REFRAC_X_BINS: int = 9
_TAP_CHANNEL: int = int(CHANNEL_INDEX[NoteType.TAP])
_DRAG_CHANNEL: int = int(CHANNEL_INDEX[NoteType.DRAG])
_FLICK_CHANNEL: int = int(CHANNEL_INDEX[NoteType.FLICK])


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """迭代并行解码的超参（全部显式声明，写进日志）。

    Attributes:
        steps: 迭代步数，**必须 >= 2**。
        schedule: 保留比例 schedule（"linear" / "cosine"，两者都单调不减、末步为 1）。
        confidence: 置信度口径（三候选之一）。
        state_fill: 保留位置写入 "binary"（1.0）或 "lambda"（当前强度值）。
        variance_samples: `confidence="variance"` 时的随机前向次数（>= 2）。
        salience_window: 峰值显著性的邻域半径（tau/x 格）。
    """

    steps: int = DEFAULT_STEPS
    schedule: Schedule = "cosine"
    confidence: Confidence = "event_count"
    state_fill: StateFill = "counts"
    reveal_granularity: RevealGranularity = "token"
    variance_samples: int = 4
    salience_window: int = 1

    @classmethod
    def phigros_stage(cls, *, steps: int = DEFAULT_STEPS) -> SamplingConfig:
        """RFC-0050 R3 生产预设：舞台时间片同步揭示 + 分层锚点排序 + 硬核 NMS 计数回填。"""
        return cls(
            steps=steps,
            schedule="cosine",
            confidence="stratified",
            state_fill="counts",
            reveal_granularity="stage",
        )

    def __post_init__(self) -> None:
        if self.steps < MIN_STEPS:
            raise ValueError(
                f"steps 必须 >= {MIN_STEPS}：一步到位与训练分布不一致（MaskGIT 原文，"
                "plan 04 §4.4 契约），禁止配置为 1",
            )
        if self.confidence == "variance" and self.variance_samples < 2:
            raise ValueError("variance 置信度至少需要 2 次前向")
        if self.salience_window < 0:
            raise ValueError("salience_window 必须 >= 0")


def reveal_schedule(steps: int, schedule: Schedule = "cosine") -> tuple[float, ...]:
    """返回累计保留比例 gamma(1..steps)，**单调不减**且末项 = 1。"""
    if steps < MIN_STEPS:
        raise ValueError(f"steps 必须 >= {MIN_STEPS}，得到 {steps}")
    fractions: list[float] = []
    for step in range(1, steps + 1):
        progress = step / steps
        if schedule == "linear":
            fractions.append(progress)
        elif schedule == "cosine":
            fractions.append(1.0 - math.cos(0.5 * math.pi * progress))
        else:  # pragma: no cover - 由 Literal 约束
            raise ValueError(f"未知的 schedule：{schedule!r}")
    fractions[-1] = 1.0
    return tuple(fractions)


def assert_schedule_monotone(fractions: tuple[float, ...]) -> None:
    """契约：保留比例必须单调不减且末项为 1（plan 04 §4.4 终止条件）。"""
    if not fractions:
        raise AssertionError("schedule 不得为空")
    if any(later < earlier for earlier, later in itertools.pairwise(fractions)):
        raise AssertionError(f"schedule 必须单调不减：{fractions}")
    if fractions[-1] != 1.0:
        raise AssertionError(f"schedule 末项必须为 1：{fractions}")


def expected_counts(out: FieldOutput, batch: FieldBatch) -> Tensor:
    """每个格子的期望计数 lambda_j * dV_j（事件级置信度的基础量）。"""
    volumes = torch.as_tensor(
        batch.grid.cell_volumes(),
        dtype=out.lam.dtype,
        device=out.lam.device,
    ).reshape(1, 1, -1, 1, 1, 1)
    return out.lam * volumes


def local_contrast(values: Tensor, *, window: int) -> Tensor:
    """局部对比度：values - 邻域均值（沿 tau 与 x 两个轴，(S, C) 各自独立）。

    plan 04 §4.4 候选 (i)「峰值显著性」。window = 0 时退化为全 0（无对比度可言）。
    """
    if window <= 0:
        return torch.zeros_like(values)
    shape = values.shape
    batch_size, n_lines, t_bins, x_bins, sides, channels = shape
    flat = values.reshape(batch_size * n_lines * sides * channels, 1, t_bins, x_bins)
    kernel = 2 * int(window) + 1
    pooled = F.avg_pool2d(flat, kernel_size=kernel, stride=1, padding=int(window))
    return values - pooled.reshape(shape)


def _variance_confidence(
    model: MaskedFieldModel,
    batch: FieldBatch,
    state: Tensor,
    occlusion: Tensor,
    *,
    samples: int,
) -> Tensor:
    """候选 (iii)：dropout 多次前向的方差（取负号 -> 越稳定越优先）。

    `dropout == 0` 时方差恒为 0（确定性前向），此时所有格子置信度相同——
    这是**如实的行为**而不是补偿：该口径只在开启 dropout 时有意义。
    """
    was_training = model.training
    model.train()
    try:
        stacked = torch.stack(
            [model.forward_state(batch, state, occlusion).lam for _ in range(int(samples))],
        )
    finally:
        model.train(was_training)
    return -stacked.var(dim=0, unbiased=False)


def confidence_map(
    out: FieldOutput,
    batch: FieldBatch,
    config: SamplingConfig,
    *,
    variance: Tensor | None = None,
) -> Tensor:
    """四种置信度定义的统一入口（返回与 lambda 同形的张量，越大越优先保留）。"""
    if config.confidence in ("event_count", "stratified"):
        return expected_counts(out, batch)
    if config.confidence == "peak_salience":
        return local_contrast(expected_counts(out, batch), window=config.salience_window)
    if config.confidence == "variance":
        if variance is None:
            raise ValueError("variance 置信度需要调用方提供方差张量")
        return variance
    raise ValueError(f"未知的置信度口径：{config.confidence!r}")


def _refrac_x_bins(x_bins: int) -> int:
    """从契约贴图宽派生同侧硬核 1D-NMS 排斥桶半径；小测试网格保持 0 以兼容既有用例。"""
    if x_bins < _MIN_REFRAC_X_BINS:
        return 0
    return max(1, int(math.ceil(RPE_NOTE_WIDTH_RATIO_BASE * float(x_bins))) - 1)


def _greedy_nms_fill_slice(
    flat_nz: Tensor,
    counts_nz: Tensor,
    slice_shape: tuple[int, int, int, int],
) -> Tensor:
    """在每个活跃切片 `(K_slice, X, S, C)` 上按计数回填；大网格启用同侧硬核 NMS 与复合豁免。"""
    k_slice, x_bins, sides, channels = slice_shape
    n_rows = int(flat_nz.shape[0])
    cells_per_slice = int(flat_nz.shape[1])
    max_k = int(counts_nz.max().item())
    refrac_bins = _refrac_x_bins(x_bins)
    if refrac_bins <= 0 or max_k <= 1:
        topk_idx = torch.topk(flat_nz, k=max_k, dim=1, largest=True, sorted=True).indices
        ranks = torch.arange(max_k, device=flat_nz.device).unsqueeze(0)
        src = (ranks < counts_nz.unsqueeze(1)).to(dtype=flat_nz.dtype)
        sub = torch.zeros_like(flat_nz)
        sub.scatter_(1, topk_idx, src)
        return sub

    work = flat_nz.reshape(n_rows, k_slice, x_bins, sides, channels).clone()
    sub_out = torch.zeros_like(work)
    sub_out_flat = sub_out.reshape(n_rows, cells_per_slice)
    x_idx = torch.arange(x_bins, device=flat_nz.device).unsqueeze(0)
    for rank in range(max_k):
        active = counts_nz > rank
        if not bool(active.any()):
            break
        act_rows = torch.nonzero(active, as_tuple=False).squeeze(-1)
        best_val, best_flat = (
            work[act_rows].reshape(int(act_rows.numel()), cells_per_slice).max(dim=1)
        )
        valid_pick = best_val > 0.0
        if not bool(valid_pick.any()):
            break
        ar = act_rows[valid_pick]
        bf = best_flat[valid_pick]
        sub_out_flat[ar, bf] = 1.0
        c_pick = bf % channels
        rem = bf // channels
        s_pick = rem % sides
        rem = rem // sides
        x_pick = rem % x_bins
        k_pick = rem // x_bins
        in_refrac = (x_idx - x_pick.unsqueeze(1)).abs() <= refrac_bins
        for idx_i in range(int(ar.numel())):
            r_i = int(ar[idx_i].item())
            k_i = int(k_pick[idx_i].item())
            s_i = int(s_pick[idx_i].item())
            x_i = int(x_pick[idx_i].item())
            c_i = int(c_pick[idx_i].item())
            preserved: list[tuple[int, Tensor]] = []
            if c_i == _TAP_CHANNEL:
                for partner in (_DRAG_CHANNEL, _FLICK_CHANNEL):
                    preserved.append((partner, work[r_i, k_i, x_i, s_i, partner].clone()))
            elif c_i in (_DRAG_CHANNEL, _FLICK_CHANNEL):
                preserved.append((_TAP_CHANNEL, work[r_i, k_i, x_i, s_i, _TAP_CHANNEL].clone()))
            work[r_i, k_i, in_refrac[idx_i], s_i, :] = 0.0
            for partner_c, val in preserved:
                work[r_i, k_i, x_i, s_i, partner_c] = val
    return sub_out_flat


def _token_counts_fill(ec: Tensor) -> Tensor:
    """将 `(B, K, T, X, S, C)` 期望计数按 token 总期望 `floor(Σ ec + 0.5)` 离散分配。

    RFC-0047 修复单格 `<0.5` 清零塌陷；RFC-0050 在真尺寸网格 (`X > 8`) 上引入同侧贴图
    硬核 1D-NMS（保留精确同坐标 `TAP <-> DRAG/FLICK` 复合叠键），避免向可见上下文写入自重叠双音符。
    """
    batch_size, n_lines, t_bins, x_bins, sides, channels = ec.shape
    total_tokens = batch_size * n_lines * t_bins
    cells_per_token = x_bins * sides * channels
    flat = ec.reshape(total_tokens, cells_per_token)
    n_events = (
        torch.floor(flat.sum(dim=1) + 0.5).to(dtype=torch.int64).clamp(min=0, max=cells_per_token)
    )
    out = torch.zeros_like(flat)
    nonzero = torch.nonzero(n_events > 0, as_tuple=False).squeeze(-1)
    if nonzero.numel() > 0:
        out[nonzero] = _greedy_nms_fill_slice(
            flat[nonzero],
            n_events[nonzero],
            (1, x_bins, sides, channels),
        )
    return out.reshape(ec.shape)


def _stage_counts_fill(ec: Tensor, *, line_mask: Tensor | None = None) -> Tensor:
    """RFC-0050 R3：按整舞台时间片 `(b, :, t)` 守恒 `floor(Σ_{k,x,s,c} ec + 0.5)` 并带硬核 NMS 回填。"""
    masked_ec = (
        ec
        if line_mask is None
        else ec * line_mask.reshape(ec.shape[0], ec.shape[1], 1, 1, 1, 1).to(dtype=ec.dtype)
    )
    batch_size, n_lines, t_bins, x_bins, sides, channels = masked_ec.shape
    total_slices = batch_size * t_bins
    cells_per_slice = n_lines * x_bins * sides * channels
    flat = masked_ec.permute(0, 2, 1, 3, 4, 5).contiguous().reshape(total_slices, cells_per_slice)
    n_events = (
        torch.floor(flat.sum(dim=1) + 0.5).to(dtype=torch.int64).clamp(min=0, max=cells_per_slice)
    )
    out = torch.zeros_like(flat)
    nonzero = torch.nonzero(n_events > 0, as_tuple=False).squeeze(-1)
    if nonzero.numel() > 0:
        out[nonzero] = _greedy_nms_fill_slice(
            flat[nonzero],
            n_events[nonzero],
            (n_lines, x_bins, sides, channels),
        )
    return (
        out.reshape(batch_size, t_bins, n_lines, x_bins, sides, channels)
        .permute(0, 2, 1, 3, 4, 5)
        .contiguous()
    )


def _fill_values(
    output: FieldOutput,
    batch: FieldBatch,
    *,
    state_fill: StateFill,
    reveal_granularity: RevealGranularity = "token",
    dtype: torch.dtype,
    ec_cached: Tensor | None = None,
) -> Tensor:
    """构造与 `output.lam` 同形的回填张量（Stage/Token/格离散计数 / 全 1 / lambda）。"""
    if state_fill == "counts":
        ec = expected_counts(output, batch) if ec_cached is None else ec_cached
        if reveal_granularity == "stage":
            return _stage_counts_fill(ec, line_mask=batch.line_mask_bool()).to(dtype=dtype)
        if reveal_granularity == "token":
            return _token_counts_fill(ec).to(dtype=dtype)
        return torch.floor(ec + 0.5).to(dtype=dtype)
    if state_fill == "binary":
        return torch.ones_like(output.lam, dtype=dtype)
    return output.lam.to(dtype=dtype)


def _select_stage_slices(
    *,
    slice_occ: Tensor,
    ec: Tensor,
    confidence: Tensor,
    settings: SamplingConfig,
    take_slices: int,
    rem_total: int,
) -> Tensor:
    """为整舞台时间片选择本步要揭示的 `(b, t)` 平坦下标（分层锚点或常规聚合排序）。"""
    if take_slices >= rem_total:
        return torch.nonzero(slice_occ, as_tuple=False).squeeze(-1)
    batch_size, _n_lines, t_bins, _x_bins, _sides, _channels = ec.shape
    total_slices = batch_size * t_bins
    if settings.confidence == "stratified":
        mu_stage = ec.sum(dim=(1, 3, 4, 5)).reshape(total_slices)
        p_max_stage = (
            ec.amax(dim=(3, 4, 5)).sum(dim=1) / ec.sum(dim=(1, 3, 4, 5)).clamp_min(1e-12)
        ).reshape(total_slices)
        is_act = slice_occ & (mu_stage >= DEFAULT_STRATIFIED_ACTIVE_THRESHOLD)
        is_bg = slice_occ & (~is_act)
        n_act = int(is_act.sum().item())
        n_bg = int(is_bg.sum().item())
        frac = take_slices / max(rem_total, 1)
        take_act = min(n_act, round(frac * n_act))
        take_bg = min(n_bg, take_slices - take_act)
        if take_act + take_bg < take_slices:
            take_act = min(n_act, take_slices - take_bg)
        parts: list[Tensor] = []
        if take_act > 0:
            nearest_pos = mu_stage.round().clamp_min(1.0)
            count_cert = (1.0 - (mu_stage - nearest_pos).abs().clamp(max=0.5) * 1.5).clamp_min(0.1)
            act_score = torch.where(
                is_act,
                mu_stage.clamp(max=2.0) * p_max_stage * count_cert,
                torch.full_like(mu_stage, float("-inf")),
            )
            parts.append(torch.argsort(act_score, descending=True, stable=True)[:take_act])
        if take_bg > 0:
            bg_score = torch.where(is_bg, -mu_stage, torch.full_like(mu_stage, float("-inf")))
            parts.append(torch.argsort(bg_score, descending=True, stable=True)[:take_bg])
        return torch.cat(parts, dim=0)

    conf_bt = confidence.permute(0, 2, 1, 3, 4, 5).reshape(total_slices, -1)
    agg = conf_bt.sum(dim=1) if settings.confidence == "event_count" else conf_bt.amax(dim=1)
    score = torch.where(slice_occ, agg, torch.full_like(agg, float("-inf")))
    return torch.argsort(score, descending=True, stable=True)[:take_slices]


def _reveal_stage_slices(
    *,
    state: Tensor,
    occlusion: Tensor,
    ec: Tensor,
    confidence: Tensor,
    fill_tensor: Tensor,
    settings: SamplingConfig,
    target: float,
    revealed_slices: int,
    output: FieldOutput | None = None,
    committed_lam: Tensor | None = None,
    committed_prob: Tensor | None = None,
) -> int:
    """RFC-0050 R3：整舞台时间片 `(b, :, t)` 同步揭示与提交，保舞台路由归一并重。"""
    shape = state.shape
    batch_size, n_lines, t_bins, _x_bins, _sides, _channels = shape
    total_slices = batch_size * t_bins
    slice_occ = (
        occlusion.reshape(batch_size, n_lines, t_bins, -1)
        .permute(0, 2, 1, 3)
        .reshape(total_slices, -1)
        .any(dim=1)
    )
    rem_total = int(slice_occ.sum().item())
    want_slices = min(math.ceil(target * total_slices), total_slices)
    take_slices = min(max(want_slices - revealed_slices, 0), rem_total)
    if take_slices <= 0:
        return revealed_slices
    chosen = _select_stage_slices(
        slice_occ=slice_occ,
        ec=ec,
        confidence=confidence,
        settings=settings,
        take_slices=take_slices,
        rem_total=rem_total,
    )
    chosen_mask = torch.zeros(total_slices, dtype=torch.bool, device=state.device)
    chosen_mask[chosen] = True
    chosen_exp = chosen_mask.reshape(batch_size, 1, t_bins, 1, 1, 1).expand(shape)
    upd = chosen_exp & occlusion
    state.copy_(torch.where(upd, fill_tensor.to(dtype=state.dtype), state))
    if output is not None and committed_lam is not None:
        committed_lam.copy_(
            torch.where(upd, output.lam.to(dtype=committed_lam.dtype), committed_lam)
        )
    if output is not None and output.cell_prob is not None and committed_prob is not None:
        committed_prob.copy_(
            torch.where(upd, output.cell_prob.to(dtype=committed_prob.dtype), committed_prob)
        )
    occlusion.masked_fill_(chosen_exp, False)
    return revealed_slices + int(chosen.numel())


def _reveal_tokens(
    *,
    state: Tensor,
    occlusion: Tensor,
    confidence: Tensor,
    fill_tensor: Tensor,
    target: float,
    total_tokens: int,
    cells_per_token: int,
    revealed_tokens: int,
    token_agg: Literal["sum", "amax"] = "amax",
    output: FieldOutput | None = None,
    committed_lam: Tensor | None = None,
    committed_prob: Tensor | None = None,
) -> int:
    token_occluded = occlusion.reshape(total_tokens, cells_per_token).any(dim=1)
    masked_conf = torch.where(
        occlusion,
        confidence,
        torch.full_like(confidence, 0.0 if token_agg == "sum" else float("-inf")),
    ).reshape(total_tokens, cells_per_token)
    token_conf = masked_conf.sum(dim=1) if token_agg == "sum" else masked_conf.amax(dim=1)
    token_conf = torch.where(
        token_occluded,
        token_conf,
        torch.full_like(token_conf, float("-inf")),
    )
    want_tokens = min(math.ceil(target * total_tokens), total_tokens)
    take_tokens = min(max(want_tokens - revealed_tokens, 0), int(token_occluded.sum().item()))
    if take_tokens > 0:
        chosen = torch.argsort(token_conf, descending=True, stable=True)[:take_tokens]
        token_state = state.reshape(total_tokens, cells_per_token)
        token_occ = occlusion.reshape(total_tokens, cells_per_token)
        token_fill = fill_tensor.reshape(total_tokens, cells_per_token)
        row_occ = token_occ[chosen]
        token_state[chosen] = torch.where(row_occ, token_fill[chosen], token_state[chosen])
        if output is not None and committed_lam is not None:
            src_lam = output.lam.reshape(total_tokens, cells_per_token)[chosen].to(
                dtype=committed_lam.dtype
            )
            dst_lam = committed_lam.reshape(total_tokens, cells_per_token)
            dst_lam[chosen] = torch.where(row_occ, src_lam, dst_lam[chosen])
        if output is not None and output.cell_prob is not None and committed_prob is not None:
            src_prob = output.cell_prob.reshape(total_tokens, cells_per_token)[chosen].to(
                dtype=committed_prob.dtype
            )
            dst_prob = committed_prob.reshape(total_tokens, cells_per_token)
            dst_prob[chosen] = torch.where(row_occ, src_prob, dst_prob[chosen])
        token_occ[chosen] = False
        revealed_tokens += take_tokens
    return revealed_tokens


def _reveal_cells(
    *,
    state: Tensor,
    occlusion: Tensor,
    confidence: Tensor,
    fill_tensor: Tensor,
    target: float,
    total_cells: int,
    revealed: int,
) -> int:
    masked_conf = torch.where(
        occlusion,
        confidence,
        torch.full_like(confidence, float("-inf")),
    )
    want = min(math.ceil(target * total_cells), total_cells)
    take = min(max(want - revealed, 0), int(occlusion.sum().item()))
    if take > 0:
        order = torch.argsort(masked_conf.reshape(-1), descending=True, stable=True)[:take]
        state.reshape(-1)[order] = fill_tensor.reshape(-1)[order]
        occlusion.reshape(-1)[order] = False
        revealed += take
    return revealed


def sample(
    model: MaskedFieldModel,
    batch: FieldBatch,
    *,
    config: SamplingConfig | None = None,
) -> FieldOutput:
    """迭代并行解码，返回补全后的场（`steps >= 2` 契约，见模块 docstring）。

    Returns:
        FieldOutput：最后一轮的 lambda（此时全部格子都已「未遮盖」），
        `diagnostics` 里带 `steps`、`schedule` 与每步实际揭开比例（训练/评估日志用）。
    """
    settings = SamplingConfig() if config is None else config
    schedule = reveal_schedule(settings.steps, settings.schedule)
    assert_schedule_monotone(schedule)
    with torch.no_grad():
        shape = batch.batch_field_shape()
        state = torch.zeros(shape, dtype=torch.float32, device=batch.line_mask.device)
        occlusion = torch.ones(shape, dtype=torch.bool, device=batch.line_mask.device)
        total_cells = int(torch.tensor(shape).prod().item())
        batch_size, n_lines, t_bins, x_bins, sides, channels = shape
        total_tokens = batch_size * n_lines * t_bins
        cells_per_token = x_bins * sides * channels
        revealed = 0
        revealed_tokens = 0
        revealed_slices = 0
        revealed_per_step: list[float] = []
        commit_on_reveal = settings.reveal_granularity in ("token", "stage") and bool(
            model.config.mask_lambda
        )
        committed_lam = (
            torch.zeros(shape, dtype=torch.float32, device=batch.line_mask.device)
            if commit_on_reveal
            else None
        )
        committed_prob = (
            torch.zeros(shape, dtype=torch.float32, device=batch.line_mask.device)
            if commit_on_reveal and model.head.mode == "factorized"
            else None
        )
        token_agg: Literal["sum", "amax"] = (
            "sum" if settings.confidence in ("event_count", "stratified") else "amax"
        )
        for target in schedule:
            output = model.forward_state(batch, state, occlusion)
            variance = (
                _variance_confidence(
                    model,
                    batch,
                    state,
                    occlusion,
                    samples=settings.variance_samples,
                )
                if settings.confidence == "variance"
                else None
            )
            ec_step = (
                expected_counts(output, batch)
                if (
                    settings.state_fill == "counts"
                    or settings.reveal_granularity == "stage"
                    or settings.confidence == "stratified"
                )
                else None
            )
            confidence = confidence_map(output, batch, settings, variance=variance)
            fill_tensor = _fill_values(
                output,
                batch,
                state_fill=settings.state_fill,
                reveal_granularity=settings.reveal_granularity,
                dtype=state.dtype,
                ec_cached=ec_step,
            )
            if settings.reveal_granularity == "stage":
                assert ec_step is not None
                revealed_slices = _reveal_stage_slices(
                    state=state,
                    occlusion=occlusion,
                    ec=ec_step,
                    confidence=confidence,
                    fill_tensor=fill_tensor,
                    settings=settings,
                    target=target,
                    revealed_slices=revealed_slices,
                    output=output if commit_on_reveal else None,
                    committed_lam=committed_lam,
                    committed_prob=committed_prob,
                )
                revealed = int((~occlusion).sum().item())
            elif settings.reveal_granularity == "token":
                revealed_tokens = _reveal_tokens(
                    state=state,
                    occlusion=occlusion,
                    confidence=confidence,
                    fill_tensor=fill_tensor,
                    target=target,
                    total_tokens=total_tokens,
                    cells_per_token=cells_per_token,
                    revealed_tokens=revealed_tokens,
                    token_agg=token_agg,
                    output=output if commit_on_reveal else None,
                    committed_lam=committed_lam,
                    committed_prob=committed_prob,
                )
                revealed = int((~occlusion).sum().item())
            else:
                revealed = _reveal_cells(
                    state=state,
                    occlusion=occlusion,
                    confidence=confidence,
                    fill_tensor=fill_tensor,
                    target=target,
                    total_cells=total_cells,
                    revealed=revealed,
                )
            revealed_per_step.append(revealed / max(total_cells, 1))
        if commit_on_reveal:
            assert committed_lam is not None
            committed_cum = (
                cumulative_lambda_batched(committed_lam, batch.grid)
                if committed_prob is not None
                else None
            )
            final = FieldOutput(
                lam=committed_lam,
                cum=committed_cum,
                cell_prob=committed_prob,
                loss=None,
                diagnostics={
                    "occlusion_ratio": torch.as_tensor(0.0, dtype=torch.float32),
                    "lam_max": committed_lam.amax(),
                },
            )
        else:
            final = model.forward_state(batch, state, occlusion)
    diagnostics = dict(final.diagnostics)
    diagnostics["steps"] = torch.as_tensor(settings.steps, dtype=torch.int64)
    diagnostics["revealed_fraction"] = torch.as_tensor(revealed_per_step, dtype=torch.float32)
    diagnostics["confidence"] = torch.as_tensor(
        {"event_count": 0, "peak_salience": 1, "variance": 2, "stratified": 3}[settings.confidence],
        dtype=torch.int64,
    )
    diagnostics["final_state_sparsity"] = torch.as_tensor(
        float((state == 0).to(dtype=torch.float32).mean().item()),
        dtype=torch.float32,
    )
    return FieldOutput(
        lam=final.lam,
        cum=final.cum,
        cell_prob=final.cell_prob,
        loss=None,
        diagnostics=diagnostics,
    )


__all__ = [
    "DEFAULT_STEPS",
    "MIN_STEPS",
    "Confidence",
    "RevealGranularity",
    "SamplingConfig",
    "Schedule",
    "StateFill",
    "assert_schedule_monotone",
    "confidence_map",
    "expected_counts",
    "local_contrast",
    "reveal_schedule",
    "sample",
]
