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
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from beatmorph.core.contracts.phigros import (
    RPE_NOTE_HALF_WIDTH,
    RPE_NOTE_WIDTH_RATIO_BASE,
    NoteType,
)
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL
from beatmorph.generation.batch import FieldBatch, FieldOutput
from beatmorph.generation.losses import cumulative_lambda_batched
from beatmorph.generation.model import MaskedFieldModel

#: 连续场置信度的四种定义（plan 04 §4.4 / RFC-0050 R3 分层锚点优先）
Confidence = Literal["event_count", "peak_salience", "variance", "stratified"]
#: 保留比例 schedule
Schedule = Literal["linear", "cosine"]
#: 被保留位置的写入方式：离散确定计数 / 边缘比例空间峰值计数 / Hold安全随机回填 / 二值 / 直接写入 lambda
StateFill = Literal["counts", "marginal_counts", "holdsafe_counts", "binary", "lambda"]
#: 迭代揭示粒度：整 token `(b, k, t)` / 单格 / 整舞台时间片 `(b, :, t)`（RFC-0050 R3）
RevealGranularity = Literal["token", "cell", "stage"]

#: 参照步数（MaskGIT 原文 8 步完成 256 token；plan 04 §4.4）
DEFAULT_STEPS: int = 8
#: 最小步数（一步到位不可行，见模块 docstring 契约 1）
MIN_STEPS: int = 2
#: 分层揭示的活跃时间片阈值
DEFAULT_STRATIFIED_ACTIVE_THRESHOLD: float = 0.05
#: 分层锚点选择时舞台期望截断上限（允许 3/4 押高密度拍参与锚点排序）
_STRATIFIED_MAX_STAGE_MU: float = 4.0
#: RFC-0057 Hold 安全随机回填默认参数（空间锐化温度 / 轻微速率补偿 / 最大纤维跨度拍数）
DEFAULT_HOLDSAFE_X_TEMPERATURE: float = 0.35
DEFAULT_HOLDSAFE_RATE_SCALE: float = 1.05
DEFAULT_HOLDSAFE_MAX_HOLD_BEATS: float = 4.0
_HOLDSAFE_FALLBACK_HOLD_BEATS: float = 1.0 / 12.0
#: 经验贝叶斯风格边缘校准的默认伪计数先验与边界限制
_DEFAULT_STYLE_PRIOR_EVENTS: float = 8.0
_STYLE_CALIBRATION_MIN_ETA: float = 1.25
_STYLE_CALIBRATION_LOG_CLAMP: float = 2.5
#: 硬核排斥激活的最小横向桶数（保留小网格单元测验行为）
_MIN_REFRAC_X_BINS: int = 9
_MIN_STAGE_LINE_FILL_MU: float = 0.16
_TAP_CHANNEL: int = int(CHANNEL_INDEX[NoteType.TAP])
_DRAG_CHANNEL: int = int(CHANNEL_INDEX[NoteType.DRAG])
_HOLD_CHANNEL: int = int(CHANNEL_INDEX[NoteType.HOLD])
_FLICK_CHANNEL: int = int(CHANNEL_INDEX[NoteType.FLICK])
_HOLD_END_CHANNEL: int = int(HOLD_END_CHANNEL)
_ONSET_CHANNELS: tuple[int, int, int, int] = (
    _TAP_CHANNEL,
    _DRAG_CHANNEL,
    _HOLD_CHANNEL,
    _FLICK_CHANNEL,
)
_SAMPLING_SEED_MULT: int = 1_000_003
_SAMPLING_SEED_OFFSET: int = 0x5DEECE66D
_TORCH_GEN_MASK: int = 0x7FFF_FFFF_FFFF_FFFF


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """迭代并行解码的超参（全部显式声明，写进日志）。

    Attributes:
        steps: 迭代步数，**必须 >= 2**。
        schedule: 保留比例 schedule（"linear" / "cosine"，两者都单调不减、末步为 1）。
        confidence: 置信度口径（四候选之一）。
        state_fill: 保留位置写入 "counts" / "marginal_counts" / "binary" / "lambda"。
        reveal_granularity: 揭示粒度（"token" / "cell" / "stage"）。
        variance_samples: `confidence="variance"` 时的随机前向次数（>= 2）。
        salience_window: 峰值显著性的邻域半径（tau/x 格）。
        seed: `state_fill="marginal_counts"` 使用的确定性局部随机数种子。
        onset_logit_bias: 可选 4 起手通道 `(tap, drag, hold, flick)` 对数几率偏置。
        style_cfg_scale: 可选无分类器风格引导权重（`1.0` = 关闭，仅在对数几率空间引导）。
        style_marginal_calibration: 是否启用经验贝叶斯整窗边缘风格分布校准。
        style_calibration_prior_events: 经验贝叶斯边缘估计的伪计数先验事件数。
    """

    steps: int = DEFAULT_STEPS
    schedule: Schedule = "cosine"
    confidence: Confidence = "event_count"
    state_fill: StateFill = "counts"
    reveal_granularity: RevealGranularity = "token"
    variance_samples: int = 4
    salience_window: int = 1
    seed: int = 0
    onset_logit_bias: tuple[float, float, float, float] | None = None
    style_cfg_scale: float = 1.0
    style_marginal_calibration: bool = False
    style_calibration_prior_events: float = _DEFAULT_STYLE_PRIOR_EVENTS
    x_temperature: float = 1.0
    state_fill_rate_scale: float = 1.0
    max_hold_beats: float = DEFAULT_HOLDSAFE_MAX_HOLD_BEATS

    @classmethod
    def phigros_stage(
        cls,
        *,
        steps: int = DEFAULT_STEPS,
        seed: int = 0,
        onset_logit_bias: tuple[float, float, float, float] | None = None,
        style_cfg_scale: float = 1.0,
        style_marginal_calibration: bool = True,
        state_fill: StateFill = "holdsafe_counts",
        x_temperature: float = DEFAULT_HOLDSAFE_X_TEMPERATURE,
        state_fill_rate_scale: float = DEFAULT_HOLDSAFE_RATE_SCALE,
    ) -> SamplingConfig:
        """RFC-0050 R3 / RFC-0057 生产预设：整舞台同步分层揭示 + 无孤儿 Hold 安全随机状态回填。"""
        return cls(
            steps=steps,
            schedule="cosine",
            confidence="stratified",
            state_fill=state_fill,
            reveal_granularity="stage",
            seed=seed,
            onset_logit_bias=onset_logit_bias,
            style_cfg_scale=style_cfg_scale,
            style_marginal_calibration=style_marginal_calibration,
            x_temperature=x_temperature,
            state_fill_rate_scale=state_fill_rate_scale,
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
        if not math.isfinite(float(self.style_cfg_scale)) or float(self.style_cfg_scale) < 0.0:
            raise ValueError(f"style_cfg_scale 必须非负且有限，得到 {self.style_cfg_scale!r}")
        if (
            not math.isfinite(float(self.style_calibration_prior_events))
            or float(self.style_calibration_prior_events) <= 0.0
        ):
            raise ValueError(
                "style_calibration_prior_events 必须为有限正数，"
                f"得到 {self.style_calibration_prior_events!r}",
            )
        if not math.isfinite(float(self.x_temperature)) or float(self.x_temperature) < 0.0:
            raise ValueError(f"x_temperature 必须非负且有限，得到 {self.x_temperature!r}")
        if (
            not math.isfinite(float(self.state_fill_rate_scale))
            or float(self.state_fill_rate_scale) <= 0.0
        ):
            raise ValueError(
                f"state_fill_rate_scale 必须为有限正数，得到 {self.state_fill_rate_scale!r}"
            )
        if not math.isfinite(float(self.max_hold_beats)) or float(self.max_hold_beats) <= 0.0:
            raise ValueError(f"max_hold_beats 必须为有限正数，得到 {self.max_hold_beats!r}")
        if self.onset_logit_bias is not None:
            if len(self.onset_logit_bias) != len(_ONSET_CHANNELS):
                raise ValueError(
                    f"onset_logit_bias 必须是长度为 {len(_ONSET_CHANNELS)} 的四元组，"
                    f"得到 {len(self.onset_logit_bias)}",
                )
            if not all(math.isfinite(float(val)) for val in self.onset_logit_bias):
                raise ValueError(f"onset_logit_bias 必须全部为有限浮点数：{self.onset_logit_bias}")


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
    return max(1, math.ceil(RPE_NOTE_WIDTH_RATIO_BASE * float(x_bins)) - 1)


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


def _rescale_onset_channels(
    output: FieldOutput,
    weights: Tensor,
    onset_mask: Tensor,
) -> FieldOutput:
    """在严格保持每 `(b, k, t)` 起手总期望计数与 `HOLD_END` 强度不变的前提下缩放起手通道。"""
    src = output.cell_prob if output.cell_prob is not None else output.lam
    channels = int(src.shape[-1])
    w_view = weights.to(device=src.device, dtype=src.dtype)
    mask_view = onset_mask.reshape(1, 1, 1, 1, 1, channels)
    orig_onset = src[..., onset_mask].sum(dim=(3, 4, 5), keepdim=True)
    weighted_onset = (src * w_view)[..., onset_mask].sum(dim=(3, 4, 5), keepdim=True)
    scale = torch.where(
        weighted_onset > 1e-30,
        orig_onset / weighted_onset.clamp_min(1e-30),
        torch.ones_like(weighted_onset),
    )
    mult = torch.where(mask_view, w_view * scale, torch.ones_like(w_view))
    new_lam = output.lam * mult.to(dtype=output.lam.dtype)
    new_prob = None if output.cell_prob is None else output.cell_prob * mult
    return replace(output, lam=new_lam, cell_prob=new_prob)


def _apply_onset_logit_bias(
    output: FieldOutput,
    bias: tuple[float, float, float, float],
) -> FieldOutput:
    """在保持起手总期望计数与 `HOLD_END` 强度严格守恒的前提下，调整 4 类起手通道概率。"""
    if not any(float(val) != 0.0 for val in bias):
        return output
    channels = int(output.lam.shape[-1])
    src = output.cell_prob if output.cell_prob is not None else output.lam
    weights = torch.ones((1, 1, 1, 1, 1, channels), dtype=src.dtype, device=src.device)
    onset_mask = torch.zeros(channels, dtype=torch.bool, device=src.device)
    for ch_idx, b_val in zip(_ONSET_CHANNELS, bias, strict=True):
        if ch_idx < channels:
            weights[..., ch_idx] = math.exp(float(b_val))
            onset_mask[ch_idx] = True
    if not bool(onset_mask.any()):
        return output
    return _rescale_onset_channels(output, weights, onset_mask)


def _calibrate_style_marginal(
    output: FieldOutput,
    batch: FieldBatch,
    state: Tensor,
    occlusion: Tensor,
    settings: SamplingConfig,
) -> FieldOutput:
    """基于可见已提交计数 + 当前掩码期望的经验贝叶斯整窗风格边缘校准。"""
    if not settings.style_marginal_calibration or batch.style_ratios is None:
        return output
    channels = int(output.lam.shape[-1])
    onset_idx = [ch for ch in _ONSET_CHANNELS if ch < channels]
    if len(onset_idx) != len(_ONSET_CHANNELS):
        return output

    batch_size, n_lines, _t_bins, _x_bins, _sides, _ = state.shape
    line_mask = batch.line_mask_bool().reshape(batch_size, n_lines, 1, 1, 1, 1)
    vis_mask = (~occlusion) & line_mask
    occ_mask = occlusion & line_mask
    vis_c = (state * vis_mask.to(dtype=state.dtype))[..., onset_idx].sum(dim=(1, 2, 3, 4))
    ec = expected_counts(output, batch)
    occ_c = (ec * occ_mask.to(dtype=ec.dtype))[..., onset_idx].sum(dim=(1, 2, 3, 4))
    win_c = (vis_c + occ_c).to(dtype=torch.float32)
    win_tot = win_c.sum(dim=-1, keepdim=True)

    r_t = batch.style_ratios.to(device=output.lam.device, dtype=torch.float32).clamp_min(1e-4)
    r_t = r_t / r_t.sum(dim=-1, keepdim=True)
    n0 = float(settings.style_calibration_prior_events)
    p_tilde = (win_c + n0 * r_t) / (win_tot + n0).clamp_min(1e-6)
    eta = min(_STYLE_CALIBRATION_MIN_ETA, max(0.0, float(settings.style_cfg_scale)))
    delta_log = (eta * (torch.log(r_t) - torch.log(p_tilde.clamp_min(1e-6)))).clamp(
        min=-_STYLE_CALIBRATION_LOG_CLAMP,
        max=_STYLE_CALIBRATION_LOG_CLAMP,
    )

    weights = torch.ones(
        (batch_size, 1, 1, 1, 1, channels), dtype=torch.float32, device=state.device
    )
    onset_mask = torch.zeros(channels, dtype=torch.bool, device=state.device)
    for pos, ch_idx in enumerate(onset_idx):
        weights[:, 0, 0, 0, 0, ch_idx] = torch.exp(delta_log[:, pos])
        onset_mask[ch_idx] = True
    return _rescale_onset_channels(output, weights, onset_mask)


def _apply_style_cfg(
    cond_out: FieldOutput,
    uncond_out: FieldOutput,
    scale: float,
) -> FieldOutput:
    """在对数几率空间对 4 起手通道实施无分类器风格引导（绝不碰线性域减法，严格保持总密度与非负性）。"""
    weight = float(scale)
    if weight == 1.0:
        return cond_out
    channels = int(cond_out.lam.shape[-1])
    onset_idx = [ch for ch in _ONSET_CHANNELS if ch < channels]
    if not onset_idx:
        return cond_out
    src_c = cond_out.cell_prob if cond_out.cell_prob is not None else cond_out.lam
    src_u = uncond_out.cell_prob if uncond_out.cell_prob is not None else uncond_out.lam
    m_c = src_c[..., onset_idx].sum(dim=(3, 4), keepdim=True).clamp_min(1e-30)
    m_u = src_u[..., onset_idx].sum(dim=(3, 4), keepdim=True).clamp_min(1e-30)
    log_guided = torch.log(m_u) + weight * (torch.log(m_c) - torch.log(m_u))
    onset_total = src_c[..., onset_idx].sum(dim=(3, 4, 5), keepdim=True)
    guided_m = torch.softmax(log_guided, dim=-1) * onset_total
    onset_ratios = guided_m / m_c
    full_scale = torch.ones(
        (
            int(src_c.shape[0]),
            int(src_c.shape[1]),
            int(src_c.shape[2]),
            1,
            1,
            channels,
        ),
        dtype=src_c.dtype,
        device=src_c.device,
    )
    for pos, ch_id in enumerate(onset_idx):
        full_scale[..., ch_id] = onset_ratios[..., pos]
    new_lam = cond_out.lam * full_scale.to(dtype=cond_out.lam.dtype)
    new_prob = None if cond_out.cell_prob is None else cond_out.cell_prob * full_scale
    return replace(cond_out, lam=new_lam, cell_prob=new_prob)


def _apply_nms_inhibition_inplace(
    work: Tensor,
    *,
    k_i: int,
    x_i: int,
    s_i: int,
    c_i: int,
    refrac_bins: int,
    x_bins: int,
) -> None:
    """在切片 `work (K_slice, X, S, C)` 上执行贴图硬核 NMS，并豁免 `TAP <-> DRAG/FLICK` 复合叠键。"""
    channels = int(work.shape[-1])
    if refrac_bins <= 0:
        work[k_i, x_i, s_i, c_i] = 0.0
        return
    lo = max(0, x_i - refrac_bins)
    hi = min(x_bins, x_i + refrac_bins + 1)
    if channels > _HOLD_END_CHANNEL and c_i == _HOLD_END_CHANNEL:
        work[k_i, lo:hi, s_i, _HOLD_END_CHANNEL] = 0.0
        return
    preserved: list[tuple[int, Tensor]] = []
    if c_i == _TAP_CHANNEL:
        for partner in (_DRAG_CHANNEL, _FLICK_CHANNEL):
            if partner < channels:
                preserved.append((partner, work[k_i, x_i, s_i, partner].clone()))
    elif c_i in (_DRAG_CHANNEL, _FLICK_CHANNEL) and channels > _TAP_CHANNEL:
        preserved.append((_TAP_CHANNEL, work[k_i, x_i, s_i, _TAP_CHANNEL].clone()))
    for ch_id in range(channels):
        if ch_id != _HOLD_END_CHANNEL:
            work[k_i, lo:hi, s_i, ch_id] = 0.0
    for partner_c, val in preserved:
        work[k_i, x_i, s_i, partner_c] = val


def _marginal_nms_fill_slice(
    slices: Tensor,
    *,
    generator: torch.Generator,
) -> Tensor:
    """按 5 通道亚泊松无偏抽计数 + X 边缘 `(k, s, c)` 比例抽取 + 空间峰 `x*` 回填（含硬核 NMS）。"""
    _n_rows, k_slice, x_bins, sides, channels = slices.shape
    refrac_bins = _refrac_x_bins(x_bins)
    if refrac_bins > 0 and k_slice > 1:
        line_mu = slices.sum(dim=(2, 3, 4), keepdim=True)
        orig_row_mu = line_mu.sum(dim=1, keepdim=True)
        pruned = torch.where(line_mu >= _MIN_STAGE_LINE_FILL_MU, slices, torch.zeros_like(slices))
        kept_row_mu = pruned.sum(dim=(1, 2, 3, 4), keepdim=True)
        slices = torch.where(
            kept_row_mu > 1e-12,
            pruned * (orig_row_mu / kept_row_mu.clamp_min(1e-12)),
            pruned,
        )
    slice_mu = slices.sum(dim=(1, 2, 3, 4))
    base_n = torch.floor(slice_mu)
    frac = slice_mu - base_n
    rand_u = torch.rand(
        slice_mu.shape,
        generator=generator,
        device=slices.device,
        dtype=slice_mu.dtype,
    )
    max_cells = k_slice * x_bins * sides * channels
    n_draws = (
        (base_n + (rand_u < frac).to(dtype=slice_mu.dtype))
        .to(dtype=torch.int64)
        .clamp(min=0, max=max_cells)
    )
    out = torch.zeros_like(slices)
    active_rows = torch.nonzero(n_draws > 0, as_tuple=False).squeeze(-1).tolist()
    for r_i in active_rows:
        row_idx = int(r_i)
        nd = int(n_draws[row_idx].item())
        work = slices[row_idx].clone()
        for _ in range(nd):
            marg_ksc = work.sum(dim=1).reshape(-1)
            tot_m = float(marg_ksc.sum().item())
            if tot_m <= 1e-12:
                break
            pick = int(torch.multinomial(marg_ksc / tot_m, 1, generator=generator).item())
            c_i = pick % channels
            rem = pick // channels
            s_i = rem % sides
            k_i = rem // sides
            x_i = int(work[k_i, :, s_i, c_i].argmax().item())
            out[row_idx, k_i, x_i, s_i, c_i] = 1.0
            _apply_nms_inhibition_inplace(
                work,
                k_i=k_i,
                x_i=x_i,
                s_i=s_i,
                c_i=c_i,
                refrac_bins=refrac_bins,
                x_bins=x_bins,
            )
    return out


def _marginal_token_counts_fill(ec: Tensor, *, generator: torch.Generator) -> Tensor:
    """对每个 `(b, k, t)` token 执行边缘比例通道抽取 + 空间峰值 NMS 状态回填。"""
    batch_size, n_lines, t_bins, x_bins, sides, channels = ec.shape
    total_tokens = batch_size * n_lines * t_bins
    slices = ec.reshape(total_tokens, 1, x_bins, sides, channels)
    filled = _marginal_nms_fill_slice(slices, generator=generator)
    return filled.reshape(ec.shape)


def _marginal_stage_counts_fill(
    ec: Tensor,
    *,
    generator: torch.Generator,
    line_mask: Tensor | None = None,
) -> Tensor:
    """对每个整舞台时间片 `(b, :, t)` 执行 5 通道亚泊松守恒 + `(k, s, c)` 边缘比例 + 空间峰 NMS 回填。"""
    masked_ec = (
        ec
        if line_mask is None
        else ec * line_mask.reshape(ec.shape[0], ec.shape[1], 1, 1, 1, 1).to(dtype=ec.dtype)
    )
    batch_size, n_lines, t_bins, x_bins, sides, channels = masked_ec.shape
    slices = (
        masked_ec.permute(0, 2, 1, 3, 4, 5)
        .contiguous()
        .reshape(batch_size * t_bins, n_lines, x_bins, sides, channels)
    )
    filled = _marginal_nms_fill_slice(slices, generator=generator)
    return (
        filled.reshape(batch_size, t_bins, n_lines, x_bins, sides, channels)
        .permute(0, 2, 1, 3, 4, 5)
        .contiguous()
    )


def _make_fill_generator(
    settings: SamplingConfig,
    *,
    device: torch.device,
) -> torch.Generator | None:
    """为随机计数回填构造隔离的确定性局部随机数发生器（不触碰全局 RNG）。"""
    if settings.state_fill not in ("marginal_counts", "holdsafe_counts"):
        return None
    gen = torch.Generator(device=device)
    mixed_seed = (
        int(settings.seed) * _SAMPLING_SEED_MULT + _SAMPLING_SEED_OFFSET
    ) & _TORCH_GEN_MASK
    gen.manual_seed(mixed_seed)
    return gen


def _fill_chosen_slices_holdsafe(  # noqa: PLR0912, PLR0915
    *,
    state: Tensor,
    occlusion: Tensor,
    chosen_bt: Tensor,
    ec: Tensor,
    batch: FieldBatch,
    settings: SamplingConfig,
    generator: torch.Generator,
    pending_hold_ends: dict[int, list[tuple[int, int, int, int]]],
) -> None:
    """RFC-0057 无孤儿 Hold 安全随机回填：仅在 `chosen_bt & slice_occ` 抽 4 起手并延迟配对 `HOLD_END`。

    三条不变量：
    1. 绝不向仍处于遮盖态的位置写入非零值（严守 `(state != 0) & occlusion == 0`）；
    2. 绝不从未选中切片泄漏孤儿 `HOLD_END` 到 `state`；
    3. 抽中 `HOLD` 起点后沿 `(k, x ± tol, s)` 纤维抽 `HOLD_END` 时刻：若终点切片已揭开（或本步揭开）
       立即写入，否则入队 `pending_hold_ends` 等待终点切片揭开瞬间写入。
    """
    b_sz, k_l, t_b, x_b, sides, ch = ec.shape
    refrac_bins = _refrac_x_bins(x_b)
    hold_tol_bins = max(1, round(float(RPE_NOTE_HALF_WIDTH) / float(batch.grid.dx)))
    sub_per_beat = max(1, int(batch.grid.subdivisions_per_beat))
    max_hold_bins = min(t_b, max(1, round(float(settings.max_hold_beats) * float(sub_per_beat))))
    fallback_bins = max(1, round(_HOLDSAFE_FALLBACK_HOLD_BEATS * float(sub_per_beat)))
    line_mask = batch.line_mask_bool()
    masked_ec = ec * line_mask.reshape(b_sz, k_l, 1, 1, 1, 1).to(dtype=ec.dtype)
    onset_chs = [c for c in range(ch) if c != _HOLD_END_CHANNEL]
    has_hold_end = ch > _HOLD_END_CHANNEL and ch > _HOLD_CHANNEL
    tau_x = float(settings.x_temperature)
    rate_scale = float(settings.state_fill_rate_scale)

    slice_occ = occlusion.reshape(b_sz, k_l, t_b, -1).any(dim=(1, 3))
    upd_bt = chosen_bt & slice_occ

    for b in range(b_sz):
        new_ts = [int(t) for t in torch.nonzero(upd_bt[b], as_tuple=False).squeeze(-1).tolist()]
        if not new_ts:
            continue
        new_t_set = set(new_ts)
        still_pending: list[tuple[int, int, int, int]] = []
        for k_h, te_h, x_h, s_h in pending_hold_ends.get(b, []):
            if te_h in new_t_set:
                if has_hold_end:
                    state[b, k_h, te_h, x_h, s_h, _HOLD_END_CHANNEL] = 1.0
            else:
                still_pending.append((k_h, te_h, x_h, s_h))
        pending_hold_ends[b] = still_pending

        if not onset_chs:
            continue
        new_ts_idx = torch.tensor(new_ts, dtype=torch.long, device=ec.device)
        ec_sel = masked_ec[b][:, new_ts_idx][..., onset_chs] * rate_scale
        slice_mu = ec_sel.sum(dim=(0, 2, 3, 4))
        base_n = torch.floor(slice_mu)
        frac = slice_mu - base_n
        rand_u = torch.rand(slice_mu.shape, generator=generator, device=ec.device, dtype=ec.dtype)
        max_cells = k_l * x_b * sides * len(onset_chs)
        n_draws = (
            (base_n + (rand_u < frac).to(dtype=ec.dtype))
            .to(dtype=torch.int64)
            .clamp(min=0, max=max_cells)
        )

        for idx_m, t_i in enumerate(new_ts):
            nd = int(n_draws[idx_m].item())
            if nd <= 0:
                continue
            work = masked_ec[b, :, t_i, :, :, :].clone()
            if has_hold_end:
                work[..., _HOLD_END_CHANNEL] = 0.0
            for _ in range(nd):
                marg_ksc = work.sum(dim=1).reshape(-1)
                tot_m = float(marg_ksc.sum().item())
                if tot_m <= 1e-12:
                    break
                pick = int(torch.multinomial(marg_ksc / tot_m, 1, generator=generator).item())
                c_i = pick % ch
                rem = pick // ch
                s_i = rem % sides
                k_i = rem // sides
                px = work[k_i, :, s_i, c_i].clamp_min(0.0)
                if float(px.sum().item()) <= 1e-12:
                    break
                if tau_x <= 0.05:
                    x_i = int(px.argmax().item())
                else:
                    logits_x = torch.log(px.clamp_min(1e-12)) / tau_x
                    probs_x = torch.softmax(logits_x, dim=0)
                    x_i = int(torch.multinomial(probs_x, 1, generator=generator).item())
                state[b, k_i, t_i, x_i, s_i, c_i] = 1.0
                if has_hold_end and c_i == _HOLD_CHANNEL and t_i + 1 < t_b:
                    t_hi = min(t_b, t_i + max_hold_bins)
                    lo_x = max(0, x_i - hold_tol_bins)
                    hi_x = min(x_b, x_i + hold_tol_bins + 1)
                    he_w = masked_ec[b, k_i, t_i + 1 : t_hi, lo_x:hi_x, s_i, _HOLD_END_CHANNEL].sum(
                        dim=1
                    )
                    w_sum = float(he_w.sum().item())
                    if w_sum > 1e-12:
                        dt = int(torch.multinomial(he_w / w_sum, 1, generator=generator).item()) + 1
                    else:
                        dt = min(fallback_bins, t_b - 1 - t_i)
                    t_end = t_i + dt
                    if (not bool(slice_occ[b, t_end].item())) or (t_end in new_t_set):
                        state[b, k_i, t_end, x_i, s_i, _HOLD_END_CHANNEL] = 1.0
                    else:
                        pending_hold_ends[b].append((k_i, t_end, x_i, s_i))
                _apply_nms_inhibition_inplace(
                    work,
                    k_i=k_i,
                    x_i=x_i,
                    s_i=s_i,
                    c_i=c_i,
                    refrac_bins=refrac_bins,
                    x_bins=x_b,
                )


def _fill_counts_values(
    ec: Tensor,
    *,
    state_fill: StateFill,
    reveal_granularity: RevealGranularity,
    line_mask: Tensor,
    generator: torch.Generator | None,
) -> Tensor:
    """按揭示粒度生成 `"counts"` 或 `"marginal_counts"` 的离散计数回填张量。"""
    if state_fill in ("marginal_counts", "holdsafe_counts"):
        if generator is None:
            raise ValueError(f"{state_fill} 回填需要提供确定性 torch.Generator")
        if reveal_granularity == "stage":
            return _marginal_stage_counts_fill(ec, generator=generator, line_mask=line_mask)
        if reveal_granularity == "token":
            return _marginal_token_counts_fill(ec, generator=generator)
        return torch.floor(ec + 0.5)
    if reveal_granularity == "stage":
        return _stage_counts_fill(ec, line_mask=line_mask)
    if reveal_granularity == "token":
        return _token_counts_fill(ec)
    return torch.floor(ec + 0.5)


def _fill_values(
    output: FieldOutput,
    batch: FieldBatch,
    *,
    state_fill: StateFill,
    reveal_granularity: RevealGranularity = "token",
    dtype: torch.dtype,
    ec_cached: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """构造与 `output.lam` 同形的回填张量（边缘计数 / 确定计数 / 全 1 / lambda）。"""
    if state_fill in ("counts", "marginal_counts", "holdsafe_counts"):
        ec = expected_counts(output, batch) if ec_cached is None else ec_cached
        return _fill_counts_values(
            ec,
            state_fill=state_fill,
            reveal_granularity=reveal_granularity,
            line_mask=batch.line_mask_bool(),
            generator=generator,
        ).to(dtype=dtype)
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
                mu_stage.clamp(max=_STRATIFIED_MAX_STAGE_MU) * p_max_stage * count_cert,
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
    fill_tensor: Tensor | None,
    batch: FieldBatch,
    settings: SamplingConfig,
    target: float,
    revealed_slices: int,
    output: FieldOutput | None = None,
    committed_lam: Tensor | None = None,
    committed_prob: Tensor | None = None,
    committed_chord_logits: Tensor | None = None,
    total_budget_slices: int | None = None,
    generator: torch.Generator | None = None,
    pending_hold_ends: dict[int, list[tuple[int, int, int, int]]] | None = None,
) -> int:
    """RFC-0050 R3 / RFC-0057：整舞台时间片 `(b, :, t)` 同步揭示、无孤儿回填与提交。"""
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
    budget = total_slices if total_budget_slices is None else int(total_budget_slices)
    want_slices = min(math.ceil(target * budget), budget)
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
    chosen_bt = chosen_mask.reshape(batch_size, t_bins)
    chosen_exp = chosen_bt.reshape(batch_size, 1, t_bins, 1, 1, 1).expand(shape)
    upd = chosen_exp & occlusion
    if settings.state_fill == "holdsafe_counts":
        if generator is None or pending_hold_ends is None:
            raise ValueError("holdsafe_counts 回填需要确定性 generator 与 pending_hold_ends 队列")
        _fill_chosen_slices_holdsafe(
            state=state,
            occlusion=occlusion,
            chosen_bt=chosen_bt,
            ec=ec,
            batch=batch,
            settings=settings,
            generator=generator,
            pending_hold_ends=pending_hold_ends,
        )
    else:
        assert fill_tensor is not None
        state.copy_(torch.where(upd, fill_tensor.to(dtype=state.dtype), state))
    if output is not None and committed_lam is not None:
        committed_lam.copy_(
            torch.where(upd, output.lam.to(dtype=committed_lam.dtype), committed_lam)
        )
    if output is not None and output.cell_prob is not None and committed_prob is not None:
        committed_prob.copy_(
            torch.where(upd, output.cell_prob.to(dtype=committed_prob.dtype), committed_prob)
        )
    if (
        output is not None
        and output.chord_logits is not None
        and committed_chord_logits is not None
    ):
        upd_bt = (chosen_bt & slice_occ.reshape(batch_size, t_bins)).unsqueeze(-1)
        committed_chord_logits.copy_(
            torch.where(
                upd_bt,
                output.chord_logits.to(dtype=committed_chord_logits.dtype),
                committed_chord_logits,
            )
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
    budget_tokens: int | None = None,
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
    budget = total_tokens if budget_tokens is None else int(budget_tokens)
    want_tokens = min(math.ceil(target * budget), budget)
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
    budget_cells: int | None = None,
) -> int:
    masked_conf = torch.where(
        occlusion,
        confidence,
        torch.full_like(confidence, float("-inf")),
    )
    budget = total_cells if budget_cells is None else int(budget_cells)
    want = min(math.ceil(target * budget), budget)
    take = min(max(want - revealed, 0), int(occlusion.sum().item()))
    if take > 0:
        order = torch.argsort(masked_conf.reshape(-1), descending=True, stable=True)[:take]
        state.reshape(-1)[order] = fill_tensor.reshape(-1)[order]
        occlusion.reshape(-1)[order] = False
        revealed += take
    return revealed


def _forward_sampling_step(
    model: MaskedFieldModel,
    batch: FieldBatch,
    state: Tensor,
    occlusion: Tensor,
    settings: SamplingConfig,
) -> FieldOutput:
    """执行单步前向并按配置施加对数几率域风格 CFG、经验贝叶斯边缘校准与起手密度守恒偏置。"""
    output = model.forward_state(batch, state, occlusion)
    if batch.style_ratios is not None and float(settings.style_cfg_scale) != 1.0:
        uncond_out = model.forward_state(replace(batch, style_ratios=None), state, occlusion)
        output = _apply_style_cfg(output, uncond_out, settings.style_cfg_scale)
    if settings.style_marginal_calibration and batch.style_ratios is not None:
        output = _calibrate_style_marginal(output, batch, state, occlusion, settings)
    if settings.onset_logit_bias is not None:
        output = _apply_onset_logit_bias(output, settings.onset_logit_bias)
    return output


def _init_sample_buffers(
    model: MaskedFieldModel,
    batch: FieldBatch,
    settings: SamplingConfig,
    *,
    initial_state: Tensor | None,
    initial_occlusion: Tensor | None,
    initial_lam: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, int, int, int]:
    """初始化迭代采样的状态/遮盖张量与前缀承诺缓冲（解耦出 `sample` 主循环）。"""
    shape = batch.batch_field_shape()
    device = batch.line_mask.device
    batch_size, n_lines, t_bins, x_bins, sides, channels = shape
    total_tokens = batch_size * n_lines * t_bins
    cells_per_token = x_bins * sides * channels

    if initial_state is None:
        state = torch.zeros(shape, dtype=torch.float32, device=device)
    else:
        if tuple(initial_state.shape) != shape:
            raise ValueError(f"initial_state 形状 {tuple(initial_state.shape)} 与期望 {shape} 不符")
        state = initial_state.to(device=device, dtype=torch.float32).clone()

    if initial_occlusion is None:
        occlusion = torch.ones(shape, dtype=torch.bool, device=device)
    else:
        if tuple(initial_occlusion.shape) != shape:
            raise ValueError(
                f"initial_occlusion 形状 {tuple(initial_occlusion.shape)} 与期望 {shape} 不符",
            )
        occlusion = initial_occlusion.to(device=device, dtype=torch.bool).clone()

    if initial_lam is not None and tuple(initial_lam.shape) != shape:
        raise ValueError(f"initial_lam 形状 {tuple(initial_lam.shape)} 与期望 {shape} 不符")

    init_occ_slices = int(
        occlusion.reshape(batch_size, n_lines, t_bins, -1)
        .permute(0, 2, 1, 3)
        .reshape(batch_size * t_bins, -1)
        .any(dim=1)
        .sum()
        .item()
    )
    init_occ_tokens = int(occlusion.reshape(total_tokens, cells_per_token).any(dim=1).sum().item())
    init_occ_cells = int(occlusion.sum().item())

    commit_on_reveal = settings.reveal_granularity in ("token", "stage") and bool(
        model.config.mask_lambda
    )
    if not commit_on_reveal:
        return state, occlusion, None, None, init_occ_slices, init_occ_tokens, init_occ_cells

    has_prefix = bool((~occlusion).any().item())
    if not has_prefix:
        committed_lam = torch.zeros(shape, dtype=torch.float32, device=device)
        committed_prob = (
            torch.zeros(shape, dtype=torch.float32, device=device)
            if model.head.mode == "factorized"
            else None
        )
        return (
            state,
            occlusion,
            committed_lam,
            committed_prob,
            init_occ_slices,
            init_occ_tokens,
            init_occ_cells,
        )

    if initial_lam is not None:
        prefill_lam = initial_lam.to(device=device, dtype=torch.float32)
    else:
        volumes = torch.as_tensor(
            batch.grid.cell_volumes(),
            dtype=torch.float32,
            device=device,
        ).reshape(1, 1, t_bins, 1, 1, 1)
        prefill_lam = state / volumes.clamp_min(1e-12)
    committed_lam = torch.where(
        ~occlusion, prefill_lam, torch.zeros(shape, dtype=torch.float32, device=device)
    )
    committed_prob = None
    if model.head.mode == "factorized":
        tok_sum = committed_lam.sum(dim=(3, 4, 5), keepdim=True)
        committed_prob = torch.where(
            (~occlusion) & (tok_sum > 0.0),
            committed_lam / tok_sum.clamp_min(1e-12),
            torch.zeros(shape, dtype=torch.float32, device=device),
        )
    return (
        state,
        occlusion,
        committed_lam,
        committed_prob,
        init_occ_slices,
        init_occ_tokens,
        init_occ_cells,
    )


def sample(  # noqa: PLR0915
    model: MaskedFieldModel,
    batch: FieldBatch,
    *,
    config: SamplingConfig | None = None,
    initial_state: Tensor | None = None,
    initial_occlusion: Tensor | None = None,
    initial_lam: Tensor | None = None,
) -> FieldOutput:
    """迭代并行解码，返回补全后的场（`steps >= 2` 契约，见模块 docstring）。

    支持传入 `initial_state` / `initial_occlusion` / `initial_lam` 作前缀条件化续写：
    预揭开位置 (`~initial_occlusion`) 直接作为已知可见上下文，8 步揭示进度仅在初始被遮盖区分配。

    Returns:
        FieldOutput：最后一轮的 lambda（此时全部格子都已「未遮盖」），
        `diagnostics` 里带 `steps`、`schedule` 与每步实际揭开比例（训练/评估日志用）。
    """
    settings = SamplingConfig() if config is None else config
    schedule = reveal_schedule(settings.steps, settings.schedule)
    assert_schedule_monotone(schedule)
    with torch.no_grad():
        shape = batch.batch_field_shape()
        device = batch.line_mask.device
        total_cells = int(torch.tensor(shape).prod().item())
        batch_size, n_lines, t_bins, x_bins, sides, channels = shape
        total_tokens = batch_size * n_lines * t_bins
        cells_per_token = x_bins * sides * channels
        (
            state,
            occlusion,
            committed_lam,
            committed_prob,
            init_occ_slices,
            init_occ_tokens,
            init_occ_cells,
        ) = _init_sample_buffers(
            model,
            batch,
            settings,
            initial_state=initial_state,
            initial_occlusion=initial_occlusion,
            initial_lam=initial_lam,
        )
        commit_on_reveal = committed_lam is not None
        committed_chord_logits: Tensor | None = (
            torch.zeros((batch_size, t_bins, 4), dtype=torch.float32, device=device)
            if (
                commit_on_reveal
                and settings.reveal_granularity == "stage"
                and model.head.chord_head is not None
            )
            else None
        )
        valid_dom_6d: Tensor | None = (
            batch.valid_domain_mask_bool()
            .to(device=device)
            .reshape(batch_size, n_lines, t_bins, 1, 1, 1)
            if batch.valid_domain_mask is not None
            else None
        )
        newly_revealed_cells = 0
        revealed_tokens = 0
        revealed_slices = 0
        revealed_per_step: list[float] = []
        token_agg: Literal["sum", "amax"] = (
            "sum" if settings.confidence in ("event_count", "stratified") else "amax"
        )
        fill_gen = _make_fill_generator(settings, device=device)
        pending_hold_ends: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for target in schedule:
            output = _forward_sampling_step(model, batch, state, occlusion, settings)
            if valid_dom_6d is not None:
                masked_lam = torch.where(valid_dom_6d, output.lam, torch.zeros_like(output.lam))
                output = replace(output, lam=masked_lam)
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
                    settings.state_fill in ("counts", "marginal_counts", "holdsafe_counts")
                    or settings.reveal_granularity == "stage"
                    or settings.confidence == "stratified"
                )
                else None
            )
            confidence = confidence_map(output, batch, settings, variance=variance)
            use_stage_holdsafe = (
                settings.reveal_granularity == "stage" and settings.state_fill == "holdsafe_counts"
            )
            fill_tensor = (
                None
                if use_stage_holdsafe
                else _fill_values(
                    output,
                    batch,
                    state_fill=settings.state_fill,
                    reveal_granularity=settings.reveal_granularity,
                    dtype=state.dtype,
                    ec_cached=ec_step,
                    generator=fill_gen,
                )
            )
            if settings.reveal_granularity == "stage":
                assert ec_step is not None
                revealed_slices = _reveal_stage_slices(
                    state=state,
                    occlusion=occlusion,
                    ec=ec_step,
                    confidence=confidence,
                    fill_tensor=fill_tensor,
                    batch=batch,
                    settings=settings,
                    target=target,
                    revealed_slices=revealed_slices,
                    output=output if commit_on_reveal else None,
                    committed_lam=committed_lam,
                    committed_prob=committed_prob,
                    committed_chord_logits=committed_chord_logits,
                    total_budget_slices=init_occ_slices,
                    generator=fill_gen,
                    pending_hold_ends=pending_hold_ends,
                )
            elif settings.reveal_granularity == "token":
                assert fill_tensor is not None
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
                    budget_tokens=init_occ_tokens,
                )
            else:
                assert fill_tensor is not None
                newly_revealed_cells = _reveal_cells(
                    state=state,
                    occlusion=occlusion,
                    confidence=confidence,
                    fill_tensor=fill_tensor,
                    target=target,
                    total_cells=total_cells,
                    revealed=newly_revealed_cells,
                    budget_cells=init_occ_cells,
                )
            revealed = int((~occlusion).sum().item())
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
                chord_logits=committed_chord_logits,
            )
        else:
            final = model.forward_state(batch, state, occlusion)
            if valid_dom_6d is not None:
                masked_final_lam = torch.where(valid_dom_6d, final.lam, torch.zeros_like(final.lam))
                final = replace(
                    final,
                    lam=masked_final_lam,
                    cum=(
                        cumulative_lambda_batched(masked_final_lam, batch.grid)
                        if final.cum is not None
                        else None
                    ),
                )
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
        chord_logits=final.chord_logits,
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
