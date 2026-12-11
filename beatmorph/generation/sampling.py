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

from beatmorph.generation.batch import FieldBatch, FieldOutput
from beatmorph.generation.losses import cumulative_lambda_batched
from beatmorph.generation.model import MaskedFieldModel

#: 连续场置信度的三种候选定义（plan 04 §4.4 / §9-4）
Confidence = Literal["event_count", "peak_salience", "variance"]
#: 保留比例 schedule
Schedule = Literal["linear", "cosine"]
#: 被保留位置的写入方式：离散预期计数（默认，匹配稀疏输入）/ 二值「已确证」/ 直接写入 lambda
StateFill = Literal["counts", "binary", "lambda"]
#: 迭代揭示粒度：整 token `(b, k, t)` 揭示（匹配 token_block 训练分布）/ 单格揭示
RevealGranularity = Literal["token", "cell"]

#: 参照步数（MaskGIT 原文 8 步完成 256 token；plan 04 §4.4）
DEFAULT_STEPS: int = 8
#: 最小步数（一步到位不可行，见模块 docstring 契约 1）
MIN_STEPS: int = 2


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
    """三种置信度定义的统一入口（返回与 lambda 同形的张量，越大越优先保留）。"""
    if config.confidence == "event_count":
        return expected_counts(out, batch)
    if config.confidence == "peak_salience":
        return local_contrast(expected_counts(out, batch), window=config.salience_window)
    if config.confidence == "variance":
        if variance is None:
            raise ValueError("variance 置信度需要调用方提供方差张量")
        return variance
    raise ValueError(f"未知的置信度口径：{config.confidence!r}")


def _token_counts_fill(ec: Tensor) -> Tensor:
    """将 `(B, K, T, X, S, C)` 期望计数按 token 总期望 `floor(Σ ec + 0.5)` 离散分配到最高期望格元。

    原因（RFC-0047）：结构化条件头下，单个事件 token 的总期望 $\\Lambda_{k,\\tau} \\approx 1.0\\text{–}1.3$
    分散在 $X \\times S \\times C$ 个格元后，单格期望最高仅 `0.05–0.08`；逐格 `floor(ec + 0.5)`
    会把所有格元抹成 `0.0` 并级联喂出全空上下文。先在 token 内汇总再做确定性 top-k 回填，
    既保持单调确定性与稀疏计数口径，又避免高遮盖初态塌陷。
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
        counts_nz = n_events[nonzero]
        max_k = int(counts_nz.max().item())
        topk_idx = torch.topk(flat[nonzero], k=max_k, dim=1, largest=True, sorted=True).indices
        ranks = torch.arange(max_k, device=ec.device).unsqueeze(0)
        src = (ranks < counts_nz.unsqueeze(1)).to(dtype=flat.dtype)
        sub = torch.zeros_like(flat[nonzero])
        sub.scatter_(1, topk_idx, src)
        out[nonzero] = sub
    return out.reshape(ec.shape)


def _fill_values(
    output: FieldOutput,
    batch: FieldBatch,
    *,
    state_fill: StateFill,
    reveal_granularity: RevealGranularity = "token",
    dtype: torch.dtype,
) -> Tensor:
    """构造与 `output.lam` 同形的回填张量（Token/格离散计数 / 全 1 / lambda）。"""
    if state_fill == "counts":
        ec = expected_counts(output, batch)
        if reveal_granularity == "token":
            return _token_counts_fill(ec).to(dtype=dtype)
        return torch.floor(ec + 0.5).to(dtype=dtype)
    if state_fill == "binary":
        return torch.ones_like(output.lam, dtype=dtype)
    return output.lam.to(dtype=dtype)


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
        revealed_per_step: list[float] = []
        commit_on_reveal = settings.reveal_granularity == "token" and bool(model.config.mask_lambda)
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
            "sum" if settings.confidence == "event_count" else "amax"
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
            confidence = confidence_map(output, batch, settings, variance=variance)
            fill_tensor = _fill_values(
                output,
                batch,
                state_fill=settings.state_fill,
                reveal_granularity=settings.reveal_granularity,
                dtype=state.dtype,
            )
            if settings.reveal_granularity == "token":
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
        {"event_count": 0, "peak_salience": 1, "variance": 2}[settings.confidence],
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
