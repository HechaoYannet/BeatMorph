"""参考训练循环（torch 后端）与门禁输入装配（plan 07 §4.1 / §4.3 / M7.2）。

分工：

- `beatmorph/infra/sanity.py`：**判据**（范式中立，只吃 step_fn）；
- 本模块：把「模型 + 批次 + 优化器」接成 `step_fn`，装配 G1-G4 的输入，并提供训练循环；
- `beatmorph/infra/gates.py`：落盘与 fail-closed；
- `beatmorph/infra/lightning_module.py`：plan 07 §4.1 的目标训练栈（可选依赖）。

为什么默认后端是 torch 而不是 Lightning：`pytorch-lightning` 属 `train` extra，而
**门禁必须在默认 CI 里能跑**（CLAUDE.md §4：契约级与门禁级断言不得依赖权重/GPU/可选依赖）。
Lightning 后端仍然提供，并在缺失时给出可操作的报错（而不是静默降级）。

置换对照（RFC-0037：门禁 G2 已删除）：`shuffle_counts_within_line`（在 `infra/smoke.py`）
给 val 的 `nll_shuffled` 对照用——在**每条判定线各自的被遮盖集合内**置换计数：
可见场逐位不变、每线事件数不变（修掉旧全局置换连「每线事件预算」一起改的
 nuisance，RFC-0036 §2.5 实证）。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence, Sized
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from beatmorph.core.logging import get_logger
from beatmorph.eval.val_metrics import (
    ReweightMode,
    ValAccumulator,
    constant_field_nll,
    full_event_nll,
    masked_nll,
    masked_readout,
)
from beatmorph.field.grid import FieldGrid
from beatmorph.field.integrate import omega
from beatmorph.field.loss import constant_baseline_nll
from beatmorph.generation.batch import FieldBatch, FieldOutput
from beatmorph.generation.losses import (
    Reduction,
    event_normalizer,
    integral_term,
    masked_poisson_loss,
    measure_normalizer,
)
from beatmorph.generation.model import FastTrainStepOut, MaskedFieldModel
from beatmorph.infra.artifacts import RunArtifacts, git_rev
from beatmorph.infra.checkpoint import (
    BEST_BLIND_CHECKPOINT_NAME,
    BEST_CHECKPOINT_NAME,
    load_checkpoint,
    rotate_checkpoints,
    save_checkpoint,
)
from beatmorph.infra.config.schema import OptimConfig, TrainConfig
from beatmorph.infra.gates import GateInputs
from beatmorph.infra.sanity import StepFn
from beatmorph.infra.smoke import shuffle_counts_within_line

__all__ = [
    "SCALAR_TAGS",
    "BatchSource",
    "ManifestBatchSource",
    "ManifestValSource",
    "TrainReport",
    "ValBatchSource",
    "autocast_context",
    "autocast_dtype",
    "betas_of",
    "build_gate_inputs",
    "condition_contrasts",
    "constant_baseline_for",
    "draw_until_min_events",
    "evaluate_val",
    "event_total",
    "make_step_fn",
    "model_from_config",
    "set_initial_head_bias",
    "stratified_step_loss",
    "train",
    "write_scalars",
]

if TYPE_CHECKING:
    from beatmorph.data.dataset import ChartPairDataset
    from beatmorph.data.plan import WindowDensitySource, WindowPlan

logger = get_logger("infra.train_loop")

#: 过程标量的落盘文件名（jsonl；健康检查脚本与 TB 都读它）。
HISTORY_FILENAME: str = "loss_history.jsonl"

#: val 集合构成的落盘文件名（RFC-0039 R2：构成必须落盘）。与 HISTORY_FILENAME 同目录。
VAL_COMPOSITION_FILENAME: str = "val_composition.json"

#: jsonl 键 -> TB 标签的**唯一**映射（val 指标 / 分层损失 / 条件对照臂 / 积分比）。
#:
#: 为什么集中在一处：这两条落盘路径（jsonl 是权威、TB 服务人力监控）一旦各写一份名字，
#: 就会漂成两套口径——而「看的曲线不是记的数」是本项目已经付过代价的那类失效。
#: 键的**产出方**是 `ValAccumulator.scalars()`（`val_*` / `cond_*`）与
#: :func:`stratified_step_loss`（`loss_empty` 等）；`tests/unit/infra/test_val_path.py`
#: 断言产出方给出的每个键都在本表里（漂移即测试失败）。
SCALAR_TAGS: Mapping[str, str] = {
    # ── 训练侧分层（plan 07 §9-46 / §9-47 I；RFC-0037 R3 增补归一化标量）────────
    "integral_per_event": "train/integral_per_event",
    "loss_empty": "train/loss_empty",
    "loss_nonempty": "train/loss_nonempty",
    "loss_nonempty_per_event": "train/loss_nonempty_per_event",
    "loss_sum_raw": "train/loss_sum_raw",
    "clip_active": "train/clip_active",
    "grad_norm_trunk": "train/grad_norm_trunk",
    "grad_norm_head": "train/grad_norm_head",
    "grad_norm_l0_to_last": "train/grad_norm_l0_to_last",
    # 非有限保护跳过的**累计**步数（plan 07 §9-83/§9-84）：它是「run 已经死了但还在跑」
    # 的唯一在线征兆——2026-10-01 的长跑在 86% 的步被跳过的情况下又烧了 15k 步，
    # 而 loss 曲线完全正常。
    "skipped_nonfinite": "train/skipped_nonfinite",
    "empty_share": "train/empty_share",
    "nonempty_share": "train/nonempty_share",
    # ── val（plan 07 §9-47 C/D）────────────────────────────────────────────
    "val_time_s": "val/time_s",
    "val_windows": "val/windows",
    "val_lines": "val/lines",
    "val_nll": "val/nll",
    "val_nll_constant": "val/nll_masked_constant",
    "val_ratio": "val/ratio",
    "val_nll_empty": "val/nll_empty",
    "val_nll_nonempty": "val/nll_nonempty",
    "val_integral": "val/integral",
    "val_events": "val/events",
    "val_pred_over_true": "val/pred_over_true",
    "val_empty_share": "val/empty_share",
    "val_r0_share": "val/r0_share",
    "val_nll_shuffled": "val/nll_shuffled",
    "val_nll_shuffled_delta": "val/nll_shuffled_delta",
    "val_nll_oracle_style": "val/nll_oracle_style",
    "val_nll_oracle_style_delta": "val/nll_oracle_style_delta",
    "val_nll_full_event": "val/nll_full_event",
    "val_nll_full_constant": "val/nll_full_constant",
    "val_blind_ratio": "val/blind_ratio",
    # ── 条件干预三元组（plan 07 §9-46 ③：唯一能回答「音频条件有没有被用上」的手段）──
    "cond_audio_zero_delta": "cond/audio_zero_delta",
    "cond_audio_perm_delta": "cond/audio_perm_delta",
    "cond_track_zero_delta": "cond/track_zero_delta",
    # ── 端到端产物（RFC-0039 R3；**不是门禁**，失败只记 `e2e_failed=1`）──────
    "e2e_time_s": "e2e/time_s",
    "e2e_failed": "e2e/failed",
    "e2e_notes": "e2e/notes",
    "e2e_legal": "e2e/legal",
    "e2e_windows": "e2e/windows",
}

#: val 批内**线内置换**标签的种子偏移（RFC-0037 R5；沿用被删 G2 的常量便于历史对照）。
VAL_SHUFFLE_SEED_OFFSET: int = 991

#: 仅权重快照（optimizer_state=None，如 best.pt）续训时的线性学习率再预热步数（RFC-0053 R3）。
_WEIGHTS_ONLY_REWARMUP_STEPS: int = 300


@dataclass(frozen=True, slots=True)
class SlotTag:
    """一个批次的**计划槽位终点**标签（随批穿过 DataLoader 的 worker 边界）。

    为什么需要它：`DataLoader(in_order=False)` 是修掉队头阻塞的唯一开关（见
    :meth:`ManifestBatchSource._batches_parallel`），但它同时让**交付顺序变成任意排列**
    ——而 `_cursor` 是「计划前缀长度」这一个标量（覆盖率 / 续训定位 / `data.workers`
    语义中性全由它保证）。没有标签就只能假设按序交付，而那正是要拆掉的假设。
    """

    stop: int


class _SlotTaggedDataset(torch.utils.data.Dataset[object]):
    """把 `batch_sampler` 挂在批首的**槽位令牌**翻译出来，其余下标原样转发。

    `_indices()` 产出的每个 index 列表形如 `[-stop-1, 窗口下标...]`：首元素用**负编码**
    表示本批的槽位终点（`-stop-1` 与合法的非负窗口下标不可能冲突），本类把它翻译成
    :class:`SlotTag`；其余元素直接落到真正的数据集上。

    为什么要绕这一圈：`DataLoader` 的 worker **只**能把 `dataset[...]` 的返回值带回
    主进程，`batch_sampler` 本身不随批次返回（torch 的 `_task_info` 私有且不暴露下标）。
    把槽位挂在样本列表首位，是让「批 ↔ 槽位」穿过进程边界的最短路径。

    Note:
        内层数据集的 `__getstate__` / `__setstate__`（`ChartPairDataset` 靠它剥掉 worker
        不该拿的派生状态）由 pickle **递归**调用，本类不需要转发。
    """

    def __init__(self, inner: torch.utils.data.Dataset[Any], *, epoch: int = 0) -> None:
        self._inner = inner
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._inner)  # type: ignore[arg-type]

    def __getitem__(self, token: int) -> object:
        if token < 0:
            return SlotTag(stop=-token - 1)
        if self._epoch > 0:
            sample_fn = getattr(self._inner, "sample_for_epoch", None)
            if sample_fn is not None:
                return sample_fn(token, epoch=self._epoch)
        return self._inner[token]


def _collate_with_slot(
    base_collate: Callable[[Sequence[Any]], Any], items: Sequence[Any]
) -> tuple[int, Any]:
    """摘下批首的 :class:`SlotTag`，把其余样本交给真正的 collate。

    为什么用 `functools.partial` 而不是闭包：`collate_fn` 要被子进程按「模块 + 限定名」
    **重新导入**（Windows 上 `DataLoader` 走 spawn），闭包不可 pickle；`partial` 会把
    `base_collate` 也按引用 pickle，因此测试里 monkeypatch 的 stub collate 同样能在
    worker 进程里被正确还原（`tests/unit/infra/test_plan_batches.py`）。
    """
    if not items or not isinstance(items[0], SlotTag):
        raise TypeError(
            "取批路径缺少 SlotTag：batch_sampler 与 _SlotTaggedDataset 不配套"
            f"（首个元素是 {type(items[0]).__name__ if items else '空序列'}）"
        )
    return int(items[0].stop), base_collate(items[1:])


class BatchSource(Protocol):
    """批次来源协议：冒烟（`infra.smoke`）与真实清单（`ManifestBatchSource`）都满足它。"""

    def batch(
        self,
        *,
        masked: bool,
        samples: int | None = None,
        min_events: int = 0,
    ) -> FieldBatch:
        """取一个 batch；`masked` 控制遮盖路径，`samples` 覆盖批大小（None = 配置值）。

        `min_events > 0` 时**必须**取到含至少这么多事件的批（不够就重抽，抽不到即抛）：
        门禁的判据在空批上会**空过**（真实数据实测 G1 批 K=2 / 0 事件 ⇒ PASS 无内容），
        因此这是门禁的可信度前提，不是可选优化（plan 07 §9-23）。
        """
        ...

    def describe(self) -> str:
        """一行来源说明（落进 gates.txt 上下文）。"""
        ...

    def coverage(self) -> dict[str, float]:
        """本 run 的**数据覆盖**（在线标量的必备项，plan 07 §9-38）。

        为什么它是协议的一部分：2026-09-27 发现 `ManifestBatchSource` 的共享游标在
        **1000 步后彻底饱和**——此后无论 max_steps 加到多少，模型永远只看同一批
        993 个窗口（全库 0.156%）/ 674 张谱面。当时没有任何指标在问「数据走了多少」，
        因此这个静默失效活了整轮。覆盖率是那条缺陷的**可观测性前提**，不是可选项。

        Returns:
            至少含 `epoch` / `windows_seen` / `windows_total` / `charts_seen` /
            `charts_total` 五个键；无有限数据集（合成来源）时 total 记 0。
        """
        ...

    def batches(
        self, *, start_step: int = 1, first: FieldBatch | None = None
    ) -> Iterator[FieldBatch]:
        """**流式**产出批次（训练主循环的唯一取批入口；`batch()` 留给门禁的重抽循环）。

        为什么协议里要有它：把「一批一批拉」和「一次性拉一批」分开之后，真实来源才可以在
        后台**预取**下一批（RFC-0034），而冒烟来源照旧逐批合成。`start_step` / `first`
        的口径见 `ManifestBatchSource.batches`。
        """
        ...


class ValBatchSource(Protocol):
    """验证集来源协议：**固定的一批窗口**，每次调用重放出逐位一致的内容。

    与 :class:`BatchSource` 分开的理由：训练来源是**无限流**、带覆盖率记账、每步不同；
    验证集是**有限的、固定的、可重放**的一批（plan 07 §9-47 A）。把两者混在一个协议里，
    「val 不得变成训练信号」（§9-47 G-④）就会退化成一句口号——val 来源**没有**任何写入口。
    """

    def batches(self) -> Iterator[FieldBatch]:
        """按计划顺序产出验证批（每次调用**重放同一批**：同窗口、同遮盖、逐位一致）。"""
        ...

    def describe(self) -> str:
        """一行来源说明（落进训练日志，交代 val 集是什么）。"""
        ...

    def windows(self) -> int:
        """验证集的窗口数（成本算式里的 N；见 `OptimConfig.val_windows`）。"""
        ...


def event_total(batch: FieldBatch) -> float:
    """批内事件总数（`counts` 缺失时回退读 `sparse_targets.counts_tok`）。"""
    if batch.counts is not None:
        return float(batch.counts.sum())
    if batch.sparse_targets is not None:
        return float(batch.sparse_targets.counts_tok.sum())
    return 0.0


def draw_until_min_events(
    draw: Callable[[], FieldBatch],
    *,
    min_events: int,
    attempts: int,
) -> FieldBatch:
    """重复 `draw()` 直到批内事件数 >= `min_events`（最多 `attempts` 次）。

    **为什么必须有**：门禁判据在空批上会**空过**——真实 200 行切片上 G1 抽到的窗口实测
    K=2 / 0 事件，`[PASS] G1 loss 7819.5 -> 0.0014` 其实没有任何事件可过拟合（plan 07 §9-23）。
    取不到就抛（fail-closed），不静默降级成「空批也算过」。

    Raises:
        ValueError: `attempts` 次都取不到。
    """
    if min_events <= 0:
        return draw()
    seen = 0.0
    for _ in range(max(1, int(attempts))):
        batch = draw()
        seen = event_total(batch)
        if seen >= min_events:
            return batch
    raise ValueError(
        f"连续 {max(1, int(attempts))} 次取批都取不到 {min_events} 个事件（末次 {seen}）："
        "门禁需要非空批；检查 split / 清单 / 特征缓存",
    )


def betas_of(cfg: TrainConfig) -> tuple[float, float]:
    """AdamW 的 betas（把配置里的二元组显式转成 float 二元组，避免 mypy 的类型漂移）。"""
    first, second = cfg.optim.betas
    return float(first), float(second)


def model_from_config(
    cfg: TrainConfig,
    grid: FieldGrid,
    *,
    seed: int = 0,
    initial_head_bias: float = 0.0,
) -> MaskedFieldModel:
    """按配置建模型（固定初始化种子；可选抬高累积强度偏置）。"""
    torch.manual_seed(seed)
    model = MaskedFieldModel(cfg.model.to_model_config(), grid)
    # 熵正则权重住在 optim（它是训练目标的一部分），但损失在模型内部计算 ⇒ 在这里注入。
    model.cell_entropy_weight = float(cfg.optim.cell_entropy_weight)
    if initial_head_bias:
        set_initial_head_bias(model, initial_head_bias)
    return model


def set_initial_head_bias(model: MaskedFieldModel, value: float) -> None:
    """把累积强度头的 bias 初始化到 `value`（G1 的相对判据需要首步远离最优）。

    Raises:
        AttributeError: 输出头结构不含 `cum_head`（换头之后必须同步这里的口径）。
    """
    head = getattr(model.head, "cum_head", None)
    if head is None:  # pragma: no cover - 结构性改动才会走到
        raise AttributeError("输出头没有 cum_head：initial_head_bias 的口径需要同步更新")
    with torch.no_grad():
        head.bias.fill_(float(value))


def autocast_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """精度字符串 -> autocast dtype；`None` = 不启用（CPU，或非 bf16 精度）。

    抽成纯函数是为了能在**没有 GPU 的默认 CI** 里断言这个决策（见
    `tests/unit/infra/test_precision.py`）——否则这条路径只有真机才走到。
    """
    if device.type != "cuda" or str(precision) not in {"bf16", "bf16-mixed"}:
        return None
    return torch.bfloat16


def autocast_context(precision: str, device: torch.device) -> AbstractContextManager[None]:
    """按 `optim.precision` 给出 autocast 上下文（plan 07 §9-36）。

    **为什么需要**：`optim.precision` 此前**只被声明、没有人读**——训练一直跑 fp32。
    8 GB 卡上实测（K=32、`t_window=192`）：bf16 把峰值显存 5.05 → 2.92 GiB（0.58x）、
    步时 0.550 → 0.269 s（0.49x），K 上限从 ≈31 抬到 ≈42-47。

    **只在 CUDA 上启用**：CPU 路径保持 fp32，于是默认 CI（CPU）的数值逐位不变。
    `fp16` 不在支持范围内——它需要 GradScaler，静默按 fp32 跑比假装支持更危险，
    因此 `validate_config` 会直接拒掉（fail-closed）。

    ⚠️ bf16 的**首步**要 1.4-3.0 s（一次性内核编译 / autotune），别把首步当稳态。
    """
    dtype = autocast_dtype(precision, device)
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_step_fn(
    model: nn.Module,
    batch: FieldBatch,
    optimizer: torch.optim.Optimizer,
    *,
    grad_clip_norm: float | None = None,
    chunks: int = 1,
    precision: str = "fp32",
) -> StepFn:
    """把「前向 + 反传 + 一步优化」包成 `sanity.StepFn`（返回标量 loss）。

    `chunks > 1` 时**分批前向/反传**（plan 07 §9-15 的内存墙）：门禁的 G3 需要
    足够多的样本（样本太少时打乱臂会直接背样本，plan 07 §9-12），而真实窗口的
    激活显存/内存随批大小线性增长 ⇒ 一次性前向会在 16 个样本上直接 OOM。

    等价性口径（**必须成立，否则分批会悄悄改掉门禁判据**）：

    - 训练/门禁损失是 `reduction="per_event"`（RFC-0037 R2）：整式除以**批级**除子
      `D = max(E_total, 1)`。分段前向时各段只见到自己的 `D_part`，直接累加会按
      `1/D_part` 加权 ≠ `1/D_full` ⇒ 本函数对每段 loss 乘**修正因子** `D_part/D_full`
      （恒等式：`part_sum/D_part × D_part/D_full = part_sum/D_full`）。修正后逐段
      `loss.backward()` 累加的梯度与标量与不分段**一致**（只差 float 求和顺序；
      旧 sum 口径时代实测 loss 相对差 2.3e-8、梯度最大绝对差 1.5e-5），返回的标量
      是全批 per_event loss（**不是**段均值）。
    - 对 `reduction="mean"` 的损失（或任何在批内重算统计量的损失）分批**不等价**——
      那种臂必须自己保证批内统计口径，本函数不替它决定。

    Args:
        model: 前向模块（`output.loss` 必须是标量）。
        batch: 全批；`chunks > 1` 时按样本维切段。
        optimizer: 优化器。
        grad_clip_norm: 梯度裁剪阈值（在全批梯度累加**之后**裁剪，与不分批一致）。
        chunks: 前向分段数（<= 1 或 >= B 时退化为一段）。
    """
    parts = batch.split_samples(chunks)
    amp = autocast_context(precision, batch.line_mask.device)
    # per_event 的分段修正（见 docstring）：loss_part × D_part/D_full == part_sum/D_full。
    full_norm = event_normalizer(batch)
    part_norms = [event_normalizer(part) for part in parts]

    def step() -> float:
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for part, part_norm in zip(parts, part_norms, strict=True):
            with amp:
                output = model(part)
            loss = output.loss
            if loss is None:  # pragma: no cover - forward(compute_loss=True) 保证非 None
                raise RuntimeError("前向没有返回 loss：门禁需要 compute_loss=True")
            if part_norm != full_norm:
                loss = loss * (part_norm / full_norm)
            loss.backward()
            total += float(loss.detach())
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        return total

    return step


def _ensure_posix_nofile_limit(target_soft: int = 131072) -> tuple[int, int] | None:
    """POSIX 容器下把 RLIMIT_NOFILE 软上限抬至 min(hard, target_soft)，防 DataLoader FD 耗尽。"""
    if os.name != "posix":
        return None
    import importlib

    try:
        resource = importlib.import_module("resource")
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        rlim_inf = int(getattr(resource, "RLIM_INFINITY", -1))
        desired = int(target_soft) if int(hard) == rlim_inf else min(int(hard), int(target_soft))
        if desired > int(soft):
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, int(hard)))
            logger.info(
                "已提升进程 RLIMIT_NOFILE 软上限：%d -> %d（硬上限 %d）",
                int(soft),
                desired,
                int(hard),
            )
            return desired, int(hard)
        return int(soft), int(hard)
    except (ImportError, OSError, ValueError) as exc:
        logger.warning("无法调整 RLIMIT_NOFILE（忽略）：%s", exc)
        return None


def _release_cuda() -> None:
    """把已释放的显存还给驱动（门禁装配的显存卫生，见 :func:`build_gate_inputs`）。

    为什么需要：8 GB 卡上「4 批 + 4 模型」同时在场会让分配器滑进 **Windows 共享内存**，
    同一个 G3 步从 **0.57 s 放大到 8.8 s（15×）**（2026-09-27 第五轮实测）。
    释放之后显存回到「3 模型 + 3 批」量级；CPU 上本函数是空操作。
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def constant_baseline_for(batch: FieldBatch) -> float:
    """G3 的常数基线：`λ = N/|Ω|` 的闭式泊松 NLL（**不是** λ ≡ 0）。

    RFC-0037 §2.3：模型臂经 forward 的 per_event 归一化，基线**同除一个除子**
    `D = max(E_total, 1)` ⇒ 判据不等式 `model <= (1-x)·baseline` 与归一化前逐位等价。
    """
    if batch.counts is None:
        raise ValueError("常数基线需要 batch.counts")
    n_events = float(batch.counts.to(dtype=torch.float32).sum())
    baseline = float(constant_baseline_nll(n_events, omega(batch.grid, n_lines=batch.n_lines())))
    return baseline / event_normalizer(batch)


#: 条件干预臂的名字（落进 `cond_*_delta`；§9-46 ③ 的三元组，逐字对应）
CONDITION_ARMS: tuple[str, ...] = ("audio_zero", "audio_perm", "track_zero")


def condition_contrasts(batch: FieldBatch, *, seed: int) -> list[tuple[str, FieldBatch]]:
    """条件干预三元组：**同批、同权重**的前向差分（plan 07 §9-46 ③）。

    为什么必须有它：TB 里此前的**全部**比较都是「条件在场 vs 条件在场」，因此
    「音频条件有没有被用上」在这个项目里从来没有过证据（§9-46 的结论）。三个臂分别是：

    - `audio_zero`：把音频特征置零（模型只能靠事件轨与遮盖几何）；
    - `audio_perm`：把音频**时间轴**置换（保留边缘分布、破坏时间对齐）——
      它比置零更狠：置零可以被「没有音频」这一分布外输入掩盖，置换则始终在分布内；
    - `track_zero`：把判定线事件轨置零（模型只能靠音频）。

    三者都是**同一批窗口**上的 `no_grad` 前向，Δ = NLL(干预) - NLL(基线)：
    Δ > 0 表示该条件**降低了**损失（被用上了）；Δ ≈ 0 表示模型没在看它。

    Note:
        置换只动**帧轴**（`dim=1`），τ 轴与目标一格不动 ⇒ 差分只反映条件的作用
        （秒/τ 换算不在此处实现，红线 7）。
    """
    from dataclasses import replace

    zero_audio = replace(batch, audio_emb=torch.zeros_like(batch.audio_emb))
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(int(batch.audio_emb.shape[1]), generator=generator)
    permuted = replace(batch, audio_emb=batch.audio_emb[:, order, :].contiguous())
    extended = None if batch.extended_tracks is None else torch.zeros_like(batch.extended_tracks)
    zero_tracks = replace(
        batch,
        line_tracks=torch.zeros_like(batch.line_tracks),
        extended_tracks=extended,
    )
    return list(zip(CONDITION_ARMS, (zero_audio, permuted, zero_tracks), strict=True))


def _aggregate_stratified_loss(
    per_win_losses: Sequence[torch.Tensor],
    per_win_events: Sequence[torch.Tensor],
) -> dict[str, float]:
    """跨多个累积微批汇总空窗/非空窗分层标量（与 `stratified_step_loss` 同口径）。"""
    if not per_win_losses:
        return {}
    all_pw = torch.cat(list(per_win_losses), dim=0)
    all_ev = torch.cat(list(per_win_events), dim=0)
    empty = all_ev <= 0.0
    windows = max(int(all_pw.numel()), 1)
    out: dict[str, float] = {
        "empty_share": float(empty.sum().item()) / windows,
        "nonempty_share": float((~empty).sum().item()) / windows,
    }
    if bool(empty.any()):
        out["loss_empty"] = float(all_pw[empty].mean().item())
    if bool((~empty).any()):
        out["loss_nonempty"] = float(all_pw[~empty].mean().item())
        out["loss_nonempty_per_event"] = float((all_pw[~empty] / all_ev[~empty]).mean().item())
    return out


def stratified_step_loss(
    output: FieldOutput,
    batch: FieldBatch,
    *,
    subdomain: bool = False,
) -> dict[str, float]:
    """把**一步的损失**分到「空窗 / 非空窗」两个总体（plan 07 §9-47 B2）。

    为什么这是**量具修复**而不是目标函数修改：loss 是双峰而不是一条曲线——
    43.8% 的空窗中位 **6.5e-4**、56.2% 的非空窗中位 **96**，差五个数量级，而空窗的
    loss **恒等于积分项** ∫λdV（§9-46 实测）。一个把两个总体混在一起的单步数字
    不携带趋势信息，`best.pt` 因此选中过 step 6234 那个 `events=0, K=1` 的空窗。

    本函数**只读**：它调用的是训练损失**本身**（`reduction="none"`，逐窗口求和后按桶取均值），
    不改变任何梯度路径（CLAUDE.md §3.1：`masked_poisson_loss` 的语义一个字都不许动）。
    空桶的键**不出现**（缺失 != 0）：`batch_size=1` 时每一步只有一支有值。

    Returns:
        形如 `{"loss_empty": ..., "empty_share": ...}` 的标量（键见 :data:`SCALAR_TAGS`）。
    """
    if batch.counts is None:
        return {}
    per_window = masked_poisson_loss(output, batch, reduction="none", subdomain=subdomain).sum(
        dim=1
    )
    events = batch.counts.to(dtype=torch.float32).sum(dim=(1, 2, 3, 4, 5))
    empty = events <= 0.0
    windows = max(int(batch.batch_size()), 1)
    out: dict[str, float] = {
        "empty_share": float(empty.sum().item()) / windows,
        "nonempty_share": float((~empty).sum().item()) / windows,
    }
    if bool(empty.any()):
        out["loss_empty"] = float(per_window[empty].mean().item())
    if bool((~empty).any()):
        out["loss_nonempty"] = float(per_window[~empty].mean().item())
        # RFC-0037 R3：非空窗的**每事件**归一损失（跨步直接可比，主趋势曲线）。
        out["loss_nonempty_per_event"] = float((per_window[~empty] / events[~empty]).mean().item())
    return out


def evaluate_val(
    model: nn.Module,
    val_source: ValBatchSource,
    *,
    device: torch.device,
    precision: str = "fp32",
    reweight: ReweightMode = "hidden",
    seed: int = 0,
    contrast: bool = True,
    subdomain: bool | None = None,
) -> tuple[dict[str, float], float | None]:
    """跑一遍固定验证集，返回 (落盘标量, `val/ratio`)。

    设计要求（每一条都对应 §9-47 的一条）：

    - **`model.eval()` + `torch.no_grad()`**（A/②）：`dropout=0.1` 必须关掉，否则同一批
      两次读数不同，「跨步可比」当场失效；结束后**无条件**恢复原来的 train/eval 状态。
    - **同一批、同一权重**（D）：模型臂与全部对照臂都在**同一批**上跑；对照臂只改
      **输入**（条件干预）或**标签**（遮盖内置换），不碰权重、不碰优化器。
    - **不在训练图上**：`no_grad` + `compute_loss=False` ⇒ 没有梯度、没有优化器状态改动，
      val 因此**不可能**变成训练信号（G-④）。
    - **不缓存张量**：批由 `val_source` 每次重放（同窗口、同遮盖种子 ⇒ 逐位一致），
      内存占用与训练同量级，不需要把 128 个窗口的场常驻在内存里。

    Returns:
        (标量字典, ratio)。ratio 为 None 表示本批没有可比的常数基线（例如全空窗）。
    """
    accumulator = ValAccumulator()
    use_sub = (
        bool(getattr(getattr(model, "config", None), "mask_lambda", False))
        if subdomain is None
        else bool(subdomain)
    )
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            from dataclasses import replace

            for raw in val_source.batches():
                batch = raw.to(device)
                # RFC-0051 R3 盲评纪律：主指标 val/ratio 与所有对照臂一律在 style_ratios=None 下评估
                blind_batch = (
                    batch if batch.style_ratios is None else replace(batch, style_ratios=None)
                )
                with autocast_context(precision, device):
                    output = model(blind_batch, compute_loss=False)
                readout = masked_readout(
                    blind_batch, output.lam, reweight=reweight, subdomain=use_sub
                )
                shuffled_nll: float | None = None
                if blind_batch.counts is not None and blind_batch.occlusion is not None:
                    # RFC-0037 R5：线内置换保持可见场 counts*~occlusion 逐位不变 ⇒ 复用 output.lam 等价省 1 整遍前向
                    shuffled = shuffle_counts_within_line(
                        blind_batch, seed=int(seed) + VAL_SHUFFLE_SEED_OFFSET
                    )
                    shuffled_nll = masked_nll(
                        shuffled, output.lam, reweight=reweight, subdomain=use_sub
                    )
                oracle_style_nll: float | None = None
                if (
                    contrast
                    and batch.style_ratios is not None
                    and bool(getattr(getattr(model, "config", None), "style_conditioning", False))
                ):
                    with autocast_context(precision, device):
                        oracle_output = model(batch, compute_loss=False)
                    oracle_style_nll = masked_nll(
                        batch, oracle_output.lam, reweight=reweight, subdomain=use_sub
                    )
                contrasts: dict[str, float] | None = None
                if contrast:
                    contrasts = {}
                    for name, perturbed in condition_contrasts(blind_batch, seed=int(seed)):
                        with autocast_context(precision, device):
                            perturbed_output = model(perturbed, compute_loss=False)
                        contrasts[name] = masked_nll(
                            perturbed, perturbed_output.lam, reweight=reweight, subdomain=use_sub
                        )
                full_lam = output.lam
                nll_full_const: float | None = None
                if (
                    bool(getattr(getattr(model, "config", None), "mask_lambda", False))
                    and blind_batch.occlusion is not None
                ):
                    tok_ones = torch.ones(
                        (
                            blind_batch.batch_size(),
                            blind_batch.n_lines(),
                            blind_batch.grid.t_bins,
                        ),
                        dtype=torch.bool,
                        device=blind_batch.line_mask.device,
                    )
                    all_occluded = replace(
                        blind_batch,
                        occlusion=tok_ones.unsqueeze(-1)
                        .unsqueeze(-1)
                        .unsqueeze(-1)
                        .expand(blind_batch.batch_field_shape()),
                        token_occlusion=tok_ones,
                    )
                    with autocast_context(precision, device):
                        full_output = model(all_occluded, compute_loss=False)
                    full_lam = full_output.lam
                    nll_full_const = constant_field_nll(
                        all_occluded, reweight=reweight, reduction="mean", subdomain=use_sub
                    )
                accumulator.add(
                    readout,
                    nll_shuffled=shuffled_nll,
                    nll_oracle_style=oracle_style_nll,
                    nll_full_event=full_event_nll(blind_batch, full_lam),
                    nll_full_constant=nll_full_const,
                    contrasts=contrasts,
                )
    finally:
        model.train(was_training)
    return accumulator.scalars(), accumulator.ratio


def build_gate_inputs(
    cfg: TrainConfig,
    source: BatchSource,
    *,
    seed: int | None = None,
    device: str | None = None,
) -> tuple[GateInputs, dict[str, float]]:
    """装配 G1-G4 的输入（各臂**同起点**：同一 seed 建模型）。

    Args:
        cfg: 训练配置。
        source: 批次来源。
        seed: 建模型的种子（默认取 `cfg.optim.seed`）。
        device: 门禁跑在哪个设备上（None = 保持在来源给的设备/CPU）。真实窗口在 CPU 上
            一步约 12 s（实测 d_model=256/6 层的真实批次），而判据需要 100 步 x 多臂
            ⇒ **不给设备就等于把门禁的时间预算拉到小时级**；GPU 可用时传 "cuda"。

    Returns:
        (inputs, stats)：stats 里是落盘用的诊断量（事件数 / 基线 / 帧数 / 时长）。
    """
    seed = cfg.optim.seed if seed is None else seed
    gates = cfg.gates
    target_device = None if device is None else torch.device(device)
    apply_vram_fraction_limit(cfg.optim.max_vram_fraction, target_device)

    def to_device(batch: FieldBatch) -> FieldBatch:
        return batch if target_device is None else batch.to(target_device)

    # 门禁批必须**非空**，且门禁始终走单 BPM 稠密 6D 张量口径（G3/G4/constant_baseline_for 依赖）。
    gate_source: BatchSource = source
    if isinstance(source, ManifestBatchSource) and (
        bool(source.cfg.data.fast_sparse_targets) or bool(source.cfg.data.multi_bpm_batch)
    ):
        gate_src_cfg = copy.deepcopy(source.cfg)
        gate_src_cfg.data.fast_sparse_targets = False
        gate_src_cfg.data.multi_bpm_batch = False
        gate_src_cfg.data.workers = 0
        gate_source = ManifestBatchSource(gate_src_cfg, split=source.split, seed=source.seed)
    min_events = max(0, int(gates.batch_min_events))
    g1_batch = to_device(gate_source.batch(masked=True, min_events=min_events))
    # G3 的样本数显式给足：样本太少时模型可以在预算内背下小批，基线对照失效
    g3_samples = max(1, int(gates.baseline_samples))
    # G3 的前向按样本维分段（plan 07 §9-15）：真实窗口上 samples=16 一次性前向会 OOM，
    # 分段后内存回到「一段样本」的量级，而梯度与 loss 与不分段一致（per_event 的
    # 分段修正见 `make_step_fn`）。
    g3_chunks = max(1, int(gates.baseline_chunks))
    # G3 的基线是**全事件**口径的闭式常数基线（`N·(1+log(|Ω|/N))`，plan 03 的 `constant_baseline_nll`），
    # 因此 G3 必须在**无遮盖**批上比：遮盖路径的 loss 是「只监督被遮盖事件 + 重标定 1/r」，
    # 与全事件基线不在同一测度上（§4.3 的配对纪律）。
    g3_batch = to_device(gate_source.batch(masked=False, samples=g3_samples, min_events=min_events))
    # RFC-0037 R4（原 P0）：门禁臂**固定 fp32**——bf16 下同臂重复运行噪声 2.8×
    # （RFC-0036 §2.3 实测），任何阈值化读数都不可解释；fp32 同进程逐位一致。
    # 训练本身仍用 cfg.optim.precision，不受影响。
    gate_precision = "fp32"

    # 门禁优化器的学习率**独立于训练 lr**：门禁的预算只有 steps 步，必须让模型
    # 真的收敛（否则 G3 停在初始点附近，基线判据失去意义）。
    gate_lr = cfg.optim.lr if gates.gate_optimizer_lr is None else float(gates.gate_optimizer_lr)

    def optimizer_for(model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            model.parameters(),
            lr=gate_lr,
            weight_decay=cfg.optim.weight_decay,
            betas=betas_of(cfg),
        )

    def build_model(grid: FieldGrid, *, model_seed: int, head_bias: float) -> MaskedFieldModel:
        model = model_from_config(cfg, grid, seed=model_seed, initial_head_bias=head_bias)
        return model if target_device is None else model.to(target_device)

    # ⚠️ G3 的预计算**先跑、且跑完立即释放**（本轮实测，2026-09-27 第五轮）：
    # 四个批 + 四个模型同时在场时，本机 8 GB 卡会滑进 **Windows 共享内存**
    # （`nvidia-smi` 实测 7.88 / 8.15 GB、功耗从 94 W 掉到 88 W），同一个 G3 步从
    # **0.57 s 放大到 8.8 s（15×）**，整轮门禁从分钟级变成小时级且迟迟不结束。
    # G3 是独立臂（它只要 `model_loss` / 基线 / 帧数 / 时长这四个标量），因此没有理由
    # 和 G1 的模型共处；释放后 G1 的显存回到「一个模型 + 一个批」的量级。
    # 门禁是**分钟级静默**的（此前整轮跑完才写第一行日志）⇒ 外部无法区分「慢」与「卡死」。
    # 批的形状（尤其是 K）**就是**门禁耗时的决定量：步时 ∝ (K·T)²，G3 还要 ×16 段。
    logger.info(
        "门禁批：G1 K=%d samples=%d events=%.0f｜G3 K=%d samples=%d events=%.0f；"
        "chunks=%d gate_precision=%s（训练=%s）",
        g1_batch.n_lines(),
        g1_batch.batch_size(),
        event_total(g1_batch),
        g3_batch.n_lines(),
        g3_batch.batch_size(),
        event_total(g3_batch),
        g3_chunks,
        gate_precision,
        cfg.optim.precision,
    )
    g3_model = build_model(
        g3_batch.grid, model_seed=seed + 1, head_bias=gates.contrast_initial_head_bias
    )
    g3_step = make_step_fn(
        g3_model,
        g3_batch,
        optimizer_for(g3_model),
        grad_clip_norm=cfg.optim.grad_clip_norm,
        chunks=g3_chunks,
        precision=gate_precision,
    )
    logger.info(
        "门禁 G3 预计算开始：%d 步 x %d 段（K=%d）——这一项在正常 K 下就要十几分钟",
        max(1, gates.baseline_steps),
        g3_chunks,
        g3_batch.n_lines(),
    )
    model_loss = g3_step()
    for _ in range(max(1, gates.baseline_steps) - 1):
        model_loss = g3_step()
    logger.info("门禁 G3 预计算完成：model_loss=%.4f", model_loss)
    g3_events = event_total(g3_batch)
    g3_lines = float(g3_batch.n_lines())
    g3_samples_used = float(g3_batch.batch_size())
    baseline_loss = constant_baseline_for(g3_batch)
    frames = int(g3_batch.audio_emb.shape[1])
    duration = float(g3_batch.grid.total_seconds)
    del g3_step, g3_model, g3_batch
    _release_cuda()

    # ⚠️ 抬高初值只服务 G1 的**相对**判据；G3 是基线口径，必须从模型的自然初始化
    # 出发（否则它在预算内先花掉一半步数去压一个人为抬高的、与任务无关的积分项）。
    # 见 `GatesConfig.contrast_initial_head_bias` 的实测依据。
    g1_model = build_model(g1_batch.grid, model_seed=seed, head_bias=gates.initial_head_bias)

    inputs = GateInputs(
        step_fn_real=make_step_fn(
            g1_model,
            g1_batch,
            optimizer_for(g1_model),
            grad_clip_norm=cfg.optim.grad_clip_norm,
            precision=gate_precision,
        ),
        model_loss=float(model_loss),
        baseline_loss=float(baseline_loss),
        frames=frames,
        duration_s=duration,
        frame_rate=float(g1_batch.frame_rate),
    )
    stats = {
        "g1_events": event_total(g1_batch),
        "g1_lines": float(g1_batch.n_lines()),
        "g1_samples": float(g1_batch.batch_size()),
        "g3_events": g3_events,
        "g3_lines": g3_lines,
        "g3_samples": g3_samples_used,
        "g3_chunks": float(g3_chunks),
        "gate_min_batch_events": float(min_events),
        # global 层的自注意力长度 L = K * T：成本 ∝ L^2（每样本独立，但 L^2 缓冲区随
        # 分段内样本数线性叠加）。（2026-09-27 第四轮实测：这是真实门禁墙钟的量级来源。）
        "gate_optimizer_lr": float(gate_lr),
        "g1_initial_head_bias": float(gates.initial_head_bias),
        "contrast_initial_head_bias": float(gates.contrast_initial_head_bias),
        # RFC-0037 R4：门禁臂精度固定 fp32（bf16 重复噪声 2.8×，读数不可解释）。
        "gate_precision": 32.0,
        "field_t_bins": float(g1_batch.grid.t_bins),
        "g3_baseline_loss": float(inputs.baseline_loss),
        "g3_model_loss": float(inputs.model_loss),
        "audio_frames": float(frames),
        "duration_s": duration,
    }
    return inputs, stats


@dataclass(slots=True)
class TrainReport:
    """一次训练的摘要（落 `metrics.json` 与文本日志）。"""

    steps: int
    first_loss: float
    last_loss: float
    best_loss: float
    loss_history: list[tuple[int, float]] = field(default_factory=list)
    checkpoints: list[str] = field(default_factory=list)
    data_source: str = ""
    #: 续训起点（checkpoint 路径与已完成步数）；None = 从头训练。
    resumed_from: str | None = None
    resumed_step: int = 0
    resumed_best_ratio: float | None = None
    resumed_best_ratio_step: int = 0
    resumed_best_blind_ratio: float | None = None
    resumed_best_blind_ratio_step: int = 0

    def to_metrics(self) -> dict[str, Any]:
        """metrics.json 的载荷（**不含**权重；plan 07 §3.2）。"""
        return {
            "steps": self.steps,
            "first_loss": self.first_loss,
            "last_loss": self.last_loss,
            "best_loss": self.best_loss,
            "checkpoints": list(self.checkpoints),
            "data_source": self.data_source,
            "resumed_from": self.resumed_from,
            "resumed_step": self.resumed_step,
            "loss_history": [[step, loss] for step, loss in self.loss_history],
        }

    def format(self) -> str:
        """人类可读摘要（贴训练日志用）。"""
        return (
            f"训练摘要：steps={self.steps}，loss {self.first_loss:.6f} -> {self.last_loss:.6f}"
            f"（best {self.best_loss:.6f}），checkpoints={self.checkpoints or '无'}"
        )


def write_scalars(log_dir: Path, history: Sequence[tuple[int, float]]) -> bool:
    """写 TB 标量 `train/loss`（tensorboard 缺失时只告警，不影响训练结论）。"""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        logger.warning("tensorboard 不可用：train/* 标量未写入")
        return False
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    try:
        for step, value in history:
            writer.add_scalar("train/loss", float(value), int(step))
    finally:
        writer.close()
    return True


class ScalarWriter(Protocol):
    """TB SummaryWriter 的最小接口（不在签名里写 Any：ANN401）。"""

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        """写一个标量。"""
        ...

    def flush(self) -> None:
        """把缓冲刷到磁盘（长跑期间人力监控靠它看到最新点）。"""
        ...

    def close(self) -> None:
        """收尾。"""
        ...


def _peak_vram_gib() -> float:
    """当前进程在 CUDA 上的峰值已分配显存（GiB）；CPU 上恒为 0。

    为什么必须进 TB：8 GB 卡上「显存贴顶 ⇒ 驱动滑进共享内存 ⇒ 步时放大一个量级」是
    静默的（利用率仍 100%），唯一的前兆就是这条曲线与 power.draw。
    """
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / 2**30


def vram_reserved_gib() -> float:
    """分配器当前**保留**量（GiB）；CPU 上恒为 0。

    与 `_peak_vram_gib`（峰值已分配）一起读才看得出事故机制（plan 07 §9-57）：
    保留量 ≫ 已分配量 = 一堆**空闲但仍占着驱动显存**的块。
    """
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_reserved()) / 2**30


def maintain_vram_hygiene(threshold_gib: float) -> bool:
    """保留量 − 已分配量超过阈值时把缓存还给驱动（plan 07 §9-57）。

    动机：一次 K≈128 的大批把分配器峰值保留量顶到 ~5.2 GiB 且**长期不释放**，驱动侧总量
    因此停在 ~7.86/8.15 GiB；下一次大分配无处可放 ⇒ Windows 静默回退共享显存，功耗从
    ~102 W 塌到 ~31 W、步时放大一个量级以上（2026-09-28 实测 step 951 卡死）。
    只回收「远超真实需求」的那部分（默认 1 GiB 阈值），正常步不付重分配代价。

    Returns:
        是否真的调用了 `torch.cuda.empty_cache()`。
    """
    if threshold_gib <= 0.0 or not torch.cuda.is_available():
        return False
    gap = float(torch.cuda.memory_reserved()) - float(torch.cuda.memory_allocated())
    if gap > threshold_gib * 2**30:
        torch.cuda.empty_cache()
        return True
    return False


def apply_vram_fraction_limit(
    max_fraction: float | None,
    device: torch.device | None,
) -> bool:
    """对 CUDA 设备设置单进程物理显存占比硬上限，防止 Windows WDDM 滑入共享内存触发 TDR。"""
    if max_fraction is None or device is None or device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    device_index = torch.cuda.current_device() if device.index is None else int(device.index)
    torch.cuda.set_per_process_memory_fraction(float(max_fraction), device_index)
    return True


def _append_history(path: Path, rows: Sequence[Mapping[str, float]]) -> None:
    """把标量行追加进 logs/loss_history.jsonl（追加，因此续训后仍是同一条曲线）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def open_scalar_writer(log_dir: Path) -> ScalarWriter | None:
    """打开 TB SummaryWriter；tensorboard 缺失时返回 None 并告警（不改变训练结论）。

    权威记录仍是 gates.txt / metrics.json；TB 只服务人力在线监控。
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        logger.warning("tensorboard 不可用：TB 标量不写（loss_history.jsonl 仍有完整曲线）")
        return None
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer: ScalarWriter = SummaryWriter(log_dir=str(log_dir))
    return writer


def run_e2e_step(
    model: MaskedFieldModel,
    cfg: TrainConfig,
    *,
    step: int,
    device: torch.device,
) -> dict[str, float]:
    """跑一次端到端产物并返回**落盘标量**；失败只告警，绝不打断训练（RFC-0039 R3）。

    为什么异常要在这里收住：R3 明文「不产生 PASS/FAIL、不阻塞训练、不参与选权重」。
    一个「人工审阅件」把长跑打断，是把观测手段变成了失败源——那正好与它的定位相反。
    代价是失败必须**可见**：`e2e_failed=1` 进 jsonl/TB，且异常走 `logger.exception`。
    """
    from beatmorph.infra.e2e import run_e2e

    started = time.perf_counter()
    try:
        result = run_e2e(model, cfg, step=step, device=device, directory=cfg.run.e2e_dir)
    except Exception:  # 见 docstring：R3 的失败不得影响训练（涵盖缺资产 / OOM / 任何解码错误）
        logger.exception("e2e 产物失败（step=%d）：R3 不是门禁，训练继续", step)
        return {"e2e_failed": 1.0, "e2e_time_s": time.perf_counter() - started}
    return {
        "e2e_failed": 0.0,
        "e2e_notes": float(len(result.chart.notes)),
        "e2e_legal": 1.0 if result.is_legal else 0.0,
        "e2e_windows": float(result.n_windows),
        "e2e_time_s": time.perf_counter() - started,
    }


def write_val_composition(
    artifacts: RunArtifacts,
    selection: ValSelection,
    scalars: Mapping[str, float],
    *,
    step: int,
    split: str,
) -> Path:
    """把 val 集合的构成落盘（RFC-0039 R2：**构成必须落盘并打进日志**）。

    文件是 `logs/val_composition.json`，每次 val **覆盖同一份**（内容很小）。它分两半：

    - `selection`：看的是哪些窗口、怎么选的、集合指纹（**纯函数产物**，跨步不该变）；
    - `measured`：这一轮 val 的实测读数（与同一步 jsonl 行的 `val_*` 同源）。

    两半放在一起才有用：只记选择看不出读数，只记读数看不出「换没换总体」——
    而 R2 生效后历史 `val/ratio` **整体换总体、不再可比**，那件事必须留下痕迹。
    """
    payload = {
        "step": int(step),
        "split": split,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selection": selection.as_dict(),
        "measured": {key: float(value) for key, value in sorted(scalars.items())},
    }
    path = artifacts.logs / VAL_COMPOSITION_FILENAME
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _flush_scalars(
    writer: ScalarWriter | None,
    history_path: Path,
    rows: Sequence[Mapping[str, float]],
) -> None:
    """把一批标量同时写进 jsonl（权威、健康检查脚本读它）与 TB（人力在线监控）。"""
    _append_history(history_path, rows)
    if writer is None:
        return
    for row in rows:
        step = int(row["step"])
        writer.add_scalar("train/loss", float(row["loss"]), step)
        writer.add_scalar("train/step_time_s", float(row["step_time_s"]), step)
        # 步时拆分（plan 07 §9-42）：data_share 连续攀升 = GPU 在等数据，
        # 这比「吞吐掉下来」早得多地可见。
        if "data_time_s" in row and "compute_time_s" in row:
            data_s = float(row["data_time_s"])
            compute_s = float(row["compute_time_s"])
            writer.add_scalar("train/data_time_s", data_s, step)
            writer.add_scalar("train/compute_time_s", compute_s, step)
            span = data_s + compute_s
            if span > 0.0:
                writer.add_scalar("perf/data_share", data_s / span, step)
        writer.add_scalar("train/lr", float(row["lr"]), step)
        grad = float(row["grad_norm"])
        if math.isfinite(grad):
            writer.add_scalar("train/grad_norm", grad, step)
        # val / 分层 / 条件对照（plan 07 §9-47 A–D、§9-46）：名字只在 SCALAR_TAGS 里写一次。
        # 非有限的读数（例如 λ ≡ 0 处的全事件 NLL = +∞，那是契约行为）只留在 jsonl 里，
        # 不进 TB——图上的 ±inf 会把整条曲线压平，而 jsonl 才是权威记录。
        for key, tag in SCALAR_TAGS.items():
            if key not in row:
                continue
            value = float(row[key])
            if math.isfinite(value):
                writer.add_scalar(tag, value, step)
        writer.add_scalar("sys/peak_vram_gib", float(row["peak_vram_gib"]), step)
        # 分配器保留量（§9-57）：峰值与保留量之间的差就是「空闲占位」——事故的直接机制。
        if "vram_reserved_gib" in row:
            writer.add_scalar("sys/vram_reserved_gib", float(row["vram_reserved_gib"]), step)
        # 数据覆盖（plan 07 §9-38）：没有这三条曲线，「采样器饱和」这类静默失效看不见。
        if "windows_total" in row and float(row["windows_total"]) > 0.0:
            writer.add_scalar("coverage/epoch", float(row["epoch"]), step)
            writer.add_scalar(
                "coverage/windows_seen",
                float(row["windows_seen"]) / float(row["windows_total"]),
                step,
            )
            if float(row["charts_total"]) > 0.0:
                writer.add_scalar(
                    "coverage/charts_seen",
                    float(row["charts_seen"]) / float(row["charts_total"]),
                    step,
                )
    writer.flush()


def _apply_resume(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    *,
    data_rev: str,
    resume_from: Path,
    report: TrainReport,
    ema: _ModelEMA | None = None,
) -> tuple[int, bool]:
    """把 checkpoint 的状态装回模型与优化器，返回 `(下一步步号, 是否含优化器状态)`。

    载入经 load_checkpoint 逐项校验（配置指纹 / 门禁全绿 / data_rev），不一致即抛——
    宁可重跑，也不用「环境已变」的实验续训出不可信结论。
    """
    loaded = load_checkpoint(
        Path(resume_from),
        cfg=cfg,
        data_rev=data_rev,
        require_gates_green=cfg.gates.required,
    )
    model.load_state_dict(dict(loaded.model_state))
    has_opt_state = loaded.optimizer_state is not None
    if loaded.optimizer_state is not None:
        try:
            optimizer.load_state_dict(dict(loaded.optimizer_state))
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"优化器状态无法恢复（{exc}）：拒绝从半个状态续训") from exc
    else:
        logger.info(
            "续训起点 %s 不含 optimizer_state（如 best.pt 仅权重快照）：启用 %d 步线性 lr 再预热",
            resume_from,
            _WEIGHTS_ONLY_REWARMUP_STEPS,
        )
    if ema is not None:
        raw_ema = loaded.extra.get("ema_state")
        if isinstance(raw_ema, Mapping):
            ema.load_state_dict(raw_ema)
            logger.info("续训已恢复 EMA 状态（num_updates=%d，decay=%.5f）", ema.num_updates, ema.decay)
        else:
            ema.reset_from_model()
            logger.info("续训起点不含 ema_state：已以当前恢复权重重置 EMA 影子副本")
    report.resumed_from = str(resume_from)
    report.resumed_step = loaded.meta.step
    raw_best_ratio = loaded.extra.get("best_ratio")
    if isinstance(raw_best_ratio, int | float) and math.isfinite(float(raw_best_ratio)):
        report.resumed_best_ratio = float(raw_best_ratio)
        raw_best_step = loaded.extra.get("best_ratio_step", 0)
        report.resumed_best_ratio_step = (
            int(raw_best_step) if isinstance(raw_best_step, int | float) else 0
        )
    raw_best_blind = loaded.extra.get("best_blind_ratio")
    if isinstance(raw_best_blind, int | float) and math.isfinite(float(raw_best_blind)):
        report.resumed_best_blind_ratio = float(raw_best_blind)
        raw_best_blind_step = loaded.extra.get("best_blind_ratio_step", 0)
        report.resumed_best_blind_ratio_step = (
            int(raw_best_blind_step) if isinstance(raw_best_blind_step, int | float) else 0
        )
    start_step = loaded.meta.step + 1
    logger.info(
        "续训：%s 已完成 %d 步，从第 %d 步跑到 %d",
        resume_from,
        loaded.meta.step,
        start_step,
        cfg.optim.max_steps,
    )
    return start_step, has_opt_state


def _save_best(
    artifacts: RunArtifacts,
    cfg: TrainConfig,
    model: nn.Module,
    *,
    step: int,
    data_rev: str,
    gates_green: bool,
    reason: str,
    extra: Mapping[str, Any] | None = None,
    filename: str = BEST_CHECKPOINT_NAME,
) -> Path:
    """刷新最优快照（默认 `best.pt`，也可为 `best_blind.pt`；判据由调用方给出）。

    判据的两种口径（plan 07 §9-47 A8，这是本轮的**核心修复**）：

    - **有 val**：按 `val/ratio` 选 `best.pt`，按 `val/blind_ratio` 选 `best_blind.pt`（RFC-0056）。
      旧的「按训练损失选」在本项目里等于「按谁抽到最空的窗来选模型」——实测选中的是 step 6234 那个
      `events=0, K=1` 的空窗（§9-46）。
    - **无 val**（val_every=0 / 合成来源）：沿用训练损失口径（向后兼容的旧行为，
      并在日志里**明说**它不作为模型选择依据）。

    最优快照的写盘时刻是**测出更优判据的那一步**（不随 `run.save_every`）：
    否则「最优」会落在两个存盘点的中间，而权重只存在于其中一个点上。
    """
    path = save_checkpoint(
        artifacts.checkpoints / filename,
        model=model,
        cfg=cfg,
        step=step,
        data_rev=data_rev,
        git_rev=git_rev(artifacts.root),
        gates_green=gates_green,
        extra=extra,
    )
    logger.info("最优快照 %s @step %d（%s）", filename, step, reason)
    return path


def _save_step(
    artifacts: RunArtifacts,
    cfg: TrainConfig,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    data_rev: str,
    gates_green: bool,
    report: TrainReport,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """存一个步级 checkpoint（**先写后删**），然后旋转旧文件。

    最优快照 `best.pt` / `best_blind.pt` 不在这里写：它们的判据在 val 步上（`_save_best`），
    旋转仍将二者列为 `keep_paths`（**永不删**）。
    """
    path = save_checkpoint(
        artifacts.checkpoints / f"step-{step:07d}.pt",
        model=model,
        cfg=cfg,
        step=step,
        data_rev=data_rev,
        git_rev=git_rev(artifacts.root),
        gates_green=gates_green,
        optimizer=optimizer,
        extra=extra,
    )
    report.checkpoints.append(path.name)
    best_path = artifacts.checkpoints / BEST_CHECKPOINT_NAME
    best_blind_path = artifacts.checkpoints / BEST_BLIND_CHECKPOINT_NAME
    rotate_checkpoints(
        artifacts.root,
        keep_last=cfg.run.keep_last,
        keep_paths=[best_path, best_blind_path],
    )
    logger.info("checkpoint @step %d -> %s", step, path.name)
    return path


def _resolve_val_source(
    cfg: TrainConfig,
    source: BatchSource,
    val_source: ValBatchSource | None,
) -> ValBatchSource | None:
    """决定这次训练用哪个验证集（None = 不跑 val）。

    三种情形，且**没有静默降级**：

    1. 显式给了 `val_source`（测试与将来的消融臂）：直接用；
    2. 没给、且训练来源是真实清单：按 `data.split_val` 与 `optim.seed` 构造
       :class:`ManifestValSource`——**留出集**必须是另一份 split（§9-47 A1）；
    3. 没给、且来源是合成（`SmokeBatchSource`）：**打警告并跳过**，因为合成来源没有
       「留出集」这回事（拿合成批当 val 只会把「同一批被反复评估」伪装成验证）。
       `val_every=0` 是显式关闭，不打警告。
    """
    if val_source is not None:
        return val_source
    if int(cfg.optim.val_every) <= 0:
        return None
    if isinstance(source, ManifestBatchSource):
        return ManifestValSource(cfg, seed=int(cfg.optim.seed))
    logger.warning(
        "optim.val_every=%d 但训练来源不是真实清单（%s）：跳过 val。"
        "合成批没有留出集，把它当 val 只是把同一批数据反复评估了一遍",
        cfg.optim.val_every,
        type(source).__name__,
    )
    return None


def _scheduled_lr(step: int, optim: OptimConfig) -> float:
    """按 step（1 起）计算线性 warmup + 可选 cosine 衰减学习率（纯函数，支持精确续训）。"""
    base_lr = float(optim.lr)
    warmup = max(0, int(optim.warmup_steps))
    if warmup > 0 and step <= warmup:
        return base_lr * (float(step) / float(warmup))
    if optim.lr_schedule == "cosine":
        total = max(int(optim.max_steps), warmup + 1)
        progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
        min_ratio = float(optim.min_lr_ratio)
        decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (min_ratio + (1.0 - min_ratio) * decay)
    return base_lr


#: RFC-0056 音频投影独立权衰参数名片段（阻断高维 MERT 瞬态/帧特征记忆化）。
_AUDIO_WEIGHT_DECAY_TOKENS: tuple[str, ...] = (
    "audio_proj",
    "audio_trans_proj",
    "audio_trans_head_proj",
    "head.cum_audio_proj",
)


class _ModelEMA:
    """fp32 权重指数移动平均（RFC-0056）：低开销 GPU 影子副本，支持无损 swap 评估与断点续训。"""

    def __init__(self, model: nn.Module, *, decay: float) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self._named_params: list[tuple[str, nn.Parameter]] = [
            (name, param)
            for name, param in model.named_parameters()
            if param.requires_grad and param.is_floating_point()
        ]
        self._shadow_list: list[torch.Tensor] = [
            param.detach().float().clone() for _, param in self._named_params
        ]
        self._param_list: list[nn.Parameter] = [param for _, param in self._named_params]
        self._shadow_by_name: dict[str, torch.Tensor] = {
            name: shadow
            for (name, _), shadow in zip(self._named_params, self._shadow_list, strict=True)
        }
        self._same_fp32: bool = bool(self._param_list) and all(
            p.dtype == torch.float32 and p.device == self._shadow_list[0].device
            for p in self._param_list
        )

    def reset_from_model(self) -> None:
        """用当前模型权重重置影子副本（续训起点无 ema_state 时使用）。"""
        self.num_updates = 0
        with torch.no_grad():
            for param, shadow in zip(self._param_list, self._shadow_list, strict=True):
                shadow.copy_(param.detach().float())

    def update(self) -> None:
        """每步优化更新后推进一次 EMA（带早期 warmup 阻尼）。"""
        self.num_updates += 1
        eff_d = min(self.decay, (1.0 + float(self.num_updates)) / (10.0 + float(self.num_updates)))
        with torch.no_grad():
            if self._same_fp32 and self._shadow_list:
                try:
                    torch._foreach_mul_(self._shadow_list, eff_d)
                    torch._foreach_add_(
                        self._shadow_list,
                        [p.detach() for p in self._param_list],
                        alpha=1.0 - eff_d,
                    )
                    return
                except (RuntimeError, AttributeError):
                    pass
            for param, shadow in zip(self._param_list, self._shadow_list, strict=True):
                shadow.mul_(eff_d).add_(param.detach().float(), alpha=1.0 - eff_d)

    @contextmanager
    def apply_to(self) -> Iterator[None]:
        """临时将 EMA 影子权重原地载入模型用于 val / e2e / 保存 best，退出时精确恢复原权重。"""
        backups = [param.detach().clone() for param in self._param_list]
        try:
            with torch.no_grad():
                for param, shadow in zip(self._param_list, self._shadow_list, strict=True):
                    param.data.copy_(shadow.to(device=param.device, dtype=param.dtype))
            yield
        finally:
            with torch.no_grad():
                for param, backup in zip(self._param_list, backups, strict=True):
                    param.data.copy_(backup)

    def state_dict(self) -> dict[str, Any]:
        """序列化为 `weights_only=True` 安全的 CPU 字典。"""
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {
                name: tensor.detach().cpu() for name, tensor in self._shadow_by_name.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """从 checkpoint 恢复影子权重与更新计数。"""
        raw_updates = state.get("num_updates", 0)
        self.num_updates = int(raw_updates) if isinstance(raw_updates, int | float) else 0
        raw_shadow = state.get("shadow")
        if not isinstance(raw_shadow, Mapping):
            self.reset_from_model()
            return
        with torch.no_grad():
            for name, shadow in self._shadow_by_name.items():
                saved = raw_shadow.get(name)
                if isinstance(saved, torch.Tensor) and saved.shape == shadow.shape:
                    shadow.copy_(saved.to(device=shadow.device, dtype=torch.float32))


def _no_weight_decay_param(name: str, param: nn.Parameter) -> bool:
    if param.ndim <= 1 or name.endswith(".bias"):
        return True
    lowered = name.lower()
    return any(
        tok in lowered
        for tok in (
            "norm",
            "embedding",
            "tau_bias",
            "cell_tau_bias",
            "null_track_token",
            "_gate",
            "alibi",
            "line_blind_suppress",
        )
    )


def _is_audio_weight_decay_param(name: str) -> bool:
    return any(tok in name for tok in _AUDIO_WEIGHT_DECAY_TOKENS)


def _make_adamw(
    params: Sequence[nn.Parameter] | Sequence[dict[str, Any]],
    cfg: TrainConfig,
    *,
    weight_decay: float | None = None,
    use_fused: bool,
) -> torch.optim.AdamW:
    kwargs: dict[str, Any] = {"lr": cfg.optim.lr, "betas": betas_of(cfg)}
    if weight_decay is not None:
        kwargs["weight_decay"] = weight_decay
    if use_fused:
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def _matches_any_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return bool(prefixes) and any(name.startswith(prefix) for prefix in prefixes)


class _L2SPAnchor:
    """解耦 L2-SP 权重锚定（RFC-0057 v2 / Li et al., ICML 2018）：将参数弹性拉向热启动锚点 `W_0`。

    每步在 `optimizer.step()` 之后执行 `param ← (1 - α) * param + α * W_0`（`α = min(0.5, lr_g * λ_sp)`），
    采用 `torch._foreach_lerp_` 融合内核，零额外反向图、零临时显存、耗时 `< 0.1 ms/step`。
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        anchor_state: Mapping[str, torch.Tensor],
        base_weight: float,
        high_prefixes: tuple[str, ...],
        high_weight: float,
        high_lr_scale: float,
    ) -> None:
        self.base_weight = float(base_weight)
        self.high_weight = float(high_weight)
        self.high_lr_scale = float(high_lr_scale)
        self._base_params: list[torch.Tensor] = []
        self._base_anchors: list[torch.Tensor] = []
        self._high_params: list[torch.Tensor] = []
        self._high_anchors: list[torch.Tensor] = []
        for name, param in model.named_parameters():
            if not param.requires_grad or not param.is_floating_point():
                continue
            ref = anchor_state.get(name)
            if ref is None or ref.shape != param.shape:
                continue
            is_high = _matches_any_prefix(name, high_prefixes)
            lam = self.high_weight if is_high else self.base_weight
            if lam <= 0.0:
                continue
            cloned = ref.detach().to(device=param.device, dtype=param.dtype).clone()
            if is_high:
                self._high_params.append(param)
                self._high_anchors.append(cloned)
            else:
                self._base_params.append(param)
                self._base_anchors.append(cloned)

    @property
    def active(self) -> bool:
        return bool(self._base_params or self._high_params)

    @property
    def summary(self) -> str:
        base_m = sum(p.numel() for p in self._base_params) / 1e6
        high_m = sum(p.numel() for p in self._high_params) / 1e6
        return (
            f"base={base_m:.2f}M (λ={self.base_weight:g}), "
            f"high={high_m:.2f}M (λ={self.high_weight:g}, lr×{self.high_lr_scale:g})"
        )

    @torch.no_grad()
    def step(self, current_lr: float) -> None:
        if self._base_params and self.base_weight > 0.0:
            alpha_base = min(0.5, float(current_lr) * self.base_weight)
            if alpha_base > 0.0:
                torch._foreach_lerp_(self._base_params, self._base_anchors, alpha_base)
        if self._high_params and self.high_weight > 0.0:
            alpha_high = min(0.5, float(current_lr) * self.high_lr_scale * self.high_weight)
            if alpha_high > 0.0:
                torch._foreach_lerp_(self._high_params, self._high_anchors, alpha_high)


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """构造 AdamW；支持 `decouple_norm_wd`、`audio_weight_decay` 与分层 `anchor_high_lr_scale`。"""
    wd = float(cfg.optim.weight_decay)
    audio_wd_raw = cfg.optim.audio_weight_decay
    audio_wd = None if audio_wd_raw is None else float(audio_wd_raw)
    high_prefixes = tuple(cfg.optim.anchor_high_prefixes)
    high_lr_scale = float(cfg.optim.anchor_high_lr_scale)
    high_l2sp_active = bool(high_prefixes) and float(cfg.optim.anchor_high_l2_weight) > 0.0
    use_split_lr = bool(high_prefixes) and (high_lr_scale < 1.0 or high_l2sp_active)

    trainable = [p for p in model.parameters() if p.requires_grad]
    use_fused = bool(trainable) and all(p.is_cuda for p in trainable)
    if (
        (not use_split_lr
        and (not cfg.optim.decouple_norm_wd and audio_wd is None))
        or (not use_split_lr and wd <= 0.0 and (audio_wd is None or audio_wd <= 0.0))
    ):
        return _make_adamw(trainable, cfg, weight_decay=wd, use_fused=use_fused)

    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_high = _matches_any_prefix(name, high_prefixes)
        lr_scale = high_lr_scale if is_high else 1.0
        if is_high and high_l2sp_active:
            # 高锚定层由 L2-SP 负责拉向 W_0，不再向 0 施压（Li et al., ICML 2018）
            p_wd = 0.0
        elif cfg.optim.decouple_norm_wd and _no_weight_decay_param(name, param):
            p_wd = 0.0
        elif audio_wd is not None and _is_audio_weight_decay_param(name):
            p_wd = audio_wd
        else:
            p_wd = wd
        buckets.setdefault((p_wd, lr_scale), []).append(param)

    groups: list[dict[str, Any]] = [
        {"params": params, "weight_decay": p_wd, "lr_scale": lr_scale}
        for (p_wd, lr_scale), params in buckets.items()
        if params
    ]
    return _make_adamw(groups, cfg, use_fused=use_fused)


@dataclass(frozen=True, slots=True)
class _GradNormMasks:
    params: tuple[nn.Parameter, ...]
    trunk: torch.Tensor
    head: torch.Tensor
    layer0: torch.Tensor
    last_layer: torch.Tensor


def _build_grad_norm_masks(model: nn.Module) -> _GradNormMasks:
    layers_obj = getattr(model, "layers", None)
    n_layers = len(layers_obj) if isinstance(layers_obj, Sized) else 0
    last_prefix = f"layers.{n_layers - 1}." if n_layers > 0 else ""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    dev = named[0][1].device if named else torch.device("cpu")
    head = torch.tensor([n.startswith("head.") for n, _ in named], dtype=torch.bool, device=dev)
    return _GradNormMasks(
        params=tuple(p for _, p in named),
        trunk=~head,
        head=head,
        layer0=torch.tensor(
            [n_layers > 0 and n.startswith("layers.0.") for n, _ in named],
            dtype=torch.bool,
            device=dev,
        ),
        last_layer=torch.tensor(
            [n_layers > 0 and n.startswith(last_prefix) for n, _ in named],
            dtype=torch.bool,
            device=dev,
        ),
    )


def _component_grad_norms(model: nn.Module) -> tuple[float, float, float]:
    """返回裁剪前 `(trunk_norm, head_norm, layer0_to_last_ratio)`（设备端单遍聚合）。"""
    masks = _build_grad_norm_masks(model)
    _, trunk_norm, head_norm, l0_to_last = _clip_and_component_grad_norms(
        model, masks, max_norm=None
    )
    return trunk_norm, head_norm, l0_to_last


def _clip_and_component_grad_norms(
    model: nn.Module,
    masks: _GradNormMasks,
    *,
    max_norm: float | None,
) -> tuple[float, float, float, float]:
    """单遍计算 `(grad_norm, trunk, head, layer0_to_last)` 并按需就地裁剪全部梯度。"""
    params = masks.params
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return (0.0 if max_norm is not None else float("nan")), 0.0, 0.0, 0.0
    if len(grads) == len(params):
        norms_v = torch.stack(torch._foreach_norm(grads, 2.0)).float()
        total_t = torch.linalg.vector_norm(norms_v, 2.0)
        sq = norms_v.square()
        vals = (
            torch.stack(
                [
                    total_t,
                    (sq * masks.trunk).sum(),
                    (sq * masks.head).sum(),
                    (sq * masks.layer0).sum(),
                    (sq * masks.last_layer).sum(),
                ]
            )
            .cpu()
            .tolist()
        )
        total_norm = float(vals[0])
        trunk_norm = (
            math.sqrt(max(0.0, float(vals[1]))) if math.isfinite(vals[1]) else float(vals[1])
        )
        head_norm = (
            math.sqrt(max(0.0, float(vals[2]))) if math.isfinite(vals[2]) else float(vals[2])
        )
        l0_norm = math.sqrt(max(0.0, float(vals[3]))) if math.isfinite(vals[3]) else float(vals[3])
        la_norm = math.sqrt(max(0.0, float(vals[4]))) if math.isfinite(vals[4]) else float(vals[4])
        l0_to_last = l0_norm / la_norm if la_norm > 1e-12 else 0.0
        if max_norm is None:
            return float("nan"), trunk_norm, head_norm, l0_to_last
        if math.isfinite(total_norm) and total_norm > float(max_norm):
            torch._foreach_mul_(grads, float(max_norm) / (total_norm + 1e-6))
        return total_norm, trunk_norm, head_norm, l0_to_last

    # 非满覆盖（如测试或局部冻结梯度）：安全回退
    layers_obj = getattr(model, "layers", None)
    n_layers = len(layers_obj) if isinstance(layers_obj, Sized) else 0
    last_prefix = f"layers.{n_layers - 1}." if n_layers > 0 else ""
    trunk_g: list[torch.Tensor] = []
    head_g: list[torch.Tensor] = []
    l0_g: list[torch.Tensor] = []
    la_g: list[torch.Tensor] = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        gd = param.grad.detach()
        (head_g if name.startswith("head.") else trunk_g).append(gd)
        if n_layers > 0 and name.startswith("layers.0."):
            l0_g.append(gd)
        if n_layers > 0 and name.startswith(last_prefix):
            la_g.append(gd)

    def _sum_sq(tensors: list[torch.Tensor]) -> torch.Tensor:
        if not tensors:
            return torch.zeros((), dtype=torch.float32)
        dev = tensors[0].device
        return sum(
            (n.float().square() for n in torch._foreach_norm(tensors, 2.0)),
            torch.zeros((), dtype=torch.float32, device=dev),
        )

    t_t, h_t, l0_t, la_t = _sum_sq(trunk_g), _sum_sq(head_g), _sum_sq(l0_g), _sum_sq(la_g)
    ref_dev = next(
        (x.device for x in (t_t, h_t, l0_t, la_t) if x.device.type != "cpu"), torch.device("cpu")
    )
    vals = torch.stack([x.to(ref_dev) for x in (t_t, h_t, l0_t, la_t)]).cpu().tolist()
    trunk_norm = math.sqrt(max(0.0, float(vals[0])))
    head_norm = math.sqrt(max(0.0, float(vals[1])))
    l0_norm = math.sqrt(max(0.0, float(vals[2])))
    la_norm = math.sqrt(max(0.0, float(vals[3])))
    l0_to_last = l0_norm / la_norm if la_norm > 1e-12 else 0.0
    grad_norm = (
        float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
        if max_norm is not None
        else float("nan")
    )
    return grad_norm, trunk_norm, head_norm, l0_to_last


def train(  # noqa: PLR0912, PLR0915 - 循环的分支/语句数靠注释说明更清楚，拆函数会把状态切碎
    cfg: TrainConfig,
    *,
    source: BatchSource,
    artifacts: RunArtifacts,
    data_rev: str,
    gates_green: bool,
    device: str = "cpu",
    resume_from: Path | None = None,
    val_source: ValBatchSource | None = None,
) -> TrainReport:
    """参考训练循环（默认 CPU 可跑；极小配置用于 CI 与冒烟）。

    **验证集（plan 07 §9-47，2026-09-27 第十轮）**：`val_source` 给出时，每
    `optim.val_every` 步在**同一批固定窗口**上跑一次 `evaluate_val`，读数进 TB 与
    `logs/loss_history.jsonl`（`val_*` / `cond_*`），并且 **`best.pt` 改按 `val/ratio` 选**
    （A8）——旧的「按训练损失选」实测等价于「按谁抽到最空的窗选」。
    `val_source=None` 且训练来源是 :class:`ManifestBatchSource` 时自动按 `data.split_val`
    构造 :class:`ManifestValSource`（§9-47 A1：固定集必须是**留出集**，不能拿训练窗口凑）。
    val **不产生任何梯度**（`no_grad` + `model.eval()`），也不参与 LR / 早停（G-④）。

    长跑的四个运维要点（plan 07 §4.5/§4.6，2026-09-27 第六轮）：

    1. 断点续训：resume_from 指向上一次的 step-*.pt；载入前经 load_checkpoint 逐项校验，
       不一致拒绝恢复，优化器状态（AdamW 动量）一并恢复；
    2. 增量落盘：每 run.log_every 步把标量追加进 logs/loss_history.jsonl 并 flush 到 TB
       （train/loss、train/step_time_s、train/data_time_s、train/compute_time_s、
       perf/data_share、train/grad_norm、sys/peak_vram_gib、coverage/*）——长跑期间必须能
       在线看到进度与**瓶颈在哪一侧**，而不是等训练结束才第一次写盘；
    3. 旋转：每次存盘后只保留最新 run.keep_last 个步级 checkpoint（外加 best.pt），先写后删；
    4. 降速可见：步时与峰值显存逐步进 TB/jsonl（判据见 docs/TRAINING.md §7.5）。

    Args:
        cfg: 训练配置。
        source: 批次来源（冒烟或真实清单）。
        artifacts: 实验产物目录（checkpoint 与 TB 标量写到这里）。
        data_rev: 数据版本（写进 checkpoint 元数据，恢复时校验）。
        gates_green: 本次运行的门禁是否全绿（写进 checkpoint 元数据）。
        device: 设备字符串。
        resume_from: 续训起点 checkpoint；None = 从头训练。

    Returns:
        TrainReport。
    """
    report = TrainReport(
        steps=0, first_loss=float("nan"), last_loss=float("nan"), best_loss=float("nan")
    )
    _ensure_posix_nofile_limit()
    report.data_source = source.describe()
    first_batch = source.batch(masked=True)
    target_device = torch.device(device)
    if target_device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    apply_vram_fraction_limit(cfg.optim.max_vram_fraction, target_device)
    # 注意：--device cuda 必须同时搬批次（plan 07 §9-22）；只搬模型会让训练路径直接失败。
    model = model_from_config(cfg, first_batch.grid, seed=cfg.optim.seed).to(target_device)
    if resume_from is None and getattr(cfg.run, "init_from", None):
        init_path = Path(str(cfg.run.init_from))
        if not init_path.is_file():
            raise FileNotFoundError(f"run.init_from 指定的权重不存在：{init_path}")
        raw_ckpt = torch.load(init_path, map_location=target_device, weights_only=False)
        state_dict = (
            raw_ckpt["model_state"]
            if isinstance(raw_ckpt, Mapping) and "model_state" in raw_ckpt
            else raw_ckpt
        )
        if bool(getattr(cfg.run, "init_warmstart_surgical", False)):
            from beatmorph.generation.model import load_warmstart_state

            ws_info = load_warmstart_state(
                model,
                dict(state_dict),
                reset_cross_audio_qk=bool(getattr(cfg.run, "init_reset_cross_audio_qk", False)),
                reset_audio_gate=getattr(cfg.run, "init_reset_audio_gate", None),
            )
            logger.info(
                "外科热启动（RFC-0055）：载入 %d / 丢弃死分支 %d / 恒等新增 %d / 重置 %d（%s）",
                len(ws_info["loaded"]),
                len(ws_info["dropped"]),
                len(ws_info["new"]),
                len(ws_info["reset"]),
                init_path,
            )
        else:
            model.load_state_dict(dict(state_dict), strict=True)
            logger.info(
                "热启动（RFC-0054）：已 strict=True 载入初始权重 %s（step 从 1 起计）", init_path
            )
    if bool(cfg.optim.train_head_only):
        # 诊断用：冻结除输出头以外的一切（见 OptimConfig.train_head_only）。
        frozen = 0
        for name, parameter in model.named_parameters():
            keep = name.startswith("head.")
            parameter.requires_grad_(keep)
            frozen += 0 if keep else 1
        logger.warning(
            "optim.train_head_only=True：已冻结 %d 个参数组，只训 model.head（诊断开关，勿用于生产）",
            frozen,
        )
    elif cfg.optim.freeze_prefixes:
        prefixes = tuple(cfg.optim.freeze_prefixes)
        frozen_tensors = 0
        frozen_params = 0
        trainable_params = 0
        for name, parameter in model.named_parameters():
            if any(name.startswith(prefix) for prefix in prefixes):
                parameter.requires_grad_(False)
                frozen_tensors += 1
                frozen_params += int(parameter.numel())
            else:
                parameter.requires_grad_(True)
                trainable_params += int(parameter.numel())
        if trainable_params == 0:
            raise ValueError(f"optim.freeze_prefixes={prefixes!r} 冻结了全部参数，无可训练权重")
        logger.info(
            "局部参数冻结（optim.freeze_prefixes=%s）：冻结 %d 个张量（%.2fM），可训练 %.2fM",
            list(prefixes),
            frozen_tensors,
            frozen_params / 1e6,
            trainable_params / 1e6,
        )
    l2sp_anchor: _L2SPAnchor | None = None
    if (
        float(cfg.optim.anchor_l2_weight) > 0.0
        or float(cfg.optim.anchor_high_l2_weight) > 0.0
    ):
        anchor_state: Mapping[str, torch.Tensor]
        if cfg.run.init_from is not None:
            init_p = Path(cfg.run.init_from)
            if init_p.is_file():
                anchor_raw = torch.load(init_p, map_location="cpu", weights_only=True)
                anchor_state = anchor_raw["model_state"]
            else:
                anchor_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            anchor_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        candidate_anchor = _L2SPAnchor(
            model,
            anchor_state=anchor_state,
            base_weight=float(cfg.optim.anchor_l2_weight),
            high_prefixes=tuple(cfg.optim.anchor_high_prefixes),
            high_weight=float(cfg.optim.anchor_high_l2_weight),
            high_lr_scale=float(cfg.optim.anchor_high_lr_scale),
        )
        if candidate_anchor.active:
            l2sp_anchor = candidate_anchor
            logger.info("L2-SP 权重锚定已开启（RFC-0057 v2）：%s", l2sp_anchor.summary)
    optimizer = _build_optimizer(model, cfg)
    ema: _ModelEMA | None = (
        _ModelEMA(model, decay=float(cfg.optim.ema_decay))
        if float(cfg.optim.ema_decay) > 0.0
        else None
    )
    if ema is not None:
        logger.info(
            "EMA 权重平均已开启（RFC-0056）：decay=%.5f（val / e2e / best.pt / best_blind.pt 均使用 EMA 权重）",
            ema.decay,
        )
    grad_norm_masks = _build_grad_norm_masks(model)
    start_step = 1
    resumed_has_opt_state = True
    if resume_from is not None:
        start_step, resumed_has_opt_state = _apply_resume(
            model,
            optimizer,
            cfg,
            data_rev=data_rev,
            resume_from=resume_from,
            report=report,
            ema=ema,
        )
    model.loss_reduction = cast(Reduction, cfg.optim.loss_reduction)
    model.train()
    val = _resolve_val_source(cfg, source, val_source)
    val_every = max(0, int(cfg.optim.val_every)) if val is not None else 0
    if val is None:
        logger.info("验证集：未启用（val_every=0，或来源没有留出集）")
    else:
        # 顺序有讲究：**先把「要发生什么」说清楚，再触发索引构建**。val split 的索引是
        # 另一份缓存，首次要解析该切分的每张谱面（分钟级，§9-47 G-①）——先把话说出来，
        # 否则那几分钟的静默就是一个看起来像卡死的窗口。
        logger.info(
            "验证集：split=%s 的前 %d 个窗口，每 %d 步原样重放一次（首次会构建 val 索引，见下）",
            cfg.data.split_val,
            int(cfg.optim.val_windows),
            val_every,
        )
        logger.info(
            "⚠️ val 的数字与 gates.txt **不可直接比**：initial_head_bias=%g 只在门禁路径生效",
            cfg.gates.initial_head_bias,
        )
        logger.info(
            "（训练路径 bias=0）；val 精度沿用训练口径 %s（bf16 舍入确定性，不影响跨步比较）",
            cfg.optim.precision,
        )
        windows = val.windows()  # ← 这一行触发 val 索引的构建（上面的日志已经把话说明白了）
        if windows <= 0:
            logger.warning(
                "本轮关闭 val：split=%s 里一个窗口都没有（清单没有留出集，或 max_samples 把它切空了）。"
                "**不要**在没有留出集的情况下宣称做过模型选择",
                cfg.data.split_val,
            )
            val = None
            val_every = 0
        else:
            logger.info("val 来源：%s（%d 个窗口）", val.describe(), windows)
            if isinstance(val, ManifestValSource):
                # RFC-0039 R2：**先把「看的是哪些窗口」说出来**（构成落盘的同一份选择记账）。
                # 这一行会触发一次密度扫描（读 7.5 万个窗口的稀疏计数，秒级），代价在训练
                # 开始之前、且与索引构建同一段，不会混进步时。
                logger.info("val 集合构成：%s", val.selection().summary())
    #: val 集合的选择记账（RFC-0039 R2；只有真实清单来源能回答，合成来源为 None）。
    selection: ValSelection | None = val.selection() if isinstance(val, ManifestValSource) else None
    # 端到端产物（RFC-0039 R3）：**启动时**就把资产探一遍——缺资产要现在就说，
    # 而不是等到 20 000 步才第一次报错（那时人已经在等结果了）。
    e2e_every = max(0, int(cfg.run.e2e_every))
    if e2e_every > 0:
        from beatmorph.infra.e2e import E2EInputError, load_e2e_inputs

        try:
            e2e_inputs = load_e2e_inputs(Path(cfg.run.e2e_dir))
        except E2EInputError as exc:
            logger.warning("端到端产物（RFC-0039 R3）已关闭：%s", exc)
            e2e_every = 0
        else:
            logger.info(
                "端到端产物：每 %d 步生成一张谱面到 %s/outputs/（**不是门禁**；"
                "step %d 起）｜输入 %s",
                e2e_every,
                cfg.run.e2e_dir,
                e2e_every,
                e2e_inputs.audio.name,
            )
    # 取批入口：同步或 DataLoader（见 `ManifestBatchSource.batches`）。探测批在 start_step==1
    # 时就是第一步的第一个微批（不白抽窗口）；续训时它只用来拿 grid，游标按微批步数定位。
    accum_steps = max(1, int(cfg.optim.grad_accum_steps))
    start_micro_step = (start_step - 1) * accum_steps + 1
    stream = source.batches(
        start_step=start_micro_step, first=first_batch if start_step == 1 else None
    )
    history: list[tuple[int, float]] = []
    #: 训练损失的最优（`metrics.json` 的 best_loss，**语义不变**）。
    best = float("inf")
    #: `val/ratio` 的最优（**模型选择判据**，A8）；None = 尚未测过或没有 val。
    best_ratio: float | None = report.resumed_best_ratio
    best_ratio_step = report.resumed_best_ratio_step
    #: `val/blind_ratio` 的最优（RFC-0056 盲生最优快照）；None = 尚未测过或无盲生指标。
    best_blind_ratio: float | None = report.resumed_best_blind_ratio
    best_blind_ratio_step = report.resumed_best_blind_ratio_step
    #: 因非有限损失/梯度被**跳过**的步数（plan 07 §9-83；不改 lr、不改配置，故不进续训指纹）。
    skipped_nonfinite = 0
    log_every = max(1, int(cfg.run.log_every))
    use_sub = bool(cfg.model.mask_lambda)
    wall_started = time.perf_counter()
    max_wall_hours = cfg.run.max_wall_hours
    stop_reasons: list[str] = []
    prev_sigint: Any = None
    prev_sigterm: Any = None
    installed_signals = False
    if threading.current_thread() is threading.main_thread():

        def _on_stop_signal(signum: int, _frame: object) -> None:
            if not stop_reasons:
                try:
                    sig_name = signal.Signals(signum).name
                except ValueError:
                    sig_name = str(signum)
                stop_reasons.append(f"收到终止信号 {sig_name}")

        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _on_stop_signal)
        if hasattr(signal, "SIGTERM"):
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_stop_signal)
        installed_signals = True
    from beatmorph.generation.rollout_train import (
        ConsistencyTrainConfig,
        mirror_batch_exact_z2,
        transform_train_batch_for_consistency,
    )

    mirror_prob = float(cfg.data.horizontal_mirror_prob)
    if mirror_prob > 0.0:
        logger.info("已启用精确 Phigros Z2 水平镜像增强：horizontal_mirror_prob=%.2f", mirror_prob)

    consistency_cfg = ConsistencyTrainConfig(
        rollout_prob=float(cfg.optim.consistency_rollout_prob),
        noisy_vis_prob=float(cfg.optim.consistency_noisy_vis_prob),
        df_prefix_prob=float(cfg.optim.consistency_df_prefix_prob),
        vis_x_jitter_std=float(cfg.optim.consistency_vis_x_jitter_std),
        vis_drop_prob=float(cfg.optim.consistency_vis_drop_prob),
        vis_chan_flip_prob=float(cfg.optim.consistency_vis_chan_flip_prob),
        rollout_rate_scale=float(cfg.optim.consistency_rollout_rate_scale),
        rollout_temp=float(cfg.optim.consistency_rollout_temp),
    )
    if consistency_cfg.enabled:
        logger.info(
            "已启用 RFC-0057 训推一致性训练：rollout=%.2f noisy_vis=%.2f df_prefix=%.2f "
            "(jitter=%.2f drop=%.2f flip=%.2f rate=%.2f temp=%.2f)",
            consistency_cfg.rollout_prob,
            consistency_cfg.noisy_vis_prob,
            consistency_cfg.df_prefix_prob,
            consistency_cfg.vis_x_jitter_std,
            consistency_cfg.vis_drop_prob,
            consistency_cfg.vis_chan_flip_prob,
            consistency_cfg.rollout_rate_scale,
            consistency_cfg.rollout_temp,
        )
    amp_dtype = autocast_dtype(cfg.optim.precision, target_device)
    writer = open_scalar_writer(artifacts.logs)
    pending: list[dict[str, float]] = []
    try:
        for step in range(start_step, cfg.optim.max_steps + 1):
            started = time.perf_counter()
            current_lr = _scheduled_lr(step, cfg.optim)
            if resume_from is not None and not resumed_has_opt_state:
                rewarm_idx = step - start_step + 1
                if rewarm_idx < _WEIGHTS_ONLY_REWARMUP_STEPS:
                    current_lr = current_lr * (
                        float(rewarm_idx) / float(_WEIGHTS_ONLY_REWARMUP_STEPS)
                    )
            for group in optimizer.param_groups:
                group["lr"] = current_lr * float(group.get("lr_scale", 1.0))
            optimizer.zero_grad(set_to_none=True)
            data_time = 0.0
            step_loss_sum = 0.0
            step_raw_sum = 0.0
            step_integral = 0.0
            step_events = 0.0
            step_max_lines = 0
            step_nonfinite = False
            bad_loss_val = float("nan")
            per_win_losses: list[torch.Tensor] = []
            per_win_events: list[torch.Tensor] = []
            fast_outs: list[FastTrainStepOut] = []
            for micro_idx in range(accum_steps):
                t_draw0 = time.perf_counter()
                raw = next(stream)
                data_time += time.perf_counter() - t_draw0
                # 游标不变量：即使前置微批非有限，仍须消费完本步剩余微批，确保续训游标精确对齐。
                if step_nonfinite:
                    continue
                batch = raw.to(target_device)
                if mirror_prob > 0.0:
                    mirror_rng = np.random.default_rng(
                        (int(cfg.optim.seed) * 1_000_033 + step * 37 + micro_idx) & 0x7FFF_FFFF
                    )
                    flip_mask = torch.as_tensor(
                        mirror_rng.random(batch.batch_size()) < mirror_prob,
                        dtype=torch.bool,
                        device=target_device,
                    )
                    batch = mirror_batch_exact_z2(batch, flip_mask_b=flip_mask)
                if isinstance(model, MaskedFieldModel) and model.can_use_fast_train(batch):
                    if consistency_cfg.enabled:
                        step_rng = np.random.default_rng(
                            (int(cfg.optim.seed) * 1_000_003 + step * 31 + micro_idx) & 0x7FFF_FFFF
                        )
                        batch, _branch = transform_train_batch_for_consistency(
                            model,
                            batch,
                            consistency_cfg,
                            rng_py=step_rng,
                            autocast_dtype=amp_dtype,
                        )
                    with autocast_context(cfg.optim.precision, target_device):
                        fast_out = model.forward_train_fast(batch)
                    scaled_loss = (
                        fast_out.loss if accum_steps == 1 else fast_out.loss / float(accum_steps)
                    )
                    scaled_loss.backward()  # type: ignore[no-untyped-call]
                    step_max_lines = max(step_max_lines, int(batch.n_lines()))
                    fast_outs.append(fast_out)
                    del fast_out, scaled_loss
                    continue
                with autocast_context(cfg.optim.precision, target_device):
                    output = model(batch)
                loss = output.loss
                if loss is None:  # pragma: no cover - compute_loss 默认 True
                    raise RuntimeError("训练前向没有返回 loss")
                val_m = float(loss.detach())
                if not math.isfinite(val_m):
                    step_nonfinite = True
                    bad_loss_val = val_m
                    del output, loss
                    continue
                scaled_loss = loss if accum_steps == 1 else loss / float(accum_steps)
                scaled_loss.backward()
                with torch.no_grad():
                    d_norm_m = (
                        measure_normalizer(batch, subdomain=use_sub)
                        if cfg.optim.loss_reduction == "measure"
                        else event_normalizer(batch)
                    )
                    step_loss_sum += val_m
                    step_raw_sum += val_m * d_norm_m
                    step_integral += float(
                        integral_term(output, batch, subdomain=use_sub).sum().item()
                    )
                    step_events += event_total(batch)
                    step_max_lines = max(step_max_lines, int(batch.n_lines()))
                    if batch.counts is not None:
                        per_win_losses.append(
                            masked_poisson_loss(output, batch, reduction="none", subdomain=use_sub)
                            .detach()
                            .float()
                            .sum(dim=1)
                            .cpu()
                        )
                        per_win_events.append(
                            batch.counts.detach()
                            .to(dtype=torch.float32)
                            .sum(dim=(1, 2, 3, 4, 5))
                            .cpu()
                        )
                del output, loss, scaled_loss
            if fast_outs and not step_nonfinite:
                stacked = (
                    torch.stack(
                        [
                            torch.stack([o.loss.detach() for o in fast_outs]),
                            torch.stack([o.loss_sum_raw for o in fast_outs]),
                            torch.stack([o.integral_sum for o in fast_outs]),
                            torch.stack([o.events_sum for o in fast_outs]),
                        ]
                    )
                    .cpu()
                    .tolist()
                )
                losses_cpu, raws_cpu, integrals_cpu, events_cpu = stacked
                for loss_val, raw_val, integ_val, ev_val, fast_o in zip(
                    losses_cpu, raws_cpu, integrals_cpu, events_cpu, fast_outs, strict=True
                ):
                    if not math.isfinite(loss_val):
                        step_nonfinite = True
                        bad_loss_val = float(loss_val)
                        break
                    step_loss_sum += float(loss_val)
                    step_raw_sum += float(raw_val)
                    step_integral += float(integ_val)
                    step_events += float(ev_val)
                    per_win_losses.append(fast_o.per_win_loss.cpu())
                    per_win_events.append(fast_o.per_win_events.cpu())
            fast_outs.clear()
            value = bad_loss_val if step_nonfinite else step_loss_sum / float(accum_steps)
            if not step_nonfinite:
                grad_norm, grad_norm_trunk, grad_norm_head, grad_norm_l0_to_last = (
                    _clip_and_component_grad_norms(
                        model, grad_norm_masks, max_norm=cfg.optim.grad_clip_norm
                    )
                )
            else:
                grad_norm = float("nan")
                grad_norm_trunk = float("nan")
                grad_norm_head = float("nan")
                grad_norm_l0_to_last = float("nan")
            # 非有限保护（plan 07 §9-83）：**在权重被污染之前**拦下这一步。
            if step_nonfinite or not math.isfinite(value) or not math.isfinite(grad_norm):
                skipped_nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                if skipped_nonfinite % 100 == 0:
                    logger.error(
                        "已累计跳过 %d 步非有限损失/梯度（第 %d 步）：run 实际上没有在推进，"
                        "请停下排查而不是让它继续烧 GPU",
                        skipped_nonfinite,
                        step,
                    )
                logger.warning(
                    "第 %d 步出现非有限损失/梯度（loss=%s grad_norm=%s）⇒ 跳过本步（累计 %d 次）",
                    step,
                    value,
                    grad_norm,
                    skipped_nonfinite,
                )
                continue
            optimizer.step()
            if l2sp_anchor is not None:
                l2sp_anchor.step(current_lr)
            if ema is not None:
                ema.update()
            # 显存卫生（plan 07 §9-57）：backward 之后本步激活已释放回缓存，若保留量远超
            # 真实需求就还给驱动，避免「峰值保留量长期占位 ⇒ 下一次大分配滑进共享显存」。
            maintain_vram_hygiene(cfg.optim.vram_hygiene_gib)
            computed = time.perf_counter()
            elapsed = computed - started
            compute_time = max(0.0, elapsed - data_time)
            elapsed = data_time + compute_time
            history.append((step, value))
            best = min(best, value)
            if step == start_step:
                report.first_loss = value
            coverage = source.coverage()
            row: dict[str, float] = {
                "step": float(step),
                "loss": value,
                # 旧口径（sum）对照：raw = 归一化 loss × D，与历史 run 的曲线可比（RFC-0037 R3）。
                "loss_sum_raw": step_raw_sum,
                "step_time_s": elapsed,
                # 步时**拆开**（plan 07 §9-42）：区分「数据侧供给不足」与「计算侧本身慢」。
                "data_time_s": data_time,
                "compute_time_s": compute_time,
                "grad_norm": grad_norm,
                "grad_norm_trunk": grad_norm_trunk,
                "grad_norm_head": grad_norm_head,
                "grad_norm_l0_to_last": grad_norm_l0_to_last,
                # 该步是否触发梯度裁剪（grad_norm 是**裁剪前**总范数）。
                "clip_active": float(
                    cfg.optim.grad_clip_norm is not None
                    and math.isfinite(grad_norm)
                    and grad_norm > float(cfg.optim.grad_clip_norm)
                ),
                # 累计跳步数（**单调不减**）：与 loss 分开放，避免与「这一步的 loss」混淆。
                "skipped_nonfinite": float(skipped_nonfinite),
                "peak_vram_gib": _peak_vram_gib(),
                # 分配器保留量（GiB）：与 peak 一起看才分得清「真需求」与「空闲占位」（§9-57）。
                "vram_reserved_gib": vram_reserved_gib(),
                "lr": current_lr,
                # 批的 K 与事件数：显存墙与「空批」两个老问题都靠它在线可见。
                "batch_n_lines": float(step_max_lines),
                "batch_events": step_events,
                # 数据覆盖：epoch 内进度与累计「见过多少窗口/谱面」。
                "epoch": coverage["epoch"],
                "windows_seen": coverage["windows_seen"],
                "windows_total": coverage["windows_total"],
                "charts_seen": coverage["charts_seen"],
                "charts_total": coverage["charts_total"],
            }
            # Σ∫λdV / Σn（§9-47 I）：无事件时**不报**（缺失 != 0）。
            if step_events > 0.0:
                row["integral_per_event"] = step_integral / step_events
            row.update(_aggregate_stratified_loss(per_win_losses, per_win_events))
            val_due = val is not None and val_every > 0 and step % val_every == 0
            if val_due:
                assert val is not None  # val_due 蕴含 val 非 None（mypy 收窄）
                val_started = time.perf_counter()
                with ema.apply_to() if ema is not None else nullcontext():
                    val_scalars, ratio = evaluate_val(
                        model,
                        val,
                        device=target_device,
                        precision=cfg.optim.precision,
                        seed=cfg.optim.seed,
                        subdomain=use_sub,
                    )
                    # val 的墙钟**单独记账**：它不落在任何 step_time_s 里（计时终点在它之前），
                    # 不报出来就等于「开销看不见」——那正是 §9-47 E 的算式要防的事。
                    row["val_time_s"] = time.perf_counter() - val_started
                    row.update(val_scalars)
                    if selection is not None:
                        write_val_composition(
                            artifacts,
                            selection,
                            val_scalars,
                            step=step,
                            split=cfg.data.split_val,
                        )
                    raw_blind = val_scalars.get("val_blind_ratio")
                    blind_val = (
                        float(raw_blind)
                        if raw_blind is not None and math.isfinite(float(raw_blind))
                        else None
                    )
                    blind_msg = (
                        f"，blind_ratio={blind_val:.4f}" if blind_val is not None else ""
                    )
                    ema_tag = "[EMA] " if ema is not None else ""
                    logger.info(
                        "%sval @step %d：nll=%.6g（常数基线 %.6g，ratio=%.4f%s）空窗占比 %.3f，耗时 %.2f s",
                        ema_tag,
                        step,
                        float(val_scalars.get("val_nll", float("nan"))),
                        float(val_scalars.get("val_nll_constant", float("nan"))),
                        float(val_scalars.get("val_ratio", float("nan"))),
                        blind_msg,
                        float(val_scalars.get("val_empty_share", float("nan"))),
                        row["val_time_s"],
                    )
                    if ratio is not None and (best_ratio is None or ratio < best_ratio):
                        previous = "首次" if best_ratio is None else f"上一次在 step {best_ratio_step}"
                        best_ratio = ratio
                        best_ratio_step = step
                        _save_best(
                            artifacts,
                            cfg,
                            model,
                            step=step,
                            data_rev=data_rev,
                            gates_green=gates_green,
                            reason=f"val/ratio={ratio:.6f}（{previous}）",
                            extra={
                                "best_ratio": best_ratio,
                                "best_ratio_step": best_ratio_step,
                                "val_blind_ratio": blind_val,
                                "ema": ema is not None,
                            },
                        )
                    if blind_val is not None and (
                        best_blind_ratio is None or blind_val < best_blind_ratio
                    ):
                        prev_bl = (
                            "首次"
                            if best_blind_ratio is None
                            else f"上一次在 step {best_blind_ratio_step}"
                        )
                        best_blind_ratio = blind_val
                        best_blind_ratio_step = step
                        _save_best(
                            artifacts,
                            cfg,
                            model,
                            step=step,
                            data_rev=data_rev,
                            gates_green=gates_green,
                            reason=f"val/blind_ratio={blind_val:.6f}（{prev_bl}）",
                            extra={
                                "best_blind_ratio": best_blind_ratio,
                                "best_blind_ratio_step": best_blind_ratio_step,
                                "val_ratio": ratio,
                                "ema": ema is not None,
                            },
                            filename=BEST_BLIND_CHECKPOINT_NAME,
                        )
            e2e_due = e2e_every > 0 and step % e2e_every == 0
            if e2e_due:
                with ema.apply_to() if ema is not None else nullcontext():
                    row.update(run_e2e_step(model, cfg, step=step, device=target_device))
            pending.append(row)
            if step % log_every == 0 or step == cfg.optim.max_steps or val_due or e2e_due:
                # val 步强制刷盘：val 读数必须与它在同一步的训练标量落在同一行里，
                # 否则「这一步的 val」要跨 log_every 去找（§9-47 A9 的「走 _flush_scalars 那条路」）。
                _flush_scalars(writer, artifacts.logs / HISTORY_FILENAME, pending)
                pending.clear()
            if cfg.run.save_every > 0 and step % cfg.run.save_every == 0:
                step_extra: dict[str, Any] = {
                    "best_ratio": best_ratio,
                    "best_ratio_step": best_ratio_step,
                    "best_blind_ratio": best_blind_ratio,
                    "best_blind_ratio_step": best_blind_ratio_step,
                }
                if ema is not None:
                    step_extra["ema_state"] = ema.state_dict()
                _save_step(
                    artifacts,
                    cfg,
                    model,
                    optimizer,
                    step=step,
                    data_rev=data_rev,
                    gates_green=gates_green,
                    report=report,
                    extra=step_extra,
                )
                if val is None and value <= best:
                    # 无 val（val_every=0 / 合成来源）：沿用训练损失口径的旧行为。
                    # **它不是模型选择依据**（§9-46）；训练开始的日志行已明说这一点。
                    with ema.apply_to() if ema is not None else nullcontext():
                        _save_best(
                            artifacts,
                            cfg,
                            model,
                            step=step,
                            data_rev=data_rev,
                            gates_green=gates_green,
                            reason=f"训练损失={value:.6f}（无 val：仅兼容口径）",
                            extra={"ema": ema is not None},
                        )
            elapsed_hours = (time.perf_counter() - wall_started) / 3600.0
            if (
                not stop_reasons
                and max_wall_hours is not None
                and elapsed_hours >= float(max_wall_hours)
            ):
                stop_reasons.append(
                    f"达到墙钟上限 run.max_wall_hours={float(max_wall_hours):.3f}h"
                    f"（已运行 {elapsed_hours:.3f}h）"
                )
            if stop_reasons:
                if pending:
                    _flush_scalars(writer, artifacts.logs / HISTORY_FILENAME, pending)
                    pending.clear()
                if cfg.run.save_every <= 0 or step % cfg.run.save_every != 0:
                    stop_extra: dict[str, Any] = {
                        "best_ratio": best_ratio,
                        "best_ratio_step": best_ratio_step,
                        "best_blind_ratio": best_blind_ratio,
                        "best_blind_ratio_step": best_blind_ratio_step,
                    }
                    if ema is not None:
                        stop_extra["ema_state"] = ema.state_dict()
                    _save_step(
                        artifacts,
                        cfg,
                        model,
                        optimizer,
                        step=step,
                        data_rev=data_rev,
                        gates_green=gates_green,
                        report=report,
                        extra=stop_extra,
                    )
                logger.warning(
                    "优雅停机（%s）：已在 step %d 完成参数更新并落盘完整断点，安全退出。",
                    stop_reasons[0],
                    step,
                )
                break
    finally:
        if installed_signals:
            signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        if pending:
            _flush_scalars(writer, artifacts.logs / HISTORY_FILENAME, pending)
        if writer is not None:
            writer.close()
    report.steps = len(history)
    report.last_loss = history[-1][1] if history else float("nan")
    report.best_loss = best if history else float("nan")
    report.loss_history = history
    logger.info("%s", report.format())
    return report


@dataclass(slots=True)
class ManifestBatchSource:
    """真实清单批次来源（包 `beatmorph.data.dataset`；**延迟导入**避免默认 CI 被拖慢）。

    说明：`FieldBatch` 只携带一个 `FieldGrid`，因此同一批样本必须网格同身份
    （`x_bins` / `t_window` / `bpm_eff` 三者相同，见 `ChartPairDataset.grid_key`），
    该约束由 `collate_field_batch` 强制（不一致即抛）。**因此本模块按网格身份分桶组批**，
    而不是连续取 index——真实语料里连续窗口很容易跨越 BPM 变更点或行边界，那时 J 会静默错掉。
    """

    #: **A/B 诊断开关**（生产恒为 `False`）：`True` = 退回 `torch` 默认的按序交付。
    #:
    #: 只给 `scripts/local_inorder_ab.py` 做对照实测用（plan 07 §9-50 的三臂标定）；
    #: 不配置化、不进续训指纹——它不是语义旋钮：两种取值下**交付顺序逐位一致**
    #: （`True` 时队头阻塞，`False` 时靠主进程重排），差别只在吞吐。
    _ab_force_in_order: ClassVar[bool] = False

    cfg: TrainConfig
    split: str = "train"
    seed: int = 0
    _dataset: ChartPairDataset | None = None
    #: 当前 epoch 的取批计划（**纯函数产物**）：顺序与覆盖率全部由它回答，本对象不记账。
    _plan: WindowPlan | None = None
    #: 当前 plan 实际生效的块长（请求更大时按需重建，见 `plan`）。
    _plan_chunk: int = 0
    #: 本 epoch 已消费的槽位数。**两条路径（同步 / DataLoader）共用同一口径**
    #: ⇒ `coverage()` 与 `data.workers` 无关。
    _cursor: int = 0
    #: 当前 epoch 序号（0 起；走完全部窗口后 +1）。
    _epoch: int = 0

    def _ensure(self) -> ChartPairDataset:
        if self._dataset is None:
            from beatmorph.data.dataset import ChartPairDataset, DatasetConfig

            data = self.cfg.data
            is_train_split = self.split == str(data.split_train)
            fast_ok = (
                bool(data.fast_sparse_targets)
                and is_train_split
                and bool(self.cfg.model.mask_lambda)
                and str(self.cfg.model.head) == "factorized"
                and float(self.cfg.optim.cell_entropy_weight) <= 0.0
            )
            self._dataset = ChartPairDataset(
                DatasetConfig(
                    manifest_path=Path(data.manifest_path),
                    chart_dir=Path(data.chart_dir),
                    feature_dir=Path(data.feature_dir),
                    split=self.split,
                    t_window=data.t_window,
                    tau_end_s=data.tau_end_s,
                    tau_end_policy=data.tau_end_policy,
                    x_bins=data.x_bins,
                    k_max=data.k_max,
                    occlusion_ratio=data.occlusion_ratio,
                    occlusion_schedule=data.occlusion_schedule,
                    occlusion_granularity=data.occlusion_granularity,  # type: ignore[arg-type]
                    scorable_target=bool(data.scorable_target),
                    clean_chart=bool(data.clean_chart),
                    world_space_tracks=bool(data.world_space_tracks),
                    permute_lines=(bool(data.permute_lines) and is_train_split),
                    allow_full_mask=bool(self.cfg.model.mask_lambda),
                    full_mask_prob=(data.full_mask_prob if is_train_split else None),
                    stage_slice_prob=(float(data.stage_slice_prob) if is_train_split else 0.5),
                    mixed_occlusion=(bool(data.mixed_occlusion) and is_train_split),
                    multi_bpm_batch=(bool(data.multi_bpm_batch) and is_train_split),
                    fast_sparse_targets=fast_ok,
                    window_cache_standalone=bool(data.window_cache_standalone),
                    window_cache_audio_encoding=str(data.window_cache_audio_encoding),
                    index_jobs=int(data.index_jobs),
                    seed=self.seed,
                    limit=data.max_samples,
                    chart_cache_size=data.chart_cache_size,
                    feature_cache_size=data.feature_cache_size,
                    window_cache_dir=(
                        None if data.window_cache_dir is None else Path(data.window_cache_dir)
                    ),
                ),
            )
        return self._dataset

    def plan(self, *, chunk: int | None = None) -> WindowPlan:
        """当前 epoch 的取批计划（惰性构建；`chunk` 变大时重建并从头开始）。

        为什么把顺序搬进一个**不可变对象**：修复前顺序由 `self._positions` 决定、覆盖率在
        取批时**就地累加**，于是 worker 各持副本既不可复现、覆盖率还会静默失真（RFC-0033
        的那类失效）。现在两者都是 `(seed, epoch, 数据集索引)` 的纯函数
        ⇒ `data.workers` 取任何值都给出同一顺序、同一串覆盖率数字（RFC-0034 §5）。
        """
        need = max(int(chunk) if chunk is not None else self.cfg.optim.batch_size, 1)
        if self._plan is None or need > self._plan_chunk:
            from beatmorph.data.plan import plan_epoch

            self._plan = plan_epoch(
                self._ensure(),
                seed=self.seed,
                epoch=self._epoch,
                chunk=need,
                batch_size=self.cfg.optim.batch_size,
                window_shuffle=bool(self.cfg.data.plan_window_shuffle),
            )
            self._plan_chunk = self._plan.chunk
            # 重建会换一套顺序 ⇒ 游标必须回到 epoch 开头（否则会跳过或重复窗口）。
            self._cursor = 0
        return self._plan

    #: 为满足 `min_events` 而重抽的上限（超过即抛，不无限重试）。
    max_event_draws: int = 64

    def batch(
        self,
        *,
        masked: bool,
        samples: int | None = None,
        min_events: int = 0,
    ) -> FieldBatch:
        """取若干**同网格身份**的窗口并 collate。

        `min_events > 0`：逐次重抽直到批内事件数达标（最多 :attr:`max_event_draws` 次）。
        **为什么必须**：真实切片上第一个桶的第一个窗口实测 0 事件，门禁因此空过
        （plan 07 §9-23；G1 报了 0.0014 的「过拟合」却没有任何事件可过拟合）。

        Raises:
            ValueError: 清单里没有可用样本，或连续重抽都取不到 `min_events` 个事件。
            GridMismatchError: 分桶逻辑失效（不应发生；由 collate 兜底）。
        """
        return draw_until_min_events(
            lambda: self._draw(masked=masked, samples=samples),
            min_events=min_events,
            attempts=self.max_event_draws,
        )

    def _start_next_epoch(self) -> None:
        """一个 epoch 抽完（每个窗口**恰好**抽过一次）：进入下一轮并重建计划。"""
        self._epoch += 1
        self._plan = None
        self._plan_chunk = 0
        self._cursor = 0

    def _consume(self, *, size: int) -> list[int]:
        """从计划里取**同一网格身份**的至多 `size` 个窗口下标（epoch 走完自动翻页）。"""
        plan = self.plan(chunk=size)
        if self._cursor >= plan.n_windows:
            self._start_next_epoch()
            plan = self.plan(chunk=size)
        start = self._cursor
        stop = min(start + size, int(plan.run_end[start]))
        self._cursor = stop
        return [int(value) for value in plan.order[start:stop]]

    def coverage(self) -> dict[str, float]:
        """本 run 的数据覆盖（口径见 `BatchSource.coverage`）。

        **完全由计划前缀回答**，不做任何就地累加 ⇒ 与 worker 数无关（RFC-0034 §5）。
        """
        plan = self._plan
        if plan is None:
            return {
                "epoch": 0.0,
                "windows_seen": 0.0,
                "windows_total": 0.0,
                "charts_seen": 0.0,
                "charts_total": 0.0,
            }
        seen, charts = plan.coverage_at(self._cursor)
        total = float(plan.n_windows)
        return {
            "epoch": float(self._epoch) + (seen / total if total else 0.0),
            "windows_seen": seen,
            "windows_total": total,
            "charts_seen": charts,
            "charts_total": float(plan.charts_total),
        }

    def batches(
        self, *, start_step: int = 1, first: FieldBatch | None = None
    ) -> Iterator[FieldBatch]:
        """按计划顺序**流式**产出批次（训练主循环的唯一取批入口）。

        `data.workers > 0` 时走 `torch.utils.data.DataLoader`（样本构造在 worker 进程里
        并行，与 GPU 计算重叠）；否则走同步路径。**两条路径消费同一份 plan、同一 `_cursor`
        口径** ⇒ 样本顺序、覆盖率、续训定位逐位一致（`data.workers` 因此是语义无关字段，
        见 RFC-0034 §5）。

        Args:
            start_step: 从第几步开始（1 起）。`first is None` 且 `start_step > 1` 时把游标
                直接定位到 `start_step - 1`（续训 O(1)，不重放前面的批次）。
            first: 调用方已经先取过一批（建模型要 `FieldBatch.grid`）时交回来复用；
                仅当 `start_step == 1` 时允许——续训必须从计划里定位，不能白抽一个窗口。

        Raises:
            ValueError: `first` 与 `start_step > 1` 同时给出。
        """
        if first is not None and start_step != 1:
            raise ValueError(f"first 只在 start_step == 1 时可用（得到 start_step={start_step}）")
        workers = max(0, int(self.cfg.data.workers))
        if workers == 0:
            yield from self._batches_sync(start_step=start_step, first=first)
        else:
            yield from self._batches_parallel(start_step=start_step, first=first, workers=workers)

    def _seek_steps(self, skip_steps: int, *, batch_size: int) -> tuple[WindowPlan, int]:
        """按**跨 epoch 步数**定位续训起点 `(当前 plan, epoch 内从 1 起的批序号)`（O(epoch)）。"""
        remaining = max(0, int(skip_steps))
        while True:
            plan = self.plan(chunk=batch_size)
            starts = plan.batch_starts(batch_size)
            batches_in_epoch = int(starts.shape[0])
            if batches_in_epoch <= 0:
                raise ValueError("索引里有 0 个批次：无法定位续训位置")
            if remaining < batches_in_epoch:
                self._cursor = int(starts[remaining])
                return plan, remaining + 1
            remaining -= batches_in_epoch
            self._start_next_epoch()

    def _seek(self, consumed: int) -> None:
        """把游标定位到第 `consumed` 个已消费批之后（兼容入口，支持跨 epoch）。"""
        batch_size = max(1, int(self.cfg.optim.batch_size))
        self._seek_steps(consumed, batch_size=batch_size)

    def _batches_sync(self, *, start_step: int, first: FieldBatch | None) -> Iterator[FieldBatch]:
        """同步路径（workers=0；门禁、冒烟与默认 CI 走它，支持跨 epoch 续训）。"""
        batch_size = max(1, int(self.cfg.optim.batch_size))
        if first is None and start_step > 1:
            self._seek_steps(start_step - 1, batch_size=batch_size)
        if first is not None:
            yield first
        while True:
            yield self._draw(masked=True)

    def _batches_parallel(
        self, *, start_step: int, first: FieldBatch | None, workers: int
    ) -> Iterator[FieldBatch]:
        """DataLoader 路径：worker 只做**纯函数**的样本构造；顺序与记账都在主进程。

        显存纪律（RFC-0034 §4）：worker **不建 CUDA context**（只在 CPU 上构造样本），
        预取队列只落在**主机内存**（`prefetch_factor=2` ⇒ 在飞样本数有界），
        GPU 上同时只有一个 batch（H2D 与计算仍由主循环串行驱动）。

        **乱序交付 + 主进程按槽位重排**（plan 07 §9-50；这是 RFC-0034 §5 那条不变量的
        落地——旧代码只是**假设**按序交付，现在改成**证明**）。为什么必须动这里：`torch` 的
        `DataLoader` 默认 `in_order=True`，而它的 `_try_put_index` **只在按序交付时**
        被调用一次 ⇒ 队头一条慢窗口（实测每窗 p50 0.57 s / p99 5.9 s）会让全部 worker
        干完手上的活**集体等索引**：实测 8 worker 只跑出 4.8-5.2 核 / 6.85 窗口/s，
        worker 侧 `py-spy dump` 全部停在 `index_queue.get()`。
        `in_order=False` 下每交付一批就补发一个索引 ⇒ 8.05-8.15 核 / 9.85-10.08 窗口/s。

        但**不能**把乱序直接交给训练循环：`self._cursor` 是「计划前缀长度」一个标量，
        覆盖率在线标量 / 续训 O(1) 定位 / `data.workers` 语义中性（RFC-0034 §5）全由它
        保证。因此每批自带槽位终点标签（:class:`SlotTag`），主进程用字典缓冲**重排回
        计划顺序**再产出 —— 并发拿满，而样本序列与 `workers=0` 仍**逐位一致**。

        重排缓冲的上界 = `DataLoader` 的在飞批次上界（`prefetch_factor * workers`），
        与 `in_order=True` 时 `_task_info` 自己攒的乱序批次**同一量级** ⇒ 不新增内存风险。
        """
        from torch.utils.data import DataLoader

        from beatmorph.data.dataset import collate_field_batch
        from beatmorph.data.plan import PlanBatchSampler

        batch_size = max(1, int(self.cfg.optim.batch_size))
        if workers > 1 and not os.environ.get("OMP_NUM_THREADS"):
            # 不在这里**替**调用方设环境变量：本进程的 BLAS 线程池早已初始化，改 os.environ
            # 只对之后 spawn 的子进程有效，属于「看起来生效、实际半生效」的写法。
            # 因此改为显式告警——过度订阅会让并行取批比串行更慢（RFC-0034 §4）。
            logger.warning(
                "data.workers=%d 但未设 OMP_NUM_THREADS：每个 worker 的 BLAS 可能各开满核"
                "（本机 24 逻辑核，串行时单进程已用约 6.45 核）⇒ 建议 "
                "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2，否则并行取批可能比串行更慢。",
                workers,
            )
        dataset = self._ensure()
        if first is not None:
            # 探测批已在主进程取走 ⇒ 计划第 1 批已消费，本轮从 epoch 0 第 2 批继续。
            self._cursor = len(first) if isinstance(first, Sized) else int(first.batch_size())
            yield first
            epoch_step = 2
        else:
            _, epoch_step = self._seek_steps(int(start_step) - 1, batch_size=batch_size)
        # ⚠️ 外层循环 = **跨 epoch 的无限流**（plan 07 §9-82）。
        while True:
            plan = self.plan(chunk=batch_size)
            sampler = PlanBatchSampler(plan, batch_size=batch_size, start_step=epoch_step)
            # 批次切分在**主进程**完成（只有 dataset 与 collate_fn 进 worker）。槽位终点由
            # batch_sampler 自己上报，**不**从 collate 出来的批次反推——记账不依赖物化。
            dispatched: deque[int] = deque()
            order = plan.order

            # 默认参数把循环变量**绑进闭包**（ruff B023）：外层 while 每轮重建这三个对象，
            # 不绑定就成"闭包读到的可能是下一轮的 sampler"这类隐患。
            def _indices(
                sampler: PlanBatchSampler = sampler,
                dispatched: deque[int] = dispatched,
                order: NDArray[np.int64] = order,
            ) -> Iterator[list[int]]:
                for start, stop in sampler.spans():
                    dispatched.append(stop)
                    # 首元素 = 本批的槽位终点标签（负编码 `-stop-1`，与合法的非负窗口下标
                    # 不可能冲突）；`_SlotTaggedDataset` 在 worker 侧把它翻译成 `SlotTag`，
                    # 于是「批 <-> 槽位」这个对应关系能穿过进程边界回来。
                    yield [-(stop + 1), *(int(value) for value in order[start:stop])]

            multi_bpm = bool(self.cfg.data.multi_bpm_batch) and self.split == str(
                self.cfg.data.split_train
            )
            collate_impl = (
                partial(collate_field_batch, allow_multi_bpm=True)
                if multi_bpm
                else collate_field_batch
            )
            loader = DataLoader(
                _SlotTaggedDataset(
                    dataset,
                    epoch=(self._epoch if bool(self.cfg.data.epoch_remask) else 0),
                ),
                batch_sampler=_indices(),
                collate_fn=partial(_collate_with_slot, collate_impl),
                num_workers=workers,
                persistent_workers=True,
                prefetch_factor=2,
                pin_memory=False,
                in_order=self._ab_force_in_order,
            )
            # 生成器被提前关闭时由 GC 回收 loader（DataLoader.__del__ 会收掉 worker 进程）；
            # 长跑里 generator 与训练同寿命，不必手动收尾。**产出一批才更新一次 `_cursor`**：
            # 缓冲里多收的批次不改记账，因此 `coverage()` 与 `workers=0` 逐位一致。
            buffer: dict[int, FieldBatch] = {}
            iterator = iter(loader)
            while True:
                if not (dispatched and dispatched[0] in buffer):
                    try:
                        stop, batch = next(iterator)
                    except StopIteration:
                        if dispatched or buffer:
                            raise RuntimeError(
                                "取批重排缓冲未排空（待交付 "
                                f"{len(dispatched)} 批 / 已收 {len(buffer)} 批）——乱序交付丢了批"
                            ) from None
                        break
                    buffer[stop] = batch
                    continue
                stop = dispatched.popleft()
                self._cursor = stop
                yield buffer.pop(stop)
            # 本 epoch 排空 ⇒ 翻页并重建 loader（`_start_next_epoch` 会 +1 并清空计划，
            # 下一次 `self.plan()` 就是新 epoch 的顺序）
            self._start_next_epoch()
            epoch_step = 1

    def _draw(
        self,
        *,
        masked: bool,
        samples: int | None = None,
    ) -> FieldBatch:
        """取一批（`batch` 的重抽循环用它）。

        **一个 epoch = 走遍全库、每个窗口恰好抽一次**：顺序由 `beatmorph.data.plan` 一次性
        物化（桶内按谱面分层轮转发牌、桶间按窗口数成比例交错）。修复前的实现用**一个全局
        共享游标** `(start + take) % len(bucket)`，而桶长最小为 1 ⇒ 碰到就被清零、
        **1000 步后饱和在 993 个窗口（全库 0.156%）/ 674 张谱面（10%）**
        （2026-09-27 实测，见 [RFC-0033](../../docs/decisions/RFC-0033-sampler-coverage-and-epoch.md)）。

        Raises:
            ValueError: 清单里没有可用样本（split / max_samples / 特征缓存 全空）。
        """
        from beatmorph.data.dataset import collate_field_batch

        dataset = self._ensure()
        size = max(1, int(self.cfg.optim.batch_size if samples is None else samples))
        indices = self._consume(size=size)
        if not indices:  # pragma: no cover - 新 epoch 必然有窗口可抽
            raise ValueError("索引里有 0 个窗口：无法取批")
        eff_epoch = self._epoch if (masked and bool(self.cfg.data.epoch_remask)) else 0
        sample_fn = getattr(dataset, "sample_for_epoch", None) if eff_epoch > 0 else None
        if sample_fn is not None:
            windows = [sample_fn(index, epoch=eff_epoch) for index in indices]
        else:
            windows = [dataset[index] for index in indices]
        multi_bpm = bool(self.cfg.data.multi_bpm_batch) and self.split == str(
            self.cfg.data.split_train
        )
        batch = (
            collate_field_batch(windows, allow_multi_bpm=True)
            if multi_bpm
            else collate_field_batch(windows)
        )
        if not masked:
            batch = _drop_occlusion(batch)
        return batch

    def describe(self) -> str:
        """一行来源说明（含清单路径与切分）。"""
        buckets = "" if self._plan is None else f"，网格桶={int(self._plan.bucket_id.max()) + 1}"
        return (
            f"manifest({self.split})：{self.cfg.data.manifest_path}"
            f"（max_samples={self.cfg.data.max_samples}，t_window={self.cfg.data.t_window}{buckets}）"
        )


#: val 分层抽样的层数（**非空**窗口按事件数等量分位切成的层数；空窗另单列一层）。
#:
#: RFC-0039 R2 首版取 4。层数不参与续训指纹（它只决定「看哪些窗口」，不决定训练语义）。
VAL_DENSITY_STRATA: int = 4

#: 选择算法版本（进指纹）：**改选择口径必须一起改它**，否则新旧选择会看起来是同一个集合。
VAL_SELECTION_VERSION: int = 1


def _largest_remainder(population: Sequence[int], total: int) -> list[int]:
    """按各层总体大小**比例分配** `total` 个名额（最大余数法，**确定性**）。

    并列余数按下标定序 —— 分配因此是 (population, total) 的纯函数，不依赖任何集合的迭代顺序。
    """
    sizes = [max(0, int(size)) for size in population]
    grand = sum(sizes)
    if total <= 0 or grand <= 0:
        return [0] * len(sizes)
    exact = [total * size / grand for size in sizes]
    quota = [math.floor(value) for value in exact]
    order = sorted(range(len(sizes)), key=lambda i: (-(exact[i] - quota[i]), i))
    for index in order[: max(0, total - sum(quota))]:
        quota[index] += 1
    return [min(quota[i], sizes[i]) for i in range(len(sizes))]


def _density_strata(
    counts: NDArray[np.int64],
    n_strata: int,
) -> tuple[NDArray[np.int64], list[tuple[int, int]]]:
    """按事件数分层：层 0 = 空窗；层 1..Q = 非空窗口的**等量**分位层。

    Returns:
        `(每个窗口的层号, [(下界, 上界)])`；上界 `-1` = 无上界。层定义要落盘（构成记账）。

    Note:
        分位切点取自**排序后**的非空计数 ⇒ 各层窗口数尽量相等；计数为整数且大量并列，
        因此切点可能重复 —— 重复的层会被**合并**（不留下空层，观察到的层数 <= Q + 1）。
    """
    labels = np.zeros(int(counts.shape[0]), dtype=np.int64)
    positive = counts[counts > 0]
    if positive.size == 0:
        return labels, [(0, 0)]
    ordered = np.sort(positive)
    q = max(1, int(n_strata))
    edges: list[int] = []
    for index in range(1, q):
        edges.append(int(ordered[(index * ordered.size) // q]))
    bounds: list[tuple[int, int]] = [(0, 0)]
    previous = 0
    for edge in edges:
        if edge <= previous:
            continue
        bounds.append((previous + 1, edge))
        previous = edge
    if previous < int(ordered[-1]):
        bounds.append((previous + 1, -1))
    else:
        # 最后一个切点已经等于最大值 ⇒ **没有**更高的层可取，把当前这层收成开区间。
        # （若照抄「永远再追加一层」，全并列的输入会造出一个**空层**，而它的
        #  population = 0 会让配额分配与「每层至少一个窗口」的直觉当场矛盾。）
        bounds[-1] = (bounds[-1][0], -1)
    lower = np.asarray([bound[0] for bound in bounds[1:]], dtype=np.int64)
    labels[counts > 0] = np.searchsorted(lower, counts[counts > 0], side="right")
    return labels, bounds


@dataclass(frozen=True, slots=True)
class ValStratum:
    """一个密度层的记账（层定义 + 总体 + 配额 + 实取）。"""

    index: int
    lower: int
    #: 闭区间上界；`-1` = 无上界。
    upper: int
    population: int
    quota: int
    taken: int

    def describe(self) -> str:
        """`层号[下界,上界]:总体/配额/实取`（构成摘要用）。"""
        upper = "inf" if self.upper < 0 else str(self.upper)
        return f"{self.index}[{self.lower},{upper}]:{self.population}/{self.quota}/{self.taken}"


@dataclass(frozen=True, slots=True)
class ValSelection:
    """val 窗口集合的**选择记账**（RFC-0039 R2 要求「构成必须落盘并打进日志」）。

    它是 `(config, seed, 数据集)` 的纯函数：同一个 run 的每一次 val 重放都得到同一个对象
    （`fingerprint` 相同），而**换一个 val 集合 fingerprint 必然不同**。
    """

    requested: int
    selected: int
    batches: int
    val_batch: int
    stratified: bool
    #: 密度来源（`window_cache` / `unavailable`）；没有它就没有分层。
    density_source: str
    strata: tuple[ValStratum, ...]
    #: 事件数在**被选中**窗口上的 0/25/50/75/100 分位（无密度来源时为 None）。
    event_quantiles: tuple[float, ...] | None
    #: K（判定线条数）在**被选中**窗口上的 0/25/50/75/100 分位（无密度来源时为 None）。
    k_quantiles: tuple[float, ...] | None
    fingerprint: str
    chunks: tuple[tuple[int, ...], ...]

    def window_indices(self) -> list[int]:
        """被选中的窗口下标（计划内的出现顺序）。"""
        return [index for chunk in self.chunks for index in chunk]

    def summary(self) -> str:
        """一行摘要（进训练日志；不落盘的长表在 json 里）。"""
        empty = "n/a" if self.event_quantiles is None else f"{self.event_quantiles[0]:.0f}"
        median = "n/a" if self.event_quantiles is None else f"{self.event_quantiles[2]:.1f}"
        base = (
            f"窗口 {self.selected}/{self.requested}、批 {self.batches}（≤{self.val_batch}/批）、"
            f"{'分层' if self.stratified else '未分层'}（{self.density_source}）、"
            f"事件/窗 最小 {empty} 中位 {median}、指纹 {self.fingerprint[:12]}"
        )
        return base + " | " + " ".join(stratum.describe() for stratum in self.strata)

    def as_dict(self) -> dict[str, Any]:
        """落盘视图（`logs/val_composition.json`；键名与日志一一对应）。"""
        return {
            "version": VAL_SELECTION_VERSION,
            "requested_windows": self.requested,
            "selected_windows": self.selected,
            "batches": self.batches,
            "val_batch": self.val_batch,
            "stratified": self.stratified,
            "density_source": self.density_source,
            "event_quantiles": None if self.event_quantiles is None else list(self.event_quantiles),
            "k_quantiles": None if self.k_quantiles is None else list(self.k_quantiles),
            "fingerprint": self.fingerprint,
            "strata": [
                {
                    "index": stratum.index,
                    "lower": stratum.lower,
                    "upper": stratum.upper,
                    "population": stratum.population,
                    "quota": stratum.quota,
                    "taken": stratum.taken,
                }
                for stratum in self.strata
            ],
        }


def _empty_val_selection(batch: int) -> ValSelection:
    """空 split 的选择（`batches()` 因此产出空流；不是异常）。"""
    return ValSelection(
        requested=0,
        selected=0,
        batches=0,
        val_batch=batch,
        stratified=False,
        density_source="empty-split",
        strata=(),
        event_quantiles=None,
        k_quantiles=None,
        fingerprint="empty-split",
        chunks=(),
    )


def _bucket_slots(plan: WindowPlan) -> tuple[list[int], dict[int, list[int]]]:
    """计划里的槽位按**网格桶**分组，返回 `(桶序, 桶 -> 窗口下标)`。

    `bucket_id` 的编号本身就是「在计划里首次出现的顺序」⇒ 排序即计划序（纯函数）。
    """
    per_bucket: dict[int, list[int]] = {}
    for slot in range(plan.n_windows):
        per_bucket.setdefault(int(plan.bucket_id[slot]), []).append(int(plan.order[slot]))
    return sorted(per_bucket), per_bucket


def _window_event_counts(
    density: WindowDensitySource,
    *,
    n_windows: int,
) -> NDArray[np.int64] | None:
    """逐窗口事件数（**全 split**；分层与配额都以总体为准，不是以计划前缀为准）。

    返回 None = **这个视图答不出密度**（实测：窗口缓存关闭时 `window_event_count` 逐个返回 None，
    而数据集仍然实现了该协议 ⇒ 调用方原本会拿到一列 None 再 `int()` 崩掉）。
    调用方据此回退到未分层选择并**如实记账**，而不是拿一个猜出来的密度去分层。
    """
    values = [density.window_event_count(index) for index in range(n_windows)]
    if any(value is None for value in values):
        return None
    return np.asarray(values, dtype=np.int64)


def _top_up(quotas: list[int], population: Sequence[int], total: int) -> list[int]:
    """把「钳位到层总体之后」的名额缺口按层序补回（仍是确定性分配）。"""
    shortfall = total - sum(quotas)
    for index in range(len(quotas)):
        if shortfall <= 0:
            break
        add = min(max(0, int(population[index]) - quotas[index]), shortfall)
        quotas[index] += add
        shortfall -= add
    return quotas


def _prefix_chunks(
    per_bucket: dict[int, list[int]],
    buckets: Sequence[int],
    *,
    total: int,
    batch: int,
) -> list[list[int]]:
    """**回退口径**（没有密度来源时）：按桶首现序、每桶取前 `val_batch` 个（= R2 之前的行为）。"""
    chunks: list[list[int]] = []
    remaining = total
    for bucket in buckets:
        if remaining <= 0:
            break
        window_ids = per_bucket[bucket]
        take = min(batch, remaining, len(window_ids))
        chunks.append(window_ids[:take])
        remaining -= take
    return chunks


def _stratified_chunks(
    per_bucket: dict[int, list[int]],
    buckets: Sequence[int],
    labels: NDArray[np.int64],
    quotas: Sequence[int],
    *,
    batch: int,
) -> tuple[list[list[int]], list[int]]:
    """按层取窗口（层内仍按桶首现序、每桶最多 `val_batch` 个 ⇒ 组批成本不退化）。"""
    chunks: list[list[int]] = []
    taken = [0] * len(quotas)
    for stratum in range(len(quotas)):
        remaining = int(quotas[stratum])
        if remaining <= 0:
            continue
        for bucket in buckets:
            if remaining <= 0:
                break
            picked = [index for index in per_bucket[bucket] if int(labels[index]) == stratum][
                :batch
            ]
            if not picked:
                continue
            picked = picked[:remaining]
            chunks.append(picked)
            remaining -= len(picked)
            taken[stratum] += len(picked)
    return chunks, taken


#: 构成记账里的分位点（0 / 25 / 50 / 75 / 100 百分位）。
#:
#: 为什么写成**比例**而不是百分位字面量：数值 75 与 `MERT_FRAME_RATE_HZ` 撞车，
#: `test_no_hardcoded_physical_constants_outside_contracts` 会（正确地）把它拦下——
#: 那道防线不看语义，只看数值字面量，所以这里换一种等价而更清楚的写法。
QUANTILE_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def _quantiles(values: Sequence[int]) -> tuple[float, ...]:
    """五数概括（`QUANTILE_FRACTIONS` 给出的 0/25/50/75/100 分位；输出 float 便于 json）。"""
    return tuple(
        float(value)
        for value in np.quantile(np.asarray(values, dtype=np.int64), QUANTILE_FRACTIONS)
    )


def _flat(chunks: Sequence[Sequence[int]]) -> list[int]:
    """把「批的列表」摊平成窗口下标序列（选择顺序；指纹与分位都按它算）。"""
    return [index for chunk in chunks for index in chunk]


def _assemble_selection(
    *,
    requested: int,
    batch: int,
    split: str,
    chunks: list[list[int]],
    counts: NDArray[np.int64] | None,
    bounds: Sequence[tuple[int, int]],
    population: Sequence[int],
    quotas: Sequence[int],
    taken: Sequence[int],
    k_values: Sequence[int] | None,
    density_source: str | None = None,
) -> ValSelection:
    """把「选了什么」固化成 :class:`ValSelection`（含**集合指纹**与分位）。

    指纹覆盖选择算法版本 + split + 每个被选窗口的 `(下标, 事件数)` 序列 ⇒
    「换了一个 val 集合」必然表现为「指纹变了」，而不是让两轮数字静默不可比。
    """
    window_ids = _flat(chunks)
    digest = hashlib.sha1()
    digest.update(f"val-selection-v{VAL_SELECTION_VERSION}|split={split}|".encode())
    for index in window_ids:
        value = -1 if counts is None else int(counts[index])
        digest.update(f"{index}:{value};".encode())
    strata = tuple(
        ValStratum(
            index=index,
            lower=bounds[index][0],
            upper=bounds[index][1],
            population=int(population[index]),
            quota=int(quotas[index]),
            taken=int(taken[index]),
        )
        for index in range(len(bounds))
    )
    return ValSelection(
        requested=requested,
        selected=len(window_ids),
        batches=len(chunks),
        val_batch=batch,
        stratified=counts is not None,
        density_source=(
            density_source
            if density_source is not None
            else ("window_cache" if counts is not None else "unavailable")
        ),
        strata=strata,
        event_quantiles=None
        if counts is None
        else _quantiles([int(counts[i]) for i in window_ids]),
        k_quantiles=None if k_values is None else _quantiles(list(k_values)),
        fingerprint=digest.hexdigest(),
        chunks=tuple(tuple(chunk) for chunk in chunks),
    )


@dataclass(slots=True)
class ManifestValSource:
    """固定验证集：从 `split_val` 计划里**按网格桶成组**取 N 个窗口，每次重放出逐位一致的一批。

    **为什么要「计划前缀」而不是随机抽 N 个窗口**（plan 07 §9-47 A1）：

    1. 计划层是纯函数（`(seed, epoch)` 决定顺序，RFC-0034 §5）⇒ 续训后前缀**逐位一致**；
    2. 遮盖种子由 `_window_seed(seed, row_index, window_index)` 派生（`data/dataset.py`）
       ⇒ 连**遮盖模式**都一样，不只是窗口一样；
    3. 于是「第 3000 步的 val」与「第 15000 步的 val」只差权重——这才叫跨步可比。

    **不缓存张量**：每次 `batches()` 重放同一批窗口（重新物化）。缓存 128 个真实窗口
    的场大约 2 GB，而本机 `commit` 已经贴过上限（§9-49）；重放的数据成本由 worker 摊薄
    （§9-47 E：workers=0 时单窗口 0.85 s，workers>0 时约 0.038 s）。

    **不写回任何状态**：本类没有游标、没有覆盖率记账——val 不是训练信号（§9-47 G-④）。
    """

    cfg: TrainConfig
    #: 遮盖种子与计划种子（默认 `optim.seed`）。与训练 seed 相同是**有意**的：val 的窗口
    #: 与遮盖模式因此与「训练看到的世界」同口径，差异只在「留出集」与「权重」。
    seed: int = 0
    #: 覆盖 `optim.val_windows`（测试与小样本用）。
    n_windows: int | None = None
    _dataset: ChartPairDataset | None = None
    _plan: WindowPlan | None = None
    #: 选择结果（**缓存一次**）：密度读数要扫 7.5 万个窗口的稀疏计数（秒级），
    #: 而选择本身是 (config, seed, 数据集) 的纯函数 ⇒ 每次 val 重算纯属浪费。
    _selection: ValSelection | None = None

    def _ensure(self) -> ChartPairDataset:
        if self._dataset is None:
            from beatmorph.data.dataset import ChartPairDataset, DatasetConfig

            data = self.cfg.data
            split = str(data.split_val)
            # 坑①（§9-47 G）：val split 的索引是**另一份缓存**，首次要解析该切分的每张谱面
            # （按 train 的 36.5 min / 6750 张外推约 4-5 min，一次性）。必须提前打日志，
            # 否则这段静默看起来就是卡死。
            logger.info(
                "val 索引：split=%s。首次构建要解析该切分的每张谱面（按 train 的 36.5 min / "
                "6750 张外推约 4-5 min，一次性；之后走 .dataset_index 落盘缓存）",
                split,
            )
            started = time.perf_counter()
            self._dataset = ChartPairDataset(
                DatasetConfig(
                    manifest_path=Path(data.manifest_path),
                    chart_dir=Path(data.chart_dir),
                    feature_dir=Path(data.feature_dir),
                    split=split,
                    t_window=data.t_window,
                    tau_end_s=data.tau_end_s,
                    tau_end_policy=data.tau_end_policy,
                    x_bins=data.x_bins,
                    k_max=data.k_max,
                    occlusion_ratio=data.occlusion_ratio,
                    occlusion_schedule="fixed",
                    occlusion_granularity=data.occlusion_granularity,  # type: ignore[arg-type]
                    scorable_target=bool(data.scorable_target),
                    clean_chart=bool(data.clean_chart),
                    world_space_tracks=bool(data.world_space_tracks),
                    permute_lines=False,
                    allow_full_mask=bool(self.cfg.model.mask_lambda),
                    window_cache_standalone=bool(data.window_cache_standalone),
                    window_cache_audio_encoding=str(data.window_cache_audio_encoding),
                    index_jobs=int(data.index_jobs),
                    seed=self.seed,
                    limit=data.max_samples,
                    chart_cache_size=data.chart_cache_size,
                    feature_cache_size=data.feature_cache_size,
                    window_cache_dir=(
                        None if data.window_cache_dir is None else Path(data.window_cache_dir)
                    ),
                ),
            )
            logger.info(
                "val 索引就绪：%d 个窗口，耗时 %.1f s\n%s",
                len(self._dataset),
                time.perf_counter() - started,
                self._dataset.describe(),
            )
        return self._dataset

    def plan(self) -> WindowPlan:
        """epoch 0 的取批计划（**纯函数**：同配置同 seed 逐位一致）。"""
        if self._plan is None:
            from beatmorph.data.plan import plan_epoch

            batch_size = max(1, int(self.cfg.optim.batch_size))
            self._plan = plan_epoch(
                self._ensure(),
                seed=self.seed,
                epoch=0,
                chunk=batch_size,
                batch_size=batch_size,
            )
        return self._plan

    def windows(self) -> int:
        """验证集窗口数 = min(optim.val_windows, 本 split 的窗口数)；**空 split 记 0**。

        为什么空 split 要记 0 而不是抛：`plan_epoch` 对空索引直接报错（它的契约是「必须有
        窗口才能排顺序」），但「这份清单没有留出集」是一个**环境事实**，不是缺陷——
        训练入口应当**明确关闭 val 并大声告警**，而不是让整轮训练崩在一个本可以降级的
        观测项上（`train()` 里就是这么处理的）。
        """
        requested = int(
            self.n_windows if self.n_windows is not None else self.cfg.optim.val_windows
        )
        if len(self._ensure()) <= 0:
            return 0
        return max(1, min(requested, int(self.plan().n_windows)))

    def _slots(self) -> list[list[int]]:
        """按**网格桶**成组取 `val_windows` 个窗口（不是取计划前缀）。

        为什么不是前缀（§9-53，实测）：计划是**跨桶轮转发牌**的 ⇒ 前 N 个槽位落在 **N 个不同桶**
        ⇒ 每个窗口各自成 batch（B=1）× N 次前向。而前向成本 ∝ K²（global 层对 `L=K·T` 做全自
        注意力）⇒ 成本是 `Σf(K_i)` 而不是 `f(平均 K)`。实测 val 前缀 K 中位 30.5 / 均值 46.4 /
        p90 106 / **ΣK² = 422 139** —— 按桶成组后**同样的窗口数**，前向成本约降 `val_batch` 倍。

        固定性不受影响：选择仍是 `plan` 的**纯函数**（同 `seed` ⇒ 逐位一致，续训亦然），
        只是「取哪些窗口」从「前缀」变成「按桶首次出现的顺序、每桶取前 `val_batch` 个」。
        同桶 ⇒ 同 `grid_key` ⇒ `collate_field_batch` 的网格身份约束满足（K 由 collate 补齐，
        补齐行的 `line_mask=False`，指标按有效线加权 ⇒ **语义不变**）。
        """
        return [list(chunk) for chunk in self.selection().chunks]

    def selection(self) -> ValSelection:
        """「看哪些窗口」的**完整记账**（RFC-0039 R2；纯函数，缓存一次）。

        为什么要有这一层：val 的**构成**从 R2 起是判读的一部分（空窗占比 / 事件数 / K 分位 /
        集合指纹），而它必须是**可复查**的——旧口径（每桶前 N 个）只覆盖计划里最早出现的
        十几个桶，实测 57.8% 空窗、事件/窗中位 0，比总体与训练流系统性容易。见
        :func:`_density_strata` 与 :meth:`_compute_selection`。
        """
        if self._selection is None:
            self._selection = self._compute_selection()
        return self._selection

    def _density_source(self) -> WindowDensitySource | None:
        """窗口密度来源（RFC-0039 R2）：能廉价回答「这个窗口有多密」的数据集视图。

        拿不到就返回 None —— 调用方据此**回退到旧口径并如实记账**（`stratified=False`），
        而不是拿一个猜出来的密度去分层（那会把偏差从「选错窗口」变成「选错且看不出来」）。
        """
        from beatmorph.data.plan import WindowDensitySource

        dataset = self._ensure()
        return dataset if isinstance(dataset, WindowDensitySource) else None

    def _compute_selection(self) -> ValSelection:
        """跨桶 + 按事件密度分层 + 确定性（同 seed 逐位可复现）地选 `val_windows` 个窗口。

        口径（RFC-0039 R2）：

        1. **分层**：层 0 = 空窗；层 1..Q = 非空窗口按事件数的**等量分位**层；
        2. **配额**：按各层总体大小**比例分配**（最大余数法）⇒ 选中集合的密度分布 ≈ 总体；
        3. **组批**：同一 `bucket_id`（= 同网格身份）内才可同批，每桶最多 `val_batch` 个
           ——前向成本 ∝ K²（§9-53），这条不能为了「更像抽样」而放弃；
        4. **确定性**：桶序 = 计划首现序、层内窗序 = 计划序，全程无随机数。

        没有密度来源时退回旧口径（按桶首现序、每桶前 `val_batch` 个）并记 `stratified=False`。
        两种情况都返回**同一个** :class:`ValSelection` 类型，缺项如实为 None。
        """
        total = self.windows()
        batch = max(1, int(self.cfg.optim.val_batch))
        requested = int(
            self.n_windows if self.n_windows is not None else self.cfg.optim.val_windows
        )
        if total <= 0:  # 空 split：没有槽位可取（batches() 因此产出空流）
            # 顺序有讲究：**空 split 必须在 plan() 之前拦下** —— `plan_epoch` 对空索引
            # 直接抛（「必须有窗口才能排顺序」），而「没有留出集」是环境事实、不是缺陷。
            return _empty_val_selection(batch)
        plan = self.plan()
        buckets, per_bucket = _bucket_slots(plan)
        density = self._density_source()
        counts = (
            None if density is None else _window_event_counts(density, n_windows=plan.n_windows)
        )
        if counts is None:
            # 密度不可得（没有密度视图，或视图答不出——例：本轮的去表演口径不能用旧窗口缓存）
            # ⇒ 回退到未分层选择并把 stratified=False 记进选择记账里。
            logger.warning(
                "val 密度不可得（窗口缓存未启用，或该口径没有缓存）⇒ 回退到未分层选择；"
                "本集合的构成与分层集（f9d9f7d1068c）**不可直接比**，跨口径比较必须用同一套 val 窗口。",
            )
            return _assemble_selection(
                requested=requested,
                batch=batch,
                split=self.cfg.data.split_val,
                chunks=_prefix_chunks(per_bucket, buckets, total=total, batch=batch),
                counts=None,
                bounds=(),
                population=(),
                quotas=(),
                taken=(),
                k_values=None,
            )
        # counts 不为 None ⇒ density 不为 None（上面那一步就是它唯一可能的 None 来源）
        assert density is not None
        labels, bounds = _density_strata(counts, VAL_DENSITY_STRATA)
        population = [int(np.count_nonzero(labels == index)) for index in range(len(bounds))]
        quotas = _top_up(_largest_remainder(population, total), population, total)
        chunks, taken = _stratified_chunks(per_bucket, buckets, labels, quotas, batch=batch)
        density_source = (
            "plan_index"
            if (counts is not None and getattr(density, "_window_cache", object()) is None)
            else ("window_cache" if counts is not None else "unavailable")
        )
        return _assemble_selection(
            requested=requested,
            batch=batch,
            split=self.cfg.data.split_val,
            chunks=chunks,
            counts=counts,
            bounds=bounds,
            population=population,
            quotas=quotas,
            taken=taken,
            k_values=[int(density.window_line_count(index) or 0) for index in _flat(chunks)],
            density_source=density_source,
        )

    def batches(self) -> Iterator[FieldBatch]:
        """按计划顺序重放验证批（data.workers>0 时走 DataLoader，与训练同一套槽位机制）。

        **为什么可以走 worker 路径**（§9-47 A7 / RFC-0034 §5）：worker 数与样本序列无关，
        而同步路径的单窗口数据成本是 worker 路径的 20 倍（0.85 s vs 0.038 s）——val 若强制
        workers=0，光数据侧就要 100 s 以上，5% 的开销预算当场失效。
        """
        chunks = self._slots()
        workers = max(0, int(self.cfg.data.workers))
        dataset = self._ensure()
        if workers == 0 or getattr(dataset, "_window_cache", None) is not None:
            from beatmorph.data.dataset import collate_field_batch

            for chunk in chunks:
                yield collate_field_batch([dataset[index] for index in chunk])
            return
        yield from self._batches_parallel(chunks, workers=workers)

    def _batches_parallel(
        self, chunks: Sequence[Sequence[int]], *, workers: int
    ) -> Iterator[FieldBatch]:
        """DataLoader 路径：**与训练取批同一套** SlotTag / 主进程重排机制（§9-50）。

        重排是必需的：in_order=False 让交付顺序变成任意排列，而 val 的读数必须与
        workers=0 **逐位一致**（T1 的验收条件）。聚合量本身对顺序不敏感，但
        「同一批两次调用逐位一致」这条断言只有在顺序也确定时才可测。
        """
        from torch.utils.data import DataLoader

        from beatmorph.data.dataset import collate_field_batch

        dataset = self._ensure()
        ordered = [list(chunk) for chunk in chunks]
        dispatched: deque[int] = deque()

        def _indices() -> Iterator[list[int]]:
            for position, chunk in enumerate(ordered):
                dispatched.append(position)
                yield [-(position + 1), *chunk]

        loader = DataLoader(
            _SlotTaggedDataset(dataset),
            batch_sampler=_indices(),
            collate_fn=partial(_collate_with_slot, collate_field_batch),
            num_workers=workers,
            prefetch_factor=2,
            pin_memory=False,
            in_order=ManifestBatchSource._ab_force_in_order,
        )
        buffer: dict[int, FieldBatch] = {}
        iterator = iter(loader)
        while True:
            if not (dispatched and dispatched[0] in buffer):
                try:
                    position, batch = next(iterator)
                except StopIteration:
                    if dispatched or buffer:
                        raise RuntimeError(
                            "val 取批重排缓冲未排空（待交付 "
                            f"{len(dispatched)} 批 / 已收 {len(buffer)} 批）：乱序交付丢了批",
                        ) from None
                    return
                buffer[position] = batch
                continue
            yield buffer.pop(dispatched.popleft())

    def describe(self) -> str:
        """一行来源说明（落进训练日志）。"""
        return (
            f"manifest({self.cfg.data.split_val})：{self.cfg.data.manifest_path}"
            f"（按网格桶取 {self.windows()} 个窗口 × ≤{self.cfg.optim.val_batch}/批，seed={self.seed}）"
        )


def _drop_occlusion(batch: FieldBatch) -> FieldBatch:
    """去掉遮盖（G3 的无遮盖口径）。"""
    from dataclasses import replace

    return replace(batch, occlusion=None, token_occlusion=None)
