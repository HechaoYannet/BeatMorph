"""D2：Ogata (1981) thinning（原则性解码器）——Plan 05 §4.2 / RFC-0029 §3.4。

与训练目标同构：训练用的是非齐次泊松 NLL，因此"从 λ 直接采样事件"的 thinning 是
唯一与其概率语义严格一致的解码方式（D1 峰值检测只是基线）。

实现要点（逐条对应 plan 05 §4.2）：

1. **同网格同测度**：把场压成 τ 轴强度

       lambda_k(tau_t) = J(tau_t) * dx * sum_{x,s,c} lambda[k, t, x, s, c]      [计数/拍]

   （`beatmorph.decoder.fieldops.tau_rate_per_beat`）。J 因子保证
   `int lambda_k dtau == sum_j lambda_j dV_j`，即与 ∫λ **同测度**；量纲是"计数/拍"。
2. **上界必须保守**：分块（默认 **1 拍**，由 `SUBDIVISIONS_PER_BEAT` 派生）取块内最大值
   ×`safety`（要求 >= 1）。thinning 的正确性依赖 `lambda_max >= sup lambda`，因此
   `ogata_thinning` 会**逐候选点校验**；一旦越界，默认**直接报错**
   （`ThinningBoundError`）而不是静默给出错误分布；`bound_policy="resample"` 时按
   plan §4.2-2 的"失败重采样"抬高端点上界并重跑该区间。
3. **K 条线各自独立采样**：训练时 NLL 是 K 个场的求和，各线场互为**竞争**而非归一化
   分布；因此同刻多线多事件是点过程天然允许的，不做"均匀分配"假设。
4. **标记的采样**：采到 τ 后按该格的 `(x, side, type)` 归一化强度采样——
   `mark_mode="joint"`（默认，数学上等于在乘积空间上直接 thinning 的条件分布）
   或 `mark_mode="factorized"`（plan §9-4 的对照臂：逐轴独立边缘，边缘分布不同）。
5. **随机性可控**：`seed` 固定后逐元素可复现（M5.3 的验收条件之一）。
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from beatmorph.core.contracts.field import ChartFieldSpec
from beatmorph.core.contracts.phigros import (
    RPE_NOTE_HALF_WIDTH,
    RPE_NOTE_SPRITE_WIDTH,
    SUBDIVISIONS_PER_BEAT,
    TAU_GRID_DT,
    NoteType,
    side_from_index,
    side_index,
)
from beatmorph.decoder.events import FieldEvent
from beatmorph.decoder.fieldops import (
    FloatArray,
    assert_field_shape,
    cell_volumes,
    tau_rate_per_beat,
    to_numpy,
)
from beatmorph.field.grid import TAU_INDEX_EPS, FieldGrid
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL

#: 区间强度函数：接受 τ 数组、返回同形强度数组（向量化）。
IntensityFn = Callable[[FloatArray], FloatArray]
#: 标记采样口径（plan 05 §9-4 的两个候选）。
MarkMode = Literal["joint", "factorized"]
#: 上界失效时的策略：报错（默认）或抬高端点重采样（plan §4.2-2）。
BoundPolicy = Literal["raise", "resample"]
#: 单格事件数抽样口径："poisson"（经典泊松 PPP）/ "sub_poisson"（最小方差无偏计数）。
CountMode = Literal["poisson", "sub_poisson"]

#: 上界校验的**相对**容差：抵消浮点噪声，不是物理常量。
BOUND_REL_TOL: Final[float] = 1e-9
#: 物理可行 Hold 的默认最大跨度（拍；真实语料 98.37% <= 4 拍 = 192 格）。
DEFAULT_MAX_HOLD_BEATS: Final[float] = 4.0
#: 单峰侧翼抑制后，剩余空间质量低于该比例时按残余比例执行 Ogata 自抑制拒绝。
DEFAULT_FLANK_MIN_SHARE: Final[float] = 0.15
#: Phigros 物理可玩解码的静态背景尾抑阈值与半拍邻域窗（半径由 d_tau 派生）。
DEFAULT_PHYSICAL_MIN_TOKEN_ONSET_MASS: Final[float] = 0.20
DEFAULT_PHYSICAL_MIN_HALFBEAT_ONSET_MASS: Final[float] = 0.28
_SILENCE_HALFBEAT_RADIUS_BEATS: Final[float] = 0.25
#: RFC-0057 舞台级多押离散 Copula 解码默认阈值（仅在提供 chord_probs 时激活）。
DEFAULT_CHORD_P_GE2_THRESHOLD: Final[float] = 0.40
DEFAULT_CHORD_MIN_STAGE_MASS: Final[float] = 0.35
DEFAULT_CHORD_COPULA_ALPHA: Final[float] = 0.70
_CHORD_BUCKET_GE3_MEAN: Final[float] = 3.15
_CHORD_MAX_STAGE_CONCURRENCY: Final[float] = 4.0


class ThinningBoundError(RuntimeError):
    """上界失效：候选点处强度超过 `upper_bound`（thinning 正确性的前提被破坏）。

    这个异常**不是**内部错误而是契约检查：静默用一个失效的上界会把采样分布
    悄悄变成另一个分布——正是本项目最警惕的"不报错但全错"形态。
    """

    def __init__(self, *, tau: float, value: float, upper_bound: float) -> None:
        super().__init__(
            f"thinning 上界失效：tau={tau!r} 处强度 {value!r} > 上界 {upper_bound!r}"
            f"（相对超出 {value / upper_bound - 1.0:.3e}）",
        )
        self.tau = tau
        self.value = value
        self.upper_bound = upper_bound


@dataclass(frozen=True, slots=True)
class ThinningConfig:
    """D2 的全部自由度（每一项都必须显式声明并写进报告）。

    Attributes:
        safety: 分块上界的安全系数，**必须 >= 1**（上界必须保守）。
        block_beats: 分块长度（拍）；`None` 表示 1 拍（= `SUBDIVISIONS_PER_BEAT` 格）。
        mark_mode: 标记采样口径（"joint" 默认 / "factorized" 对照臂）。
        seed: 随机种子（固定后可复现）。
        bound_policy: 上界失效时的策略（"raise" 默认 / "resample"）。
        max_restarts: `bound_policy="resample"` 时允许的重采样次数。
        count_mode: 事件计数抽样口径（"poisson" / "sub_poisson" 最小方差无偏）。
        refrac_width: 同拍硬核排斥半径（RPE 单位，<=0 关闭；物理推荐 `RPE_NOTE_SPRITE_WIDTH`）。
        flank_min_share: 硬核屏蔽后剩余质量低于该比例时启用侧翼拒绝守卫。
        coupled_holds: True 时仅抽样 4 音符起点通道并沿纤维后向解析 `HOLD_END`。
        max_hold_beats: 纤维耦合 Hold 的最大检索拍长（>0）。
    """

    safety: float = 1.0
    block_beats: float | None = None
    mark_mode: MarkMode = "joint"
    seed: int = 0
    bound_policy: BoundPolicy = "raise"
    max_restarts: int = 4
    count_mode: CountMode = "poisson"
    refrac_width: float = 0.0
    flank_min_share: float = DEFAULT_FLANK_MIN_SHARE
    coupled_holds: bool = False
    max_hold_beats: float = DEFAULT_MAX_HOLD_BEATS
    min_token_onset_mass: float = 0.0
    min_halfbeat_onset_mass: float = 0.0
    chord_copula: bool = False
    chord_p_ge2_threshold: float = DEFAULT_CHORD_P_GE2_THRESHOLD
    chord_min_stage_mass: float = DEFAULT_CHORD_MIN_STAGE_MASS
    chord_copula_alpha: float = DEFAULT_CHORD_COPULA_ALPHA

    def __post_init__(self) -> None:
        if self.safety < 1.0:
            raise ValueError(
                f"safety 必须 >= 1（上界必须保守），得到 {self.safety!r}；"
                "若要测试上界失效路径，请直接给 ogata_thinning 传一个偏低的上界",
            )
        if self.block_beats is not None and self.block_beats <= 0.0:
            raise ValueError(f"block_beats 必须为正，得到 {self.block_beats!r}")
        if self.max_restarts < 0:
            raise ValueError("max_restarts 必须 >= 0")
        if self.count_mode not in ("poisson", "sub_poisson"):
            raise ValueError(f"未知的 count_mode：{self.count_mode!r}")
        if self.refrac_width < 0.0:
            raise ValueError(f"refrac_width 必须 >= 0，得到 {self.refrac_width!r}")
        if not 0.0 <= self.flank_min_share <= 1.0:
            raise ValueError(f"flank_min_share 必须落在 [0, 1]，得到 {self.flank_min_share!r}")
        if self.max_hold_beats <= 0.0:
            raise ValueError(f"max_hold_beats 必须 > 0，得到 {self.max_hold_beats!r}")
        if self.min_token_onset_mass < 0.0:
            raise ValueError(
                f"min_token_onset_mass 必须 >= 0，得到 {self.min_token_onset_mass!r}",
            )
        if self.min_halfbeat_onset_mass < 0.0:
            raise ValueError(
                f"min_halfbeat_onset_mass 必须 >= 0，得到 {self.min_halfbeat_onset_mass!r}",
            )
        if not 0.0 <= self.chord_p_ge2_threshold <= 1.0:
            raise ValueError(
                f"chord_p_ge2_threshold 必须落在 [0, 1]，得到 {self.chord_p_ge2_threshold!r}",
            )
        if self.chord_min_stage_mass < 0.0:
            raise ValueError(
                f"chord_min_stage_mass 必须 >= 0，得到 {self.chord_min_stage_mass!r}",
            )
        if not 0.0 <= self.chord_copula_alpha <= 1.0:
            raise ValueError(
                f"chord_copula_alpha 必须落在 [0, 1]，得到 {self.chord_copula_alpha!r}",
            )

    @classmethod
    def phigros_physical(cls, *, seed: int = 0, chord_copula: bool = True) -> ThinningConfig:
        """Phigros 物理可玩解码配置：亚泊松无偏计数 + 静默尾抑 + 硬核排斥 + 纤维耦合 Hold + 多押 Copula。"""
        return cls(
            seed=seed,
            count_mode="sub_poisson",
            refrac_width=RPE_NOTE_SPRITE_WIDTH,
            coupled_holds=True,
            min_token_onset_mass=DEFAULT_PHYSICAL_MIN_TOKEN_ONSET_MASS,
            min_halfbeat_onset_mass=DEFAULT_PHYSICAL_MIN_HALFBEAT_ONSET_MASS,
            chord_copula=chord_copula,
        )


@dataclass(frozen=True, slots=True)
class ThinningResult:
    """一次区间 thinning 的结果（含诊断计数）。"""

    times: FloatArray
    n_candidates: int
    n_accepted: int
    n_restarts: int


def ogata_thinning(
    intensity: IntensityFn,
    tau_start: float,
    tau_end: float,
    *,
    upper_bound: float,
    rng: np.random.Generator,
    bound_policy: BoundPolicy = "raise",
    max_restarts: int = 4,
) -> ThinningResult:
    """在 `[tau_start, tau_end)` 上按强度 `intensity` 采样事件时刻（Ogata 1981）。

    **向量化等价写法**：速率恒为 `L` 的泊松过程在长度 `W` 的区间内，事件数
    `N ~ Poisson(L*W)`，且给定 `N` 后事件位置 i.i.d. `Uniform(a, b)`。
    因此一次抽 `N` 个均匀候选再逐个以 `intensity(t)/L` 接受，与逐次抽指数间隔的
    经典 thinning **同分布**，且没有 Python 循环（万级候选也不慢）。

    Args:
        intensity: 向量化强度函数（计数/拍）。
        tau_start / tau_end: 区间（拍）。
        upper_bound: `L >= sup intensity`；**每个候选点都会被校验**。
        rng: numpy 随机数发生器（调用方持有，保证 seed 可复现）。
        bound_policy: "raise"（默认，越界即抛）或 "resample"（抬高端点重跑该区间）。
        max_restarts: "resample" 的最大重跑次数。

    Raises:
        ThinningBoundError: 上界失效且策略为 "raise"，或重采样次数用尽。
    """
    if upper_bound < 0.0:
        raise ValueError(f"upper_bound 必须 >= 0，得到 {upper_bound!r}")
    width = float(tau_end) - float(tau_start)
    if width <= 0.0 or upper_bound == 0.0:
        return ThinningResult(
            times=np.zeros(0, dtype=np.float64),
            n_candidates=0,
            n_accepted=0,
            n_restarts=0,
        )
    bound = float(upper_bound)
    n_candidates_total = 0
    for restart in range(int(max_restarts) + 1):
        n_candidates = int(rng.poisson(bound * width))
        n_candidates_total += n_candidates
        if n_candidates == 0:
            return ThinningResult(
                times=np.zeros(0, dtype=np.float64),
                n_candidates=n_candidates_total,
                n_accepted=0,
                n_restarts=restart,
            )
        times = float(tau_start) + rng.random(n_candidates) * width
        values = np.asarray(intensity(times), dtype=np.float64)
        if values.shape != times.shape:
            raise ValueError(
                f"intensity 必须返回与输入同形的数组：输入 {times.shape}，得到 {values.shape}",
            )
        worst_index = int(np.argmax(values))
        worst = float(values[worst_index])
        if worst > bound * (1.0 + BOUND_REL_TOL):
            error = ThinningBoundError(
                tau=float(times[worst_index]),
                value=worst,
                upper_bound=bound,
            )
            if bound_policy == "raise":
                raise error
            bound = worst * (1.0 + BOUND_REL_TOL)
            continue
        accept = rng.random(n_candidates) < values / bound
        accepted = np.sort(times[accept])
        return ThinningResult(
            times=np.asarray(accepted, dtype=np.float64),
            n_candidates=n_candidates_total,
            n_accepted=int(accepted.size),
            n_restarts=restart,
        )
    raise ThinningBoundError(tau=float(tau_end), value=bound, upper_bound=float(upper_bound))


def _step_intensity(rate_row: FloatArray, d_tau: float, t_bins: int) -> IntensityFn:
    """把逐格速率变成**格内常量**的阶梯强度函数（场的离散语义即如此）。

    格内常量是目标构建（桶内计数）的逆语义：桶内的事件时刻在给定计数后是均匀的，
    故采到的 τ 可以落在格内任意位置（亚格分辨），不需要额外假设。
    """

    def intensity(times: FloatArray) -> FloatArray:
        index = np.floor(times / d_tau + TAU_INDEX_EPS).astype(np.intp)
        np.clip(index, 0, t_bins - 1, out=index)
        return np.asarray(rate_row[index], dtype=np.float64)

    return intensity


def block_cells(config: ThinningConfig, grid: FieldGrid) -> int:
    """分块长度（格数）：`block_beats` 经 τ 格宽折算；默认 **1 拍**。

    默认值写成 `TAU_GRID_DT * SUBDIVISIONS_PER_BEAT`（= 1 拍，由契约不变量 I1 保证）
    而不是字面量 1.0：块长是**时间量**，它的取值必须能追溯到契约常量。
    块长决定上界的松紧：块越大上界越松、拒绝率越高（空场 + 尖峰时尤其明显），
    因此 1 拍是"上界够紧、块内速率又近似平稳"的折中。
    """
    beats = (
        TAU_GRID_DT * SUBDIVISIONS_PER_BEAT if config.block_beats is None else config.block_beats
    )
    return max(1, round(beats / grid.d_tau))


def sample_mark(
    slab: FloatArray,
    rng: np.random.Generator,
    *,
    mode: MarkMode = "joint",
) -> tuple[int, int, int]:
    """在一个 τ 格的 `(X, S, C)` 片上采样标记，返回 `(x_bin, side_index, channel)`。

    - "joint"（默认）：在整片上归一化后一次采样 —— 与"在乘积空间上直接 thinning"
      严格等价（条件分布的正确形式）；
    - "factorized"：逐轴取边缘后独立采样（plan §9-4 的对照臂，边缘分布不同）。
    """
    x_bins, sides, channels = slab.shape
    total = float(slab.sum())
    if total <= 0.0:
        raise ValueError("标记片总强度为 0：该格无事件可采样（调用方应先按速率跳过）")
    if mode == "joint":
        flat = np.asarray(slab.reshape(-1) / total, dtype=np.float64)
        index = int(rng.choice(flat.size, p=flat))
        x_bin, side, channel = np.unravel_index(index, slab.shape)
        return int(x_bin), int(side), int(channel)
    if mode == "factorized":
        px = np.asarray(slab.sum(axis=(1, 2)) / total, dtype=np.float64)
        ps = np.asarray(slab.sum(axis=(0, 2)) / total, dtype=np.float64)
        pc = np.asarray(slab.sum(axis=(0, 1)) / total, dtype=np.float64)
        return (
            int(rng.choice(x_bins, p=px)),
            int(rng.choice(sides, p=ps)),
            int(rng.choice(channels, p=pc)),
        )
    raise ValueError(f"未知的 mark_mode：{mode!r}")


def _apply_hardcore_inhibition(
    slab: FloatArray,
    *,
    x_bin: int,
    side_ch: int,
    orig_channel: int,
    active_channels: tuple[int, ...],
    sub_of_channel: dict[int, int],
    refrac_bins: int,
    x_bins: int,
) -> None:
    """在 `(X, S, C_active)` 上施加音符贴图硬核排斥，并豁免合法的精确同坐标复合叠键。"""
    lo = max(0, x_bin - refrac_bins)
    hi = min(x_bins, x_bin + refrac_bins + 1)
    if orig_channel == HOLD_END_CHANNEL:
        slab[lo:hi, side_ch, sub_of_channel[orig_channel]] = 0.0
        return
    saved_here = slab[x_bin, side_ch, :].copy()
    for c_sub, ch_id in enumerate(active_channels):
        if ch_id != HOLD_END_CHANNEL:
            slab[lo:hi, side_ch, c_sub] = 0.0
    tap_c = int(CHANNEL_INDEX[NoteType.TAP])
    drag_c = int(CHANNEL_INDEX[NoteType.DRAG])
    flick_c = int(CHANNEL_INDEX[NoteType.FLICK])
    if orig_channel == tap_c:
        for partner in (drag_c, flick_c):
            if partner in sub_of_channel:
                p_sub = sub_of_channel[partner]
                slab[x_bin, side_ch, p_sub] = saved_here[p_sub]
    elif orig_channel in (drag_c, flick_c) and tap_c in sub_of_channel:
        t_sub = sub_of_channel[tap_c]
        slab[x_bin, side_ch, t_sub] = saved_here[t_sub]


def _draw_bin_taus_poisson(
    line_rate: FloatArray,
    *,
    grid: FieldGrid,
    cells: int,
    settings: ThinningConfig,
    rng: np.random.Generator,
) -> tuple[dict[int, list[float]], int, int]:
    """经典分块泊松 thinning 产出逐 τ 格事件时刻列表，并累计候选/重采样计数。"""
    d_tau = grid.d_tau
    intensity = _step_intensity(line_rate, d_tau, grid.t_bins)
    by_bin: dict[int, list[float]] = defaultdict(list)
    n_candidates = 0
    n_restarts = 0
    for start in range(0, grid.t_bins, cells):
        stop = min(grid.t_bins, start + cells)
        bound = float(np.max(line_rate[start:stop])) * settings.safety
        if bound <= 0.0:
            continue
        result = ogata_thinning(
            intensity,
            float(start) * d_tau,
            float(stop) * d_tau,
            upper_bound=bound,
            rng=rng,
            bound_policy=settings.bound_policy,
            max_restarts=settings.max_restarts,
        )
        n_candidates += result.n_candidates
        n_restarts += result.n_restarts
        for tau in result.times:
            cell = int(np.floor(float(tau) / d_tau + TAU_INDEX_EPS))
            cell = min(max(cell, 0), grid.t_bins - 1)
            by_bin[cell].append(float(tau))
    return by_bin, n_candidates, n_restarts


def _resolve_coupled_hold_ends(
    *,
    line_id: int,
    line_sampled: list[tuple[int, FieldEvent]],
    values: FloatArray,
    vols: FloatArray,
    grid: FieldGrid,
    spec: ChartFieldSpec,
    hold_fiber_tol_bins: int,
    max_hold_bins: int,
    rng: np.random.Generator,
) -> list[FieldEvent]:
    """为同一条判定线已抽中的 HOLD 起点，沿 `(line_id, x±tol, side)` 纤维后向解析 HOLD_END。"""
    hold_c = int(CHANNEL_INDEX[NoteType.HOLD])
    d_tau = grid.d_tau
    resolved: list[FieldEvent] = []
    for t_idx, ev in line_sampled:
        if ev.channel != hold_c:
            continue
        sb = side_index(ev.side)
        t_hi = min(grid.t_bins, t_idx + max_hold_bins + 1)
        for t_next, ev_next in line_sampled:
            if (
                t_next > t_idx
                and ev_next.side == ev.side
                and abs(ev_next.x_bin - ev.x_bin) <= hold_fiber_tol_bins
            ):
                t_hi = min(t_hi, t_next)
                break
        if t_hi <= t_idx + 1:
            if t_idx + 1 >= grid.t_bins:
                continue
            t_hi = min(grid.t_bins, t_idx + 2)
        lo_x = max(0, ev.x_bin - hold_fiber_tol_bins)
        hi_x = min(spec.x_bins, ev.x_bin + hold_fiber_tol_bins + 1)
        he_slice = np.asarray(
            values[line_id, t_idx + 1 : t_hi, lo_x:hi_x, sb, HOLD_END_CHANNEL],
            dtype=np.float64,
        )
        he_weights = he_slice.sum(axis=1) * vols[t_idx + 1 : t_hi]
        w_sum = float(he_weights.sum())
        if w_sum > 0.0:
            dt_offset = int(rng.choice(he_weights.size, p=he_weights / w_sum)) + 1
            t_end_idx = t_idx + dt_offset
            resolved.append(
                FieldEvent(
                    line_id=line_id,
                    tau=(float(t_end_idx) + 0.5) * d_tau,
                    x_bin=ev.x_bin,
                    side=ev.side,
                    channel=HOLD_END_CHANNEL,
                    confidence=ev.confidence,
                ),
            )
    return resolved


def _suppress_diffuse_silence_noise(
    active_lam: FloatArray,
    vols: FloatArray,
    *,
    active_channels: tuple[int, ...],
    settings: ThinningConfig,
    d_tau: float,
) -> float:
    """将孤立且极低强度的弥散背景起手尾噪声归零，返回被抑期望事件数总和。"""
    if settings.min_token_onset_mass <= 0.0 and settings.min_halfbeat_onset_mass <= 0.0:
        return 0.0
    onset_sub = [idx for idx, ch in enumerate(active_channels) if ch != HOLD_END_CHANNEL]
    if not onset_sub:
        return 0.0
    onset_tok = active_lam[..., onset_sub].sum(axis=(1, 2, 3)) * vols
    radius = max(1, round(_SILENCE_HALFBEAT_RADIUS_BEATS / d_tau))
    # 当窗口长度短于半拍卷积核时，截取居中切片使 nb_mass 与 onset_tok 严格等长
    full_conv = np.convolve(onset_tok, np.ones(2 * radius + 1, dtype=np.float64), mode="full")
    nb_mass = full_conv[radius : radius + onset_tok.size]
    quiet = (onset_tok < settings.min_token_onset_mass) & (
        nb_mass < settings.min_halfbeat_onset_mass
    )
    if not bool(np.any(quiet)):
        return 0.0
    suppressed = float(onset_tok[quiet].sum())
    for sub_idx in onset_sub:
        active_lam[quiet, :, :, sub_idx] = 0.0
    return suppressed


def _decode_thinning_physical(  # noqa: PLR0912, PLR0915
    values: FloatArray,
    grid: FieldGrid,
    spec: ChartFieldSpec,
    settings: ThinningConfig,
) -> tuple[list[FieldEvent], dict[str, float]]:
    """物理增强路径：支持 sub-Poisson 无偏计数、静默尾抑、硬核排斥抑制与纤维耦合 Hold 终点。"""
    cells = block_cells(settings, grid)
    d_tau = grid.d_tau
    vols = cell_volumes(grid)
    rng = np.random.default_rng(settings.seed)
    refrac_bins = (
        max(0, math.ceil(settings.refrac_width / spec.dx) - 1) if settings.refrac_width > 0.0 else 0
    )
    hold_fiber_tol_bins = max(1, round(RPE_NOTE_HALF_WIDTH / spec.dx))
    max_hold_bins = min(grid.t_bins, max(1, round(settings.max_hold_beats / d_tau)))

    n_channels = values.shape[-1]
    active_channels = tuple(
        ch for ch in range(n_channels) if not (settings.coupled_holds and ch == HOLD_END_CHANNEL)
    )
    sub_of_channel = {ch: idx for idx, ch in enumerate(active_channels)}

    events: list[FieldEvent] = []
    n_candidates = 0
    n_restarts = 0
    n_empty_lines = 0
    n_flank_rejected = 0
    suppressed_noise_mass = 0.0

    for line_id in range(values.shape[0]):
        active_lam = np.array(
            values[line_id][..., list(active_channels)], dtype=np.float64, copy=True
        )
        suppressed_noise_mass += _suppress_diffuse_silence_noise(
            active_lam,
            vols,
            active_channels=active_channels,
            settings=settings,
            d_tau=d_tau,
        )
        tok_expected = active_lam.sum(axis=(1, 2, 3)) * vols
        if float(tok_expected.sum()) <= 0.0:
            n_empty_lines += 1
            continue

        if settings.count_mode == "sub_poisson":
            by_bin: dict[int, list[float]] = {}
            for t_idx in np.flatnonzero(tok_expected > 0.0).tolist():
                lam_tok = float(tok_expected[t_idx])
                base_n = math.floor(lam_tok)
                n_draw = base_n + (1 if rng.random() < (lam_tok - base_n) else 0)
                n_candidates += n_draw
                if n_draw > 0:
                    by_bin[int(t_idx)] = [(float(t_idx) + 0.5) * d_tau] * n_draw
        else:
            line_rate = np.asarray(tok_expected / d_tau, dtype=np.float64)
            by_bin, cand_line, restart_line = _draw_bin_taus_poisson(
                line_rate,
                grid=grid,
                cells=cells,
                settings=settings,
                rng=rng,
            )
            n_candidates += cand_line
            n_restarts += restart_line

        line_sampled: list[tuple[int, FieldEvent]] = []
        for t_idx in sorted(by_bin):
            slab_cur = active_lam[t_idx].copy()
            m0 = float(slab_cur.sum())
            if m0 <= 0.0:
                continue
            conf = float(tok_expected[t_idx] / d_tau)
            for draw_i, tau_val in enumerate(by_bin[t_idx]):
                m_rem = float(slab_cur.sum())
                if m_rem <= 0.0:
                    break
                if (
                    refrac_bins > 0
                    and draw_i >= 1
                    and (m_rem / m0) < settings.flank_min_share
                    and rng.random() >= (m_rem / m0)
                ):
                    n_flank_rejected += 1
                    break
                xb, sb, c_sub = sample_mark(slab_cur, rng, mode=settings.mark_mode)
                cb = active_channels[c_sub]
                ev = FieldEvent(
                    line_id=line_id,
                    tau=tau_val,
                    x_bin=xb,
                    side=side_from_index(sb),
                    channel=cb,
                    confidence=conf,
                )
                line_sampled.append((t_idx, ev))
                if refrac_bins > 0:
                    _apply_hardcore_inhibition(
                        slab_cur,
                        x_bin=xb,
                        side_ch=sb,
                        orig_channel=cb,
                        active_channels=active_channels,
                        sub_of_channel=sub_of_channel,
                        refrac_bins=refrac_bins,
                        x_bins=spec.x_bins,
                    )

        events.extend(ev for _t, ev in line_sampled)
        if settings.coupled_holds:
            events.extend(
                _resolve_coupled_hold_ends(
                    line_id=line_id,
                    line_sampled=line_sampled,
                    values=values,
                    vols=vols,
                    grid=grid,
                    spec=spec,
                    hold_fiber_tol_bins=hold_fiber_tol_bins,
                    max_hold_bins=max_hold_bins,
                    rng=rng,
                ),
            )

    events.sort(
        key=lambda event: (event.line_id, event.tau, event.x_bin, int(event.side), event.channel),
    )
    stats = {
        "d2_seed": float(settings.seed),
        "d2_safety": float(settings.safety),
        "d2_block_cells": float(cells),
        "d2_mark_mode_joint": 1.0 if settings.mark_mode == "joint" else 0.0,
        "d2_sub_poisson": 1.0 if settings.count_mode == "sub_poisson" else 0.0,
        "d2_refrac_bins": float(refrac_bins),
        "d2_coupled_holds": 1.0 if settings.coupled_holds else 0.0,
        "d2_n_flank_rejected": float(n_flank_rejected),
        "d2_suppressed_noise_mass": float(suppressed_noise_mass),
        "d2_n_candidates": float(n_candidates),
        "d2_n_events": float(len(events)),
        "d2_n_restarts": float(n_restarts),
        "d2_n_empty_lines": float(n_empty_lines),
    }
    return events, stats


def _decode_thinning_chord_copula(  # noqa: PLR0912, PLR0915
    values: FloatArray,
    chord_probs: FloatArray,
    grid: FieldGrid,
    spec: ChartFieldSpec,
    settings: ThinningConfig,
) -> tuple[list[FieldEvent], dict[str, float]]:
    """RFC-0057 舞台级多押离散 Copula 解码：在高多押置信时间片上破除单线独立亚泊松多押天花板。"""
    cells = block_cells(settings, grid)
    d_tau = grid.d_tau
    vols = cell_volumes(grid)
    rng = np.random.default_rng(settings.seed)
    refrac_bins = (
        max(0, math.ceil(settings.refrac_width / spec.dx) - 1) if settings.refrac_width > 0.0 else 0
    )
    hold_fiber_tol_bins = max(1, round(RPE_NOTE_HALF_WIDTH / spec.dx))
    max_hold_bins = min(grid.t_bins, max(1, round(settings.max_hold_beats / d_tau)))

    k_lines, t_bins, x_bins, _sides, n_channels = values.shape
    active_channels = tuple(
        ch for ch in range(n_channels) if not (settings.coupled_holds and ch == HOLD_END_CHANNEL)
    )
    sub_of_channel = {ch: idx for idx, ch in enumerate(active_channels)}
    active_all = np.array(values[..., list(active_channels)], dtype=np.float64, copy=True)

    suppressed_noise_mass = 0.0
    n_empty_lines = 0
    for k_i in range(k_lines):
        suppressed_noise_mass += _suppress_diffuse_silence_noise(
            active_all[k_i],
            vols,
            active_channels=active_channels,
            settings=settings,
            d_tau=d_tau,
        )
        if float(active_all[k_i].sum()) <= 0.0:
            n_empty_lines += 1

    stage_mu = active_all.sum(axis=(0, 2, 3, 4)) * vols
    p_ge2 = chord_probs[:, 2] + chord_probs[:, 3]
    is_copula_t = (stage_mu >= float(settings.chord_min_stage_mass)) & (
        p_ge2 >= float(settings.chord_p_ge2_threshold)
    )

    per_line_sampled: dict[int, list[tuple[int, FieldEvent]]] = defaultdict(list)
    n_candidates = 0
    n_flank_rejected = 0
    n_copula_slices = 0

    for t_idx in range(t_bins):
        tau_val = (float(t_idx) + 0.5) * d_tau
        if bool(is_copula_t[t_idx]):
            n_copula_slices += 1
            pc = chord_probs[t_idx]
            p_pos = np.array([pc[1], pc[2], pc[3]], dtype=np.float64)
            p_pos_sum = float(p_pos.sum())
            if p_pos_sum > 1e-9:
                p_pos = p_pos / p_pos_sum
                e_chord = float(
                    p_pos[0] + 2.0 * p_pos[1] + _CHORD_BUCKET_GE3_MEAN * p_pos[2],
                )
            else:
                e_chord = float(stage_mu[t_idx])
            mu_blend = float(stage_mu[t_idx]) + float(settings.chord_copula_alpha) * max(
                0.0,
                e_chord - float(stage_mu[t_idx]),
            )
            mu_blend = min(mu_blend, _CHORD_MAX_STAGE_CONCURRENCY)
            base_n = math.floor(mu_blend)
            n_draw = base_n + (1 if rng.random() < (mu_blend - base_n) else 0)
            n_candidates += n_draw
            if n_draw <= 0:
                continue
            work = active_all[:, t_idx, :, :, :].copy()
            conf = float(stage_mu[t_idx] / d_tau)
            for _ in range(n_draw):
                flat = work.reshape(-1)
                tot = float(flat.sum())
                if tot <= 1e-12:
                    break
                pick = int(rng.choice(flat.size, p=flat / tot))
                k_u, x_u, s_u, c_u = np.unravel_index(pick, work.shape)
                k_int, x_int, s_int, c_sub_int = int(k_u), int(x_u), int(s_u), int(c_u)
                ch_orig = active_channels[c_sub_int]
                ev = FieldEvent(
                    line_id=k_int,
                    tau=tau_val,
                    x_bin=x_int,
                    side=side_from_index(s_int),
                    channel=ch_orig,
                    confidence=conf,
                )
                per_line_sampled[k_int].append((t_idx, ev))
                if refrac_bins > 0:
                    _apply_hardcore_inhibition(
                        work[k_int],
                        x_bin=x_int,
                        side_ch=s_int,
                        orig_channel=ch_orig,
                        active_channels=active_channels,
                        sub_of_channel=sub_of_channel,
                        refrac_bins=refrac_bins,
                        x_bins=x_bins,
                    )
                else:
                    work[k_int, x_int, s_int, c_sub_int] = 0.0
            continue

        for k_i in range(k_lines):
            lam_tok = float(active_all[k_i, t_idx].sum() * vols[t_idx])
            if lam_tok <= 0.0:
                continue
            base_n = math.floor(lam_tok)
            n_draw = base_n + (1 if rng.random() < (lam_tok - base_n) else 0)
            n_candidates += n_draw
            if n_draw <= 0:
                continue
            slab_cur = active_all[k_i, t_idx].copy()
            m0 = float(slab_cur.sum())
            if m0 <= 0.0:
                continue
            conf = float(lam_tok / d_tau)
            for draw_i in range(n_draw):
                m_rem = float(slab_cur.sum())
                if m_rem <= 0.0:
                    break
                if (
                    refrac_bins > 0
                    and draw_i >= 1
                    and (m_rem / m0) < settings.flank_min_share
                    and rng.random() >= (m_rem / m0)
                ):
                    n_flank_rejected += 1
                    break
                xb, sb, c_sub = sample_mark(slab_cur, rng, mode=settings.mark_mode)
                cb = active_channels[c_sub]
                ev = FieldEvent(
                    line_id=k_i,
                    tau=tau_val,
                    x_bin=xb,
                    side=side_from_index(sb),
                    channel=cb,
                    confidence=conf,
                )
                per_line_sampled[k_i].append((t_idx, ev))
                if refrac_bins > 0:
                    _apply_hardcore_inhibition(
                        slab_cur,
                        x_bin=xb,
                        side_ch=sb,
                        orig_channel=cb,
                        active_channels=active_channels,
                        sub_of_channel=sub_of_channel,
                        refrac_bins=refrac_bins,
                        x_bins=x_bins,
                    )

    events: list[FieldEvent] = []
    for k_i in range(k_lines):
        ls = sorted(per_line_sampled.get(k_i, []), key=lambda item: item[0])
        if not ls:
            continue
        events.extend(ev for _t, ev in ls)
        if settings.coupled_holds:
            events.extend(
                _resolve_coupled_hold_ends(
                    line_id=k_i,
                    line_sampled=ls,
                    values=values,
                    vols=vols,
                    grid=grid,
                    spec=spec,
                    hold_fiber_tol_bins=hold_fiber_tol_bins,
                    max_hold_bins=max_hold_bins,
                    rng=rng,
                ),
            )

    events.sort(
        key=lambda event: (event.line_id, event.tau, event.x_bin, int(event.side), event.channel),
    )
    stats = {
        "d2_seed": float(settings.seed),
        "d2_safety": float(settings.safety),
        "d2_block_cells": float(cells),
        "d2_mark_mode_joint": 1.0 if settings.mark_mode == "joint" else 0.0,
        "d2_sub_poisson": 1.0,
        "d2_refrac_bins": float(refrac_bins),
        "d2_coupled_holds": 1.0 if settings.coupled_holds else 0.0,
        "d2_n_flank_rejected": float(n_flank_rejected),
        "d2_suppressed_noise_mass": float(suppressed_noise_mass),
        "d2_copula_slices": float(n_copula_slices),
        "d2_n_candidates": float(n_candidates),
        "d2_n_events": float(len(events)),
        "d2_n_restarts": 0.0,
        "d2_n_empty_lines": float(n_empty_lines),
    }
    return events, stats


def decode_thinning(
    lam: object,
    grid: FieldGrid,
    spec: ChartFieldSpec,
    *,
    config: ThinningConfig | None = None,
    chord_probs: object | None = None,
) -> tuple[list[FieldEvent], dict[str, float]]:
    """D2：从强度场用 thinning 解出标记点 + 诊断统计（`(events, stats)`）。"""
    settings = ThinningConfig() if config is None else config
    values = to_numpy(lam)
    assert_field_shape(values, spec)
    if grid.t_bins <= 0 or not grid.bpm_points:
        raise ValueError("decode_thinning 需要已绑定时间轴的网格（t_bins > 0）")
    grid.assert_grid()
    spec.assert_grid()

    if settings.chord_copula and chord_probs is not None:
        cp = np.asarray(to_numpy(chord_probs), dtype=np.float64)
        if cp.shape != (grid.t_bins, 4):
            raise ValueError(
                f"chord_probs 必须是 (T={grid.t_bins}, 4)，得到 {cp.shape}",
            )
        return _decode_thinning_chord_copula(values, cp, grid, spec, settings)

    if (
        settings.count_mode == "sub_poisson"
        or settings.refrac_width > 0.0
        or settings.coupled_holds
        or settings.min_token_onset_mass > 0.0
        or settings.min_halfbeat_onset_mass > 0.0
    ):
        return _decode_thinning_physical(values, grid, spec, settings)

    rates = tau_rate_per_beat(values, grid)
    cells = block_cells(settings, grid)
    d_tau = grid.d_tau
    rng = np.random.default_rng(settings.seed)

    events: list[FieldEvent] = []
    n_candidates = 0
    n_restarts = 0
    n_empty_lines = 0
    for line_id in range(values.shape[0]):
        line_rate = np.asarray(rates[line_id], dtype=np.float64)
        if float(line_rate.sum()) <= 0.0:
            n_empty_lines += 1
            continue
        intensity = _step_intensity(line_rate, d_tau, grid.t_bins)
        for start in range(0, grid.t_bins, cells):
            stop = min(grid.t_bins, start + cells)
            bound = float(np.max(line_rate[start:stop])) * settings.safety
            if bound <= 0.0:
                continue
            result = ogata_thinning(
                intensity,
                float(start) * d_tau,
                float(stop) * d_tau,
                upper_bound=bound,
                rng=rng,
                bound_policy=settings.bound_policy,
                max_restarts=settings.max_restarts,
            )
            n_candidates += result.n_candidates
            n_restarts += result.n_restarts
            for tau in result.times:
                cell = int(np.floor(float(tau) / d_tau + TAU_INDEX_EPS))
                cell = min(max(cell, 0), grid.t_bins - 1)
                slab = np.asarray(values[line_id, cell], dtype=np.float64)
                x_bin, side_channel, channel = sample_mark(
                    slab,
                    rng,
                    mode=settings.mark_mode,
                )
                events.append(
                    FieldEvent(
                        line_id=line_id,
                        tau=float(tau),
                        x_bin=x_bin,
                        side=side_from_index(side_channel),
                        channel=channel,
                        confidence=float(line_rate[cell]),
                    ),
                )
    events.sort(
        key=lambda event: (event.line_id, event.tau, event.x_bin, int(event.side), event.channel),
    )
    stats = {
        "d2_seed": float(settings.seed),
        "d2_safety": float(settings.safety),
        "d2_block_cells": float(cells),
        "d2_mark_mode_joint": 1.0 if settings.mark_mode == "joint" else 0.0,
        "d2_n_candidates": float(n_candidates),
        "d2_n_events": float(len(events)),
        "d2_n_restarts": float(n_restarts),
        "d2_n_empty_lines": float(n_empty_lines),
    }
    return events, stats


__all__ = [
    "BOUND_REL_TOL",
    "DEFAULT_FLANK_MIN_SHARE",
    "DEFAULT_MAX_HOLD_BEATS",
    "DEFAULT_PHYSICAL_MIN_HALFBEAT_ONSET_MASS",
    "DEFAULT_PHYSICAL_MIN_TOKEN_ONSET_MASS",
    "BoundPolicy",
    "CountMode",
    "IntensityFn",
    "MarkMode",
    "ThinningBoundError",
    "ThinningConfig",
    "ThinningResult",
    "block_cells",
    "decode_thinning",
    "ogata_thinning",
    "sample_mark",
]
