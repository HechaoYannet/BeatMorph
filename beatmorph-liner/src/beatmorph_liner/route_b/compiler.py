"""Route B v2 `father` 刚体虚拟摄像机 + 人类高对比多线法则 RPE 编译器（Round-4）。

严格遵循千谱高分人类谱实证法则与 Phira (`prpr`) 零黑屏引擎契约：
- **单线主导（Single-Line Dominance）**：全曲 `~75–85%` 仅保持单一清晰主工作线（`WorkLine_1`）
  常亮，绝不出现 3 条工作线同屏常亮（`vis_work >= 3 == 0%`、`w35_f3p == 0%`）；
- **高对比 2 线舞台（仅 `~10–14.5%` 高潮/副歌窗）**：彻底废除中部锐角剪刀叠线，按曲式轮换真实人类
  4 大高对比零交错多线原型（`TOP_BOTTOM` 天地线、`CRADLE_V` 凸摇篮左右分翼、`ORTHOGONAL_L`
  正交底线+侧墙、`SIDEWALL_DUAL` 左右侧墙对向）+ `~7–10%` 纯单线交替接力（`SOLO_HANDOFF`）；
- **隐身零鞭打换位（Hidden-Repose Zero Angular Whip）**：`WorkLine_2` / `WorkLine_3` 的一切
  `90°/180°` 姿态切换均严格发生在 `alpha == 0` 暗窗内部，显身期间绝无剧烈旋转甩鞭；
  且 `WorkLine_1` 全程角度温和（`<= 42°`），保留 1–2 处纯单线高潮标志性运镜与 `G6` 节拍回弹；
- **5 大音乐条件装饰母题 + 正交影院侧柱**：`HORIZON_SHOCKWAVE` / `CURTAIN_GATES` /
  `ROTATING_FAN_G4` / `CONVERGING_GUIDE_G5` / `DIAGONAL_SLASH`，自动规避与当前多线模式平行冲突；
- **Phira 引擎硬不变量**：`META.RPEVersion = 140`，全层全非空轨自 exact `[0, 0, 1]` 无空洞覆盖，
  L1 绝不写出冗余 `alpha`/`speed` 轨，所有秒↔拍换算严格经 `seconds_to_tau` + `beat_from_tau`。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    Beat,
    BpmPoint,
    ChartMeta,
    EventKeyframe,
    EventLayer,
    JudgeLine,
    LegalityReport,
    PhigrosChart,
)
from beatmorph.decoder import LegalityConfig, note_is_scorable, postprocess_chart
from beatmorph.field.grid import seconds_to_tau
from beatmorph.io.formats.rpejson.writer import beat_from_tau
from beatmorph_liner.route_b.decor_engine import DecorCompileStats, compile_director_decor
from beatmorph_liner.route_b.rag_library import HumanMotifRagIndex
from beatmorph_liner.route_b.scene_ir import ChoreographyDirectorPlan, WorkStageOverride
from beatmorph_liner.route_b.schema import (
    FINE_DT_S,
    FINE_SUBSTEPS,
    MAX_G8_SLOTS,
    NUM_WORK_LINES,
    ROT_NORM_DEG,
    STEP_DT_S,
    STEP_RATE_HZ,
    AudioStructure,
    DirectorSection,
    GlobalControlSheet,
    RouteBPrediction,
    StageArchetype,
)

# RPE 缓动编号（A 级规范：beatmorph.core.contracts.phigros.EASING_FUNCS）
_EASE_LINEAR: int = 1
_EASE_OUT_QUAD: int = 4
_EASE_IN_QUAD: int = 5
_EASE_IN_OUT_SINE: int = 6
_EASE_OUT_CUBIC: int = 8
_EASE_IN_CUBIC: int = 9
_EASE_OUT_CIRC: int = 18

#: 标准 RPE 格式版本（对齐 Phira `prpr` 真实谱面规范）
DEFAULT_RPE_VERSION: int = 140
#: 标准可读音符流速（处于 Phigros 舒适带 [4.5, 18.5] 中央）
DEFAULT_WORK_SPEED: float = 10.0

#: 5 大音乐条件装饰母题标识
MOTIF_HORIZON_SHOCKWAVE: str = "HORIZON_SHOCKWAVE"
MOTIF_CURTAIN_GATES: str = "CURTAIN_GATES"
MOTIF_ROTATING_FAN_G4: str = "ROTATING_FAN_G4"
MOTIF_CONVERGING_GUIDE_G5: str = "CONVERGING_GUIDE_G5"
MOTIF_DIAGONAL_SLASH: str = "DIAGONAL_SLASH"

#: 人类高对比多线与单线接力舞台模式标识
STAGE_SINGLE_W1: str = "SINGLE_W1"
STAGE_TOP_BOTTOM: str = "TOP_BOTTOM"
STAGE_CRADLE_V: str = "CRADLE_V"
STAGE_ORTHO_L_RIGHT: str = "ORTHOGONAL_L_RIGHT"
STAGE_ORTHO_L_LEFT: str = "ORTHOGONAL_L_LEFT"
STAGE_SIDEWALL_DUAL: str = "SIDEWALL_DUAL"
STAGE_SOLO_HANDOFF_CEIL: str = "SOLO_HANDOFF_CEIL"
STAGE_SOLO_HANDOFF_WALL: str = "SOLO_HANDOFF_WALL"
STAGE_SOLO_HANDOFF_DIAG: str = "SOLO_HANDOFF_DIAG"

_DUAL_W1_W2_MODES: frozenset[str] = frozenset(
    {STAGE_TOP_BOTTOM, STAGE_CRADLE_V, STAGE_ORTHO_L_RIGHT, STAGE_ORTHO_L_LEFT},
)
_DUAL_ALL_MODES: frozenset[str] = _DUAL_W1_W2_MODES | frozenset({STAGE_SIDEWALL_DUAL})
_SOLO_HANDOFF_MODES: frozenset[str] = frozenset(
    {STAGE_SOLO_HANDOFF_CEIL, STAGE_SOLO_HANDOFF_WALL, STAGE_SOLO_HANDOFF_DIAG},
)
_W1_OFF_MODES: frozenset[str] = _SOLO_HANDOFF_MODES | frozenset({STAGE_SIDEWALL_DUAL})
_WALL_MODES: frozenset[str] = frozenset(
    {STAGE_ORTHO_L_RIGHT, STAGE_ORTHO_L_LEFT, STAGE_SIDEWALL_DUAL, STAGE_SOLO_HANDOFF_WALL},
)
_CEIL_MODES: frozenset[str] = frozenset({STAGE_TOP_BOTTOM, STAGE_SOLO_HANDOFF_CEIL})

_G8_POOL_SIZE: int = 6
_FRAME_POOL_SIZE: int = MAX_G8_SLOTS - _G8_POOL_SIZE
_ZERO_BEAT: Beat = Beat(i=0, n=0, d=1)
_WINDOW_MIN_GAP_S: float = 1.50
_MAX_DUAL_FRAC: float = 0.145
_MAX_SOLO_FRAC: float = 0.105


@dataclass(frozen=True, slots=True)
class StageWindow:
    """单个高对比多线或单线接力舞台时间窗（精确物理秒）。"""

    start_s: float
    end_s: float
    mode: str
    section_id: int
    twin_group_id: int = -1
    wall_sign: float = 1.0

    @property
    def duration_s(self) -> float:
        return float(self.end_s - self.start_s)


@dataclass(frozen=True, slots=True)
class CompiledRigStats:
    """编译期物理遥测（供日志与报告记录，不含评测逻辑）。"""

    n_working_lines: int
    n_decor_lines: int
    n_g8_accents: int
    n_g8_mirror_pairs: int
    n_frame_windows: int
    n_cam_recoils: int
    n_work_g6_pulses: int
    peak_simultaneous_g8: int
    cam_x_range_px: tuple[float, float]
    cam_y_range_px: tuple[float, float]
    cam_rot_range_deg: tuple[float, float]
    work_active_fracs: tuple[float, ...]
    father_dag_acyclic: bool
    n_g4_rotating_accents: int = 0
    n_setpieces: int = 0
    g8_motif_counts: tuple[tuple[str, int], ...] = ()
    multiline_mode_counts: tuple[tuple[str, int], ...] = ()
    decor_stats: DecorCompileStats | None = None


@dataclass(frozen=True, slots=True)
class _StageMacroArc:
    """按曲式原型、多线窗阻尼与 1–2 处单线高潮运镜生成的宏观舞台弧。"""

    cam_pan_gain: NDArray[np.float64]
    cam_rot_limit: NDArray[np.float64]
    w1_stage_y_px: NDArray[np.float64]
    w1_stage_rot_deg: NDArray[np.float64]
    w1_max_rot_deg: NDArray[np.float64]
    n_setpieces: int


@dataclass(frozen=True, slots=True)
class _AccentMotionSpec:
    """单条瞬态装饰线的运动、旋转与透明度包络参数。"""

    start_x: float
    start_y: float
    end_x: float
    end_y: float
    start_rot: float
    end_rot: float
    ease_motion: int
    ease_rot: int
    converging_alpha: bool


def canonical_stage_mode(mode: str) -> str:
    """将细粒度舞台模式归并为 5 类规范统计名。"""
    if mode in {STAGE_ORTHO_L_RIGHT, STAGE_ORTHO_L_LEFT}:
        return "ORTHOGONAL_L"
    if mode in _SOLO_HANDOFF_MODES:
        return "SOLO_HANDOFF"
    return mode


def _beat_at(t_s: float, bpm_points: Sequence[BpmPoint]) -> Beat:
    """精确物理秒 -> RPE Beat 三元组（唯一换算入口：seconds_to_tau + beat_from_tau）。"""
    tau = max(0.0, float(seconds_to_tau(max(0.0, float(t_s)), bpm_points)))
    return beat_from_tau(tau)


def _kf_start_float(kf: EventKeyframe) -> float:
    return float(kf.start) if isinstance(kf.start, int | float) else 0.0


def _smooth_1d(values: NDArray[np.float64], sigma_steps: float) -> NDArray[np.float64]:
    n = int(values.size)
    if n < 3 or sigma_steps <= 0.25:
        return values.copy()
    half = max(1, min(n - 1, round(3.0 * sigma_steps)))
    grid = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma_steps) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(values, (half, half), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float64)


def _const_track(value: float, end_beat: Beat) -> list[EventKeyframe]:
    resolved_end = end_beat if end_beat.to_beats() > 0.0 else Beat(i=1, n=0, d=1)
    return [
        EventKeyframe(
            start_time=_ZERO_BEAT,
            end_time=resolved_end,
            start=float(value),
            end=float(value),
            easing_type=_EASE_LINEAR,
        ),
    ]


def _ensure_full_timeline_coverage(
    kfs: Sequence[EventKeyframe],
    *,
    start_val: float,
    end_beat: Beat,
) -> list[EventKeyframe]:
    """硬不变量守卫：保证任意非空事件轨从 exact `[0, 0, 1]` 无空洞连续覆盖至 `end_beat`。"""
    resolved_end = end_beat if end_beat.to_beats() > 0.0 else Beat(i=1, n=0, d=1)
    if not kfs:
        return _const_track(start_val, resolved_end)

    ordered = sorted(kfs, key=lambda kf: (kf.start_time.to_beats(), kf.end_time.to_beats()))
    out: list[EventKeyframe] = []

    first_start = ordered[0].start_time
    if first_start.to_beats() > 0.0:
        out.append(
            EventKeyframe(
                start_time=_ZERO_BEAT,
                end_time=first_start,
                start=float(start_val),
                end=float(start_val),
                easing_type=_EASE_LINEAR,
            ),
        )

    for kf in ordered:
        cur = kf
        if out:
            prev = out[-1]
            prev_end_b = prev.end_time.to_beats()
            cur_start_b = cur.start_time.to_beats()
            if cur_start_b > prev_end_b:
                out.append(
                    EventKeyframe(
                        start_time=prev.end_time,
                        end_time=cur.start_time,
                        start=prev.end,
                        end=prev.end,
                        easing_type=_EASE_LINEAR,
                    ),
                )
            elif cur_start_b < prev_end_b:
                cur = cur.model_copy(update={"start_time": prev.end_time})
        if cur.end_time.to_beats() > cur.start_time.to_beats():
            out.append(cur)

    if not out:
        return _const_track(start_val, resolved_end)

    last = out[-1]
    if last.end_time.to_beats() < resolved_end.to_beats():
        out.append(
            EventKeyframe(
                start_time=last.end_time,
                end_time=resolved_end,
                start=last.end,
                end=last.end,
                easing_type=_EASE_LINEAR,
            ),
        )
    return out


def _select_musical_knots(
    values: NDArray[np.float64],
    *,
    boundary_steps: set[int],
    onset_steps: set[int],
    exact_steps: set[int] | None = None,
    min_gap: int = 2,
    max_gap: int = 6,
) -> list[int]:
    """按曲率极值、乐段边界与音频重音选择平滑关键帧节点；`exact_steps` 无视 `min_gap` 强制落点。"""
    n = int(values.size)
    if n <= 2:
        return list(range(n))
    forced = exact_steps if exact_steps is not None else set()
    knots = [0]
    last = 0
    for t in range(1, n - 1):
        if t in forced:
            knots.append(t)
            last = t
            continue
        gap = t - last
        if gap < min_gap:
            continue
        is_extremum = (values[t] - values[t - 1]) * (values[t + 1] - values[t]) <= 0.0 and abs(
            values[t] - values[last],
        ) > 1e-3
        is_must = gap >= max_gap or t in boundary_steps or (t in onset_steps and gap >= min_gap)
        if is_extremum or is_must:
            knots.append(t)
            last = t
    if knots[-1] != n - 1:
        knots.append(n - 1)
    return knots


def _pick_motion_easing(
    values: NDArray[np.float64],
    k0: int,
    k1: int,
    *,
    is_onset_start: bool,
) -> int:
    """按区间速度包络选择物理缓动（急停 OutCubic/OutQuad、蓄力 InQuad、平滑 InOutSine）。"""
    dv = float(values[k1] - values[k0])
    if abs(dv) < 1e-4:
        return _EASE_LINEAR
    if k1 - k0 <= 1:
        return _EASE_LINEAR
    if is_onset_start:
        return _EASE_OUT_CUBIC
    if k1 - k0 >= 3:
        mid = (k0 + k1) // 2
        frac_first = abs(float(values[mid] - values[k0])) / max(abs(dv), 1e-6)
        if frac_first >= 0.62:
            return _EASE_OUT_QUAD
        if frac_first <= 0.38:
            return _EASE_IN_QUAD
    return _EASE_IN_OUT_SINE


def _compile_eased_track(
    values: NDArray[np.float64],
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    *,
    boundary_steps: set[int],
    onset_steps: set[int],
    exact_steps: set[int] | None = None,
    min_gap: int = 2,
    max_gap: int = 6,
) -> list[EventKeyframe]:
    """将 4 Hz 连续曲线压缩编译为自 `[0, 0, 1]` 起无空洞的 C1 平滑非线性缓动 RPE 轨。"""
    n = int(values.size)
    end_beat = _beat_at(duration_s, bpm_points)
    if n == 0:
        return _const_track(0.0, end_beat)
    knots = _select_musical_knots(
        values,
        boundary_steps=boundary_steps,
        onset_steps=onset_steps,
        exact_steps=exact_steps,
        min_gap=min_gap,
        max_gap=max_gap,
    )
    kfs: list[EventKeyframe] = []
    for a, b in pairwise(knots):
        t0 = 0.0 if a == 0 else float(a) * STEP_DT_S
        t1 = duration_s if b == n - 1 else float(b) * STEP_DT_S
        b0 = _ZERO_BEAT if a == 0 else _beat_at(t0, bpm_points)
        b1 = _beat_at(t1, bpm_points)
        if b1.to_beats() <= b0.to_beats():
            continue
        v0 = float(values[a])
        v1 = float(values[b])
        easing = _pick_motion_easing(values, a, b, is_onset_start=(a in onset_steps))
        kfs.append(
            EventKeyframe(
                start_time=b0,
                end_time=b1,
                start=round(v0, 3),
                end=round(v1, 3),
                easing_type=easing,
            ),
        )
    return _ensure_full_timeline_coverage(
        kfs, start_val=round(float(values[0]), 3), end_beat=end_beat
    )


def _window_overlaps(
    t0: float, t1: float, existing: Sequence[StageWindow], *, gap_s: float = _WINDOW_MIN_GAP_S
) -> bool:
    return any(not (t1 + gap_s <= w.start_s or t0 >= w.end_s + gap_s) for w in existing)


def _pick_next_dual_mode(
    used_modes: list[str],
    *,
    twin_group_id: int,
    twin_modes: dict[int, str],
) -> str:
    if twin_group_id >= 0 and twin_group_id in twin_modes:
        return twin_modes[twin_group_id]
    order = (
        STAGE_TOP_BOTTOM,
        STAGE_CRADLE_V,
        STAGE_ORTHO_L_RIGHT,
        STAGE_SIDEWALL_DUAL,
        STAGE_ORTHO_L_LEFT,
    )
    for cand in order:
        if cand not in used_modes:
            if twin_group_id >= 0:
                twin_modes[twin_group_id] = cand
            return cand
    picked = order[len(used_modes) % len(order)]
    if twin_group_id >= 0:
        twin_modes[twin_group_id] = picked
    return picked


def _free_window_start(t_lo: float, t_hi: float, existing: Sequence[StageWindow]) -> float:
    cur = t_lo
    for w in sorted(existing, key=lambda item: item.start_s):
        if w.end_s + _WINDOW_MIN_GAP_S > cur and w.start_s - _WINDOW_MIN_GAP_S < t_hi:
            cur = max(cur, w.end_s + _WINDOW_MIN_GAP_S)
    return cur


def _schedule_dual_windows(
    control_sheet: GlobalControlSheet,
) -> list[StageWindow]:
    """在高潮/核心副歌调度总占比 `<= 14.5%` 的高对比 2 线舞台窗（轮换 4 大人类多线原型）。"""
    duration_s = float(control_sheet.duration_s)
    max_dual_s = _MAX_DUAL_FRAC * duration_s
    lo_bound, hi_bound = 2.5, duration_s - 2.25
    windows: list[StageWindow] = []
    used_modes: list[str] = []
    twin_modes: dict[int, str] = {}
    dual_used = 0.0

    def _try_add(t0: float, t1: float, mode: str, sec: DirectorSection) -> bool:
        nonlocal dual_used
        a, b = max(lo_bound, t0), min(hi_bound, t1)
        if (
            b - a < 2.25
            or dual_used + (b - a) > max_dual_s + 0.05
            or _window_overlaps(a, b, windows)
        ):
            return False
        windows.append(
            StageWindow(
                start_s=round(a, 3),
                end_s=round(b, 3),
                mode=mode,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
            ),
        )
        used_modes.append(mode)
        dual_used += b - a
        return True

    # 1. S3 爆发段优先分配 SIDEWALL_DUAL（2.5–3.5s 强冲击对向侧墙，WorkLine_1 隐匿）
    for sec in control_sheet.sections:
        if sec.archetype is StageArchetype.S3_KINETIC_BURST:
            _try_add(sec.start_s, min(sec.end_s, sec.start_s + 3.5), STAGE_SIDEWALL_DUAL, sec)

    # 2. S1 华彩段：自动避开前导 S3 暗缓冲，长段切分为两个高对比原型（天地线 + 摇篮分翼/正交L）
    s1_secs = sorted(
        [sec for sec in control_sheet.sections if sec.archetype is StageArchetype.S1_SYM_CLIMAX],
        key=lambda s: s.camera_energy,
        reverse=True,
    )
    for sec in s1_secs:
        rem = max_dual_s - dual_used
        eff_start = _free_window_start(sec.start_s + 0.25, sec.end_s - 0.25, windows)
        avail = (sec.end_s - 0.25) - eff_start
        if rem < 2.5 or avail < 2.5:
            continue
        if avail >= 10.0 and rem >= 8.5:
            sub1_len = min(5.2, 0.44 * avail)
            sub2_len = min(4.8, rem - sub1_len, avail - sub1_len - _WINDOW_MIN_GAP_S)
            m1 = _pick_next_dual_mode(
                used_modes, twin_group_id=sec.twin_group_id, twin_modes=twin_modes
            )
            if _try_add(eff_start, eff_start + sub1_len, m1, sec) and sub2_len >= 2.8:
                m2 = _pick_next_dual_mode(used_modes, twin_group_id=-1, twin_modes=twin_modes)
                t2_start = eff_start + sub1_len + _WINDOW_MIN_GAP_S
                _try_add(t2_start, t2_start + sub2_len, m2, sec)
        else:
            win_len = min(avail, rem, 6.0)
            t0 = eff_start + 0.5 * (avail - win_len)
            m = _pick_next_dual_mode(
                used_modes, twin_group_id=sec.twin_group_id, twin_modes=twin_modes
            )
            _try_add(t0, t0 + win_len, m, sec)

    # 3. 若 2 线预算仍有余量（确保覆盖 3–4 种高对比人类原型），在最高能 S6/S2 核心段补充子窗
    fallback_secs = sorted(
        [
            sec
            for sec in control_sheet.sections
            if sec.archetype
            in {StageArchetype.S6_DUAL_CAMERA_DRIVE, StageArchetype.S2_LAYERED_CAMERA}
            and sec.duration_s >= 6.0
        ],
        key=lambda s: (
            1 if s.archetype is StageArchetype.S6_DUAL_CAMERA_DRIVE else 0,
            s.camera_energy,
        ),
        reverse=True,
    )
    for sec in fallback_secs:
        rem = max_dual_s - dual_used
        if rem < 3.5 or len(windows) >= 4:
            break
        win_len = min(5.0, rem, 0.55 * sec.duration_s)
        t0 = sec.start_s + 0.5 * (sec.duration_s - win_len)
        m = _pick_next_dual_mode(used_modes, twin_group_id=sec.twin_group_id, twin_modes=twin_modes)
        _try_add(t0, t0 + win_len, m, sec)

    return windows


def _schedule_solo_handoff_windows(
    control_sheet: GlobalControlSheet,
    dual_windows: Sequence[StageWindow],
) -> list[StageWindow]:
    """在 S7/S6 乐段后半调度 `<= 10.5%` 的纯单线交替接力窗（`WorkLine_1` 隐匿、`WorkLine_2` 独奏）。"""
    duration_s = float(control_sheet.duration_s)
    max_solo_s = _MAX_SOLO_FRAC * duration_s
    max_count = 3 if duration_s >= 170.0 else 2
    lo_bound, hi_bound = 3.0, duration_s - 3.0
    combined: list[StageWindow] = list(dual_windows)
    solo_windows: list[StageWindow] = []
    solo_used = 0.0
    ceil_used = sum(w.duration_s for w in dual_windows if w.mode in _CEIL_MODES)

    cands = sorted(
        [
            sec
            for sec in control_sheet.sections
            if sec.archetype
            in {StageArchetype.S7_ANGLED_DIALOGUE, StageArchetype.S6_DUAL_CAMERA_DRIVE}
            and sec.duration_s >= 6.0
        ],
        key=lambda s: (
            1 if s.archetype is StageArchetype.S7_ANGLED_DIALOGUE else 0,
            s.camera_energy,
        ),
        reverse=True,
    )
    solo_cycle = (STAGE_SOLO_HANDOFF_DIAG, STAGE_SOLO_HANDOFF_WALL, STAGE_SOLO_HANDOFF_CEIL)
    for sec in cands:
        rem = max_solo_s - solo_used
        if rem < 3.5 or len(solo_windows) >= max_count:
            break
        win_len = min(4.8, rem, 0.48 * sec.duration_s)
        t1 = min(hi_bound, sec.end_s - 0.30)
        t0 = max(lo_bound, t1 - win_len)
        if t1 - t0 < 3.2 or _window_overlaps(t0, t1, combined):
            continue
        mode = solo_cycle[len(solo_windows) % len(solo_cycle)]
        if mode == STAGE_SOLO_HANDOFF_CEIL and (ceil_used + (t1 - t0)) > 0.085 * duration_s:
            mode = STAGE_SOLO_HANDOFF_DIAG
        w = StageWindow(
            start_s=round(t0, 3),
            end_s=round(t1, 3),
            mode=mode,
            section_id=sec.section_id,
            twin_group_id=sec.twin_group_id,
            wall_sign=1.0 if len(solo_windows) % 2 == 0 else -1.0,
        )
        solo_windows.append(w)
        combined.append(w)
        solo_used += w.duration_s
        if mode in _CEIL_MODES:
            ceil_used += w.duration_s
    return solo_windows


def _override_to_stage_mode(override: WorkStageOverride, section_id: int) -> str | None:
    if override is WorkStageOverride.TOP_BOTTOM:
        return STAGE_TOP_BOTTOM
    if override is WorkStageOverride.CRADLE_V:
        return STAGE_CRADLE_V
    if override is WorkStageOverride.ORTHOGONAL_L:
        return STAGE_ORTHO_L_RIGHT if section_id % 2 == 0 else STAGE_ORTHO_L_LEFT
    if override is WorkStageOverride.SIDEWALL_DUAL:
        return STAGE_SIDEWALL_DUAL
    if override is WorkStageOverride.SOLO_HANDOFF:
        solo_modes = (STAGE_SOLO_HANDOFF_DIAG, STAGE_SOLO_HANDOFF_WALL, STAGE_SOLO_HANDOFF_CEIL)
        return solo_modes[section_id % len(solo_modes)]
    return None


def _build_overridden_windows(
    control_sheet: GlobalControlSheet,
    work_mode_overrides: dict[int, WorkStageOverride],
) -> tuple[list[StageWindow], set[int]]:
    """根据导演显式 `work_mode_overrides` 构造高优先舞台窗与受控段落集合。"""
    duration_s = float(control_sheet.duration_s)
    lo_bound, hi_bound = 2.0, duration_s - 2.0
    sec_by_id = {sec.section_id: sec for sec in control_sheet.sections}
    forced_windows: list[StageWindow] = []
    controlled_sec_ids: set[int] = set()

    for sec_id in sorted(work_mode_overrides):
        ov = work_mode_overrides[sec_id]
        if ov is WorkStageOverride.AUTO or sec_id not in sec_by_id:
            continue
        controlled_sec_ids.add(sec_id)
        mode = _override_to_stage_mode(ov, sec_id)
        if mode is None:
            continue
        sec = sec_by_id[sec_id]
        a = max(lo_bound, sec.start_s + 0.25)
        b = min(hi_bound, sec.end_s - 0.25)
        if b - a < 2.0:
            continue
        if b - a > 8.0:
            mid = 0.5 * (a + b)
            a, b = mid - 4.0, mid + 4.0
        if _window_overlaps(a, b, forced_windows):
            continue
        forced_windows.append(
            StageWindow(
                start_s=round(a, 3),
                end_s=round(b, 3),
                mode=mode,
                section_id=sec.section_id,
                twin_group_id=sec.twin_group_id,
                wall_sign=1.0 if sec_id % 2 == 0 else -1.0,
            )
        )
    return forced_windows, controlled_sec_ids


def plan_stage_windows(
    control_sheet: GlobalControlSheet,
    *,
    work_mode_overrides: dict[int, WorkStageOverride] | None = None,
) -> list[StageWindow]:
    """确定性调度全曲高对比 2 线窗（`<=14.5%`）与单线接力窗（`<=10.5%`），支持导演显式覆盖。"""
    forced_windows, controlled_ids = (
        _build_overridden_windows(control_sheet, work_mode_overrides)
        if work_mode_overrides
        else ([], set())
    )
    is_mini = control_sheet.style_preset.lower().strip() == "minimalist_calm"
    if is_mini or float(control_sheet.duration_s) < 24.0:
        return sorted(forced_windows, key=lambda w: w.start_s)

    auto_dual = _schedule_dual_windows(control_sheet)
    auto_solo = _schedule_solo_handoff_windows(control_sheet, auto_dual)
    merged: list[StageWindow] = list(forced_windows)
    for w in [*auto_dual, *auto_solo]:
        if w.section_id in controlled_ids:
            continue
        if _window_overlaps(w.start_s, w.end_s, merged):
            continue
        merged.append(w)
    return sorted(merged, key=lambda w: w.start_s)


def _window_at(windows: Sequence[StageWindow], t_s: float) -> StageWindow | None:
    for w in windows:
        if w.start_s <= t_s < w.end_s:
            return w
    return None


_STATIC_STAGE_DEFAULTS: dict[StageArchetype, tuple[float, float, float, float, float]] = {
    StageArchetype.S0_NEGATIVE_SPACE: (-0.63, 0.0, 0.26, 2.5, 5.0),
    StageArchetype.S4_FRAMED_CALM: (-0.55, 4.0, 0.58, 6.5, 12.0),
    StageArchetype.S2_LAYERED_CAMERA: (-0.47, 10.5, 1.00, 12.0, 17.0),
    StageArchetype.S6_DUAL_CAMERA_DRIVE: (-0.25, 14.0, 1.10, 16.0, 21.0),
    StageArchetype.S1_SYM_CLIMAX: (-0.22, 14.0, 1.12, 17.5, 36.0),
    StageArchetype.S3_KINETIC_BURST: (-0.12, 16.0, 1.18, 20.0, 40.0),
}


def _section_stage_defaults(
    arch: StageArchetype,
    sec_sign: float,
    rel_u: float,
    sec_dur_s: float,
) -> tuple[float, float, float, float, float]:
    """返回 `(y_frac, rot_bias_deg, pan_gain, cam_rot_lim, work_max_rot)` 曲式舞台先验。"""
    if arch is StageArchetype.S5_ANTICIPATION_BRIDGE:
        return (-0.55 + 0.22 * rel_u, (10.0 * rel_u) * sec_sign, 0.72, 9.5, 16.0)
    if arch is StageArchetype.S7_ANGLED_DIALOGUE:
        phrase_sign = sec_sign if (sec_dur_s < 10.0 or rel_u < 0.5) else -sec_sign
        return (-0.31, 20.5 * phrase_sign, 0.90, 14.5, 25.5)
    y_f, rot_mag, pan_g, cam_lim, w_max = _STATIC_STAGE_DEFAULTS[arch]
    return (y_f, rot_mag * sec_sign, pan_g, cam_lim, w_max)


def _setpiece_envelope(dt: float, piece_dur_s: float) -> float:
    rise_s = 0.42
    hold_s = max(0.60, piece_dur_s - 1.35)
    fall_s = max(0.55, piece_dur_s - rise_s - hold_s)
    if dt <= rise_s:
        u = dt / rise_s
        return 1.0 - (1.0 - u) ** 3
    if dt <= rise_s + hold_s:
        return 1.0
    u = min(1.0, (dt - rise_s - hold_s) / fall_s)
    return 0.5 * (1.0 + math.cos(math.pi * u))


def _inject_solo_climax_setpieces(
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    stage_windows: Sequence[StageWindow],
    *,
    w1_y_px: NDArray[np.float64],
    w1_rot_deg: NDArray[np.float64],
    w1_max_rot: NDArray[np.float64],
    cam_rot_lim: NDArray[np.float64],
) -> int:
    """在纯单线（`SINGLE_W1`）高能重拍叠加 1–2 处标志性抬升扫倾运镜，绝不干扰 2 线窗几何。"""
    n_steps = int(w1_y_px.size)
    duration_s = float(control_sheet.duration_s)
    piece_dur_s = min(2.75, 0.0175 * duration_s)
    if duration_s < 40.0 or n_steps < 16 or piece_dur_s < 1.5:
        return 0

    half_h = float(RPE_STAGE_HALF_HEIGHT)
    flux = structure.fine_flux_20hz.astype(np.float64)
    max_pieces = 2 if duration_s >= 110.0 else 1
    cands = sorted(
        [
            sec
            for sec in control_sheet.sections
            if sec.archetype
            in {
                StageArchetype.S6_DUAL_CAMERA_DRIVE,
                StageArchetype.S2_LAYERED_CAMERA,
                StageArchetype.S1_SYM_CLIMAX,
            }
            and sec.duration_s >= piece_dur_s + 1.0
        ],
        key=lambda s: s.camera_energy,
        reverse=True,
    )

    placed_starts: list[float] = []
    t_grid = np.arange(n_steps, dtype=np.float64) * STEP_DT_S
    for sec in cands:
        if len(placed_starts) >= max_pieces:
            break
        # 寻找段落内与所有多线/接力窗间隔 >= 0.75s 的纯单线高瞬态重拍
        win_a = max(0, round((sec.start_s + 0.25) * (1.0 / FINE_DT_S)))
        win_b = min(int(flux.size), round((sec.end_s - piece_dur_s - 0.25) * (1.0 / FINE_DT_S)))
        if win_b <= win_a:
            continue
        best_t0: float | None = None
        best_val = -1.0
        for f_idx in range(win_a, win_b, 2):
            cand_t0 = float(f_idx) * FINE_DT_S
            if _window_overlaps(cand_t0, cand_t0 + piece_dur_s, stage_windows, gap_s=0.75):
                continue
            if any(abs(cand_t0 - prev) < 22.0 for prev in placed_starts):
                continue
            if float(flux[f_idx]) > best_val:
                best_val = float(flux[f_idx])
                best_t0 = cand_t0
        if best_t0 is None:
            continue

        sign = 1.0 if len(placed_starts) % 2 == 0 else -1.0
        target_tilt = 36.0
        for step in range(n_steps):
            dt = float(t_grid[step]) - best_t0
            if 0.0 <= dt <= piece_dur_s:
                env = _setpiece_envelope(dt, piece_dur_s)
                w1_y_px[step] += env * (0.24 * half_h)
                w1_rot_deg[step] = (1.0 - env) * w1_rot_deg[step] + env * (sign * target_tilt)
                w1_max_rot[step] = max(w1_max_rot[step], 24.0 + 16.0 * env)
                cam_rot_lim[step] = max(cam_rot_lim[step], 16.0 + 5.0 * env)
        placed_starts.append(best_t0)
    return len(placed_starts)


def _build_stage_macro_arc(
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    stage_windows: Sequence[StageWindow],
    n_steps: int,
    *,
    is_mini: bool,
) -> _StageMacroArc:
    """将 `GlobalControlSheet` 与多线窗转化为平滑段落舞台弧，并在多线边沿窗自动稳定摄像机。"""
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    cam_pan_gain = np.empty(n_steps, dtype=np.float64)
    cam_rot_lim = np.empty(n_steps, dtype=np.float64)
    w1_y_px = np.empty(n_steps, dtype=np.float64)
    w1_rot_deg = np.empty(n_steps, dtype=np.float64)
    w1_max_rot = np.empty(n_steps, dtype=np.float64)

    sec_sign_map: dict[int, float] = {}
    twin_sign_map: dict[int, float] = {}
    toggle = 1.0
    for sec in control_sheet.sections:
        if sec.twin_group_id >= 0:
            if sec.twin_group_id not in twin_sign_map:
                twin_sign_map[sec.twin_group_id] = toggle
                toggle = -toggle
            sec_sign_map[sec.section_id] = twin_sign_map[sec.twin_group_id]
        else:
            sec_sign_map[sec.section_id] = toggle
            toggle = -toggle

    for t in range(n_steps):
        t_s = float(t) * STEP_DT_S
        sec = control_sheet.section_at(t_s)
        rel_u = float(np.clip((t_s - sec.start_s) / max(sec.duration_s, 1e-3), 0.0, 1.0))
        s_sign = sec_sign_map.get(sec.section_id, 1.0)
        y_f, r_bias, p_gain, c_lim, w_max = _section_stage_defaults(
            sec.archetype, s_sign, rel_u, sec.duration_s
        )
        if is_mini:
            y_f = -0.60 if sec.archetype is StageArchetype.S0_NEGATIVE_SPACE else -0.48
            r_bias *= 0.28
            p_gain *= 0.70
            c_lim = max(4.0, c_lim * 0.45)
            w_max = min(8.5, max(5.5, w_max * 0.48))
        elif _window_at(stage_windows, t_s) is not None:
            # 高对比多线/侧墙/天地线窗内温和收束摄像机摆幅，保证双线几何在屏内精准零交错
            p_gain = min(p_gain, 0.34)
            c_lim = min(c_lim, 4.8)
        cam_pan_gain[t] = p_gain
        cam_rot_lim[t] = c_lim
        w1_y_px[t] = y_f * half_h
        w1_rot_deg[t] = r_bias
        w1_max_rot[t] = w_max

    cam_pan_gain = _smooth_1d(cam_pan_gain, 2.2)
    cam_rot_lim = _smooth_1d(cam_rot_lim, 2.2)
    w1_y_px = _smooth_1d(w1_y_px, 2.2)
    w1_rot_deg = _smooth_1d(w1_rot_deg, 2.0)
    w1_max_rot = _smooth_1d(w1_max_rot, 2.0)

    n_setpieces = 0
    if not is_mini:
        n_setpieces = _inject_solo_climax_setpieces(
            control_sheet,
            structure,
            stage_windows,
            w1_y_px=w1_y_px,
            w1_rot_deg=w1_rot_deg,
            w1_max_rot=w1_max_rot,
            cam_rot_lim=cam_rot_lim,
        )

    return _StageMacroArc(
        cam_pan_gain=cam_pan_gain,
        cam_rot_limit=cam_rot_lim,
        w1_stage_y_px=w1_y_px,
        w1_stage_rot_deg=w1_rot_deg,
        w1_max_rot_deg=w1_max_rot,
        n_setpieces=n_setpieces,
    )


def _synthesize_camera_signals(
    prediction: RouteBPrediction,
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    macro_arc: _StageMacroArc,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """融合模型 4-DOF 摄像机预测与曲式宏观弧，输出平滑可读的虚拟摄像机轨。"""
    n_steps = int(prediction.n_steps)
    half_w = float(RPE_STAGE_HALF_WIDTH)
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    t_grid = np.arange(n_steps, dtype=np.float64) * STEP_DT_S

    cam_energy = np.array(
        [float(control_sheet.section_at(float(ts)).camera_energy) for ts in t_grid],
        dtype=np.float64,
    )
    cam_energy_s = _smooth_1d(cam_energy, 3.0)
    audio_e = structure.audio_scalars[:n_steps, 0].astype(np.float64)

    raw_x = _smooth_1d(prediction.cam_pose[:, 0].astype(np.float64), 1.6)
    raw_y = _smooth_1d(prediction.cam_pose[:, 1].astype(np.float64), 1.6)
    raw_rot = _smooth_1d(prediction.cam_pose[:, 2].astype(np.float64) * ROT_NORM_DEG, 1.8)
    raw_zoom = _smooth_1d(prediction.cam_pose[:, 3].astype(np.float64), 1.8)
    raw_x -= float(np.mean(raw_x))
    raw_y -= float(np.mean(raw_y))
    raw_rot -= float(np.mean(raw_rot))

    min_mag_x = (0.055 + 0.19 * cam_energy_s) * (0.55 + 0.45 * audio_e)
    min_mag_y = (0.045 + 0.14 * cam_energy_s) * (0.55 + 0.45 * audio_e)
    min_mag_rot = (2.8 + 11.5 * cam_energy_s) * (0.50 + 0.50 * audio_e)
    if prediction.cam_mag is not None:
        mag_x = np.maximum(
            _smooth_1d(np.clip(prediction.cam_mag[:, 0].astype(np.float64), 0.0, 0.50), 2.0),
            min_mag_x,
        )
        mag_y = np.maximum(
            _smooth_1d(np.clip(prediction.cam_mag[:, 1].astype(np.float64), 0.0, 0.50), 2.0),
            min_mag_y,
        )
        mag_rot = np.maximum(
            _smooth_1d(
                np.clip(prediction.cam_mag[:, 2].astype(np.float64) * ROT_NORM_DEG, 0.0, 28.0),
                2.0,
            ),
            min_mag_rot,
        )
    else:
        mag_x, mag_y, mag_rot = min_mag_x, min_mag_y, min_mag_rot

    breath_x = mag_x * np.sin(2.0 * math.pi * t_grid / 7.5)
    breath_y = mag_y * np.cos(2.0 * math.pi * t_grid / 5.5)
    breath_rot = mag_rot * np.sin(2.0 * math.pi * t_grid / 9.0)

    gain_xy = (0.35 + 0.95 * cam_energy_s) * macro_arc.cam_pan_gain
    cam_x_px = np.clip((raw_x + 0.78 * breath_x) * gain_xy, -0.32, 0.32) * half_w
    cam_y_px = np.clip((raw_y + 0.68 * breath_y) * gain_xy, -0.24, 0.24) * half_h
    cam_rot_deg = np.clip(
        (raw_rot + 0.68 * breath_rot) * (0.35 + 0.85 * cam_energy_s),
        -macro_arc.cam_rot_limit,
        macro_arc.cam_rot_limit,
    )
    cam_zoom = np.clip(raw_zoom * gain_xy, -0.35, 0.35)
    return cam_x_px, cam_y_px, cam_rot_deg, cam_zoom


def _world_to_camera_local(
    wx: NDArray[np.float64],
    wy: NDArray[np.float64],
    wrot: NDArray[np.float64],
    cam_x: NDArray[np.float64],
    cam_y: NDArray[np.float64],
    cam_rot: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """`JudgeLine.pose_at` / `_compose_world_poses` 的精确 SE(2) 逆变换（逐位对齐世界系目标）。"""
    rad = np.deg2rad(cam_rot)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    rx = wx - cam_x
    ry = wy - cam_y
    loc_x = rx * cos_a + ry * sin_a
    loc_y = -rx * sin_a + ry * cos_a
    loc_rot = wrot - cam_rot
    return loc_x, loc_y, loc_rot


def _build_camera_recoil_layer(
    structure: AudioStructure,
    control_sheet: GlobalControlSheet,
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
) -> tuple[EventLayer | None, int]:
    """在 CameraRig 的 Layer 1 叠加克制 1/5 幅度重音纵深回弹（全覆盖起点 [0,0,1]，无 L1 alpha/speed）。"""
    flux = structure.fine_flux_20hz.astype(np.float64)
    n_fine = int(flux.size)
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    end_beat = _beat_at(duration_s, bpm_points)

    y_kfs: list[EventKeyframe] = []
    rot_kfs: list[EventKeyframe] = []
    last_t = -10.0
    count = 0
    sign = 1.0

    for f in range(1, max(1, n_fine - 1)):
        val = float(flux[f])
        if val < 1.55 or val < float(flux[f - 1]) or val < float(flux[f + 1]):
            continue
        t_s = (float(f) + 0.5) * FINE_DT_S
        if t_s < 0.5 or t_s > duration_s - 0.8 or (t_s - last_t) < 1.05:
            continue
        sec = control_sheet.section_at(t_s)
        if sec.archetype is StageArchetype.S0_NEGATIVE_SPACE or sec.camera_energy < 0.30:
            continue

        amp_y = (
            float(np.clip((0.022 + 0.040 * sec.camera_energy) * min(val / 2.2, 1.3), 0.015, 0.068))
            * half_h
        )
        amp_rot = sign * float(np.clip(1.4 * sec.camera_energy * min(val / 2.2, 1.2), 0.5, 2.4))
        sign = -sign

        b0 = _beat_at(t_s, bpm_points)
        b_pk = _beat_at(min(duration_s - 0.25, t_s + 0.08), bpm_points)
        b_end = _beat_at(min(duration_s, t_s + 0.42), bpm_points)
        if b_pk.to_beats() <= b0.to_beats() or b_end.to_beats() <= b_pk.to_beats():
            continue

        y_kfs.append(
            EventKeyframe(
                start_time=b0,
                end_time=b_pk,
                start=0.0,
                end=round(-amp_y, 2),
                easing_type=_EASE_OUT_CUBIC,
            ),
        )
        y_kfs.append(
            EventKeyframe(
                start_time=b_pk,
                end_time=b_end,
                start=round(-amp_y, 2),
                end=0.0,
                easing_type=_EASE_IN_OUT_SINE,
            ),
        )
        rot_kfs.append(
            EventKeyframe(
                start_time=b0,
                end_time=b_pk,
                start=0.0,
                end=round(amp_rot, 2),
                easing_type=_EASE_OUT_CUBIC,
            ),
        )
        rot_kfs.append(
            EventKeyframe(
                start_time=b_pk,
                end_time=b_end,
                start=round(amp_rot, 2),
                end=0.0,
                easing_type=_EASE_IN_OUT_SINE,
            ),
        )
        last_t = t_s
        count += 1

    if count == 0:
        return None, 0
    return (
        EventLayer(
            layer_index=1,
            move_x=[],
            move_y=_ensure_full_timeline_coverage(y_kfs, start_val=0.0, end_beat=end_beat),
            rotate=_ensure_full_timeline_coverage(rot_kfs, start_val=0.0, end_beat=end_beat),
            alpha=[],
            speed=[],
        ),
        count,
    )


def _build_work_g6_recoil_layer(
    structure: AudioStructure,
    control_sheet: GlobalControlSheet,
    active_spans: Sequence[tuple[float, float]],
    loc_rot_deg: NDArray[np.float64],
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    *,
    is_primary: bool,
) -> tuple[EventLayer | None, int]:
    """在活跃工作线 Layer 1 叠加零漂移 `G6` 法向回弹（严格沿 `-n_front`，全覆盖起点 [0,0,1]）。"""
    flux = structure.fine_flux_20hz.astype(np.float64)
    n_steps = int(loc_rot_deg.size)
    end_beat = _beat_at(duration_s, bpm_points)
    is_mini = control_sheet.style_preset.lower().strip() == "minimalist_calm"

    x_kfs: list[EventKeyframe] = []
    y_kfs: list[EventKeyframe] = []
    last_t = -10.0
    count = 0
    min_gap_s = 0.90 if is_mini else (0.48 if is_primary else 0.72)
    flux_thresh = 1.25 if is_mini else (1.05 if is_primary else 1.20)
    margin_s = 0.20 if is_primary else 0.45

    for f_idx, val in _detect_20hz_onset_peaks(flux):
        if val < flux_thresh:
            continue
        t_s = (float(f_idx) + 0.5) * FINE_DT_S
        if t_s < 0.45 or t_s > duration_s - 0.55 or (t_s - last_t) < min_gap_s:
            continue
        if not any((a + margin_s) <= t_s <= (b - margin_s) for a, b in active_spans):
            continue
        sec = control_sheet.section_at(t_s)
        if sec.archetype is StageArchetype.S0_NEGATIVE_SPACE:
            continue

        step = min(n_steps - 1, f_idx // FINE_SUBSTEPS)
        strength = min(val / 2.0, 1.35)
        amp_px = (
            float(np.clip(14.0 + 7.5 * strength, 14.0, 22.0))
            if is_mini
            else float(
                np.clip(18.0 + 11.5 * (0.45 + 0.55 * sec.camera_energy) * strength, 18.0, 32.0)
            )
        )

        # RPE 顺时针正角下正面法向 n_front = (sin(rot), cos(rot))，回弹取严格反向 -n_front
        rad = math.radians(float(loc_rot_deg[step]))
        dx_hit = round(-math.sin(rad) * amp_px, 2)
        dy_hit = round(-math.cos(rad) * amp_px, 2)
        b0 = _beat_at(t_s, bpm_points)
        b_pk = _beat_at(min(duration_s - 0.15, t_s + 0.075), bpm_points)
        b_end = _beat_at(min(duration_s, t_s + 0.34), bpm_points)
        if b_pk.to_beats() <= b0.to_beats() or b_end.to_beats() <= b_pk.to_beats():
            continue

        x_kfs.append(
            EventKeyframe(
                start_time=b0, end_time=b_pk, start=0.0, end=dx_hit, easing_type=_EASE_OUT_CUBIC
            ),
        )
        x_kfs.append(
            EventKeyframe(
                start_time=b_pk,
                end_time=b_end,
                start=dx_hit,
                end=0.0,
                easing_type=_EASE_IN_OUT_SINE,
            ),
        )
        y_kfs.append(
            EventKeyframe(
                start_time=b0, end_time=b_pk, start=0.0, end=dy_hit, easing_type=_EASE_OUT_CUBIC
            ),
        )
        y_kfs.append(
            EventKeyframe(
                start_time=b_pk,
                end_time=b_end,
                start=dy_hit,
                end=0.0,
                easing_type=_EASE_IN_OUT_SINE,
            ),
        )
        last_t = t_s
        count += 1

    if count == 0:
        return None, 0
    return (
        EventLayer(
            layer_index=1,
            move_x=_ensure_full_timeline_coverage(x_kfs, start_val=0.0, end_beat=end_beat),
            move_y=_ensure_full_timeline_coverage(y_kfs, start_val=0.0, end_beat=end_beat),
            rotate=[],
            alpha=[],
            speed=[],
        ),
        count,
    )


def _append_kf_if_positive(
    kfs: list[EventKeyframe],
    t_a: float,
    t_b: float,
    v_a: float,
    v_b: float,
    easing: int,
    bpm_points: Sequence[BpmPoint],
) -> None:
    if t_b <= t_a + 0.02:
        return
    b_a = _ZERO_BEAT if t_a <= 1e-6 else _beat_at(t_a, bpm_points)
    b_b = _beat_at(t_b, bpm_points)
    if b_b.to_beats() > b_a.to_beats():
        kfs.append(
            EventKeyframe(start_time=b_a, end_time=b_b, start=v_a, end=v_b, easing_type=easing),
        )


def _cluster_notes_inside_window(
    note_intervals: Sequence[tuple[float, float]],
    win_start: float,
    win_end: float,
    *,
    pad_s: float = 0.45,
    bridge_gap_s: float = 2.0,
) -> list[tuple[float, float]]:
    """将窗内真实音符聚合并严格钳位在 `[win_start, win_end]` 内，杜绝跨窗溢出或空载常亮。"""
    hits = sorted(
        (max(win_start, t0 - pad_s), min(win_end, t1 + pad_s))
        for t0, t1 in note_intervals
        if (win_start - 0.05) <= t0 <= (win_end + 0.05)
    )
    if not hits:
        return []
    merged: list[tuple[float, float]] = [hits[0]]
    for a, b in hits[1:]:
        prev_a, prev_b = merged[-1]
        if a <= prev_b + bridge_gap_s:
            merged[-1] = (prev_a, max(prev_b, b))
        else:
            merged.append((a, b))
    return merged


def _complement_spans(
    off_spans: Sequence[tuple[float, float]], duration_s: float
) -> list[tuple[float, float]]:
    w1_spans: list[tuple[float, float]] = []
    cur = 0.0
    for off_a, off_b in sorted(off_spans):
        if off_a > cur + 0.05:
            w1_spans.append((cur, off_a))
        cur = max(cur, off_b)
    if duration_s > cur + 0.05:
        w1_spans.append((cur, duration_s))
    return w1_spans if w1_spans else [(0.0, duration_s)]


def _resolve_work_visibility_spans(
    stage_windows: Sequence[StageWindow],
    duration_s: float,
    *,
    notes_by_slot: tuple[list[tuple[float, float]], ...] | None = None,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[tuple[float, float]],
    list[StageWindow],
]:
    """解析 3 条工作线的严格互斥安全可见区间：保证 `vis_work <= 2` 处处成立且无空载常亮。"""
    w1_off: list[tuple[float, float]] = []
    w2_spans: list[tuple[float, float]] = []
    w3_spans: list[tuple[float, float]] = []
    active_windows: list[StageWindow] = []

    if notes_by_slot is None:
        for w in stage_windows:
            active_windows.append(w)
            w2_spans.append((w.start_s, w.end_s))
            if w.mode in _W1_OFF_MODES:
                w1_off.append((w.start_s, w.end_s))
            if w.mode == STAGE_SIDEWALL_DUAL:
                w3_spans.append((w.start_s, w.end_s))
        return (
            _complement_spans(w1_off, duration_s),
            sorted(w2_spans),
            sorted(w3_spans),
            active_windows,
        )

    for w in stage_windows:
        w2_c = _cluster_notes_inside_window(notes_by_slot[1], w.start_s, w.end_s)
        w3_c = (
            _cluster_notes_inside_window(notes_by_slot[2], w.start_s, w.end_s)
            if w.mode == STAGE_SIDEWALL_DUAL
            else []
        )
        if w.mode in _DUAL_W1_W2_MODES and w2_c:
            w2_spans.extend(w2_c)
            active_windows.append(w)
        elif w.mode == STAGE_SIDEWALL_DUAL and (w2_c or w3_c):
            w1_off.append((w.start_s, w.end_s))
            w2_spans.extend(w2_c)
            w3_spans.extend(w3_c)
            active_windows.append(w)
        elif w.mode in _SOLO_HANDOFF_MODES and w2_c:
            w1_off.append((w.start_s, w.end_s))
            w2_spans.append((w.start_s, w.end_s))
            active_windows.append(w)

    return _complement_spans(w1_off, duration_s), sorted(w2_spans), sorted(w3_spans), active_windows


def _compile_strict_window_alpha(
    spans: Sequence[tuple[float, float]],
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    *,
    is_primary: bool,
    fade_s: float = 0.32,
) -> list[EventKeyframe]:
    """编译严格驻留在 `[t_on, t_off]` 内部淡入淡出的透明度轨（对接处精确在 `alpha=0` 相切）。"""
    end_beat = _beat_at(duration_s, bpm_points)
    alpha_full = float(RPE_ALPHA_MAX)
    if not spans:
        return _const_track(0.0, end_beat)

    kfs: list[EventKeyframe] = []
    cur_t = 0.0
    for idx, (t_on, t_off) in enumerate(spans):
        if t_off - t_on < 0.08:
            continue
        _append_kf_if_positive(kfs, cur_t, t_on, 0.0, 0.0, _EASE_LINEAR, bpm_points)
        eff_fade = min(fade_s, 0.30 * (t_off - t_on))
        t_in_end = t_on + eff_fade
        t_out_start = max(t_in_end, t_off - eff_fade)
        if idx == 0 and t_on <= 0.05 and is_primary:
            _append_kf_if_positive(
                kfs, 0.0, t_in_end, 200.0, alpha_full, _EASE_OUT_QUAD, bpm_points
            )
        else:
            _append_kf_if_positive(kfs, t_on, t_in_end, 0.0, alpha_full, _EASE_OUT_QUAD, bpm_points)
        if idx == len(spans) - 1 and t_off >= duration_s - 0.05 and is_primary:
            _append_kf_if_positive(
                kfs, t_in_end, duration_s, alpha_full, alpha_full, _EASE_LINEAR, bpm_points
            )
            cur_t = duration_s
        else:
            _append_kf_if_positive(
                kfs, t_in_end, t_out_start, alpha_full, alpha_full, _EASE_LINEAR, bpm_points
            )
            _append_kf_if_positive(
                kfs, t_out_start, t_off, alpha_full, 0.0, _EASE_IN_QUAD, bpm_points
            )
            cur_t = t_off

    _append_kf_if_positive(kfs, cur_t, duration_s, 0.0, 0.0, _EASE_LINEAR, bpm_points)
    init_a = 200.0 if (is_primary and spans[0][0] <= 0.05) else 0.0
    return _ensure_full_timeline_coverage(kfs, start_val=init_a, end_beat=end_beat)


_FIXED_WINDOW_POSES: dict[tuple[str, int], tuple[float, float, float, float, float, float]] = {
    (STAGE_TOP_BOTTOM, 0): (0.0, -285.0, 0.0, 0.25, 0.20, 0.35),
    (STAGE_TOP_BOTTOM, 1): (0.0, 285.0, 180.0, 0.25, 0.20, 0.35),
    (STAGE_CRADLE_V, 0): (-340.0, -195.0, 24.0, 0.14, 0.14, 0.28),
    (STAGE_CRADLE_V, 1): (340.0, -195.0, -24.0, 0.14, 0.14, 0.28),
    (STAGE_ORTHO_L_RIGHT, 0): (0.0, -285.0, 0.0, 0.20, 0.15, 0.28),
    (STAGE_ORTHO_L_RIGHT, 1): (460.0, 0.0, -90.0, 0.10, 0.15, 0.25),
    (STAGE_ORTHO_L_LEFT, 0): (0.0, -285.0, 0.0, 0.20, 0.15, 0.28),
    (STAGE_ORTHO_L_LEFT, 1): (-460.0, 0.0, 90.0, 0.10, 0.15, 0.25),
    (STAGE_SIDEWALL_DUAL, 1): (-455.0, 0.0, 90.0, 0.10, 0.15, 0.25),
    (STAGE_SIDEWALL_DUAL, 2): (455.0, 0.0, -90.0, 0.10, 0.15, 0.25),
    (STAGE_SOLO_HANDOFF_CEIL, 1): (0.0, 270.0, 180.0, 0.30, 0.20, 0.40),
}


def _target_pose_for_window(
    mode: str,
    slot: int,
    wall_sign: float,
    cam_x: float,
    cam_y: float,
    cam_rot: float,
) -> tuple[float, float, float]:
    """返回高对比人类多线模式在 `(slot, mode)` 下的精确世界坐标 `(wx, wy, wrot)`。"""
    fixed = _FIXED_WINDOW_POSES.get((mode, slot))
    if fixed is not None:
        bx, by, brot, gx, gy, grot = fixed
        return (bx + gx * cam_x, by + gy * cam_y, brot + grot * cam_rot)
    if mode == STAGE_SOLO_HANDOFF_WALL:
        return (wall_sign * 445.0 + 0.14 * cam_x, 0.18 * cam_y, -wall_sign * 90.0 + 0.30 * cam_rot)
    return (0.32 * cam_x, -135.0 + 0.22 * cam_y, wall_sign * 22.0 + 0.45 * cam_rot)


def _synthesize_w1_world_pose(
    prediction: RouteBPrediction,
    structure: AudioStructure,
    macro_arc: _StageMacroArc,
    stage_windows: Sequence[StageWindow],
    cam_x_px: NDArray[np.float64],
    cam_y_px: NDArray[np.float64],
    cam_rot_deg: NDArray[np.float64],
    cam_zoom: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """合成 `WorkLine_1` 世界轨迹：单线段走宏观舞台弧，2 线窗平滑过渡至底线或凸摇篮左翼。"""
    n_steps = int(prediction.n_steps)
    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    t_grid = np.arange(n_steps, dtype=np.float64) * STEP_DT_S
    audio_e = structure.audio_scalars[:n_steps, 0].astype(np.float64)

    pred_dx = _smooth_1d(prediction.work_pose[:, 0, 0].astype(np.float64), 1.6) * half_w
    pred_dy = _smooth_1d(prediction.work_pose[:, 0, 1].astype(np.float64), 1.6) * half_h
    pred_drot = _smooth_1d(prediction.work_pose[:, 0, 2].astype(np.float64) * ROT_NORM_DEG, 1.8)

    breath_y = (0.036 * half_h) * np.sin(2.0 * math.pi * t_grid / 4.5) * (0.45 + 0.55 * audio_e)
    breath_rot = 2.8 * np.cos(2.0 * math.pi * t_grid / 6.2) * (0.35 + 0.65 * audio_e)

    wx = np.clip(cam_x_px + 0.42 * pred_dx, -0.35 * half_w, 0.35 * half_w)
    wy = np.clip(
        macro_arc.w1_stage_y_px * (1.0 + 0.16 * cam_zoom)
        + 0.30 * (pred_dy - float(np.median(pred_dy)))
        + breath_y,
        -0.78 * half_h,
        0.30 * half_h,
    )
    wrot = np.clip(
        cam_rot_deg + macro_arc.w1_stage_rot_deg + 0.35 * pred_drot + 0.35 * breath_rot,
        -macro_arc.w1_max_rot_deg,
        macro_arc.w1_max_rot_deg,
    )

    # 在 W1+W2 双线窗平滑过渡至精确高对比舞台坐标（±0.50s 余弦滑入滑出）
    ramp_s = 0.50
    for w in stage_windows:
        if w.mode not in _DUAL_W1_W2_MODES:
            continue
        for t in range(n_steps):
            t_s = float(t_grid[t])
            if t_s < w.start_s - ramp_s or t_s > w.end_s + ramp_s:
                continue
            if t_s < w.start_s:
                alpha = 0.5 * (1.0 - math.cos(math.pi * (t_s - (w.start_s - ramp_s)) / ramp_s))
            elif t_s > w.end_s:
                alpha = 0.5 * (1.0 + math.cos(math.pi * (t_s - w.end_s) / ramp_s))
            else:
                alpha = 1.0
            tx, ty, tr = _target_pose_for_window(
                w.mode,
                0,
                w.wall_sign,
                float(cam_x_px[t]),
                float(cam_y_px[t]),
                float(cam_rot_deg[t]),
            )
            wx[t] = (1.0 - alpha) * wx[t] + alpha * tx
            wy[t] = (1.0 - alpha) * wy[t] + alpha * ty
            wrot[t] = (1.0 - alpha) * wrot[t] + alpha * tr
    return wx, wy, wrot


def _synthesize_hidden_repose_slot_pose(
    slot: int,
    slot_windows: Sequence[StageWindow],
    n_steps: int,
    cam_x_px: NDArray[np.float64],
    cam_y_px: NDArray[np.float64],
    cam_rot_deg: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], set[int]]:
    """为 `WorkLine_2` / `WorkLine_3` 生成分段零鞭打世界轨：一切模式切换均在 `alpha=0` 暗窗中心完成。"""
    if not slot_windows:
        zeros = np.zeros(n_steps, dtype=np.float64)
        return zeros.copy(), zeros.copy(), zeros.copy(), set()

    wx = np.empty(n_steps, dtype=np.float64)
    wy = np.empty(n_steps, dtype=np.float64)
    wrot = np.empty(n_steps, dtype=np.float64)
    exact_steps: set[int] = set()

    switch_steps: list[int] = [0]
    for prev_w, next_w in pairwise(slot_windows):
        mid_s = 0.5 * (prev_w.end_s + next_w.start_s)
        sw = max(1, min(n_steps - 1, round(mid_s * STEP_RATE_HZ)))
        switch_steps.append(sw)
        exact_steps.add(max(0, sw - 1))
        exact_steps.add(sw)
    switch_steps.append(n_steps)

    for idx, w in enumerate(slot_windows):
        s_lo, s_hi = switch_steps[idx], switch_steps[idx + 1]
        exact_steps.add(max(0, min(n_steps - 1, round(w.start_s * STEP_RATE_HZ))))
        exact_steps.add(max(0, min(n_steps - 1, round(w.end_s * STEP_RATE_HZ))))
        for t in range(s_lo, s_hi):
            tx, ty, tr = _target_pose_for_window(
                w.mode,
                slot,
                w.wall_sign,
                float(cam_x_px[t]),
                float(cam_y_px[t]),
                float(cam_rot_deg[t]),
            )
            wx[t], wy[t], wrot[t] = tx, ty, tr

    return wx, wy, wrot, exact_steps


def _spans_to_active_frac(spans: Sequence[tuple[float, float]], duration_s: float) -> float:
    return round(min(1.0, sum(max(0.0, b - a) for a, b in spans) / max(duration_s, 1e-6)), 4)


def _compile_core_rig_lines(
    prediction: RouteBPrediction,
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    *,
    stage_windows: Sequence[StageWindow],
    notes_by_slot: tuple[list[tuple[float, float]], ...] | None = None,
) -> tuple[
    list[JudgeLine],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    tuple[float, ...],
    int,
    int,
    int,
    list[StageWindow],
]:
    """编译核心 4 条线：Line 0 虚拟摄像机 + Lines 1..3 高对比零鞭打工作线。"""
    n_steps = int(prediction.n_steps)
    duration_s = float(prediction.duration_s)
    end_beat = _beat_at(duration_s, bpm_points)
    is_mini = control_sheet.style_preset.lower().strip() == "minimalist_calm"

    boundary_steps = {
        max(0, min(n_steps - 1, round(sec.start_s * STEP_RATE_HZ)))
        for sec in control_sheet.sections[1:]
    }
    onset_steps = {int(t) for t in np.flatnonzero(structure.audio_scalars[:n_steps, 1] >= 0.62)}

    macro_arc = _build_stage_macro_arc(
        control_sheet, structure, stage_windows, n_steps, is_mini=is_mini
    )
    cam_x_px, cam_y_px, cam_rot_deg, cam_zoom = _synthesize_camera_signals(
        prediction, control_sheet, structure, macro_arc
    )

    cam_layer0 = EventLayer(
        layer_index=0,
        move_x=_compile_eased_track(
            cam_x_px, bpm_points, duration_s, boundary_steps=boundary_steps, onset_steps=onset_steps
        ),
        move_y=_compile_eased_track(
            cam_y_px, bpm_points, duration_s, boundary_steps=boundary_steps, onset_steps=onset_steps
        ),
        rotate=_compile_eased_track(
            cam_rot_deg,
            bpm_points,
            duration_s,
            boundary_steps=boundary_steps,
            onset_steps=onset_steps,
        ),
        alpha=_const_track(0.0, end_beat),
        speed=_const_track(DEFAULT_WORK_SPEED, end_beat),
    )
    cam_layer1, n_recoils = _build_camera_recoil_layer(
        structure, control_sheet, bpm_points, duration_s
    )
    camera_line = JudgeLine(
        line_id=0,
        name="CameraRig",
        father=-1,
        rotate_with_father=False,
        is_cover=0,
        z_order=-10,
        event_layers=[cam_layer0, cam_layer1] if cam_layer1 is not None else [cam_layer0],
    )

    # 解析严格互斥可见窗（保证 vis_work <= 2 且所有多线模式无空载常亮）
    w1_spans, w2_spans, w3_spans, active_windows = _resolve_work_visibility_spans(
        stage_windows, duration_s, notes_by_slot=notes_by_slot
    )
    spans_by_slot = (w1_spans, w2_spans, w3_spans)

    w1_wx, w1_wy, w1_wrot = _synthesize_w1_world_pose(
        prediction, structure, macro_arc, stage_windows, cam_x_px, cam_y_px, cam_rot_deg, cam_zoom
    )
    w2_wx, w2_wy, w2_wrot, w2_exact = _synthesize_hidden_repose_slot_pose(
        1, stage_windows, n_steps, cam_x_px, cam_y_px, cam_rot_deg
    )
    w3_windows = [w for w in stage_windows if w.mode == STAGE_SIDEWALL_DUAL]
    w3_wx, w3_wy, w3_wrot, w3_exact = _synthesize_hidden_repose_slot_pose(
        2, w3_windows, n_steps, cam_x_px, cam_y_px, cam_rot_deg
    )
    empty_steps: set[int] = set()
    world_poses = (
        (w1_wx, w1_wy, w1_wrot, empty_steps),
        (w2_wx, w2_wy, w2_wrot, w2_exact),
        (w3_wx, w3_wy, w3_wrot, w3_exact),
    )

    lines: list[JudgeLine] = [camera_line]
    total_work_g6 = 0
    w1_loc_x = w1_wx - cam_x_px
    w1_loc_y = w1_wy - cam_y_px
    w1_loc_rot = w1_wrot - cam_rot_deg
    for s_idx in range(NUM_WORK_LINES):
        wx, wy, wrot, exact_steps = world_poses[s_idx]
        loc_x, loc_y, loc_rot = _world_to_camera_local(
            wx, wy, wrot, cam_x_px, cam_y_px, cam_rot_deg
        )
        if s_idx == 0:
            w1_loc_x, w1_loc_y, w1_loc_rot = loc_x, loc_y, loc_rot
        alpha_kfs = _compile_strict_window_alpha(
            spans_by_slot[s_idx], bpm_points, duration_s, is_primary=(s_idx == 0)
        )
        work_layer = EventLayer(
            layer_index=0,
            move_x=_compile_eased_track(
                loc_x,
                bpm_points,
                duration_s,
                boundary_steps=boundary_steps,
                onset_steps=onset_steps,
                exact_steps=exact_steps,
            ),
            move_y=_compile_eased_track(
                loc_y,
                bpm_points,
                duration_s,
                boundary_steps=boundary_steps,
                onset_steps=onset_steps,
                exact_steps=exact_steps,
            ),
            rotate=_compile_eased_track(
                loc_rot,
                bpm_points,
                duration_s,
                boundary_steps=boundary_steps,
                onset_steps=onset_steps,
                exact_steps=exact_steps,
            ),
            alpha=alpha_kfs,
            speed=_const_track(DEFAULT_WORK_SPEED, end_beat),
        )
        work_g6_layer, n_g6_line = _build_work_g6_recoil_layer(
            structure,
            control_sheet,
            spans_by_slot[s_idx],
            loc_rot,
            bpm_points,
            duration_s,
            is_primary=(s_idx == 0),
        )
        total_work_g6 += n_g6_line
        lines.append(
            JudgeLine(
                line_id=s_idx + 1,
                name=f"WorkLine_{s_idx + 1}",
                father=0,
                rotate_with_father=True,
                is_cover=1,
                z_order=10 - s_idx,
                event_layers=[work_layer, work_g6_layer]
                if work_g6_layer is not None
                else [work_layer],
            ),
        )

    active_fracs = tuple(_spans_to_active_frac(sp, duration_s) for sp in spans_by_slot)
    return (
        lines,
        cam_x_px,
        cam_y_px,
        cam_rot_deg,
        (w1_loc_x, w1_loc_y, w1_loc_rot),
        active_fracs,
        n_recoils,
        total_work_g6,
        macro_arc.n_setpieces,
        active_windows,
    )


def compile_working_rig(
    prediction: RouteBPrediction,
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    *,
    meta: ChartMeta | None = None,
    difficulty: float = 15.0,
    work_mode_overrides: dict[int, WorkStageOverride] | None = None,
) -> PhigrosChart:
    """编译 Stage 1 条件模板谱面（单线主导 + 高对比 2 线窗 + 隐身换位，`RPEVersion=140`）。"""
    stage_windows = plan_stage_windows(control_sheet, work_mode_overrides=work_mode_overrides)
    lines, _, _, _, _, _, _, _, _, _ = _compile_core_rig_lines(
        prediction,
        control_sheet,
        structure,
        bpm_points,
        stage_windows=stage_windows,
    )
    if meta is not None:
        resolved_meta = meta.model_copy(
            update={"rpe_version": max(int(meta.rpe_version), DEFAULT_RPE_VERSION)}
        )
    else:
        resolved_meta = ChartMeta(
            name="BeatMorph-RouteB-v2",
            rpe_version=DEFAULT_RPE_VERSION,
            level_text=f"Lv.{round(difficulty)}",
            difficulty=float(difficulty),
            chart_time_s=float(prediction.duration_s),
        )
    return PhigrosChart(
        meta=resolved_meta,
        bpm_points=list(bpm_points),
        lines=lines,
        notes=[],
    )


def _compute_note_density_and_slots(
    chart: PhigrosChart,
    n_steps: int,
) -> tuple[NDArray[np.float64], tuple[list[tuple[float, float]], ...]]:
    """计算 Stage-1 音符的 4 Hz 局部 NPS 密度与每条工作线的真实可计分音符区间表。"""
    nps = np.zeros(n_steps, dtype=np.float64)
    by_slot: tuple[list[tuple[float, float]], ...] = tuple([] for _ in range(NUM_WORK_LINES))

    for note in chart.notes:
        if not note_is_scorable(chart, note):
            continue
        t0 = float(note.t)
        t1 = t0 + max(0.0, float(note.hold_time))
        s_center = max(0, min(n_steps - 1, round(t0 * STEP_RATE_HZ)))
        nps[s_center] += STEP_RATE_HZ
        slot = int(note.line_id) - 1
        if 0 <= slot < NUM_WORK_LINES:
            by_slot[slot].append((t0, t1))

    return _smooth_1d(nps, 4.0), by_slot


def _detect_20hz_onset_peaks(flux: NDArray[np.float64]) -> list[tuple[int, float]]:
    n_fine = int(flux.size)
    nms_half = 3
    peaks: list[tuple[int, float]] = []
    for f in range(nms_half, max(nms_half, n_fine - nms_half)):
        val = float(flux[f])
        if val >= 0.48 and val >= float(np.max(flux[f - nms_half : f + nms_half + 1])):
            peaks.append((f, val))
    return peaks


def _max_simultaneous_intervals(intervals: list[tuple[float, float, str]]) -> int:
    if not intervals:
        return 0
    events: list[tuple[float, int]] = []
    for a, b, _motif in intervals:
        events.append((a, 1))
        events.append((b, -1))
    events.sort(key=lambda pair: (pair[0], pair[1]))
    peak, cur = 0, 0
    for _t, delta in events:
        cur += delta
        peak = max(peak, cur)
    return peak


def _time_to_next_climax(control_sheet: GlobalControlSheet, t_s: float) -> float:
    climax_archs = {
        StageArchetype.S1_SYM_CLIMAX,
        StageArchetype.S3_KINETIC_BURST,
        StageArchetype.S6_DUAL_CAMERA_DRIVE,
    }
    for sec in control_sheet.sections:
        if sec.start_s > t_s and sec.archetype in climax_archs:
            return float(sec.start_s - t_s)
    return 999.0


_ARCH_MOTIF_CYCLES: dict[StageArchetype, tuple[str, ...]] = {
    StageArchetype.S4_FRAMED_CALM: (
        MOTIF_HORIZON_SHOCKWAVE,
        MOTIF_CURTAIN_GATES,
        MOTIF_CURTAIN_GATES,
    ),
    StageArchetype.S2_LAYERED_CAMERA: (
        MOTIF_HORIZON_SHOCKWAVE,
        MOTIF_CURTAIN_GATES,
        MOTIF_ROTATING_FAN_G4,
        MOTIF_HORIZON_SHOCKWAVE,
        MOTIF_ROTATING_FAN_G4,
        MOTIF_CURTAIN_GATES,
    ),
    StageArchetype.S6_DUAL_CAMERA_DRIVE: (
        MOTIF_ROTATING_FAN_G4,
        MOTIF_CURTAIN_GATES,
        MOTIF_ROTATING_FAN_G4,
        MOTIF_HORIZON_SHOCKWAVE,
        MOTIF_CURTAIN_GATES,
        MOTIF_ROTATING_FAN_G4,
    ),
    StageArchetype.S7_ANGLED_DIALOGUE: (
        MOTIF_ROTATING_FAN_G4,
        MOTIF_ROTATING_FAN_G4,
        MOTIF_CONVERGING_GUIDE_G5,
    ),
    StageArchetype.S1_SYM_CLIMAX: (
        MOTIF_ROTATING_FAN_G4,
        MOTIF_DIAGONAL_SLASH,
        MOTIF_CURTAIN_GATES,
        MOTIF_ROTATING_FAN_G4,
        MOTIF_DIAGONAL_SLASH,
        MOTIF_ROTATING_FAN_G4,
    ),
    StageArchetype.S3_KINETIC_BURST: (MOTIF_DIAGONAL_SLASH, MOTIF_ROTATING_FAN_G4),
}


def _select_accent_motif(
    sec: DirectorSection,
    *,
    hit_idx: int,
    time_to_climax_s: float,
    active_motifs: set[str],
    active_stage_mode: str,
    is_mini: bool,
) -> str:
    """按段落原型、高潮临近度与当前多线模式选择 5 大音乐装饰母题（杜绝与可玩线平行冲突）。"""
    phrase_slot = sec.section_id + hit_idx
    if not is_mini and (
        sec.archetype is StageArchetype.S5_ANTICIPATION_BRIDGE
        or (0.65 <= time_to_climax_s <= 3.0 and hit_idx % 2 == 0)
    ):
        cand = MOTIF_CONVERGING_GUIDE_G5
    elif is_mini:
        mini_cycle = (
            MOTIF_HORIZON_SHOCKWAVE,
            MOTIF_CURTAIN_GATES,
            MOTIF_HORIZON_SHOCKWAVE,
            MOTIF_ROTATING_FAN_G4,
        )
        cand = mini_cycle[hit_idx % len(mini_cycle)]
    else:
        cycle = _ARCH_MOTIF_CYCLES.get(sec.archetype, (MOTIF_ROTATING_FAN_G4,))
        cand = cycle[phrase_slot % len(cycle)]

    # 规避当前多线可玩形态的平行视觉冲突
    if active_stage_mode in _CEIL_MODES and cand == MOTIF_HORIZON_SHOCKWAVE:
        cand = MOTIF_ROTATING_FAN_G4
    if active_stage_mode in _WALL_MODES and cand == MOTIF_CURTAIN_GATES:
        cand = MOTIF_ROTATING_FAN_G4
    if active_stage_mode == STAGE_CRADLE_V and cand in {
        MOTIF_HORIZON_SHOCKWAVE,
        MOTIF_DIAGONAL_SLASH,
    }:
        cand = MOTIF_CURTAIN_GATES
    if cand in {MOTIF_CURTAIN_GATES, MOTIF_HORIZON_SHOCKWAVE} and cand in active_motifs:
        return MOTIF_ROTATING_FAN_G4
    return cand


def _build_single_motif_spec(
    motif: str,
    *,
    side: float,
    dist_px: float,
    base_offset_y: float,
    g8_dir_rad: float,
    parity: float,
    hit_idx: int,
    flux_val: float,
) -> _AccentMotionSpec:
    half_w, half_h = float(RPE_STAGE_HALF_WIDTH), float(RPE_STAGE_HALF_HEIGHT)
    ease_out = _EASE_OUT_CIRC if flux_val >= 1.45 else _EASE_OUT_CUBIC
    if motif == MOTIF_CURTAIN_GATES:
        outward = hit_idx % 2 == 0
        sx = side * (0.34 if outward else 0.96) * half_w
        ex = side * (0.98 if outward else 0.44) * half_w
        rot = side * 90.0
        return _AccentMotionSpec(sx, 0.0, ex, 0.0, rot, rot, ease_out, _EASE_LINEAR, False)
    if motif == MOTIF_ROTATING_FAN_G4:
        open_out = hit_idx % 2 == 0
        sweep_mag = 32.0 + 16.0 * min(abs(math.sin(g8_dir_rad)), 1.0)
        r_lo = 34.0 + 4.0 * (hit_idx % 2)
        r_hi = min(76.0, r_lo + sweep_mag)
        s_rot = side * (r_lo if open_out else r_hi)
        e_rot = side * (r_hi if open_out else r_lo)
        sx = side * (0.20 if open_out else 0.58) * half_w
        ex = side * (0.66 if open_out else 0.24) * half_w
        sy = base_offset_y * (0.6 if open_out else -0.4)
        ey = float(
            np.clip(
                sy + (0.38 if open_out else -0.30) * half_h * parity, -0.95 * half_h, 0.95 * half_h
            )
        )
        return _AccentMotionSpec(sx, sy, ex, ey, s_rot, e_rot, ease_out, ease_out, False)
    if motif == MOTIF_CONVERGING_GUIDE_G5:
        s_rot = side * (78.0 if hit_idx % 2 == 0 else 66.0)
        e_rot = side * (44.0 if hit_idx % 2 == 0 else 38.0)
        ease_in = _EASE_IN_CUBIC if flux_val >= 1.35 else _EASE_IN_QUAD
        return _AccentMotionSpec(
            side * 0.88 * half_w,
            0.52 * half_h * parity,
            side * 0.22 * half_w,
            base_offset_y,
            s_rot,
            e_rot,
            ease_in,
            ease_in,
            True,
        )
    steep_band = hit_idx % 2 == 1
    t_dir = 0.5 * (1.0 + math.sin(g8_dir_rad))
    base_deg = (56.0 + 12.0 * t_dir) if steep_band else (26.0 + 12.0 * t_dir)
    s_rot = side * base_deg
    e_rot = side * (base_deg + (12.0 if not steep_band else -12.0))
    rad = math.radians(s_rot)
    sx = side * 0.20 * half_w
    ex = float(
        np.clip(sx + (-math.sin(rad) * side) * dist_px * 0.90, -1.04 * half_w, 1.04 * half_w)
    )
    ey = float(
        np.clip(
            base_offset_y + (math.cos(rad) * parity) * dist_px * 0.92,
            -1.04 * half_h,
            1.04 * half_h,
        )
    )
    return _AccentMotionSpec(
        sx, base_offset_y, ex, ey, s_rot, e_rot, _EASE_OUT_CIRC, ease_out, False
    )


def _build_motif_motion_specs(
    motif: str,
    *,
    burst_k: int,
    dist_px: float,
    base_offset_y: float,
    g8_dir_rad: float,
    w1_loc_rot_deg: float,
    parity: float,
    hit_idx: int,
    flux_val: float,
) -> list[_AccentMotionSpec]:
    """生成 5 大音乐装饰母题的单线或双侧对称运动/旋转/透明度规格。"""
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    ease_out = _EASE_OUT_CIRC if flux_val >= 1.45 else _EASE_OUT_CUBIC
    if motif == MOTIF_HORIZON_SHOCKWAVE:
        ey = float(
            np.clip(
                base_offset_y + parity * min(dist_px, 0.92 * half_h), -0.98 * half_h, 0.98 * half_h
            )
        )
        return [
            _AccentMotionSpec(
                0.0,
                base_offset_y,
                0.0,
                ey,
                w1_loc_rot_deg,
                w1_loc_rot_deg,
                ease_out,
                _EASE_LINEAR,
                False,
            )
        ]
    return [
        _build_single_motif_spec(
            motif,
            side=(1.0 if j == 0 else -1.0) if burst_k == 2 else parity,
            dist_px=dist_px,
            base_offset_y=base_offset_y,
            g8_dir_rad=g8_dir_rad,
            parity=parity,
            hit_idx=hit_idx,
            flux_val=flux_val,
        )
        for j in range(burst_k)
    ]


def _append_accent_slot_burst(
    slot_x: list[EventKeyframe],
    slot_y: list[EventKeyframe],
    slot_rot: list[EventKeyframe],
    slot_alpha: list[EventKeyframe],
    *,
    b_sp: Beat,
    b_mid: Beat,
    b_en: Beat,
    spec: _AccentMotionSpec,
    peak_alpha: float,
) -> None:
    slot_x.append(
        EventKeyframe(
            start_time=b_sp,
            end_time=b_en,
            start=round(spec.start_x, 2),
            end=round(spec.end_x, 2),
            easing_type=spec.ease_motion,
        ),
    )
    slot_y.append(
        EventKeyframe(
            start_time=b_sp,
            end_time=b_en,
            start=round(spec.start_y, 2),
            end=round(spec.end_y, 2),
            easing_type=spec.ease_motion,
        ),
    )
    slot_rot.append(
        EventKeyframe(
            start_time=b_sp,
            end_time=b_en,
            start=round(spec.start_rot, 2),
            end=round(spec.end_rot, 2),
            easing_type=spec.ease_rot,
        ),
    )
    e1, e2 = (
        (_EASE_IN_QUAD, _EASE_OUT_QUAD)
        if spec.converging_alpha
        else (_EASE_OUT_QUAD, _EASE_IN_QUAD)
    )
    slot_alpha.append(
        EventKeyframe(start_time=b_sp, end_time=b_mid, start=0.0, end=peak_alpha, easing_type=e1),
    )
    slot_alpha.append(
        EventKeyframe(start_time=b_mid, end_time=b_en, start=peak_alpha, end=0.0, easing_type=e2),
    )


def _g8_burst_plan(
    sec_arch: StageArchetype,
    sec_accent_density: float,
    sec_clutter_cap: float,
    *,
    g8_prob: float,
    flux_val: float,
    live_now: int,
    is_mini: bool,
) -> int:
    """判定当前瞬态峰是否发射装饰及并发条数（0 / 1 / 2，严控打击区并发上限）。"""
    score = (
        (0.35 + 0.65 * g8_prob) * (1.0 / (1.0 + math.exp(-(flux_val - 0.85)))) * sec_accent_density
    )
    is_peak = sec_arch in {StageArchetype.S1_SYM_CLIMAX, StageArchetype.S3_KINETIC_BURST}
    thresh = 0.09 if is_mini else (0.20 if is_peak else 0.27)
    max_live = 4 if is_peak else 2
    if score < thresh or (is_mini and flux_val < 1.05) or live_now >= max_live:
        return 0
    pair_archs = {
        StageArchetype.S1_SYM_CLIMAX,
        StageArchetype.S2_LAYERED_CAMERA,
        StageArchetype.S3_KINETIC_BURST,
        StageArchetype.S4_FRAMED_CALM,
        StageArchetype.S5_ANTICIPATION_BRIDGE,
        StageArchetype.S6_DUAL_CAMERA_DRIVE,
        StageArchetype.S7_ANGLED_DIALOGUE,
    }
    want_pair = (not is_mini and sec_arch in pair_archs and sec_clutter_cap >= 1.45) or (
        is_mini and sec_arch is StageArchetype.S2_LAYERED_CAMERA and flux_val >= 1.50
    )
    return 2 if (want_pair and live_now + 2 <= max_live) else 1


def _finalize_g8_slot_lines(
    slot_x: list[list[EventKeyframe]],
    slot_y: list[list[EventKeyframe]],
    slot_rot: list[list[EventKeyframe]],
    slot_alpha: list[list[EventKeyframe]],
    *,
    line_id_offset: int,
    end_beat: Beat,
) -> list[JudgeLine]:
    decor_lines: list[JudgeLine] = []
    for slot in range(_G8_POOL_SIZE):
        if not slot_alpha[slot]:
            continue
        decor_lines.append(
            JudgeLine(
                line_id=line_id_offset + len(decor_lines),
                name=f"G8_Accent_{slot + 1}",
                father=0,
                rotate_with_father=True,
                is_cover=0,
                z_order=-2,
                event_layers=[
                    EventLayer(
                        layer_index=0,
                        move_x=_ensure_full_timeline_coverage(
                            slot_x[slot],
                            start_val=_kf_start_float(slot_x[slot][0]),
                            end_beat=end_beat,
                        ),
                        move_y=_ensure_full_timeline_coverage(
                            slot_y[slot],
                            start_val=_kf_start_float(slot_y[slot][0]),
                            end_beat=end_beat,
                        ),
                        rotate=_ensure_full_timeline_coverage(
                            slot_rot[slot],
                            start_val=_kf_start_float(slot_rot[slot][0]),
                            end_beat=end_beat,
                        ),
                        alpha=_ensure_full_timeline_coverage(
                            slot_alpha[slot], start_val=0.0, end_beat=end_beat
                        ),
                        speed=_const_track(DEFAULT_WORK_SPEED, end_beat),
                    ),
                ],
            ),
        )
    return decor_lines


def _compile_g8_accent_pool(
    prediction: RouteBPrediction,
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    nps_4hz: NDArray[np.float64],
    w1_loc_rot_4hz: NDArray[np.float64],
    stage_windows: Sequence[StageWindow],
    *,
    line_id_offset: int,
) -> tuple[list[JudgeLine], int, int, int, int, tuple[tuple[str, int], ...]]:
    """在 20 Hz 音频瞬态峰上调度 5 大音乐母题瞬态装饰（自动规避与可玩多线平行冲突）。"""
    flux = structure.fine_flux_20hz.astype(np.float64)
    n_steps = int(prediction.n_steps)
    duration_s = float(prediction.duration_s)
    half_h = float(RPE_STAGE_HALF_HEIGHT)
    end_beat = _beat_at(duration_s, bpm_points)
    is_mini = control_sheet.style_preset.lower().strip() == "minimalist_calm"

    slot_busy_until = [-1.0] * _G8_POOL_SIZE
    slot_x: list[list[EventKeyframe]] = [[] for _ in range(_G8_POOL_SIZE)]
    slot_y: list[list[EventKeyframe]] = [[] for _ in range(_G8_POOL_SIZE)]
    slot_rot: list[list[EventKeyframe]] = [[] for _ in range(_G8_POOL_SIZE)]
    slot_alpha: list[list[EventKeyframe]] = [[] for _ in range(_G8_POOL_SIZE)]
    live_intervals: list[tuple[float, float, str]] = []
    motif_counts: dict[str, int] = {}
    last_spawn_s, n_accents, n_pairs, n_g4_rot, hit_idx, parity = -10.0, 0, 0, 0, 0, 1.0

    for f_idx, flux_val in _detect_20hz_onset_peaks(flux):
        t_spawn = (float(f_idx) + 0.5) * FINE_DT_S
        if t_spawn < 0.45 or t_spawn > duration_s - 0.90:
            continue
        step = min(n_steps - 1, f_idx // FINE_SUBSTEPS)
        sec = control_sheet.section_at(t_spawn)
        min_gap_s = (
            max(1.65, 2.40 - 1.60 * sec.accent_density)
            if is_mini
            else max(0.42, 1.32 - 0.85 * sec.accent_density)
        )
        if (
            sec.archetype is StageArchetype.S0_NEGATIVE_SPACE
            or sec.accent_density < (0.08 if is_mini else 0.14)
            or t_spawn - last_spawn_s < min_gap_s
        ):
            continue

        live_active = [item for item in live_intervals if item[0] <= t_spawn < item[1]]
        want_k = _g8_burst_plan(
            sec.archetype,
            sec.accent_density,
            sec.clutter_cap,
            g8_prob=float(prediction.g8_trigger_prob[step]),
            flux_val=flux_val,
            live_now=len(live_active),
            is_mini=is_mini,
        )
        free_slots = [idx for idx in range(_G8_POOL_SIZE) if slot_busy_until[idx] <= t_spawn - 0.06]
        burst_k = min(want_k, len(free_slots))
        if burst_k == 0:
            continue

        win_now = _window_at(stage_windows, t_spawn)
        motif = _select_accent_motif(
            sec,
            hit_idx=hit_idx,
            time_to_climax_s=_time_to_next_climax(control_sheet, t_spawn),
            active_motifs={item[2] for item in live_active},
            active_stage_mode=STAGE_SINGLE_W1 if win_now is None else win_now.mode,
            is_mini=is_mini,
        )
        amp_norm = float(np.clip(prediction.g8_params[step, 0], 0.48, 0.96))
        t_end = min(
            duration_s,
            t_spawn
            + float(
                np.clip(
                    (0.58 + 0.28 * amp_norm)
                    if motif in {MOTIF_ROTATING_FAN_G4, MOTIF_CONVERGING_GUIDE_G5}
                    else (0.46 + 0.24 * amp_norm),
                    0.46,
                    0.86,
                )
            ),
        )
        t_mid = (
            min(t_end - 0.06, t_spawn + 0.82 * (t_end - t_spawn))
            if motif == MOTIF_CONVERGING_GUIDE_G5
            else min(t_end - 0.10, t_spawn + 0.045)
        )
        b_sp, b_mid, b_en = (
            _beat_at(t_spawn, bpm_points),
            _beat_at(t_mid, bpm_points),
            _beat_at(t_end, bpm_points),
        )
        if b_mid.to_beats() <= b_sp.to_beats() or b_en.to_beats() <= b_mid.to_beats():
            continue

        specs = _build_motif_motion_specs(
            motif,
            burst_k=1 if motif == MOTIF_HORIZON_SHOCKWAVE else burst_k,
            dist_px=float(np.clip(amp_norm * 1.45, 0.72, 1.28)) * half_h,
            base_offset_y=(0.20 if float(nps_4hz[step]) >= 9.5 else -0.10) * half_h,
            g8_dir_rad=math.atan2(
                float(prediction.g8_params[step, 1]), float(prediction.g8_params[step, 2])
            ),
            w1_loc_rot_deg=float(w1_loc_rot_4hz[step]),
            parity=parity,
            hit_idx=hit_idx,
            flux_val=flux_val,
        )
        peak_alpha = round(float(np.clip(188.0 + 44.0 * min(flux_val / 2.0, 1.0), 182.0, 234.0)), 1)
        for j, spec in enumerate(specs):
            slot = free_slots[j]
            _append_accent_slot_burst(
                slot_x[slot],
                slot_y[slot],
                slot_rot[slot],
                slot_alpha[slot],
                b_sp=b_sp,
                b_mid=b_mid,
                b_en=b_en,
                spec=spec,
                peak_alpha=peak_alpha,
            )
            slot_busy_until[slot] = t_end
            live_intervals.append((t_spawn, t_end, motif))
            n_g4_rot += int(abs(spec.end_rot - spec.start_rot) >= 20.0)

        n_accents += len(specs)
        motif_counts[motif] = motif_counts.get(motif, 0) + len(specs)
        n_pairs += int(len(specs) == 2)
        last_spawn_s, hit_idx, parity = t_spawn, hit_idx + 1, -parity

    decor_lines = _finalize_g8_slot_lines(
        slot_x, slot_y, slot_rot, slot_alpha, line_id_offset=line_id_offset, end_beat=end_beat
    )
    return (
        decor_lines,
        n_accents,
        n_pairs,
        _max_simultaneous_intervals(live_intervals),
        n_g4_rot,
        tuple(sorted(motif_counts.items())),
    )


def _subtract_intervals(
    spans: Sequence[tuple[float, float, float]],
    blocked: Sequence[tuple[float, float]],
) -> list[tuple[float, float, float]]:
    """从侧柱框景区间中扣除可玩侧墙窗，避免装饰侧柱与可玩侧墙抢边。"""
    current = list(spans)
    for ba, bb in blocked:
        nxt: list[tuple[float, float, float]] = []
        for a, b, aval in current:
            if bb <= a or ba >= b:
                nxt.append((a, b, aval))
            else:
                if a < ba - 0.15:
                    nxt.append((a, ba - 0.15, aval))
                if bb + 0.15 < b:
                    nxt.append((bb + 0.15, b, aval))
        current = nxt
    return [item for item in current if item[1] - item[0] >= 1.5]


def _compile_frame_alpha_track(
    frame_spans: list[tuple[float, float, float]],
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
) -> list[EventKeyframe]:
    end_beat = _beat_at(duration_s, bpm_points)
    alpha_kfs: list[EventKeyframe] = []
    cur_t = 0.0
    for t0, t1, a_peak in frame_spans:
        if t1 - t0 < 1.5:
            continue
        _append_kf_if_positive(alpha_kfs, cur_t, t0, 0.0, 0.0, _EASE_LINEAR, bpm_points)
        t_in = min(t1 - 0.5, t0 + 0.50)
        t_out = max(t_in, t1 - 0.45)
        _append_kf_if_positive(alpha_kfs, t0, t_in, 0.0, a_peak, _EASE_OUT_QUAD, bpm_points)
        _append_kf_if_positive(alpha_kfs, t_in, t_out, a_peak, a_peak, _EASE_LINEAR, bpm_points)
        _append_kf_if_positive(alpha_kfs, t_out, t1, a_peak, 0.0, _EASE_IN_QUAD, bpm_points)
        cur_t = t1
    if not alpha_kfs:
        return []
    _append_kf_if_positive(alpha_kfs, cur_t, duration_s, 0.0, 0.0, _EASE_LINEAR, bpm_points)
    return _ensure_full_timeline_coverage(alpha_kfs, start_val=0.0, end_beat=end_beat)


def _compile_outer_frame_pair(
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    stage_windows: Sequence[StageWindow],
    bpm_points: Sequence[BpmPoint],
    duration_s: float,
    *,
    line_id_offset: int,
) -> tuple[list[JudgeLine], int]:
    """编译影院正交侧柱/斜角框景（`x=±0.88*half_w`, `rot=±90°/±76°`, `alpha=128–138`，侧墙窗自动退让）。"""
    half_w = float(RPE_STAGE_HALF_WIDTH)
    end_beat = _beat_at(duration_s, bpm_points)
    framed_archs = {
        StageArchetype.S4_FRAMED_CALM,
        StageArchetype.S2_LAYERED_CAMERA,
        StageArchetype.S6_DUAL_CAMERA_DRIVE,
        StageArchetype.S7_ANGLED_DIALOGUE,
        StageArchetype.S1_SYM_CLIMAX,
    }
    raw_spans: list[tuple[float, float, float]] = []
    for sec in control_sheet.sections:
        if sec.archetype in framed_archs and sec.clutter_cap >= 1.45:
            a_val = (
                138.0
                if sec.archetype is StageArchetype.S1_SYM_CLIMAX
                else (
                    134.0
                    if sec.archetype
                    in {StageArchetype.S2_LAYERED_CAMERA, StageArchetype.S6_DUAL_CAMERA_DRIVE}
                    else 128.0
                )
            )
            if raw_spans and abs(sec.start_s - raw_spans[-1][1]) <= 0.05:
                prev_s, _prev_e, prev_a = raw_spans[-1]
                raw_spans[-1] = (prev_s, sec.end_s, max(prev_a, a_val))
            else:
                raw_spans.append((sec.start_s, sec.end_s, a_val))

    wall_blocked = [(w.start_s, w.end_s) for w in stage_windows if w.mode in _WALL_MODES]
    raw_spans = _subtract_intervals(raw_spans, wall_blocked)
    if not raw_spans:
        return [], 0

    alpha_kfs = _compile_frame_alpha_track(raw_spans, bpm_points, duration_s)
    if not alpha_kfs:
        return [], 0

    n_steps = int(structure.n_steps)
    audio_e = _smooth_1d(structure.audio_scalars[:n_steps, 0].astype(np.float64), 2.5)
    boundary_steps = {
        max(0, min(n_steps - 1, round(sec.start_s * STEP_RATE_HZ)))
        for sec in control_sheet.sections[1:]
    }
    onset_steps = {int(t) for t in np.flatnonzero(structure.audio_scalars[:n_steps, 1] >= 0.65)}
    bracket_archs = {
        StageArchetype.S6_DUAL_CAMERA_DRIVE,
        StageArchetype.S7_ANGLED_DIALOGUE,
        StageArchetype.S1_SYM_CLIMAX,
    }
    base_angle_s = _smooth_1d(
        np.array(
            [
                76.0
                if control_sheet.section_at(float(t) * STEP_DT_S).archetype in bracket_archs
                else 90.0
                for t in range(n_steps)
            ],
            dtype=np.float64,
        ),
        2.5,
    )

    lines: list[JudgeLine] = []
    for pair_idx, x_sign in enumerate((-1.0, 1.0)):
        if pair_idx >= _FRAME_POOL_SIZE:
            break
        x_track = x_sign * (0.88 - 0.045 * audio_e) * half_w
        rot_track = x_sign * base_angle_s
        lines.append(
            JudgeLine(
                line_id=line_id_offset + len(lines),
                name=f"SidePillar_{pair_idx + 1}",
                father=0,
                rotate_with_father=True,
                is_cover=0,
                z_order=-5,
                event_layers=[
                    EventLayer(
                        layer_index=0,
                        move_x=_compile_eased_track(
                            x_track,
                            bpm_points,
                            duration_s,
                            boundary_steps=boundary_steps,
                            onset_steps=onset_steps,
                            min_gap=3,
                            max_gap=8,
                        ),
                        move_y=_const_track(0.0, end_beat),
                        rotate=_compile_eased_track(
                            rot_track,
                            bpm_points,
                            duration_s,
                            boundary_steps=boundary_steps,
                            onset_steps=onset_steps,
                            min_gap=3,
                            max_gap=8,
                        ),
                        alpha=alpha_kfs,
                        speed=_const_track(DEFAULT_WORK_SPEED, end_beat),
                    ),
                ],
            ),
        )
    return lines, len(raw_spans)


def verify_father_dag_acyclic(lines: Sequence[JudgeLine]) -> bool:
    """契约不变量检查：所有判定线的 `father` 索引合法且无环。"""
    n = len(lines)
    for idx, line in enumerate(lines):
        seen = {idx}
        cur = int(line.father)
        while cur != -1:
            if not 0 <= cur < n or cur in seen:
                return False
            seen.add(cur)
            cur = int(lines[cur].father)
    return True


def compile_final_chart(
    stage1_chart: PhigrosChart,
    prediction: RouteBPrediction,
    control_sheet: GlobalControlSheet,
    structure: AudioStructure,
    bpm_points: Sequence[BpmPoint],
    *,
    legality_config: LegalityConfig | None = None,
    director_plan: ChoreographyDirectorPlan | None = None,
    rag_index: HumanMotifRagIndex | None = None,
) -> tuple[PhigrosChart, LegalityReport, CompiledRigStats]:
    """将 Stage-1 音符、4-DOF 摄像机骨架、高对比多线工作线与 v2/v3 装饰合成最终合法谱面。"""
    n_steps = int(prediction.n_steps)
    resolved_sheet = director_plan.control_sheet if director_plan is not None else control_sheet
    work_overrides = director_plan.work_mode_overrides if director_plan is not None else None
    stage_windows = plan_stage_windows(resolved_sheet, work_mode_overrides=work_overrides)
    nps_4hz, notes_by_slot = _compute_note_density_and_slots(stage1_chart, n_steps)

    (
        core_lines,
        cam_x_px,
        cam_y_px,
        cam_rot_deg,
        w1_local_tracks,
        active_fracs,
        n_recoils,
        n_work_g6,
        n_setpieces,
        active_windows,
    ) = _compile_core_rig_lines(
        prediction,
        resolved_sheet,
        structure,
        bpm_points,
        stage_windows=stage_windows,
        notes_by_slot=notes_by_slot,
    )

    decor_stats: DecorCompileStats | None = None
    if director_plan is not None:
        wall_blocked = [(w.start_s, w.end_s) for w in active_windows if w.mode in _WALL_MODES]
        classic_lines, ext_lines, decor_stats = compile_director_decor(
            director_plan,
            structure,
            bpm_points,
            float(prediction.duration_s),
            w1_local_tracks=w1_local_tracks,
            wall_blocked=wall_blocked,
            rag_index=rag_index,
            line_id_offset=len(core_lines),
        )
        all_lines = [*core_lines, *classic_lines, *ext_lines]
        n_decor_lines = len(classic_lines) + len(ext_lines)
        n_g8 = decor_stats.n_classic_cues + decor_stats.n_extended_cues
        n_g8_pairs = decor_stats.n_antiphonal_pairs
        n_frames = dict(decor_stats.classic_op_counts).get("PERSPECTIVE_FRAME", 0)
        peak_sim_g8 = decor_stats.peak_simultaneous_classic
        n_g4_rot = decor_stats.n_g4_rotating_accents
        motif_counts = decor_stats.classic_op_counts
    else:
        g8_lines, n_g8, n_g8_pairs, peak_sim_g8, n_g4_rot, motif_counts = _compile_g8_accent_pool(
            prediction,
            resolved_sheet,
            structure,
            bpm_points,
            nps_4hz,
            w1_local_tracks[2],
            active_windows,
            line_id_offset=len(core_lines),
        )
        frame_lines, n_frames = _compile_outer_frame_pair(
            resolved_sheet,
            structure,
            active_windows,
            bpm_points,
            float(prediction.duration_s),
            line_id_offset=len(core_lines) + len(g8_lines),
        )
        all_lines = [*core_lines, *g8_lines, *frame_lines]
        n_decor_lines = len(g8_lines) + len(frame_lines)

    acyclic = verify_father_dag_acyclic(all_lines)
    if not acyclic:
        raise RuntimeError("编译出的判定线 father 树存在环路或越界")

    resolved_meta = stage1_chart.meta.model_copy(
        update={"rpe_version": max(int(stage1_chart.meta.rpe_version), DEFAULT_RPE_VERSION)}
    )
    combined = stage1_chart.model_copy(update={"lines": all_lines, "meta": resolved_meta})
    post = postprocess_chart(combined, config=legality_config)

    mode_counts: dict[str, int] = {}
    for w in active_windows:
        key = canonical_stage_mode(w.mode)
        mode_counts[key] = mode_counts.get(key, 0) + 1

    stats = CompiledRigStats(
        n_working_lines=NUM_WORK_LINES,
        n_decor_lines=n_decor_lines,
        n_g8_accents=n_g8,
        n_g8_mirror_pairs=n_g8_pairs,
        n_frame_windows=n_frames,
        n_cam_recoils=n_recoils,
        n_work_g6_pulses=n_work_g6,
        peak_simultaneous_g8=peak_sim_g8,
        cam_x_range_px=(round(float(np.min(cam_x_px)), 1), round(float(np.max(cam_x_px)), 1)),
        cam_y_range_px=(round(float(np.min(cam_y_px)), 1), round(float(np.max(cam_y_px)), 1)),
        cam_rot_range_deg=(
            round(float(np.min(cam_rot_deg)), 2),
            round(float(np.max(cam_rot_deg)), 2),
        ),
        work_active_fracs=active_fracs,
        father_dag_acyclic=acyclic,
        n_g4_rotating_accents=n_g4_rot,
        n_setpieces=n_setpieces,
        g8_motif_counts=motif_counts,
        multiline_mode_counts=tuple(sorted(mode_counts.items())),
        decor_stats=decor_stats,
    )
    return post.chart, post.report, stats


def rig_stats_to_dict(stats: CompiledRigStats) -> dict[str, Any]:
    """将 `CompiledRigStats` 转为纯 JSON 可序列化字典。"""
    out: dict[str, Any] = {
        "n_working_lines": stats.n_working_lines,
        "n_decor_lines": stats.n_decor_lines,
        "n_g8_accents": stats.n_g8_accents,
        "n_g8_mirror_pairs": stats.n_g8_mirror_pairs,
        "n_g4_rotating_accents": stats.n_g4_rotating_accents,
        "n_setpieces": stats.n_setpieces,
        "g8_motif_counts": dict(stats.g8_motif_counts),
        "multiline_mode_counts": dict(stats.multiline_mode_counts),
        "n_frame_windows": stats.n_frame_windows,
        "n_cam_recoils": stats.n_cam_recoils,
        "n_work_g6_pulses": stats.n_work_g6_pulses,
        "peak_simultaneous_g8": stats.peak_simultaneous_g8,
        "cam_x_range_px": list(stats.cam_x_range_px),
        "cam_y_range_px": list(stats.cam_y_range_px),
        "cam_rot_range_deg": list(stats.cam_rot_range_deg),
        "work_active_fracs": list(stats.work_active_fracs),
        "father_dag_acyclic": stats.father_dag_acyclic,
    }
    if stats.decor_stats is not None:
        ds = stats.decor_stats
        out["v3_decor"] = {
            "n_classic_cues": ds.n_classic_cues,
            "n_extended_cues": ds.n_extended_cues,
            "extended_enabled": ds.extended_enabled,
            "n_classic_lines": ds.n_classic_lines,
            "n_pivot_rigs": ds.n_pivot_rigs,
            "n_extended_lines": ds.n_extended_lines,
            "n_rag_clips_used": ds.n_rag_clips_used,
            "n_parametric_cues": ds.n_parametric_cues,
            "extended_peripheral_ok": ds.extended_peripheral_ok,
            "extended_max_pulse_s": ds.extended_max_pulse_s,
            "n_antiphonal_pairs": ds.n_antiphonal_pairs,
            "peak_simultaneous_classic": ds.peak_simultaneous_classic,
            "classic_op_counts": dict(ds.classic_op_counts),
            "extended_op_counts": dict(ds.extended_op_counts),
        }
    return out


__all__ = [
    "DEFAULT_RPE_VERSION",
    "DEFAULT_WORK_SPEED",
    "MOTIF_CONVERGING_GUIDE_G5",
    "MOTIF_CURTAIN_GATES",
    "MOTIF_DIAGONAL_SLASH",
    "MOTIF_HORIZON_SHOCKWAVE",
    "MOTIF_ROTATING_FAN_G4",
    "STAGE_CRADLE_V",
    "STAGE_ORTHO_L_LEFT",
    "STAGE_ORTHO_L_RIGHT",
    "STAGE_SIDEWALL_DUAL",
    "STAGE_SINGLE_W1",
    "STAGE_SOLO_HANDOFF_CEIL",
    "STAGE_SOLO_HANDOFF_DIAG",
    "STAGE_SOLO_HANDOFF_WALL",
    "STAGE_TOP_BOTTOM",
    "CompiledRigStats",
    "StageWindow",
    "canonical_stage_mode",
    "compile_final_chart",
    "compile_working_rig",
    "plan_stage_windows",
    "rig_stats_to_dict",
    "verify_father_dag_acyclic",
]
