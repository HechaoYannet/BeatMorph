"""编译器无关的 20 Hz 时空射流与集体舞台场（ST-JEField）核心物理提取器。

设计原则（纯 NumPy / SciPy，零 sklearn 依赖，严格遵守 CLAUDE.md 红线 7）：
1. 全部物理与格式常量均由 ``beatmorph.core.contracts`` 与 ``beatmorph.field.grid`` 派生；
2. 所有时间轴换算一律经 ``seconds_to_tau`` / ``tau_to_seconds`` 完成，杜绝线性拍率假设；
3. 零随机采样、零原始 JSON 缓动/父子结构假设——无论原生 RPEJSON、多层叠加、`father` 刚体树，
   还是 Kipphi/KPA 1/16 拍线性烘焙导出，只要渲染出的世界系轨迹一致，特征输出近乎逐位不变；
4. 全部输出特征均为时长无关或无量纲物理量，可在 15 s 短测窗与 240 s 完整曲目上同尺度比较。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    EventKeyframe,
    PhigrosChart,
    fill_gaps,
)
from beatmorph.data.audio_align_qc import onset_envelope_from_waveform
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import SECONDS_PER_MINUTE, seconds_to_tau
from beatmorph_liner.audio_tokens import mert_novelty_flux

#: ST-JEField 世界系统一物理采样率（20 Hz = 50 ms 步长）。
ST_JEFIELD_SAMPLE_HZ: float = 20.0
ST_JEFIELD_DT: float = 1.0 / ST_JEFIELD_SAMPLE_HZ
#: 舞台集体场分析窗长（2.0 秒 = 40 帧）。
ST_JEFIELD_WINDOW_S: float = 2.0
ST_JEFIELD_WINDOW_FRAMES: int = round(ST_JEFIELD_WINDOW_S * ST_JEFIELD_SAMPLE_HZ)
#: 活跃时长上限（秒，防止异常长曲目内存爆炸）与下限（秒，兼容短单测夹具）。
MAX_ST_JEFIELD_DUR_S: float = 260.0
MIN_ST_JEFIELD_DUR_S: float = 4.0

#: 判定线可见性、低透明“灰雾”与高亮不透明阈值（均由 RPE_ALPHA_MAX 派生）。
VISIBLE_ALPHA_THRESHOLD: float = 3.825 / RPE_ALPHA_MAX
MURKY_ALPHA_UPPER: float = 95.0 / RPE_ALPHA_MAX
BRIGHT_ALPHA_THRESHOLD: float = 140.25 / RPE_ALPHA_MAX
#: 同向高亮平行线聚类角容差（度，模 180°）、屏幕内异位最小垂直间距（像素）与工作线空载明亮判定窗（秒）。
PARALLEL_BRIGHT_ANGLE_TOL_DEG: float = 12.0
PARALLEL_BRIGHT_MIN_SEP_PX: float = RPE_STAGE_HALF_HEIGHT / 18.0
IDLE_WORK_NOTE_WINDOW_S: float = 2.5
#: 多线同屏识读歧义物理常数（均由 RPE_STAGE_HALF_HEIGHT 派生，遵守红线 7）。
COINCIDENT_BAR_ANGLE_TOL_DEG: float = 8.0
COINCIDENT_BAR_SEP_PX: float = (2.0 * RPE_STAGE_HALF_HEIGHT) / 30.0
NOTE_RAY_CLOSE_MIN_PX: float = (2.0 * RPE_STAGE_HALF_HEIGHT) / 36.0
NOTE_RAY_CLOSE_MAX_PX: float = (2.0 * RPE_STAGE_HALF_HEIGHT) / 4.0
ACTIVE_BAR_NOTE_WINDOW_S: float = 0.75
SIMULT_BAR_NOTE_WINDOW_S: float = 0.35
SCISSOR_ANGLE_MIN_DEG: float = 10.0
SCISSOR_ANGLE_MAX_DEG: float = 65.0
SCISSOR_INTERSECT_DIST_PX: float = (2.0 * RPE_STAGE_HALF_HEIGHT) * (4.0 / 15.0)
SCISSOR_CENTROID_DIST_PX: float = (2.0 * RPE_STAGE_HALF_HEIGHT) * (17.0 / 45.0)
_MAX_RAY_CHECK_NOTES: int = 300
#: 玩家主打击视觉中心区域（归一化舞台坐标 [-1, 1]）。
PLAYZONE_HALF_X_NORM: float = 0.78
PLAYZONE_HALF_Y_NORM: float = 0.68
#: A 级 prpr 判定线默认半长（lineLength=6.0 × 半屏宽 = 4050 RPE-x）与有限 scaleX 核心打击盒。
DEFAULT_LINE_LENGTH_MULT: float = 6.0
DEFAULT_LINE_HALF_LEN_PX: float = DEFAULT_LINE_LENGTH_MULT * RPE_STAGE_HALF_WIDTH
STRIKE_ZONE_HALF_X_PX: float = 0.62 * RPE_STAGE_HALF_WIDTH
STRIKE_ZONE_Y_MIN_PX: float = -0.78 * RPE_STAGE_HALF_HEIGHT
STRIKE_ZONE_Y_MAX_PX: float = 0.52 * RPE_STAGE_HALF_HEIGHT
EXT_SHORT_PULSE_MAX_S: float = 1.5
EXT_ANTIPHONAL_WINDOW_S: float = 2.5
_SCALE_VIS_EPS: float = 1e-4
_SCALE_CLASSIC_ONE: float = 0.999
_COLOR_WHITE_MIN_RGB: int = 245

#: 可玩线人体工学流速带上下界（与 eval.py 保持契约一致）。
_SPEED_BAND_MIN: float = 4.5
_SPEED_BAND_MAX: float = 18.5
#: 原子运动弧段提取时最多扫描的非音符装饰线数（按运动能量确定性截断，保证行序无关）。
_MAX_SCAN_DECOR_LINES: int = 28
_STAGE_STATE_COLS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14)


@dataclass(frozen=True, slots=True)
class STJEFieldResult:
    """单张谱面的 20 Hz ST-JEField 物理场与聚合特征读数。"""

    dur_s: float
    has_audio_flux: bool
    has_audio_ssm: bool
    ts: NDArray[np.float64]
    taus: NDArray[np.float64]
    #: 形状 ``(K, T, 5)``，与 ``sample_world_tracks`` 通道一致，供下游人体工学复用以省去重复求值。
    world_tracks: NDArray[np.float64]
    features: dict[str, float]


@dataclass(frozen=True, slots=True)
class _WorldField20Hz:
    ts: NDArray[np.float64]
    taus: NDArray[np.float64]
    world_tracks: NDArray[np.float64]
    x_norm: NDArray[np.float64]
    y_norm: NDArray[np.float64]
    rot_rad: NDArray[np.float64]
    alpha_01: NDArray[np.float64]
    speed: NDArray[np.float64]
    non_ui_mask: NDArray[np.bool_]
    hit_active: NDArray[np.bool_]
    ant_cue: NDArray[np.bool_]
    stage_nps: NDArray[np.float64]
    line_nps: NDArray[np.float64]
    has_any_real_note: NDArray[np.bool_]
    scale_x: NDArray[np.float64]
    scale_y: NDArray[np.float64]
    color_nonwhite: NDArray[np.bool_]
    scale_visible: NDArray[np.bool_]
    seg_on_screen: NDArray[np.bool_]
    seg_in_playzone: NDArray[np.bool_]
    seg_periph_frac: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _Kinematics20Hz:
    vx: NDArray[np.float64]
    vy: NDArray[np.float64]
    w_rot: NDArray[np.float64]
    lin_speed: NDArray[np.float64]
    ang_speed: NDArray[np.float64]
    motion_mag: NDArray[np.float64]
    accel_mag: NDArray[np.float64]
    d_alpha_pos: NDArray[np.float64]
    vis: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class _AudioSignals20Hz:
    has_flux: bool
    has_ssm: bool
    flux_norm: NDArray[np.float64]
    win_flux: NDArray[np.float64]
    sec_bound: NDArray[np.bool_]
    audio_twins: list[tuple[int, int]]


def _safe_spearman(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if x.size < 6 or y.size < 6 or float(np.std(x)) < 1e-7 or float(np.std(y)) < 1e-7:
        return 0.0
    res = stats.spearmanr(x, y)
    val = float(res.statistic) if res.statistic is not None else 0.0
    return val if math.isfinite(val) else 0.0


def _build_note_incidence(
    chart: PhigrosChart,
    n_lines: int,
    n_frames: int,
    alpha_01: NDArray[np.float64],
    non_ui_mask: NDArray[np.bool_],
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    """构建非假音符的动态打击窗口、预判线掩码与平滑实时 NPS。"""
    hit_active = np.zeros((n_lines, n_frames), dtype=np.bool_)
    ant_cue = np.zeros((n_lines, n_frames), dtype=np.bool_)
    line_counts = np.zeros((n_lines, n_frames), dtype=np.float64)
    has_real = np.zeros(n_lines, dtype=np.bool_)

    pre_f = round(0.85 * ST_JEFIELD_SAMPLE_HZ)
    post_f = round(0.35 * ST_JEFIELD_SAMPLE_HZ)
    cue_lo = round(0.50 * ST_JEFIELD_SAMPLE_HZ)
    cue_hi = round(2.00 * ST_JEFIELD_SAMPLE_HZ)

    for note in chart.notes:
        if note.is_fake:
            continue
        lid = int(note.line_id)
        if not (0 <= lid < n_lines):
            continue
        has_real[lid] = True
        idx0 = round(float(note.t) * ST_JEFIELD_SAMPLE_HZ)
        idx1 = round((float(note.t) + float(note.hold_time)) * ST_JEFIELD_SAMPLE_HZ)
        if 0 <= idx0 < n_frames:
            line_counts[lid, idx0] += 1.0
        a0 = max(0, idx0 - pre_f)
        a1 = min(n_frames, idx1 + post_f + 1)
        if a1 > a0:
            hit_active[lid, a0:a1] = True
        c0 = max(0, idx0 - cue_hi)
        c1 = min(n_frames, idx0 - cue_lo)
        if c1 > c0:
            ant_cue[lid, c0:c1] = True

    ant_cue &= (~hit_active) & (alpha_01 > VISIBLE_ALPHA_THRESHOLD) & non_ui_mask[:, None]

    rad_k = round(1.5 * ST_JEFIELD_SAMPLE_HZ)
    xk = np.arange(-rad_k, rad_k + 1, dtype=np.float64) * ST_JEFIELD_DT
    kern = np.exp(-0.5 * (xk / 0.5) ** 2)
    kern /= float(np.sum(kern)) * ST_JEFIELD_DT
    stage_nps = np.convolve(np.sum(line_counts, axis=0), kern, mode="same")
    line_nps = np.zeros_like(line_counts)
    for lid in np.flatnonzero(has_real):
        line_nps[lid] = np.convolve(line_counts[lid], kern, mode="same")
    return hit_active, ant_cue, stage_nps, line_nps, has_real


def _eval_numeric_ext_track(
    keyframes: list[EventKeyframe],
    taus: NDArray[np.float64],
    default: float = 1.0,
) -> NDArray[np.float64]:
    """向量化求值 extended.scale_x / scale_y 轨（空轨零开销返回常量 default）。"""
    if not keyframes:
        return np.full(taus.shape, float(default), dtype=np.float64)
    filled = fill_gaps(list(keyframes))
    n_kf = len(filled)
    starts = np.array([kf.start_time.to_beats() for kf in filled], dtype=np.float64)
    ends = np.array([kf.end_time.to_beats() for kf in filled], dtype=np.float64)
    pref_ends = np.maximum.accumulate(ends)
    first = np.searchsorted(pref_ends, taus, side="left")
    last = np.searchsorted(starts, taus, side="right") - 1
    hit = (first < n_kf) & (first <= last)

    out = np.full(taus.shape, float(default), dtype=np.float64)
    if not bool(np.any(hit)):
        return out
    sel = first[hit]
    pts = taus[hit]
    vals = np.empty(pts.shape[0], dtype=np.float64)
    for cand in np.unique(sel):
        kf = filled[int(cand)]
        mask = sel == cand
        sub = pts[mask]
        st, et = float(starts[cand]), float(ends[cand])
        if (
            kf.easing_type == 1
            and not kf.bezier
            and kf.easing_left == 0.0
            and kf.easing_right == 1.0
            and isinstance(kf.start, int | float)
            and isinstance(kf.end, int | float)
        ):
            s_v, e_v = float(kf.start), float(kf.end)
            if et > st:
                t_u = np.clip((sub - st) / (et - st), 0.0, 1.0)
                vals[mask] = s_v + (e_v - s_v) * t_u
            else:
                vals[mask] = s_v
        else:
            vals[mask] = [kf.numeric_at(float(p), default) for p in sub]
    out[hit] = vals
    return out


def _eval_color_nonwhite_track(
    keyframes: list[EventKeyframe],
    taus: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """向量化检测 extended.color 是否在对应时刻呈现非纯白着色（任一 RGB 通道 < 245）。"""
    if not keyframes:
        return np.zeros(taus.shape, dtype=np.bool_)
    filled = fill_gaps(list(keyframes))
    n_kf = len(filled)
    starts = np.array([kf.start_time.to_beats() for kf in filled], dtype=np.float64)
    ends = np.array([kf.end_time.to_beats() for kf in filled], dtype=np.float64)
    pref_ends = np.maximum.accumulate(ends)
    first = np.searchsorted(pref_ends, taus, side="left")
    last = np.searchsorted(starts, taus, side="right") - 1
    hit = (first < n_kf) & (first <= last)

    out = np.zeros(taus.shape, dtype=np.bool_)
    if not bool(np.any(hit)):
        return out
    sel = first[hit]
    pts = taus[hit]
    flags = np.zeros(pts.shape[0], dtype=np.bool_)
    for cand in np.unique(sel):
        kf = filled[int(cand)]
        mask = sel == cand
        if isinstance(kf.start, tuple) and isinstance(kf.end, tuple) and kf.start == kf.end:
            flags[mask] = (
                min(int(kf.start[0]), int(kf.start[1]), int(kf.start[2])) < _COLOR_WHITE_MIN_RGB
            )
        else:
            sub = pts[mask]
            res_b: list[bool] = []
            for p in sub:
                val = kf.value_at(float(p))
                if isinstance(val, tuple) and len(val) == 3:
                    res_b.append(min(int(val[0]), int(val[1]), int(val[2])) < _COLOR_WHITE_MIN_RGB)
                else:
                    res_b.append(False)
            flags[mask] = np.asarray(res_b, dtype=np.bool_)
    out[hit] = flags
    return out


def _segment_box_overlap(
    x_px: NDArray[np.float64],
    y_px: NDArray[np.float64],
    dx: NDArray[np.float64],
    dy: NDArray[np.float64],
    half_len: NDArray[np.float64],
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """向量化精确 Liang-Barsky 有限线段 vs 轴对齐矩形相交判定与盒内重叠长度。"""
    valid_dx = np.abs(dx) > 1e-9
    safe_dx = np.where(valid_dx, dx, 1.0)
    tx1 = (xmin - x_px) / safe_dx
    tx2 = (xmax - x_px) / safe_dx
    in_x = (x_px >= xmin) & (x_px <= xmax)
    t_xlo = np.where(valid_dx, np.minimum(tx1, tx2), np.where(in_x, -np.inf, np.inf))
    t_xhi = np.where(valid_dx, np.maximum(tx1, tx2), np.where(in_x, np.inf, -np.inf))

    valid_dy = np.abs(dy) > 1e-9
    safe_dy = np.where(valid_dy, dy, 1.0)
    ty1 = (ymin - y_px) / safe_dy
    ty2 = (ymax - y_px) / safe_dy
    in_y = (y_px >= ymin) & (y_px <= ymax)
    t_ylo = np.where(valid_dy, np.minimum(ty1, ty2), np.where(in_y, -np.inf, np.inf))
    t_yhi = np.where(valid_dy, np.maximum(ty1, ty2), np.where(in_y, np.inf, -np.inf))

    t_enter = np.maximum(-half_len, np.maximum(t_xlo, t_ylo))
    t_exit = np.minimum(half_len, np.minimum(t_xhi, t_yhi))
    intersects = (half_len > 1e-4) & (t_exit >= t_enter)
    overlap_len = np.where(intersects, np.maximum(0.0, t_exit - t_enter), 0.0)
    return intersects, overlap_len


def _sample_extended_geometry(
    chart: PhigrosChart,
    taus: NDArray[np.float64],
    x_norm: NDArray[np.float64],
    y_norm: NDArray[np.float64],
    rot_rad: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.float64],
]:
    """采样 extended(scale_x/scale_y/color) 并计算精确有限线段屏幕与核心打击盒几何。"""
    n_lines, n_frames = x_norm.shape
    scale_x = np.ones((n_lines, n_frames), dtype=np.float64)
    scale_y = np.ones((n_lines, n_frames), dtype=np.float64)
    color_nonwhite = np.zeros((n_lines, n_frames), dtype=np.bool_)

    any_ext = False
    for lid, line in enumerate(chart.lines):
        ext = line.extended
        if ext.scale_x:
            scale_x[lid] = np.maximum(0.0, _eval_numeric_ext_track(ext.scale_x, taus, 1.0))
            any_ext = True
        if ext.scale_y:
            scale_y[lid] = np.maximum(0.0, _eval_numeric_ext_track(ext.scale_y, taus, 1.0))
            any_ext = True
        if ext.color:
            color_nonwhite[lid] = _eval_color_nonwhite_track(ext.color, taus)
            any_ext = True

    scale_visible = (scale_x > _SCALE_VIS_EPS) & (scale_y > _SCALE_VIS_EPS)
    classic_playzone = (np.abs(x_norm) <= PLAYZONE_HALF_X_NORM) & (
        np.abs(y_norm) <= PLAYZONE_HALF_Y_NORM
    )
    if not any_ext:
        # 零扩展轨经典谱快路径：与 v3.2 100% 逐位一致且零额外计算开销
        x_px = x_norm * RPE_STAGE_HALF_WIDTH
        y_px = y_norm * RPE_STAGE_HALF_HEIGHT
        phi = -rot_rad
        dx, dy = np.cos(phi), np.sin(phi)
        half_len = np.full((n_lines, n_frames), DEFAULT_LINE_HALF_LEN_PX, dtype=np.float64)
        seg_on_scr, scr_len = _segment_box_overlap(
            x_px,
            y_px,
            dx,
            dy,
            half_len,
            xmin=-RPE_STAGE_HALF_WIDTH,
            xmax=RPE_STAGE_HALF_WIDTH,
            ymin=-RPE_STAGE_HALF_HEIGHT,
            ymax=RPE_STAGE_HALF_HEIGHT,
        )
        _stk_hit, stk_len = _segment_box_overlap(
            x_px,
            y_px,
            dx,
            dy,
            half_len,
            xmin=-STRIKE_ZONE_HALF_X_PX,
            xmax=STRIKE_ZONE_HALF_X_PX,
            ymin=STRIKE_ZONE_Y_MIN_PX,
            ymax=STRIKE_ZONE_Y_MAX_PX,
        )
        periph = np.where(
            scr_len > 1e-4, np.clip(1.0 - stk_len / np.maximum(1e-4, scr_len), 0.0, 1.0), 1.0
        )
        return scale_x, scale_y, color_nonwhite, scale_visible, seg_on_scr, classic_playzone, periph

    x_px = x_norm * RPE_STAGE_HALF_WIDTH
    y_px = y_norm * RPE_STAGE_HALF_HEIGHT
    phi = -rot_rad
    dx, dy = np.cos(phi), np.sin(phi)
    half_len = np.where(scale_visible, DEFAULT_LINE_HALF_LEN_PX * scale_x, 0.0)
    seg_on_scr, scr_len = _segment_box_overlap(
        x_px,
        y_px,
        dx,
        dy,
        half_len,
        xmin=-RPE_STAGE_HALF_WIDTH,
        xmax=RPE_STAGE_HALF_WIDTH,
        ymin=-RPE_STAGE_HALF_HEIGHT,
        ymax=RPE_STAGE_HALF_HEIGHT,
    )
    stk_hit, stk_len = _segment_box_overlap(
        x_px,
        y_px,
        dx,
        dy,
        half_len,
        xmin=-STRIKE_ZONE_HALF_X_PX,
        xmax=STRIKE_ZONE_HALF_X_PX,
        ymin=STRIKE_ZONE_Y_MIN_PX,
        ymax=STRIKE_ZONE_Y_MAX_PX,
    )
    is_finite_sx = scale_x < _SCALE_CLASSIC_ONE
    seg_in_playzone = scale_visible & np.where(is_finite_sx, stk_hit, classic_playzone)
    periph = np.where(
        scr_len > 1e-4, np.clip(1.0 - stk_len / np.maximum(1e-4, scr_len), 0.0, 1.0), 1.0
    )
    return scale_x, scale_y, color_nonwhite, scale_visible, seg_on_scr, seg_in_playzone, periph


def _compute_world_field_20hz(chart: PhigrosChart, dur_s: float) -> _WorldField20Hz:
    """将任意 PhigrosChart 求值至 20 Hz 编译无关世界系张量。"""
    eff_dur = float(min(MAX_ST_JEFIELD_DUR_S, max(MIN_ST_JEFIELD_DUR_S, dur_s)))
    n_frames = max(ST_JEFIELD_WINDOW_FRAMES, round(eff_dur * ST_JEFIELD_SAMPLE_HZ))
    ts = np.arange(n_frames, dtype=np.float64) * ST_JEFIELD_DT
    taus = np.array([seconds_to_tau(float(t), chart.bpm_points) for t in ts], dtype=np.float64)

    n_lines = len(chart.lines)
    if n_lines == 0:
        empty_tr = np.zeros((0, n_frames, 5), dtype=np.float64)
        empty_f = np.zeros((0, n_frames), dtype=np.float64)
        empty_b = np.zeros((0, n_frames), dtype=np.bool_)
        empty_k = np.zeros(0, dtype=np.bool_)
        return _WorldField20Hz(
            ts=ts,
            taus=taus,
            world_tracks=empty_tr,
            x_norm=empty_f,
            y_norm=empty_f,
            rot_rad=empty_f,
            alpha_01=empty_f,
            speed=empty_f,
            non_ui_mask=empty_k,
            hit_active=empty_b,
            ant_cue=empty_b,
            stage_nps=np.zeros(n_frames, dtype=np.float64),
            line_nps=empty_f,
            has_any_real_note=empty_k,
            scale_x=empty_f,
            scale_y=empty_f,
            color_nonwhite=empty_b,
            scale_visible=empty_b,
            seg_on_screen=empty_b,
            seg_in_playzone=empty_b,
            seg_periph_frac=empty_f,
        )

    tr = sample_world_tracks(chart, taus).numpy().astype(np.float64)
    x_norm = tr[:, :, 0] / RPE_STAGE_HALF_WIDTH
    y_norm = tr[:, :, 1] / RPE_STAGE_HALF_HEIGHT
    rot_rad = np.deg2rad(tr[:, :, 2])

    # 与契约 JudgeLine.pose_at 对齐：沿 father 链累加透明度后再钳位到 [0, 1]
    alpha_raw = tr[:, :, 3].copy()
    for lid, line in enumerate(chart.lines):
        if line.father != -1:
            for anc in line.ancestry(chart)[1:]:
                alpha_raw[lid] += tr[anc.line_id, :, 3]
    alpha_01 = np.clip(alpha_raw / RPE_ALPHA_MAX, 0.0, 1.0)
    non_ui_mask = np.array([line.attach_ui is None for line in chart.lines], dtype=np.bool_)

    hit_active, ant_cue, stage_nps, line_nps, has_real = _build_note_incidence(
        chart,
        n_lines,
        n_frames,
        alpha_01,
        non_ui_mask,
    )
    (
        scale_x,
        scale_y,
        color_nonwhite,
        scale_visible,
        seg_on_screen,
        seg_in_playzone,
        seg_periph_frac,
    ) = _sample_extended_geometry(chart, taus, x_norm, y_norm, rot_rad)
    return _WorldField20Hz(
        ts=ts,
        taus=taus,
        world_tracks=tr,
        x_norm=x_norm,
        y_norm=y_norm,
        rot_rad=rot_rad,
        alpha_01=alpha_01,
        speed=tr[:, :, 4],
        non_ui_mask=non_ui_mask,
        hit_active=hit_active,
        ant_cue=ant_cue,
        stage_nps=stage_nps,
        line_nps=line_nps,
        has_any_real_note=has_real,
        scale_x=scale_x,
        scale_y=scale_y,
        color_nonwhite=color_nonwhite,
        scale_visible=scale_visible,
        seg_on_screen=seg_on_screen,
        seg_in_playzone=seg_in_playzone,
        seg_periph_frac=seg_periph_frac,
    )


def _compute_ssm_boundaries_and_twins(
    emb: NDArray[np.float32],
    n_win: int,
    offset_s: float,
) -> tuple[NDArray[np.bool_], list[tuple[int, int]]]:
    """基于 2 秒池化 MERT 余弦自相似矩阵提取乐段边界与远距音频孪生窗对。"""
    rate = float(MERT_FRAME_RATE_HZ)
    win_emb = np.zeros((n_win, emb.shape[1]), dtype=np.float32)
    for w in range(n_win):
        t0 = float(w) * ST_JEFIELD_WINDOW_S + float(offset_s)
        t1 = float(w + 1) * ST_JEFIELD_WINDOW_S + float(offset_s)
        i0 = int(np.clip(round(t0 * rate), 0, emb.shape[0] - 1))
        i1 = int(np.clip(round(t1 * rate), i0 + 1, emb.shape[0]))
        vec = emb[i0:i1].mean(axis=0)
        win_emb[w] = vec / (float(np.linalg.norm(vec)) + 1e-8)

    ssm = win_emb @ win_emb.T
    sec_bound = np.zeros(n_win, dtype=np.bool_)
    half_win = 4 if n_win >= 12 else max(2, n_win // 4)
    if n_win > 2 * half_win + 2:
        nov = np.zeros(n_win, dtype=np.float64)
        for w in range(half_win, n_win - half_win):
            b1 = float(np.mean(ssm[w - half_win : w, w - half_win : w]))
            b2 = float(np.mean(ssm[w : w + half_win, w : w + half_win]))
            cross = float(np.mean(ssm[w - half_win : w, w : w + half_win]))
            nov[w] = 0.5 * (b1 + b2) - cross
        interior = nov[half_win:-half_win]
        thr = float(np.mean(interior) + 0.85 * np.std(interior))
        for w in range(half_win + 1, n_win - half_win - 1):
            if nov[w] >= thr and nov[w] >= nov[w - 1] and nov[w] >= nov[w + 1]:
                sec_bound[w] = True

    twins: list[tuple[int, int]] = []
    min_gap = 8 if n_win >= 20 else max(4, n_win // 3)
    if n_win > min_gap + 2:
        ii, jj = np.triu_indices(n_win, k=min_gap)
        sims = ssm[ii, jj]
        if sims.size >= 6:
            k_top = max(3, min(20, round(0.03 * sims.size)))
            top_idx = np.argpartition(sims, -k_top)[-k_top:]
            for idx in top_idx:
                if float(sims[idx]) >= 0.72:
                    twins.append((int(ii[idx]), int(jj[idx])))
    return sec_bound, twins


def _compute_audio_signals_20hz(
    ts: NDArray[np.float64],
    *,
    waveform: NDArray[np.floating[Any]] | None,
    sample_rate: int | None,
    mert_features: NDArray[np.floating[Any]] | None,
    offset_s: float,
) -> _AudioSignals20Hz:
    """将 75 Hz MERT 特征或波形频谱通量严格对齐至 20 Hz 真实秒时间轴。"""
    n_frames = int(ts.shape[0])
    n_win = max(1, n_frames // ST_JEFIELD_WINDOW_FRAMES)
    zeros_f = np.zeros(n_frames, dtype=np.float64)
    ones_w = np.ones(n_win, dtype=np.float64)
    zeros_b = np.zeros(n_win, dtype=np.bool_)

    flux_75: NDArray[np.float64] | None = None
    emb: NDArray[np.float32] | None = None
    if mert_features is not None and mert_features.size > 0:
        arr = np.asarray(mert_features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] >= 16:
            emb = arr
            flux_75 = mert_novelty_flux(arr).astype(np.float64)
    if (
        flux_75 is None
        and waveform is not None
        and sample_rate is not None
        and sample_rate > 0
        and waveform.size > 0
    ):
        wf_flux = onset_envelope_from_waveform(waveform, int(sample_rate))
        if wf_flux.size >= 16:
            flux_75 = wf_flux.astype(np.float64)

    if flux_75 is None or flux_75.size < 16:
        return _AudioSignals20Hz(False, False, zeros_f, ones_w, zeros_b, [])

    rate = float(MERT_FRAME_RATE_HZ)
    mert_idx = np.clip(
        np.rint((ts + float(offset_s)) * rate).astype(np.int64),
        0,
        flux_75.shape[0] - 1,
    )
    flux_20 = np.maximum.reduce(
        [flux_75[np.clip(mert_idx + d, 0, flux_75.shape[0] - 1)] for d in (-2, -1, 0, 1, 2)],
    )
    med_f = float(np.median(flux_20))
    iqr_f = float(np.percentile(flux_20, 75) - np.percentile(flux_20, 25)) + 1e-8
    flux_norm = np.clip((flux_20 - med_f) / iqr_f, -2.0, 10.0)

    flux_pos = flux_20 - float(np.min(flux_20)) + 1e-4
    med_pos = float(np.median(flux_pos)) + 1e-8
    win_flux = np.ones(n_win, dtype=np.float64)
    for w in range(n_win):
        f0 = w * ST_JEFIELD_WINDOW_FRAMES
        f1 = min(n_frames, f0 + ST_JEFIELD_WINDOW_FRAMES)
        if f1 > f0:
            win_flux[w] = float(np.mean(flux_pos[f0:f1])) / med_pos

    if emb is None or emb.shape[1] < 2 or n_win < 8:
        return _AudioSignals20Hz(True, False, flux_norm, win_flux, zeros_b, [])

    sec_bound, twins = _compute_ssm_boundaries_and_twins(emb, n_win, offset_s)
    return _AudioSignals20Hz(True, True, flux_norm, win_flux, sec_bound, twins)


def _fit_camera_r2(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    vx: NDArray[np.float64],
    vy: NDArray[np.float64],
    w_rot: NDArray[np.float64],
) -> tuple[float, float]:
    """拟合 4-DOF 虚拟摄像机相似变换速度场并返回 ``(R^2, cam_energy)``。"""
    m = int(x.shape[0])
    if m < 2:
        return 0.0, 0.0
    vel_energy = float(np.sum(vx * vx + vy * vy + (w_rot / math.pi) ** 2))
    if vel_energy < 1e-4:
        return 0.0, 0.0

    design = np.zeros((3 * m, 4), dtype=np.float64)
    target = np.zeros(3 * m, dtype=np.float64)
    design[:m, 0] = 1.0
    design[:m, 2] = -y
    design[:m, 3] = x
    target[:m] = vx
    design[m : 2 * m, 1] = 1.0
    design[m : 2 * m, 2] = x
    design[m : 2 * m, 3] = y
    target[m : 2 * m] = vy
    design[2 * m :, 2] = 1.0 / math.pi
    target[2 * m :] = w_rot / math.pi

    params, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    ss_res = float(np.sum((target - design @ params) ** 2))
    r2 = float(max(0.0, min(1.0, 1.0 - ss_res / (vel_energy + 1e-12))))
    return r2, float(math.sqrt(float(np.sum(params * params))))


def _continuous_stage_symmetry(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    rot_rad: NDArray[np.float64],
    alpha: NDArray[np.float64],
) -> float:
    """无启发式宏预设的连续软高斯舞台对称能（X 镜像 / Y 镜像 / 中心反演）。"""
    m = int(x.shape[0])
    if m < 2:
        return 0.0
    if m > 24:
        order = np.argsort(-alpha, kind="mergesort")[:24]
        x, y, rot_rad, alpha = x[order], y[order], rot_rad[order], alpha[order]
    c2 = np.cos(2.0 * rot_rad)
    s2 = np.sin(2.0 * rot_rad)
    sig_p2 = 0.14 * 0.14
    sig_a2 = 0.25 * 0.25
    weights = alpha / (float(np.sum(alpha)) + 1e-8)

    def _pair_score(
        tx: NDArray[np.float64],
        ty: NDArray[np.float64],
        tc2: NDArray[np.float64],
        ts2: NDArray[np.float64],
    ) -> float:
        d2 = (x[:, None] - tx[None, :]) ** 2 + (y[:, None] - ty[None, :]) ** 2
        da2 = (c2[:, None] - tc2[None, :]) ** 2 + (s2[:, None] - ts2[None, :]) ** 2
        sim = np.exp(-0.5 * d2 / sig_p2 - 0.5 * da2 / sig_a2)
        np.fill_diagonal(sim, 0.0)
        return float(np.sum(weights * np.max(sim, axis=1)))

    return float(
        max(
            _pair_score(x, -y, c2, -s2),
            _pair_score(-x, y, c2, -s2),
            _pair_score(-x, -y, c2, s2),
        ),
    )


def _split_long_arc(
    motion_1d: NDArray[np.float64],
    start_i: int,
    end_i: int,
) -> list[tuple[int, int]]:
    """将超过 4 秒的连续运动弧按局部速度谷值切分为子弧段。"""
    max_len = round(4.0 * ST_JEFIELD_SAMPLE_HZ)
    lo_off = round(1.0 * ST_JEFIELD_SAMPLE_HZ)
    hi_off = round(3.0 * ST_JEFIELD_SAMPLE_HZ)
    tail_pad = round(0.5 * ST_JEFIELD_SAMPLE_HZ)
    spans: list[tuple[int, int]] = []
    cur = start_i
    while end_i - cur > max_len:
        lo_m = cur + lo_off
        hi_m = min(end_i - tail_pad, cur + hi_off)
        if hi_m <= lo_m:
            break
        split_i = lo_m + int(np.argmin(motion_1d[lo_m:hi_m]))
        spans.append((cur, split_i))
        cur = split_i
    spans.append((cur, end_i))
    return spans


def _encode_single_arc(
    *,
    lid: int,
    a: int,
    b: int,
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    jx: NDArray[np.float64],
    jy: NDArray[np.float64],
    j_rot: NDArray[np.float64],
    flux_norm: NDArray[np.float64],
    u_grid: NDArray[np.float64],
) -> tuple[float, ...] | None:
    """将单条原子弧段 ``[a, b)`` 编码为 16 维编译无关运动学摘要。"""
    length = b - a
    if length < 3:
        return None
    m_seg = kin.motion_mag[lid, a:b]
    m_peak = float(np.max(m_seg))
    if m_peak < 0.08:
        return None

    n_frames = int(wf.x_norm.shape[1])
    arc_dur_s = float(length) * ST_JEFIELD_DT
    arc_dur_b = max(0.01, float(wf.taus[min(b - 1, n_frames - 1)] - wf.taus[a]))
    u_src = np.linspace(0.0, 1.0, length, dtype=np.float64)
    m_prof = np.interp(u_grid, u_src, m_seg / (m_peak + 1e-8))
    u_peak = float(np.argmax(m_seg)) / float(max(1, length - 1))

    head_m = float(np.mean(m_prof[:4]))
    tail_m = float(np.mean(m_prof[8:]))
    prof_cv = float(np.std(m_prof)) / (float(np.mean(m_prof)) + 1e-6)
    prof_span = float(np.max(m_prof) - np.min(m_prof))
    is_easeout_decay = 1.0 if (u_peak <= 0.25 and tail_m <= 0.45 * head_m) else 0.0
    is_easein_build = 1.0 if (u_peak >= 0.72 and head_m <= 0.45 * tail_m) else 0.0
    is_nonlinear = 1.0 if (prof_cv >= 0.22 or prof_span >= 0.48) else 0.0

    dx_tot = float(wf.x_norm[lid, b - 1] - wf.x_norm[lid, a])
    dy_tot = float(wf.y_norm[lid, b - 1] - wf.y_norm[lid, a])
    dr_tot = float(wf.rot_rad[lid, b - 1] - wf.rot_rad[lid, a]) / math.pi
    net_disp = math.sqrt(dx_tot * dx_tot + dy_tot * dy_tot + dr_tot * dr_tot)
    straightness = float(min(1.0, net_disp / (float(np.sum(m_seg) * ST_JEFIELD_DT) + 1e-8)))

    vx_s = kin.vx[lid, a:b]
    vy_s = kin.vy[lid, a:b]
    th_s = wf.rot_rad[lid, a:b]
    v_norm_s = -vx_s * np.sin(th_s) + vy_s * np.cos(th_s)
    e_lin = float(np.sum(vx_s * vx_s + vy_s * vy_s))
    e_spin = float(np.sum(kin.ang_speed[lid, a:b] ** 2))
    e_tot = e_lin + e_spin + 1e-8
    normal_frac = float(np.sum(v_norm_s * v_norm_s)) / e_tot
    spin_frac = e_spin / e_tot

    orbit_coh = _compute_arc_orbit_coherence(
        wf.x_norm[lid, a:b],
        wf.y_norm[lid, a:b],
        vx_s,
        vy_s,
        kin.w_rot[lid, a:b],
        e_lin=e_lin,
        e_spin=e_spin,
        e_tot=e_tot,
    )
    j_sq = float(
        np.mean(jx[lid, a:b] ** 2 + jy[lid, a:b] ** 2 + (j_rot[lid, a:b] / math.pi) ** 2),
    )
    dim_jerk = j_sq * (arc_dur_s**4) / (m_peak * m_peak + 1e-6)
    smoothness = float(1.0 / (1.0 + math.log1p(max(0.0, dim_jerk)) / 4.0))

    alpha_delta = float(np.max(wf.alpha_01[lid, a:b]) - np.min(wf.alpha_01[lid, a:b]))
    is_play = 1.0 if float(np.mean(wf.hit_active[lid, a:b])) >= 0.35 else 0.0
    is_pure_decor = 0.0 if bool(wf.has_any_real_note[lid]) else 1.0
    rot_exc_deg = float(math.degrees(np.sum(np.abs(kin.w_rot[lid, a:b])) * ST_JEFIELD_DT))
    is_rot_gesture = 1.0 if (rot_exc_deg >= 12.0 or spin_frac >= 0.15) else 0.0
    is_wide_spin = 1.0 if rot_exc_deg >= 45.0 else 0.0
    start_t_s = float(a) * ST_JEFIELD_DT
    is_g8 = (
        1.0 if (is_easeout_decay > 0.5 and alpha_delta >= 0.25 and straightness >= 0.45) else 0.0
    )
    is_g6 = 1.0 if (is_play > 0.5 and straightness <= 0.40 and 0.15 <= arc_dur_s <= 1.5) else 0.0

    s_lo, s_hi = max(0, a - 2), min(n_frames, a + 3)
    e_lo, e_hi = max(0, b - 3), min(n_frames, b + 2)
    start_z = float(np.max(flux_norm[s_lo:s_hi])) if s_hi > s_lo else 0.0
    end_z = float(np.max(flux_norm[e_lo:e_hi])) if e_hi > e_lo else 0.0

    return (
        arc_dur_b,
        u_peak,
        straightness,
        normal_frac,
        spin_frac,
        orbit_coh,
        alpha_delta,
        smoothness,
        is_play,
        start_z,
        end_z,
        is_easeout_decay,
        is_easein_build,
        is_nonlinear,
        is_g8,
        is_g6,
        is_rot_gesture,
        is_pure_decor,
        is_wide_spin,
        start_t_s,
        float(lid),
    )


def _compute_arc_orbit_coherence(
    x_s: NDArray[np.float64],
    y_s: NDArray[np.float64],
    vx_s: NDArray[np.float64],
    vy_s: NDArray[np.float64],
    w_s: NDArray[np.float64],
    *,
    e_lin: float,
    e_spin: float,
    e_tot: float,
) -> float:
    """计算瞬时旋转中心（ICR）稳定性，编译无关检测圆周/摆线公转。"""
    if e_lin <= 0.02 * e_tot or e_spin <= 0.02 * e_tot or x_s.size < 5:
        return 0.0
    valid_w = np.abs(w_s) > 0.25
    if int(np.sum(valid_w)) < 4:
        return 0.0
    icr_x = x_s[valid_w] - vy_s[valid_w] / w_s[valid_w]
    icr_y = y_s[valid_w] + vx_s[valid_w] / w_s[valid_w]
    rad_icr = np.hypot(
        x_s[valid_w] - float(np.median(icr_x)),
        y_s[valid_w] - float(np.median(icr_y)),
    )
    med_r = float(np.median(rad_icr))
    if not (0.08 <= med_r <= 4.0):
        return 0.0
    icr_spread = float(math.hypot(float(np.std(icr_x)), float(np.std(icr_y))))
    return float(math.exp(-icr_spread / (0.35 * med_r + 0.08)))


def _extract_gesture_invariants(
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    flux_norm: NDArray[np.float64],
    dur_s: float,
) -> dict[str, float]:
    """从连续世界轨切分原子运动弧段并汇总编译无关运动学不变量。"""
    n_lines = int(wf.x_norm.shape[0])
    dur_min = max(1e-3, dur_s / SECONDS_PER_MINUTE)

    ax = np.gradient(kin.vx, ST_JEFIELD_DT, axis=1)
    ay = np.gradient(kin.vy, ST_JEFIELD_DT, axis=1)
    jx = np.gradient(ax, ST_JEFIELD_DT, axis=1)
    jy = np.gradient(ay, ST_JEFIELD_DT, axis=1)
    j_rot = np.gradient(np.gradient(kin.w_rot, ST_JEFIELD_DT, axis=1), ST_JEFIELD_DT, axis=1)

    dx_step = np.abs(np.diff(wf.x_norm, axis=1, prepend=wf.x_norm[:, :1]))
    dy_step = np.abs(np.diff(wf.y_norm, axis=1, prepend=wf.y_norm[:, :1]))
    dr_step = np.abs(np.diff(wf.rot_rad, axis=1, prepend=wf.rot_rad[:, :1]))
    is_cut = (np.hypot(dx_step, dy_step) > 0.35) | (dr_step > math.radians(48.0))

    playable_cuts = int(np.sum(is_cut & wf.hit_active & kin.vis))
    decor_cuts = int(np.sum(is_cut & (~wf.hit_active) & kin.vis))

    play_lids = [lid for lid in range(n_lines) if bool(np.any(wf.hit_active[lid]))]
    decor_lids = [
        lid for lid in range(n_lines) if lid not in play_lids and int(np.sum(kin.vis[lid])) >= 6
    ]
    if len(decor_lids) > _MAX_SCAN_DECOR_LINES:
        energies = np.array(
            [float(np.sum(kin.motion_mag[lid] * kin.vis[lid])) for lid in decor_lids],
            dtype=np.float64,
        )
        top_order = np.argsort(-energies, kind="mergesort")[:_MAX_SCAN_DECOR_LINES]
        decor_lids = [decor_lids[int(i)] for i in top_order]

    u_grid = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    records: list[tuple[float, ...]] = []
    for lid in play_lids + decor_lids:
        active = kin.vis[lid] & (kin.motion_mag[lid] > 0.06) & (~is_cut[lid])
        padded = np.concatenate(([False], active, [False]))
        edges = np.diff(padded.astype(np.int8))
        for s_idx, e_idx in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        ):
            for a, b in _split_long_arc(kin.motion_mag[lid], int(s_idx), int(e_idx)):
                rec = _encode_single_arc(
                    lid=lid,
                    a=a,
                    b=b,
                    wf=wf,
                    kin=kin,
                    jx=jx,
                    jy=jy,
                    j_rot=j_rot,
                    flux_norm=flux_norm,
                    u_grid=u_grid,
                )
                if rec is not None:
                    records.append(rec)

    return _summarize_gesture_records(records, playable_cuts, decor_cuts, dur_min)


def _summarize_gesture_records(
    records: list[tuple[float, ...]],
    playable_cuts: int,
    decor_cuts: int,
    dur_min: float,
) -> dict[str, float]:
    """将原子弧段列表聚合为时长归一化的编译无关标量特征。"""
    if not records:
        return {
            "n_gestures_total": 0.0,
            "n_gestures_play": 0.0,
            "n_gestures_decor": 0.0,
            "gestures_per_min": 0.0,
            "play_gestures_per_min": 0.0,
            "decor_gestures_per_min": 0.0,
            "playable_cuts_per_min": float(playable_cuts) / dur_min,
            "decor_cuts_per_min": float(decor_cuts) / dur_min,
            "gest_u_peak_mean": 0.5,
            "gest_easeout_frac": 0.0,
            "gest_easeout_decay_frac": 0.0,
            "gest_easein_build_frac": 0.0,
            "gest_nonlinear_frac": 0.0,
            "gest_play_nonlinear_frac": 0.0,
            "gest_g8_sweep_frac": 0.0,
            "gest_g6_breath_frac": 0.0,
            "decor_rot_gesture_frac": 0.0,
            "decor_wide_spin_frac": 0.0,
            "decor_cascade_frac": 0.0,
            "gest_recoil_frac": 0.0,
            "gest_normal_sweep_mean": 0.0,
            "gest_spin_frac_mean": 0.0,
            "gest_orbit_coh_p90": 0.0,
            "gest_smoothness_mean": 0.0,
            "gest_smoothness_play": 0.0,
            "gest_start_onset_z": 0.0,
            "gest_end_onset_z": 0.0,
            "gest_start_onset_play_z": 0.0,
            "gest_easeout_onset_asym": 0.0,
            "gest_dur_beats_med": 0.0,
        }

    arr = np.asarray(records, dtype=np.float64)
    play_m = arr[:, 8] > 0.5
    decor_m = ~play_m
    pure_decor_m = (arr[:, 17] > 0.5) & decor_m
    rot_decor_m = pure_decor_m if np.any(pure_decor_m) else decor_m
    eo_m = arr[:, 11] > 0.5
    n_tot = float(arr.shape[0])
    n_play = float(np.sum(play_m))
    n_decor = float(np.sum(decor_m))

    # 错拍级联装饰爆发比例（0.05s <= Δt <= 0.35s 紧跟另一条装饰线起势）
    cascade_frac = 0.0
    if int(np.sum(rot_decor_m)) >= 2:
        d_ts = arr[rot_decor_m, 19]
        d_lids = arr[rot_decor_m, 20]
        dt_mat = d_ts[:, None] - d_ts[None, :]
        diff_line = d_lids[:, None] != d_lids[None, :]
        has_pred = np.any((dt_mat >= 0.05) & (dt_mat <= 0.35) & diff_line, axis=1)
        cascade_frac = float(np.mean(has_pred))

    return {
        "n_gestures_total": n_tot,
        "n_gestures_play": n_play,
        "n_gestures_decor": n_decor,
        "gestures_per_min": n_tot / dur_min,
        "play_gestures_per_min": n_play / dur_min,
        "decor_gestures_per_min": n_decor / dur_min,
        "playable_cuts_per_min": float(playable_cuts) / dur_min,
        "decor_cuts_per_min": float(decor_cuts) / dur_min,
        "gest_u_peak_mean": float(np.mean(arr[:, 1])),
        "gest_easeout_frac": float(np.mean(arr[:, 1] < 0.30)),
        "gest_easeout_decay_frac": float(np.mean(arr[:, 11])),
        "gest_easein_build_frac": float(np.mean(arr[:, 12])),
        "gest_nonlinear_frac": float(np.mean(arr[:, 13])),
        "gest_play_nonlinear_frac": float(np.mean(arr[play_m, 13])) if np.any(play_m) else 0.0,
        "gest_g8_sweep_frac": float(np.mean(arr[:, 14])),
        "gest_g6_breath_frac": float(np.mean(arr[play_m, 15])) if np.any(play_m) else 0.0,
        "decor_rot_gesture_frac": (
            float(np.mean(arr[rot_decor_m, 16])) if np.any(rot_decor_m) else 0.0
        ),
        "decor_wide_spin_frac": (
            float(np.mean(arr[rot_decor_m, 18])) if np.any(rot_decor_m) else 0.0
        ),
        "decor_cascade_frac": cascade_frac,
        "gest_recoil_frac": float(np.mean(arr[:, 2] < 0.35)),
        "gest_normal_sweep_mean": float(np.mean(arr[:, 3])),
        "gest_spin_frac_mean": float(np.mean(arr[:, 4])),
        "gest_orbit_coh_p90": float(np.percentile(arr[:, 5], 90)),
        "gest_smoothness_mean": float(np.mean(arr[:, 7])),
        "gest_smoothness_play": float(np.mean(arr[play_m, 7])) if np.any(play_m) else 0.0,
        "gest_start_onset_z": float(np.mean(arr[:, 9])),
        "gest_end_onset_z": float(np.mean(arr[:, 10])),
        "gest_start_onset_play_z": float(np.mean(arr[play_m, 9])) if np.any(play_m) else 0.0,
        "gest_easeout_onset_asym": (
            float(np.mean(arr[eo_m, 9] - arr[eo_m, 10])) if np.any(eo_m) else 0.0
        ),
        "gest_dur_beats_med": float(np.median(arr[:, 0])),
    }


def _onset_lift_and_corr(
    sig: NDArray[np.float64],
    flux: NDArray[np.float64],
) -> tuple[float, float]:
    """计算 20 Hz 视觉/音符事件包络相对音频瞬态峰值的抬升倍率与 ±100 ms 最佳相关。"""
    if sig.size < 12 or float(np.std(sig)) < 1e-6 or float(np.std(flux)) < 1e-6:
        return 1.0, 0.0
    thr = float(np.percentile(flux, 88))
    peaks = flux >= thr
    dil = peaks.copy()
    for shift in (-2, -1, 1, 2):
        if shift < 0:
            dil[:shift] |= peaks[-shift:]
        else:
            dil[shift:] |= peaks[:-shift]
    mean_all = float(np.mean(sig)) + 1e-8
    lift = float(np.mean(sig[dil])) / mean_all if np.any(dil) else 1.0

    best_r = -1.0
    for lag in (-2, -1, 0, 1, 2):
        if lag < 0:
            a_s, b_s = sig[:lag], flux[-lag:]
        elif lag > 0:
            a_s, b_s = sig[lag:], flux[:-lag]
        else:
            a_s, b_s = sig, flux
        if a_s.size > 10 and float(np.std(a_s)) > 1e-7 and float(np.std(b_s)) > 1e-7:
            r = float(np.corrcoef(a_s, b_s)[0, 1])
            if math.isfinite(r) and r > best_r:
                best_r = r
    return float(min(5.0, lift)), float(max(-1.0, best_r if best_r > -1.0 else 0.0))


def _window_cam_and_sym(
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    f0: int,
    f1: int,
) -> tuple[float, float, float]:
    """在单个 2 秒窗内以 2 Hz 抽样求解 4-DOF 虚拟摄像机相干度与连续舞台对称能。"""
    sub_r2: list[float] = []
    sub_e: list[float] = []
    sub_sym: list[float] = []
    for f in range(f0 + 4, f1, 10):
        v_idx = np.flatnonzero(kin.vis[:, f])
        if v_idx.size >= 2:
            cr2, ce = _fit_camera_r2(
                wf.x_norm[v_idx, f],
                wf.y_norm[v_idx, f],
                kin.vx[v_idx, f],
                kin.vy[v_idx, f],
                kin.w_rot[v_idx, f],
            )
            sub_r2.append(cr2)
            sub_e.append(ce)
            sub_sym.append(
                _continuous_stage_symmetry(
                    wf.x_norm[v_idx, f],
                    wf.y_norm[v_idx, f],
                    wf.rot_rad[v_idx, f],
                    wf.alpha_01[v_idx, f],
                ),
            )
        else:
            sub_r2.append(0.0)
            sub_e.append(0.0)
            sub_sym.append(0.0)
    return (
        float(np.mean(sub_r2)) if sub_r2 else 0.0,
        float(np.mean(sub_e)) if sub_e else 0.0,
        float(np.mean(sub_sym)) if sub_sym else 0.0,
    )


def _compute_window_stage_matrix(
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    audio: _AudioSignals20Hz,
) -> tuple[NDArray[np.float64], list[float], list[float], list[float]]:
    """计算 2 秒窗 16 维集体舞台状态矩阵与 4-DOF 虚拟摄像机 / 对称序列。"""
    n_frames = int(wf.x_norm.shape[1])
    n_win = max(1, n_frames // ST_JEFIELD_WINDOW_FRAMES)
    in_playzone = wf.seg_in_playzone
    decor_vis = kin.vis & (~wf.hit_active)
    murky_decor = decor_vis & (wf.alpha_01 < MURKY_ALPHA_UPPER)
    rot_deg_mod = np.rad2deg(wf.rot_rad) % 360.0

    win_vecs: list[list[float]] = []
    cam_r2_series: list[float] = []
    cam_e_series: list[float] = []
    sym_series: list[float] = []

    for w in range(n_win):
        f0 = w * ST_JEFIELD_WINDOW_FRAMES
        f1 = min(n_frames, f0 + ST_JEFIELD_WINDOW_FRAMES)
        w_cam_r2, w_cam_e, w_sym = _window_cam_and_sym(wf, kin, f0, f1)
        cam_r2_series.append(w_cam_r2)
        cam_e_series.append(w_cam_e)
        sym_series.append(w_sym)

        vis_cnt = np.sum(kin.vis[:, f0:f1], axis=0).astype(np.float64)
        play_cnt = np.sum(wf.hit_active[:, f0:f1], axis=0).astype(np.float64)
        clut_cnt = np.sum(decor_vis[:, f0:f1] & in_playzone[:, f0:f1], axis=0).astype(np.float64)
        p_mask = wf.hit_active[:, f0:f1]
        d_mask = decor_vis[:, f0:f1]

        if np.any(p_mask):
            play_v_lin = float(np.mean(kin.lin_speed[:, f0:f1][p_mask]))
            play_v_rot = float(np.mean(kin.ang_speed[:, f0:f1][p_mask]))
            dev_p = np.hypot(wf.x_norm[:, f0:f1][p_mask], wf.y_norm[:, f0:f1][p_mask] + 0.66)
            dev_r = (
                np.minimum(rot_deg_mod[:, f0:f1][p_mask], 360.0 - rot_deg_mod[:, f0:f1][p_mask])
                / 90.0
            )
            play_pose_dev = float(np.mean(np.hypot(dev_p, dev_r)))
            mean_a_play = float(np.mean(wf.alpha_01[:, f0:f1][p_mask]))
            orient_spread = float(
                np.std(np.sin(wf.rot_rad[:, f0:f1][p_mask]))
                + np.std(np.cos(wf.rot_rad[:, f0:f1][p_mask])),
            )
        else:
            play_v_lin = play_v_rot = play_pose_dev = mean_a_play = orient_spread = 0.0

        if np.any(d_mask):
            decor_mot = float(np.mean(kin.motion_mag[:, f0:f1][d_mask]))
            mean_a_decor = float(np.mean(wf.alpha_01[:, f0:f1][d_mask]))
            murky_r = float(np.sum(murky_decor[:, f0:f1])) / float(np.sum(d_mask))
        else:
            decor_mot = mean_a_decor = murky_r = 0.0

        win_vecs.append(
            [
                math.log1p(float(np.mean(vis_cnt))),
                math.log1p(float(np.mean(play_cnt))),
                min(4.0, play_v_lin),
                min(4.0, play_v_rot),
                min(3.5, play_pose_dev),
                min(4.0, decor_mot),
                w_cam_r2,
                w_sym,
                math.log1p(float(np.mean(clut_cnt))),
                murky_r,
                mean_a_play - mean_a_decor,
                float(np.mean(vis_cnt <= 2.0)),
                min(20.0, float(np.mean(wf.stage_nps[f0:f1]))) / 10.0,
                min(3.0, float(audio.win_flux[w]) if w < audio.win_flux.shape[0] else 1.0),
                min(2.0, orient_spread),
                float(np.mean(np.any(wf.ant_cue[:, f0:f1], axis=0))),
            ],
        )

    return np.asarray(win_vecs, dtype=np.float64), cam_r2_series, cam_e_series, sym_series


def _compute_audio_motion_sync_features(
    chart: PhigrosChart,
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    audio: _AudioSignals20Hz,
    win_arr: NDArray[np.float64],
) -> dict[str, float]:
    """计算 20 Hz 音画瞬态锁相、手眼分离相关性与跨时间轴乐段结构耦合。"""
    n_frames = int(wf.x_norm.shape[1])
    decor_vis = kin.vis & (~wf.hit_active)

    play_accel_t = np.zeros(n_frames, dtype=np.float64)
    decor_accel_t = np.zeros(n_frames, dtype=np.float64)
    flash_t = np.sum(kin.d_alpha_pos * kin.vis, axis=0)
    play_cnt_f = np.sum(wf.hit_active, axis=0)
    decor_cnt_f = np.sum(decor_vis, axis=0)
    has_p_f = play_cnt_f > 0
    has_d_f = decor_cnt_f > 0
    if np.any(has_p_f):
        play_accel_t[has_p_f] = (
            np.sum(kin.accel_mag * wf.hit_active, axis=0)[has_p_f] / play_cnt_f[has_p_f]
        )
    if np.any(has_d_f):
        decor_accel_t[has_d_f] = (
            np.sum(kin.accel_mag * decor_vis, axis=0)[has_d_f] / decor_cnt_f[has_d_f]
        )

    if audio.has_flux:
        play_onset_lift, play_onset_corr = _onset_lift_and_corr(play_accel_t, audio.flux_norm)
        decor_onset_lift, decor_onset_corr = _onset_lift_and_corr(decor_accel_t, audio.flux_norm)
        flash_onset_lift, flash_onset_corr = _onset_lift_and_corr(flash_t, audio.flux_norm)
        real_times = [
            round(float(n.t) * ST_JEFIELD_SAMPLE_HZ) for n in chart.notes if not n.is_fake
        ]
        if real_times:
            idx_arr = np.clip(np.asarray(real_times, dtype=np.int64), 0, n_frames - 1)
            note_pulse = np.bincount(idx_arr, minlength=n_frames).astype(np.float64)
        else:
            note_pulse = np.zeros(n_frames, dtype=np.float64)
        note_onset_lift, note_onset_corr = _onset_lift_and_corr(note_pulse, audio.flux_norm)
    else:
        play_onset_lift = decor_onset_lift = flash_onset_lift = note_onset_lift = 1.0
        play_onset_corr = decor_onset_corr = flash_onset_corr = note_onset_corr = 0.0

    has_play_w = win_arr[:, 1] > 0.05
    if int(np.sum(has_play_w)) >= 6:
        nps_w = win_arr[has_play_w, 12]
        rho_nps_play_rot = _safe_spearman(nps_w, win_arr[has_play_w, 3])
        rho_nps_play_lin = _safe_spearman(nps_w, win_arr[has_play_w, 2])
        rho_nps_clut = _safe_spearman(nps_w, win_arr[has_play_w, 8])
        rho_audio_stage_mot = (
            _safe_spearman(
                win_arr[has_play_w, 13],
                win_arr[has_play_w, 2] + win_arr[has_play_w, 3] + win_arr[has_play_w, 5],
            )
            if audio.has_flux
            else 0.0
        )
    else:
        rho_nps_play_rot = rho_nps_play_lin = rho_nps_clut = rho_audio_stage_mot = 0.0

    stage_mat = win_arr[:, list(_STAGE_STATE_COLS)]
    stage_std = np.std(stage_mat, axis=0)
    stage_z = np.where(
        stage_std[None, :] > 1e-5,
        (stage_mat - np.mean(stage_mat, axis=0, keepdims=True)) / (stage_std[None, :] + 1e-6),
        0.0,
    )
    row_norms = np.linalg.norm(stage_z, axis=1, keepdims=True)
    stage_u = np.where(row_norms > 1e-5, stage_z / (row_norms + 1e-6), 0.0)
    sim_mat = stage_u @ stage_u.T

    twin_stage_sim, twin_stage_lift = _compute_twin_recurrence(stage_u, sim_mat, audio)
    sec_shift_lift = _compute_section_shift_lift(stage_z, audio)
    choreo_self_recur = _compute_choreo_self_recurrence(stage_u, sim_mat, stage_std)
    stage_innovation = (
        float(np.mean(np.linalg.norm(np.diff(stage_z, axis=0), axis=1)))
        if stage_z.shape[0] >= 2
        else 0.0
    )

    return {
        "play_onset_lift": play_onset_lift,
        "play_onset_corr": play_onset_corr,
        "decor_onset_lift": decor_onset_lift,
        "decor_onset_corr": decor_onset_corr,
        "flash_onset_lift": flash_onset_lift,
        "flash_onset_corr": flash_onset_corr,
        "note_onset_lift": note_onset_lift,
        "note_onset_corr": note_onset_corr,
        "rho_nps_play_rot": rho_nps_play_rot,
        "rho_nps_play_lin": rho_nps_play_lin,
        "rho_nps_clut": rho_nps_clut,
        "rho_audio_stage_mot": rho_audio_stage_mot,
        "twin_stage_sim": twin_stage_sim,
        "twin_stage_lift": twin_stage_lift,
        "sec_shift_lift": sec_shift_lift,
        "choreo_self_recurrence": choreo_self_recur,
        "stage_innovation": stage_innovation,
    }


def _compute_twin_recurrence(
    stage_u: NDArray[np.float64],
    sim_mat: NDArray[np.float64],
    audio: _AudioSignals20Hz,
) -> tuple[float, float]:
    if not (audio.has_ssm and len(audio.audio_twins) >= 2 and stage_u.shape[0] >= 10):
        return 0.0, 1.0
    twin_vals = [
        float(sim_mat[i, j])
        for i, j in audio.audio_twins
        if i < stage_u.shape[0] and j < stage_u.shape[0]
    ]
    gap = 8 if stage_u.shape[0] >= 20 else max(4, stage_u.shape[0] // 3)
    ii, jj = np.triu_indices(stage_u.shape[0], k=gap)
    bg_vals = sim_mat[ii, jj]
    if not twin_vals or bg_vals.size == 0:
        return 0.0, 1.0
    twin_sim = float(np.mean(twin_vals))
    bg_mean = float(np.mean(bg_vals))
    return twin_sim, float((twin_sim + 1.0) / (bg_mean + 1.0 + 1e-6))


def _compute_section_shift_lift(
    stage_z: NDArray[np.float64],
    audio: _AudioSignals20Hz,
) -> float:
    if not (audio.has_ssm and int(np.sum(audio.sec_bound)) >= 2 and stage_z.shape[0] >= 10):
        return 1.0
    deltas = np.linalg.norm(np.diff(stage_z, axis=0), axis=1)
    b_mask = audio.sec_bound[1:] | audio.sec_bound[:-1]
    if np.any(b_mask) and np.any(~b_mask):
        return float(np.mean(deltas[b_mask]) / (float(np.mean(deltas[~b_mask])) + 1e-6))
    return 1.0


def _compute_choreo_self_recurrence(
    stage_u: NDArray[np.float64],
    sim_mat: NDArray[np.float64],
    stage_std: NDArray[np.float64],
) -> float:
    if float(np.sum(stage_std > 0.03)) < 3.0 or stage_u.shape[0] < 8:
        return 0.0
    gap = 8 if stage_u.shape[0] >= 20 else max(3, stage_u.shape[0] // 3)
    ii, jj = np.triu_indices(stage_u.shape[0], k=gap)
    off_sims = sim_mat[ii, jj]
    if off_sims.size < 4:
        return 0.0
    top_k = max(2, round(0.10 * off_sims.size))
    top_sim = float(np.mean(np.sort(off_sims)[-top_k:]))
    med_sim = float(np.median(off_sims))
    return float(max(0.0, top_sim - max(0.0, med_sim - 0.15)))


def _compute_pose_and_art_duty(
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    play_idx: NDArray[np.intp],
    n_win: int,
) -> tuple[int, float]:
    """计算工作线量化世界系姿态词表数与 2 秒窗宏观持续活跃占空比（免疫亚拍微震伪装）。"""
    del kin  # art_duty 使用 250 ms 低通平滑轨迹，彻底过滤 eventLayers[1] 零均值微震
    if play_idx.size == 0:
        return 0, 0.0
    n_frames = int(wf.x_norm.shape[1])
    px = wf.x_norm[play_idx][wf.hit_active[play_idx]]
    py = wf.y_norm[play_idx][wf.hit_active[play_idx]]
    pr = np.rad2deg(wf.rot_rad[play_idx][wf.hit_active[play_idx]]) % 360.0
    pose_bins = 0
    if px.size > 0:
        q_bins = set(
            zip(
                np.rint(px * 10.0).astype(np.int32).tolist(),
                np.rint(py * 10.0).astype(np.int32).tolist(),
                np.rint(pr / 12.0).astype(np.int32).tolist(),
                strict=True,
            ),
        )
        pose_bins = len(q_bins)

    kern = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
    p_x = wf.x_norm[play_idx]
    p_y = wf.y_norm[play_idx]
    p_r = wf.rot_rad[play_idx]
    if n_frames >= 5:
        xs = np.apply_along_axis(
            lambda v: np.convolve(np.pad(v, 2, mode="edge"), kern, mode="valid"),
            1,
            p_x,
        )
        ys = np.apply_along_axis(
            lambda v: np.convolve(np.pad(v, 2, mode="edge"), kern, mode="valid"),
            1,
            p_y,
        )
        rs = np.apply_along_axis(
            lambda v: np.convolve(np.pad(v, 2, mode="edge"), kern, mode="valid"),
            1,
            p_r,
        )
    else:
        xs, ys, rs = p_x, p_y, p_r
    vx_s = np.gradient(xs, ST_JEFIELD_DT, axis=1)
    vy_s = np.gradient(ys, ST_JEFIELD_DT, axis=1)
    wr_s = np.gradient(rs, ST_JEFIELD_DT, axis=1) / math.pi
    macro_mag = np.hypot(np.hypot(vx_s, vy_s), np.abs(wr_s))

    active_w_move = 0
    active_w_tot = 0
    for w in range(n_win):
        f0 = w * ST_JEFIELD_WINDOW_FRAMES
        f1 = min(n_frames, f0 + ST_JEFIELD_WINDOW_FRAMES)
        pm = wf.hit_active[play_idx, f0:f1]
        if np.any(pm):
            active_w_tot += 1
            if float(np.percentile(macro_mag[:, f0:f1][pm], 75)) > 0.05:
                max_span = max(
                    math.hypot(float(np.ptp(xs[j, f0:f1])), float(np.ptp(ys[j, f0:f1])))
                    + float(np.ptp(rs[j, f0:f1])) / math.pi
                    for j in range(play_idx.size)
                    if np.any(pm[j])
                )
                if max_span > 0.022:
                    active_w_move += 1
    return pose_bins, float(active_w_move) / float(max(1, active_w_tot))


def _compute_playability_and_clutter_features(
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    win_arr: NDArray[np.float64],
    dur_s: float,
) -> dict[str, float]:
    """汇总工作线姿态词表、占空比、朝向语法、接力频次及打击区遮挡/灰雾/留白纪律。"""
    n_frames = int(wf.x_norm.shape[1])
    dur_min = max(1e-3, dur_s / SECONDS_PER_MINUTE)
    play_idx = np.flatnonzero(wf.has_any_real_note)
    pose_bins, art_duty = _compute_pose_and_art_duty(wf, kin, play_idx, int(win_arr.shape[0]))

    rot_deg_mod = np.rad2deg(wf.rot_rad) % 360.0
    is_floor = np.minimum(rot_deg_mod, 360.0 - rot_deg_mod) <= 18.0
    is_ceil = np.abs(rot_deg_mod - 180.0) <= 18.0
    is_side = (np.abs(rot_deg_mod - 90.0) <= 18.0) | (np.abs(rot_deg_mod - 270.0) <= 18.0)

    any_play = np.any(wf.hit_active, axis=0)
    play_frames = int(np.sum(wf.hit_active))
    if play_frames > 0:
        frac_floor = float(np.sum(is_floor & wf.hit_active)) / float(play_frames)
        frac_ceil = float(np.sum(is_ceil & wf.hit_active)) / float(play_frames)
        frac_side = float(np.sum(is_side & wf.hit_active)) / float(play_frames)
        frac_diag = max(0.0, 1.0 - frac_floor - frac_ceil - frac_side)
        multi_play_frac = (
            float(np.mean(np.sum(wf.hit_active[:, any_play], axis=0) >= 2))
            if np.any(any_play)
            else 0.0
        )
        sp_play = np.abs(wf.speed[wf.hit_active])
        speed_med = float(np.median(sp_play))
        speed_iqr = float(np.percentile(sp_play, 75) - np.percentile(sp_play, 25))
        speed_in_band = float(np.mean((sp_play >= _SPEED_BAND_MIN) & (sp_play <= _SPEED_BAND_MAX)))
    else:
        frac_floor = frac_ceil = frac_side = frac_diag = multi_play_frac = 0.0
        speed_med = speed_iqr = speed_in_band = 0.0

    primary_seq = [
        int(np.argmax(wf.line_nps[:, t_i]))
        for t_i in range(0, n_frames, 4)
        if float(np.max(wf.line_nps[:, t_i])) > 0.3
    ]
    handoffs = sum(
        1 for idx in range(1, len(primary_seq)) if primary_seq[idx] != primary_seq[idx - 1]
    )

    in_playzone = wf.seg_in_playzone
    decor_vis = kin.vis & (~wf.hit_active)
    murky_decor = decor_vis & (wf.alpha_01 < MURKY_ALPHA_UPPER)
    clut_series = np.sum(decor_vis & in_playzone, axis=0).astype(np.float64)
    murky_clut_series = np.sum(murky_decor & in_playzone, axis=0).astype(np.float64)
    clut_playing = clut_series[any_play] if np.any(any_play) else clut_series
    murky_clut_playing = murky_clut_series[any_play] if np.any(any_play) else murky_clut_series

    vis_tot_series = np.sum(kin.vis, axis=0).astype(np.float64)
    decor_total_frames = int(np.sum(decor_vis))
    murky_decor_frac = (
        float(np.sum(murky_decor)) / float(decor_total_frames) if decor_total_frames > 0 else 0.0
    )

    play_mot_w = win_arr[:, 2] + win_arr[:, 3]
    decor_mot_w = win_arr[:, 5]
    total_mot_w = play_mot_w + 0.5 * decor_mot_w
    q85_tot = float(np.percentile(total_mot_w, 85))
    q15_tot = float(np.percentile(total_mot_w, 15))

    return {
        "n_play_lines_used": float(play_idx.size),
        "vis_lines_mean": float(np.mean(vis_tot_series)),
        "vis_lines_dyn_range": float(
            np.percentile(vis_tot_series, 90) - np.percentile(vis_tot_series, 10),
        ),
        "neg_space_frac": float(np.mean(vis_tot_series <= 2.0)),
        "clut_mean": float(np.mean(clut_playing)),
        "clut_p90": float(np.percentile(clut_playing, 90)),
        "clut_ge4_frac": float(np.mean(clut_playing >= 4.0)),
        "murky_clut_mean": float(np.mean(murky_clut_playing)),
        "murky_decor_frac": murky_decor_frac,
        "alpha_contrast_mean": float(np.mean(win_arr[:, 10])),
        "anticipation_cue_frac": float(np.mean(win_arr[:, 15])),
        "pose_bins": float(pose_bins),
        "pose_bins_per_min": float(pose_bins) / dur_min,
        "art_duty": art_duty,
        "play_v_lin_mean": float(np.mean(win_arr[:, 2])),
        "play_v_lin_p90": float(np.percentile(win_arr[:, 2], 90)),
        "play_v_rot_mean": float(np.mean(win_arr[:, 3])),
        "play_v_rot_p90": float(np.percentile(win_arr[:, 3], 90)),
        "play_pose_dev_mean": float(np.mean(win_arr[:, 4])),
        "decor_mot_mean": float(np.mean(win_arr[:, 5])),
        "play_mot_contrast": float(np.percentile(play_mot_w, 90) - np.percentile(play_mot_w, 20)),
        "decor_mot_contrast": float(
            np.percentile(decor_mot_w, 90) - np.percentile(decor_mot_w, 20),
        ),
        "stage_mot_contrast_ratio": (q85_tot + 0.05) / (q15_tot + 0.05) if q85_tot > 0.04 else 1.0,
        "frac_floor": frac_floor,
        "frac_ceil": frac_ceil,
        "frac_side": frac_side,
        "frac_diag": frac_diag,
        "multi_play_frac": multi_play_frac,
        "handoff_per_min": float(handoffs) / dur_min,
        "speed_med": speed_med,
        "speed_iqr": speed_iqr,
        "speed_in_band": speed_in_band,
    }


def _compute_parallel_bright_stacking(
    wf: _WorldField20Hz,
    bright_on_screen: NDArray[np.bool_],
    x_px: NDArray[np.float64],
    y_px: NDArray[np.float64],
    th_mod: NDArray[np.float64],
) -> tuple[float, float]:
    """计算活跃游戏帧中屏幕内异位同向（<=12° mod 180° 且垂直间距 >=25px）高亮平行线簇规模。"""
    n_frames = int(wf.x_norm.shape[1])
    any_play = np.any(wf.hit_active, axis=0)
    sample_idx = np.flatnonzero(any_play)
    sample_idx = sample_idx[::4] if sample_idx.size > 0 else np.arange(0, n_frames, 4)

    max_clusters: list[int] = []
    for f in sample_idx:
        b_idx = np.flatnonzero(bright_on_screen[:, f])
        m = int(b_idx.size)
        if m <= 1:
            max_clusters.append(m)
            continue
        ths = th_mod[b_idx, f]
        angs_deg = np.rad2deg(ths)
        xs = x_px[b_idx, f]
        ys = y_px[b_idx, f]
        best = 1
        for k in range(m):
            in_cl = ((angs_deg - angs_deg[k]) % 180.0) <= PARALLEL_BRIGHT_ANGLE_TOL_DEG
            if int(np.sum(in_cl)) <= best:
                continue
            th_k = float(ths[k])
            rhos = np.sort(xs[in_cl] * math.sin(th_k) - ys[in_cl] * math.cos(th_k))
            n_dist = 1
            last = float(rhos[0])
            for v in rhos[1:]:
                if float(v) - last >= PARALLEL_BRIGHT_MIN_SEP_PX:
                    n_dist += 1
                    last = float(v)
            best = max(best, n_dist)
        max_clusters.append(best)

    mc_arr = np.asarray(max_clusters, dtype=np.float64) if max_clusters else np.zeros(1)
    return float(np.mean(mc_arr >= 4.0)), float(np.mean(mc_arr))


def _is_coincident_with_any_active(
    lid: int,
    act_lids: NDArray[np.intp],
    frame_idx: int,
    x_px: NDArray[np.float64],
    y_px: NDArray[np.float64],
    th_mod: NDArray[np.float64],
) -> bool:
    th_i = float(th_mod[lid, frame_idx])
    ang_i = math.degrees(th_i)
    s_i, c_i = math.sin(th_i), math.cos(th_i)
    rho_i = float(x_px[lid, frame_idx]) * s_i - float(y_px[lid, frame_idx]) * c_i
    for aid in act_lids:
        ang_a = math.degrees(float(th_mod[int(aid), frame_idx]))
        d_ang = abs(ang_i - ang_a)
        if min(d_ang, 180.0 - d_ang) <= PARALLEL_BRIGHT_ANGLE_TOL_DEG:
            rho_a = float(x_px[int(aid), frame_idx]) * s_i - float(y_px[int(aid), frame_idx]) * c_i
            if abs(rho_i - rho_a) < PARALLEL_BRIGHT_MIN_SEP_PX:
                return True
    return False


def _compute_idle_bright_work_frac(
    chart: PhigrosChart,
    wf: _WorldField20Hz,
    bright_on_screen: NDArray[np.bool_],
    vis_on_screen: NDArray[np.bool_],
    x_px: NDArray[np.float64],
    y_px: NDArray[np.float64],
    th_mod: NDArray[np.float64],
) -> float:
    """计算屏幕内与活跃打击线异位的空载常亮工作线时间占比（自动滤除屏外停泊与同位叠线）。"""
    n_lines, n_frames = wf.x_norm.shape
    near_note = np.zeros((n_lines, n_frames), dtype=np.bool_)
    pad_f = round(IDLE_WORK_NOTE_WINDOW_S * ST_JEFIELD_SAMPLE_HZ)
    real_ts: list[float] = []
    for note in chart.notes:
        if note.is_fake:
            continue
        lid = int(note.line_id)
        if 0 <= lid < n_lines:
            real_ts.append(float(note.t))
            i0 = round(float(note.t) * ST_JEFIELD_SAMPLE_HZ)
            i1 = round((float(note.t) + float(note.hold_time)) * ST_JEFIELD_SAMPLE_HZ)
            a0, a1 = max(0, i0 - pad_f), min(n_frames, i1 + pad_f + 1)
            if a1 > a0:
                near_note[lid, a0:a1] = True

    f_start = max(0, round(min(real_ts) * ST_JEFIELD_SAMPLE_HZ)) if real_ts else 0
    f_end = min(n_frames, round(max(real_ts) * ST_JEFIELD_SAMPLE_HZ) + 1) if real_ts else n_frames
    sample_frames = range(f_start, max(f_start + 1, f_end), 4)

    idle_hit = 0
    total_checked = 0
    for f in sample_frames:
        total_checked += 1
        idle_lids = np.flatnonzero(
            wf.has_any_real_note & bright_on_screen[:, f] & (~near_note[:, f]),
        )
        if idle_lids.size == 0:
            continue
        act_lids = np.flatnonzero(wf.has_any_real_note & near_note[:, f])
        if act_lids.size == 0:
            if int(np.sum(vis_on_screen[:, f])) >= 2:
                idle_hit += 1
            continue
        if any(
            not _is_coincident_with_any_active(int(lid), act_lids, f, x_px, y_px, th_mod)
            for lid in idle_lids
        ):
            idle_hit += 1
    return float(idle_hit) / float(max(1, total_checked))


def _compute_parallel_idle_and_decor_diversity(
    chart: PhigrosChart,
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
) -> dict[str, float]:
    """计算同向高亮平行线堆叠、空载常亮工作线占比与装饰线朝向熵（100% 编译无关）。"""
    x_px = wf.x_norm * RPE_STAGE_HALF_WIDTH
    y_px = wf.y_norm * RPE_STAGE_HALF_HEIGHT
    th_mod = wf.rot_rad % math.pi
    sin_th = np.sin(th_mod)
    cos_th = np.cos(th_mod)
    box_proj = RPE_STAGE_HALF_WIDTH * np.abs(sin_th) + RPE_STAGE_HALF_HEIGHT * np.abs(cos_th)
    on_screen_inf = (np.abs(x_px * sin_th - y_px * cos_th) <= box_proj) & wf.scale_visible
    is_finite_sx = wf.scale_x < _SCALE_CLASSIC_ONE
    on_screen_line = np.where(is_finite_sx, wf.seg_on_screen, on_screen_inf)

    # 边缘短 scaleX 装饰线段（不触及中心打击盒）不误计入平行高亮栏杆堆叠
    par_screen = on_screen_line & np.where(is_finite_sx, wf.seg_in_playzone, True)
    bright_for_par = (wf.alpha_01 >= BRIGHT_ALPHA_THRESHOLD) & wf.non_ui_mask[:, None] & par_screen
    bright_on_screen = (
        (wf.alpha_01 >= BRIGHT_ALPHA_THRESHOLD) & wf.non_ui_mask[:, None] & on_screen_line
    )
    vis_on_screen = kin.vis & on_screen_line
    parallel_ge4, parallel_max_mean = _compute_parallel_bright_stacking(
        wf,
        bright_for_par,
        x_px,
        y_px,
        th_mod,
    )
    idle_bright_work_frac = _compute_idle_bright_work_frac(
        chart,
        wf,
        bright_on_screen,
        vis_on_screen,
        x_px,
        y_px,
        th_mod,
    )

    # 装饰线朝向多样性熵：优先严格限定于非音符装饰线（杜绝工作线空档朝向污染装饰熵），
    # 12 个以 0°, 15°, ..., 165° 为中心的 15° 桶抗浮点与烘焙边界抖动
    rot_mod180 = np.rad2deg(th_mod)
    pure_decor_vis = vis_on_screen & (~wf.has_any_real_note[:, None])
    decor_vis = pure_decor_vis if np.any(pure_decor_vis) else (vis_on_screen & (~wf.hit_active))
    decor_angle_entropy = 0.0
    if np.any(decor_vis):
        d_angs = rot_mod180[decor_vis]
        d_w = wf.alpha_01[decor_vis] * (0.25 + kin.motion_mag[decor_vis])
        bins = np.clip(np.floor(((d_angs + 7.5) % 180.0) / 15.0).astype(np.int64), 0, 11)
        hist = np.bincount(bins, weights=d_w, minlength=12).astype(np.float64)
        tot_w = float(np.sum(hist))
        if tot_w > 1e-8:
            probs = hist / tot_w
            nz = probs[probs > 1e-12]
            decor_angle_entropy = float(-np.sum(nz * np.log(nz)) / math.log(12.0))

    return {
        "parallel_bright_ge4_frac": parallel_ge4,
        "parallel_bright_max_mean": parallel_max_mean,
        "idle_bright_work_frac": idle_bright_work_frac,
        "decor_angle_entropy": decor_angle_entropy,
    }


def _dedup_physical_bars(
    cxs: NDArray[np.float64],
    cys: NDArray[np.float64],
    rots_cw_deg: NDArray[np.float64],
    hxs: NDArray[np.float64],
    hys: NDArray[np.float64],
) -> list[tuple[float, float, float, float, float]]:
    """按 <=8° (mod 180°) 与 <=30px 垂直间距合并同位多流速辅助叠线，返回异位物理线列表。"""
    m = int(cxs.size)
    if m == 0:
        return []
    phis = -np.deg2rad(rots_cw_deg)
    angs_180 = rots_cw_deg % 180.0
    rhos = -cxs * np.sin(phis) + cys * np.cos(phis)
    order = sorted(range(m), key=lambda i: (round(float(angs_180[i]), 3), round(float(rhos[i]), 1)))

    clusters: list[list[int]] = []
    reps: list[tuple[float, float, float, float, float]] = []
    for idx in order:
        cx_i, cy_i = float(cxs[idx]), float(cys[idx])
        rot_i, ang_i = float(rots_cw_deg[idx]), float(angs_180[idx])
        placed = False
        for c_id, (rcx, rcy, rrot, _rhx, _rhy) in enumerate(reps):
            d_raw = abs(ang_i - (rrot % 180.0)) % 180.0
            if min(d_raw, 180.0 - d_raw) <= COINCIDENT_BAR_ANGLE_TOL_DEG:
                rphi = -math.radians(rrot)
                d_perp = abs((cx_i - rcx) * (-math.sin(rphi)) + (cy_i - rcy) * math.cos(rphi))
                if d_perp <= COINCIDENT_BAR_SEP_PX:
                    clusters[c_id].append(idx)
                    placed = True
                    break
        if not placed:
            clusters.append([idx])
            reps.append((cx_i, cy_i, rot_i, float(hxs[idx]), float(hys[idx])))

    out: list[tuple[float, float, float, float, float]] = []
    for cl, (rcx, rcy, rrot, _, _) in zip(clusters, reps, strict=True):
        mean_hx = float(np.mean(hxs[cl]))
        mean_hy = float(np.mean(hys[cl]))
        out.append((rcx, rcy, rrot, mean_hx, mean_hy))
    return out


def _has_close_acute_scissor(
    bars: list[tuple[float, float, float, float, float]],
) -> bool:
    """判定屏幕内是否存在近距锐角交叉活跃工作线对（10°<=Δθ<65°, 交点在屏内 <240px, 落点距 <340px）。"""
    n_b = len(bars)
    for i in range(n_b):
        cx1, cy1, rot1, hx1, hy1 = bars[i]
        phi1 = -math.radians(rot1)
        nx1, ny1 = -math.sin(phi1), math.cos(phi1)
        c1 = cx1 * nx1 + cy1 * ny1
        for j in range(i + 1, n_b):
            cx2, cy2, rot2, hx2, hy2 = bars[j]
            d_raw = abs(rot1 - rot2) % 180.0
            d_ang = min(d_raw, 180.0 - d_raw)
            if not (SCISSOR_ANGLE_MIN_DEG <= d_ang < SCISSOR_ANGLE_MAX_DEG):
                continue
            if math.hypot(hx1 - hx2, hy1 - hy2) >= SCISSOR_CENTROID_DIST_PX:
                continue
            phi2 = -math.radians(rot2)
            nx2, ny2 = -math.sin(phi2), math.cos(phi2)
            det = nx1 * ny2 - ny1 * nx2
            if abs(det) < 1e-6:
                continue
            c2 = cx2 * nx2 + cy2 * ny2
            ix = (c1 * ny2 - c2 * ny1) / det
            iy = (nx1 * c2 - nx2 * c1) / det
            if abs(ix) > RPE_STAGE_HALF_WIDTH or abs(iy) > RPE_STAGE_HALF_HEIGHT:
                continue
            if (
                min(math.hypot(ix - hx1, iy - hy1), math.hypot(ix - hx2, iy - hy2))
                < SCISSOR_INTERSECT_DIST_PX
            ):
                return True
    return False


def _single_note_ray_cross(
    note_info: tuple[float, int, float, float, float],
    p0: int,
    wx: NDArray[np.float64],
    wy: NDArray[np.float64],
    w_rot: NDArray[np.float64],
    w_alpha: NDArray[np.float64],
    w_spd: NDArray[np.float64],
    w_act75: NDArray[np.bool_],
) -> tuple[bool, bool]:
    """对单个音符在连续世界轨插值时刻投射近程 [25, 225]px 进近射线并返回 (穿活跃线, 穿任意亮工作线)。"""
    t_n, _lid, pos_x, side_sign, note_spd = note_info
    n_frames = int(wx.shape[1])
    u = min(float(n_frames - 1), max(0.0, t_n * ST_JEFIELD_SAMPLE_HZ))
    f0 = int(u)
    f1 = min(n_frames - 1, f0 + 1)
    frac = u - float(f0)
    f_near = min(n_frames - 1, round(u))

    cx = wx[:, f0] * (1.0 - frac) + wx[:, f1] * frac
    cy = wy[:, f0] * (1.0 - frac) + wy[:, f1] * frac
    rot_deg = w_rot[:, f0] * (1.0 - frac) + w_rot[:, f1] * frac
    alpha = w_alpha[:, f0] * (1.0 - frac) + w_alpha[:, f1] * frac

    cand = alpha >= BRIGHT_ALPHA_THRESHOLD
    cand[p0] = False
    if not np.any(cand):
        return False, False

    cx0, cy0, rot0 = float(cx[p0]), float(cy[p0]), float(rot_deg[p0])
    phi0 = -math.radians(rot0)
    c0, s0 = math.cos(phi0), math.sin(phi0)
    eff_spd = (float(w_spd[p0, f0]) * (1.0 - frac) + float(w_spd[p0, f1]) * frac) * note_spd
    app_sign = side_sign * (-1.0 if eff_spd < -1e-6 else 1.0)
    hx, hy = cx0 + pos_x * c0, cy0 + pos_x * s0
    ux, uy = app_sign * (-s0), app_sign * c0

    cx_c, cy_c, rot_c = cx[cand], cy[cand], rot_deg[cand]
    d_raw = np.abs(rot_c - rot0) % 180.0
    d_ang = np.minimum(d_raw, 180.0 - d_raw)
    d_perp = np.abs((cx_c - cx0) * (-s0) + (cy_c - cy0) * c0)
    non_coinc = ~((d_ang <= COINCIDENT_BAR_ANGLE_TOL_DEG) & (d_perp <= COINCIDENT_BAR_SEP_PX))

    phi_c = -np.deg2rad(rot_c)
    nx_c, ny_c = -np.sin(phi_c), np.cos(phi_c)
    denom = ux * nx_c + uy * ny_c
    numer = -((hx - cx_c) * nx_c + (hy - cy_c) * ny_c)
    valid_den = np.abs(denom) > 1e-6
    s_hit = np.where(valid_den, numer / np.where(valid_den, denom, 1.0), -1.0)
    px, py = hx + s_hit * ux, hy + s_hit * uy
    hit = (
        non_coinc
        & (s_hit >= NOTE_RAY_CLOSE_MIN_PX)
        & (s_hit <= NOTE_RAY_CLOSE_MAX_PX)
        & (np.abs(px) <= RPE_STAGE_HALF_WIDTH)
        & (np.abs(py) <= RPE_STAGE_HALF_HEIGHT)
    )
    if not np.any(hit):
        return False, False
    return bool(np.any(hit & w_act75[cand, f_near])), True


def _compute_note_ray_cross_rates(
    valid_notes: list[tuple[float, int, float, float, float]],
    wf: _WorldField20Hz,
    work_lids: NDArray[np.intp],
    active_work_75: NDArray[np.bool_],
) -> tuple[float, float]:
    """沿 RPE 顺时针正角约定（phi=-rot_cw_deg）投射真实音符近程 [25, 225]px 进近射线并检穿线率。"""
    n_notes = len(valid_notes)
    if n_notes == 0 or work_lids.size < 2:
        return 0.0, 0.0
    if n_notes <= _MAX_RAY_CHECK_NOTES:
        sample_notes = valid_notes
    else:
        idxs = np.rint(np.linspace(0, n_notes - 1, _MAX_RAY_CHECK_NOTES)).astype(int)
        sample_notes = [valid_notes[int(i)] for i in idxs]

    wx = wf.world_tracks[work_lids, :, 0]
    wy = wf.world_tracks[work_lids, :, 1]
    w_rot = wf.world_tracks[work_lids, :, 2]
    w_alpha = wf.alpha_01[work_lids]
    w_spd = wf.speed[work_lids]
    w_act75 = active_work_75[work_lids]
    lid_to_pos = {int(lid): pos for pos, lid in enumerate(work_lids)}

    n_aw = 0
    n_bw = 0
    for note_info in sample_notes:
        p0 = lid_to_pos.get(note_info[1])
        if p0 is None:
            continue
        hit_aw, hit_bw = _single_note_ray_cross(
            note_info,
            p0,
            wx,
            wy,
            w_rot,
            w_alpha,
            w_spd,
            w_act75,
        )
        n_aw += int(hit_aw)
        n_bw += int(hit_bw)
    denom_n = float(max(1, len(sample_notes)))
    return float(n_aw) / denom_n, float(n_bw) / denom_n


def _build_valid_note_activity_windows(
    chart: PhigrosChart,
    wf: _WorldField20Hz,
) -> tuple[
    list[tuple[float, int, float, float, float]],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """筛除假音符、零透明音符与隐身线音符，构建 ±0.35s / ±0.75s 活跃窗口与局部落点均值。"""
    n_lines, n_frames = wf.x_norm.shape
    pad_35 = round(SIMULT_BAR_NOTE_WINDOW_S * ST_JEFIELD_SAMPLE_HZ)
    pad_75 = round(ACTIVE_BAR_NOTE_WINDOW_S * ST_JEFIELD_SAMPLE_HZ)

    active_35 = np.zeros((n_lines, n_frames), dtype=np.bool_)
    active_75 = np.zeros((n_lines, n_frames), dtype=np.bool_)
    px_sum = np.zeros((n_lines, n_frames), dtype=np.float64)
    px_cnt = np.zeros((n_lines, n_frames), dtype=np.float64)
    valid_notes: list[tuple[float, int, float, float, float]] = []

    for note in chart.notes:
        lid = int(note.line_id)
        if (
            note.is_fake
            or int(note.alpha) <= 0
            or (math.isfinite(float(note.visible_time)) and float(note.visible_time) < 0.05)
            or not (0 <= lid < n_lines)
            or not bool(wf.non_ui_mask[lid])
        ):
            continue
        i0 = round(float(note.t) * ST_JEFIELD_SAMPLE_HZ)
        if float(wf.world_tracks[lid, min(n_frames - 1, max(0, i0)), 3]) < 0.0:
            continue
        i1 = round((float(note.t) + float(note.hold_time)) * ST_JEFIELD_SAMPLE_HZ)
        valid_notes.append(
            (float(note.t), lid, float(note.position_x), float(int(note.side)), float(note.speed)),
        )
        a0, a1 = max(0, i0 - pad_35), min(n_frames, i1 + pad_35 + 1)
        if a1 > a0:
            active_35[lid, a0:a1] = True
        b0, b1 = max(0, i0 - pad_75), min(n_frames, i1 + pad_75 + 1)
        if b1 > b0:
            active_75[lid, b0:b1] = True
            px_sum[lid, b0:b1] += float(note.position_x)
            px_cnt[lid, b0:b1] += 1.0
    return valid_notes, active_35, active_75, px_sum, px_cnt


def _compute_multiline_sightread_features(
    chart: PhigrosChart,
    wf: _WorldField20Hz,
) -> dict[str, float]:
    """计算多线同屏识读歧义四项编译无关物理指标（射线近程穿线、>=3 异位并发线、近距锐角剪刀叉）。"""
    valid_notes, active_35, active_75, px_sum, px_cnt = _build_valid_note_activity_windows(
        chart,
        wf,
    )
    work_lids = np.flatnonzero(np.any(active_75, axis=1) & wf.non_ui_mask)
    if not valid_notes or work_lids.size < 2:
        return {
            "note_ray_cross_close_aw": 0.0,
            "note_ray_cross_close_bw": 0.0,
            "simult_note_bars_ge3_frac": 0.0,
            "multiline_close_scissor_frac": 0.0,
        }

    cross_aw, cross_bw = _compute_note_ray_cross_rates(valid_notes, wf, work_lids, active_75)
    sample_idx = np.flatnonzero(np.any(active_35[work_lids], axis=0))[::2]
    ge3_cnt = 0
    scissor_cnt = 0
    for f in sample_idx:
        act35_lids = work_lids[active_35[work_lids, f]]
        if act35_lids.size >= 3:
            cxs = wf.world_tracks[act35_lids, f, 0]
            cys = wf.world_tracks[act35_lids, f, 1]
            rots = wf.world_tracks[act35_lids, f, 2]
            if len(_dedup_physical_bars(cxs, cys, rots, cxs, cys)) >= 3:
                ge3_cnt += 1

        ba_lids = work_lids[
            (wf.alpha_01[work_lids, f] >= BRIGHT_ALPHA_THRESHOLD) & active_75[work_lids, f]
        ]
        if ba_lids.size >= 2:
            cxs = wf.world_tracks[ba_lids, f, 0]
            cys = wf.world_tracks[ba_lids, f, 1]
            rots = wf.world_tracks[ba_lids, f, 2]
            mean_px = px_sum[ba_lids, f] / np.maximum(1.0, px_cnt[ba_lids, f])
            phis = -np.deg2rad(rots)
            bars = _dedup_physical_bars(
                cxs,
                cys,
                rots,
                cxs + mean_px * np.cos(phis),
                cys + mean_px * np.sin(phis),
            )
            if len(bars) >= 2 and _has_close_acute_scissor(bars):
                scissor_cnt += 1

    denom_f = float(max(1, int(sample_idx.size)))
    return {
        "note_ray_cross_close_aw": cross_aw,
        "note_ray_cross_close_bw": cross_bw,
        "simult_note_bars_ge3_frac": float(ge3_cnt) / denom_f,
        "multiline_close_scissor_frac": float(scissor_cnt) / denom_f,
    }


def _collect_extended_pulses(
    wf: _WorldField20Hz,
    ext_vis: NDArray[np.bool_],
) -> list[tuple[int, float, float, float, float]]:
    """提取扩展轨装饰线的可见连续脉冲段 (lid, t_mid_s, mean_x_norm, mean_y_norm, dur_s)。"""
    pulses: list[tuple[int, float, float, float, float]] = []
    for lid in np.flatnonzero(np.any(ext_vis, axis=1)):
        row = ext_vis[int(lid)]
        padded = np.concatenate(([False], row, [False]))
        edges = np.diff(padded.astype(np.int8))
        for s_i, e_i in zip(
            np.flatnonzero(edges == 1),
            np.flatnonzero(edges == -1),
            strict=True,
        ):
            a, b = int(s_i), int(e_i)
            dur_s = float(b - a) * ST_JEFIELD_DT
            t_mid = 0.5 * float(a + b - 1) * ST_JEFIELD_DT
            mx = float(np.mean(wf.x_norm[int(lid), a:b]))
            my = float(np.mean(wf.y_norm[int(lid), a:b]))
            pulses.append((int(lid), t_mid, mx, my, dur_s))
    return pulses


def _compute_extended_craft_features(wf: _WorldField20Hz) -> dict[str, float]:
    """计算扩展轨装饰工艺三指标（边缘克制、短暂脉冲、镜像呼应）；纯经典谱全部归零且绝不扣分。"""
    pure_decor = (~wf.has_any_real_note) & wf.non_ui_mask
    ext_active = (
        (np.abs(wf.scale_x - 1.0) > 0.02) | (np.abs(wf.scale_y - 1.0) > 0.05) | wf.color_nonwhite
    )
    ext_vis = (
        pure_decor[:, None]
        & wf.seg_on_screen
        & wf.scale_visible
        & (wf.alpha_01 > VISIBLE_ALPHA_THRESHOLD)
        & ext_active
    )
    if int(np.sum(ext_vis)) < 4:
        return {
            "has_extended_decor": 0.0,
            "ext_peripheral_frac": 0.0,
            "ext_short_pulse_frac": 0.0,
            "ext_antiphonal_sym": 0.0,
        }

    w_a = wf.alpha_01[ext_vis]
    tot_w = float(np.sum(w_a))
    ext_periph = float(np.sum(wf.seg_periph_frac[ext_vis] * w_a) / tot_w) if tot_w > 1e-8 else 0.0

    pulses = _collect_extended_pulses(wf, ext_vis)
    if not pulses:
        return {
            "has_extended_decor": 1.0,
            "ext_peripheral_frac": ext_periph,
            "ext_short_pulse_frac": 0.0,
            "ext_antiphonal_sym": 0.0,
        }

    short_frac = float(sum(1 for p in pulses if p[4] <= EXT_SHORT_PULSE_MAX_S)) / float(len(pulses))
    matched = 0
    for i, (lid_i, t_i, mx_i, my_i, _dur_i) in enumerate(pulses):
        found = False
        for j, (lid_j, t_j, mx_j, my_j, _dur_j) in enumerate(pulses):
            if i == j or abs(t_i - t_j) > EXT_ANTIPHONAL_WINDOW_S:
                continue
            if lid_i == lid_j and abs(t_i - t_j) <= 0.05:
                continue
            lr_ok = (
                (mx_i * mx_j < -0.02) and (abs(mx_i + mx_j) <= 0.30) and (abs(my_i - my_j) <= 0.35)
            )
            ud_ok = (
                (my_i * my_j < -0.02) and (abs(my_i + my_j) <= 0.30) and (abs(mx_i - mx_j) <= 0.35)
            )
            if lr_ok or ud_ok:
                found = True
                break
        if found:
            matched += 1
    antiphonal_sym = float(matched) / float(len(pulses))
    return {
        "has_extended_decor": 1.0,
        "ext_peripheral_frac": ext_periph,
        "ext_short_pulse_frac": short_frac,
        "ext_antiphonal_sym": antiphonal_sym,
    }


def _mean_pairwise_jsd(hists: list[NDArray[np.float64]]) -> float:
    """计算一组归一化分布之间的平均两两 Jensen-Shannon 散度（归一化至 [0, 1]）。"""
    if len(hists) < 2:
        return 0.0
    ln2 = math.log(2.0)
    vals: list[float] = []
    for i, p in enumerate(hists):
        for q in hists[i + 1 :]:
            m_pq = np.maximum(1e-12, 0.5 * (p + q))
            kl_p = float(np.sum(np.where(p > 1e-12, p * np.log(np.maximum(1e-12, p) / m_pq), 0.0)))
            kl_q = float(np.sum(np.where(q > 1e-12, q * np.log(np.maximum(1e-12, q) / m_pq), 0.0)))
            vals.append(min(1.0, max(0.0, 0.5 * (kl_p + kl_q) / ln2)))
    return float(np.mean(vals))


def _decor_lifetime_mix(decor_vis: NDArray[np.bool_]) -> float:
    """计算短脉冲（<=1.5s）与长演化构型（>=3.5s）的混搭丰富度（2*sqrt(f_short*f_long)）。"""
    run_durs: list[float] = []
    for lid in np.flatnonzero(np.any(decor_vis, axis=1)):
        padded = np.concatenate(([False], decor_vis[int(lid)], [False]))
        ed = np.diff(padded.astype(np.int8))
        for s_i, e_i in zip(np.flatnonzero(ed == 1), np.flatnonzero(ed == -1), strict=True):
            dur_r = float(int(e_i) - int(s_i)) * ST_JEFIELD_DT
            if dur_r >= 0.10:
                run_durs.append(dur_r)
    if not run_durs:
        return 0.0
    d_arr = np.asarray(run_durs, dtype=np.float64)
    f_short = float(np.mean(d_arr <= EXT_SHORT_PULSE_MAX_S))
    f_long = float(np.mean(d_arr >= 3.5))
    return float(min(1.0, 2.0 * math.sqrt(f_short * f_long)))


def _compute_decor_creative_variety(
    wf: _WorldField20Hz,
    kin: _Kinematics20Hz,
    dur_s: float,
) -> dict[str, float]:
    """计算跨乐段装饰构型演化度（12 桶朝向分布 JSD）与长短生命周期混搭丰富度（编译无关）。"""
    n_frames = int(wf.x_norm.shape[1])
    pure_decor_vis = kin.vis & wf.seg_on_screen & (~wf.has_any_real_note[:, None])
    decor_vis = (
        pure_decor_vis
        if np.any(pure_decor_vis)
        else (kin.vis & wf.seg_on_screen & (~wf.hit_active))
    )
    if not np.any(decor_vis):
        return {
            "decor_section_orient_jsd": 0.0,
            "decor_lifetime_mix": 0.0,
            "decor_section_variety": 0.0,
        }

    n_sec = min(10, max(4, round(dur_s / 12.0)))
    edges = np.linspace(0, n_frames, n_sec + 1, dtype=np.int64)
    rot_mod180 = np.rad2deg(wf.rot_rad % math.pi)
    sec_hists: list[NDArray[np.float64]] = []
    sec_dens: list[float] = []
    for s_idx in range(n_sec):
        f0, f1 = int(edges[s_idx]), int(edges[s_idx + 1])
        if f1 <= f0:
            continue
        sub_m = decor_vis[:, f0:f1]
        sec_dens.append(float(np.mean(np.sum(sub_m, axis=0))))
        if int(np.sum(sub_m)) < 6:
            continue
        angs = rot_mod180[:, f0:f1][sub_m]
        wts = wf.alpha_01[:, f0:f1][sub_m] * (0.25 + kin.motion_mag[:, f0:f1][sub_m])
        bins = np.clip(np.floor(((angs + 7.5) % 180.0) / 15.0).astype(np.int64), 0, 11)
        h = np.bincount(bins, weights=wts, minlength=12).astype(np.float64)
        tot = float(np.sum(h))
        if tot > 1e-8:
            sec_hists.append(h / tot)

    orient_jsd = _mean_pairwise_jsd(sec_hists)
    lifetime_mix = _decor_lifetime_mix(decor_vis)
    return {
        "decor_section_orient_jsd": orient_jsd,
        "decor_lifetime_mix": lifetime_mix,
    }


def extract_st_jefield(
    chart: PhigrosChart,
    dur_s: float,
    *,
    waveform: NDArray[np.floating[Any]] | None = None,
    sample_rate: int | None = None,
    mert_features: NDArray[np.floating[Any]] | None = None,
    offset_s: float = 0.0,
) -> STJEFieldResult:
    """对任意 PhigrosChart 提取完整的编译无关 20 Hz ST-JEField 物理特征与世界轨。"""
    wf = _compute_world_field_20hz(chart, dur_s)
    n_lines, n_frames = wf.x_norm.shape
    eff_dur_s = float(n_frames) * ST_JEFIELD_DT

    audio = _compute_audio_signals_20hz(
        wf.ts,
        waveform=waveform,
        sample_rate=sample_rate,
        mert_features=mert_features,
        offset_s=offset_s,
    )

    if n_lines == 0:
        return STJEFieldResult(
            dur_s=eff_dur_s,
            has_audio_flux=audio.has_flux,
            has_audio_ssm=audio.has_ssm,
            ts=wf.ts,
            taus=wf.taus,
            world_tracks=wf.world_tracks,
            features={"dur_s": eff_dur_s, "n_lines_total": 0.0},
        )

    vx = np.gradient(wf.x_norm, ST_JEFIELD_DT, axis=1)
    vy = np.gradient(wf.y_norm, ST_JEFIELD_DT, axis=1)
    w_rot = np.gradient(wf.rot_rad, ST_JEFIELD_DT, axis=1)
    ax = np.gradient(vx, ST_JEFIELD_DT, axis=1)
    ay = np.gradient(vy, ST_JEFIELD_DT, axis=1)
    a_rot = np.gradient(w_rot, ST_JEFIELD_DT, axis=1)
    lin_speed = np.hypot(vx, vy)
    ang_speed = np.abs(w_rot) / math.pi
    kin = _Kinematics20Hz(
        vx=vx,
        vy=vy,
        w_rot=w_rot,
        lin_speed=lin_speed,
        ang_speed=ang_speed,
        motion_mag=np.hypot(lin_speed, ang_speed),
        accel_mag=np.hypot(np.hypot(ax, ay), np.abs(a_rot) / math.pi),
        d_alpha_pos=np.maximum(0.0, np.gradient(wf.alpha_01, ST_JEFIELD_DT, axis=1)),
        vis=(wf.alpha_01 > VISIBLE_ALPHA_THRESHOLD) & wf.non_ui_mask[:, None] & wf.scale_visible,
    )

    g_stats = _extract_gesture_invariants(wf, kin, audio.flux_norm, eff_dur_s)
    win_arr, cam_r2_series, cam_e_series, sym_series = _compute_window_stage_matrix(wf, kin, audio)
    sync_feats = _compute_audio_motion_sync_features(chart, wf, kin, audio, win_arr)
    play_clut_feats = _compute_playability_and_clutter_features(wf, kin, win_arr, eff_dur_s)
    visual_div_feats = _compute_parallel_idle_and_decor_diversity(chart, wf, kin)
    sightread_feats = _compute_multiline_sightread_features(chart, wf)
    ext_craft_feats = _compute_extended_craft_features(wf)
    creative_var_feats = _compute_decor_creative_variety(wf, kin, eff_dur_s)

    # 综合跨乐段装饰创意多样性（需具备实际装饰活跃度但不奖励高遮挡；calib_fit 实证 Cliff's Δ=+0.39）
    act_d = min(1.0, max(0.0, g_stats["decor_gestures_per_min"] / 60.0))
    ent_n = min(1.0, max(0.0, visual_div_feats["decor_angle_entropy"] / 0.65))
    jsd_n = min(1.0, max(0.0, creative_var_feats["decor_section_orient_jsd"] / 0.35))
    spin_n = min(1.0, max(0.0, g_stats["decor_wide_spin_frac"] / 0.12))
    casc_n = min(1.0, max(0.0, g_stats["decor_cascade_frac"] / 0.40))
    lt_n = min(1.0, max(0.0, creative_var_feats["decor_lifetime_mix"] / 0.45))
    decor_section_variety = act_d * (
        0.35 * math.sqrt(ent_n * jsd_n) + 0.30 * spin_n + 0.20 * casc_n + 0.15 * lt_n
    )

    features: dict[str, float] = {
        "dur_s": eff_dur_s,
        "n_lines_total": float(n_lines),
        "cam_r2_mean": float(np.mean(cam_r2_series)) if cam_r2_series else 0.0,
        "cam_r2_p90": float(np.percentile(cam_r2_series, 90)) if cam_r2_series else 0.0,
        "cam_energy_p90": float(np.percentile(cam_e_series, 90)) if cam_e_series else 0.0,
        "sym_cont_mean": float(np.mean(sym_series)) if sym_series else 0.0,
        "sym_cont_p90": float(np.percentile(sym_series, 90)) if sym_series else 0.0,
        **play_clut_feats,
        **visual_div_feats,
        **sightread_feats,
        **ext_craft_feats,
        **creative_var_feats,
        "decor_section_variety": float(min(1.0, max(0.0, decor_section_variety))),
        **sync_feats,
        **g_stats,
    }

    return STJEFieldResult(
        dur_s=eff_dur_s,
        has_audio_flux=audio.has_flux,
        has_audio_ssm=audio.has_ssm,
        ts=wf.ts,
        taus=wf.taus,
        world_tracks=wf.world_tracks,
        features=features,
    )


__all__ = [
    "ACTIVE_BAR_NOTE_WINDOW_S",
    "BRIGHT_ALPHA_THRESHOLD",
    "COINCIDENT_BAR_ANGLE_TOL_DEG",
    "COINCIDENT_BAR_SEP_PX",
    "DEFAULT_LINE_HALF_LEN_PX",
    "DEFAULT_LINE_LENGTH_MULT",
    "EXT_ANTIPHONAL_WINDOW_S",
    "EXT_SHORT_PULSE_MAX_S",
    "IDLE_WORK_NOTE_WINDOW_S",
    "MAX_ST_JEFIELD_DUR_S",
    "MIN_ST_JEFIELD_DUR_S",
    "MURKY_ALPHA_UPPER",
    "NOTE_RAY_CLOSE_MAX_PX",
    "NOTE_RAY_CLOSE_MIN_PX",
    "PARALLEL_BRIGHT_ANGLE_TOL_DEG",
    "PARALLEL_BRIGHT_MIN_SEP_PX",
    "PLAYZONE_HALF_X_NORM",
    "PLAYZONE_HALF_Y_NORM",
    "SCISSOR_ANGLE_MAX_DEG",
    "SCISSOR_ANGLE_MIN_DEG",
    "SCISSOR_CENTROID_DIST_PX",
    "SCISSOR_INTERSECT_DIST_PX",
    "SIMULT_BAR_NOTE_WINDOW_S",
    "STRIKE_ZONE_HALF_X_PX",
    "STRIKE_ZONE_Y_MAX_PX",
    "STRIKE_ZONE_Y_MIN_PX",
    "ST_JEFIELD_DT",
    "ST_JEFIELD_SAMPLE_HZ",
    "ST_JEFIELD_WINDOW_FRAMES",
    "ST_JEFIELD_WINDOW_S",
    "VISIBLE_ALPHA_THRESHOLD",
    "STJEFieldResult",
    "extract_st_jefield",
]
