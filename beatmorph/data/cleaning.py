"""L2/L3 基于 Phira (`prpr`) 运行时语义的谱面清洗与右删失泊松积分域（RFC-0041）。

核心职责：
1. **Tier A 确定的 `prpr` 不可玩剥离**：与 `note_is_scorable` 完全同口径（保留
   ``self_alpha_raw == 0`` 的隐线真音符），外加 ``HOLD`` 时长 ``<= 0`` 剔除；
2. **Tier B 运动学表演元素剥离**：利用 `father` 刚体变换检出命中瞬间在世界舞台触发区之外的
   表演音符，以及利用 `RPE_SPEED_UNIT_RPE_Y_PER_SEC` 检出接近窗口内零下落位移且判定线几乎静止的
   胶水悬停表演音符（同时保留“零速音符 + 移动/扫线判定线”的合法玩法）；
3. **右删失泊松积分域（``valid_domain_mask``）**：保留 ``driver_only_lines``（只有父线传导
   作用、自身无真音符的祖先线）作为条件输入并将整线积分域置 ``False``；对混合真线上被 L2
   剥离的非 ``isFake`` 表演音符，在其命中拍附近 ``±censor_radius_beats`` 区间置 ``False``
   （除非该 ``(k, t)`` 格自身包含保留的真音符）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_SPEED_UNIT_RPE_Y_PER_SEC,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    JudgeLine,
    LinePose,
    PhigrosChart,
    PhigrosNote,
    side_from_above,
)
from beatmorph.decoder.events import note_is_scorable, pre_hit_approach_horizon
from beatmorph.field.grid import FieldGrid, seconds_to_tau, tau_bin_index

__all__ = [
    "CLEANING_VERSION",
    "CleanChartResult",
    "build_valid_domain_mask",
    "clean_chart_for_training",
    "impute_missing_difficulties",
]

#: 清洗口径版本（进窗口缓存与索引指纹，RFC-0054 P4 表演死区解封设为 v3）。
CLEANING_VERSION: int = 3
#: 仅音符自身不可观属性剥离时启用邻域右删失；确定性隐身/舞台外/冻结区间保持 valid_domain=True 施加停火监督。
_CENSORED_STRIP_REASONS: frozenset[str] = frozenset({"note_alpha_zero", "visible_time_short"})
#: 世界坐标命中区容差倍率（1.15 × 半宽 / 半高，容忍边缘擦边，剥离舞台外装饰）。
_WORLD_BOUNDS_FACTOR: float = 1.15
#: 胶水音符检测的前瞻秒窗（取 `min(0.25, visible_time)`）。
_APPROACH_WINDOW_MAX_S: float = 0.25
#: 短于该接近窗口（秒）不做胶水积分判定。
_APPROACH_WINDOW_MIN_S: float = 0.02
#: 接近窗口内音符最小下落位移阈值（RPE-y）；低于它且无 yOffset/线位移判为胶水悬停。
_MIN_FLOOR_DISP_RPE_Y: float = 1.0
#: 判定线自身最小位移阈值（RPE 位移 + 角度度）；扫线零速音符显著大于该值。
_MIN_LINE_SWEEP_DISP: float = 5.0
#: 梯形积分采样点数（[t0_s, t1_s] 均匀 5 点）。
_SPEED_TRAPZ_STEPS: int = 4
#: RFC-0048 R4 宿主线垂直贴合容差（由舞台半高派生，= 25 RPE px）。
_REBIND_MAX_PERP_DIST: float = RPE_STAGE_HALF_HEIGHT / 18.0
#: RFC-0048 R4 在场可见宿主线最低未钳位不透明度（由 RPE_ALPHA_MAX 派生，= 1.0）。
_REBIND_HOST_MIN_ALPHA: float = RPE_ALPHA_MAX / 255.0
#: 宿主重绑下落速度比例换算的下界保护（防除以 0 速度线）。
_MIN_APPROACH_SPEED_FLOOR: float = 0.1
_REBIND_SPEED_MIN: float = 0.05
_REBIND_SPEED_MAX: float = 20.0
#: 定数回填安全夹域 [1.0, 18.0]。
_IMPUTE_DIFF_MIN: float = 1.0
_IMPUTE_DIFF_MAX: float = 18.0
_IMPUTE_QUANTILE_PROBS: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)


@dataclass(frozen=True)
class CleanChartResult:
    """`clean_chart_for_training` 的结构化清洗结果。"""

    chart: PhigrosChart
    kept_line_ids: tuple[int, ...]
    driver_only_lines: frozenset[int]
    stripped_censor_beats: dict[int, tuple[float, ...]]
    n_notes_original: int
    n_notes_kept: int
    stripped_by_reason: dict[str, int] = field(default_factory=dict)
    n_notes_rebound: int = 0


def _tier_a_strip_reason(chart: PhigrosChart, note: PhigrosNote) -> str | None:
    """Tier A 判定：依据 `prpr` 运行时语义决定是否确定不可玩（返回剥离原因或 None）。"""
    if note.is_hold() and note.hold_time <= 0.0:
        return "hold_zero_length"
    if note_is_scorable(chart, note):
        return None
    line = chart.lines[note.line_id]
    if note.is_fake:
        reason = "fake"
    elif line.attach_ui is not None:
        reason = "attach_ui"
    elif note.alpha <= 0:
        reason = "note_alpha_zero"
    elif note.visible_time < 0.05:
        reason = "visible_time_short"
    else:
        reason = "line_alpha_negative"
    return reason


def _note_world_xy(pose: LinePose, position_x: float) -> tuple[float, float]:
    """判定线 `pose` 上局部 `(position_x, 0)` 在舞台系的 `(x, y)` 坐标。"""
    rad = math.radians(pose.rotate_deg)
    return (
        pose.x + position_x * math.cos(rad),
        pose.y + position_x * math.sin(rad),
    )


def _approach_floor_displacement(
    chart: PhigrosChart,
    line: JudgeLine,
    note: PhigrosNote,
    *,
    t0_s: float,
    t1_s: float,
) -> float:
    """梯形近似计算 `[t0_s, t1_s]` 内音符沿判定线方向的下落位移（RPE-y 单位）。"""
    dt = (t1_s - t0_s) / float(_SPEED_TRAPZ_STEPS)
    disp = 0.0
    prev_v = 0.0
    for step in range(_SPEED_TRAPZ_STEPS + 1):
        t_s = t0_s + float(step) * dt
        beats = float(seconds_to_tau(t_s, chart.bpm_points))
        v = float(line.sum_track("speed", beats)) * float(note.speed) * RPE_SPEED_UNIT_RPE_Y_PER_SEC
        if step > 0:
            disp += 0.5 * (prev_v + v) * dt
        prev_v = v
    return disp


def _tier_b_strip_reason(
    chart: PhigrosChart,
    note: PhigrosNote,
    hit_beats: float,
) -> str | None:
    """Tier B 运动学表演元素判定：舞台外触发或静止胶水零下落音符。"""
    line = chart.lines[note.line_id]
    pose_hit = line.pose_at(hit_beats, chart)
    sx, sy = _note_world_xy(pose_hit, float(note.position_x))
    max_x = _WORLD_BOUNDS_FACTOR * RPE_STAGE_HALF_WIDTH
    max_y = _WORLD_BOUNDS_FACTOR * RPE_STAGE_HALF_HEIGHT
    if abs(sx) > max_x or abs(sy) > max_y:
        return "off_stage_world"

    t1_s = float(note.t)
    t0_s = max(0.0, t1_s - min(_APPROACH_WINDOW_MAX_S, float(note.visible_time)))
    if t1_s - t0_s < _APPROACH_WINDOW_MIN_S:
        return None
    delta_floor = _approach_floor_displacement(chart, line, note, t0_s=t0_s, t1_s=t1_s)
    if (
        abs(delta_floor) >= _MIN_FLOOR_DISP_RPE_Y
        or abs(float(note.y_offset)) >= _MIN_FLOOR_DISP_RPE_Y
    ):
        return None
    b0 = float(seconds_to_tau(t0_s, chart.bpm_points))
    pose0 = line.pose_at(b0, chart)
    pose_disp = math.hypot(pose_hit.x - pose0.x, pose_hit.y - pose0.y) + abs(
        pose_hit.rotate_deg - pose0.rotate_deg,
    )
    if pose_disp < _MIN_LINE_SWEEP_DISP:
        return "stationary_zero_fall"
    return None


def _remap_kept_lines(
    chart: PhigrosChart,
    playable_orig_lines: set[int],
) -> tuple[list[JudgeLine], dict[int, int], tuple[int, ...]]:
    """保留有可玩 note 的线及其 `father` 祖先并压紧编号为 `0..K_kept-1`。"""
    kept_orig = sorted(
        {anc.line_id for lid in playable_orig_lines for anc in chart.lines[lid].ancestry(chart)},
    )
    remap = {old_id: new_id for new_id, old_id in enumerate(kept_orig)}
    remapped_lines = [
        chart.lines[old_id].model_copy(
            update={
                "line_id": new_id,
                "father": -1
                if chart.lines[old_id].father == -1
                else remap[chart.lines[old_id].father],
            },
        )
        for new_id, old_id in enumerate(kept_orig)
    ]
    return remapped_lines, remap, tuple(kept_orig)


def _line_is_transparent_at(chart: PhigrosChart, line_id: int, beats: float) -> bool:
    """判定线在 `beats` 处是否自带 `alphaEvents` 且不透明度 `<= _REBIND_HOST_MIN_ALPHA`。"""
    line = chart.lines[line_id]
    if not line.has_self_alpha_track():
        return False
    return float(line.self_alpha_raw_at(beats)) <= _REBIND_HOST_MIN_ALPHA


def _project_world_to_line(pose: LinePose, wx: float, wy: float) -> tuple[float, float]:
    """把世界坐标 `(wx, wy)` 投影到判定线坐标系，返回 `(沿线 x, 法向距离 |perp|)`。"""
    rad = math.radians(pose.rotate_deg)
    cos_r = math.cos(rad)
    sin_r = math.sin(rad)
    dx = wx - pose.x
    dy = wy - pose.y
    proj_x = dx * cos_r + dy * sin_r
    perp = abs(-dx * sin_r + dy * cos_r)
    return proj_x, perp


def _matches_host_candidate(
    chart: PhigrosChart,
    note: PhigrosNote,
    host_id: int,
    *,
    hit_beats: float,
    v_k: float,
    wx: float,
    wy: float,
    is_hold: bool,
    end_beats: float,
    v_k_end: float,
    wx_end: float,
    wy_end: float,
) -> tuple[float, float, LinePose] | None:
    """检查单条候选宿主线在起止时刻的透明性、速度地板与局部几何重合度，命中返回 `(perp, proj_x, pose_m)`。"""
    host_line = chart.lines[host_id]
    v_m = abs(float(host_line.sum_track("speed", hit_beats)))
    if (
        host_id == note.line_id
        or _line_is_transparent_at(chart, host_id, hit_beats)
        or (v_k >= _MIN_APPROACH_SPEED_FLOOR and v_m < _MIN_APPROACH_SPEED_FLOOR)
    ):
        return None
    half_width = float(RPE_STAGE_HALF_WIDTH)
    pose_m = host_line.pose_at(hit_beats, chart)
    proj_x, perp = _project_world_to_line(pose_m, wx, wy)
    if perp > _REBIND_MAX_PERP_DIST or abs(proj_x) > half_width:
        return None
    if is_hold:
        v_m_end = abs(float(host_line.sum_track("speed", end_beats)))
        if _line_is_transparent_at(chart, host_id, end_beats) or (
            v_k_end >= _MIN_APPROACH_SPEED_FLOOR and v_m_end < _MIN_APPROACH_SPEED_FLOOR
        ):
            return None
        pose_m_end = host_line.pose_at(end_beats, chart)
        proj_x_end, perp_end = _project_world_to_line(pose_m_end, wx_end, wy_end)
        if (
            perp_end > _REBIND_MAX_PERP_DIST
            or abs(proj_x_end) > _WORLD_BOUNDS_FACTOR * half_width
            or abs(proj_x_end - proj_x) > _REBIND_MAX_PERP_DIST
        ):
            return None
    return perp, proj_x, pose_m


def _try_rebind_shadow_note(
    chart: PhigrosChart,
    note: PhigrosNote,
    hit_beats: float,
    *,
    host_line_ids: Sequence[int],
) -> PhigrosNote | None:
    """把 `self_alpha_raw <= 1` 隐线音符按世界坐标重合投影重绑到在场可见宿主线上（RFC-0048 R4）。"""
    line_k = chart.lines[note.line_id]
    pose_k = line_k.pose_at(hit_beats, chart)
    wx, wy = _note_world_xy(pose_k, float(note.position_x))
    v_k = abs(float(line_k.sum_track("speed", hit_beats)))
    is_hold = note.is_hold() and float(note.hold_time) > 0.0
    end_beats = 0.0
    wx_end = wy_end = 0.0
    v_k_end = 0.0
    if is_hold:
        end_beats = float(seconds_to_tau(float(note.t) + float(note.hold_time), chart.bpm_points))
        pose_k_end = line_k.pose_at(end_beats, chart)
        wx_end, wy_end = _note_world_xy(pose_k_end, float(note.position_x))
        v_k_end = abs(float(line_k.sum_track("speed", end_beats)))

    best_score: tuple[float, float, int] | None = None
    best_match: tuple[int, float, LinePose] | None = None
    for host_id in host_line_ids:
        cand = _matches_host_candidate(
            chart,
            note,
            host_id,
            hit_beats=hit_beats,
            v_k=v_k,
            wx=wx,
            wy=wy,
            is_hold=is_hold,
            end_beats=end_beats,
            v_k_end=v_k_end,
            wx_end=wx_end,
            wy_end=wy_end,
        )
        if cand is None:
            continue
        perp, proj_x, pose_m = cand
        score = (perp, abs(proj_x), host_id)
        if best_score is None or score < best_score:
            best_score = score
            best_match = (host_id, proj_x, pose_m)

    if best_match is None:
        return None
    best_host, best_proj_x, best_pose_m = best_match
    cos_diff = math.cos(math.radians(pose_k.rotate_deg - best_pose_m.rotate_deg))
    new_above = int(note.above_raw) if cos_diff >= 0.0 else (2 if int(note.above_raw) == 1 else 1)
    v_m = abs(float(chart.lines[best_host].sum_track("speed", hit_beats)))
    new_speed = (
        min(_REBIND_SPEED_MAX, max(_REBIND_SPEED_MIN, float(note.speed) * (v_k / v_m)))
        if v_m >= _MIN_APPROACH_SPEED_FLOOR
        else float(note.speed)
    )
    half_width = float(RPE_STAGE_HALF_WIDTH)
    new_pos_x = min(half_width, max(-half_width, float(best_proj_x)))
    req_lines = frozenset({best_host}) if v_k >= _MIN_APPROACH_SPEED_FLOOR else frozenset()
    ok_horizon, clamped_vis = pre_hit_approach_horizon(
        chart,
        line_id=best_host,
        t_s=float(note.t),
        note_speed=new_speed,
        speed_required_lines=req_lines,
    )
    if not ok_horizon:
        return None
    new_visible_time = (
        float(clamped_vis)
        if clamped_vis is not None and clamped_vis < float(note.visible_time)
        else float(note.visible_time)
    )
    return note.model_copy(
        update={
            "line_id": best_host,
            "position_x": new_pos_x,
            "above_raw": new_above,
            "side": side_from_above(new_above),
            "speed": new_speed,
            "visible_time": new_visible_time,
        },
    )


def clean_chart_for_training(  # noqa: PLR0912
    chart: PhigrosChart,
    *,
    rebind_invisible: bool = True,
) -> CleanChartResult:
    """按 RFC-0041/0048 L2/L3 清洗整张谱面：叠线宿主重绑、剥离表演元素与右删失区间。

    Raises:
        ValueError: 清洗后整张谱面没有剩余可玩音符（调用方据此跳过该谱，不喂空谱）。
    """
    candidates: list[tuple[PhigrosNote, float]] = []
    stripped_events: list[tuple[int, float, str]] = []
    reason_counts: dict[str, int] = {}

    for note in chart.notes:
        hit_beats = float(seconds_to_tau(note.t, chart.bpm_points))
        reason = _tier_a_strip_reason(chart, note)
        if reason is None:
            reason = _tier_b_strip_reason(chart, note, hit_beats)
        if reason is None:
            candidates.append((note, hit_beats))
        else:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            stripped_events.append((note.line_id, hit_beats, reason))

    kept_raw: list[PhigrosNote] = []
    n_rebound = 0
    if not rebind_invisible:
        kept_raw = [note for note, _beats in candidates]
    else:
        shadow_notes: list[tuple[PhigrosNote, float]] = []
        for note, hit_beats in candidates:
            if _line_is_transparent_at(chart, note.line_id, hit_beats):
                shadow_notes.append((note, hit_beats))
            else:
                kept_raw.append(note)
        host_line_ids = sorted({note.line_id for note in kept_raw})
        for note, hit_beats in shadow_notes:
            rebound = (
                _try_rebind_shadow_note(chart, note, hit_beats, host_line_ids=host_line_ids)
                if host_line_ids
                else None
            )
            if rebound is not None:
                kept_raw.append(rebound)
                n_rebound += 1
            else:
                reason = "unhosted_invisible_note"
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                stripped_events.append((note.line_id, hit_beats, reason))

    playable_orig = {note.line_id for note in kept_raw}
    if not playable_orig:
        raise ValueError("谱面清洗后无任何可玩音符")

    remapped_lines, remap, kept_line_ids = _remap_kept_lines(chart, playable_orig)
    driver_only = frozenset(
        remap[old_id] for old_id in kept_line_ids if old_id not in playable_orig
    )
    remapped_notes = [note.model_copy(update={"line_id": remap[note.line_id]}) for note in kept_raw]

    censor_acc: dict[int, list[float]] = {}
    for orig_line_id, hit_beats, reason in stripped_events:
        if reason not in _CENSORED_STRIP_REASONS or orig_line_id not in remap:
            continue
        new_id = remap[orig_line_id]
        if new_id in driver_only:
            continue
        censor_acc.setdefault(new_id, []).append(hit_beats)
    stripped_censor_beats = {
        new_id: tuple(sorted(beats_list)) for new_id, beats_list in censor_acc.items()
    }

    preserved_duration = max(float(chart.meta.chart_time_s), float(chart.duration_s()))
    cleaned_meta = chart.meta.model_copy(update={"chart_time_s": preserved_duration})
    cleaned_chart = chart.model_copy(
        update={
            "lines": remapped_lines,
            "notes": remapped_notes,
            "meta": cleaned_meta,
        },
    )
    return CleanChartResult(
        chart=cleaned_chart,
        kept_line_ids=kept_line_ids,
        driver_only_lines=driver_only,
        stripped_censor_beats=stripped_censor_beats,
        n_notes_original=len(chart.notes),
        n_notes_kept=len(remapped_notes),
        stripped_by_reason=reason_counts,
        n_notes_rebound=n_rebound,
    )


def impute_missing_difficulties(
    rows_with_nps: Sequence[tuple[float | None, float]],
    *,
    min_valid_for_fit: int = 10,
) -> list[tuple[float, bool]]:
    """对 `difficulty <= 0` 或缺失的谱面按有效定数的单调分位数映射 NPS -> 定数回填（RFC-0048 R2）。

    Returns:
        与输入等长的 `(最终定数, 是否发生回填)` 列表，值域严格处于 `[1.0, 18.0]`。
    """
    valid_nps: list[float] = []
    valid_diff: list[float] = []
    for diff, nps in rows_with_nps:
        if (
            diff is not None
            and math.isfinite(float(diff))
            and float(diff) > 0.0
            and math.isfinite(float(nps))
            and float(nps) > 0.0
        ):
            valid_nps.append(float(nps))
            valid_diff.append(min(_IMPUTE_DIFF_MAX, max(_IMPUTE_DIFF_MIN, float(diff))))

    use_empirical = len(valid_nps) >= int(min_valid_for_fit)
    if use_empirical:
        probs = np.asarray(_IMPUTE_QUANTILE_PROBS, dtype=np.float64)
        nps_knots = np.quantile(np.asarray(valid_nps, dtype=np.float64), probs)
        diff_knots = np.maximum.accumulate(
            np.quantile(np.asarray(valid_diff, dtype=np.float64), probs)
        )
    else:
        nps_knots = np.empty(0, dtype=np.float64)
        diff_knots = np.empty(0, dtype=np.float64)

    resolved: list[tuple[float, bool]] = []
    for diff, nps in rows_with_nps:
        if diff is not None and math.isfinite(float(diff)) and float(diff) > 0.0:
            resolved.append((float(diff), False))
            continue
        clean_nps = float(nps) if (math.isfinite(float(nps)) and float(nps) > 0.0) else 0.0
        if use_empirical:
            est = float(np.interp(clean_nps, nps_knots, diff_knots))
        else:
            est = 4.0 + 1.8 * clean_nps if clean_nps > 0.0 else _IMPUTE_DIFF_MIN
        clamped = round(min(_IMPUTE_DIFF_MAX, max(_IMPUTE_DIFF_MIN, est)), 2)
        resolved.append((clamped, True))
    return resolved


def _kept_note_bins(
    chart: PhigrosChart,
    t_bins: int,
    tau_start_beats: float,
) -> list[tuple[int, int]]:
    """收集落在 `[tau_start_beats, tau_start_beats + t_bins * d_tau)` 内的保留音符格 `(k, bin)`。"""
    occupied: list[tuple[int, int]] = []
    for note in chart.notes:
        start_beats = float(seconds_to_tau(note.t, chart.bpm_points)) - tau_start_beats
        start_bin = tau_bin_index(start_beats)
        if 0 <= start_bin < t_bins:
            occupied.append((note.line_id, start_bin))
        if note.is_hold() and note.hold_time > 0.0:
            end_beats = (
                float(seconds_to_tau(note.t + note.hold_time, chart.bpm_points)) - tau_start_beats
            )
            end_bin = tau_bin_index(end_beats)
            if 0 <= end_bin < t_bins:
                occupied.append((note.line_id, end_bin))
    return occupied


def build_valid_domain_mask(
    result: CleanChartResult,
    grid: FieldGrid,
    *,
    tau_start_beats: float = 0.0,
    censor_radius_beats: float = 0.5,
) -> Tensor:
    """构造右删失泊松积分域 `(K_kept, T)` bool：False 表示该线/时刻被屏蔽不计入 NLL。"""
    n_lines = len(result.chart.lines)
    t_bins = grid.t_bins
    mask = torch.ones((n_lines, t_bins), dtype=torch.bool)
    for k in result.driver_only_lines:
        if 0 <= k < n_lines:
            mask[k, :] = False

    if censor_radius_beats > 0.0 and t_bins > 0:
        for k, beats_tuple in result.stripped_censor_beats.items():
            if not 0 <= k < n_lines:
                continue
            for hit_beats in beats_tuple:
                rel = float(hit_beats) - float(tau_start_beats)
                lo = max(0, tau_bin_index(rel - censor_radius_beats))
                hi = min(t_bins - 1, tau_bin_index(rel + censor_radius_beats))
                if lo <= hi:
                    mask[k, lo : hi + 1] = False

    for k, bin_idx in _kept_note_bins(result.chart, t_bins, float(tau_start_beats)):
        if k not in result.driver_only_lines and 0 <= k < n_lines:
            mask[k, bin_idx] = True
    return mask
