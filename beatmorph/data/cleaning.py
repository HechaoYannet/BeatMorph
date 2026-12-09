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
from dataclasses import dataclass, field

import torch
from torch import Tensor

from beatmorph.core.contracts import (
    RPE_SPEED_UNIT_RPE_Y_PER_SEC,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    JudgeLine,
    LinePose,
    PhigrosChart,
    PhigrosNote,
)
from beatmorph.decoder.events import note_is_scorable
from beatmorph.field.grid import FieldGrid, seconds_to_tau, tau_bin_index

__all__ = [
    "CleanChartResult",
    "build_valid_domain_mask",
    "clean_chart_for_training",
]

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


def clean_chart_for_training(chart: PhigrosChart) -> CleanChartResult:
    """按 RFC-0041 L2/L3 清洗整张谱面：剥离表演元素、裁剪装饰孤线并记录右删失区间。

    Raises:
        ValueError: 清洗后整张谱面没有剩余可玩音符（调用方据此跳过该谱，不喂空谱）。
    """
    kept_raw: list[PhigrosNote] = []
    stripped_events: list[tuple[int, float, str]] = []
    reason_counts: dict[str, int] = {}

    for note in chart.notes:
        hit_beats = float(seconds_to_tau(note.t, chart.bpm_points))
        reason = _tier_a_strip_reason(chart, note)
        if reason is None:
            reason = _tier_b_strip_reason(chart, note, hit_beats)
        if reason is None:
            kept_raw.append(note)
        else:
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
        if reason == "fake" or orig_line_id not in remap:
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
    )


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
