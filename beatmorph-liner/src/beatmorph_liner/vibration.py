"""Layer 1B：音符触发的零漂移物理微振动合成器。

在 Stage 1 解码出离散 Note 之后运行：
1. 重拍/多押/Flick 触发沿音符入射法向的瞬间冲击回弹（写入 ``move_x`` / ``move_y``）；
2. 长空载后即将出音前触发短暂旋转预警微颤（写入 ``rotate``）。

全部事件写入 ``eventLayers[1]``，利用 RPE 跨层线性求和功能与 ``eventLayers[0]`` 解耦，
且严格保证每个脉冲末尾关键帧 ``end == 0.0``，杜绝 ``fill_gaps`` 造成的基线永久漂移。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from beatmorph.core.contracts import (
    RPE_MAX_EVENT_LAYERS,
    RPE_STAGE_HALF_HEIGHT,
    SUBDIVISIONS_PER_BEAT,
    EventKeyframe,
    EventLayer,
    JudgeLine,
    NoteType,
    PhigrosChart,
    PhigrosNote,
)
from beatmorph.core.logging import get_logger
from beatmorph.decoder.events import note_is_scorable
from beatmorph.field.grid import seconds_to_tau
from beatmorph.io.formats.rpejson.writer import beat_from_tau

logger = get_logger("liner.vibration")

_EASING_OUT_QUAD: int = 4
_EASING_IN_OUT_SINE: int = 6


@dataclass(frozen=True, slots=True)
class VibrationConfig:
    """Layer 1B 物理微振动参数。"""

    recoil_amp_norm: float = 0.035
    recoil_duration_beats: float = 0.5
    recoil_cooldown_beats: float = 0.75
    fallback_single_gap_beats: float = 2.0
    telegraph_idle_beats: float = 8.0
    telegraph_lead_beats: float = 2.0
    telegraph_angle_deg: float = 2.5


def _group_notes_by_beat(
    notes: list[tuple[float, PhigrosNote]],
) -> list[tuple[float, list[PhigrosNote]]]:
    """按 1/SUBDIVISIONS_PER_BEAT 量化拍分组同一时刻的多押音符。"""
    buckets: dict[int, list[tuple[float, PhigrosNote]]] = {}
    for tau, note in notes:
        tick = round(tau * SUBDIVISIONS_PER_BEAT)
        buckets.setdefault(tick, []).append((tau, note))
    groups: list[tuple[float, list[PhigrosNote]]] = []
    for tick in sorted(buckets):
        items = buckets[tick]
        avg_tau = sum(t for t, _ in items) / len(items)
        groups.append((avg_tau, [n for _, n in items]))
    return groups


def _append_telegraph_pulses(
    line: JudgeLine,
    groups: list[tuple[float, list[PhigrosNote]]],
    cfg: VibrationConfig,
) -> list[EventKeyframe]:
    """为长空载之后出现的首个音符添加出音前角度预警微颤（末尾严格归零）。"""
    rotate_kfs: list[EventKeyframe] = []
    last_end_beat = -1.0
    prev_note_beat = 0.0
    for idx, (tau_target, _group) in enumerate(groups):
        gap = tau_target - prev_note_beat
        prev_note_beat = tau_target
        is_long_idle = gap >= cfg.telegraph_idle_beats and (
            idx > 0 or tau_target >= cfg.telegraph_idle_beats
        )
        if not is_long_idle:
            continue
        start_tau = max(0.0, tau_target - cfg.telegraph_lead_beats)
        if start_tau < last_end_beat or tau_target <= start_tau:
            continue
        if line.self_alpha_raw_at(start_tau) <= 0.0 or line.self_alpha_raw_at(tau_target) <= 0.0:
            continue
        span = tau_target - start_tau
        times = [beat_from_tau(start_tau + span * frac) for frac in (0.0, 0.25, 0.5, 0.75, 1.0)]
        if any(times[k + 1].to_beats() <= times[k].to_beats() for k in range(4)):
            continue
        amp = float(cfg.telegraph_angle_deg)
        vals = (0.0, amp, -amp, 0.5 * amp, 0.0)
        for k in range(4):
            rotate_kfs.append(
                EventKeyframe(
                    start_time=times[k],
                    end_time=times[k + 1],
                    start=vals[k],
                    end=vals[k + 1],
                    easing_type=_EASING_IN_OUT_SINE,
                ),
            )
        last_end_beat = times[-1].to_beats()
    return rotate_kfs


def _append_recoil_pulses(
    chart: PhigrosChart,
    line: JudgeLine,
    groups: list[tuple[float, list[PhigrosNote]]],
    cfg: VibrationConfig,
) -> tuple[list[EventKeyframe], list[EventKeyframe]]:
    """为多押/Flick（或稀疏重拍音符）添加沿线法向的瞬间冲击回弹（末尾严格归零）。"""
    has_accent = any(
        len(grp) >= 2 or any(n.type is NoteType.FLICK for n in grp) for _, grp in groups
    )
    move_x_kfs: list[EventKeyframe] = []
    move_y_kfs: list[EventKeyframe] = []
    last_trigger_tau = -1e9
    last_end_beat = -1.0
    amp_rpe = float(cfg.recoil_amp_norm) * RPE_STAGE_HALF_HEIGHT

    for tau_hit, group in groups:
        is_accent = len(group) >= 2 or any(n.type is NoteType.FLICK for n in group)
        is_fallback = (not has_accent) and (
            tau_hit - last_trigger_tau >= cfg.fallback_single_gap_beats
        )
        if not (is_accent or is_fallback):
            continue
        if tau_hit < last_end_beat or (tau_hit - last_trigger_tau) < cfg.recoil_cooldown_beats:
            continue
        if line.self_alpha_raw_at(tau_hit) <= 0.0:
            continue

        dur = float(cfg.recoil_duration_beats)
        b0 = beat_from_tau(tau_hit)
        b1 = beat_from_tau(tau_hit + 0.25 * dur)
        b2 = beat_from_tau(tau_hit + dur)
        if b1.to_beats() <= b0.to_beats() or b2.to_beats() <= b1.to_beats():
            continue

        pose = line.pose_at(tau_hit, chart)
        rad = math.radians(pose.rotate_deg)
        # 局部 +Y（FRONT）对应舞台系 (-sin θ, cos θ)；受击回弹方向与其相反
        push_sign = -float(int(group[0].side))
        peak_dx = push_sign * (-math.sin(rad)) * amp_rpe
        peak_dy = push_sign * math.cos(rad) * amp_rpe

        move_x_kfs.extend(
            [
                EventKeyframe(
                    start_time=b0,
                    end_time=b1,
                    start=0.0,
                    end=peak_dx,
                    easing_type=_EASING_OUT_QUAD,
                ),
                EventKeyframe(
                    start_time=b1,
                    end_time=b2,
                    start=peak_dx,
                    end=0.0,
                    easing_type=_EASING_IN_OUT_SINE,
                ),
            ],
        )
        move_y_kfs.extend(
            [
                EventKeyframe(
                    start_time=b0,
                    end_time=b1,
                    start=0.0,
                    end=peak_dy,
                    easing_type=_EASING_OUT_QUAD,
                ),
                EventKeyframe(
                    start_time=b1,
                    end_time=b2,
                    start=peak_dy,
                    end=0.0,
                    easing_type=_EASING_IN_OUT_SINE,
                ),
            ],
        )
        last_trigger_tau = tau_hit
        last_end_beat = b2.to_beats()

    return move_x_kfs, move_y_kfs


def synthesize_micro_vibration(
    chart: PhigrosChart,
    *,
    working_line_count: int | None = None,
    config: VibrationConfig | None = None,
) -> PhigrosChart:
    """为工作判定线注入 Layer 1B 音符微振动（仅追加 eventLayers[1]，不改动第 0 层）。"""
    cfg = config if config is not None else VibrationConfig()
    limit = (
        len(chart.lines)
        if working_line_count is None
        else min(working_line_count, len(chart.lines))
    )
    notes_by_line: dict[int, list[tuple[float, PhigrosNote]]] = {}
    for note in chart.notes:
        if not note_is_scorable(chart, note):
            continue
        lid = int(note.line_id)
        if 0 <= lid < limit:
            tau = float(seconds_to_tau(float(note.t), chart.bpm_points))
            notes_by_line.setdefault(lid, []).append((tau, note))

    new_lines: list[JudgeLine] = []
    injected_count = 0
    for idx, line in enumerate(chart.lines):
        if (
            idx >= limit
            or idx not in notes_by_line
            or len(line.event_layers) >= RPE_MAX_EVENT_LAYERS
        ):
            new_lines.append(line)
            continue
        groups = _group_notes_by_beat(notes_by_line[idx])
        rot_kfs = _append_telegraph_pulses(line, groups, cfg)
        mx_kfs, my_kfs = _append_recoil_pulses(chart, line, groups, cfg)
        if not (rot_kfs or mx_kfs or my_kfs):
            new_lines.append(line)
            continue
        vib_layer = EventLayer(
            layer_index=len(line.event_layers),
            move_x=mx_kfs,
            move_y=my_kfs,
            rotate=rot_kfs,
        )
        new_lines.append(
            line.model_copy(update={"event_layers": [*line.event_layers, vib_layer]}),
        )
        injected_count += 1

    logger.debug(
        "synthesized_micro_vibration",
        extra={"working_lines": limit, "lines_with_vibration": injected_count},
    )
    return chart.model_copy(update={"lines": new_lines})


__all__ = [
    "VibrationConfig",
    "synthesize_micro_vibration",
]
