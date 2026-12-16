"""BeatMorph-Liner 正向确定性编译器：ChoreographyProgram -> JudgeLine 列表。

v0.3 新增区间图贪心表演线槽位池化（``reuse_line_slots=True``）：
对不重叠时段的群对称表演线复用同一批 ``JudgeLine`` 槽位，在隐身间隙（``alpha=0``）
无痕重置位姿，将单曲装饰线从数百条压降至并发峰值数量。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from beatmorph.core.contracts import (
    EASING_FUNCS,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    TAU_GRID_DT,
    Beat,
    EventKeyframe,
    EventLayer,
    JudgeLine,
)
from beatmorph.core.logging import get_logger
from beatmorph.io.formats.rpejson.writer import beat_from_tau
from beatmorph_liner.dsl import (
    ChoreographyProgram,
    CyclicGroupMacro,
    GroupMacro,
    LatticeGridMacro,
    PhaseWaveMacro,
    ScalarSegment,
    WorkingLineSpec,
)

logger = get_logger("liner.compiler")

#: (start_beat, end_beat, opacity_scale)
DuckingWindow = tuple[float, float, float]

_FADE_FRACTION: float = 0.25
_MAX_FADE_BEATS: float = 2.0


@dataclass(frozen=True, slots=True)
class _CompiledDecorTracks:
    """单条表演线未做 fill_gaps 前的有限关键帧轨（用于槽位池化复用）。"""

    start_beat: float
    end_beat: float
    name: str
    move_x: list[EventKeyframe]
    move_y: list[EventKeyframe]
    rotate: list[EventKeyframe]
    alpha: list[EventKeyframe]


@dataclass(slots=True)
class _SlotAccum:
    """可复用装饰线槽位累积器。"""

    end_beat: float
    name: str
    move_x: list[EventKeyframe] = field(default_factory=list)
    move_y: list[EventKeyframe] = field(default_factory=list)
    rotate: list[EventKeyframe] = field(default_factory=list)
    alpha: list[EventKeyframe] = field(default_factory=list)


def _segments_to_keyframes(
    segments: Sequence[ScalarSegment],
    *,
    scale: float,
) -> list[EventKeyframe]:
    """将归一化标量段编译为严格单调非重叠的 RPE EventKeyframe 列表。"""
    keyframes: list[EventKeyframe] = []
    last_end_tau = -1.0
    for seg in segments:
        st_tau = max(seg.start_beat, last_end_tau) if last_end_tau >= 0.0 else seg.start_beat
        et_tau = seg.end_beat
        st = beat_from_tau(st_tau)
        et = beat_from_tau(et_tau)
        if et.to_beats() <= st.to_beats():
            if seg.end_beat > seg.start_beat or not keyframes:
                et = beat_from_tau(st.to_beats() + TAU_GRID_DT)
            else:
                continue
        keyframes.append(
            EventKeyframe(
                start_time=st,
                end_time=et,
                start=float(seg.start_val) * scale,
                end=float(seg.end_val) * scale,
                easing_type=int(seg.easing_type),
            ),
        )
        last_end_tau = et.to_beats()
    return keyframes


def compile_working_line(spec: WorkingLineSpec, *, line_id: int) -> JudgeLine:
    """将单条 WorkingLineSpec 编译为 RPE JudgeLine（写入 eventLayers[0]）。"""
    layer0 = EventLayer(
        layer_index=0,
        move_x=_segments_to_keyframes(spec.x_norm, scale=RPE_STAGE_HALF_WIDTH),
        move_y=_segments_to_keyframes(spec.y_norm, scale=RPE_STAGE_HALF_HEIGHT),
        rotate=_segments_to_keyframes(spec.rotate_deg, scale=1.0),
        alpha=_segments_to_keyframes(spec.opacity, scale=RPE_ALPHA_MAX),
        speed=_segments_to_keyframes(spec.speed, scale=1.0),
    )
    return JudgeLine(
        line_id=line_id,
        name=spec.name,
        event_layers=[layer0],
        is_cover=int(spec.is_cover),
    )


def compile_working_lines(program: ChoreographyProgram) -> list[JudgeLine]:
    """编译全部 Layer 1A 工作判定线。"""
    return [
        compile_working_line(spec, line_id=idx) for idx, spec in enumerate(program.working_lines)
    ]


def _sample_grid(start_beat: float, end_beat: float, step_beats: float) -> list[float]:
    if end_beat <= start_beat:
        return [start_beat]
    points: list[float] = []
    n_steps = max(1, math.ceil((end_beat - start_beat) / step_beats))
    for i in range(n_steps):
        t = start_beat + i * step_beats
        if t < end_beat - 1e-6:
            points.append(t)
    points.append(end_beat)
    return points


def _ducking_scale_at(tau: float, ducking_windows: Sequence[DuckingWindow]) -> float:
    scale = 1.0
    for start_b, end_b, factor in ducking_windows:
        if start_b <= tau <= end_b:
            scale = min(scale, max(0.05, min(1.0, float(factor))))
    return scale


def _envelope_alpha(
    tau: float,
    *,
    start_beat: float,
    end_beat: float,
    opacity_peak: float,
    pulse_period_beats: float,
    ducking_windows: Sequence[DuckingWindow],
) -> float:
    if tau <= start_beat + 1e-9 or tau >= end_beat - 1e-9:
        return 0.0
    span = end_beat - start_beat
    fade = min(_MAX_FADE_BEATS, span * _FADE_FRACTION)
    env = 1.0
    if fade > 0.0:
        if tau - start_beat < fade:
            env = (tau - start_beat) / fade
        elif end_beat - tau < fade:
            env = (end_beat - tau) / fade
    pulse = 0.72 + 0.28 * math.cos(2.0 * math.pi * (tau - start_beat) / pulse_period_beats)
    duck = _ducking_scale_at(tau, ducking_windows)
    return max(0.0, min(RPE_ALPHA_MAX, opacity_peak * env * pulse * duck * RPE_ALPHA_MAX))


def _build_sampled_track(
    times: Sequence[float],
    values: Sequence[float],
    *,
    easing_type: int = 1,
) -> list[EventKeyframe]:
    if len(times) < 2:
        return []
    quantized: list[tuple[Beat, float]] = []
    for t, val in zip(times, values, strict=True):
        bt = beat_from_tau(t)
        if not quantized or bt.to_beats() > quantized[-1][0].to_beats():
            quantized.append((bt, float(val)))
        else:
            quantized[-1] = (quantized[-1][0], float(val))
    keyframes: list[EventKeyframe] = []
    for idx in range(len(quantized) - 1):
        st, sv = quantized[idx]
        et, ev = quantized[idx + 1]
        keyframes.append(
            EventKeyframe(
                start_time=st,
                end_time=et,
                start=sv,
                end=ev,
                easing_type=easing_type,
            ),
        )
    return keyframes


def _build_active_alpha_track(
    start_beat: float,
    times: Sequence[float],
    alphas: Sequence[float],
) -> list[EventKeyframe]:
    """构造 [start_beat, end_beat] 活跃区间内首尾严格为 0.0 的透明度轨。"""
    all_vals = list(alphas)
    if all_vals:
        all_vals[-1] = 0.0
    for idx, t in enumerate(times):
        if abs(t - start_beat) < 1e-6:
            all_vals[idx] = 0.0
            break
    return _build_sampled_track(times, all_vals, easing_type=1)


def _eval_ease(easing_type: int, u: float) -> float:
    clamped = max(0.0, min(1.0, u))
    return float(EASING_FUNCS[easing_type - 1](clamped))


def _compile_cyclic_tracks(
    macro: CyclicGroupMacro,
    ducking_windows: Sequence[DuckingWindow],
) -> list[_CompiledDecorTracks]:
    times = _sample_grid(macro.start_beat, macro.end_beat, macro.step_beats)
    span = macro.end_beat - macro.start_beat
    cx = macro.center_x_norm * RPE_STAGE_HALF_WIDTH
    cy = macro.center_y_norm * RPE_STAGE_HALF_HEIGHT
    chiralities: tuple[int, ...] = (1, -1) if macro.mirror_chirality else (1,)
    alphas = [
        _envelope_alpha(
            t,
            start_beat=macro.start_beat,
            end_beat=macro.end_beat,
            opacity_peak=macro.opacity_peak,
            pulse_period_beats=macro.pulse_period_beats,
            ducking_windows=ducking_windows,
        )
        for t in times
    ]
    alpha_kfs = _build_active_alpha_track(macro.start_beat, times, alphas)

    out: list[_CompiledDecorTracks] = []
    for chi in chiralities:
        for j in range(macro.order_m):
            xs: list[float] = []
            ys: list[float] = []
            rots: list[float] = []
            for t in times:
                u = (t - macro.start_beat) / span
                eased = _eval_ease(macro.easing_type, u)
                r_norm = macro.radius_norm_start + (
                    (macro.radius_norm_end - macro.radius_norm_start) * eased
                )
                r_rpe = r_norm * RPE_STAGE_HALF_HEIGHT
                phi_deg = (
                    macro.base_angle_deg
                    + (360.0 * j) / macro.order_m
                    + chi * macro.spin_deg_per_beat * (t - macro.start_beat)
                )
                rad = math.radians(phi_deg)
                xs.append(cx + r_rpe * math.cos(rad))
                ys.append(cy + r_rpe * math.sin(rad))
                rots.append(phi_deg + chi * macro.tangent_offset_deg)
            out.append(
                _CompiledDecorTracks(
                    start_beat=macro.start_beat,
                    end_beat=macro.end_beat,
                    name=f"{macro.name}_{'p' if chi > 0 else 'n'}{j}",
                    move_x=_build_sampled_track(times, xs),
                    move_y=_build_sampled_track(times, ys),
                    rotate=_build_sampled_track(times, rots),
                    alpha=list(alpha_kfs),
                ),
            )
    return out


def _compile_lattice_tracks(
    macro: LatticeGridMacro,
    ducking_windows: Sequence[DuckingWindow],
) -> list[_CompiledDecorTracks]:
    times = _sample_grid(macro.start_beat, macro.end_beat, macro.step_beats)
    alphas = [
        _envelope_alpha(
            t,
            start_beat=macro.start_beat,
            end_beat=macro.end_beat,
            opacity_peak=macro.opacity_peak,
            pulse_period_beats=macro.pulse_period_beats,
            ducking_windows=ducking_windows,
        )
        for t in times
    ]
    alpha_kfs = _build_active_alpha_track(macro.start_beat, times, alphas)
    signs: tuple[int, ...] = (1, -1) if macro.paired_mirror_angle else (1,)

    out: list[_CompiledDecorTracks] = []
    for sign in signs:
        theta_deg = sign * macro.angle_deg
        normal_rad = math.radians(theta_deg + 90.0)
        nx, ny = math.cos(normal_rad), math.sin(normal_rad)
        for idx in range(macro.n_per_family):
            base_offset = (idx - 0.5 * (macro.n_per_family - 1)) * macro.spacing_norm
            xs: list[float] = []
            ys: list[float] = []
            rots: list[float] = []
            for t in times:
                u_rpe = (
                    base_offset + sign * macro.drift_norm_per_beat * (t - macro.start_beat)
                ) * RPE_STAGE_HALF_HEIGHT
                xs.append(u_rpe * nx)
                ys.append(u_rpe * ny)
                rots.append(theta_deg)
            out.append(
                _CompiledDecorTracks(
                    start_beat=macro.start_beat,
                    end_beat=macro.end_beat,
                    name=f"{macro.name}_{'pos' if sign > 0 else 'neg'}{idx}",
                    move_x=_build_sampled_track(times, xs),
                    move_y=_build_sampled_track(times, ys),
                    rotate=_build_sampled_track(times, rots),
                    alpha=list(alpha_kfs),
                ),
            )
    return out


def _compile_wave_tracks(
    macro: PhaseWaveMacro,
    ducking_windows: Sequence[DuckingWindow],
) -> list[_CompiledDecorTracks]:
    times = _sample_grid(macro.start_beat, macro.end_beat, macro.step_beats)
    alphas = [
        _envelope_alpha(
            t,
            start_beat=macro.start_beat,
            end_beat=macro.end_beat,
            opacity_peak=macro.opacity_peak,
            pulse_period_beats=macro.period_beats,
            ducking_windows=ducking_windows,
        )
        for t in times
    ]
    alpha_kfs = _build_active_alpha_track(macro.start_beat, times, alphas)

    out: list[_CompiledDecorTracks] = []
    center_idx = 0.5 * (macro.n_lines - 1)
    for idx in range(macro.n_lines):
        x_norm = ((2.0 * idx) / (macro.n_lines - 1) - 1.0) * macro.x_span_norm
        x_rpe = x_norm * RPE_STAGE_HALF_WIDTH
        phase = abs(idx - center_idx) * macro.phase_step_rad
        xs: list[float] = []
        ys: list[float] = []
        rots: list[float] = []
        for t in times:
            omega = 2.0 * math.pi * (t - macro.start_beat) / macro.period_beats + phase
            y_norm = macro.base_y_norm + macro.amp_y_norm * math.sin(omega)
            xs.append(x_rpe)
            ys.append(y_norm * RPE_STAGE_HALF_HEIGHT)
            rots.append(macro.tilt_amp_deg * math.cos(omega))
        out.append(
            _CompiledDecorTracks(
                start_beat=macro.start_beat,
                end_beat=macro.end_beat,
                name=f"{macro.name}_{idx}",
                move_x=_build_sampled_track(times, xs),
                move_y=_build_sampled_track(times, ys),
                rotate=_build_sampled_track(times, rots),
                alpha=list(alpha_kfs),
            ),
        )
    return out


_MACRO_TRACK_COMPILERS: dict[
    str,
    Callable[..., list[_CompiledDecorTracks]],
] = {
    "cyclic": _compile_cyclic_tracks,
    "lattice": _compile_lattice_tracks,
    "wave": _compile_wave_tracks,
}


def _tracks_to_judge_line(tracks: _CompiledDecorTracks, *, line_id: int) -> JudgeLine:
    alpha_kfs = list(tracks.alpha)
    if tracks.start_beat > TAU_GRID_DT and alpha_kfs:
        lead = EventKeyframe(
            start_time=beat_from_tau(0.0),
            end_time=alpha_kfs[0].start_time,
            start=0.0,
            end=0.0,
        )
        alpha_kfs = [lead, *alpha_kfs]
    layer0 = EventLayer(
        layer_index=0,
        move_x=tracks.move_x,
        move_y=tracks.move_y,
        rotate=tracks.rotate,
        alpha=alpha_kfs,
    )
    return JudgeLine(line_id=line_id, name=tracks.name, event_layers=[layer0], is_cover=0)


def _append_segment_to_slot(slot: _SlotAccum, item: _CompiledDecorTracks) -> None:
    """将后续不重叠表演片段合并入复用槽位，在隐身间隙完成位姿衔接。"""
    for field_name in ("move_x", "move_y", "rotate", "alpha"):
        existing: list[EventKeyframe] = getattr(slot, field_name)
        incoming: list[EventKeyframe] = getattr(item, field_name)
        if not incoming:
            continue
        if not existing:
            existing.extend(incoming)
            continue
        prev_end = existing[-1].end_time
        next_start = incoming[0].start_time
        gap = next_start.to_beats() - prev_end.to_beats()
        if gap > 1.5 * TAU_GRID_DT:
            if field_name == "alpha":
                existing.append(
                    EventKeyframe(
                        start_time=prev_end,
                        end_time=next_start,
                        start=0.0,
                        end=0.0,
                    ),
                )
            else:
                snap_start = beat_from_tau(next_start.to_beats() - TAU_GRID_DT)
                if snap_start.to_beats() > prev_end.to_beats():
                    existing.append(
                        EventKeyframe(
                            start_time=prev_end,
                            end_time=snap_start,
                            start=existing[-1].end,
                            end=existing[-1].end,
                        ),
                    )
                    existing.append(
                        EventKeyframe(
                            start_time=snap_start,
                            end_time=next_start,
                            start=existing[-1].end,
                            end=incoming[0].start,
                        ),
                    )
                else:
                    existing.append(
                        EventKeyframe(
                            start_time=prev_end,
                            end_time=next_start,
                            start=existing[-1].end,
                            end=incoming[0].start,
                        ),
                    )
        existing.extend(incoming)
    slot.end_beat = max(slot.end_beat, item.end_beat)


def compile_group_macro(
    macro: GroupMacro,
    *,
    line_id_start: int,
    ducking_windows: Sequence[DuckingWindow] = (),
) -> list[JudgeLine]:
    """编译单条 Layer 2 群对称宏。"""
    raw_list = _MACRO_TRACK_COMPILERS[macro.kind](macro, ducking_windows)
    return [
        _tracks_to_judge_line(item, line_id=line_id_start + idx)
        for idx, item in enumerate(raw_list)
    ]


def compile_group_macros(
    program: ChoreographyProgram,
    *,
    line_id_offset: int = 0,
    ducking_windows: Sequence[DuckingWindow] = (),
    reuse_line_slots: bool = True,
) -> list[JudgeLine]:
    """编译程序中全部 Layer 2 群对称表演线（默认开启槽位池化复用）。"""
    raw_items: list[_CompiledDecorTracks] = []
    for macro in program.group_macros:
        raw_items.extend(_MACRO_TRACK_COMPILERS[macro.kind](macro, ducking_windows))

    if not reuse_line_slots:
        return [
            _tracks_to_judge_line(item, line_id=line_id_offset + idx)
            for idx, item in enumerate(raw_items)
        ]

    ordered = sorted(enumerate(raw_items), key=lambda pair: (pair[1].start_beat, pair[0]))
    slots: list[_SlotAccum] = []
    for _, item in ordered:
        target_slot: _SlotAccum | None = None
        for slot in slots:
            if slot.end_beat <= item.start_beat + 1e-6:
                target_slot = slot
                break
        if target_slot is None:
            new_slot = _SlotAccum(end_beat=item.end_beat, name=f"DecorPool_{len(slots)}")
            _append_segment_to_slot(new_slot, item)
            slots.append(new_slot)
        else:
            _append_segment_to_slot(target_slot, item)

    lines = [
        JudgeLine(
            line_id=line_id_offset + idx,
            name=slot.name,
            event_layers=[
                EventLayer(
                    layer_index=0,
                    move_x=slot.move_x,
                    move_y=slot.move_y,
                    rotate=slot.rotate,
                    alpha=slot.alpha,
                ),
            ],
            is_cover=0,
        )
        for idx, slot in enumerate(slots)
    ]
    logger.debug(
        "compiled_group_macros",
        extra={
            "n_macros": len(program.group_macros),
            "raw_decor_lines": len(raw_items),
            "pooled_decor_lines": len(lines),
        },
    )
    return lines


__all__ = [
    "DuckingWindow",
    "compile_group_macro",
    "compile_group_macros",
    "compile_working_line",
    "compile_working_lines",
]
