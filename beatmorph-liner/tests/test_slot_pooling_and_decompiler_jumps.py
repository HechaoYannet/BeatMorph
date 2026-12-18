"""槽位池化（Interval-Graph Slot Pooling）与反编译跳跃切分单元测试。"""

from __future__ import annotations

import numpy as np
from beatmorph_liner.compiler import compile_group_macros
from beatmorph_liner.decompiler import DecompileConfig, decompile_working_lines
from beatmorph_liner.dsl import ChoreographyProgram, CyclicGroupMacro, WorkingLineSpec

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    Beat,
    BpmPoint,
    ChartFormat,
    ChartMeta,
    ChartSource,
    EventKeyframe,
    EventLayer,
    JudgeLine,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
)
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import tau_to_seconds
from beatmorph.io.formats.rpejson.writer import beat_from_tau


def _bpm() -> tuple[BpmPoint, ...]:
    return (BpmPoint(time_beats=0.0, bpm=120.0),)


def test_group_macro_slot_pooling_preserves_visible_poses() -> None:
    bpm = _bpm()
    prog = ChoreographyProgram(
        total_beats=24.0,
        working_lines=(WorkingLineSpec(slot_id=0),),
        group_macros=(
            CyclicGroupMacro(
                name="intro_ring",
                start_beat=2.0,
                end_beat=10.0,
                order_m=4,
                radius_norm_start=0.45,
                radius_norm_end=0.55,
                opacity_peak=0.65,
            ),
            CyclicGroupMacro(
                name="drop_ring",
                start_beat=14.0,
                end_beat=22.0,
                order_m=4,
                radius_norm_start=0.55,
                radius_norm_end=0.70,
                opacity_peak=0.80,
            ),
        ),
    )

    unpooled = compile_group_macros(prog, reuse_line_slots=False)
    pooled = compile_group_macros(prog, reuse_line_slots=True)
    assert len(unpooled) == 8
    assert len(pooled) == 4

    taus = np.array([3.5, 6.0, 12.0, 16.0, 20.5], dtype=np.float64)
    chart_unpooled = PhigrosChart(
        source=ChartSource(chart_id=1, format=ChartFormat.RPE),
        meta=ChartMeta(),
        bpm_points=bpm,
        lines=tuple(unpooled),
    )
    chart_pooled = PhigrosChart(
        source=ChartSource(chart_id=2, format=ChartFormat.RPE),
        meta=ChartMeta(),
        bpm_points=bpm,
        lines=tuple(pooled),
    )
    w_unpooled = sample_world_tracks(chart_unpooled, taus)
    w_pooled = sample_world_tracks(chart_pooled, taus)

    for ti in range(len(taus)):
        vis_u = sorted(
            (round(float(w_unpooled[k, ti, 0]), 2), round(float(w_unpooled[k, ti, 1]), 2))
            for k in range(w_unpooled.shape[0])
            if float(w_unpooled[k, ti, 3]) > 1.0
        )
        vis_p = sorted(
            (round(float(w_pooled[k, ti, 0]), 2), round(float(w_pooled[k, ti, 1]), 2))
            for k in range(w_pooled.shape[0])
            if float(w_pooled[k, ti, 3]) > 1.0
        )
        assert vis_u == vis_p


def test_decompiler_splits_step_jump_discontinuity() -> None:
    bpm = _bpm()
    y_lo = -0.35 * RPE_STAGE_HALF_HEIGHT
    y_hi = 0.45 * RPE_STAGE_HALF_HEIGHT
    jump_events = [
        EventKeyframe(
            start_time=beat_from_tau(0.0),
            end_time=beat_from_tau(16.0),
            start=y_lo,
            end=y_lo,
            easing_type=1,
        ),
        EventKeyframe(
            start_time=beat_from_tau(16.0),
            end_time=Beat(i=16, n=1, d=48),
            start=y_lo,
            end=y_hi,
            easing_type=1,
        ),
        EventKeyframe(
            start_time=Beat(i=16, n=1, d=48),
            end_time=beat_from_tau(32.0),
            start=y_hi,
            end=y_hi,
            easing_type=1,
        ),
    ]
    line = JudgeLine(
        line_id=0,
        event_layers=[
            EventLayer(
                move_x=[
                    EventKeyframe(
                        start_time=beat_from_tau(0.0),
                        end_time=beat_from_tau(32.0),
                        start=0.0,
                        end=0.0,
                        easing_type=1,
                    ),
                ],
                move_y=jump_events,
                alpha=[
                    EventKeyframe(
                        start_time=beat_from_tau(0.0),
                        end_time=beat_from_tau(32.0),
                        start=RPE_ALPHA_MAX,
                        end=RPE_ALPHA_MAX,
                        easing_type=1,
                    ),
                ],
                speed=[
                    EventKeyframe(
                        start_time=beat_from_tau(0.0),
                        end_time=beat_from_tau(32.0),
                        start=10.0,
                        end=10.0,
                        easing_type=1,
                    ),
                ],
            ),
        ],
    )
    notes = tuple(
        PhigrosNote(
            line_id=0,
            t=float(tau_to_seconds(float(b), bpm)),
            type=NoteType.TAP,
            side=Side.FRONT,
            position_x=0.0,
        )
        for b in range(2, 30, 2)
    )
    chart = PhigrosChart(
        source=ChartSource(chart_id=3, format=ChartFormat.RPE),
        meta=ChartMeta(chart_time_s=float(tau_to_seconds(32.0, bpm))),
        bpm_points=bpm,
        lines=(line,),
        notes=notes,
    )
    program, stats = decompile_working_lines(chart, config=DecompileConfig())
    assert stats.n_working_lines == 1
    assert stats.max_pos_err_rpe < 15.0
    assert len(program.working_lines[0].y_norm) >= 2
