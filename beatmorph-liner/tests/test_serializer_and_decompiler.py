"""紧凑 DSL 双向序列化与 Layer 1A 曲线简化反编译测试。"""

from __future__ import annotations

import pytest
from beatmorph_liner.decompiler import DecompileConfig, decompile_working_lines
from beatmorph_liner.hfsm import generate_hfsm_program
from beatmorph_liner.serializer import estimate_dsl_tokens, program_to_text, text_to_program

from beatmorph.core.contracts import (
    EASING_FUNCS,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    BpmPoint,
    ChartMeta,
    EventKeyframe,
    EventLayer,
    JudgeLine,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.field.grid import tau_to_seconds
from beatmorph.io.formats.rpejson.writer import beat_from_tau


def test_dsl_text_roundtrip_is_exact() -> None:
    bpm = [BpmPoint(time_beats=0.0, bpm=140.0)]
    program = generate_hfsm_program(64.0, bpm, difficulty=16.0, seed=3)
    text = program_to_text(program)
    restored = text_to_program(text)
    assert restored == program
    assert estimate_dsl_tokens(text) > 50


def test_decompiler_compresses_baked_linear_curves() -> None:
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    total_beats = 32.0
    n_baked = 96
    out_cubic = EASING_FUNCS[8 - 1]  # InOutCubic = 9, OutCubic = 8

    mx_kfs: list[EventKeyframe] = []
    for i in range(n_baked):
        t0 = 16.0 * (i / n_baked)
        t1 = 16.0 * ((i + 1) / n_baked)
        v0 = -0.5 * RPE_STAGE_HALF_WIDTH + RPE_STAGE_HALF_WIDTH * float(out_cubic(i / n_baked))
        v1 = -0.5 * RPE_STAGE_HALF_WIDTH + RPE_STAGE_HALF_WIDTH * float(
            out_cubic((i + 1) / n_baked),
        )
        mx_kfs.append(
            EventKeyframe(
                start_time=beat_from_tau(t0),
                end_time=beat_from_tau(t1),
                start=v0,
                end=v1,
                easing_type=1,
            ),
        )
    mx_kfs.append(
        EventKeyframe(
            start_time=beat_from_tau(16.0),
            end_time=beat_from_tau(total_beats),
            start=0.5 * RPE_STAGE_HALF_WIDTH,
            end=0.5 * RPE_STAGE_HALF_WIDTH,
            easing_type=1,
        ),
    )

    line = JudgeLine(
        line_id=0,
        name="BakedLine",
        event_layers=[
            EventLayer(
                layer_index=0,
                move_x=mx_kfs,
                move_y=[
                    EventKeyframe(
                        start_time=beat_from_tau(0.0),
                        end_time=beat_from_tau(total_beats),
                        start=-0.5 * RPE_STAGE_HALF_HEIGHT,
                        end=-0.5 * RPE_STAGE_HALF_HEIGHT,
                    ),
                ],
                alpha=[
                    EventKeyframe(
                        start_time=beat_from_tau(0.0),
                        end_time=beat_from_tau(total_beats),
                        start=0.9 * RPE_ALPHA_MAX,
                        end=0.9 * RPE_ALPHA_MAX,
                    ),
                ],
            ),
        ],
    )
    note = PhigrosNote(
        line_id=0,
        t=float(tau_to_seconds(8.0, bpm)),
        position_x=0.0,
        side=Side.FRONT,
        type=NoteType.TAP,
        above_raw=above_from_side(Side.FRONT),
        type_raw=int(NoteType.TAP),
    )
    chart = PhigrosChart(
        meta=ChartMeta(name="baked", difficulty=14.0, chart_time_s=16.0),
        bpm_points=bpm,
        lines=[line],
        notes=[note],
    )

    program, stats = decompile_working_lines(chart, config=DecompileConfig())
    assert stats.n_working_lines == 1
    assert stats.compression_ratio >= 8.0
    assert stats.max_pos_err_rpe < 12.0
    assert stats.max_rot_err_deg == pytest.approx(0.0, abs=1e-4)
    assert len(program.working_lines[0].x_norm) <= 6
