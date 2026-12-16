"""空间对称群检测器（compiler -> symmetry 闭环与反假阳性护栏）测试。"""

from __future__ import annotations

import random

from beatmorph_liner.compiler import compile_group_macro, compile_working_lines
from beatmorph_liner.dsl import (
    ChoreographyProgram,
    CyclicGroupMacro,
    LatticeGridMacro,
    PhaseWaveMacro,
    ScalarSegment,
    WorkingLineSpec,
)
from beatmorph_liner.symmetry import analyze_chart_symmetry

from beatmorph.core.contracts import (
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    BpmPoint,
    ChartMeta,
    ChartSource,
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


def _base_working_chart(*, total_beats: float = 24.0) -> PhigrosChart:
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    spec = WorkingLineSpec(
        slot_id=0,
        x_norm=(ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=0.0, end_val=0.0),),
        y_norm=(ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=-0.5, end_val=-0.5),),
        rotate_deg=(
            ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=0.0, end_val=0.0),
        ),
        opacity=(ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=0.9, end_val=0.9),),
        speed=(ScalarSegment(start_beat=0.0, end_beat=total_beats, start_val=10.0, end_val=10.0),),
    )
    work_lines = compile_working_lines(
        ChoreographyProgram(total_beats=total_beats, working_lines=(spec,)),
    )
    note = PhigrosNote(
        line_id=0,
        t=float(tau_to_seconds(max(4.0, total_beats - 4.0), bpm)),
        position_x=0.0,
        side=Side.FRONT,
        type=NoteType.TAP,
        above_raw=above_from_side(Side.FRONT),
        type_raw=int(NoteType.TAP),
    )
    return PhigrosChart(
        meta=ChartMeta(
            name="sym_test",
            level_text="Lv.14",
            difficulty=14.0,
            chart_time_s=float(tau_to_seconds(total_beats, bpm)),
        ),
        source=ChartSource(chart_id=1),
        bpm_points=bpm,
        lines=work_lines,
        notes=[note],
    )


def test_symmetry_detector_recognizes_cyclic_and_lattice_groups() -> None:
    base = _base_working_chart()
    cyclic = compile_group_macro(
        CyclicGroupMacro(
            order_m=6,
            mirror_chirality=False,
            start_beat=2.0,
            end_beat=22.0,
            radius_norm_start=0.5,
            radius_norm_end=0.6,
            spin_deg_per_beat=10.0,
            opacity_peak=0.8,
        ),
        line_id_start=1,
    )
    lattice = compile_group_macro(
        LatticeGridMacro(
            n_per_family=4,
            paired_mirror_angle=True,
            start_beat=2.0,
            end_beat=22.0,
            angle_deg=30.0,
            opacity_peak=0.8,
        ),
        line_id_start=1 + len(cyclic),
    )
    chart = base.model_copy(update={"lines": [*base.lines, *cyclic, *lattice]})
    report = analyze_chart_symmetry(chart)

    assert report.working_lines == 1
    assert report.decor_lines == 6 + 8
    assert report.decor_rotational_orbit_lines >= 6
    assert report.decor_lattice_lines >= 8
    assert report.decor_grouped_any_lines == report.decor_lines
    assert report.decor_ungrouped_lines == 0


def test_symmetry_detector_recognizes_phase_wave_and_local_window() -> None:
    base = _base_working_chart()
    wave = compile_group_macro(
        PhaseWaveMacro(
            n_lines=7,
            start_beat=4.0,
            end_beat=22.0,
            amp_y_norm=0.30,
            tilt_amp_deg=18.0,
            period_beats=4.0,
            phase_step_rad=0.6,
            opacity_peak=0.8,
            step_beats=0.5,
        ),
        line_id_start=1,
    )
    chart = base.model_copy(update={"lines": [*base.lines, *wave]})
    report = analyze_chart_symmetry(chart)
    assert report.decor_lines == 7
    assert report.decor_phase_wave_lines == 7
    assert report.decor_windowed_grouped_lines == 7


def test_symmetry_rejects_random_unstructured_linear_decor() -> None:
    total_beats = 64.0
    base = _base_working_chart(total_beats=total_beats)
    b0 = beat_from_tau(0.0)
    b1 = beat_from_tau(total_beats)

    rates: list[float] = []
    for seed in range(10):
        rng = random.Random(seed + 100)
        rand_lines: list[JudgeLine] = []
        for idx in range(6):
            rand_lines.append(
                JudgeLine(
                    line_id=1 + idx,
                    name=f"Rand{idx}",
                    is_cover=0,
                    event_layers=[
                        EventLayer(
                            layer_index=0,
                            move_x=[
                                EventKeyframe(
                                    start_time=b0,
                                    end_time=b1,
                                    start=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_WIDTH,
                                    end=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_WIDTH,
                                ),
                            ],
                            move_y=[
                                EventKeyframe(
                                    start_time=b0,
                                    end_time=b1,
                                    start=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_HEIGHT,
                                    end=rng.uniform(-0.6, 0.6) * RPE_STAGE_HALF_HEIGHT,
                                ),
                            ],
                            rotate=[
                                EventKeyframe(
                                    start_time=b0,
                                    end_time=b1,
                                    start=rng.uniform(-160.0, 160.0),
                                    end=rng.uniform(-160.0, 160.0),
                                ),
                            ],
                            alpha=[
                                EventKeyframe(start_time=b0, end_time=b1, start=165.0, end=120.0),
                            ],
                        ),
                    ],
                ),
            )
        chart = base.model_copy(update={"lines": [*base.lines, *rand_lines]})
        rep = analyze_chart_symmetry(chart)
        rates.append(rep.decor_windowed_grouped_lines / float(rep.decor_lines))

    assert (sum(rates) / float(len(rates))) < 0.05


def test_symmetry_immune_to_inflated_meta_chart_time() -> None:
    base = _base_working_chart(total_beats=24.0)
    cyclic = compile_group_macro(
        CyclicGroupMacro(
            order_m=6,
            mirror_chirality=False,
            start_beat=2.0,
            end_beat=22.0,
            radius_norm_start=0.5,
            radius_norm_end=0.6,
            spin_deg_per_beat=10.0,
            opacity_peak=0.8,
        ),
        line_id_start=1,
    )
    inflated = base.model_copy(
        update={
            "lines": [*base.lines, *cyclic],
            "meta": base.meta.model_copy(update={"chart_time_s": 300000.0}),
        },
    )
    rep = analyze_chart_symmetry(inflated)
    assert rep.decor_lines == 6
    assert rep.decor_rotational_orbit_lines >= 6
    assert rep.decor_windowed_grouped_lines == 6
