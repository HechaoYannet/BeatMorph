"""DSL 与确定性编译器的几何对称不变量测试。"""

from __future__ import annotations

import math

import pytest
from beatmorph_liner.compiler import compile_group_macro, compile_working_lines
from beatmorph_liner.dsl import (
    ChoreographyProgram,
    CyclicGroupMacro,
    LatticeGridMacro,
    PhaseWaveMacro,
    ScalarSegment,
    WorkingLineSpec,
)

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    BpmPoint,
    ChartMeta,
    JudgeLine,
    PhigrosChart,
)


def _dummy_chart(lines: list[JudgeLine]) -> PhigrosChart:
    return PhigrosChart(
        meta=ChartMeta(name="test", level_text="Lv.14", difficulty=14.0, chart_time_s=20.0),
        bpm_points=[BpmPoint(time_beats=0.0, bpm=120.0)],
        lines=lines,
        notes=[],
    )


def test_working_line_scales_match_contracts() -> None:
    spec = WorkingLineSpec(
        slot_id=0,
        x_norm=(ScalarSegment(start_beat=0.0, end_beat=4.0, start_val=-0.5, end_val=0.5),),
        y_norm=(ScalarSegment(start_beat=0.0, end_beat=4.0, start_val=-0.5, end_val=-0.5),),
        rotate_deg=(ScalarSegment(start_beat=0.0, end_beat=4.0, start_val=0.0, end_val=90.0),),
        opacity=(ScalarSegment(start_beat=0.0, end_beat=4.0, start_val=0.8, end_val=0.8),),
        speed=(ScalarSegment(start_beat=0.0, end_beat=4.0, start_val=1.2, end_val=1.2),),
    )
    program = ChoreographyProgram(total_beats=4.0, working_lines=(spec,))
    lines = compile_working_lines(program)
    assert len(lines) == 1
    chart = _dummy_chart(lines)
    pose_mid = lines[0].pose_at(2.0, chart)
    assert pose_mid.x == pytest.approx(0.0, abs=1e-5)
    assert pose_mid.y == pytest.approx(-0.5 * RPE_STAGE_HALF_HEIGHT, abs=1e-5)
    assert pose_mid.rotate_deg == pytest.approx(45.0, abs=1e-5)
    assert lines[0].self_alpha_raw_at(2.0) == pytest.approx(0.8 * RPE_ALPHA_MAX, abs=1e-5)

    pose_end = lines[0].pose_at(4.0, chart)
    assert pose_end.x == pytest.approx(0.5 * RPE_STAGE_HALF_WIDTH, abs=1e-5)
    assert pose_end.rotate_deg == pytest.approx(90.0, abs=1e-5)


def test_cyclic_group_macro_exact_dihedral_symmetry() -> None:
    macro = CyclicGroupMacro(
        order_m=6,
        mirror_chirality=True,
        start_beat=4.0,
        end_beat=20.0,
        center_x_norm=0.1,
        center_y_norm=-0.1,
        radius_norm_start=0.4,
        radius_norm_end=0.8,
        spin_deg_per_beat=15.0,
        opacity_peak=0.7,
        step_beats=1.0,
    )
    lines = compile_group_macro(macro, line_id_start=0)
    assert len(lines) == 12
    assert all(line.is_cover == 0 for line in lines)

    chart = _dummy_chart(lines)
    cx_expected = 0.1 * RPE_STAGE_HALF_WIDTH
    cy_expected = -0.1 * RPE_STAGE_HALF_HEIGHT

    # 区间外必须完全隐身
    for line in lines:
        assert line.self_alpha_raw_at(1.0) == pytest.approx(0.0, abs=1e-6)
        assert line.self_alpha_raw_at(25.0) == pytest.approx(0.0, abs=1e-6)

    # 区间内任意采样时刻：质心精确重合、半径严格相等、正反手性各构成严格正六边形
    for tau in (6.0, 10.0, 15.0):
        poses = [line.pose_at(tau, chart) for line in lines]
        mean_x = sum(p.x for p in poses) / len(poses)
        mean_y = sum(p.y for p in poses) / len(poses)
        assert mean_x == pytest.approx(cx_expected, abs=1e-4)
        assert mean_y == pytest.approx(cy_expected, abs=1e-4)

        radii = [math.hypot(p.x - cx_expected, p.y - cy_expected) for p in poses]
        assert max(radii) - min(radii) < 1e-4

        pos_angles = sorted(
            math.degrees(math.atan2(p.y - cy_expected, p.x - cx_expected)) % 360.0
            for p in poses[:6]
        )
        diffs = [(pos_angles[(idx + 1) % 6] - pos_angles[idx]) % 360.0 for idx in range(6)]
        for diff in diffs:
            assert diff == pytest.approx(60.0, abs=1e-3)


def test_lattice_and_wave_macros_stay_bounded_and_invisible_outside() -> None:
    lattice = LatticeGridMacro(
        n_per_family=5,
        paired_mirror_angle=True,
        start_beat=2.0,
        end_beat=14.0,
        angle_deg=30.0,
    )
    lat_lines = compile_group_macro(lattice, line_id_start=0)
    assert len(lat_lines) == 10
    chart_lat = _dummy_chart(lat_lines)
    rots = {round(line.pose_at(8.0, chart_lat).rotate_deg, 3) for line in lat_lines}
    assert rots == {-30.0, 30.0}
    for line in lat_lines:
        assert line.self_alpha_raw_at(0.5) == pytest.approx(0.0, abs=1e-6)
        assert line.self_alpha_raw_at(20.0) == pytest.approx(0.0, abs=1e-6)

    wave = PhaseWaveMacro(n_lines=7, start_beat=8.0, end_beat=24.0)
    wave_lines = compile_group_macro(wave, line_id_start=0)
    assert len(wave_lines) == 7
    chart_wave = _dummy_chart(wave_lines)
    # 两端对称位置的线在相同拍时刻 y 坐标与倾角对称相等
    p_left = wave_lines[0].pose_at(14.0, chart_wave)
    p_right = wave_lines[-1].pose_at(14.0, chart_wave)
    assert p_left.x == pytest.approx(-p_right.x, abs=1e-4)
    assert p_left.y == pytest.approx(p_right.y, abs=1e-4)
    assert p_left.rotate_deg == pytest.approx(p_right.rotate_deg, abs=1e-4)
