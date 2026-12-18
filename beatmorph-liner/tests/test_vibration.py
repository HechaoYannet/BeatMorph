"""Layer 1B 音符微振动（零基线漂移与双层分离）测试。"""

from __future__ import annotations

import pytest
from beatmorph_liner.compiler import compile_working_lines
from beatmorph_liner.dsl import ChoreographyProgram, ScalarSegment, WorkingLineSpec
from beatmorph_liner.vibration import VibrationConfig, synthesize_micro_vibration

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    BpmPoint,
    ChartMeta,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.field.grid import tau_to_seconds


def test_vibration_zero_drift_and_layer0_preserved() -> None:
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    spec = WorkingLineSpec(
        slot_id=0,
        x_norm=(ScalarSegment(start_beat=0.0, end_beat=32.0, start_val=0.0, end_val=0.0),),
        y_norm=(ScalarSegment(start_beat=0.0, end_beat=32.0, start_val=-0.5, end_val=-0.5),),
        rotate_deg=(ScalarSegment(start_beat=0.0, end_beat=32.0, start_val=0.0, end_val=0.0),),
        opacity=(ScalarSegment(start_beat=0.0, end_beat=32.0, start_val=0.9, end_val=0.9),),
        speed=(ScalarSegment(start_beat=0.0, end_beat=32.0, start_val=1.0, end_val=1.0),),
    )
    program = ChoreographyProgram(total_beats=32.0, working_lines=(spec,))
    lines = compile_working_lines(program)
    layer0_before = lines[0].event_layers[0]

    # 第 10 拍触发长空载出音预警；第 16 拍同拍双押 + 第 20 拍 Flick 触发法向冲击回弹
    notes = [
        PhigrosNote(
            line_id=0,
            t=float(tau_to_seconds(10.0, bpm)),
            position_x=-100.0,
            side=Side.FRONT,
            type=NoteType.TAP,
            above_raw=above_from_side(Side.FRONT),
            type_raw=int(NoteType.TAP),
        ),
        PhigrosNote(
            line_id=0,
            t=float(tau_to_seconds(16.0, bpm)),
            position_x=-120.0,
            side=Side.FRONT,
            type=NoteType.TAP,
            above_raw=above_from_side(Side.FRONT),
            type_raw=int(NoteType.TAP),
        ),
        PhigrosNote(
            line_id=0,
            t=float(tau_to_seconds(16.0, bpm)),
            position_x=120.0,
            side=Side.FRONT,
            type=NoteType.TAP,
            above_raw=above_from_side(Side.FRONT),
            type_raw=int(NoteType.TAP),
        ),
        PhigrosNote(
            line_id=0,
            t=float(tau_to_seconds(20.0, bpm)),
            position_x=0.0,
            side=Side.FRONT,
            type=NoteType.FLICK,
            above_raw=above_from_side(Side.FRONT),
            type_raw=int(NoteType.FLICK),
        ),
    ]
    chart = PhigrosChart(
        meta=ChartMeta(name="vib_test", level_text="Lv.14", difficulty=14.0, chart_time_s=16.0),
        bpm_points=bpm,
        lines=lines,
        notes=notes,
    )

    out = synthesize_micro_vibration(chart, working_line_count=1, config=VibrationConfig())
    line_out = out.lines[0]
    assert len(line_out.event_layers) == 2
    assert line_out.event_layers[0] == layer0_before

    # 预警微颤：第 10 拍前 [8.0, 10.0] 存在非零旋转，但第 10.0 拍及之后归零
    pose_tele = line_out.pose_at(8.5, out)
    assert abs(pose_tele.rotate_deg) > 1.0
    assert line_out.pose_at(10.0, out).rotate_deg == pytest.approx(0.0, abs=1e-6)

    # 冲击回弹：第 16.0 + 0.125 拍向 -Y 方向下沉回弹，第 16.5 拍后严格归零
    base_y = lines[0].pose_at(16.0, chart).y
    pose_recoil = line_out.pose_at(16.125, out)
    assert pose_recoil.y < base_y - 5.0
    assert line_out.pose_at(16.5, out).y == pytest.approx(base_y, abs=1e-5)

    # 曲末超大拍数（验证 fill_gaps 未锁死残余偏置）以及 alpha 不受损
    pose_far = line_out.pose_at(500.0, out)
    assert pose_far.x == pytest.approx(0.0, abs=1e-5)
    assert pose_far.y == pytest.approx(base_y, abs=1e-5)
    assert pose_far.rotate_deg == pytest.approx(0.0, abs=1e-5)
    assert line_out.self_alpha_raw_at(16.0) == pytest.approx(0.9 * RPE_ALPHA_MAX, abs=1e-5)
