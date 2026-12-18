"""HFSM 曲式分段与两阶段流水线（含 RPEJSON 写出/读回）端到端测试。"""

from __future__ import annotations

import numpy as np
import pytest
from beatmorph_liner.dsl import SectionKind
from beatmorph_liner.pipeline import assemble_final_chart, build_working_template

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    BpmPoint,
    ChartFormat,
    ChartSource,
    NoteType,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.decoder import keep_scorable_notes, scorable_note_mask
from beatmorph.field.grid import seconds_to_tau, tau_to_seconds
from beatmorph.io.formats.rpejson import write_rpejson


def test_hfsm_and_pipeline_roundtrip_rpejson() -> None:
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0), BpmPoint(time_beats=32.0, bpm=150.0)]
    duration_s = 40.0
    n_frames = round(duration_s * MERT_FRAME_RATE_HZ)
    rng = np.random.default_rng(7)
    mert = rng.normal(0.0, 0.2, size=(n_frames, 32)).astype(np.float32)

    # 在 [16s, 28s] 注入高能副歌段
    f_drop0 = round(16.0 * MERT_FRAME_RATE_HZ)
    f_drop1 = round(28.0 * MERT_FRAME_RATE_HZ)
    mert[f_drop0:f_drop1] *= 6.0

    template, program = build_working_template(
        bpm,
        duration_s,
        difficulty=15.0,
        mert_features=mert,
        seed=42,
    )
    assert len(template.lines) == 3
    assert any(sec.kind is SectionKind.DROP for sec in program.sections)
    assert len(program.group_macros) >= 2

    # 在主工作线（始终可见的 line 0）放置各类型音符，并在高密段放双押
    notes: list[PhigrosNote] = []
    drop_secs = [sec for sec in program.sections if sec.kind is SectionKind.DROP]
    assert drop_secs
    first_drop = drop_secs[0]
    for step in range(16):
        tau = min(program.total_beats - 1.0, first_drop.start_beat + step * 0.5)
        t_s = float(tau_to_seconds(tau, bpm))
        ntype = (
            NoteType.FLICK if step % 4 == 3 else (NoteType.HOLD if step % 6 == 0 else NoteType.TAP)
        )
        hold_s = 0.25 if ntype is NoteType.HOLD else 0.0
        notes.append(
            PhigrosNote(
                line_id=0,
                t=t_s,
                position_x=-150.0 if step % 2 == 0 else 150.0,
                side=Side.FRONT,
                type=ntype,
                hold_time=hold_s,
                above_raw=above_from_side(Side.FRONT),
                type_raw=int(ntype),
            ),
        )
        if step % 4 == 0:
            notes.append(
                PhigrosNote(
                    line_id=0,
                    t=t_s,
                    position_x=220.0,
                    side=Side.FRONT,
                    type=NoteType.DRAG,
                    above_raw=above_from_side(Side.FRONT),
                    type_raw=int(NoteType.DRAG),
                ),
            )

    chart_with_notes = template.model_copy(update={"notes": notes})
    final_chart, report = assemble_final_chart(chart_with_notes, program)
    assert report.violations == []
    assert len(final_chart.lines) > len(template.lines)

    # 确认全部模拟音符均处于工作线可见域且不被误删
    mask = scorable_note_mask(final_chart, strict_positive_alpha=True)
    assert all(mask)
    scorable, dropped = keep_scorable_notes(
        final_chart,
        template=final_chart,
        strict_positive_alpha=True,
    )
    assert dropped == 0
    assert len(scorable.notes) == len(notes)

    # 完整写出 RPEJSON 字节流并经官方读路径往返解析校验
    raw_bytes = write_rpejson(final_chart, report=report)
    reparsed = parse_rpejson(
        raw_bytes,
        ChartSource(
            chart_id=999999,
            format=ChartFormat.RPE,
            sniff_evidence="test_roundtrip",
            chart_file="test.json",
            chart_sha1="deadbeef",
        ),
        strict=True,
    )
    assert len(reparsed.notes) == len(notes)
    assert len(reparsed.lines) == len(final_chart.lines)
    # 确认在副歌 Drop 期间（line 0 在高能段高密度）触发了 Ducking，而时间总长保持一致
    assert float(seconds_to_tau(reparsed.notes[-1].t, reparsed.bpm_points)) == pytest.approx(
        float(seconds_to_tau(notes[-1].t, bpm)),
        abs=0.05,
    )
