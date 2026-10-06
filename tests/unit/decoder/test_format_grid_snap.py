"""写出去的那张谱面才必须是合法的：note 时间吸附到 RPE 格点（plan 07 §9-85）。

为什么值得一组断言：IR 允许任意秒数，RPE 的 beat 三元组只能表示 1/48 拍。生成事件的绝对
时间是「窗内 τ」经**窗局部等效 BPM** 换成秒、writer 再用**谱面 BPMList** 换回拍的 ——
变速谱上这两个换算必然有小差，于是两个相隔不到半格的 note 写出来**完全相同**：
`check_chart` 跑在 IR 上看不见它（两个 t 不等），读回来才判 `duplicate_event`，
导出侧据此**正确地**拒绝 ⇒ 产物自称合法、导出失败。吸附之后两边看到的是同一张谱面。
"""

from __future__ import annotations

import pytest

from beatmorph.core.contracts.phigros import NoteType, Side
from beatmorph.decoder.events import DecodedEvent
from beatmorph.decoder.pipeline import chart_from_events, snap_notes_to_format_grid
from beatmorph.decoder.postprocess.legality import check_chart
from beatmorph.field.grid import TAU_GRID_DT, quantize_tau, snap_seconds_to_grid
from tests.unit.decoder._builders import make_bpm_points

BPM = 120.0
SECONDS_PER_TAU = 60.0 / BPM


def _event(t_s: float, *, note_type: NoteType = NoteType.TAP, hold: float = 0.0) -> DecodedEvent:
    return DecodedEvent(
        t_s=t_s,
        line_id=0,
        position_x=0.0,
        side=Side.FRONT,
        note_type=note_type,
        hold_time_s=hold,
        is_fake=False,
        confidence=1.0,
    )


def _chart(*events: DecodedEvent):
    return chart_from_events(
        list(events),
        template=None,
        k=1,
        bpm_points=make_bpm_points((0.0, BPM)),
        chart_time_s=10.0,
        method="thinning",
    )


def test_quantize_tau_names_the_cell_start() -> None:
    """格内一律归到**格起点**（与训练装箱 `tau_bin_index` 同一口径）。"""
    assert quantize_tau(1.0) == 1.0
    assert quantize_tau(1.0 + TAU_GRID_DT * 0.4) == 1.0
    assert quantize_tau(1.0 + TAU_GRID_DT * 0.6) == 1.0
    assert quantize_tau(1.0 + TAU_GRID_DT * 0.999) == 1.0
    assert quantize_tau(1.0 + TAU_GRID_DT) == pytest.approx(1.0 + TAU_GRID_DT)


def test_cell_centers_map_to_their_own_cell_without_merging() -> None:
    """`decode_peaks` 的落点是格中心 `(k + 1/2)·dτ`：一格一个点，不许两格并一点。

    回归：`round`（banker's rounding）会把 cell 1 与 cell 2 都推到格 2 —— 静默丢事件。
    """
    cells = [quantize_tau(k * TAU_GRID_DT + TAU_GRID_DT / 2.0) / TAU_GRID_DT for k in range(8)]
    assert cells == pytest.approx([float(k) for k in range(8)])


def test_snap_is_idempotent_on_grid_times() -> None:
    bpm = make_bpm_points((0.0, BPM))
    for tau in (0.0, 1.0, 3.0 + 7 * TAU_GRID_DT):
        seconds = tau * SECONDS_PER_TAU
        assert snap_seconds_to_grid(seconds, bpm) == pytest.approx(seconds)


def test_two_notes_inside_one_cell_become_duplicates_after_snapping() -> None:
    """两枚相隔 0.4 格的 note：吸附前合法，吸附后必须被 `check_chart` 判成重复。"""
    first = 4.0 * SECONDS_PER_TAU
    second = first + 0.4 * TAU_GRID_DT * SECONDS_PER_TAU
    chart = _chart(_event(first), _event(second))
    assert [note.t for note in chart.notes] == [first, first]  # 已吸附到同一格
    report = check_chart(chart)
    assert [v.kind for v in report.violations] == ["duplicate_event"]


def test_snap_keeps_hold_duration_non_negative() -> None:
    bpm = make_bpm_points((0.0, BPM))
    note = _chart(
        _event(
            2.0 * SECONDS_PER_TAU,
            note_type=NoteType.HOLD,
            hold=0.2 * TAU_GRID_DT * SECONDS_PER_TAU,  # 短于半格 -> 吸附后为 0
        )
    ).notes[0]
    assert snap_notes_to_format_grid([note], bpm)[0].hold_time == 0.0


def test_grid_times_are_left_alone() -> None:
    bpm = make_bpm_points((0.0, BPM))
    chart = _chart(_event(1.0), _event(2.5, note_type=NoteType.HOLD, hold=0.5))
    assert [note.t for note in chart.notes] == [1.0, 2.5]
    assert chart.notes[1].hold_time == 0.5
    assert snap_notes_to_format_grid(list(chart.notes), bpm) == list(chart.notes)
