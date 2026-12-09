"""落盘前的资格复检：note 的**最终时刻**必须可计分（RFC-0040 §6）。

为什么需要它：解码层的线闸（`filter_field_events_by_line`）跑在**配对之前**的场事件上、用的是
**吸附前**的连续时刻；而 R2 把 note 吸附到格起点时最多往前挪一格（120 BPM = 7.6 ms）⇒ 恰好压在
透明度淡入边界上的事件会「闸内通过、落盘时不可见」。实测 `20261006-112344-step248000`：633 枚里
有 **5 枚**这样漏过去，与淡入点的距离都不超过一格。
"""

from __future__ import annotations

from beatmorph.core.contracts.phigros import (
    SUBDIVISIONS_PER_BEAT,
    Beat,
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
from beatmorph.decoder.pipeline import keep_scorable_notes
from tests.unit.decoder._builders import make_bpm_points

BPM = 120.0
SECONDS_PER_BEAT = 60.0 / BPM


def _layer_after(switch_beat: float) -> EventLayer:
    """beat 之前 alpha=0，之后 255（淡入）。"""
    whole = int(switch_beat)
    switch = Beat(
        i=whole,
        n=round((switch_beat - whole) * SUBDIVISIONS_PER_BEAT),
        d=SUBDIVISIONS_PER_BEAT,
    )
    return EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=switch,
                start=0.0,
                end=0.0,
            ),
            EventKeyframe(
                start_time=switch,
                end_time=Beat(i=64),
                start=255.0,
                end=255.0,
            ),
        ],
    )


def _note(line_id: int, seconds: float) -> PhigrosNote:
    return PhigrosNote(
        line_id=line_id,
        t=seconds,
        position_x=0.0,
        side=Side.FRONT,
        type=NoteType.TAP,
    )


def _chart(lines: list[JudgeLine], notes: list[PhigrosNote]) -> PhigrosChart:
    return PhigrosChart(
        lines=lines,
        notes=notes,
        bpm_points=make_bpm_points((0.0, BPM)),
        meta=ChartMeta(chart_time_s=30.0),
        source=ChartSource(sniff_evidence="test"),
    )


def test_note_at_the_negative_alpha_boundary_is_dropped() -> None:
    """淡入点**之前**的那一格：prpr raw alpha < 0 ⇒ 必须丢；alpha == 0 隐线则保留。"""
    switch_beat = 10.0
    template_neg = _chart([JudgeLine(line_id=0, event_layers=[_layer_after(switch_beat)])], [])
    # 把 _layer_after 第一段改成 -255 模拟负 alpha 隐藏段
    neg_layer = EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=10), start=-255.0, end=-255.0),
            EventKeyframe(start_time=Beat(i=10), end_time=Beat(i=64), start=255.0, end=255.0),
        ],
    )
    template = _chart([JudgeLine(line_id=0, event_layers=[neg_layer])], [])
    just_before = (switch_beat - 0.5 / SUBDIVISIONS_PER_BEAT) * SECONDS_PER_BEAT
    chart = _chart(template.lines, [_note(0, just_before)])
    kept, dropped = keep_scorable_notes(chart, template=template)
    assert dropped == 1
    assert kept.notes == []

    # alpha == 0.0 隐线真音符在 prpr 下必须保留
    zero_chart = _chart(template_neg.lines, [_note(0, just_before)])
    kept_zero, dropped_zero = keep_scorable_notes(zero_chart, template=template_neg)
    assert dropped_zero == 0
    assert len(kept_zero.notes) == 1


def test_visible_note_and_prpr_non_playable_filters() -> None:
    """visible / attachUI / note.alpha==0 / visibleTime<0.05 全同口径拦截。"""
    template = _chart(
        [
            JudgeLine(line_id=0, event_layers=[_layer_after(10.0)]),
            JudgeLine(line_id=1, attach_ui="combo", event_layers=[EventLayer(layer_index=0)]),
        ],
        [],
    )
    notes = [
        _note(0, 11.0 * SECONDS_PER_BEAT),
        _note(1, 11.0 * SECONDS_PER_BEAT),
        _note(0, 11.0 * SECONDS_PER_BEAT).model_copy(update={"alpha": 0}),
        _note(0, 11.0 * SECONDS_PER_BEAT).model_copy(update={"visible_time": 0.01}),
    ]
    chart = _chart(template.lines, notes)
    kept, dropped = keep_scorable_notes(chart, template=template)
    assert dropped == 3
    assert len(kept.notes) == 1
    assert kept.notes[0].line_id == 0


def test_synthetic_template_without_any_alpha_keeps_notes() -> None:
    """合成模板「没有这个信息」⇒ 按生成闸门口径（未知不算不可见），不许一次清空。"""
    template = _chart([JudgeLine(line_id=0, event_layers=[EventLayer(layer_index=0)])], [])
    chart = _chart(template.lines, [_note(0, 1.0)])
    kept, dropped = keep_scorable_notes(chart, template=template)
    assert dropped == 0
    assert len(kept.notes) == 1


def test_missing_template_is_a_no_op() -> None:
    chart = _chart(
        [JudgeLine(line_id=0, event_layers=[EventLayer(layer_index=0)])], [_note(0, 1.0)]
    )
    kept, dropped = keep_scorable_notes(chart, template=None)
    assert dropped == 0
    assert len(kept.notes) == 1
