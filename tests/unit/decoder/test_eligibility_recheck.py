"""落盘前的资格复检：note 的**最终时刻**必须可计分（RFC-0040 §6）。

为什么需要它：解码层的线闸（`filter_field_events_by_line`）跑在**配对之前**的场事件上、用的是
**吸附前**的连续时刻；而 R2 把 note 吸附到格起点时最多往前挪一格（120 BPM = 7.6 ms）⇒ 恰好压在
透明度淡入边界上的事件会「闸内通过、落盘时不可见」。实测 `20261006-112344-step248000`：633 枚里
有 **5 枚**这样漏过去，与淡入点的距离都不超过一格。
"""

from __future__ import annotations

from beatmorph.core.contracts.phigros import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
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


def test_strict_positive_alpha_drops_boundary_zero_and_hold_negative_span() -> None:
    """strict_positive_alpha=True 拦截吸附到 alpha==0 的边界 note 与尾部入负 alpha 的 Hold。"""
    switch_beat = 10.0
    zero_before = (switch_beat - 0.5 / SUBDIVISIONS_PER_BEAT) * SECONDS_PER_BEAT
    layer_fade_in = _layer_after(switch_beat)
    layer_fade_out_neg = EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=12), start=255.0, end=255.0),
            EventKeyframe(start_time=Beat(i=12), end_time=Beat(i=64), start=-10.0, end=-10.0),
        ],
    )
    template = _chart(
        [
            JudgeLine(line_id=0, event_layers=[layer_fade_in]),
            JudgeLine(line_id=1, event_layers=[layer_fade_out_neg]),
        ],
        [],
    )
    hold_note = PhigrosNote(
        line_id=1,
        t=11.0 * SECONDS_PER_BEAT,
        position_x=0.0,
        side=Side.FRONT,
        type=NoteType.HOLD,
        hold_time=2.0 * SECONDS_PER_BEAT,
    )
    ok_note = _note(0, 11.0 * SECONDS_PER_BEAT)
    chart = _chart(template.lines, [_note(0, zero_before), hold_note, ok_note])

    # 默认 prpr 口径仍保留 alpha==0 边界 note 与终点才入负 alpha 的 Hold
    kept_default, dropped_default = keep_scorable_notes(chart, template=template)
    assert dropped_default == 0
    assert len(kept_default.notes) == 3

    # strict_positive_alpha=True 同时拦截两者，仅保留可见区间真音符
    kept_strict, dropped_strict = keep_scorable_notes(
        chart, template=template, strict_positive_alpha=True
    )
    assert dropped_strict == 2
    assert kept_strict.notes == [ok_note]


def test_kinematic_filter_drops_storyboard_state_and_preserves_sweep_lines() -> None:
    """kinematic_filter=True 拦截 speed=0 / 舞台外态并放行纯扫线，同时钳位刚解冻下游音符的 visibleTime。"""
    import pytest

    hybrid_layer = EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=Beat(i=64),
                start=RPE_ALPHA_MAX,
                end=RPE_ALPHA_MAX,
            )
        ],
        speed=[
            EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=16), start=0.0, end=0.0),
            EventKeyframe(start_time=Beat(i=16), end_time=Beat(i=64), start=11.0, end=11.0),
        ],
        move_y=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=Beat(i=8),
                start=-(RPE_STAGE_HALF_HEIGHT + 20.0),
                end=-(RPE_STAGE_HALF_HEIGHT + 20.0),
            ),
            EventKeyframe(start_time=Beat(i=8), end_time=Beat(i=64), start=0.0, end=0.0),
        ],
    )
    barrier_layer = EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=Beat(i=64),
                start=RPE_ALPHA_MAX,
                end=RPE_ALPHA_MAX,
            )
        ],
        speed=[
            EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=14), start=0.0, end=0.0),
            EventKeyframe(start_time=Beat(i=14), end_time=Beat(i=16), start=999.0, end=999.0),
            EventKeyframe(start_time=Beat(i=16), end_time=Beat(i=64), start=11.0, end=11.0),
        ],
    )
    pure_sweep_layer = EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=Beat(i=64),
                start=RPE_ALPHA_MAX,
                end=RPE_ALPHA_MAX,
            )
        ],
        speed=[EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=64), start=0.0, end=0.0)],
        move_x=[EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=64), start=-200.0, end=200.0)],
    )
    template = _chart(
        [
            JudgeLine(line_id=0, event_layers=[hybrid_layer]),
            JudgeLine(line_id=1, event_layers=[pure_sweep_layer]),
            JudgeLine(line_id=2, event_layers=[barrier_layer]),
        ],
        [
            _note(0, 22.0 * SECONDS_PER_BEAT),
            _note(1, 10.0 * SECONDS_PER_BEAT),
            _note(2, 18.0 * SECONDS_PER_BEAT),
        ],
    )
    off_stage_note = _note(0, 4.0 * SECONDS_PER_BEAT)
    glued_note = _note(0, 12.0 * SECONDS_PER_BEAT)
    post_freeze_pop = _note(0, 16.2 * SECONDS_PER_BEAT)  # 0.1s after speed=0 -> dropped
    post_freeze_hang = _note(0, 18.0 * SECONDS_PER_BEAT)  # 1.0s after speed=0 -> visTime clamped
    far_after_resume = _note(0, 22.0 * SECONDS_PER_BEAT)  # 3.0s -> dy > 2*stage_width -> 999999
    valid_sweep = _note(1, 10.0 * SECONDS_PER_BEAT)
    with_barrier = _note(2, 18.0 * SECONDS_PER_BEAT)  # preceded by speed=999 -> 999999
    chart = _chart(
        template.lines,
        [
            off_stage_note,
            glued_note,
            post_freeze_pop,
            post_freeze_hang,
            far_after_resume,
            valid_sweep,
            with_barrier,
        ],
    )
    kept, dropped = keep_scorable_notes(
        chart,
        template=template,
        strict_positive_alpha=True,
        kinematic_filter=True,
    )
    assert dropped == 3
    assert len(kept.notes) == 4
    assert kept.notes[0].visible_time == pytest.approx(1.0, abs=0.03)
    assert kept.notes[1] == far_after_resume
    assert kept.notes[2] == valid_sweep
    assert kept.notes[3] == with_barrier

    # Even with dropped == 0, visible_time clamping must still be returned!
    only_hang = _chart(template.lines, [post_freeze_hang])
    kept_hang, dropped_hang = keep_scorable_notes(
        only_hang,
        template=template,
        strict_positive_alpha=True,
        kinematic_filter=True,
    )
    assert dropped_hang == 0
    assert kept_hang.notes[0].visible_time == pytest.approx(1.0, abs=0.03)
