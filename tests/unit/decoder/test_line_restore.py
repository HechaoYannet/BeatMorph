"""生成侧线轴 = 训练侧线轴：在去表演子谱面上生成，导出前按原索引插回（plan 07 §9-85）。

为什么值得一组断言：`data.scorable_target=True` 时训练用的是 `gameplay_subchart` 的线轴
（真线 ∪ 祖先、重编号），而 e2e 曾把**整张模板**（含装饰线、原编号）直接喂给模型 ——
「模型的第 k 条线」因此是训练里另一条线，line embedding 全错配，而产物照旧导出、**不报错**。
本组测试钉住四件事：① 摘线映射表；② 回插后的线集与几何**逐字等于原模板**；
③ note 的 `line_id` 回到原索引且其余字段不动；④ 形状/递增性不对时**必须抛**。
"""

from __future__ import annotations

import pytest

from beatmorph.core.contracts.phigros import (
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
from beatmorph.decoder.events import (
    gameplay_subchart,
    restore_full_lines,
    subchart_line_order,
)
from tests.unit.decoder._builders import make_bpm_points

BPM = 120.0


def _layer(value: float) -> EventLayer:
    return EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=Beat(i=64),
                start=value,
                end=value,
            ),
        ],
    )


def _note(line_id: int, seconds: float) -> PhigrosNote:
    return PhigrosNote(
        line_id=line_id,
        t=seconds,
        position_x=0.5,
        side=Side.FRONT,
        type=NoteType.TAP,
    )


def _template() -> PhigrosChart:
    """0 装饰（无 note）/ 1 真线（有可计分 note）/ 2 真线 1 的父线 / 3 空装饰线。"""
    return PhigrosChart(
        lines=[
            JudgeLine(line_id=0, event_layers=[_layer(255.0)]),
            JudgeLine(line_id=1, father=2, event_layers=[_layer(255.0)]),
            JudgeLine(line_id=2, event_layers=[_layer(255.0)]),
            JudgeLine(line_id=3, event_layers=[EventLayer(layer_index=0)]),
        ],
        notes=[_note(1, 0.25)],
        bpm_points=make_bpm_points((0.0, BPM)),
        meta=ChartMeta(chart_time_s=10.0),
        source=ChartSource(sniff_evidence="test"),
    )


def test_line_order_matches_the_subchart_axis() -> None:
    template = _template()
    order = subchart_line_order(template)
    sub = gameplay_subchart(template)
    assert order == [1, 2]  # 线 1 有可计分 note，线 2 是它的父线
    assert len(sub.lines) == len(order)
    assert [line.line_id for line in sub.lines] == [0, 1]
    assert [note.line_id for note in sub.notes] == [0]


def test_restore_puts_the_decoration_back_verbatim() -> None:
    template = _template()
    order = subchart_line_order(template)
    sub = gameplay_subchart(template)
    # 「生成」：在子谱面线轴上放一个 note（子索引 0 = 原线 1，正是那条真线）
    generated = sub.model_copy(
        update={"notes": [note.model_copy(update={"line_id": 0}) for note in sub.notes]},
    )
    restored = restore_full_lines(generated, template=template, order=order)
    assert restored.lines == template.lines  # 装饰线**逐字**写回（含运动/透明度轨）
    assert restored.bpm_points == template.bpm_points
    assert order[0] == 1
    assert [note.line_id for note in restored.notes] == [1]  # 回到原索引
    assert [note.t for note in restored.notes] == [0.25]
    assert restored.meta.chart_time_s == generated.meta.chart_time_s


def test_restore_rejects_a_mismatched_axis() -> None:
    template = _template()
    sub = gameplay_subchart(template)
    with pytest.raises(ValueError, match="严格递增"):
        restore_full_lines(sub, template=template, order=[2, 1])
    with pytest.raises(ValueError, match="线轴不是同一套"):
        restore_full_lines(sub, template=template, order=[1])
    with pytest.raises(ValueError, match="越界"):
        restore_full_lines(sub, template=template, order=[1, 99])


def test_played_lines_survive_a_subchart_round_trip() -> None:
    """回归：`order` 必须与「真线 ∪ 祖先」同口径，而不是「有 note 的线」。"""
    template = _template()
    order = subchart_line_order(template)
    assert 2 in order, "父线（几何载体）必须留在线轴里"
    assert 0 not in order, "装饰线必须被摘掉、导出时再插回"
    assert 3 not in order, "空装饰线同样必须被摘掉"
