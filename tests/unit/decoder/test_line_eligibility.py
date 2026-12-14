"""判定线资格闸门：装饰线 / 不可见线上不该产生 note（决策者 2026-09-30 实测报告）。

为什么值得一组契约级断言：`beatmorph-eval` 之前对「note 落在一条 alpha=0 的判定线上」
**完全没有判据**（`legality.py` 只查 line_id 越界 / 重复 / 同刻上限 / 跨线几何），
于是 e2e 产物 665 个 note 里 238 个（35.8%）落在不可见线上、149 个（22.4%）落在
装饰线上，而 `is_legal=True` 照样成立。**去掉这个闸门不会报任何错**，只会让产物重新
变成不可判定的样子——这正是要钉住它的理由。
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
from beatmorph.decoder.events import (
    LINE_FILTER_KEYS,
    FieldEvent,
    filter_field_events_by_line,
    scorable_lines,
)
from beatmorph.field.grid import TAU_GRID_DT
from tests.unit.decoder._builders import make_bpm_points, make_grid

BPM = 120.0
T_BINS = 48


def _alpha_track(value_at_zero: float, value_at_late: float, switch_beat: float):
    """两段式 alpha 轨：beat < switch 取第一个值，其后取第二个值（Beat = i + n/d）。"""
    whole = int(switch_beat)
    switch = Beat(
        i=whole, n=round((switch_beat - whole) * SUBDIVISIONS_PER_BEAT), d=SUBDIVISIONS_PER_BEAT
    )
    return EventLayer(
        layer_index=0,
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0), end_time=switch, start=value_at_zero, end=value_at_zero
            ),
            EventKeyframe(
                start_time=switch,
                end_time=Beat(i=int(T_BINS * 4)),
                start=value_at_late,
                end=value_at_late,
            ),
        ],
    )


def _chart(lines: list[JudgeLine]) -> PhigrosChart:
    return PhigrosChart(
        lines=lines,
        notes=[],
        bpm_points=make_bpm_points((0.0, BPM)),
        meta=ChartMeta(chart_time_s=10.0),
        source=ChartSource(sniff_evidence="test"),
    )


def _grid():
    return make_grid(bpm_points=make_bpm_points((0.0, BPM)), t_bins=T_BINS)


def _event(line_id: int, tau_bin: int) -> FieldEvent:
    return FieldEvent(
        line_id=line_id,
        tau=(int(tau_bin) + 0.5) * TAU_GRID_DT,
        x_bin=0,
        side=Side.FRONT,
        channel=0,
    )


def _run(chart, events, grid=None, **kwargs):
    return filter_field_events_by_line(
        events,
        chart=chart,
        window_grid=grid if grid is not None else _grid(),
        origin_s=0.0,
        **kwargs,
    )


def test_invisible_line_events_are_dropped() -> None:
    """prpr 语义：本线 raw alpha < 0 隐藏 note（alpha=0 隐线保留）。"""
    chart = _chart(
        [
            JudgeLine(line_id=0, event_layers=[_alpha_track(255, 255, 100.0)]),
            JudgeLine(line_id=1, event_layers=[_alpha_track(-255, -255, 100.0)]),
            JudgeLine(line_id=2, event_layers=[_alpha_track(0, 0, 100.0)]),
        ]
    )
    kept, stats = _run(chart, [_event(0, 4), _event(1, 4), _event(2, 4)])
    assert [e.line_id for e in kept] == [0, 2]
    assert stats["line_filter_dropped_invisible"] == 1.0
    assert stats["line_filter_kept_events"] == 2.0
    assert set(stats) == set(LINE_FILTER_KEYS)


def test_visibility_is_evaluated_at_the_event_time() -> None:
    """同一条线：先可见、后 alpha < 0 隐藏 —— 判据必须**逐事件**求值。"""
    chart = _chart([JudgeLine(line_id=0, event_layers=[_alpha_track(255, -10, 0.5)])])
    early, late = _event(0, 4), _event(0, 40)
    kept, stats = _run(chart, [early, late])
    assert [e.tau for e in kept] == [early.tau]
    assert stats["line_filter_dropped_invisible"] == 1.0


def test_child_of_invisible_parent_keeps_own_visibility_under_prpr() -> None:
    """prpr 运行时不继承父线 alpha：父线 alpha=-255 时，子线自身 >=0 仍可承载 note。"""
    chart = _chart(
        [
            JudgeLine(line_id=0, event_layers=[_alpha_track(-255, -255, 100.0)]),
            JudgeLine(line_id=1, father=0),
        ]
    )
    kept, stats = _run(chart, [_event(0, 4), _event(1, 4)])
    assert [e.line_id for e in kept] == [1]
    assert stats["line_filter_dropped_invisible"] == 1.0


def test_missing_alpha_track_means_unknown_not_invisible() -> None:
    """合成模板（解码器自建的空判定线）**没有** alpha 轨 ⇒ 不得据此判不可见。

    RPE 的默认值语义（没有 alphaEvents ⇒ 求和为 0）只适用于「谱面确实带了 alpha 轨」，
    而合成路径连这个信息都没有。把它当 0 会把合成路径的全部 note 一次清空。
    """
    chart = _chart([JudgeLine(line_id=0), JudgeLine(line_id=1)])
    kept, stats = _run(chart, [_event(0, 4), _event(1, 4)])
    assert len(kept) == 2
    assert stats["line_filter_dropped_invisible"] == 0.0


def test_allowed_lines_drops_decorative_lines() -> None:
    chart = _chart(
        [
            JudgeLine(line_id=0, event_layers=[_alpha_track(255, 255, 100.0)]),
            JudgeLine(line_id=1, event_layers=[_alpha_track(255, 255, 100.0)]),
            JudgeLine(line_id=2, event_layers=[_alpha_track(255, 255, 100.0)]),
        ]
    )
    kept, stats = _run(
        chart, [_event(0, 4), _event(1, 4), _event(2, 4)], allowed_lines=frozenset({0, 1})
    )
    assert [e.line_id for e in kept] == [0, 1]
    assert stats["line_filter_dropped_empty_line"] == 1.0
    assert stats["line_filter_allowed_lines"] == 2.0


def test_no_allowed_lines_means_no_decorative_filtering() -> None:
    chart = _chart([JudgeLine(line_id=0, event_layers=[_alpha_track(255, 255, 100.0)])])
    kept, stats = _run(chart, [_event(0, 4)])
    assert len(kept) == 1
    assert stats["line_filter_allowed_lines"] == -1.0
    assert stats["line_filter_dropped_empty_line"] == 0.0


# ── allowed_lines 的**来源**口径（决策者 2026-09-30 裁定）─────────────────────────
# 旧口径 `frozenset(note.line_id for note in template.notes)` 只看「有没有 note」，
# 于是「只有假音符」和「命中时线不可见」的表演线也被放进了 allowed_lines。
# 真实语料 45 张 / 53 007 个 note 里，落在装饰线上的**可计分** note = **0**，
# 而我们的 e2e 产物是唯一的例外（23 个，5.6%）。下面这条断言钉住新口径。


def _note(line_id: int, seconds: float, *, fake: bool = False) -> PhigrosNote:
    return PhigrosNote(
        line_id=line_id,
        t=seconds,
        position_x=0.0,
        side=Side.FRONT,
        type=NoteType.TAP,
        is_fake=fake,
    )


def test_scorable_lines_needs_a_scorable_note_not_just_a_note() -> None:
    """只有「非 fake 且命中时 prpr 可判定」的 note 才让线进入 allowed_lines。"""
    chart = _chart(
        [
            JudgeLine(line_id=0, event_layers=[_alpha_track(255, 255, 100.0)]),
            # 命中时刻（beat 0.5 = 0.25 s @120BPM）alpha = -1（prpr 隐藏 note）
            JudgeLine(line_id=1, event_layers=[_alpha_track(-1.0, 255.0, 10.0)]),
            JudgeLine(line_id=2, event_layers=[_alpha_track(255.0, 255.0, 100.0)]),
            # 无 alpha 轨 / alpha=0：在 prpr 下视为 0 >= 0 隐线可玩
            JudgeLine(line_id=3, event_layers=[EventLayer(layer_index=0)]),
        ],
    )
    chart = chart.model_copy(
        update={
            "notes": [
                _note(0, 0.25),
                _note(1, 0.25),
                _note(2, 0.25, fake=True),
                _note(3, 0.25),
            ],
        },
    )
    assert scorable_lines(chart) == frozenset({0, 3})
    # 旧口径（只看有没有 note）会给出全部四条线 —— 这正是被修掉的那个 bug
    assert frozenset(int(note.line_id) for note in chart.notes) == frozenset({0, 1, 2, 3})


def test_scorable_lines_empty_chart_has_no_allowed_lines() -> None:
    """空模板 ⇒ 空集合（调用方据此退回「不按装饰线过滤」，而不是把所有线都当成可承载）。"""
    assert (
        scorable_lines(_chart([JudgeLine(line_id=0, event_layers=[EventLayer(layer_index=0)])]))
        == frozenset()
    )


def test_kinematic_filter_drops_zero_speed_teleport_offstage_and_freeze_pop_in() -> None:
    """filter_field_events_by_line(kinematic_filter=True) 拦下舞台外、零速、瞬移与解冻贴脸闪现态。"""
    # 线 0：0..1 拍舞台外；1..4 拍 speed=0；4..4.5 拍处于解冻不足 0.25s 贴脸闪现；>=6 拍正常可玩
    hybrid = JudgeLine(
        line_id=0,
        event_layers=[
            EventLayer(
                layer_index=0,
                alpha=[
                    EventKeyframe(
                        start_time=Beat(i=0),
                        end_time=Beat(i=12),
                        start=RPE_ALPHA_MAX,
                        end=RPE_ALPHA_MAX,
                    ),
                ],
                speed=[
                    EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=4), start=0.0, end=0.0),
                    EventKeyframe(start_time=Beat(i=4), end_time=Beat(i=12), start=11.0, end=11.0),
                ],
                move_y=[
                    EventKeyframe(
                        start_time=Beat(i=0),
                        end_time=Beat(i=1),
                        start=-(RPE_STAGE_HALF_HEIGHT + 25.0),
                        end=-(RPE_STAGE_HALF_HEIGHT + 25.0),
                    ),
                    EventKeyframe(start_time=Beat(i=1), end_time=Beat(i=12), start=0.0, end=0.0),
                ],
            )
        ],
    )
    # 线 1：第 2..3 拍 speed=999 瞬移冲量，第 5..8 拍正常 speed=11
    teleport_line = JudgeLine(
        line_id=1,
        event_layers=[
            EventLayer(
                layer_index=0,
                alpha=[
                    EventKeyframe(
                        start_time=Beat(i=0),
                        end_time=Beat(i=12),
                        start=RPE_ALPHA_MAX,
                        end=RPE_ALPHA_MAX,
                    ),
                ],
                speed=[
                    EventKeyframe(start_time=Beat(i=0), end_time=Beat(i=4), start=999.0, end=999.0),
                    EventKeyframe(start_time=Beat(i=4), end_time=Beat(i=12), start=11.0, end=11.0),
                ],
            )
        ],
    )
    grid = make_grid(bpm_points=make_bpm_points((0.0, BPM)), t_bins=12 * SUBDIVISIONS_PER_BEAT)
    chart = _chart([hybrid, teleport_line]).model_copy(
        update={
            "notes": [
                _note(0, 8.0 * (60.0 / BPM)),
                _note(1, 8.0 * (60.0 / BPM)),
            ]
        }
    )
    ev_offstage = _event(0, int(0.5 * SUBDIVISIONS_PER_BEAT))
    ev_zero_spd = _event(0, int(2.0 * SUBDIVISIONS_PER_BEAT))
    ev_pop_in = _event(0, int(4.2 * SUBDIVISIONS_PER_BEAT))  # 0.1s after speed=0 (< 0.25s)
    ev_teleport = _event(1, int(2.5 * SUBDIVISIONS_PER_BEAT))
    ev_valid = _event(0, int(8.0 * SUBDIVISIONS_PER_BEAT))
    kept, stats = _run(
        chart,
        [ev_offstage, ev_zero_spd, ev_pop_in, ev_teleport, ev_valid],
        grid=grid,
        strict_positive_alpha=True,
        kinematic_filter=True,
    )
    assert kept == [ev_valid]
    assert stats["line_filter_dropped_kinematic"] == 4.0
    assert stats["line_filter_kept_events"] == 1.0
