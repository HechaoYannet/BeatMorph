"""窗口本地 BPMList = 谱面 BPMList 的**精确限制**（RFC-0040）。

为什么值得一组断言：窗口级的 τ↔秒 换算此前用**单段等效 BPM**（`bpm_eff = 60 / J(τ_start)`）。
那在训练窗口上是对的（规划把 BPM 变更点当阻塞条件），但**生成侧**的窗口是整首歌平铺的、
不允许留空洞 ⇒ 真实语料 **2.44%** 的窗口跨换速点，单段化把换算错到 p99 **2.44 拍**、
最大 **14.4 拍**（120 BPM 下 7.2 秒）而**不报错**。本组测试钉住：
① 精确限制与全局分段换算逐位一致（含跨换速点的窗口）；② BPM 纯窗口的列表与旧写法逐位相同
（否则训练样本与 353 GB 窗口缓存会失效）；③ 同 BPM 的分段不产生多余的换速点。
"""

from __future__ import annotations

import pytest

from beatmorph.field.grid import (
    SECONDS_PER_MINUTE,
    TAU_GRID_DT,
    jacobian_at,
    local_bpm_points,
    tau_to_seconds,
)
from tests.unit.field._builders import make_bpm_points

#: 换速点放在第 8 拍：窗口宽 16 拍（t_window=768）时，起点 0 的窗口仍纯、起点 4 的窗口跨界
CHANGE_BEAT = 8.0
WINDOW_BEATS = 16.0


def _chart_bpm():
    return make_bpm_points((0.0, 120.0), (CHANGE_BEAT, 180.0))


def test_pure_window_keeps_the_legacy_single_segment_bit_for_bit() -> None:
    bpm = _chart_bpm()
    tau_start = CHANGE_BEAT  # 换速点之后的窗口：窗内没有换速点 ⇒ 训练规划会选这种
    points = local_bpm_points(bpm, tau_start=tau_start, tau_end=tau_start + 8.0)
    legacy = SECONDS_PER_MINUTE / float(jacobian_at(tau_start, bpm))
    assert len(points) == 1
    assert points[0].time_beats == 0.0
    assert points[0].bpm == legacy  # 逐位相同 ⇒ 缓存与旧样本不受影响


def test_impure_window_carries_the_shifted_change_point() -> None:
    points = local_bpm_points(_chart_bpm(), tau_start=4.0, tau_end=4.0 + WINDOW_BEATS)
    assert [(p.time_beats, p.bpm) for p in points] == [(0.0, 120.0), (4.0, 180.0)]


@pytest.mark.parametrize("tau_start", [0.0, 4.0, 7.5, 8.0, 20.0])
def test_window_mapping_matches_the_global_piecewise_mapping(tau_start: float) -> None:
    """窗口内换算 + 窗口起点 == 全局换算（含跨换速点的窗口）——核心回归。"""
    bpm = _chart_bpm()
    tau_end = tau_start + WINDOW_BEATS
    window = local_bpm_points(bpm, tau_start=tau_start, tau_end=tau_end)
    origin = float(tau_to_seconds(tau_start, bpm))
    for step in range(0, 769, 48):
        local = step * TAU_GRID_DT
        via_window = origin + float(tau_to_seconds(local, window))
        via_global = float(tau_to_seconds(tau_start + local, bpm))
        assert via_window == pytest.approx(via_global, abs=1e-9)


def test_same_bpm_segments_do_not_add_a_spurious_point() -> None:
    """写法上分段、BPM 相同 ⇒ 不算换速点（否则窗口网格身份会无谓地分裂）。"""
    bpm = make_bpm_points((0.0, 120.0), (4.0, 120.0), (12.0, 150.0))
    points = local_bpm_points(bpm, tau_start=0.0, tau_end=WINDOW_BEATS)
    assert [(p.time_beats, p.bpm) for p in points] == [(0.0, 120.0), (12.0, 150.0)]


def test_degenerate_window_is_rejected() -> None:
    with pytest.raises(ValueError, match="tau_end > tau_start"):
        local_bpm_points(_chart_bpm(), tau_start=4.0, tau_end=4.0)
