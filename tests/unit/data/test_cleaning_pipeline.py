"""RFC-0041 L0/L2/L3 清洗管线与世界系轨道单元测试（无网络 / 无权重 / 无 GPU）。"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
import torch

from beatmorph.core.contracts import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_WIDTH,
    RPE_X_GRID_BINS,
    SUBDIVISIONS_PER_BEAT,
    ChartSource,
    NoteType,
)
from beatmorph.data.cleaning import (
    build_valid_domain_mask,
    clean_chart_for_training,
    impute_missing_difficulties,
)
from beatmorph.data.parsers.rpejson import RpeSchemaError, parse_rpejson
from beatmorph.data.tracks import line_tracks_at, sample_world_tracks
from beatmorph.field.grid import FieldGrid
from scripts.fetch_phira import classify_phira_meta_l0
from tests.unit.data._helpers import build_rpe, keyframe, note


def _beat(value: float) -> list[int]:
    whole = math.floor(value)
    rem = round((value - whole) * SUBDIVISIONS_PER_BEAT)
    if rem == SUBDIVISIONS_PER_BEAT:
        whole += 1
        rem = 0
    return [whole, rem, SUBDIVISIONS_PER_BEAT]


def _make_line(
    *,
    notes: list[dict[str, Any]],
    name: str = "line",
    father: int = -1,
    rotate_with_father: int = 1,
    attach_ui: str | None = None,
    alpha: float = RPE_ALPHA_MAX,
    speed: float = 10.0,
    move_x: float = 0.0,
    move_y: float = 0.0,
    rotate: float = 0.0,
    alpha_events: list[dict[str, Any]] | None = None,
    move_x_events: list[dict[str, Any]] | None = None,
    speed_events: list[dict[str, Any]] | None = None,
    end_beat: float = 16.0,
) -> dict[str, Any]:
    layer: dict[str, Any] = {
        "moveXEvents": move_x_events
        if move_x_events is not None
        else [keyframe(_beat(0), _beat(end_beat), move_x, move_x)],
        "moveYEvents": [keyframe(_beat(0), _beat(end_beat), move_y, move_y)],
        "rotateEvents": [keyframe(_beat(0), _beat(end_beat), rotate, rotate)],
        "alphaEvents": alpha_events
        if alpha_events is not None
        else [keyframe(_beat(0), _beat(end_beat), alpha, alpha)],
        "speedEvents": speed_events
        if speed_events is not None
        else [keyframe(_beat(0), _beat(end_beat), speed, speed)],
    }
    raw: dict[str, Any] = {
        "Name": name,
        "father": father,
        "rotateWithFather": rotate_with_father,
        "notes": notes,
        "eventLayers": [layer],
    }
    if attach_ui is not None:
        raw["attachUI"] = attach_ui
    return raw


def test_parse_rpejson_salvage_mode_clamps_non_structural_fields() -> None:
    """strict=False 修复 note.alpha 越界与事件关键帧倒置并记录 warnings；strict=True 仍拒收。"""
    raw_line = _make_line(
        notes=[
            note(int(NoteType.TAP), _beat(1), alpha=-15),
            note(int(NoteType.TAP), _beat(2), alpha=400),
        ],
        move_x_events=[keyframe(_beat(4), _beat(2), 10.0, 20.0)],
    )
    payload = json.dumps(build_rpe(lines=[raw_line], chart_time=8.0)).encode("utf-8")
    source = ChartSource(sniff_evidence="unit")

    with pytest.raises(RpeSchemaError):
        parse_rpejson(payload, source, strict=True)

    warnings: list[str] = []
    salvaged = parse_rpejson(payload, source, strict=False, warnings_out=warnings)
    assert len(warnings) == 3
    assert salvaged.notes[0].alpha == 0
    assert salvaged.notes[1].alpha == int(RPE_ALPHA_MAX)


def test_l0_retains_unstable_charts_as_silver_and_rejects_non_gameplay() -> None:
    """保留全部 unstable / 未审常规谱（silver），仅隔离 troll / visual / special。"""
    keep_u, tier_u, _ = classify_phira_meta_l0(
        {"id": 1, "division": "regular", "type": 2, "ranked": False, "stable": False, "tags": []}
    )
    assert keep_u is True
    assert tier_u == "silver"

    keep_g, tier_g, _ = classify_phira_meta_l0(
        {"id": 2, "division": "regular", "type": 0, "ranked": True, "stable": True, "tags": []}
    )
    assert keep_g is True
    assert tier_g == "gold"

    for bad in (
        {"id": 3, "division": "troll", "type": 2, "tags": []},
        {"id": 4, "division": "visual", "type": 2, "tags": []},
        {"id": 5, "division": "regular", "type": 1, "tags": []},
        {"id": 6, "division": "regular", "type": 2, "tags": ["观赏"]},
    ):
        keep_bad, tier_bad, _ = classify_phira_meta_l0(bad)
        assert keep_bad is False
        assert tier_bad == "quarantine"


def test_l2_l3_cleaning_keeps_hidden_line_notes_and_censors_mixed_domain() -> None:
    """`self_alpha_raw == 0` 隐线真音符保留；<0/胶水/舞台外剥离；driver 祖先线与混合线区间置 False。"""
    # line 0: driver-only parent translated off-center & rotated 90 deg, 0 own notes
    line0 = _make_line(notes=[], name="driver", move_x=200.0, move_y=0.0, rotate=90.0)
    # line 1: child of line 0 (`father=0`) with mixed gameplay + performance notes:
    # - beat 1: hidden-line real tap (self_alpha_raw == 0.0) -> KEPT
    # - beat 3: invisible note (self_alpha_raw < 0) -> STRIPPED (censored)
    # - beat 5: note_alpha_zero -> STRIPPED (censored)
    # - beat 7: glued stationary zero-fall note (speed == 0, motionless line) -> STRIPPED (censored)
    # - beat 9: off-stage world note (world y = 0 + 900 * sin(90) = 900 > 1.15*450) -> STRIPPED
    # - beat 11: real tap -> KEPT
    line1 = _make_line(
        notes=[
            note(int(NoteType.TAP), _beat(1.0), position_x=0.0),
            note(int(NoteType.TAP), _beat(3.0), position_x=0.0),
            note(int(NoteType.TAP), _beat(5.0), position_x=0.0, alpha=0),
            note(int(NoteType.TAP), _beat(7.0), position_x=0.0),
            note(int(NoteType.TAP), _beat(9.0), position_x=RPE_STAGE_HALF_WIDTH + 225.0),
            note(int(NoteType.TAP), _beat(11.0), position_x=50.0),
        ],
        name="mixed_child",
        father=0,
        alpha_events=[
            keyframe(_beat(0.0), _beat(2.5), 0.0, 0.0),  # alpha_raw == 0 -> keep
            keyframe(_beat(2.5), _beat(4.0), -10.0, -10.0),  # alpha_raw < 0 -> strip
            keyframe(_beat(4.0), _beat(16.0), RPE_ALPHA_MAX, RPE_ALPHA_MAX),
        ],
        speed_events=[
            keyframe(_beat(0.0), _beat(6.0), 10.0, 10.0),
            keyframe(_beat(6.0), _beat(8.0), 0.0, 0.0),  # glued zero-fall at beat 7
            keyframe(_beat(8.0), _beat(16.0), 10.0, 10.0),
        ],
    )
    # line 2: sweeping line (speed=0 note, line itself moves rapidly -> must KEEP)
    line2 = _make_line(
        notes=[note(int(NoteType.TAP), _beat(2.0), position_x=0.0)],
        name="sweeping_line",
        speed=0.0,
        move_x_events=[keyframe(_beat(0.0), _beat(4.0), -400.0, 400.0)],
    )
    # line 3: pure decorative line -> pruned completely
    line3 = _make_line(notes=[note(int(NoteType.TAP), _beat(2.0), is_fake=1)], name="decor_only")
    # line 4: HUD attachUI line -> pruned completely
    line4 = _make_line(notes=[note(int(NoteType.TAP), _beat(2.0))], name="hud", attach_ui="combo")

    raw = build_rpe(
        lines=[line0, line1, line2, line3, line4],
        bpm_list=[{"bpm": 120.0, "startTime": [0, 0, 1]}],
        chart_time=8.0,
    )
    chart = parse_rpejson(json.dumps(raw).encode("utf-8"), ChartSource(sniff_evidence="unit"))
    res = clean_chart_for_training(chart, rebind_invisible=False)

    # Kept lines: original [0, 1, 2] -> remapped to [0, 1, 2]; lines 3 and 4 dropped
    assert res.kept_line_ids == (0, 1, 2)
    assert res.driver_only_lines == frozenset({0})
    assert res.n_notes_kept == 3
    assert res.stripped_by_reason == {
        "line_alpha_negative": 1,
        "note_alpha_zero": 1,
        "stationary_zero_fall": 1,
        "off_stage_world": 1,
        "fake": 1,
        "attach_ui": 1,
    }
    # Meta duration preserved (so tail pruning cannot shrink tau axis)
    assert res.chart.meta.chart_time_s == pytest.approx(8.0)

    grid = FieldGrid(x_bins=RPE_X_GRID_BINS).for_chart(res.chart)
    mask = build_valid_domain_mask(res, grid, tau_start_beats=0.0, censor_radius_beats=0.5)
    assert mask.shape == (3, grid.t_bins)
    assert not bool(mask[0].any())  # driver-only line completely masked out
    # Mixed child (line 1): beat 1 (playable), beat 11 (playable), and deterministic deadzones
    # (beat 3 line_alpha_negative / beat 7 stationary_zero_fall / beat 9 off_stage_world) stay
    # valid_domain=True so integral stops firing; only note-intrinsic beat 5 (note_alpha_zero) is censored.
    assert bool(mask[1, 1 * SUBDIVISIONS_PER_BEAT]) is True
    assert bool(mask[1, 11 * SUBDIVISIONS_PER_BEAT]) is True
    assert bool(mask[1, 3 * SUBDIVISIONS_PER_BEAT]) is True
    assert bool(mask[1, 5 * SUBDIVISIONS_PER_BEAT]) is False
    assert bool(mask[1, 7 * SUBDIVISIONS_PER_BEAT]) is True
    assert bool(mask[1, 9 * SUBDIVISIONS_PER_BEAT]) is True
    # Sweeping line (line 2): fully unmasked & kept
    assert bool(mask[2].all()) is True


def test_sample_world_tracks_matches_judge_line_pose_at() -> None:
    """sample_world_tracks 与 JudgeLine.pose_at 对齐 father 旋转复合（含 rotateWithFather 开关）。"""
    parent = _make_line(
        notes=[],
        move_x_events=[keyframe(_beat(0.0), _beat(4.0), 0.0, 120.0)],
        move_y=50.0,
        rotate=90.0,
    )
    child_rot = _make_line(
        notes=[note(int(NoteType.TAP), _beat(1.0))],
        father=0,
        rotate_with_father=1,
        move_x=30.0,
        move_y=-40.0,
        rotate=45.0,
        alpha=180.0,
        speed=12.0,
    )
    child_norot = _make_line(
        notes=[note(int(NoteType.TAP), _beat(2.0))],
        father=0,
        rotate_with_father=0,
        move_x=10.0,
        move_y=20.0,
        rotate=30.0,
    )
    chart = parse_rpejson(
        json.dumps(build_rpe(lines=[parent, child_rot, child_norot], chart_time=4.0)).encode(
            "utf-8"
        ),
        ChartSource(sniff_evidence="unit"),
    )
    taus = np.asarray([0.5, 1.5, 2.5, 3.5], dtype=np.float64)
    local = line_tracks_at(chart, taus, world_space=False)
    world = sample_world_tracks(chart, taus)
    assert world.shape == local.shape == (3, 4, 5)
    for t_idx, b in enumerate(taus):
        for k, line in enumerate(chart.lines):
            pose = line.pose_at(float(b), chart)
            assert float(world[k, t_idx, 0]) == pytest.approx(pose.x, abs=1e-4)
            assert float(world[k, t_idx, 1]) == pytest.approx(pose.y, abs=1e-4)
            assert float(world[k, t_idx, 2]) == pytest.approx(pose.rotate_deg, abs=1e-4)
            # Own alpha and speed unchanged vs local tracks
            assert torch.allclose(world[k, t_idx, 3:], local[k, t_idx, 3:])
    # Sanity check Hold zero-length rejection via NoteType import
    assert int(NoteType.HOLD) == 2


def test_rfc0048_shadow_note_rebind_and_diamond_line_pruning() -> None:
    """RFC-0048 R4：alpha<=1 叠线真音符重绑到在场可见宿主（含 180° 法向翻转与 Hold），孤立装饰线全剪。"""
    # line 0: 模拟《赴大荒》装饰菱形线，全程 alpha=0，只在 beat 4.0 借道塞了一枚在主线处的 HOLD
    diamond_line = _make_line(
        notes=[note(int(NoteType.HOLD), _beat(4.0), end=_beat(5.0), position_x=50.0, above=1)],
        name="diamond_decor",
        alpha=0.0,
        move_x=10.0,
        move_y=100.0,
        rotate=180.0,
        speed=20.0,
    )
    # line 1: 真实主判定线，全程可见（alpha=255），同处 y=100、rot=0，主 note + unhosted 测试
    main_line = _make_line(
        notes=[note(int(NoteType.TAP), _beat(2.0), position_x=0.0)],
        name="main_visible",
        alpha=RPE_ALPHA_MAX,
        move_x=10.0,
        move_y=100.0,
        rotate=0.0,
        speed=10.0,
    )
    # line 2: 远处纯透明未命中任何主线的孤立假借道线（alpha=0，distance=300 > 25）
    far_shadow = _make_line(
        notes=[note(int(NoteType.TAP), _beat(6.0), position_x=0.0)],
        name="far_unhosted",
        alpha=0.0,
        move_x=0.0,
        move_y=-200.0,
        rotate=0.0,
    )
    chart = parse_rpejson(
        json.dumps(build_rpe(lines=[diamond_line, main_line, far_shadow], chart_time=8.0)).encode(
            "utf-8"
        ),
        ChartSource(sniff_evidence="unit"),
    )
    res = clean_chart_for_training(chart, rebind_invisible=True)
    # 菱形线 0（全部音符已重绑）与远处幽灵线 2（无宿主被剥离）均被彻底清除，只剩可见真线 1 -> 0
    assert res.kept_line_ids == (1,)
    assert res.n_notes_rebound == 1
    assert res.n_notes_kept == 2
    assert res.stripped_by_reason.get("unhosted_invisible_note") == 1
    rebound_hold = next(n for n in res.chart.notes if int(n.type) == int(NoteType.HOLD))
    assert rebound_hold.line_id == 0
    # 180° 反向叠加：原 x=10 + 50*(-1) = -40 -> 在 rot=0, x=10 宿主上投影为 -50；above 从 1 翻成 2
    assert rebound_hold.position_x == pytest.approx(-50.0, abs=1e-4)
    assert rebound_hold.above_raw == 2
    assert rebound_hold.speed == pytest.approx(2.0 * float(res.chart.notes[0].speed), rel=1e-4)


def test_rfc0048_difficulty_imputation_from_nps() -> None:
    """RFC-0048 R2：定数 <= 0 或缺失时按有效定数单调分位数映射回填，且不改动有效定数。"""
    rated = [(float(4 + i), float(1 + i) * 0.8) for i in range(12)]
    rows = [*rated, (0.0, 8.5), (None, 1.0)]
    out = impute_missing_difficulties(rows)
    assert len(out) == len(rows)
    for idx in range(len(rated)):
        assert out[idx][1] is False
        assert out[idx][0] == pytest.approx(rated[idx][0])
    high_imp, flag_hi = out[-2]
    low_imp, flag_lo = out[-1]
    assert flag_hi is True
    assert flag_lo is True
    assert 1.0 <= low_imp < high_imp <= 18.0


def test_rebind_shadow_note_rejects_zero_speed_host_for_falling_note() -> None:
    """下落中的隐线音符（speed=11）不得被重绑到 speed=0 静止装饰宿主线上。"""
    shadow_line = _make_line(
        notes=[note(int(NoteType.FLICK), _beat(4.0), position_x=0.0)],
        name="falling_shadow",
        alpha=0.0,
        move_x=0.0,
        move_y=0.0,
        rotate=0.0,
        speed=11.0,
    )
    frozen_host = _make_line(
        notes=[note(int(NoteType.TAP), _beat(12.0), position_x=0.0)],
        name="frozen_storyboard_host",
        alpha=RPE_ALPHA_MAX,
        move_x=0.0,
        move_y=0.0,
        rotate=0.0,
        speed_events=[
            keyframe(_beat(0.0), _beat(8.0), 0.0, 0.0),
            keyframe(_beat(8.0), _beat(16.0), 11.0, 11.0),
        ],
    )
    moving_host = _make_line(
        notes=[note(int(NoteType.TAP), _beat(2.0), position_x=0.0)],
        name="moving_host",
        alpha=RPE_ALPHA_MAX,
        move_x=0.0,
        move_y=0.0,
        rotate=0.0,
        speed=11.0,
    )
    chart_only_frozen = parse_rpejson(
        json.dumps(build_rpe(lines=[shadow_line, frozen_host], chart_time=8.0)).encode("utf-8"),
        ChartSource(sniff_evidence="unit"),
    )
    res_frozen = clean_chart_for_training(chart_only_frozen, rebind_invisible=True)
    assert res_frozen.n_notes_rebound == 0
    assert res_frozen.stripped_by_reason.get("unhosted_invisible_note") == 1

    chart_with_moving = parse_rpejson(
        json.dumps(build_rpe(lines=[shadow_line, frozen_host, moving_host], chart_time=8.0)).encode(
            "utf-8"
        ),
        ChartSource(sniff_evidence="unit"),
    )
    res_moving = clean_chart_for_training(chart_with_moving, rebind_invisible=True)
    assert res_moving.n_notes_rebound == 1
    rebound_flick = next(n for n in res_moving.chart.notes if int(n.type) == int(NoteType.FLICK))
    assert res_moving.kept_line_ids[rebound_flick.line_id] == 2
