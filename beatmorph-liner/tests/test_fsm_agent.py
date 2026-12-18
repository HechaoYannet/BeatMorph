"""Pure-CPU unit tests for the minimal FSM Choreography Editing Agent & `StageCanvas`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from beatmorph_liner.agent import (
    DEFAULT_EXTENDED_PALETTE,
    DEFAULT_RPE_VERSION,
    EASE_IN_CUBIC,
    EASE_IN_OUT_SINE,
    EASE_OUT_CIRC,
    PERIPHERAL_INNER_X_PX,
    PRPR_DEFAULT_LINE_LENGTH_FACTOR,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    TOOL_NAMES,
    AgentLLMConfig,
    AgentProvider,
    AgentState,
    ChoreographyFSMAgent,
    ChoreoToolRegistry,
    ChoreoWorkspace,
    StageCanvas,
    WorkspaceSecurityError,
    default_skill_path,
    load_skill_prompt,
    scale_x_for_px,
)
from beatmorph_liner.route_b.pipeline import _check_rpe_track_invariants
from beatmorph_liner.route_b.rag_library import default_builtin_rag_index

from beatmorph.core.contracts import (
    Beat,
    BpmPoint,
    ChartMeta,
    ChartSource,
    EventKeyframe,
    EventLayer,
    ExtendedLayer,
    JudgeLine,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.data.parsers.rpejson import parse_rpejson
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.decoder import postprocess_chart
from beatmorph.field.grid import seconds_to_tau
from beatmorph.io.formats.rpejson import dump_rpejson
from beatmorph.io.formats.rpejson.writer import beat_from_tau


def _const_kf(val: float | tuple[int, int, int], end_beat: Beat) -> list[EventKeyframe]:
    return [
        EventKeyframe(
            start_time=Beat(i=0, n=0, d=1),
            end_time=end_beat,
            start=val,
            end=val,
            easing_type=1,
        )
    ]


def _make_base_chart(duration_s: float = 24.0, bpm: float = 120.0) -> PhigrosChart:
    """Create a realistic Route-B-shaped base chart (CameraRig + 3 WorkLines + 2 decor lines)."""
    bpm_points = [BpmPoint(time_beats=0.0, bpm=bpm)]
    end_beat = beat_from_tau(float(seconds_to_tau(duration_s, bpm_points)))

    cam = JudgeLine(
        line_id=0,
        name="CameraRig",
        father=-1,
        is_cover=0,
        event_layers=[
            EventLayer(
                layer_index=0,
                move_x=_const_kf(0.0, end_beat),
                move_y=_const_kf(0.0, end_beat),
                rotate=_const_kf(0.0, end_beat),
                alpha=_const_kf(0.0, end_beat),
                speed=_const_kf(10.0, end_beat),
            )
        ],
    )
    w1 = JudgeLine(
        line_id=1,
        name="WorkLine_1",
        father=0,
        rotate_with_father=True,
        is_cover=1,
        event_layers=[
            EventLayer(
                layer_index=0,
                move_x=_const_kf(0.0, end_beat),
                move_y=_const_kf(-240.0, end_beat),
                rotate=_const_kf(0.0, end_beat),
                alpha=_const_kf(255.0, end_beat),
                speed=_const_kf(10.0, end_beat),
            )
        ],
    )
    w2 = JudgeLine(
        line_id=2,
        name="WorkLine_2",
        father=0,
        rotate_with_father=True,
        is_cover=1,
        event_layers=[
            EventLayer(
                layer_index=0,
                move_x=_const_kf(0.0, end_beat),
                move_y=_const_kf(240.0, end_beat),
                rotate=_const_kf(180.0, end_beat),
                alpha=_const_kf(0.0, end_beat),
                speed=_const_kf(10.0, end_beat),
            )
        ],
    )
    w3 = JudgeLine(
        line_id=3,
        name="WorkLine_3",
        father=0,
        rotate_with_father=True,
        is_cover=1,
        event_layers=[
            EventLayer(
                layer_index=0,
                move_x=_const_kf(480.0, end_beat),
                move_y=_const_kf(0.0, end_beat),
                rotate=_const_kf(-90.0, end_beat),
                alpha=_const_kf(0.0, end_beat),
                speed=_const_kf(10.0, end_beat),
            )
        ],
    )
    existing_classic = JudgeLine(
        line_id=4,
        name="ExistingPillar_L",
        father=0,
        rotate_with_father=True,
        is_cover=0,
        z_order=-2,
        event_layers=[
            EventLayer(
                layer_index=0,
                move_x=_const_kf(-560.0, end_beat),
                move_y=_const_kf(0.0, end_beat),
                rotate=_const_kf(-90.0, end_beat),
                alpha=_const_kf(150.0, end_beat),
                speed=_const_kf(10.0, end_beat),
            )
        ],
    )
    existing_ext = JudgeLine(
        line_id=5,
        name="ExistingExtAccent",
        father=-1,
        rotate_with_father=True,
        is_cover=0,
        z_order=-5,
        event_layers=[
            EventLayer(
                layer_index=0,
                move_x=_const_kf(580.0, end_beat),
                move_y=_const_kf(0.0, end_beat),
                rotate=_const_kf(90.0, end_beat),
                alpha=_const_kf(130.0, end_beat),
                speed=_const_kf(10.0, end_beat),
            )
        ],
        extended=ExtendedLayer(
            scale_x=_const_kf(scale_x_for_px(180.0), end_beat),
            scale_y=_const_kf(2.0, end_beat),
            color=_const_kf(DEFAULT_EXTENDED_PALETTE[0], end_beat),
        ),
    )

    notes: list[PhigrosNote] = []
    note_types = (NoteType.TAP, NoteType.DRAG, NoteType.FLICK, NoteType.HOLD)
    for idx in range(16):
        t_s = 1.5 + idx * 1.25
        ntype = note_types[idx % len(note_types)]
        pos_x = -360.0 + (idx % 5) * 180.0
        notes.append(
            PhigrosNote(
                line_id=1,
                t=t_s,
                position_x=pos_x,
                side=Side.FRONT,
                type=ntype,
                hold_time=0.5 if ntype is NoteType.HOLD else 0.0,
                above_raw=above_from_side(Side.FRONT),
                type_raw=int(ntype),
            )
        )

    return PhigrosChart(
        lines=[cam, w1, w2, w3, existing_classic, existing_ext],
        notes=notes,
        bpm_points=bpm_points,
        meta=ChartMeta(
            name="TestSong-FSM",
            rpe_version=DEFAULT_RPE_VERSION,
            composer="UnitTest",
            charter="BeatMorph",
            level_text="Lv.15",
            difficulty=15.0,
            chart_time_s=duration_s,
        ),
    )


def _write_base_chart(tmp_path: Path) -> Path:
    post = postprocess_chart(_make_base_chart())
    chart_path = tmp_path / "source_chart.json"
    dump_rpejson(post.chart, chart_path, report=post.report)
    return chart_path


# ══════════════════════════════════════════════════════════════════════════════
# 1. StageCanvas API & Invariant Tests
# ══════════════════════════════════════════════════════════════════════════════


def test_stage_canvas_rpe140_pivot_and_classic_extended_fallback() -> None:
    base = _make_base_chart()
    assert math.isclose(
        scale_x_for_px(300.0),
        300.0 / (PRPR_DEFAULT_LINE_LENGTH_FACTOR * RPE_STAGE_HALF_WIDTH),
        rel_tol=1e-9,
    )

    def _author(canvas: StageCanvas) -> None:
        # Interleave extended and classic lines intentionally to verify bit-exact prefix fallback.
        ext = canvas.add_extended_line("PeriphBeam_L", father=-1, z_order=-5)
        ext.pose(
            6.0,
            6.8,
            x=-0.86 * RPE_STAGE_HALF_WIDTH,
            y=(-180.0, 180.0),
            rot=-90.0,
            easing=EASE_OUT_CIRC,
        )
        ext.scale_x(6.0, 6.8, scale_x_for_px(160.0), scale_x_for_px(240.0))
        ext.scale_y(6.0, 6.8, 2.2, 1.5)
        ext.color(6.0, 6.8, DEFAULT_EXTENDED_PALETTE[0], DEFAULT_EXTENDED_PALETTE[2])
        ext.fade_pulse(6.0, hold_s=0.35, fade_out_s=0.35, peak_alpha=150.0)

        pivot = canvas.add_pivot_rig("OrbitalHub", father=0)
        pivot.rotate(8.0, 16.0, 0.0, 360.0, easing=EASE_IN_OUT_SINE)
        for k in range(3):
            spoke = canvas.add_classic_line(f"Spoke_{k + 1}", father=pivot, z_order=-2)
            ang = k * 120.0
            spoke.pose(
                8.0,
                16.0,
                x=220.0 * math.cos(math.radians(ang)),
                y=220.0 * math.sin(math.radians(ang)),
                rot=ang + 90.0,
            )
            spoke.fade_pulse(8.0, hold_s=7.2, fade_out_s=0.6, peak_alpha=140.0)

        canvas.add_rag_clip(
            default_builtin_rag_index(),
            "builtin_framed_breath",
            start_s=16.5,
            duration_s=5.0,
            alpha_scale=0.80,
            mirror_x=True,
        )
        canvas.add_camera_offset(8.0, 8.5, dy=(0.0, 22.0), drot=(0.0, 3.5), easing=EASE_OUT_CIRC)
        canvas.add_camera_offset(8.5, 9.5, dy=(22.0, 0.0), drot=(3.5, 0.0), easing=EASE_IN_OUT_SINE)

    c_ext = StageCanvas(base, enable_extended=True)
    _author(c_ext)
    chart_ext, rep_ext = c_ext.build()

    c_classic = StageCanvas(base, enable_extended=False)
    _author(c_classic)
    chart_classic, rep_classic = c_classic.build()

    assert rep_ext.is_legal
    assert rep_classic.is_legal
    assert chart_ext.meta.rpe_version == DEFAULT_RPE_VERSION
    assert chart_classic.meta.rpe_version == DEFAULT_RPE_VERSION

    starts_zero_ext, l1_ok_ext = _check_rpe_track_invariants(chart_ext)
    starts_zero_cls, l1_ok_cls = _check_rpe_track_invariants(chart_classic)
    assert starts_zero_ext
    assert l1_ok_ext
    assert starts_zero_cls
    assert l1_ok_cls

    # PivotRig stays invisible (alpha=0) and rotates its children.
    pivot_line = next(ln for ln in chart_ext.lines if ln.name == "OrbitalHub")
    taus = np.asarray(seconds_to_tau([10.0, 12.0], chart_ext.bpm_points), dtype=np.float64)
    world = sample_world_tracks(chart_ext, taus).numpy()
    assert float(np.max(world[pivot_line.line_id, :, 3])) == 0.0
    assert (
        abs(float(world[pivot_line.line_id, 1, 2]) - float(world[pivot_line.line_id, 0, 2])) > 20.0
    )

    # Strict classic fallback: zero extended lines in `chart_classic` and bit-exact classic prefix!
    ext_lines_in_classic = [
        ln
        for ln in chart_classic.lines
        if ln.extended.scale_x or ln.extended.scale_y or ln.extended.color
    ]
    ext_lines_in_full = [
        ln
        for ln in chart_ext.lines
        if ln.extended.scale_x or ln.extended.scale_y or ln.extended.color
    ]
    assert len(ext_lines_in_classic) == 0
    assert len(ext_lines_in_full) == 2  # ExistingExtAccent + PeriphBeam_L
    assert len(chart_ext.lines) == len(chart_classic.lines) + 2
    for idx in range(len(chart_classic.lines)):
        assert chart_classic.lines[idx].model_dump(mode="json") == chart_ext.lines[idx].model_dump(
            mode="json"
        )
    assert chart_ext.sorted_notes() == base.sorted_notes()
    assert chart_classic.sorted_notes() == base.sorted_notes()


def test_stage_canvas_enforces_classic_extended_and_pivot_guards() -> None:
    base = _make_base_chart()
    canvas = StageCanvas(base, enable_extended=True)
    classic = canvas.add_classic_line("PureClassic")
    with pytest.raises(ValueError, match="add_extended_line"):
        classic.scale_x(1.0, 2.0, 0.2, 0.3)
    with pytest.raises(ValueError, match="add_extended_line"):
        classic.scale_y(1.0, 2.0, 2.0)
    with pytest.raises(ValueError, match="add_extended_line"):
        classic.color(1.0, 2.0, (128, 212, 245))

    pivot = canvas.add_pivot_rig("Hub")
    with pytest.raises(ValueError, match="invisible"):
        pivot.alpha(1.0, 2.0, 120.0)
    with pytest.raises(ValueError, match="invisible"):
        pivot.fade_pulse(1.0, hold_s=1.0, fade_out_s=0.5)

    ext = canvas.add_extended_line("ExtParent")
    with pytest.raises(ValueError, match="classic fallback"):
        canvas.add_classic_line("BadChild", father=ext)


def test_mute_existing_decor_in_range_is_surgical() -> None:
    base = _make_base_chart(duration_s=24.0)
    canvas = StageCanvas(base, enable_extended=True)
    canvas.mute_existing_decor_in_range(8.0, 14.0, fade_s=0.10)
    chart, report = canvas.build()
    assert report.is_legal

    pillar = next(ln for ln in chart.lines if ln.name == "ExistingPillar_L")
    sample_ts = np.array([3.0, 10.0, 12.0, 18.0], dtype=np.float64)
    taus = np.asarray(seconds_to_tau(sample_ts, chart.bpm_points), dtype=np.float64)
    world = sample_world_tracks(chart, taus).numpy()
    alphas = world[pillar.line_id, :, 3]
    assert alphas[0] == pytest.approx(150.0, abs=1.0)
    assert alphas[1] == pytest.approx(0.0, abs=1e-3)
    assert alphas[2] == pytest.approx(0.0, abs=1e-3)
    assert alphas[3] == pytest.approx(150.0, abs=1.0)


# ══════════════════════════════════════════════════════════════════════════════
# 2. ChoreoWorkspace Security, Rollback, Subprocess Compile & Render Tests
# ══════════════════════════════════════════════════════════════════════════════


def test_workspace_jail_snapshots_rollback_and_compile_errors(tmp_path: Path) -> None:
    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "ws", chart_path=src_chart)

    # Path jail blocks traversal, absolute paths, and immutable base/config files.
    with pytest.raises(WorkspaceSecurityError):
        ws.read_file("../source_chart.json")
    with pytest.raises(WorkspaceSecurityError):
        ws.read_file(str(src_chart))
    with pytest.raises(WorkspaceSecurityError):
        ws.edit_file("base_chart.json", "{", "{}")
    with pytest.raises(WorkspaceSecurityError):
        ws.edit_file("audio_outline.json", "duration_s", "x")
    with pytest.raises(WorkspaceSecurityError):
        ws.edit_file(".history/v000_choreography.py", "def", "def")

    # Initial read & grep & audio inspect work cleanly.
    read_res = ws.read_file("choreography.py", start_line=1, end_line=80)
    assert "def build_choreography" in read_res["content"]
    grep_res = ws.grep_file("build_choreography")
    assert grep_res["total_matches"] >= 1
    aud = ws.inspect_audio(2.0, 12.0)
    assert aud["total_notes_in_span"] > 0
    assert len(aud["onset_peaks"]) > 0

    # Edit introduces a syntax error -> snapshot created, compile_and_check catches SyntaxError!
    edit_res = ws.edit_file(
        "choreography.py",
        "    _ = context",
        "    _ = context\n    def broken(:",
    )
    assert edit_res["snapshot"] == "v001_choreography.py"
    assert ws.dirty

    bad_report = ws.compile_and_check(enable_extended=True)
    assert not bad_report["ok"]
    assert bad_report["error_type"] == "SyntaxError"
    assert "choreography.py" in bad_report["traceback"]

    # Rollback restores clean pre-edit script -> compile_and_check passes!
    rb = ws.rollback()
    assert rb["restored_snapshot"] == "v001_choreography.py"
    good_report = ws.compile_and_check(enable_extended=True)
    assert good_report["ok"]
    assert good_report["legal"]
    assert good_report["notes_preserved"]
    assert good_report["rpe_version"] == DEFAULT_RPE_VERSION
    assert good_report["all_tracks_start_at_zero"]
    assert good_report["l1_no_alpha_speed"]
    assert good_report["extended_classic_fallback_ok"]
    assert "ray_cross_close_aw" in good_report
    assert "vis_work_ge3_frac" in good_report
    assert "max_parallel_bright" in good_report

    # Render preview generates valid non-empty PNG!
    preview = ws.render_preview([2.0, 6.0, 12.0, 18.0], show_notes=True)
    assert preview.image_path.is_file()
    png_bytes = preview.image_path.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 8_000
    assert len(preview.frame_summaries) == 4


def test_workspace_compile_catches_note_mutation_and_fallback_mismatch(tmp_path: Path) -> None:
    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "ws_bad_notes", chart_path=src_chart)

    # Attempting to tamper with canvas.base_chart notes fails `notes_preserved` check!
    ws.edit_file(
        "choreography.py",
        "    _ = context",
        "    _ = context\n    canvas.base_chart = canvas.base_chart.model_copy(update={'notes': []})",
    )
    rep = ws.compile_and_check(enable_extended=True)
    assert not rep["ok"]
    assert rep["notes_preserved"] is False
    assert rep["n_notes_compiled"] == 0
    assert rep["n_notes_base"] > 0


# ══════════════════════════════════════════════════════════════════════════════
# 3. Full 6-Turn Multimodal FSM Agent Loop Test (OpenAI-compat + PNG Vision)
# ══════════════════════════════════════════════════════════════════════════════


def _openai_tool_response(calls: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                        for cid, name, args in calls
                    ],
                }
            }
        ]
    }


def test_full_six_turn_multimodal_fsm_agent_loop(tmp_path: Path) -> None:
    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "ws_fsm", chart_path=src_chart)

    captured_payloads: list[dict[str, Any]] = []

    broken_snippet = """    _ = context
    canvas.mute_existing_decor_in_range(6.0, 14.0)
    pivot = canvas.add_pivot_rig("ChorusHub", father=0
    pivot.rotate(6.0, 14.0, 0.0, 180.0, easing=EASE_IN_OUT_SINE)"""

    fixed_snippet = """    _ = context
    canvas.mute_existing_decor_in_range(6.0, 14.0)
    pivot = canvas.add_pivot_rig("ChorusHub", father=0)
    pivot.rotate(6.0, 14.0, 0.0, 180.0, easing=EASE_IN_OUT_SINE)
    for k in range(2):
        spoke = canvas.add_classic_line(f"ChorusSpoke_{k + 1}", father=pivot, z_order=-2)
        ang = 45.0 + 90.0 * k
        ox, oy = polar_offset(240.0, ang)
        spoke.pose(6.0, 14.0, x=ox, y=oy, rot=ang + 90.0)
        spoke.fade_pulse(6.0, hold_s=7.2, fade_out_s=0.6, peak_alpha=138.0)
    for idx, side in enumerate((-1.0, 1.0)):
        t_on = 5.2 + idx * 0.35
        beam = canvas.add_extended_line(f"PeriphPulse_{idx}", father=-1, z_order=-5)
        beam.pose(t_on, t_on + 0.65, x=side * 0.88 * RPE_STAGE_HALF_WIDTH, y=(-160.0, 160.0), rot=side * 90.0)
        beam.scale_x(t_on, t_on + 0.65, scale_x_for_px(150.0), scale_x_for_px(210.0), easing=EASE_OUT_CIRC)
        beam.scale_y(t_on, t_on + 0.65, 2.0, 1.4)
        beam.color(t_on, t_on + 0.65, DEFAULT_EXTENDED_PALETTE[0], DEFAULT_EXTENDED_PALETTE[2])
        beam.fade_pulse(t_on, hold_s=0.22, fade_out_s=0.35, peak_alpha=145.0)"""

    scripted_turns: list[dict[str, Any]] = [
        # Turn 1 (INIT -> INSPECT): inspect_audio + read_file
        _openai_tool_response(
            [
                ("c1a", "inspect_audio", {"start_s": 5.0, "end_s": 15.0}),
                ("c1b", "read_file", {"path": "choreography.py", "start_line": 1, "end_line": 80}),
            ]
        ),
        # Turn 2 (INSPECT -> EDIT): intentional syntax error + compile_and_check -> stays EDIT!
        _openai_tool_response(
            [
                (
                    "c2a",
                    "edit_file",
                    {
                        "path": "choreography.py",
                        "target": "    _ = context",
                        "replacement": broken_snippet,
                    },
                ),
                ("c2b", "compile_and_check", {"enable_extended": True}),
            ]
        ),
        # Turn 3 (EDIT): self-correct syntax error with edit_file!
        _openai_tool_response(
            [
                (
                    "c3a",
                    "edit_file",
                    {
                        "path": "choreography.py",
                        "target": broken_snippet,
                        "replacement": fixed_snippet,
                    },
                ),
            ]
        ),
        # Turn 4 (EDIT -> VERIFY): compile_and_check passes!
        _openai_tool_response([("c4a", "compile_and_check", {"enable_extended": True})]),
        # Turn 5 (VERIFY -> VISUAL_REVIEW): render_preview generates real PNG!
        _openai_tool_response(
            [("c5a", "render_preview", {"timestamps": [5.4, 7.5, 10.5, 13.5], "show_notes": True})]
        ),
        # Turn 6 (VISUAL_REVIEW -> DONE): finish after visually reviewing PNG!
        _openai_tool_response(
            [
                (
                    "c6a",
                    "finish",
                    {
                        "summary": (
                            "Replaced 6-14s decor with a 2-spoke PivotRig diamond plus "
                            "peripheral antiphonal cyan/amber extended pulses at 5.2-6.2s."
                        )
                    },
                )
            ]
        ),
    ]

    def mock_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        _ = url, headers, timeout_s
        turn_idx = len(captured_payloads)
        captured_payloads.append(payload)
        return scripted_turns[turn_idx]

    cfg = AgentLLMConfig(
        provider=AgentProvider.OPENAI_COMPAT,
        model="mock-frontier-vlm",
        max_steps=10,
        enable_vision=True,
        enable_extended=True,
    )
    agent = ChoreographyFSMAgent(ws, cfg, transport=mock_transport)
    result = agent.run(
        "Replace 6-14s with a clean rotating orbital rig and peripheral buildup pulses."
    )

    assert result.state is AgentState.DONE
    assert result.steps_used == 6
    assert result.state_history == (
        AgentState.INIT,
        AgentState.INSPECT,
        AgentState.EDIT,
        AgentState.VERIFY,
        AgentState.VISUAL_REVIEW,
        AgentState.DONE,
    )

    # Verify Turn 2 failed compile with SyntaxError & stayed in EDIT.
    turn2_compile = next(
        rec for rec in result.trace if rec.step == 2 and rec.tool_name == "compile_and_check"
    )
    assert not turn2_compile.ok
    assert turn2_compile.output_summary["error_type"] == "SyntaxError"
    assert turn2_compile.state_after is AgentState.EDIT

    # Verify Turn 4 compile passed with legal=True and notes_preserved=True.
    turn4_compile = next(
        rec for rec in result.trace if rec.step == 4 and rec.tool_name == "compile_and_check"
    )
    assert turn4_compile.ok
    assert turn4_compile.output_summary["legal"] is True
    assert turn4_compile.output_summary["notes_preserved"] is True
    assert turn4_compile.output_summary["extended_classic_fallback_ok"] is True

    # Verify Turn 6 payload actually contained the base64 PNG image from Turn 5!
    assert len(captured_payloads) == 6
    turn6_messages = captured_payloads[5]["messages"]
    image_urls = [
        part["image_url"]["url"]
        for msg in turn6_messages
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    assert len(image_urls) == 1
    assert image_urls[0].startswith("data:image/png;base64,")
    assert len(image_urls[0]) > 10_000

    # Verify exported `chart.json` is valid, legal, preserves notes, and has new lines!
    assert result.final_chart_path is not None
    assert result.final_chart_path.is_file()
    final_chart = parse_rpejson(
        result.final_chart_path.read_bytes(), ChartSource(chart_file="chart.json")
    )
    base_chart = _make_base_chart()
    assert len(final_chart.notes) == len(base_chart.notes)
    line_names = {ln.name for ln in final_chart.lines}
    assert {
        "ChorusHub",
        "ChorusSpoke_1",
        "ChorusSpoke_2",
        "PeriphPulse_0",
        "PeriphPulse_1",
    } <= line_names
    starts_zero, l1_ok = _check_rpe_track_invariants(final_chart)
    assert starts_zero
    assert l1_ok


# ══════════════════════════════════════════════════════════════════════════════
# 4. Guards, Finish Rejection, Gemini Native, Text Fallback & SKILL.md Tests
# ══════════════════════════════════════════════════════════════════════════════


def test_finish_rejected_when_dirty_and_registry_schemas(tmp_path: Path) -> None:
    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "ws_finish", chart_path=src_chart)
    reg = ChoreoToolRegistry(ws)

    # Schema sanity for OpenAI & Gemini exports.
    oa_tools = reg.openai_tools()
    gem_tools = reg.gemini_tools()
    assert tuple(t["function"]["name"] for t in oa_tools) == TOOL_NAMES
    assert tuple(d["name"] for d in gem_tools[0]["functionDeclarations"]) == TOOL_NAMES

    # Calling finish before compile_and_check MUST be rejected!
    res_early = reg.execute("finish", {"summary": "Tried finishing early."})
    assert not res_early.ok
    assert "compile_and_check" in res_early.output["error"]

    # After compile_and_check passes, editing again makes workspace dirty -> finish rejected again!
    res_ok_compile = reg.execute("compile_and_check", {"enable_extended": True})
    assert res_ok_compile.ok
    res_edit = reg.execute(
        "edit_file",
        {
            "path": "choreography.py",
            "target": "    _ = context",
            "replacement": "    _ = context\n    canvas.add_classic_line('ExtraLine')",
        },
    )
    assert res_edit.ok
    res_dirty_finish = reg.execute("finish", {"summary": "Dirty finish."})
    assert not res_dirty_finish.ok
    assert res_dirty_finish.output["dirty"] is True

    # Re-compiling clears dirty flag -> finish succeeds and exports chart.json!
    assert reg.execute("compile_and_check", {"enable_extended": True}).ok
    res_final = reg.execute("finish", {"summary": "Verified finish."})
    assert res_final.ok
    assert res_final.output["finished"] is True
    assert Path(res_final.output["chart_path"]).is_file()


def test_gemini_native_inline_data_vision_and_text_json_fallback(tmp_path: Path) -> None:
    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "ws_gem", chart_path=src_chart)

    gem_payloads: list[dict[str, Any]] = []
    gem_responses: list[dict[str, Any]] = [
        # Turn 1: native Gemini functionCall -> compile_and_check
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "compile_and_check",
                                    "args": {"enable_extended": True},
                                }
                            }
                        ],
                    }
                }
            ]
        },
        # Turn 2: text JSON fallback (testing models without strict functionCall!) -> render_preview
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "text": '```json\n{"tool": "render_preview", "arguments": {"timestamps": [4.0, 12.0]}}\n```'
                            }
                        ],
                    }
                }
            ]
        },
        # Turn 3: native Gemini functionCall -> finish
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "finish",
                                    "args": {"summary": "Gemini review OK."},
                                }
                            }
                        ],
                    }
                }
            ]
        },
    ]

    def mock_gem(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        _ = headers, timeout_s
        assert ":generateContent" in url
        idx = len(gem_payloads)
        gem_payloads.append(payload)
        return gem_responses[idx]

    agent = ChoreographyFSMAgent(
        ws,
        AgentLLMConfig(provider=AgentProvider.GEMINI_NATIVE, model="gemini-2.5-flash", max_steps=6),
        transport=mock_gem,
    )
    res = agent.run("Verify and preview base chart.")
    assert res.state is AgentState.DONE
    assert res.state_history == (
        AgentState.INIT,
        AgentState.INSPECT,
        AgentState.VERIFY,
        AgentState.VISUAL_REVIEW,
        AgentState.DONE,
    )

    # Confirm Turn 3 Gemini request attached PNG via `inline_data`.
    turn3_contents = gem_payloads[2]["contents"]
    inline_imgs = [
        part["inline_data"]
        for turn in turn3_contents
        for part in turn.get("parts", [])
        if isinstance(part, dict) and "inline_data" in part
    ]
    assert len(inline_imgs) == 1
    assert inline_imgs[0]["mime_type"] == "image/png"
    assert len(inline_imgs[0]["data"]) > 8_000


def test_duplicate_guard_and_failure_auto_rollback(tmp_path: Path) -> None:
    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "ws_dup", chart_path=src_chart)
    pristine_code = (ws.work_dir / "choreography.py").read_text(encoding="utf-8")

    # Turn 1 introduces a broken edit; Turns 2..4 repeat the exact same compile_and_check call!
    step_counter = {"n": 0}

    def stuck_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        _ = url, headers, payload, timeout_s
        step_counter["n"] += 1
        if step_counter["n"] == 1:
            return _openai_tool_response(
                [
                    (
                        "e1",
                        "edit_file",
                        {
                            "path": "choreography.py",
                            "target": "    _ = context",
                            "replacement": "    _ = context\n    invalid syntax !!!",
                        },
                    )
                ]
            )
        return _openai_tool_response([("dup", "compile_and_check", {"enable_extended": True})])

    agent = ChoreographyFSMAgent(
        ws,
        AgentLLMConfig(max_steps=8, max_duplicate_repeats=2, rollback_on_failure=True),
        transport=stuck_transport,
    )
    res = agent.run("Break and loop.")
    assert res.state is AgentState.FAILED
    assert "duplicate" in (res.error or "").lower()
    assert res.rolled_back is True
    # Workspace choreography.py must have been restored cleanly to pristine v000!
    assert (ws.work_dir / "choreography.py").read_text(encoding="utf-8") == pristine_code


def test_skill_markdown_loads_cleanly() -> None:
    skill_p = default_skill_path()
    assert skill_p.is_file()
    raw = skill_p.read_text(encoding="utf-8")
    assert raw.startswith("---")
    assert "name: phigros-choreography-editor" in raw
    assert "description:" in raw

    prompt = load_skill_prompt()
    assert not prompt.startswith("---")
    assert "StageCanvas" in prompt
    assert "compile_and_check" in prompt
    assert "render_preview" in prompt
    assert "PERIPHERAL_INNER_X_PX" in prompt
    assert f"{PERIPHERAL_INNER_X_PX:.1f}" in prompt or "0.62 * 675" in prompt
    assert str(int(RPE_ALPHA_MAX)) in prompt
    assert str(int(RPE_STAGE_HALF_HEIGHT)) in prompt
    assert str(EASE_IN_CUBIC) in prompt


def test_cli_agent_init_and_parser(tmp_path: Path) -> None:
    from beatmorph_liner.cli import build_parser, main

    src_chart = _write_base_chart(tmp_path)
    ws_dir = tmp_path / "cli_ws"
    rc = main(["agent-init", "--chart", str(src_chart), "--work-dir", str(ws_dir)])
    assert rc == 0
    assert (ws_dir / "base_chart.json").is_file()
    assert (ws_dir / "choreography.py").is_file()
    assert (ws_dir / "audio_outline.json").is_file()

    parsed = build_parser().parse_args(
        [
            "agent-edit",
            "--work-dir",
            str(ws_dir),
            "--instruction",
            "Add a clean peripheral pulse.",
            "--provider",
            "local_gguf",
            "--base-url",
            "http://127.0.0.1:18084/v1",
            "--model",
            "LFM3-Omni-2B-Q8_0",
            "--max-steps",
            "6",
            "--no-vision",
        ]
    )
    assert parsed.command == "agent-edit"
    assert parsed.provider == "local_gguf"
    assert parsed.max_steps == 6
    assert parsed.no_vision is True

    parsed_ds = build_parser().parse_args(
        [
            "agent-edit",
            "--work-dir",
            str(ws_dir),
            "--instruction",
            "Inspect visual frames and refine orbital spacing.",
            "--provider",
            "deepseek",
        ]
    )
    assert parsed_ds.provider == "deepseek"
    assert parsed_ds.no_vision is False


def test_deepseek_flash_provider_env_vision_and_reasoning_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from beatmorph_liner.agent.workspace import _build_safe_subprocess_env
    from beatmorph_liner.route_b.omni_client import OmniClientConfig, OmniProvider

    monkeypatch.delenv("BEATMORPH_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("BEATMORPH_OMNI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test-secret")

    # 1. Native `AgentProvider.DEEPSEEK` defaults & env key resolution
    cfg = AgentLLMConfig(provider=AgentProvider.DEEPSEEK, max_steps=8, enable_vision=True)
    assert cfg.resolved_base_url() == "https://api.deepseek.com/v1"
    assert cfg.resolved_model() == "deepseek-flash"
    assert cfg.resolved_api_key() == "sk-ds-test-secret"

    # 2. `OPENAI_COMPAT` targeting deepseek-flash also resolves `$DEEPSEEK_API_KEY`
    compat_cfg = AgentLLMConfig(
        provider=AgentProvider.OPENAI_COMPAT,
        base_url="https://api.deepseek.com/v1",
        model="deepseek-flash",
    )
    assert compat_cfg.resolved_api_key() == "sk-ds-test-secret"

    omni_cfg = OmniClientConfig(
        provider=OmniProvider.OPENAI_COMPAT,
        base_url="https://api.deepseek.com/v1",
        model="deepseek-flash",
    )
    assert omni_cfg.resolved_api_key() == "sk-ds-test-secret"

    # 3. Subprocess compilation env MUST scrub `DEEPSEEK_API_KEY`
    safe_env = _build_safe_subprocess_env()
    assert "DEEPSEEK_API_KEY" not in safe_env

    # 4. End-to-end visual FSM loop verifying Bearer header, reasoning_content preservation,
    #    and PNG `image_url` injection after `render_preview`
    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "ds_ws", chart_path=src_chart)
    seen_urls: list[str] = []
    seen_headers: list[dict[str, str]] = []
    seen_payloads: list[dict[str, Any]] = []

    def ds_transport(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        seen_urls.append(url)
        seen_headers.append(dict(headers))
        seen_payloads.append(json.loads(json.dumps(payload)))
        step = len(seen_payloads)
        if step == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Inspect choreography.py before editing.",
                            "tool_calls": [
                                {
                                    "id": "ds_c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "choreography.py",
                                                "start_line": 1,
                                                "end_line": 80,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if step == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Add a clean classic orbital spoke.",
                            "tool_calls": [
                                {
                                    "id": "ds_c2",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "choreography.py",
                                                "target": "    _ = context",
                                                "replacement": (
                                                    "    _ = context\n"
                                                    "    ln = canvas.add_classic_line('DS_Spoke', father=0, z_order=-2)\n"
                                                    "    ln.pose(4.0, 8.0, x=0.0, y=180.0, rot=0.0)\n"
                                                    "    ln.fade_pulse(4.0, hold_s=3.0, fade_out_s=0.5, peak_alpha=130.0)"
                                                ),
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        if step == 3:
            return _openai_tool_response(
                [("ds_c3", "compile_and_check", {"enable_extended": True})]
            )
        if step == 4:
            return _openai_tool_response(
                [("ds_c4", "render_preview", {"timestamps": [5.0, 6.5], "show_notes": True})]
            )
        return _openai_tool_response(
            [("ds_c5", "finish", {"summary": "Verified visual frame cleanly with deepseek-flash."})]
        )

    agent = ChoreographyFSMAgent(ws, cfg, transport=ds_transport)
    res = agent.run("Add a subtle classic upper frame line and visually verify it.")
    assert res.state is AgentState.DONE
    assert res.rolled_back is False
    assert seen_urls[0] == "https://api.deepseek.com/v1/chat/completions"
    assert seen_headers[0]["Authorization"] == "Bearer sk-ds-test-secret"
    assert seen_payloads[0]["model"] == "deepseek-flash"

    # Verify `reasoning_content` preserved in step-2 message history
    step2_assistant_msgs = [m for m in seen_payloads[1]["messages"] if m.get("role") == "assistant"]
    assert step2_assistant_msgs
    assert (
        step2_assistant_msgs[0].get("reasoning_content")
        == "Inspect choreography.py before editing."
    )

    # Verify step-5 request received the rendered PNG contact sheet as base64 `image_url`
    step5_user_msgs = [m for m in seen_payloads[4]["messages"] if m.get("role") == "user"]
    assert any(
        isinstance(m.get("content"), list)
        and any(
            isinstance(part, dict)
            and part.get("type") == "image_url"
            and str(part.get("image_url", {}).get("url", "")).startswith("data:image/png;base64,")
            for part in m["content"]
        )
        for m in step5_user_msgs
    )
    assert seen_payloads[0].get("stream") is True


def test_openai_sse_stream_reassembly_with_reasoning_and_tool_calls() -> None:
    from beatmorph_liner.agent.fsm_agent import _parse_openai_sse_stream

    sse_lines = [
        b": keep-alive\n",
        b"\n",
        b'data: {"model":"deepseek-flash","choices":[{"index":0,"delta":{"reasoning_content":"Check "}}]}\n',
        b'data: {"model":"deepseek-flash","choices":[{"index":0,"delta":{"reasoning_content":"lines."}}]}\n',
        b'data: {"model":"deepseek-flash","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\\"path\\": "}}]}}]}\n',
        b'data: {"model":"deepseek-flash","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"choreography.py\\"}"}}]}}]}\n',
        b'data: {"model":"deepseek-flash","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":25,"completion_tokens_details":{"reasoning_tokens":12}}}\n',
        b"data: [DONE]\n",
    ]
    parsed = _parse_openai_sse_stream(sse_lines)
    msg = parsed["choices"][0]["message"]
    assert parsed["model"] == "deepseek-flash"
    assert msg["reasoning_content"] == "Check lines."
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["id"] == "c1"
    assert msg["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"path": "choreography.py"}
    assert parsed["usage"]["completion_tokens_details"]["reasoning_tokens"] == 12


def test_initial_cover_art_vision_injection(tmp_path: Path) -> None:
    from PIL import Image

    src_chart = _write_base_chart(tmp_path)
    ws = ChoreoWorkspace.init_from_chart(tmp_path / "cover_ws", chart_path=src_chart)
    cover_p = tmp_path / "cover.png"
    Image.new("RGB", (64, 36), color=(18, 42, 68)).save(cover_p)

    seen: list[dict[str, Any]] = []

    def cover_transport(
        _url: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
        _timeout: float,
    ) -> dict[str, Any]:
        seen.append(json.loads(json.dumps(payload)))
        step = len(seen)
        if step == 1:
            return _openai_tool_response([("c1", "compile_and_check", {"enable_extended": True})])
        return _openai_tool_response([("c2", "finish", {"summary": "Cover-art inspected."})])

    agent = ChoreographyFSMAgent(
        ws,
        AgentLLMConfig(provider=AgentProvider.DEEPSEEK, api_key="sk-test", enable_vision=True),
        transport=cover_transport,
    )
    res = agent.run("Choreograph matching the cover art palette.", initial_images=[cover_p])
    assert res.state is AgentState.DONE
    user_msg = seen[0]["messages"][1]
    assert isinstance(user_msg["content"], list)
    assert any(
        isinstance(part, dict)
        and part.get("type") == "image_url"
        and str(part.get("image_url", {}).get("url", "")).startswith("data:image/png;base64,")
        for part in user_msg["content"]
    )
