"""Route B v3 纯 CPU 单元测试（AST 公式沙盒 + 8 经典/5 扩展算子 + 完美回退 + RAG + 秒级重编）。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from beatmorph_liner.audio_tokens import TempoEstimate
from beatmorph_liner.route_b import (
    DEFAULT_EXTENDED_PALETTE,
    DEFAULT_RPE_VERSION,
    EXTENDED_MAX_ALPHA,
    EXTENDED_MAX_SINGLE_PULSE_S,
    MAX_CLASSIC_FREE_SLOTS,
    MAX_CLASSIC_PIVOT_RIGS,
    MAX_EXTENDED_SLOTS,
    MAX_PIVOT_CHILD_SLOTS,
    STAGE_CRADLE_V,
    STAGE_TOP_BOTTOM,
    ChoreographyDirectorPlan,
    ClassicSceneOp,
    DecorSceneCue,
    ExprSandboxError,
    ExtendedAccentOp,
    ExtendedPlacementPhase,
    HumanMotifRagIndex,
    ParametricExprSpec,
    PeripheralZone,
    RouteBGenerationResult,
    RouteBPrediction,
    StageArchetype,
    TemporalSymmetryMode,
    VisualChannel,
    WorkStageOverride,
    analyze_audio_structure,
    build_default_v3_cues,
    compile_final_chart,
    compile_rag_clip_to_lines,
    compile_working_rig,
    default_builtin_rag_index,
    direct_from_mert_ssm,
    evaluate_parametric_spec,
    is_point_in_peripheral_zone,
    is_point_outside_sacred_center,
    plan_stage_windows,
    recompile_decor_only,
    validate_expr,
    verify_father_dag_acyclic,
)

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    BpmPoint,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
    above_from_side,
)
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import seconds_to_tau
from beatmorph.io.formats.rpejson import write_rpejson


def _make_structured_mert(
    duration_s: float = 64.0, feat_dim: int = 1024, seed: int = 11
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rate = float(MERT_FRAME_RATE_HZ)
    n_frames = round(duration_s * rate)
    t_s = np.arange(n_frames, dtype=np.float64) / rate
    v_intro = rng.normal(0.0, 0.4, size=(feat_dim,))
    v_verse = rng.normal(0.0, 1.0, size=(feat_dim,))
    v_chorus = rng.normal(0.0, 1.8, size=(feat_dim,))
    v_intro = v_intro / float(np.linalg.norm(v_intro))
    v_verse = v_verse / float(np.linalg.norm(v_verse))
    v_chorus = v_chorus / float(np.linalg.norm(v_chorus))
    emb = np.zeros((n_frames, feat_dim), dtype=np.float32)
    for i, ts in enumerate(t_s):
        if ts < 10.0:
            emb[i] = (0.6 * v_intro + rng.normal(0.0, 0.04, size=(feat_dim,))).astype(np.float32)
        elif ts < 26.0 or (42.0 <= ts < 52.0):
            emb[i] = (1.4 * v_verse + rng.normal(0.0, 0.12, size=(feat_dim,))).astype(np.float32)
        else:
            emb[i] = (2.5 * v_chorus + rng.normal(0.0, 0.25, size=(feat_dim,))).astype(np.float32)
    pulse = np.ones(feat_dim, dtype=np.float32) / math.sqrt(feat_dim)
    for bf in range(round(10.0 * rate), n_frames, round(0.5 * rate)):
        emb[bf] += 2.0 * pulse
    return emb


def _make_prediction(n_steps: int, duration_s: float) -> RouteBPrediction:
    t = np.linspace(0.0, duration_s, n_steps, dtype=np.float32)
    cam = np.stack(
        [
            0.16 * np.sin(2.0 * math.pi * t / 10.0),
            0.12 * np.cos(2.0 * math.pi * t / 8.0),
            0.22 * np.sin(2.0 * math.pi * t / 12.0),
            0.10 * np.sin(2.0 * math.pi * t / 6.0),
        ],
        axis=-1,
    )
    work_pose = np.zeros((n_steps, 3, 3), dtype=np.float32)
    work_pose[:, 0, 1] = -0.45 + 0.06 * np.sin(2.0 * math.pi * t / 5.0)
    work_vis = np.ones((n_steps, 3), dtype=np.float32) * 0.9
    work_act = np.zeros((n_steps, 3), dtype=np.float32)
    work_act[:, 0] = 0.95
    g8_prob = (0.5 + 0.4 * np.sin(2.0 * math.pi * t / 2.0)).astype(np.float32)
    g8_params = np.stack(
        [
            np.full(n_steps, 0.65, dtype=np.float32),
            np.sin(t).astype(np.float32),
            np.cos(t).astype(np.float32),
            np.full(n_steps, 0.4, dtype=np.float32),
        ],
        axis=-1,
    )
    return RouteBPrediction(
        duration_s=duration_s,
        n_steps=n_steps,
        cam_pose=cam,
        work_pose=work_pose,
        work_vis_prob=work_vis,
        work_active_prob=work_act,
        g8_trigger_prob=g8_prob,
        g8_params=g8_params,
    )


def _populate_synthetic_notes(template: PhigrosChart, duration_s: float) -> PhigrosChart:
    notes: list[PhigrosNote] = []
    front_above = above_from_side(Side.FRONT)
    t_s = 1.0
    idx = 0
    while t_s < duration_s - 1.5:
        notes.append(
            PhigrosNote(
                line_id=1,
                t=round(t_s, 3),
                position_x=round(-320.0 + 160.0 * (idx % 5), 1),
                type=NoteType.TAP,
                side=Side.FRONT,
                type_raw=int(NoteType.TAP),
                above_raw=front_above,
                speed=1.0,
            )
        )
        t_s += 0.5
        idx += 1
    return template.model_copy(update={"notes": notes})


def test_expr_sandbox_security_and_peripheral_projection() -> None:
    """AST 公式沙盒应准确求值全部白名单函数、拦截全部恶意语法、并强制余光投影。"""
    spec = ParametricExprSpec(
        n_lines=4,
        x_expr="lerp(-300, 300, idx_norm) + 40 * sin(2 * pi * u + beat * 0.2)",
        y_expr="clamp(120 * cos(pi * u) + 50 * sign(k - 1.5) + sqrt(abs(energy)), -350, 350)",
        rot_expr="min(60, max(-60, 25 * tan(0.4 * u) + pow(2, 2) - exp(0.1 * u)))",
        alpha_expr="150 * smoothstep(0.0, 0.25, u) * smoothstep(1.0, 0.75, u)",
        sample_hz=8.0,
    )
    res_classic = evaluate_parametric_spec(spec, duration_s=4.0, bpm_approx=120.0)
    assert res_classic.x_px.shape[0] == 4
    assert res_classic.scale_x is None
    assert res_classic.scale_y is None
    assert np.all(np.isfinite(res_classic.x_px))
    assert np.all(np.isfinite(res_classic.rot_deg))
    assert float(np.max(res_classic.alpha)) <= float(RPE_ALPHA_MAX)

    # 恶意/越权 AST 必须全部被拒绝
    unsafe_exprs = [
        "__import__('os').system('echo hi')",
        "u.__class__",
        "k[0]",
        "(lambda x: x)(u)",
        "open('secret.txt')",
        "pow(2, 99)",
        "2 ** 50",
        "[k for k in range(3)]",
        "forbidden_var + 1",
        "sin(u, 1.0)",
        "sin(x=u)",
        "True + 1",
    ]
    for bad in unsafe_exprs:
        with pytest.raises(ExprSandboxError):
            validate_expr(bad)

    # 除零/负平方根防护必须返回有限值
    edge_spec = ParametricExprSpec(
        n_lines=2,
        x_expr="100 / (u - u)",
        y_expr="sqrt(-10) + tan(pi / 2)",
        rot_expr="pow(-2, 0.5)",
        alpha_expr="120 * sin(pi * u)",
    )
    edge_res = evaluate_parametric_spec(edge_spec, duration_s=2.0)
    assert np.all(np.isfinite(edge_res.x_px))
    assert np.all(np.isfinite(edge_res.y_px))
    assert np.all(np.isfinite(edge_res.rot_deg))

    # 即使公式故意指向屏幕正中央 (0, 0)，EXTENDED 通道也必须 100% 投影进余光走廊！
    center_attack = ParametricExprSpec(
        n_lines=4,
        x_expr="0.0",
        y_expr="0.0",
        rot_expr="45.0 * u",
        alpha_expr="255.0 * sin(pi * u)",
        scale_x_expr="0.8",
        scale_y_expr="0.5",
    )
    for zone in PeripheralZone:
        ext_res = evaluate_parametric_spec(
            center_attack,
            duration_s=0.6,
            channel=VisualChannel.EXTENDED,
            peripheral_zone=zone,
        )
        assert ext_res.scale_x is not None
        assert ext_res.scale_y is not None
        assert float(np.max(ext_res.alpha)) <= float(EXTENDED_MAX_ALPHA) + 1e-6
        for k in range(ext_res.x_px.shape[0]):
            for t_i in range(ext_res.x_px.shape[1]):
                px, py = float(ext_res.x_px[k, t_i]), float(ext_res.y_px[k, t_i])
                assert is_point_in_peripheral_zone(px, py, zone), f"zone={zone} failed ({px},{py})"
                assert is_point_outside_sacred_center(px, py)


def test_all_8_classic_ops_compile_clean_pure_classic() -> None:
    """8 大经典算子全部可编译、无扩展轨污染、DAG 无环、全轨自 [0,0,1] 覆盖且合法。"""
    duration_s = 64.0
    mert = _make_structured_mert(duration_s=duration_s)
    structure = analyze_audio_structure(mert, duration_s=duration_s)
    sheet = direct_from_mert_ssm(structure, style_preset="balanced", difficulty=15.0)
    pred = _make_prediction(structure.n_steps, duration_s)
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    template = compile_working_rig(pred, sheet, structure, bpm)
    stage1 = _populate_synthetic_notes(template, duration_s)
    rag = default_builtin_rag_index()

    cues = [
        DecorSceneCue(
            cue_id="op_pivot",
            channel=VisualChannel.CLASSIC,
            start_s=2.0,
            end_s=9.0,
            classic_op=ClassicSceneOp.PIVOT_RIBBON,
            n_lines=4,
            spin_deg=180.0,
            alpha_peak=145.0,
        ),
        DecorSceneCue(
            cue_id="op_domino",
            channel=VisualChannel.CLASSIC,
            start_s=10.0,
            end_s=15.0,
            classic_op=ClassicSceneOp.DOMINO_CASCADE,
            n_lines=5,
            stagger_s=0.07,
            alpha_peak=160.0,
        ),
        DecorSceneCue(
            cue_id="op_frame",
            channel=VisualChannel.CLASSIC,
            start_s=16.0,
            end_s=23.0,
            classic_op=ClassicSceneOp.PERSPECTIVE_FRAME,
            n_lines=2,
            alpha_peak=132.0,
        ),
        DecorSceneCue(
            cue_id="op_trail",
            channel=VisualChannel.CLASSIC,
            start_s=24.0,
            end_s=30.0,
            classic_op=ClassicSceneOp.AFTERIMAGE_TRAIL,
            n_lines=3,
            alpha_peak=124.0,
        ),
        DecorSceneCue(
            cue_id="op_shutter",
            channel=VisualChannel.CLASSIC,
            start_s=31.0,
            end_s=35.0,
            classic_op=ClassicSceneOp.BLACKOUT_SHUTTER,
            n_lines=5,
            alpha_peak=170.0,
        ),
        DecorSceneCue(
            cue_id="op_sweep",
            channel=VisualChannel.CLASSIC,
            start_s=36.0,
            end_s=43.0,
            classic_op=ClassicSceneOp.KINETIC_SWEEP,
            n_lines=2,
            intensity=0.85,
            alpha_peak=175.0,
        ),
        DecorSceneCue(
            cue_id="op_param",
            channel=VisualChannel.CLASSIC,
            start_s=44.0,
            end_s=50.0,
            classic_op=ClassicSceneOp.PARAMETRIC_EXPR,
            n_lines=4,
            alpha_peak=150.0,
            parametric=ParametricExprSpec(
                n_lines=4,
                x_expr="360 * cos(2 * pi * (idx_norm + 0.3 * u))",
                y_expr="220 * sin(2 * pi * (idx_norm + 0.3 * u))",
                rot_expr="90 * idx_norm + 60 * u",
                alpha_expr="145 * sin(pi * u)",
            ),
        ),
        DecorSceneCue(
            cue_id="op_rag",
            channel=VisualChannel.CLASSIC,
            start_s=52.0,
            end_s=60.0,
            classic_op=ClassicSceneOp.HUMAN_RAG_CLIP,
            n_lines=4,
            rag_motif_id="builtin_orbital_aperture",
            alpha_peak=160.0,
        ),
    ]
    plan = ChoreographyDirectorPlan(
        control_sheet=sheet,
        enable_extended=False,
        classic_cues=cues,
        extended_cues=[],
    )
    final_chart, report, stats = compile_final_chart(
        stage1, pred, sheet, structure, bpm, director_plan=plan, rag_index=rag
    )

    assert report.is_legal
    assert len(report.violations) == 0
    assert final_chart.meta.rpe_version >= DEFAULT_RPE_VERSION
    assert verify_father_dag_acyclic(final_chart.lines)
    assert stats.decor_stats is not None
    ds = stats.decor_stats
    assert len(dict(ds.classic_op_counts)) == 8
    assert ds.n_pivot_rigs <= MAX_CLASSIC_PIVOT_RIGS
    assert ds.n_classic_lines <= MAX_CLASSIC_FREE_SLOTS + sum(MAX_PIVOT_CHILD_SLOTS)
    assert ds.n_extended_lines == 0
    assert ds.n_rag_clips_used == 1
    assert ds.n_parametric_cues == 1

    # 严格纯经典：零扩展轨且全层非空轨自 [0,0,1] 起，L1 无 alpha/speed
    for line in final_chart.lines:
        assert not line.extended.scale_x
        assert not line.extended.scale_y
        assert not line.extended.color
        for layer in line.event_layers:
            for tr in ("move_x", "move_y", "rotate", "alpha", "speed"):
                kfs = getattr(layer, tr)
                if kfs:
                    assert kfs[0].start_time.to_beats() == 0.0
            if layer.layer_index >= 1:
                assert not layer.alpha
                assert not layer.speed


def _assert_invalid_cues_rejected() -> None:
    with pytest.raises(ValueError, match="placement_phase"):
        DecorSceneCue(
            cue_id="bad_no_phase",
            channel=VisualChannel.EXTENDED,
            start_s=2.0,
            end_s=5.0,
            extended_op=ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
            peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
        )
    with pytest.raises(ValueError, match="single_pulse_dur_s"):
        DecorSceneCue(
            cue_id="bad_pulse_too_long",
            channel=VisualChannel.EXTENDED,
            start_s=2.0,
            end_s=5.0,
            extended_op=ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
            placement_phase=ExtendedPlacementPhase.RISING_PROGRESSION,
            peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
            single_pulse_dur_s=2.5,
        )
    with pytest.raises(ValueError, match="scale_x"):
        DecorSceneCue(
            cue_id="bad_classic_color",
            channel=VisualChannel.CLASSIC,
            start_s=2.0,
            end_s=5.0,
            classic_op=ClassicSceneOp.KINETIC_SWEEP,
            color_rgb=(120, 200, 240),
        )


def test_all_5_extended_ops_three_iron_laws_and_perfect_fallback() -> None:
    """5 大扩展算子严守三铁律（两类时机 + 时间呼应对称 + 余光极短脉冲）且关闭后零损完美回退。"""
    _assert_invalid_cues_rejected()
    duration_s = 64.0
    mert = _make_structured_mert(duration_s=duration_s)
    structure = analyze_audio_structure(mert, duration_s=duration_s)
    sheet = direct_from_mert_ssm(structure, style_preset="balanced", difficulty=15.0)
    pred = _make_prediction(structure.n_steps, duration_s)
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    template = compile_working_rig(pred, sheet, structure, bpm)
    stage1 = _populate_synthetic_notes(template, duration_s)
    rag = default_builtin_rag_index()

    classic_cues = [
        DecorSceneCue(
            cue_id="c_pivot",
            channel=VisualChannel.CLASSIC,
            start_s=4.0,
            end_s=14.0,
            classic_op=ClassicSceneOp.PIVOT_RIBBON,
            n_lines=4,
            spin_deg=180.0,
        ),
        DecorSceneCue(
            cue_id="c_rag",
            channel=VisualChannel.CLASSIC,
            start_s=20.0,
            end_s=30.0,
            classic_op=ClassicSceneOp.HUMAN_RAG_CLIP,
            n_lines=4,
            rag_motif_id="builtin_domino_sweep",
        ),
    ]
    ext_cues = [
        DecorSceneCue(
            cue_id="e_beam",
            channel=VisualChannel.EXTENDED,
            start_s=6.0,
            end_s=9.0,
            extended_op=ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
            placement_phase=ExtendedPlacementPhase.RISING_PROGRESSION,
            peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
            temporal_symmetry=TemporalSymmetryMode.MIRROR_LR,
            single_pulse_dur_s=0.45,
            antiphonal_delay_s=0.50,
            n_lines=2,
            color_rgb=DEFAULT_EXTENDED_PALETTE[0],
            color_end_rgb=DEFAULT_EXTENDED_PALETTE[1],
        ),
        DecorSceneCue(
            cue_id="e_ticks",
            channel=VisualChannel.EXTENDED,
            start_s=14.0,
            end_s=17.0,
            extended_op=ExtendedAccentOp.EDGE_SPECTRUM_TICKS,
            placement_phase=ExtendedPlacementPhase.RISING_PROGRESSION,
            peripheral_zone=PeripheralZone.TOP_SKY_MARGIN,
            temporal_symmetry=TemporalSymmetryMode.CALL_RESPONSE,
            single_pulse_dur_s=0.42,
            antiphonal_delay_s=0.48,
            n_lines=4,
        ),
        DecorSceneCue(
            cue_id="e_corner",
            channel=VisualChannel.EXTENDED,
            start_s=24.0,
            end_s=27.0,
            extended_op=ExtendedAccentOp.CORNER_BRACKET_PULSE,
            placement_phase=ExtendedPlacementPhase.POST_CLIMAX_REST,
            peripheral_zone=PeripheralZone.OUTER_CORNERS,
            temporal_symmetry=TemporalSymmetryMode.MIRROR_LR,
            single_pulse_dur_s=0.55,
            antiphonal_delay_s=0.60,
            n_lines=4,
        ),
        DecorSceneCue(
            cue_id="e_shutter",
            channel=VisualChannel.EXTENDED,
            start_s=34.0,
            end_s=37.0,
            extended_op=ExtendedAccentOp.CINEMA_SHUTTER_BREATH,
            placement_phase=ExtendedPlacementPhase.POST_CLIMAX_REST,
            peripheral_zone=PeripheralZone.TOP_BOTTOM_SHUTTER,
            temporal_symmetry=TemporalSymmetryMode.MIRROR_UD,
            single_pulse_dur_s=0.65,
            antiphonal_delay_s=0.70,
            n_lines=2,
        ),
        DecorSceneCue(
            cue_id="e_param",
            channel=VisualChannel.EXTENDED,
            start_s=44.0,
            end_s=47.0,
            extended_op=ExtendedAccentOp.PERIPHERAL_PARAMETRIC_EXPR,
            placement_phase=ExtendedPlacementPhase.RISING_PROGRESSION,
            peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
            temporal_symmetry=TemporalSymmetryMode.MIRROR_LR,
            single_pulse_dur_s=0.50,
            antiphonal_delay_s=0.55,
            n_lines=2,
            parametric=ParametricExprSpec(
                n_lines=2,
                x_expr="580 * (2 * k - 1)",
                y_expr="200 * (2 * u - 1)",
                rot_expr="90 * (2 * k - 1)",
                alpha_expr="155 * sin(pi * u)",
                scale_x_expr="0.04",
                scale_y_expr="2.0",
            ),
        ),
    ]
    plan_ext = ChoreographyDirectorPlan(
        control_sheet=sheet,
        enable_extended=True,
        classic_cues=classic_cues,
        extended_cues=ext_cues,
    )
    plan_classic = plan_ext.without_extended()

    chart_ext, rep_ext, stats_ext = compile_final_chart(
        stage1, pred, sheet, structure, bpm, director_plan=plan_ext, rag_index=rag
    )
    chart_cls, rep_cls, stats_cls = compile_final_chart(
        stage1, pred, sheet, structure, bpm, director_plan=plan_classic, rag_index=rag
    )

    assert rep_ext.is_legal
    assert rep_cls.is_legal
    assert stats_ext.decor_stats is not None
    assert stats_cls.decor_stats is not None
    d_ext, d_cls = stats_ext.decor_stats, stats_cls.decor_stats
    assert len(dict(d_ext.extended_op_counts)) == 5
    assert 1 <= d_ext.n_extended_lines <= MAX_EXTENDED_SLOTS
    assert d_ext.n_antiphonal_pairs >= 5
    assert d_ext.extended_peripheral_ok is True
    assert d_ext.extended_max_pulse_s <= EXTENDED_MAX_SINGLE_PULSE_S + 1e-6

    # 完美回退：关闭 extended 后，零扩展线，且全部工作线与经典线逐字段 100% 相同！
    assert d_cls.n_extended_lines == 0
    assert d_cls.extended_enabled is False
    assert len(chart_ext.lines) == len(chart_cls.lines) + d_ext.n_extended_lines
    assert [n.model_dump() for n in chart_ext.notes] == [n.model_dump() for n in chart_cls.notes]
    for i in range(len(chart_cls.lines)):
        assert chart_ext.lines[i].model_dump() == chart_cls.lines[i].model_dump()

    # 校验 RPEJSON 序列化后每条 extended 轨均从 [0, 0, 1] 起步
    raw = json.loads(write_rpejson(chart_ext, report=rep_ext))
    assert raw["META"]["RPEVersion"] >= DEFAULT_RPE_VERSION
    ext_json_lines = [ln for ln in raw["judgeLineList"] if ln["Name"].startswith("ExtAccent_")]
    assert len(ext_json_lines) == d_ext.n_extended_lines
    for ln in ext_json_lines:
        for k in ("scaleXEvents", "scaleYEvents", "colorEvents"):
            assert k in ln["extended"]
            assert ln["extended"][k][0]["startTime"] == [0, 0, 1]

    # 实测全部可见 ExtAccent 局部坐标均在神圣落键区外（余光铁律）
    t_s = np.linspace(0.0, duration_s, round(duration_s * 10.0), dtype=np.float64)
    taus = np.asarray(seconds_to_tau(t_s, bpm), dtype=np.float64)
    for line in chart_ext.lines:
        if not line.name.startswith("ExtAccent_"):
            continue
        for tau in taus:
            a_val = line.sum_track("alpha", float(tau))
            if a_val >= 20.0:
                lx = line.sum_track("move_x", float(tau))
                ly = line.sum_track("move_y", float(tau))
                assert is_point_outside_sacred_center(lx, ly), (
                    f"{line.name} invaded sacred center at ({lx:.1f}, {ly:.1f})"
                )


def test_rag_library_builtin_retrieve_save_load_and_transplant(tmp_path: Path) -> None:
    """内置 RAG 索引应支持持久化往返、声学+文本混合检索与带 [0,0,1] 覆盖的安全移植。"""
    rag = default_builtin_rag_index()
    assert len(rag) >= 8
    rag.save(tmp_path)
    reloaded = HumanMotifRagIndex.load(tmp_path)
    assert len(reloaded) == len(rag)

    q_vec = np.ones(1024, dtype=np.float32)
    hits = reloaded.retrieve(
        q_vec,
        query_text="orbital rotating father_rig",
        archetype=StageArchetype.S1_SYM_CLIMAX,
        top_k=3,
    )
    assert len(hits) == 3
    assert hits[0].motif.motif_id == "builtin_orbital_aperture"

    excl = reloaded.retrieve(
        q_vec,
        query_text="orbital rotating father_rig",
        exclude_ids={"builtin_orbital_aperture"},
        top_k=2,
    )
    assert all(h.motif.motif_id != "builtin_orbital_aperture" for h in excl)

    clip = reloaded.get_clip("builtin_orbital_aperture")
    assert clip is not None
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    lines = compile_rag_clip_to_lines(
        clip,
        start_s=8.0,
        duration_s=6.0,
        bpm_points=bpm,
        total_duration_s=30.0,
        max_alpha=150.0,
        line_id_offset=4,
        father=0,
    )
    assert len(lines) == clip.summary.n_lines
    for ln in lines:
        assert ln.is_cover == 0
        assert ln.z_order == -3
        assert ln.father == 0
        assert not ln.extended.scale_x
        assert not ln.extended.color
        for tr in ("move_x", "move_y", "rotate", "alpha", "speed"):
            kfs = getattr(ln.event_layers[0], tr)
            assert kfs
            assert kfs[0].start_time.to_beats() == 0.0
        for kf in ln.event_layers[0].alpha:
            assert float(kf.start) <= 150.0 + 1e-6
            assert float(kf.end) <= 150.0 + 1e-6


def test_work_mode_overrides_and_fast_recompile_decor_only() -> None:
    """导演工作线覆盖应生效，且纯装饰 `recompile_decor_only` 须 CPU `<2.0s` 并 100% 冻结音符。"""
    duration_s = 64.0
    mert = _make_structured_mert(duration_s=duration_s)
    structure = analyze_audio_structure(mert, duration_s=duration_s)
    sheet = direct_from_mert_ssm(structure, style_preset="balanced", difficulty=15.0)
    pred = _make_prediction(structure.n_steps, duration_s)
    bpm = [BpmPoint(time_beats=0.0, bpm=120.0)]
    rag = default_builtin_rag_index()

    # 测试 work_mode_overrides：显式指定段落为 TOP_BOTTOM / CRADLE_V / SINGLE_W1
    target_sec = next(sec for sec in sheet.sections if sec.duration_s >= 4.0 and sec.start_s >= 3.0)
    wins_tb = plan_stage_windows(
        sheet, work_mode_overrides={target_sec.section_id: WorkStageOverride.TOP_BOTTOM}
    )
    assert any(
        w.section_id == target_sec.section_id and w.mode == STAGE_TOP_BOTTOM for w in wins_tb
    )
    wins_cv = plan_stage_windows(
        sheet, work_mode_overrides={target_sec.section_id: WorkStageOverride.CRADLE_V}
    )
    assert any(w.section_id == target_sec.section_id and w.mode == STAGE_CRADLE_V for w in wins_cv)
    wins_s1 = plan_stage_windows(
        sheet, work_mode_overrides={target_sec.section_id: WorkStageOverride.SINGLE_W1}
    )
    assert all(w.section_id != target_sec.section_id for w in wins_s1)

    # 构造带默认 v3 创意编排的基准生成结果并测试 <2s 秒级重编
    plan_ext = build_default_v3_cues(sheet, structure, pred, rag_index=rag, enable_extended=True)
    assert len(plan_ext.classic_cues) >= 3
    template = compile_working_rig(pred, sheet, structure, bpm)
    stage1 = _populate_synthetic_notes(template, duration_s)
    chart_ext, rep_ext, stats_ext = compile_final_chart(
        stage1, pred, sheet, structure, bpm, director_plan=plan_ext, rag_index=rag
    )

    base_res = RouteBGenerationResult(
        control_sheet=sheet,
        prediction=pred,
        working_template=template,
        stage1_chart=stage1,
        final_chart=chart_ext,
        report=rep_ext,
        rig_stats=stats_ext,
        tempo=TempoEstimate(bpm=120.0, offset_s=0.0, confidence=1.0, source="test"),
        duration_s=duration_s,
        difficulty=15.0,
        n_windows=1,
        windows_done=1,
        dropped_unscorable=0,
        aborted=None,
        elapsed_s=0.5,
        decode_stats={},
        telemetry={},
        structure=structure,
        bpm_points=tuple(bpm),
        director_plan=plan_ext,
    )

    recompiled = recompile_decor_only(base_res, plan_ext.without_extended(), rag_index=rag)
    assert recompiled.decor_recompile_s is not None
    assert recompiled.decor_recompile_s < 2.0
    assert recompiled.report.is_legal
    assert [n.model_dump() for n in recompiled.final_chart.notes] == [
        n.model_dump() for n in stage1.notes
    ]
    tel = recompiled.telemetry
    for key in (
        "n_classic_cues",
        "n_extended_cues",
        "extended_enabled",
        "n_rag_clips_used",
        "n_parametric_cues",
        "n_extended_lines",
        "extended_peripheral_ok",
        "extended_max_pulse_s",
        "decor_recompile_s",
    ):
        assert key in tel
    assert tel["extended_enabled"] is False
    assert tel["n_extended_lines"] == 0
    assert tel["vis_work_ge3_frac"] == 0.0
    assert tel["note_ray_cross_close_aw"] == 0.0
    assert tel["all_tracks_start_at_zero"] is True
    assert tel["l1_has_no_alpha_or_speed"] is True
    # 确认 sample_world_tracks 在含 PivotRig 复合父子树下可无异常求值
    world = sample_world_tracks(recompiled.final_chart, np.array([0.0, 16.0, 32.0]))
    assert world.shape[0] == len(recompiled.final_chart.lines)
    assert bool(np.all(np.isfinite(world.numpy())))
    assert RPE_STAGE_HALF_WIDTH > 0
    assert RPE_STAGE_HALF_HEIGHT > 0
