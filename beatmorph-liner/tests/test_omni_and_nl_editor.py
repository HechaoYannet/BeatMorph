"""Route B v3 多模态 Omni 导演与中英双语自然语言 Patch 编辑器纯 CPU 单元测试。

零 GPU、零权重、零外网请求：全部 HTTP 协议通过可注入 ``transport`` 确定性校验。
"""

from __future__ import annotations

import base64
import io
import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from beatmorph_liner.cli import build_parser
from beatmorph_liner.cli import main as cli_main
from beatmorph_liner.route_b.nl_editor import (
    ChoreoEditSession,
    NaturalLanguageChoreoEditor,
    apply_choreography_patch,
    parse_nl_edit_to_patch,
    resolve_time_scope,
)
from beatmorph_liner.route_b.omni_client import (
    OmniClientConfig,
    OmniClientError,
    OmniProvider,
    UnifiedOmniClient,
    extract_json_object,
    prepare_audio_attachment,
)
from beatmorph_liner.route_b.omni_director import (
    NAMED_THEME_PALETTES,
    analyze_audio_structure,
    build_director_v3_prompt,
    direct_choreography_plan,
    direct_from_mert_ssm,
    identify_extended_windows,
    sanitize_director_plan,
)
from beatmorph_liner.route_b.scene_ir import (
    EXTENDED_MAX_ALPHA,
    EXTENDED_MAX_SINGLE_PULSE_S,
    PERIPHERAL_INNER_X_PX,
    ChoreographyDirectorPlan,
    ClassicSceneOp,
    DecorSceneCue,
    ExtendedAccentOp,
    ExtendedPlacementPhase,
    ParametricExprSpec,
    PatchOpKind,
    PeripheralZone,
    RagMotifMatch,
    RagMotifSummary,
    TemporalSymmetryMode,
    VisualChannel,
    WorkStageOverride,
)
from beatmorph_liner.route_b.schema import (
    STEP_RATE_HZ,
    AudioStructure,
    DirectorSection,
    GlobalControlSheet,
    StageArchetype,
)

from beatmorph.core.contracts import MERT_FRAME_RATE_HZ


def _make_structured_mert(
    duration_s: float = 96.0,
    feat_dim: int = 32,
    seed: int = 11,
) -> np.ndarray:
    """构造带清晰曲式、远距孪生、爬升段与高潮后静息段的 75 Hz 合成 MERT。"""
    rng = np.random.default_rng(seed)
    rate = float(MERT_FRAME_RATE_HZ)
    n_frames = round(duration_s * rate)
    t_s = np.arange(n_frames, dtype=np.float64) / rate

    def _unit_vec() -> np.ndarray:
        v = rng.normal(0.0, 1.0, size=(feat_dim,))
        return v / np.linalg.norm(v)

    v_intro = _unit_vec()
    v_verse = _unit_vec()
    v_chorus = _unit_vec()
    v_rest = _unit_vec()

    emb = np.zeros((n_frames, feat_dim), dtype=np.float32)
    for i, ts in enumerate(t_s):
        if ts < 14.0:
            base = 0.55 * v_intro
            jitter = 0.02
        elif ts < 34.0 or (56.0 <= ts < 74.0):
            # 能量逐拍爬升的推进乐段（制造正斜率 RISING_PROGRESSION 候选）
            local_u = (ts - 14.0) / 20.0 if ts < 34.0 else (ts - 56.0) / 18.0
            base = (1.1 + 0.9 * local_u) * v_verse
            jitter = 0.08 + 0.14 * local_u
        elif (34.0 <= ts < 44.0) or (74.0 <= ts < 84.0):
            base = 2.8 * v_chorus
            jitter = 0.34
        else:
            base = 0.50 * v_rest
            jitter = 0.025
        emb[i] = (base + rng.normal(0.0, jitter, size=(feat_dim,))).astype(np.float32)
    return emb


def _make_wav_file(path: Path, *, duration_s: float = 1.5, sample_rate: int = 8000) -> Path:
    n_frames = round(duration_s * sample_rate)
    t = np.arange(n_frames, dtype=np.float64) / float(sample_rate)
    pcm = (np.sin(2.0 * math.pi * 440.0 * t) * 12000.0).astype(np.int16)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm.tobytes())
    return path


def _make_synthetic_sheet_and_structure() -> tuple[GlobalControlSheet, AudioStructure]:
    """构造含 S0 / S5 / S1 / S4(高潮后静息) / S2(正斜率爬升) / S3 / S0 的精确可控剧本。"""
    dur = 72.0
    n_steps = round(dur * STEP_RATE_HZ)
    energy = np.zeros(n_steps, dtype=np.float32)

    def _fill(t0: float, t1: float, lo: float, hi: float) -> None:
        s0 = round(t0 * STEP_RATE_HZ)
        s1 = round(t1 * STEP_RATE_HZ)
        energy[s0:s1] = np.linspace(lo, hi, max(1, s1 - s0), dtype=np.float32)

    _fill(0.0, 12.0, 0.15, 0.18)  # sec 0: S0 intro
    _fill(12.0, 15.0, 0.30, 0.65)  # sec 1: S5 anticipation bridge -> RISING_PROGRESSION
    _fill(15.0, 23.0, 0.90, 0.95)  # sec 2: S1 climax (8s <= 12% of 72s = 8.64s) -> FORBIDDEN
    _fill(23.0, 35.0, 0.22, 0.20)  # sec 3: S4 post-climax rest -> POST_CLIMAX_REST
    _fill(35.0, 49.0, 0.35, 0.80)  # sec 4: S2 rising progression -> RISING_PROGRESSION
    _fill(49.0, 51.5, 0.94, 0.96)  # sec 5: S3 kinetic burst (2.5s <= 4% of 72s) -> FORBIDDEN
    _fill(51.5, 62.0, 0.18, 0.16)  # sec 6: S0 post-burst rest -> POST_CLIMAX_REST
    _fill(62.0, 72.0, 0.55, 0.52)  # sec 7: S2 flat/declining -> NOT a rising window

    scalars = np.stack(
        [
            energy,
            energy * 0.5,
            np.zeros(n_steps, dtype=np.float32),
            np.linspace(0.0, 1.0, n_steps, dtype=np.float32),
        ],
        axis=-1,
    )
    structure = AudioStructure(
        duration_s=dur,
        n_steps=n_steps,
        mert_4hz=np.zeros((n_steps, 16), dtype=np.float32),
        fine_onset=np.zeros((n_steps, 5), dtype=np.float32),
        audio_scalars=scalars,
        twin_indices=np.zeros((n_steps, 4), dtype=np.int64),
        section_boundaries_s=(0.0, 12.0, 15.0, 23.0, 35.0, 49.0, 51.5, 62.0, 72.0),
        section_twin_groups=(-1, -1, -1, -1, -1, -1, -1, -1),
        section_energies=(0.16, 0.48, 0.92, 0.21, 0.58, 0.95, 0.17, 0.53),
        fine_flux_20hz=np.zeros(n_steps * 5, dtype=np.float32),
    )

    specs = [
        (0, 0.0, 12.0, StageArchetype.S0_NEGATIVE_SPACE, 0.20, 0.10, 0.65, 0.96, 1.0),
        (1, 12.0, 15.0, StageArchetype.S5_ANTICIPATION_BRIDGE, 0.55, 0.50, 1.50, 0.85, 2.0),
        (2, 15.0, 23.0, StageArchetype.S1_SYM_CLIMAX, 0.80, 0.90, 2.30, 0.76, 2.5),
        (3, 23.0, 35.0, StageArchetype.S4_FRAMED_CALM, 0.30, 0.25, 1.40, 0.92, 1.2),
        (4, 35.0, 49.0, StageArchetype.S2_LAYERED_CAMERA, 0.65, 0.58, 1.75, 0.88, 1.6),
        (5, 49.0, 51.5, StageArchetype.S3_KINETIC_BURST, 0.90, 0.92, 2.10, 0.70, 2.2),
        (6, 51.5, 62.0, StageArchetype.S0_NEGATIVE_SPACE, 0.20, 0.08, 0.65, 0.96, 1.0),
        (7, 62.0, 72.0, StageArchetype.S2_LAYERED_CAMERA, 0.58, 0.48, 1.65, 0.88, 1.5),
    ]
    sheet = GlobalControlSheet(
        duration_s=dur,
        style_preset="balanced",
        director_source="test_synthetic",
        sections=[
            DirectorSection(
                section_id=sid,
                start_s=t0,
                end_s=t1,
                archetype=arch,
                camera_energy=cam,
                accent_density=acc,
                clutter_cap=clut,
                readability_floor=read,
                target_active_lines=act,
            )
            for sid, t0, t1, arch, cam, acc, clut, read, act in specs
        ],
    )
    return sheet, structure


def _make_sample_rag_matches() -> list[RagMotifMatch]:
    return [
        RagMotifMatch(
            motif=RagMotifSummary(
                motif_id="rag_gold_001",
                source_chart_id=1001,
                source_name="Chronos Cathedral",
                source_rating=0.96,
                archetype_hint=StageArchetype.S1_SYM_CLIMAX,
                duration_beats=16.0,
                n_lines=8,
                has_father_rig=True,
                has_cascade=True,
                max_spin_deg=120.0,
                peak_alpha=185.0,
                tags=("pivot", "domino", "epic"),
                semantic_caption="Symmetric spinning cathedral ribbon with staggered cascade",
            ),
            score=0.93,
            audio_sim=0.88,
            text_sim=0.95,
            target_section_id=None,
        ),
        RagMotifMatch(
            motif=RagMotifSummary(
                motif_id="rag_gold_002",
                source_chart_id=1002,
                source_name="Jade Pavilion",
                source_rating=0.94,
                archetype_hint=StageArchetype.S2_LAYERED_CAMERA,
                duration_beats=12.0,
                n_lines=6,
                has_father_rig=True,
                has_cascade=False,
                max_spin_deg=60.0,
                peak_alpha=160.0,
                tags=("frame", "elegant", "guofeng"),
                semantic_caption="Floating perspective silk frame with gentle yaw",
            ),
            score=0.87,
            audio_sim=0.84,
            text_sim=0.90,
            target_section_id=None,
        ),
    ]


# ── 1. UnifiedOmniClient 全供应商协议、音频封装、JSON 修复与分级护栏测试 ─────────────


def test_omni_client_openai_compat_audio_and_json_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BEATMORPH_OMNI_API_KEY", "sk-env-secret")
    wav_path = _make_wav_file(tmp_path / "demo.wav", duration_s=4.0, sample_rate=8000)

    # 故意设置极小 max_audio_mb 触发多段代表性 WAV 采样重封装
    att = prepare_audio_attachment(wav_path, max_audio_mb=0.01, max_clips=3)
    assert att is not None
    assert att.audio_format == "wav"
    assert att.mime_type == "audio/wav"
    assert len(att.sampled_segments) == 3
    decoded = base64.b64decode(att.data_b64)
    with wave.open(io.BytesIO(decoded), "rb") as reader:
        assert reader.getframerate() == 8000
        assert reader.getnframes() > 0

    calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _mock_transport(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        _timeout_s: float,
    ) -> dict[str, Any]:
        calls.append((url, headers, payload))
        if len(calls) == 1:
            # 第一次故意返回畸形截断 JSON，验证自动 repair-hint 重试
            return {"choices": [{"message": {"content": '```json\n{"broken": [1, 2\n```'}}]}
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Sure! Here is your plan:\n```json\n"
                            '{"ok": true, "note": "braces {inside} string"}\n```'
                        ),
                    },
                },
            ],
        }

    cfg = OmniClientConfig(
        provider=OmniProvider.OPENAI_COMPAT,
        base_url="https://api.example.com/v1",
        model="gpt-4o-audio-preview",
        max_audio_mb=0.01,
        max_retries=1,
    )
    assert cfg.model_tier == "frontier"
    assert cfg.allow_parametric_expr is True
    assert cfg.resolved_api_key() == "sk-env-secret"

    client = UnifiedOmniClient(cfg, transport=_mock_transport)
    res = client.complete_json("sys", "user prompt", audio_path=wav_path)

    assert res.attempts == 2
    assert res.audio_attached is True
    assert len(res.audio_segments) == 3
    assert res.data == {"ok": True, "note": "braces {inside} string"}
    assert len(calls) == 2

    url1, hdr1, body1 = calls[0]
    assert url1 == "https://api.example.com/v1/chat/completions"
    assert hdr1["Authorization"] == "Bearer sk-env-secret"
    assert body1["response_format"] == {"type": "json_object"}
    user_parts = body1["messages"][1]["content"]
    assert isinstance(user_parts, list)
    assert user_parts[0]["type"] == "input_audio"
    assert user_parts[0]["input_audio"]["format"] == "wav"
    assert user_parts[1]["type"] == "text"

    # 第二次重试只发轻量修复文本，不重复上传大音频
    assert isinstance(calls[1][2]["messages"][1]["content"], str)
    assert "JSON REPAIR HINT" in calls[1][2]["messages"][1]["content"]


def test_omni_client_gemini_native_and_mp3_passthrough(tmp_path: Path) -> None:
    mp3_path = tmp_path / "track.mp3"
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 64
    mp3_path.write_bytes(mp3_bytes)

    captured: dict[str, Any] = {}

    def _mock_gemini(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        _timeout_s: float,
    ) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {
            "candidates": [
                {"content": {"parts": [{"text": '{"concept": "gemini_ok", "score": 1}'}]}},
            ],
        }

    cfg = OmniClientConfig(
        provider=OmniProvider.GEMINI_NATIVE,
        model="gemini-2.5-flash",
        api_key="gm-secret-key",
    )
    res = UnifiedOmniClient(cfg, transport=_mock_gemini).complete_json(
        "sys_g",
        "usr_g",
        audio_path=mp3_path,
    )
    assert res.data["concept"] == "gemini_ok"
    assert res.audio_attached is True
    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "gm-secret-key"
    gen_cfg = captured["payload"]["generationConfig"]
    assert gen_cfg["responseMimeType"] == "application/json"
    inline = captured["payload"]["contents"][0]["parts"][1]["inline_data"]
    assert inline["mime_type"] == "audio/mpeg"
    assert base64.b64decode(inline["data"]) == mp3_bytes


def test_omni_client_local_gguf_forces_compact_and_handles_offline_errors() -> None:
    # 即使调用方显式传入 allow_parametric_expr=True，LOCAL_GGUF 依然强制锁定 compact + False
    cfg = OmniClientConfig(
        provider=OmniProvider.LOCAL_GGUF,
        allow_parametric_expr=True,
        model_tier="frontier",
    )
    assert cfg.model_tier == "compact"
    assert cfg.allow_parametric_expr is False
    assert cfg.resolved_base_url() == "http://127.0.0.1:8080/v1"

    def _refused(
        _url: str,
        _headers: dict[str, str],
        _payload: dict[str, Any],
        _timeout_s: float,
    ) -> dict[str, Any]:
        raise ConnectionRefusedError("llama-server not running")

    client = UnifiedOmniClient(cfg, transport=_refused)
    with pytest.raises(OmniClientError, match="llama-server not running"):
        client.complete_json("sys", "user")

    # 校验带转义引号与围栏的 JSON 提取鲁棒性
    extracted = extract_json_object(
        'Preface text\n```json\n{"a": "hello \\"}\\" world", "b": {"c": 3}}\n```\ntrailing',
    )
    assert extracted == {"a": 'hello "}" world', "b": {"c": 3}}


# ── 2. 扩展轨双时机检测与硬不变量清洗器测试 ───────────────────────────────────────────


def test_identify_extended_windows_strictly_two_phases_and_never_climax() -> None:
    sheet, structure = _make_synthetic_sheet_and_structure()
    windows = identify_extended_windows(sheet, structure)

    by_sec = {sid: (phase, w0, w1) for sid, phase, w0, w1 in windows}
    # S1_SymClimax (sec 2) 与 S3_KineticBurst (sec 5) 绝不可出现扩展轨！
    assert 2 not in by_sec
    assert 5 not in by_sec
    # 平坦/下降 S2 (sec 7) 与无前置高潮的 S0 intro (sec 0) 不应触发扩展轨
    assert 0 not in by_sec
    assert 7 not in by_sec

    # S5_AnticipationBridge (sec 1) 与正斜率 S2 (sec 4) -> RISING_PROGRESSION
    assert by_sec[1][0] is ExtendedPlacementPhase.RISING_PROGRESSION
    assert by_sec[4][0] is ExtendedPlacementPhase.RISING_PROGRESSION
    # 紧随 S1 (sec 3) 与紧随 S3 (sec 6) 的休息段 -> POST_CLIMAX_REST（时长 2.0~6.0s）
    for rest_sid in (3, 6):
        phase, w0, w1 = by_sec[rest_sid]
        assert phase is ExtendedPlacementPhase.POST_CLIMAX_REST
        assert 2.0 <= (w1 - w0) <= 6.0


def test_sanitize_director_plan_blocks_violations_and_clamps_bounds() -> None:
    sheet, structure = _make_synthetic_sheet_and_structure()
    rag_id = "rag_valid_01"

    bad_rag_cue = DecorSceneCue(
        cue_id="cls_bad_rag",
        channel=VisualChannel.CLASSIC,
        start_s=2.0,
        end_s=10.0,
        classic_op=ClassicSceneOp.HUMAN_RAG_CLIP,
        rag_motif_id="rag_hallucinated_999",
    )
    valid_rag_cue = DecorSceneCue(
        cue_id="cls_good_rag",
        channel=VisualChannel.CLASSIC,
        start_s=15.0,
        end_s=22.5,
        classic_op=ClassicSceneOp.HUMAN_RAG_CLIP,
        rag_motif_id=rag_id,
    )
    expr_cue = DecorSceneCue(
        cue_id="cls_expr",
        channel=VisualChannel.CLASSIC,
        start_s=36.0,
        end_s=45.0,
        classic_op=ClassicSceneOp.PARAMETRIC_EXPR,
        parametric=ParametricExprSpec(
            n_lines=6,
            x_expr="240 * cos(2 * pi * u + idx_norm * pi)",
            y_expr="120 * sin(2 * pi * u)",
            rot_expr="15 * sin(pi * u)",
        ),
    )

    # 违规 1：放置在 S1_SymClimax 内的扩展 cue -> 必须剔除
    climax_ext = DecorSceneCue(
        cue_id="ext_in_climax",
        channel=VisualChannel.EXTENDED,
        start_s=16.0,
        end_s=20.0,
        extended_op=ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
        placement_phase=ExtendedPlacementPhase.POST_CLIMAX_REST,
        peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
    )
    # 违规 2：声称中央多边形遮挡 -> 必须剔除
    center_block_ext = DecorSceneCue(
        cue_id="ext_center_hex",
        channel=VisualChannel.EXTENDED,
        start_s=23.5,
        end_s=27.0,
        extended_op=ExtendedAccentOp.CORNER_BRACKET_PULSE,
        placement_phase=ExtendedPlacementPhase.POST_CLIMAX_REST,
        peripheral_zone=PeripheralZone.OUTER_CORNERS,
        extra_params={"shape": "center_hexagon"},
    )
    # 违规 3（通过 model_construct 绕过字段校验）：单次脉冲 2.8s (>1.25s) 且非零锚点落入中央落键区 -> 必须钳位
    overlong_and_inner_ext = DecorSceneCue.model_construct(
        cue_id="ext_overlong_inner",
        channel=VisualChannel.EXTENDED,
        start_s=23.5,
        end_s=28.0,
        section_id=3,
        twin_group_id=-1,
        classic_op=None,
        extended_op=ExtendedAccentOp.PERIPHERAL_BEAM_PAIR,
        n_lines=10,
        intensity=0.8,
        alpha_peak=250.0,
        spin_deg=0.0,
        stagger_s=0.05,
        easing_in=18,
        easing_out=9,
        anchor_x_px=120.0,  # 落入 |x| < PERIPHERAL_INNER_X_PX 中央神圣区！
        anchor_y_px=0.0,
        radius_px=180.0,
        placement_phase=ExtendedPlacementPhase.POST_CLIMAX_REST,
        peripheral_zone=PeripheralZone.LEFT_RIGHT_EDGES,
        temporal_symmetry=TemporalSymmetryMode.MIRROR_LR,
        single_pulse_dur_s=2.80,
        antiphonal_delay_s=0.55,
        scale_x=0.08,
        scale_y=2.0,
        color_rgb=(120, 210, 240),
        color_end_rgb=(180, 200, 240),
        parametric=None,
        rag_motif_id=None,
        extra_params={},
    )

    dirty_plan = ChoreographyDirectorPlan.model_construct(
        schema_version="route_b_v3",
        control_sheet=sheet,
        enable_extended=True,
        artistic_concept="dirty",
        user_prompt="",
        director_backend="test",
        theme_palette=NAMED_THEME_PALETTES["cool_cyan"],
        work_mode_overrides={2: WorkStageOverride.TOP_BOTTOM, 99: WorkStageOverride.CRADLE_V},
        classic_cues=[bad_rag_cue, valid_rag_cue, expr_cue],
        extended_cues=[climax_ext, center_block_ext, overlong_and_inner_ext],
        rag_citations=[rag_id, "rag_hallucinated_999"],
    )

    cleaned_compact = sanitize_director_plan(
        dirty_plan,
        structure,
        allowed_rag_ids={rag_id},
        allow_parametric_expr=False,
    )
    # 无效 RAG 与 compact 档位下的 PARAMETRIC_EXPR 均被拦截
    assert [c.cue_id for c in cleaned_compact.classic_cues] == ["cls_good_rag"]
    assert cleaned_compact.rag_citations == [rag_id]
    assert 99 not in cleaned_compact.work_mode_overrides

    # S1 与中央六边形扩展 cue 被剔除；过长脉冲与内侵锚点被硬钳位到合法余光区
    assert [c.cue_id for c in cleaned_compact.extended_cues] == ["ext_overlong_inner"]
    fixed_ext = cleaned_compact.extended_cues[0]
    assert fixed_ext.single_pulse_dur_s <= EXTENDED_MAX_SINGLE_PULSE_S
    assert abs(fixed_ext.anchor_x_px) >= PERIPHERAL_INNER_X_PX
    assert fixed_ext.alpha_peak <= EXTENDED_MAX_ALPHA
    assert fixed_ext.n_lines <= 8

    # enable_extended=False 必须物理清空扩展轨且零损保留经典轨
    disabled = sanitize_director_plan(
        cleaned_compact.model_copy(update={"enable_extended": False}),
        structure,
        allowed_rag_ids={rag_id},
        allow_parametric_expr=False,
    )
    assert disabled.enable_extended is False
    assert disabled.extended_cues == []
    assert disabled.classic_cues == cleaned_compact.classic_cues


# ── 3. direct_choreography_plan 离线 MERT+RAG 与 Mock Omni 端到端测试 ────────────────


def test_direct_choreography_plan_offline_rag_twin_consistency_and_fallback() -> None:
    mert = _make_structured_mert(duration_s=96.0, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=96.0)
    rag_matches = _make_sample_rag_matches()

    plan = direct_choreography_plan(
        structure,
        style_preset="balanced",
        difficulty=15.0,
        user_prompt="古风史诗感，副歌后留白用冷青余光呼应",
        rag_matches=rag_matches,
        enable_extended=True,
    )
    assert plan.director_backend == "offline_mert_rag"
    assert plan.enable_extended is True
    assert plan.theme_palette == NAMED_THEME_PALETTES["cool_cyan"]
    assert len(plan.classic_cues) >= 3
    assert set(plan.rag_citations).issubset({m.motif.motif_id for m in rag_matches})

    # 验证孪生乐段具备一致的经典轨算子选择
    twin_ops: dict[int, set[ClassicSceneOp]] = {}
    for cue in plan.classic_cues:
        if (
            cue.twin_group_id >= 0
            and cue.classic_op is not None
            and "climax_cascade" not in cue.cue_id
        ):
            twin_ops.setdefault(cue.twin_group_id, set()).add(cue.classic_op)
    assert all(len(ops) == 1 for ops in twin_ops.values())

    # 验证所有扩展轨均遵守三大铁律
    for ext in plan.extended_cues:
        assert ext.single_pulse_dur_s <= EXTENDED_MAX_SINGLE_PULSE_S
        assert ext.peripheral_zone is not None
        assert ext.placement_phase in {
            ExtendedPlacementPhase.POST_CLIMAX_REST,
            ExtendedPlacementPhase.RISING_PROGRESSION,
        }
        sec = plan.control_sheet.section_at(0.5 * (ext.start_s + ext.end_s))
        assert sec.archetype not in {
            StageArchetype.S1_SYM_CLIMAX,
            StageArchetype.S3_KINETIC_BURST,
        }

    # 完美纯经典回退：经典轨与工作线覆写零改动
    classic_only = plan.without_extended()
    assert classic_only.enable_extended is False
    assert classic_only.extended_cues == []
    assert classic_only.classic_cues == plan.classic_cues
    assert classic_only.work_mode_overrides == plan.work_mode_overrides

    # 自然语言要求纯经典模式 -> 自动关闭扩展轨
    prompt_classic = direct_choreography_plan(
        structure,
        user_prompt="关闭扩展轨，只用纯经典白线",
        rag_matches=rag_matches,
        enable_extended=True,
    )
    assert prompt_classic.enable_extended is False
    assert prompt_classic.extended_cues == []


def test_direct_choreography_plan_mock_frontier_and_compact_omni(tmp_path: Path) -> None:
    sheet, structure = _make_synthetic_sheet_and_structure()
    rag_matches = _make_sample_rag_matches()
    wav_path = _make_wav_file(tmp_path / "song.wav", duration_s=1.0)

    # 先检查 Prompt 分级：compact 禁止 PARAMETRIC_EXPR，frontier 开放 PARAMETRIC_EXPR
    ext_wins = identify_extended_windows(sheet, structure)
    sys_frontier, user_frontier = build_director_v3_prompt(
        sheet,
        ext_wins,
        rag_matches=rag_matches,
        user_prompt="Epic cinematic stage",
        allow_parametric_expr=True,
    )
    sys_compact, _ = build_director_v3_prompt(
        sheet,
        ext_wins,
        rag_matches=rag_matches,
        allow_parametric_expr=False,
    )
    assert "FRONTIER TIER" in sys_frontier
    assert "COMPACT TIER" in sys_compact
    assert "rag_gold_001" in user_frontier

    # 使用真实 analyze_audio_structure 构造音频结构，模拟商业 Omni 输出合法 + 违规混合指令
    mert = _make_structured_mert(duration_s=80.0, feat_dim=32, seed=21)
    real_struct = analyze_audio_structure(mert, duration_s=80.0)
    base_sheet = direct_from_mert_ssm(real_struct)
    legal_wins = identify_extended_windows(base_sheet, real_struct)
    assert legal_wins, "synthetic 80s audio should yield at least one legal extended window"
    w_sid, w_phase, w0, w1 = legal_wins[0]

    mock_json = {
        "artistic_concept": "Frontier audio-driven geometry",
        "enable_extended": True,
        "theme_palette": [[112, 218, 248], [176, 196, 238]],
        "work_mode_overrides": {str(w_sid): "CRADLE_V"},
        "classic_cues": [
            {
                "cue_id": "omni_expr_01",
                "channel": "classic",
                "start_s": 5.0,
                "end_s": 14.0,
                "classic_op": "PARAMETRIC_EXPR",
                "n_lines": 6,
                "parametric": {
                    "n_lines": 6,
                    "x_expr": "260 * cos(2 * pi * u)",
                    "y_expr": "140 * sin(2 * pi * u)",
                    "rot_expr": "18 * sin(pi * u)",
                },
            },
            {
                "cue_id": "omni_rag_01",
                "channel": "classic",
                "start_s": 20.0,
                "end_s": 32.0,
                "classic_op": "HUMAN_RAG_CLIP",
                "rag_motif_id": "rag_gold_001",
            },
            {
                "cue_id": "omni_bad_rag",
                "channel": "classic",
                "start_s": 34.0,
                "end_s": 42.0,
                "classic_op": "HUMAN_RAG_CLIP",
                "rag_motif_id": "nonexistent_motif",
            },
        ],
        "extended_cues": [
            {
                "cue_id": "omni_ext_good",
                "channel": "extended",
                "start_s": w0,
                "end_s": w1,
                "extended_op": "PERIPHERAL_BEAM_PAIR",
                "placement_phase": w_phase.value,
                "peripheral_zone": "LEFT_RIGHT_EDGES",
                "temporal_symmetry": "MIRROR_LR",
                "single_pulse_dur_s": 2.4,  # 故意超限 -> 自动钳位 <= 1.25
            },
        ],
    }

    def _openai_transport(
        _url: str,
        _headers: dict[str, str],
        _payload: dict[str, Any],
        _timeout_s: float,
    ) -> dict[str, Any]:
        return {"choices": [{"message": {"content": json.dumps(mock_json)}}]}

    frontier_plan = direct_choreography_plan(
        real_struct,
        rag_matches=rag_matches,
        client_config=OmniClientConfig(
            provider=OmniProvider.OPENAI_COMPAT,
            model="gpt-4o-audio-preview",
            api_key="test-key",
        ),
        audio_path=wav_path,
        transport=_openai_transport,
    )
    assert frontier_plan.director_backend == "openai_compat:gpt-4o-audio-preview"
    cls_ids = {c.cue_id for c in frontier_plan.classic_cues}
    assert "omni_expr_01" in cls_ids
    assert "omni_rag_01" in cls_ids
    assert "omni_bad_rag" not in cls_ids
    assert len(frontier_plan.extended_cues) == 1
    assert frontier_plan.extended_cues[0].single_pulse_dur_s <= EXTENDED_MAX_SINGLE_PULSE_S

    # 同样响应交给 LOCAL_GGUF（compact 档位）-> 必须拦截 PARAMETRIC_EXPR
    compact_plan = direct_choreography_plan(
        real_struct,
        rag_matches=rag_matches,
        client_config=OmniClientConfig(provider=OmniProvider.LOCAL_GGUF),
        transport=_openai_transport,
    )
    assert compact_plan.director_backend == "local_gguf:LFM3-Omni-2B"
    assert all(
        c.classic_op is not ClassicSceneOp.PARAMETRIC_EXPR for c in compact_plan.classic_cues
    )

    # 本地 GGUF 断连且 strict=False -> 平滑回退至 offline_mert_rag
    def _offline_err(*_args: object) -> dict[str, Any]:
        raise ConnectionRefusedError("offline")

    fb_plan = direct_choreography_plan(
        real_struct,
        rag_matches=rag_matches,
        client_config=OmniClientConfig(provider=OmniProvider.LOCAL_GGUF, strict=False),
        transport=_offline_err,
    )
    assert fb_plan.director_backend == "offline_mert_rag"


# ── 4. NaturalLanguageChoreoEditor & ChoreoEditSession 双语编辑与撤销栈测试 ──────────


def test_nl_editor_bilingual_instructions_and_stage1_redecode_flags() -> None:
    mert = _make_structured_mert(duration_s=96.0, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=96.0)
    rag_matches = _make_sample_rag_matches()
    base_plan = direct_choreography_plan(structure, rag_matches=rag_matches, enable_extended=True)
    editor = NaturalLanguageChoreoEditor(rag_matches=rag_matches)

    # 1. 关闭扩展轨 -> CPU 快速路径（requires_stage1_redecode=False）
    plan1, p1, diff1 = editor.edit(base_plan, "关闭扩展轨，切回纯经典模式")
    assert p1.requires_stage1_redecode is False
    assert plan1.enable_extended is False
    assert plan1.active_extended_cues() == []
    assert plan1.classic_cues == base_plan.classic_cues
    assert diff1

    # 2. 重新开启扩展轨 + 改冷青配色
    plan2, p2, _ = editor.edit(plan1, "开启扩展轨并把扩展轨改成冷青配色")
    assert p2.requires_stage1_redecode is False
    assert plan2.enable_extended is True
    assert plan2.theme_palette == NAMED_THEME_PALETTES["cool_cyan"]

    # 3. 休息段加左右呼应余光光束（<= 0.65s，余光区 + MIRROR_LR）
    plan3, p3, _ = editor.edit(plan2, "在 0:45 休息段加左右呼应余光光束")
    assert p3.requires_stage1_redecode is False
    ext_add_ops = [op for op in p3.ops if op.op is PatchOpKind.ADD_CUE and op.cue is not None]
    assert len(ext_add_ops) == 1
    added_ext = ext_add_ops[0].cue
    assert added_ext is not None
    assert added_ext.channel is VisualChannel.EXTENDED
    assert added_ext.extended_op is ExtendedAccentOp.PERIPHERAL_BEAM_PAIR
    assert added_ext.temporal_symmetry is TemporalSymmetryMode.MIRROR_LR
    assert added_ext.peripheral_zone is PeripheralZone.LEFT_RIGHT_EDGES
    assert added_ext.single_pulse_dur_s <= 0.65
    assert len(plan3.extended_cues) == len(plan2.extended_cues) + 1

    # 4. 经典轨多米诺瀑布
    plan4, p4, _ = editor.edit(plan3, "在 0:50~1:05 加多米诺瀑布")
    assert p4.requires_stage1_redecode is False
    assert any(
        c.classic_op is ClassicSceneOp.DOMINO_CASCADE and abs(c.start_s - 50.0) < 0.2
        for c in plan4.classic_cues
    )

    # 5. 副歌加旋转光带
    plan5, p5, _ = editor.edit(plan4, "在副歌加旋转光带")
    assert p5.requires_stage1_redecode is False
    assert any(c.classic_op is ClassicSceneOp.PIVOT_RIBBON for c in plan5.classic_cues)

    # 6. 秒数区间加主线残影
    plan6, p6, _ = editor.edit(plan5, "在 45s-65s 加主线残影")
    assert p6.requires_stage1_redecode is False
    assert any(
        c.classic_op is ClassicSceneOp.AFTERIMAGE_TRAIL and abs(c.start_s - 45.0) < 0.2
        for c in plan6.classic_cues
    )

    # 7. 桥段加蓄力黑屏炸场
    plan7, p7, _ = editor.edit(plan6, "在桥段加蓄力黑屏炸场")
    assert p7.requires_stage1_redecode is False
    assert any(c.classic_op is ClassicSceneOp.BLACKOUT_SHUTTER for c in plan7.classic_cues)

    # 8. 英文前奏加纵深外框
    plan8, p8, _ = editor.edit(plan7, "Add perspective frame in intro")
    assert p8.requires_stage1_redecode is False
    assert any(
        c.classic_op is ClassicSceneOp.PERSPECTIVE_FRAME and c.start_s == 0.0
        for c in plan8.classic_cues
    )


def test_nl_editor_rag_remove_and_energy_scaling() -> None:
    mert = _make_structured_mert(duration_s=96.0, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=96.0)
    rag_matches = _make_sample_rag_matches()
    base_plan = direct_choreography_plan(structure, rag_matches=rag_matches, enable_extended=True)
    editor = NaturalLanguageChoreoEditor(rag_matches=rag_matches)

    # 9. 用 RAG 人类参考片段替换 0:30~0:45 的装饰
    plan9, p9, _ = editor.edit(base_plan, "用 RAG 人类参考片段替换 0:30~0:45 的装饰")
    assert p9.requires_stage1_redecode is False
    op_kinds9 = [op.op for op in p9.ops]
    assert PatchOpKind.REMOVE_CUES_IN_RANGE in op_kinds9
    assert PatchOpKind.ADD_CUE in op_kinds9
    assert any(
        c.classic_op is ClassicSceneOp.HUMAN_RAG_CLIP and abs(c.start_s - 30.0) < 0.2
        for c in plan9.classic_cues
    )

    # 10. 删除 0:30~0:45 的装饰
    plan10, p10, _ = editor.edit(plan9, "删除 0:30~0:45 的装饰")
    assert p10.requires_stage1_redecode is False
    assert not any(min(c.end_s, 45.0) - max(c.start_s, 30.0) > 0.05 for c in plan10.classic_cues)

    # 11. 整体更克制/减少闪烁 + 镜头更动感
    plan11, p11, _ = editor.edit(plan10, "整体更克制减少闪烁")
    assert p11.requires_stage1_redecode is False
    assert (
        plan11.control_sheet.summary_stats()["mean_accent_density"]
        < plan10.control_sheet.summary_stats()["mean_accent_density"]
    )

    plan12, p12, _ = editor.edit(plan11, "镜头更动感加大运镜")
    assert p12.requires_stage1_redecode is False
    assert (
        plan12.control_sheet.summary_stats()["mean_camera_energy"]
        > plan11.control_sheet.summary_stats()["mean_camera_energy"]
    )


def test_nl_editor_work_mode_topology_and_compact_timestamps() -> None:
    mert = _make_structured_mert(duration_s=96.0, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=96.0)
    base_plan = direct_choreography_plan(structure, enable_extended=True)
    editor = NaturalLanguageChoreoEditor()

    # 工作线拓扑覆写（全部必须标记 requires_stage1_redecode=True！）
    topo_cases = [
        ("把 0:52~1:05 改成天地线", WorkStageOverride.TOP_BOTTOM),
        ("把第3段改成左下右下 V 翼", WorkStageOverride.CRADLE_V),
        ("Change section 2 to orthogonal L", WorkStageOverride.ORTHOGONAL_L),
        ("把结尾改成侧墙", WorkStageOverride.SIDEWALL_DUAL),
        ("把前奏改成单线接力", WorkStageOverride.SOLO_HANDOFF),
        ("Change intro to single line", WorkStageOverride.SINGLE_W1),
    ]
    cur = base_plan
    for instr, expected_mode in topo_cases:
        cur, patch, _ = editor.edit(cur, instr)
        assert patch.requires_stage1_redecode is True, f"Failed flag for: {instr}"
        assert expected_mode in cur.work_mode_overrides.values()

    # 校验无空格中文时间戳解析
    scope_tight = resolve_time_scope(base_plan, "在0:45休息段加余光光束")
    assert abs(scope_tight.start_s - 45.0) < 1e-3


def test_choreo_edit_session_undo_redo_persistence_and_mock_omni(tmp_path: Path) -> None:
    mert = _make_structured_mert(duration_s=80.0, feat_dim=32, seed=5)
    structure = analyze_audio_structure(mert, duration_s=80.0)
    base_plan = direct_choreography_plan(structure, enable_extended=True)

    session = ChoreoEditSession(base_plan)
    assert session.can_undo is False
    assert session.can_redo is False

    p1, _ = session.apply_instruction("把扩展轨改成暖金配色")
    assert p1.requires_stage1_redecode is False
    assert session.current_plan.theme_palette == NAMED_THEME_PALETTES["warm_gold"]

    p2, _ = session.apply_instruction("把 0:40~0:50 改成天地线")
    assert p2.requires_stage1_redecode is True
    assert session.requires_stage1_redecode is True
    assert len(session.history) == 2

    # 撤销 -> 回到第 1 步状态，Stage-1 重解码标记恢复为 False
    after_undo = session.undo()
    assert after_undo.theme_palette == NAMED_THEME_PALETTES["warm_gold"]
    assert session.requires_stage1_redecode is False
    assert session.can_redo is True

    # 再撤销 -> 精确回到基线方案
    back_to_base = session.undo()
    assert back_to_base.model_dump() == base_plan.model_dump()
    assert session.can_undo is False

    # 重做两步 -> 精确恢复
    session.redo()
    session.redo()
    assert len(session.history) == 2
    assert session.requires_stage1_redecode is True
    summary_text = session.export_diff_summary()
    assert "STAGE1-REDECODE" in summary_text
    assert "CPU-FAST" in summary_text

    # JSON 完整会话持久化与载入往返
    sess_file = tmp_path / "session.json"
    plan_file = tmp_path / "plan.json"
    session.save_session(sess_file)
    session.save_plan(plan_file)

    restored_session = ChoreoEditSession.load_session(sess_file)
    restored_plan = ChoreoEditSession.load_plan(plan_file)
    assert len(restored_session.history) == 2
    assert restored_session.current_plan.model_dump() == session.current_plan.model_dump()
    assert restored_plan.model_dump() == session.current_plan.model_dump()

    # 测试在线 Mock Omni 语义 Patch 编译与回退
    def _mock_patch_llm(
        _url: str,
        _headers: dict[str, str],
        _payload: dict[str, Any],
        _timeout_s: float,
    ) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "rationale": "Switch palette to crimson and soften accents",
                                "ops": [
                                    {"op": "SET_THEME_PALETTE", "palette": [[232, 118, 134]]},
                                    {"op": "SCALE_ACCENT_DENSITY", "scale_factor": 0.75},
                                ],
                            },
                        ),
                    },
                },
            ],
        }

    omni_patch = parse_nl_edit_to_patch(
        base_plan,
        "Make the stage crimson and softer",
        client_config=OmniClientConfig(
            provider=OmniProvider.OPENAI_COMPAT,
            model="gpt-4o-audio-preview",
            api_key="test-key",
        ),
        transport=_mock_patch_llm,
    )
    assert omni_patch.parser_backend == "openai_compat:gpt-4o-audio-preview"
    assert omni_patch.requires_stage1_redecode is False
    patched_plan, diffs = apply_choreography_patch(base_plan, omni_patch)
    assert patched_plan.theme_palette == ((232, 118, 134),)
    assert len(diffs) == 2


# ── 5. CLI 冒烟测试（既有命令无损 + route-b-direct & route-b-edit 端到端）──────────────


def test_cli_existing_and_route_b_subcommands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    # 既有子命令参数解析 100% 保持兼容
    gen_args = parser.parse_args(
        ["generate", "--feature", "f.npz", "--out-dir", "out", "--difficulty", "15.5"],
    )
    assert gen_args.command == "generate"
    assert gen_args.difficulty == 15.5

    dec_args = parser.parse_args(["decompile", "--chart", "chart.json"])
    assert dec_args.command == "decompile"

    # 端到端运行 route-b-direct（纯 CPU 合成 .npy 特征）
    mert = _make_structured_mert(duration_s=64.0, feat_dim=16, seed=9)
    feat_path = tmp_path / "song_mert.npy"
    np.save(feat_path, mert)
    plan_path = tmp_path / "plan.json"

    rc_dir = cli_main(
        [
            "route-b-direct",
            "--feature",
            str(feat_path),
            "--out-plan",
            str(plan_path),
            "--prompt",
            "古风冷青配色",
            "--provider",
            "offline",
        ],
    )
    assert rc_dir == 0
    out_dir = json.loads(capsys.readouterr().out)
    assert plan_path.is_file()
    assert out_dir["plan_summary"]["director_backend"] == "offline_mert_rag"

    # 测试 --no-extended 完美纯经典模式
    classic_path = tmp_path / "plan_classic.json"
    rc_cls = cli_main(
        [
            "route-b-direct",
            "--feature",
            str(feat_path),
            "--out-plan",
            str(classic_path),
            "--no-extended",
        ],
    )
    assert rc_cls == 0
    out_cls = json.loads(capsys.readouterr().out)
    assert out_cls["plan_summary"]["enable_extended"] is False
    assert out_cls["plan_summary"]["n_extended_cues"] == 0

    # 端到端运行 route-b-edit（CPU 快速装饰编辑 -> requires_stage1_redecode=False）
    edited_path = tmp_path / "plan_edited.json"
    rc_edit1 = cli_main(
        [
            "route-b-edit",
            "--plan",
            str(plan_path),
            "--instruction",
            "在 0:20~0:35 加多米诺瀑布",
            "--out-plan",
            str(edited_path),
        ],
    )
    assert rc_edit1 == 0
    rep1 = json.loads(capsys.readouterr().out)
    assert rep1["requires_stage1_redecode"] is False
    assert edited_path.is_file()

    # 端到端运行 route-b-edit（工作线构型覆写 -> requires_stage1_redecode=True）
    rc_edit2 = cli_main(
        [
            "route-b-edit",
            "--plan",
            str(edited_path),
            "--instruction",
            "把 0:30~0:45 改成天地线",
        ],
    )
    assert rc_edit2 == 0
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["requires_stage1_redecode"] is True
    loaded_final = ChoreographyDirectorPlan.model_validate_json(
        edited_path.read_text(encoding="utf-8"),
    )
    assert WorkStageOverride.TOP_BOTTOM in loaded_final.work_mode_overrides.values()
