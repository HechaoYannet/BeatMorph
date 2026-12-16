"""Route B v2 纯 CPU 单元测试（零权重、零 GPU、零网络依赖）。"""

from __future__ import annotations

import ast
import io
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from beatmorph_liner.route_b import (
    AUDIO_TWIN_MIN_GAP_S,
    DEFAULT_RPE_VERSION,
    FINE_RATE_HZ,
    FINE_SUBSTEPS,
    MAX_CLUTTER_CAP,
    MAX_G8_SLOTS,
    MAX_S1_FRACTION,
    MAX_S3_FRACTION,
    NUM_WORK_LINES,
    STAGE_CRADLE_V,
    STAGE_ORTHO_L_LEFT,
    STAGE_ORTHO_L_RIGHT,
    STAGE_SIDEWALL_DUAL,
    STAGE_TOP_BOTTOM,
    STEP_RATE_HZ,
    ChoreographyBatch,
    ConstantMeanBaseline,
    DirectorSection,
    GlobalControlSheet,
    OmniDirectorConfig,
    OpenAICompatOmniDirector,
    RouteBChoreographer,
    RouteBModelConfig,
    RouteBPrediction,
    StageArchetype,
    analyze_audio_structure,
    apply_multiline_note_zone_guard,
    build_musical_sparse_mask,
    compile_final_chart,
    compile_working_rig,
    compute_choreography_loss,
    compute_multiline_playability_metrics,
    direct_from_mert_ssm,
    extract_route_b_targets,
    plan_stage_windows,
    verify_father_dag_acyclic,
)

from beatmorph.core.contracts import (
    MERT_FRAME_RATE_HZ,
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    Beat,
    BpmPoint,
    ChartMeta,
    EventKeyframe,
    EventLayer,
    JudgeLine,
    NoteType,
    PhigrosChart,
    PhigrosNote,
    Side,
)
from beatmorph.data.tracks import sample_world_tracks
from beatmorph.field.grid import seconds_to_tau
from beatmorph.io.formats.rpejson import beat_from_tau, write_rpejson


def _make_structured_mert(
    duration_s: float = 96.0, feat_dim: int = 32, seed: int = 7
) -> np.ndarray:
    """构造含明确曲式（Intro / Verse A / Chorus B / Verse A' / Chorus B'）与强鼓点瞬态的合成 MERT。"""
    rng = np.random.default_rng(seed)
    rate = float(MERT_FRAME_RATE_HZ)
    n_frames = round(duration_s * rate)
    t_s = np.arange(n_frames, dtype=np.float64) / rate

    v_intro = rng.normal(0.0, 0.3, size=(feat_dim,))
    v_verse = rng.normal(0.0, 1.0, size=(feat_dim,))
    v_chorus = rng.normal(0.0, 1.8, size=(feat_dim,))
    v_verse /= np.linalg.norm(v_verse)
    v_chorus /= np.linalg.norm(v_chorus)
    v_intro /= np.linalg.norm(v_intro)

    emb = np.zeros((n_frames, feat_dim), dtype=np.float32)
    for i, ts in enumerate(t_s):
        if ts < 16.0:
            base = 0.6 * v_intro
            jitter = 0.03
        elif ts < 36.0 or (56.0 <= ts < 76.0):
            base = 1.4 * v_verse
            jitter = 0.14
        else:
            base = 2.6 * v_chorus
            jitter = 0.30
        emb[i] = (base + rng.normal(0.0, jitter, size=(feat_dim,))).astype(np.float32)

    # 在每 0.5 秒（120 BPM 节拍）注入清晰瞬态鼓点脉冲
    beat_frames = np.arange(round(16.0 * rate), n_frames, round(0.5 * rate))
    pulse_dir = np.ones(feat_dim, dtype=np.float32) / math.sqrt(feat_dim)
    for bf in beat_frames:
        if 0 <= bf < n_frames:
            emb[bf] += 2.2 * pulse_dir
    return emb


def _make_synthetic_prediction(n_steps: int, duration_s: float) -> RouteBPrediction:
    t = np.linspace(0.0, duration_s, n_steps, dtype=np.float32)
    cam = np.stack(
        [
            0.18 * np.sin(2.0 * math.pi * t / 12.0),
            0.14 * np.cos(2.0 * math.pi * t / 9.0),
            0.25 * np.sin(2.0 * math.pi * t / 14.0),
            0.12 * np.sin(2.0 * math.pi * t / 8.0),
        ],
        axis=-1,
    ).astype(np.float32)
    work_pose = np.zeros((n_steps, NUM_WORK_LINES, 3), dtype=np.float32)
    work_pose[:, 0, 1] = -0.58 + 0.05 * np.sin(2.0 * math.pi * t / 6.0)
    work_pose[:, 1, 1] = -0.18 + 0.06 * np.cos(2.0 * math.pi * t / 7.0)
    work_pose[:, 2, 1] = 0.16 + 0.05 * np.sin(2.0 * math.pi * t / 5.0)
    work_vis = np.stack(
        [
            np.ones(n_steps, dtype=np.float32),
            (0.5 + 0.4 * np.sin(2.0 * math.pi * t / 20.0)).astype(np.float32),
            (0.35 + 0.35 * np.cos(2.0 * math.pi * t / 24.0)).astype(np.float32),
        ],
        axis=-1,
    )
    work_act = work_vis.copy()
    g8_prob = np.full(n_steps, 0.72, dtype=np.float32)
    g8_params = np.zeros((n_steps, 4), dtype=np.float32)
    g8_params[:, 0] = 0.62
    g8_params[:, 1] = 0.25
    g8_params[:, 2] = math.sqrt(1.0 - 0.25 * 0.25)
    g8_params[:, 3] = 0.50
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


def _build_native_and_baked_charts(duration_s: float = 24.0) -> tuple[PhigrosChart, PhigrosChart]:
    """构造含 father 摄像机 + 2 工作线 + G8 消散扫线的原生谱面与其 1/8 拍线性烘焙等价谱。"""
    bpm_points = [BpmPoint(time_beats=0.0, bpm=120.0)]
    end_b = beat_from_tau(float(seconds_to_tau(duration_s, bpm_points)))
    half_w = float(RPE_STAGE_HALF_WIDTH)
    half_h = float(RPE_STAGE_HALF_HEIGHT)

    # Line 0: CameraRig
    cam_layer = EventLayer(
        layer_index=0,
        move_x=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=Beat(i=24),
                start=0.0,
                end=0.22 * half_w,
                easing_type=6,
            ),
            EventKeyframe(
                start_time=Beat(i=24),
                end_time=end_b,
                start=0.22 * half_w,
                end=-0.15 * half_w,
                easing_type=6,
            ),
        ],
        move_y=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=Beat(i=24),
                start=0.0,
                end=0.14 * half_h,
                easing_type=6,
            ),
            EventKeyframe(
                start_time=Beat(i=24),
                end_time=end_b,
                start=0.14 * half_h,
                end=-0.10 * half_h,
                easing_type=6,
            ),
        ],
        rotate=[
            EventKeyframe(
                start_time=Beat(i=0), end_time=Beat(i=24), start=0.0, end=12.0, easing_type=6
            ),
            EventKeyframe(
                start_time=Beat(i=24), end_time=end_b, start=12.0, end=-8.0, easing_type=6
            ),
        ],
        alpha=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=0.0, end=0.0, easing_type=1)
        ],
        speed=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=10.0, end=10.0, easing_type=1)
        ],
    )
    # Line 1: Primary Working Line (father=0)
    w1_layer = EventLayer(
        layer_index=0,
        move_x=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=0.0, end=0.0, easing_type=1)
        ],
        move_y=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=end_b,
                start=-0.55 * half_h,
                end=-0.45 * half_h,
                easing_type=6,
            ),
        ],
        rotate=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=0.0, end=6.0, easing_type=6)
        ],
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=end_b,
                start=RPE_ALPHA_MAX,
                end=RPE_ALPHA_MAX,
                easing_type=1,
            )
        ],
        speed=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=10.0, end=10.0, easing_type=1)
        ],
    )
    # Line 2: G8 Transient EaseOut Sweep-and-Fade Accent (at t=6.0s and t=14.0s)
    g8_y: list[EventKeyframe] = []
    g8_a: list[EventKeyframe] = []
    for t_sp in (6.0, 14.0):
        b0 = beat_from_tau(float(seconds_to_tau(t_sp, bpm_points)))
        b_fl = beat_from_tau(float(seconds_to_tau(t_sp + 0.05, bpm_points)))
        b_en = beat_from_tau(float(seconds_to_tau(t_sp + 0.65, bpm_points)))
        g8_y.append(
            EventKeyframe(
                start_time=b0,
                end_time=b_en,
                start=-0.30 * half_h,
                end=0.50 * half_h,
                easing_type=8,
            ),
        )
        g8_a.append(
            EventKeyframe(start_time=b0, end_time=b_fl, start=0.0, end=220.0, easing_type=4)
        )
        g8_a.append(
            EventKeyframe(start_time=b_fl, end_time=b_en, start=220.0, end=0.0, easing_type=5)
        )
    g8_layer = EventLayer(
        layer_index=0,
        move_x=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=0.0, end=0.0, easing_type=1)
        ],
        move_y=g8_y,
        rotate=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=0.0, end=0.0, easing_type=1)
        ],
        alpha=[
            EventKeyframe(
                start_time=Beat(i=0),
                end_time=g8_a[0].start_time,
                start=0.0,
                end=0.0,
                easing_type=1,
            ),
            *g8_a,
        ],
        speed=[
            EventKeyframe(start_time=Beat(i=0), end_time=end_b, start=10.0, end=10.0, easing_type=1)
        ],
    )

    notes = [
        PhigrosNote(
            t=float(k) * 0.5,
            line_id=1,
            position_x=float((k % 5) - 2) * 120.0,
            side=Side.FRONT,
            type=NoteType.TAP,
            type_raw=1,
            above_raw=1,
        )
        for k in range(2, 44)
    ]
    meta = ChartMeta(name="TestNative", difficulty=14.0, chart_time_s=duration_s)
    native = PhigrosChart(
        meta=meta,
        bpm_points=bpm_points,
        lines=[
            JudgeLine(line_id=0, name="Cam", father=-1, is_cover=0, event_layers=[cam_layer]),
            JudgeLine(
                line_id=1, name="W1", father=0, rotate_with_father=True, event_layers=[w1_layer]
            ),
            JudgeLine(
                line_id=2,
                name="G8",
                father=0,
                rotate_with_father=True,
                is_cover=0,
                event_layers=[g8_layer],
            ),
        ],
        notes=notes,
    )

    # Kipphi 式烘焙版本：展平 father=-1 并以 1/16 拍（32 Hz @ 120 BPM）纯 Linear(1) 重采样世界轨迹
    n_bake = round(duration_s * 32.0)
    taus = np.linspace(0.0, float(seconds_to_tau(duration_s, bpm_points)), n_bake + 1)
    world = sample_world_tracks(native, taus).numpy()
    baked_lines: list[JudgeLine] = []
    for lid in range(len(native.lines)):
        mx, my, mr, ma = [], [], [], []
        for idx in range(n_bake):
            b0 = beat_from_tau(float(taus[idx]))
            b1 = beat_from_tau(float(taus[idx + 1]))
            if b1.to_beats() <= b0.to_beats():
                continue
            mx.append(
                EventKeyframe(
                    start_time=b0,
                    end_time=b1,
                    start=float(world[lid, idx, 0]),
                    end=float(world[lid, idx + 1, 0]),
                    easing_type=1,
                )
            )
            my.append(
                EventKeyframe(
                    start_time=b0,
                    end_time=b1,
                    start=float(world[lid, idx, 1]),
                    end=float(world[lid, idx + 1, 1]),
                    easing_type=1,
                )
            )
            mr.append(
                EventKeyframe(
                    start_time=b0,
                    end_time=b1,
                    start=float(world[lid, idx, 2]),
                    end=float(world[lid, idx + 1, 2]),
                    easing_type=1,
                )
            )
            ma.append(
                EventKeyframe(
                    start_time=b0,
                    end_time=b1,
                    start=float(world[lid, idx, 3]),
                    end=float(world[lid, idx + 1, 3]),
                    easing_type=1,
                )
            )
        baked_lines.append(
            JudgeLine(
                line_id=lid,
                name=f"Baked_{lid}",
                father=-1,
                is_cover=native.lines[lid].is_cover,
                event_layers=[
                    EventLayer(
                        layer_index=0,
                        move_x=mx,
                        move_y=my,
                        rotate=mr,
                        alpha=ma,
                        speed=[
                            EventKeyframe(
                                start_time=Beat(i=0),
                                end_time=end_b,
                                start=10.0,
                                end=10.0,
                                easing_type=1,
                            )
                        ],
                    ),
                ],
            ),
        )
    baked = native.model_copy(update={"lines": baked_lines})
    return native, baked


def test_contract_derived_constants() -> None:
    assert STEP_RATE_HZ * float(FINE_SUBSTEPS) == FINE_RATE_HZ
    assert float(MERT_FRAME_RATE_HZ) == 75.0
    assert MAX_CLUTTER_CAP <= 2.5
    assert MAX_S1_FRACTION <= 0.12
    assert MAX_S3_FRACTION <= 0.04


def test_director_audio_structure_twins_and_style_presets() -> None:
    mert = _make_structured_mert(duration_s=96.0, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=96.0)
    assert structure.n_steps == round(96.0 * STEP_RATE_HZ)
    assert structure.mert_4hz.shape == (structure.n_steps, 32)
    assert structure.fine_onset.shape == (structure.n_steps, FINE_SUBSTEPS)
    assert len(structure.section_boundaries_s) >= 4
    assert any(g >= 0 for g in structure.section_twin_groups)

    # 验证远距音频孪生步索引满足最小跨度
    min_gap = round(AUDIO_TWIN_MIN_GAP_S * STEP_RATE_HZ)
    steps_arr = np.arange(structure.n_steps)[:, None]
    gaps = np.abs(structure.twin_indices - steps_arr)
    assert int(np.min(gaps)) >= min_gap - 2

    bal = direct_from_mert_ssm(structure, style_preset="balanced", difficulty=15.0)
    cin = direct_from_mert_ssm(structure, style_preset="cinematic_camera", difficulty=15.0)
    mini = direct_from_mert_ssm(structure, style_preset="minimalist_calm", difficulty=15.0)

    for sheet in (bal, cin, mini):
        stats = sheet.summary_stats()
        assert stats["s1_fraction"] <= MAX_S1_FRACTION + 1e-4
        assert stats["s3_fraction"] <= MAX_S3_FRACTION + 1e-4
        assert stats["twin_consistent"] is True
        assert all(sec.clutter_cap <= MAX_CLUTTER_CAP for sec in sheet.sections)
        arch_ids, budgets = sheet.to_step_conditioning(structure.n_steps)
        assert arch_ids.shape == (structure.n_steps,)
        assert budgets.shape == (structure.n_steps, 6)
        assert np.isfinite(budgets).all()

    bal_s = bal.summary_stats()
    cin_s = cin.summary_stats()
    mini_s = mini.summary_stats()
    assert mini_s["mean_camera_energy"] < bal_s["mean_camera_energy"]
    assert mini_s["mean_accent_density"] < bal_s["mean_accent_density"]
    assert mini_s["mean_clutter_cap"] < bal_s["mean_clutter_cap"]
    assert cin_s["mean_camera_energy"] >= bal_s["mean_camera_energy"]


def test_openai_compat_director_parses_and_enforces_invariants() -> None:
    mert = _make_structured_mert(duration_s=64.0, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=64.0)
    # 故意构造违规输出（S1 超过 12% 且同一孪生组原型不一致）检验硬清洗不变量
    raw_sheet = {
        "duration_s": 64.0,
        "style_preset": "balanced",
        "sections": [
            {
                "section_id": 0,
                "start_s": 0.0,
                "end_s": 20.0,
                "archetype": "S1_SymClimax",
                "camera_energy": 0.8,
                "accent_density": 0.8,
                "clutter_cap": 2.4,
                "readability_floor": 0.8,
                "target_active_lines": 2.5,
                "twin_group_id": 0,
            },
            {
                "section_id": 1,
                "start_s": 20.0,
                "end_s": 44.0,
                "archetype": "S2_LayeredCamera",
                "camera_energy": 0.6,
                "accent_density": 0.5,
                "clutter_cap": 1.8,
                "readability_floor": 0.9,
                "target_active_lines": 1.5,
                "twin_group_id": -1,
            },
            {
                "section_id": 2,
                "start_s": 44.0,
                "end_s": 64.0,
                "archetype": "S4_FramedCalm",
                "camera_energy": 0.5,
                "accent_density": 0.4,
                "clutter_cap": 1.5,
                "readability_floor": 0.9,
                "target_active_lines": 1.5,
                "twin_group_id": 0,
            },
        ],
    }
    fake_resp = json.dumps({"choices": [{"message": {"content": json.dumps(raw_sheet)}}]}).encode(
        "utf-8",
    )

    class _FakeHTTPResp(io.BytesIO):
        def __enter__(self) -> _FakeHTTPResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    director = OpenAICompatOmniDirector(
        OmniDirectorConfig(base_url="http://127.0.0.1:8080/v1", model="LFM3-Omni-2B", strict=True),
    )
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(fake_resp)):
        cleaned = director.direct(structure, difficulty=15.0)

    stats = cleaned.summary_stats()
    assert stats["director_source"] == "openai_compat:LFM3-Omni-2B"
    assert stats["twin_consistent"] is True
    assert stats["s1_fraction"] <= MAX_S1_FRACTION + 1e-4

    # 离线不可达且 strict=False 时平滑回退到确定性 MERT-SSM 导演
    fallback_dir = OpenAICompatOmniDirector(
        OmniDirectorConfig(base_url="http://127.0.0.1:1/v1", strict=False),
    )
    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        fb = fallback_dir.direct(structure, difficulty=15.0)
    assert fb.director_source == "deterministic_mert_ssm"


def test_target_extraction_compiler_invariance_and_g8_detection() -> None:
    native, baked = _build_native_and_baked_charts(duration_s=24.0)
    mert = _make_structured_mert(duration_s=24.0, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=24.0)

    tgt_native = extract_route_b_targets(native, structure, chart_id=101, difficulty=14.0)
    tgt_baked = extract_route_b_targets(baked, structure, chart_id=102, difficulty=14.0)

    assert np.isfinite(tgt_native.cam_pose).all()
    assert np.isfinite(tgt_native.work_pose).all()
    assert float(np.sum(tgt_native.g8_trigger)) >= 1.0
    assert float(np.sum(tgt_baked.g8_trigger)) >= 1.0

    # 原生 father+缓动 与 1/8 拍烘焙线性版本的提取摄像机与工作线目标高度一致
    cam_mae = float(np.mean(np.abs(tgt_native.cam_pose - tgt_baked.cam_pose)))
    work0_mae = float(np.mean(np.abs(tgt_native.work_pose[:, 0] - tgt_baked.work_pose[:, 0])))
    assert cam_mae < 0.03
    assert work0_mae < 0.03


def test_sparse_attention_model_param_budget_mask_and_mini_g1_overfit() -> None:
    # 1. 默认满配模型参数量严格落在 [2M, 8M] 区间
    full_model = RouteBChoreographer(RouteBModelConfig())
    n_params = full_model.count_parameters()
    assert 2_000_000 <= n_params <= 8_000_000

    # 2. 音乐稀疏注意力掩码覆盖局部窗 + 全局锚点 + 远距孪生 + 对角安全
    valid = torch.ones((2, 64), dtype=torch.bool)
    valid[1, 48:] = False
    twins = torch.zeros((2, 64, 4), dtype=torch.long)
    twins[:, :, 0] = 40
    mask = build_musical_sparse_mask(valid, twins, local_radius=4, global_stride=8, twin_radius=1)
    assert mask.shape == (2, 1, 64, 64)
    assert bool(mask[0, 0, 5, 40]) is True  # 远距孪生直连
    assert bool(mask[0, 0, 5, 16]) is True  # 全局步长锚点
    assert bool(mask[0, 0, 5, 8]) is True  # 局部窗内
    assert bool(mask[0, 0, 5, 29]) is False  # 非局部/非锚点/非孪生保持稀疏
    assert bool(mask[1, 0, 55, 55]) is True  # 填充行对角线防 NaN
    assert bool(mask[1, 0, 5, 55]) is False  # 有效查询不注意填充键

    # 3. 轻量模型 CPU 单批 G1 过拟合 + 常数基线 G3 验通
    torch.manual_seed(0)
    small_cfg = RouteBModelConfig(
        mert_dim=32,
        d_model=64,
        d_cond=16,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        mert_dropout=0.0,
    )
    model = RouteBChoreographer(small_cfg)
    seq_len = 64
    batch = ChoreographyBatch(
        mert_4hz=torch.randn(2, seq_len, 32),
        fine_onset=torch.randn(2, seq_len, FINE_SUBSTEPS),
        audio_scalars=torch.rand(2, seq_len, 4),
        archetype_ids=torch.randint(0, 8, (2, seq_len)),
        control_budgets=torch.rand(2, seq_len, 6),
        twin_indices=twins,
        difficulty=torch.tensor([14.0, 15.5]),
        valid_mask=valid,
        target_cam=torch.randn(2, seq_len, 4) * 0.25,
        target_work_pose=torch.randn(2, seq_len, NUM_WORK_LINES, 3) * 0.3,
        target_work_vis=torch.rand(2, seq_len, NUM_WORK_LINES),
        target_work_active=(torch.rand(2, seq_len, NUM_WORK_LINES) > 0.4).float(),
        target_g8_trigger=(torch.rand(2, seq_len) > 0.8).float(),
        target_g8_params=torch.tensor([0.5, 0.0, 1.0, 0.25]).view(1, 1, 4).expand(2, seq_len, 4),
    )
    baseline = ConstantMeanBaseline.fit_from_batches([batch])
    base_loss = float(compute_choreography_loss(baseline.predict_like(batch), batch).recon.item())

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    start_loss = float(compute_choreography_loss(model(batch), batch).total.item())
    for _ in range(35):
        opt.zero_grad()
        loss = compute_choreography_loss(model(batch), batch)
        loss.total.backward()
        opt.step()
    end_loss_obj = compute_choreography_loss(model(batch), batch)
    assert math.isfinite(float(end_loss_obj.total.item()))
    assert float(end_loss_obj.total.item()) < 0.35 * start_loss
    assert float(end_loss_obj.recon.item()) < 0.50 * base_loss


def test_compiler_zero_drift_legality_and_style_contrast() -> None:
    duration_s = 64.0
    mert = _make_structured_mert(duration_s=duration_s, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=duration_s)
    pred = _make_synthetic_prediction(structure.n_steps, duration_s)

    bal_sheet = direct_from_mert_ssm(structure, style_preset="balanced", difficulty=15.0)
    mini_sheet = direct_from_mert_ssm(structure, style_preset="minimalist_calm", difficulty=15.0)

    # 1. 验证零累积漂移：同一物理秒预测分别用 120 BPM 与 165 BPM 编译，在物理秒点采样世界坐标一致
    bpm_120 = [BpmPoint(time_beats=0.0, bpm=120.0)]
    bpm_165 = [BpmPoint(time_beats=0.0, bpm=165.0)]
    rig_120 = compile_working_rig(pred, bal_sheet, structure, bpm_120)
    rig_165 = compile_working_rig(pred, bal_sheet, structure, bpm_165)

    assert len(rig_120.lines) == 1 + NUM_WORK_LINES
    assert rig_120.lines[0].father == -1
    assert all(line.father == 0 and line.rotate_with_father for line in rig_120.lines[1:])

    probe_s = np.array([5.0, 20.0, 40.0, 58.0], dtype=np.float64)
    w_120 = sample_world_tracks(rig_120, seconds_to_tau(probe_s, bpm_120)).numpy()
    w_165 = sample_world_tracks(rig_165, seconds_to_tau(probe_s, bpm_165)).numpy()
    max_pos_diff_px = float(np.max(np.abs(w_120[:, :, :2] - w_165[:, :, :2])))
    max_rot_diff_deg = float(np.max(np.abs(w_120[:, :, 2] - w_165[:, :, 2])))
    assert max_pos_diff_px < 3.0
    assert max_rot_diff_deg < 0.6

    # 2. 注入合成音符编译终态谱面：验证 100% 合法、无环 father DAG、RPEJSON 可写、风格可控差异
    synth_notes = [
        PhigrosNote(
            t=float(k) * 0.5,
            line_id=1 if k % 3 != 0 else 2,
            position_x=float((k % 5) - 2) * 140.0,
            side=Side.FRONT,
            type=NoteType.TAP,
            type_raw=1,
            above_raw=1,
        )
        for k in range(4, 120)
    ]
    stage1_bal = rig_120.model_copy(update={"notes": synth_notes})
    final_bal, rep_bal, stats_bal = compile_final_chart(
        stage1_bal,
        pred,
        bal_sheet,
        structure,
        bpm_120,
    )
    final_mini, rep_mini, stats_mini = compile_final_chart(
        stage1_bal,
        pred,
        mini_sheet,
        structure,
        bpm_120,
    )

    assert rep_bal.is_legal
    assert rep_mini.is_legal
    assert rig_120.meta.rpe_version >= DEFAULT_RPE_VERSION
    assert final_bal.meta.rpe_version >= DEFAULT_RPE_VERSION
    assert final_mini.meta.rpe_version >= DEFAULT_RPE_VERSION
    assert verify_father_dag_acyclic(final_bal.lines)
    assert verify_father_dag_acyclic(final_mini.lines)
    assert len(final_bal.lines) <= 1 + NUM_WORK_LINES + MAX_G8_SLOTS
    assert stats_bal.n_g8_accents > 0
    assert stats_bal.n_g8_mirror_pairs > 0
    assert stats_bal.n_g4_rotating_accents > 0
    assert stats_bal.n_work_g6_pulses > 0
    assert len(dict(stats_bal.g8_motif_counts)) >= 3
    assert stats_mini.n_g8_accents > 0
    assert stats_mini.n_g8_accents < stats_bal.n_g8_accents
    assert stats_bal.peak_simultaneous_g8 <= 4

    raw_bytes = write_rpejson(final_bal, report=rep_bal)
    assert len(raw_bytes) > 1000


def _assert_rpe_engine_timeline_contract(chart: PhigrosChart, raw_bytes: bytes) -> None:
    root = json.loads(raw_bytes.decode("utf-8"))
    assert int(root["META"]["RPEVersion"]) >= 140
    for rpe_line in root["judgeLineList"]:
        for layer_idx, rpe_layer in enumerate(rpe_line["eventLayers"]):
            for track_key in (
                "moveXEvents",
                "moveYEvents",
                "rotateEvents",
                "alphaEvents",
                "speedEvents",
            ):
                events = rpe_layer.get(track_key, [])
                if events:
                    assert events[0]["startTime"] == [0, 0, 1]
            if layer_idx >= 1:
                assert "alphaEvents" not in rpe_layer
                assert "speedEvents" not in rpe_layer

    for line in chart.lines:
        for layer in line.event_layers:
            for fname in ("move_x", "move_y", "rotate", "alpha", "speed"):
                kfs = getattr(layer, fname)
                if kfs:
                    assert kfs[0].start_time.to_beats() == 0.0
            if layer.layer_index >= 1:
                assert not layer.alpha
                assert not layer.speed


def _make_visible_synth_notes(
    rig: PhigrosChart,
    duration_s: float,
    bpm_points: list[BpmPoint],
    *,
    step_s: float = 0.5,
) -> list[PhigrosNote]:
    """模拟 Stage-1 + LineFilter(strict_positive_alpha=True)：仅在模板可见工作线上生成测试音符。"""
    ts = np.arange(1.0, duration_s - 1.0, step_s, dtype=np.float64)
    w = sample_world_tracks(rig, seconds_to_tau(ts, bpm_points)).numpy()
    notes: list[PhigrosNote] = []
    for i, t_val in enumerate(ts):
        vis_lids = [lid for lid in range(1, 1 + NUM_WORK_LINES) if float(w[lid, i, 3]) >= 120.0]
        if not vis_lids:
            continue
        # 2 线窗内交替落于两条可见线，确保双线模式与质心间距/射线穿越均被充分测试
        chosen = vis_lids if len(vis_lids) == 2 and i % 2 == 0 else [vis_lids[i % len(vis_lids)]]
        for j, lid in enumerate(chosen):
            notes.append(
                PhigrosNote(
                    t=float(t_val),
                    line_id=lid,
                    position_x=float(((i + j) % 5) - 2) * 140.0,
                    side=Side.FRONT,
                    type=NoteType.TAP,
                    type_raw=1,
                    above_raw=1,
                ),
            )
    return notes


def test_compiler_rpe_engine_anti_stacking_and_motif_diversity() -> None:
    """Round-3 契约测试：零黑屏全覆盖轨、禁平行堆叠、多母题动态旋翼 G4 与主线宏观弧。"""
    duration_s = 64.0
    mert = _make_structured_mert(duration_s=duration_s, feat_dim=32)
    structure = analyze_audio_structure(mert, duration_s=duration_s)
    pred = _make_synthetic_prediction(structure.n_steps, duration_s)
    bal_sheet = direct_from_mert_ssm(structure, style_preset="balanced", difficulty=15.0)
    bpm_120 = [BpmPoint(time_beats=0.0, bpm=120.0)]
    rig_120 = compile_working_rig(pred, bal_sheet, structure, bpm_120)
    synth_notes = _make_visible_synth_notes(rig_120, duration_s, bpm_120)
    guarded = apply_multiline_note_zone_guard(
        rig_120.model_copy(update={"notes": synth_notes}),
        plan_stage_windows(bal_sheet),
    )
    final_bal, rep_bal, _stats_bal = compile_final_chart(
        guarded,
        pred,
        bal_sheet,
        structure,
        bpm_120,
    )
    raw_bytes = write_rpejson(final_bal, report=rep_bal)
    _assert_rpe_engine_timeline_contract(final_bal, raw_bytes)

    # Defect 2 & 4：t=0 立即出线、主线宏观高度弧、无平行黄线堆叠
    t_eval = np.linspace(0.0, duration_s, round(duration_s * 4.0), dtype=np.float64)
    w_bal = sample_world_tracks(final_bal, seconds_to_tau(t_eval, bpm_120)).numpy()
    assert float(w_bal[1, 0, 3]) >= 180.0
    assert float(np.max(w_bal[1, :, 1]) - np.min(w_bal[1, :, 1])) >= 80.0

    parallel_counts: list[int] = []
    for t_idx in range(w_bal.shape[1]):
        bright = [lid for lid in range(1, w_bal.shape[0]) if w_bal[lid, t_idx, 3] >= 140.0]
        angs = [float(w_bal[lid, t_idx, 2]) % 180.0 for lid in bright]
        best = max(
            (sum(1 for b in angs if min(abs(a - b), 180.0 - abs(a - b)) <= 12.0) for a in angs),
            default=0,
        )
        parallel_counts.append(best)
    assert max(parallel_counts) <= 3
    assert float(np.percentile(parallel_counts, 99.0)) <= 2.0

    for line in final_bal.lines:
        if line.name.startswith("SidePillar"):
            assert min(abs(float(kf.start)) for kf in line.event_layers[0].rotate) >= 60.0
            assert max(float(kf.end) for kf in line.event_layers[0].alpha) < 145.0

    # Defect 3：多母题方向多样性（>= 3 个朝向族）+ 含真正动态旋转 G4（|Δθ| >= 20°）
    accent_lines = [line for line in final_bal.lines if line.name.startswith("G8_Accent")]
    assert accent_lines
    orientation_buckets = {
        int((ang % 180.0) // 25.0)
        for line in accent_lines
        for kf in line.event_layers[0].rotate
        for ang in (float(kf.start), float(kf.end))
    }
    g4_rot_count = sum(
        1
        for line in accent_lines
        for kf in line.event_layers[0].rotate
        if abs(float(kf.end) - float(kf.start)) >= 20.0
    )
    assert len(orientation_buckets) >= 3
    assert g4_rot_count > 0


def test_round4_single_line_dominance_zero_ray_cross_and_hidden_repose() -> None:
    """Round-4 契约测试：单线主导、绝无 3 线同亮、4 大高对比零射线穿越、隐身零鞭打换位。"""
    duration_s = 140.0
    mert = _make_structured_mert(duration_s=duration_s, feat_dim=32, seed=19)
    structure = analyze_audio_structure(mert, duration_s=duration_s)
    pred = _make_synthetic_prediction(structure.n_steps, duration_s)

    # 显式构造覆盖 S0 / S4 / S2 / S3 / S1 / S6 / S7 的完整曲式剧本，验证全部 4 大多线模式 + 接力
    sec_specs = [
        (0.0, 18.0, StageArchetype.S0_NEGATIVE_SPACE, 0.2, 0.1, 0.7, 1.0),
        (18.0, 38.0, StageArchetype.S2_LAYERED_CAMERA, 0.65, 0.6, 1.8, 1.6),
        (38.0, 41.5, StageArchetype.S3_KINETIC_BURST, 0.90, 0.9, 2.2, 2.4),
        (41.5, 55.5, StageArchetype.S1_SYM_CLIMAX, 0.78, 0.85, 2.3, 2.6),
        (55.5, 75.5, StageArchetype.S4_FRAMED_CALM, 0.35, 0.3, 1.5, 1.2),
        (75.5, 95.5, StageArchetype.S6_DUAL_CAMERA_DRIVE, 0.75, 0.68, 1.7, 2.1),
        (95.5, 115.5, StageArchetype.S7_ANGLED_DIALOGUE, 0.58, 0.50, 1.7, 2.0),
        (115.5, 140.0, StageArchetype.S0_NEGATIVE_SPACE, 0.2, 0.1, 0.7, 1.0),
    ]
    sheet = GlobalControlSheet(
        duration_s=duration_s,
        style_preset="balanced",
        sections=[
            DirectorSection(
                section_id=i,
                start_s=a,
                end_s=b,
                archetype=arch,
                camera_energy=ce,
                accent_density=ad,
                clutter_cap=cc,
                readability_floor=0.85,
                target_active_lines=tl,
            )
            for i, (a, b, arch, ce, ad, cc, tl) in enumerate(sec_specs)
        ],
    )
    windows = plan_stage_windows(sheet)
    scheduled_modes = {w.mode for w in windows}
    assert {STAGE_TOP_BOTTOM, STAGE_CRADLE_V, STAGE_SIDEWALL_DUAL}.issubset(scheduled_modes)
    assert STAGE_ORTHO_L_RIGHT in scheduled_modes or STAGE_ORTHO_L_LEFT in scheduled_modes

    bpm_140 = [BpmPoint(time_beats=0.0, bpm=140.0)]
    rig = compile_working_rig(pred, sheet, structure, bpm_140)
    synth_notes = _make_visible_synth_notes(rig, duration_s, bpm_140, step_s=0.45)
    guarded = apply_multiline_note_zone_guard(
        rig.model_copy(update={"notes": synth_notes}), windows
    )
    final_chart, rep, stats = compile_final_chart(guarded, pred, sheet, structure, bpm_140)

    assert rep.is_legal
    raw_bytes = write_rpejson(final_chart, report=rep)
    _assert_rpe_engine_timeline_contract(final_chart, raw_bytes)

    ml = compute_multiline_playability_metrics(final_chart)
    assert ml["vis_work_ge3_frac"] == 0.0
    assert ml["w35_ge3_bars_frac"] == 0.0
    assert ml["vis_work_le1_frac"] >= 0.72
    assert ml["w35_single_line_frac"] >= 0.80
    assert ml["note_ray_cross_close_aw"] <= 0.005
    assert ml["note_ray_cross_close_bw"] <= 0.015
    assert ml["active_pair_d_hit_p50"] >= 400.0
    assert ml["max_visible_angular_vel_deg_s"] < 120.0
    assert len(dict(stats.multiline_mode_counts)) >= 4


def test_route_b_library_hygiene_no_sklearn_or_eval_imports() -> None:
    """确认 route_b 库纯 PyTorch/NumPy/SciPy 且严格盲隔离（不导入 sklearn 或 eval/st_jefield）。"""
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "beatmorph_liner" / "route_b"
    forbidden = {"sklearn", "st_jefield", "beatmorph_liner.eval", "beatmorph_liner.st_jefield"}
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert all(bad not in alias.name for bad in forbidden), (
                        f"{py_file}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert all(bad not in node.module for bad in forbidden), f"{py_file}: {node.module}"
                for alias in node.names:
                    assert alias.name not in {"eval", "st_jefield"}
