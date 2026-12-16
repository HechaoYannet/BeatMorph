"""RFC-0055 架构、条件、辅助目标与外科热启动契约单测（纯 CPU、无权重依赖）。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from beatmorph.core.contracts import MERT_FRAME_RATE_HZ, BpmPoint
from beatmorph.eval.val_metrics import MaskedReadout, ValAccumulator
from beatmorph.field.grid import FieldGrid
from beatmorph.generation.batch import FieldBatch, SparseFieldTargets
from beatmorph.generation.masks import build_event_token_occlusion_from_sparse
from beatmorph.generation.model import (
    MaskedFieldModel,
    ModelConfig,
    load_warmstart_state,
)


def _synthetic_batch(
    *,
    batch_size: int = 2,
    k_lines: int = 3,
    t_bins: int = 16,
    x_bins: int = 8,
    audio_dim: int = 16,
    seed: int = 7,
    multi_bpm: bool = False,
) -> FieldBatch:
    gen = torch.Generator().manual_seed(seed)
    grid = FieldGrid(
        x_bins=x_bins,
        t_bins=t_bins,
        bpm_points=(BpmPoint(time_beats=0.0, bpm=120.0),),
    )
    n_audio = max(8, round(grid.total_seconds * MERT_FRAME_RATE_HZ) + 4)
    audio = torch.randn((batch_size, n_audio, audio_dim), generator=gen)
    tracks = torch.randn((batch_size, k_lines, t_bins, 5), generator=gen)
    counts = torch.zeros((batch_size, k_lines, t_bins, x_bins, 2, 5), dtype=torch.float32)
    # 放入可区分的单押与双押事件
    counts[0, 0, 2, 3, 0, 0] = 1.0
    counts[0, 1, 2, 5, 0, 1] = 1.0
    counts[0, 0, 6, 1, 1, 2] = 1.0
    counts[1, 0, 4, 2, 0, 0] = 1.0
    counts[1, 1, 4, 4, 0, 0] = 1.0
    counts[1, 2, 4, 6, 0, 3] = 1.0

    tok_occ = torch.zeros((batch_size, k_lines, t_bins), dtype=torch.bool)
    tok_occ[0, :, 2] = True
    tok_occ[0, :, 8:12] = True
    tok_occ[1, :, :] = True  # 第 2 个样本 100% 全盲
    occ = (
        tok_occ.unsqueeze(-1)
        .unsqueeze(-1)
        .unsqueeze(-1)
        .expand(batch_size, k_lines, t_bins, x_bins, 2, 5)
    )
    line_mask = torch.ones((batch_size, k_lines), dtype=torch.bool)
    line_mask[0, -1] = False

    sample_tau_sec = None
    sample_cell_sec = None
    if multi_bpm:
        base_sec = torch.as_tensor(grid.tau_seconds(), dtype=torch.float32)
        sample_tau_sec = torch.stack([base_sec, base_sec * 0.8], dim=0)
        base_cell = torch.as_tensor(grid.cell_seconds(), dtype=torch.float32)
        sample_cell_sec = torch.stack([base_cell, base_cell * 0.8], dim=0)

    return FieldBatch(
        grid=grid,
        audio_emb=audio,
        line_tracks=tracks,
        difficulty=torch.tensor([12.0, 15.0], dtype=torch.float32)[:batch_size],
        line_mask=line_mask,
        frame_rate=float(MERT_FRAME_RATE_HZ),
        counts=counts,
        occlusion=occ,
        token_occlusion=tok_occ,
        audio_lengths=torch.full((batch_size,), n_audio, dtype=torch.long),
        sample_tau_seconds=sample_tau_sec,
        sample_cell_seconds=sample_cell_sec,
    )


def _with_sparse_targets(batch: FieldBatch) -> FieldBatch:
    assert batch.counts is not None
    counts_tok = batch.counts.sum(dim=(3, 4, 5))
    b_size, k_lines, t_bins, x_bins, sides, chans = batch.counts.shape
    flat_c = batch.counts.reshape(b_size, k_lines, t_bins, x_bins * sides * chans)
    nz = torch.nonzero(flat_c > 0, as_tuple=False)
    ev_bkt = nz[:, :3].to(dtype=torch.int32)
    ev_cell = nz[:, 3].to(dtype=torch.long)
    ev_val = flat_c[nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3]].to(dtype=torch.float32)
    return replace(
        batch,
        sparse_targets=SparseFieldTargets(
            counts_tok=counts_tok,
            event_bkt=ev_bkt,
            event_cell=ev_cell,
            event_val=ev_val,
        ),
    )


def test_audio_rope_prunes_dead_align_and_runs_multi_bpm() -> None:
    cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        n_layers=4,
        window=4,
        global_period=2,
        k_max=8,
        audio_dim=16,
        mask_lambda=True,
        head_skip=False,
        audio_align=True,
        audio_transients=True,
        stage_routing=True,
        spatial_channel_head=True,
        audio_rope=True,
        audio_rope_max_period=1000.0,
    )
    batch = _synthetic_batch(multi_bpm=True)
    model = MaskedFieldModel(cfg, batch.grid)
    assert model.audio_align_proj is None
    assert model.audio_align_norm is None
    assert model.audio_align_gate is not None
    out = model(batch, compute_loss=True)
    assert out.loss is not None
    assert torch.isfinite(out.loss)
    out.loss.backward()
    for layer in model.layers:
        assert layer.cross_audio.q_proj.weight.grad is not None
        assert layer.cross_audio.k_proj.weight.grad is not None


def test_occ_cond_has_zero_target_leakage() -> None:
    cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        window=4,
        global_period=2,
        k_max=8,
        audio_dim=16,
        mask_lambda=True,
        head_skip=False,
        audio_transients=True,
        stage_routing=True,
        occ_cond=True,
    )
    batch = _synthetic_batch()
    model = MaskedFieldModel(cfg, batch.grid).eval()
    assert model.occ_cond_proj is not None
    with torch.no_grad():
        model.occ_cond_proj.weight.fill_(0.5)
        model.occ_cond_proj.bias.fill_(0.1)
    # 篡改被遮盖格子的 counts（目标态），可见态完全不变 -> 输出必须逐位相同
    assert batch.counts is not None
    assert batch.occlusion is not None
    perturbed_counts = batch.counts.clone()
    perturbed_counts[batch.occlusion] = 3.0
    batch2 = replace(batch, counts=perturbed_counts)
    with torch.no_grad():
        out1 = model(batch, compute_loss=False)
        out2 = model(batch2, compute_loss=False)
    assert torch.allclose(out1.lam, out2.lam, atol=1e-6, rtol=1e-6)


def test_rfc0055_fast_train_matches_forward_state_exact() -> None:
    cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        n_layers=4,
        window=4,
        global_period=2,
        k_max=8,
        audio_dim=16,
        mask_lambda=True,
        head_skip=False,
        audio_align=True,
        audio_transients=True,
        stage_routing=True,
        spatial_channel_head=True,
        audio_rope=True,
        occ_cond=True,
        cum_audio_trans=True,
        chord_aux_weight=0.05,
    )
    batch = _with_sparse_targets(_synthetic_batch(multi_bpm=True))
    torch.manual_seed(0)
    m_ref = MaskedFieldModel(cfg, batch.grid)
    m_ref.loss_reduction = "measure"
    m_fast = MaskedFieldModel(cfg, batch.grid)
    m_fast.loss_reduction = "measure"
    # 打开门控确保 cum_audio_trans / occ_cond / chord_head 都真正参与反向
    with torch.no_grad():
        assert m_ref.occ_cond_proj is not None
        m_ref.occ_cond_proj.weight.normal_(0.0, 0.2)
        assert m_ref.head.cum_audio_gate is not None
        m_ref.head.cum_audio_gate.fill_(0.3)
        assert m_ref.head.chord_head is not None
        m_ref.head.chord_head.weight.normal_(0.0, 0.2)
    m_fast.load_state_dict(m_ref.state_dict(), strict=True)
    m_ref.eval()
    m_fast.eval()
    assert m_fast.can_use_fast_train(batch)

    out_ref = m_ref(batch, compute_loss=True)
    assert out_ref.loss is not None
    out_ref.loss.backward()

    out_fast = m_fast.forward_train_fast(batch)
    out_fast.loss.backward()

    assert torch.isclose(out_ref.loss, out_fast.loss, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(
        m_ref.named_parameters(), m_fast.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None, f"grad missing on ref {n1}"
        assert p2.grad is not None, f"grad missing on fast {n1}"
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"grad diff on {n1}"


def test_surgical_warmstart_identity_and_reload_preservation() -> None:
    batch = _synthetic_batch()
    # 1) 同 gp=2 深度扩展 6L -> 8L + M3a/b/c：L6/L7 与新门控均零初始化 -> step 0 精确恒等，重载逐位不变
    gp2_src_cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        n_layers=6,
        window=4,
        global_period=2,
        k_max=8,
        audio_dim=16,
        mask_lambda=True,
        head_skip=False,
        audio_align=True,
        audio_transients=True,
        stage_routing=True,
        spatial_channel_head=True,
    )
    torch.manual_seed(42)
    src_gp2 = MaskedFieldModel(gp2_src_cfg, batch.grid).eval()
    with torch.no_grad():
        ref_lam = src_gp2(batch, compute_loss=False).lam

    dst_8l_cfg = replace(
        gp2_src_cfg,
        n_layers=8,
        occ_cond=True,
        cum_audio_trans=True,
        chord_aux_weight=0.05,
    )
    dst_8l = MaskedFieldModel(dst_8l_cfg, batch.grid).eval()
    info = load_warmstart_state(dst_8l, src_gp2.state_dict())
    assert len(info["new"]) > 0
    with torch.no_grad():
        ws_lam = dst_8l(batch, compute_loss=False).lam
    assert torch.allclose(ref_lam, ws_lam, atol=1e-5, rtol=1e-5)

    # 落盘/重载 state_dict 后必须逐位保持恒等（验证 _zero_init_ada_gate 不丢零门）
    reloaded = MaskedFieldModel(dst_8l_cfg, batch.grid).eval()
    reloaded.load_state_dict(dst_8l.state_dict(), strict=True)
    with torch.no_grad():
        rel_lam = reloaded(batch, compute_loss=False).lam
    assert torch.allclose(ref_lam, rel_lam, atol=1e-5, rtol=1e-5)

    # 2) 从 C3 (6L gp=4) 外科热启动到 6L gp=2 / 8L gp=2 + audio_rope（丢死分支 + 补 L1.cross_line + 重置 Q/K）
    c3_cfg = replace(gp2_src_cfg, global_period=4)
    src_c3 = MaskedFieldModel(c3_cfg, batch.grid).eval()
    gp2_rope_cfg = replace(
        c3_cfg, n_layers=8, global_period=2, audio_rope=True, occ_cond=True, cum_audio_trans=True
    )
    gp2_rope = MaskedFieldModel(gp2_rope_cfg, batch.grid).eval()
    info_gp2 = load_warmstart_state(
        gp2_rope, src_c3.state_dict(), reset_cross_audio_qk=True, reset_audio_gate=0.2
    )
    assert "audio_align_proj.weight" in info_gp2["dropped"]
    assert any(k.startswith("layers.1.cross_line_attn.") for k in info_gp2["new"])
    assert any(k.startswith("layers.7.") for k in info_gp2["new"])
    assert len(info_gp2["reset"]) == 12  # 6 source layers * (qk + gate)
    with torch.no_grad():
        lam_a = gp2_rope(batch, compute_loss=False).lam
    reloaded_gp2 = MaskedFieldModel(gp2_rope_cfg, batch.grid).eval()
    reloaded_gp2.load_state_dict(gp2_rope.state_dict(), strict=True)
    with torch.no_grad():
        lam_b = reloaded_gp2(batch, compute_loss=False).lam
    assert torch.allclose(lam_a, lam_b, atol=1e-6, rtol=1e-6)


def test_stage_slice_prob_backwards_compatible_and_tunable() -> None:
    shape = (4, 32, 8, 2, 5)
    nz_idx = np.array([10, 500, 1200], dtype=np.int64)
    nz_val = np.array([1, 1, 1], dtype=np.int64)
    stage_count_50 = 0
    stage_count_80 = 0
    n_trials = 200
    for s in range(n_trials):
        m50, _, _ = build_event_token_occlusion_from_sparse(
            shape, nz_idx, nz_val, ratio=0.5, seed=s * 13 + 3, allow_full_mask=True, stage_slice_prob=0.5
        )
        m80, _, _ = build_event_token_occlusion_from_sparse(
            shape, nz_idx, nz_val, ratio=0.5, seed=s * 13 + 3, allow_full_mask=True, stage_slice_prob=0.8
        )
        if bool((m50 == m50[0:1, :]).all()):
            stage_count_50 += 1
        if bool((m80 == m80[0:1, :]).all()):
            stage_count_80 += 1
    assert 0.35 <= stage_count_50 / n_trials <= 0.65
    assert stage_count_80 / n_trials >= 0.70


def test_val_accumulator_reports_blind_ratio() -> None:
    acc = ValAccumulator()
    ro = MaskedReadout(
        windows=2,
        lines=4.0,
        nll_masked=1.0,
        nll_constant=4.0,
        nll_empty=None,
        lines_empty=0.0,
        nll_nonempty=1.0,
        lines_nonempty=4.0,
        integral=10.0,
        events=10.0,
        empty_windows=0,
        r0_windows=0,
        ratio=0.5,
    )
    acc.add(ro, nll_full_event=2.0, nll_full_constant=5.0)
    sc = acc.scalars()
    assert sc["val_ratio"] == pytest.approx(0.25)
    assert sc["val_blind_ratio"] == pytest.approx(0.40)
    assert sc["val_nll_full_constant"] == pytest.approx(5.0)


def test_audio_alibi_multiscale_gradients_and_warmstart() -> None:
    src_cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        n_layers=4,
        window=4,
        global_period=2,
        k_max=8,
        audio_dim=16,
        head_skip=False,
        audio_align=True,
        audio_transients=True,
        stage_routing=True,
        spatial_channel_head=True,
        mask_lambda=True,
        dropout=0.0,
        attn_dropout=0.0,
    )
    alibi_cfg = replace(
        src_cfg,
        audio_alibi=True,
        occ_cond=True,
        cum_audio_trans=True,
        chord_aux_weight=0.1,
    )
    batch = _with_sparse_targets(_synthetic_batch(multi_bpm=True))
    src_model = MaskedFieldModel(src_cfg, batch.grid)
    model = MaskedFieldModel(alibi_cfg, batch.grid)
    assert model.audio_align_proj is None
    assert model.audio_align_norm is None
    info = load_warmstart_state(model, src_model.state_dict(), reset_cross_audio_qk=True)
    assert len(info["dropped"]) == 3
    assert any("audio_alibi_log_slope_pos" in k for k in info["new"])

    # 验证多尺度半衰半径初值严格递减（Head 0 最窄 -> Head 3 全局近似 0）
    layer0 = model.layers[0]
    sp0, sn0 = layer0._audio_alibi_slopes()  # type: ignore[operator]
    assert sp0 is not None
    assert sn0 is not None
    sp0_d = sp0.detach()
    assert float(sp0_d[0]) > float(sp0_d[1]) > float(sp0_d[2]) > float(sp0_d[3])
    assert float(sp0_d[3]) < 0.05

    model.loss_reduction = "measure"
    model.eval()
    out_std = model(batch, compute_loss=True)
    out_fast = model.forward_train_fast(batch)
    assert out_std.loss is not None
    assert torch.allclose(out_std.loss, out_fast.loss, atol=1e-4, rtol=1e-4)

    model.train()
    model.zero_grad()
    loss = model.forward_train_fast(batch).loss
    loss.backward()
    for mod in model.layers:
        p_pos = mod.audio_alibi_log_slope_pos  # type: ignore[union-attr]
        p_neg = mod.audio_alibi_log_slope_neg  # type: ignore[union-attr]
        assert p_pos is not None
        assert p_pos.grad is not None
        assert torch.isfinite(p_pos.grad).all()
        assert p_neg is not None
        assert p_neg.grad is not None
        assert torch.isfinite(p_neg.grad).all()
        assert float(p_pos.grad.abs().sum()) > 0.0
        assert float(p_neg.grad.abs().sum()) > 0.0


def test_8l_3g_appended_warmstart_is_zero_shock_exact_identity() -> None:
    """验证 8L (L,L,L,G,L,G,L,G) 从 6L gp=4 热启动时 L0..L5 类型完全一致，step 0 零破坏恒等。"""
    src_cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        n_layers=6,
        window=4,
        global_period=4,
        k_max=8,
        audio_dim=16,
        head_skip=False,
        audio_align=True,
        audio_transients=True,
        audio_alibi=True,
        stage_routing=True,
        spatial_channel_head=True,
        mask_lambda=True,
        dropout=0.0,
        attn_dropout=0.0,
    )
    dst_cfg = replace(src_cfg, n_layers=8, global_layer_indices=(3, 5, 7))
    assert src_cfg.layer_kinds() == ("local", "local", "local", "global", "local", "global")
    assert dst_cfg.layer_kinds() == (
        "local",
        "local",
        "local",
        "global",
        "local",
        "global",
        "local",
        "global",
    )
    batch = _with_sparse_targets(_synthetic_batch())
    src_m = MaskedFieldModel(src_cfg, batch.grid).eval()
    dst_m = MaskedFieldModel(dst_cfg, batch.grid).eval()
    info = load_warmstart_state(dst_m, src_m.state_dict(), reset_cross_audio_qk=False)
    assert not info["dropped"]
    assert not info["reset"]
    with torch.no_grad():
        o_src = src_m(batch, compute_loss=False).lam
        o_dst = dst_m(batch, compute_loss=False).lam
    assert torch.allclose(o_src, o_dst, atol=1e-5, rtol=1e-5)
