"""RFC-0054 热路径与抗锐化正则化等价性单测。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from beatmorph.core.contracts.phigros import SUBDIVISIONS_PER_BEAT, NoteType
from beatmorph.core.contracts.tensors import MERT_FRAME_RATE_HZ
from beatmorph.data.dataset import PairSample, collate_field_batch
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL
from beatmorph.generation.batch import FieldBatch, SparseFieldTargets
from beatmorph.generation.kernels import (
    apply_rope_cached,
    banded_sliding_window_sdpa,
    fast_rmsnorm,
    fused_qk_rmsnorm_rope,
    precompute_rope_cos_sin,
    varlen_prefix_padded_sdpa,
)
from beatmorph.generation.losses import event_normalizer, measure_normalizer
from beatmorph.generation.masks import build_event_token_occlusion_from_sparse
from beatmorph.generation.model import (
    DecoderLayer,
    MaskedFieldModel,
    ModelConfig,
    _apply_rope_tensor,
)
from beatmorph.infra.config.schema import ModelSchema
from tests.unit.generation._builders import (
    TEST_AUDIO_DIM,
    audio_frames_for,
    make_batch,
    make_counts,
    make_grid,
    make_tracks,
)

T_BINS = SUBDIVISIONS_PER_BEAT // 4
X_BINS = 12


def _make_model(
    *,
    loss_reduction: str = "measure",
    periodic_tau_bias: bool = False,
    x_smooth_sigma_bins: float = 0.0,
) -> tuple[MaskedFieldModel, ModelConfig]:
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        window=4,
        global_period=2,
        k_max=8,
        dropout=0.0,
        head="factorized",
        global_mode="axial",
        track_dropout=0.0,
        audio_dim=TEST_AUDIO_DIM,
        head_skip=False,
        audio_align=True,
        head_tau_bias=True,
        periodic_tau_bias=periodic_tau_bias,
        head_cell_tau_bias=False,
        stage_routing=True,
        spatial_channel_head=True,
        audio_transients=True,
        style_conditioning=True,
        style_dropout=0.0,
        audio_time_mask_prob=0.0,
        audio_feat_dropout=0.0,
        x_smooth_sigma_bins=x_smooth_sigma_bins,
        mask_lambda=True,
        check_lambda=True,
    )
    torch.manual_seed(17)
    model = MaskedFieldModel(cfg, grid)
    if model.head.spatial_channel_head:
        model.head.chan_h_drop.p = 0.0
    model.loss_reduction = loss_reduction  # type: ignore[assignment]
    model.train()
    return model, cfg


def _dense_to_sparse_targets(counts: torch.Tensor) -> SparseFieldTargets:
    counts_tok = counts.sum(dim=(3, 4, 5)).to(dtype=torch.int16)
    _, _, _, _, sides, channels = counts.shape
    nz = torch.nonzero(counts > 0, as_tuple=False)
    if int(nz.shape[0]) == 0:
        return SparseFieldTargets(
            counts_tok=counts_tok,
            event_bkt=torch.zeros((0, 3), dtype=torch.int32),
            event_cell=torch.zeros((0,), dtype=torch.int32),
            event_val=torch.zeros((0,), dtype=torch.float32),
        )
    bkt = nz[:, :3].to(dtype=torch.int32)
    cell = ((nz[:, 3] * sides + nz[:, 4]) * channels + nz[:, 5]).to(dtype=torch.int32)
    val = counts[nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3], nz[:, 4], nz[:, 5]].to(dtype=torch.float32)
    return SparseFieldTargets(
        counts_tok=counts_tok,
        event_bkt=bkt,
        event_cell=cell,
        event_val=val,
    )


def _assert_grad_parity(model_a: MaskedFieldModel, model_b: MaskedFieldModel) -> None:
    grads_a = {
        n: p.grad.detach().clone() for n, p in model_a.named_parameters() if p.grad is not None
    }
    grads_b = {
        n: p.grad.detach().clone() for n, p in model_b.named_parameters() if p.grad is not None
    }
    assert set(grads_a) == set(grads_b)
    for name, g_a in grads_a.items():
        g_b = grads_b[name]
        assert torch.allclose(g_a, g_b, rtol=1e-4, atol=1e-5), (
            f"grad mismatch on {name}: max_abs={float((g_a - g_b).abs().max()):.3e}"
        )


def _build_multi_bpm_samples(
    bpms: list[float],
    ks: list[int],
) -> tuple[list[PairSample], list[FieldBatch]]:
    sparse_samples: list[PairSample] = []
    single_batches: list[FieldBatch] = []
    for idx, (bpm, k_val) in enumerate(zip(bpms, ks, strict=True)):
        g_i = make_grid(t_bins=T_BINS, x_bins=X_BINS, pairs=((0.0, bpm),))
        n_frames = audio_frames_for(g_i)
        frame_rate = float(MERT_FRAME_RATE_HZ)
        gen = torch.Generator().manual_seed(500 + idx)
        audio = torch.randn((n_frames, TEST_AUDIO_DIM), generator=gen)
        tracks = make_tracks(k=k_val, t_line=g_i.t_bins, seed=600 + idx).squeeze(0)
        counts = make_counts(k=k_val, grid=g_i, events=10, holds=1, seed=700 + idx).squeeze(0)
        tok_occ = torch.rand((k_val, T_BINS), generator=gen) < 0.6
        occ = (
            tok_occ.unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(k_val, T_BINS, X_BINS, g_i.sides, g_i.channels)
        )
        valid_dom = torch.rand((k_val, T_BINS), generator=gen) < 0.9
        style = torch.tensor([0.4, 0.2, 0.2, 0.2], dtype=torch.float32)
        lm = torch.ones((k_val,), dtype=torch.bool)
        diff_t = torch.tensor(10.0 + float(idx), dtype=torch.float32)
        sp = _dense_to_sparse_targets(counts.unsqueeze(0))
        sparse_samples.append(
            PairSample(
                audio_emb=audio,
                frame_rate=frame_rate,
                line_tracks=tracks,
                line_mask=lm,
                difficulty=diff_t,
                grid=g_i,
                counts=None,
                occlusion=None,
                chart_id=100 + idx,
                song_key=f"song_{idx}",
                split="train",
                pair_index=idx,
                window_index=0,
                tau_start=float(idx),
                chart_path=f"dummy_{idx}.json",
                token_occlusion=tok_occ,
                sparse_counts_tok=sp.counts_tok.squeeze(0),
                sparse_event_kt=sp.event_bkt[:, 1:],
                sparse_event_cell=sp.event_cell,
                sparse_event_val=sp.event_val,
                valid_domain_mask=valid_dom,
                tau_start_bins=12 * idx,
                style_ratios=style,
            )
        )
        single_batches.append(
            collate_field_batch(
                [
                    PairSample(
                        audio_emb=audio,
                        frame_rate=frame_rate,
                        line_tracks=tracks,
                        line_mask=lm,
                        difficulty=diff_t,
                        grid=g_i,
                        counts=counts,
                        occlusion=occ,
                        chart_id=100 + idx,
                        song_key=f"song_{idx}",
                        split="train",
                        pair_index=idx,
                        window_index=0,
                        tau_start=float(idx),
                        chart_path=f"dummy_{idx}.json",
                        token_occlusion=tok_occ,
                        valid_domain_mask=valid_dom,
                        tau_start_bins=12 * idx,
                        style_ratios=style,
                    )
                ]
            )
        )
    return sparse_samples, single_batches


@pytest.mark.parametrize("loss_reduction", ["measure", "per_event"])
@pytest.mark.parametrize("x_smooth_sigma", [0.0, 0.75])
def test_sparse_targets_match_dense_6d_exact_fwd_bwd(
    loss_reduction: str,
    x_smooth_sigma: float,
) -> None:
    model_dense, _ = _make_model(
        loss_reduction=loss_reduction,
        periodic_tau_bias=True,
        x_smooth_sigma_bins=x_smooth_sigma,
    )
    model_sparse, _ = _make_model(
        loss_reduction=loss_reduction,
        periodic_tau_bias=True,
        x_smooth_sigma_bins=x_smooth_sigma,
    )
    model_sparse.load_state_dict(model_dense.state_dict())

    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    base = make_batch(k=4, grid=grid, batch=2, events=14, holds=2, active_lines=[0, 1, 2], seed=23)
    gen = torch.Generator().manual_seed(99)
    tok_occ = torch.rand((2, 4, T_BINS), generator=gen) < 0.55
    occ_6d = tok_occ.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(base.batch_field_shape())
    valid_dom = torch.rand((2, 4, T_BINS), generator=gen) < 0.85
    tau_start = torch.tensor([12, 48], dtype=torch.int64)
    style = torch.tensor([[0.4, 0.2, 0.3, 0.1], [0.5, 0.2, 0.2, 0.1]], dtype=torch.float32)

    batch_dense = replace(
        base,
        occlusion=occ_6d,
        token_occlusion=tok_occ,
        valid_domain_mask=valid_dom,
        tau_start_bins=tau_start,
        style_ratios=style,
    )
    assert batch_dense.counts is not None
    batch_sparse = replace(
        batch_dense,
        counts=None,
        occlusion=None,
        sparse_targets=_dense_to_sparse_targets(batch_dense.counts),
    )

    out_dense = model_dense.forward_train_fast(batch_dense)
    out_dense.loss.backward()
    out_sparse = model_sparse.forward_train_fast(batch_sparse)
    out_sparse.loss.backward()

    assert torch.allclose(out_dense.loss.detach(), out_sparse.loss.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_dense.loss_sum_raw, out_sparse.loss_sum_raw, atol=1e-4, rtol=1e-5)
    assert torch.allclose(out_dense.integral_sum, out_sparse.integral_sum, atol=1e-4, rtol=1e-5)
    assert torch.allclose(out_dense.events_sum, out_sparse.events_sum, atol=1e-5, rtol=1e-5)
    _assert_grad_parity(model_dense, model_sparse)


@pytest.mark.parametrize("loss_reduction", ["measure", "per_event"])
def test_multi_bpm_multi_k_collated_batch_matches_single_forwards(
    loss_reduction: str,
) -> None:
    bpms = [120.0, 126.0, 172.0, 180.0]
    ks = [3, 5, 4, 8]
    ref_grid = make_grid(t_bins=T_BINS, x_bins=X_BINS, pairs=((0.0, bpms[0]),))
    cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        window=4,
        global_period=2,
        k_max=8,
        dropout=0.0,
        head="factorized",
        global_mode="axial",
        track_dropout=0.0,
        audio_dim=TEST_AUDIO_DIM,
        head_skip=False,
        audio_align=True,
        head_tau_bias=True,
        periodic_tau_bias=True,
        stage_routing=True,
        spatial_channel_head=True,
        audio_transients=True,
        style_conditioning=True,
        style_dropout=0.0,
        mask_lambda=True,
        check_lambda=True,
    )
    torch.manual_seed(31)
    model_batched = MaskedFieldModel(cfg, ref_grid)
    model_single = MaskedFieldModel(cfg, ref_grid)
    if model_batched.head.spatial_channel_head:
        model_batched.head.chan_h_drop.p = 0.0
        model_single.head.chan_h_drop.p = 0.0
    model_batched.loss_reduction = loss_reduction  # type: ignore[assignment]
    model_single.loss_reduction = loss_reduction  # type: ignore[assignment]
    model_single.load_state_dict(model_batched.state_dict())
    model_batched.train()
    model_single.train()

    sparse_samples, single_batches = _build_multi_bpm_samples(bpms, ks)
    batched = collate_field_batch(sparse_samples, allow_multi_bpm=True)
    batched = replace(batched, frame_rate=single_batches[0].frame_rate)
    out_batched = model_batched.forward_train_fast(batched)
    out_batched.loss.backward()

    denom_total = (
        measure_normalizer(batched, subdomain=True)
        if loss_reduction == "measure"
        else event_normalizer(batched)
    )
    raw_sum = 0.0
    integ_sum = 0.0
    ev_sum = 0.0
    model_single.zero_grad(set_to_none=True)
    for sb in single_batches:
        out_s = model_single.forward_train_fast(sb)
        d_i = (
            measure_normalizer(sb, subdomain=True)
            if loss_reduction == "measure"
            else event_normalizer(sb)
        )
        (out_s.loss * (d_i / denom_total)).backward()
        raw_sum += float(out_s.loss_sum_raw.item())
        integ_sum += float(out_s.integral_sum.item())
        ev_sum += float(out_s.events_sum.item())

    loss_ref = raw_sum / denom_total
    rel_diff = abs(float(out_batched.loss.detach().item()) - loss_ref) / max(abs(loss_ref), 1e-6)
    assert rel_diff < 1e-5
    assert (
        abs(float(out_batched.integral_sum.item()) - integ_sum) / max(abs(integ_sum), 1e-6) < 1e-5
    )
    assert abs(float(out_batched.events_sum.item()) - ev_sum) < 1e-5
    _assert_grad_parity(model_batched, model_single)


def test_zero_4d_sdpa_and_cached_rope_match_reference() -> None:  # noqa: PLR0915
    torch.manual_seed(5)
    b, h, t, d = 3, 2, 48, 32
    q = torch.randn(b, h, t, d, requires_grad=True)
    k = torch.randn(b, h, t, d, requires_grad=True)
    v = torch.randn(b, h, t, d, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    window = 12
    idx = torch.arange(t)
    band = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= window
    mask_ref = torch.zeros((t, t), dtype=torch.float32).masked_fill(~band, float("-inf"))
    out_ref = F.scaled_dot_product_attention(
        q_ref, k_ref, v_ref, attn_mask=mask_ref, is_causal=False
    )
    out_fast = banded_sliding_window_sdpa(q, k, v, window=window, band_mask=mask_ref)
    assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_fast.backward(g)
    assert q.grad is not None
    assert q_ref.grad is not None
    assert k.grad is not None
    assert k_ref.grad is not None
    assert v.grad is not None
    assert v_ref.grad is not None
    assert torch.allclose(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v.grad, v_ref.grad, atol=1e-5, rtol=1e-5)

    valid_k = torch.tensor([16, 33, 48], dtype=torch.int32)
    valid_q = torch.tensor([12, 24, 48], dtype=torch.int32)
    q2 = torch.randn(b, h, t, d, requires_grad=True)
    k2 = torch.randn(b, h, t, d, requires_grad=True)
    v2 = torch.randn(b, h, t, d, requires_grad=True)
    q2_ref = q2.detach().clone().requires_grad_(True)
    k2_ref = k2.detach().clone().requires_grad_(True)
    v2_ref = v2.detach().clone().requires_grad_(True)

    k_pad = idx.unsqueeze(0) >= valid_k.unsqueeze(1)
    q_pad = idx.unsqueeze(0) >= valid_q.unsqueeze(1)
    m4 = (~k_pad).reshape(b, 1, 1, t).expand(b, 1, t, t)
    out_v_ref = F.scaled_dot_product_attention(
        q2_ref, k2_ref, v2_ref, attn_mask=m4, is_causal=False
    )
    out_v_ref = out_v_ref.masked_fill(q_pad.reshape(b, 1, t, 1), 0.0)
    out_v_fast = varlen_prefix_padded_sdpa(
        q2, k2, v2, valid_k_lens=valid_k, valid_q_lens=valid_q, use_triton=False
    )
    assert torch.allclose(out_v_fast, out_v_ref, atol=1e-5, rtol=1e-5)
    g2 = torch.randn_like(out_v_ref)
    out_v_ref.backward(g2)
    out_v_fast.backward(g2)
    assert q2.grad is not None
    assert q2_ref.grad is not None
    assert k2.grad is not None
    assert k2_ref.grad is not None
    assert v2.grad is not None
    assert v2_ref.grad is not None
    assert torch.allclose(q2.grad, q2_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k2.grad, k2_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v2.grad, v2_ref.grad, atol=1e-5, rtol=1e-5)

    pos = torch.arange(t, dtype=torch.float32)
    cos_sin = precompute_rope_cos_sin(
        pos, d, max_period=10000.0, dtype=torch.float32, device=q.device
    )
    assert cos_sin is not None
    assert torch.allclose(
        apply_rope_cached(q.detach(), cos_sin[0], cos_sin[1]),
        _apply_rope_tensor(q.detach(), pos, max_period=10000.0),
        atol=1e-6,
    )


def test_x_smoothing_mass_conservation_and_periodic_tau_bias() -> None:
    model, _ = _make_model(periodic_tau_bias=True, x_smooth_sigma_bins=0.75)
    weights = model._x_smooth_matrix(torch.device("cpu"))
    assert weights is not None
    assert tuple(weights.shape) == (X_BINS, X_BINS)
    assert torch.allclose(weights.sum(dim=1), torch.ones(X_BINS), atol=1e-6)
    assert torch.equal(weights.argmax(dim=1), torch.arange(X_BINS))
    assert model.head.tau_bias is not None
    assert tuple(model.head.tau_bias.shape) == (T_BINS,)

    with torch.no_grad():
        model.head.tau_bias.copy_(torch.linspace(-0.2, 0.2, T_BINS))
    bias0 = model.head._tau_bias_for(
        device=torch.device("cpu"),
        subdivisions_per_beat=SUBDIVISIONS_PER_BEAT,
        tau_start_bins=torch.tensor([7], dtype=torch.int64),
    )
    bias1 = model.head._tau_bias_for(
        device=torch.device("cpu"),
        subdivisions_per_beat=SUBDIVISIONS_PER_BEAT,
        tau_start_bins=torch.tensor([7 + SUBDIVISIONS_PER_BEAT], dtype=torch.int64),
    )
    assert bias0 is not None
    assert bias1 is not None
    assert torch.allclose(bias0, bias1, atol=1e-6)


def test_mixed_occlusion_preserves_hold_closure_across_100_seeds() -> None:
    k_dim, t_dim, x_dim, s_dim, c_dim = 4, T_BINS, X_BINS, 2, HOLD_END_CHANNEL + 1
    shape = (k_dim, t_dim, x_dim, s_dim, c_dim)
    pairs = [(0, 1, 2, 0, 1), (2, 3, 5, 1, 0)]
    nz_list: list[int] = []
    for k_i, t_head, t_tail, x_i, s_i in pairs:
        flat_head = int(
            np.ravel_multi_index((k_i, t_head, x_i, s_i, CHANNEL_INDEX[NoteType.HOLD]), shape)
        )
        flat_tail = int(np.ravel_multi_index((k_i, t_tail, x_i, s_i, HOLD_END_CHANNEL), shape))
        nz_list.extend([flat_head, flat_tail])
    nz_idx = np.asarray(sorted(nz_list), dtype=np.int64)
    nz_val = np.ones_like(nz_idx, dtype=np.int64)

    modes_seen: set[str] = set()
    for seed in range(100):
        tok_occ, _, degraded = build_event_token_occlusion_from_sparse(
            shape,
            nz_idx,
            nz_val,
            ratio=0.5,
            seed=seed,
            allow_full_mask=True,
            mixed_topology=True,
        )
        assert not degraded
        for k_i, t_head, t_tail, _, _ in pairs:
            assert bool(tok_occ[k_i, t_head]) == bool(tok_occ[k_i, t_tail])
        if bool(tok_occ.all()):
            modes_seen.add("full")
        elif bool(tok_occ[:, -1].all()) and not bool(tok_occ[:, 0].any()):
            modes_seen.add("prefix_or_tail")
        else:
            modes_seen.add("other")
    assert "full" in modes_seen
    assert len(modes_seen) >= 2


def test_real_ep12_best_pt_strict_load_compatibility() -> None:
    ckpt_path = Path(
        r"d:\otherProject\BeatMorph\runs\phigros_masked_3k_20ep\20261213-remask-ep7\checkpoints\best.pt"
    )
    if not ckpt_path.is_file():
        pytest.skip("本地不存在 Ep 12 best.pt，跳过可选权重兼容性校验")
    schema = ModelSchema(
        d_model=256,
        n_heads=4,
        n_layers=6,
        window=48,
        global_period=4,
        k_max=128,
        dropout=0.1,
        head="factorized",
        audio_dim=1024,
        mask_lambda=True,
        audio_align=True,
        head_skip=False,
        head_tau_bias=True,
        periodic_tau_bias=True,
        stage_routing=True,
        global_mode="axial",
        track_dropout=0.4,
        spatial_channel_head=True,
        audio_transients=True,
        style_conditioning=True,
        style_dropout=0.5,
        audio_time_mask_prob=0.5,
        audio_time_mask_max_s=0.4,
        audio_feat_dropout=0.15,
        x_smooth_sigma_bins=0.75,
    )
    grid = make_grid(t_bins=SUBDIVISIONS_PER_BEAT * 4, x_bins=128)
    model = MaskedFieldModel(schema.to_model_config(), grid)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = raw["model_state"]
    model.load_state_dict(state, strict=True)


def test_fused_qk_rmsnorm_rope_matches_reference() -> None:
    torch.manual_seed(11)
    b, h, l_len, d = 3, 2, 16, 32
    base = torch.randn((b, l_len, h, d), dtype=torch.float32)
    x_fused = base.detach().clone().transpose(1, 2).requires_grad_(True)
    x_ref = base.detach().clone().transpose(1, 2).requires_grad_(True)
    w_fused = torch.randn((d,), dtype=torch.float32, requires_grad=True)
    w_ref = w_fused.detach().clone().requires_grad_(True)

    # 1. 无 RoPE：应与 fast_rmsnorm 前向/反向逐位一致
    out_fused = fused_qk_rmsnorm_rope(x_fused, w_fused, eps=1e-6)
    out_ref = fast_rmsnorm(x_ref, w_ref, eps=1e-6)
    assert torch.allclose(out_fused, out_ref, atol=1e-5, rtol=1e-5)
    g = torch.randn_like(out_ref)
    out_fused.backward(g)
    out_ref.backward(g)
    assert x_fused.grad is not None
    assert x_ref.grad is not None
    assert w_fused.grad is not None
    assert w_ref.grad is not None
    assert torch.allclose(x_fused.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_fused.grad, w_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. 带 cached RoPE：应与 fast_rmsnorm + apply_rope_cached 前向/反向逐位一致
    pos = torch.arange(l_len, dtype=torch.float32)
    cos_sin = precompute_rope_cos_sin(
        pos, d, max_period=10000.0, dtype=torch.float32, device=base.device
    )
    assert cos_sin is not None
    x_fused2 = base.detach().clone().transpose(1, 2).requires_grad_(True)
    x_ref2 = base.detach().clone().transpose(1, 2).requires_grad_(True)
    w_fused2 = w_fused.detach().clone().requires_grad_(True)
    w_ref2 = w_fused.detach().clone().requires_grad_(True)
    out_fused2 = fused_qk_rmsnorm_rope(x_fused2, w_fused2, 1e-6, cos_sin[0], cos_sin[1])
    out_ref2 = apply_rope_cached(fast_rmsnorm(x_ref2, w_ref2, 1e-6), cos_sin[0], cos_sin[1])
    assert torch.allclose(out_fused2, out_ref2, atol=1e-5, rtol=1e-5)
    out_fused2.backward(g)
    out_ref2.backward(g)
    assert x_fused2.grad is not None
    assert x_ref2.grad is not None
    assert w_fused2.grad is not None
    assert w_ref2.grad is not None
    assert torch.allclose(x_fused2.grad, x_ref2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_fused2.grad, w_ref2.grad, atol=1e-5, rtol=1e-5)


def test_decoupled_attn_dropout() -> None:
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        window=4,
        global_period=2,
        k_max=8,
        dropout=0.1,
        attn_dropout=0.0,
        audio_dim=TEST_AUDIO_DIM,
    )
    model = MaskedFieldModel(cfg, grid)
    layers = [m for m in model.layers if isinstance(m, DecoderLayer)]
    assert len(layers) == 2
    for layer in layers:
        assert layer.self_attn.dropout == 0.0
        assert layer.cross_audio.dropout == 0.0
        assert layer.cross_tracks.dropout == 0.0
        if layer.cross_line_attn is not None:
            assert layer.cross_line_attn.dropout == 0.0
        drop_mod = layer.ffn[-1]
        assert isinstance(drop_mod, torch.nn.Dropout)
        assert drop_mod.p == pytest.approx(0.1)


def test_precollated_sparse_targets_match_plain_forward() -> None:
    sparse_samples, _ = _build_multi_bpm_samples([120.0, 140.0], [3, 4])
    collated = collate_field_batch(sparse_samples, allow_multi_bpm=True)
    assert collated.sparse_targets is not None
    assert collated.sparse_targets.vis_bkt is not None
    assert collated.sparse_targets.sup_bkt is not None
    model_sparse, _ = _make_model(loss_reduction="measure", x_smooth_sigma_bins=0.75)
    collated_same_bpm = collate_field_batch(
        _build_multi_bpm_samples([120.0, 120.0], [3, 4])[0],
        allow_multi_bpm=False,
    )
    assert collated_same_bpm.sparse_targets is not None
    assert collated_same_bpm.sparse_targets.vis_bkt is not None
    assert collated_same_bpm.sparse_targets.sup_bkt is not None
    out_pre = model_sparse.forward_train_fast(collated_same_bpm)
    collated_plain = replace(
        collated_same_bpm,
        sparse_targets=SparseFieldTargets(
            counts_tok=collated_same_bpm.sparse_targets.counts_tok,
            event_bkt=collated_same_bpm.sparse_targets.event_bkt,
            event_cell=collated_same_bpm.sparse_targets.event_cell,
            event_val=collated_same_bpm.sparse_targets.event_val,
        ),
    )
    out_plain = model_sparse.forward_train_fast(collated_plain)
    assert torch.allclose(out_pre.loss, out_plain.loss, atol=1e-6, rtol=1e-6)
