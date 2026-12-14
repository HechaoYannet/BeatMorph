"""RFC-0052 等价性单测：原生 1D 卷积、token_occlusion 零拷贝视图与 Token 折叠稀疏泊松训练。"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from beatmorph.core.contracts.phigros import SUBDIVISIONS_PER_BEAT
from beatmorph.generation.losses import (
    event_normalizer,
    integral_term,
    masked_poisson_loss,
)
from beatmorph.generation.model import (
    MaskedFieldModel,
    ModelConfig,
    _depthwise_conv1d_native,
    _grouped_pointwise_conv1d_native,
)
from tests.unit.generation._builders import TEST_AUDIO_DIM, make_batch, make_grid

T_BINS = SUBDIVISIONS_PER_BEAT // 4
X_BINS = 8
K_LINES = 4


def _make_prod_model(*, loss_reduction: str = "measure") -> tuple[MaskedFieldModel, ModelConfig]:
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
        head_cell_tau_bias=False,
        stage_routing=True,
        spatial_channel_head=True,
        audio_transients=True,
        style_conditioning=True,
        style_dropout=0.0,
        mask_lambda=True,
        check_lambda=True,
    )
    torch.manual_seed(42)
    model = MaskedFieldModel(cfg, grid)
    if model.head.spatial_channel_head:
        model.head.chan_h_drop.p = 0.0
    model.loss_reduction = loss_reduction  # type: ignore[assignment]
    model.train()
    return model, cfg


def _make_token_batch(
    *,
    events: int = 12,
    holds: int = 2,
    occl_mode: str = "mixed",
    seed: int = 7,
):
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    base = make_batch(
        k=K_LINES,
        grid=grid,
        batch=2,
        events=events,
        holds=holds,
        active_lines=[0, 1, 2],
        seed=seed,
    )
    gen = torch.Generator().manual_seed(seed + 100)
    if occl_mode == "none":
        tok_occ = torch.zeros((2, K_LINES, T_BINS), dtype=torch.bool)
    elif occl_mode == "all":
        tok_occ = torch.ones((2, K_LINES, T_BINS), dtype=torch.bool)
    else:
        tok_occ = torch.rand((2, K_LINES, T_BINS), generator=gen) < 0.55
    occ_6d = tok_occ.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(base.batch_field_shape())
    valid_domain = torch.rand((2, K_LINES, T_BINS), generator=gen) < 0.85
    tau_start_bins = torch.tensor([12, 36], dtype=torch.int64)
    style_ratios = torch.tensor([[0.5, 0.2, 0.2, 0.1], [0.3, 0.3, 0.2, 0.2]], dtype=torch.float32)
    return replace(
        base,
        occlusion=occ_6d,
        token_occlusion=tok_occ,
        valid_domain_mask=valid_domain,
        tau_start_bins=tau_start_bins,
        style_ratios=style_ratios,
    )


def test_native_1d_convs_match_nn_conv1d_fwd_bwd() -> None:
    torch.manual_seed(0)
    x_dw = torch.randn(16, 10, X_BINS, requires_grad=True)
    conv_dw = nn.Conv1d(10, 10, kernel_size=5, padding=2, groups=10, bias=True)
    grad_out = torch.randn(16, 10, X_BINS)

    y_ref = conv_dw(x_dw)
    y_ref.backward(grad_out)
    assert x_dw.grad is not None
    assert conv_dw.weight.grad is not None
    assert conv_dw.bias.grad is not None
    dx_ref = x_dw.grad.clone()
    dw_ref = conv_dw.weight.grad.clone()
    db_ref = conv_dw.bias.grad.clone()

    x_dw.grad = None
    conv_dw.weight.grad = None
    conv_dw.bias.grad = None
    y_nat = _depthwise_conv1d_native(x_dw, conv_dw)
    y_nat.backward(grad_out)
    assert torch.allclose(y_nat, y_ref, atol=1e-5, rtol=1e-5)
    assert x_dw.grad is not None
    assert torch.allclose(x_dw.grad, dx_ref, atol=1e-5, rtol=1e-5)
    assert conv_dw.weight.grad is not None
    assert torch.allclose(conv_dw.weight.grad, dw_ref, atol=1e-5, rtol=1e-5)
    assert conv_dw.bias.grad is not None
    assert torch.allclose(conv_dw.bias.grad, db_ref, atol=1e-5, rtol=1e-5)

    x_pw = torch.randn(16, 10, X_BINS, requires_grad=True)
    conv_pw = nn.Conv1d(10, 10, kernel_size=1, groups=2, bias=False)
    y_pw_ref = conv_pw(x_pw)
    y_pw_ref.backward(grad_out)
    assert x_pw.grad is not None
    assert conv_pw.weight.grad is not None
    dx_pw_ref = x_pw.grad.clone()
    dw_pw_ref = conv_pw.weight.grad.clone()

    x_pw.grad = None
    conv_pw.weight.grad = None
    y_pw_nat = _grouped_pointwise_conv1d_native(x_pw, conv_pw)
    y_pw_nat.backward(grad_out)
    assert torch.allclose(y_pw_nat, y_pw_ref, atol=1e-5, rtol=1e-5)
    assert x_pw.grad is not None
    assert torch.allclose(x_pw.grad, dx_pw_ref, atol=1e-5, rtol=1e-5)
    assert conv_pw.weight.grad is not None
    assert torch.allclose(conv_pw.weight.grad, dw_pw_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("loss_reduction", "events", "holds", "occl_mode"),
    [
        ("measure", 12, 2, "mixed"),
        ("per_event", 12, 2, "mixed"),
        ("measure", 0, 0, "mixed"),
        ("measure", 10, 1, "none"),
    ],
)
def test_fast_train_matches_dense_6d_losses_and_all_gradients(
    loss_reduction: str,
    events: int,
    holds: int,
    occl_mode: str,
) -> None:
    model, _ = _make_prod_model(loss_reduction=loss_reduction)
    batch = _make_token_batch(events=events, holds=holds, occl_mode=occl_mode)
    assert model.can_use_fast_train(batch)

    model.zero_grad(set_to_none=True)
    dense_out = model(batch)
    assert dense_out.loss is not None
    dense_out.loss.backward()
    dense_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    assert len(dense_grads) >= 165

    model.zero_grad(set_to_none=True)
    fast_out = model.forward_train_fast(batch)
    fast_out.loss.backward()
    fast_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    assert set(fast_grads) == set(dense_grads)

    assert torch.allclose(fast_out.loss, dense_out.loss, rtol=1e-5, atol=1e-5)
    dense_raw = masked_poisson_loss(dense_out, batch, reduction="sum", subdomain=True)
    assert torch.allclose(fast_out.loss_sum_raw, dense_raw, rtol=1e-5, atol=1e-5)
    dense_int = integral_term(dense_out, batch, subdomain=True).sum()
    assert torch.allclose(fast_out.integral_sum, dense_int, rtol=1e-5, atol=1e-5)
    assert batch.counts is not None
    assert torch.allclose(
        fast_out.events_sum,
        batch.counts.to(dtype=torch.float32).sum(),
        rtol=1e-5,
        atol=1e-5,
    )
    dense_per_win = masked_poisson_loss(dense_out, batch, reduction="none", subdomain=True).sum(
        dim=1
    )
    assert torch.allclose(fast_out.per_win_loss, dense_per_win, rtol=1e-5, atol=1e-5)
    assert torch.allclose(
        fast_out.per_win_events,
        batch.counts.to(dtype=torch.float32).sum(dim=(1, 2, 3, 4, 5)),
        rtol=1e-5,
        atol=1e-5,
    )
    if loss_reduction == "per_event":
        assert event_normalizer(batch) >= 1.0

    for name, g_dense in dense_grads.items():
        g_fast = fast_grads[name]
        assert torch.allclose(g_fast, g_dense, rtol=1e-4, atol=1e-5), (
            f"参数 {name} 梯度不一致：max_abs={(g_fast - g_dense).abs().max().item()}"
        )


def test_stale_occlusion_override_disables_fast_train_and_slice_to_preserve_view() -> None:
    model, _ = _make_prod_model()
    batch = _make_token_batch()
    assert batch.verified_token_occlusion() is not None
    assert model.can_use_fast_train(batch)

    sliced = batch.slice_samples(0, 1)
    assert sliced.verified_token_occlusion() is not None
    moved = sliced.to("cpu")
    assert moved.verified_token_occlusion() is not None

    custom_6d = torch.zeros(batch.batch_field_shape(), dtype=torch.bool)
    overridden = replace(batch, occlusion=custom_6d)
    assert overridden.verified_token_occlusion() is None
    assert not model.can_use_fast_train(overridden)
