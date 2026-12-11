"""RFC-0042 / RFC-0043 / RFC-0044 稳定性、轴向主干、结构化头与条件测度无偏损失单元测试。"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from beatmorph.core.contracts.phigros import SUBDIVISIONS_PER_BEAT
from beatmorph.field.integrate import integrate_cumulative, integrate_grid, relative_error
from beatmorph.generation.batch import FieldOutput
from beatmorph.generation.losses import (
    full_poisson_loss,
    integral_term,
    masked_poisson_loss,
    measure_normalizer,
)
from beatmorph.generation.masks import build_occlusion_batch, sample_cosine_occlusion_ratio
from beatmorph.generation.model import MaskedFieldModel, ModelConfig
from beatmorph.generation.sampling import SamplingConfig, sample
from beatmorph.infra.config.loading import load_config
from beatmorph.infra.config.schema import OptimConfig
from beatmorph.infra.train_loop import _build_optimizer, _scheduled_lr
from tests.unit.generation._builders import TEST_AUDIO_DIM, make_batch, make_counts, make_grid

T_BINS = SUBDIVISIONS_PER_BEAT // 4
X_BINS = 8


def _cfg(**overrides: object) -> ModelConfig:
    base: dict[str, object] = {
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 2,
        "window": 2,
        "global_period": 2,
        "k_max": 8,
        "audio_dim": TEST_AUDIO_DIM,
    }
    base.update(overrides)
    return ModelConfig(**base)  # type: ignore[arg-type]


def test_band_mask_is_additive_log_mask_and_blocks_distant_tokens() -> None:
    """band_mask 必须是窗内 0.0 / 窗外 -inf，真正屏蔽窗口之外的 τ token。"""
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    model = MaskedFieldModel(_cfg(window=1), grid).eval()
    mask = model.band_mask(T_BINS, device=torch.device("cpu"), dtype=torch.float32)
    assert mask is not None
    assert float(mask[4, 4]) == 0.0
    assert float(mask[4, 5]) == 0.0
    assert math.isinf(float(mask[4, 7]))
    assert float(mask[4, 7]) < 0.0

    local_model = MaskedFieldModel(_cfg(n_layers=1, window=1), grid).eval()
    layer = local_model.layers[0]
    tokens_a = torch.randn(1, T_BINS, 16)
    tokens_b = tokens_a.clone()
    tokens_b[0, -1] += 50.0  # 远超 center=1 的 window=1
    cond = torch.zeros(1, 16)
    audio = torch.zeros(1, 4, 16)
    tracks = torch.zeros(1, T_BINS, 16)
    out_a = layer(tokens_a, cond, audio, tracks, attn_mask=mask)
    out_b = layer(tokens_b, cond, audio, tracks, attn_mask=mask)
    assert torch.allclose(out_a[0, 1], out_b[0, 1], atol=1e-6)


def test_physical_track_encoder_handles_all_zero_static_lines_without_singularity() -> None:
    """静止全零事件轨不得触发 LayerNorm(5) 除零奇点，输出与梯度须为有界 O(1)。"""
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    model = MaskedFieldModel(_cfg(), grid)
    batch = make_batch(k=2, grid=grid, events=4, holds=0)
    zero_tracks = torch.zeros_like(batch.line_tracks)
    batch_zero = replace(batch, line_tracks=zero_tracks)
    out = model(batch_zero)
    assert out.loss is not None
    out.loss.backward()
    grads = [p.grad for p in model.track_encoder.parameters() if p.grad is not None]
    assert grads
    assert all(bool(torch.isfinite(g).all()) for g in grads)
    assert float(max(g.abs().max().item() for g in grads)) < 50.0


def test_structured_head_preserves_probability_sum_and_dual_path_integral() -> None:
    """结构化条件头必须满足 Σ_{x,s,c} p == 1 且双路积分恒等误差 < 1e-6。"""
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    model = MaskedFieldModel(_cfg(global_mode="axial"), grid).eval()
    batch = make_batch(k=3, grid=grid, events=6, holds=1)
    with torch.no_grad():
        out = model(batch, compute_loss=False)
    assert out.cell_prob is not None
    prob_sums = out.cell_prob.sum(dim=(3, 4, 5))
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-6)
    a = integrate_grid(out.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    assert out.cum is not None
    b = integrate_cumulative(out.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6


def test_measure_reduction_is_unbiased_and_valid_domain_censors_both_terms() -> None:
    """RFC-0043 measure 归一化无收缩偏差；RFC-0041 valid_domain_mask 同步裁剪事件项与积分项。"""
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    base = make_batch(k=2, grid=grid, events=8, holds=0, seed=5)
    valid = torch.ones((1, 2, T_BINS), dtype=torch.bool)
    valid[0, 1, :] = False  # 整条辅助驱动线在有效泊松域外
    censored = replace(base, valid_domain_mask=valid)
    censored.assert_shapes()

    lam = torch.full(censored.batch_field_shape(), 0.5, dtype=torch.float32).requires_grad_(True)
    out = FieldOutput(lam=lam)
    integral_per_line = integral_term(out, censored)
    assert float(integral_per_line[0, 1].item()) == 0.0
    assert float(integral_per_line[0, 0].item()) > 0.0

    loss = full_poisson_loss(out, censored, reduction="measure")
    assert math.isfinite(float(loss.item()))
    masked_loss = masked_poisson_loss(out, censored, reduction="measure")
    assert math.isfinite(float(masked_loss.item()))
    loss.backward()
    assert lam.grad is not None
    assert float(lam.grad[0, 1].abs().max().item()) == 0.0
    assert measure_normalizer(censored) >= 1.0

    # 合成 Monte Carlo 验证：N ~ Poisson(Lambda*=2.0)，measure 归一化期望最优恰好还原 2.0
    gen = torch.Generator().manual_seed(42)
    n_samples = 400
    rate_true = 2.0
    counts_mc = torch.poisson(torch.full((n_samples,), rate_true), generator=gen)
    # 对比 per_event（按结果 1/max(N,1) 重加权）vs 条件测度 measure（常量除子）的闭式解
    weights_pe = 1.0 / counts_mc.clamp_min(1.0)
    opt_pe = float((counts_mc * weights_pe).sum() / weights_pe.sum())
    opt_measure = float(counts_mc.mean())
    assert opt_pe < 1.65  # RFC-0043 §1 推导：per_event 在 Lambda*=2 处显著下偏
    assert abs(opt_measure - rate_true) < 0.15


def test_cosine_occlusion_schedule_and_sparse_count_sampling() -> None:
    """余弦遮盖比例落在 [0.15, 0.95]；sampling 默认 state_fill='counts' 保持 >90% 稀疏确定性。"""
    ratios = [sample_cosine_occlusion_ratio(seed=s) for s in range(50)]
    assert all(0.15 <= r <= 0.95 for r in ratios)
    assert min(ratios) < 0.30
    assert max(ratios) > 0.85

    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    counts = make_counts(k=2, grid=grid, events=4, holds=1, seed=0)
    occ, _ = build_occlusion_batch(counts, ratio=0.5, seed=0)
    batch = make_batch(k=2, grid=grid, counts=counts, occlusion=occ)
    model = MaskedFieldModel(_cfg(), grid).eval()
    cfg = SamplingConfig(steps=3)
    assert cfg.state_fill == "counts"
    assert cfg.reveal_granularity == "token"
    first = sample(model, batch, config=cfg)
    second = sample(model, batch, config=cfg)
    assert torch.equal(first.lam, second.lam)
    assert float(first.diagnostics["final_state_sparsity"].item()) > 0.90


def test_phigros_masked_yaml_warmup_and_decoupled_wd() -> None:
    """configs/phigros_masked.yaml 通过 schema 校验；warmup+cosine 与解耦权衰生效。"""
    cfg = load_config(
        config_name="phigros_masked",
        directory=Path(__file__).resolve().parents[3] / "configs",
    )
    assert cfg.model.global_mode == "axial"
    assert cfg.model.track_dropout == pytest.approx(0.4)
    assert cfg.model.mask_lambda is True
    assert cfg.model.head_tau_bias is True
    assert cfg.data.occlusion_schedule == "cosine"
    assert cfg.optim.loss_reduction == "measure"
    assert cfg.optim.warmup_steps == 1000
    assert cfg.optim.batch_size == 4
    assert cfg.optim.grad_accum_steps == 4
    assert cfg.optim.lr_schedule == "cosine"
    assert cfg.optim.decouple_norm_wd is True

    opt = OptimConfig(
        lr=1e-3, warmup_steps=10, lr_schedule="cosine", min_lr_ratio=0.1, max_steps=110
    )
    assert _scheduled_lr(1, opt) == pytest.approx(1e-4)
    assert _scheduled_lr(10, opt) == pytest.approx(1e-3)
    assert _scheduled_lr(110, opt) == pytest.approx(1e-4)

    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    model = MaskedFieldModel(_cfg(), grid)
    optimizer = _build_optimizer(model, cfg)
    assert len(optimizer.param_groups) == 2
    wds = {float(group["weight_decay"]) for group in optimizer.param_groups}
    assert wds == {0.0, float(cfg.optim.weight_decay)}


def test_rfc0048_stage_routing_head_conservation_padding_swap_and_stem_norm() -> None:  # noqa: PLR0915
    """RFC-0048 R3.3 & R6：阶段路由守恒、双路积分误差 <1e-6、padding 零梯度、换线敏感与 1-hot 稳幅。"""
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    model = MaskedFieldModel(
        _cfg(stage_routing=True, mask_lambda=True, audio_align=True, head_skip=False),
        grid,
    )
    counts = make_counts(k=3, grid=grid, events=8, holds=1, seed=3)
    occ, _ = build_occlusion_batch(counts, ratio=0.5, seed=9)
    batch = make_batch(k=3, grid=grid, counts=counts, occlusion=occ, active_lines=[0, 2])
    out = model(batch, compute_loss=True)
    assert out.loss is not None
    assert out.cum is not None
    # padding 线 1 强度严格为 0
    assert float(out.lam[0, 1].abs().max().item()) == 0.0
    # 双路积分一致
    a = integrate_grid(out.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b = integrate_cumulative(out.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6

    # 舞台总率守恒（全遮盖下 sum_k sum_{x,s,c} lambda * dx_j == F.softplus(stage_logits) / d_tau）
    # 以及 set_initial_head_bias 兼容性验证
    from beatmorph.infra.train_loop import set_initial_head_bias

    set_initial_head_bias(model, 5.0)
    assert model.head.cum_head.bias is not None
    assert float(model.head.cum_head.bias.item()) == pytest.approx(5.0)
    full_occ = torch.ones_like(occ)
    model_eval = MaskedFieldModel(
        _cfg(stage_routing=True, mask_lambda=True, audio_align=True, head_skip=False), grid
    ).eval()
    model_eval.load_state_dict(model.state_dict())
    with torch.no_grad():
        tokens, _ = model_eval.embedding(
            batch.observed_counts(),
            full_occ,
            n_lines=batch.n_lines(),
            t_bins=grid.t_bins,
            device=batch.line_tracks.device,
            tau_start_bins=batch.tau_start_bins,
            need_features=False,
        )
        if model_eval.audio_align_proj is not None:
            tokens = tokens + model_eval._aligned_audio(batch, grid, batch.line_tracks.device)
        decoded = model_eval.decode(batch, tokens).float()
        lm = batch.line_mask_bool().float().unsqueeze(-1).unsqueeze(-1)
        h_mean = (decoded * lm).sum(dim=1) / lm.sum(dim=1).clamp_min(1.0)
        h_max = decoded.masked_fill(~batch.line_mask_bool().unsqueeze(-1).unsqueeze(-1), -1e9).amax(
            dim=1
        )
        stage_logits = model_eval.head.cum_head(0.5 * (h_mean + h_max)).squeeze(-1)
        if model_eval.head.tau_bias is not None:
            stage_logits = stage_logits + model_eval.head.tau_bias.float().reshape(1, grid.t_bins)
        expected_delta = torch.nn.functional.softplus(stage_logits)
        out_full = model_eval.forward_state(
            batch, batch.observed_counts(), full_occ, compute_loss=False
        )
        from beatmorph.field.integrate import field_cell_volumes

        vols = field_cell_volumes(grid, ref=out_full.lam)
        stage_lam_int_tau = (out_full.lam * vols).sum(dim=(1, 3, 4, 5))
        assert torch.allclose(stage_lam_int_tau, expected_delta, rtol=1e-4, atol=1e-5)

    out.loss.backward()
    vis_grad = model.embedding.visible.weight.grad
    assert vis_grad is not None
    assert bool(torch.isfinite(vis_grad).all())
    assert float(vis_grad.norm().item()) < 10.0

    # 交换有效线 0 与 2 后 loss 必须变化（契约 2）
    swapped_tracks = batch.line_tracks.clone()
    swapped_tracks[:, [0, 2]] = swapped_tracks[:, [2, 0]]
    swapped_counts = counts.clone()
    swapped_counts[:, [0, 2]] = swapped_counts[:, [2, 0]]
    swapped_occ = occ.clone()
    swapped_occ[:, [0, 2]] = swapped_occ[:, [2, 0]]
    swapped = replace(
        batch,
        line_tracks=swapped_tracks,
        counts=swapped_counts,
        occlusion=swapped_occ,
    )
    with torch.no_grad():
        base_eval = MaskedFieldModel(
            _cfg(stage_routing=True, mask_lambda=True, audio_align=True, head_skip=False), grid
        )
        base_eval.load_state_dict(model.state_dict())
        base_eval.eval()
        assert float(base_eval(batch).loss or 0.0) != pytest.approx(
            float(base_eval(swapped).loss or 0.0), rel=1e-6
        )

    # 退化全 padding 线场景不得产生 NaN
    zero_mask = torch.zeros_like(batch.line_mask)
    zero_batch = replace(batch, line_mask=zero_mask)
    model.zero_grad(set_to_none=True)
    zero_out = model(zero_batch, compute_loss=False)
    assert bool(torch.isfinite(zero_out.lam).all())
    zero_out.lam.sum().backward()
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
