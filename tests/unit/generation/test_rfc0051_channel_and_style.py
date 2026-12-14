"""RFC-0051 契约测试：空间感知通道头、衍生瞬态音频、正交可控风格条件、对数几率 CFG 与盲评验证。

默认 CI 可直接运行（CPU、无权重、无真实语料）。
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from beatmorph.core.contracts.phigros import NoteType
from beatmorph.data.dataset import ONSET_STYLE_CHANNELS, compute_smoothed_style_ratios
from beatmorph.field.integrate import integrate_cumulative, integrate_grid, relative_error
from beatmorph.field.target import CHANNEL_INDEX
from beatmorph.generation.batch import FieldBatch
from beatmorph.generation.masks import build_occlusion_batch
from beatmorph.generation.model import MaskedFieldModel, ModelConfig
from beatmorph.generation.sampling import SamplingConfig, expected_counts, sample
from beatmorph.infra.checkpoint import config_fingerprint
from beatmorph.infra.config.schema import (
    DataConfig,
    DataProvenanceConfig,
    OptimConfig,
    TrainConfig,
    validate_config,
)
from beatmorph.infra.train_loop import SCALAR_TAGS, evaluate_val
from tests.unit.generation._builders import TEST_AUDIO_DIM, make_batch, make_counts, make_grid

T_BINS = 12
X_BINS = 8
K_LINES = 2


def _make_rfc0051_model_and_batch(
    *,
    style_ratios: torch.Tensor | None = None,
    seed: int = 23,
) -> tuple[MaskedFieldModel, FieldBatch]:
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    counts = make_counts(k=K_LINES, grid=grid, events=6, holds=1, seed=seed)
    occ, _ = build_occlusion_batch(counts, ratio=0.5, seed=seed)
    base = make_batch(k=K_LINES, grid=grid, counts=counts, occlusion=occ, audio_dim=TEST_AUDIO_DIM)
    batch = replace(base, style_ratios=style_ratios)
    batch.assert_shapes()
    cfg = ModelConfig(
        d_model=16,
        n_heads=2,
        n_layers=2,
        window=2,
        global_period=2,
        k_max=8,
        audio_dim=TEST_AUDIO_DIM,
        dropout=0.0,
        mask_lambda=True,
        audio_align=True,
        stage_routing=True,
        spatial_channel_head=True,
        audio_transients=True,
        style_conditioning=True,
        style_dropout=0.5,
    )
    model = MaskedFieldModel(cfg, grid)
    return model, batch


def test_rfc0051_forward_backward_and_m3_dual_integration() -> None:
    """R2 + R3 全开关前向/反向有限且满足 M3 双路积分严格一致（sum_{x,s,c} p == 1）。"""
    style = torch.tensor([[0.60, 0.20, 0.05, 0.15]], dtype=torch.float32)
    model, batch = _make_rfc0051_model_and_batch(style_ratios=style)
    model.train()
    out = model(batch, compute_loss=True)
    assert out.loss is not None
    assert bool(torch.isfinite(out.loss))
    out.loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert bool(torch.isfinite(param.grad).all()), f"梯度非有限：{name}"

    model.eval()
    eval_out = model(batch, compute_loss=False)
    assert eval_out.cum is not None
    assert eval_out.cell_prob is not None
    assert torch.allclose(
        eval_out.cell_prob.sum(dim=(3, 4, 5)),
        torch.ones_like(eval_out.cell_prob.sum(dim=(3, 4, 5))),
        atol=1e-6,
    )
    a = integrate_grid(eval_out.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b = integrate_cumulative(eval_out.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6


def test_rfc0051_style_conditioning_is_strictly_orthogonal_to_token_density() -> None:
    """正交护栏：改变 style_ratios 只改通道分配、逐 token 总强度 Delta_Lambda 必须完全不变。"""
    s_tap = torch.tensor([[0.85, 0.05, 0.05, 0.05]], dtype=torch.float32)
    s_flick = torch.tensor([[0.30, 0.25, 0.10, 0.35]], dtype=torch.float32)
    model, base_batch = _make_rfc0051_model_and_batch(style_ratios=s_tap)
    with torch.no_grad():
        # 给 style_mlp 与 style_prior_gate 非零权重以验证确实改变了通道概率但总强度恒等
        assert model.head.style_prior_gate is not None
        model.head.style_prior_gate.fill_(1.5)
    model.eval()
    out_tap = model(replace(base_batch, style_ratios=s_tap), compute_loss=False)
    out_flick = model(replace(base_batch, style_ratios=s_flick), compute_loss=False)

    ec_tap = expected_counts(out_tap, base_batch).sum(dim=(3, 4, 5))
    ec_flick = expected_counts(out_flick, base_batch).sum(dim=(3, 4, 5))
    assert torch.allclose(ec_tap, ec_flick, atol=1e-6)

    flick_ch = int(CHANNEL_INDEX[NoteType.FLICK])
    assert float(out_flick.lam[..., flick_ch].sum().item()) > float(
        out_tap.lam[..., flick_ch].sum().item()
    )


def test_rfc0051_field_batch_sync_points_and_laplace_ratios() -> None:
    """FieldBatch 校验、slice_samples 与 to 同步，以及对称拉普拉斯 Leave-One-Window-Out 平滑。"""
    ratios = compute_smoothed_style_ratios((10, 5, 2, 0), (2, 1, 0, 0))
    assert tuple(ratios.shape) == (4,)
    assert float(ratios.sum().item()) == pytest.approx(1.0)
    assert float(ratios[3].item()) == pytest.approx(1.0 / (14.0 + 4.0))
    assert (
        int(CHANNEL_INDEX[NoteType.TAP]),
        int(CHANNEL_INDEX[NoteType.DRAG]),
        int(CHANNEL_INDEX[NoteType.HOLD]),
        int(CHANNEL_INDEX[NoteType.FLICK]),
    ) == ONSET_STYLE_CHANNELS

    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    counts = make_counts(k=K_LINES, grid=grid, events=4, holds=0, seed=5)
    b0 = make_batch(k=K_LINES, grid=grid, counts=counts, audio_dim=TEST_AUDIO_DIM)
    b2 = FieldBatch(
        audio_emb=torch.cat([b0.audio_emb, b0.audio_emb], dim=0),
        frame_rate=b0.frame_rate,
        line_tracks=torch.cat([b0.line_tracks, b0.line_tracks], dim=0),
        line_mask=torch.cat([b0.line_mask, b0.line_mask], dim=0),
        difficulty=torch.cat([b0.difficulty, b0.difficulty], dim=0),
        grid=grid,
        counts=torch.cat([counts, counts], dim=0),
        style_ratios=torch.tensor(
            [[0.6, 0.2, 0.1, 0.1], [0.4, 0.2, 0.1, 0.3]],
            dtype=torch.float32,
        ),
    )
    b2.assert_shapes()
    sliced = b2.slice_samples(1, 2)
    assert sliced.style_ratios is not None
    assert torch.equal(sliced.style_ratios, b2.style_ratios[1:2])
    moved = b2.to("cpu")
    assert moved.style_ratios is not None
    assert torch.equal(moved.style_ratios, b2.style_ratios)

    with pytest.raises(AssertionError, match="非负"):
        replace(
            b0, style_ratios=torch.tensor([[1.1, -0.1, 0.0, 0.0]], dtype=torch.float32)
        ).assert_shapes()
    with pytest.raises(AssertionError, match="之和"):
        replace(
            b0, style_ratios=torch.tensor([[0.5, 0.1, 0.1, 0.1]], dtype=torch.float32)
        ).assert_shapes()


def test_rfc0051_logit_space_cfg_is_nonnegative_and_m3_consistent() -> None:
    """对数几率域 CFG (style_cfg_scale=2.5) 严格保证 lambda >= 0、可复现与双路积分一致。"""
    style = torch.tensor([[0.40, 0.20, 0.10, 0.30]], dtype=torch.float32)
    model, batch = _make_rfc0051_model_and_batch(style_ratios=style)
    with torch.no_grad():
        assert model.head.style_prior_gate is not None
        model.head.style_prior_gate.fill_(1.2)
    model.eval()

    cfg = SamplingConfig.phigros_stage(steps=3, seed=11, style_cfg_scale=2.5)
    first = sample(model, batch, config=cfg)
    second = sample(model, batch, config=cfg)
    assert torch.equal(first.lam, second.lam)
    assert bool(torch.isfinite(first.lam).all())
    assert float(first.lam.min().item()) >= 0.0
    assert first.cum is not None
    a = integrate_grid(first.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b = integrate_cumulative(first.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6


def test_rfc0051_blind_val_ratio_ignores_style_and_emits_oracle_delta() -> None:
    """盲评纪律：evaluate_val 主判据 val_ratio 对有/无 style_ratios 完全一致，且输出 oracle delta。"""
    style = torch.tensor([[0.55, 0.20, 0.10, 0.15]], dtype=torch.float32)
    model, batch_with_style = _make_rfc0051_model_and_batch(style_ratios=style)
    with torch.no_grad():
        assert model.head.style_prior_gate is not None
        model.head.style_prior_gate.fill_(1.0)
    batch_blind = replace(batch_with_style, style_ratios=None)

    class _StubVal:
        def __init__(self, b: FieldBatch) -> None:
            self._b = b

        def batches(self) -> list[FieldBatch]:
            return [self._b]

    scalars_blind, ratio_blind = evaluate_val(
        model,
        _StubVal(batch_blind),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        contrast=True,
    )
    scalars_oracle, ratio_oracle = evaluate_val(
        model,
        _StubVal(batch_with_style),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        contrast=True,
    )
    assert ratio_blind == pytest.approx(ratio_oracle)
    assert scalars_blind["val_nll"] == pytest.approx(scalars_oracle["val_nll"])
    assert "val_nll_oracle_style_delta" in scalars_oracle
    assert "val_nll_oracle_style" in SCALAR_TAGS
    assert "val_nll_oracle_style_delta" in SCALAR_TAGS


def test_field_head_activation_checkpoint_matches_eager_and_vram_cap_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FieldHead 激活检查点开启时输出与梯度与未开启完全一致，且 max_vram_fraction 校验与续训忽略正确。"""
    import beatmorph.generation.model as model_mod

    style = torch.tensor([[0.45, 0.25, 0.15, 0.15]], dtype=torch.float32)
    m_ref, batch = _make_rfc0051_model_and_batch(style_ratios=style, seed=31)
    m_ckpt, _ = _make_rfc0051_model_and_batch(style_ratios=style, seed=31)
    m_ckpt.load_state_dict(m_ref.state_dict())
    m_ref.train()
    m_ckpt.train()

    # 仅测试阈值切换下的前向/反向逐位一致性
    monkeypatch.setattr(model_mod, "_CHECKPOINT_TOKEN_THRESHOLD", 10_000_000)
    torch.manual_seed(777)
    out_ref = m_ref(batch)
    assert out_ref.loss is not None
    out_ref.loss.backward()

    monkeypatch.setattr(model_mod, "_CHECKPOINT_TOKEN_THRESHOLD", 1)
    torch.manual_seed(777)
    out_ckpt = m_ckpt(batch)
    assert out_ckpt.loss is not None
    out_ckpt.loss.backward()

    assert torch.allclose(out_ckpt.lam, out_ref.lam, atol=1e-6, rtol=1e-6)
    active_grads = 0
    for (n1, p1), (n2, p2) in zip(
        m_ref.head.named_parameters(), m_ckpt.head.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert (p1.grad is None) == (p2.grad is None), f"grad presence mismatch on {n1}"
        if p1.grad is not None and p2.grad is not None:
            active_grads += 1
            assert torch.allclose(p2.grad, p1.grad, atol=1e-6, rtol=1e-6), f"grad mismatch on {n1}"
    assert active_grads >= 10

    # 校验 max_vram_fraction 合法界与 RESUME_IGNORED_KEYS
    prov = DataProvenanceConfig(
        source="s",
        query="q",
        fetched_at="2026-12-11T00:00:00Z",
        purpose="train",
        script="x",
        script_version="1",
    )
    base_cfg = TrainConfig(
        data=DataConfig(provenance=prov, source="synthetic", max_samples=8),
        optim=OptimConfig(vram_hygiene_gib=1.0, max_vram_fraction=0.82),
    )
    assert validate_config(base_cfg) == []
    alt_cfg = replace(
        base_cfg, optim=replace(base_cfg.optim, vram_hygiene_gib=4.0, max_vram_fraction=None)
    )
    assert config_fingerprint(base_cfg) == config_fingerprint(alt_cfg)
    for bad in (0.0, -0.1, 1.05, float("nan")):
        bad_cfg = replace(base_cfg, optim=replace(base_cfg.optim, max_vram_fraction=bad))
        assert any("max_vram_fraction" in msg for msg in validate_config(bad_cfg))


def test_style_marginal_calibration_and_prefix_conditioned_sample() -> None:
    """经验贝叶斯风格边缘校准应拉向目标分布并保 M3 积分一致；前缀条件化应保留已揭示位置。"""
    target_style = torch.tensor([[0.82, 0.08, 0.05, 0.05]], dtype=torch.float32)
    model, batch = _make_rfc0051_model_and_batch(style_ratios=target_style, seed=41)
    model.eval()

    cfg_uncal = SamplingConfig.phigros_stage(
        steps=4, seed=5, style_cfg_scale=1.0, style_marginal_calibration=False
    )
    cfg_cal = SamplingConfig.phigros_stage(
        steps=4, seed=5, style_cfg_scale=1.0, style_marginal_calibration=True
    )
    out_uncal = sample(model, batch, config=cfg_uncal)
    out_cal = sample(model, batch, config=cfg_cal)

    assert out_cal.cum is not None
    assert float(out_cal.lam.min().item()) >= 0.0
    a = integrate_grid(out_cal.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b = integrate_cumulative(out_cal.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6

    tap_ch = int(CHANNEL_INDEX[NoteType.TAP])
    flick_ch = int(CHANNEL_INDEX[NoteType.FLICK])
    assert float(out_cal.lam[..., tap_ch].sum().item()) > float(
        out_uncal.lam[..., tap_ch].sum().item()
    )
    assert float(out_cal.lam[..., flick_ch].sum().item()) <= float(
        out_uncal.lam[..., flick_ch].sum().item()
    )

    # 前缀条件化续写：预揭示前 4 格保留给定密度并满足 M3 双路积分一致性
    shape = batch.batch_field_shape()
    init_state = torch.zeros(shape, dtype=torch.float32)
    init_occ = torch.ones(shape, dtype=torch.bool)
    init_occ[:, :, :4, :, :, :] = False
    init_state[0, 0, 2, 3, 0, tap_ch] = 1.0
    out_pref = sample(
        model,
        batch,
        config=cfg_cal,
        initial_state=init_state,
        initial_occlusion=init_occ,
    )
    assert float(out_pref.lam[0, 0, 2, 3, 0, tap_ch].item()) > 0.0
    assert float(out_pref.lam[0, 0, 0, 0, 0, tap_ch].item()) == 0.0
    assert out_pref.cum is not None
    a_p = integrate_grid(out_pref.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b_p = integrate_cumulative(out_pref.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a_p, b_p).max().item()) < 1e-6


def test_marginal_nms_fill_slice_prunes_diffuse_background_lines() -> None:
    """真尺寸舞台回填（X=128, K=3）剔除 <0.16 弥散背景线并把舞台总密度守恒到主线上。"""
    from beatmorph.generation.sampling import _marginal_nms_fill_slice

    slices = torch.zeros((1, 3, 128, 2, 5), dtype=torch.float32)
    slices[0, 0, 64, 0, 0] = 0.90  # 主线
    slices[0, 1, 64, 0, 0] = 0.05  # 装饰线极低背景噪声
    slices[0, 2, 64, 0, 0] = 0.05  # 装饰线极低背景噪声
    gen = torch.Generator().manual_seed(0)
    k12_hits = 0
    k0_hits = 0
    for _ in range(200):
        filled = _marginal_nms_fill_slice(slices, generator=gen)
        k0_hits += int(filled[0, 0].sum().item())
        k12_hits += int(filled[0, 1:].sum().item())
    assert k12_hits == 0
    assert k0_hits == 200
