"""Contract unit tests for RFC-0056 anti-memorization & occlusion-adaptive calibration."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from beatmorph.core.contracts.phigros import BpmPoint
from beatmorph.core.contracts.tensors import MERT_FRAME_RATE_HZ
from beatmorph.field.grid import FieldGrid
from beatmorph.generation.batch import FieldBatch
from beatmorph.generation.model import MaskedFieldModel, ModelConfig, load_warmstart_state
from beatmorph.infra.artifacts import RunArtifacts
from beatmorph.infra.checkpoint import BEST_BLIND_CHECKPOINT_NAME, BEST_CHECKPOINT_NAME
from beatmorph.infra.config.schema import (
    DataConfig,
    DataProvenanceConfig,
    GatesConfig,
    ModelSchema,
    OptimConfig,
    RunConfig,
    TrainConfig,
    validate_config,
)
from beatmorph.infra.smoke import SmokeBatchSource
from beatmorph.infra.train_loop import _build_optimizer, _ModelEMA, train


def _make_batch(
    *,
    occ_ratio: float = 0.5,
    batch_size: int = 2,
    n_lines: int = 3,
    t_bins: int = 32,
    x_bins: int = 16,
) -> FieldBatch:
    grid = FieldGrid(
        x_bins=x_bins,
        t_bins=t_bins,
        bpm_points=(BpmPoint(time_beats=0.0, bpm=120.0),),
    )
    torch.manual_seed(7)
    counts = torch.zeros((batch_size, n_lines, t_bins, x_bins, 2, 5), dtype=torch.float32)
    counts[:, 0, 4, x_bins // 2, 0, 0] = 1.0
    counts[:, 1, 12, x_bins // 3, 0, 0] = 1.0
    if occ_ratio >= 1.0:
        tok_occ = torch.ones((batch_size, n_lines, t_bins), dtype=torch.bool)
    elif occ_ratio <= 0.0:
        tok_occ = torch.zeros((batch_size, n_lines, t_bins), dtype=torch.bool)
    else:
        tok_occ = torch.zeros((batch_size, n_lines, t_bins), dtype=torch.bool)
        tok_occ[:, :, ::2] = True
    occ_6d = tok_occ.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand_as(counts)
    n_audio = max(16, round(grid.total_seconds * MERT_FRAME_RATE_HZ) + 4)
    audio = torch.randn((batch_size, n_audio, 32), dtype=torch.float32)
    tracks = torch.zeros((batch_size, n_lines, t_bins, 5), dtype=torch.float32)
    tracks[:, :, :, 3] = 1.0
    return FieldBatch(
        counts=counts,
        occlusion=occ_6d,
        token_occlusion=tok_occ,
        audio_emb=audio,
        line_tracks=tracks,
        difficulty=torch.full((batch_size,), 14.0),
        line_mask=torch.ones((batch_size, n_lines), dtype=torch.bool),
        grid=grid,
        frame_rate=float(MERT_FRAME_RATE_HZ),
    )


def _base_cfg(**overrides: object) -> ModelConfig:
    params: dict[str, object] = {
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 4,
        "window": 8,
        "global_period": 2,
        "audio_dim": 32,
        "mask_lambda": True,
        "stage_routing": True,
        "spatial_channel_head": True,
        "audio_transients": True,
        "audio_alibi": True,
        "occ_cond": True,
        "cum_audio_trans": True,
        "chord_aux_weight": 0.1,
        "x_smooth_sigma_bins": 0.45,
    }
    params.update(overrides)
    return ModelConfig(**params)  # type: ignore[arg-type]


def test_schema_parity_with_rfc0056_fields() -> None:
    cfg_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    schema_fields = {f.name for f in dataclasses.fields(ModelSchema)}
    assert cfg_fields == schema_fields
    schema = ModelSchema(
        d_model=32,
        n_heads=4,
        n_layers=2,
        x_smooth_sigma_bins=0.45,
        x_smooth_blind_sigma_bins=1.40,
        audio_noise_std=0.12,
        audio_trans_regularize=True,
        audio_trans_dropout=0.25,
        blind_line_gate_suppression=True,
    )
    mc = schema.to_model_config()
    assert mc.x_smooth_blind_sigma_bins == 1.40
    assert mc.audio_noise_std == 0.12
    assert mc.audio_trans_regularize is True
    assert mc.audio_trans_dropout == 0.25
    assert mc.blind_line_gate_suppression is True


def test_n1_occlusion_adaptive_x_smooth_mass_conserving_and_differentiable() -> None:
    batch_50 = _make_batch(occ_ratio=0.5)
    batch_bl = _make_batch(occ_ratio=1.0)
    model = MaskedFieldModel(
        _base_cfg(x_smooth_sigma_bins=0.45, x_smooth_blind_sigma_bins=1.40),
        batch_50.grid,
    )
    model.train()
    mat_low = model._x_smooth_matrix_for_sigma(torch.device("cpu"), 0.45)
    mat_hi = model._x_smooth_matrix_for_sigma(torch.device("cpu"), 1.40)
    assert mat_low is not None
    assert mat_hi is not None
    # Strictly mass-conserving rows + wider spread for blind sigma
    assert torch.allclose(mat_low.sum(dim=1), torch.ones(batch_50.grid.x_bins), atol=1e-6)
    assert torch.allclose(mat_hi.sum(dim=1), torch.ones(batch_50.grid.x_bins), atol=1e-6)
    assert float(mat_hi[8, 8]) < float(mat_low[8, 8])

    out_50 = model.forward_train_fast(batch_50)
    out_bl = model.forward_train_fast(batch_bl)
    assert torch.isfinite(out_50.loss)
    assert torch.isfinite(out_bl.loss)
    (out_50.loss + out_bl.loss).backward()  # type: ignore[no-untyped-call]


def test_n2_audio_trans_regularization_active_in_train_and_deterministic_in_eval() -> None:
    batch = _make_batch(occ_ratio=1.0)
    model = MaskedFieldModel(
        _base_cfg(
            audio_noise_std=0.15,
            audio_feat_dropout=0.30,
            audio_time_mask_prob=0.8,
            audio_time_mask_max_s=0.4,
            audio_trans_regularize=True,
            audio_trans_dropout=0.25,
        ),
        batch.grid,
    )
    model.train()
    torch.manual_seed(1)
    t1, h1 = model._compute_audio_transients(batch, batch.grid, torch.device("cpu"))
    torch.manual_seed(2)
    t2, h2 = model._compute_audio_transients(batch, batch.grid, torch.device("cpu"))
    assert not torch.allclose(t1, t2)
    assert not torch.allclose(h1, h2)

    model.eval()
    e1, eh1 = model._compute_audio_transients(batch, batch.grid, torch.device("cpu"))
    e2, eh2 = model._compute_audio_transients(batch, batch.grid, torch.device("cpu"))
    assert torch.equal(e1, e2)
    assert torch.equal(eh1, eh2)


def test_n3_blind_line_gate_suppression_and_warmstart_whitelist() -> None:
    batch_bl = _make_batch(occ_ratio=1.0)
    src = MaskedFieldModel(_base_cfg(blind_line_gate_suppression=False), batch_bl.grid)
    dst = MaskedFieldModel(_base_cfg(blind_line_gate_suppression=True), batch_bl.grid)

    info = load_warmstart_state(dst, dict(src.state_dict()))
    assert info["new"]
    assert all(k.endswith(".line_blind_suppress") for k in info["new"])

    # Verify gradient flows to line_blind_suppress in blind regime
    dst.train()
    out = dst.forward_train_fast(batch_bl)
    out.loss.backward()  # type: ignore[no-untyped-call]
    sup_params = [
        p for n, p in dst.named_parameters() if n.endswith(".line_blind_suppress")
    ]
    assert len(sup_params) == 2
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in sup_params)


def _mini_train_cfg(tmp_path: Path, **optim_overrides: object) -> TrainConfig:
    optim_kwargs: dict[str, object] = {
        "lr": 1e-3,
        "weight_decay": 0.01,
        "audio_weight_decay": 0.03,
        "ema_decay": 0.99,
        "decouple_norm_wd": True,
        "loss_reduction": "measure",
        "batch_size": 2,
        "max_steps": 4,
        "val_every": 2,
        "val_windows": 2,
        "val_batch": 2,
        "precision": "32",
        "seed": 0,
    }
    optim_kwargs.update(optim_overrides)
    return TrainConfig(
        data=DataConfig(
            source="synthetic",
            provenance=DataProvenanceConfig(
                source="unit-test",
                query="rfc0056",
                fetched_at="2026-12-17T00:00:00Z",
                purpose="train",
                script="test_rfc0056_modules.py",
                script_version="1.0",
            ),
            t_window=16,
            x_bins=8,
            k_max=4,
            max_samples=4,
        ),
        model=ModelSchema(
            d_model=32,
            n_heads=4,
            n_layers=2,
            window=8,
            global_period=2,
            k_max=4,
            audio_dim=32,
            head_skip=False,
            mask_lambda=True,
            stage_routing=True,
            spatial_channel_head=True,
            audio_transients=True,
            audio_alibi=True,
            occ_cond=True,
            cum_audio_trans=True,
            chord_aux_weight=0.1,
            x_smooth_sigma_bins=0.40,
            x_smooth_blind_sigma_bins=1.25,
            audio_noise_std=0.08,
            audio_trans_regularize=True,
            audio_trans_dropout=0.20,
        ),
        optim=OptimConfig(**optim_kwargs),  # type: ignore[arg-type]
        gates=GatesConfig(required=False, smoke_max_samples=8),
        run=RunConfig(
            experiment="test_rfc0056",
            purpose="smoke",
            runs_dir=str(tmp_path),
            save_every=2,
            keep_last=1,
            log_every=2,
        ),
    )


def test_optim_audio_wd_and_ema_validation(tmp_path: Path) -> None:
    cfg = _mini_train_cfg(tmp_path)
    assert validate_config(cfg) == []

    bad_awd = _mini_train_cfg(tmp_path, audio_weight_decay=-0.01)
    assert any("audio_weight_decay" in msg for msg in validate_config(bad_awd))

    bad_ema = _mini_train_cfg(tmp_path, ema_decay=1.0)
    assert any("ema_decay" in msg for msg in validate_config(bad_ema))

    grid = FieldGrid(
        x_bins=8, t_bins=16, bpm_points=(BpmPoint(time_beats=0.0, bpm=120.0),)
    )
    model = MaskedFieldModel(cfg.model.to_model_config(), grid)
    opt = _build_optimizer(model, cfg)
    wds = sorted(float(g["weight_decay"]) for g in opt.param_groups)
    assert wds == [0.0, 0.01, 0.03]


def test_ema_swap_roundtrip_and_dual_best_checkpoints(tmp_path: Path) -> None:
    cfg = _mini_train_cfg(tmp_path)
    grid = FieldGrid(
        x_bins=8, t_bins=16, bpm_points=(BpmPoint(time_beats=0.0, bpm=120.0),)
    )
    model = MaskedFieldModel(cfg.model.to_model_config(), grid)
    ema = _ModelEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update()
    live_before = {k: v.detach().clone() for k, v in model.named_parameters()}
    with ema.apply_to():
        # EMA weight differs from shifted live weight while inside context
        diff = sum(
            float((p - live_before[k]).abs().sum().item())
            for k, p in model.named_parameters()
        )
        assert diff > 0.0
    # Restored exactly on exit
    for k, p in model.named_parameters():
        assert torch.equal(p, live_before[k])

    # weights_only=True checkpoint roundtrip
    ema_path = tmp_path / "ema.pt"
    torch.save({"ema_state": ema.state_dict()}, ema_path)
    reloaded = torch.load(ema_path, map_location="cpu", weights_only=True)
    ema2 = _ModelEMA(model, decay=0.9)
    ema2.load_state_dict(reloaded["ema_state"])
    assert ema2.num_updates == 1

    # Mini training loop with val produces BOTH best.pt and best_blind.pt + survives rotation
    artifacts = RunArtifacts.create(runs_dir=tmp_path, experiment=cfg.run.experiment)
    train_src = SmokeBatchSource(cfg)
    val_batches = [train_src.batch(masked=True)]

    class _FixedVal:
        def describe(self) -> str:
            return "unit-val"

        def windows(self) -> int:
            return 2

        def batches(self) -> object:
            return iter(val_batches)

    train(
        cfg,
        source=train_src,
        artifacts=artifacts,
        data_rev="unit",
        gates_green=True,
        device="cpu",
        val_source=_FixedVal(),  # type: ignore[arg-type]
    )
    best_pt = artifacts.checkpoints / BEST_CHECKPOINT_NAME
    best_blind_pt = artifacts.checkpoints / BEST_BLIND_CHECKPOINT_NAME
    step4_pt = artifacts.checkpoints / "step-0000004.pt"
    assert best_pt.is_file()
    assert best_blind_pt.is_file()
    assert step4_pt.is_file()
    best_raw = torch.load(best_pt, map_location="cpu", weights_only=True)
    blind_raw = torch.load(best_blind_pt, map_location="cpu", weights_only=True)
    step4_raw = torch.load(step4_pt, map_location="cpu", weights_only=True)
    assert best_raw["extra"]["ema"] is True
    assert blind_raw["extra"]["ema"] is True
    assert "ema_state" in step4_raw["extra"]
    assert step4_raw["extra"]["ema_state"]["num_updates"] == 4
