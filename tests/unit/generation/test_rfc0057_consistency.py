"""RFC-0057 训推一致性（Tier 0 推理 + Tier 1 训练原语）契约级单元测试（无 GPU / 无权重）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from beatmorph.core.contracts.phigros import (
    RPE_X_GRID_BINS,
    SUBDIVISIONS_PER_BEAT,
    NoteType,
)
from beatmorph.decoder.events import scorable_lines
from beatmorph.decoder.thinning import ThinningConfig, decode_thinning
from beatmorph.field.grid import FieldGrid
from beatmorph.field.integrate import integrate_cumulative, integrate_grid, relative_error
from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL
from beatmorph.generation.batch import FieldBatch, FieldOutput, SparseFieldTargets
from beatmorph.generation.masks import build_occlusion_batch
from beatmorph.generation.model import MaskedFieldModel, ModelConfig
from beatmorph.generation.rollout_train import (
    ConsistencyTrainConfig,
    apply_noisy_visible_context,
    build_2step_rollout_batch,
    build_df_noisy_prefix_batch,
    transform_train_batch_for_consistency,
)
from beatmorph.generation.sampling import SamplingConfig, sample
from beatmorph.infra.config.schema import (
    DataConfig,
    DataProvenanceConfig,
    ModelSchema,
    OptimConfig,
    TrainConfig,
    validate_config,
)
from beatmorph.infra.e2e import LineFilter, build_song_valid_domain_mask
from tests.unit.generation._builders import TEST_AUDIO_DIM, make_batch, make_counts, make_grid


def _make_model_and_sparse_batch(
    *,
    b_size: int = 2,
    k_lines: int = 3,
    t_bins: int = 16,
    x_bins: int = 16,
    seed: int = 13,
) -> tuple[MaskedFieldModel, FieldBatch]:
    grid = make_grid(t_bins=t_bins, x_bins=x_bins)
    counts_list = [
        make_counts(k=k_lines, grid=grid, events=8, holds=2, seed=seed + idx)
        for idx in range(b_size)
    ]
    counts = torch.cat(counts_list, dim=0)
    occ_list = [build_occlusion_batch(c, ratio=0.5, seed=seed + idx)[0] for idx, c in enumerate(counts_list)]
    occ = torch.cat(occ_list, dim=0)
    tok_occ = occ.reshape(b_size, k_lines, t_bins, -1).any(dim=-1)
    base = make_batch(k=k_lines, grid=grid, counts=counts_list[0], audio_dim=TEST_AUDIO_DIM)
    nz = torch.nonzero(counts > 0, as_tuple=False)
    sc_stride = int(grid.sides) * int(grid.channels)
    event_bkt = nz[:, :3].to(dtype=torch.int32)
    event_cell = (nz[:, 3] * sc_stride + nz[:, 4] * int(grid.channels) + nz[:, 5]).to(
        dtype=torch.int32
    )
    event_val = counts[nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3], nz[:, 4], nz[:, 5]].float()
    st = SparseFieldTargets(
        counts_tok=counts.sum(dim=(3, 4, 5)).to(dtype=torch.int16),
        event_bkt=event_bkt,
        event_cell=event_cell,
        event_val=event_val,
    ).with_precomputed_split_coo(
        token_occlusion=tok_occ,
        valid_domain_mask=torch.ones((b_size, k_lines, t_bins), dtype=torch.bool),
    )
    batch = FieldBatch(
        audio_emb=base.audio_emb.repeat(b_size, 1, 1),
        frame_rate=base.frame_rate,
        line_tracks=base.line_tracks.repeat(b_size, 1, 1, 1),
        line_mask=base.line_mask.repeat(b_size, 1),
        difficulty=base.difficulty.repeat(b_size),
        grid=grid,
        counts=None,
        occlusion=None,
        token_occlusion=tok_occ,
        sparse_targets=st,
    )
    cfg = ModelConfig(
        d_model=16,
        n_heads=2,
        n_layers=2,
        window=4,
        global_period=2,
        k_max=8,
        audio_dim=TEST_AUDIO_DIM,
        dropout=0.0,
        mask_lambda=True,
        stage_routing=True,
        spatial_channel_head=True,
        audio_transients=True,
        occ_cond=True,
        cum_audio_trans=True,
        chord_aux_weight=0.15,
    )
    model = MaskedFieldModel(cfg, grid)
    return model, batch


def test_tier0_chord_logits_valid_domain_and_holdsafe_invariants() -> None:
    """RFC-0057 Tier 0：chord_logits 零开销暴露、valid_domain_mask 置零不破归一化、holdsafe_counts 零孤儿与零泄漏。"""
    model, sparse_b = _make_model_and_sparse_batch(b_size=1, k_lines=3, t_bins=16, x_bins=16, seed=7)
    model.eval()
    vdom = torch.ones((1, 3, 16), dtype=torch.bool)
    vdom[0, 2, :] = False  # 模拟第 2 条表演/不可见线整线无效
    vdom[0, 1, 4:10] = False  # 模拟第 1 条线在 [4, 10) 区间不可见
    infer_batch = FieldBatch(
        audio_emb=sparse_b.audio_emb,
        frame_rate=sparse_b.frame_rate,
        line_tracks=sparse_b.line_tracks,
        line_mask=sparse_b.line_mask,
        difficulty=sparse_b.difficulty,
        grid=sparse_b.grid,
        valid_domain_mask=vdom,
    )

    orig_forward = model.forward_state
    hold_c = int(CHANNEL_INDEX[NoteType.HOLD])

    def _checked_forward(
        b: FieldBatch, st: torch.Tensor, oc: torch.Tensor, *, compute_loss: bool = False
    ) -> FieldOutput:
        # 硬不变量 1：绝不向仍处于遮盖态的位置写入非零值
        assert int(((st != 0) & oc).sum().item()) == 0
        # 硬不变量 2：绝不出现孤儿 HOLD_END（每个已写入 state 的 HOLD_END 必有同线更早的 HOLD 起点）
        he_nz = torch.nonzero(st[..., HOLD_END_CHANNEL] > 0.5, as_tuple=False).tolist()
        for bi, ki, ti, _xi, si in he_nz:
            prior_hs = st[bi, ki, :ti, :, si, hold_c] > 0.5
            assert bool(prior_hs.any().item()), f"检测到孤儿 HOLD_END: {(bi, ki, ti, si)}"
        return orig_forward(b, st, oc, compute_loss=compute_loss)

    model.forward_state = _checked_forward  # type: ignore[method-assign]
    cfg = SamplingConfig.phigros_stage(steps=4, seed=42)
    assert cfg.state_fill == "holdsafe_counts"
    out1 = sample(model, infer_batch, config=cfg)
    out2 = sample(model, infer_batch, config=cfg)
    assert torch.equal(out1.lam, out2.lam)
    assert out1.chord_logits is not None
    assert out2.chord_logits is not None
    assert torch.equal(out1.chord_logits, out2.chord_logits)
    assert tuple(out1.chord_logits.shape) == (1, 16, 4)
    out1.assert_shapes(infer_batch)

    # 无效域内强度必须严格为 0，同时双路积分保持精确一致
    assert float(out1.lam[0, 2].abs().max().item()) == 0.0
    assert float(out1.lam[0, 1, 4:10].abs().max().item()) == 0.0
    assert out1.cum is not None
    a = integrate_grid(out1.lam[0], infer_batch.grid, line_mask=infer_batch.line_mask_bool()[0])
    b = integrate_cumulative(out1.cum[0], line_mask=infer_batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6


def test_tier0_chord_copula_elevates_high_chord_and_respects_low_chord_guard() -> None:
    """RFC-0057 T0-3C：高多押置信时间片破除单线亚泊松天花板，低多押曲严格回落标准亚泊松。"""
    grid = make_grid(t_bins=16, x_bins=RPE_X_GRID_BINS)
    spec = grid.spec(4)
    tap_c = int(CHANNEL_INDEX[NoteType.TAP])
    vols = np.asarray(grid.cell_volumes(), dtype=np.float64)

    # 构造 4 条判定线每线期望 0.35（单线 < 0.5 致独立 sub-Poisson 极少出多押，但舞台总和 = 1.40）
    lam = np.zeros((4, 16, RPE_X_GRID_BINS, 2, 5), dtype=np.float64)
    for t_i in range(2, 14):
        for k_i in range(4):
            lam[k_i, t_i, 20 + k_i * 25, 0, tap_c] = 0.35 / vols[t_i]

    # 高多押概率（p2=0.70, p3=0.25）vs 低多押守卫（p1=0.90, p2=0.05, p3=0.01）
    cp_high = np.tile(np.array([0.02, 0.03, 0.70, 0.25], dtype=np.float64), (16, 1))
    cp_low = np.tile(np.array([0.04, 0.90, 0.05, 0.01], dtype=np.float64), (16, 1))

    cfg_cop = ThinningConfig.phigros_physical(seed=7, chord_copula=True)
    evs_high, st_high = decode_thinning(lam, grid, spec, config=cfg_cop, chord_probs=cp_high)
    evs_low, st_low = decode_thinning(lam, grid, spec, config=cfg_cop, chord_probs=cp_low)

    assert st_high["d2_copula_slices"] == 12.0
    assert st_low["d2_copula_slices"] == 0.0
    assert len(evs_high) > len(evs_low)
    # 确定性复现
    evs_high_2, _ = decode_thinning(lam, grid, spec, config=cfg_cop, chord_probs=cp_high)
    assert evs_high == evs_high_2


def test_tier0_build_song_valid_domain_mask_blocks_invisible_and_zero_speed() -> None:
    """RFC-0057 T0-3A：向量化整曲 valid_domain_mask 精准屏蔽装饰线与负/零透明度时间区间。"""
    from beatmorph.core.contracts.phigros import (
        Beat,
        BpmPoint,
        EventKeyframe,
        EventLayer,
        JudgeLine,
        PhigrosChart,
        PhigrosNote,
        Side,
    )

    line_vis = JudgeLine(
        line_id=0,
        event_layers=[
            EventLayer(
                alpha=[
                    EventKeyframe(start_time=Beat(i=0, n=0, d=1), end_time=Beat(i=2, n=0, d=1), start=255.0, end=255.0),
                    EventKeyframe(start_time=Beat(i=2, n=0, d=1), end_time=Beat(i=4, n=0, d=1), start=0.0, end=0.0),
                ]
            )
        ],
    )
    line_deco = JudgeLine(line_id=1)
    chart = PhigrosChart(
        lines=[line_vis, line_deco],
        notes=[
            PhigrosNote(
                line_id=0, t=0.25, position_x=0.0, side=Side.FRONT, type=NoteType.TAP
            )
        ],
        bpm_points=[BpmPoint(time_beats=0.0, bpm=120.0)],
    )
    grid = FieldGrid(x_bins=16).for_chart(chart, tau_end_s=2.0)
    lf = LineFilter(
        chart=chart,
        allowed_lines=scorable_lines(chart, strict_positive_alpha=True),
        strict_positive_alpha=True,
        kinematic_filter=True,
    )
    mask = build_song_valid_domain_mask(lf, grid, n_lines=2)
    assert mask.shape == (2, grid.t_bins)
    assert not bool(mask[1].any())  # 装饰线全 False
    # line 0 在 [0, 2) 拍 alpha=255 > 0 -> True；在 [2, 4) 拍 alpha=0 -> strict_pos 下全 False
    mid_bin = 2 * SUBDIVISIONS_PER_BEAT
    assert bool(mask[0, :mid_bin].all())
    assert not bool(mask[0, mid_bin:].any())


def test_tier1_consistency_batch_transforms_and_config_validation() -> None:
    """RFC-0057 Tier 1：噪声可见/2步无孤儿展开/DF前缀转换均保持稀疏真值精确且前向可反传。"""
    model, batch = _make_model_and_sparse_batch(b_size=2, k_lines=3, t_bins=16, x_bins=16, seed=19)
    model.train()
    rng = np.random.default_rng(123)

    # 1. Noisy visible context: 仅扰动可见事件，监督真值 sup_coo_cell 逐位不变
    b_nv = apply_noisy_visible_context(batch, x_jitter_std=1.5, vis_drop_prob=0.12, chan_flip_prob=0.05)
    assert b_nv.sparse_targets is not None
    assert batch.sparse_targets is not None
    assert b_nv.sparse_targets.sup_coo_cell is not None
    assert batch.sparse_targets.sup_coo_cell is not None
    assert torch.equal(b_nv.sparse_targets.sup_coo_cell, batch.sparse_targets.sup_coo_cell)
    out_nv = model.forward_train_fast(b_nv)
    assert torch.isfinite(out_nv.loss)

    # 2. 2-step rollout batch: Step-1 屏蔽 HOLD_END（无孤儿终点），且保持 model.training=True
    b_roll = build_2step_rollout_batch(model, batch, rng_py=rng, rate_scale=1.05, temp=0.65)
    assert model.training is True
    assert b_roll.sparse_targets is not None
    assert b_roll.sparse_targets.vis_coo_cell is not None
    if int(b_roll.sparse_targets.vis_coo_cell.numel()) > 0:
        vis_ch = b_roll.sparse_targets.vis_coo_cell % int(batch.grid.channels)
        assert not bool((vis_ch == HOLD_END_CHANNEL).any().item())
    out_roll = model.forward_train_fast(b_roll)
    assert torch.isfinite(out_roll.loss)
    out_roll.loss.backward()

    # 3. Diffusion-Forcing noisy causal prefix batch
    b_df = build_df_noisy_prefix_batch(batch, rng_py=rng)
    tok_occ_df = b_df.verified_token_occlusion()
    assert tok_occ_df is not None
    assert not bool(tok_occ_df[:, :, 0].any().item())  # 前缀起点必可见
    out_df = model.forward_train_fast(b_df)
    assert torch.isfinite(out_df.loss)

    # 4. Dispatcher & config validation
    cfg_c = ConsistencyTrainConfig(rollout_prob=0.25, noisy_vis_prob=0.25, df_prefix_prob=0.15)
    assert cfg_c.enabled
    _, branch = transform_train_batch_for_consistency(model, batch, cfg_c, rng_py=rng)
    assert branch in {"rollout", "df_prefix", "noisy_vis", "clean"}

    with pytest.raises(ValueError, match=r"不得超过 1\.0"):
        ConsistencyTrainConfig(rollout_prob=0.5, noisy_vis_prob=0.4, df_prefix_prob=0.2)

    bad_cfg = TrainConfig(
        model=ModelSchema(k_max=8),
        data=DataConfig(
            source="synthetic",
            k_max=8,
            max_samples=4,
            provenance=DataProvenanceConfig(
                source="test",
                query="test",
                fetched_at="2026-12-17T00:00:00Z",
                purpose="train",
                script="test",
                script_version="1",
            ),
        ),
        optim=OptimConfig(
            consistency_rollout_prob=0.6,
            consistency_noisy_vis_prob=0.5,
        ),
    )
    problems = validate_config(bad_cfg)
    assert any("consistency" in msg for msg in problems)


def test_optim_freeze_prefixes_schema_and_train_loop(tmp_path: Path) -> None:
    """`optim.freeze_prefixes` 支持 YAML 往返、校验非法输入，并在 `init_from` 续训中精准冻结目标张量。"""
    from beatmorph.infra.artifacts import RunArtifacts
    from beatmorph.infra.checkpoint import save_checkpoint
    from beatmorph.infra.config.loading import config_from_mapping
    from beatmorph.infra.config.schema import config_to_dict
    from beatmorph.infra.smoke import SmokeBatchSource
    from beatmorph.infra.train_loop import train

    init_ckpt = tmp_path / "init.pt"
    cfg = TrainConfig(
        model=ModelSchema(d_model=32, n_heads=2, n_layers=2, window=8, k_max=4),
        data=DataConfig(
            source="synthetic",
            k_max=4,
            t_window=16,
            x_bins=16,
            max_samples=4,
            provenance=DataProvenanceConfig(
                source="test",
                query="test",
                fetched_at="2026-12-17T00:00:00Z",
                purpose="train",
                script="test",
                script_version="1",
            ),
        ),
        optim=OptimConfig(
            lr=1e-2,
            ema_decay=0.99,
            batch_size=2,
            max_steps=2,
            val_every=0,
            precision="fp32",
            freeze_prefixes=("layers.1.",),
        ),
    )
    cfg.run.runs_dir = str(tmp_path)
    cfg.run.purpose = "smoke"
    cfg.run.save_every = 2
    cfg.run.init_from = str(init_ckpt)
    cfg.gates.required = False

    reloaded = config_from_mapping(config_to_dict(cfg))
    assert reloaded.optim.freeze_prefixes == ("layers.1.",)

    bad_cfg = TrainConfig(
        model=cfg.model,
        data=cfg.data,
        optim=OptimConfig(freeze_prefixes=("",)),
    )
    assert any("freeze_prefixes" in msg for msg in validate_config(bad_cfg))

    bad_conflict = TrainConfig(
        model=cfg.model,
        data=cfg.data,
        optim=OptimConfig(train_head_only=True, freeze_prefixes=("layers.1.",)),
    )
    assert any("freeze_prefixes" in msg for msg in validate_config(bad_conflict))

    init_model = MaskedFieldModel(
        reloaded.model.to_model_config(),
        FieldGrid(x_bins=16, t_bins=16),
    )
    before_l1 = {
        k: v.detach().clone()
        for k, v in init_model.state_dict().items()
        if k.startswith("layers.1.")
    }
    before_head = {
        k: v.detach().clone()
        for k, v in init_model.state_dict().items()
        if k.startswith("head.")
    }
    assert before_l1
    save_checkpoint(
        init_ckpt,
        model=init_model,
        optimizer=None,
        step=0,
        cfg=reloaded,
        data_rev="test",
        git_rev="test",
        gates_green=True,
    )

    artifacts = RunArtifacts.create(runs_dir=tmp_path, experiment="freeze_test")
    source = SmokeBatchSource(reloaded)
    train(
        reloaded,
        source=source,
        artifacts=artifacts,
        data_rev="test",
        gates_green=True,
        device="cpu",
    )
    after = torch.load(
        artifacts.checkpoints / "step-0000002.pt", map_location="cpu", weights_only=True
    )["model_state"]
    for name, orig in before_l1.items():
        assert torch.equal(after[name], orig), f"frozen param drifted: {name}"
    assert any(not torch.equal(after[k], before_head[k]) for k in before_head)


def test_optim_l2sp_anchor_and_v2_yaml(tmp_path: Path) -> None:
    """RFC-0057 v2 非对称 L2-SP 锚定与分层差异学习率契约测试 + 生产 YAML 校验。"""
    from beatmorph.infra.config.loading import config_from_mapping, load_config
    from beatmorph.infra.config.schema import config_to_dict
    from beatmorph.infra.train_loop import _build_optimizer, _L2SPAnchor

    # 1. 生产 C6-v2 YAML 必须完整通过结构与取值校验
    v2_cfg = load_config(
        config_name="phigros_masked_5800_rfc0057_v2_amd",
        directory=Path(__file__).resolve().parents[3] / "configs",
    )
    assert v2_cfg.optim.anchor_high_prefixes == (
        "layers.3.",
        "layers.4.",
        "layers.5.",
        "occ_cond_",
    )
    assert v2_cfg.optim.anchor_high_lr_scale == pytest.approx(0.30)
    assert v2_cfg.optim.anchor_high_l2_weight == pytest.approx(6.0)
    assert v2_cfg.optim.anchor_l2_weight == pytest.approx(0.4)

    # 2. 分层差异学习率与解耦 L2-SP 向 W_0 精确弹性收缩
    cfg = TrainConfig(
        model=ModelSchema(d_model=32, n_heads=2, n_layers=2, window=8, k_max=4),
        data=DataConfig(
            source="synthetic",
            k_max=4,
            t_window=16,
            x_bins=16,
            max_samples=4,
            provenance=DataProvenanceConfig(
                source="test",
                query="test",
                fetched_at="2026-12-17T00:00:00Z",
                purpose="train",
                script="test",
                script_version="1",
            ),
        ),
        optim=OptimConfig(
            lr=1e-2,
            weight_decay=0.01,
            decouple_norm_wd=True,
            anchor_l2_weight=1.0,
            anchor_high_prefixes=("layers.1.",),
            anchor_high_l2_weight=10.0,
            anchor_high_lr_scale=0.25,
        ),
    )
    reloaded = config_from_mapping(config_to_dict(cfg))
    model = MaskedFieldModel(
        reloaded.model.to_model_config(),
        FieldGrid(x_bins=16, t_bins=16),
    )
    opt = _build_optimizer(model, reloaded)
    lr_scales = {float(g.get("lr_scale", 1.0)) for g in opt.param_groups}
    assert lr_scales == {0.25, 1.0}
    # 高锚定组 weight_decay 应置零（由 L2-SP 负责拉向 W_0）
    assert all(
        float(g["weight_decay"]) == 0.0
        for g in opt.param_groups
        if float(g.get("lr_scale", 1.0)) == 0.25
    )

    w0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    anchor = _L2SPAnchor(
        model,
        anchor_state=w0,
        base_weight=1.0,
        high_prefixes=("layers.1.",),
        high_weight=10.0,
        high_lr_scale=0.25,
    )
    assert anchor.active
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    dist_before_hi = sum(
        float((p.detach() - w0[n]).norm())
        for n, p in model.named_parameters()
        if n.startswith("layers.1.")
    )
    dist_before_lo = sum(
        float((p.detach() - w0[n]).norm())
        for n, p in model.named_parameters()
        if n.startswith("head.")
    )
    anchor.step(current_lr=0.1)
    dist_after_hi = sum(
        float((p.detach() - w0[n]).norm())
        for n, p in model.named_parameters()
        if n.startswith("layers.1.")
    )
    dist_after_lo = sum(
        float((p.detach() - w0[n]).norm())
        for n, p in model.named_parameters()
        if n.startswith("head.")
    )
    # high 组 alpha = 0.1 * 0.25 * 10 = 0.25 → 距离精确缩为 0.75×；base 组 alpha = 0.1 → 0.90×
    assert dist_after_hi == pytest.approx(dist_before_hi * 0.75, rel=1e-4)
    assert dist_after_lo == pytest.approx(dist_before_lo * 0.90, rel=1e-4)
    assert tmp_path.is_dir()
