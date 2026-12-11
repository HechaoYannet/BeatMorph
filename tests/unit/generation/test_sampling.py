"""M6：迭代并行解码（`steps >= 2` 契约、schedule 单调性、三种置信度定义）。

默认 CI，无权重 / 无 GPU。采样是**推理路径**：不得建图（no_grad）、不得有隐式随机数。
"""

from __future__ import annotations

import itertools

import pytest
import torch

from beatmorph.core.contracts.phigros import SUBDIVISIONS_PER_BEAT
from beatmorph.generation.masks import build_occlusion_batch
from beatmorph.generation.model import MaskedFieldModel, ModelConfig
from beatmorph.generation.sampling import (
    DEFAULT_STEPS,
    MIN_STEPS,
    SamplingConfig,
    _token_counts_fill,
    assert_schedule_monotone,
    confidence_map,
    expected_counts,
    local_contrast,
    reveal_schedule,
    sample,
)
from tests.unit.generation._builders import TEST_AUDIO_DIM, make_batch, make_counts, make_grid

T_BINS = SUBDIVISIONS_PER_BEAT // 4
X_BINS = 8
K_LINES = 2
MODEL_CONFIG = ModelConfig(
    d_model=16,
    n_heads=2,
    n_layers=2,
    window=2,
    global_period=2,
    k_max=8,
    audio_dim=TEST_AUDIO_DIM,
    dropout=0.1,
)


def _setup(*, ratio: float = 0.5, events: int = 5, holds: int = 1):
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    counts = make_counts(k=K_LINES, grid=grid, events=events, holds=holds, seed=6)
    occlusion, _ = build_occlusion_batch(counts, ratio=ratio, seed=6)
    batch = make_batch(
        k=K_LINES,
        grid=grid,
        counts=counts,
        occlusion=occlusion,
        audio_dim=TEST_AUDIO_DIM,
    )
    model = MaskedFieldModel(MODEL_CONFIG, grid).eval()
    return model, batch


# ══════════════════════════════════════════════════════════════
# 契约 1：steps >= 2（一步到位不可行）
# ══════════════════════════════════════════════════════════════


@pytest.mark.parametrize("steps", [1, 0, -3])
def test_steps_below_two_are_rejected(steps: int) -> None:
    """MaskGIT 原文：一次推断全部与训练分布不一致 —— 因此 steps < 2 必须被拒绝。"""
    with pytest.raises(ValueError, match="steps"):
        SamplingConfig(steps=steps)
    with pytest.raises(ValueError, match="steps"):
        reveal_schedule(steps)


def test_min_steps_and_default_steps_are_sane() -> None:
    """最小步数为 2；默认步数取 MaskGIT 的 8 步参照。"""
    assert MIN_STEPS == 2
    assert DEFAULT_STEPS >= MIN_STEPS
    assert SamplingConfig().steps == DEFAULT_STEPS


# ══════════════════════════════════════════════════════════════
# 契约 2：schedule 单调不减且末项为 1
# ══════════════════════════════════════════════════════════════


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
@pytest.mark.parametrize("steps", [2, 3, 8])
def test_reveal_schedule_is_monotone_and_complete(schedule: str, steps: int) -> None:
    """保留比例 gamma(t/T) 必须单调不减且最后一步揭开全部（终止条件）。"""
    fractions = reveal_schedule(steps, schedule)  # type: ignore[arg-type]
    assert len(fractions) == steps
    assert fractions[-1] == 1.0
    assert all(later >= earlier for earlier, later in itertools.pairwise(fractions))
    assert all(0.0 < value <= 1.0 for value in fractions)
    assert_schedule_monotone(fractions)


def test_schedule_guard_catches_a_decreasing_schedule() -> None:
    """门禁自检：非单调 / 末尾不为 1 的 schedule 必须被抓到。"""
    with pytest.raises(AssertionError, match="单调"):
        assert_schedule_monotone((0.5, 0.2, 1.0))
    with pytest.raises(AssertionError, match="末项"):
        assert_schedule_monotone((0.5, 0.9))
    with pytest.raises(AssertionError, match="不得为空"):
        assert_schedule_monotone(())


# ══════════════════════════════════════════════════════════════
# 采样主流程
# ══════════════════════════════════════════════════════════════


def test_sample_returns_a_complete_field_with_diagnostics() -> None:
    """采样结束后全部格子都已「未遮盖」，diagnostics 必须带步数与逐步揭开比例。"""
    model, batch = _setup()
    result = sample(model, batch, config=SamplingConfig(steps=3, confidence="event_count"))
    assert tuple(result.lam.shape) == batch.batch_field_shape()
    assert bool(torch.isfinite(result.lam).all())
    assert float(result.lam.min()) >= 0.0
    steps = result.diagnostics["steps"]
    assert int(steps.item()) == 3
    revealed = result.diagnostics["revealed_fraction"].tolist()
    assert len(revealed) == 3
    assert revealed[-1] == pytest.approx(1.0)
    assert all(later >= earlier for earlier, later in itertools.pairwise(revealed))
    assert result.cell_prob is not None
    assert result.cum is not None


def test_sample_is_deterministic() -> None:
    """同一模型 / 同一输入两次采样必须逐元素相等（无隐式随机数）。"""
    model, batch = _setup()
    config = SamplingConfig(steps=4, confidence="peak_salience")
    first = sample(model, batch, config=config)
    second = sample(model, batch, config=config)
    assert torch.equal(first.lam, second.lam)
    assert (
        first.diagnostics["revealed_fraction"].tolist()
        == second.diagnostics["revealed_fraction"].tolist()
    )


def test_sample_does_not_build_a_graph() -> None:
    """采样是推理路径：输出不得带梯度（内部必须 no_grad）。"""
    model, batch = _setup()
    result = sample(model, batch, config=SamplingConfig(steps=2))
    assert not result.lam.requires_grad


@pytest.mark.parametrize("confidence", ["event_count", "peak_salience", "variance"])
def test_three_confidence_definitions_all_run(confidence: str) -> None:
    """plan 04 §4.4 的三种连续场置信度候选必须全部可跑（选择属消融，未定）。"""
    model, batch = _setup()
    config = SamplingConfig(steps=3, confidence=confidence)  # type: ignore[arg-type]
    result = sample(model, batch, config=config)
    assert tuple(result.lam.shape) == batch.batch_field_shape()
    code = int(result.diagnostics["confidence"].item())
    assert code == {"event_count": 0, "peak_salience": 1, "variance": 2}[confidence]


def test_variance_confidence_requires_at_least_two_forwards() -> None:
    """方差置信度至少两次前向，否则方差恒为 0。"""
    with pytest.raises(ValueError, match="variance"):
        SamplingConfig(steps=3, confidence="variance", variance_samples=1)


def test_state_fill_modes_both_work() -> None:
    """被保留位置的两种写入方式（binary / lambda）都必须可跑。"""
    model, batch = _setup()
    for fill in ("binary", "lambda"):
        result = sample(
            model,
            batch,
            config=SamplingConfig(steps=3, state_fill=fill),  # type: ignore[arg-type]
        )
        assert bool(torch.isfinite(result.lam).all())


def test_more_steps_are_allowed() -> None:
    """步数是消融维度：更多步必须仍然收敛到全部揭开。"""
    model, batch = _setup()
    result = sample(model, batch, config=SamplingConfig(steps=DEFAULT_STEPS))
    assert result.diagnostics["revealed_fraction"][-1].item() == pytest.approx(1.0)


# ══════════════════════════════════════════════════════════════
# 置信度与基础量
# ══════════════════════════════════════════════════════════════


def test_expected_counts_uses_the_grid_measure() -> None:
    """事件级置信度 = lambda * dV_j（dV 必须来自 plan 03 的网格，不得另算）。"""
    model, batch = _setup()
    out = model.forward_state(batch, batch.observed_counts(), batch.occlusion_bool())
    counts = expected_counts(out, batch)
    volumes = torch.as_tensor(batch.grid.cell_volumes(), dtype=out.lam.dtype).reshape(
        1,
        1,
        -1,
        1,
        1,
        1,
    )
    assert torch.allclose(counts, out.lam * volumes, atol=1e-6)


def test_local_contrast_highlights_peaks() -> None:
    """峰值显著性：孤立峰处为正，平坦处为 0；window = 0 时恒为 0。"""
    values = torch.zeros(1, 1, 5, 5, 1, 1)
    values[0, 0, 2, 2, 0, 0] = 3.0
    contrast = local_contrast(values, window=1)
    assert float(contrast[0, 0, 2, 2, 0, 0]) > 0.0
    assert float(contrast[0, 0, 0, 0, 0, 0]) <= 0.0
    assert float(local_contrast(values, window=0).abs().sum()) == 0.0


def test_confidence_map_variance_needs_the_variance_tensor() -> None:
    """方差口径缺少方差张量时必须显式报错（不得静默退化为其它口径）。"""
    model, batch = _setup()
    out = model.forward_state(batch, batch.observed_counts(), batch.occlusion_bool())
    with pytest.raises(ValueError, match="variance"):
        confidence_map(out, batch, SamplingConfig(steps=2, confidence="variance"))
    provided = confidence_map(
        out,
        batch,
        SamplingConfig(steps=2, confidence="variance"),
        variance=torch.zeros_like(out.lam),
    )
    assert torch.equal(provided, torch.zeros_like(out.lam))


def test_token_counts_fill_preserves_diffuse_spatial_events_and_commits_on_reveal() -> None:
    """RFC-0047：单格 < 0.5 但 token 总期望 >= 0.5 时不得清零，且 mask_lambda=True 揭示期提交输出一致。"""
    from beatmorph.field.integrate import integrate_cumulative, integrate_grid, relative_error

    # 单格期望全部 <= 0.11（远低于 0.5），但整 token 和 = 1.15 -> 必须回填恰好 1 个事件到最大期望格
    ec = torch.zeros(1, K_LINES, T_BINS, X_BINS, 2, 5, dtype=torch.float32)
    ec[0, 0, 2, :, 0, 0] = 0.055  # 8 * 0.055 = 0.44
    ec[0, 0, 2, :, 1, 0] = 0.08875  # + 8 * 0.08875 = 0.71 -> sum = 1.15
    ec[0, 0, 2, 5, 1, 0] = 0.11  # 明确唯一最大值（sum = 1.17125）
    filled = _token_counts_fill(ec)
    assert float(filled.sum().item()) == 1.0
    assert float(filled[0, 0, 2, 5, 1, 0].item()) == 1.0

    # mask_lambda=True + reveal_granularity="token"：揭示期提交保留非零概率与双路积分恒等
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    counts = make_counts(k=K_LINES, grid=grid, events=5, holds=1, seed=6)
    occ, _ = build_occlusion_batch(counts, ratio=0.5, seed=6)
    batch = make_batch(k=K_LINES, grid=grid, counts=counts, occlusion=occ, audio_dim=TEST_AUDIO_DIM)
    cfg_mask = ModelConfig(
        d_model=16,
        n_heads=2,
        n_layers=2,
        window=2,
        global_period=2,
        k_max=8,
        audio_dim=TEST_AUDIO_DIM,
        dropout=0.0,
        mask_lambda=True,
    )
    model = MaskedFieldModel(cfg_mask, grid).eval()
    result = sample(model, batch, config=SamplingConfig(steps=3, state_fill="counts"))
    assert result.cell_prob is not None
    assert result.cum is not None
    prob_sums = result.cell_prob.sum(dim=(3, 4, 5))
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-6)
    a = integrate_grid(result.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b = integrate_cumulative(result.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6
    assert float(result.diagnostics["final_state_sparsity"].item()) > 0.90
    assert float(result.diagnostics["final_state_sparsity"].item()) > 0.90


def test_rfc0050_nms_counts_fill_and_composite_exemption() -> None:
    """RFC-0050 R3：真尺寸网格下 _token_counts_fill 与 _stage_counts_fill 实施硬核 NMS 并豁免复合叠键。"""
    from beatmorph.core.contracts.phigros import RPE_X_GRID_BINS, NoteType
    from beatmorph.field.target import CHANNEL_INDEX
    from beatmorph.generation.sampling import _stage_counts_fill, _token_counts_fill

    tap_c = int(CHANNEL_INDEX[NoteType.TAP])
    drag_c = int(CHANNEL_INDEX[NoteType.DRAG])
    ec = torch.zeros(1, 2, 4, RPE_X_GRID_BINS, 2, 5, dtype=torch.float32)
    # 同侧相邻两 Tap 峰（距离=2 桶 < 硬核排斥），外加同格 Drag 复合伴侣与远处合法第 2 峰
    ec[0, 0, 1, 40, 0, tap_c] = 1.00
    ec[0, 0, 1, 42, 0, tap_c] = 0.80
    ec[0, 0, 1, 40, 0, drag_c] = 0.70
    ec[0, 0, 1, 80, 0, tap_c] = 0.60
    filled_tok = _token_counts_fill(ec)
    assert float(filled_tok[0, 0, 1, 40, 0, tap_c].item()) == 1.0
    assert float(filled_tok[0, 0, 1, 42, 0, tap_c].item()) == 0.0
    assert float(filled_tok[0, 0, 1, 40, 0, drag_c].item()) == 1.0
    assert float(filled_tok[0, 0, 1, 80, 0, tap_c].item()) == 1.0

    # 跨两线分散：各线 sum < 0.5 但舞台总期望 = 0.90 -> 仅 _stage_counts_fill 保守回填 1 枚到有效线
    ec_split = torch.zeros_like(ec)
    ec_split[0, 0, 2, 64, 0, tap_c] = 0.46
    ec_split[0, 1, 2, 64, 0, tap_c] = 0.44
    line_mask = torch.tensor([[True, False]])
    filled_stage = _stage_counts_fill(ec_split, line_mask=line_mask)
    assert float(filled_stage.sum().item()) == 0.0  # line 1 被 padding 屏蔽后总和=0.46 < 0.5
    line_mask_both = torch.tensor([[True, True]])
    filled_stage_both = _stage_counts_fill(ec_split, line_mask=line_mask_both)
    assert float(filled_stage_both.sum().item()) == 1.0
    assert float(filled_stage_both[0, 0, 2, 64, 0, tap_c].item()) == 1.0


def test_rfc0050_phigros_stage_sampling_is_deterministic_and_invariant_safe() -> None:
    """RFC-0050 R3：SamplingConfig.phigros_stage 严守训练遮盖/可见不变量且与双路积分一致。"""
    from beatmorph.field.integrate import integrate_cumulative, integrate_grid, relative_error

    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    counts = make_counts(k=K_LINES, grid=grid, events=6, holds=1, seed=11)
    occ, _ = build_occlusion_batch(counts, ratio=0.5, seed=11)
    batch = make_batch(k=K_LINES, grid=grid, counts=counts, occlusion=occ, audio_dim=TEST_AUDIO_DIM)
    cfg_mask = ModelConfig(
        d_model=16,
        n_heads=2,
        n_layers=2,
        window=2,
        global_period=2,
        k_max=8,
        audio_dim=TEST_AUDIO_DIM,
        dropout=0.0,
        mask_lambda=True,
        stage_routing=True,
    )
    model = MaskedFieldModel(cfg_mask, grid).eval()
    from beatmorph.generation.batch import FieldBatch, FieldOutput

    orig_forward = model.forward_state

    def _checked_forward(
        b: FieldBatch, st: torch.Tensor, oc: torch.Tensor, *, compute_loss: bool = False
    ) -> FieldOutput:
        assert int(((st != 0) & oc).sum().item()) == 0
        assert bool(oc.any())
        return orig_forward(b, st, oc, compute_loss=compute_loss)

    model.forward_state = _checked_forward  # type: ignore[method-assign]
    cfg_s = SamplingConfig.phigros_stage(steps=4)
    first = sample(model, batch, config=cfg_s)
    second = sample(model, batch, config=cfg_s)
    assert torch.equal(first.lam, second.lam)
    assert first.cum is not None
    assert first.cell_prob is not None
    revealed = first.diagnostics["revealed_fraction"].tolist()
    assert len(revealed) == 4
    assert revealed[-1] == pytest.approx(1.0)
    assert all(later >= earlier for earlier, later in itertools.pairwise(revealed))
    a = integrate_grid(first.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b = integrate_cumulative(first.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6


def test_marginal_counts_fill_preserves_minority_channel_proportions_and_nms() -> None:
    """边缘比例空间峰值回填保留少数类比例、空间锚定到峰值、严格可复现且执行复合豁免 NMS。"""
    from beatmorph.core.contracts.phigros import RPE_X_GRID_BINS, NoteType
    from beatmorph.field.target import CHANNEL_INDEX
    from beatmorph.generation.sampling import (
        _marginal_stage_counts_fill,
        _stage_counts_fill,
    )

    tap_c = int(CHANNEL_INDEX[NoteType.TAP])
    flick_c = int(CHANNEL_INDEX[NoteType.FLICK])
    t_slices = 64
    ec = torch.zeros(1, 1, t_slices, RPE_X_GRID_BINS, 1, 5, dtype=torch.float32)
    ec[0, 0, :, 40, 0, tap_c] = 0.75
    ec[0, 0, :, 90, 0, flick_c] = 0.25

    argmax_filled = _stage_counts_fill(ec)
    assert int(argmax_filled[..., tap_c].sum().item()) == t_slices
    assert int(argmax_filled[..., flick_c].sum().item()) == 0

    gen_a = torch.Generator(device=ec.device).manual_seed(12345)
    gen_b = torch.Generator(device=ec.device).manual_seed(12345)
    marg_a = _marginal_stage_counts_fill(ec, generator=gen_a)
    marg_b = _marginal_stage_counts_fill(ec, generator=gen_b)
    assert torch.equal(marg_a, marg_b)

    n_tap = int(marg_a[..., tap_c].sum().item())
    n_flick = int(marg_a[..., flick_c].sum().item())
    assert 8 <= n_flick <= 26
    assert n_tap + n_flick == int(marg_a.sum().item())
    assert int(marg_a[0, 0, :, 40, 0, tap_c].sum().item()) == n_tap
    assert int(marg_a[0, 0, :, 90, 0, flick_c].sum().item()) == n_flick

    # 2 事件切片：近邻 Tap (40 vs 42) 必须被 NMS 抑制，但同格复合 Flick (40) 必须被豁免
    ec_nms = torch.zeros(1, 1, 1, RPE_X_GRID_BINS, 1, 5, dtype=torch.float32)
    ec_nms[0, 0, 0, 40, 0, tap_c] = 1.00
    ec_nms[0, 0, 0, 42, 0, tap_c] = 0.20
    ec_nms[0, 0, 0, 40, 0, flick_c] = 0.80
    gen_nms = torch.Generator(device=ec_nms.device).manual_seed(99)
    filled_nms = _marginal_stage_counts_fill(ec_nms, generator=gen_nms)
    assert float(filled_nms[0, 0, 0, 42, 0, tap_c].item()) == 0.0
    if float(filled_nms.sum().item()) >= 2.0:
        assert float(filled_nms[0, 0, 0, 40, 0, tap_c].item()) == 1.0
        assert float(filled_nms[0, 0, 0, 40, 0, flick_c].item()) == 1.0


def test_onset_logit_bias_conserves_total_onset_mass_and_dual_integration() -> None:
    """起手通道对数几率偏置保持起手总期望计数与 HOLD_END 守恒，且全链路满足确定性与 M3 积分一致。"""
    from beatmorph.core.contracts.phigros import NoteType
    from beatmorph.field.integrate import integrate_cumulative, integrate_grid, relative_error
    from beatmorph.field.target import CHANNEL_INDEX, HOLD_END_CHANNEL
    from beatmorph.generation.sampling import _apply_onset_logit_bias

    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    counts = make_counts(k=K_LINES, grid=grid, events=6, holds=1, seed=17)
    occ, _ = build_occlusion_batch(counts, ratio=0.5, seed=17)
    batch = make_batch(k=K_LINES, grid=grid, counts=counts, occlusion=occ, audio_dim=TEST_AUDIO_DIM)
    cfg_mask = ModelConfig(
        d_model=16,
        n_heads=2,
        n_layers=2,
        window=2,
        global_period=2,
        k_max=8,
        audio_dim=TEST_AUDIO_DIM,
        dropout=0.0,
        mask_lambda=True,
        stage_routing=True,
    )
    model = MaskedFieldModel(cfg_mask, grid).eval()
    raw_out = model.forward_state(batch, batch.observed_counts(), occ)
    tilted = _apply_onset_logit_bias(raw_out, (0.0, 0.0, 0.0, 0.5))

    onset_idx = [
        int(CHANNEL_INDEX[NoteType.TAP]),
        int(CHANNEL_INDEX[NoteType.DRAG]),
        int(CHANNEL_INDEX[NoteType.HOLD]),
        int(CHANNEL_INDEX[NoteType.FLICK]),
    ]
    he_idx = int(HOLD_END_CHANNEL)
    flick_idx = int(CHANNEL_INDEX[NoteType.FLICK])

    raw_onset_mass = raw_out.lam[..., onset_idx].sum(dim=(3, 4, 5))
    tilted_onset_mass = tilted.lam[..., onset_idx].sum(dim=(3, 4, 5))
    assert torch.allclose(raw_onset_mass, tilted_onset_mass, atol=1e-6)
    assert torch.allclose(raw_out.lam[..., he_idx], tilted.lam[..., he_idx], atol=1e-6)
    assert float(tilted.lam[..., flick_idx].sum().item()) > float(
        raw_out.lam[..., flick_idx].sum().item()
    )

    cfg_tilted = SamplingConfig.phigros_stage(
        steps=4, seed=7, onset_logit_bias=(0.0, 0.0, 0.0, 0.5)
    )
    first = sample(model, batch, config=cfg_tilted)
    second = sample(model, batch, config=cfg_tilted)
    assert torch.equal(first.lam, second.lam)
    assert first.cum is not None
    assert first.cell_prob is not None
    a = integrate_grid(first.lam[0], batch.grid, line_mask=batch.line_mask_bool()[0])
    b = integrate_cumulative(first.cum[0], line_mask=batch.line_mask_bool()[0])
    assert float(relative_error(a, b).max().item()) < 1e-6
    with pytest.raises(ValueError, match="onset_logit_bias"):
        SamplingConfig.phigros_stage(steps=4, onset_logit_bias=(0.0, 0.0, 0.0, float("nan")))
