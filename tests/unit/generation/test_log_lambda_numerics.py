"""事件项的**对数域实现**：同值、同梯度、下溢时不再产生非有限梯度（plan 07 §9-84）。

为什么需要这组护栏：T=768 的长跑在第 57.4k 步起梯度从 1e3 涨到 1e19 再到 inf/nan，
而**前向 loss 全程正常**（`-n·log λ` 只按对数变大）——失效只出现在反向的 `1/λ` 上。
对数域实现把 `log λ` 直接从 logits 算出来（`log_softmax` + `log_softplus`），
于是：① λ 正常处与旧式同值同梯度；② λ 下溢处旧式 inf/nan、新式有限且仍有正确方向；
③ 结构零格（掩码）仍给出 +Inf 的契约行为。三条各有一个测试。
"""

from __future__ import annotations

import torch
from torch import Tensor

from beatmorph.field.integrate import log_softplus_lambda
from beatmorph.generation.losses import event_term, masked_poisson_loss
from beatmorph.generation.model import MaskedFieldModel, ModelConfig
from tests.unit.generation._builders import TEST_AUDIO_DIM, make_batch, make_grid

T_BINS = 12
X_BINS = 4
K_LINES = 3


def _config(**overrides: object) -> ModelConfig:
    base: dict[str, object] = {
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 2,
        "global_period": 2,
        "k_max": 4,
        "audio_dim": TEST_AUDIO_DIM,
    }
    base.update(overrides)
    return ModelConfig(**base)  # type: ignore[arg-type]


def _setup(*, cum_bias: float = 0.0, seed: int = 0):
    """小模型 + 遮盖批（一半事件被遮盖 ⇒ 走 masked 分支，r 落在 (0, 1) 内）。"""
    grid = make_grid(t_bins=T_BINS, x_bins=X_BINS)
    batch = make_batch(k=K_LINES, grid=grid, events=8, holds=0, seed=seed)
    assert batch.counts is not None
    counts = batch.counts
    occluded = torch.zeros_like(counts, dtype=torch.bool)
    even = torch.arange(grid.t_bins) % 2 == 0
    occluded[:, :, even] = counts[:, :, even] > 0
    batch = batch.replace_occlusion(occluded) if hasattr(batch, "replace_occlusion") else batch
    from dataclasses import replace as _replace

    batch = _replace(batch, occlusion=occluded)
    torch.manual_seed(seed)
    model = MaskedFieldModel(_config(), grid)
    if cum_bias:
        with torch.no_grad():
            model.head.cum_head.bias.fill_(float(cum_bias))
    model.eval()
    return model, batch


def _run(
    model: MaskedFieldModel, batch, *, use_log_domain: bool
) -> tuple[float, dict[str, Tensor]]:
    """跑一遍前向 + 反传，返回 (loss, 参数梯度)。**每次独立前向**（eval 模式下逐位一致）。"""
    from dataclasses import replace

    out = model(batch)
    if not use_log_domain:
        out = replace(out, log_lam=None)
    loss = masked_poisson_loss(out, batch, reduction="per_event")
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }
    return float(loss.detach()), grads


def test_log_softplus_matches_the_double_precision_reference() -> None:
    """`log_softplus_lambda` 在极端负值上仍等于 fp64 参考值（含 raw = -200）。"""
    raw = torch.tensor([-200.0, -80.0, -20.0, -19.999, 0.0, 5.0, 50.0], requires_grad=True)
    reference = torch.log(torch.nn.functional.softplus(raw.detach().double())).float()
    value = log_softplus_lambda(raw)
    assert torch.isfinite(value).all()
    assert torch.allclose(value.detach(), reference, rtol=1e-5, atol=1e-5)
    value.sum().backward()
    assert torch.isfinite(raw.grad).all(), "下溢区间的反向不得出现 0/0"


def test_masked_loss_value_and_gradient_match_the_legacy_path() -> None:
    """健康区：对数域与旧式 `log(λ)` 的 loss 与**全部参数梯度**一致。"""
    model, batch = _setup()
    out = model(batch)
    assert out.log_lam is not None
    new_loss, new_grads = _run(model, batch, use_log_domain=True)
    old_loss, old_grads = _run(model, batch, use_log_domain=False)
    assert abs(new_loss - old_loss) <= 1e-4 * max(abs(old_loss), 1.0)
    assert set(new_grads) == set(old_grads)
    for name, value in new_grads.items():
        assert torch.allclose(value, old_grads[name], rtol=1e-3, atol=1e-6), name


def test_underflowed_delta_keeps_the_new_path_finite() -> None:
    """ΔΛ 下溢（softplus 到次正规/0）时：旧式 inf/NaN，对数域有限且梯度有限。"""
    model, batch = _setup(cum_bias=-100.0)
    out = model(batch)
    assert torch.isfinite(out.log_lam).all()
    new_loss, new_grads = _run(model, batch, use_log_domain=True)
    assert new_loss > 0.0
    assert new_loss < float("inf")
    assert all(torch.isfinite(g).all() for g in new_grads.values()), "对数域梯度必须全有限"
    old_loss, old_grads = _run(model, batch, use_log_domain=False)
    broken = (not (old_loss < float("inf"))) or any(
        not torch.isfinite(g).all() for g in old_grads.values()
    )
    assert broken, "旧式在这个状态下本来就该是 inf/NaN——否则本测试没造出目标条件"


def test_structural_zero_still_gives_positive_infinity() -> None:
    """契约不变：**结构零格**（掩码）上有事件时，事件项仍是 +Inf。"""
    lam = torch.ones(1, 1, 2, 1, 1, 1)
    log_lam = torch.full_like(lam, -2.0)
    log_lam[0, 0, 0, 0, 0, 0] = float("-inf")
    counts = torch.zeros_like(lam)
    counts[0, 0, 0, 0, 0, 0] = 1.0
    supervised = torch.ones_like(lam)
    value = event_term(counts, lam, supervised, log_lam=log_lam)
    assert bool(torch.isinf(value).all())
    assert float(value.sum()) > 0.0
    # 非监督格不得把 -inf 变成 NaN（0 * -inf 的陷阱）
    zero_counts = torch.zeros_like(lam)
    assert torch.isfinite(event_term(zero_counts, lam, supervised, log_lam=log_lam)).all()
