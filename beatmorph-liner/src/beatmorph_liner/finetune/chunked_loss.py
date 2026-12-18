"""Memory-efficient chunked LM-head losses for low-VRAM SFT, DFT, and RLVR.

Implements three frontier 2025-2026 memory & optimization techniques in pure PyTorch
(zero custom CUDA/Triton build requirements on Windows):

1. Active-Token Filtered Chunked Cross-Entropy (inspired by Apple CCE, ICLR 2025 Oral,
   arXiv:2411.09009):
   Drops prompt/audio/vision tokens with `shift_labels == -100` BEFORE calling the
   128k-vocab `lm_head`, then evaluates `lm_head` + log-softmax in checkpointed chunks
   of `C` tokens (default 128). Slashes peak `lm_head` VRAM on LFM3-Omni-2B (V=128,000)
   from 2-4 GB down to ~65 MB with mathematically exact gradients.
2. Dynamic Fine-Tuning — DFT (Wu et al., arXiv:2508.05629, 2025/2026):
   Rectifies SFT's implicit `1 / pi_theta` reward explosion by weighting each supervised
   token's NLL by `stop_grad(p_theta(y_t | x, y_<t))` (optionally floored for numeric
   stability), improving code/agent generalization and entropy preservation before RL.
3. Critic-Free Hybrid GSPO + Dr.GRPO + GiGPO Policy Loss (Qwen GSPO arXiv:2507.18071,
   Dr.GRPO arXiv:2503.20783, DAPO Clip-Higher, NeurIPS 2025 GiGPO arXiv:2505.10978):
   - Sequence-level geometric-mean importance ratio (vastly lower variance on hybrid
     conv+attention backbones like LFM3).
   - Unbiased group mean-centered advantage (no std-division or length bias).
   - Optional turn-level micro advantage fusion for multi-turn FSM agent credit assignment.
   - Schulman unbiased k3 KL penalty computed against `disable_adapter()` reference logps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

LossMode = Literal["ce", "dft"]


@dataclass(frozen=True, slots=True)
class ChunkedLossMetrics:
    """Scalar telemetry returned alongside the differentiable loss tensor."""

    n_tokens: int
    mean_nll: float
    mean_weighted_loss: float
    mean_target_prob: float
    perplexity: float


def _chunk_nll_and_prob(
    hidden_chunk: Tensor,
    target_chunk: Tensor,
    lm_head_weight: Tensor,
    lm_head_bias: Tensor | None,
    label_smoothing: float,
) -> tuple[Tensor, Tensor]:
    """Compute exact per-token NLL and target probability for one token chunk."""
    logits = F.linear(hidden_chunk, lm_head_weight, lm_head_bias).float()
    log_probs = F.log_softmax(logits, dim=-1)
    target_logp = log_probs.gather(-1, target_chunk.unsqueeze(-1)).squeeze(-1)
    nll = -target_logp
    if label_smoothing > 0.0:
        smooth_loss = -log_probs.mean(dim=-1)
        nll = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
    target_prob = target_logp.detach().exp()
    return nll, target_prob


def _chunk_target_logp(
    hidden_chunk: Tensor,
    target_chunk: Tensor,
    lm_head_weight: Tensor,
    lm_head_bias: Tensor | None,
) -> Tensor:
    """Compute exact per-token log p(y_t | h_t) for one token chunk."""
    logits = F.linear(hidden_chunk, lm_head_weight, lm_head_bias).float()
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, target_chunk.unsqueeze(-1)).squeeze(-1)


def chunked_lm_head_loss(
    hidden_states: Tensor,
    labels: Tensor,
    lm_head: nn.Linear,
    *,
    loss_mode: LossMode = "dft",
    chunk_size: int = 128,
    dft_floor: float = 0.05,
    label_smoothing: float = 0.0,
    ignore_index: int = -100,
    use_checkpoint: bool = True,
) -> tuple[Tensor, ChunkedLossMetrics]:
    """Compute exact shifted next-token CE or DFT loss without full `[B, T, V]` logits.

    Args:
        hidden_states: Backbone final hidden states `(B, T, H)`.
        labels: Next-token targets `(B, T)` with `ignore_index` on masked prompt tokens.
        lm_head: Output projection `nn.Linear(H, V)` (frozen or trainable).
        loss_mode: `"ce"` for standard cross-entropy, `"dft"` for Dynamic Fine-Tuning.
        chunk_size: Max active supervised tokens projected per chunk (controls peak VRAM).
        dft_floor: Lower clamp on `stop_grad(p_theta)` in DFT mode to prevent zero gradients
            on unseen format tokens during cold start (set `0.0` for pure vanilla DFT).
        label_smoothing: Optional label smoothing factor in `[0, 0.2]`.
        ignore_index: Masked label id (default `-100`).
        use_checkpoint: Recompute chunk logits during backward to keep activation VRAM flat.

    Returns:
        `(loss_scalar, ChunkedLossMetrics)`.
    """
    if hidden_states.ndim != 3:
        raise ValueError(
            f"Expected hidden_states of shape (B, T, H), got {tuple(hidden_states.shape)}"
        )
    if labels.shape != hidden_states.shape[:2]:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} != hidden_states[:2] {tuple(hidden_states.shape[:2])}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != ignore_index
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = hidden_states.sum() * 0.0
        return zero, ChunkedLossMetrics(
            n_tokens=0,
            mean_nll=0.0,
            mean_weighted_loss=0.0,
            mean_target_prob=0.0,
            perplexity=1.0,
        )

    active_hidden = shift_hidden[valid_mask]
    active_labels = shift_labels[valid_mask]
    weight = lm_head.weight
    bias = lm_head.bias
    do_ckpt = use_checkpoint and torch.is_grad_enabled() and active_hidden.requires_grad

    total_weighted = hidden_states.new_zeros((), dtype=torch.float32)
    total_nll = 0.0
    total_prob = 0.0

    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_chunk = active_hidden[start:end]
        y_chunk = active_labels[start:end]
        if do_ckpt:
            nll_chunk, prob_chunk = checkpoint(
                _chunk_nll_and_prob,
                h_chunk,
                y_chunk,
                weight,
                bias,
                label_smoothing,
                use_reentrant=False,
            )
        else:
            nll_chunk, prob_chunk = _chunk_nll_and_prob(
                h_chunk,
                y_chunk,
                weight,
                bias,
                label_smoothing,
            )

        if loss_mode == "dft":
            scale = prob_chunk.detach().clamp(min=dft_floor, max=1.0)
            weighted_chunk = nll_chunk * scale
        elif loss_mode == "ce":
            weighted_chunk = nll_chunk
        else:
            raise ValueError(f"Unsupported loss_mode: {loss_mode!r}")

        total_weighted = total_weighted + weighted_chunk.sum()
        total_nll += float(nll_chunk.detach().sum().item())
        total_prob += float(prob_chunk.detach().sum().item())

    loss = total_weighted / float(n_valid)
    mean_nll = total_nll / float(n_valid)
    mean_prob = total_prob / float(n_valid)
    ppl = float(torch.tensor(min(mean_nll, 20.0)).exp().item())
    return loss, ChunkedLossMetrics(
        n_tokens=n_valid,
        mean_nll=mean_nll,
        mean_weighted_loss=float(loss.detach().item()),
        mean_target_prob=mean_prob,
        perplexity=ppl,
    )


def chunked_token_logps(
    hidden_states: Tensor,
    labels: Tensor,
    lm_head: nn.Linear,
    *,
    chunk_size: int = 128,
    ignore_index: int = -100,
    use_checkpoint: bool = True,
) -> tuple[Tensor, Tensor]:
    """Compute exact per-token log-probabilities for all unmasked shifted positions.

    Returns:
        `(active_logps, valid_mask)` where `active_logps` has shape `(N_valid,)` in fp32
        and `valid_mask` has shape `(B, T - 1)` boolean.
    """
    if hidden_states.ndim != 3:
        raise ValueError(f"Expected hidden_states (B, T, H), got {tuple(hidden_states.shape)}")
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != ignore_index
    flat_mask = valid_mask.reshape(-1)
    n_valid = int(flat_mask.sum().item())
    if n_valid == 0:
        return hidden_states.new_zeros((0,), dtype=torch.float32), valid_mask

    active_hidden = shift_hidden.reshape(-1, hidden_states.shape[-1])[flat_mask]
    active_labels = shift_labels.reshape(-1)[flat_mask]
    weight = lm_head.weight
    bias = lm_head.bias
    do_ckpt = use_checkpoint and torch.is_grad_enabled() and active_hidden.requires_grad

    chunks: list[Tensor] = []
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_chunk = active_hidden[start:end]
        y_chunk = active_labels[start:end]
        if do_ckpt:
            lp = checkpoint(
                _chunk_target_logp,
                h_chunk,
                y_chunk,
                weight,
                bias,
                use_reentrant=False,
            )
        else:
            lp = _chunk_target_logp(h_chunk, y_chunk, weight, bias)
        chunks.append(lp)
    return torch.cat(chunks, dim=0), valid_mask


@dataclass(frozen=True, slots=True)
class GSPOMetrics:
    """Diagnostics for one critic-free GSPO + Dr.GRPO + GiGPO policy update."""

    pg_loss: float
    kl_loss: float
    total_loss: float
    mean_reward: float
    reward_std: float
    mean_seq_ratio: float
    clip_fraction: float
    n_sequences: int
    n_tokens: int


def gspo_drgrpo_loss(
    policy_logps: Tensor,
    old_logps: Tensor,
    ref_logps: Tensor | None,
    seq_slices: Sequence[tuple[int, int]],
    rewards: Sequence[float],
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
    advantage_override: Sequence[float] | None = None,
) -> tuple[Tensor, GSPOMetrics]:
    """Compute critic-free GSPO sequence-clipped policy loss with Dr.GRPO advantages.

    Args:
        policy_logps: Differentiable 1D log-probs `(N_valid,)` under current policy.
        old_logps: Detached 1D log-probs `(N_valid,)` from rollout sampling policy.
        ref_logps: Optional detached 1D log-probs `(N_valid,)` under base reference model
            (obtained at zero extra VRAM via `with model.disable_adapter():`).
        seq_slices: List of `(start, end)` token ranges in `policy_logps` for each rollout
            sequence (or turn segment when using GiGPO step-level credit).
        rewards: Scalar verifiable rewards for each slice (same length as `seq_slices`).
        clip_low: Lower PPO/GSPO clip epsilon (default `0.20`).
        clip_high: Upper DAPO Clip-Higher epsilon (default `0.28`) to prevent entropy collapse.
        kl_beta: Coefficient on Schulman unbiased k3 KL divergence.
        advantage_override: Optional pre-computed advantages (e.g., GiGPO fused macro+micro
            advantages) bypassing group mean-centering of `rewards`.

    Returns:
        `(total_loss, GSPOMetrics)`.
    """
    n_seq = len(seq_slices)
    if n_seq == 0 or len(rewards) != n_seq:
        raise ValueError(
            f"seq_slices ({n_seq}) and rewards ({len(rewards)}) must be non-empty and equal length"
        )

    device = policy_logps.device
    rew_t = torch.tensor(rewards, dtype=torch.float32, device=device)
    if advantage_override is not None:
        if len(advantage_override) != n_seq:
            raise ValueError("advantage_override length must match seq_slices")
        adv_t = torch.tensor(advantage_override, dtype=torch.float32, device=device)
    else:
        # Dr.GRPO: mean-centered advantage WITHOUT std division or length normalization bias
        adv_t = rew_t - rew_t.mean()

    pg_terms: list[Tensor] = []
    ratios_logged: list[float] = []
    clipped_count = 0
    total_tokens = 0

    for idx, (s0, s1) in enumerate(seq_slices):
        if s1 <= s0:
            continue
        seg_len = float(s1 - s0)
        total_tokens += s1 - s0
        # GSPO sequence-level geometric-mean log importance ratio:
        # log s_i(theta) = (1 / |y_i|) * sum_t (log pi_theta(y_t) - log pi_old(y_t))
        log_ratio_seq = (policy_logps[s0:s1] - old_logps[s0:s1].detach()).mean()
        seq_ratio = torch.exp(log_ratio_seq.clamp(min=-10.0, max=10.0))
        clipped_ratio = torch.clamp(seq_ratio, 1.0 - clip_low, 1.0 + clip_high)
        adv = adv_t[idx]
        surr1 = seq_ratio * adv
        surr2 = clipped_ratio * adv
        pg_terms.append(-torch.minimum(surr1, surr2))
        ratio_val = float(seq_ratio.detach().item())
        ratios_logged.append(ratio_val)
        if ratio_val < (1.0 - clip_low) or ratio_val > (1.0 + clip_high):
            clipped_count += 1
        _ = seg_len

    if not pg_terms:
        zero = policy_logps.sum() * 0.0
        return zero, GSPOMetrics(
            pg_loss=0.0,
            kl_loss=0.0,
            total_loss=0.0,
            mean_reward=float(rew_t.mean().item()),
            reward_std=float(rew_t.std(unbiased=False).item()),
            mean_seq_ratio=1.0,
            clip_fraction=0.0,
            n_sequences=0,
            n_tokens=0,
        )

    pg_loss = torch.stack(pg_terms).mean()
    if ref_logps is not None and kl_beta > 0.0 and policy_logps.numel() > 0:
        # Schulman unbiased k3 estimator: r - log(r) - 1, where r = pi_ref / pi_theta
        log_r = (ref_logps.detach() - policy_logps).clamp(min=-10.0, max=10.0)
        kl_per_tok = torch.exp(log_r) - log_r - 1.0
        kl_loss = kl_per_tok.mean()
    else:
        kl_loss = policy_logps.new_zeros((), dtype=torch.float32)

    total_loss = pg_loss + kl_beta * kl_loss
    return total_loss, GSPOMetrics(
        pg_loss=float(pg_loss.detach().item()),
        kl_loss=float(kl_loss.detach().item()),
        total_loss=float(total_loss.detach().item()),
        mean_reward=float(rew_t.mean().item()),
        reward_std=float(rew_t.std(unbiased=False).item()),
        mean_seq_ratio=sum(ratios_logged) / max(1, len(ratios_logged)),
        clip_fraction=float(clipped_count) / max(1, len(ratios_logged)),
        n_sequences=len(pg_terms),
        n_tokens=total_tokens,
    )


__all__ = [
    "ChunkedLossMetrics",
    "GSPOMetrics",
    "LossMode",
    "chunked_lm_head_loss",
    "chunked_token_logps",
    "gspo_drgrpo_loss",
]
