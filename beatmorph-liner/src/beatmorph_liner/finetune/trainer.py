"""Low-VRAM SFT/DFT and critic-free GSPO+Dr.GRPO+GiGPO RLVR training loops for LFM3-Omni-2B.

Designed for 8 GB consumer GPUs (RTX 5070 Laptop):
- Active-token filtered chunked `lm_head` loss (`chunk_size=128`, ~65 MB logit peak).
- Dynamic Fine-Tuning (DFT) rectified SFT loss (configurable `ce` vs `dft`).
- LoRA+ asymmetric optimizer (`lr_B = 8 * lr_A`) with cosine warmup+decay.
- Critic-free, reference-copy-free GSPO + Dr.GRPO + GiGPO RLVR using `disable_lora_adapters()`
  for exact base reference log-probs at 0 bytes extra VRAM.
- Hardware safety: respects single-GPU sequential execution, never forces SDPA backends,
  and logs peak CUDA allocated/reserved memory every step.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from beatmorph.core.logging import get_logger
from beatmorph_liner.finetune.chat_format import (
    build_multiturn_assistant_labels,
    resolve_lfm3_turn_markers,
)
from beatmorph_liner.finetune.chunked_loss import (
    GSPOMetrics,
    LossMode,
    chunked_lm_head_loss,
    chunked_token_logps,
    gspo_drgrpo_loss,
)
from beatmorph_liner.finetune.q8_gguf_loader import (
    build_lora_plus_optimizer,
    disable_lora_adapters,
    forward_omni_hidden_states,
    save_q8_peft_adapter,
)

logger = get_logger("liner.finetune.trainer")


@dataclass(frozen=True, slots=True)
class SFTConfig:
    """Hyperparameters for low-VRAM multimodal/text SFT or DFT training."""

    loss_mode: LossMode = "dft"
    dft_floor: float = 0.08
    chunk_size: int = 128
    lr: float = 1.5e-4
    lora_plus_ratio: float = 8.0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    grad_accum_steps: int = 4
    num_steps: int = 100
    warmup_steps: int = 10
    max_seq_len: int = 2048
    log_every: int = 5
    save_dir: Path | None = None
    seed: int = 42


@dataclass(frozen=True, slots=True)
class SFTStepLog:
    """Per-optimizer-step telemetry for SFT/DFT runs."""

    step: int
    loss: float
    mean_nll: float
    mean_prob: float
    ppl: float
    n_tokens: int
    lr_a: float
    peak_alloc_gib: float
    peak_reserved_gib: float
    step_s: float


@dataclass(frozen=True, slots=True)
class SFTResult:
    """Summary returned by `run_sft_dft_loop`."""

    steps_run: int
    initial_nll: float
    final_nll: float
    nll_drop_ratio: float
    peak_alloc_gib: float
    peak_reserved_gib: float
    elapsed_s: float
    history: tuple[SFTStepLog, ...]
    saved_adapter_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class SFTExample:
    """One SFT/DFT training conversation (text-only, tool-calling, audio, or vision)."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tag: str = "general"


def _cosine_lr_scale(step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _prepare_single_example_batch(
    example: SFTExample,
    processor: Any,  # noqa: ANN401
    *,
    header_ids: Sequence[int],
    end_ids: Sequence[int],
    max_seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    """Tokenize one multimodal or multi-turn conversation and build assistant-only labels."""
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "add_generation_prompt": False,
    }
    if example.tools:
        kwargs["tools"] = example.tools
    encoded = processor.apply_chat_template(example.messages, **kwargs)
    batch: dict[str, Any] = {}
    for k, v in encoded.items():
        if isinstance(v, Tensor):
            batch[k] = v
    seq_len = int(batch["input_ids"].shape[1])
    if seq_len > max_seq_len and "pixel_values" not in batch and "input_features" not in batch:
        batch["input_ids"] = batch["input_ids"][:, :max_seq_len]
        if "attention_mask" in batch:
            batch["attention_mask"] = batch["attention_mask"][:, :max_seq_len]

    labels = build_multiturn_assistant_labels(
        batch["input_ids"],
        batch.get("attention_mask"),
        assistant_header_ids=header_ids,
        end_turn_ids=end_ids,
    )
    batch["labels"] = labels
    return {k: v.to(device) for k, v in batch.items()}


def run_sft_dft_loop(  # noqa: PLR0915
    model: nn.Module,
    processor: Any,  # noqa: ANN401
    examples: Sequence[SFTExample],
    cfg: SFTConfig,
) -> SFTResult:
    """Run low-VRAM SFT or DFT fine-tuning with LoRA+ and chunked `lm_head` loss."""
    if not examples:
        raise ValueError("examples must be non-empty")

    torch.manual_seed(cfg.seed)
    device = next(model.parameters()).device
    header_ids, end_ids = resolve_lfm3_turn_markers(processor.tokenizer)
    optimizer = build_lora_plus_optimizer(
        model,
        lr=cfg.lr,
        lora_plus_ratio=cfg.lora_plus_ratio,
        weight_decay=cfg.weight_decay,
    )
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rng = torch.Generator().manual_seed(cfg.seed)
    order: list[int] = []
    cursor = 0

    def _next_example() -> SFTExample:
        nonlocal order, cursor
        if cursor >= len(order):
            order = torch.randperm(len(examples), generator=rng).tolist()
            cursor = 0
        ex = examples[order[cursor]]
        cursor += 1
        return ex

    t_start = time.perf_counter()
    history: list[SFTStepLog] = []
    max_alloc = 0.0
    max_reserved = 0.0

    for step in range(1, cfg.num_steps + 1):
        step_t0 = time.perf_counter()
        lr_scale = _cosine_lr_scale(step - 1, cfg.warmup_steps, cfg.num_steps)
        for grp, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
            grp["lr"] = base_lr * lr_scale

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_nll = 0.0
        accum_prob = 0.0
        accum_tokens = 0
        valid_micro = 0

        for _ in range(cfg.grad_accum_steps):
            ex = _next_example()
            batch = _prepare_single_example_batch(
                ex,
                processor,
                header_ids=header_ids,
                end_ids=end_ids,
                max_seq_len=cfg.max_seq_len,
                device=device,
            )
            if int(batch["input_ids"].shape[1]) > cfg.max_seq_len + 512:
                del batch
                continue
            hidden, lm_head = forward_omni_hidden_states(model, batch)
            loss, metrics = chunked_lm_head_loss(
                hidden,
                batch["labels"],
                lm_head,
                loss_mode=cfg.loss_mode,
                chunk_size=cfg.chunk_size,
                dft_floor=cfg.dft_floor,
            )
            if metrics.n_tokens > 0:
                (loss / float(cfg.grad_accum_steps)).backward()
                accum_loss += metrics.mean_weighted_loss
                accum_nll += metrics.mean_nll
                accum_prob += metrics.mean_target_prob
                accum_tokens += metrics.n_tokens
                valid_micro += 1
            del batch, hidden, loss

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            optimizer.step()

        denom = max(1, valid_micro)
        mean_loss = accum_loss / denom
        mean_nll = accum_nll / denom
        mean_prob = accum_prob / denom
        ppl = math.exp(min(mean_nll, 20.0))
        alloc_gib = (
            torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        )
        res_gib = (
            torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        )
        max_alloc = max(max_alloc, alloc_gib)
        max_reserved = max(max_reserved, res_gib)

        rec = SFTStepLog(
            step=step,
            loss=round(mean_loss, 5),
            mean_nll=round(mean_nll, 5),
            mean_prob=round(mean_prob, 4),
            ppl=round(ppl, 3),
            n_tokens=accum_tokens,
            lr_a=round(float(optimizer.param_groups[0]["lr"]), 7),
            peak_alloc_gib=round(alloc_gib, 3),
            peak_reserved_gib=round(res_gib, 3),
            step_s=round(time.perf_counter() - step_t0, 3),
        )
        history.append(rec)
        if step == 1 or step % cfg.log_every == 0 or step == cfg.num_steps:
            logger.info(
                "sft_step",
                extra={
                    "step": rec.step,
                    "loss": rec.loss,
                    "nll": rec.mean_nll,
                    "prob": rec.mean_prob,
                    "tokens": rec.n_tokens,
                    "alloc_gib": rec.peak_alloc_gib,
                    "step_s": rec.step_s,
                },
            )

    saved_dir: Path | None = None
    if cfg.save_dir is not None:
        saved_dir = save_q8_peft_adapter(model, cfg.save_dir)

    init_nll = history[0].mean_nll
    final_nll = history[-1].mean_nll
    drop_ratio = (init_nll - final_nll) / max(init_nll, 1e-6)
    return SFTResult(
        steps_run=len(history),
        initial_nll=init_nll,
        final_nll=final_nll,
        nll_drop_ratio=round(drop_ratio, 4),
        peak_alloc_gib=round(max_alloc, 3),
        peak_reserved_gib=round(max_reserved, 3),
        elapsed_s=round(time.perf_counter() - t_start, 2),
        history=tuple(history),
        saved_adapter_dir=saved_dir,
    )


@dataclass(frozen=True, slots=True)
class RLVRPromptItem:
    """One verifiable RLVR prompt with its deterministic reward callback."""

    prompt_id: str
    messages: list[dict[str, Any]]
    reward_fn: Callable[[str], float]
    tools: list[dict[str, Any]] | None = None


@dataclass(frozen=True, slots=True)
class RLVRConfig:
    """Hyperparameters for critic-free, ref-free GSPO + Dr.GRPO RLVR on 8 GB VRAM."""

    group_size: int = 4
    num_steps: int = 20
    max_new_tokens: int = 256
    temperature: float = 0.75
    top_p: float = 0.95
    lr: float = 5e-5
    lora_plus_ratio: float = 6.0
    weight_decay: float = 0.0
    clip_low: float = 0.20
    clip_high: float = 0.28
    kl_beta: float = 0.02
    chunk_size: int = 128
    max_grad_norm: float = 1.0
    save_dir: Path | None = None
    seed: int = 42


@dataclass(frozen=True, slots=True)
class RLVRStepLog:
    """Per-step telemetry for GSPO + Dr.GRPO RLVR training."""

    step: int
    prompt_id: str
    mean_reward: float
    max_reward: float
    reward_std: float
    pg_loss: float
    kl_loss: float
    mean_seq_ratio: float
    clip_fraction: float
    skipped_zero_var: bool
    peak_alloc_gib: float
    step_s: float

    grad_norm: float = 0.0


@dataclass(frozen=True, slots=True)
class RLVRResult:
    """Summary returned by `run_rlvr_gspo_loop`."""

    steps_run: int
    mean_reward_first_half: float
    mean_reward_second_half: float
    peak_alloc_gib: float
    peak_reserved_gib: float
    elapsed_s: float
    history: tuple[RLVRStepLog, ...]
    saved_adapter_dir: Path | None = None


@torch.no_grad()
def _generate_one_rollout(
    model: nn.Module,
    processor: Any,  # noqa: ANN401
    prompt_inputs: dict[str, Tensor],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[Tensor, str]:
    """Generate one stochastic rollout completion from `model` in text-only generation mode."""
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    out = model.generate(
        **prompt_inputs,
        max_new_tokens=max_new_tokens,
        generation_mode="text",
        do_sample=temperature > 0.0,
        temperature=max(temperature, 1e-4),
        top_p=top_p,
    )
    seq_len = (
        int(out.sequence_lengths[0].item())
        if hasattr(out, "sequence_lengths")
        else int(out.sequences.shape[1])
    )
    full_ids = out.sequences[0, :seq_len].detach()
    comp_ids = full_ids[prompt_len:]
    comp_text = processor.tokenizer.decode(comp_ids, skip_special_tokens=True)
    return full_ids, comp_text


def run_rlvr_gspo_loop(  # noqa: PLR0912, PLR0915
    model: nn.Module,
    processor: Any,  # noqa: ANN401
    prompts: Sequence[RLVRPromptItem],
    cfg: RLVRConfig,
) -> RLVRResult:
    """Run critic-free GSPO + Dr.GRPO RLVR on local GPU with zero reference-model VRAM copy.

    Memory trick:
    - Generates `G` rollouts sequentially under `torch.no_grad()` (`B=1`).
    - Evaluates each rollout with its deterministic verifiable `reward_fn`.
    - Skips gradient step cleanly when all `G` rollouts tie (`reward_std < 1e-6`, DAPO Dynamic Sampling).
    - Computes reference log-probs via `with disable_lora_adapters(model):` (0 bytes extra VRAM!).
    - Accumulates GSPO gradients one rollout at a time (`B=1` backward per completion!) so peak
      VRAM stays identical to `B=1` SFT regardless of group size `G`!
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")

    torch.manual_seed(cfg.seed)
    device = next(model.parameters()).device
    optimizer = build_lora_plus_optimizer(
        model,
        lr=cfg.lr,
        lora_plus_ratio=cfg.lora_plus_ratio,
        weight_decay=cfg.weight_decay,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    history: list[RLVRStepLog] = []
    max_alloc = 0.0
    max_reserved = 0.0

    for step in range(1, cfg.num_steps + 1):
        step_t0 = time.perf_counter()
        item = prompts[(step - 1) % len(prompts)]

        # 1. Encode prompt once (supports text, tools, audio, or vision!)
        tpl_kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if item.tools:
            tpl_kwargs["tools"] = item.tools
        prompt_inputs = processor.apply_chat_template(item.messages, **tpl_kwargs)
        prompt_inputs = {k: v.to(device) for k, v in prompt_inputs.items() if isinstance(v, Tensor)}
        prompt_len = int(prompt_inputs["input_ids"].shape[1])

        # 2. Sample G rollouts under eval mode & score with verifiable reward
        model.eval()
        rollout_seqs: list[Tensor] = []
        rewards: list[float] = []
        for _g in range(cfg.group_size):
            full_ids, comp_text = _generate_one_rollout(
                model,
                processor,
                prompt_inputs,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
            )
            rew = float(item.reward_fn(comp_text))
            rollout_seqs.append(full_ids)
            rewards.append(rew)

        mean_rew = sum(rewards) / len(rewards)
        rew_std = math.sqrt(sum((r - mean_rew) ** 2 for r in rewards) / len(rewards))

        # DAPO Dynamic Sampling: skip degenerate zero-variance groups
        if rew_std < 1e-6:
            alloc_gib = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            res_gib = (
                torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
            )
            max_alloc = max(max_alloc, alloc_gib)
            max_reserved = max(max_reserved, res_gib)
            history.append(
                RLVRStepLog(
                    step=step,
                    prompt_id=item.prompt_id,
                    mean_reward=round(mean_rew, 4),
                    max_reward=round(max(rewards), 4),
                    reward_std=0.0,
                    pg_loss=0.0,
                    kl_loss=0.0,
                    mean_seq_ratio=1.0,
                    clip_fraction=0.0,
                    skipped_zero_var=True,
                    peak_alloc_gib=round(alloc_gib, 3),
                    step_s=round(time.perf_counter() - step_t0, 3),
                )
            )
            continue

        # 3. Dr.GRPO unbiased advantages: A_i = R_i - mean(R)
        advantages = [r - mean_rew for r in rewards]

        # 4. Sequential B=1 micro-batched GSPO backward (keeps VRAM flat for any G!)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pg_sum = 0.0
        kl_sum = 0.0
        ratio_sum = 0.0
        clip_sum = 0.0
        n_updated = 0

        for full_ids, adv, rew in zip(rollout_seqs, advantages, rewards, strict=True):
            if int(full_ids.numel()) <= prompt_len + 1:
                continue
            seq_2d = full_ids.unsqueeze(0)
            attn_2d = torch.ones_like(seq_2d)
            labels_2d = torch.full_like(seq_2d, -100)
            labels_2d[:, prompt_len:] = seq_2d[:, prompt_len:]

            rollout_batch: dict[str, Any] = {
                "input_ids": seq_2d,
                "attention_mask": attn_2d,
            }
            for mm_k in (
                "input_features",
                "feature_attention_mask",
                "pixel_values",
                "image_grid_thw",
            ):
                if mm_k in prompt_inputs:
                    rollout_batch[mm_k] = prompt_inputs[mm_k]

            # Exact reference log-probs via zero-VRAM adapter disable
            with torch.no_grad(), disable_lora_adapters(model):
                ref_h, lm_head = forward_omni_hidden_states(model, rollout_batch)
                ref_logps, _ = chunked_token_logps(
                    ref_h, labels_2d, lm_head, chunk_size=cfg.chunk_size, use_checkpoint=False
                )
                del ref_h

            # Current policy log-probs (on-policy: old_logps = policy_logps.detach())
            pol_h, lm_head = forward_omni_hidden_states(model, rollout_batch)
            pol_logps, _ = chunked_token_logps(
                pol_h, labels_2d, lm_head, chunk_size=cfg.chunk_size, use_checkpoint=True
            )
            old_logps = pol_logps.detach()
            n_tok = int(pol_logps.numel())
            if n_tok == 0:
                continue

            loss_i, gspo_m = gspo_drgrpo_loss(
                pol_logps,
                old_logps,
                ref_logps,
                seq_slices=[(0, n_tok)],
                rewards=[rew],
                clip_low=cfg.clip_low,
                clip_high=cfg.clip_high,
                kl_beta=cfg.kl_beta,
                advantage_override=[adv],
            )
            (loss_i / float(cfg.group_size)).backward()
            pg_sum += gspo_m.pg_loss
            kl_sum += gspo_m.kl_loss
            ratio_sum += gspo_m.mean_seq_ratio
            clip_sum += gspo_m.clip_fraction
            n_updated += 1
            del pol_h, pol_logps, ref_logps, old_logps, loss_i

        gnorm = 0.0
        if n_updated > 0:
            gnorm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item()
            )
            optimizer.step()

        if device.type == "cuda":
            alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
            res_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
        else:
            alloc_gib = res_gib = 0.0
        max_alloc = max(max_alloc, alloc_gib)
        max_reserved = max(max_reserved, res_gib)

        denom = max(1, n_updated)
        history.append(
            RLVRStepLog(
                step=step,
                prompt_id=item.prompt_id,
                mean_reward=round(mean_rew, 4),
                max_reward=round(max(rewards), 4),
                reward_std=round(rew_std, 4),
                pg_loss=round(pg_sum / denom, 5),
                kl_loss=round(kl_sum / denom, 5),
                mean_seq_ratio=round(ratio_sum / denom, 4),
                clip_fraction=round(clip_sum / denom, 4),
                skipped_zero_var=False,
                peak_alloc_gib=round(alloc_gib, 3),
                step_s=round(time.perf_counter() - step_t0, 3),
                grad_norm=round(gnorm, 5),
            )
        )
        gc.collect()

    saved_dir: Path | None = None
    if cfg.save_dir is not None:
        saved_dir = save_q8_peft_adapter(model, cfg.save_dir)

    mid = max(1, len(history) // 2)
    r_first = sum(h.mean_reward for h in history[:mid]) / mid
    r_second = sum(h.mean_reward for h in history[mid:]) / max(1, len(history) - mid)
    return RLVRResult(
        steps_run=len(history),
        mean_reward_first_half=round(r_first, 4),
        mean_reward_second_half=round(r_second, 4),
        peak_alloc_gib=round(max_alloc, 3),
        peak_reserved_gib=round(max_reserved, 3),
        elapsed_s=round(time.perf_counter() - t_start, 2),
        history=tuple(history),
        saved_adapter_dir=saved_dir,
    )


@dataclass(frozen=True, slots=True)
class FSMRLVRTask:
    """One live multi-turn `ChoreographyFSMAgent` RLVR task backed by a template workspace."""

    task_id: str
    template_workspace_dir: Path
    instruction: str
    system_prompt: str
    task_check_fn: Callable[[Path], bool] | None = None
    enable_extended: bool = True


@dataclass(frozen=True, slots=True)
class FSMRLVRConfig:
    """Hyperparameters for live multi-turn GiGPO + GSPO RLVR on `ChoreographyFSMAgent`."""

    group_size: int = 3
    num_steps: int = 12
    max_turns: int = 5
    max_new_tokens_per_turn: int = 240
    temperature: float = 0.70
    top_p: float = 0.95
    lr: float = 3.5e-5
    lora_plus_ratio: float = 6.0
    episode_weight: float = 0.65
    clip_low: float = 0.20
    clip_high: float = 0.28
    kl_beta: float = 0.03
    chunk_size: int = 128
    max_grad_norm: float = 1.0
    save_dir: Path | None = None
    seed: int = 42


def run_fsm_agent_gigpo_rlvr_loop(  # noqa: PLR0912, PLR0915
    model: nn.Module,
    processor: Any,  # noqa: ANN401
    tasks: Sequence[FSMRLVRTask],
    cfg: FSMRLVRConfig,
) -> RLVRResult:
    """Run live multi-turn GiGPO + GSPO RLVR directly inside jailed `ChoreoWorkspace` sandboxes.

    For each step:
    1. Clones `task.template_workspace_dir` into `G` fresh temporary jailed workspaces.
    2. Rolls out `G` live multi-turn tool-calling episodes (`read_file`, `grep_file`,
       `edit_file`, `inspect_audio`, `compile_and_check`, `finish`) using native LFM3
       `<tool_call>` parsing and real subprocess verification.
    3. Scores every turn (`score_fsm_agent_turn`) and episode (`score_fsm_agent_episode`),
       then computes GiGPO hierarchical episode + anchor-state step advantages
       (`compute_gigpo_advantages`).
    4. Updates the LoRA adapter via B=1 micro-batched turn-level GSPO + zero-VRAM
       `disable_lora_adapters()` k3 KL penalty.
    """
    import shutil
    import tempfile

    from beatmorph_liner.agent.fsm_agent import (
        AgentState,
        _build_initial_user_message,
        transition_state,
    )
    from beatmorph_liner.agent.tools import TOOL_NAMES, ChoreoToolRegistry
    from beatmorph_liner.agent.workspace import ChoreoWorkspace
    from beatmorph_liner.finetune.chat_format import parse_lfm3_tool_calls
    from beatmorph_liner.finetune.rewards import (
        FSMEpisodeOutcome,
        FSMTurnOutcome,
        compute_gigpo_advantages,
        score_fsm_agent_episode,
        score_fsm_agent_turn,
    )

    if not tasks:
        raise ValueError("tasks must be non-empty")

    torch.manual_seed(cfg.seed)
    device = next(model.parameters()).device
    optimizer = build_lora_plus_optimizer(
        model,
        lr=cfg.lr,
        lora_plus_ratio=cfg.lora_plus_ratio,
        weight_decay=0.0,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    allowed_tools = frozenset(TOOL_NAMES)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    history: list[RLVRStepLog] = []
    max_alloc = 0.0
    max_reserved = 0.0

    for step in range(1, cfg.num_steps + 1):
        step_t0 = time.perf_counter()
        task = tasks[(step - 1) % len(tasks)]

        model.eval()
        episodes: list[FSMEpisodeOutcome] = []
        # Store (full_ids_1d, prompt_len) per turn for each episode
        episode_turn_tensors: list[list[tuple[Tensor, int]]] = []

        with tempfile.TemporaryDirectory(prefix=f"bm_gigpo_s{step}_") as tmp_root:
            for g in range(cfg.group_size):
                ws_dir = Path(tmp_root) / f"rollout_{g}"
                shutil.copytree(task.template_workspace_dir, ws_dir)
                ws = ChoreoWorkspace(ws_dir)
                registry = ChoreoToolRegistry(ws)
                tools_schema = registry.openai_tools()

                user_msg = _build_initial_user_message(
                    task.instruction,
                    ws.overview(),
                    enable_extended=task.enable_extended,
                )
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": task.system_prompt},
                    {"role": "user", "content": user_msg},
                ]
                state = AgentState.INSPECT
                seen_sigs: set[str] = set()
                turn_outcomes: list[FSMTurnOutcome] = []
                turn_tensors: list[tuple[Tensor, int]] = []
                last_compile: dict[str, Any] | None = None

                for t_idx in range(cfg.max_turns):
                    anchor = state.value
                    prompt_inputs = processor.apply_chat_template(
                        messages,
                        tools=tools_schema,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    prompt_inputs = {
                        k: v.to(device) for k, v in prompt_inputs.items() if isinstance(v, Tensor)
                    }
                    prompt_len = int(prompt_inputs["input_ids"].shape[1])
                    if prompt_len > 3200:
                        break

                    full_ids, comp_text = _generate_one_rollout(
                        model,
                        processor,
                        prompt_inputs,
                        max_new_tokens=cfg.max_new_tokens_per_turn,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                    )
                    turn_tensors.append((full_ids.detach().cpu(), prompt_len))
                    parsed = parse_lfm3_tool_calls(comp_text)

                    if not parsed:
                        turn_outcomes.append(
                            score_fsm_agent_turn(
                                turn_index=t_idx,
                                anchor_state=anchor,
                                tool_name=None,
                                allowed_tools=allowed_tools,
                                tool_ok=False,
                                is_duplicate=False,
                            )
                        )
                        messages.append({"role": "assistant", "content": comp_text})
                        messages.append(
                            {
                                "role": "user",
                                "content": "Emit a valid `<tool_call>` invoking one of the workspace tools.",
                            }
                        )
                        continue

                    call = parsed[0]
                    sig = f"{call.name}:{json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)}"
                    is_dup = sig in seen_sigs
                    seen_sigs.add(sig)

                    result = registry.execute(call.name, call.arguments)
                    compile_legal: bool | None = None
                    if call.name == "compile_and_check":
                        last_compile = dict(result.output)
                        compile_legal = bool(
                            result.ok
                            and result.output.get("legal")
                            and result.output.get("notes_preserved")
                        )

                    turn_outcomes.append(
                        score_fsm_agent_turn(
                            turn_index=t_idx,
                            anchor_state=anchor,
                            tool_name=call.name,
                            allowed_tools=allowed_tools,
                            tool_ok=result.ok,
                            is_duplicate=is_dup,
                            compile_legal=compile_legal,
                        )
                    )
                    state = transition_state(state, call.name, result)
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": call.name, "arguments": call.arguments}}
                            ],
                        }
                    )
                    resp_text = result.to_json_text()
                    max_resp = 3400 if call.name == "read_file" else 1600
                    if len(resp_text) > max_resp:
                        resp_text = resp_text[:max_resp] + "...(truncated)"
                    messages.append({"role": "tool", "content": resp_text})
                    if state is AgentState.DONE:
                        break

                raw_check = task.task_check_fn
                check_fn = (
                    (lambda d=ws_dir, fn=raw_check: bool(fn(d))) if raw_check is not None else None
                )
                ep = score_fsm_agent_episode(
                    prompt_id=task.task_id,
                    turns=turn_outcomes,
                    final_state=state.value,
                    last_compile_report=last_compile,
                    rolled_back=state is not AgentState.DONE,
                    task_check_fn=check_fn,
                )
                episodes.append(ep)
                episode_turn_tensors.append(turn_tensors)

        ep_rewards = [e.episode_reward for e in episodes]
        mean_rew = sum(ep_rewards) / len(ep_rewards)
        rew_std = math.sqrt(sum((r - mean_rew) ** 2 for r in ep_rewards) / len(ep_rewards))
        gigpo_advs = compute_gigpo_advantages(episodes, episode_weight=cfg.episode_weight)
        flat_advs = [a for ep_a in gigpo_advs for a in ep_a]
        # Zero-success RLVR guard: only update when at least one rollout made genuine positive progress
        has_positive_progress = (max(ep_rewards) > 0.0) or any(
            t.tool_name in ("edit_file", "compile_and_check", "finish") and t.tool_ok
            for ep in episodes
            for t in ep.turns
        )
        has_signal = has_positive_progress and any(abs(a) > 1e-5 for a in flat_advs)

        if not has_signal:
            alloc_gib = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            res_gib = (
                torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
            )
            max_alloc = max(max_alloc, alloc_gib)
            max_reserved = max(max_reserved, res_gib)
            history.append(
                RLVRStepLog(
                    step=step,
                    prompt_id=task.task_id,
                    mean_reward=round(mean_rew, 4),
                    max_reward=round(max(ep_rewards), 4),
                    reward_std=round(rew_std, 4),
                    pg_loss=0.0,
                    kl_loss=0.0,
                    mean_seq_ratio=1.0,
                    clip_fraction=0.0,
                    skipped_zero_var=True,
                    peak_alloc_gib=round(alloc_gib, 3),
                    step_s=round(time.perf_counter() - step_t0, 3),
                    grad_norm=0.0,
                )
            )
            continue

        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_turns = max(1, sum(len(tlist) for tlist in episode_turn_tensors))
        pg_sum = 0.0
        kl_sum = 0.0
        ratio_sum = 0.0
        clip_sum = 0.0
        n_updated = 0

        for ep, t_tensors, t_advs in zip(episodes, episode_turn_tensors, gigpo_advs, strict=True):
            for (full_ids_cpu, prompt_len), adv in zip(t_tensors, t_advs, strict=True):
                if abs(adv) < 1e-6 or int(full_ids_cpu.numel()) <= prompt_len + 1:
                    continue
                seq_2d = full_ids_cpu.to(device).unsqueeze(0)
                attn_2d = torch.ones_like(seq_2d)
                labels_2d = torch.full_like(seq_2d, -100)
                labels_2d[:, prompt_len:] = seq_2d[:, prompt_len:]
                batch = {"input_ids": seq_2d, "attention_mask": attn_2d}

                with torch.no_grad(), disable_lora_adapters(model):
                    ref_h, lm_head = forward_omni_hidden_states(model, batch)
                    ref_logps, _ = chunked_token_logps(
                        ref_h, labels_2d, lm_head, chunk_size=cfg.chunk_size, use_checkpoint=False
                    )
                    del ref_h

                pol_h, lm_head = forward_omni_hidden_states(model, batch)
                pol_logps, _ = chunked_token_logps(
                    pol_h, labels_2d, lm_head, chunk_size=cfg.chunk_size, use_checkpoint=True
                )
                n_tok = int(pol_logps.numel())
                if n_tok == 0:
                    continue
                loss_t, gspo_m = gspo_drgrpo_loss(
                    pol_logps,
                    pol_logps.detach(),
                    ref_logps,
                    seq_slices=[(0, n_tok)],
                    rewards=[ep.episode_reward],
                    clip_low=cfg.clip_low,
                    clip_high=cfg.clip_high,
                    kl_beta=cfg.kl_beta,
                    advantage_override=[adv],
                )
                (loss_t / float(total_turns)).backward()
                pg_sum += gspo_m.pg_loss
                kl_sum += gspo_m.kl_loss
                ratio_sum += gspo_m.mean_seq_ratio
                clip_sum += gspo_m.clip_fraction
                n_updated += 1
                del pol_h, pol_logps, ref_logps, loss_t

        gnorm = 0.0
        if n_updated > 0:
            gnorm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item()
            )
            optimizer.step()

        alloc_gib = (
            torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        )
        res_gib = (
            torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        )
        max_alloc = max(max_alloc, alloc_gib)
        max_reserved = max(max_reserved, res_gib)
        denom = max(1, n_updated)
        history.append(
            RLVRStepLog(
                step=step,
                prompt_id=task.task_id,
                mean_reward=round(mean_rew, 4),
                max_reward=round(max(ep_rewards), 4),
                reward_std=round(rew_std, 4),
                pg_loss=round(pg_sum / denom, 5),
                kl_loss=round(kl_sum / denom, 5),
                mean_seq_ratio=round(ratio_sum / denom, 4),
                clip_fraction=round(clip_sum / denom, 4),
                skipped_zero_var=False,
                peak_alloc_gib=round(alloc_gib, 3),
                step_s=round(time.perf_counter() - step_t0, 3),
                grad_norm=round(gnorm, 5),
            )
        )
        gc.collect()

    saved_dir: Path | None = None
    if cfg.save_dir is not None:
        saved_dir = save_q8_peft_adapter(model, cfg.save_dir)

    mid = max(1, len(history) // 2)
    r_first = sum(h.mean_reward for h in history[:mid]) / mid
    r_second = sum(h.mean_reward for h in history[mid:]) / max(1, len(history) - mid)
    return RLVRResult(
        steps_run=len(history),
        mean_reward_first_half=round(r_first, 4),
        mean_reward_second_half=round(r_second, 4),
        peak_alloc_gib=round(max_alloc, 3),
        peak_reserved_gib=round(max_reserved, 3),
        elapsed_s=round(time.perf_counter() - t_start, 2),
        history=tuple(history),
        saved_adapter_dir=saved_dir,
    )


__all__ = [
    "FSMRLVRConfig",
    "FSMRLVRTask",
    "GSPOMetrics",
    "RLVRConfig",
    "RLVRPromptItem",
    "RLVRResult",
    "RLVRStepLog",
    "SFTConfig",
    "SFTExample",
    "SFTResult",
    "SFTStepLog",
    "run_fsm_agent_gigpo_rlvr_loop",
    "run_rlvr_gspo_loop",
    "run_sft_dft_loop",
]
