"""G1 / G3 / G4 训练门禁与音频条件归因校验（Step 2/3 基建）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from beatmorph_liner.compiler import compile_working_lines
from beatmorph_liner.llm.dataset import LinerSftBatch
from beatmorph_liner.llm.model import AudioChoreographyLM
from beatmorph_liner.llm.vocab import ChoreographyTokenizer


@dataclass(frozen=True, slots=True)
class GateReport:
    """编排语言模型 G1 / G3 / G4 门禁校验汇总。"""

    g1_passed: bool
    g1_init_nll: float
    g1_final_nll: float
    g1_ratio: float
    g3_passed: bool
    g3_model_nll: float
    g3_unigram_nll: float
    g3_ratio: float
    g3_audio_zero_nll: float
    g3_audio_zero_delta: float
    g4_passed: bool
    g4_details: dict[str, Any]

    @property
    def all_passed(self) -> bool:
        """所有门禁是否全部通过。"""
        return bool(self.g1_passed and self.g3_passed and self.g4_passed)


def estimate_unigram_probs(
    batches: Sequence[LinerSftBatch],
    vocab_size: int,
    *,
    smoothing: float = 1e-2,
) -> Tensor:
    """统计训练集有效目标 token 的平滑一元经验分布（G3 常数基线）。"""
    counts = torch.full((vocab_size,), float(smoothing), dtype=torch.float64)
    for batch in batches:
        valid = batch.target_ids[batch.target_mask].reshape(-1).to(torch.long).cpu()
        if valid.numel() > 0:
            counts.scatter_add_(0, valid, torch.ones_like(valid, dtype=torch.float64))
    probs = counts / counts.sum().clamp_min(1e-12)
    return probs.to(torch.float32)


def run_g1_overfit_gate(
    model_factory: Callable[[], AudioChoreographyLM],
    batch: LinerSftBatch,
    *,
    steps: int = 80,
    lr: float = 3e-3,
    ratio_threshold: float = 0.25,
) -> tuple[bool, float, float, float]:
    """G1 门禁：单批过拟合验证梯度通路与交叉熵收敛性。"""
    device = batch.input_ids.device
    probe = model_factory().to(device)
    probe.eval()
    with torch.no_grad():
        init_loss_t, _ = probe.compute_nll(batch)
    init_nll = float(init_loss_t.item())

    probe.train()
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.0)
    final_nll = init_nll
    for _ in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        loss, _ = probe.compute_nll(batch)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        final_nll = float(loss.item())

    ratio = final_nll / max(1e-6, init_nll)
    passed = torch.isfinite(torch.tensor(final_nll)).item() and ratio <= ratio_threshold
    return bool(passed), round(init_nll, 4), round(final_nll, 4), round(ratio, 4)


@torch.no_grad()
def run_g3_baseline_gate(
    model: AudioChoreographyLM,
    val_batches: Sequence[LinerSftBatch],
    *,
    unigram_probs: Tensor | None = None,
    require_audio_delta: bool = False,
) -> tuple[bool, float, float, float, float, float]:
    """G3 门禁：验证 `val/ratio < 1.0` 及零听觉退化增量 `val/audio_zero_delta`。"""
    if not val_batches:
        raise ValueError("val_batches 不能为空")
    if unigram_probs is None:
        unigram_probs = estimate_unigram_probs(val_batches, model.cfg.vocab_size)

    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_zero_nll = 0.0
    total_uni_nll = 0.0
    total_tokens = 0
    try:
        uni_log = torch.log(unigram_probs.clamp_min(1e-8))
        for batch in val_batches:
            loss, n_valid = model.compute_nll(batch)
            if n_valid <= 0:
                continue
            zero_batch = LinerSftBatch(
                audio_mert=torch.zeros_like(batch.audio_mert),
                audio_kin=torch.zeros_like(batch.audio_kin),
                audio_mask=batch.audio_mask,
                difficulty=batch.difficulty,
                input_ids=batch.input_ids,
                target_ids=batch.target_ids,
                target_mask=batch.target_mask,
            )
            zero_loss, _ = model.compute_nll(zero_batch)

            valid_targets = batch.target_ids[batch.target_mask].to(torch.long).cpu()
            uni_batch_nll = float((-uni_log[valid_targets]).sum().item())

            total_nll += float(loss.item()) * n_valid
            total_zero_nll += float(zero_loss.item()) * n_valid
            total_uni_nll += uni_batch_nll
            total_tokens += n_valid
    finally:
        if was_training:
            model.train()

    denom = max(1, total_tokens)
    model_nll = total_nll / denom
    zero_nll = total_zero_nll / denom
    uni_nll = total_uni_nll / denom
    ratio = model_nll / max(1e-6, uni_nll)
    audio_delta = zero_nll - model_nll
    passed = ratio < 1.0 and (not require_audio_delta or audio_delta > 0.0)
    return (
        bool(passed),
        round(model_nll, 4),
        round(uni_nll, 4),
        round(ratio, 4),
        round(zero_nll, 4),
        round(audio_delta, 4),
    )


@torch.no_grad()
def run_g4_contract_gate(
    model: AudioChoreographyLM,
    tokenizer: ChoreographyTokenizer,
    batch: LinerSftBatch,
    *,
    total_beats: float = 64.0,
) -> tuple[bool, dict[str, Any]]:
    """G4 门禁：词表/张量契约与容错状态机编译闭环校验。"""
    was_training = model.training
    model.eval()
    try:
        vocab_ok = (
            model.cfg.vocab_size == tokenizer.vocab_size and model.cfg.pad_id == tokenizer.pad_id
        )
        logits = model.forward(
            batch.input_ids[:1],
            batch.audio_mert[:1],
            batch.audio_kin[:1],
            batch.audio_mask[:1],
            batch.difficulty[:1],
        )
        finite_ok = bool(torch.isfinite(logits).all().item())
        shape_ok = int(logits.shape[-1]) == tokenizer.vocab_size

        program, tok_ids = model.generate_program(
            batch.audio_mert[0],
            batch.audio_kin[0],
            batch.audio_mask[0],
            tokenizer=tokenizer,
            difficulty=float(batch.difficulty[0].item()),
            total_beats=total_beats,
            max_new_tokens=96,
            temperature=0.8,
        )
        compiled = compile_working_lines(program)
        compile_ok = len(compiled) >= 1 and len(tok_ids) >= 3
        passed = bool(vocab_ok and finite_ok and shape_ok and compile_ok)
        return passed, {
            "vocab_ok": vocab_ok,
            "finite_ok": finite_ok,
            "shape_ok": shape_ok,
            "generated_tokens": len(tok_ids),
            "compiled_working_lines": len(compiled),
        }
    finally:
        if was_training:
            model.train()


def run_all_gates(
    model: AudioChoreographyLM,
    model_factory: Callable[[], AudioChoreographyLM],
    train_batch: LinerSftBatch,
    val_batches: Sequence[LinerSftBatch],
    tokenizer: ChoreographyTokenizer,
    *,
    unigram_probs: Tensor | None = None,
    g1_steps: int = 80,
    require_audio_delta: bool = False,
) -> GateReport:
    """运行全量 G1 / G3 / G4 门禁并返回结构化报告。"""
    g1_ok, g1_init, g1_final, g1_ratio = run_g1_overfit_gate(
        model_factory,
        train_batch,
        steps=g1_steps,
    )
    g3_ok, g3_nll, g3_uni, g3_ratio, g3_zero, g3_delta = run_g3_baseline_gate(
        model,
        val_batches,
        unigram_probs=unigram_probs,
        require_audio_delta=require_audio_delta,
    )
    g4_ok, g4_details = run_g4_contract_gate(model, tokenizer, train_batch)
    return GateReport(
        g1_passed=g1_ok,
        g1_init_nll=g1_init,
        g1_final_nll=g1_final,
        g1_ratio=g1_ratio,
        g3_passed=g3_ok,
        g3_model_nll=g3_nll,
        g3_unigram_nll=g3_uni,
        g3_ratio=g3_ratio,
        g3_audio_zero_nll=g3_zero,
        g3_audio_zero_delta=g3_delta,
        g4_passed=g4_ok,
        g4_details=g4_details,
    )


__all__ = [
    "GateReport",
    "estimate_unigram_probs",
    "run_all_gates",
    "run_g1_overfit_gate",
    "run_g3_baseline_gate",
    "run_g4_contract_gate",
]
