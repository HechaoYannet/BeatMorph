"""编排小语言模型监督微调（SFT）训练循环（Step 2/3 基建）。"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from beatmorph_liner.llm.dataset import LinerSftBatch, LinerSftDataset, collate_liner_sft
from beatmorph_liner.llm.gates import (
    GateReport,
    estimate_unigram_probs,
    run_all_gates,
    run_g1_overfit_gate,
    run_g3_baseline_gate,
    run_g4_contract_gate,
)
from beatmorph_liner.llm.model import AudioChoreographyLM, LinerLMConfig
from beatmorph_liner.llm.vocab import ChoreographyTokenizer


@dataclass(frozen=True, slots=True)
class LinerTrainConfig:
    """编排小语言模型训练超参数。"""

    epochs: int = 15
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    g1_steps: int = 80
    run_pre_gates: bool = True


@dataclass(frozen=True, slots=True)
class LinerTrainReport:
    """训练轨迹与最终 G1/G3/G4 门禁验收报告。"""

    device: str
    best_epoch: int
    best_val_nll: float
    val_unigram_nll: float
    val_ratio: float
    val_audio_zero_nll: float
    val_audio_zero_delta: float
    train_losses: tuple[float, ...]
    val_losses: tuple[float, ...]
    gate_report: GateReport
    checkpoint_path: str | None


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_batches(loader: DataLoader[dict[str, Any]], dev: torch.device) -> list[LinerSftBatch]:
    batches: list[LinerSftBatch] = []
    for batch in loader:
        assert isinstance(batch, LinerSftBatch)
        batches.append(batch.to(dev))
    return batches


def _normalize_model_cfg(
    model_cfg: LinerLMConfig | None,
    tok: ChoreographyTokenizer,
) -> LinerLMConfig:
    m_cfg = model_cfg or LinerLMConfig(vocab_size=tok.vocab_size, pad_id=tok.pad_id)
    if m_cfg.vocab_size == tok.vocab_size and m_cfg.pad_id == tok.pad_id:
        return m_cfg
    return LinerLMConfig(
        vocab_size=tok.vocab_size,
        mert_dim=m_cfg.mert_dim,
        kin_dim=m_cfg.kin_dim,
        d_model=m_cfg.d_model,
        n_heads=m_cfg.n_heads,
        n_layers=m_cfg.n_layers,
        ffn_mult=m_cfg.ffn_mult,
        dropout=m_cfg.dropout,
        max_seq_len=m_cfg.max_seq_len,
        max_audio_len=m_cfg.max_audio_len,
        pad_id=tok.pad_id,
    )


def _save_train_artifacts(
    out_dir: Path | str | None,
    *,
    dev: torch.device,
    m_cfg: LinerLMConfig,
    t_cfg: LinerTrainConfig,
    tok: ChoreographyTokenizer,
    best_state: dict[str, torch.Tensor],
    best_epoch: int,
    best_val_nll: float,
    train_losses: list[float],
    val_losses: list[float],
    gate_report: GateReport,
) -> str | None:
    if out_dir is None:
        return None
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_root / "best_lm.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "model_config": asdict(m_cfg),
            "train_config": asdict(t_cfg),
            "vocab_size": tok.vocab_size,
            "best_epoch": best_epoch,
            "best_val_nll": best_val_nll,
            "gate_report": asdict(gate_report),
        },
        ckpt_path,
    )
    (out_root / "train_report.json").write_text(
        json.dumps(
            {
                "device": str(dev),
                "best_epoch": best_epoch,
                "best_val_nll": best_val_nll,
                "train_losses": train_losses,
                "val_losses": val_losses,
                "gate_report": asdict(gate_report),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(ckpt_path)


def _train_one_epoch(
    model: AudioChoreographyLM,
    train_loader: DataLoader[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    dev: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    ep_loss = 0.0
    ep_tokens = 0
    for raw_batch in train_loader:
        assert isinstance(raw_batch, LinerSftBatch)
        batch = raw_batch.to(dev)
        optimizer.zero_grad(set_to_none=True)
        loss, n_valid = model.compute_nll(batch)
        if n_valid <= 0:
            continue
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        ep_loss += float(loss.item()) * n_valid
        ep_tokens += n_valid
    return round(ep_loss / max(1, ep_tokens), 4)


def train_liner_lm(
    train_ds: LinerSftDataset,
    val_ds: LinerSftDataset,
    *,
    model_cfg: LinerLMConfig | None = None,
    train_cfg: LinerTrainConfig | None = None,
    tokenizer: ChoreographyTokenizer | None = None,
    out_dir: Path | str | None = None,
) -> tuple[AudioChoreographyLM, LinerTrainReport]:
    """执行带 G1/G3/G4 门禁监控与最优权重要求的 SFT 训练。"""
    tok = tokenizer or ChoreographyTokenizer()
    t_cfg = train_cfg or LinerTrainConfig()
    m_cfg = _normalize_model_cfg(model_cfg, tok)

    _seed_everything(t_cfg.seed)
    dev = _resolve_device(t_cfg.device)
    collate_fn = partial(collate_liner_sft, pad_id=tok.pad_id)
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds,
        batch_size=t_cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds,
        batch_size=t_cfg.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    val_batches = _extract_batches(val_loader, dev)
    first_train_batch = next(iter(train_loader)).to(dev)
    actual_mert_dim = int(first_train_batch.audio_mert.shape[-1])
    actual_kin_dim = int(first_train_batch.audio_kin.shape[-1])
    if m_cfg.mert_dim != actual_mert_dim or m_cfg.kin_dim != actual_kin_dim:
        m_cfg = LinerLMConfig(
            vocab_size=m_cfg.vocab_size,
            mert_dim=actual_mert_dim,
            kin_dim=actual_kin_dim,
            d_model=m_cfg.d_model,
            n_heads=m_cfg.n_heads,
            n_layers=m_cfg.n_layers,
            ffn_mult=m_cfg.ffn_mult,
            dropout=m_cfg.dropout,
            max_seq_len=m_cfg.max_seq_len,
            max_audio_len=m_cfg.max_audio_len,
            pad_id=m_cfg.pad_id,
        )
    unigram_probs = estimate_unigram_probs([first_train_batch, *val_batches], tok.vocab_size)

    def _make_model() -> AudioChoreographyLM:
        return AudioChoreographyLM(m_cfg)

    model = _make_model().to(dev)
    pre_g1_ok, pre_g1_init, pre_g1_final, pre_g1_ratio = (
        run_g1_overfit_gate(_make_model, first_train_batch, steps=t_cfg.g1_steps)
        if t_cfg.run_pre_gates
        else (True, 0.0, 0.0, 0.0)
    )
    if t_cfg.run_pre_gates:
        g4_pre_ok, _ = run_g4_contract_gate(model, tok, first_train_batch)
        if not pre_g1_ok or not g4_pre_ok:
            raise RuntimeError(
                f"训练前置门禁未通过: G1={pre_g1_ok}(ratio={pre_g1_ratio}), G4={g4_pre_ok}",
            )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg.lr,
        weight_decay=t_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, t_cfg.epochs),
        eta_min=t_cfg.lr * 0.1,
    )

    best_val_nll = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(1, max(1, t_cfg.epochs) + 1):
        train_losses.append(_train_one_epoch(model, train_loader, optimizer, dev, t_cfg.grad_clip))
        scheduler.step()
        _, val_nll, _, _, _, _ = run_g3_baseline_gate(
            model,
            val_batches,
            unigram_probs=unigram_probs,
            require_audio_delta=False,
        )
        val_losses.append(val_nll)
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    final_gate = run_all_gates(
        model,
        _make_model,
        first_train_batch,
        val_batches,
        tok,
        unigram_probs=unigram_probs,
        g1_steps=t_cfg.g1_steps,
        require_audio_delta=False,
    )
    gate_report = GateReport(
        g1_passed=bool(pre_g1_ok and final_gate.g1_passed),
        g1_init_nll=pre_g1_init if t_cfg.run_pre_gates else final_gate.g1_init_nll,
        g1_final_nll=pre_g1_final if t_cfg.run_pre_gates else final_gate.g1_final_nll,
        g1_ratio=pre_g1_ratio if t_cfg.run_pre_gates else final_gate.g1_ratio,
        g3_passed=final_gate.g3_passed,
        g3_model_nll=final_gate.g3_model_nll,
        g3_unigram_nll=final_gate.g3_unigram_nll,
        g3_ratio=final_gate.g3_ratio,
        g3_audio_zero_nll=final_gate.g3_audio_zero_nll,
        g3_audio_zero_delta=final_gate.g3_audio_zero_delta,
        g4_passed=final_gate.g4_passed,
        g4_details=final_gate.g4_details,
    )
    ckpt_path_str = _save_train_artifacts(
        out_dir,
        dev=dev,
        m_cfg=m_cfg,
        t_cfg=t_cfg,
        tok=tok,
        best_state=best_state,
        best_epoch=best_epoch,
        best_val_nll=best_val_nll,
        train_losses=train_losses,
        val_losses=val_losses,
        gate_report=gate_report,
    )

    report = LinerTrainReport(
        device=str(dev),
        best_epoch=best_epoch,
        best_val_nll=best_val_nll,
        val_unigram_nll=gate_report.g3_unigram_nll,
        val_ratio=gate_report.g3_ratio,
        val_audio_zero_nll=gate_report.g3_audio_zero_nll,
        val_audio_zero_delta=gate_report.g3_audio_zero_delta,
        train_losses=tuple(train_losses),
        val_losses=tuple(val_losses),
        gate_report=gate_report,
        checkpoint_path=ckpt_path_str,
    )
    return model, report


__all__ = [
    "LinerTrainConfig",
    "LinerTrainReport",
    "train_liner_lm",
]
