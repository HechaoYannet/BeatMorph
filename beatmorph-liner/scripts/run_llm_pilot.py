"""在真实 Phira + MERT 语料分片上执行小型编排 LLM SFT 先导实验与 CUDA 门禁验收。"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from beatmorph_liner.compiler import compile_working_lines
from beatmorph_liner.llm import (
    ChoreographyTokenizer,
    LinerLMConfig,
    LinerSftDataset,
    LinerTrainConfig,
    build_liner_sft_shards,
    train_liner_lm,
)

DEFAULT_PAIRS_MANIFEST = Path(r"D:\otherProject\BeatMorph\data\processed\pairs_5800_v2.json")
DEFAULT_CHART_DIR = Path(r"D:\otherProject\BeatMorph\data\processed\charts")
DEFAULT_FEATURE_DIR = Path(r"D:\otherProject\BeatMorph\data\processed\features")
DEFAULT_OUT_DIR = Path("outputs/liner_sft_pilot")


def _prepare_shards(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    train_idx_p = args.out_dir / "train" / "sft_index.jsonl"
    val_idx_p = args.out_dir / "val" / "sft_index.jsonl"
    if train_idx_p.is_file() and val_idx_p.is_file():
        train_rows = [x for x in train_idx_p.read_text(encoding="utf-8").splitlines() if x.strip()]
        val_rows = [x for x in val_idx_p.read_text(encoding="utf-8").splitlines() if x.strip()]
        return (
            {
                "train": {
                    "requested": args.train_limit,
                    "kept": len(train_rows),
                    "index_path": str(train_idx_p),
                },
            },
            {
                "val": {
                    "requested": args.val_limit,
                    "kept": len(val_rows),
                    "index_path": str(val_idx_p),
                },
            },
        )
    train_info = build_liner_sft_shards(
        args.manifest,
        args.chart_dir,
        args.feature_dir,
        args.out_dir,
        splits=("train",),
        limit_per_split=args.train_limit,
        max_pos_err_rpe=55.0,
        max_seq_len=1024,
        audio_subdivisions=2,
        max_working_lines=3,
        seed=args.seed,
        workers=args.workers,
    )
    val_info = build_liner_sft_shards(
        args.manifest,
        args.chart_dir,
        args.feature_dir,
        args.out_dir,
        splits=("val",),
        limit_per_split=args.val_limit,
        max_pos_err_rpe=55.0,
        max_seq_len=1024,
        audio_subdivisions=2,
        max_working_lines=3,
        seed=args.seed,
        workers=args.workers,
    )
    return train_info, val_info


def main() -> None:
    parser = argparse.ArgumentParser(description="BeatMorph-Liner SFT 小语言模型先导训练与门禁校验")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_PAIRS_MANIFEST)
    parser.add_argument("--chart-dir", type=Path, default=DEFAULT_CHART_DIR)
    parser.add_argument("--feature-dir", type=Path, default=DEFAULT_FEATURE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-limit", type=int, default=240)
    parser.add_argument("--val-limit", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_shard_info, val_shard_info = _prepare_shards(args)
    shard_elapsed = time.perf_counter() - t0

    train_ds = LinerSftDataset(args.out_dir / "train", max_audio_len=512)
    val_ds = LinerSftDataset(args.out_dir / "val", max_audio_len=512)
    if len(train_ds) < 8 or len(val_ds) < 4:
        raise RuntimeError(f"SFT 有效样本不足: train={len(train_ds)}, val={len(val_ds)}")

    sample_0 = train_ds[0]
    mert_dim = int(sample_0["audio_mert"].shape[-1])
    kin_dim = int(sample_0["audio_kin"].shape[-1])

    tok = ChoreographyTokenizer()
    m_cfg = LinerLMConfig(
        vocab_size=tok.vocab_size,
        mert_dim=mert_dim,
        kin_dim=kin_dim,
        d_model=192,
        n_heads=6,
        n_layers=4,
        dropout=0.1,
        max_seq_len=1024,
        max_audio_len=512,
        pad_id=tok.pad_id,
    )
    t_cfg = LinerTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=0.01,
        seed=args.seed,
        device="auto",
        g1_steps=160,
        run_pre_gates=True,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_train0 = time.perf_counter()
    model, report = train_liner_lm(
        train_ds,
        val_ds,
        model_cfg=m_cfg,
        train_cfg=t_cfg,
        tokenizer=tok,
        out_dir=args.out_dir,
    )
    train_elapsed = time.perf_counter() - t_train0
    peak_mib = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    sample = val_ds[0]
    dev = next(model.parameters()).device
    mert0 = sample["audio_mert"].unsqueeze(0).to(dev)
    kin0 = sample["audio_kin"].unsqueeze(0).to(dev)
    mask0 = torch.ones(mert0.shape[:2], dtype=torch.bool, device=dev)
    gen_prog, gen_ids = model.generate_program(
        mert0,
        kin0,
        mask0,
        tokenizer=tok,
        difficulty=float(sample["difficulty"]),
        total_beats=64.0,
        max_new_tokens=256,
        temperature=0.8,
    )
    compiled_lines = compile_working_lines(gen_prog)
    n_params = sum(p.numel() for p in model.parameters())

    summary: dict[str, Any] = {
        "device": report.device,
        "n_params": int(n_params),
        "peak_cuda_mib": peak_mib,
        "shard_build_s": round(shard_elapsed, 2),
        "train_elapsed_s": round(train_elapsed, 2),
        "shards": {
            "train": train_shard_info["train"],
            "val": val_shard_info["val"],
        },
        "best_epoch": report.best_epoch,
        "best_val_nll": report.best_val_nll,
        "val_unigram_nll": report.val_unigram_nll,
        "val_ratio": report.val_ratio,
        "val_audio_zero_nll": report.val_audio_zero_nll,
        "val_audio_zero_delta": report.val_audio_zero_delta,
        "all_gates_passed": report.gate_report.all_passed,
        "gate_report": asdict(report.gate_report),
        "train_losses": list(report.train_losses),
        "val_losses": list(report.val_losses),
        "checkpoint_path": report.checkpoint_path,
        "sample_val_generation": {
            "generated_tokens": len(gen_ids),
            "decoded_working_lines": len(compiled_lines),
            "decoded_sections": len(gen_prog.sections),
        },
    }
    summary_path = args.out_dir / "pilot_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
