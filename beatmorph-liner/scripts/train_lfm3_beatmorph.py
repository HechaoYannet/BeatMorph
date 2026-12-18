"""End-to-end 2-stage low-VRAM fine-tuning & RLVR for LFM3-Omni-2B-Q8_0.

Stage 1: Quantization-Matched Q8_0 Direct Load + rsLoRA (all 142 tri-hybrid LM linear
         layers) + LoRA+ (lr_B = 8 * lr_A) + Dynamic Fine-Tuning (DFT) + Active-Token
         Chunked 128k Cross-Entropy across 4 curated zero-leakage pillars:
           - ModelScope Python coding + exact-patch traceback debugging
           - Real audio-conditioned Omni Director (non-test Phigros songs)
           - Real multi-turn ChoreographyFSMAgent trajectories (incl. PNG vision review)
           - Multimodal OCR/shape anti-forgetting replay

Stage 2A: Critic-free, reference-copy-free GSPO + Dr.GRPO + DAPO Clip-Higher RLVR on
          verifiable Python unit-test execution + real audio-conditioned Omni Director.

Stage 2B: Live multi-turn GiGPO + GSPO RLVR inside cloned jailed `ChoreoWorkspace`
          sandboxes (real `edit_file` + real subprocess `compile_and_check` + programmatic
          task checks + hierarchical episode & anchor-state step credit assignment).

Exports both Stage-1 and Stage-2 standalone ~32 MB GGUF LoRA adapters directly hot-loadable
onto `LFM3-Omni-2B-Q8_0.gguf` via `llama-server --lora`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from beatmorph_liner.finetune.dataset_builder import (
    FSM_COMPACT_SKILL_PROMPT,
    build_audio_director_dataset,
    build_fsm_agent_trajectories_and_rlvr_tasks,
    build_modelscope_python_and_patch_datasets,
    build_multimodal_replay_examples,
    discover_nontest_songs,
)
from beatmorph_liner.finetune.gguf_export import export_lfm3_peft_to_gguf
from beatmorph_liner.finetune.q8_gguf_loader import (
    LFM3Q8Config,
    load_lfm3_omni_from_q8_gguf,
)
from beatmorph_liner.finetune.trainer import (
    FSMRLVRConfig,
    RLVRConfig,
    SFTConfig,
    run_fsm_agent_gigpo_rlvr_loop,
    run_rlvr_gspo_loop,
    run_sft_dft_loop,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:  # noqa: PLR0912, PLR0915
    parser = argparse.ArgumentParser(
        description="Train BeatMorph LFM3-Omni-2B Q8_0 rsLoRA (DFT + GSPO/GiGPO RLVR)"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/liner_finetune_v2"))
    parser.add_argument("--sft-steps", type=int, default=110)
    parser.add_argument("--sft-grad-accum", type=int, default=4)
    parser.add_argument("--sft-lr", type=float, default=3.0e-5)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-plus-ratio", type=float, default=4.0)
    parser.add_argument("--rlvr-steps", type=int, default=12)
    parser.add_argument("--fsm-rlvr-steps", type=int, default=8)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== [1/4] Building Zero-Leakage 4-Pillar Dataset & Live RLVR Tasks ===", flush=True)
    t0 = time.perf_counter()
    songs = discover_nontest_songs(seed=args.seed)
    print(
        f"Discovered {len(songs)} non-test real Phigros songs (excluding fudahuang & 4 test IDs).",
        flush=True,
    )

    sft_cache = out_dir / "sft_examples_cache_v2.pt"
    dir_sft, dir_rlvr = build_audio_director_dataset(
        songs,
        n_sft_songs=32,
        n_rlvr_songs=6,
        seed=args.seed,
    )
    py_sft, py_rlvr = build_modelscope_python_and_patch_datasets(
        n_code_qa=180,
        n_patch_debug=60,
        seed=args.seed,
    )
    if sft_cache.is_file() and (out_dir / "rlvr_workspaces").is_dir():
        cached_fsm = torch.load(sft_cache, weights_only=False)
        raw_fsm = cached_fsm["fsm_sft"]
        fsm_sft = []
        for ex in raw_fsm:
            new_msgs = list(ex.messages)
            if new_msgs and new_msgs[0].get("role") == "system":
                new_msgs[0] = {"role": "system", "content": FSM_COMPACT_SKILL_PROMPT}
            # Downscale any cached preview image to <= 384x216 for 8 GB VRAM safety
            for mi, m in enumerate(new_msgs):
                if isinstance(m.get("content"), list):
                    patched = []
                    for part in m["content"]:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "image"
                            and hasattr(part.get("image"), "copy")
                        ):
                            im2 = part["image"].copy()
                            im2.thumbnail((384, 216))
                            patched.append({"type": "image", "image": im2})
                        else:
                            patched.append(part)
                    new_msgs[mi] = {**m, "content": patched}
            fsm_sft.append(type(ex)(messages=new_msgs, tools=ex.tools, tag=ex.tag))
        _, fsm_rlvr_tasks = build_fsm_agent_trajectories_and_rlvr_tasks(
            songs[30:44],
            out_dir / "rlvr_workspaces",
            n_sft_songs=0,
            n_rlvr_songs=4,
        )
        print(
            f"Loaded cached FSM SFT trajectories ({len(fsm_sft)}) from {sft_cache} (compact prompt)",
            flush=True,
        )
    else:
        fsm_sft, fsm_rlvr_tasks = build_fsm_agent_trajectories_and_rlvr_tasks(
            songs[38:52],
            out_dir / "rlvr_workspaces",
            n_sft_songs=8,
            n_rlvr_songs=4,
        )
        torch.save({"fsm_sft": fsm_sft}, sft_cache)
    replay_sft = build_multimodal_replay_examples(n_images=20, seed=args.seed)

    # Upsample high-value FSM agent & audio director examples slightly for balanced multi-task mix
    all_sft = list(py_sft) + list(dir_sft) + list(fsm_sft) * 2 + list(replay_sft)
    tag_counts = dict(Counter(ex.tag for ex in all_sft))
    data_s = round(time.perf_counter() - t0, 1)
    print(
        f"Dataset built in {data_s}s: total_sft={len(all_sft)} "
        f"(py+patch={len(py_sft)}, dir_audio={len(dir_sft)}, fsm_x2={len(fsm_sft) * 2}, replay={len(replay_sft)}), "
        f"rlvr_prompts={len(py_rlvr) + len(dir_rlvr)} (py={len(py_rlvr)}, dir={len(dir_rlvr)}), "
        f"fsm_gigpo_tasks={len(fsm_rlvr_tasks)}",
        flush=True,
    )

    print("\n=== [2/4] Loading LFM3-Omni-2B directly from Q8_0 GGUF + mmproj ===", flush=True)
    cfg = LFM3Q8Config(
        peft_mode="rslora", rank=args.rank, lora_alpha=args.lora_alpha, lora_dropout=0.05
    )
    model, processor, load_stats = load_lfm3_omni_from_q8_gguf(cfg)
    print(
        f"Loaded Q8_0 Omni: alloc={load_stats.allocated_gib:.2f}GiB, "
        f"trainable={load_stats.trainable_params:,}, lora_layers={load_stats.lora_wrapped_layers}, "
        f"missing={len(load_stats.missing_active_keys)}",
        flush=True,
    )
    assert len(load_stats.missing_active_keys) == 0

    print(
        f"\n=== [3/4] Stage 1: Multi-Task DFT + rsLoRA + LoRA+ ({args.sft_steps} steps x accum={args.sft_grad_accum}) ===",
        flush=True,
    )
    stage1_dir = out_dir / "stage1_dft_adapter"
    sft_res = run_sft_dft_loop(
        model,
        processor,
        all_sft,
        SFTConfig(
            loss_mode="dft",
            dft_floor=0.15,
            chunk_size=128,
            lr=args.sft_lr,
            lora_plus_ratio=args.lora_plus_ratio,
            weight_decay=0.02,
            grad_accum_steps=args.sft_grad_accum,
            num_steps=args.sft_steps,
            warmup_steps=max(8, args.sft_steps // 10),
            max_seq_len=2400,
            log_every=10,
            save_dir=stage1_dir,
            seed=args.seed,
        ),
    )
    for h in sft_res.history:
        if h.step == 1 or h.step % 15 == 0 or h.step == sft_res.steps_run:
            print(
                f"  [DFT step {h.step:3d}/{sft_res.steps_run}] loss={h.loss:.4f} nll={h.mean_nll:.4f} "
                f"prob={h.mean_prob:.3f} tok={h.n_tokens:4d} alloc={h.peak_alloc_gib:.2f}GiB ({h.step_s:.2f}s)",
                flush=True,
            )
    s1_gguf = export_lfm3_peft_to_gguf(
        stage1_dir,
        out_dir / "beatmorph_lfm3_stage1_dft_f16.gguf",
        out_dtype="f16",
        adapter_name="beatmorph-lfm3-omni-stage1-dft",
    )
    print(
        f"Stage-1 DFT finished in {sft_res.elapsed_s}s: NLL {sft_res.initial_nll:.4f} -> {sft_res.final_nll:.4f} "
        f"(drop={sft_res.nll_drop_ratio:.1%}), peak_alloc={sft_res.peak_alloc_gib:.2f}GiB, "
        f"exported={s1_gguf.output_path} ({s1_gguf.file_size_bytes / 1e6:.2f} MB)",
        flush=True,
    )

    print(
        f"\n=== [4A/4] Stage 2A: Critic-Free GSPO + Dr.GRPO RLVR (Python Sandbox + Real Audio Director, {args.rlvr_steps} steps) ===",
        flush=True,
    )
    # Interleave Python verifiable unit-test tasks and Audio-Conditioned Director tasks
    interleaved_rlvr = []
    for i in range(max(len(py_rlvr), len(dir_rlvr))):
        if i < len(py_rlvr):
            interleaved_rlvr.append(py_rlvr[i])
        if i < len(dir_rlvr):
            interleaved_rlvr.append(dir_rlvr[i])

    rl_a_dir = out_dir / "stage2a_gspo_adapter"
    rl_a_res = run_rlvr_gspo_loop(
        model,
        processor,
        interleaved_rlvr,
        RLVRConfig(
            group_size=4,
            num_steps=args.rlvr_steps,
            max_new_tokens=480,
            temperature=0.72,
            top_p=0.95,
            lr=1.5e-5,
            lora_plus_ratio=4.0,
            clip_low=0.20,
            clip_high=0.28,
            kl_beta=0.05,
            save_dir=rl_a_dir,
            seed=args.seed + 100,
        ),
    )
    for h in rl_a_res.history:
        print(
            f"  [GSPO {h.step:2d}/{rl_a_res.steps_run}] {h.prompt_id:22s} mean_r={h.mean_reward:+.3f} "
            f"max_r={h.max_reward:+.3f} std={h.reward_std:.3f} kl={h.kl_loss:.4f} gnorm={h.grad_norm:.3f} "
            f"skip={h.skipped_zero_var!s:5s} alloc={h.peak_alloc_gib:.2f}GiB ({h.step_s:.1f}s)",
            flush=True,
        )

    print(
        f"\n=== [4B/4] Stage 2B: Live Multi-Turn ChoreographyFSMAgent GiGPO + GSPO RLVR ({args.fsm_rlvr_steps} steps) ===",
        flush=True,
    )
    stage2_dir = out_dir / "stage2_rlvr_adapter"
    rl_b_res = run_fsm_agent_gigpo_rlvr_loop(
        model,
        processor,
        fsm_rlvr_tasks,
        FSMRLVRConfig(
            group_size=3,
            num_steps=args.fsm_rlvr_steps,
            max_turns=6,
            max_new_tokens_per_turn=384,
            temperature=0.68,
            top_p=0.95,
            lr=1.5e-5,
            lora_plus_ratio=4.0,
            episode_weight=0.65,
            clip_low=0.20,
            clip_high=0.28,
            kl_beta=0.05,
            save_dir=stage2_dir,
            seed=args.seed + 200,
        ),
    )
    for h in rl_b_res.history:
        print(
            f"  [GiGPO {h.step:2d}/{rl_b_res.steps_run}] {h.prompt_id:34s} mean_r={h.mean_reward:+.3f} "
            f"max_r={h.max_reward:+.3f} std={h.reward_std:.3f} kl={h.kl_loss:.4f} gnorm={h.grad_norm:.3f} "
            f"skip={h.skipped_zero_var!s:5s} alloc={h.peak_alloc_gib:.2f}GiB ({h.step_s:.1f}s)",
            flush=True,
        )

    s2_gguf = export_lfm3_peft_to_gguf(
        stage2_dir,
        out_dir / "beatmorph_lfm3_v1_rlvr_f16.gguf",
        out_dtype="f16",
        adapter_name="beatmorph-lfm3-omni-v1-rlvr",
    )

    report: dict[str, Any] = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        "dataset": {
            "build_s": data_s,
            "sft_total": len(all_sft),
            "tag_counts": tag_counts,
            "rlvr_py": len(py_rlvr),
            "rlvr_dir": len(dir_rlvr),
            "fsm_gigpo_tasks": len(fsm_rlvr_tasks),
        },
        "load_stats": {
            "allocated_gib": load_stats.allocated_gib,
            "reserved_gib": load_stats.reserved_gib,
            "trainable_params": load_stats.trainable_params,
            "lora_wrapped_layers": load_stats.lora_wrapped_layers,
        },
        "stage1_dft": {
            "steps": sft_res.steps_run,
            "initial_nll": sft_res.initial_nll,
            "final_nll": sft_res.final_nll,
            "nll_drop_ratio": sft_res.nll_drop_ratio,
            "peak_alloc_gib": sft_res.peak_alloc_gib,
            "peak_reserved_gib": sft_res.peak_reserved_gib,
            "elapsed_s": sft_res.elapsed_s,
            "gguf_path": str(s1_gguf.output_path),
            "gguf_mb": round(s1_gguf.file_size_bytes / 1e6, 2),
        },
        "stage2a_gspo": {
            "steps": rl_a_res.steps_run,
            "mean_reward_first_half": rl_a_res.mean_reward_first_half,
            "mean_reward_second_half": rl_a_res.mean_reward_second_half,
            "peak_alloc_gib": rl_a_res.peak_alloc_gib,
            "peak_reserved_gib": rl_a_res.peak_reserved_gib,
            "elapsed_s": rl_a_res.elapsed_s,
            "history": [
                {
                    "step": h.step,
                    "prompt_id": h.prompt_id,
                    "mean_reward": h.mean_reward,
                    "max_reward": h.max_reward,
                    "kl_loss": h.kl_loss,
                    "grad_norm": h.grad_norm,
                    "skipped": h.skipped_zero_var,
                }
                for h in rl_a_res.history
            ],
        },
        "stage2b_gigpo_fsm": {
            "steps": rl_b_res.steps_run,
            "mean_reward_first_half": rl_b_res.mean_reward_first_half,
            "mean_reward_second_half": rl_b_res.mean_reward_second_half,
            "peak_alloc_gib": rl_b_res.peak_alloc_gib,
            "peak_reserved_gib": rl_b_res.peak_reserved_gib,
            "elapsed_s": rl_b_res.elapsed_s,
            "gguf_path": str(s2_gguf.output_path),
            "gguf_mb": round(s2_gguf.file_size_bytes / 1e6, 2),
            "history": [
                {
                    "step": h.step,
                    "prompt_id": h.prompt_id,
                    "mean_reward": h.mean_reward,
                    "max_reward": h.max_reward,
                    "kl_loss": h.kl_loss,
                    "grad_norm": h.grad_norm,
                    "skipped": h.skipped_zero_var,
                }
                for h in rl_b_res.history
            ],
        },
    }
    report_path = out_dir / "train_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== TRAINING COMPLETE in {report['total_elapsed_s']}s -> {report_path} ===", flush=True
    )

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
