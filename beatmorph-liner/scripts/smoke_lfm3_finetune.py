"""4-Gate Local GPU Smoke Test for LFM3-Omni-2B Q8_0 Direct Fine-Tuning & RLVR.

Runs sequentially on a single 8 GB GPU (RTX 5070 Laptop):
  Gate 1: Direct Q8_0 GGUF + mmproj load + live Text / Vision / Audio greedy sanity check
  Gate 2: G1 overfit gate with Multimodal (Audio + Vision) + Multi-turn Tool-Call DFT + LoRA+
  Gate 3: Critic-free, ref-free GSPO + Dr.GRPO live on-policy RLVR (Python sandbox + Director JSON)
  Gate 4: PEFT -> GGUF LoRA export + live `llama-server --lora` hot-load verification
"""

from __future__ import annotations

import base64
import gc
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import librosa
import torch
from beatmorph_liner.finetune.chat_format import format_lfm3_tool_call
from beatmorph_liner.finetune.gguf_export import export_lfm3_peft_to_gguf
from beatmorph_liner.finetune.q8_gguf_loader import (
    LFM3Q8Config,
    load_lfm3_omni_from_q8_gguf,
)
from beatmorph_liner.finetune.rewards import score_python_code_completion
from beatmorph_liner.finetune.trainer import (
    RLVRConfig,
    RLVRPromptItem,
    SFTConfig,
    SFTExample,
    run_rlvr_gspo_loop,
    run_sft_dft_loop,
)
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = Path("outputs/liner_finetune_smoke")
QWEN_RESEARCH = Path(r"D:\otherProject\qwen-omni-reserach")
LLAMA_SERVER_EXE = QWEN_RESEARCH / r"runtime\llama.cpp-b13335-vulkan\llama-server.exe"
LM_GGUF = QWEN_RESEARCH / r"models\LFM3-Omni-2B-GGUF\LFM3-Omni-2B-Q8_0.gguf"
MMPROJ_GGUF = QWEN_RESEARCH / r"models\LFM3-Omni-2B-GGUF\mmproj-LFM3-Omni-2B-Q8_0.gguf"
IMG_42 = QWEN_RESEARCH / r"results\number_42.png"
WAV_JFK = QWEN_RESEARCH / r"results\lfm3_info\audio\jfk.wav"


@torch.inference_mode()
def _greedy_reply(
    model: Any,  # noqa: ANN401
    processor: Any,  # noqa: ANN401
    messages: list[dict[str, Any]],
    max_new_tokens: int = 48,
) -> str:
    device = next(model.parameters()).device
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    prompt_len = int(inputs["input_ids"].shape[1])
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        generation_mode="text",
        do_sample=False,
    )
    seq_len = (
        int(out.sequence_lengths[0].item())
        if hasattr(out, "sequence_lengths")
        else int(out.sequences.shape[1])
    )
    return str(
        processor.tokenizer.decode(out.sequences[0, prompt_len:seq_len], skip_special_tokens=True)
    ).strip()


def _wait_for_server(base_url: str, timeout_s: float = 45.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy at {base_url} within {timeout_s}s")


def _http_chat(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:  # noqa: PLR0915
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    print("=== GATE 1: Direct Q8_0 GGUF + mmproj Load & Tri-Modal Sanity ===", flush=True)
    t0 = time.perf_counter()
    cfg = LFM3Q8Config(peft_mode="rslora", rank=16, lora_alpha=32.0, lora_dropout=0.05)
    model, processor, stats = load_lfm3_omni_from_q8_gguf(cfg)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Loaded in {load_s}s: {stats}", flush=True)
    assert len(stats.missing_active_keys) == 0, f"Missing active keys: {stats.missing_active_keys}"

    model.eval()
    txt_reply = _greedy_reply(
        model,
        processor,
        [
            {"role": "system", "content": "Respond with text."},
            {"role": "user", "content": "What is the capital of France? Answer in one word."},
        ],
        max_new_tokens=16,
    )
    print("  [Text]  capital of France ->", repr(txt_reply), flush=True)

    img = Image.open(IMG_42).convert("RGB")
    vis_reply = _greedy_reply(
        model,
        processor,
        [
            {"role": "system", "content": "Respond with text."},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": "图中的数字是多少？只回答数字。"},
                ],
            },
        ],
        max_new_tokens=16,
    )
    print("  [Vision] number_42.png ->", repr(vis_reply), flush=True)

    wav_16k, _sr = librosa.load(str(WAV_JFK), sr=16_000, mono=True)
    aud_reply = _greedy_reply(
        model,
        processor,
        [
            {"role": "system", "content": "Perform ASR in English."},
            {"role": "user", "content": [{"type": "audio", "audio": wav_16k}]},
        ],
        max_new_tokens=48,
    )
    print("  [Audio] jfk.wav ASR ->", repr(aud_reply), flush=True)

    gate1_ok = (
        ("paris" in txt_reply.lower())
        and ("42" in vis_reply)
        and ("country" in aud_reply.lower() or "fellow" in aud_reply.lower())
    )
    report["gate1"] = {
        "ok": gate1_ok,
        "load_s": load_s,
        "allocated_gib": stats.allocated_gib,
        "reserved_gib": stats.reserved_gib,
        "trainable_params": stats.trainable_params,
        "lora_layers": stats.lora_wrapped_layers,
        "text_reply": txt_reply,
        "vision_reply": vis_reply,
        "audio_reply": aud_reply,
    }
    print(f"GATE 1 RESULT: {'PASS' if gate1_ok else 'FAIL'}", flush=True)
    if not gate1_ok:
        (OUT_DIR / "smoke_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return 1

    print(
        "\n=== GATE 2: G1 Overfit Gate (Multimodal Audio+Vision + Multi-Turn Tool DFT) ===",
        flush=True,
    )
    short_wav = wav_16k[: 16_000 * 4]  # 4s clip for fast smoke
    smoke_tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact target text in choreography.py.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"},
                    },
                    "required": ["path", "target", "replacement"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compile_and_check",
                "description": "Compile and verify choreography.py.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    examples = [
        # 1. Audio-conditioned compact director JSON
        SFTExample(
            tag="director_audio",
            messages=[
                {
                    "role": "system",
                    "content": "Respond with text.\nOutput ONLY compact Phigros director JSON.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": short_wav},
                        {
                            "type": "text",
                            "text": "Song: 60s | User direction: minimalist pure classic.",
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": (
                        '{"artistic_concept": "Focused speech cadence with minimalist classic framing.", '
                        '"enable_extended": false, "palette_name": "monochrome_gold", "intensity_scale": 0.85}'
                    ),
                },
            ],
        ),
        # 2. Vision-conditioned visual review
        SFTExample(
            tag="vision_review",
            messages=[
                {"role": "system", "content": "Respond with text."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": "Inspect preview and respond with JSON verdict."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": '{"readable": true, "detected_number": 42, "action": "finish"}',
                },
            ],
        ),
        # 3. Multi-turn native tool-call FSM edit trace
        SFTExample(
            tag="fsm_multiturn",
            tools=smoke_tools,
            messages=[
                {
                    "role": "system",
                    "content": "Respond with text.\nYou edit BeatMorph choreography.py using exact tool calls.",
                },
                {
                    "role": "user",
                    "content": "Change alpha from 120 to 180 in choreography.py and compile.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "edit_file",
                                "arguments": {
                                    "path": "choreography.py",
                                    "target": "ALPHA = 120",
                                    "replacement": "ALPHA = 180",
                                },
                            }
                        }
                    ],
                },
                {"role": "tool", "content": '{"ok": true, "lines_changed": 1}'},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "compile_and_check", "arguments": {}}}],
                },
                {"role": "tool", "content": '{"ok": true, "legal": true, "notes_preserved": true}'},
                {
                    "role": "assistant",
                    "content": "Updated ALPHA to 180 and verified legal compilation.",
                },
            ],
        ),
    ]
    sft_res = run_sft_dft_loop(
        model,
        processor,
        examples,
        SFTConfig(
            loss_mode="dft",
            dft_floor=0.08,
            chunk_size=128,
            lr=1.5e-4,
            lora_plus_ratio=8.0,
            grad_accum_steps=3,
            num_steps=12,
            warmup_steps=2,
            log_every=3,
            save_dir=OUT_DIR / "sft_adapter",
        ),
    )
    print(
        f"SFT/DFT done in {sft_res.elapsed_s}s: NLL {sft_res.initial_nll:.4f} -> {sft_res.final_nll:.4f} "
        f"(drop={sft_res.nll_drop_ratio:.1%}), peak_alloc={sft_res.peak_alloc_gib:.2f} GiB, "
        f"peak_res={sft_res.peak_reserved_gib:.2f} GiB",
        flush=True,
    )
    gate2_ok = (sft_res.nll_drop_ratio >= 0.50) and (sft_res.peak_alloc_gib < 6.5)
    report["gate2"] = {
        "ok": gate2_ok,
        "initial_nll": sft_res.initial_nll,
        "final_nll": sft_res.final_nll,
        "nll_drop_ratio": sft_res.nll_drop_ratio,
        "peak_alloc_gib": sft_res.peak_alloc_gib,
        "peak_reserved_gib": sft_res.peak_reserved_gib,
        "elapsed_s": sft_res.elapsed_s,
    }
    print(f"GATE 2 RESULT: {'PASS' if gate2_ok else 'FAIL'}", flush=True)

    print("\n=== GATE 3: Critic-Free, Ref-Free GSPO + Dr.GRPO Live RLVR ===", flush=True)
    rl_prompts = [
        RLVRPromptItem(
            prompt_id="py_clamp_deg",
            messages=[
                {"role": "system", "content": "Respond with text. Output ONLY Python code."},
                {
                    "role": "user",
                    "content": (
                        "Write a Python function `wrap_deg(angle: float) -> float` that wraps any angle "
                        "in degrees into the half-open interval `[-180.0, 180.0)`."
                    ),
                },
            ],
            reward_fn=lambda txt: (
                score_python_code_completion(
                    txt,
                    test_code=(
                        "assert abs(wrap_deg(0.0) - 0.0) < 1e-6\n"
                        "assert abs(wrap_deg(180.0) - (-180.0)) < 1e-6\n"
                        "assert abs(wrap_deg(270.0) - (-90.0)) < 1e-6\n"
                        "assert abs(wrap_deg(-270.0) - 90.0) < 1e-6\n"
                    ),
                ).total
            ),
        ),
        RLVRPromptItem(
            prompt_id="py_mirror_x",
            messages=[
                {"role": "system", "content": "Respond with text. Output ONLY Python code."},
                {
                    "role": "user",
                    "content": (
                        "Write a Python function `mirror_pairs(xs: list[float]) -> list[tuple[float, float]]` "
                        "that returns `[(x, -x) for x in xs]` clamped to `[-675.0, 675.0]`."
                    ),
                },
            ],
            reward_fn=lambda txt: (
                score_python_code_completion(
                    txt,
                    test_code=(
                        "assert mirror_pairs([100.0, 900.0]) == [(100.0, -100.0), (675.0, -675.0)]\n"
                        "assert mirror_pairs([-800.0]) == [(-675.0, 675.0)]\n"
                    ),
                ).total
            ),
        ),
    ]
    rl_res = run_rlvr_gspo_loop(
        model,
        processor,
        rl_prompts,
        RLVRConfig(
            group_size=3,
            num_steps=3,
            max_new_tokens=96,
            temperature=0.8,
            lr=4e-5,
            kl_beta=0.02,
            save_dir=OUT_DIR / "rlvr_adapter",
        ),
    )
    for h in rl_res.history:
        print(
            f"  [RL step {h.step}] {h.prompt_id}: mean_r={h.mean_reward:.3f} max_r={h.max_reward:.3f} "
            f"std={h.reward_std:.3f} pg={h.pg_loss:.4f} kl={h.kl_loss:.5f} skip={h.skipped_zero_var} "
            f"alloc={h.peak_alloc_gib:.2f}GiB ({h.step_s:.1f}s)",
            flush=True,
        )
    gate3_ok = (
        (rl_res.steps_run == 3)
        and (rl_res.peak_alloc_gib < 6.8)
        and (rl_res.saved_adapter_dir is not None)
    )
    report["gate3"] = {
        "ok": gate3_ok,
        "steps_run": rl_res.steps_run,
        "peak_alloc_gib": rl_res.peak_alloc_gib,
        "peak_reserved_gib": rl_res.peak_reserved_gib,
        "elapsed_s": rl_res.elapsed_s,
        "history": [
            {
                "step": h.step,
                "prompt_id": h.prompt_id,
                "mean_reward": h.mean_reward,
                "max_reward": h.max_reward,
                "kl_loss": h.kl_loss,
                "skipped_zero_var": h.skipped_zero_var,
            }
            for h in rl_res.history
        ],
    }
    print(f"GATE 3 RESULT: {'PASS' if gate3_ok else 'FAIL'}", flush=True)

    print("\n=== GATE 4: GGUF LoRA Export + Live llama-server --lora Hot-Load ===", flush=True)
    # Release PyTorch GPU VRAM completely before launching llama-server!
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gguf_out = OUT_DIR / "smoke_lfm3_lora_f16.gguf"
    exp = export_lfm3_peft_to_gguf(OUT_DIR / "rlvr_adapter", gguf_out, out_dtype="f16")
    print(
        f"Exported GGUF LoRA: {exp.output_path} ({exp.file_size_bytes / 1e6:.2f} MB, "
        f"{exp.tensor_count} tensors, eff_alpha={exp.effective_gguf_alpha:.2f})",
        flush=True,
    )

    port = 18091
    base_url = f"http://127.0.0.1:{port}"
    srv_log = (OUT_DIR / "llama_server_lora_smoke.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(LLAMA_SERVER_EXE),
            "-m",
            str(LM_GGUF),
            "--mmproj",
            str(MMPROJ_GGUF),
            "--lora",
            str(gguf_out.resolve()),
            "--jinja",
            "--reasoning",
            "off",
            "-c",
            "4096",
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
        ],
        stdout=srv_log,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_server(base_url, timeout_s=45.0)
        # 1. Text + tool test
        r_txt = _http_chat(
            base_url,
            {
                "model": "local",
                "messages": [
                    {"role": "system", "content": "Respond with text."},
                    {
                        "role": "user",
                        "content": "What is the capital of France? Answer in one word.",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 16,
            },
        )
        srv_txt = str(r_txt["choices"][0]["message"].get("content") or "").strip()

        # 2. Vision test through llama-server WITH LoRA loaded
        img_b64 = base64.b64encode(IMG_42.read_bytes()).decode("ascii")
        r_vis = _http_chat(
            base_url,
            {
                "model": "local",
                "messages": [
                    {"role": "system", "content": "Respond with text."},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                            },
                            {"type": "text", "text": "图中的数字是多少？只回答数字。"},
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 16,
            },
        )
        srv_vis = str(r_vis["choices"][0]["message"].get("content") or "").strip()

        # 3. Audio test through llama-server WITH LoRA loaded
        aud_b64 = base64.b64encode(WAV_JFK.read_bytes()).decode("ascii")
        r_aud = _http_chat(
            base_url,
            {
                "model": "local",
                "messages": [
                    {"role": "system", "content": "Perform ASR in English."},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {"data": aud_b64, "format": "wav"},
                            }
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 48,
            },
        )
        srv_aud = str(r_aud["choices"][0]["message"].get("content") or "").strip()

        print("  [llama-server --lora Text]  ->", repr(srv_txt), flush=True)
        print("  [llama-server --lora Vision]->", repr(srv_vis), flush=True)
        print("  [llama-server --lora Audio] ->", repr(srv_aud), flush=True)
        gate4_ok = (
            bool(srv_txt)
            and ("42" in srv_vis)
            and ("country" in srv_aud.lower() or "fellow" in srv_aud.lower())
        )
        report["gate4"] = {
            "ok": gate4_ok,
            "gguf_bytes": exp.file_size_bytes,
            "tensor_count": exp.tensor_count,
            "effective_gguf_alpha": exp.effective_gguf_alpha,
            "server_text": srv_txt,
            "server_vision": srv_vis,
            "server_audio": srv_aud,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()

    print(f"GATE 4 RESULT: {'PASS' if report['gate4']['ok'] else 'FAIL'}", flush=True)
    (OUT_DIR / "smoke_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    all_ok = all(report[g]["ok"] for g in ("gate1", "gate2", "gate3", "gate4"))
    print(f"\n=== ALL 4 GATES: {'ALL PASS' if all_ok else 'FAILED'} ===", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    _ = format_lfm3_tool_call
    raise SystemExit(main())
