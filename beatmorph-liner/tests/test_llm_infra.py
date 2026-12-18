"""编排 LLM 词表、原生听觉交叉注意力模型、G1/G3/G4 门禁与 PEFT LoRA 桥接单元测试。"""

from __future__ import annotations

import torch
from beatmorph_liner.compiler import compile_working_lines
from beatmorph_liner.dsl import ChoreographyProgram, ScalarSegment, WorkingLineSpec
from beatmorph_liner.llm import (
    AudioChoreographyLM,
    ChoreographyTokenizer,
    HFChoreographyLoRABridge,
    LinerLMConfig,
    LinerSftBatch,
    collate_liner_sft,
    run_all_gates,
)


def _sample_program(total_beats: float = 32.0) -> ChoreographyProgram:
    return ChoreographyProgram(
        total_beats=total_beats,
        working_lines=(
            WorkingLineSpec(
                slot_id=0,
                is_cover=0,
                y_norm=(
                    ScalarSegment(
                        start_beat=0.0,
                        end_beat=16.0,
                        start_val=-0.6,
                        end_val=-0.5,
                        easing_type=1,
                    ),
                    ScalarSegment(
                        start_beat=16.0,
                        end_beat=total_beats,
                        start_val=-0.5,
                        end_val=-0.6,
                        easing_type=6,
                    ),
                ),
                speed=(
                    ScalarSegment(
                        start_beat=0.0,
                        end_beat=total_beats,
                        start_val=10.0,
                        end_val=10.0,
                        easing_type=1,
                    ),
                ),
            ),
        ),
    )


def _make_batch(tok: ChoreographyTokenizer, n: int = 4) -> LinerSftBatch:
    prog = _sample_program()
    ids = torch.tensor(tok.encode(prog, difficulty=14.0), dtype=torch.long)
    items = [
        {
            "audio_mert": torch.randn(24, 32),
            "audio_kin": torch.randn(24, 4),
            "token_ids": ids,
            "difficulty": 14.0,
        }
        for _ in range(n)
    ]
    return collate_liner_sft(items, pad_id=tok.pad_id)


def test_tokenizer_roundtrip_and_fault_tolerant_decode() -> None:
    tok = ChoreographyTokenizer()
    prog = _sample_program()
    ids = tok.encode(prog, difficulty=14.0, include_sections=False)
    decoded = tok.decode(ids, total_beats=32.0)
    assert len(decoded.working_lines) == 1
    assert abs(decoded.working_lines[0].y_norm[0].start_val - (-0.6)) <= 0.03

    # 随机噪声与中途截断依然能合法解码编译
    corrupted = [tok.bos_id, *ids[2 : len(ids) // 2], tok.vocab_size - 1, tok.pad_id]
    safe_prog = tok.decode(corrupted, total_beats=32.0)
    compiled = compile_working_lines(safe_prog)
    assert len(compiled) >= 1

    # 同一轨道重复进入与非整拍结尾截断仍应保持严格单调非重叠
    reentry_tokens = [
        tok.token_to_id["<WORK_0>"],
        tok.token_to_id["<TRK_Y>"],
        tok.token_to_id["<SEG>"],
        tok.token_to_id["<DB_000>"],
        tok.token_to_id["<SUB_00>"],
        tok.token_to_id["<DB_120>"],
        tok.token_to_id["<SUB_00>"],
        tok.token_to_id["<POS_020>"],
        tok.token_to_id["<POS_040>"],
        tok.token_to_id["<EASE_01>"],
        tok.token_to_id["<TRK_Y>"],
        tok.token_to_id["<SEG>"],
        tok.token_to_id["<DB_000>"],
        tok.token_to_id["<SUB_00>"],
        tok.token_to_id["<DB_004>"],
        tok.token_to_id["<SUB_00>"],
        tok.token_to_id["<POS_040>"],
        tok.token_to_id["<POS_050>"],
        tok.token_to_id["<EASE_01>"],
    ]
    reentry_prog = tok.decode(reentry_tokens, total_beats=108.6333)
    assert len(compile_working_lines(reentry_prog)) == 1


def test_audio_choreography_lm_passes_g1_g3_g4_and_generates() -> None:
    torch.manual_seed(0)
    tok = ChoreographyTokenizer()
    batch = _make_batch(tok, n=4)
    cfg = LinerLMConfig(
        vocab_size=tok.vocab_size,
        mert_dim=32,
        kin_dim=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=128,
        max_audio_len=64,
        pad_id=tok.pad_id,
    )
    model = AudioChoreographyLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(60):
        opt.zero_grad()
        loss, _ = model.compute_nll(batch)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()

    report = run_all_gates(
        model,
        lambda: AudioChoreographyLM(cfg),
        batch,
        [batch],
        tok,
        g1_steps=45,
        require_audio_delta=False,
    )
    assert report.g1_passed
    assert report.g3_passed
    assert report.g4_passed
    assert report.all_passed

    prog, gen_ids = model.generate_program(
        batch.audio_mert[0],
        batch.audio_kin[0],
        batch.audio_mask[0],
        tokenizer=tok,
        total_beats=32.0,
        max_new_tokens=32,
    )
    assert len(gen_ids) >= 3
    assert len(prog.working_lines) >= 1


def test_hf_peft_lora_bridge_with_in_memory_gpt2() -> None:
    from transformers import GPT2Config, GPT2LMHeadModel

    tok = ChoreographyTokenizer()
    base_cfg = GPT2Config(
        vocab_size=64,
        n_positions=128,
        n_embd=32,
        n_layer=1,
        n_head=2,
        bos_token_id=tok.bos_id,
        eos_token_id=tok.eos_id,
        pad_token_id=tok.pad_id,
    )
    base_lm = GPT2LMHeadModel(base_cfg)  # type: ignore[no-untyped-call]
    bridge = HFChoreographyLoRABridge(
        base_lm,
        tokenizer=tok,
        mert_dim=32,
        kin_dim=4,
        n_prefix_tokens=4,
        lora_r=4,
        lora_alpha=8,
        target_modules=("c_attn",),
    )
    counts = bridge.trainable_parameter_counts()
    assert 0 < counts["trainable"] < counts["total"]

    inp = torch.randint(0, 64, (2, 10))
    mert = torch.randn(2, 12, 32)
    kin = torch.randn(2, 12, 4)
    out = bridge(inp, mert, kin, labels=inp)
    assert out.loss is not None
    out.loss.backward()

    has_prefix_grad = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in bridge.audio_prefix_proj.parameters()
    )
    assert has_prefix_grad

    gen = bridge.generate_tokens(mert[:1], kin[:1], inp[:1, :4], max_new_tokens=6)
    assert gen.shape[1] >= 4
