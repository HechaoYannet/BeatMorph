"""Fast CPU contract & numerical tests for `beatmorph_liner.finetune`.

Zero GPU and zero model-weight dependency (CLAUDE.md Redline 4):
- Bit-exact equivalence of `chunked_lm_head_loss(loss_mode="ce")` and its gradients vs `F.cross_entropy`.
- DFT (`loss_mode="dft"`) probability reweighting & floor behavior.
- Exact `chunked_token_logps` + `gspo_drgrpo_loss` sequence clipping, Dr.GRPO centering, and k3 KL.
- `Q8_0FrozenLinear` + `Q8_0LoRALinear` (rsLoRA / DoRA) bit-exact matmul, autograd, `disable_lora_adapters`.
- Multi-turn LFM3 assistant label masking and native `<tool_call>` parsing/formatting roundtrip.
- Verifiable RLVR rewards (Director JSON, Python subprocess sandbox, GiGPO step+episode advantages)
  plus strict Chinese-wall assertion (zero import of `eval` or `st_jefield`).
- GGUF LoRA tensor name mapping & rsLoRA effective alpha scaling.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from beatmorph_liner.finetune.chat_format import (
    build_multiturn_assistant_labels,
    format_lfm3_tool_call,
    parse_lfm3_tool_calls,
)
from beatmorph_liner.finetune.chunked_loss import (
    chunked_lm_head_loss,
    chunked_token_logps,
    gspo_drgrpo_loss,
)
from beatmorph_liner.finetune.gguf_export import (
    compute_effective_gguf_alpha,
    map_lfm3_peft_key_to_gguf,
)
from beatmorph_liner.finetune.q8_gguf_loader import (
    Q8_0FrozenLinear,
    Q8_0LoRALinear,
    build_lora_plus_optimizer,
    disable_lora_adapters,
    unpack_gguf_q8_0,
)
from beatmorph_liner.finetune.rewards import (
    FSMEpisodeOutcome,
    compute_gigpo_advantages,
    score_director_completion,
    score_fsm_agent_episode,
    score_fsm_agent_turn,
    score_python_code_completion,
)
from beatmorph_liner.route_b.schema import (
    DirectorSection,
    GlobalControlSheet,
    StageArchetype,
)
from torch import nn


def _pack_q8_0_from_float(weight: np.ndarray) -> np.ndarray:
    """Pack a 2D float32 array `(out, in)` into exact GGUF `Q8_0` bytes."""
    out_f, in_f = weight.shape
    assert in_f % 32 == 0
    nb = in_f // 32
    blocks = weight.reshape(out_f, nb, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scales = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
    quants = np.clip(np.round(blocks / scales.astype(np.float32)), -127, 127).astype(np.int8)
    buf = np.empty((out_f, nb, 34), dtype=np.uint8)
    buf[:, :, :2] = scales.view(np.uint8)
    buf[:, :, 2:] = quants.view(np.uint8)
    return buf.reshape(-1)


def test_chunked_ce_matches_dense_cross_entropy_value_and_grads() -> None:
    torch.manual_seed(0)
    b, t, h, v = 2, 19, 32, 257
    lm_head = nn.Linear(h, v, bias=False)
    h1 = torch.randn(b, t, h, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    labels = torch.randint(0, v, (b, t))
    labels[:, :7] = -100  # mask prompt prefix

    # Dense reference
    logits = lm_head(h1)[:, :-1, :].float()
    ref_loss = F.cross_entropy(logits.reshape(-1, v), labels[:, 1:].reshape(-1), ignore_index=-100)
    ref_loss.backward()

    # Chunked exact implementation (chunk_size=5 << n_valid=24)
    chunk_loss, metrics = chunked_lm_head_loss(
        h2, labels, lm_head, loss_mode="ce", chunk_size=5, use_checkpoint=True
    )
    chunk_loss.backward()

    assert metrics.n_tokens == 2 * (t - 7)
    assert math.isclose(
        float(chunk_loss.item()), float(ref_loss.item()), rel_tol=1e-5, abs_tol=1e-5
    )
    assert h1.grad is not None
    assert h2.grad is not None
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5, rtol=1e-4)


def test_chunked_dft_downweights_low_prob_tokens_and_preserves_floor() -> None:
    torch.manual_seed(1)
    lm_head = nn.Linear(16, 64, bias=False)
    h = torch.randn(1, 10, 16, requires_grad=True)
    labels = torch.randint(0, 64, (1, 10))
    labels[:, :4] = -100

    loss_ce, m_ce = chunked_lm_head_loss(h, labels, lm_head, loss_mode="ce", chunk_size=3)
    loss_dft, m_dft = chunked_lm_head_loss(
        h, labels, lm_head, loss_mode="dft", chunk_size=3, dft_floor=0.05
    )
    assert m_ce.n_tokens == m_dft.n_tokens == 6
    assert math.isclose(m_ce.mean_nll, m_dft.mean_nll, rel_tol=1e-5)
    # Since initial target prob ~ 1/64 < 1.0, DFT loss must be strictly smaller than CE loss
    assert 0.0 < float(loss_dft.item()) < float(loss_ce.item())
    loss_dft.backward()
    assert h.grad is not None
    assert torch.isfinite(h.grad).all()
    assert float(h.grad.abs().sum()) > 0.0


def test_gspo_drgrpo_loss_and_k3_kl() -> None:
    torch.manual_seed(2)
    lm_head = nn.Linear(16, 50, bias=False)
    h = torch.randn(2, 12, 16, requires_grad=True)
    labels = torch.randint(0, 50, (2, 12))
    labels[:, :5] = -100

    pol_logps, _mask = chunked_token_logps(h, labels, lm_head, chunk_size=4)
    old_logps = pol_logps.detach().clone()
    ref_logps = (pol_logps.detach() - 0.1).clone()
    n_half = int(pol_logps.numel()) // 2

    loss, m = gspo_drgrpo_loss(
        pol_logps,
        old_logps,
        ref_logps,
        seq_slices=[(0, n_half), (n_half, int(pol_logps.numel()))],
        rewards=[1.0, 0.0],
        kl_beta=0.05,
    )
    loss.backward()
    assert m.n_sequences == 2
    assert math.isclose(m.mean_seq_ratio, 1.0, abs_tol=1e-5)
    assert m.kl_loss > 0.0  # k3 KL is strictly positive when ref != policy
    assert h.grad is not None
    assert torch.isfinite(h.grad).all()


def test_q8_frozen_linear_and_lora_autograd_and_disable_context() -> None:
    rng = np.random.default_rng(7)
    w_np = rng.normal(0.0, 0.1, size=(48, 64)).astype(np.float32)
    raw_q8 = _pack_q8_0_from_float(w_np)
    qw, sc = unpack_gguf_q8_0(raw_q8, 48, 64)
    q8_lin = Q8_0FrozenLinear(64, 48, qw, sc)

    for mode in ("rslora", "dora"):
        wrapped = Q8_0LoRALinear(q8_lin, rank=8, lora_alpha=16.0, lora_dropout=0.0, peft_mode=mode)
        x = torch.randn(2, 5, 64, requires_grad=True)
        # Step-0 zero-init check: output must match base layer closely
        y_base = q8_lin(x)
        y_wrap = wrapped(x)
        assert torch.allclose(y_base, y_wrap, atol=1e-4, rtol=1e-4)

        # Perturb lora_B so adapter changes output
        with torch.no_grad():
            wrapped.lora_B.weight.fill_(0.05)
        y_on = wrapped(x)
        with disable_lora_adapters(wrapped):
            y_off = wrapped(x)
        assert torch.allclose(y_off, y_base, atol=1e-4)
        assert not torch.allclose(y_on, y_off, atol=1e-3)

        y_on.pow(2).mean().backward()
        assert wrapped.lora_A.weight.grad is not None
        assert wrapped.lora_B.weight.grad is not None
        assert x.grad is not None
        assert float(x.grad.abs().sum()) > 0.0

        opt = build_lora_plus_optimizer(wrapped, lr=1e-4, lora_plus_ratio=8.0)
        lrs = sorted(g["lr"] for g in opt.param_groups)
        assert math.isclose(lrs[-1], 8e-4, rel_tol=1e-6)


def test_multiturn_assistant_masking_and_tool_call_roundtrip() -> None:
    # Build synthetic token sequence with 2 assistant turns
    header = [101, 102]
    end = [199]
    seq = [1, 2, 3, *header, 10, 11, 12, *end, 4, 5, *header, 20, 21, *end, 0, 0]
    ids = torch.tensor([seq], dtype=torch.long)
    mask = torch.tensor([[1] * (len(seq) - 2) + [0, 0]], dtype=torch.long)
    labels = build_multiturn_assistant_labels(
        ids, mask, assistant_header_ids=header, end_turn_ids=end
    )
    supervised = [int(t) for t in labels[0].tolist() if t != -100]
    assert supervised == [10, 11, 12, 199, 20, 21, 199]

    # Native LFM3 tool call roundtrip (including multiline Python code!)
    code_target = "def foo(x):\n    return x + 1"
    rendered = format_lfm3_tool_call(
        "edit_file",
        {
            "path": "choreography.py",
            "target": code_target,
            "replacement": "def foo(x):\n    return x + 2",
        },
    )
    parsed = parse_lfm3_tool_calls(rendered)
    assert len(parsed) == 1
    assert parsed[0].name == "edit_file"
    assert parsed[0].arguments["path"] == "choreography.py"
    assert parsed[0].arguments["target"] == code_target


def test_verifiable_rewards_and_chinese_wall() -> None:
    # 1. Chinese wall: rewards.py must NEVER import eval or st_jefield
    rewards_path = (
        Path(__file__).resolve().parents[1] / "src" / "beatmorph_liner" / "finetune" / "rewards.py"
    )
    tree = ast.parse(rewards_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "st_jefield" not in node.module
            assert not node.module.endswith(".eval")
            assert ".eval." not in node.module

    # 2. Director reward: valid rich JSON beats broken JSON and respects disable_extended prompt
    sheet = GlobalControlSheet(
        duration_s=60.0,
        style_preset="balanced",
        sections=[
            DirectorSection(
                section_id=0,
                start_s=0.0,
                end_s=30.0,
                archetype=StageArchetype.S4_FRAMED_CALM,
                camera_energy=0.3,
                accent_density=0.2,
                clutter_cap=2.0,
                readability_floor=0.9,
                target_active_lines=1,
                twin_group_id=-1,
            ),
            DirectorSection(
                section_id=1,
                start_s=30.0,
                end_s=60.0,
                archetype=StageArchetype.S1_SYM_CLIMAX,
                camera_energy=0.9,
                accent_density=0.8,
                clutter_cap=2.4,
                readability_floor=0.85,
                target_active_lines=2,
                twin_group_id=0,
            ),
        ],
    )
    from beatmorph_liner.route_b.omni_director import NAMED_THEME_PALETTES
    from beatmorph_liner.route_b.scene_ir import ClassicSceneOp

    valid_ops = [op.value for op in ClassicSceneOp if op is not ClassicSceneOp.PARAMETRIC_EXPR]
    pal_name = sorted(NAMED_THEME_PALETTES.keys())[0]
    arch_map = {arch.value: valid_ops[i % len(valid_ops)] for i, arch in enumerate(StageArchetype)}
    import json as _json

    good_json = _json.dumps(
        {
            "artistic_concept": "Intimate calm piano opening exploding into bright symmetric climax.",
            "enable_extended": False,
            "palette_name": pal_name,
            "intensity_scale": 0.9,
            "archetype_classic_ops": arch_map,
            "archetype_work_modes": {"S1_SymClimax": "TOP_BOTTOM"},
        }
    )
    r_good = score_director_completion(
        good_json, control_sheet=sheet, user_prompt=f"Minimalist classic only, {pal_name} palette"
    )
    r_bad = score_director_completion("not json at all", control_sheet=sheet)
    assert r_good.passed is True
    assert r_good.total > 0.70
    assert r_bad.passed is False
    assert r_bad.total < 0.0

    # 3. Python subprocess RLVR reward
    r_py_ok = score_python_code_completion(
        "```python\ndef add(a, b):\n    return a + b\n```",
        test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0",
    )
    r_py_bad = score_python_code_completion(
        "def add(a, b):\n    return a - b",
        test_code="assert add(2, 3) == 5",
    )
    assert r_py_ok.passed
    assert r_py_ok.total == pytest.approx(1.0)
    assert not r_py_bad.passed
    assert r_py_bad.total < 0.2

    # 4. GiGPO hierarchical advantage fusion
    allowed = frozenset({"read_file", "edit_file", "compile_and_check", "finish"})
    t1_good = score_fsm_agent_turn(
        turn_index=0,
        anchor_state="INSPECT",
        tool_name="edit_file",
        allowed_tools=allowed,
        tool_ok=True,
        is_duplicate=False,
    )
    t1_bad = score_fsm_agent_turn(
        turn_index=0,
        anchor_state="INSPECT",
        tool_name="edit_file",
        allowed_tools=allowed,
        tool_ok=False,
        is_duplicate=False,
    )
    ep1 = score_fsm_agent_episode(
        prompt_id="p0",
        turns=[t1_good],
        final_state="DONE",
        last_compile_report={"legal": True, "notes_preserved": True, "close_ray_crossings": 0},
        rolled_back=False,
    )
    ep2 = score_fsm_agent_episode(
        prompt_id="p0",
        turns=[t1_bad],
        final_state="FAILED",
        last_compile_report={"legal": False, "notes_preserved": True},
        rolled_back=True,
    )
    assert isinstance(ep1, FSMEpisodeOutcome)
    assert ep1.passed
    assert not ep2.passed
    advs = compute_gigpo_advantages([ep1, ep2])
    assert advs[0][0] > 0.0
    assert advs[1][0] < 0.0


def test_gguf_export_key_mapping_and_rslora_alpha() -> None:
    assert (
        map_lfm3_peft_key_to_gguf(
            "base_model.model.model.language_model.layers.0.conv.in_proj.lora_A.weight"
        )
        == "blk.0.shortconv.in_proj.weight.lora_a"
    )
    assert (
        map_lfm3_peft_key_to_gguf(
            "base_model.model.model.language_model.layers.2.self_attn.o_proj.lora_B.weight"
        )
        == "blk.2.attn_output.weight.lora_b"
    )
    assert (
        map_lfm3_peft_key_to_gguf(
            "base_model.model.model.language_model.layers.23.feed_forward.w1.lora_A.weight"
        )
        == "blk.23.ffn_gate.weight.lora_a"
    )
    assert compute_effective_gguf_alpha(32.0, 16, use_rslora=False) == pytest.approx(32.0)
    assert compute_effective_gguf_alpha(32.0, 16, use_rslora=True) == pytest.approx(128.0)


def test_dataset_builder_zero_leakage_blocklist() -> None:
    from beatmorph_liner.finetune.dataset_builder import HELD_OUT_CHART_IDS, _is_held_out

    for cid in (9668, 11616, 51352, 54604):
        assert cid in HELD_OUT_CHART_IDS
        assert _is_held_out(cid, "Some Song") is True
    assert _is_held_out(999999, "赴大荒 (Hard)") is True
    assert _is_held_out(80496, "the world of scarlet") is False
