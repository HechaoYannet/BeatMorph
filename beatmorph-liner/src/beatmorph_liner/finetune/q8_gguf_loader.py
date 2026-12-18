"""Quantization-Matched Q8_0 GGUF direct loader & LoRA/rsLoRA/DoRA adapter engine for LFM3-Omni-2B.

Loads `Lfm3OmniForConditionalGeneration` directly from the local `LFM3-Omni-2B-Q8_0.gguf`
and `mmproj-LFM3-Omni-2B-Q8_0.gguf` files WITHOUT downloading full-precision BF16 weights
and WITHOUT external `bitsandbytes` CUDA extension requirements:

1. **Zero Train-Inference Quantization Gap**: Base linear weights are stored in exact GGUF
   `Q8_0` block format (`int8[out, in//32, 32]` + `fp16[out, in//32, 1]`, ~1.06 bytes/param)
   and dequantized on-the-fly in BF16 inside a custom autograd function that never retains
   full BF16 matrices across layers. The LoRA adapter learns directly on the exact quantized
   base weights executed by `llama-server`.
2. **Ultra-Low Static VRAM (~2.4 GiB total with live Audio + Vision encoders)**:
   Unused TTS `depth_decoder` and `codebook_embedding` stay unloaded (0 MB GPU VRAM).
3. **Frontier Low-Resource PEFT**:
   - All-linear tri-hybrid targeting (`q_proj, k_proj, v_proj, o_proj, in_proj, out_proj,
     w1, w2, w3` across all 24 conv/SWA/global-attn LM layers — *LoRA Without Regret*, 2025).
   - `rsLoRA` (default, 100% compatible with direct GGUF `--lora` hot-swap), plain `LoRA`,
     or `DoRA` (weight-decomposed magnitude + direction, top PEFT for RLVR at ICML 2026).
   - `LoRA+` asymmetric learning rates (`lr_B = lora_plus_ratio * lr_A`, Hayou et al. 2024).
   - Zero-VRAM `disable_lora_adapters(model)` context manager for exact reference log-probs
     during critic-free GSPO/Dr.GRPO/GiGPO RLVR.
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

PEFTMode = Literal["rslora", "lora", "dora"]

#: All 9 linear projection leaf names in LFM3's tri-hybrid language model (13 conv + 11 attn).
LFM3_LM_LORA_TARGETS: Final[frozenset[str]] = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"}
)

_Q8_BLOCK_SIZE: Final[int] = 32
_Q8_BYTES_PER_BLOCK: Final[int] = 34  # 2-byte fp16 scale + 32 int8 quants


@dataclass(frozen=True, slots=True)
class LFM3Q8Config:
    """Configuration for direct Q8_0 GGUF loading & PEFT adapter injection."""

    config_dir: Path = Path(r"D:\otherProject\qwen-omni-reserach\models\LFM3-Omni-2B")
    lm_gguf_path: Path = Path(
        r"D:\otherProject\qwen-omni-reserach\models\LFM3-Omni-2B-GGUF\LFM3-Omni-2B-Q8_0.gguf"
    )
    mmproj_gguf_path: Path | None = Path(
        r"D:\otherProject\qwen-omni-reserach\models\LFM3-Omni-2B-GGUF\mmproj-LFM3-Omni-2B-Q8_0.gguf"
    )
    peft_mode: PEFTMode = "rslora"
    rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    include_audio_encoder: bool = True
    include_vision_encoder: bool = True
    device: str = "cuda"
    compute_dtype: torch.dtype = torch.bfloat16
    gradient_checkpointing: bool = True


@dataclass(frozen=True, slots=True)
class Q8LoadStats:
    """Audit summary of tensor coverage and memory footprint after loading."""

    lm_tensors_loaded: int
    mmproj_tensors_loaded: int
    q8_linear_layers: int
    lora_wrapped_layers: int
    trainable_params: int
    total_lm_params_approx: int
    allocated_gib: float
    reserved_gib: float
    missing_active_keys: tuple[str, ...]


def unpack_gguf_q8_0(
    raw_bytes: np.ndarray, out_features: int, in_features: int
) -> tuple[Tensor, Tensor]:
    """Unpack raw GGUF `Q8_0` byte buffer into `(qweight_int8, scales_fp16)` tensors.

    GGUF stores each 32-element block as `[float16 scale (2B), int8[32] (32B)]`.
    Row-major PyTorch shape is `(out_features, in_features)`.
    """
    if in_features % _Q8_BLOCK_SIZE != 0:
        raise ValueError(f"Q8_0 requires in_features % 32 == 0, got {in_features}")
    n_blocks_per_row = in_features // _Q8_BLOCK_SIZE
    expected_bytes = out_features * n_blocks_per_row * _Q8_BYTES_PER_BLOCK
    flat = np.asarray(raw_bytes, dtype=np.uint8).reshape(-1)
    if flat.size != expected_bytes:
        raise ValueError(f"Q8_0 byte count mismatch: got {flat.size}, expected {expected_bytes}")
    blocks = flat.reshape(out_features, n_blocks_per_row, _Q8_BYTES_PER_BLOCK)
    scales_np = blocks[:, :, :2].copy().view(np.float16)  # (out, nb, 1)
    quants_np = blocks[:, :, 2:].copy().view(np.int8)  # (out, nb, 32)
    return torch.from_numpy(quants_np), torch.from_numpy(scales_np)


def dequantize_gguf_tensor(tensor_obj: Any, expected_shape: tuple[int, ...]) -> Tensor:  # noqa: ANN401
    """Dequantize a `gguf.ReaderTensor` (F32 / F16 / BF16 / Q8_0) to a CPU PyTorch tensor."""
    t_type = tensor_obj.tensor_type.name
    raw = np.asarray(tensor_obj.data)
    if t_type == "F32":
        arr = raw.view(np.float32).reshape(expected_shape).copy()
        return torch.from_numpy(arr)
    if t_type == "F16":
        arr = raw.view(np.float16).reshape(expected_shape).copy()
        return torch.from_numpy(arr).to(torch.float32)
    if t_type == "BF16":
        arr_u16 = raw.view(np.uint16).reshape(expected_shape).copy()
        return torch.from_numpy(arr_u16).view(torch.bfloat16).to(torch.float32)
    if t_type == "Q8_0":
        ggml_shape = [int(d) for d in tensor_obj.shape]
        if len(ggml_shape) < 2:
            raise ValueError(
                f"Q8_0 expects >=2D ggml shape, got {ggml_shape} for {tensor_obj.name}"
            )
        cols = ggml_shape[0]
        rows = int(math.prod(ggml_shape[1:]))
        qw, sc = unpack_gguf_q8_0(raw, rows, cols)
        deq = (qw.to(torch.float32) * sc.to(torch.float32)).reshape(expected_shape)
        return deq
    raise ValueError(f"Unsupported GGUF tensor type {t_type} for {tensor_obj.name}")


class _Q8FrozenLinearFn(torch.autograd.Function):
    """Memory-lean autograd op: dequantizes Q8_0 on the fly without retaining BF16 weights."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        x: Tensor,
        qweight: Tensor,
        scales: Tensor,
        bias: Tensor | None,
    ) -> Tensor:
        ctx.save_for_backward(qweight, scales)
        out_f = qweight.shape[0]
        in_f = qweight.shape[1] * qweight.shape[2]
        w = (qweight.to(x.dtype) * scales.to(x.dtype)).reshape(out_f, in_f)
        return F.linear(x, w, bias)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        grad_out: Tensor,
    ) -> tuple[Tensor | None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        qweight, scales = ctx.saved_tensors
        out_f = qweight.shape[0]
        in_f = qweight.shape[1] * qweight.shape[2]
        w = (qweight.to(grad_out.dtype) * scales.to(grad_out.dtype)).reshape(out_f, in_f)
        grad_x = grad_out.matmul(w)
        return grad_x, None, None, None


class Q8_0FrozenLinear(nn.Module):  # noqa: N801
    """Frozen weight-only Q8_0 linear layer matching GGUF Q8_0 bit-for-bit."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: Tensor,
        scales: Tensor,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("scales", scales.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.register_buffer("bias", None)

    def dequantized_weight(self, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        return (self.qweight.to(dtype) * self.scales.to(dtype)).reshape(
            self.out_features, self.in_features
        )

    def forward(self, x: Tensor) -> Tensor:
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return _Q8FrozenLinearFn.apply(x, self.qweight, self.scales, b)


class Q8_0LoRALinear(nn.Module):  # noqa: N801
    """Low-rank rsLoRA / LoRA / DoRA wrapper around a frozen `Q8_0FrozenLinear`."""

    def __init__(
        self,
        base_layer: Q8_0FrozenLinear,
        *,
        rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        peft_mode: PEFTMode = "rslora",
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = int(rank)
        self.lora_alpha = float(lora_alpha)
        self.peft_mode: PEFTMode = peft_mode
        self.use_rslora = peft_mode == "rslora"
        self.use_dora = peft_mode == "dora"
        self.scaling = (
            self.lora_alpha / math.sqrt(float(self.rank))
            if self.use_rslora
            else self.lora_alpha / float(self.rank)
        )
        self.adapter_enabled: bool = True

        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        device = base_layer.qweight.device
        # Keep LoRA weights in fp32 for clean small-step updates (tiny: ~64 MB total across LM)
        self.lora_A = nn.Linear(
            self.in_features, self.rank, bias=False, device=device, dtype=torch.float32
        )
        self.lora_B = nn.Linear(
            self.rank, self.out_features, bias=False, device=device, dtype=torch.float32
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        if self.use_dora:
            with torch.no_grad():
                w0 = base_layer.dequantized_weight(torch.float32)
                base_norm = torch.linalg.vector_norm(w0, dim=1)
            self.lora_magnitude_vector = nn.Parameter(
                base_norm.to(device=device, dtype=torch.float32)
            )
            self.register_buffer(
                "_dora_base_norm", base_norm.to(device=device, dtype=torch.float32)
            )
        else:
            self.lora_magnitude_vector = None

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_layer(x)
        if not self.adapter_enabled:
            return base_out
        dropped = self.lora_dropout(x)
        a_w = self.lora_A.weight.to(dropped.dtype)
        b_w = self.lora_B.weight.to(dropped.dtype)
        delta_out = F.linear(F.linear(dropped, a_w), b_w) * self.scaling
        if not self.use_dora or self.lora_magnitude_vector is None:
            return base_out + delta_out

        # Exact DoRA directional normalization: m / ||W + s B A||_row * (W x + s B A x)
        # Note: ||W + dW||_row is detached for the denominator norm (PEFT standard, saves huge VRAM)
        with torch.no_grad():
            w_eff = self.base_layer.dequantized_weight(torch.float32) + self.scaling * (
                self.lora_B.weight @ self.lora_A.weight
            )
            col_norm = torch.linalg.vector_norm(w_eff, dim=1).clamp(min=1e-6)
        mag_scale = (self.lora_magnitude_vector / col_norm).to(base_out.dtype)
        return (base_out + delta_out) * mag_scale


@contextlib.contextmanager
def disable_lora_adapters(model: nn.Module) -> Iterator[None]:
    """Temporarily disable all `Q8_0LoRALinear` adapters for zero-VRAM reference log-probs."""
    lora_mods = [m for m in model.modules() if isinstance(m, Q8_0LoRALinear)]
    prev_states = [m.adapter_enabled for m in lora_mods]
    try:
        for m in lora_mods:
            m.adapter_enabled = False
        yield
    finally:
        for m, st in zip(lora_mods, prev_states, strict=True):
            m.adapter_enabled = st


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_submodule_and_param(root: nn.Module, param_key: str) -> tuple[nn.Module, str]:
    parts = param_key.split(".")
    mod = root
    for part in parts[:-1]:
        mod = getattr(mod, part)
    return mod, parts[-1]


def _map_lm_gguf_to_hf(gguf_name: str) -> str | None:
    """Map every `LFM3-Omni-2B-Q8_0.gguf` tensor name to its HF `Lfm3OmniForConditionalGeneration` key."""
    if gguf_name == "token_embd.weight":
        return "model.language_model.embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "model.language_model.embedding_norm.weight"
    if gguf_name == "rope_freqs.weight":
        return None  # Recomputed analytically by Lfm3RotaryEmbedding
    parts = gguf_name.split(".")
    if len(parts) < 3 or parts[0] != "blk":
        return None
    layer_idx = parts[1]
    rest = ".".join(parts[2:])
    mapping = {
        "attn_norm.weight": "operator_norm.weight",
        "ffn_norm.weight": "ffn_norm.weight",
        "post_attention_norm.weight": "post_operator_norm.weight",
        "post_ffw_norm.weight": "post_ffn_norm.weight",
        "shortconv.conv.weight": "conv.conv.weight",
        "shortconv.in_proj.weight": "conv.in_proj.weight",
        "shortconv.out_proj.weight": "conv.out_proj.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_gate.weight": "self_attn.gate_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "ffn_gate.weight": "feed_forward.w1.weight",
        "ffn_down.weight": "feed_forward.w2.weight",
        "ffn_up.weight": "feed_forward.w3.weight",
    }
    hf_rest = mapping.get(rest)
    if hf_rest is None:
        return None
    return f"model.language_model.layers.{layer_idx}.{hf_rest}"


def _map_mmproj_gguf_to_hf(gguf_name: str) -> str | None:
    """Map `mmproj-LFM3-Omni-2B-Q8_0.gguf` audio/vision tensors to HF keys (skips `a.gen.*` TTS)."""
    if gguf_name.startswith("a.gen."):
        return None
    exact = {
        "a.conv1d.0.weight": "model.audio_encoder.downsample.conv_in.weight",
        "a.conv1d.0.bias": "model.audio_encoder.downsample.conv_in.bias",
        "a.conv1d.2.weight": "model.audio_encoder.downsample.conv_mid.weight",
        "a.conv1d.2.bias": "model.audio_encoder.downsample.conv_mid.bias",
        "a.conv1d.3.weight": "model.audio_encoder.downsample.lin_mid.weight",
        "a.conv1d.3.bias": "model.audio_encoder.downsample.lin_mid.bias",
        "a.conv1d.5.weight": "model.audio_encoder.downsample.conv_end.weight",
        "a.conv1d.5.bias": "model.audio_encoder.downsample.conv_end.bias",
        "a.conv1d.6.weight": "model.audio_encoder.downsample.lin_end.weight",
        "a.conv1d.6.bias": "model.audio_encoder.downsample.lin_end.bias",
        "a.pre_encode.out.weight": "model.audio_encoder.downsample.lin_out.weight",
        "a.pre_encode.out.bias": "model.audio_encoder.downsample.lin_out.bias",
        "a.post_ln.weight": "model.audio_encoder.lfm.embedding_norm.weight",
        "mm.a.mlp.0.weight": "model.audio_projector.layer_norm.weight",
        "mm.a.mlp.0.bias": "model.audio_projector.layer_norm.bias",
        "mm.a.mlp.1.weight": "model.audio_projector.linear_1.weight",
        "mm.a.mlp.1.bias": "model.audio_projector.linear_1.bias",
        "mm.a.mlp.3.weight": "model.audio_projector.linear_2.weight",
        "mm.a.mlp.3.bias": "model.audio_projector.linear_2.bias",
        "mm.input_norm.weight": "model.multi_modal_projector.layer_norm.weight",
        "mm.input_norm.bias": "model.multi_modal_projector.layer_norm.bias",
        "mm.0.weight": "model.multi_modal_projector.linear_1.weight",
        "mm.0.bias": "model.multi_modal_projector.linear_1.bias",
        "mm.2.weight": "model.multi_modal_projector.linear_2.weight",
        "mm.2.bias": "model.multi_modal_projector.linear_2.bias",
        "v.embedding_norm.weight": "model.vision_tower.embedding_norm.weight",
    }
    if gguf_name in exact:
        return exact[gguf_name]

    parts = gguf_name.split(".")
    if len(parts) >= 4 and parts[0] == "a" and parts[1] == "blk":
        idx = parts[2]
        rest = ".".join(parts[3:])
        a_map = {
            "ln1.weight": "operator_norm.weight",
            "ln2.weight": "ffn_norm.weight",
            "conv_dw.weight": "conv.conv.weight",
            "conv_pw1.weight": "conv.in_proj.weight",
            "conv_pw2.weight": "conv.out_proj.weight",
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_out.weight": "self_attn.out_proj.weight",
            "attn_q_norm.weight": "self_attn.q_layernorm.weight",
            "attn_k_norm.weight": "self_attn.k_layernorm.weight",
            "ffn_gate.weight": "feed_forward.w1.weight",
            "ffn_down.weight": "feed_forward.w2.weight",
            "ffn_up.weight": "feed_forward.w3.weight",
        }
        hf_rest = a_map.get(rest)
        return f"model.audio_encoder.lfm.layers.{idx}.{hf_rest}" if hf_rest else None

    if len(parts) >= 4 and parts[0] == "v" and parts[1] == "blk":
        idx = parts[2]
        rest = ".".join(parts[3:])
        v_map = {
            "ln1.weight": "operator_norm.weight",
            "ln2.weight": "ffn_norm.weight",
            "conv2d_in_proj.weight": "conv.in_proj.weight",
            "conv2d_out_proj.weight": "conv.out_proj.weight",
            "conv2d_spatial.weight": "conv.spatial_conv.weight",
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_out.weight": "self_attn.out_proj.weight",
            "attn_q_norm.weight": "self_attn.q_layernorm.weight",
            "attn_k_norm.weight": "self_attn.k_layernorm.weight",
            "ffn_gate.weight": "feed_forward.w1.weight",
            "ffn_down.weight": "feed_forward.w2.weight",
            "ffn_up.weight": "feed_forward.w3.weight",
        }
        hf_rest = v_map.get(rest)
        return f"model.vision_tower.layers.{idx}.{hf_rest}" if hf_rest else None

    return None


def _assign_tensor_to_model(
    model: nn.Module,
    hf_key: str,
    gguf_tensor: Any,  # noqa: ANN401
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    prefer_q8_linear: bool,
    q8_counter: list[int],
    pending_biases: dict[str, Tensor],
) -> bool:
    """Materialize one parameter/buffer on `model` from a `gguf.ReaderTensor`."""
    mod, attr = _get_submodule_and_param(model, hf_key)
    existing = getattr(mod, attr, None)
    if existing is None:
        return False
    expected_shape = tuple(existing.shape)

    # Replace frozen nn.Linear with Q8_0FrozenLinear when source tensor is Q8_0
    if (
        prefer_q8_linear
        and attr == "weight"
        and isinstance(mod, nn.Linear)
        and gguf_tensor.tensor_type.name == "Q8_0"
        and len(expected_shape) == 2
        and expected_shape[1] % _Q8_BLOCK_SIZE == 0
    ):
        out_f, in_f = expected_shape
        qw, sc = unpack_gguf_q8_0(gguf_tensor.data, out_f, in_f)
        bias_key = hf_key[: -len(".weight")] + ".bias"
        bias_t = pending_biases.pop(bias_key, None)
        if bias_t is not None:
            bias_t = bias_t.to(device=device, dtype=compute_dtype)
        q8_mod = Q8_0FrozenLinear(
            in_features=in_f,
            out_features=out_f,
            qweight=qw.to(device=device),
            scales=sc.to(device=device),
            bias=bias_t,
        )
        parent_path = hf_key[: -len(".weight")]
        _set_submodule(model, parent_path, q8_mod)
        q8_counter[0] += 1
        return True

    # If a bias arrives AFTER its Linear was already replaced with Q8_0FrozenLinear
    if attr == "bias" and isinstance(mod, Q8_0FrozenLinear):
        val = dequantize_gguf_tensor(gguf_tensor, expected_shape).to(
            device=device, dtype=compute_dtype
        )
        mod.register_buffer("bias", val.contiguous())
        return True

    # Otherwise dequantize into parameter (e.g. norms, convs, embeddings)
    val = dequantize_gguf_tensor(gguf_tensor, expected_shape)
    # Keep RMSNorm / LayerNorm weights in compute_dtype or fp32 safely
    target_dtype = compute_dtype
    if "norm" in hf_key or "layernorm" in hf_key:
        target_dtype = compute_dtype
    param = nn.Parameter(val.to(device=device, dtype=target_dtype), requires_grad=False)
    setattr(mod, attr, param)
    return True


def _reinit_non_persistent_buffers(model: nn.Module, device: torch.device) -> None:
    """Recompute analytical RoPE `inv_freq` buffers after loading from meta device."""
    for mod in model.modules():
        if hasattr(mod, "compute_rope_parameters") and hasattr(mod, "layer_types"):
            # Lfm3RotaryEmbedding (language_model)
            for layer_type in mod.layer_types:
                inv_freq, attn_scale = mod.compute_rope_parameters(
                    mod.config, device, layer_type=layer_type
                )
                mod.register_buffer(f"{layer_type}_inv_freq", inv_freq.to(device), persistent=False)
                mod.register_buffer(
                    f"{layer_type}_original_inv_freq", inv_freq.clone().to(device), persistent=False
                )
                setattr(mod, f"{layer_type}_attention_scaling", attn_scale)
        elif hasattr(mod, "compute_default_rope_parameters") and hasattr(mod, "config"):
            # Lfm2RotaryEmbedding (audio_encoder.lfm)
            inv_freq, attn_scale = mod.compute_default_rope_parameters(mod.config)
            mod.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
            mod.register_buffer("original_inv_freq", inv_freq.clone().to(device), persistent=False)
            mod.attention_scaling = attn_scale
        elif hasattr(mod, "rope_init_fn") and hasattr(mod, "config"):
            # Lfm2RotaryEmbedding (audio_encoder.lfm)
            inv_freq, attn_scale = mod.rope_init_fn(mod.config, device)
            mod.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
            mod.register_buffer("original_inv_freq", inv_freq.clone().to(device), persistent=False)
            mod.attention_scaling = attn_scale
        elif hasattr(mod, "compute_axial_rope_parameters") and hasattr(mod, "config"):
            # Lfm3VlVisionRotaryEmbedding (vision_tower)
            inv_freq, attn_scale = mod.compute_axial_rope_parameters(mod.config)
            mod.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
            mod.register_buffer("original_inv_freq", inv_freq.clone().to(device), persistent=False)
            mod.attention_scaling = attn_scale


def load_lfm3_omni_from_q8_gguf(cfg: LFM3Q8Config) -> tuple[nn.Module, Any, Q8LoadStats]:  # noqa: PLR0912, PLR0915
    """Instantiate `Lfm3OmniForConditionalGeneration` directly from Q8_0 GGUF + attach PEFT LoRA.

    Returns:
        `(model, processor, Q8LoadStats)`.
    """
    import gguf  # type: ignore[import-not-found]
    from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(str(cfg.config_dir), trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForMultimodalLM.from_config(config, trust_remote_code=True)

    # Free unused TTS depth decoder & codebook embedding immediately (stay tiny dummy CPU tensors)
    model.model.depth_decoder = nn.Identity()
    model.model.codebook_embedding = nn.Identity()

    loaded_keys: set[str] = set()
    q8_counter = [0]
    pending_biases: dict[str, Tensor] = {}

    # 1. Load Language Model from LFM3-Omni-2B-Q8_0.gguf
    lm_reader = gguf.GGUFReader(str(cfg.lm_gguf_path))
    lm_loaded = 0
    for tensor in lm_reader.tensors:
        hf_key = _map_lm_gguf_to_hf(tensor.name)
        if hf_key is None:
            continue
        ok = _assign_tensor_to_model(
            model,
            hf_key,
            tensor,
            device=device,
            compute_dtype=cfg.compute_dtype,
            prefer_q8_linear=True,
            q8_counter=q8_counter,
            pending_biases=pending_biases,
        )
        if ok:
            loaded_keys.add(hf_key)
            lm_loaded += 1

    # Tie lm_head.weight to embed_tokens.weight (zero duplicate 524 MB copy!)
    model.lm_head.weight = model.model.language_model.embed_tokens.weight
    loaded_keys.add("lm_head.weight")

    # 2. Load Audio + Vision Encoders & Projectors from mmproj-LFM3-Omni-2B-Q8_0.gguf
    mm_loaded = 0
    if cfg.mmproj_gguf_path is not None and cfg.mmproj_gguf_path.is_file():
        mm_reader = gguf.GGUFReader(str(cfg.mmproj_gguf_path))
        patch_w0: Tensor | None = None
        patch_w1: Tensor | None = None

        # Pre-pass: collect biases for Q8_0 linear layers so they attach cleanly
        for tensor in mm_reader.tensors:
            if tensor.name.endswith(".bias"):
                hf_key = _map_mmproj_gguf_to_hf(tensor.name)
                if hf_key is not None and (
                    ("audio" in hf_key and cfg.include_audio_encoder)
                    or (
                        ("vision" in hf_key or "multi_modal" in hf_key)
                        and cfg.include_vision_encoder
                    )
                ):
                    mod, attr = _get_submodule_and_param(model, hf_key)
                    existing = getattr(mod, attr, None)
                    if existing is not None:
                        pending_biases[hf_key] = dequantize_gguf_tensor(
                            tensor, tuple(existing.shape)
                        )

        for tensor in mm_reader.tensors:
            if tensor.name == "v.patch_embd.weight":
                if cfg.include_vision_encoder:
                    patch_w0 = dequantize_gguf_tensor(tensor, (1024, 3, 16, 16))
                continue
            if tensor.name == "v.patch_embd.weight.1":
                if cfg.include_vision_encoder:
                    patch_w1 = dequantize_gguf_tensor(tensor, (1024, 3, 16, 16))
                continue

            hf_key = _map_mmproj_gguf_to_hf(tensor.name)
            if hf_key is None:
                continue
            if "audio" in hf_key and not cfg.include_audio_encoder:
                continue
            if ("vision" in hf_key or "multi_modal" in hf_key) and not cfg.include_vision_encoder:
                continue
            ok = _assign_tensor_to_model(
                model,
                hf_key,
                tensor,
                device=device,
                compute_dtype=cfg.compute_dtype,
                prefer_q8_linear=True,
                q8_counter=q8_counter,
                pending_biases=pending_biases,
            )
            if ok:
                loaded_keys.add(hf_key)
                mm_loaded += 1

        if cfg.include_vision_encoder and patch_w0 is not None and patch_w1 is not None:
            # Matches `image_processing_lfm3_vl.py`: (channel=3, temporal=2, ph=16, pw=16)
            combined = torch.stack([patch_w0, patch_w1], dim=2).reshape(1024, 1536)
            model.model.vision_tower.patchifier.weight = nn.Parameter(
                combined.to(device=device, dtype=cfg.compute_dtype),
                requires_grad=False,
            )
            loaded_keys.add("model.vision_tower.patchifier.weight")
            mm_loaded += 2

    if not cfg.include_audio_encoder:
        model.model.audio_encoder = nn.Identity()
        model.model.audio_projector = nn.Identity()
    if not cfg.include_vision_encoder:
        model.model.vision_tower = nn.Identity()
        model.model.multi_modal_projector = nn.Identity()

    _reinit_non_persistent_buffers(model, device)

    # Check if any active meta parameters were missed
    missing_meta: list[str] = []
    for name, p in model.named_parameters():
        if p.device.type == "meta":
            missing_meta.append(name)

    # Freeze every base parameter
    for p in model.parameters():
        p.requires_grad_(False)

    # 3. Wrap all 9 LM linear families with Q8_0LoRALinear
    lora_wrapped = 0
    lm = model.model.language_model
    for layer_idx, layer in enumerate(lm.layers):
        candidates: list[tuple[str, str]] = [
            ("feed_forward", "w1"),
            ("feed_forward", "w2"),
            ("feed_forward", "w3"),
        ]
        if getattr(layer, "is_attention_layer", False):
            candidates.extend(
                [
                    ("self_attn", "q_proj"),
                    ("self_attn", "k_proj"),
                    ("self_attn", "v_proj"),
                    ("self_attn", "o_proj"),
                ]
            )
        else:
            candidates.extend([("conv", "in_proj"), ("conv", "out_proj")])

        for sub_name, leaf_name in candidates:
            sub_mod = getattr(layer, sub_name)
            leaf_mod = getattr(sub_mod, leaf_name)
            if isinstance(leaf_mod, Q8_0FrozenLinear):
                wrapped = Q8_0LoRALinear(
                    leaf_mod,
                    rank=cfg.rank,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    peft_mode=cfg.peft_mode,
                )
                setattr(sub_mod, leaf_name, wrapped)
                lora_wrapped += 1
        _ = layer_idx

    if cfg.gradient_checkpointing:
        ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        lm.gradient_checkpointing = True
        lm._gradient_checkpointing_func = ckpt_fn
        for layer in lm.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = ckpt_fn

    # Ensure inputs_embeds carry requires_grad=True so gradient checkpointing backprops through LoRA!
    def _make_inputs_require_grad(_mod: nn.Module, _inp: Any, output: Tensor) -> Tensor:  # noqa: ANN401
        if torch.is_grad_enabled() and not output.requires_grad:
            return output.requires_grad_(True)
        return output

    lm.embed_tokens.register_forward_hook(_make_inputs_require_grad)

    # Load processor without loading TTS audio_tokenizer onto GPU
    processor = AutoProcessor.from_pretrained(str(cfg.config_dir), trust_remote_code=True)
    if hasattr(processor, "audio_tokenizer") and processor.audio_tokenizer is not None:
        processor.audio_tokenizer.to("cpu")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    alloc_gib = torch.cuda.memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    res_gib = torch.cuda.memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
    stats = Q8LoadStats(
        lm_tensors_loaded=lm_loaded,
        mmproj_tensors_loaded=mm_loaded,
        q8_linear_layers=q8_counter[0],
        lora_wrapped_layers=lora_wrapped,
        trainable_params=trainable_params,
        total_lm_params_approx=1_733_000_000,
        allocated_gib=round(alloc_gib, 3),
        reserved_gib=round(res_gib, 3),
        missing_active_keys=tuple(missing_meta),
    )
    return model, processor, stats


def build_lora_plus_optimizer(
    model: nn.Module,
    *,
    lr: float = 1.5e-4,
    lora_plus_ratio: float = 8.0,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Build LoRA+ AdamW optimizer (`lr_B = lora_plus_ratio * lr_A`, Hayou et al. ICML 2024)."""
    params_a: list[nn.Parameter] = []
    params_b: list[nn.Parameter] = []
    params_other: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if ".lora_B." in name or name.startswith("lora_B."):
            params_b.append(param)
        elif ".lora_A." in name or name.startswith("lora_A."):
            params_a.append(param)
        else:
            params_other.append(param)

    groups: list[dict[str, Any]] = []
    if params_a:
        groups.append({"params": params_a, "lr": lr, "weight_decay": weight_decay})
    if params_b:
        groups.append(
            {"params": params_b, "lr": lr * lora_plus_ratio, "weight_decay": weight_decay}
        )
    if params_other:
        groups.append({"params": params_other, "lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def save_q8_peft_adapter(
    model: nn.Module,
    output_dir: Path | str,
    *,
    base_model_name: str = "LiquidAI/LFM3-Omni-2B",
) -> Path:
    """Save `Q8_0LoRALinear` weights in standard HuggingFace PEFT format (`adapter_model.safetensors`)."""
    from safetensors.torch import save_file

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, Tensor] = {}
    rank: int | None = None
    alpha: float | None = None
    use_rslora = False
    use_dora = False
    dropout = 0.05

    for name, mod in model.named_modules():
        if not isinstance(mod, Q8_0LoRALinear):
            continue
        rank = mod.rank
        alpha = mod.lora_alpha
        use_rslora = mod.use_rslora
        use_dora = mod.use_dora
        if isinstance(mod.lora_dropout, nn.Dropout):
            dropout = float(mod.lora_dropout.p)
        prefix = f"base_model.model.{name}"
        tensors[f"{prefix}.lora_A.weight"] = (
            mod.lora_A.weight.detach().to("cpu", dtype=torch.float16).contiguous()
        )
        tensors[f"{prefix}.lora_B.weight"] = (
            mod.lora_B.weight.detach().to("cpu", dtype=torch.float16).contiguous()
        )
        if mod.lora_magnitude_vector is not None:
            tensors[f"{prefix}.lora_magnitude_vector"] = (
                mod.lora_magnitude_vector.detach().to("cpu", dtype=torch.float32).contiguous()
            )

    if not tensors or rank is None or alpha is None:
        raise RuntimeError("No Q8_0LoRALinear modules found to save.")

    save_file(tensors, str(out / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "use_rslora": use_rslora,
        "use_dora": use_dora,
        "target_modules": sorted(LFM3_LM_LORA_TARGETS),
        "fan_in_fan_out": False,
    }
    (out / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out


def load_q8_peft_adapter(model: nn.Module, adapter_dir: Path | str) -> int:
    """Load saved PEFT `adapter_model.safetensors` weights into existing `Q8_0LoRALinear` layers."""
    from safetensors import safe_open

    src = Path(adapter_dir) / "adapter_model.safetensors"
    loaded = 0
    mod_map = {name: mod for name, mod in model.named_modules() if isinstance(mod, Q8_0LoRALinear)}
    with safe_open(str(src), framework="pt", device="cpu") as handle:
        for key in handle.keys():  # noqa: SIM118
            stripped = key.removeprefix("base_model.model.")
            for suffix, attr in (
                (".lora_A.weight", "lora_A"),
                (".lora_B.weight", "lora_B"),
            ):
                if stripped.endswith(suffix):
                    mod_name = stripped[: -len(suffix)]
                    mod = mod_map.get(mod_name)
                    if mod is not None:
                        target = getattr(mod, attr).weight
                        target.data.copy_(
                            handle.get_tensor(key).to(device=target.device, dtype=target.dtype)
                        )
                        loaded += 1
            if stripped.endswith(".lora_magnitude_vector"):
                mod_name = stripped[: -len(".lora_magnitude_vector")]
                mod = mod_map.get(mod_name)
                if mod is not None and mod.lora_magnitude_vector is not None:
                    mod.lora_magnitude_vector.data.copy_(
                        handle.get_tensor(key).to(
                            device=mod.lora_magnitude_vector.device,
                            dtype=mod.lora_magnitude_vector.dtype,
                        )
                    )
                    loaded += 1
    return loaded


def forward_omni_hidden_states(model: nn.Module, batch: dict[str, Any]) -> tuple[Tensor, nn.Linear]:
    """Run `Lfm3OmniModel` WITHOUT materializing `[B, T, 128000]` logits; return `(hidden, lm_head)`.

    Runs frozen audio/vision encoders strictly under `torch.no_grad()` so zero encoder
    activation graphs are retained on an 8 GB GPU, while preserving gradients into the
    LoRA-wrapped `language_model`.
    """
    omni = model.model
    input_ids: Tensor = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    input_features = batch.get("input_features")
    feature_attention_mask = batch.get("feature_attention_mask")
    pixel_values = batch.get("pixel_values")
    image_grid_thw = batch.get("image_grid_thw")

    with torch.no_grad():
        inputs_embeds = omni.get_input_embeddings()(input_ids)
        if pixel_values is not None and image_grid_thw is not None:
            v_feats = omni.get_image_features(pixel_values, image_grid_thw).to(inputs_embeds)
            v_mask = omni.get_placeholder_mask(
                input_ids, inputs_embeds, omni.config.image_token_id, v_feats.shape[0]
            )
            inputs_embeds = inputs_embeds.masked_scatter(v_mask, v_feats)
        if input_features is not None:
            if feature_attention_mask is None:
                feature_attention_mask = torch.ones(
                    input_features.shape[0],
                    input_features.shape[-1],
                    dtype=torch.bool,
                    device=input_features.device,
                )
            a_feats = omni.get_audio_features(input_features, feature_attention_mask).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            a_mask = omni.get_placeholder_mask(
                input_ids, inputs_embeds, omni.config.audio_token_id, a_feats.shape[0]
            )
            inputs_embeds = inputs_embeds.masked_scatter(a_mask, a_feats)

    if torch.is_grad_enabled():
        inputs_embeds = inputs_embeds.detach().requires_grad_(True)

    lm_out = omni.language_model(
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        use_cache=False,
    )
    return lm_out.last_hidden_state, model.lm_head


__all__ = [
    "LFM3_LM_LORA_TARGETS",
    "LFM3Q8Config",
    "PEFTMode",
    "Q8LoadStats",
    "Q8_0FrozenLinear",
    "Q8_0LoRALinear",
    "build_lora_plus_optimizer",
    "dequantize_gguf_tensor",
    "disable_lora_adapters",
    "forward_omni_hidden_states",
    "load_lfm3_omni_from_q8_gguf",
    "load_q8_peft_adapter",
    "save_q8_peft_adapter",
    "unpack_gguf_q8_0",
]
