"""Direct PEFT LoRA -> GGUF LoRA exporter for `LiquidAI/LFM3-Omni-2B-Q8_0.gguf`.

Converts a trained PEFT LoRA / rsLoRA adapter (`adapter_model.safetensors` +
`adapter_config.json`) targeting `model.language_model.*` into a standalone `.gguf`
LoRA adapter file that hot-loads directly onto `LFM3-Omni-2B-Q8_0.gguf` +
`mmproj-LFM3-Omni-2B-Q8_0.gguf` in `llama-server --lora adapter.gguf`.

Key mathematical detail:
- Standard LoRA scales updates by `alpha / r`.
- rsLoRA (`use_rslora=True`) scales updates by `alpha / sqrt(r)`.
- `llama.cpp` always computes `scale = adapter.lora.alpha / r`.
- Therefore, when exporting an rsLoRA adapter, this exporter sets
  `adapter.lora.alpha = lora_alpha * sqrt(r)` so `llama.cpp` reproduces PEFT's exact
  scaling factor (`(lora_alpha * sqrt(r)) / r == lora_alpha / sqrt(r)`).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

#: Mapping from LFM3 HuggingFace language-model layer suffixes to verified GGUF base names
#: (audited directly from `LFM3-Omni-2B-Q8_0.gguf` tensor header).
LFM3_HF_SUFFIX_TO_GGUF: Final[dict[str, str]] = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.out_proj": "attn_output",
    "self_attn.o_proj": "attn_output",
    "conv.in_proj": "shortconv.in_proj",
    "conv.out_proj": "shortconv.out_proj",
    "feed_forward.w1": "ffn_gate",
    "feed_forward.w2": "ffn_down",
    "feed_forward.w3": "ffn_up",
}

_PEFT_LFM3_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(.+?)\.(lora_[AB])(?:\.default)?\.weight$"
)


@dataclass(frozen=True, slots=True)
class GGUFLoraExportReport:
    """Summary returned after exporting a PEFT adapter to GGUF LoRA."""

    output_path: Path
    architecture: str
    rank: int
    raw_alpha: float
    effective_gguf_alpha: float
    use_rslora: bool
    tensor_count: int
    skipped_keys: tuple[str, ...]
    out_dtype: str
    file_size_bytes: int


def map_lfm3_peft_key_to_gguf(peft_key: str) -> str | None:
    """Map one PEFT safetensors key to its exact `llama.cpp` LFM3 LoRA tensor name.

    Example:
        `base_model.model.model.language_model.layers.0.conv.in_proj.lora_A.weight`
        -> `blk.0.shortconv.in_proj.weight.lora_a`
    """
    m = _PEFT_LFM3_KEY_RE.match(peft_key)
    if m is None:
        return None
    layer_idx = int(m.group(1))
    hf_suffix = m.group(2)
    ab_tag = m.group(3)
    gguf_suffix = LFM3_HF_SUFFIX_TO_GGUF.get(hf_suffix)
    if gguf_suffix is None:
        return None
    lora_suffix = "lora_a" if ab_tag == "lora_A" else "lora_b"
    return f"blk.{layer_idx}.{gguf_suffix}.weight.{lora_suffix}"


def compute_effective_gguf_alpha(lora_alpha: float, rank: int, *, use_rslora: bool) -> float:
    """Compute the GGUF `adapter.lora.alpha` matching PEFT's runtime scaling."""
    if rank <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    if use_rslora:
        return float(lora_alpha) * math.sqrt(float(rank))
    return float(lora_alpha)


def export_lfm3_peft_to_gguf(
    adapter_dir: Path | str,
    output_path: Path | str,
    *,
    out_dtype: str = "f16",
    architecture: str = "lfm3",
    adapter_name: str = "beatmorph-lfm3-omni-lora",
) -> GGUFLoraExportReport:
    """Convert a PEFT LoRA/rsLoRA folder for LFM3-Omni-2B into a `llama.cpp` GGUF LoRA file.

    Raises:
        ValueError: If the adapter uses DoRA (`lora_magnitude_vector`), which `llama.cpp`
            cannot load as a standalone LoRA adapter (must merge-and-convert instead).
    """
    try:
        import gguf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "`gguf` package is required for GGUF LoRA export (`pip install gguf`)."
        ) from exc
    from safetensors import safe_open

    src_dir = Path(adapter_dir)
    cfg_path = src_dir / "adapter_config.json"
    weights_path = src_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Missing adapter_config.json or adapter_model.safetensors in {src_dir}"
        )

    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("use_dora"):
        raise ValueError(
            "DoRA adapters contain `lora_magnitude_vector` which llama.cpp standalone --lora "
            "does not support. Use `peft_mode='rslora'` for hot-swappable GGUF LoRA, or "
            "merge DoRA into BF16 base weights first."
        )

    rank = int(cfg["r"])
    raw_alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    eff_alpha = compute_effective_gguf_alpha(raw_alpha, rank, use_rslora=use_rslora)

    np_dtype = np.float16 if out_dtype == "f16" else np.float32
    gguf_type = (
        gguf.GGMLQuantizationType.F16 if out_dtype == "f16" else gguf.GGMLQuantizationType.F32
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_file), architecture)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, eff_alpha)
    writer.add_name(adapter_name)

    written = 0
    skipped: list[str] = []
    # Note: safetensors stores PyTorch Linear weights as (out_features, in_features).
    # GGUFWriter.add_tensor expects row-major numpy array of shape (out, in) and reverses
    # dimensions into ggml column-major metadata `[in, out]` automatically!
    # Therefore:
    # - lora_A in PyTorch has shape (r, in_features) -> ggml ne=[in_features, r]
    # - lora_B in PyTorch has shape (out_features, r) -> ggml ne=[r, out_features]
    # Matches llama.cpp `convert_lora_to_gguf.py` directly (NO transpose needed!).
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        for key in sorted(handle.keys()):
            if "lora_magnitude_vector" in key:
                raise ValueError(f"Found unsupported DoRA tensor {key!r} during GGUF LoRA export.")
            gguf_name = map_lfm3_peft_key_to_gguf(key)
            if gguf_name is None:
                skipped.append(key)
                continue
            tensor = handle.get_tensor(key).to(dtype=None).float().numpy().astype(np_dtype)
            writer.add_tensor(gguf_name, tensor, raw_dtype=gguf_type)
            written += 1

    if written == 0:
        raise RuntimeError(f"No LFM3 LoRA tensors matched in {weights_path}; skipped={skipped[:8]}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return GGUFLoraExportReport(
        output_path=out_file,
        architecture=architecture,
        rank=rank,
        raw_alpha=raw_alpha,
        effective_gguf_alpha=eff_alpha,
        use_rslora=use_rslora,
        tensor_count=written,
        skipped_keys=tuple(skipped),
        out_dtype=out_dtype,
        file_size_bytes=out_file.stat().st_size,
    )


__all__ = [
    "LFM3_HF_SUFFIX_TO_GGUF",
    "GGUFLoraExportReport",
    "compute_effective_gguf_alpha",
    "export_lfm3_peft_to_gguf",
    "map_lfm3_peft_key_to_gguf",
]
