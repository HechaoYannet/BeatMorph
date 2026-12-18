"""Low-VRAM quantization-matched fine-tuning & critic-free RLVR for LFM3-Omni-2B.

Supports:
- Direct loading of `LFM3-Omni-2B-Q8_0.gguf` + `mmproj-LFM3-Omni-2B-Q8_0.gguf` into
  frozen weight-only `Q8_0FrozenLinear` layers (zero 4.3 GB BF16 download, zero
  train-inference quantization mismatch, ~2.4 GiB static VRAM with audio+vision).
- All-linear tri-hybrid `rsLoRA` / `LoRA` / `DoRA` with `LoRA+` asymmetric optimizer.
- Active-token filtered chunked `lm_head` Cross-Entropy & Dynamic Fine-Tuning (DFT).
- Critic-free, reference-copy-free GSPO + Dr.GRPO + GiGPO verifiable RLVR.
- Direct PEFT -> GGUF LoRA export hot-loadable onto `LFM3-Omni-2B-Q8_0.gguf` in `llama-server`.
"""

from beatmorph_liner.finetune.chat_format import (
    ParsedLFM3ToolCall,
    build_multiturn_assistant_labels,
    format_lfm3_tool_call,
    parse_lfm3_tool_calls,
    resolve_lfm3_turn_markers,
)
from beatmorph_liner.finetune.chunked_loss import (
    ChunkedLossMetrics,
    GSPOMetrics,
    LossMode,
    chunked_lm_head_loss,
    chunked_token_logps,
    gspo_drgrpo_loss,
)
from beatmorph_liner.finetune.gguf_export import (
    LFM3_HF_SUFFIX_TO_GGUF,
    GGUFLoraExportReport,
    compute_effective_gguf_alpha,
    export_lfm3_peft_to_gguf,
    map_lfm3_peft_key_to_gguf,
)
from beatmorph_liner.finetune.q8_gguf_loader import (
    LFM3_LM_LORA_TARGETS,
    LFM3Q8Config,
    PEFTMode,
    Q8_0FrozenLinear,
    Q8_0LoRALinear,
    Q8LoadStats,
    build_lora_plus_optimizer,
    disable_lora_adapters,
    forward_omni_hidden_states,
    load_lfm3_omni_from_q8_gguf,
    load_q8_peft_adapter,
    save_q8_peft_adapter,
)
from beatmorph_liner.finetune.rewards import (
    FSMEpisodeOutcome,
    FSMTurnOutcome,
    VerifiableReward,
    compute_gigpo_advantages,
    extract_python_code,
    score_director_completion,
    score_fsm_agent_episode,
    score_fsm_agent_turn,
    score_python_code_completion,
)
from beatmorph_liner.finetune.trainer import (
    FSMRLVRConfig,
    FSMRLVRTask,
    RLVRConfig,
    RLVRPromptItem,
    RLVRResult,
    RLVRStepLog,
    SFTConfig,
    SFTExample,
    SFTResult,
    SFTStepLog,
    run_fsm_agent_gigpo_rlvr_loop,
    run_rlvr_gspo_loop,
    run_sft_dft_loop,
)

__all__ = [
    "LFM3_HF_SUFFIX_TO_GGUF",
    "LFM3_LM_LORA_TARGETS",
    "ChunkedLossMetrics",
    "FSMEpisodeOutcome",
    "FSMRLVRConfig",
    "FSMRLVRTask",
    "FSMTurnOutcome",
    "GGUFLoraExportReport",
    "GSPOMetrics",
    "LFM3Q8Config",
    "LossMode",
    "PEFTMode",
    "ParsedLFM3ToolCall",
    "Q8LoadStats",
    "Q8_0FrozenLinear",
    "Q8_0LoRALinear",
    "RLVRConfig",
    "RLVRPromptItem",
    "RLVRResult",
    "RLVRStepLog",
    "SFTConfig",
    "SFTExample",
    "SFTResult",
    "SFTStepLog",
    "VerifiableReward",
    "build_lora_plus_optimizer",
    "build_multiturn_assistant_labels",
    "chunked_lm_head_loss",
    "chunked_token_logps",
    "compute_effective_gguf_alpha",
    "compute_gigpo_advantages",
    "disable_lora_adapters",
    "export_lfm3_peft_to_gguf",
    "extract_python_code",
    "format_lfm3_tool_call",
    "forward_omni_hidden_states",
    "gspo_drgrpo_loss",
    "load_lfm3_omni_from_q8_gguf",
    "load_q8_peft_adapter",
    "map_lfm3_peft_key_to_gguf",
    "parse_lfm3_tool_calls",
    "resolve_lfm3_turn_markers",
    "run_fsm_agent_gigpo_rlvr_loop",
    "run_rlvr_gspo_loop",
    "run_sft_dft_loop",
    "save_q8_peft_adapter",
    "score_director_completion",
    "score_fsm_agent_episode",
    "score_fsm_agent_turn",
    "score_python_code_completion",
]
