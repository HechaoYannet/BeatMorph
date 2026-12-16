"""原生听觉交叉注意力编排语言模型与 HuggingFace LoRA 桥接器（Step 2/3 基建）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from beatmorph_liner.dsl import ChoreographyProgram
from beatmorph_liner.llm.dataset import LinerSftBatch
from beatmorph_liner.llm.vocab import ChoreographyTokenizer

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class _HFTokenizerLike(Protocol):
    def add_tokens(self, new_tokens: list[str]) -> int: ...

    def __len__(self) -> int: ...


@dataclass(frozen=True, slots=True)
class LinerLMConfig:
    """原生听觉交叉注意力小语言模型超参数配置。"""

    vocab_size: int = 735
    mert_dim: int = 768
    kin_dim: int = 4
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: float = 2.667
    dropout: float = 0.1
    max_seq_len: int = 1024
    max_audio_len: int = 1024
    pad_id: int = 0


def _build_sinusoidal_table(max_len: int, dim: int) -> Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / max(2, dim)),
    )
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div[: (dim + 1) // 2])
    if dim > 1:
        pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return cast(Tensor, self.w_down(self.drop(F.silu(gate) * up)))


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} 必须能被 n_heads={n_heads} 整除")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = float(dropout)

    def forward(
        self,
        query: Tensor,
        key_value: Tensor,
        *,
        is_causal: bool = False,
        kv_mask: Tensor | None = None,
    ) -> Tensor:
        bsz, lq, _ = query.shape
        lk = key_value.shape[1]
        q = self.q_proj(query).view(bsz, lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)

        attn_mask: Tensor | None = None
        if kv_mask is not None:
            safe_kv = kv_mask.clone()
            empty_rows = ~safe_kv.any(dim=-1)
            if empty_rows.any():
                safe_kv[empty_rows, 0] = True
            attn_mask = safe_kv.unsqueeze(1).unsqueeze(2).expand(bsz, 1, lq, lk)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=is_causal and attn_mask is None,
        )
        merged = out.transpose(1, 2).contiguous().view(bsz, lq, self.n_heads * self.head_dim)
        return cast(Tensor, self.out_proj(merged))


class _DecoderBlock(nn.Module):
    def __init__(self, cfg: LinerLMConfig) -> None:
        super().__init__()
        hidden_dim = max(64, int(cfg.d_model * cfg.ffn_mult))
        self.norm1 = _RMSNorm(cfg.d_model)
        self.self_attn = _MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm_cross = _RMSNorm(cfg.d_model)
        self.cross_attn = _MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm_ffn = _RMSNorm(cfg.d_model)
        self.ffn = _SwiGLU(cfg.d_model, hidden_dim, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, audio_ctx: Tensor, audio_mask: Tensor) -> Tensor:
        x = x + self.drop(self.self_attn(self.norm1(x), self.norm1(x), is_causal=True))
        x = x + self.drop(
            self.cross_attn(self.norm_cross(x), audio_ctx, is_causal=False, kv_mask=audio_mask),
        )
        return cast(Tensor, x + self.drop(self.ffn(self.norm_ffn(x))))


class AudioChoreographyLM(nn.Module):
    """带听觉交叉注意力的轻量因果编排语言模型。"""

    def __init__(self, config: LinerLMConfig) -> None:
        super().__init__()
        self.cfg = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.diff_proj = nn.Linear(1, config.d_model)

        audio_in_dim = config.mert_dim + config.kin_dim
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_in_dim),
            nn.Linear(audio_in_dim, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.d_model),
        )
        self.audio_ctx_attn = _MultiHeadAttention(config.d_model, config.n_heads, config.dropout)
        self.audio_norm = _RMSNorm(config.d_model)

        self.blocks = nn.ModuleList([_DecoderBlock(config) for _ in range(config.n_layers)])
        self.out_norm = _RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self.register_buffer(
            "text_pos",
            _build_sinusoidal_table(config.max_seq_len, config.d_model),
            persistent=False,
        )
        self.register_buffer(
            "audio_pos",
            _build_sinusoidal_table(config.max_audio_len, config.d_model),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[self.cfg.pad_id].zero_()

    def encode_audio(self, audio_mert: Tensor, audio_kin: Tensor, audio_mask: Tensor) -> Tensor:
        """编码拍同步 MERT 与动力学特征序列为听觉记忆上下文。"""
        ta = min(int(audio_mert.shape[1]), self.cfg.max_audio_len)
        feat = torch.cat([audio_mert[:, :ta], audio_kin[:, :ta]], dim=-1)
        audio_pos = cast(Tensor, self.audio_pos)
        h = self.audio_proj(feat) + audio_pos[:ta].unsqueeze(0).to(feat.dtype)
        mask_slice = audio_mask[:, :ta]
        h = h + self.audio_ctx_attn(self.audio_norm(h), self.audio_norm(h), kv_mask=mask_slice)
        return cast(Tensor, self.audio_norm(h))

    def forward(
        self,
        input_ids: Tensor,
        audio_mert: Tensor,
        audio_kin: Tensor,
        audio_mask: Tensor,
        difficulty: Tensor | None = None,
    ) -> Tensor:
        """前向计算下一步编排 DSL token logits。"""
        seq_len = int(input_ids.shape[1])
        if seq_len > self.cfg.max_seq_len:
            input_ids = input_ids[:, : self.cfg.max_seq_len]
            seq_len = self.cfg.max_seq_len

        text_pos = cast(Tensor, self.text_pos)
        x = self.token_emb(input_ids) + text_pos[:seq_len].unsqueeze(0).to(audio_mert.dtype)
        if difficulty is not None:
            diff_scaled = ((difficulty.to(x.dtype) - 10.0) / 8.0).view(-1, 1, 1)
            x = x + 0.1 * self.diff_proj(diff_scaled)

        ta = min(int(audio_mert.shape[1]), self.cfg.max_audio_len)
        audio_ctx = self.encode_audio(audio_mert, audio_kin, audio_mask)
        mask_slice = audio_mask[:, :ta]

        for block in self.blocks:
            x = block(x, audio_ctx, mask_slice)
        return cast(Tensor, self.lm_head(self.out_norm(x)))

    def compute_nll(self, batch: LinerSftBatch) -> tuple[Tensor, int]:
        """计算有效目标 token 上的平均交叉熵损失及有效 token 计数。"""
        logits = self.forward(
            batch.input_ids,
            batch.audio_mert,
            batch.audio_kin,
            batch.audio_mask,
            batch.difficulty,
        )
        seq_len = int(logits.shape[1])
        targets = batch.target_ids[:, :seq_len]
        mask = batch.target_mask[:, :seq_len]
        n_valid = int(mask.sum().item())
        if n_valid <= 0:
            zero = logits.sum() * 0.0
            return zero, 0
        flat_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        )
        loss = (flat_loss * mask.reshape(-1).to(flat_loss.dtype)).sum() / float(n_valid)
        return loss, n_valid

    @torch.no_grad()
    def generate_program(
        self,
        audio_mert: Tensor,
        audio_kin: Tensor,
        audio_mask: Tensor,
        *,
        tokenizer: ChoreographyTokenizer,
        difficulty: float = 14.0,
        total_beats: float = 64.0,
        max_new_tokens: int = 512,
        temperature: float = 0.85,
        top_k: int = 24,
    ) -> tuple[ChoreographyProgram, list[int]]:
        """自回归采样生成结构化编排 token 并经容错状态机解码。"""
        was_training = self.training
        self.eval()
        try:
            mert = audio_mert.unsqueeze(0) if audio_mert.dim() == 2 else audio_mert
            kin = audio_kin.unsqueeze(0) if audio_kin.dim() == 2 else audio_kin
            mask = audio_mask.unsqueeze(0) if audio_mask.dim() == 1 else audio_mask
            device = mert.device
            diff_tensor = torch.tensor([float(difficulty)], device=device, dtype=mert.dtype)

            ids: list[int] = [tokenizer.bos_id, tokenizer.difficulty_token_id(difficulty)]
            step_limit = min(max_new_tokens, self.cfg.max_seq_len - len(ids))
            for _ in range(max(1, step_limit)):
                inp = torch.tensor([ids], device=device, dtype=torch.long)
                logits = self.forward(inp, mert, kin, mask, diff_tensor)[:, -1, :].squeeze(0)
                logits[tokenizer.pad_id] = float("-inf")
                if temperature <= 1e-4:
                    next_id = int(torch.argmax(logits).item())
                else:
                    scaled = logits / float(temperature)
                    if 0 < top_k < scaled.shape[0]:
                        top_vals, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < top_vals[-1], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())
                ids.append(next_id)
                if next_id == tokenizer.eos_id:
                    break
            program = tokenizer.decode(ids, total_beats=total_beats)
            return program, ids
        finally:
            if was_training:
                self.train()


class HFChoreographyLoRABridge(nn.Module):
    """通用 HuggingFace CausalLM + PEFT LoRA + 软音频前缀投影微调桥接器。"""

    def __init__(
        self,
        base_lm: nn.Module,
        *,
        tokenizer: ChoreographyTokenizer | None = None,
        hf_tokenizer: _HFTokenizerLike | None = None,
        mert_dim: int = 768,
        kin_dim: int = 4,
        n_prefix_tokens: int = 16,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        from peft import LoraConfig, TaskType, get_peft_model

        self.choreo_tokenizer = tokenizer or ChoreographyTokenizer()
        if hf_tokenizer is not None:
            hf_tokenizer.add_tokens(self.choreo_tokenizer.to_hf_added_tokens())
            resize_fn = getattr(base_lm, "resize_token_embeddings", None)
            if callable(resize_fn):
                resize_fn(len(hf_tokenizer))

        cfg_obj = getattr(base_lm, "config", None)
        hidden_raw = getattr(cfg_obj, "hidden_size", None) or getattr(cfg_obj, "n_embd", 256)
        hidden_size = hidden_raw if isinstance(hidden_raw, int) else 256
        self.n_prefix_tokens = int(n_prefix_tokens)
        self.hidden_size = hidden_size

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=list(target_modules) if target_modules is not None else None,
            bias="none",
        )
        self.peft_lm = get_peft_model(cast("PreTrainedModel", base_lm), lora_cfg)
        self.audio_prefix_proj = nn.Sequential(
            nn.LayerNorm(mert_dim + kin_dim),
            nn.Linear(mert_dim + kin_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def _encode_prefix(self, audio_mert: Tensor, audio_kin: Tensor) -> Tensor:
        feat = torch.cat([audio_mert, audio_kin], dim=-1)
        # 自适应池化至固定数量音频软前缀词元，兼容任意歌曲长度。
        pooled = F.adaptive_avg_pool1d(
            feat.transpose(1, 2),
            self.n_prefix_tokens,
        ).transpose(1, 2)
        return cast(Tensor, self.audio_prefix_proj(pooled))

    def forward(
        self,
        input_ids: Tensor,
        audio_mert: Tensor,
        audio_kin: Tensor,
        labels: Tensor | None = None,
    ) -> object:
        """拼装听觉软前缀嵌入与编排 token 嵌入并调用 PEFT CausalLM。"""
        prefix_emb = self._encode_prefix(audio_mert, audio_kin)
        tok_emb_layer = self.peft_lm.get_input_embeddings()
        tok_emb = tok_emb_layer(input_ids).to(prefix_emb.dtype)
        inputs_embeds = torch.cat([prefix_emb, tok_emb], dim=1)

        bsz, l_seq = input_ids.shape
        attn_mask = torch.ones(
            (bsz, self.n_prefix_tokens + l_seq),
            device=input_ids.device,
            dtype=torch.long,
        )
        full_labels: Tensor | None = None
        if labels is not None:
            ignore_prefix = torch.full(
                (bsz, self.n_prefix_tokens),
                -100,
                device=input_ids.device,
                dtype=labels.dtype,
            )
            full_labels = torch.cat([ignore_prefix, labels], dim=1)
        return self.peft_lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            labels=full_labels,
        )

    def trainable_parameter_counts(self) -> dict[str, int]:
        """统计可训练参数量（LoRA + 听觉前缀）与总参数量。"""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": int(trainable), "total": int(total)}

    @torch.no_grad()
    def generate_tokens(
        self,
        audio_mert: Tensor,
        audio_kin: Tensor,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 32,
    ) -> Tensor:
        """基于软听觉前缀条件进行自回归生成测试。"""
        self.eval()
        prefix_emb = self._encode_prefix(audio_mert, audio_kin)
        tok_emb = self.peft_lm.get_input_embeddings()(prompt_ids).to(prefix_emb.dtype)
        inputs_embeds = torch.cat([prefix_emb, tok_emb], dim=1)
        attn_mask = torch.ones(
            inputs_embeds.shape[:2],
            device=inputs_embeds.device,
            dtype=torch.long,
        )
        return cast(
            Tensor,
            self.peft_lm.generate(  # type: ignore[no-untyped-call]
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            ),
        )


__all__ = [
    "AudioChoreographyLM",
    "HFChoreographyLoRABridge",
    "LinerLMConfig",
]
