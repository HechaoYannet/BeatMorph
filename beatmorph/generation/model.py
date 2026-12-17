r"""掩码补全 Encoder-Decoder 主干（Plan 04 §4.1/§4.2 + RFC-0042 + RFC-0044）。

结构与稳定性设计：

- **Encoder**：音频分支（音高无关线性投影 + **以秒为基准**的位置编码，秒由
  `frame_rate` 派生，禁止写死帧号）+ 无奇点物理判定线事件轨编码器（基于契约常量
  `RPE_STAGE_HALF_WIDTH` / `RPE_STAGE_HALF_HEIGHT` / `RPE_ALPHA_MAX` 的 `asinh`/`cos`/`sin`
  有界压缩 + 可选 `track_dropout`，替代易触发除零奇点的 `LayerNorm(5)`）。
- **条件注入**：难度正弦编码 -> `_RMSNorm` 调制每层 Bounded AdaLN-Zero。
- **Decoder**：掩码补全 + **Peri-LN**（子层前后各一独立 `_RMSNorm`，残差主干恒等无缩放）
  + 逐头 **`QK-Norm`** + **`1D-RoPE`**。局部层使用严格加性滑窗掩码（窗内 `0.0`，
  窗外 `-inf`）并只看本线轨（RFC-0032）；全局层默认支持 **轴向分解**（`global_mode="axial"`：
  $\tau$ 轴全窗自注意力 $O(KT^2)$ + 同刻跨线交叉注意力 $O(TK^2)$）及传统 `"joint"` 兼容。
- **输出头**：在 **`fp32`** 下运行，默认 `factorized` 结构化条件分解：
  $$\log p(s, c, x \mid h) = \log p(s \mid h) + \log p(c \mid s, h) + \log p(x \mid s, c, h)$$
  其中 $x$ 分支经沿 $X$ 轴分组 1D 空间卷积（`kernel_size=5`）建模横向几何连贯性并柔和封顶。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as _activation_checkpoint

from beatmorph.core.contracts.phigros import (
    RPE_ALPHA_MAX,
    RPE_STAGE_HALF_HEIGHT,
    RPE_STAGE_HALF_WIDTH,
    NoteType,
)
from beatmorph.core.contracts.tensors import MERT_DEFAULT_FEAT_DIM
from beatmorph.field.grid import FieldGrid
from beatmorph.field.integrate import (
    factorized_lambda,
    factorized_log_lambda,
    field_cell_volumes,
    log_softplus_lambda,
)
from beatmorph.field.loss import assert_lambda_valid
from beatmorph.field.target import CHANNEL_INDEX
from beatmorph.generation.batch import (
    N_ORDINARY_TRACKS,
    FieldBatch,
    FieldOutput,
    SparseFieldTargets,
)
from beatmorph.generation.kernels import (
    banded_sliding_window_sdpa,
    fast_rmsnorm,
    fused_qk_rmsnorm_rope,
    precompute_rope_cos_sin,
    varlen_prefix_padded_sdpa,
)
from beatmorph.generation.losses import (
    Reduction,
    apply_line_mask_batched,
    batch_cell_seconds,
    cumulative_lambda_batched,
    full_poisson_loss,
    masked_poisson_loss,
    measure_normalizer_tensor,
    occlusion_ratio,
)

#: 输出头口径
HeadMode = Literal["factorized", "direct"]
#: 自注意力作用域：局部（滑动窗口，逐线） / 全局（同 batch 内全 K 线）
LayerKind = Literal["local", "global"]
#: 全局层注意力布局：axial（τ 与跨线轴向分解 O(KT² + TK²)）/ joint（联合 O((KT)²)）
GlobalMode = Literal["axial", "joint"]

#: 默认 K 容量：覆盖实测长尾（中位 30 / p75 52 / 极值 82），留出余量
DEFAULT_K_MAX: int = 128

#: 起手 4 通道索引（Tap/Drag/Hold/Flick；排除 HOLD_END，供盲态通道平滑复用）
_ONSET_CHANNEL_INDICES: tuple[int, ...] = (
    int(CHANNEL_INDEX[NoteType.TAP]),
    int(CHANNEL_INDEX[NoteType.DRAG]),
    int(CHANNEL_INDEX[NoteType.HOLD]),
    int(CHANNEL_INDEX[NoteType.FLICK]),
)
#: 空间结构化头分支软封顶阈值（fp32 域内防止 softmax 前 logits 极端尖峰）
_HEAD_LOGIT_SOFTCAP: float = 15.0
#: cum_head 软钳位界（严格高于 G1 门禁 initial_head_bias=40.0，避免截断合法高偏置）
_CUM_LOGIT_CLAMP: float = 80.0
#: AdaLN-Zero 残差分支初始门值 tanh(atanh(0.2)) = 0.2（保持 step-0 条件通路可微）
_ADA_GATE_INIT: float = 0.2
#: 大张量激活检查点阈值（B*K*T 超过它时在训练期分段重算，防止大 K/长窗溢出显存）
_CHECKPOINT_TOKEN_THRESHOLD: int = 4096
#: 大显存 GPU（>= 24 GiB，如 AMD W7900D 48 GiB）的层×Token 显存预算（6L→~196k, 8L→~147k，防 8L K=31 撞 48 GiB）
_LARGE_VRAM_LAYER_TOKEN_BUDGET: int = 1_180_000
_LARGE_VRAM_CHECKPOINT_THRESHOLD: int = 196608
_LARGE_VRAM_MIN_BYTES: int = 24 * (1024**3)
_DEVICE_IS_LARGE_VRAM_CACHE: dict[int, bool] = {}
#: 多尺度连续非对称 Audio-ALiBi 初始半衰半径（物理秒，红线 7：严禁硬编码帧号）
_AUDIO_ALIBI_HALF_LIVES_S: tuple[float, float, float] = (0.050, 0.150, 0.400)
_AUDIO_ALIBI_GLOBAL_SLOPE: float = 0.01
#: 稀疏事件先验偏置（per 1/48 拍基本格 softplus(-4.0) ≈ 0.018，避免 step-1 虚高积分阶梯）
_SPARSE_RATE_PRIOR_BIAS: float = -4.0
#: 多尺度音频瞬态特征的时间跨度（秒，严禁写死帧号，由 batch.frame_rate 派生；红线 7）
_AUDIO_TRANSIENT_SHORT_S: float = 0.040
_AUDIO_TRANSIENT_MED_S: float = 0.120
#: 四维可控风格比例在 C 轴对应的槽位（tap, drag, hold, flick）
_ONSET_STYLE_INDICES: tuple[int, int, int, int] = (0, 1, 2, 4)


@dataclass(frozen=True, slots=True)
class FastTrainStepOut:
    """RFC-0052：Token 折叠稀疏泊松训练前向的单步输出（全张量、零步内同步）。"""

    loss: Tensor
    loss_sum_raw: Tensor
    integral_sum: Tensor
    events_sum: Tensor
    per_win_loss: Tensor
    per_win_events: Tensor


def _is_large_vram_device(device: torch.device) -> bool:
    """判断设备是否为 >= 24 GiB 大显存 GPU（缓存避免重复查询）。"""
    if device.type != "cuda":
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _DEVICE_IS_LARGE_VRAM_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        total_mem = int(torch.cuda.get_device_properties(idx).total_memory)
    except RuntimeError:
        total_mem = 0
    is_large = total_mem >= _LARGE_VRAM_MIN_BYTES
    _DEVICE_IS_LARGE_VRAM_CACHE[idx] = is_large
    return is_large


def _effective_checkpoint_threshold(device: torch.device, *, n_layers: int = 6) -> int:
    """按设备显存容量与模型层数返回激活检查点阈值（大显存卡按层数预算护航防 8L 高 K OOM）。"""
    if not _is_large_vram_device(device):
        return _CHECKPOINT_TOKEN_THRESHOLD
    return max(
        _CHECKPOINT_TOKEN_THRESHOLD,
        _LARGE_VRAM_LAYER_TOKEN_BUDGET // max(1, int(n_layers)),
    )


def _init_audio_alibi_log_slopes(n_heads: int) -> Tensor:
    """按多尺度物理半衰半径 `[50ms, 150ms, 400ms, global]` 构造 `softplus^{-1}(γ_h)` 初值。"""
    ln2 = math.log(2.0)
    slopes: list[float] = []
    if n_heads <= 1:
        slopes = [ln2 / _AUDIO_ALIBI_HALF_LIVES_S[1]]
    elif n_heads == 4:
        slopes = [ln2 / r for r in _AUDIO_ALIBI_HALF_LIVES_S] + [_AUDIO_ALIBI_GLOBAL_SLOPE]
    else:
        n_local = n_heads - 1
        r_min, r_max = _AUDIO_ALIBI_HALF_LIVES_S[0], _AUDIO_ALIBI_HALF_LIVES_S[-1]
        for idx in range(n_local):
            frac = 0.0 if n_local == 1 else float(idx) / float(n_local - 1)
            r_h = r_min * ((r_max / r_min) ** frac)
            slopes.append(ln2 / r_h)
        slopes.append(_AUDIO_ALIBI_GLOBAL_SLOPE)
    # 精确 inverse softplus: log(expm1(gamma))
    inv = [
        math.log(math.expm1(g)) if g < 20.0 else g
        for g in slopes
    ]
    return torch.tensor(inv, dtype=torch.float32)


def _conv_compute_dtype(x: Tensor) -> torch.dtype:
    """在 CUDA/ROCm autocast 上下文内返回对应激活精度，否则保留原 dtype。"""
    if x.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    return x.dtype


def _depthwise_conv1d_native(x: Tensor, conv: nn.Conv1d) -> Tensor:
    """用原生 `pad + unfold` 等价执行 depthwise `Conv1d`（绕开 ROCm MIOpen 退化内核）。"""
    dtype = _conv_compute_dtype(x)
    x_c = x.to(dtype=dtype)
    k_w = int(conv.weight.shape[-1])
    pad = int(conv.padding[0])
    xp = F.pad(x_c, (pad, pad)) if pad > 0 else x_c
    w = conv.weight.to(dtype=dtype).squeeze(1).unsqueeze(1)
    out = (xp.unfold(-1, k_w, 1) * w).sum(dim=-1)
    if conv.bias is not None:
        out = out + conv.bias.to(dtype=dtype).reshape(1, -1, 1)
    return out


def _grouped_pointwise_conv1d_native(x: Tensor, conv: nn.Conv1d) -> Tensor:
    """用原生 `einsum` 等价执行 `kernel_size=1` 分组点卷积（保留原 `nn.Conv1d` 权重）。"""
    dtype = _conv_compute_dtype(x)
    x_c = x.to(dtype=dtype)
    batch_n, sc, x_len = x_c.shape
    groups = int(conv.groups)
    cg = sc // groups
    w = conv.weight.to(dtype=dtype).squeeze(-1).reshape(groups, cg, cg)
    out = torch.einsum("ngix,goi->ngox", x_c.reshape(batch_n, groups, cg, x_len), w).reshape(
        batch_n, sc, x_len
    )
    if conv.bias is not None:
        out = out + conv.bias.to(dtype=dtype).reshape(1, sc, 1)
    return out


def _softcap(logits: Tensor, cap: float) -> Tensor:
    """平稳有界软封顶：cap * tanh(logits / cap)。"""
    return float(cap) * torch.tanh(logits / float(cap))


class _RMSNorm(nn.Module):
    """fp32 方差 RMSNorm（零输入恒保持精确 0，无均值减除奇点）。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        return fast_rmsnorm(x, self.weight, self.eps)


def _apply_rope_tensor(
    x: Tensor,
    positions: Tensor,
    *,
    max_period: float,
) -> Tensor:
    """对 (N, H, L, Dh) 张量施加 1D 旋转位置编码（偶维度前缀旋转）。"""
    head_dim = int(x.shape[-1])
    rotary_dim = head_dim - (head_dim % 2)
    if rotary_dim < 2:
        return x
    half = rotary_dim // 2
    pos_f = positions.to(dtype=torch.float32, device=x.device)
    freqs = torch.exp(
        -math.log(float(max_period))
        * torch.arange(half, dtype=torch.float32, device=x.device)
        / half,
    )
    angles = pos_f.unsqueeze(-1) * freqs
    cos = torch.cos(angles).to(dtype=x.dtype)
    sin = torch.sin(angles).to(dtype=x.dtype)
    if pos_f.dim() == 1:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    x_rot = x[..., :rotary_dim]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    rotated = torch.stack(
        [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos],
        dim=-1,
    ).flatten(-2)
    if rotary_dim == head_dim:
        return rotated
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """模型超参（全部可从 configs/ 覆盖；本模块不读配置文件）。

    Attributes:
        d_model: 隐维。
        n_heads: 注意力头数（必须整除 d_model）。
        n_layers: 解码器层数。
        window: 滑动窗口半径（tau 格）；局部层可见 2*window+1 个 tau 位置。
        global_period: 每 n 层插一个全局层。
        k_max: line embedding 容量（覆盖实测极值；K 不进入输出层形状）。
        dropout: dropout 概率（0 表示确定性前向）。
        head: "factorized"（默认）/ "direct"。
        audio_dim: 音频特征维（MERT-v1-330M 各层均为 MERT_DEFAULT_FEAT_DIM）。
        extended_dim: extended 轨通道数；0 表示不启用。
        position_max_period: 正弦 / RoPE 位置编码的底座。
        check_lambda: 前向是否做 lambda 非负 / 有限性硬检查。
        global_mode: 全局层注意力分解方式："axial"（推荐，O(KT²+TK²)）或 "joint"。
        track_dropout: 训练期按 (b, k) 随机将事件轨内容置为空轨先验的概率 [0, 1)。
    """

    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    window: int = 32
    global_period: int = 4
    global_layer_indices: tuple[int, ...] | None = None
    k_max: int = DEFAULT_K_MAX
    dropout: float = 0.0
    attn_dropout: float | None = None
    head: HeadMode = "factorized"
    audio_dim: int = MERT_DEFAULT_FEAT_DIM
    extended_dim: int = 0
    position_max_period: float = 10000.0
    check_lambda: bool = True
    seconds_position: bool = False
    audio_align: bool = False
    track_input: bool = True
    visible_input: bool = True
    mask_lambda: bool = False
    head_skip: bool = True
    head_cell_skip: bool | None = None
    head_cum_skip: bool | None = None
    head_tau_bias: bool = False
    head_cell_tau_bias: bool = False
    stage_routing: bool = False
    global_mode: GlobalMode = "axial"
    track_dropout: float = 0.0
    spatial_channel_head: bool = False
    audio_transients: bool = False
    style_conditioning: bool = False
    style_dropout: float = 0.5
    periodic_tau_bias: bool = False
    audio_time_mask_prob: float = 0.0
    audio_time_mask_max_s: float = 0.16
    audio_feat_dropout: float = 0.0
    x_smooth_sigma_bins: float = 0.0
    x_smooth_blind_sigma_bins: float = 0.0
    x_uniform_blind_eps: float = 0.0
    chan_smooth_blind_eps: float = 0.0
    audio_noise_std: float = 0.0
    audio_trans_regularize: bool = False
    audio_trans_dropout: float = 0.0
    audio_rope: bool = False
    audio_rope_max_period: float = 1000.0
    audio_alibi: bool = False
    occ_cond: bool = False
    blind_line_gate_suppression: bool = False
    cum_audio_trans: bool = False
    chord_aux_weight: float = 0.0

    def __post_init__(self) -> None:  # noqa: PLR0912
        if self.d_model % 2 != 0:
            raise ValueError(f"d_model 必须为偶数（正弦位置编码）：{self.d_model}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} 必须整除 d_model={self.d_model}")
        if self.n_layers < 1:
            raise ValueError("n_layers 必须 >= 1")
        if self.window < 0 or self.global_period < 1:
            raise ValueError("window >= 0 且 global_period >= 1")
        if self.attn_dropout is not None and not 0.0 <= float(self.attn_dropout) < 1.0:
            raise ValueError(f"attn_dropout 必须落在 [0, 1) 或为 None，得到 {self.attn_dropout}")
        if self.global_mode not in {"axial", "joint"}:
            raise ValueError(f"global_mode 必须是 'axial' 或 'joint'，得到 {self.global_mode!r}")
        if not 0.0 <= float(self.track_dropout) < 1.0:
            raise ValueError(f"track_dropout 必须落在 [0, 1)，得到 {self.track_dropout}")
        if not 0.0 <= float(self.style_dropout) < 1.0:
            raise ValueError(f"style_dropout 必须落在 [0, 1)，得到 {self.style_dropout}")
        if not 0.0 <= float(self.audio_time_mask_prob) <= 1.0:
            raise ValueError(
                f"audio_time_mask_prob 必须落在 [0, 1]，得到 {self.audio_time_mask_prob}"
            )
        if float(self.audio_time_mask_max_s) < 0.0:
            raise ValueError(f"audio_time_mask_max_s 必须 >= 0，得到 {self.audio_time_mask_max_s}")
        if not 0.0 <= float(self.audio_feat_dropout) < 1.0:
            raise ValueError(f"audio_feat_dropout 必须落在 [0, 1)，得到 {self.audio_feat_dropout}")
        if float(self.x_smooth_sigma_bins) < 0.0:
            raise ValueError(f"x_smooth_sigma_bins 必须 >= 0，得到 {self.x_smooth_sigma_bins}")
        if float(self.x_smooth_blind_sigma_bins) < 0.0:
            raise ValueError(
                f"x_smooth_blind_sigma_bins 必须 >= 0，得到 {self.x_smooth_blind_sigma_bins}"
            )
        if not 0.0 <= float(self.x_uniform_blind_eps) < 1.0:
            raise ValueError(
                f"x_uniform_blind_eps 必须落在 [0, 1)，得到 {self.x_uniform_blind_eps}"
            )
        if not 0.0 <= float(self.chan_smooth_blind_eps) < 1.0:
            raise ValueError(
                f"chan_smooth_blind_eps 必须落在 [0, 1)，得到 {self.chan_smooth_blind_eps}"
            )
        if float(self.audio_noise_std) < 0.0:
            raise ValueError(f"audio_noise_std 必须 >= 0，得到 {self.audio_noise_std}")
        if not 0.0 <= float(self.audio_trans_dropout) < 1.0:
            raise ValueError(
                f"audio_trans_dropout 必须落在 [0, 1)，得到 {self.audio_trans_dropout}"
            )
        if float(self.audio_rope_max_period) <= 1.0:
            raise ValueError(
                f"audio_rope_max_period 必须 > 1，得到 {self.audio_rope_max_period}"
            )
        if float(self.chord_aux_weight) < 0.0:
            raise ValueError(f"chord_aux_weight 必须 >= 0，得到 {self.chord_aux_weight}")
        if self.global_layer_indices is not None:
            norm_idx = tuple(sorted({int(i) for i in self.global_layer_indices}))
            if any(i < 0 or i >= self.n_layers for i in norm_idx):
                raise ValueError(
                    f"global_layer_indices 必须全在 [0, {self.n_layers}) 内，得到 {norm_idx}"
                )
            if (self.n_layers - 1) not in norm_idx:
                raise ValueError(
                    f"global_layer_indices 必须包含最后一层 {self.n_layers - 1}，得到 {norm_idx}"
                )
            object.__setattr__(self, "global_layer_indices", norm_idx)

    def layer_kinds(self) -> tuple[LayerKind, ...]:
        """层类型排布：优先使用显式 `global_layer_indices`，否则按 `global_period` 周期排布；最后**必须**是全局层。"""
        kinds: list[LayerKind] = ["local"] * self.n_layers
        if self.global_layer_indices is not None:
            for index in self.global_layer_indices:
                kinds[int(index)] = "global"
            kinds[-1] = "global"
            return tuple(kinds)
        for index in range(self.global_period - 1, self.n_layers, self.global_period):
            kinds[index] = "global"
        kinds[-1] = "global"
        return tuple(kinds)


def sinusoidal_encoding(positions: Tensor, d_model: int, *, max_period: float) -> Tensor:
    """正弦位置编码：positions 为任意形状（单位由调用方决定），输出 (... , d_model)。"""
    if d_model % 2 != 0:
        raise ValueError("d_model 必须为偶数")
    half = d_model // 2
    device = positions.device
    frequencies = torch.exp(
        -math.log(float(max_period))
        * torch.arange(half, dtype=torch.float32, device=device)
        / half,
    )
    arguments = positions.to(dtype=torch.float32).unsqueeze(-1) * frequencies
    return torch.cat([torch.cos(arguments), torch.sin(arguments)], dim=-1)


class _QKNormAttention(nn.Module):
    """逐头 RMS QK-Norm + 可选 1D-RoPE + SDPA 注意力（兼容 nn.MultiheadAttention 签名）。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        use_rope: bool = False,
        max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)
        self.use_rope = use_rope
        self.max_period = float(max_period)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)

    def _build_fallback_sdpa_mask(
        self,
        *,
        batch_size: int,
        q_len: int,
        k_len: int,
        dtype: torch.dtype,
        device: torch.device,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
    ) -> tuple[Tensor | None, Tensor | None]:
        """构造退化路径的 SDPA 掩码与全遮蔽行标记。"""
        if attn_mask is None and key_padding_mask is None:
            return None, None
        if attn_mask is None and key_padding_mask is not None:
            pad_1d = key_padding_mask.to(dtype=torch.bool).reshape(batch_size, 1, 1, k_len)
            all_masked_rows = pad_1d.all(dim=-1, keepdim=True)
            keep_1d = ~pad_1d
            col0 = torch.where(
                all_masked_rows, torch.ones_like(keep_1d[..., 0:1]), keep_1d[..., 0:1]
            )
            sdpa_mask = torch.cat([col0, keep_1d[..., 1:]], dim=-1) if k_len > 1 else col0
            return sdpa_mask, all_masked_rows
        mask = torch.zeros((batch_size, 1, q_len, k_len), dtype=dtype, device=device)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                add_m = torch.zeros_like(attn_mask, dtype=dtype).masked_fill(
                    ~attn_mask, float("-inf")
                )
            else:
                add_m = attn_mask.to(dtype=dtype)
            if add_m.dim() == 2:
                mask = mask + add_m.unsqueeze(0).unsqueeze(0)
            elif add_m.dim() == 3:
                mask = mask + add_m.unsqueeze(1)
            else:
                mask = mask + add_m
        if key_padding_mask is not None:
            pad = key_padding_mask.to(dtype=torch.bool).reshape(batch_size, 1, 1, k_len)
            mask = mask.masked_fill(pad, float("-inf"))
        all_masked_rows = torch.isneginf(mask).all(dim=-1, keepdim=True)
        col0_f = torch.where(all_masked_rows, torch.zeros_like(mask[..., 0:1]), mask[..., 0:1])
        sdpa_mask = torch.cat([col0_f, mask[..., 1:]], dim=-1) if k_len > 1 else col0_f
        return sdpa_mask, all_masked_rows

    def _project_qkv(
        self, query: Tensor, key: Tensor, value: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """零改形拼接 QKV / KV 权重单次线性投影（T1.5，与三路独立投影严格数学等价）。"""
        if query is key and key is value:
            w_qkv = torch.cat(
                [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0
            )
            b_qkv = (
                torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias], dim=0)
                if (
                    self.q_proj.bias is not None
                    and self.k_proj.bias is not None
                    and self.v_proj.bias is not None
                )
                else None
            )
            q_lin, k_lin, v_lin = F.linear(query, w_qkv, b_qkv).chunk(3, dim=-1)
            return q_lin, k_lin, v_lin
        if key is value:
            w_kv = torch.cat([self.k_proj.weight, self.v_proj.weight], dim=0)
            b_kv = (
                torch.cat([self.k_proj.bias, self.v_proj.bias], dim=0)
                if (self.k_proj.bias is not None and self.v_proj.bias is not None)
                else None
            )
            k_lin, v_lin = F.linear(key, w_kv, b_kv).chunk(2, dim=-1)
            return self.q_proj(query), k_lin, v_lin
        return self.q_proj(query), self.k_proj(key), self.v_proj(value)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        attn_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = False,
        q_pos: Tensor | None = None,
        k_pos: Tensor | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        q_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        k_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        band_window: int | None = None,
        valid_k_lens: Tensor | None = None,
        valid_q_lens: Tensor | None = None,
        use_triton_varlen: bool = True,
        alibi_q_sec: Tensor | None = None,
        alibi_slope_pos: Tensor | None = None,
        alibi_slope_neg: Tensor | None = None,
        alibi_k_dt: float = 0.0,
    ) -> tuple[Tensor, None]:
        _ = need_weights
        batch_size, q_len, _ = query.shape
        k_len = int(key.shape[1])
        q_lin, k_lin, v_lin = self._project_qkv(query, key, value)
        q = q_lin.view(batch_size, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k_lin.view(batch_size, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v_lin.view(batch_size, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        if not self.use_rope:
            q = fused_qk_rmsnorm_rope(q, self.q_norm.weight, self.q_norm.eps)
            k = fused_qk_rmsnorm_rope(k, self.k_norm.weight, self.k_norm.eps)
        elif q_rope_cos_sin is not None and k_rope_cos_sin is not None:
            q = fused_qk_rmsnorm_rope(
                q, self.q_norm.weight, self.q_norm.eps, q_rope_cos_sin[0], q_rope_cos_sin[1]
            )
            k = fused_qk_rmsnorm_rope(
                k, self.k_norm.weight, self.k_norm.eps, k_rope_cos_sin[0], k_rope_cos_sin[1]
            )
        elif rope_cos_sin is not None and k_len == q_len:
            q = fused_qk_rmsnorm_rope(
                q, self.q_norm.weight, self.q_norm.eps, rope_cos_sin[0], rope_cos_sin[1]
            )
            k = fused_qk_rmsnorm_rope(
                k, self.k_norm.weight, self.k_norm.eps, rope_cos_sin[0], rope_cos_sin[1]
            )
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
            if q_pos is not None:
                q = _apply_rope_tensor(q, q_pos, max_period=self.max_period)
                pos_k = q_pos if k_pos is None else k_pos
                k = _apply_rope_tensor(k, pos_k, max_period=self.max_period)

        drop_p = self.dropout if self.training else 0.0
        if band_window is not None and key_padding_mask is None:
            out = banded_sliding_window_sdpa(
                q,
                k,
                v,
                window=int(band_window),
                band_mask=attn_mask,
                dropout_p=drop_p,
            )
            merged = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
            projected: Tensor = self.out_proj(merged)
            return projected, None
        has_alibi = (
            alibi_q_sec is not None
            and alibi_slope_pos is not None
            and alibi_slope_neg is not None
        )
        if (valid_k_lens is not None or has_alibi) and attn_mask is None and key_padding_mask is None:
            out = varlen_prefix_padded_sdpa(
                q,
                k,
                v,
                valid_k_lens=valid_k_lens,
                valid_q_lens=valid_q_lens,
                dropout_p=drop_p,
                use_triton=use_triton_varlen,
                alibi_q_sec=alibi_q_sec,
                alibi_slope_pos=alibi_slope_pos,
                alibi_slope_neg=alibi_slope_neg,
                alibi_k_dt=alibi_k_dt,
            )
            merged = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
            projected = self.out_proj(merged)
            return projected, None

        sdpa_mask, all_masked_rows = self._build_fallback_sdpa_mask(
            batch_size=batch_size,
            q_len=q_len,
            k_len=k_len,
            dtype=q.dtype,
            device=q.device,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
        )

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=drop_p,
            is_causal=False,
        )
        if all_masked_rows is not None:
            out = out.masked_fill(all_masked_rows, 0.0)
        merged = out.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        projected = self.out_proj(merged)
        return projected, None


class AdaNorm(nn.Module):
    """有界 AdaLN-Zero 前置调制：`RMSNorm(x) * (1 + 1.5*tanh(scale)) + shift`，并返回残差门值。"""

    def __init__(
        self,
        d_model: int,
        cond_dim: int,
        *,
        gate_init: float = _ADA_GATE_INIT,
    ) -> None:
        super().__init__()
        self.norm = _RMSNorm(d_model)
        self.proj = nn.Linear(cond_dim, 3 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self._gate_bias = float(math.atanh(max(-0.99, min(0.99, gate_init))))

    def forward(self, tokens: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        """支持 3D `(B, L, d)` 与 4D `(B, M, L, d)`，`cond (B, cond_dim)` 零重复投影广播。"""
        scale_raw, shift, gate_delta = self.proj(cond).chunk(3, dim=-1)
        scale = 1.5 * torch.tanh(scale_raw)
        gate_raw = torch.tanh(self._gate_bias + gate_delta)
        view_shape = (int(cond.shape[0]), *([1] * (tokens.ndim - 2)), int(scale.shape[-1]))
        adapted: Tensor = self.norm(tokens) * (1.0 + scale.view(view_shape)) + shift.view(view_shape)
        gate: Tensor = gate_raw.view(view_shape)
        return adapted, gate


class DecoderLayer(nn.Module):
    """Peri-LN + 有界 AdaLN-Zero + QK-Norm 解码器层（支持 local / axial global / joint global）。"""

    def __init__(self, config: ModelConfig, kind: LayerKind) -> None:
        super().__init__()
        self.kind: LayerKind = kind
        self.global_mode: GlobalMode = config.global_mode
        d_model = config.d_model
        use_rope = kind == "local" or config.global_mode == "axial"
        attn_drop = config.dropout if config.attn_dropout is None else float(config.attn_dropout)

        # 自注意力（τ 轴或联合轴）
        self.ada = AdaNorm(d_model, d_model)
        self.self_attn = _QKNormAttention(
            d_model,
            config.n_heads,
            dropout=attn_drop,
            use_rope=use_rope,
            max_period=config.position_max_period,
        )
        self.norm_self = _RMSNorm(d_model)

        # 全局轴向分解下的同刻跨线自注意力（RFC-0042 §2.A；RFC-0056 N3 可选盲态显式门控抑制）
        self.ada_line: AdaNorm | None = None
        self.cross_line_attn: _QKNormAttention | None = None
        self.norm_line: _RMSNorm | None = None
        self.line_blind_suppress: nn.Parameter | None = None
        if kind == "global" and config.global_mode == "axial":
            self.ada_line = AdaNorm(d_model, d_model)
            self.cross_line_attn = _QKNormAttention(
                d_model,
                config.n_heads,
                dropout=attn_drop,
                use_rope=False,
                max_period=config.position_max_period,
            )
            self.norm_line = _RMSNorm(d_model)
            if bool(config.blind_line_gate_suppression):
                # sigmoid(0.85) ≈ 0.70：盲态 occ=1.0 时抑制 70% 跨线幻觉，occ=0.5 仅微调 17.5%
                self.line_blind_suppress = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))

        # 音频交叉注意力（RFC-0055 M1/M1-v2：可选连续帧秒 1D-RoPE / 多尺度非对称连续 Audio-ALiBi）
        self.pre_audio = _RMSNorm(d_model)
        self.cross_audio = _QKNormAttention(
            d_model,
            config.n_heads,
            dropout=attn_drop,
            use_rope=bool(config.audio_rope),
            max_period=float(config.audio_rope_max_period),
        )
        self.audio_alibi_log_slope_pos: nn.Parameter | None = (
            nn.Parameter(_init_audio_alibi_log_slopes(config.n_heads))
            if bool(config.audio_alibi)
            else None
        )
        self.audio_alibi_log_slope_neg: nn.Parameter | None = (
            nn.Parameter(_init_audio_alibi_log_slopes(config.n_heads))
            if bool(config.audio_alibi)
            else None
        )
        self.norm_audio = _RMSNorm(d_model)
        self.audio_gate = nn.Parameter(
            torch.full((1, 1, d_model), math.atanh(_ADA_GATE_INIT), dtype=torch.float32)
        )

        # 事件轨交叉注意力
        self.pre_tracks = _RMSNorm(d_model)
        self.cross_tracks = _QKNormAttention(
            d_model,
            config.n_heads,
            dropout=attn_drop,
            use_rope=False,
            max_period=config.position_max_period,
        )
        self.norm_tracks = _RMSNorm(d_model)
        self.tracks_gate = nn.Parameter(
            torch.full((1, 1, d_model), math.atanh(_ADA_GATE_INIT), dtype=torch.float32)
        )

        # FFN（Peri-LN + 有界 AdaLN-Zero）
        self.ada_ffn = AdaNorm(d_model, d_model)
        self.norm_ffn = _RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(config.dropout),
        )

    def _audio_alibi_slopes(self) -> tuple[Tensor | None, Tensor | None]:
        """返回正/负方向连续秒斜率 `(gamma_pos, gamma_neg)`（均 >= 0）。"""
        if self.audio_alibi_log_slope_pos is None or self.audio_alibi_log_slope_neg is None:
            return None, None
        return (
            F.softplus(self.audio_alibi_log_slope_pos),
            F.softplus(self.audio_alibi_log_slope_neg),
        )

    def _cross_and_ffn(
        self,
        tokens: Tensor,
        cond: Tensor,
        audio: Tensor,
        tracks: Tensor,
        *,
        tracks_padding_mask: Tensor | None = None,
        audio_k_lens: Tensor | None = None,
        audio_q_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_k_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_q_sec: Tensor | None = None,
        audio_k_dt: float = 0.0,
        tracks_k_lens: Tensor | None = None,
        tracks_q_lens: Tensor | None = None,
        prefix_line_mask: bool = False,
    ) -> Tensor:
        q_aud = self.pre_audio(tokens)
        alibi_sp, alibi_sn = self._audio_alibi_slopes()
        from_audio, _ = self.cross_audio(
            q_aud,
            audio,
            audio,
            q_rope_cos_sin=audio_q_rope_cos_sin,
            k_rope_cos_sin=audio_k_rope_cos_sin,
            valid_k_lens=audio_k_lens,
            use_triton_varlen=True,
            alibi_q_sec=audio_q_sec,
            alibi_slope_pos=alibi_sp,
            alibi_slope_neg=alibi_sn,
            alibi_k_dt=audio_k_dt,
            need_weights=False,
        )
        tokens = tokens + torch.tanh(self.audio_gate).to(dtype=tokens.dtype) * self.norm_audio(
            from_audio
        )
        q_trk = self.pre_tracks(tokens)
        if tracks_k_lens is not None:
            from_tracks, _ = self.cross_tracks(
                q_trk,
                tracks,
                tracks,
                valid_k_lens=tracks_k_lens,
                valid_q_lens=tracks_q_lens,
                use_triton_varlen=prefix_line_mask,
                need_weights=False,
            )
        else:
            from_tracks, _ = self.cross_tracks(
                q_trk,
                tracks,
                tracks,
                key_padding_mask=tracks_padding_mask,
                need_weights=False,
            )
        tokens = tokens + torch.tanh(self.tracks_gate).to(dtype=tokens.dtype) * self.norm_tracks(
            from_tracks
        )
        ffn_in, ffn_gate = self.ada_ffn(tokens, cond)
        ffn_out: Tensor = self.norm_ffn(self.ffn(ffn_in))
        updated: Tensor = tokens + ffn_gate * ffn_out
        return updated

    def forward(
        self,
        tokens: Tensor,
        cond: Tensor,
        audio: Tensor,
        tracks: Tensor,
        *,
        attn_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        tracks_padding_mask: Tensor | None = None,
        tau_positions: Tensor | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        band_window: int | None = None,
        audio_k_lens: Tensor | None = None,
        audio_q_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_k_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_q_sec: Tensor | None = None,
        audio_k_dt: float = 0.0,
        tracks_k_lens: Tensor | None = None,
        tracks_q_lens: Tensor | None = None,
        prefix_line_mask: bool = False,
    ) -> Tensor:
        """tokens (N, L, d)；cond (N, d)；audio (N, Ta, d)；tracks (N, Tl, d)。"""
        prepared, gate_self = self.ada(tokens, cond)
        attended, _ = self.self_attn(
            prepared,
            prepared,
            prepared,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            q_pos=tau_positions,
            k_pos=tau_positions,
            rope_cos_sin=rope_cos_sin,
            band_window=band_window,
        )
        tokens = tokens + gate_self * self.norm_self(attended)
        return self._cross_and_ffn(
            tokens,
            cond,
            audio,
            tracks,
            tracks_padding_mask=tracks_padding_mask,
            audio_k_lens=audio_k_lens,
            audio_q_rope_cos_sin=audio_q_rope_cos_sin,
            audio_k_rope_cos_sin=audio_k_rope_cos_sin,
            audio_q_sec=audio_q_sec,
            audio_k_dt=audio_k_dt,
            tracks_k_lens=tracks_k_lens,
            tracks_q_lens=tracks_q_lens,
            prefix_line_mask=prefix_line_mask,
        )

    def forward_local(
        self,
        tokens: Tensor,
        cond_k: Tensor,
        audio: Tensor,
        own_tracks: Tensor,
        *,
        attn_mask: Tensor | None = None,
        tau_positions: Tensor | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        band_window: int | None = None,
        audio_k_lens: Tensor | None = None,
        audio_q_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_k_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_q_sec: Tensor | None = None,
        audio_k_dt: float = 0.0,
    ) -> Tensor:
        """局部层折叠前向：`cross_audio` 在 `(B, K*T, d)` 上共享 `(B, Ta, d)` 投影；支持 `cond (B, d)` 零重复广播。"""
        batch_size, n_lines, t_bins, d_model = tokens.shape
        cond_is_batch = int(cond_k.shape[0]) == batch_size and n_lines > 1
        if cond_is_batch:
            prep_4d, gate_self_4d = self.ada(tokens, cond_k)
            prepared = prep_4d.reshape(batch_size * n_lines, t_bins, d_model)
        else:
            flat_in = tokens.reshape(batch_size * n_lines, t_bins, d_model)
            prepared, gate_self = self.ada(flat_in, cond_k)
        attended, _ = self.self_attn(
            prepared,
            prepared,
            prepared,
            attn_mask=attn_mask,
            need_weights=False,
            q_pos=tau_positions,
            k_pos=tau_positions,
            rope_cos_sin=rope_cos_sin,
            band_window=band_window,
        )
        if cond_is_batch:
            t_4d = tokens + gate_self_4d * self.norm_self(attended).reshape(
                batch_size, n_lines, t_bins, d_model
            )
            t_flat = t_4d.reshape(batch_size * n_lines, t_bins, d_model)
        else:
            t_flat = tokens.reshape(batch_size * n_lines, t_bins, d_model) + gate_self * self.norm_self(
                attended
            )
        q_aud = self.pre_audio(t_flat).reshape(batch_size, n_lines * t_bins, d_model)
        alibi_sp, alibi_sn = self._audio_alibi_slopes()
        from_audio, _ = self.cross_audio(
            q_aud,
            audio,
            audio,
            q_rope_cos_sin=audio_q_rope_cos_sin,
            k_rope_cos_sin=audio_k_rope_cos_sin,
            valid_k_lens=audio_k_lens,
            use_triton_varlen=True,
            alibi_q_sec=audio_q_sec,
            alibi_slope_pos=alibi_sp,
            alibi_slope_neg=alibi_sn,
            alibi_k_dt=audio_k_dt,
            need_weights=False,
        )
        t_flat = t_flat + torch.tanh(self.audio_gate).to(dtype=t_flat.dtype) * self.norm_audio(
            from_audio.reshape(batch_size * n_lines, t_bins, d_model)
        )
        q_trk = self.pre_tracks(t_flat)
        from_tracks, _ = self.cross_tracks(
            q_trk,
            own_tracks,
            own_tracks,
            need_weights=False,
        )
        t_flat = t_flat + torch.tanh(self.tracks_gate).to(dtype=t_flat.dtype) * self.norm_tracks(
            from_tracks
        )
        if cond_is_batch:
            t_4d_ff = t_flat.reshape(batch_size, n_lines, t_bins, d_model)
            ffn_in, ffn_gate_4d = self.ada_ffn(t_4d_ff, cond_k)
            ffn_out: Tensor = self.norm_ffn(self.ffn(ffn_in))
            updated_4d: Tensor = t_4d_ff + ffn_gate_4d * ffn_out
            return updated_4d
        ffn_in, ffn_gate = self.ada_ffn(t_flat, cond_k)
        ffn_out = self.norm_ffn(self.ffn(ffn_in))
        updated: Tensor = (t_flat + ffn_gate * ffn_out).reshape(
            batch_size, n_lines, t_bins, d_model
        )
        return updated

    def forward_axial(
        self,
        tokens: Tensor,
        cond: Tensor,
        audio: Tensor,
        tracks: Tensor,
        *,
        line_mask: Tensor,
        tracks_padding_mask: Tensor | None = None,
        tau_positions: Tensor | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_k_lens: Tensor | None = None,
        audio_q_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_k_rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        audio_q_sec: Tensor | None = None,
        audio_k_dt: float = 0.0,
        line_k_lens: Tensor | None = None,
        tracks_k_lens: Tensor | None = None,
        tracks_q_lens: Tensor | None = None,
        prefix_line_mask: bool = False,
        no_line_padding: bool = False,
        occ_frac: Tensor | None = None,
    ) -> Tensor:
        """全局层轴向分解前向：tokens (B, K, T, d) -> (B, K, T, d)（支持零重复 AdaNorm 与无补齐跨线快路径）。"""
        batch_size, n_lines, t_bins, d_model = tokens.shape
        # 1. τ 轴全窗自注意力（逐线独立，O(K * T²)；AdaNorm 仅对 B 行投影再广播）
        tau_pos = (
            tau_positions.repeat_interleave(n_lines, dim=0)
            if tau_positions is not None and tau_positions.dim() == 2
            else tau_positions
        )
        pre_t_4d, gate_t_4d = self.ada(tokens, cond)
        pre_t = pre_t_4d.reshape(batch_size * n_lines, t_bins, d_model)
        att_t, _ = self.self_attn(
            pre_t,
            pre_t,
            pre_t,
            need_weights=False,
            q_pos=tau_pos,
            k_pos=tau_pos,
            rope_cos_sin=rope_cos_sin,
        )
        tokens = tokens + gate_t_4d * self.norm_self(att_t).reshape(
            batch_size, n_lines, t_bins, d_model
        )

        # 2. 同刻跨线交叉注意力（O(T * K²)；ada_line 仅算 B 行避免 192× 冗余投影）
        if (
            self.cross_line_attn is not None
            and self.ada_line is not None
            and self.norm_line is not None
        ):
            tok_tk = tokens.permute(0, 2, 1, 3)  # (B, T, K, d)
            pre_k_4d, gate_k_4d = self.ada_line(tok_tk, cond)
            if self.line_blind_suppress is not None and occ_frac is not None:
                occ_sq = occ_frac.to(dtype=gate_k_4d.dtype).clamp(0.0, 1.0).pow(2)
                suppress = torch.sigmoid(self.line_blind_suppress).to(dtype=gate_k_4d.dtype)
                gate_k_4d = gate_k_4d * (1.0 - suppress * occ_sq).reshape(batch_size, 1, 1, 1)
            pre_k = pre_k_4d.reshape(batch_size * t_bins, n_lines, d_model)
            if no_line_padding:
                att_k, _ = self.cross_line_attn(
                    pre_k,
                    pre_k,
                    pre_k,
                    need_weights=False,
                )
            elif prefix_line_mask and line_k_lens is not None:
                kl_bt = line_k_lens.unsqueeze(1).expand(batch_size, t_bins).reshape(-1)
                att_k, _ = self.cross_line_attn(
                    pre_k,
                    pre_k,
                    pre_k,
                    valid_k_lens=kl_bt,
                    valid_q_lens=kl_bt,
                    use_triton_varlen=True,
                    need_weights=False,
                )
            else:
                kpm_line = (
                    (~line_mask)
                    .reshape(batch_size, 1, n_lines)
                    .expand(batch_size, t_bins, n_lines)
                    .reshape(batch_size * t_bins, n_lines)
                )
                att_k, _ = self.cross_line_attn(
                    pre_k,
                    pre_k,
                    pre_k,
                    key_padding_mask=kpm_line,
                    need_weights=False,
                )
            tokens = (
                tok_tk
                + gate_k_4d
                * self.norm_line(att_k).reshape(batch_size, t_bins, n_lines, d_model)
            ).permute(0, 2, 1, 3)

        # 屏蔽 padding 线避免与 cross_audio/ffn 互相污染（99.81% 无补齐批跳过冗余全张量乘法）
        if not no_line_padding:
            tokens = tokens * line_mask.reshape(batch_size, n_lines, 1, 1).to(dtype=tokens.dtype)
        # 3. 音频/全线事件轨交叉注意力 + FFN
        flat_all = tokens.reshape(batch_size, n_lines * t_bins, d_model)
        out_all = self._cross_and_ffn(
            flat_all,
            cond,
            audio,
            tracks,
            tracks_padding_mask=tracks_padding_mask,
            audio_k_lens=audio_k_lens,
            audio_q_rope_cos_sin=audio_q_rope_cos_sin,
            audio_k_rope_cos_sin=audio_k_rope_cos_sin,
            audio_q_sec=audio_q_sec,
            audio_k_dt=audio_k_dt,
            tracks_k_lens=tracks_k_lens,
            tracks_q_lens=tracks_q_lens,
            prefix_line_mask=prefix_line_mask,
        )
        out = out_all.reshape(batch_size, n_lines, t_bins, d_model)
        if no_line_padding:
            return out
        return out * line_mask.reshape(batch_size, n_lines, 1, 1).to(dtype=out.dtype)


class _PhysicalTrackEncoder(nn.Module):
    """基于派生常量的无奇点事件轨编码器（替代 LayerNorm(5) 除零奇点）。"""

    def __init__(self, extended_dim: int, d_model: int) -> None:
        super().__init__()
        self.extended_dim = extended_dim
        in_dim = 6 + extended_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm = _RMSNorm(d_model)

    def forward(self, tracks: Tensor) -> Tensor:
        f = tracks.float()
        move_x = torch.asinh(f[..., 0:1] / float(RPE_STAGE_HALF_WIDTH))
        move_y = torch.asinh(f[..., 1:2] / float(RPE_STAGE_HALF_HEIGHT))
        angle_rad = f[..., 2:3] * (math.pi / 180.0)
        cos_r = torch.cos(angle_rad)
        sin_r = torch.sin(angle_rad)
        alpha = (f[..., 3:4] / float(RPE_ALPHA_MAX)).clamp(-2.0, 2.0)
        speed = torch.asinh(f[..., 4:5] * 0.1)
        parts = [move_x, move_y, cos_r, sin_r, alpha, speed]
        if self.extended_dim > 0 and int(f.shape[-1]) > N_ORDINARY_TRACKS:
            parts.append(torch.asinh(f[..., N_ORDINARY_TRACKS:]))
        encoded_in = torch.cat(parts, dim=-1).to(dtype=tracks.dtype)
        projected: Tensor = self.net(encoded_in)
        normed: Tensor = self.norm(projected)
        return normed


class FieldTokenEmbedding(nn.Module):
    """平衡范数可见场 + 遮盖通道 + 拍内周期与相对位置 + line embedding -> (B, K, T, d)。"""

    def __init__(self, config: ModelConfig, grid: FieldGrid) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.x_bins = grid.x_bins
        self.sides = grid.sides
        self.channels = grid.channels
        self.cells = grid.x_bins * grid.sides * grid.channels
        self.n_lines_embeddings = config.k_max
        self.subdivisions_per_beat = grid.subdivisions_per_beat
        self.visible = nn.Linear(self.cells, config.d_model, bias=False)
        # RFC-0048 R3.3：1-hot 稀疏输入只激活 1 列权重，按列 RMS=O(1) 初始化并抬高 RMSNorm eps
        # 防止反向穿过 _RMSNorm 时局部雅可比按 1/rms 放大 50-90×。
        nn.init.normal_(self.visible.weight, mean=0.0, std=1.0)
        self.vis_spatial_conv = nn.Conv1d(
            grid.sides * grid.channels,
            grid.sides * grid.channels,
            kernel_size=5,
            padding=2,
            groups=grid.sides * grid.channels,
            bias=False,
        )
        nn.init.zeros_(self.vis_spatial_conv.weight)
        self.vis_spatial_mix: nn.Conv1d | None = (
            nn.Conv1d(
                grid.sides * grid.channels,
                grid.sides * grid.channels,
                kernel_size=1,
                groups=grid.sides,
                bias=False,
            )
            if config.spatial_channel_head
            else None
        )
        if self.vis_spatial_mix is not None:
            nn.init.zeros_(self.vis_spatial_mix.weight)
        self.visible_norm = _RMSNorm(config.d_model, eps=1e-2)
        self.occlusion = nn.Linear(self.cells, config.d_model, bias=False)
        self.occlusion_norm = _RMSNorm(config.d_model)
        self.line_embedding = nn.Embedding(config.k_max, config.d_model)
        # 拍内细分谐波（1/1, 1/2, 1/3, 1/4, 1/6, 1/8 拍）周期表征
        self._phase_harmonics = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
        self.tau_phase_proj = nn.Linear(2 * len(self._phase_harmonics), config.d_model)
        self.norm = _RMSNorm(config.d_model)
        self.max_period = config.position_max_period
        self.use_seconds_position: bool = bool(config.seconds_position)
        self.blind: bool = not bool(config.visible_input)

    def _embed_visible_rows(self, flat_rows: Tensor) -> Tensor:
        """对展平可见格子 `(N, cells)` 执行 log1p + 空间卷积 + 线性归一化 -> `(N, d)`。"""
        vis_in = torch.log1p(flat_rows.clamp_min(0.0))
        vis_grid = (
            vis_in.reshape(-1, self.x_bins, self.sides * self.channels).transpose(1, 2).contiguous()
        )
        vis_sp = _depthwise_conv1d_native(vis_grid, self.vis_spatial_conv)
        if self.vis_spatial_mix is not None:
            vis_sp = vis_sp + _grouped_pointwise_conv1d_native(vis_sp, self.vis_spatial_mix)
        vis_spatial = vis_sp.transpose(1, 2).reshape_as(vis_in)
        embedded: Tensor = self.visible_norm(self.visible(vis_in + 0.5 * vis_spatial))
        return embedded

    def _add_pos_and_line_embeddings(
        self,
        tokens: Tensor,
        *,
        n_lines: int,
        t_bins: int,
        device: torch.device,
        seconds: Tensor | None,
        tau_start_bins: Tensor | None,
    ) -> Tensor:
        """叠加 τ 正弦编码、拍内相位周期编码、可选秒编码与判定线 embedding。"""
        batch_size = int(tokens.shape[0])
        positions = torch.arange(t_bins, dtype=torch.float32, device=device)
        tokens = tokens + sinusoidal_encoding(
            positions,
            self.d_model,
            max_period=self.max_period,
        ).reshape(1, 1, t_bins, -1)

        if tau_start_bins is None:
            tau_global = positions.unsqueeze(0).expand(batch_size, -1)
        else:
            tau_global = positions.unsqueeze(0) + tau_start_bins.to(
                dtype=torch.float32, device=device
            ).unsqueeze(1)
        phase = (2.0 * math.pi / float(self.subdivisions_per_beat)) * tau_global.unsqueeze(-1)
        harmonics = torch.tensor(self._phase_harmonics, dtype=torch.float32, device=device)
        angles = phase * harmonics
        phase_features = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(
            dtype=tokens.dtype
        )
        tokens = tokens + self.tau_phase_proj(phase_features).unsqueeze(1)

        if seconds is not None:
            sec_enc = sinusoidal_encoding(
                seconds.to(dtype=torch.float32),
                self.d_model,
                max_period=self.max_period,
            )
            tokens = tokens + (
                sec_enc.reshape(1, 1, t_bins, -1) if seconds.dim() == 1 else sec_enc.unsqueeze(1)
            )
        line_ids = torch.arange(n_lines, device=device)
        tokens = tokens + self.line_embedding(line_ids).reshape(1, n_lines, 1, -1)
        return tokens

    def forward_fast_tokens(
        self,
        counts: Tensor | None,
        tok_occ: Tensor,
        *,
        n_lines: int,
        t_bins: int,
        device: torch.device,
        seconds: Tensor | None = None,
        tau_start_bins: Tensor | None = None,
        sparse_targets: SparseFieldTargets | None = None,
    ) -> tuple[Tensor, Tensor]:
        """RFC-0052 / RFC-0054 稀疏/token 级嵌入：`((B, K, T, d), counts_tok (B, K, T))`。"""
        if n_lines > self.n_lines_embeddings:
            raise ValueError(
                f"K={n_lines} 超过 line embedding 容量 k_max={self.n_lines_embeddings}"
                "（plan 04 §9-8 的 batching 策略未定；请提高 k_max 或按 K 分桶）",
            )
        if sparse_targets is not None:
            counts_tok = sparse_targets.counts_tok
            batch_size = int(counts_tok.shape[0])
        else:
            assert counts is not None
            batch_size = int(counts.shape[0])
            counts_tok = counts.sum(dim=(3, 4, 5))
        eff_tok_occ = torch.ones_like(tok_occ) if self.blind else tok_occ
        use_pre_vis = (
            not self.blind and sparse_targets is not None and sparse_targets.vis_bkt is not None
        )
        if use_pre_vis:
            assert sparse_targets is not None
            assert sparse_targets.vis_bkt is not None
            vis_bkt = sparse_targets.vis_bkt
            b_v, k_v, t_v = vis_bkt[:, 0], vis_bkt[:, 1], vis_bkt[:, 2]
        else:
            vis_active = (
                torch.zeros_like(eff_tok_occ) if self.blind else (counts_tok > 0) & (~eff_tok_occ)
            )
            b_v, k_v, t_v = torch.nonzero(vis_active, as_tuple=True)
        n_vis = int(b_v.numel())
        if n_vis > 0:
            if use_pre_vis:
                assert sparse_targets is not None
                assert sparse_targets.vis_coo_slot is not None
                assert sparse_targets.vis_coo_cell is not None
                assert sparse_targets.vis_coo_val is not None
                vis_cells = torch.zeros((n_vis, self.cells), dtype=torch.float32, device=device)
                if int(sparse_targets.vis_coo_slot.shape[0]) > 0:
                    vis_cells.index_put_(
                        (sparse_targets.vis_coo_slot, sparse_targets.vis_coo_cell),
                        sparse_targets.vis_coo_val,
                        accumulate=True,
                    )
            elif sparse_targets is not None:
                vis_cells = self._scatter_sparse_token_cells(
                    sparse_targets, b_v, k_v, t_v, (batch_size, n_lines, t_bins), device
                )
            else:
                assert counts is not None
                vis_cells = counts[b_v, k_v, t_v].reshape(-1, self.cells).to(dtype=torch.float32)
            vis_act = self._embed_visible_rows(vis_cells)
            vis_tok = torch.zeros(
                (batch_size, n_lines, t_bins, self.d_model),
                dtype=vis_act.dtype,
                device=device,
            )
            vis_tok[b_v, k_v, t_v] = vis_act
        else:
            dummy_vis = self._embed_visible_rows(
                torch.zeros((1, self.cells), dtype=torch.float32, device=device)
            )
            vis_tok = (
                torch.zeros(
                    (batch_size, n_lines, t_bins, self.d_model),
                    dtype=dummy_vis.dtype,
                    device=device,
                )
                + 0.0 * dummy_vis.sum()
            )
        occ_scale = 1.0 / math.sqrt(float(max(1, self.cells)))
        ones_cell = torch.full((1, self.cells), occ_scale, dtype=torch.float32, device=device)
        occ_one_vec = self.occlusion_norm(self.occlusion(ones_cell))
        occ_tok = eff_tok_occ.unsqueeze(-1).to(dtype=occ_one_vec.dtype) * occ_one_vec.reshape(
            1, 1, 1, self.d_model
        )
        tokens = self._add_pos_and_line_embeddings(
            vis_tok + occ_tok,
            n_lines=n_lines,
            t_bins=t_bins,
            device=device,
            seconds=seconds,
            tau_start_bins=tau_start_bins,
        )
        normed: Tensor = self.norm(tokens)
        return normed, counts_tok

    def _scatter_sparse_token_cells(
        self,
        sparse_targets: SparseFieldTargets,
        b_idx: Tensor,
        k_idx: Tensor,
        t_idx: Tensor,
        tok_shape: tuple[int, int, int],
        device: torch.device,
    ) -> Tensor:
        """从无预拼 COO 的 SparseFieldTargets 在设备上提取活跃 token 稠密计数行。"""
        n_tok = int(b_idx.numel())
        cells_act = torch.zeros((n_tok, self.cells), dtype=torch.float32, device=device)
        if int(sparse_targets.event_cell.numel()) > 0:
            lut = torch.full(tok_shape, -1, dtype=torch.long, device=device)
            lut[b_idx, k_idx, t_idx] = torch.arange(n_tok, dtype=torch.long, device=device)
            eb = sparse_targets.event_bkt[:, 0].long()
            ek = sparse_targets.event_bkt[:, 1].long()
            et = sparse_targets.event_bkt[:, 2].long()
            slots = lut[eb, ek, et]
            keep = slots >= 0
            cells_act.index_put_(
                (slots[keep], sparse_targets.event_cell[keep].long()),
                sparse_targets.event_val[keep].float(),
                accumulate=True,
            )
        return cells_act

    def forward(
        self,
        state: Tensor,
        occlusion: Tensor,
        *,
        n_lines: int,
        t_bins: int,
        device: torch.device,
        seconds: Tensor | None = None,
        tau_start_bins: Tensor | None = None,
        need_features: bool = True,
    ) -> tuple[Tensor, Tensor | None]:
        """state / occlusion 形状 (B, K, T, X, S, C) -> ((B, K, T, d), (B, K, T, 2 * cells) | None)。"""
        if n_lines > self.n_lines_embeddings:
            raise ValueError(
                f"K={n_lines} 超过 line embedding 容量 k_max={self.n_lines_embeddings}"
                "（plan 04 §9-8 的 batching 策略未定；请提高 k_max 或按 K 分桶）",
            )
        batch_size = int(state.shape[0])
        flattened = state.reshape(batch_size, n_lines, t_bins, self.cells)
        occlusion_flat = occlusion.reshape(batch_size, n_lines, t_bins, self.cells).to(
            dtype=state.dtype,
        )
        if self.blind:
            flattened = torch.zeros_like(flattened)
            occlusion_flat = torch.ones_like(occlusion_flat)

        # 平衡可见场与遮盖通道范数（消除 134× 输入失衡，保留对可见态与遮盖态梯度）
        vis_tok = self._embed_visible_rows(flattened.reshape(-1, self.cells)).reshape(
            batch_size, n_lines, t_bins, self.d_model
        )

        occ_scale = 1.0 / math.sqrt(float(max(1, self.cells)))
        occ_tok = self.occlusion_norm(self.occlusion(occlusion_flat * occ_scale))
        tokens = self._add_pos_and_line_embeddings(
            vis_tok + occ_tok,
            n_lines=n_lines,
            t_bins=t_bins,
            device=device,
            seconds=seconds,
            tau_start_bins=tau_start_bins,
        )
        features = torch.cat([flattened, occlusion_flat], dim=-1) if need_features else None
        normed: Tensor = self.norm(tokens)
        return normed, features


def _mask_log_values(values: Tensor, keep: Tensor) -> Tensor:
    """把 log 域的值在 keep=False 处置为 -inf（= log 域的「乘以 0」）。"""
    if keep.dim() < values.dim():
        keep = keep.reshape(*keep.shape, *([1] * (values.dim() - keep.dim())))
    return values.masked_fill(~keep, float("-inf"))


class FieldHead(nn.Module):
    """fp32 强度场输出头：结构化条件分解 p(s) * p(c|s) * p(x|s,c)（RFC-0044 §2.A）。"""

    def __init__(self, config: ModelConfig, grid: FieldGrid) -> None:
        super().__init__()
        self.mode: HeadMode = config.head
        self.d_model = config.d_model
        self.use_skip: bool = bool(config.head_skip)
        self.use_cell_skip: bool = (
            self.use_skip if config.head_cell_skip is None else bool(config.head_cell_skip)
        )
        self.use_cum_skip: bool = (
            self.use_skip if config.head_cum_skip is None else bool(config.head_cum_skip)
        )
        self.x_bins = grid.x_bins
        self.sides = grid.sides
        self.channels = grid.channels
        self.cells = grid.x_bins * grid.sides * grid.channels
        self.t_bins = grid.t_bins
        self.stage_routing: bool = bool(config.stage_routing)
        self.spatial_channel_head: bool = bool(config.spatial_channel_head)
        self.audio_transients: bool = bool(config.audio_transients)
        self.style_conditioning: bool = bool(config.style_conditioning)
        self.periodic_tau_bias: bool = bool(config.periodic_tau_bias)
        self.cum_audio_trans: bool = bool(
            config.cum_audio_trans and config.audio_transients and config.stage_routing
        )
        self.chord_aux_weight: float = float(config.chord_aux_weight)
        enabled = config.head == "factorized"
        self.tau_bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.t_bins)) if enabled and config.head_tau_bias else None
        )
        self.cell_tau_bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.t_bins, self.cells))
            if enabled and config.head_cell_tau_bias
            else None
        )
        sc_channels = self.sides * self.channels
        self.cum_audio_proj: nn.Linear | None = None
        self.cum_audio_gate: nn.Parameter | None = None
        self.chord_head: nn.Linear | None = None
        if config.head == "factorized":
            self.cum_head = nn.Linear(config.d_model, 1)
            nn.init.normal_(self.cum_head.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.cum_head.bias, _SPARSE_RATE_PRIOR_BIAS)
            self.route_head: nn.Linear | None = (
                nn.Linear(config.d_model, 1) if self.stage_routing else None
            )
            if self.route_head is not None:
                nn.init.normal_(self.route_head.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.route_head.bias)
            self.side_head = nn.Linear(config.d_model, self.sides)
            self.chan_head = nn.Linear(config.d_model + self.sides, self.channels)
            self.x_head = nn.Linear(config.d_model, self.cells)
            self.x_conv1 = nn.Conv1d(
                sc_channels, sc_channels, kernel_size=5, padding=2, groups=sc_channels
            )
            self.x_conv2 = nn.Conv1d(
                sc_channels, sc_channels, kernel_size=5, padding=2, groups=sc_channels
            )
            nn.init.zeros_(self.x_conv2.weight)
            if self.x_conv2.bias is not None:
                nn.init.zeros_(self.x_conv2.bias)
            if self.spatial_channel_head:
                self._init_spatial_channel_head(config)
            if self.style_conditioning:
                self.style_prior_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self._init_stage_aux_heads(config)
        else:
            self.rate_head = nn.Linear(config.d_model, self.cells)
        self.cum_skip = nn.Linear(2 * self.cells, 1)
        self.cell_skip = nn.Linear(2 * self.cells, self.cells)

    def _init_stage_aux_heads(self, config: ModelConfig) -> None:
        """初始化 RFC-0055 顶层瞬态直连与并发数辅助头（均零初始化保 step 0 恒等）。"""
        if self.cum_audio_trans:
            self.cum_audio_proj = nn.Linear(config.d_model, config.d_model)
            self.cum_audio_gate = nn.Parameter(
                torch.zeros(1, 1, config.d_model, dtype=torch.float32)
            )
        if self.chord_aux_weight > 0.0 and self.stage_routing:
            self.chord_head = nn.Linear(config.d_model, 4)
            nn.init.zeros_(self.chord_head.weight)
            nn.init.zeros_(self.chord_head.bias)
            self.register_buffer(
                "_chord_class_weights",
                torch.tensor((0.25, 1.0, 1.5, 2.0), dtype=torch.float32),
                persistent=False,
            )

    def _init_spatial_channel_head(self, config: ModelConfig) -> None:
        """初始化 RFC-0051 R2 空间感知独立通道 MLP 与共享空间基底分支。"""
        chan_in_dim = (
            config.d_model
            + self.sides
            + (config.d_model if self.audio_transients else 0)
            + (config.d_model if self.style_conditioning else 0)
        )
        self.chan_h_drop = nn.Dropout(0.2)
        self.chan_fc1 = nn.Linear(chan_in_dim, config.d_model)
        self.chan_norm = _RMSNorm(config.d_model)
        self.chan_fc2 = nn.Linear(config.d_model, self.channels)
        self.x_shared_head = nn.Linear(config.d_model, self.x_bins * self.sides)
        self.x_shared_conv = nn.Conv1d(
            self.sides, self.sides, kernel_size=5, padding=2, groups=self.sides
        )
        nn.init.zeros_(self.x_shared_conv.weight)
        if self.x_shared_conv.bias is not None:
            nn.init.zeros_(self.x_shared_conv.bias)
        self.x_chan_res_gate = nn.Parameter(
            torch.full((1, 1, 1, 1, self.sides, self.channels), 0.1, dtype=torch.float32)
        )

    def _factorized_cell_logits_pos(
        self,
        h: Tensor,
        audio_trans: Tensor | None,
        style_emb: Tensor | None,
        style_log_odds: Tensor | None,
    ) -> Tensor:
        """位置参数封装，供 `_activation_checkpoint(..., use_reentrant=False)` 重算调用。"""
        return self._factorized_cell_logits(
            h,
            audio_trans=audio_trans,
            style_emb=style_emb,
            style_log_odds=style_log_odds,
        )

    def _factorized_cell_logits(
        self,
        h: Tensor,
        *,
        audio_trans: Tensor | None,
        style_emb: Tensor | None,
        style_log_odds: Tensor | None,
    ) -> Tensor:
        """计算结构化因子分解空间的 cell logits `(B, K, T, X*S*C)`。"""
        batch_size, n_lines, t_bins, _ = h.shape
        side_logits = _softcap(self.side_head(h), _HEAD_LOGIT_SOFTCAP)
        log_p_side = F.log_softmax(side_logits, dim=-1)  # (B, K, T, S)
        side_eye = torch.eye(self.sides, dtype=torch.float32, device=h.device)
        s_sc = side_eye.reshape(1, 1, 1, self.sides, self.sides).expand(
            batch_size, n_lines, t_bins, -1, -1
        )
        xr_raw = (
            self.x_head(h)
            .reshape(batch_size * n_lines * t_bins, self.x_bins, self.sides * self.channels)
            .transpose(1, 2)
            .contiguous()
        )
        xr_ref = xr_raw + _depthwise_conv1d_native(
            F.silu(_depthwise_conv1d_native(xr_raw, self.x_conv1)),
            self.x_conv2,
        )
        if not self.spatial_channel_head:
            h_sc = h.unsqueeze(-2).expand(batch_size, n_lines, t_bins, self.sides, self.d_model)
            chan_logits = _softcap(
                self.chan_head(torch.cat([h_sc, s_sc], dim=-1)),
                _HEAD_LOGIT_SOFTCAP,
            )
            log_p_chan = F.log_softmax(chan_logits, dim=-1)
            x_logits = _softcap(
                xr_ref.transpose(1, 2).reshape(
                    batch_size, n_lines, t_bins, self.x_bins, self.sides, self.channels
                ),
                _HEAD_LOGIT_SOFTCAP,
            )
            log_p_x = F.log_softmax(x_logits, dim=3)
            return (
                log_p_side.unsqueeze(3).unsqueeze(-1) + log_p_chan.unsqueeze(3) + log_p_x
            ).reshape(batch_size, n_lines, t_bins, self.cells)

        h_chan = (
            self.chan_h_drop(h)
            .unsqueeze(-2)
            .expand(batch_size, n_lines, t_bins, self.sides, self.d_model)
        )
        parts_c: list[Tensor] = [h_chan, s_sc]
        if self.audio_transients:
            at = (
                torch.zeros(
                    (batch_size, 1, t_bins, 1, self.d_model), dtype=torch.float32, device=h.device
                )
                if audio_trans is None
                else audio_trans.float().unsqueeze(-2)
            )
            parts_c.append(at.expand(batch_size, n_lines, t_bins, self.sides, self.d_model))
        if self.style_conditioning:
            se = (
                torch.zeros((batch_size, self.d_model), dtype=torch.float32, device=h.device)
                if style_emb is None
                else style_emb.float()
            )
            parts_c.append(
                se.reshape(batch_size, 1, 1, 1, self.d_model).expand(
                    batch_size, n_lines, t_bins, self.sides, self.d_model
                )
            )
        raw_chan = self.chan_fc2(F.silu(self.chan_norm(self.chan_fc1(torch.cat(parts_c, dim=-1)))))
        if self.style_conditioning and style_log_odds is not None:
            raw_chan = raw_chan + self.style_prior_gate * style_log_odds.float().reshape(
                batch_size, 1, 1, 1, self.channels
            )
        chan_logits = _softcap(raw_chan, _HEAD_LOGIT_SOFTCAP)

        xs_raw = (
            self.x_shared_head(h)
            .reshape(batch_size * n_lines * t_bins, self.x_bins, self.sides)
            .transpose(1, 2)
            .contiguous()
        )
        xs_ref = (
            (xs_raw + _depthwise_conv1d_native(F.silu(xs_raw), self.x_shared_conv))
            .transpose(1, 2)
            .reshape(batch_size, n_lines, t_bins, self.x_bins, self.sides, 1)
        )
        xr_6d = xr_ref.transpose(1, 2).reshape(
            batch_size, n_lines, t_bins, self.x_bins, self.sides, self.channels
        )
        xr_centered = xr_6d - xr_6d.mean(dim=3, keepdim=True)
        spatial_logits = _softcap(xs_ref + self.x_chan_res_gate * xr_centered, _HEAD_LOGIT_SOFTCAP)
        return (
            log_p_side.unsqueeze(3).unsqueeze(-1) + chan_logits.unsqueeze(3) + spatial_logits
        ).reshape(batch_size, n_lines, t_bins, self.cells)

    def _tau_bias_for(
        self,
        *,
        device: torch.device,
        subdivisions_per_beat: int,
        tau_start_bins: Tensor | None,
    ) -> Tensor | None:
        if self.tau_bias is None:
            return None
        if not self.periodic_tau_bias or tau_start_bins is None or subdivisions_per_beat <= 0:
            return self.tau_bias.float().reshape(1, self.t_bins)
        sub = max(1, int(subdivisions_per_beat))
        n_full = (self.t_bins // sub) * sub
        if n_full > 0:
            folded = self.tau_bias.float()[:n_full].reshape(-1, sub).mean(dim=0)
        else:
            folded = self.tau_bias.float()
            sub = int(folded.shape[0])
        pos = torch.arange(self.t_bins, device=device, dtype=torch.long).unsqueeze(0)
        idx = (pos + tau_start_bins.to(device=device, dtype=torch.long).unsqueeze(1)) % sub
        return folded[idx]

    def _stage_pool(
        self,
        h: Tensor,
        line_mask: Tensor,
        *,
        audio_trans: Tensor | None = None,
    ) -> Tensor:
        """舞台池化表征 `h_pool (B, T, d)`（可选零门控瞬态直连，RFC-0055 M3b）。"""
        batch_size = int(h.shape[0])
        lm_f = line_mask.to(dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)
        k_active = lm_f.sum(dim=1).clamp_min(1.0)
        h_mean = (h * lm_f).sum(dim=1) / k_active
        all_padded = (~line_mask.any(dim=1)).reshape(batch_size, 1, 1)
        h_masked_max = h.masked_fill(~line_mask.unsqueeze(-1).unsqueeze(-1), -1e9).amax(dim=1)
        h_max = torch.where(all_padded, torch.zeros_like(h_mean), h_masked_max)
        h_pool = 0.5 * (h_mean + h_max)
        if (
            self.cum_audio_proj is not None
            and self.cum_audio_gate is not None
            and audio_trans is not None
        ):
            h_pool = h_pool + torch.tanh(self.cum_audio_gate) * self.cum_audio_proj(
                audio_trans[:, 0].float()
            )
        return h_pool

    def chord_aux_loss(
        self,
        h_pool: Tensor,
        stage_counts: Tensor,
        stage_mask: Tensor,
    ) -> Tensor:
        """RFC-0055 M3c（零同步纯张量版）：在整舞台全遮盖时间片上监督并发桶 `{0, 1, 2, >=3}` 交叉熵。"""
        assert self.chord_head is not None
        logits = _softcap(self.chord_head(h_pool), _HEAD_LOGIT_SOFTCAP)  # (B, T, 4)
        flat_logits = logits.reshape(-1, 4)
        targets = stage_counts.reshape(-1).round().to(dtype=torch.long).clamp(0, 3)
        active_f = stage_mask.reshape(-1).to(dtype=torch.float32)
        weights = getattr(self, "_chord_class_weights", None)
        if not isinstance(weights, Tensor):
            weights = torch.tensor((0.25, 1.0, 1.5, 2.0), dtype=torch.float32, device=logits.device)
        w_tok = weights[targets] * active_f
        ce_tok = F.cross_entropy(flat_logits, targets, reduction="none") * w_tok
        denom = w_tok.sum()
        zero_term = 0.0 * logits.sum()
        return torch.where(denom > 0.0, ce_tok.sum() / denom.clamp_min(1e-12), zero_term)

    def _compute_rate_delta_and_pool(
        self,
        h: Tensor,
        line_mask: Tensor,
        feats_f: Tensor | None,
        *,
        audio_trans: Tensor | None = None,
        subdivisions_per_beat: int = 0,
        tau_start_bins: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """计算 `(delta, log_delta, h_pool)` `(B, K, T)`（fp32），复用 `h_pool` 消除重复池化。"""
        bias_bt = self._tau_bias_for(
            device=h.device,
            subdivisions_per_beat=subdivisions_per_beat,
            tau_start_bins=tau_start_bins,
        )
        if self.stage_routing and self.route_head is not None:
            h_pool = self._stage_pool(h, line_mask, audio_trans=audio_trans)

            stage_logits = self.cum_head(h_pool).squeeze(-1)  # (B, T)
            if feats_f is not None and self.use_cum_skip:
                skip_vals = self.cum_skip(feats_f).squeeze(-1)
                stage_logits = stage_logits + (
                    skip_vals * line_mask.unsqueeze(-1).to(dtype=torch.float32)
                ).sum(dim=1) / line_mask.sum(dim=1).clamp_min(1).to(dtype=torch.float32)
            if bias_bt is not None:
                stage_logits = stage_logits + bias_bt
            stage_logits = stage_logits.clamp(max=_CUM_LOGIT_CLAMP)
            delta_stage = F.softplus(stage_logits)  # (B, T)
            log_delta_stage = log_softplus_lambda(stage_logits)  # (B, T)

            raw_route = _softcap(self.route_head(h).squeeze(-1), _HEAD_LOGIT_SOFTCAP)  # (B, K, T)
            has_any_line = line_mask.any(dim=1, keepdim=True).unsqueeze(-1)
            safe_route = torch.where(
                line_mask.unsqueeze(-1) | (~has_any_line),
                raw_route,
                torch.full_like(raw_route, float("-inf")),
            )
            p_line = torch.softmax(safe_route, dim=1) * line_mask.unsqueeze(-1).to(
                dtype=torch.float32
            )
            log_p_line = F.log_softmax(safe_route, dim=1)
            delta = delta_stage.unsqueeze(1) * p_line
            log_delta = log_delta_stage.unsqueeze(1) + log_p_line
            return delta, log_delta, h_pool

        delta_logits = self.cum_head(h).squeeze(-1)
        if feats_f is not None and self.use_cum_skip:
            delta_logits = delta_logits + self.cum_skip(feats_f).squeeze(-1)
        if bias_bt is not None:
            delta_logits = delta_logits + bias_bt.unsqueeze(1)
        delta_logits = delta_logits.clamp(max=_CUM_LOGIT_CLAMP)
        delta = F.softplus(delta_logits)
        log_delta = log_softplus_lambda(delta_logits)
        return delta, log_delta, None

    def _compute_rate_delta(
        self,
        h: Tensor,
        line_mask: Tensor,
        feats_f: Tensor | None,
        *,
        audio_trans: Tensor | None = None,
        subdivisions_per_beat: int = 0,
        tau_start_bins: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """计算 `(delta, log_delta)` `(B, K, T)`（fp32）。"""
        delta, log_delta, _ = self._compute_rate_delta_and_pool(
            h,
            line_mask,
            feats_f,
            audio_trans=audio_trans,
            subdivisions_per_beat=subdivisions_per_beat,
            tau_start_bins=tau_start_bins,
        )
        return delta, log_delta

    def forward_with_chord(
        self,
        tokens: Tensor,
        grid: FieldGrid,
        *,
        line_mask: Tensor,
        range_mask: Tensor,
        input_features: Tensor | None = None,
        audio_trans: Tensor | None = None,
        style_emb: Tensor | None = None,
        style_log_odds: Tensor | None = None,
        tau_start_bins: Tensor | None = None,
        sample_cell_seconds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor, Tensor | None]:
        """tokens (B, K, T, d) -> fp32 (lam, cum, cell_prob, log_lam, chord_logits)（零额外开销复用 h_pool）。"""
        batch_size, n_lines, t_bins, _ = tokens.shape
        device_type = tokens.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            h = tokens.float()
            feats_f = None if input_features is None else input_features.float()
            h_pool: Tensor | None = None
            if self.mode == "factorized":
                delta, log_delta, h_pool = self._compute_rate_delta_and_pool(
                    h,
                    line_mask,
                    feats_f,
                    audio_trans=audio_trans,
                    subdivisions_per_beat=int(grid.subdivisions_per_beat),
                    tau_start_bins=tau_start_bins,
                )

                # 自回归条件结构分解 / 空间感知联合通道头（RFC-0044 / RFC-0051 R2）
                # 大 K/长窗在 fp32 保留 ~16 个 (B,K,T,1280) 中间张量极易撞破 8GB WDDM 物理显存：
                # 跨阈值时对 _factorized_cell_logits 启用激活检查点（preserve_rng_state=True 保证 Drop 逐位一致）。
                use_head_ckpt = (
                    self.training
                    and torch.is_grad_enabled()
                    and batch_size * n_lines * t_bins
                    >= _effective_checkpoint_threshold(tokens.device)
                )
                cell_logits = (
                    _activation_checkpoint(
                        self._factorized_cell_logits_pos,
                        h,
                        audio_trans,
                        style_emb,
                        style_log_odds,
                        use_reentrant=False,
                    )
                    if use_head_ckpt
                    else self._factorized_cell_logits(
                        h,
                        audio_trans=audio_trans,
                        style_emb=style_emb,
                        style_log_odds=style_log_odds,
                    )
                )
                if feats_f is not None and self.use_cell_skip:
                    cell_logits = cell_logits + self.cell_skip(feats_f)
                if self.cell_tau_bias is not None:
                    cell_logits = cell_logits + self.cell_tau_bias.float().reshape(
                        1, 1, self.t_bins, self.cells
                    )

                probability = torch.softmax(cell_logits, dim=-1).reshape(
                    batch_size, n_lines, t_bins, self.x_bins, self.sides, self.channels
                )
                log_probability = F.log_softmax(cell_logits, dim=-1).reshape(
                    batch_size, n_lines, t_bins, self.x_bins, self.sides, self.channels
                )
                if sample_cell_seconds is None:
                    lam = factorized_lambda(delta, probability, grid)
                    log_lam = factorized_log_lambda(
                        log_delta,
                        log_probability,
                        grid,
                        ref=log_probability,
                    )
                else:
                    cell_vol = (
                        sample_cell_seconds.to(device=delta.device, dtype=torch.float32)
                        * float(grid.dx)
                    ).reshape(batch_size, 1, t_bins, 1, 1, 1)
                    lam = delta.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * probability / cell_vol
                    log_lam = (
                        log_delta.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                        + log_probability
                        - torch.log(cell_vol.clamp_min(1e-30))
                    )
                cum: Tensor | None = cumulative_lambda_batched(lam, grid)
            else:
                raw = self.rate_head(h)
                if feats_f is not None and self.use_cell_skip:
                    raw = raw + self.cell_skip(feats_f)
                rate = F.softplus(raw).reshape(
                    batch_size, n_lines, t_bins, self.x_bins, self.sides, self.channels
                )
                lam = rate
                log_lam = log_softplus_lambda(raw).reshape(
                    batch_size, n_lines, t_bins, self.x_bins, self.sides, self.channels
                )
                probability = None
                cum = None
            chord_logits: Tensor | None = None
            if self.chord_head is not None:
                pool_c = (
                    self._stage_pool(h, line_mask, audio_trans=audio_trans)
                    if h_pool is None
                    else h_pool
                )
                chord_logits = _softcap(self.chord_head(pool_c), _HEAD_LOGIT_SOFTCAP)
            lam = lam * range_mask.reshape(1, 1, 1, -1, 1, 1).to(dtype=lam.dtype)
            lam = apply_line_mask_batched(lam, line_mask)
            log_lam = _mask_log_values(log_lam, range_mask.reshape(1, 1, 1, -1, 1, 1))
            log_lam = _mask_log_values(log_lam, line_mask)
        return lam, cum, probability, log_lam, chord_logits

    def forward(
        self,
        tokens: Tensor,
        grid: FieldGrid,
        *,
        line_mask: Tensor,
        range_mask: Tensor,
        input_features: Tensor | None = None,
        audio_trans: Tensor | None = None,
        style_emb: Tensor | None = None,
        style_log_odds: Tensor | None = None,
        tau_start_bins: Tensor | None = None,
        sample_cell_seconds: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor]:
        """tokens (B, K, T, d) -> fp32 (lam, cum, cell_prob, log_lam)。"""
        lam, cum, probability, log_lam, _ = self.forward_with_chord(
            tokens,
            grid,
            line_mask=line_mask,
            range_mask=range_mask,
            input_features=input_features,
            audio_trans=audio_trans,
            style_emb=style_emb,
            style_log_odds=style_log_odds,
            tau_start_bins=tau_start_bins,
            sample_cell_seconds=sample_cell_seconds,
        )
        return lam, cum, probability, log_lam


class MaskedFieldModel(nn.Module):
    """掩码补全强度场模型（Plan 04 主线 + RFC-0042/0044 稳定主干）。"""

    def __init__(self, config: ModelConfig, grid: FieldGrid) -> None:
        super().__init__()
        self.config = config
        self.grid = grid
        d_model = config.d_model
        self.audio_norm = _RMSNorm(config.audio_dim)
        self.audio_proj = nn.Linear(config.audio_dim, d_model)
        self.track_encoder = _PhysicalTrackEncoder(
            config.extended_dim if config.extended_dim > 0 else 0,
            d_model,
        )
        self.null_track_token: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, 1, 1, d_model)) if config.track_dropout > 0.0 else None
        )
        self.difficulty_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.difficulty_norm = _RMSNorm(d_model)
        self.embedding = FieldTokenEmbedding(config, grid)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, kind) for kind in config.layer_kinds()],
        )
        self.final_norm = _RMSNorm(d_model)
        self.head = FieldHead(config, grid)
        use_legacy_align = bool(config.audio_align) and not (
            bool(config.audio_transients) and (bool(config.audio_rope) or bool(config.audio_alibi))
        )
        self.audio_align_norm: _RMSNorm | None = (
            _RMSNorm(2 * config.audio_dim, eps=1e-2) if use_legacy_align else None
        )
        self.audio_align_proj: nn.Linear | None = (
            nn.Linear(2 * config.audio_dim, config.d_model) if use_legacy_align else None
        )
        self.audio_align_gate: nn.Parameter | None = (
            nn.Parameter(
                torch.full((1, 1, d_model), math.atanh(_ADA_GATE_INIT), dtype=torch.float32)
            )
            if (config.audio_align or config.audio_transients)
            else None
        )
        self.occ_cond_proj: nn.Linear | None = (
            nn.Linear(2, d_model) if bool(config.occ_cond) else None
        )
        if self.occ_cond_proj is not None:
            nn.init.zeros_(self.occ_cond_proj.weight)
            nn.init.zeros_(self.occ_cond_proj.bias)
        self.audio_trans_norm: _RMSNorm | None = (
            _RMSNorm(4 * config.audio_dim, eps=1e-2) if config.audio_transients else None
        )
        self.audio_trans_proj: nn.Linear | None = (
            nn.Linear(4 * config.audio_dim, d_model) if config.audio_transients else None
        )
        self.audio_trans_head_proj: nn.Linear | None = (
            nn.Linear(4 * config.audio_dim, d_model) if config.audio_transients else None
        )
        self.style_mlp: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(8, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            if config.style_conditioning
            else None
        )
        self.style_norm: _RMSNorm | None = _RMSNorm(d_model) if config.style_conditioning else None
        self.null_style_token: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, d_model)) if config.style_conditioning else None
        )
        self.style_ref_log_prior: nn.Parameter | None = (
            nn.Parameter(torch.zeros(4, dtype=torch.float32)) if config.style_conditioning else None
        )
        self._band_cache: dict[tuple[int, int, torch.device, torch.dtype], Tensor] = {}
        self._x_smooth_cache: dict[tuple[int, float, torch.device], Tensor] = {}
        self.cell_entropy_weight: float = 0.0
        #: 前向内部计算的默认损失归一化口径；训练器可覆写为 "measure"。
        self.loss_reduction: Reduction = "per_event"

    # ── 条件分支 ────────────────────────────────────────────────
    def difficulty_embedding(self, difficulty: Tensor) -> Tensor:
        """定数 difficulty -> (B, d)（经 _RMSNorm 稳幅）。"""
        encoded = sinusoidal_encoding(
            difficulty.to(dtype=torch.float32),
            self.config.d_model,
            max_period=self.config.position_max_period,
        )
        embedded: Tensor = self.difficulty_norm(self.difficulty_proj(encoded))
        return embedded

    def _semantic_audio_normed(self, batch: FieldBatch) -> Tensor:
        """语义音频归一化（训练期施加高斯噪声、时间条带遮挡与特征 Dropout）。"""
        normed: Tensor = self.audio_norm(batch.audio_emb)
        if not self.training:
            return normed
        noise_std = float(self.config.audio_noise_std)
        if noise_std > 0.0:
            normed = normed + torch.randn_like(normed) * noise_std
        batch_size, n_frames, _ = normed.shape
        t_prob = float(self.config.audio_time_mask_prob)
        if t_prob > 0.0 and n_frames > 1:
            max_w = max(
                1,
                min(
                    n_frames // 2,
                    round(float(self.config.audio_time_mask_max_s) * float(batch.frame_rate)),
                ),
            )
            apply_row = torch.rand((batch_size, 1), device=normed.device) < t_prob
            spans_w = torch.randint(1, max_w + 1, (batch_size, 2), device=normed.device)
            eff_lens = (
                batch.audio_lengths.to(device=normed.device, dtype=torch.long).clamp(1, n_frames)
                if batch.audio_lengths is not None
                else torch.full((batch_size,), n_frames, dtype=torch.long, device=normed.device)
            )
            max_starts = (eff_lens.unsqueeze(1) - spans_w).clamp_min(1).float()
            t_start = (torch.rand((batch_size, 2), device=normed.device) * max_starts).long()
            t_idx = torch.arange(n_frames, device=normed.device).reshape(1, 1, n_frames)
            masked = (
                (t_idx >= t_start.unsqueeze(-1)) & (t_idx < (t_start + spans_w).unsqueeze(-1))
            ).any(dim=1)
            normed = normed.masked_fill((masked & apply_row).unsqueeze(-1), 0.0)
        f_drop = float(self.config.audio_feat_dropout)
        if f_drop > 0.0:
            normed = F.dropout(normed, p=f_drop, training=True)
        return normed

    def _field_seconds_batched(self, batch: FieldBatch, *, device: torch.device) -> Tensor:
        """返回 `(1, T)` 或 `(B, T)` 的窗口局部秒坐标（全部由 `FieldGrid` 派生）。"""
        if batch.sample_tau_seconds is None:
            return self._field_seconds(batch.grid, device=device).reshape(1, -1)
        return batch.sample_tau_seconds.to(device=device, dtype=torch.float32)

    @staticmethod
    def _gather_audio_frames(audio: Tensor, frame_idx: Tensor) -> Tensor:
        if frame_idx.dim() == 1:
            return audio[:, frame_idx]
        if int(frame_idx.shape[0]) == 1 and int(audio.shape[0]) > 1:
            return audio[:, frame_idx[0]]
        b_idx = torch.arange(int(audio.shape[0]), device=audio.device).unsqueeze(1)
        return audio[b_idx, frame_idx]

    def _aligned_frame_index(
        self,
        batch: FieldBatch,
        grid: FieldGrid,
        device: torch.device,
    ) -> Tensor:
        """单网格返回 `(T,)`，跨网格/变长返回 `(B, T)` 音频帧下标（不越界至尾填充帧）。"""
        n_frames = max(1, int(batch.audio_emb.shape[1]))
        if batch.sample_tau_seconds is None and batch.audio_lengths is None:
            seconds_1d = self._field_seconds(grid, device=device)
            return (
                (seconds_1d * float(batch.frame_rate))
                .round()
                .to(dtype=torch.long)
                .clamp(0, n_frames - 1)
            )
        seconds = self._field_seconds_batched(batch, device=device)
        raw = (seconds * float(batch.frame_rate)).round().to(dtype=torch.long).clamp_min(0)
        if batch.audio_lengths is None:
            return raw.clamp_max(n_frames - 1)
        max_valid = (
            (batch.audio_lengths.to(device=device, dtype=torch.long) - 1)
            .clamp(0, n_frames - 1)
            .unsqueeze(1)
        )
        return torch.minimum(raw, max_valid)

    def _aligned_audio(
        self,
        batch: FieldBatch,
        grid: FieldGrid,
        device: torch.device,
        *,
        semantic_normed: Tensor | None = None,
    ) -> Tensor:
        """(B, 1, T, d)：把**该 τ 切片对应时刻**的音频帧（及其差分）投影进 token 空间。"""
        audio = self._semantic_audio_normed(batch) if semantic_normed is None else semantic_normed
        frame = self._aligned_frame_index(batch, grid, device)
        previous = torch.clamp_min(frame - 1, 0)
        current = self._gather_audio_frames(audio, frame)
        delta = current - self._gather_audio_frames(audio, previous)
        features = torch.cat([current, delta], dim=-1)
        assert self.audio_align_proj is not None
        if self.audio_align_norm is not None:
            features = self.audio_align_norm(features)
        projected: Tensor = self.audio_align_proj(features)
        if self.audio_align_gate is not None:
            projected = torch.tanh(self.audio_align_gate).to(dtype=projected.dtype) * projected
        return projected.to(dtype=current.dtype).unsqueeze(1)

    def _regularize_transient_input(self, audio: Tensor) -> Tensor:
        """训练期对瞬态支路原始 MERT 施加高斯噪声与跨时间帧一致通道丢弃（防差分人工尖峰）。"""
        if not (self.training and bool(self.config.audio_trans_regularize)):
            return audio
        noise_std = float(self.config.audio_noise_std)
        if noise_std > 0.0:
            audio = audio + torch.randn_like(audio) * noise_std
        f_drop = float(self.config.audio_feat_dropout)
        if f_drop > 0.0:
            keep_p = 1.0 - f_drop
            chan_mask = (
                torch.rand((int(audio.shape[0]), 1, int(audio.shape[-1])), device=audio.device)
                < keep_p
            ).to(dtype=audio.dtype) / keep_p
            audio = audio * chan_mask
        return audio

    def _apply_transient_time_mask(self, feats: Tensor, grid: FieldGrid) -> Tensor:
        """差分计算后对瞬态特征施加整格时间条带置零（零边界差分伪峰）。"""
        if not (self.training and bool(self.config.audio_trans_regularize)):
            return feats
        t_prob = float(self.config.audio_time_mask_prob)
        batch_size, t_bins = int(feats.shape[0]), int(feats.shape[1])
        if t_prob <= 0.0 or t_bins <= 1:
            return feats
        step_s = max(float(grid.tau_seconds()[-1]) / max(1, t_bins - 1), 1e-4)
        max_w = max(1, min(t_bins // 2, round(float(self.config.audio_time_mask_max_s) / step_s)))
        apply_row = torch.rand((batch_size, 1), device=feats.device) < t_prob
        spans_w = torch.randint(1, max_w + 1, (batch_size, 2), device=feats.device)
        max_starts = (t_bins - spans_w).clamp_min(1).float()
        t_start = (torch.rand((batch_size, 2), device=feats.device) * max_starts).long()
        t_idx = torch.arange(t_bins, device=feats.device).reshape(1, 1, t_bins)
        masked = (
            (t_idx >= t_start.unsqueeze(-1)) & (t_idx < (t_start + spans_w).unsqueeze(-1))
        ).any(dim=1)
        return feats.masked_fill((masked & apply_row).unsqueeze(-1), 0.0)

    def _compute_audio_transients(
        self, batch: FieldBatch, grid: FieldGrid, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """构造衍生帧距多尺度音频瞬态特征 -> `(主干门控注入 (B,1,T,d), 通道头直连 (B,1,T,d))`。"""
        if batch.frame_rate <= 0.0:
            raise ValueError(f"frame_rate 必须为正（派生量），得到 {batch.frame_rate!r}")
        audio = self._regularize_transient_input(self.audio_norm(batch.audio_emb))
        n_frames = int(audio.shape[1])
        frame = self._aligned_frame_index(batch, grid, device)
        d_short = max(1, round(_AUDIO_TRANSIENT_SHORT_S * float(batch.frame_rate)))
        d_med = max(2, round(_AUDIO_TRANSIENT_MED_S * float(batch.frame_rate)))
        f_prev_s = torch.clamp_min(frame - d_short, 0)
        if batch.audio_lengths is None:
            f_next_s = torch.clamp_max(frame + d_short, n_frames - 1)
        else:
            max_frame = (
                (batch.audio_lengths.to(device=device, dtype=torch.long) - 1)
                .clamp(0, n_frames - 1)
                .unsqueeze(1)
            )
            f_next_s = torch.minimum(frame + d_short, max_frame)
        f_prev_m = torch.clamp_min(frame - d_med, 0)
        cur = self._gather_audio_frames(audio, frame)
        prev_s = self._gather_audio_frames(audio, f_prev_s)
        next_s = self._gather_audio_frames(audio, f_next_s)
        prev_m = self._gather_audio_frames(audio, f_prev_m)
        delta_s = cur - prev_s
        accel_s = cur - 0.5 * (prev_s + next_s)
        flux_m = F.relu(cur - 0.5 * (prev_s + prev_m))
        feats = self._apply_transient_time_mask(
            torch.cat([cur, delta_s, accel_s, flux_m], dim=-1), grid
        )
        if self.audio_trans_norm is not None:
            feats = self.audio_trans_norm(feats)
        assert self.audio_trans_proj is not None
        assert self.audio_trans_head_proj is not None
        trunk_inj: Tensor = self.audio_trans_proj(feats)
        if self.audio_align_gate is not None:
            trunk_inj = torch.tanh(self.audio_align_gate).to(dtype=trunk_inj.dtype) * trunk_inj
        head_byp: Tensor = self.audio_trans_head_proj(feats)
        byp_drop = float(self.config.audio_trans_dropout)
        if self.training and byp_drop > 0.0:
            trunk_inj = F.dropout(trunk_inj, p=byp_drop, training=True)
            head_byp = F.dropout(head_byp, p=byp_drop, training=True)
        return trunk_inj.to(dtype=cur.dtype).unsqueeze(1), head_byp.to(dtype=cur.dtype).unsqueeze(1)

    def encode_style(self, batch: FieldBatch, *, device: torch.device) -> tuple[Tensor, Tensor]:
        """把可选整谱风格比例编码为 `(style_emb (B, d), style_log_odds (B, C))`（仅直连 chan_mlp）。"""
        batch_size = batch.batch_size()
        channels = int(batch.grid.channels)
        assert self.style_mlp is not None
        assert self.style_norm is not None
        assert self.null_style_token is not None
        assert self.style_ref_log_prior is not None
        if batch.style_ratios is None:
            return (
                self.null_style_token.expand(batch_size, -1),
                torch.zeros((batch_size, channels), dtype=torch.float32, device=device),
            )
        ratios = batch.style_ratios.to(device=device, dtype=torch.float32).clamp_min(1e-4)
        ratios = ratios / ratios.sum(dim=-1, keepdim=True)
        log_r = torch.log(ratios)
        clr = log_r - log_r.mean(dim=-1, keepdim=True)
        emb = self.style_norm(self.style_mlp(torch.cat([ratios, clr], dim=-1)))
        centered_odds = log_r - self.style_ref_log_prior.unsqueeze(0)
        centered_odds = centered_odds - centered_odds.mean(dim=-1, keepdim=True)
        if self.training and float(self.config.style_dropout) > 0.0:
            keep = torch.rand(batch_size, 1, device=device) >= float(self.config.style_dropout)
            emb = torch.where(keep, emb, self.null_style_token.expand(batch_size, -1))
            centered_odds = centered_odds * keep.to(dtype=torch.float32)
        full_odds = torch.zeros((batch_size, channels), dtype=torch.float32, device=device)
        for idx_r, ch_idx in enumerate(_ONSET_STYLE_INDICES):
            if ch_idx < channels:
                full_odds[:, ch_idx] = centered_odds[:, idx_r]
        return emb, full_odds

    def _field_seconds(self, grid: FieldGrid, *, device: torch.device) -> Tensor:
        """窗口局部 τ 格 -> **窗口内秒数**（不缓存，严防跨窗口错位）。"""
        return torch.as_tensor(grid.tau_seconds(), dtype=torch.float32, device=device)

    def encode_audio(self, batch: FieldBatch, *, semantic_normed: Tensor | None = None) -> Tensor:
        """(B, T_audio, D) -> (B, T_audio, d)；启用 `audio_rope` 时由相对帧秒 RoPE 对齐，不再叠粗绝对秒编码。"""
        if batch.frame_rate <= 0.0:
            raise ValueError(f"frame_rate 必须为正（派生量），得到 {batch.frame_rate!r}")
        normed = self._semantic_audio_normed(batch) if semantic_normed is None else semantic_normed
        audio: Tensor = self.audio_proj(normed)
        if self.config.audio_rope or self.config.audio_alibi:
            return audio
        time_steps = int(batch.audio_emb.shape[1])
        seconds = torch.arange(time_steps, dtype=torch.float32, device=audio.device) / float(
            batch.frame_rate,
        )
        positioned: Tensor = audio + sinusoidal_encoding(
            seconds,
            self.config.d_model,
            max_period=self.config.position_max_period,
        ).reshape(1, time_steps, -1)
        return positioned

    def _compute_occ_cond_feats(
        self,
        tok_occ: Tensor,
        vis_counts_tok: Tensor,
        line_mask: Tensor,
        grid: FieldGrid,
    ) -> Tensor:
        """构造无目标泄漏的 `(B, 2)` 遮盖态条件摘要 `[occ_frac, log1p(vis_events / vis_beats)]`。"""
        eff_occ = torch.ones_like(tok_occ) if self.embedding.blind else tok_occ
        lm_bkt = line_mask.unsqueeze(-1).expand_as(eff_occ)
        active_tok = lm_bkt.to(dtype=torch.float32).sum(dim=(1, 2)).clamp_min(1.0)
        occ_tok = (eff_occ & lm_bkt).to(dtype=torch.float32).sum(dim=(1, 2))
        occ_frac = (occ_tok / active_tok).clamp(0.0, 1.0)
        if self.embedding.blind:
            vis_rate = torch.zeros_like(occ_frac)
        else:
            vis_mask = (~eff_occ) & lm_bkt
            vis_events = (
                vis_counts_tok.to(dtype=torch.float32) * vis_mask.to(dtype=torch.float32)
            ).sum(dim=(1, 2))
            vis_beats = (
                vis_mask.to(dtype=torch.float32).sum(dim=(1, 2))
                / float(max(1, int(grid.subdivisions_per_beat)))
            ).clamp_min(1.0)
            vis_rate = torch.log1p(vis_events / vis_beats)
        return torch.stack([occ_frac, vis_rate], dim=-1)

    def encode_tracks(self, batch: FieldBatch) -> Tensor:
        """(B, K, T_line, F) -> (B, K*T_line, d)（无奇点物理编码 + 可选模态 Dropout）。"""
        tracks = batch.line_tracks
        if self.config.extended_dim > 0:
            if batch.extended_tracks is None:
                raise ValueError("配置启用了 extended 轨但 batch 未提供 extended_tracks")
            if int(batch.extended_tracks.shape[-1]) != self.config.extended_dim:
                raise ValueError(
                    f"extended_tracks 通道数应为 {self.config.extended_dim}，"
                    f"得到 {batch.extended_tracks.shape[-1]}",
                )
            tracks = torch.cat([tracks, batch.extended_tracks.to(dtype=tracks.dtype)], dim=-1)
        elif batch.extended_tracks is not None:
            raise ValueError(
                "batch 提供了 extended_tracks 但配置 extended_dim == 0（拒绝静默丢弃）"
            )
        batch_size, n_lines, t_line, _ = tracks.shape
        projected = self.track_encoder(tracks)
        if not self.config.track_input:
            projected = torch.zeros_like(projected)
        elif (
            self.training and self.config.track_dropout > 0.0 and self.null_track_token is not None
        ):
            keep = torch.rand(batch_size, n_lines, 1, 1, device=tracks.device) >= float(
                self.config.track_dropout
            )
            projected = torch.where(
                keep,
                projected,
                self.null_track_token.to(dtype=projected.dtype).expand_as(projected),
            )
        positions = torch.arange(t_line, dtype=torch.float32, device=tracks.device)
        projected = projected + sinusoidal_encoding(
            positions,
            self.config.d_model,
            max_period=self.config.position_max_period,
        ).reshape(1, 1, t_line, -1)
        line_ids = torch.arange(n_lines, device=tracks.device)
        projected = projected + self.embedding.line_embedding(line_ids).reshape(1, n_lines, 1, -1)
        flattened: Tensor = projected.reshape(batch_size, n_lines * t_line, self.config.d_model)
        return flattened

    # ── 自注意力的两种作用域 ─────────────────────────────────────
    def band_mask(self, t_bins: int, *, device: torch.device, dtype: torch.dtype) -> Tensor | None:
        """滑动窗口**加性对数掩码** `(T, T)`（窗内 `0.0`，窗外 `-inf`）；全可见返回 `None`。"""
        window = self.config.window
        if window < 0 or 2 * window + 1 >= t_bins:
            return None
        key = (t_bins, window, device, dtype)
        cached = self._band_cache.get(key)
        if cached is None:
            index = torch.arange(t_bins, device=device)
            distance = (index.reshape(-1, 1) - index.reshape(1, -1)).abs()
            cached = torch.zeros((t_bins, t_bins), dtype=dtype, device=device).masked_fill(
                distance > window,
                float("-inf"),
            )
            self._band_cache[key] = cached
        return cached

    def _prepare_audio_pos_args(
        self,
        batch: FieldBatch,
        *,
        n_lines: int,
        t_bins: int,
        audio_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[
        tuple[Tensor, Tensor] | None,
        tuple[Tensor, Tensor] | None,
        Tensor | None,
        float,
    ]:
        """构造音频交叉注意力的连续帧秒 RoPE 与多尺度非对称 Audio-ALiBi 参数。"""
        if not (self.config.audio_rope or self.config.audio_alibi):
            return None, None, None, 0.0
        q_sec_bt = self._field_seconds_batched(batch, device=device)
        audio_q_sec = q_sec_bt if self.config.audio_alibi else None
        audio_frame_period_s = (1.0 / float(batch.frame_rate)) if self.config.audio_alibi else 0.0
        if not self.config.audio_rope:
            return None, None, audio_q_sec, audio_frame_period_s
        batch_size = batch.batch_size()
        u_q_bt = q_sec_bt * float(batch.frame_rate)
        if int(u_q_bt.shape[0]) == 1:
            u_q_pos = u_q_bt[0].unsqueeze(0).expand(n_lines, t_bins).reshape(n_lines * t_bins)
        else:
            u_q_pos = (
                u_q_bt.unsqueeze(1)
                .expand(batch_size, n_lines, t_bins)
                .reshape(batch_size, n_lines * t_bins)
            )
        u_k_pos = torch.arange(audio_len, dtype=torch.float32, device=device)
        q_rope = precompute_rope_cos_sin(
            u_q_pos,
            head_dim,
            max_period=float(self.config.audio_rope_max_period),
            dtype=dtype,
            device=device,
        )
        k_rope = precompute_rope_cos_sin(
            u_k_pos,
            head_dim,
            max_period=float(self.config.audio_rope_max_period),
            dtype=dtype,
            device=device,
        )
        return q_rope, k_rope, audio_q_sec, audio_frame_period_s

    def decode(
        self,
        batch: FieldBatch,
        tokens: Tensor,
        *,
        semantic_normed: Tensor | None = None,
        occ_cond_feats: Tensor | None = None,
        occ_frac: Tensor | None = None,
    ) -> Tensor:
        """把 (B, K, T, d) 过完整解码器栈（局部 / 全局层交替）与终层 norm。"""
        batch_size, n_lines, t_bins, d_model = tokens.shape
        cond = self.difficulty_embedding(batch.difficulty)
        if self.occ_cond_proj is not None and occ_cond_feats is not None:
            cond = cond + self.occ_cond_proj(occ_cond_feats.to(dtype=cond.dtype))
        audio = self.encode_audio(batch, semantic_normed=semantic_normed)
        tracks = self.encode_tracks(batch)
        line_mask = batch.line_mask_bool()
        t_line = int(tracks.shape[1]) // n_lines
        own_tracks = tracks.reshape(batch_size, n_lines, t_line, d_model).reshape(
            batch_size * n_lines, t_line, d_model
        )
        prefix_lm = bool(batch.prefix_line_mask)
        k_lens = line_mask.sum(dim=1).to(dtype=torch.int32) if prefix_lm else None
        tracks_k_lens = None if k_lens is None else k_lens * t_line
        tracks_q_lens = None if k_lens is None else k_lens * t_bins
        tracks_kpm = (
            None
            if prefix_lm
            else (~line_mask)
            .reshape(batch_size, n_lines, 1)
            .expand(batch_size, n_lines, t_line)
            .reshape(batch_size, n_lines * t_line)
        )
        audio_k_lens = (
            None
            if batch.audio_lengths is None
            else batch.audio_lengths.to(device=tokens.device, dtype=torch.int32)
        )
        head_dim = d_model // self.config.n_heads
        tau_pos = torch.arange(t_bins, dtype=torch.float32, device=tokens.device)
        rope_cos_sin = precompute_rope_cos_sin(
            tau_pos,
            head_dim,
            max_period=self.config.position_max_period,
            dtype=tokens.dtype,
            device=tokens.device,
        )
        audio_q_rope, audio_k_rope, audio_q_sec, audio_k_dt = self._prepare_audio_pos_args(
            batch,
            n_lines=n_lines,
            t_bins=t_bins,
            audio_len=int(audio.shape[1]),
            head_dim=head_dim,
            dtype=tokens.dtype,
            device=tokens.device,
        )
        no_line_padding = batch.has_line_padding is False
        n_layers_total = len(self.layers)
        bkt = batch_size * n_lines * t_bins
        ckpt_thresh = _effective_checkpoint_threshold(tokens.device, n_layers=n_layers_total)
        use_ckpt_any = self.training and torch.is_grad_enabled() and bkt >= ckpt_thresh
        # 大显存 GPU 上触发检查点时，常规长尾先仅重算前半层减半开销，仅在 2× 超大长尾才全层重算
        ckpt_half_only = (
            use_ckpt_any and _is_large_vram_device(tokens.device) and bkt < 2 * ckpt_thresh
        )
        for layer_idx, module in enumerate(self.layers):
            assert isinstance(module, DecoderLayer)
            use_ckpt = use_ckpt_any and (not ckpt_half_only or layer_idx < n_layers_total // 2)
            if module.kind == "local":
                attn_mask = self.band_mask(t_bins, device=tokens.device, dtype=tokens.dtype)

                def _run_local(
                    tok: Tensor,
                    *,
                    _mod: DecoderLayer = module,
                    _attn_mask: Tensor | None = attn_mask,
                ) -> Tensor:
                    return _mod.forward_local(
                        tok,
                        cond,
                        audio,
                        own_tracks,
                        attn_mask=_attn_mask,
                        tau_positions=tau_pos,
                        rope_cos_sin=rope_cos_sin,
                        band_window=int(self.config.window),
                        audio_k_lens=audio_k_lens,
                        audio_q_rope_cos_sin=audio_q_rope,
                        audio_k_rope_cos_sin=audio_k_rope,
                        audio_q_sec=audio_q_sec,
                        audio_k_dt=audio_k_dt,
                    )

                tokens = (
                    _activation_checkpoint(_run_local, tokens, use_reentrant=False)
                    if use_ckpt
                    else _run_local(tokens)
                )
            elif self.config.global_mode == "axial":

                def _run_axial(tok: Tensor, *, _mod: DecoderLayer = module) -> Tensor:
                    return _mod.forward_axial(
                        tok,
                        cond,
                        audio,
                        tracks,
                        line_mask=line_mask,
                        tracks_padding_mask=tracks_kpm,
                        tau_positions=tau_pos,
                        rope_cos_sin=rope_cos_sin,
                        audio_k_lens=audio_k_lens,
                        audio_q_rope_cos_sin=audio_q_rope,
                        audio_k_rope_cos_sin=audio_k_rope,
                        audio_q_sec=audio_q_sec,
                        audio_k_dt=audio_k_dt,
                        line_k_lens=k_lens,
                        tracks_k_lens=tracks_k_lens,
                        tracks_q_lens=tracks_q_lens,
                        prefix_line_mask=prefix_lm,
                        no_line_padding=no_line_padding,
                        occ_frac=occ_frac,
                    )

                tokens = (
                    _activation_checkpoint(_run_axial, tokens, use_reentrant=False)
                    if use_ckpt
                    else _run_axial(tokens)
                )
            else:
                padding = (
                    (~line_mask)
                    .reshape(batch_size, n_lines, 1)
                    .expand(
                        batch_size,
                        n_lines,
                        t_bins,
                    )
                    .reshape(batch_size, n_lines * t_bins)
                )

                def _run_joint(
                    tok: Tensor,
                    *,
                    _mod: DecoderLayer = module,
                    _padding: Tensor = padding,
                ) -> Tensor:
                    flat_in = tok.reshape(batch_size, n_lines * t_bins, d_model)
                    out: Tensor = _mod(
                        flat_in,
                        cond,
                        audio,
                        tracks,
                        key_padding_mask=_padding,
                        tracks_padding_mask=tracks_kpm,
                        audio_k_lens=audio_k_lens,
                        audio_q_rope_cos_sin=audio_q_rope,
                        audio_k_rope_cos_sin=audio_k_rope,
                    )
                    return out.reshape(batch_size, n_lines, t_bins, d_model)

                tokens = (
                    _activation_checkpoint(_run_joint, tokens, use_reentrant=False)
                    if use_ckpt
                    else _run_joint(tokens)
                )
        normalized: Tensor = self.final_norm(tokens)
        return normalized

    def _compute_chord_aux_term(
        self,
        h: Tensor,
        counts_tok: Tensor,
        tok_occ: Tensor,
        batch: FieldBatch,
        audio_trans: Tensor | None,
        *,
        h_pool: Tensor | None = None,
    ) -> Tensor | None:
        """统一计算 `forward_state` 与 `forward_train_fast` 的多押辅助损失项（复用 `h_pool` 防双算）。"""
        if self.config.chord_aux_weight <= 0.0 or self.head.chord_head is None:
            return None
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            lm_b = batch.line_mask_bool()
            pool = (
                self.head._stage_pool(h.float(), lm_b, audio_trans=audio_trans)
                if h_pool is None
                else h_pool
            )
            valid_bt = (batch.valid_domain_mask_bool() & lm_b.unsqueeze(-1)).any(dim=1)
            stage_all_occ = (tok_occ | (~lm_b.unsqueeze(-1))).all(dim=1) & valid_bt
            stage_counts = (
                counts_tok.to(dtype=torch.float32) * lm_b.unsqueeze(-1).to(dtype=torch.float32)
            ).sum(dim=1)
            chord_ce = self.head.chord_aux_loss(pool, stage_counts, stage_all_occ)
        return float(self.config.chord_aux_weight) * chord_ce

    # ── 前向 ───────────────────────────────────────────────────
    def forward_state(  # noqa: PLR0912, PLR0915
        self,
        batch: FieldBatch,
        state: Tensor,
        occlusion: Tensor,
        *,
        compute_loss: bool = False,
    ) -> FieldOutput:
        """用**任意**可见场状态前向（迭代并行解码的中间状态走这里）。"""
        expected = batch.batch_field_shape()
        if tuple(state.shape) != expected or tuple(occlusion.shape) != expected:
            raise AssertionError(f"state / occlusion 必须是 {expected}")
        need_features = self.head.use_cum_skip or self.head.use_cell_skip
        n_lines = batch.n_lines()
        t_bins = batch.grid.t_bins
        seconds = (
            self._field_seconds_batched(batch, device=state.device)
            if self.config.seconds_position
            else None
        )
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and not need_features
            and batch.batch_size() * n_lines * t_bins
            >= _effective_checkpoint_threshold(state.device)
        )
        if use_ckpt:

            def _embed_only(st: Tensor, occ: Tensor) -> Tensor:
                emb, _ = self.embedding(
                    st,
                    occ,
                    n_lines=n_lines,
                    t_bins=t_bins,
                    device=st.device,
                    seconds=seconds,
                    tau_start_bins=batch.tau_start_bins,
                    need_features=False,
                )
                result: Tensor = emb
                return result

            tokens = _activation_checkpoint(_embed_only, state, occlusion, use_reentrant=False)
            features = None
        else:
            tokens, features = self.embedding(
                state,
                occlusion,
                n_lines=n_lines,
                t_bins=t_bins,
                device=state.device,
                seconds=seconds,
                tau_start_bins=batch.tau_start_bins,
                need_features=need_features,
            )
        sem_normed = self._semantic_audio_normed(batch)
        audio_trans: Tensor | None = None
        if self.audio_trans_proj is not None:
            trunk_trans, audio_trans = self._compute_audio_transients(
                batch, batch.grid, state.device
            )
            tokens = tokens + trunk_trans
        elif self.audio_align_proj is not None:
            tokens = tokens + self._aligned_audio(
                batch, batch.grid, state.device, semantic_normed=sem_normed
            )
        style_emb: Tensor | None = None
        style_log_odds: Tensor | None = None
        if self.config.style_conditioning:
            style_emb, style_log_odds = self.encode_style(batch, device=state.device)
        occ_cond_feats: Tensor | None = None
        occ_frac_b: Tensor | None = None
        if self.occ_cond_proj is not None or bool(self.config.blind_line_gate_suppression):
            tok_occ_state = occlusion.reshape(
                batch.batch_size(), n_lines, t_bins, -1
            ).any(dim=-1)
            vis_counts_tok = state.sum(dim=(3, 4, 5))
            occ_feats_tmp = self._compute_occ_cond_feats(
                tok_occ_state, vis_counts_tok, batch.line_mask_bool(), batch.grid
            )
            occ_frac_b = occ_feats_tmp[:, 0]
            if self.occ_cond_proj is not None:
                occ_cond_feats = occ_feats_tmp
        tokens = self.decode(
            batch,
            tokens,
            semantic_normed=sem_normed,
            occ_cond_feats=occ_cond_feats,
            occ_frac=occ_frac_b,
        )
        lam, cum, probability, log_lam, chord_logits = self.head.forward_with_chord(
            tokens,
            batch.grid,
            line_mask=batch.line_mask_bool(),
            range_mask=batch.range_mask_bool(),
            input_features=features,
            audio_trans=audio_trans,
            style_emb=style_emb,
            style_log_odds=style_log_odds,
            tau_start_bins=batch.tau_start_bins,
            sample_cell_seconds=batch.sample_cell_seconds,
        )
        if self.config.mask_lambda and bool(occlusion.any()):
            lam = lam * occlusion.to(dtype=lam.dtype)
            if cum is not None:
                cum = cumulative_lambda_batched(lam, batch.grid)
            if log_lam is not None:
                log_lam = _mask_log_values(log_lam, occlusion)
        if self.config.check_lambda:
            assert_lambda_valid(lam)
        diagnostics: dict[str, Tensor] = {
            "occlusion_ratio": torch.as_tensor(occlusion_ratio(batch), dtype=torch.float32),
            "lam_max": lam.amax(),
        }
        output = FieldOutput(
            lam=lam,
            cum=cum,
            cell_prob=probability,
            loss=None,
            diagnostics=diagnostics,
            log_lam=log_lam,
            chord_logits=chord_logits,
        )
        if compute_loss and batch.counts is not None:
            loss = (
                masked_poisson_loss(
                    output,
                    batch,
                    reduction=self.loss_reduction,
                    subdomain=bool(self.config.mask_lambda),
                )
                if batch.occlusion is not None
                else full_poisson_loss(output, batch, reduction=self.loss_reduction)
            )
            if self.cell_entropy_weight > 0.0 and output.cell_prob is not None:
                loss = loss + self._cell_entropy_penalty(output, batch)
            if batch.occlusion is not None:
                tok_occ_s = occlusion.reshape(batch.batch_size(), n_lines, t_bins, -1).any(dim=-1)
                chord_term = self._compute_chord_aux_term(
                    tokens, batch.counts.sum(dim=(3, 4, 5)), tok_occ_s, batch, audio_trans
                )
                if chord_term is not None:
                    loss = loss + chord_term.to(dtype=loss.dtype)
            output = replace(output, loss=loss)
        return output

    def _cell_entropy_penalty(self, output: FieldOutput, batch: FieldBatch) -> Tensor:
        """`w · (1/r) · Σ_被遮盖 n · H(p) / D`——把空间分布从「又尖又错」推向平坦。"""
        from beatmorph.generation.losses import (
            _counts_or_raise,
            event_normalizer,
            measure_normalizer,
        )

        prob = output.cell_prob
        assert prob is not None
        counts = _counts_or_raise(batch).to(dtype=prob.dtype)
        occl = batch.occlusion_bool()
        valid_domain = batch.valid_domain_mask_bool().unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        supervised = counts * (occl & valid_domain).to(dtype=counts.dtype)
        n_token = supervised.sum(dim=(3, 4, 5))
        safe = prob.clamp_min(1e-30)
        entropy = -(safe * safe.log()).sum(dim=(3, 4, 5))
        per_line = apply_line_mask_batched((n_token * entropy).sum(dim=2), batch.line_mask_bool())
        use_sub = bool(self.config.mask_lambda)
        ratio = 1.0 if use_sub else occlusion_ratio(batch)
        if ratio <= 0.0:
            return torch.zeros((), dtype=prob.dtype, device=prob.device)
        denom = (
            measure_normalizer(batch, subdomain=use_sub)
            if self.loss_reduction == "measure"
            else event_normalizer(batch)
        )
        return per_line.sum() * (self.cell_entropy_weight / ratio) / denom

    def can_use_fast_train(self, batch: FieldBatch) -> bool:
        """判断是否满足 RFC-0052 / RFC-0054 Token 折叠稀疏训练前向的精确恒等前提。"""
        head_ok = (
            self.head.mode == "factorized"
            and not self.head.use_cum_skip
            and not self.head.use_cell_skip
            and self.head.cell_tau_bias is None
        )
        has_targets = (
            batch.sparse_targets is not None and not batch.sparse_targets.counts_tok.requires_grad
        ) or (batch.counts is not None and not batch.counts.requires_grad)
        return (
            has_targets
            and batch.verified_token_occlusion() is not None
            and bool(self.config.mask_lambda)
            and head_ok
            and self.cell_entropy_weight <= 0.0
            and self.loss_reduction in {"measure", "per_event"}
            and batch.range_mask is None
            and bool(np.all(batch.grid.range_mask()))
        )

    def _x_smooth_matrix_for_sigma(self, device: torch.device, sigma: float) -> Tensor | None:
        """构造指定带宽 `sigma` 的列归一化截断 1D 高斯 X 轴平滑矩阵 `(X, X)`（严格质量守恒）。"""
        if not self.training or sigma <= 0.0:
            return None
        x_bins = self.head.x_bins
        key = (x_bins, float(sigma), device)
        cached = self._x_smooth_cache.get(key)
        if cached is not None:
            return cached
        radius = min(6, max(1, math.ceil(3.0 * sigma)))
        idx = torch.arange(x_bins, dtype=torch.float32, device=device)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        weights = torch.exp(-(dist * dist) / (2.0 * sigma * sigma))
        weights = weights.masked_fill(dist > float(radius), 0.0)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        self._x_smooth_cache[key] = weights
        return weights

    def _x_smooth_matrix(self, device: torch.device) -> Tensor | None:
        """构造默认带宽 `x_smooth_sigma_bins` 的列归一化截断 1D 高斯平滑矩阵 `(X, X)`。"""
        return self._x_smooth_matrix_for_sigma(device, float(self.config.x_smooth_sigma_bins))

    def _apply_x_smoothing(
        self,
        counts_act: Tensor,
        b_i: Tensor,
        occ_frac: Tensor | None,
    ) -> Tensor:
        """按窗口遮盖率对活性事件目标施加质量守恒 X 轴高斯/均匀兜底与盲态起手通道平滑（RFC-0056/0057）。"""
        smooth_mat = self._x_smooth_matrix(counts_act.device)
        blind_sigma = float(self.config.x_smooth_blind_sigma_bins)
        smooth_blind = (
            self._x_smooth_matrix_for_sigma(counts_act.device, blind_sigma)
            if (blind_sigma > 0.0 and occ_frac is not None)
            else None
        )
        eps_x_unif = float(self.config.x_uniform_blind_eps) if self.training else 0.0
        eps_ch = float(self.config.chan_smooth_blind_eps) if self.training else 0.0
        if (
            smooth_mat is None
            and smooth_blind is None
            and (occ_frac is None or (eps_x_unif <= 0.0 and eps_ch <= 0.0))
        ):
            return counts_act
        n_active = int(counts_act.shape[0])
        x_bins = int(self.head.x_bins)
        sides = int(self.head.sides)
        channels = int(self.head.channels)
        sc_dim = sides * channels
        counts_3d = counts_act.reshape(n_active, x_bins, sc_dim)
        c_low = (
            torch.einsum("nxs,xy->nys", counts_3d, smooth_mat)
            if smooth_mat is not None
            else counts_3d
        )
        w_bl: Tensor | None = None
        if occ_frac is not None and (smooth_blind is not None or eps_x_unif > 0.0 or eps_ch > 0.0):
            # 仅在近盲态（occ_frac > 0.85）线性切入盲态平滑，避免污染 occ=0.5..0.85 部分遮盖锐度
            w_bl = ((occ_frac[b_i].float() - 0.85) / 0.15).clamp(0.0, 1.0)
        if smooth_blind is not None and w_bl is not None:
            c_high = torch.einsum("nxs,xy->nys", counts_3d, smooth_blind)
            counts_3d = c_low + w_bl.reshape(n_active, 1, 1) * (c_high - c_low)
        else:
            counts_3d = c_low
        if w_bl is not None and (eps_x_unif > 0.0 or eps_ch > 0.0):
            c4 = counts_3d.reshape(n_active, x_bins, sides, channels)
            w4 = w_bl.reshape(n_active, 1, 1, 1)
            if eps_x_unif > 0.0:
                eff_x = w4 * eps_x_unif
                x_sum = c4.sum(dim=1, keepdim=True)
                c4 = (1.0 - eff_x) * c4 + eff_x * (x_sum / float(x_bins))
            if eps_ch > 0.0:
                onset_idx = [c for c in _ONSET_CHANNEL_INDICES if c < channels]
                if len(onset_idx) > 1:
                    eff_c = w4 * eps_ch
                    c4 = c4.clone()
                    onset = c4[..., onset_idx]
                    onset_sum = onset.sum(dim=-1, keepdim=True)
                    c4[..., onset_idx] = (1.0 - eff_c) * onset + eff_c * (
                        onset_sum / float(len(onset_idx))
                    )
            return c4.reshape(n_active, self.head.cells)
        return counts_3d.reshape(n_active, self.head.cells)

    def _compute_fast_cell_event_nll(
        self,
        h: Tensor,
        counts: Tensor | None,
        sup_counts_tok: Tensor,
        *,
        audio_trans: Tensor | None,
        style_emb: Tensor | None,
        style_log_odds: Tensor | None,
        sparse_targets: SparseFieldTargets | None = None,
        occ_frac: Tensor | None = None,
    ) -> Tensor:
        """仅对含监督事件的 `(b, k, t)` 活性 token 计算空间头 `-sum n log p(x,s,c|h)`。"""
        batch_size, n_lines, t_bins = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
        use_pre_sup = sparse_targets is not None and sparse_targets.sup_bkt is not None
        if use_pre_sup:
            assert sparse_targets is not None
            assert sparse_targets.sup_bkt is not None
            sup_bkt = sparse_targets.sup_bkt
            b_i, k_i, t_i = sup_bkt[:, 0], sup_bkt[:, 1], sup_bkt[:, 2]
        else:
            b_i, k_i, t_i = torch.nonzero(sup_counts_tok > 0, as_tuple=True)
        cell_event_per_line = torch.zeros(
            (batch_size, n_lines), dtype=torch.float32, device=h.device
        )
        n_active = int(b_i.numel())
        if n_active <= 0:
            at_dummy = None if audio_trans is None else audio_trans[:1, :1, :1]
            se_dummy = None if style_emb is None else style_emb[:1]
            slo_dummy = None if style_log_odds is None else style_log_odds[:1]
            dummy_logits = self.head._factorized_cell_logits(
                h[:1, :1, :1],
                audio_trans=at_dummy,
                style_emb=se_dummy,
                style_log_odds=slo_dummy,
            )
            return cell_event_per_line + 0.0 * dummy_logits.sum()
        h_act = h[b_i, k_i, t_i].reshape(n_active, 1, 1, self.config.d_model)
        at_act = (
            None
            if audio_trans is None
            else audio_trans[b_i, 0, t_i].reshape(n_active, 1, 1, self.config.d_model)
        )
        se_act = None if style_emb is None else style_emb[b_i]
        slo_act = None if style_log_odds is None else style_log_odds[b_i]
        logits_act = self.head._factorized_cell_logits(
            h_act,
            audio_trans=at_act,
            style_emb=se_act,
            style_log_odds=slo_act,
        ).reshape(n_active, self.head.cells)
        log_p_act = F.log_softmax(logits_act, dim=-1)
        if use_pre_sup:
            assert sparse_targets is not None
            assert sparse_targets.sup_coo_slot is not None
            assert sparse_targets.sup_coo_cell is not None
            assert sparse_targets.sup_coo_val is not None
            counts_act = torch.zeros(
                (n_active, self.head.cells), dtype=torch.float32, device=h.device
            )
            if int(sparse_targets.sup_coo_slot.shape[0]) > 0:
                counts_act.index_put_(
                    (sparse_targets.sup_coo_slot, sparse_targets.sup_coo_cell),
                    sparse_targets.sup_coo_val,
                    accumulate=True,
                )
        elif sparse_targets is not None:
            counts_act = self.embedding._scatter_sparse_token_cells(
                sparse_targets, b_i, k_i, t_i, (batch_size, n_lines, t_bins), h.device
            )
        else:
            assert counts is not None
            counts_act = (
                counts[b_i, k_i, t_i].reshape(n_active, self.head.cells).to(dtype=torch.float32)
            )
        counts_act = self._apply_x_smoothing(counts_act, b_i, occ_frac)
        tok_nll = -(counts_act * log_p_act).sum(dim=-1)
        cell_event_per_line.view(-1).scatter_add_(0, b_i * n_lines + k_i, tok_nll)
        return cell_event_per_line

    def forward_train_fast(self, batch: FieldBatch) -> FastTrainStepOut:  # noqa: PLR0915
        """RFC-0052 / RFC-0054 极速稀疏训练前向：Token 折叠积分 + 仅活性 Token 稀疏空间头。"""
        batch.assert_shapes()
        tok_occ = batch.verified_token_occlusion()
        sparse_tgt = batch.sparse_targets
        if tok_occ is None or (batch.counts is None and sparse_tgt is None):
            raise ValueError(
                "forward_train_fast 需要 counts 或 sparse_targets 与有效的 token_occlusion 视图"
            )

        n_lines = batch.n_lines()
        t_bins = batch.grid.t_bins
        device = batch.line_mask.device
        seconds = (
            self._field_seconds_batched(batch, device=device)
            if self.config.seconds_position
            else None
        )
        tokens, counts_tok = self.embedding.forward_fast_tokens(
            batch.counts,
            tok_occ,
            n_lines=n_lines,
            t_bins=t_bins,
            device=device,
            seconds=seconds,
            tau_start_bins=batch.tau_start_bins,
            sparse_targets=sparse_tgt,
        )
        sem_normed = self._semantic_audio_normed(batch)
        audio_trans: Tensor | None = None
        if self.audio_trans_proj is not None:
            trunk_trans, audio_trans = self._compute_audio_transients(batch, batch.grid, device)
            tokens = tokens + trunk_trans
        elif self.audio_align_proj is not None:
            tokens = tokens + self._aligned_audio(
                batch, batch.grid, device, semantic_normed=sem_normed
            )
        style_emb: Tensor | None = None
        style_log_odds: Tensor | None = None
        if self.config.style_conditioning:
            style_emb, style_log_odds = self.encode_style(batch, device=device)
        occ_cond_feats: Tensor | None = None
        occ_frac_b: Tensor | None = None
        need_occ_frac = (
            self.occ_cond_proj is not None
            or bool(self.config.blind_line_gate_suppression)
            or float(self.config.x_smooth_blind_sigma_bins) > 0.0
            or float(self.config.x_uniform_blind_eps) > 0.0
            or float(self.config.chan_smooth_blind_eps) > 0.0
        )
        if need_occ_frac:
            occ_feats_tmp = self._compute_occ_cond_feats(
                tok_occ, counts_tok, batch.line_mask_bool(), batch.grid
            )
            occ_frac_b = occ_feats_tmp[:, 0]
            if self.occ_cond_proj is not None:
                occ_cond_feats = occ_feats_tmp
        tokens = self.decode(
            batch,
            tokens,
            semantic_normed=sem_normed,
            occ_cond_feats=occ_cond_feats,
            occ_frac=occ_frac_b,
        )

        with torch.amp.autocast(device_type=device.type, enabled=False):
            h = tokens.float()
            line_mask = batch.line_mask_bool()
            line_f = line_mask.to(dtype=torch.float32)
            delta, log_delta, h_pool = self.head._compute_rate_delta_and_pool(
                h,
                line_mask,
                None,
                audio_trans=audio_trans,
                subdivisions_per_beat=int(batch.grid.subdivisions_per_beat),
                tau_start_bins=batch.tau_start_bins,
            )

            valid_bkt = batch.valid_domain_mask_bool()
            any_occ = tok_occ.any()
            domain_bkt = torch.where(any_occ, tok_occ & valid_bkt, valid_bkt)
            per_line_integral = (delta * domain_bkt.to(dtype=torch.float32)).sum(dim=2) * line_f

            sup_counts_tok = counts_tok.to(dtype=torch.float32) * domain_bkt.to(dtype=torch.float32)
            if batch.sample_cell_seconds is None:
                log_vol = torch.log(field_cell_volumes(batch.grid, ref=delta).reshape(1, 1, -1))
            else:
                cell_vol = batch_cell_seconds(batch, device=device) * float(batch.grid.dx)
                log_vol = torch.log(cell_vol.clamp_min(1e-30))
            safe_log_rate = torch.where(
                sup_counts_tok > 0, log_delta - log_vol, torch.zeros_like(log_delta)
            )
            rate_event_per_line = -(sup_counts_tok * safe_log_rate).sum(dim=2)
            cell_event_per_line = self._compute_fast_cell_event_nll(
                h,
                batch.counts,
                sup_counts_tok,
                audio_trans=audio_trans,
                style_emb=style_emb,
                style_log_odds=style_log_odds,
                sparse_targets=sparse_tgt,
                occ_frac=occ_frac_b,
            )

            total_per_line = (
                rate_event_per_line + cell_event_per_line
            ) * line_f + per_line_integral
            events_active = (counts_tok.to(dtype=torch.float32) * line_f.unsqueeze(-1)).sum()
            denom = (
                measure_normalizer_tensor(
                    batch, domain_bkt=domain_bkt, any_occ=any_occ, subdomain=True
                )
                if self.loss_reduction == "measure"
                else events_active.clamp_min(1.0)
            )
            raw_sum = total_per_line.sum()
            loss = raw_sum / denom
            chord_term = self._compute_chord_aux_term(
                h, counts_tok, tok_occ, batch, audio_trans, h_pool=h_pool
            )
            if chord_term is not None:
                loss = loss + chord_term
            if self.config.check_lambda:
                ok_lam = (
                    torch.isfinite(delta).all() & (delta >= 0.0).all() & torch.isfinite(h).all()
                )
                loss = torch.where(
                    ok_lam, loss, torch.tensor(float("nan"), dtype=loss.dtype, device=device)
                )
            counts_tok_f = counts_tok.detach().to(dtype=torch.float32)
            return FastTrainStepOut(
                loss=loss,
                loss_sum_raw=raw_sum.detach(),
                integral_sum=per_line_integral.detach().sum(),
                events_sum=counts_tok_f.sum(),
                per_win_loss=total_per_line.detach().sum(dim=1),
                per_win_events=counts_tok_f.sum(dim=(1, 2)),
            )

    def forward(self, batch: FieldBatch, *, compute_loss: bool = True) -> FieldOutput:
        """标准前向：可见场 = counts * (~occlusion)（RFC-0029 §3.3-1 的输入约定）。"""
        batch.assert_shapes()
        return self.forward_state(
            batch,
            batch.observed_counts(),
            batch.occlusion_bool(),
            compute_loss=compute_loss,
        )


def _zero_init_ada_gate(ada_mod: AdaNorm) -> None:
    """通过 `proj.bias` 精确抵消 `_gate_bias`，保证 `tanh(gate)==0` 且权重落盘重载完全等价。"""
    d_model = int(ada_mod.proj.out_features) // 3
    with torch.no_grad():
        ada_mod.proj.weight.zero_()
        ada_mod.proj.bias.zero_()
        ada_mod.proj.bias[2 * d_model :].fill_(-float(ada_mod._gate_bias))


def _zero_init_decoder_layer_gates(layer: DecoderLayer) -> None:
    """将新增 DecoderLayer 的全部残差门清零（AdaLN-Zero 精确恒等热启动）。"""
    for ada_mod in (layer.ada, layer.ada_line, layer.ada_ffn):
        if ada_mod is not None:
            _zero_init_ada_gate(ada_mod)
    with torch.no_grad():
        layer.audio_gate.zero_()
        layer.tracks_gate.zero_()


def _classify_warmstart_missing(
    model_sd: dict[str, Tensor],
    loaded_keys: set[str],
    src_layer_indices: set[int],
) -> tuple[list[str], set[int], set[int], list[str]]:
    """校验新模型中未从源检查点载入的键是否均在外科热启动白名单内。"""
    allowed_new_prefixes = (
        "occ_cond_proj.",
        "head.cum_audio_proj.",
        "head.cum_audio_gate",
        "head.chord_head.",
    )
    new_keys: list[str] = []
    unallowed: list[str] = []
    new_layer_ids: set[int] = set()
    new_line_attn_ids: set[int] = set()
    for key in model_sd:
        if key in loaded_keys:
            continue
        if key.startswith(allowed_new_prefixes):
            new_keys.append(key)
            continue
        if key.startswith("layers."):
            parts = key.split(".")
            if len(parts) > 2 and parts[1].isdigit():
                li = int(parts[1])
                if li not in src_layer_indices:
                    new_keys.append(key)
                    new_layer_ids.add(li)
                    continue
                if parts[2] in ("ada_line", "cross_line_attn", "norm_line"):
                    new_keys.append(key)
                    new_line_attn_ids.add(li)
                    continue
                if parts[2] in (
                    "audio_alibi_log_slope_pos",
                    "audio_alibi_log_slope_neg",
                    "line_blind_suppress",
                ):
                    new_keys.append(key)
                    continue
        unallowed.append(key)
    return new_keys, new_layer_ids, new_line_attn_ids, unallowed


def load_warmstart_state(
    model: MaskedFieldModel,
    state_dict: dict[str, Tensor],
    *,
    reset_cross_audio_qk: bool = False,
    reset_audio_gate: float | None = None,
) -> dict[str, list[str]]:
    """RFC-0055 严格校验外科热启动：精确拷贝同形张量，仅允许白名单结构增量并执行 AdaLN-Zero 恒等初始化。"""
    model_sd = model.state_dict()
    allowed_dropped = {
        "audio_align_norm.weight",
        "audio_align_proj.weight",
        "audio_align_proj.bias",
    }
    loaded_keys: list[str] = []
    dropped_keys: list[str] = []
    unexpected: list[str] = []
    shape_mismatch: list[str] = []
    to_load: dict[str, Tensor] = {}

    for key, val in state_dict.items():
        if key not in model_sd:
            (dropped_keys if key in allowed_dropped else unexpected).append(key)
            continue
        if tuple(val.shape) != tuple(model_sd[key].shape):
            shape_mismatch.append(
                f"{key}: ckpt {tuple(val.shape)} != model {tuple(model_sd[key].shape)}"
            )
            continue
        to_load[key] = val
        loaded_keys.append(key)

    if unexpected or shape_mismatch:
        raise ValueError(
            f"外科热启动校验失败：unexpected={unexpected}, shape_mismatch={shape_mismatch}"
        )

    src_layer_indices = {
        int(k.split(".")[1])
        for k in state_dict
        if k.startswith("layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    }
    new_keys, new_layer_ids, new_line_attn_ids, unallowed_missing = _classify_warmstart_missing(
        model_sd, set(to_load), src_layer_indices
    )
    if unallowed_missing:
        raise ValueError(f"外科热启动存在非白名单缺失键：{unallowed_missing}")

    model.load_state_dict(to_load, strict=False)
    for li in sorted(new_layer_ids):
        layer = model.layers[li]
        assert isinstance(layer, DecoderLayer)
        _zero_init_decoder_layer_gates(layer)
    for li in sorted(new_line_attn_ids):
        layer = model.layers[li]
        assert isinstance(layer, DecoderLayer)
        if layer.ada_line is not None:
            _zero_init_ada_gate(layer.ada_line)

    reset_keys: list[str] = []
    for li, mod in enumerate(model.layers):
        assert isinstance(mod, DecoderLayer)
        if reset_cross_audio_qk and li in src_layer_indices:
            mod.cross_audio.q_proj.reset_parameters()
            mod.cross_audio.k_proj.reset_parameters()
            with torch.no_grad():
                mod.cross_audio.q_norm.weight.fill_(1.0)
                mod.cross_audio.k_norm.weight.fill_(1.0)
            reset_keys.append(f"layers.{li}.cross_audio.qk")
        if reset_audio_gate is not None and li in src_layer_indices:
            g_clamped = max(-0.99, min(0.99, float(reset_audio_gate)))
            with torch.no_grad():
                mod.audio_gate.fill_(math.atanh(g_clamped))
            reset_keys.append(f"layers.{li}.audio_gate={g_clamped:.2f}")

    return {"loaded": loaded_keys, "dropped": dropped_keys, "new": new_keys, "reset": reset_keys}


__all__ = [
    "DEFAULT_K_MAX",
    "AdaNorm",
    "DecoderLayer",
    "FastTrainStepOut",
    "FieldHead",
    "FieldTokenEmbedding",
    "GlobalMode",
    "HeadMode",
    "LayerKind",
    "MaskedFieldModel",
    "ModelConfig",
    "load_warmstart_state",
    "sinusoidal_encoding",
]
