"""全曲音乐稀疏注意力编排模型（Route B v2，~4.9M 参数）与物理运动学损失函数。

核心设计：
1. **无滑窗整曲单次前向**：直接处理整首 4 Hz 序列（最长 1024 步 = 256 秒），融合 1024 维
   MERT 嵌入、20 Hz 精细瞬态通量（5 子帧/步）、4 维音频标量、难度与 `GlobalControlSheet`；
2. **结构化音乐稀疏注意力（Musical Sparse Attention）**：
   - 局部稠密窗（`±16` 步 = `±4.0 s`）保障 C1 物理惯性与预判起势；
   - 跨步全局乐句锚点（每 `8` 步 = `2.0 s`）贯通整曲叙事弧；
   - 动态跨时间轴 MERT SSM Top-4 远距音频孪生连接（`|Δt| >= 16 s`，`±2` 步邻域），
     让相隔数十秒的副歌/主歌直接交换编排母题状态；
3. **AdaLN 导演控制调制 + Conformer 局部深度可分离卷积**：确保每层既深度听从 `GlobalControlSheet`
   控制，又自然保持平滑连续运动学；
4. **物理运动学损失 + 公平常数基线**：位置 Huber + 1/2 阶速度/加加速度差分 + 工作线显隐/活跃
   BCE + `G8` 瞬态触发与参数损失 + 远距孪生一致性正则 + 防坍缩方差护栏。

硬件安全遵循 `CLAUDE.md §6`：绝不强制 SDPA 后端（`sdpa_kernel`），仅使用 PyTorch 默认安全路径。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from beatmorph_liner.route_b.schema import (
    AUDIO_SCALAR_DIM,
    CONTROL_BUDGET_DIM,
    FINE_SUBSTEPS,
    MAX_SEQ_STEPS,
    MERT_FEAT_DIM,
    NUM_ARCHETYPES,
    NUM_WORK_LINES,
    AudioStructure,
    GlobalControlSheet,
    RouteBPrediction,
)


@dataclass(frozen=True, slots=True)
class RouteBModelConfig:
    """全曲音乐稀疏注意力编排模型结构配置（默认约 4.9M 参数）。"""

    mert_dim: int = MERT_FEAT_DIM
    d_model: int = 256
    d_cond: int = 64
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: float = 3.0
    dropout: float = 0.25
    mert_dropout: float = 0.30
    local_radius: int = 16
    global_stride: int = 8
    twin_radius: int = 2
    max_seq_steps: int = MAX_SEQ_STEPS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RouteBModelConfig:
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})


@dataclass(frozen=True, slots=True)
class ChoreographyBatch:
    """训练/验证/推理统一批张量容器（全曲批，右端以 `valid_mask` 掩盖）。"""

    mert_4hz: Tensor  # (B, T, D_mert)
    fine_onset: Tensor  # (B, T, FINE_SUBSTEPS)
    audio_scalars: Tensor  # (B, T, AUDIO_SCALAR_DIM)
    archetype_ids: Tensor  # (B, T) long
    control_budgets: Tensor  # (B, T, CONTROL_BUDGET_DIM)
    twin_indices: Tensor  # (B, T, AUDIO_TWIN_K) long
    difficulty: Tensor  # (B,)
    valid_mask: Tensor  # (B, T) bool
    # 以下为可选监督目标（纯推理时可为 None）
    target_cam: Tensor | None = None  # (B, T, 4)
    target_work_pose: Tensor | None = None  # (B, T, 3, 3)
    target_work_vis: Tensor | None = None  # (B, T, 3)
    target_work_active: Tensor | None = None  # (B, T, 3)
    target_g8_trigger: Tensor | None = None  # (B, T)
    target_g8_params: Tensor | None = None  # (B, T, 4)

    def to(self, device: torch.device | str) -> ChoreographyBatch:
        dev = torch.device(device)
        return ChoreographyBatch(
            mert_4hz=self.mert_4hz.to(dev, non_blocking=True),
            fine_onset=self.fine_onset.to(dev, non_blocking=True),
            audio_scalars=self.audio_scalars.to(dev, non_blocking=True),
            archetype_ids=self.archetype_ids.to(dev, non_blocking=True),
            control_budgets=self.control_budgets.to(dev, non_blocking=True),
            twin_indices=self.twin_indices.to(dev, non_blocking=True),
            difficulty=self.difficulty.to(dev, non_blocking=True),
            valid_mask=self.valid_mask.to(dev, non_blocking=True),
            target_cam=None
            if self.target_cam is None
            else self.target_cam.to(dev, non_blocking=True),
            target_work_pose=(
                None
                if self.target_work_pose is None
                else self.target_work_pose.to(dev, non_blocking=True)
            ),
            target_work_vis=(
                None
                if self.target_work_vis is None
                else self.target_work_vis.to(dev, non_blocking=True)
            ),
            target_work_active=(
                None
                if self.target_work_active is None
                else self.target_work_active.to(dev, non_blocking=True)
            ),
            target_g8_trigger=(
                None
                if self.target_g8_trigger is None
                else self.target_g8_trigger.to(dev, non_blocking=True)
            ),
            target_g8_params=(
                None
                if self.target_g8_params is None
                else self.target_g8_params.to(dev, non_blocking=True)
            ),
        )


@dataclass(frozen=True, slots=True)
class ChoreographyOutputs:
    """编排模型多头前向输出张量。"""

    cam_pose: Tensor  # (B, T, 4)
    work_pose: Tensor  # (B, T, 3, 3)
    work_vis_logit: Tensor  # (B, T, 3)
    work_active_logit: Tensor  # (B, T, 3)
    g8_trigger_logit: Tensor  # (B, T)
    g8_params: Tensor  # (B, T, 4)
    cam_mag: Tensor  # (B, T, 4) 非负摄像机摆幅包络
    kin_speed: Tensor  # (B, T, 4) 非负摄像机与主工作线瞬时速率包络


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """训练与验证损失分项（`recon` 为与常数基线同口径的纯重构主损失）。"""

    total: Tensor
    recon: Tensor
    cam_pose: Tensor
    cam_vel: Tensor
    work_pose: Tensor
    work_vel: Tensor
    work_vis: Tensor
    work_active: Tensor
    g8_trigger: Tensor
    g8_params: Tensor
    cam_mag: Tensor
    kin_speed: Tensor
    twin_consist: Tensor
    non_collapse: Tensor

    def as_float_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().item()),
            "recon": float(self.recon.detach().item()),
            "cam_pose": float(self.cam_pose.detach().item()),
            "cam_vel": float(self.cam_vel.detach().item()),
            "work_pose": float(self.work_pose.detach().item()),
            "work_vel": float(self.work_vel.detach().item()),
            "work_vis": float(self.work_vis.detach().item()),
            "work_active": float(self.work_active.detach().item()),
            "g8_trigger": float(self.g8_trigger.detach().item()),
            "g8_params": float(self.g8_params.detach().item()),
            "cam_mag": float(self.cam_mag.detach().item()),
            "kin_speed": float(self.kin_speed.detach().item()),
            "twin_consist": float(self.twin_consist.detach().item()),
            "non_collapse": float(self.non_collapse.detach().item()),
        }


def build_musical_sparse_mask(
    valid_mask: Tensor,
    twin_indices: Tensor,
    *,
    local_radius: int = 16,
    global_stride: int = 8,
    twin_radius: int = 2,
) -> Tensor:
    """构造结构化音乐稀疏注意力布尔掩码 `(B, 1, T, T)`（True = 允许注意）。

    并集包含：
    1. 局部稠密惯性窗 `|i - j| <= local_radius`（默认 `±4.0 s`）；
    2. 全局乐句步长锚点 `j % global_stride == 0`（默认每 `2.0 s`）；
    3. 跨时间轴远距 MERT SSM 音频孪生邻域 `j ∈ twin_indices[b, i] ± twin_radius`。
    """
    bsz, seq_len = valid_mask.shape
    device = valid_mask.device
    idx = torch.arange(seq_len, device=device)
    local_mask = (idx[:, None] - idx[None, :]).abs() <= int(local_radius)
    global_mask = (idx[None, :] % max(1, int(global_stride))) == 0
    base = (local_mask | global_mask).unsqueeze(0).expand(bsz, seq_len, seq_len).clone()

    if twin_indices.numel() > 0:
        twins = twin_indices.clamp(0, max(0, seq_len - 1))
        for offset in range(-int(twin_radius), int(twin_radius) + 1):
            shifted = (twins + offset).clamp(0, max(0, seq_len - 1))
            base.scatter_(dim=-1, index=shifted, value=True)

    # 屏蔽无效右填充键，同时强制保留对角线避免填充行 softmax 全 -inf 产生 NaN
    key_valid = valid_mask.unsqueeze(1)
    mask = base & key_valid
    diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    mask = mask | diag
    return mask.unsqueeze(1)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """对 `(B, H, T, D)` 张量施加旋转位置编码（RoPE）。"""
    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half : 2 * d_half]
    c = cos[: x.shape[-2], :d_half].unsqueeze(0).unsqueeze(0)
    s = sin[: x.shape[-2], :d_half].unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.cat([out1, out2], dim=-1).to(x.dtype)


class MusicalSparseBlock(nn.Module):
    """单层 AdaLN 调制音乐稀疏注意力 + 局部深度卷积运动学平滑 + SwiGLU/GELU FFN 块。"""

    def __init__(self, cfg: RouteBModelConfig) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.n_heads = int(cfg.n_heads)
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim * self.n_heads != self.d_model or self.head_dim % 2 != 0:
            raise ValueError(
                f"d_model={self.d_model} 必须能被 n_heads={self.n_heads} 整除且 head_dim 为偶数",
            )
        self.dropout = float(cfg.dropout)

        self.norm1 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(self.dropout)

        # Conformer 风格轻量化局部深度可分离卷积：赋予 C1 惯性与平滑速度场归纳偏置
        self.dw_conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=5,
            padding=2,
            groups=self.d_model,
        )
        self.dw_norm = nn.LayerNorm(self.d_model)

        self.norm2 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        d_ff = max(self.d_model, round(self.d_model * float(cfg.ffn_mult)))
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, d_ff),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(d_ff, self.d_model),
            nn.Dropout(self.dropout),
        )

        # AdaLN 导演条件调制（d_cond -> 6 * d_model：shift/scale/gate 各两组）
        self.adaln = nn.Linear(int(cfg.d_cond), 6 * self.d_model)
        nn.init.normal_(self.adaln.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.adaln.bias)
        with torch.no_grad():
            # gate 初始偏向 1.0，使主干与导演调制从第 1 步起即流畅传递梯度
            self.adaln.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
            self.adaln.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        attn_mask: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
    ) -> Tensor:
        bsz, seq_len, dim = x.shape
        mod = self.adaln(F.silu(cond))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        # 1. 音乐稀疏自注意力
        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), rope_cos, rope_sin)
        k = _apply_rope(k.transpose(1, 2), rope_cos, rope_sin)
        v = v.transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + gate_msa * self.attn_drop(self.out_proj(attn_out))

        # 2. 轻量局部深度卷积残差（运动学平滑）
        conv_out = self.dw_conv(x.transpose(1, 2)).transpose(1, 2)
        x = x + 0.25 * F.gelu(self.dw_norm(conv_out))

        # 3. AdaLN 调制前馈网络
        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.ffn(h2)
        return x


class RouteBChoreographer(nn.Module):
    """Route B v2 全曲音乐稀疏注意力编排生成网络（~4.9M 参数）。"""

    rope_cos: Tensor
    rope_sin: Tensor

    def __init__(self, cfg: RouteBModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else RouteBModelConfig()
        d_model = int(self.cfg.d_model)
        d_cond = int(self.cfg.d_cond)

        # 音频编码茎：MERT 1024 维（先归一化 + 通道 Dropout 防曲目指纹死记）+ 20 Hz 瞬态 + 标量 + 难度
        self.mert_proj = nn.Sequential(
            nn.LayerNorm(int(self.cfg.mert_dim)),
            nn.Dropout(float(self.cfg.mert_dropout)),
            nn.Linear(int(self.cfg.mert_dim), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(float(self.cfg.dropout)),
        )
        self.onset_proj = nn.Sequential(
            nn.Linear(FINE_SUBSTEPS + AUDIO_SCALAR_DIM + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 导演控制编码茎：8 类舞台原型嵌入 + 6 维连续预算
        self.arch_embed = nn.Embedding(NUM_ARCHETYPES, d_model)
        self.budget_proj = nn.Linear(CONTROL_BUDGET_DIM, d_model)
        self.ctrl_norm = nn.LayerNorm(d_model)
        self.cond_bottleneck = nn.Sequential(
            nn.Linear(d_model, d_cond),
            nn.LayerNorm(d_cond),
        )

        # 预计算 RoPE 三角表
        head_dim = d_model // int(self.cfg.n_heads)
        half = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
        positions = torch.arange(int(self.cfg.max_seq_steps), dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("rope_cos", torch.cos(angles), persistent=False)
        self.register_buffer("rope_sin", torch.sin(angles), persistent=False)

        self.blocks = nn.ModuleList(
            [MusicalSparseBlock(self.cfg) for _ in range(int(self.cfg.n_layers))]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # 多任务物理输出头（融合原始 20 Hz 瞬态跳跃连接以锐化 G8 踩拍精度）
        head_hidden = d_model // 2
        self.cam_head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, 4),
        )
        self.work_pose_head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, NUM_WORK_LINES * 3),
        )
        self.work_vis_head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, NUM_WORK_LINES * 2),
        )
        self.g8_head = nn.Sequential(
            nn.Linear(d_model + FINE_SUBSTEPS + CONTROL_BUDGET_DIM, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, 5),
        )
        # 符号无关动能包络头：克服左右对称回归均值坍缩，学习真实运镜摆幅与瞬时速率
        self.kinetic_head = nn.Sequential(
            nn.Linear(d_model + FINE_SUBSTEPS + CONTROL_BUDGET_DIM, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, 8),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, batch: ChoreographyBatch) -> ChoreographyOutputs:
        bsz, seq_len, _ = batch.mert_4hz.shape
        if seq_len > int(self.cfg.max_seq_steps):
            raise ValueError(
                f"输入序列长 {seq_len} 超出 max_seq_steps={self.cfg.max_seq_steps}",
            )

        diff_norm = (
            ((batch.difficulty.float() - 12.0) / 5.0).view(bsz, 1, 1).expand(bsz, seq_len, 1)
        )
        onset_in = torch.cat([batch.fine_onset, batch.audio_scalars, diff_norm], dim=-1)
        h_audio = self.mert_proj(batch.mert_4hz) + self.onset_proj(onset_in)

        h_ctrl = self.ctrl_norm(
            self.arch_embed(batch.archetype_ids.clamp(0, NUM_ARCHETYPES - 1))
            + self.budget_proj(batch.control_budgets),
        )
        cond = self.cond_bottleneck(h_ctrl)
        x = h_audio + h_ctrl

        attn_mask = build_musical_sparse_mask(
            batch.valid_mask,
            batch.twin_indices,
            local_radius=int(self.cfg.local_radius),
            global_stride=int(self.cfg.global_stride),
            twin_radius=int(self.cfg.twin_radius),
        )

        for block in self.blocks:
            x = block(x, cond, attn_mask, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)

        # 置零填充位避免下游差分/统计污染
        valid_f = batch.valid_mask.unsqueeze(-1).to(x.dtype)
        x = x * valid_f

        cam_pose = self.cam_head(x)
        work_pose = self.work_pose_head(x).view(bsz, seq_len, NUM_WORK_LINES, 3)
        vis_act = self.work_vis_head(x).view(bsz, seq_len, NUM_WORK_LINES, 2)
        work_vis_logit = vis_act[..., 0]
        work_active_logit = vis_act[..., 1]

        g8_in = torch.cat([x, batch.fine_onset, batch.control_budgets], dim=-1)
        g8_raw = self.g8_head(g8_in)
        g8_trigger_logit = g8_raw[..., 0]
        g8_amp = F.softplus(g8_raw[..., 1])
        g8_dir = torch.tanh(g8_raw[..., 2:4])
        g8_count = torch.sigmoid(g8_raw[..., 4])
        g8_params = torch.cat(
            [g8_amp.unsqueeze(-1), g8_dir, g8_count.unsqueeze(-1)],
            dim=-1,
        )
        kin_raw = F.softplus(self.kinetic_head(g8_in))
        cam_mag = kin_raw[..., :4]
        kin_speed = kin_raw[..., 4:8]

        return ChoreographyOutputs(
            cam_pose=cam_pose,
            work_pose=work_pose,
            work_vis_logit=work_vis_logit,
            work_active_logit=work_active_logit,
            g8_trigger_logit=g8_trigger_logit,
            g8_params=g8_params,
            cam_mag=cam_mag,
            kin_speed=kin_speed,
        )

    @torch.no_grad()
    def predict_song(
        self,
        structure: AudioStructure,
        control_sheet: GlobalControlSheet,
        *,
        difficulty: float = 15.0,
        device: str | torch.device = "cpu",
    ) -> RouteBPrediction:
        """对单首完整曲目执行单次前向，解码为连续 4 Hz NumPy 预测轨。"""
        was_training = self.training
        self.eval()
        try:
            n_steps = int(structure.n_steps)
            arch_ids, budgets = control_sheet.to_step_conditioning(n_steps)
            dev = torch.device(device)
            batch = ChoreographyBatch(
                mert_4hz=torch.from_numpy(structure.mert_4hz).unsqueeze(0),
                fine_onset=torch.from_numpy(structure.fine_onset).unsqueeze(0),
                audio_scalars=torch.from_numpy(structure.audio_scalars).unsqueeze(0),
                archetype_ids=torch.from_numpy(arch_ids).unsqueeze(0),
                control_budgets=torch.from_numpy(budgets).unsqueeze(0),
                twin_indices=torch.from_numpy(structure.twin_indices).unsqueeze(0),
                difficulty=torch.tensor([float(difficulty)], dtype=torch.float32),
                valid_mask=torch.ones((1, n_steps), dtype=torch.bool),
            ).to(dev)
            out = self.forward(batch)
            g8_p_np = out.g8_params[0].float().cpu().numpy().astype(np.float32)
            norms = np.hypot(g8_p_np[:, 1], g8_p_np[:, 2])
            safe = norms >= 1e-4
            g8_p_np[safe, 1] /= norms[safe]
            g8_p_np[safe, 2] /= norms[safe]
            g8_p_np[~safe, 1] = 0.0
            g8_p_np[~safe, 2] = 1.0
            return RouteBPrediction(
                duration_s=float(structure.duration_s),
                n_steps=n_steps,
                cam_pose=out.cam_pose[0].float().cpu().numpy().astype(np.float32),
                work_pose=out.work_pose[0].float().cpu().numpy().astype(np.float32),
                work_vis_prob=torch.sigmoid(out.work_vis_logit[0])
                .float()
                .cpu()
                .numpy()
                .astype(np.float32),
                work_active_prob=torch.sigmoid(out.work_active_logit[0])
                .float()
                .cpu()
                .numpy()
                .astype(np.float32),
                g8_trigger_prob=torch.sigmoid(out.g8_trigger_logit[0])
                .float()
                .cpu()
                .numpy()
                .astype(np.float32),
                g8_params=g8_p_np,
                cam_mag=out.cam_mag[0].float().cpu().numpy().astype(np.float32),
                kin_speed=out.kin_speed[0].float().cpu().numpy().astype(np.float32),
            )
        finally:
            self.train(was_training)


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    denom = mask.float().sum().clamp(min=1.0)
    return (values * mask.float()).sum() / denom


def _temporal_diff_loss(
    pred: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    weight: Tensor | None = None,
) -> Tensor:
    """计算 1 阶速度 + 0.5×2 阶加加速度平滑差分损失。"""
    seq_len = valid.shape[1]
    if seq_len < 2:
        return pred.new_zeros(())
    valid_pair = valid[:, 1:] & valid[:, :-1]
    d1 = F.smooth_l1_loss(
        pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1], beta=0.10, reduction="none"
    ).mean(
        dim=-1,
    )
    if weight is not None:
        v1 = _masked_mean(d1 * weight[:, 1:], valid_pair.unsqueeze(-1).expand_as(d1))
    else:
        v1 = _masked_mean(d1, valid_pair)
    if seq_len < 3:
        return v1
    valid_tri = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    p2 = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
    t2 = target[:, 2:] - 2.0 * target[:, 1:-1] + target[:, :-2]
    d2 = F.smooth_l1_loss(p2, t2, beta=0.10, reduction="none").mean(dim=-1)
    if weight is not None:
        v2 = _masked_mean(d2 * weight[:, 1:-1], valid_tri.unsqueeze(-1).expand_as(d2))
    else:
        v2 = _masked_mean(d2, valid_tri)
    return v1 + 0.5 * v2


def _target_kinetic_speed(target_cam: Tensor, target_work_pose: Tensor) -> Tensor:
    """由真实目标轨迹派生符号无关瞬时速率 `[v_cam_xy, v_cam_rot, v_w0_xy, v_w0_rot]`。"""
    dc = torch.zeros_like(target_cam)
    dw = torch.zeros_like(target_work_pose[:, :, 0, :])
    if target_cam.shape[1] >= 2:
        dc[:, 1:] = target_cam[:, 1:] - target_cam[:, :-1]
        dw[:, 1:] = target_work_pose[:, 1:, 0, :] - target_work_pose[:, :-1, 0, :]
    return torch.stack(
        [
            torch.sqrt(dc[..., 0] ** 2 + dc[..., 1] ** 2 + 1e-8),
            dc[..., 2].abs(),
            torch.sqrt(dw[..., 0] ** 2 + dw[..., 1] ** 2 + 1e-8),
            dw[..., 2].abs(),
        ],
        dim=-1,
    )


def _twin_and_collapse_reg(
    outputs: ChoreographyOutputs,
    batch: ChoreographyBatch,
    tgt_cam_mag: Tensor,
) -> tuple[Tensor, Tensor]:
    valid = batch.valid_mask
    twin0 = batch.twin_indices[:, :, 0].clamp(0, max(0, valid.shape[1] - 1))
    b_idx = torch.arange(valid.shape[0], device=valid.device).unsqueeze(1).expand_as(twin0)
    twin_valid = (
        valid & valid[b_idx, twin0] & (batch.archetype_ids == batch.archetype_ids[b_idx, twin0])
    )
    if bool(twin_valid.any()):
        tgt_close = torch.exp(-(tgt_cam_mag - tgt_cam_mag[b_idx, twin0]).abs().mean(dim=-1) * 2.5)
        twin_diff = (outputs.cam_mag - outputs.cam_mag[b_idx, twin0]).abs().mean(dim=-1) * tgt_close
        loss_twin = _masked_mean(twin_diff, twin_valid)
    else:
        loss_twin = outputs.cam_pose.new_zeros(())

    valid_f = valid.float()
    denom_b = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    cam_mean = (outputs.cam_pose * valid_f.unsqueeze(-1)).sum(
        dim=1, keepdim=True
    ) / denom_b.unsqueeze(-1)
    cam_std = torch.sqrt(
        (((outputs.cam_pose - cam_mean) ** 2) * valid_f.unsqueeze(-1)).sum(dim=1) / denom_b + 1e-6,
    )
    return loss_twin, F.relu(0.03 - cam_std).mean()


def compute_choreography_loss(
    outputs: ChoreographyOutputs,
    batch: ChoreographyBatch,
    *,
    g8_pos_weight: float = 2.5,
    twin_weight: float = 0.04,
    non_collapse_weight: float = 0.02,
) -> LossBreakdown:
    """计算物理运动学重构损失、符号无关动能包络损失、孪生一致性正则与防坍缩方差护栏。"""
    if (
        batch.target_cam is None
        or batch.target_work_pose is None
        or batch.target_work_vis is None
        or batch.target_work_active is None
        or batch.target_g8_trigger is None
        or batch.target_g8_params is None
    ):
        raise ValueError("compute_choreography_loss 需要批内包含全部监督目标张量")

    valid = batch.valid_mask
    loss_cam_pose = _masked_mean(
        F.smooth_l1_loss(outputs.cam_pose, batch.target_cam, beta=0.15, reduction="none").mean(
            dim=-1
        ),
        valid,
    )
    loss_cam_vel = _temporal_diff_loss(outputs.cam_pose, batch.target_cam, valid)

    tgt_cam_mag = batch.target_cam.abs()
    tgt_kin_spd = _target_kinetic_speed(batch.target_cam, batch.target_work_pose)
    loss_cam_mag = _masked_mean(
        F.smooth_l1_loss(outputs.cam_mag, tgt_cam_mag, beta=0.12, reduction="none").mean(dim=-1),
        valid,
    )
    loss_kin_speed = _masked_mean(
        F.smooth_l1_loss(outputs.kin_speed, tgt_kin_spd, beta=0.06, reduction="none").mean(dim=-1),
        valid,
    )

    vis_weight = 0.20 + 0.80 * torch.clamp(batch.target_work_vis, 0.0, 1.0)
    wp_err = F.smooth_l1_loss(
        outputs.work_pose, batch.target_work_pose, beta=0.15, reduction="none"
    ).mean(dim=-1)
    loss_work_pose = _masked_mean(wp_err * vis_weight, valid.unsqueeze(-1).expand_as(wp_err))
    loss_work_vel = _temporal_diff_loss(
        outputs.work_pose, batch.target_work_pose, valid, weight=vis_weight
    )

    w_mask = valid.unsqueeze(-1).expand(-1, -1, NUM_WORK_LINES)
    loss_work_vis = _masked_mean(
        F.binary_cross_entropy_with_logits(
            outputs.work_vis_logit, batch.target_work_vis.clamp(0.0, 1.0), reduction="none"
        ),
        w_mask,
    )
    loss_work_active = _masked_mean(
        F.binary_cross_entropy_with_logits(
            outputs.work_active_logit, batch.target_work_active.clamp(0.0, 1.0), reduction="none"
        ),
        w_mask,
    )

    pos_w = outputs.g8_trigger_logit.new_tensor(float(g8_pos_weight))
    loss_g8_trigger = _masked_mean(
        F.binary_cross_entropy_with_logits(
            outputs.g8_trigger_logit,
            batch.target_g8_trigger.clamp(0.0, 1.0),
            pos_weight=pos_w,
            reduction="none",
        ),
        valid,
    )
    g8_active = valid & (batch.target_g8_trigger > 0.5)
    loss_g8_params = (
        _masked_mean(
            F.smooth_l1_loss(
                outputs.g8_params, batch.target_g8_params, beta=0.15, reduction="none"
            ).mean(dim=-1),
            g8_active,
        )
        if bool(g8_active.any())
        else outputs.g8_params.new_zeros(())
    )

    recon = (
        0.65 * loss_cam_pose
        + 0.35 * loss_cam_vel
        + 1.60 * loss_cam_mag
        + 1.40 * loss_kin_speed
        + 0.75 * loss_work_pose
        + 0.35 * loss_work_vel
        + 0.90 * loss_work_vis
        + 1.05 * loss_work_active
        + 0.95 * loss_g8_trigger
        + 0.30 * loss_g8_params
    )
    loss_twin, loss_non_collapse = _twin_and_collapse_reg(outputs, batch, tgt_cam_mag)
    total = recon + float(twin_weight) * loss_twin + float(non_collapse_weight) * loss_non_collapse
    return LossBreakdown(
        total=total,
        recon=recon,
        cam_pose=loss_cam_pose,
        cam_vel=loss_cam_vel,
        work_pose=loss_work_pose,
        work_vel=loss_work_vel,
        work_vis=loss_work_vis,
        work_active=loss_work_active,
        g8_trigger=loss_g8_trigger,
        g8_params=loss_g8_params,
        cam_mag=loss_cam_mag,
        kin_speed=loss_kin_speed,
        twin_consist=loss_twin,
        non_collapse=loss_non_collapse,
    )


def _prob_to_logit(p: Tensor, eps: float = 1e-4) -> Tensor:
    clamped = p.clamp(eps, 1.0 - eps)
    return torch.log(clamped / (1.0 - clamped))


@dataclass(frozen=True, slots=True)
class ConstantMeanBaseline:
    """G3 门禁与 `val/ratio` 的公平常数均值基线（仅由训练集统计拟合）。"""

    cam_mean: Tensor  # (4,)
    work_pose_mean: Tensor  # (3, 3)
    work_vis_logit: Tensor  # (3,)
    work_active_logit: Tensor  # (3,)
    g8_trigger_logit: Tensor  # ()
    g8_params_mean: Tensor  # (4,)
    cam_mag_mean: Tensor  # (4,)
    kin_speed_mean: Tensor  # (4,)

    @classmethod
    def fit_from_batches(
        cls,
        batches: list[ChoreographyBatch],
        *,
        g8_pos_weight: float = 2.5,
    ) -> ConstantMeanBaseline:
        cam_sum = torch.zeros(4, dtype=torch.float64)
        cam_mag_sum = torch.zeros(4, dtype=torch.float64)
        kin_spd_sum = torch.zeros(4, dtype=torch.float64)
        wp_sum = torch.zeros(NUM_WORK_LINES, 3, dtype=torch.float64)
        wv_sum = torch.zeros(NUM_WORK_LINES, dtype=torch.float64)
        wa_sum = torch.zeros(NUM_WORK_LINES, dtype=torch.float64)
        g8_t_sum = 0.0
        g8_p_sum = torch.zeros(4, dtype=torch.float64)
        n_valid = 0.0
        n_g8 = 0.0

        for batch in batches:
            if (
                batch.target_cam is None
                or batch.target_work_pose is None
                or batch.target_work_vis is None
                or batch.target_work_active is None
                or batch.target_g8_trigger is None
                or batch.target_g8_params is None
            ):
                continue
            vm = batch.valid_mask.cpu()
            n_valid += float(vm.sum().item())
            tc = batch.target_cam.cpu()
            twp = batch.target_work_pose.cpu()
            cam_sum += tc[vm].double().sum(dim=0)
            cam_mag_sum += tc.abs()[vm].double().sum(dim=0)
            kin_spd_sum += _target_kinetic_speed(tc, twp)[vm].double().sum(dim=0)
            wp_sum += twp[vm].double().sum(dim=0)
            wv_sum += batch.target_work_vis.cpu()[vm].double().sum(dim=0)
            wa_sum += batch.target_work_active.cpu()[vm].double().sum(dim=0)
            g8_t_sum += float(batch.target_g8_trigger.cpu()[vm].double().sum().item())
            g8_m = vm & (batch.target_g8_trigger.cpu() > 0.5)
            if bool(g8_m.any()):
                n_g8 += float(g8_m.sum().item())
                g8_p_sum += batch.target_g8_params.cpu()[g8_m].double().sum(dim=0)

        denom = max(n_valid, 1.0)
        p_vis = (wv_sum / denom).float()
        p_act = (wa_sum / denom).float()
        p_g8 = max(1e-4, min(1.0 - 1e-4, g8_t_sum / denom))
        p_g8_weighted = (float(g8_pos_weight) * p_g8) / (float(g8_pos_weight) * p_g8 + (1.0 - p_g8))
        g8_p_mean = (
            (g8_p_sum / n_g8).float()
            if n_g8 > 0.0
            else torch.tensor([0.45, 0.0, 0.0, 0.25], dtype=torch.float32)
        )

        return cls(
            cam_mean=(cam_sum / denom).float(),
            work_pose_mean=(wp_sum / denom).float(),
            work_vis_logit=_prob_to_logit(p_vis),
            work_active_logit=_prob_to_logit(p_act),
            g8_trigger_logit=_prob_to_logit(torch.tensor(p_g8_weighted, dtype=torch.float32)),
            g8_params_mean=g8_p_mean,
            cam_mag_mean=(cam_mag_sum / denom).float(),
            kin_speed_mean=(kin_spd_sum / denom).float(),
        )

    def predict_like(self, batch: ChoreographyBatch) -> ChoreographyOutputs:
        bsz, seq_len = batch.valid_mask.shape
        dev = batch.valid_mask.device
        return ChoreographyOutputs(
            cam_pose=self.cam_mean.to(dev).view(1, 1, 4).expand(bsz, seq_len, 4).contiguous(),
            work_pose=self.work_pose_mean.to(dev)
            .view(1, 1, NUM_WORK_LINES, 3)
            .expand(bsz, seq_len, NUM_WORK_LINES, 3)
            .contiguous(),
            work_vis_logit=self.work_vis_logit.to(dev)
            .view(1, 1, NUM_WORK_LINES)
            .expand(bsz, seq_len, NUM_WORK_LINES)
            .contiguous(),
            work_active_logit=self.work_active_logit.to(dev)
            .view(1, 1, NUM_WORK_LINES)
            .expand(bsz, seq_len, NUM_WORK_LINES)
            .contiguous(),
            g8_trigger_logit=self.g8_trigger_logit.to(dev)
            .view(1, 1)
            .expand(bsz, seq_len)
            .contiguous(),
            g8_params=self.g8_params_mean.to(dev)
            .view(1, 1, 4)
            .expand(bsz, seq_len, 4)
            .contiguous(),
            cam_mag=self.cam_mag_mean.to(dev).view(1, 1, 4).expand(bsz, seq_len, 4).contiguous(),
            kin_speed=self.kin_speed_mean.to(dev)
            .view(1, 1, 4)
            .expand(bsz, seq_len, 4)
            .contiguous(),
        )


__all__ = [
    "ChoreographyBatch",
    "ChoreographyOutputs",
    "ConstantMeanBaseline",
    "LossBreakdown",
    "MusicalSparseBlock",
    "RouteBChoreographer",
    "RouteBModelConfig",
    "build_musical_sparse_mask",
    "compute_choreography_loss",
]
