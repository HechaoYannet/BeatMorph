"""FieldBatch / FieldOutput 契约与张量形状冻结（Plan 04 §3.1/§3.2，里程碑 M1）。

本模块只描述**形状、语义与断言**，不含任何算法。三个 mask 的语义分离在
`beatmorph/field/`（plan 03 §4.4）已定义，本模块只**携带**并在 `assert_shapes` 中
强制其形状与不可混用：

| mask | 形状 | 含义 | **不得**当作 |
|---|---|---|---|
| `occlusion` | `(B, K, T, X, S, C)` bool | 训练遮盖通道：**True = 被遮盖（待补全）** | 有效性 mask |
| `line_mask` | `(B, K)` bool | 该 batch 内真实存在的判定线（padding 为 False） | 参与 `int lambda` 的求和 |
| `range_mask` | `(X,)` bool | `|x| <= 675` 的定义域 | 钳位（它不是钳位，只是定义域） |

时间轴 `T` 是 **tau 格数**（beat-aligned，1/48 拍；Q15 / RFC-0029 §3.1），
**不是音频帧轴**（`T_audio` 才是；两者各自由自己的派生量给出，禁止互相推导）。
本模块**不实现任何秒 <-> tau 换算**——那是 `beatmorph/field/` 的独占职责（CLAUDE.md
红线 7）；`grid` 字段是**测度与换算的唯一来源**，字段本身只是把 plan 03 的对象
带进 batch。

不引入 torch 之外的依赖；形状断言全部可在**无权重、无 GPU**的默认 CI 中运行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from beatmorph.core.contracts.field import FIELD_SHAPE
from beatmorph.core.contracts.phigros import (
    RPE_EXTENDED_TRACKS,
    RPE_NORMAL_EVENT_LAYERS,
    RPE_TRACK_FIELDS,
)
from beatmorph.field.grid import FieldGrid

if TYPE_CHECKING:
    from collections.abc import Mapping

#: 普通事件轨的通道数 = len(RPE_TRACK_FIELDS) = 5；**跨 4 层求和之后**才是这个维度
#: （plan 04 §4.1；A 级依据：判定线的普通事件值 = 各层事件值之和）。
N_ORDINARY_TRACKS: int = len(RPE_TRACK_FIELDS)
#: 禁忌维度：逐层送入会让普通轨变成 4 x 5 = 20，是「跨层求和没做」的静默失效点。
FORBIDDEN_LAYERED_TRACKS: int = RPE_NORMAL_EVENT_LAYERS * len(RPE_TRACK_FIELDS)
#: extended（第 5 层）默认通道数（plan 04 §9-12）；text 只作存在性标记，不进 v1 张量。
DEFAULT_EXTENDED_TRACKS: int = len(RPE_EXTENDED_TRACKS) - 1

#: 场张量的维度序（**唯一**写法，来自 core/contracts/field.py）
FIELD_DIM_NAMES: tuple[str, ...] = ("batch", "k", "t", "x", "s", "c")


def _is_bool_tensor(tensor: Tensor) -> bool:
    return tensor.dtype == torch.bool


#: 稀疏事件先验容量与字段（RFC-0054 P1：废除训练路径 6D counts H2D 拷贝）
@dataclass(frozen=True, slots=True)
class SparseFieldTargets:
    """训练热路径的紧凑稀疏场监督目标（与 `(B, K, T, X, S, C)` `counts` 严格等价）。

    Attributes:
        counts_tok: `(B, K, T)` int16 每个 token 内的事件总数。
        event_bkt: `(N_nz, 3)` int32 非零格的 `(b, k, t)` 坐标。
        event_cell: `(N_nz,)` int32 非零格在 `[0, X*S*C)` 内的平坦 cell 下标。
        event_val: `(N_nz,)` float32 非零格计数。
        vis_bkt / vis_coo_*: 可选的 CPU 预拼可见活跃 token COO 索引（消除步内 `torch.nonzero` 同步）。
        sup_bkt / sup_coo_*: 可选的 CPU 预拼监督活跃 token COO 索引（消除步内 `torch.nonzero` 同步）。
    """

    counts_tok: Tensor
    event_bkt: Tensor
    event_cell: Tensor
    event_val: Tensor
    vis_bkt: Tensor | None = None
    vis_coo_slot: Tensor | None = None
    vis_coo_cell: Tensor | None = None
    vis_coo_val: Tensor | None = None
    sup_bkt: Tensor | None = None
    sup_coo_slot: Tensor | None = None
    sup_coo_cell: Tensor | None = None
    sup_coo_val: Tensor | None = None

    def with_precomputed_split_coo(
        self,
        *,
        token_occlusion: Tensor,
        valid_domain_mask: Tensor,
    ) -> SparseFieldTargets:
        """在 CPU 上预先切分可见/监督活跃 token 稀疏索引（零 GPU `nonzero` 同步）。"""
        b_size, k_lines, t_bins = self.counts_tok.shape
        any_occ = bool(token_occlusion.any().item())
        dom = (token_occlusion & valid_domain_mask) if any_occ else valid_domain_mask
        vis_active = (self.counts_tok > 0) & (~token_occlusion)
        sup_active = (self.counts_tok > 0) & dom

        vb, vk, vt = torch.nonzero(vis_active, as_tuple=True)
        sb, sk, st = torch.nonzero(sup_active, as_tuple=True)
        vis_bkt = (
            torch.stack([vb, vk, vt], dim=-1).to(dtype=torch.int64)
            if vb.numel()
            else torch.zeros((0, 3), dtype=torch.int64)
        )
        sup_bkt = (
            torch.stack([sb, sk, st], dim=-1).to(dtype=torch.int64)
            if sb.numel()
            else torch.zeros((0, 3), dtype=torch.int64)
        )

        if int(self.event_cell.shape[0]) == 0:
            z0 = torch.zeros((0,), dtype=torch.int64)
            z0f = torch.zeros((0,), dtype=torch.float32)
            return SparseFieldTargets(
                counts_tok=self.counts_tok,
                event_bkt=self.event_bkt,
                event_cell=self.event_cell,
                event_val=self.event_val,
                vis_bkt=vis_bkt,
                vis_coo_slot=z0,
                vis_coo_cell=z0,
                vis_coo_val=z0f,
                sup_bkt=sup_bkt,
                sup_coo_slot=z0,
                sup_coo_cell=z0,
                sup_coo_val=z0f,
            )

        eb = self.event_bkt[:, 0].long()
        ek = self.event_bkt[:, 1].long()
        et = self.event_bkt[:, 2].long()

        def _gather_coo(
            b_idx: Tensor, k_idx: Tensor, t_idx: Tensor
        ) -> tuple[Tensor, Tensor, Tensor]:
            if b_idx.numel() == 0:
                return (
                    torch.zeros((0,), dtype=torch.int64),
                    torch.zeros((0,), dtype=torch.int64),
                    torch.zeros((0,), dtype=torch.float32),
                )
            lut = torch.full((b_size, k_lines, t_bins), -1, dtype=torch.int64)
            lut[b_idx, k_idx, t_idx] = torch.arange(b_idx.numel(), dtype=torch.int64)
            slots = lut[eb, ek, et]
            keep = slots >= 0
            return (
                slots[keep],
                self.event_cell[keep].long(),
                self.event_val[keep].float(),
            )

        v_slot, v_cell, v_val = _gather_coo(vb, vk, vt)
        s_slot, s_cell, s_val = _gather_coo(sb, sk, st)
        return SparseFieldTargets(
            counts_tok=self.counts_tok,
            event_bkt=self.event_bkt,
            event_cell=self.event_cell,
            event_val=self.event_val,
            vis_bkt=vis_bkt,
            vis_coo_slot=v_slot,
            vis_coo_cell=v_cell,
            vis_coo_val=v_val,
            sup_bkt=sup_bkt,
            sup_coo_slot=s_slot,
            sup_coo_cell=s_cell,
            sup_coo_val=s_val,
        )

    def to(self, device: torch.device | str) -> SparseFieldTargets:
        """将稀疏目标张量异步搬运到目标设备。"""
        target = torch.device(device)
        nb = target.type == "cuda"

        def _mv(tensor: Tensor | None) -> Tensor | None:
            return None if tensor is None else tensor.to(target, non_blocking=nb)

        return SparseFieldTargets(
            counts_tok=self.counts_tok.to(target, non_blocking=nb),
            event_bkt=self.event_bkt.to(target, non_blocking=nb),
            event_cell=self.event_cell.to(target, non_blocking=nb),
            event_val=self.event_val.to(target, non_blocking=nb),
            vis_bkt=_mv(self.vis_bkt),
            vis_coo_slot=_mv(self.vis_coo_slot),
            vis_coo_cell=_mv(self.vis_coo_cell),
            vis_coo_val=_mv(self.vis_coo_val),
            sup_bkt=_mv(self.sup_bkt),
            sup_coo_slot=_mv(self.sup_coo_slot),
            sup_coo_cell=_mv(self.sup_coo_cell),
            sup_coo_val=_mv(self.sup_coo_val),
        )

    def slice_samples(self, start: int, stop: int) -> SparseFieldTargets:
        """按 batch 维 `[start, stop)` 切分稀疏目标。"""
        lo, hi = int(start), int(stop)
        sub_tok = self.counts_tok[lo:hi]
        if int(self.event_bkt.shape[0]) == 0:
            return SparseFieldTargets(
                counts_tok=sub_tok,
                event_bkt=self.event_bkt,
                event_cell=self.event_cell,
                event_val=self.event_val,
            )
        b_col = self.event_bkt[:, 0]
        keep = (b_col >= lo) & (b_col < hi)
        sub_bkt = self.event_bkt[keep].clone()
        sub_bkt[:, 0] -= lo
        return SparseFieldTargets(
            counts_tok=sub_tok,
            event_bkt=sub_bkt,
            event_cell=self.event_cell[keep],
            event_val=self.event_val[keep],
        )


@dataclass(frozen=True, slots=True)
class FieldBatch:
    """一次前向所需的全部输入（Plan 04 §3.1）。

    Attributes:
        audio_emb: `(B, T_audio, D_audio)` Stage 0 输出；T_audio 的帧率由 config 派生。
        frame_rate: 音频帧率（Hz，**派生量**，G4 门禁校验）；只服务音频帧轴。
        line_tracks: `(B, K, T_line, N_ORDINARY_TRACKS)` **跨层求和后**的普通事件轨；
            时间轴是 tau（经 plan 03 的换算对齐，本模块不自行换算）。
        line_mask: `(B, K)` bool，padding / 无效线为 False。
        difficulty: `(B,)` float32 定数 difficulty（**不是** level 字符串）。
        grid: 已绑定 tau 轴的 FieldGrid；测度 dV_j、|Omega| 与 tau 网格的唯一来源。
        counts: `(B, K, T, X, S, C)` 桶内计数**目标**（plan 03 产出）；推理时为 None。
        occlusion: `(B, K, T, X, S, C)` bool，**True = 被遮盖（待补全）**；None 视为全 False。
        range_mask: `(X,)` bool；None 时由 grid.range_mask() 派生（不是钳位）。
        extended_tracks: `(B, K, T_line, F_ext)` 可选的第 5 层通道（plan 04 §9-12）。
        valid_domain_mask: `(B, K, T)` bool；True = 非删失有效泊松积分域（RFC-0041）；
            None 视为按 line_mask 全有效。
        tau_start_bins: `(B,)` 整型；各样本窗口在原曲全球拍网格上的起始 tau bin（用于拍内相位编码）。
        style_ratios: `(B, 4)` float32 可选可控风格向量 `(tap, drag, hold, flick)`，
            None 表示无风格条件（默认语料分布，RFC-0051 R3）。
    """

    audio_emb: Tensor
    frame_rate: float
    line_tracks: Tensor
    line_mask: Tensor
    difficulty: Tensor
    grid: FieldGrid
    counts: Tensor | None = None
    occlusion: Tensor | None = None
    range_mask: Tensor | None = None
    extended_tracks: Tensor | None = None
    valid_domain_mask: Tensor | None = None
    tau_start_bins: Tensor | None = None
    style_ratios: Tensor | None = None
    token_occlusion: Tensor | None = None
    sparse_targets: SparseFieldTargets | None = None
    sample_cell_seconds: Tensor | None = None
    sample_tau_seconds: Tensor | None = None
    audio_lengths: Tensor | None = None
    prefix_line_mask: bool = False
    style_ratios_verified: bool = False
    has_line_padding: bool | None = None

    # ── 便捷访问（不改变数据）───────────────────────────────────
    def n_lines(self) -> int:
        """K（判定线条数，运行期可变；**不进入任何输出层维度**）。"""
        return int(self.line_mask.shape[1])

    def batch_size(self) -> int:
        """B。"""
        return int(self.line_mask.shape[0])

    def cell_shape(self) -> tuple[int, ...]:
        """场张量的 (T, X, S, C)。"""
        return (
            self.grid.t_bins,
            self.grid.x_bins,
            self.grid.sides,
            self.grid.channels,
        )

    def field_shape(self) -> tuple[int, ...]:
        """(K, T, X, S, C)（单样本口径，与 plan 03 一致）。"""
        return (self.n_lines(), *self.cell_shape())

    def batch_field_shape(self) -> tuple[int, ...]:
        """(B, K, T, X, S, C)（本模块口径）。"""
        return (self.batch_size(), *self.field_shape())

    def line_mask_bool(self) -> Tensor:
        """line_mask 的 bool 视图（就地校验 dtype）。"""
        if not _is_bool_tensor(self.line_mask):
            raise AssertionError(f"line_mask 必须是 bool，得到 {self.line_mask.dtype}")
        return self.line_mask

    def range_mask_bool(self) -> Tensor:
        """range_mask（None 时从 FieldGrid 派生；**不是钳位**）。"""
        if self.range_mask is None:
            values = np.asarray(self.grid.range_mask(), dtype=np.bool_)
            return torch.as_tensor(values, dtype=torch.bool, device=self.line_mask.device)
        if not _is_bool_tensor(self.range_mask):
            raise AssertionError(f"range_mask 必须是 bool，得到 {self.range_mask.dtype}")
        return self.range_mask

    def verified_token_occlusion(self) -> Tensor | None:
        """返回经验证的 `(B, K, T)` token 遮盖视图（稀疏快速路径或 6D broadcast 视图）。"""
        tok = self.token_occlusion
        if tok is None or not _is_bool_tensor(tok):
            return None
        if tuple(tok.shape) != (self.batch_size(), self.n_lines(), self.grid.t_bins):
            return None
        if self.counts is None and self.sparse_targets is not None and self.occlusion is None:
            return tok
        occ = self.occlusion
        if occ is None or not _is_bool_tensor(occ):
            return None
        if occ.data_ptr() != tok.data_ptr() or occ.stride()[-3:] != (0, 0, 0):
            return None
        return tok

    def occlusion_bool(self) -> Tensor:
        """遮盖通道（None -> 全 False = 无遮盖）。"""
        if self.occlusion is None:
            return torch.zeros(
                self.batch_field_shape(), dtype=torch.bool, device=self.line_mask.device
            )
        if not _is_bool_tensor(self.occlusion):
            raise AssertionError(f"occlusion 必须是 bool，得到 {self.occlusion.dtype}")
        return self.occlusion

    def valid_domain_mask_bool(self) -> Tensor:
        """有效泊松积分域掩码 `(B, K, T)` bool（None -> 按 line_mask 全有效）。"""
        base = self.line_mask_bool().unsqueeze(-1).expand(-1, -1, self.grid.t_bins)
        if self.valid_domain_mask is None:
            return base
        if not _is_bool_tensor(self.valid_domain_mask):
            raise AssertionError(
                f"valid_domain_mask 必须是 bool，得到 {self.valid_domain_mask.dtype}"
            )
        return self.valid_domain_mask & base

    def observed_counts(self) -> Tensor:
        """模型**输入侧**的可见场 = counts * (~occlusion)（float32）。

        counts 为 None（推理）时返回全 0；此时可见场由调用方经
        `MaskedFieldModel.forward_state` 提供（迭代解码的中间状态）。
        """
        if self.counts is None:
            return torch.zeros(
                self.batch_field_shape(), dtype=torch.float32, device=self.line_mask.device
            )
        visible = self.counts.to(dtype=torch.float32)
        return visible * (~self.occlusion_bool()).to(dtype=visible.dtype)

    # ── 形状契约（M1：失败即抛，不得降级为日志）──────────────────
    def _assert_conditions(self, batch_size: int) -> None:
        """条件输入（音频 / 事件轨 / 线掩码 / 定数）的形状与 batch 一致性。"""
        if self.audio_emb.dim() != 3:
            raise AssertionError(
                f"audio_emb 必须是 (B, T_audio, D)，得到 {tuple(self.audio_emb.shape)}"
            )
        if self.line_tracks.dim() != 4:
            raise AssertionError(
                f"line_tracks 必须是 (B, K, T_line, F)，得到 {tuple(self.line_tracks.shape)}",
            )
        tracks = int(self.line_tracks.shape[-1])
        if tracks == FORBIDDEN_LAYERED_TRACKS:
            raise AssertionError(
                "line_tracks 的通道数是 "
                f"{FORBIDDEN_LAYERED_TRACKS} = {RPE_NORMAL_EVENT_LAYERS} x {N_ORDINARY_TRACKS}："
                "普通事件轨必须**先跨层求和**再送入编码器（plan 04 §4.1），"
                "逐层送入会静默丢掉求和语义",
            )
        if tracks != N_ORDINARY_TRACKS:
            raise AssertionError(
                f"line_tracks 的普通轨通道数必须是 {N_ORDINARY_TRACKS}，得到 {tracks}",
            )
        batch_size = int(self.audio_emb.shape[0])
        if self.line_mask.dim() != 2:
            raise AssertionError(f"line_mask 必须是 (B, K)，得到 {tuple(self.line_mask.shape)}")
        if int(self.line_mask.shape[0]) != batch_size:
            raise AssertionError(
                f"line_mask 的 B={self.line_mask.shape[0]} 与 audio_emb 的 B={batch_size} 不一致",
            )
        if int(self.line_tracks.shape[0]) != batch_size:
            raise AssertionError(
                f"line_tracks 的 B={self.line_tracks.shape[0]} 与 audio_emb 的 B={batch_size} 不一致",
            )
        if int(self.line_tracks.shape[1]) != self.n_lines():
            raise AssertionError(
                f"line_tracks 的 K={self.line_tracks.shape[1]} 与 line_mask 的 K={self.n_lines()} 不一致",
            )
        if self.difficulty.shape != (batch_size,):
            raise AssertionError(f"difficulty 必须是 (B,)，得到 {tuple(self.difficulty.shape)}")
        if self.extended_tracks is not None and (
            self.extended_tracks.shape[:3] != self.line_tracks.shape[:3]
        ):
            raise AssertionError(
                "extended_tracks 必须与 line_tracks 同 (B, K, T_line)，得到 "
                f"{tuple(self.extended_tracks.shape)} vs {tuple(self.line_tracks.shape)}",
            )
        self._assert_domain_and_phase_conditions(batch_size)
        self._assert_timing_and_style(batch_size)

    def _assert_domain_and_phase_conditions(self, batch_size: int) -> None:
        if self.valid_domain_mask is not None:
            expected_valid = (batch_size, self.n_lines(), self.grid.t_bins)
            if not _is_bool_tensor(self.valid_domain_mask):
                raise AssertionError(
                    f"valid_domain_mask 必须是 bool，得到 {self.valid_domain_mask.dtype}"
                )
            if tuple(self.valid_domain_mask.shape) != expected_valid:
                raise AssertionError(
                    f"valid_domain_mask 必须是 {expected_valid}，得到 "
                    f"{tuple(self.valid_domain_mask.shape)}"
                )
        if self.tau_start_bins is not None:
            if self.tau_start_bins.dtype not in {
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            }:
                raise AssertionError(
                    f"tau_start_bins 必须是整型张量，得到 {self.tau_start_bins.dtype}"
                )
            if tuple(self.tau_start_bins.shape) != (batch_size,):
                raise AssertionError(
                    f"tau_start_bins 必须是 ({batch_size},)，得到 {tuple(self.tau_start_bins.shape)}"
                )

    def _assert_timing_and_style(self, batch_size: int) -> None:
        t_bins = int(self.grid.t_bins)
        if self.sample_cell_seconds is not None and (
            not torch.is_floating_point(self.sample_cell_seconds)
            or tuple(self.sample_cell_seconds.shape) != (batch_size, t_bins)
        ):
            raise AssertionError(
                f"sample_cell_seconds 必须是 ({batch_size}, {t_bins}) 浮点张量，得到 "
                f"{tuple(self.sample_cell_seconds.shape)} ({self.sample_cell_seconds.dtype})"
            )
        if self.sample_tau_seconds is not None and (
            not torch.is_floating_point(self.sample_tau_seconds)
            or tuple(self.sample_tau_seconds.shape) != (batch_size, t_bins)
        ):
            raise AssertionError(
                f"sample_tau_seconds 必须是 ({batch_size}, {t_bins}) 浮点张量，得到 "
                f"{tuple(self.sample_tau_seconds.shape)} ({self.sample_tau_seconds.dtype})"
            )
        if self.audio_lengths is not None and (
            self.audio_lengths.dtype not in {torch.int16, torch.int32, torch.int64}
            or tuple(self.audio_lengths.shape) != (batch_size,)
        ):
            raise AssertionError(
                f"audio_lengths 必须是 ({batch_size},) 整型张量，得到 "
                f"{tuple(self.audio_lengths.shape)} ({self.audio_lengths.dtype})"
            )
        if self.style_ratios is not None:
            if not torch.is_floating_point(self.style_ratios):
                raise AssertionError(f"style_ratios 必须是浮点张量，得到 {self.style_ratios.dtype}")
            if tuple(self.style_ratios.shape) != (batch_size, 4):
                raise AssertionError(
                    f"style_ratios 必须是 ({batch_size}, 4)，得到 {tuple(self.style_ratios.shape)}"
                )
            if not self.style_ratios_verified:
                if not bool(torch.isfinite(self.style_ratios).all()) or not bool(
                    (self.style_ratios >= 0.0).all()
                ):
                    raise AssertionError("style_ratios 必须非负且有限")
                row_sums = self.style_ratios.float().sum(dim=-1)
                ones = torch.ones(batch_size, dtype=torch.float32, device=self.style_ratios.device)
                if not bool(torch.allclose(row_sums, ones, atol=1e-3)):
                    raise AssertionError(
                        f"style_ratios 每行之和必须近似 1.0（±1e-3），得到 {row_sums.tolist()}"
                    )

    def _assert_targets(self) -> None:
        """目标侧场（counts / occlusion）与网格的一致性。"""
        for name, tensor in (("counts", self.counts), ("occlusion", self.occlusion)):
            if tensor is None:
                continue
            if tuple(tensor.shape) != self.batch_field_shape():
                raise AssertionError(
                    f"{name} 必须是 (B, K, T, X, S, C)={self.batch_field_shape()}，"
                    f"得到 {tuple(tensor.shape)}",
                )
        if self.occlusion is not None and self.counts is None:
            raise AssertionError("给出了 occlusion 却没有 counts：遮盖通道的语义依赖桶内计数目标")
        if self.token_occlusion is not None:
            if not _is_bool_tensor(self.token_occlusion):
                raise AssertionError(
                    f"token_occlusion 必须是 bool，得到 {self.token_occlusion.dtype}"
                )
            expected_tok = (self.batch_size(), self.n_lines(), self.grid.t_bins)
            if tuple(self.token_occlusion.shape) != expected_tok:
                raise AssertionError(
                    f"token_occlusion 必须是 {expected_tok}，得到 "
                    f"{tuple(self.token_occlusion.shape)}"
                )
            if self.counts is None and self.sparse_targets is None:
                raise AssertionError("给出了 token_occlusion 却没有 counts 或 sparse_targets")
        if self.sparse_targets is not None:
            expected_tok = (self.batch_size(), self.n_lines(), self.grid.t_bins)
            if tuple(self.sparse_targets.counts_tok.shape) != expected_tok:
                raise AssertionError(
                    f"sparse_targets.counts_tok 必须是 {expected_tok}，得到 "
                    f"{tuple(self.sparse_targets.counts_tok.shape)}"
                )
            n_nz = int(self.sparse_targets.event_cell.shape[0])
            if tuple(self.sparse_targets.event_bkt.shape) != (n_nz, 3) or tuple(
                self.sparse_targets.event_val.shape
            ) != (n_nz,):
                raise AssertionError("sparse_targets 稀疏坐标与计数张量长度不一致")

    def assert_shapes(self) -> None:
        """形状与 dtype 断言；失败即抛。

        覆盖：音频 3 维、判定线事件轨 4 维且**普通轨恰为 5**（跨层求和已完成）、
        line_mask/difficulty 的 batch 一致性、counts/occlusion 与 grid 的网格一致、
        extended 轨的通道一致性。
        """
        self.grid.assert_grid()
        if self.grid.t_bins <= 0 or not self.grid.bpm_points:
            raise AssertionError("FieldBatch 需要已绑定 tau 轴的 FieldGrid（t_bins > 0）")
        ranges = self.range_mask_bool()
        if ranges.shape != (self.grid.x_bins,):
            raise AssertionError(
                f"range_mask 必须是 (X,)={(self.grid.x_bins,)}，得到 {tuple(ranges.shape)}",
            )
        self._assert_conditions(self.batch_size())
        self._assert_targets()

    # ── 分批前向（plan 07 §9-15 的内存墙）─────────────────────────
    def slice_samples(self, start: int, stop: int) -> FieldBatch:
        """按**样本维**切一段子批次（门禁 G3 的分批前向用）。

        只切 batch 维（dim 0）。`grid` / `frame_rate` / `range_mask` 是**逐批共享**的量，
        必须原样保留——它们若被切错，测度 `dV_j`、帧率契约或定义域会静默错位。

        Args:
            start: 起始样本下标（含）。
            stop: 结束样本下标（不含）。

        Raises:
            ValueError: 下标越界或 `start > stop`（宁可报错，不静默钳位）。
        """
        total = self.batch_size()
        lo, hi = int(start), int(stop)
        if not 0 <= lo <= hi <= total:
            raise ValueError(f"切片 [{lo}, {hi}) 越界（B={total}）")

        def cut_required(tensor: Tensor) -> Tensor:
            return tensor[lo:hi]

        def cut_optional(tensor: Tensor | None) -> Tensor | None:
            return None if tensor is None else tensor[lo:hi]

        verified_tok = self.verified_token_occlusion()
        if verified_tok is not None:
            sliced_tok: Tensor | None = verified_tok[lo:hi]
            assert sliced_tok is not None
            sliced_occ: Tensor | None = (
                None
                if self.counts is None
                and self.sparse_targets is not None
                and self.occlusion is None
                else (
                    sliced_tok.unsqueeze(-1)
                    .unsqueeze(-1)
                    .unsqueeze(-1)
                    .expand(hi - lo, *self.field_shape())
                )
            )
        else:
            sliced_tok = None
            sliced_occ = cut_optional(self.occlusion)

        sliced = FieldBatch(
            audio_emb=cut_required(self.audio_emb),
            frame_rate=self.frame_rate,
            line_tracks=cut_required(self.line_tracks),
            line_mask=cut_required(self.line_mask),
            difficulty=cut_required(self.difficulty),
            grid=self.grid,
            counts=cut_optional(self.counts),
            occlusion=sliced_occ,
            range_mask=self.range_mask,
            extended_tracks=cut_optional(self.extended_tracks),
            valid_domain_mask=cut_optional(self.valid_domain_mask),
            tau_start_bins=cut_optional(self.tau_start_bins),
            style_ratios=cut_optional(self.style_ratios),
            token_occlusion=sliced_tok,
            sparse_targets=(
                None if self.sparse_targets is None else self.sparse_targets.slice_samples(lo, hi)
            ),
            sample_cell_seconds=cut_optional(self.sample_cell_seconds),
            sample_tau_seconds=cut_optional(self.sample_tau_seconds),
            audio_lengths=cut_optional(self.audio_lengths),
            prefix_line_mask=self.prefix_line_mask,
            style_ratios_verified=self.style_ratios_verified,
            has_line_padding=False if self.has_line_padding is False else None,
        )
        sliced.assert_shapes()
        return sliced

    def to(self, device: torch.device | str) -> FieldBatch:
        """把批次的**张量**搬到设备上（CUDA 目标自动走 `non_blocking` 异步传输）。

        `grid` 是宿主侧对象（不搬）；`frame_rate` / `range_mask` 的语义与取值不变，
        需要时由 `range_mask_bool()` 按当前设备的 dtype 派生。
        """
        target = torch.device(device)
        nb = target.type == "cuda"

        def move_required(tensor: Tensor) -> Tensor:
            return tensor.to(target, non_blocking=nb)

        def move_optional(tensor: Tensor | None) -> Tensor | None:
            return None if tensor is None else tensor.to(target, non_blocking=nb)

        verified_tok = self.verified_token_occlusion()
        if verified_tok is not None:
            moved_tok: Tensor | None = verified_tok.to(target, non_blocking=nb)
            assert moved_tok is not None
            moved_occ: Tensor | None = (
                None
                if self.counts is None
                and self.sparse_targets is not None
                and self.occlusion is None
                else (
                    moved_tok.unsqueeze(-1)
                    .unsqueeze(-1)
                    .unsqueeze(-1)
                    .expand(self.batch_field_shape())
                )
            )
        else:
            moved_tok = None
            moved_occ = move_optional(self.occlusion)

        moved = FieldBatch(
            audio_emb=move_required(self.audio_emb),
            frame_rate=self.frame_rate,
            line_tracks=move_required(self.line_tracks),
            line_mask=move_required(self.line_mask),
            difficulty=move_required(self.difficulty),
            grid=self.grid,
            counts=move_optional(self.counts),
            occlusion=moved_occ,
            range_mask=move_optional(self.range_mask),
            extended_tracks=move_optional(self.extended_tracks),
            valid_domain_mask=move_optional(self.valid_domain_mask),
            tau_start_bins=move_optional(self.tau_start_bins),
            style_ratios=move_optional(self.style_ratios),
            token_occlusion=moved_tok,
            sparse_targets=None if self.sparse_targets is None else self.sparse_targets.to(target),
            sample_cell_seconds=move_optional(self.sample_cell_seconds),
            sample_tau_seconds=move_optional(self.sample_tau_seconds),
            audio_lengths=move_optional(self.audio_lengths),
            prefix_line_mask=self.prefix_line_mask,
            style_ratios_verified=self.style_ratios_verified,
            has_line_padding=self.has_line_padding,
        )
        moved.assert_shapes()
        return moved

    def split_samples(self, chunks: int) -> list[FieldBatch]:
        """把批次切成至多 `chunks` 段**非空**子批次（段数不超过 B）。

        段长尽量均分（余数分摊到前几段）；`chunks <= 1` 时返回单段 `[self]`。
        段内样本数之和恒等于 B，且拼接顺序与原批次一致。
        """
        total = self.batch_size()
        count = max(1, min(int(chunks), total))
        if count == 1:
            return [self]
        base, remainder = divmod(total, count)
        parts: list[FieldBatch] = []
        start = 0
        for index in range(count):
            size = base + (1 if index < remainder else 0)
            parts.append(self.slice_samples(start, start + size))
            start += size
        return parts

    def describe(self) -> str:
        """一行诊断文本（训练日志用；不含任何权重）。"""
        grid = self.grid
        return (
            f"FieldBatch(B={self.batch_size()}, K={self.n_lines()}, T={grid.t_bins}, "
            f"X={grid.x_bins}, S={grid.sides}, C={grid.channels}, "
            f"T_audio={self.audio_emb.shape[1]}, frame_rate={self.frame_rate:.3f}Hz, "
            f"shape={FIELD_SHAPE})"
        )


@dataclass(frozen=True, slots=True)
class FieldOutput:
    """模型输出（Plan 04 §3.1）。

    Attributes:
        lam: `(B, K, T, X, S, C)` 强度 lambda >= 0（softplus / exp 参数化）。
        cum: `(B, K, T)` 累积强度 Lambda_k(tau)（因子化口径下非 None；单调不减）。
        cell_prob: `(B, K, T, X, S, C)` p_k(x, s, c | tau)，sum = 1（因子化口径）。
        log_lam: `log λ` 的**对数域实现**（结构零格为 -inf）；事件项走它，见
            `beatmorph.field.integrate.factorized_log_lambda` 与 plan 07 §9-84。
        loss: 标量训练损失（未提供目标时为 None）。
        diagnostics: 训练日志用的诊断张量（**不作为损失项**）。
    """

    lam: Tensor
    cum: Tensor | None = None
    cell_prob: Tensor | None = None
    loss: Tensor | None = None
    #: 对数域强度（`log λ`）。None = 未提供 ⇒ 事件项退回 `log(lam)`（旧口径）。
    log_lam: Tensor | None = None
    diagnostics: Mapping[str, Tensor] = field(default_factory=dict)
    #: 可选舞台级多押并发桶 logits `(B, T, 4)`（对应 `{0, 1, 2, >=3}`；RFC-0055/0057）。
    chord_logits: Tensor | None = None

    def n_lines(self) -> int:
        """K。"""
        return int(self.lam.shape[1])

    def assert_shapes(self, batch: FieldBatch) -> None:
        """输出形状必须与 batch 的网格严格一致。"""
        expected = batch.batch_field_shape()
        if tuple(self.lam.shape) != expected:
            raise AssertionError(f"lam 必须是 {expected}，得到 {tuple(self.lam.shape)}")
        if self.cum is not None and tuple(self.cum.shape) != (
            batch.batch_size(),
            batch.n_lines(),
            batch.grid.t_bins,
        ):
            raise AssertionError(f"cum 形状错误：{tuple(self.cum.shape)}")
        if self.log_lam is not None and tuple(self.log_lam.shape) != expected:
            raise AssertionError(f"log_lam 必须是 {expected}，得到 {tuple(self.log_lam.shape)}")
        if self.chord_logits is not None and tuple(self.chord_logits.shape) != (
            batch.batch_size(),
            batch.grid.t_bins,
            4,
        ):
            raise AssertionError(f"chord_logits 形状错误：{tuple(self.chord_logits.shape)}")
        if self.cell_prob is not None:
            if tuple(self.cell_prob.shape) != expected:
                raise AssertionError(
                    f"cell_prob 必须是 {expected}，得到 {tuple(self.cell_prob.shape)}"
                )
            totals = self.cell_prob.sum(dim=(3, 4, 5))
            if not bool(torch.allclose(totals, torch.ones_like(totals), atol=1e-4)):
                raise AssertionError("cell_prob 必须在 (X, S, C) 上归一化（sum = 1）")


#: 场维度序的断言用（对外暴露，便于测试引用）
__all__ = [
    "DEFAULT_EXTENDED_TRACKS",
    "FIELD_DIM_NAMES",
    "FORBIDDEN_LAYERED_TRACKS",
    "N_ORDINARY_TRACKS",
    "FieldBatch",
    "FieldOutput",
    "SparseFieldTargets",
]
