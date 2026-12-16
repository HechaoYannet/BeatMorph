# ruff: noqa: ANN001, ANN401, N803, N806
"""ROCm Triton 融合算子与零 4D 掩码高性能注意力原语（RFC-0054 P1）。

设计原则：
1. **Windows / 无 Triton 安全降级**：通过 `HAS_TRITON` 惰性探测；无 Triton 时使用
   零 4D 展开的广播/紧凑 `F.scaled_dot_product_attention`，同样消除全掩码同步与 `torch.cat`。
2. **Linux ROCm `W7900D` 极致热路径**：具备 Triton、半精度（fp16/bf16）、`dropout_p == 0.0`
   且 `head_dim ∈ {32, 64}` 时，使用分块跳过无关区域的带状滑窗 FlashAttention 与变长 Prefix
   FlashAttention，以及单趟寄存器融合 RMSNorm，全程零中间 4D/6D 掩码张量分配。
3. **数值等价**：与参考 `_QKNormAttention`（逐头 RMS QK-Norm + 1D-RoPE + SDPA）在 fp32/bf16
   下前向/反向等价。
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

triton: Any = None
tl: Any = None

try:
    import triton as _triton
    import triton.language as _tl

    triton = _triton
    tl = _tl
    HAS_TRITON: bool = True
except ImportError:
    HAS_TRITON = False

__all__ = [
    "HAS_TRITON",
    "apply_rope_cached",
    "banded_sliding_window_sdpa",
    "fast_rmsnorm",
    "fused_qk_rmsnorm_rope",
    "precompute_rope_cos_sin",
    "varlen_prefix_padded_sdpa",
]

_TRITON_HEAD_DIMS: frozenset[int] = frozenset({32, 64})
_TRITON_MIN_SEQ_LEN: int = 32
_TRITON_ATTN_DTYPES: frozenset[torch.dtype] = frozenset({torch.float16, torch.bfloat16})
_RDNA3_TILE_BM: int = 32
_RDNA3_TILE_BN: int = 32
_RDNA3_NUM_WARPS: int = 2
_RDNA3_NUM_STAGES: int = 1
_LOG2E: float = 1.4426950408889634


def _empty_bshd_as_bhsd(
    b: int,
    h: int,
    seq_len: int,
    d: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """分配 BSHD 物理布局并返回 `(B, H, L, D)` 视图，令下游 `transpose(1,2).contiguous()` 零拷贝。"""
    return torch.empty((b, seq_len, h, d), dtype=dtype, device=device).transpose(1, 2)


def _ensure_unit_last_stride(t: Tensor) -> Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def precompute_rope_cos_sin(
    positions: Tensor,
    head_dim: int,
    *,
    max_period: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor] | None:
    """一次性预计算 `(cos, sin)` 供多层复用的 1D-RoPE 旋转表。"""
    rotary_dim = int(head_dim) - (int(head_dim) % 2)
    if rotary_dim < 2:
        return None
    half = rotary_dim // 2
    pos_f = positions.to(dtype=torch.float32, device=device)
    freqs = torch.exp(
        -math.log(float(max_period)) * torch.arange(half, dtype=torch.float32, device=device) / half
    )
    angles = pos_f.unsqueeze(-1) * freqs
    cos = torch.cos(angles).to(dtype=dtype)
    sin = torch.sin(angles).to(dtype=dtype)
    if pos_f.dim() == 1:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return cos, sin


def apply_rope_cached(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """用预计算 `(cos, sin)` 对 `(N, H, L, Dh)` 张量施加 1D 旋转位置编码。"""
    head_dim = int(x.shape[-1])
    rotary_dim = head_dim - (head_dim % 2)
    if rotary_dim < 2:
        return x
    x_rot = x[..., :rotary_dim]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    c = cos.to(dtype=x.dtype)
    s = sin.to(dtype=x.dtype)
    rotated = torch.stack(
        [x_even * c - x_odd * s, x_even * s + x_odd * c],
        dim=-1,
    ).flatten(-2)
    if rotary_dim == head_dim:
        return rotated
    return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)


if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _rmsnorm_fwd_kernel(  # type: ignore[no-untyped-def]
        X_ptr,
        W_ptr,
        Y_ptr,
        Rstd_ptr,
        stride_x,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(Rstd_ptr + row, rstd)
        tl.store(Y_ptr + row * stride_x + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _rmsnorm_bwd_grouped_kernel(  # type: ignore[no-untyped-def]
        dY_ptr,
        X_ptr,
        W_ptr,
        Rstd_ptr,
        dX_ptr,
        dW_partial_ptr,
        stride_x,
        rows,
        N,
        NUM_PROGS,
        BLOCK_N: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for row in range(pid, rows, NUM_PROGS):
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dY_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(Rstd_ptr + row)
            normed = x * rstd
            dy_w = dy * w
            c = tl.sum(dy_w * normed, axis=0) / N
            dx = rstd * (dy_w - normed * c)
            tl.store(dX_ptr + row * stride_x + cols, dx.to(dX_ptr.dtype.element_ty), mask=mask)
            dw_acc += dy * normed
        tl.store(dW_partial_ptr + pid * N + cols, dw_acc, mask=mask)

    class _TritonRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Tensor, weight: Tensor, eps: float) -> Tensor:
            x_2d = x.contiguous().reshape(-1, int(x.shape[-1]))
            rows, cols = x_2d.shape
            block_n = triton.next_power_of_2(cols)
            y = torch.empty_like(x_2d)
            rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
            if rows > 0:
                _rmsnorm_fwd_kernel[(rows,)](
                    x_2d,
                    weight.contiguous(),
                    y,
                    rstd,
                    x_2d.stride(0),
                    cols,
                    float(eps),
                    BLOCK_N=block_n,
                )
            ctx.save_for_backward(x_2d, weight.contiguous(), rstd)
            ctx.x_shape = x.shape
            ctx.block_n = block_n
            return y.reshape(x.shape)

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None]:
            (dy,) = grad_outputs
            x_2d, weight, rstd = ctx.saved_tensors
            rows, cols = x_2d.shape
            dy_2d = dy.contiguous().reshape(rows, cols)
            dx = torch.empty_like(x_2d)
            if rows == 0:
                return dx.reshape(ctx.x_shape), torch.zeros_like(weight), None
            num_progs = max(1, min(rows, 512))
            dw_partial = torch.empty((num_progs, cols), dtype=torch.float32, device=x_2d.device)
            _rmsnorm_bwd_grouped_kernel[(num_progs,)](
                dy_2d,
                x_2d,
                weight,
                rstd,
                dx,
                dw_partial,
                x_2d.stride(0),
                rows,
                cols,
                num_progs,
                BLOCK_N=ctx.block_n,
            )
            dw = dw_partial.sum(dim=0).to(dtype=weight.dtype)
            return dx.reshape(ctx.x_shape), dw, None

    @triton.jit  # type: ignore[untyped-decorator]
    def _qk_rmsnorm_rope_fwd_kernel(  # type: ignore[no-untyped-def]
        X_ptr,
        W_ptr,
        Cos_ptr,
        Sin_ptr,
        Out_ptr,
        Rstd_ptr,
        stride_xb,
        stride_xh,
        stride_xl,
        stride_ob,
        stride_oh,
        stride_ol,
        stride_cb,
        H,
        L,
        eps,
        HAS_ROPE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
    ) -> None:
        l_idx = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        bh_idx = b_idx * H + h_idx

        x_ptr = X_ptr + b_idx * stride_xb + h_idx * stride_xh + l_idx * stride_xl
        o_ptr = Out_ptr + b_idx * stride_ob + h_idx * stride_oh + l_idx * stride_ol

        if not HAS_ROPE:
            cols = tl.arange(0, HEAD_DIM)
            x = tl.load(x_ptr + cols).to(tl.float32)
            w = tl.load(W_ptr + cols).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / HEAD_DIM
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(Rstd_ptr + bh_idx * L + l_idx, rstd)
            y = x * rstd * w
            tl.store(o_ptr + cols, y.to(Out_ptr.dtype.element_ty))
            return

        pairs = tl.arange(0, HALF_DIM)
        even_cols = pairs * 2
        odd_cols = even_cols + 1
        x_e = tl.load(x_ptr + even_cols).to(tl.float32)
        x_o = tl.load(x_ptr + odd_cols).to(tl.float32)
        w_e = tl.load(W_ptr + even_cols).to(tl.float32)
        w_o = tl.load(W_ptr + odd_cols).to(tl.float32)

        mean_sq = (tl.sum(x_e * x_e, axis=0) + tl.sum(x_o * x_o, axis=0)) / HEAD_DIM
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(Rstd_ptr + bh_idx * L + l_idx, rstd)

        n_e = x_e * rstd * w_e
        n_o = x_o * rstd * w_o
        c = tl.load(Cos_ptr + b_idx * stride_cb + l_idx * HALF_DIM + pairs).to(tl.float32)
        s = tl.load(Sin_ptr + b_idx * stride_cb + l_idx * HALF_DIM + pairs).to(tl.float32)
        rot_e = n_e * c - n_o * s
        rot_o = n_e * s + n_o * c
        tl.store(o_ptr + even_cols, rot_e.to(Out_ptr.dtype.element_ty))
        tl.store(o_ptr + odd_cols, rot_o.to(Out_ptr.dtype.element_ty))

    @triton.jit  # type: ignore[untyped-decorator]
    def _qk_rmsnorm_rope_bwd_kernel(  # type: ignore[no-untyped-def]  # noqa: PLR0915
        dOut_ptr,
        X_ptr,
        W_ptr,
        Rstd_ptr,
        Cos_ptr,
        Sin_ptr,
        dX_ptr,
        dW_partial_ptr,
        stride_xb,
        stride_xh,
        stride_xl,
        stride_dob,
        stride_doh,
        stride_dol,
        stride_dxb,
        stride_dxh,
        stride_dxl,
        stride_cb,
        B,
        H,
        L,
        NUM_PROGS,
        HAS_ROPE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        total_rows = B * H * L
        pairs = tl.arange(0, HALF_DIM)
        even_cols = pairs * 2
        odd_cols = even_cols + 1

        if not HAS_ROPE:
            cols = tl.arange(0, HEAD_DIM)
            w = tl.load(W_ptr + cols).to(tl.float32)
            dw_acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
            for row in range(pid, total_rows, NUM_PROGS):
                l_idx = row % L
                bh = row // L
                h_idx = bh % H
                b_idx = bh // H
                x = tl.load(
                    X_ptr + b_idx * stride_xb + h_idx * stride_xh + l_idx * stride_xl + cols
                ).to(tl.float32)
                dy = tl.load(
                    dOut_ptr + b_idx * stride_dob + h_idx * stride_doh + l_idx * stride_dol + cols
                ).to(tl.float32)
                rstd = tl.load(Rstd_ptr + row)
                normed = x * rstd
                dy_w = dy * w
                c_dot = tl.sum(dy_w * normed, axis=0) / HEAD_DIM
                dx = rstd * (dy_w - normed * c_dot)
                tl.store(
                    dX_ptr + b_idx * stride_dxb + h_idx * stride_dxh + l_idx * stride_dxl + cols,
                    dx.to(dX_ptr.dtype.element_ty),
                )
                dw_acc += dy * normed
            tl.store(dW_partial_ptr + pid * HEAD_DIM + cols, dw_acc)
            return

        w_e = tl.load(W_ptr + even_cols).to(tl.float32)
        w_o = tl.load(W_ptr + odd_cols).to(tl.float32)
        dw_e_acc = tl.zeros([HALF_DIM], dtype=tl.float32)
        dw_o_acc = tl.zeros([HALF_DIM], dtype=tl.float32)
        for row in range(pid, total_rows, NUM_PROGS):
            l_idx = row % L
            bh = row // L
            h_idx = bh % H
            b_idx = bh // H
            x_p = X_ptr + b_idx * stride_xb + h_idx * stride_xh + l_idx * stride_xl
            do_p = dOut_ptr + b_idx * stride_dob + h_idx * stride_doh + l_idx * stride_dol
            dx_p = dX_ptr + b_idx * stride_dxb + h_idx * stride_dxh + l_idx * stride_dxl

            x_e = tl.load(x_p + even_cols).to(tl.float32)
            x_o = tl.load(x_p + odd_cols).to(tl.float32)
            g_e = tl.load(do_p + even_cols).to(tl.float32)
            g_o = tl.load(do_p + odd_cols).to(tl.float32)
            c = tl.load(Cos_ptr + b_idx * stride_cb + l_idx * HALF_DIM + pairs).to(tl.float32)
            s = tl.load(Sin_ptr + b_idx * stride_cb + l_idx * HALF_DIM + pairs).to(tl.float32)
            # 2D 旋转矩阵 [[c, -s], [s, c]] 的转置是 [[c, s], [-s, c]]
            dy_e = g_e * c + g_o * s
            dy_o = -g_e * s + g_o * c

            rstd = tl.load(Rstd_ptr + row)
            norm_e = x_e * rstd
            norm_o = x_o * rstd
            dw_e = dy_e * w_e
            dw_o = dy_o * w_o
            c_dot = (tl.sum(dw_e * norm_e, axis=0) + tl.sum(dw_o * norm_o, axis=0)) / HEAD_DIM
            dx_e = rstd * (dw_e - norm_e * c_dot)
            dx_o = rstd * (dw_o - norm_o * c_dot)
            tl.store(dx_p + even_cols, dx_e.to(dX_ptr.dtype.element_ty))
            tl.store(dx_p + odd_cols, dx_o.to(dX_ptr.dtype.element_ty))
            dw_e_acc += dy_e * norm_e
            dw_o_acc += dy_o * norm_o

        tl.store(dW_partial_ptr + pid * HEAD_DIM + even_cols, dw_e_acc)
        tl.store(dW_partial_ptr + pid * HEAD_DIM + odd_cols, dw_o_acc)

    class _FusedStridedQKNormRoPEFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: Tensor,
            weight: Tensor,
            eps: float,
            cos: Tensor | None,
            sin: Tensor | None,
        ) -> Tensor:
            x_in = _ensure_unit_last_stride(x)
            B, H, L, D = x_in.shape
            out = _empty_bshd_as_bhsd(B, H, L, D, dtype=x_in.dtype, device=x_in.device)
            rstd = torch.empty((B, H, L), dtype=torch.float32, device=x_in.device)
            has_rope = cos is not None and sin is not None
            w_c = weight.contiguous()
            c_b = int(cos.shape[0]) if (has_rope and cos is not None) else 1
            stride_cb = (L * (D // 2)) if (has_rope and c_b > 1) else 0
            cos_2d = (
                cos.reshape(c_b, L, D // 2).contiguous() if (has_rope and cos is not None) else w_c
            )
            sin_2d = (
                sin.reshape(c_b, L, D // 2).contiguous() if (has_rope and sin is not None) else w_c
            )
            _qk_rmsnorm_rope_fwd_kernel[(L, B, H)](
                x_in,
                w_c,
                cos_2d,
                sin_2d,
                out,
                rstd,
                x_in.stride(0),
                x_in.stride(1),
                x_in.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                stride_cb,
                H,
                L,
                float(eps),
                HAS_ROPE=has_rope,
                HEAD_DIM=D,
                HALF_DIM=D // 2,
                num_warps=2 if D <= 64 else 4,
            )
            ctx.save_for_backward(x_in, w_c, rstd, cos_2d, sin_2d)
            ctx.has_rope = has_rope
            ctx.stride_cb = stride_cb
            return out

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None, None, None]:
            (do,) = grad_outputs
            x_in, weight, rstd, cos_2d, sin_2d = ctx.saved_tensors
            B, H, L, D = x_in.shape
            dx = _empty_bshd_as_bhsd(B, H, L, D, dtype=x_in.dtype, device=x_in.device)
            do_in = _ensure_unit_last_stride(do)
            total_rows = B * H * L
            num_progs = max(1, min(total_rows, 512))
            dw_partial = torch.empty((num_progs, D), dtype=torch.float32, device=x_in.device)
            _qk_rmsnorm_rope_bwd_kernel[(num_progs,)](
                do_in,
                x_in,
                weight,
                rstd,
                cos_2d,
                sin_2d,
                dx,
                dw_partial,
                x_in.stride(0),
                x_in.stride(1),
                x_in.stride(2),
                do_in.stride(0),
                do_in.stride(1),
                do_in.stride(2),
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                ctx.stride_cb,
                B,
                H,
                L,
                num_progs,
                HAS_ROPE=ctx.has_rope,
                HEAD_DIM=D,
                HALF_DIM=D // 2,
                num_warps=2 if D <= 64 else 4,
            )
            dw = dw_partial.sum(dim=0).to(dtype=weight.dtype)
            return dx, dw, None, None, None

    @triton.jit  # type: ignore[untyped-decorator]
    def _banded_attn_fwd_kernel(  # type: ignore[no-untyped-def]
        Q,
        K,
        V,
        Out,
        Lse,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_ob,
        stride_oh,
        stride_om,
        T,
        window,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        m_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)

        q_base = Q + b_idx * stride_qb + h_idx * stride_qh
        k_base = K + b_idx * stride_kb + h_idx * stride_kh
        v_base = V + b_idx * stride_vb + h_idx * stride_vh
        o_base = Out + b_idx * stride_ob + h_idx * stride_oh

        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < T
        q = tl.load(
            q_base + offs_m[:, None] * stride_qm + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        sm_scale_log2 = tl.full([], sm_scale * 1.4426950408889634, dtype=tl.float32)

        lo_n = tl.maximum(0, (m_block * BLOCK_M - window) // BLOCK_N)
        hi_n = tl.minimum(
            (T + BLOCK_N - 1) // BLOCK_N,
            ((m_block * BLOCK_M + BLOCK_M - 1 + window) // BLOCK_N) + 1,
        )

        for n_block in range(lo_n, hi_n):
            offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < T
            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2
            band = tl.abs(offs_m[:, None] - offs_n[None, :]) <= window
            valid = m_mask[:, None] & n_mask[None, :] & band
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(valid, tl.math.exp2(qk - m_ij[:, None]), 0.0)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_ij

        out_val = tl.where((l_i > 0.0)[:, None], acc / l_i[:, None], 0.0)
        tl.store(
            o_base + offs_m[:, None] * stride_om + offs_d[None, :],
            out_val.to(Out.dtype.element_ty),
            mask=m_mask[:, None],
        )
        lse_val = m_i + tl.math.log2(tl.maximum(l_i, 1e-20))
        tl.store(Lse + (b_idx * tl.num_programs(2) + h_idx) * T + offs_m, lse_val, mask=m_mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _banded_attn_bwd_preprocess(  # type: ignore[no-untyped-def]
        Out,
        dO,
        Delta,
        stride_ob,
        stride_oh,
        stride_om,
        stride_dob,
        stride_doh,
        stride_dom,
        T,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        m_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask = offs_m < T
        o = tl.load(
            Out
            + b_idx * stride_ob
            + h_idx * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :],
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO
            + b_idx * stride_dob
            + h_idx * stride_doh
            + offs_m[:, None] * stride_dom
            + offs_d[None, :],
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(Delta + (b_idx * tl.num_programs(2) + h_idx) * T + offs_m, delta, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _banded_attn_bwd_dq_kernel(  # type: ignore[no-untyped-def]
        Q,
        K,
        V,
        dO,
        Lse,
        Delta,
        dQ,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_dqb,
        stride_dqh,
        stride_dqm,
        T,
        window,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        m_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        bh_idx = b_idx * tl.num_programs(2) + h_idx

        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < T
        sm_scale_f32 = tl.full([], sm_scale, dtype=tl.float32)
        sm_scale_log2 = tl.full([], sm_scale * 1.4426950408889634, dtype=tl.float32)
        q = tl.load(
            Q
            + b_idx * stride_qb
            + h_idx * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            dO
            + b_idx * stride_dob
            + h_idx * stride_doh
            + offs_m[:, None] * stride_dom
            + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        lse = tl.load(Lse + bh_idx * T + offs_m, mask=m_mask, other=0.0)
        delta = tl.load(Delta + bh_idx * T + offs_m, mask=m_mask, other=0.0)
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        lo_n = tl.maximum(0, (m_block * BLOCK_M - window) // BLOCK_N)
        hi_n = tl.minimum(
            (T + BLOCK_N - 1) // BLOCK_N,
            ((m_block * BLOCK_M + BLOCK_M - 1 + window) // BLOCK_N) + 1,
        )
        for n_block in range(lo_n, hi_n):
            offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < T
            k = tl.load(
                K
                + b_idx * stride_kb
                + h_idx * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                V
                + b_idx * stride_vb
                + h_idx * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2
            valid = (
                m_mask[:, None]
                & n_mask[None, :]
                & (tl.abs(offs_m[:, None] - offs_n[None, :]) <= window)
            )
            p = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale_f32
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32)

        tl.store(
            dQ
            + b_idx * stride_dqb
            + h_idx * stride_dqh
            + offs_m[:, None] * stride_dqm
            + offs_d[None, :],
            dq.to(dQ.dtype.element_ty),
            mask=m_mask[:, None],
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _banded_attn_bwd_dkdv_kernel(  # type: ignore[no-untyped-def]
        Q,
        K,
        V,
        dO,
        Lse,
        Delta,
        dK,
        dV,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_dkb,
        stride_dkh,
        stride_dkn,
        T,
        window,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        n_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        bh_idx = b_idx * tl.num_programs(2) + h_idx

        offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        n_mask = offs_n < T
        sm_scale_f32 = tl.full([], sm_scale, dtype=tl.float32)
        sm_scale_log2 = tl.full([], sm_scale * 1.4426950408889634, dtype=tl.float32)
        k = tl.load(
            K
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V
            + b_idx * stride_vb
            + h_idx * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        lo_m = tl.maximum(0, (n_block * BLOCK_N - window) // BLOCK_M)
        hi_m = tl.minimum(
            (T + BLOCK_M - 1) // BLOCK_M,
            ((n_block * BLOCK_N + BLOCK_N - 1 + window) // BLOCK_M) + 1,
        )
        for m_block in range(lo_m, hi_m):
            offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = offs_m < T
            q = tl.load(
                Q
                + b_idx * stride_qb
                + h_idx * stride_qh
                + offs_m[:, None] * stride_qm
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                dO
                + b_idx * stride_dob
                + h_idx * stride_doh
                + offs_m[:, None] * stride_dom
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            lse = tl.load(Lse + bh_idx * T + offs_m, mask=m_mask, other=0.0)
            delta = tl.load(Delta + bh_idx * T + offs_m, mask=m_mask, other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2
            valid = (
                m_mask[:, None]
                & n_mask[None, :]
                & (tl.abs(offs_m[:, None] - offs_n[None, :]) <= window)
            )
            p = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale_f32
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

        tl.store(
            dK
            + b_idx * stride_dkb
            + h_idx * stride_dkh
            + offs_n[:, None] * stride_dkn
            + offs_d[None, :],
            dk.to(dK.dtype.element_ty),
            mask=n_mask[:, None],
        )
        tl.store(
            dV
            + b_idx * stride_dkb
            + h_idx * stride_dkh
            + offs_n[:, None] * stride_dkn
            + offs_d[None, :],
            dv.to(dV.dtype.element_ty),
            mask=n_mask[:, None],
        )

    class _TritonBandedAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, q: Tensor, k: Tensor, v: Tensor, window: int) -> Tensor:
            q_c = _ensure_unit_last_stride(q)
            k_c = _ensure_unit_last_stride(k)
            v_c = _ensure_unit_last_stride(v)
            B, H, T, D = q_c.shape
            out = _empty_bshd_as_bhsd(B, H, T, D, dtype=q_c.dtype, device=q_c.device)
            lse = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)
            sm_scale = 1.0 / math.sqrt(float(D))
            bm, bn, nw = _RDNA3_TILE_BM, _RDNA3_TILE_BN, _RDNA3_NUM_WARPS
            grid = (triton.cdiv(T, bm), B, H)
            _banded_attn_fwd_kernel[grid](
                q_c,
                k_c,
                v_c,
                out,
                lse,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                T,
                int(window),
                sm_scale,
                HEAD_DIM=D,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            ctx.save_for_backward(q_c, k_c, v_c, out, lse)
            ctx.window = int(window)
            ctx.sm_scale = sm_scale
            return out

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:
            (do,) = grad_outputs
            do_c = _ensure_unit_last_stride(do)
            q_c, k_c, v_c, out, lse = ctx.saved_tensors
            B, H, T, D = q_c.shape
            delta = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)
            dq = _empty_bshd_as_bhsd(B, H, T, D, dtype=q_c.dtype, device=q_c.device)
            dk = _empty_bshd_as_bhsd(B, H, T, D, dtype=k_c.dtype, device=k_c.device)
            dv = _empty_bshd_as_bhsd(B, H, T, D, dtype=v_c.dtype, device=v_c.device)
            bm, bn, nw = _RDNA3_TILE_BM, _RDNA3_TILE_BN, _RDNA3_NUM_WARPS
            _banded_attn_bwd_preprocess[(triton.cdiv(T, bm), B, H)](
                out,
                do_c,
                delta,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                T,
                HEAD_DIM=D,
                BLOCK_M=bm,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            _banded_attn_bwd_dq_kernel[(triton.cdiv(T, bm), B, H)](
                q_c,
                k_c,
                v_c,
                do_c,
                lse,
                delta,
                dq,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                T,
                ctx.window,
                ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            _banded_attn_bwd_dkdv_kernel[(triton.cdiv(T, bn), B, H)](
                q_c,
                k_c,
                v_c,
                do_c,
                lse,
                delta,
                dk,
                dv,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                T,
                ctx.window,
                ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            return dq, dk, dv, None

    @triton.jit  # type: ignore[untyped-decorator]
    def _varlen_attn_fwd_kernel(  # type: ignore[no-untyped-def]  # noqa: PLR0915
        Q,
        K,
        V,
        Out,
        Lse,
        ValidQ,
        ValidK,
        QSec,
        SlopePos,
        SlopeNeg,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_ob,
        stride_oh,
        stride_om,
        Q_LEN,
        K_LEN,
        T_PERIOD,
        k_dt,
        has_valid_q: tl.constexpr,
        has_valid_k: tl.constexpr,
        has_alibi: tl.constexpr,
        qsec_batched: tl.constexpr,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        m_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        valid_k = tl.load(ValidK + b_idx) if has_valid_k else K_LEN
        valid_q = tl.load(ValidQ + b_idx) if has_valid_q else Q_LEN

        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < valid_q
        q_base = Q + b_idx * stride_qb + h_idx * stride_qh
        o_base = Out + b_idx * stride_ob + h_idx * stride_oh
        out_store_mask = offs_m < Q_LEN

        if m_block * BLOCK_M >= valid_q or valid_k <= 0:
            zeros_o = tl.zeros([BLOCK_M, HEAD_DIM], dtype=Out.dtype.element_ty)
            zeros_lse = tl.zeros([BLOCK_M], dtype=tl.float32)
            tl.store(
                o_base + offs_m[:, None] * stride_om + offs_d[None, :],
                zeros_o,
                mask=out_store_mask[:, None],
            )
            tl.store(
                Lse + (b_idx * tl.num_programs(2) + h_idx) * Q_LEN + offs_m,
                zeros_lse,
                mask=out_store_mask,
            )
            return

        q = tl.load(
            q_base + offs_m[:, None] * stride_qm + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        sm_scale_log2 = tl.full([], sm_scale * 1.4426950408889634, dtype=tl.float32)
        if has_alibi:
            gp2 = tl.load(SlopePos + h_idx).to(tl.float32) * 1.4426950408889634
            gn2 = tl.load(SlopeNeg + h_idx).to(tl.float32) * 1.4426950408889634
            qsec_row = b_idx if qsec_batched else 0
            t_idx = offs_m % T_PERIOD
            tq = tl.load(QSec + qsec_row * T_PERIOD + t_idx, mask=m_mask, other=0.0).to(tl.float32)
            k_dt_f32 = tl.full([], k_dt, dtype=tl.float32)
        k_base = K + b_idx * stride_kb + h_idx * stride_kh
        v_base = V + b_idx * stride_vb + h_idx * stride_vh

        n_blocks = (valid_k + BLOCK_N - 1) // BLOCK_N
        for n_block in range(0, n_blocks):
            offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < valid_k
            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2
            if has_alibi:
                dt = offs_n.to(tl.float32)[None, :] * k_dt_f32 - tq[:, None]
                qk = qk - gp2 * tl.maximum(dt, 0.0) - gn2 * tl.maximum(-dt, 0.0)
            valid = m_mask[:, None] & n_mask[None, :]
            qk = tl.where(valid, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(valid, tl.math.exp2(qk - m_ij[:, None]), 0.0)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_ij

        out_val = tl.where((m_mask & (l_i > 0.0))[:, None], acc / l_i[:, None], 0.0)
        tl.store(
            o_base + offs_m[:, None] * stride_om + offs_d[None, :],
            out_val.to(Out.dtype.element_ty),
            mask=out_store_mask[:, None],
        )
        lse_val = tl.where(m_mask, m_i + tl.math.log2(tl.maximum(l_i, 1e-20)), 0.0)
        tl.store(
            Lse + (b_idx * tl.num_programs(2) + h_idx) * Q_LEN + offs_m,
            lse_val,
            mask=out_store_mask,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _varlen_attn_bwd_dq_kernel(  # type: ignore[no-untyped-def]  # noqa: PLR0915
        Q,
        K,
        V,
        dO,
        Lse,
        Delta,
        dQ,
        ValidQ,
        ValidK,
        QSec,
        SlopePos,
        SlopeNeg,
        dGP_buf,
        dGN_buf,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_dqb,
        stride_dqh,
        stride_dqm,
        Q_LEN,
        K_LEN,
        T_PERIOD,
        k_dt,
        has_valid_q: tl.constexpr,
        has_valid_k: tl.constexpr,
        has_alibi: tl.constexpr,
        qsec_batched: tl.constexpr,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        m_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        n_heads = tl.num_programs(2)
        bh_idx = b_idx * n_heads + h_idx
        buf_idx = (m_block * tl.num_programs(1) + b_idx) * n_heads + h_idx
        valid_k = tl.load(ValidK + b_idx) if has_valid_k else K_LEN
        valid_q = tl.load(ValidQ + b_idx) if has_valid_q else Q_LEN
        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        out_store_mask = offs_m < Q_LEN
        if m_block * BLOCK_M >= valid_q or valid_k <= 0:
            zeros_dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=dQ.dtype.element_ty)
            tl.store(
                dQ
                + b_idx * stride_dqb
                + h_idx * stride_dqh
                + offs_m[:, None] * stride_dqm
                + offs_d[None, :],
                zeros_dq,
                mask=out_store_mask[:, None],
            )
            if has_alibi:
                tl.store(dGP_buf + buf_idx, 0.0)
                tl.store(dGN_buf + buf_idx, 0.0)
            return

        sm_scale_f32 = tl.full([], sm_scale, dtype=tl.float32)
        sm_scale_log2 = tl.full([], sm_scale * 1.4426950408889634, dtype=tl.float32)
        m_mask = offs_m < valid_q
        q = tl.load(
            Q
            + b_idx * stride_qb
            + h_idx * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            dO
            + b_idx * stride_dob
            + h_idx * stride_doh
            + offs_m[:, None] * stride_dom
            + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        lse = tl.load(Lse + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
        delta = tl.load(Delta + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        if has_alibi:
            gp2 = tl.load(SlopePos + h_idx).to(tl.float32) * 1.4426950408889634
            gn2 = tl.load(SlopeNeg + h_idx).to(tl.float32) * 1.4426950408889634
            qsec_row = b_idx if qsec_batched else 0
            t_idx = offs_m % T_PERIOD
            tq = tl.load(QSec + qsec_row * T_PERIOD + t_idx, mask=m_mask, other=0.0).to(tl.float32)
            k_dt_f32 = tl.full([], k_dt, dtype=tl.float32)
            dgp_acc = tl.zeros([], dtype=tl.float32)
            dgn_acc = tl.zeros([], dtype=tl.float32)
        n_blocks = (valid_k + BLOCK_N - 1) // BLOCK_N
        for n_block in range(0, n_blocks):
            offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < valid_k
            k = tl.load(
                K
                + b_idx * stride_kb
                + h_idx * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                V
                + b_idx * stride_vb
                + h_idx * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2
            if has_alibi:
                dt = offs_n.to(tl.float32)[None, :] * k_dt_f32 - tq[:, None]
                dt_pos = tl.maximum(dt, 0.0)
                dt_neg = tl.maximum(-dt, 0.0)
                qk = qk - gp2 * dt_pos - gn2 * dt_neg
            valid = m_mask[:, None] & n_mask[None, :]
            p = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds_raw = p * (dp - delta[:, None])
            if has_alibi:
                dgp_acc = dgp_acc - tl.sum(tl.where(valid, ds_raw * dt_pos, 0.0))
                dgn_acc = dgn_acc - tl.sum(tl.where(valid, ds_raw * dt_neg, 0.0))
            ds = ds_raw * sm_scale_f32
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32)
        dq = tl.where(m_mask[:, None], dq, 0.0)
        tl.store(
            dQ
            + b_idx * stride_dqb
            + h_idx * stride_dqh
            + offs_m[:, None] * stride_dqm
            + offs_d[None, :],
            dq.to(dQ.dtype.element_ty),
            mask=out_store_mask[:, None],
        )
        if has_alibi:
            tl.store(dGP_buf + buf_idx, dgp_acc)
            tl.store(dGN_buf + buf_idx, dgn_acc)

    @triton.jit  # type: ignore[untyped-decorator]
    def _varlen_attn_bwd_dkdv_kernel(  # type: ignore[no-untyped-def]
        Q,
        K,
        V,
        dO,
        Lse,
        Delta,
        dK,
        dV,
        ValidQ,
        ValidK,
        QSec,
        SlopePos,
        SlopeNeg,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_dkb,
        stride_dkh,
        stride_dkn,
        Q_LEN,
        K_LEN,
        T_PERIOD,
        k_dt,
        has_valid_q: tl.constexpr,
        has_valid_k: tl.constexpr,
        has_alibi: tl.constexpr,
        qsec_batched: tl.constexpr,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        n_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        bh_idx = b_idx * tl.num_programs(2) + h_idx
        valid_k = tl.load(ValidK + b_idx) if has_valid_k else K_LEN
        valid_q = tl.load(ValidQ + b_idx) if has_valid_q else Q_LEN
        offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        out_store_mask = offs_n < K_LEN
        if n_block * BLOCK_N >= valid_k or valid_q <= 0:
            zeros_dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=dK.dtype.element_ty)
            zeros_dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=dV.dtype.element_ty)
            tl.store(
                dK
                + b_idx * stride_dkb
                + h_idx * stride_dkh
                + offs_n[:, None] * stride_dkn
                + offs_d[None, :],
                zeros_dk,
                mask=out_store_mask[:, None],
            )
            tl.store(
                dV
                + b_idx * stride_dkb
                + h_idx * stride_dkh
                + offs_n[:, None] * stride_dkn
                + offs_d[None, :],
                zeros_dv,
                mask=out_store_mask[:, None],
            )
            return

        sm_scale_f32 = tl.full([], sm_scale, dtype=tl.float32)
        sm_scale_log2 = tl.full([], sm_scale * 1.4426950408889634, dtype=tl.float32)
        n_mask = offs_n < valid_k
        k = tl.load(
            K
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V
            + b_idx * stride_vb
            + h_idx * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        if has_alibi:
            gp2 = tl.load(SlopePos + h_idx).to(tl.float32) * 1.4426950408889634
            gn2 = tl.load(SlopeNeg + h_idx).to(tl.float32) * 1.4426950408889634
            qsec_row = b_idx if qsec_batched else 0
            tk = offs_n.to(tl.float32) * tl.full([], k_dt, dtype=tl.float32)
        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        m_blocks = (valid_q + BLOCK_M - 1) // BLOCK_M
        for m_block in range(0, m_blocks):
            offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = offs_m < valid_q
            q = tl.load(
                Q
                + b_idx * stride_qb
                + h_idx * stride_qh
                + offs_m[:, None] * stride_qm
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                dO
                + b_idx * stride_dob
                + h_idx * stride_doh
                + offs_m[:, None] * stride_dom
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            lse = tl.load(Lse + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
            delta = tl.load(Delta + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2
            if has_alibi:
                t_idx = offs_m % T_PERIOD
                tq = tl.load(QSec + qsec_row * T_PERIOD + t_idx, mask=m_mask, other=0.0).to(
                    tl.float32
                )
                dt = tk[None, :] - tq[:, None]
                qk = qk - gp2 * tl.maximum(dt, 0.0) - gn2 * tl.maximum(-dt, 0.0)
            valid = m_mask[:, None] & n_mask[None, :]
            p = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale_f32
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

        dk = tl.where(n_mask[:, None], dk, 0.0)
        dv = tl.where(n_mask[:, None], dv, 0.0)
        tl.store(
            dK
            + b_idx * stride_dkb
            + h_idx * stride_dkh
            + offs_n[:, None] * stride_dkn
            + offs_d[None, :],
            dk.to(dK.dtype.element_ty),
            mask=out_store_mask[:, None],
        )
        tl.store(
            dV
            + b_idx * stride_dkb
            + h_idx * stride_dkh
            + offs_n[:, None] * stride_dkn
            + offs_d[None, :],
            dv.to(dV.dtype.element_ty),
            mask=out_store_mask[:, None],
        )

    class _TritonVarlenAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: Tensor,
            k: Tensor,
            v: Tensor,
            valid_k_lens: Tensor | None,
            valid_q_lens: Tensor | None,
            alibi_q_sec: Tensor | None,
            alibi_slope_pos: Tensor | None,
            alibi_slope_neg: Tensor | None,
            alibi_k_dt: float,
        ) -> Tensor:
            q_c = _ensure_unit_last_stride(q)
            k_c = _ensure_unit_last_stride(k)
            v_c = _ensure_unit_last_stride(v)
            B, H, Q_LEN, D = q_c.shape
            K_LEN = int(k_c.shape[2])
            has_vk = valid_k_lens is not None
            has_vq = valid_q_lens is not None
            dummy_i32 = torch.empty((1,), dtype=torch.int32, device=q_c.device)
            vk = (
                valid_k_lens.to(dtype=torch.int32, device=q_c.device).contiguous()
                if valid_k_lens is not None
                else dummy_i32
            )
            vq = (
                valid_q_lens.to(dtype=torch.int32, device=q_c.device).contiguous()
                if valid_q_lens is not None
                else vk
            )
            has_alibi = (
                alibi_q_sec is not None
                and alibi_slope_pos is not None
                and alibi_slope_neg is not None
            )
            if has_alibi:
                assert alibi_q_sec is not None
                assert alibi_slope_pos is not None
                assert alibi_slope_neg is not None
                qsec_c = alibi_q_sec.to(dtype=torch.float32, device=q_c.device).contiguous()
                qsec_batched = int(qsec_c.shape[0]) > 1
                t_period = int(qsec_c.shape[1])
                sp_c = alibi_slope_pos.to(dtype=torch.float32, device=q_c.device).contiguous()
                sn_c = alibi_slope_neg.to(dtype=torch.float32, device=q_c.device).contiguous()
            else:
                qsec_c = torch.empty((1,), dtype=torch.float32, device=q_c.device)
                sp_c = qsec_c
                sn_c = qsec_c
                qsec_batched = False
                t_period = 1

            out = _empty_bshd_as_bhsd(B, H, Q_LEN, D, dtype=q_c.dtype, device=q_c.device)
            lse = torch.empty((B, H, Q_LEN), dtype=torch.float32, device=q_c.device)
            sm_scale = 1.0 / math.sqrt(float(D))
            bm, bn, nw = _RDNA3_TILE_BM, _RDNA3_TILE_BN, _RDNA3_NUM_WARPS
            _varlen_attn_fwd_kernel[(triton.cdiv(Q_LEN, bm), B, H)](
                q_c,
                k_c,
                v_c,
                out,
                lse,
                vq,
                vk,
                qsec_c,
                sp_c,
                sn_c,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                Q_LEN,
                K_LEN,
                t_period,
                float(alibi_k_dt),
                has_valid_q=has_vq,
                has_valid_k=has_vk,
                has_alibi=has_alibi,
                qsec_batched=qsec_batched,
                sm_scale=sm_scale,
                HEAD_DIM=D,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            ctx.save_for_backward(q_c, k_c, v_c, out, lse, vq, vk, qsec_c, sp_c, sn_c)
            ctx.has_vq = has_vq
            ctx.has_vk = has_vk
            ctx.has_alibi = has_alibi
            ctx.qsec_batched = qsec_batched
            ctx.t_period = t_period
            ctx.alibi_k_dt = float(alibi_k_dt)
            ctx.sm_scale = sm_scale
            ctx.sp_dtype = alibi_slope_pos.dtype if alibi_slope_pos is not None else torch.float32
            ctx.sn_dtype = alibi_slope_neg.dtype if alibi_slope_neg is not None else torch.float32
            return out

        @staticmethod
        def backward(
            ctx: Any, *grad_outputs: Tensor
        ) -> tuple[
            Tensor, Tensor, Tensor, None, None, None, Tensor | None, Tensor | None, None
        ]:
            (do,) = grad_outputs
            do_c = _ensure_unit_last_stride(do)
            q_c, k_c, v_c, out, lse, vq, vk, qsec_c, sp_c, sn_c = ctx.saved_tensors
            B, H, Q_LEN, D = q_c.shape
            K_LEN = int(k_c.shape[2])
            delta = torch.empty((B, H, Q_LEN), dtype=torch.float32, device=q_c.device)
            dq = _empty_bshd_as_bhsd(B, H, Q_LEN, D, dtype=q_c.dtype, device=q_c.device)
            dk = _empty_bshd_as_bhsd(B, H, K_LEN, D, dtype=k_c.dtype, device=k_c.device)
            dv = _empty_bshd_as_bhsd(B, H, K_LEN, D, dtype=v_c.dtype, device=v_c.device)
            bm, bn, nw = _RDNA3_TILE_BM, _RDNA3_TILE_BN, _RDNA3_NUM_WARPS
            n_m_blocks = triton.cdiv(Q_LEN, bm)
            dgp_buf = (
                torch.empty((n_m_blocks, B, H), dtype=torch.float32, device=q_c.device)
                if ctx.has_alibi
                else qsec_c
            )
            dgn_buf = (
                torch.empty((n_m_blocks, B, H), dtype=torch.float32, device=q_c.device)
                if ctx.has_alibi
                else qsec_c
            )
            _banded_attn_bwd_preprocess[(n_m_blocks, B, H)](
                out,
                do_c,
                delta,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                Q_LEN,
                HEAD_DIM=D,
                BLOCK_M=bm,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            _varlen_attn_bwd_dq_kernel[(n_m_blocks, B, H)](
                q_c,
                k_c,
                v_c,
                do_c,
                lse,
                delta,
                dq,
                vq,
                vk,
                qsec_c,
                sp_c,
                sn_c,
                dgp_buf,
                dgn_buf,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                Q_LEN,
                K_LEN,
                ctx.t_period,
                ctx.alibi_k_dt,
                has_valid_q=ctx.has_vq,
                has_valid_k=ctx.has_vk,
                has_alibi=ctx.has_alibi,
                qsec_batched=ctx.qsec_batched,
                sm_scale=ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            _varlen_attn_bwd_dkdv_kernel[(triton.cdiv(K_LEN, bn), B, H)](
                q_c,
                k_c,
                v_c,
                do_c,
                lse,
                delta,
                dk,
                dv,
                vq,
                vk,
                qsec_c,
                sp_c,
                sn_c,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                Q_LEN,
                K_LEN,
                ctx.t_period,
                ctx.alibi_k_dt,
                has_valid_q=ctx.has_vq,
                has_valid_k=ctx.has_vk,
                has_alibi=ctx.has_alibi,
                qsec_batched=ctx.qsec_batched,
                sm_scale=ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=_RDNA3_NUM_STAGES,
            )
            d_sp = dgp_buf.sum(dim=(0, 1)).to(dtype=ctx.sp_dtype) if ctx.has_alibi else None
            d_sn = dgn_buf.sum(dim=(0, 1)).to(dtype=ctx.sn_dtype) if ctx.has_alibi else None
            return dq, dk, dv, None, None, None, d_sp, d_sn, None


def fused_qk_rmsnorm_rope(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
) -> Tensor:
    """Strided 4D `(B, H, L, Dh)` 单趟融合 QK-RMSNorm + 可选 1D-RoPE。"""
    if (
        HAS_TRITON
        and x.is_cuda
        and x.dim() == 4
        and int(x.shape[0]) > 0
        and int(x.shape[1]) > 0
        and int(x.shape[2]) > 0
        and int(x.shape[3]) in _TRITON_HEAD_DIMS
        and int(x.shape[3]) % 2 == 0
        and x.stride(-1) == 1
        and (
            cos is None
            or (
                sin is not None
                and cos.dim() == 4
                and sin.dim() == 4
                and int(cos.shape[0]) in (1, int(x.shape[0]))
                and int(sin.shape[0]) == int(cos.shape[0])
                and int(cos.shape[2]) == int(x.shape[2])
            )
        )
    ):
        out: Tensor = _FusedStridedQKNormRoPEFn.apply(  # type: ignore[no-untyped-call]
            x, weight, float(eps), cos, sin
        )
        return out
    normed = fast_rmsnorm(x, weight, eps)
    if cos is None or sin is None:
        return normed
    return apply_rope_cached(normed, cos, sin)


def fast_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """高吞吐 RMSNorm：ROCm CUDA + Triton 可用时单趟融合，否则零同步回落 PyTorch 原生实现。"""
    if HAS_TRITON and x.is_cuda and 64 <= int(x.shape[-1]) <= 4096:
        out: Tensor = _TritonRMSNormFn.apply(x, weight, float(eps))  # type: ignore[no-untyped-call]
        return out
    x_f = x.float()
    rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normalized = (x_f * rms).to(dtype=x.dtype)
    return normalized * weight.to(dtype=x.dtype)


def banded_sliding_window_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    window: int,
    band_mask: Tensor | None,
    dropout_p: float = 0.0,
) -> Tensor:
    """带状滑窗注意力（零 4D 分配 + 零全掩码同步）。"""
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    if (
        HAS_TRITON
        and q.is_cuda
        and q.dtype in _TRITON_ATTN_DTYPES
        and float(dropout_p) == 0.0
        and head_dim in _TRITON_HEAD_DIMS
        and seq_len >= _TRITON_MIN_SEQ_LEN
        and window >= 0
        and 2 * int(window) + 1 < seq_len
    ):
        out: Tensor = _TritonBandedAttnFn.apply(q, k, v, int(window))  # type: ignore[no-untyped-call]
        return out

    mask = (
        None if (band_mask is None or window < 0 or 2 * int(window) + 1 >= seq_len) else band_mask
    )
    if mask is not None and mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=float(dropout_p),
        is_causal=False,
    )


def varlen_prefix_padded_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    valid_k_lens: Tensor | None = None,
    valid_q_lens: Tensor | None = None,
    dropout_p: float = 0.0,
    use_triton: bool = True,
    alibi_q_sec: Tensor | None = None,
    alibi_slope_pos: Tensor | None = None,
    alibi_slope_neg: Tensor | None = None,
    alibi_k_dt: float = 0.0,
) -> Tensor:
    """变长 Prefix 掩码注意力（含可选多尺度连续非对称 Audio-ALiBi，零 4D 分配 + 零同步）。"""
    batch_size, _, q_len, head_dim = q.shape
    k_len = int(k.shape[2])
    has_alibi = (
        alibi_q_sec is not None and alibi_slope_pos is not None and alibi_slope_neg is not None
    )
    if (
        use_triton
        and HAS_TRITON
        and q.is_cuda
        and q.dtype in _TRITON_ATTN_DTYPES
        and float(dropout_p) == 0.0
        and head_dim in _TRITON_HEAD_DIMS
        and (q_len >= _TRITON_MIN_SEQ_LEN or k_len >= _TRITON_MIN_SEQ_LEN)
    ):
        out: Tensor = _TritonVarlenAttnFn.apply(  # type: ignore[no-untyped-call]
            q,
            k,
            v,
            valid_k_lens,
            valid_q_lens,
            alibi_q_sec,
            alibi_slope_pos,
            alibi_slope_neg,
            float(alibi_k_dt),
        )
        return out

    keep_k: Tensor | None = None
    active_k: Tensor | None = None
    if valid_k_lens is not None:
        pos_k = torch.arange(k_len, device=k.device, dtype=torch.int32).unsqueeze(0)
        vk = valid_k_lens.to(device=k.device, dtype=torch.int32).reshape(batch_size, 1)
        # 至少放行第 0 列，避免 valid_k == 0 行在 softmax 产生 NaN，随后用零同步张量乘法清零
        keep_k = pos_k < vk.clamp_min(1)
        active_k = (vk > 0).reshape(batch_size, 1, 1, 1).to(dtype=q.dtype)

    if has_alibi:
        assert alibi_q_sec is not None
        assert alibi_slope_pos is not None
        assert alibi_slope_neg is not None
        t_period = int(alibi_q_sec.shape[1])
        qsec_f = alibi_q_sec.to(device=q.device, dtype=torch.float32)
        if int(qsec_f.shape[0]) == 1 and batch_size > 1:
            qsec_f = qsec_f.expand(batch_size, t_period)
        n_rep = (q_len + t_period - 1) // t_period
        tq = qsec_f.unsqueeze(1).expand(batch_size, n_rep, t_period).reshape(batch_size, -1)[
            :, :q_len
        ]
        tk = torch.arange(k_len, device=q.device, dtype=torch.float32) * float(alibi_k_dt)
        dt = tk.reshape(1, 1, 1, k_len) - tq.reshape(batch_size, 1, q_len, 1)
        gp = alibi_slope_pos.to(device=q.device, dtype=torch.float32).reshape(1, -1, 1, 1)
        gn = alibi_slope_neg.to(device=q.device, dtype=torch.float32).reshape(1, -1, 1, 1)
        bias = (-gp * F.relu(dt) - gn * F.relu(-dt)).to(dtype=q.dtype)
        if keep_k is not None:
            bias = bias.masked_fill(~keep_k.reshape(batch_size, 1, 1, k_len), float("-inf"))
        sdpa_mask: Tensor | None = bias
    else:
        sdpa_mask = None if keep_k is None else keep_k.reshape(batch_size, 1, 1, k_len)

    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=sdpa_mask,
        dropout_p=float(dropout_p),
        is_causal=False,
    )
    if active_k is not None:
        out = out * active_k
    if valid_q_lens is not None:
        pos_q = torch.arange(q_len, device=q.device, dtype=torch.int32).unsqueeze(0)
        vq = valid_q_lens.to(device=q.device, dtype=torch.int32).reshape(batch_size, 1)
        active_q = (pos_q < vq).reshape(batch_size, 1, q_len, 1).to(dtype=out.dtype)
        out = out * active_q
    return out
