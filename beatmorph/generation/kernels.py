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
    "precompute_rope_cos_sin",
    "varlen_prefix_padded_sdpa",
]

_TRITON_HEAD_DIMS: frozenset[int] = frozenset({32, 64})
_TRITON_MIN_SEQ_LEN: int = 32
_TRITON_ATTN_DTYPES: frozenset[torch.dtype] = frozenset({torch.float16, torch.bfloat16})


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
    def _rmsnorm_bwd_dx_kernel(  # type: ignore[no-untyped-def]
        dY_ptr,
        X_ptr,
        W_ptr,
        Rstd_ptr,
        dX_ptr,
        dW_partial_ptr,
        stride_x,
        N,
        BLOCK_N: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dY_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd_ptr + row)
        normed = x * rstd
        dy_w = dy * w
        c = tl.sum(dy_w * normed, axis=0) / N
        dx = rstd * (dy_w - normed * c)
        tl.store(dX_ptr + row * stride_x + cols, dx.to(dX_ptr.dtype.element_ty), mask=mask)
        tl.store(dW_partial_ptr + row * stride_x + cols, dy * normed, mask=mask)

    class _TritonRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Tensor, weight: Tensor, eps: float) -> Tensor:
            x_2d = x.contiguous().reshape(-1, int(x.shape[-1]))
            rows, cols = x_2d.shape
            block_n = triton.next_power_of_2(cols)
            y = torch.empty_like(x_2d)
            rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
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
            dw_partial = torch.empty((rows, cols), dtype=torch.float32, device=x_2d.device)
            _rmsnorm_bwd_dx_kernel[(rows,)](
                dy_2d,
                x_2d,
                weight,
                rstd,
                dx,
                dw_partial,
                x_2d.stride(0),
                cols,
                BLOCK_N=ctx.block_n,
            )
            dw = dw_partial.sum(dim=0).to(dtype=weight.dtype)
            return dx.reshape(ctx.x_shape), dw, None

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
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            band = tl.abs(offs_m[:, None] - offs_n[None, :]) <= window
            valid = m_mask[:, None] & n_mask[None, :] & band
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.exp(m_i - m_ij)
            alpha = tl.where(m_i == float("-inf"), 0.0, alpha)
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
        lse_val = m_i + tl.log(tl.maximum(l_i, 1e-20))
        tl.store(Lse + (b_idx * tl.num_programs(2) + h_idx) * T + offs_m, lse_val, mask=m_mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _banded_attn_bwd_preprocess(  # type: ignore[no-untyped-def]
        Out,
        dO,
        Delta,
        stride_ob,
        stride_oh,
        stride_om,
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
            + b_idx * stride_ob
            + h_idx * stride_oh
            + offs_m[:, None] * stride_om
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
            + b_idx * stride_qb
            + h_idx * stride_qh
            + offs_m[:, None] * stride_qm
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
                + b_idx * stride_kb
                + h_idx * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            valid = (
                m_mask[:, None]
                & n_mask[None, :]
                & (tl.abs(offs_m[:, None] - offs_n[None, :]) <= window)
            )
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32)

        tl.store(
            dQ
            + b_idx * stride_qb
            + h_idx * stride_qh
            + offs_m[:, None] * stride_qm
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
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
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
                + b_idx * stride_qb
                + h_idx * stride_qh
                + offs_m[:, None] * stride_qm
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            lse = tl.load(Lse + bh_idx * T + offs_m, mask=m_mask, other=0.0)
            delta = tl.load(Delta + bh_idx * T + offs_m, mask=m_mask, other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            valid = (
                m_mask[:, None]
                & n_mask[None, :]
                & (tl.abs(offs_m[:, None] - offs_n[None, :]) <= window)
            )
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

        tl.store(
            dK
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :],
            dk.to(dK.dtype.element_ty),
            mask=n_mask[:, None],
        )
        tl.store(
            dV
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :],
            dv.to(dV.dtype.element_ty),
            mask=n_mask[:, None],
        )

    class _TritonBandedAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, q: Tensor, k: Tensor, v: Tensor, window: int) -> Tensor:
            q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
            B, H, T, D = q_c.shape
            out = torch.empty_like(q_c)
            lse = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)
            sm_scale = 1.0 / math.sqrt(float(D))
            block_m, block_n = 64, 64
            grid = (triton.cdiv(T, block_m), B, H)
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
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
            ctx.save_for_backward(q_c, k_c, v_c, out, lse)
            ctx.window = int(window)
            ctx.sm_scale = sm_scale
            return out

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:
            (do,) = grad_outputs
            do_c = do.contiguous()
            q_c, k_c, v_c, out, lse = ctx.saved_tensors
            B, H, T, D = q_c.shape
            delta = torch.empty((B, H, T), dtype=torch.float32, device=q_c.device)
            dq = torch.empty_like(q_c)
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)
            block_m, block_n = 64, 64
            _banded_attn_bwd_preprocess[(triton.cdiv(T, block_m), B, H)](
                out,
                do_c,
                delta,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                T,
                HEAD_DIM=D,
                BLOCK_M=block_m,
            )
            _banded_attn_bwd_dq_kernel[(triton.cdiv(T, block_m), B, H)](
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
                T,
                ctx.window,
                ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
            _banded_attn_bwd_dkdv_kernel[(triton.cdiv(T, block_n), B, H)](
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
                T,
                ctx.window,
                ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
            return dq, dk, dv, None

    @triton.jit  # type: ignore[untyped-decorator]
    def _varlen_attn_fwd_kernel(  # type: ignore[no-untyped-def]
        Q,
        K,
        V,
        Out,
        Lse,
        ValidQ,
        ValidK,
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
        has_valid_q: tl.constexpr,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        m_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        valid_k = tl.load(ValidK + b_idx)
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
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            valid = m_mask[:, None] & n_mask[None, :]
            qk = tl.where(valid, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(valid, tl.exp(qk - m_ij[:, None]), 0.0)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_ij))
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
        lse_val = tl.where(m_mask, m_i + tl.log(tl.maximum(l_i, 1e-20)), 0.0)
        tl.store(
            Lse + (b_idx * tl.num_programs(2) + h_idx) * Q_LEN + offs_m,
            lse_val,
            mask=out_store_mask,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _varlen_attn_bwd_dq_kernel(  # type: ignore[no-untyped-def]
        Q,
        K,
        V,
        dO,
        Lse,
        Delta,
        dQ,
        ValidQ,
        ValidK,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        Q_LEN,
        has_valid_q: tl.constexpr,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        m_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        bh_idx = b_idx * tl.num_programs(2) + h_idx
        valid_k = tl.load(ValidK + b_idx)
        valid_q = tl.load(ValidQ + b_idx) if has_valid_q else Q_LEN
        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        out_store_mask = offs_m < Q_LEN
        if m_block * BLOCK_M >= valid_q or valid_k <= 0:
            zeros_dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=dQ.dtype.element_ty)
            tl.store(
                dQ
                + b_idx * stride_qb
                + h_idx * stride_qh
                + offs_m[:, None] * stride_qm
                + offs_d[None, :],
                zeros_dq,
                mask=out_store_mask[:, None],
            )
            return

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
            + b_idx * stride_qb
            + h_idx * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        lse = tl.load(Lse + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
        delta = tl.load(Delta + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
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
                + b_idx * stride_kb
                + h_idx * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            valid = m_mask[:, None] & n_mask[None, :]
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32)
        dq = tl.where(m_mask[:, None], dq, 0.0)
        tl.store(
            dQ
            + b_idx * stride_qb
            + h_idx * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :],
            dq.to(dQ.dtype.element_ty),
            mask=out_store_mask[:, None],
        )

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
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        Q_LEN,
        K_LEN,
        has_valid_q: tl.constexpr,
        sm_scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        n_block = tl.program_id(0)
        b_idx = tl.program_id(1)
        h_idx = tl.program_id(2)
        bh_idx = b_idx * tl.num_programs(2) + h_idx
        valid_k = tl.load(ValidK + b_idx)
        valid_q = tl.load(ValidQ + b_idx) if has_valid_q else Q_LEN
        offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        out_store_mask = offs_n < K_LEN
        if n_block * BLOCK_N >= valid_k or valid_q <= 0:
            zeros_dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=dK.dtype.element_ty)
            zeros_dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=dV.dtype.element_ty)
            tl.store(
                dK
                + b_idx * stride_kb
                + h_idx * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :],
                zeros_dk,
                mask=out_store_mask[:, None],
            )
            tl.store(
                dV
                + b_idx * stride_kb
                + h_idx * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :],
                zeros_dv,
                mask=out_store_mask[:, None],
            )
            return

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
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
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
                + b_idx * stride_qb
                + h_idx * stride_qh
                + offs_m[:, None] * stride_qm
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            lse = tl.load(Lse + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
            delta = tl.load(Delta + bh_idx * Q_LEN + offs_m, mask=m_mask, other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            valid = m_mask[:, None] & n_mask[None, :]
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None]) * sm_scale
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

        dk = tl.where(n_mask[:, None], dk, 0.0)
        dv = tl.where(n_mask[:, None], dv, 0.0)
        tl.store(
            dK
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :],
            dk.to(dK.dtype.element_ty),
            mask=out_store_mask[:, None],
        )
        tl.store(
            dV
            + b_idx * stride_kb
            + h_idx * stride_kh
            + offs_n[:, None] * stride_kn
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
            valid_k_lens: Tensor,
            valid_q_lens: Tensor | None,
        ) -> Tensor:
            q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
            B, H, Q_LEN, D = q_c.shape
            K_LEN = int(k_c.shape[2])
            vk = valid_k_lens.to(dtype=torch.int32, device=q_c.device).contiguous()
            has_vq = valid_q_lens is not None
            vq = (
                valid_q_lens.to(dtype=torch.int32, device=q_c.device).contiguous()
                if valid_q_lens is not None
                else vk
            )
            out = torch.empty_like(q_c)
            lse = torch.empty((B, H, Q_LEN), dtype=torch.float32, device=q_c.device)
            sm_scale = 1.0 / math.sqrt(float(D))
            block_m, block_n = 64, 64
            _varlen_attn_fwd_kernel[(triton.cdiv(Q_LEN, block_m), B, H)](
                q_c,
                k_c,
                v_c,
                out,
                lse,
                vq,
                vk,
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
                has_valid_q=has_vq,
                sm_scale=sm_scale,
                HEAD_DIM=D,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
            ctx.save_for_backward(q_c, k_c, v_c, out, lse, vq, vk)
            ctx.has_vq = has_vq
            ctx.sm_scale = sm_scale
            return out

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, Tensor, None, None]:
            (do,) = grad_outputs
            do_c = do.contiguous()
            q_c, k_c, v_c, out, lse, vq, vk = ctx.saved_tensors
            B, H, Q_LEN, D = q_c.shape
            K_LEN = int(k_c.shape[2])
            delta = torch.empty((B, H, Q_LEN), dtype=torch.float32, device=q_c.device)
            dq = torch.empty_like(q_c)
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)
            block_m, block_n = 64, 64
            _banded_attn_bwd_preprocess[(triton.cdiv(Q_LEN, block_m), B, H)](
                out,
                do_c,
                delta,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                Q_LEN,
                HEAD_DIM=D,
                BLOCK_M=block_m,
            )
            _varlen_attn_bwd_dq_kernel[(triton.cdiv(Q_LEN, block_m), B, H)](
                q_c,
                k_c,
                v_c,
                do_c,
                lse,
                delta,
                dq,
                vq,
                vk,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                Q_LEN,
                has_valid_q=ctx.has_vq,
                sm_scale=ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
            _varlen_attn_bwd_dkdv_kernel[(triton.cdiv(K_LEN, block_n), B, H)](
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
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                Q_LEN,
                K_LEN,
                has_valid_q=ctx.has_vq,
                sm_scale=ctx.sm_scale,
                HEAD_DIM=D,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
            return dq, dk, dv, None, None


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
    valid_k_lens: Tensor,
    valid_q_lens: Tensor | None = None,
    dropout_p: float = 0.0,
    use_triton: bool = True,
) -> Tensor:
    """变长 Prefix 掩码注意力（消除 `(B, 1, Q, K)` 4D 扩张与全 `-inf` 同步）。"""
    batch_size, _, q_len, head_dim = q.shape
    k_len = int(k.shape[2])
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
            q, k, v, valid_k_lens, valid_q_lens
        )
        return out

    pos_k = torch.arange(k_len, device=k.device, dtype=torch.int32).unsqueeze(0)
    vk = valid_k_lens.to(device=k.device, dtype=torch.int32).reshape(batch_size, 1)
    # 至少放行第 0 列，避免 valid_k == 0 行在 softmax 产生 NaN，随后用零同步张量乘法清零
    keep_k = pos_k < vk.clamp_min(1)
    sdpa_mask = keep_k.reshape(batch_size, 1, 1, k_len)
    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=sdpa_mask,
        dropout_p=float(dropout_p),
        is_causal=False,
    )
    active_k = (vk > 0).reshape(batch_size, 1, 1, 1).to(dtype=out.dtype)
    if valid_q_lens is not None:
        pos_q = torch.arange(q_len, device=q.device, dtype=torch.int32).unsqueeze(0)
        vq = valid_q_lens.to(device=q.device, dtype=torch.int32).reshape(batch_size, 1)
        active_q = (pos_q < vq).reshape(batch_size, 1, q_len, 1).to(dtype=out.dtype)
        return out * active_k * active_q
    return out * active_k
