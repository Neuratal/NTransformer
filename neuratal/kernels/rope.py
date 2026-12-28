# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton RoPE kernel (rotate-half layout, vectorized BT=16, contiguous output, fwd + bwd)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_MAX_HALF_D = 1024


if _HAS_TRITON:
    @triton.jit
    def _rope_vec_kernel(
        X_ptr,
        COS_ptr,
        SIN_ptr,
        Y_ptr,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_yb,
        stride_yh,
        stride_yt,
        stride_ct,
        stride_st,
        B,
        H,
        T,
        HEAD_DIM: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        BWD_SIGN: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BT + tl.arange(0, BT)
        mask_t = offs_t < T
        offs_d = tl.arange(0, BLOCK_HALF)
        mask_d = offs_d < HALF_ROT
        mask = mask_t[:, None] & mask_d[None, :]

        x_base = X_ptr + b * stride_xb + h * stride_xh + offs_t[:, None] * stride_xt
        y_base = Y_ptr + b * stride_yb + h * stride_yh + offs_t[:, None] * stride_yt
        c_base = COS_ptr + offs_t[:, None] * stride_ct
        s_base = SIN_ptr + offs_t[:, None] * stride_st

        x1 = tl.load(x_base + offs_d[None, :], mask=mask, other=0.0)
        x2 = tl.load(x_base + HALF_ROT + offs_d[None, :], mask=mask, other=0.0)
        c = tl.load(c_base + offs_d[None, :], mask=mask, other=1.0).to(x1.dtype)
        s = tl.load(s_base + offs_d[None, :], mask=mask, other=0.0).to(x1.dtype)

        if BWD_SIGN == 1:
            y1 = x1 * c - x2 * s
            y2 = x2 * c + x1 * s
        else:
            y1 = x1 * c + x2 * s
            y2 = x2 * c - x1 * s

        tl.store(y_base + offs_d[None, :], y1, mask=mask)
        tl.store(y_base + HALF_ROT + offs_d[None, :], y2, mask=mask)

        if ROTARY_DIM < HEAD_DIM:
            pass_len = HEAD_DIM - ROTARY_DIM
            p_offs = tl.arange(0, BLOCK_PASS)
            p_mask = mask_t[:, None] & (p_offs[None, :] < pass_len)
            xp = tl.load(x_base + ROTARY_DIM + p_offs[None, :], mask=p_mask, other=0.0)
            tl.store(y_base + ROTARY_DIM + p_offs[None, :], xp, mask=p_mask)

    @triton.jit
    def _rope_qk_vec_kernel(
        Q_ptr,
        K_ptr,
        COS_ptr,
        SIN_ptr,
        QO_ptr,
        KO_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_qob,
        stride_qoh,
        stride_qot,
        stride_kob,
        stride_koh,
        stride_kot,
        stride_ct,
        stride_st,
        B,
        HQ,
        HK,
        T,
        HEAD_DIM: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        BWD_SIGN: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        total_q = B * HQ

        offs_t = pid_t * BT + tl.arange(0, BT)
        mask_t = offs_t < T
        offs_d = tl.arange(0, BLOCK_HALF)
        mask_d = offs_d < HALF_ROT
        mask = mask_t[:, None] & mask_d[None, :]

        c = tl.load(COS_ptr + offs_t[:, None] * stride_ct + offs_d[None, :], mask=mask, other=1.0)
        s = tl.load(SIN_ptr + offs_t[:, None] * stride_st + offs_d[None, :], mask=mask, other=0.0)

        if pid_bh < total_q:
            b = pid_bh // HQ
            h = pid_bh % HQ
            in_base = Q_ptr + b * stride_qb + h * stride_qh + offs_t[:, None] * stride_qt
            out_base = QO_ptr + b * stride_qob + h * stride_qoh + offs_t[:, None] * stride_qot
        else:
            bh_k = pid_bh - total_q
            b = bh_k // HK
            h = bh_k % HK
            in_base = K_ptr + b * stride_kb + h * stride_kh + offs_t[:, None] * stride_kt
            out_base = KO_ptr + b * stride_kob + h * stride_koh + offs_t[:, None] * stride_kot

        x1 = tl.load(in_base + offs_d[None, :], mask=mask, other=0.0)
        x2 = tl.load(in_base + HALF_ROT + offs_d[None, :], mask=mask, other=0.0)
        cf = c.to(x1.dtype)
        sf = s.to(x1.dtype)
        if BWD_SIGN == 1:
            y1 = x1 * cf - x2 * sf
            y2 = x2 * cf + x1 * sf
        else:
            y1 = x1 * cf + x2 * sf
            y2 = x2 * cf - x1 * sf
        tl.store(out_base + offs_d[None, :], y1, mask=mask)
        tl.store(out_base + HALF_ROT + offs_d[None, :], y2, mask=mask)

        if ROTARY_DIM < HEAD_DIM:
            pass_len = HEAD_DIM - ROTARY_DIM
            p_offs = tl.arange(0, BLOCK_PASS)
            p_mask = mask_t[:, None] & (p_offs[None, :] < pass_len)
            xp = tl.load(in_base + ROTARY_DIM + p_offs[None, :], mask=p_mask, other=0.0)
            tl.store(out_base + ROTARY_DIM + p_offs[None, :], xp, mask=p_mask)


def _launch_rope(
    x: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
    rotary_dim: int,
    bwd_sign: int,
) -> torch.Tensor:
    B, H, T, head_dim = x.shape
    half = rotary_dim // 2
    # Allocate contiguous [B, H, T, head_dim] directly so SDPA receives contiguous Q/K with zero copy
    y = torch.empty((B, H, T, head_dim), device=x.device, dtype=x.dtype)
    if B * H * T == 0:
        return y
    BLOCK_HALF = max(16, triton.next_power_of_2(half))
    BT = 16 if T >= 16 else max(1, triton.next_power_of_2(T))
    pass_len = head_dim - rotary_dim
    BLOCK_PASS = max(16, triton.next_power_of_2(pass_len)) if pass_len > 0 else 16
    _rope_vec_kernel[(B * H, triton.cdiv(T, BT))](
        x,
        cos_2d,
        sin_2d,
        y,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        y.stride(0),
        y.stride(1),
        y.stride(2),
        cos_2d.stride(0),
        sin_2d.stride(0),
        B,
        H,
        T,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROT=half,
        BWD_SIGN=bwd_sign,
        BT=BT,
        BLOCK_HALF=BLOCK_HALF,
        BLOCK_PASS=BLOCK_PASS,
        num_warps=4,
    )
    return y


class _TritonRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int):
        cos_2d = cos.reshape(-1, cos.size(-1)).contiguous()
        sin_2d = sin.reshape(-1, sin.size(-1)).contiguous()
        q_out, k_out = _rope_qk(q, k, cos_2d, sin_2d, rotary_dim, bwd_sign=1)
        ctx.save_for_backward(cos_2d, sin_2d)
        ctx.rotary_dim = rotary_dim
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        cos_2d, sin_2d = ctx.saved_tensors
        r = ctx.rotary_dim
        if ctx.needs_input_grad[0] and ctx.needs_input_grad[1]:
            dq, dk = _rope_qk(grad_q, grad_k, cos_2d, sin_2d, r, bwd_sign=-1)
        else:
            dq = _launch_rope(grad_q, cos_2d, sin_2d, r, bwd_sign=-1) if ctx.needs_input_grad[0] else None
            dk = _launch_rope(grad_k, cos_2d, sin_2d, r, bwd_sign=-1) if ctx.needs_input_grad[1] else None
        return dq, dk, None, None, None


def _pytorch_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    out = x_rot * cos.to(x.dtype) + rotated * sin.to(x.dtype)
    return torch.cat((out, x_pass), dim=-1) if x_pass.numel() else out


def _rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
    rotary_dim: int,
    bwd_sign: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, HQ, T, head_dim = q.shape
    HK = k.size(1)
    half = rotary_dim // 2
    q_out = torch.empty((B, HQ, T, head_dim), device=q.device, dtype=q.dtype)
    k_out = torch.empty((B, HK, T, head_dim), device=k.device, dtype=k.dtype)
    if B * T == 0 or (HQ == 0 and HK == 0):
        return q_out, k_out
    BLOCK_HALF = max(16, triton.next_power_of_2(half))
    BT = 16 if T >= 16 else max(1, triton.next_power_of_2(T))
    pass_len = head_dim - rotary_dim
    BLOCK_PASS = max(16, triton.next_power_of_2(pass_len)) if pass_len > 0 else 16
    _rope_qk_vec_kernel[(B * (HQ + HK), triton.cdiv(T, BT))](
        q, k, cos_2d, sin_2d, q_out, k_out,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        q_out.stride(0), q_out.stride(1), q_out.stride(2),
        k_out.stride(0), k_out.stride(1), k_out.stride(2),
        cos_2d.stride(0), sin_2d.stride(0),
        B, HQ, HK, T,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROT=half,
        BWD_SIGN=bwd_sign,
        BT=BT,
        BLOCK_HALF=BLOCK_HALF,
        BLOCK_PASS=BLOCK_PASS,
        num_warps=4,
    )
    return q_out, k_out


def triton_apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotate-half RoPE to ``q`` and ``k`` using fused vectorized Triton kernels on CUDA."""
    half = rotary_dim // 2
    if (
        _HAS_TRITON
        and q.is_cuda
        and k.is_cuda
        and cos.is_cuda
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and 1 <= half <= _MAX_HALF_D
    ):
        if not (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)):
            cos_2d = cos.reshape(-1, cos.size(-1))
            sin_2d = sin.reshape(-1, sin.size(-1))
            if cos_2d.stride(-1) != 1:
                cos_2d = cos_2d.contiguous()
            if sin_2d.stride(-1) != 1:
                sin_2d = sin_2d.contiguous()
            return _rope_qk(q, k, cos_2d, sin_2d, rotary_dim, bwd_sign=1)
        return _TritonRoPEFn.apply(q, k, cos, sin, rotary_dim)
    return (
        _pytorch_rope_single(q, cos, sin, rotary_dim),
        _pytorch_rope_single(k, cos, sin, rotary_dim),
    )
