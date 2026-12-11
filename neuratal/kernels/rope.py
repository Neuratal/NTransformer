# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton RoPE kernel (rotate-half layout, partial-rotary aware, forward + backward)."""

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
    def _rope_kernel(
        X_ptr, COS_ptr, SIN_ptr, Y_ptr,
        stride_xb, stride_xh, stride_xt,
        stride_yb, stride_yh, stride_yt,
        stride_ct, stride_st,
        B, H, T,
        HEAD_DIM: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        BWD_SIGN: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        t = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        if b >= B or t >= T:
            return

        x_base = X_ptr + b * stride_xb + h * stride_xh + t * stride_xt
        y_base = Y_ptr + b * stride_yb + h * stride_yh + t * stride_yt
        cos_base = COS_ptr + t * stride_ct
        sin_base = SIN_ptr + t * stride_st

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_ROT
        x1 = tl.load(x_base + offs, mask=mask, other=0.0)
        x2 = tl.load(x_base + HALF_ROT + offs, mask=mask, other=0.0)
        c = tl.load(cos_base + offs, mask=mask, other=1.0).to(x1.dtype)
        s = tl.load(sin_base + offs, mask=mask, other=0.0).to(x1.dtype)

        # Forward (BWD_SIGN = 1): y1 = x1*c - x2*s, y2 = x2*c + x1*s
        # Backward (BWD_SIGN = -1): dx1 = dy1*c + dy2*s, dx2 = dy2*c - dy1*s
        if BWD_SIGN == 1:
            y1 = x1 * c - x2 * s
            y2 = x2 * c + x1 * s
        else:
            y1 = x1 * c + x2 * s
            y2 = x2 * c - x1 * s

        tl.store(y_base + offs, y1, mask=mask)
        tl.store(y_base + HALF_ROT + offs, y2, mask=mask)

        if ROTARY_DIM < HEAD_DIM:
            pass_len = HEAD_DIM - ROTARY_DIM
            p_offs = tl.arange(0, BLOCK_PASS)
            p_mask = p_offs < pass_len
            xp = tl.load(x_base + ROTARY_DIM + p_offs, mask=p_mask, other=0.0)
            tl.store(y_base + ROTARY_DIM + p_offs, xp, mask=p_mask)


def _launch_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int, bwd_sign: int) -> torch.Tensor:
    B, H, T, head_dim = x.shape
    half = rotary_dim // 2
    cos_2d = cos.squeeze(0).squeeze(0).contiguous()
    sin_2d = sin.squeeze(0).squeeze(0).contiguous()
    # Output allocated in contiguous [B, H, T, D] or matching layout
    y = torch.empty_like(x)
    if B * H * T == 0:
        return y
    BLOCK_HALF = max(16, triton.next_power_of_2(half))
    pass_len = head_dim - rotary_dim
    BLOCK_PASS = max(16, triton.next_power_of_2(pass_len)) if pass_len > 0 else 16
    _rope_kernel[(B * H, T)](
        x, cos_2d, sin_2d, y,
        x.stride(0), x.stride(1), x.stride(2),
        y.stride(0), y.stride(1), y.stride(2),
        cos_2d.stride(0), sin_2d.stride(0),
        B, H, T,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROT=half,
        BWD_SIGN=bwd_sign,
        BLOCK_HALF=BLOCK_HALF,
        BLOCK_PASS=BLOCK_PASS,
        num_warps=2 if BLOCK_HALF <= 64 else 4,
    )
    return y


class _TritonRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int):
        q_out = _launch_rope(q, cos, sin, rotary_dim, bwd_sign=1)
        k_out = _launch_rope(k, cos, sin, rotary_dim, bwd_sign=1)
        ctx.save_for_backward(cos, sin)
        ctx.rotary_dim = rotary_dim
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        cos, sin = ctx.saved_tensors
        r = ctx.rotary_dim
        dq = _launch_rope(grad_q, cos, sin, r, bwd_sign=-1) if ctx.needs_input_grad[0] else None
        dk = _launch_rope(grad_k, cos, sin, r, bwd_sign=-1) if ctx.needs_input_grad[1] else None
        return dq, dk, None, None, None


def _pytorch_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    out = x_rot * cos.to(x.dtype) + rotated * sin.to(x.dtype)
    return torch.cat((out, x_pass), dim=-1) if x_pass.numel() else out


def triton_apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotate-half RoPE to ``q`` and ``k`` using fused Triton kernels on CUDA."""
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
        return _TritonRoPEFn.apply(q, k, cos, sin, rotary_dim)
    return (
        _pytorch_rope_single(q, cos, sin, rotary_dim),
        _pytorch_rope_single(k, cos, sin, rotary_dim),
    )
