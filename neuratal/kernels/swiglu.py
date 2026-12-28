# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton SwiGLU activation kernel (forward + backward)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _swiglu_fwd_kernel(
        GU_ptr, OUT_ptr,
        stride_gu_row, stride_out_row,
        N, I,
        BLOCK_M: tl.constexpr,
        BLOCK_I: tl.constexpr,
        EVEN_I: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_m = rows[:, None] < N
        base_gu = GU_ptr + rows[:, None] * stride_gu_row + cols[None, :]
        if EVEN_I:
            gate = tl.load(base_gu, mask=mask_m, other=0.0).to(tl.float32)
            up = tl.load(base_gu + I, mask=mask_m, other=0.0).to(tl.float32)
            out = (gate * tl.sigmoid(gate)) * up
            tl.store(OUT_ptr + rows[:, None] * stride_out_row + cols[None, :], out, mask=mask_m)
        else:
            mask = mask_m & (cols[None, :] < I)
            gate = tl.load(base_gu, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base_gu + I, mask=mask, other=0.0).to(tl.float32)
            out = (gate * tl.sigmoid(gate)) * up
            tl.store(OUT_ptr + rows[:, None] * stride_out_row + cols[None, :], out, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        DY_ptr, GU_ptr, DGU_ptr,
        stride_dy_row, stride_gu_row, stride_dgu_row,
        N, I,
        BLOCK_M: tl.constexpr,
        BLOCK_I: tl.constexpr,
        EVEN_I: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_m = rows[:, None] < N
        base_gu = GU_ptr + rows[:, None] * stride_gu_row + cols[None, :]
        base_dgu = DGU_ptr + rows[:, None] * stride_dgu_row + cols[None, :]
        if EVEN_I:
            dy = tl.load(DY_ptr + rows[:, None] * stride_dy_row + cols[None, :], mask=mask_m, other=0.0).to(tl.float32)
            gate = tl.load(base_gu, mask=mask_m, other=0.0).to(tl.float32)
            up = tl.load(base_gu + I, mask=mask_m, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gate)
            silu_g = gate * sig
            d_up = dy * silu_g
            d_gate = dy * up * sig * (1.0 + gate * (1.0 - sig))
            tl.store(base_dgu, d_gate, mask=mask_m)
            tl.store(base_dgu + I, d_up, mask=mask_m)
        else:
            mask = mask_m & (cols[None, :] < I)
            dy = tl.load(DY_ptr + rows[:, None] * stride_dy_row + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gate = tl.load(base_gu, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base_gu + I, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gate)
            silu_g = gate * sig
            d_up = dy * silu_g
            d_gate = dy * up * sig * (1.0 + gate * (1.0 - sig))
            tl.store(base_dgu, d_gate, mask=mask)
            tl.store(base_dgu + I, d_up, mask=mask)


class _TritonSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape
        two_i = orig_shape[-1]
        I = two_i // 2
        gu_2d = gate_up.contiguous().view(-1, two_i)
        N = gu_2d.size(0)
        out = torch.empty((N, I), device=gate_up.device, dtype=gate_up.dtype)
        if N > 0 and I > 0:
            BLOCK_M, BLOCK_I = 8, 256
            grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(I, BLOCK_I))
            _swiglu_fwd_kernel[grid](
                gu_2d, out,
                gu_2d.stride(0), out.stride(0),
                N, I,
                BLOCK_M=BLOCK_M, BLOCK_I=BLOCK_I,
                EVEN_I=(I % BLOCK_I == 0),
                num_warps=4,
            )
        ctx.save_for_backward(gu_2d)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], I)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (gu_2d,) = ctx.saved_tensors
        N, two_i = gu_2d.shape
        I = two_i // 2
        dy_2d = grad_out.contiguous().view(-1, I)
        d_gu = torch.empty_like(gu_2d)
        if N > 0 and I > 0:
            BLOCK_M, BLOCK_I = 8, 256
            grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(I, BLOCK_I))
            _swiglu_bwd_kernel[grid](
                dy_2d, gu_2d, d_gu,
                dy_2d.stride(0), gu_2d.stride(0), d_gu.stride(0),
                N, I,
                BLOCK_M=BLOCK_M, BLOCK_I=BLOCK_I,
                EVEN_I=(I % BLOCK_I == 0),
                num_warps=4,
            )
        return d_gu.view(ctx.orig_shape)


def _swiglu_fwd_infer(gate_up: torch.Tensor) -> torch.Tensor:
    orig_shape = gate_up.shape
    two_i = orig_shape[-1]
    I = two_i // 2
    gu_2d = gate_up.reshape(-1, two_i) if gate_up.is_contiguous() else gate_up.contiguous().view(-1, two_i)
    N = gu_2d.size(0)
    out = torch.empty((N, I), device=gate_up.device, dtype=gate_up.dtype)
    if N > 0 and I > 0:
        if N == 1:
            BLOCK_M, BLOCK_I = 1, 256
        else:
            BLOCK_M, BLOCK_I = 8, 256
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(I, BLOCK_I))
        _swiglu_fwd_kernel[grid](
            gu_2d, out,
            gu_2d.stride(0), out.stride(0),
            N, I,
            BLOCK_M=BLOCK_M, BLOCK_I=BLOCK_I,
            EVEN_I=(I % BLOCK_I == 0),
            num_warps=4,
        )
    return out.view(*orig_shape[:-1], I)


def triton_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` from packed ``[..., 2*I]`` without split/intermediate buffers."""
    if _HAS_TRITON and gate_up.is_cuda and gate_up.dtype in (torch.float32, torch.bfloat16, torch.float16):
        if not (torch.is_grad_enabled() and gate_up.requires_grad):
            return _swiglu_fwd_infer(gate_up)
        return _TritonSwiGLUFn.apply(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up
