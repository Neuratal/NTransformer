# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton RMSNorm and Fused-Add-RMSNorm kernels (forward + backward)."""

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

_MAX_FUSED_D = 16384


if _HAS_TRITON:
    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr, W_ptr, Y_ptr, RSTD_ptr,
        stride_x_row, stride_y_row,
        N, D, eps,
        HAS_WEIGHT: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        if SAVE_RSTD:
            tl.store(RSTD_ptr + row, rstd)
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = x * rstd * w
        else:
            y = x * rstd
        tl.store(Y_ptr + row * stride_y_row + cols, y, mask=mask)

    @triton.jit
    def _fused_add_rmsnorm_fwd_kernel(
        X_ptr, RES_ptr, W_ptr, Y_ptr, H_ptr, RSTD_ptr,
        stride_row,
        N, D, eps,
        SAVE_RSTD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RES_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(H_ptr + row * stride_row + cols, h, mask=mask)
        mean_sq = tl.sum(h * h, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        if SAVE_RSTD:
            tl.store(RSTD_ptr + row, rstd)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = h * rstd * w
        tl.store(Y_ptr + row * stride_row + cols, y, mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, RSTD_ptr, GH_ptr, DX_ptr, PARTIAL_DW_ptr,
        stride_dy_row, stride_x_row, stride_gh_row, stride_dx_row,
        N, D,
        GROUP_SIZE: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        HAS_GRAD_H: tl.constexpr,
        EVEN_D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        if EVEN_D:
            w = tl.load(W_ptr + cols).to(tl.float32)
        else:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for row in range(pid, N, GROUP_SIZE):
            if EVEN_D:
                dy = tl.load(DY_ptr + row * stride_dy_row + cols).to(tl.float32)
                x = tl.load(X_ptr + row * stride_x_row + cols).to(tl.float32)
            else:
                dy = tl.load(DY_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row)
            x_hat = x * rstd
            wdy = dy * w
            c1 = tl.sum(wdy * x_hat, axis=0) / D
            dx = (wdy - x_hat * c1) * rstd
            if HAS_GRAD_H:
                if EVEN_D:
                    dx += tl.load(GH_ptr + row * stride_gh_row + cols).to(tl.float32)
                else:
                    dx += tl.load(GH_ptr + row * stride_gh_row + cols, mask=mask, other=0.0).to(tl.float32)
            if EVEN_D:
                tl.store(DX_ptr + row * stride_dx_row + cols, dx)
            else:
                tl.store(DX_ptr + row * stride_dx_row + cols, dx, mask=mask)
            if COMPUTE_DW:
                dw_acc += dy * x_hat

        if COMPUTE_DW:
            if EVEN_D:
                tl.store(PARTIAL_DW_ptr + pid * D + cols, dw_acc)
            else:
                tl.store(PARTIAL_DW_ptr + pid * D + cols, dw_acc, mask=mask)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        N = x_2d.size(0)
        y = torch.empty_like(x_2d)
        rstd = torch.empty(N, device=x.device, dtype=torch.float32)

        if N > 0:
            BLOCK_D = triton.next_power_of_2(D)
            num_warps = 4 if BLOCK_D <= 1024 else (8 if BLOCK_D <= 4096 else 16)
            _rmsnorm_fwd_kernel[(N,)](
                x_2d, weight, y, rstd,
                x_2d.stride(0), y.stride(0),
                N, D, float(eps),
                HAS_WEIGHT=True,
                SAVE_RSTD=True,
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        N, D = x_2d.shape
        dy_2d = grad_output.contiguous().view(-1, D)
        dx = torch.empty_like(x_2d)
        compute_dw = ctx.needs_input_grad[1]
        if N > 0:
            BLOCK_D = triton.next_power_of_2(D)
            group_size = min(N, 128 if D >= 640 else 256)
            num_warps = 2 if BLOCK_D <= 512 else (4 if BLOCK_D <= 1024 else (8 if BLOCK_D <= 4096 else 16))
            partial_dw = (
                torch.empty((group_size, D), device=x_2d.device, dtype=torch.float32)
                if compute_dw
                else x_2d.new_empty((1,), dtype=torch.float32)
            )
            _rmsnorm_bwd_kernel[(group_size,)](
                dy_2d, x_2d, weight, rstd, dy_2d, dx, partial_dw,
                dy_2d.stride(0), x_2d.stride(0), dy_2d.stride(0), dx.stride(0),
                N, D,
                GROUP_SIZE=group_size,
                COMPUTE_DW=compute_dw,
                HAS_GRAD_H=False,
                EVEN_D=(D == BLOCK_D),
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype) if compute_dw else None
        else:
            dw = torch.zeros_like(weight) if compute_dw else None
        return dx.view(ctx.orig_shape) if ctx.needs_input_grad[0] else None, dw, None


class _TritonFusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        res_2d = residual.contiguous().view(-1, D)
        N = x_2d.size(0)
        y = torch.empty_like(x_2d)
        h = torch.empty_like(x_2d)
        rstd = torch.empty(N, device=x.device, dtype=torch.float32)
        if N > 0:
            BLOCK_D = triton.next_power_of_2(D)
            num_warps = 4 if BLOCK_D <= 1024 else (8 if BLOCK_D <= 4096 else 16)
            _fused_add_rmsnorm_fwd_kernel[(N,)](
                x_2d, res_2d, weight, y, h, rstd,
                x_2d.stride(0),
                N, D, float(eps),
                SAVE_RSTD=True,
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
            )
        ctx.save_for_backward(h, weight, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape), h.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor, grad_h: torch.Tensor | None):
        h_2d, weight, rstd = ctx.saved_tensors
        N, D = h_2d.shape
        dy_2d = grad_y.contiguous().view(-1, D)
        dx = torch.empty_like(h_2d)
        compute_dw = ctx.needs_input_grad[2]
        has_grad_h = grad_h is not None
        if has_grad_h:
            gh_2d = grad_h.reshape(-1, D) if grad_h.is_contiguous() else grad_h.contiguous().view(-1, D)
        else:
            gh_2d = dy_2d
        if N > 0:
            BLOCK_D = triton.next_power_of_2(D)
            group_size = min(N, 128 if D >= 640 else 256)
            num_warps = 2 if BLOCK_D <= 512 else (4 if BLOCK_D <= 1024 else (8 if BLOCK_D <= 4096 else 16))
            partial_dw = (
                torch.empty((group_size, D), device=h_2d.device, dtype=torch.float32)
                if compute_dw
                else h_2d.new_empty((1,), dtype=torch.float32)
            )
            _rmsnorm_bwd_kernel[(group_size,)](
                dy_2d, h_2d, weight, rstd, gh_2d, dx, partial_dw,
                dy_2d.stride(0), h_2d.stride(0), gh_2d.stride(0), dx.stride(0),
                N, D,
                GROUP_SIZE=group_size,
                COMPUTE_DW=compute_dw,
                HAS_GRAD_H=has_grad_h,
                EVEN_D=(D == BLOCK_D),
                BLOCK_D=BLOCK_D,
                num_warps=num_warps,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype) if compute_dw else None
        else:
            dw = torch.zeros_like(weight) if compute_dw else None
        dh = dx.view(ctx.orig_shape)
        return (
            dh if ctx.needs_input_grad[0] else None,
            dh if ctx.needs_input_grad[1] else None,
            dw,
            None,
        )


def _rmsnorm_fwd_infer(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.reshape(-1, D) if x.is_contiguous() else x.contiguous().view(-1, D)
    N = x_2d.size(0)
    y = torch.empty_like(x_2d)
    if N > 0:
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 4 if BLOCK_D <= 1024 else (8 if BLOCK_D <= 4096 else 16)
        _rmsnorm_fwd_kernel[(N,)](
            x_2d, weight, y, y,
            x_2d.stride(0), y.stride(0),
            N, D, float(eps),
            HAS_WEIGHT=True,
            SAVE_RSTD=False,
            BLOCK_D=BLOCK_D,
            num_warps=num_warps,
        )
    return y.view(orig_shape)


def _fused_add_rmsnorm_fwd_infer(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.reshape(-1, D) if x.is_contiguous() else x.contiguous().view(-1, D)
    res_2d = residual.reshape(-1, D) if residual.is_contiguous() else residual.contiguous().view(-1, D)
    N = x_2d.size(0)
    y = torch.empty_like(x_2d)
    h = torch.empty_like(x_2d)
    if N > 0:
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 4 if BLOCK_D <= 1024 else (8 if BLOCK_D <= 4096 else 16)
        _fused_add_rmsnorm_fwd_kernel[(N,)](
            x_2d, res_2d, weight, y, h, y,
            x_2d.stride(0),
            N, D, float(eps),
            SAVE_RSTD=False,
            BLOCK_D=BLOCK_D,
            num_warps=num_warps,
        )
    return y.view(orig_shape), h.view(orig_shape)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Fused RMSNorm via Triton on CUDA, falling back cleanly to PyTorch on CPU."""
    D = x.size(-1)
    if _HAS_TRITON and x.is_cuda and weight.is_cuda and 1 <= D <= _MAX_FUSED_D:
        if not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)):
            return _rmsnorm_fwd_infer(x, weight, eps)
        return _TritonRMSNormFn.apply(x, weight, eps)
    dtype = x.dtype
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(dtype)


def triton_fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``h = x + residual; y = rmsnorm(h, weight, eps)`` returning ``(y, h)``."""
    D = x.size(-1)
    if (
        _HAS_TRITON
        and x.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and x.dtype == residual.dtype
        and 1 <= D <= _MAX_FUSED_D
    ):
        if not (torch.is_grad_enabled() and (x.requires_grad or residual.requires_grad or weight.requires_grad)):
            return _fused_add_rmsnorm_fwd_infer(x, residual, weight, eps)
        return _TritonFusedAddRMSNormFn.apply(x, residual, weight, eps)
    h = x + residual
    return triton_rmsnorm(h, weight, eps), h
