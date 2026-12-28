# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton residual causal depthwise 1D convolution (Canon Layers).

Implements the Canon layer formulation from Allen-Zhu, *Physics of Language
Models: Part 4.1 & 4.2* (2025-2026):

    canon(h_t) = h_t + sum_{k=0}^{W-1} w_k * h_{t-k}

with zero-padding at sequence boundaries (or rolling ``cache_prev`` state
``[B, W-1, C]`` during cached autoregressive decoding). Zero-initializing ``w``
makes the layer an exact identity at step 0 with immediately active gradients.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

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
    def _canon_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        B,
        T,
        C,
        stride_xb,
        stride_xt,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_yb,
        stride_yt,
        stride_yc,
        W_SIZE: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)

        offs_t = pid_t * BT + tl.arange(0, BT)
        offs_c = pid_c * BC + tl.arange(0, BC)
        mask_c = offs_c < C
        mask_t = offs_t < T

        x_base = X_ptr + pid_b * stride_xb
        y_base = Y_ptr + pid_b * stride_yb

        x0 = tl.load(
            x_base + offs_t[:, None] * stride_xt + offs_c[None, :] * stride_xc,
            mask=mask_t[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        acc = x0 * (1.0 + w0[None, :])

        for k in tl.static_range(1, W_SIZE):
            tk = offs_t - k
            mk = (tk >= 0) & mask_t
            xk = tl.load(
                x_base + tk[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                mask=mk[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            wk = tl.load(W_ptr + offs_c * stride_wc + k * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
            acc += xk * wk[None, :]

        tl.store(
            y_base + offs_t[:, None] * stride_yt + offs_c[None, :] * stride_yc,
            acc,
            mask=mask_t[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _canon_bwd_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        DX_ptr,
        DW_ptr,
        B,
        T,
        C,
        stride_dyb,
        stride_dyt,
        stride_dyc,
        stride_xb,
        stride_xt,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_dxb,
        stride_dxt,
        stride_dxc,
        stride_dwc,
        stride_dwk,
        W_SIZE: tl.constexpr,
        BT: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)

        offs_t = pid_t * BT + tl.arange(0, BT)
        offs_c = pid_c * BC + tl.arange(0, BC)
        mask_c = offs_c < C
        mask_t = offs_t < T
        mask_tc = mask_t[:, None] & mask_c[None, :]

        dy_base = DY_ptr + pid_b * stride_dyb
        x_base = X_ptr + pid_b * stride_xb
        dx_base = DX_ptr + pid_b * stride_dxb

        dy0 = tl.load(
            dy_base + offs_t[:, None] * stride_dyt + offs_c[None, :] * stride_dyc,
            mask=mask_tc,
            other=0.0,
        ).to(tl.float32)
        x0 = tl.load(
            x_base + offs_t[:, None] * stride_xt + offs_c[None, :] * stride_xc,
            mask=mask_tc,
            other=0.0,
        ).to(tl.float32)

        w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        dx_acc = dy0 * (1.0 + w0[None, :])
        dw0 = tl.sum(dy0 * x0, axis=0)
        tl.atomic_add(DW_ptr + offs_c * stride_dwc + 0 * stride_dwk, dw0, mask=mask_c)

        for k in tl.static_range(1, W_SIZE):
            # dx contribution: dy[t + k] * w[k]
            tp = offs_t + k
            mp = (tp < T) & mask_t
            dyp = tl.load(
                dy_base + tp[:, None] * stride_dyt + offs_c[None, :] * stride_dyc,
                mask=mp[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            wk = tl.load(W_ptr + offs_c * stride_wc + k * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
            dx_acc += dyp * wk[None, :]

            # dw contribution: sum_t dy[t] * x[t - k]
            tm = offs_t - k
            mm = (tm >= 0) & mask_t
            xm = tl.load(
                x_base + tm[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                mask=mm[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            dwk = tl.sum(dy0 * xm, axis=0)
            tl.atomic_add(DW_ptr + offs_c * stride_dwc + k * stride_dwk, dwk, mask=mask_c)

        tl.store(
            dx_base + offs_t[:, None] * stride_dxt + offs_c[None, :] * stride_dxc,
            dx_acc,
            mask=mask_tc,
        )


def _canon_ref(x: torch.Tensor, w: torch.Tensor, prev: torch.Tensor | None = None) -> torch.Tensor:
    """Reference residual causal depthwise 1D conv on ``[B, T, C]``, weight ``[C, W]``."""
    B, T, C = x.shape
    W = w.size(1)
    x_f = x.float()
    w_f = w.float()
    if prev is not None:
        cat = torch.cat([prev.float(), x_f], dim=1)
        out = x_f.clone()
        for k in range(W):
            out = out + cat[:, W - 1 - k : W - 1 - k + T, :] * w_f[:, k].view(1, 1, C)
        return out.to(x.dtype)
    xt = x_f.transpose(1, 2)
    xt_pad = F.pad(xt, (W - 1, 0))
    # w[:, k] multiplies x[t - k], so reverse tap order for conv1d cross-correlation.
    w_conv = w_f.flip(dims=(1,)).unsqueeze(1)
    y = F.conv1d(xt_pad, w_conv, groups=C).transpose(1, 2)
    return (x_f + y).to(x.dtype)


class _TritonCanonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = w.contiguous()
        B, T, C = x_c.shape
        W = w_c.size(1)
        y = torch.empty_like(x_c)
        BT = 32 if T <= 1024 else 64
        BC = 64 if C >= 64 else 32
        grid = (B, triton.cdiv(T, BT), triton.cdiv(C, BC))
        _canon_fwd_kernel[grid](
            x_c, w_c, y,
            B, T, C,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            w_c.stride(0), w_c.stride(1),
            y.stride(0), y.stride(1), y.stride(2),
            W_SIZE=W, BT=BT, BC=BC,
            num_warps=4,
        )
        ctx.save_for_backward(x_c, w_c)
        ctx.meta = (BT, BC, W)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        BT, BC, W = ctx.meta
        dy_c = dy.contiguous()
        B, T, C = x_c.shape
        dx = torch.empty_like(x_c)
        dw = torch.zeros((C, W), device=w_c.device, dtype=torch.float32)
        grid = (B, triton.cdiv(T, BT), triton.cdiv(C, BC))
        _canon_bwd_kernel[grid](
            dy_c, x_c, w_c, dx, dw,
            B, T, C,
            dy_c.stride(0), dy_c.stride(1), dy_c.stride(2),
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            w_c.stride(0), w_c.stride(1),
            dx.stride(0), dx.stride(1), dx.stride(2),
            dw.stride(0), dw.stride(1),
            W_SIZE=W, BT=BT, BC=BC,
            num_warps=4,
        )
        return dx, dw.to(w_c.dtype)


def triton_canon(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Apply fused residual causal depthwise 1D conv when Triton CUDA path applies."""
    if (
        _HAS_TRITON
        and x.is_cuda
        and w.is_cuda
        and x.dim() == 3
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= w.size(1) <= 8
        and x.size(1) >= 1
    ):
        return _TritonCanonFn.apply(x, w)
    return _canon_ref(x, w)


class CanonLayer(nn.Module):
    """Residual causal depthwise 1D conv (``canon(h) = h + sum_k w_k * h_{t-k}``).

    Zero-initialized weights preserve exact identity behavior at step 0 while
    receiving non-zero gradients from the very first backward pass. Supports
    incremental decoding via a tiny rolling ``[B, W-1, C]`` state stored on
    ``past_key_values._canon_states`` when present.
    """

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if kernel_size < 2:
            raise ValueError(f"canon kernel_size must be >= 2, got {kernel_size}")
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.weight = nn.Parameter(torch.zeros(self.channels, self.kernel_size))

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_key_values=None,
        cache_key: tuple[int, str] | None = None,
    ) -> torch.Tensor:
        if past_key_values is not None and cache_key is not None and hasattr(past_key_values, "_canon_states"):
            w_prev = self.kernel_size - 1
            prev = past_key_values._canon_states.get(cache_key)
            if prev is not None and (prev.size(0) != x.size(0) or prev.device != x.device):
                prev = None
            out = _canon_ref(x, self.weight, prev=prev)
            if prev is None:
                padded = torch.cat(
                    [torch.zeros(x.size(0), w_prev, x.size(2), device=x.device, dtype=x.dtype), x.detach()],
                    dim=1,
                )
            else:
                padded = torch.cat([prev, x.detach()], dim=1)
            past_key_values._canon_states[cache_key] = padded[:, -w_prev:, :].contiguous()
            return out
        return triton_canon(x, self.weight)

    def extra_repr(self) -> str:
        return f"channels={self.channels}, kernel_size={self.kernel_size}"
