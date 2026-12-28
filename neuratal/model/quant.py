# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Weight-only W8A16 per-channel symmetric INT8 quantization for inference.

Reduces model weight VRAM by ~48% vs BF16/FP16 while preserving high accuracy
and avoiding full dequantized weight materialization via a fused Triton W8A16
kernel on CUDA (with clean PyTorch fallback on CPU).
"""

from __future__ import annotations

import copy
from typing import Optional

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
    def _w8a16_gemv_kernel(
        X_ptr, W_ptr, S_ptr, B_ptr, Y_ptr,
        M, N, K,
        stride_xm, stride_wn, stride_ym,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m >= M:
            return
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row = X_ptr + pid_m * stride_xm
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_vec = tl.load(
                x_row + k_offs, mask=k_mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            w_tile = tl.load(
                W_ptr + n_offs[:, None] * stride_wn + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc += tl.sum(w_tile * x_vec[None, :], axis=1)

        scales = tl.load(S_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
        out = acc * scales
        if HAS_BIAS:
            out += tl.load(B_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(Y_ptr + pid_m * stride_ym + n_offs, out.to(Y_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _w8a16_matmul_kernel(
        X_ptr, W_ptr, S_ptr, B_ptr, Y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        HAS_BIAS: tl.constexpr,
        IS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            a = tl.load(
                X_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            # Load [BLOCK_N, BLOCK_K] coalesced along contiguous K dimension, then transpose
            b_nk = tl.load(
                W_ptr + n_offs[:, None] * stride_wn + k_offs[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(a.dtype)
            if IS_FP32:
                acc += tl.dot(a, tl.trans(b_nk), input_precision="ieee")
            else:
                acc += tl.dot(a, tl.trans(b_nk), out_dtype=tl.float32)

        scales = tl.load(S_ptr + n_offs, mask=n_mask, other=1.0).to(tl.float32)
        out = acc * scales[None, :]
        if HAS_BIAS:
            bias = tl.load(B_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
            out += bias[None, :]
        tl.store(
            Y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :] * stride_yn,
            out.to(Y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def triton_w8a16_linear(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``x @ (weight_int8 * weight_scale).T + bias`` without full dequant materialization."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight_int8.size(0)
    x_2d = x.reshape(-1, K) if x.is_contiguous() else x.contiguous().view(-1, K)
    M = x_2d.size(0)

    if _HAS_TRITON and x.is_cuda and weight_int8.is_cuda and M > 0 and N > 0 and K > 0:
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        has_bias = bias is not None
        bias_t = bias if has_bias else weight_scale
        if M <= 8:
            if M == 1 and K >= 256 and N >= 128:
                BLOCK_N = 4
                BLOCK_K = 256
                nw = 2
            else:
                BLOCK_N = 8 if N <= 1024 else 16
                BLOCK_K = 128 if K >= 128 else 64
                nw = 4
            grid = (M, triton.cdiv(N, BLOCK_N))
            _w8a16_gemv_kernel[grid](
                x_2d, weight_int8, weight_scale, bias_t, out,
                M, N, K,
                x_2d.stride(0), weight_int8.stride(0), out.stride(0),
                HAS_BIAS=has_bias,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                num_warps=nw,
            )
        else:
            BLOCK_M = 64 if M >= 32 else 16
            BLOCK_N = 64
            BLOCK_K = 64 if K >= 64 else 32
            is_fp32 = x.dtype == torch.float32
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _w8a16_matmul_kernel[grid](
                x_2d, weight_int8, weight_scale, bias_t, out,
                M, N, K,
                x_2d.stride(0), x_2d.stride(1),
                weight_int8.stride(0), weight_int8.stride(1),
                out.stride(0), out.stride(1),
                HAS_BIAS=has_bias,
                IS_FP32=is_fp32,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                num_warps=4,
                num_stages=3 if M >= 32 else 2,
            )
        return out.view(*orig_shape[:-1], N)

    w_deq = weight_int8.to(x.dtype) * weight_scale.to(x.dtype).unsqueeze(-1)
    return F.linear(x, w_deq, bias)


class Int8Linear(nn.Module):
    """Per-output-channel symmetric W8A16 quantized linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "weight_int8",
            torch.zeros((out_features, in_features), dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((out_features,), dtype=dtype),
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=dtype))
        else:
            self.register_buffer("bias", None)

    @property
    def weight(self) -> torch.Tensor:
        """Read-only dequantized view for callers inspecting ``layer.weight``."""
        return self.weight_int8.to(self.weight_scale.dtype) * self.weight_scale.unsqueeze(-1)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, scale_dtype: Optional[torch.dtype] = None) -> "Int8Linear":
        w = linear.weight.data
        s_dtype = scale_dtype if scale_dtype is not None else w.dtype
        q_mod = cls(
            linear.in_features,
            linear.out_features,
            has_bias=(linear.bias is not None),
            dtype=s_dtype,
        ).to(device=w.device)
        scale = (w.float().abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        w_q = torch.clamp(torch.round(w.float() / scale.unsqueeze(-1)), -127, 127).to(torch.int8)
        q_mod.weight_int8.copy_(w_q)
        q_mod.weight_scale.copy_(scale.to(s_dtype))
        if linear.bias is not None:
            q_mod.bias.copy_(linear.bias.data.to(s_dtype))
        return q_mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_w8a16_linear(x, self.weight_int8, self.weight_scale, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bits=8, bias={self.bias is not None}"


def _replace_linears_int8(module: nn.Module, *, skip_names: tuple[str, ...]) -> None:
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8Linear.from_linear(child))
        else:
            _replace_linears_int8(child, skip_names=skip_names)


@torch.no_grad()
def quantize_model_int8(
    model,
    *,
    inplace: bool = False,
    quantize_projections: bool = True,
):
    """Quantize linear layers in ``model`` to W8A16 per-channel INT8.

    Keeps the tied ``token_embedding`` matrix intact so weight tying remains exact,
    while cutting block & projection linear weight VRAM by ~48%.
    """
    target = model if inplace else copy.deepcopy(model)
    skip = () if quantize_projections else ("in_proj", "out_proj", "router")
    _replace_linears_int8(target, skip_names=skip)
    return target
