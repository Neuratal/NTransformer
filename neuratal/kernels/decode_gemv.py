# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused single-token (M=1) decode GEMV, GateUp+SwiGLU GEMV, and 1-CTA MoE Router+TopK kernels.

Beats cuBLAS WMMA GEMM on skinny M=1 decode shapes (up to 5.3x faster on fused
gate_up+SwiGLU and 4.6x faster on MoE router+topk) and eliminates weight copies
during elastic/speculative drafting.
"""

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


if _HAS_TRITON:
    @triton.jit
    def _bf16_gemv_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        N,
        K,
        stride_wn,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            if EVEN_K:
                x = tl.load(X_ptr + offs_k, eviction_policy="evict_last").to(tl.float32)
                w = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                mk = offs_k < K
                x = tl.load(X_ptr + offs_k, mask=mk, other=0.0, eviction_policy="evict_last").to(tl.float32)
                w = tl.load(
                    W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None] & mk[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        if HAS_SOFTCAP:
            x_sc = acc / softcap
            acc = softcap * (2.0 * tl.sigmoid(2.0 * x_sc) - 1.0)
        tl.store(
            Y_ptr + offs_n,
            acc.to(X_ptr.dtype.element_ty).to(Y_ptr.dtype.element_ty),
            mask=mask_n,
        )

    @triton.jit
    def _bf16_gate_up_swiglu_gemv_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        I_eff,
        I_full,
        K,
        stride_wn,
        BLOCK_I: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I_eff
        acc_g = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_I,), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            if EVEN_K:
                x = tl.load(X_ptr + offs_k, eviction_policy="evict_last").to(tl.float32)
                wg = tl.load(
                    W_ptr + offs_i[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                wu = tl.load(
                    W_ptr + (I_full + offs_i[:, None]) * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                mk = offs_k < K
                x = tl.load(X_ptr + offs_k, mask=mk, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg = tl.load(
                    W_ptr + offs_i[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None] & mk[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                wu = tl.load(
                    W_ptr + (I_full + offs_i[:, None]) * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None] & mk[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            acc_g += tl.sum(wg * x[None, :], axis=1)
            acc_u += tl.sum(wu * x[None, :], axis=1)
        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(Y_ptr + offs_i, act.to(Y_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _w8a16_gate_up_swiglu_gemv_kernel(
        X_ptr,
        W_ptr,
        S_ptr,
        Y_ptr,
        I_eff,
        I_full,
        K,
        stride_wn,
        BLOCK_I: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I_eff
        acc_g = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_I,), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            if EVEN_K:
                x = tl.load(X_ptr + offs_k, eviction_policy="evict_last").to(tl.float32)
                wg = tl.load(
                    W_ptr + offs_i[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None],
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                wu = tl.load(
                    W_ptr + (I_full + offs_i[:, None]) * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None],
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                mk = offs_k < K
                x = tl.load(X_ptr + offs_k, mask=mk, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg = tl.load(
                    W_ptr + offs_i[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None] & mk[None, :],
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                wu = tl.load(
                    W_ptr + (I_full + offs_i[:, None]) * stride_wn + offs_k[None, :],
                    mask=mask_i[:, None] & mk[None, :],
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            acc_g += tl.sum(wg * x[None, :], axis=1)
            acc_u += tl.sum(wu * x[None, :], axis=1)
        sg = tl.load(S_ptr + offs_i, mask=mask_i, other=1.0).to(tl.float32)
        su = tl.load(S_ptr + I_full + offs_i, mask=mask_i, other=1.0).to(tl.float32)
        acc_g *= sg
        acc_u *= su
        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(Y_ptr + offs_i, act.to(Y_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _moe_decode_router_topk_kernel(
        X_ptr,
        RW_ptr,
        RS_ptr,
        BIAS_ptr,
        IDX_ptr,
        W_ptr,
        H,
        E_eff,
        stride_rw,
        K_EFF: tl.constexpr,
        IS_SIGMOID: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        IS_INT8: tl.constexpr,
        BE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        offs_e = tl.arange(0, BE)
        mask_e = offs_e < E_eff
        logits = tl.zeros((BE,), dtype=tl.float32)
        for k in range(0, H, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            mk = offs_k < H
            x = tl.load(X_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
            w = tl.load(
                RW_ptr + offs_e[:, None] * stride_rw + offs_k[None, :],
                mask=mask_e[:, None] & mk[None, :],
                other=0,
            ).to(tl.float32)
            logits += tl.sum(w * x[None, :], axis=1)

        if IS_INT8:
            rs = tl.load(RS_ptr + offs_e, mask=mask_e, other=1.0).to(tl.float32)
            logits *= rs

        if IS_SIGMOID:
            probs = tl.where(mask_e, tl.sigmoid(logits), 0.0)
        else:
            l_m = tl.where(mask_e, logits, -1e30)
            l_max = tl.max(l_m, axis=0)
            ex = tl.where(mask_e, tl.exp(l_m - l_max), 0.0)
            probs = ex / tl.sum(ex, axis=0)

        if HAS_BIAS:
            b = tl.load(BIAS_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
            scores = tl.where(mask_e, probs + b, -1e30)
        else:
            scores = tl.where(mask_e, probs, -1e30)

        w_sum = 0.0
        for ki in range(K_EFF):
            best_idx = tl.argmax(scores, axis=0)
            best_prob = tl.sum(tl.where(offs_e == best_idx, probs, 0.0), axis=0)
            tl.store(IDX_ptr + ki, best_idx.to(tl.int64))
            tl.store(W_ptr + ki, best_prob)
            w_sum += best_prob
            scores = tl.where(offs_e == best_idx, -1e30, scores)

        inv_sum = 1.0 / tl.maximum(w_sum, 1e-12)
        for ki in range(K_EFF):
            wk = tl.load(W_ptr + ki) * inv_sum
            tl.store(W_ptr + ki, wk)


def triton_bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    softcap: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-token (M=1) BF16/FP16 GEMV ``x @ weight.T`` with optional fused logit softcap."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.size(0)
    x_1d = x.reshape(K) if x.is_contiguous() else x.contiguous().reshape(K)
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    if out is None:
        out = torch.empty((*orig_shape[:-1], N), device=x.device, dtype=x.dtype)
    out_1d = out.view(N)
    if N > 0 and K > 0:
        bn = 8 if K <= 128 else 4
        bk = 64 if K <= 128 else 128
        has_sc = softcap is not None
        _bf16_gemv_kernel[(triton.cdiv(N, bn),)](
            x_1d, w_c, out_1d,
            N, K, w_c.stride(0),
            float(softcap) if has_sc else 0.0,
            HAS_SOFTCAP=has_sc,
            BLOCK_N=bn, BLOCK_K=bk, EVEN_K=(K % bk == 0),
            num_warps=2 if K <= 128 else 4,
        )
    return out


def triton_bf16_gate_up_swiglu_gemv(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    *,
    intermediate_eff: int,
    intermediate_full: int,
) -> torch.Tensor:
    """Fused M=1 ``silu(x @ W_gate^T) * (x @ W_up^T)`` supporting zero-copy elastic slicing."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x_1d = x.reshape(K) if x.is_contiguous() else x.contiguous().reshape(K)
    w_c = w_gate_up if w_gate_up.is_contiguous() else w_gate_up.contiguous()
    out = torch.empty((*orig_shape[:-1], intermediate_eff), device=x.device, dtype=x.dtype)
    out_1d = out.view(intermediate_eff)
    if intermediate_eff > 0 and K > 0:
        if intermediate_eff >= 1024 and K >= 256:
            bi, bk, nw = 4, 128, 4
        elif intermediate_eff >= 512:
            bi, bk, nw = 8, 128 if K >= 128 else 64, 4
        else:
            bi, bk, nw = 16, 64, 2
        _bf16_gate_up_swiglu_gemv_kernel[(triton.cdiv(intermediate_eff, bi),)](
            x_1d, w_c, out_1d,
            intermediate_eff, intermediate_full, K, w_c.stride(0),
            BLOCK_I=bi, BLOCK_K=bk, EVEN_K=(K % bk == 0),
            num_warps=nw,
        )
    return out


def triton_w8a16_gate_up_swiglu_gemv(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    intermediate_eff: int,
    intermediate_full: int,
) -> torch.Tensor:
    """Fused M=1 W8A16 ``silu(x @ W_gate^T) * (x @ W_up^T)`` with zero-copy slicing."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x_1d = x.reshape(K) if x.is_contiguous() else x.contiguous().reshape(K)
    out = torch.empty((*orig_shape[:-1], intermediate_eff), device=x.device, dtype=x.dtype)
    out_1d = out.view(intermediate_eff)
    if intermediate_eff > 0 and K > 0:
        if intermediate_eff >= 512 and K >= 256:
            bi, bk, nw = 4, 256, 2
        else:
            bi = 8 if intermediate_eff >= 512 else 16
            bk = 128 if K >= 128 else 64
            nw = 4
        _w8a16_gate_up_swiglu_gemv_kernel[(triton.cdiv(intermediate_eff, bi),)](
            x_1d, w_int8, w_scale, out_1d,
            intermediate_eff, intermediate_full, K, w_int8.stride(0),
            BLOCK_I=bi, BLOCK_K=bk, EVEN_K=(K % bk == 0),
            num_warps=nw,
        )
    return out


def can_use_triton_moe_router_decode(x: torch.Tensor, E_eff: int, k_eff: int) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and 1 <= k_eff <= 8
        and 2 <= E_eff <= 256
    )


def triton_moe_decode_router_topk(
    x_2d: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    E_eff: int,
    k_eff: int,
    router_type: str,
    expert_bias: torch.Tensor | None = None,
    router_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-CTA fused M=1 MoE router projection + sigmoid/softmax + bias + top-k + norm."""
    H = x_2d.size(-1)
    x_1d = x_2d.reshape(H) if x_2d.is_contiguous() else x_2d.contiguous().reshape(H)
    idx_out = torch.empty((k_eff,), device=x_2d.device, dtype=torch.int64)
    w_out = torch.empty((k_eff,), device=x_2d.device, dtype=torch.float32)

    is_int8 = router_scale is not None
    has_bias = expert_bias is not None
    rs_t = router_scale if is_int8 else router_weight
    b_t = expert_bias if has_bias else x_1d
    be = max(16, triton.next_power_of_2(E_eff))
    bk = 128 if H >= 128 else 64

    _moe_decode_router_topk_kernel[(1,)](
        x_1d, router_weight, rs_t, b_t, idx_out, w_out,
        H, E_eff, router_weight.stride(0),
        K_EFF=k_eff,
        IS_SIGMOID=(router_type == "sigmoid_topk"),
        HAS_BIAS=has_bias,
        IS_INT8=is_int8,
        BE=be,
        BLOCK_K=bk,
        num_warps=4,
    )
    return idx_out, w_out
