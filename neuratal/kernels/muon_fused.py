# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton pre- and post-Newton-Schulz kernels for MuonAdamW.

Eliminates:
- temporary FP32 Nesterov ``updates`` allocations,
- ``torch.stack`` + ``transpose(1, 2).contiguous()`` copies before NS,
- ``orthos.to(fp32)`` copies after NS, and
- separate weight-decay (``_foreach_mul_``) + param-update (``_foreach_add_``) passes.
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
    def _muon_prep_nesterov_bf16_kernel(
        G_ptrs_ptr,
        BUF_ptrs_ptr,
        OUT_ptr,
        M,
        N,
        stride_ob,
        stride_or,
        stride_oc,
        mom,
        NESTEROV: tl.constexpr,
        TRANSPOSE_OUT: tl.constexpr,
        G_IS_BF16: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        # Grid: (B, cdiv(M, BM), cdiv(N, BN))
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)

        g_addr = tl.load(G_ptrs_ptr + pid_b)
        buf_addr = tl.load(BUF_ptrs_ptr + pid_b)
        g_ptr = g_addr.to(tl.pointer_type(tl.bfloat16 if G_IS_BF16 else tl.float32))
        buf_ptr = buf_addr.to(tl.pointer_type(tl.float32))

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx = offs_m[:, None] * N + offs_n[None, :]

        g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        buf = tl.load(buf_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        buf = buf * mom + g
        tl.store(buf_ptr + idx, buf, mask=mask)

        u = (g + mom * buf) if NESTEROV else buf
        u_bf = u.to(tl.bfloat16)

        out_base = OUT_ptr + pid_b * stride_ob
        if TRANSPOSE_OUT:
            # Write transposed [N, M] directly into OUT_ptr[pid_b]
            out_idx = offs_n[:, None] * stride_or + offs_m[None, :] * stride_oc
            tl.store(out_base + out_idx, tl.trans(u_bf), mask=tl.trans(mask))
        else:
            out_idx = offs_m[:, None] * stride_or + offs_n[None, :] * stride_oc
            tl.store(out_base + out_idx, u_bf, mask=mask)

    @triton.jit
    def _muon_apply_update_kernel(
        P_ptrs_ptr,
        ORTHO_ptr,
        M,
        N,
        stride_ob,
        stride_or,
        stride_oc,
        wd_mult,
        neg_lr_scale,
        TRANSPOSED_ORTHO: tl.constexpr,
        P_IS_BF16: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        # Grid: (B, cdiv(M, BM), cdiv(N, BN))
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)

        p_addr = tl.load(P_ptrs_ptr + pid_b)
        p_ptr = p_addr.to(tl.pointer_type(tl.bfloat16 if P_IS_BF16 else tl.float32))

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx = offs_m[:, None] * N + offs_n[None, :]

        p = tl.load(p_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        o_base = ORTHO_ptr + pid_b * stride_ob
        if TRANSPOSED_ORTHO:
            # ORTHO is [B, N, M]; load [BN, BM] and transpose to [BM, BN]
            o_idx = offs_n[:, None] * stride_or + offs_m[None, :] * stride_oc
            o_tile = tl.trans(tl.load(o_base + o_idx, mask=tl.trans(mask), other=0.0)).to(tl.float32)
        else:
            o_idx = offs_m[:, None] * stride_or + offs_n[None, :] * stride_oc
            o_tile = tl.load(o_base + o_idx, mask=mask, other=0.0).to(tl.float32)

        p_new = p * wd_mult + neg_lr_scale * o_tile
        tl.store(p_ptr + idx, p_new.to(tl.bfloat16 if P_IS_BF16 else tl.float32), mask=mask)


def can_use_triton_muon(params: list[torch.Tensor], grads: list[torch.Tensor], bufs: list[torch.Tensor]) -> bool:
    if not (_HAS_TRITON and params):
        return False
    p0, g0 = params[0], grads[0]
    if not (p0.is_cuda and p0.dtype in (torch.float32, torch.bfloat16) and g0.dtype in (torch.float32, torch.bfloat16)):
        return False
    return all(
        p.is_cuda and p.is_contiguous() and p.dtype == p0.dtype
        and g.is_cuda and g.is_contiguous() and g.dtype == g0.dtype
        and b.is_cuda and b.is_contiguous() and b.dtype == torch.float32
        for p, g, b in zip(params, grads, bufs)
    )


_MUON_PTR_CACHE: dict[tuple, torch.Tensor] = {}


def _cached_ptrs(tensors: list[torch.Tensor]) -> torch.Tensor:
    dev = tensors[0].device
    key = (dev, tuple(t.data_ptr() for t in tensors))
    cached = _MUON_PTR_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(key[1], device=dev, dtype=torch.int64)
        if len(_MUON_PTR_CACHE) > 64:
            _MUON_PTR_CACHE.clear()
        _MUON_PTR_CACHE[key] = cached
    return cached


def triton_muon_prep_bucket(
    grads: list[torch.Tensor],
    bufs: list[torch.Tensor],
    *,
    mom: float,
    nesterov: bool,
) -> tuple[torch.Tensor, bool]:
    """Update momentum buffers in-place and pack Nesterov updates into contiguous short-side-first bf16."""
    B = len(grads)
    M, N = grads[0].shape
    device = grads[0].device
    transpose_out = M > N
    out_shape = (B, N, M) if transpose_out else (B, M, N)
    out = torch.empty(out_shape, device=device, dtype=torch.bfloat16)

    g_ptrs = _cached_ptrs(grads)
    buf_ptrs = _cached_ptrs(bufs)
    BM, BN = 64, 64
    _muon_prep_nesterov_bf16_kernel[(B, triton.cdiv(M, BM), triton.cdiv(N, BN))](
        g_ptrs,
        buf_ptrs,
        out,
        M,
        N,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        float(mom),
        NESTEROV=nesterov,
        TRANSPOSE_OUT=transpose_out,
        G_IS_BF16=(grads[0].dtype == torch.bfloat16),
        BM=BM,
        BN=BN,
        num_warps=4,
    )
    return out, transpose_out


def triton_muon_apply_bucket(
    params: list[torch.Tensor],
    ortho: torch.Tensor,
    *,
    transposed_ortho: bool,
    wd_mult: float,
    neg_lr_scale: float,
) -> None:
    """Apply decoupled weight decay and orthogonalized bf16 update directly into params in one pass."""
    B = len(params)
    M, N = params[0].shape
    device = params[0].device
    p_ptrs = _cached_ptrs(params)
    BM, BN = 64, 64
    _muon_apply_update_kernel[(B, triton.cdiv(M, BM), triton.cdiv(N, BN))](
        p_ptrs,
        ortho,
        M,
        N,
        ortho.stride(0),
        ortho.stride(1),
        ortho.stride(2),
        float(wd_mult),
        float(neg_lr_scale),
        TRANSPOSED_ORTHO=transposed_ortho,
        P_IS_BF16=(params[0].dtype == torch.bfloat16),
        BM=BM,
        BN=BN,
        num_warps=4,
    )
