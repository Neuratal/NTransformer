# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton pre-, Newton-Schulz, and post-update kernels for MuonAdamW.

Eliminates:
- temporary FP32 Nesterov ``updates`` allocations,
- ``torch.stack`` + ``transpose(1, 2).contiguous()`` copies before NS,
- separate Frobenius norm read + out-of-place divide allocation before NS,
- ``torch.baddbmm`` Device-to-Device copies inside NS5 (by folding ``a*I + b*A + c*A^2``
  into a symmetric upper-triangle Triton GEMM and replacing ``baddbmm(X, B, X)``
  with zero-copy ``bmm(B_eff, X)``),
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
        NORM_SQ_ptr,
        M,
        N,
        stride_ob,
        stride_or,
        stride_oc,
        mom,
        grad_scale,
        NESTEROV: tl.constexpr,
        TRANSPOSE_OUT: tl.constexpr,
        G_IS_BF16: tl.constexpr,
        BUF_IS_BF16: tl.constexpr,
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
        buf_ptr = buf_addr.to(tl.pointer_type(tl.bfloat16 if BUF_IS_BF16 else tl.float32))

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx = offs_m[:, None] * N + offs_n[None, :]

        g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32) * grad_scale
        buf = tl.load(buf_ptr + idx, mask=mask, other=0.0).to(tl.float32)

        buf = buf * mom + g
        tl.store(buf_ptr + idx, buf.to(tl.bfloat16) if BUF_IS_BF16 else buf, mask=mask)

        u = (g + mom * buf) if NESTEROV else buf
        u_bf = u.to(tl.bfloat16)
        # Accumulate exact Frobenius norm-sq of the quantized bf16 matrix in fp32
        u_bf_f32 = tl.where(mask, u_bf.to(tl.float32), 0.0)
        tile_sq = tl.sum(u_bf_f32 * u_bf_f32)
        tl.atomic_add(NORM_SQ_ptr + pid_b, tile_sq)

        out_base = OUT_ptr + pid_b * stride_ob
        if TRANSPOSE_OUT:
            out_idx = offs_n[:, None] * stride_or + offs_m[None, :] * stride_oc
            tl.store(out_base + out_idx, tl.trans(u_bf), mask=tl.trans(mask))
        else:
            out_idx = offs_m[:, None] * stride_or + offs_n[None, :] * stride_oc
            tl.store(out_base + out_idx, u_bf, mask=mask)

    @triton.jit
    def _sym_xxt_bf16_kernel(
        X_ptr,
        A_ptr,
        M,
        N,
        stride_xb,
        stride_xm,
        stride_xn,
        stride_ab,
        stride_am,
        stride_an,
        BM: tl.constexpr,
        BK: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        """Symmetric upper-triangle GEMM ``A = X @ X^T`` mirroring off-diagonal tiles."""
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        num_m = tl.cdiv(M, BM)
        ti = 0
        rem = pid_t
        row_len = num_m
        while rem >= row_len:
            rem -= row_len
            ti += 1
            row_len -= 1
        tj = ti + rem

        offs_i = ti * BM + tl.arange(0, BM)
        offs_j = tj * BM + tl.arange(0, BM)
        mask_i = offs_i < M
        mask_j = offs_j < M

        x_base = X_ptr + pid_b * stride_xb
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        for k in range(0, N, BK):
            offs_k = k + tl.arange(0, BK)
            if EVEN_M and EVEN_N:
                xi = tl.load(x_base + offs_i[:, None] * stride_xm + offs_k[None, :] * stride_xn)
                xj = (
                    xi
                    if ti == tj
                    else tl.load(x_base + offs_j[:, None] * stride_xm + offs_k[None, :] * stride_xn)
                )
            else:
                mask_k = offs_k < N
                xi = tl.load(
                    x_base + offs_i[:, None] * stride_xm + offs_k[None, :] * stride_xn,
                    mask=mask_i[:, None] & mask_k[None, :],
                    other=0.0,
                )
                xj = (
                    xi
                    if ti == tj
                    else tl.load(
                        x_base + offs_j[:, None] * stride_xm + offs_k[None, :] * stride_xn,
                        mask=mask_j[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                )
            acc += tl.dot(xi, tl.trans(xj), out_dtype=tl.float32)

        out = acc.to(tl.bfloat16)
        a_base = A_ptr + pid_b * stride_ab
        if EVEN_M:
            tl.store(a_base + offs_i[:, None] * stride_am + offs_j[None, :] * stride_an, out)
            if ti != tj:
                tl.store(
                    a_base + offs_j[:, None] * stride_am + offs_i[None, :] * stride_an,
                    tl.trans(out),
                )
        else:
            tl.store(
                a_base + offs_i[:, None] * stride_am + offs_j[None, :] * stride_an,
                out,
                mask=mask_i[:, None] & mask_j[None, :],
            )
            if ti != tj:
                tl.store(
                    a_base + offs_j[:, None] * stride_am + offs_i[None, :] * stride_an,
                    tl.trans(out),
                    mask=mask_j[:, None] & mask_i[None, :],
                )

    @triton.jit
    def _sym_poly_aa_bf16_kernel(
        A_ptr,
        B_ptr,
        M,
        stride_ab,
        stride_am,
        stride_an,
        stride_bb,
        stride_bm,
        stride_bn,
        coef_a,
        coef_b,
        coef_c,
        BM: tl.constexpr,
        BK: tl.constexpr,
        EVEN_M: tl.constexpr,
    ):
        """Symmetric upper-triangle fused ``B = coef_a * I + coef_b * A + coef_c * (A @ A)``."""
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        num_m = tl.cdiv(M, BM)
        ti = 0
        rem = pid_t
        row_len = num_m
        while rem >= row_len:
            rem -= row_len
            ti += 1
            row_len -= 1
        tj = ti + rem

        offs_i = ti * BM + tl.arange(0, BM)
        offs_j = tj * BM + tl.arange(0, BM)
        mask_i = offs_i < M
        mask_j = offs_j < M

        a_base = A_ptr + pid_b * stride_ab
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        for k in range(0, M, BK):
            offs_k = k + tl.arange(0, BK)
            if EVEN_M:
                ai = tl.load(a_base + offs_i[:, None] * stride_am + offs_k[None, :] * stride_an)
                aj = (
                    ai
                    if ti == tj
                    else tl.load(a_base + offs_j[:, None] * stride_am + offs_k[None, :] * stride_an)
                )
            else:
                mask_k = offs_k < M
                ai = tl.load(
                    a_base + offs_i[:, None] * stride_am + offs_k[None, :] * stride_an,
                    mask=mask_i[:, None] & mask_k[None, :],
                    other=0.0,
                )
                aj = (
                    ai
                    if ti == tj
                    else tl.load(
                        a_base + offs_j[:, None] * stride_am + offs_k[None, :] * stride_an,
                        mask=mask_j[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                )
            acc += tl.dot(ai, tl.trans(aj), out_dtype=tl.float32)

        if EVEN_M:
            a_ij = tl.load(a_base + offs_i[:, None] * stride_am + offs_j[None, :] * stride_an).to(tl.float32)
        else:
            a_ij = tl.load(
                a_base + offs_i[:, None] * stride_am + offs_j[None, :] * stride_an,
                mask=mask_i[:, None] & mask_j[None, :],
                other=0.0,
            ).to(tl.float32)

        val = coef_b * a_ij + coef_c * acc
        if ti == tj:
            val = tl.where(offs_i[:, None] == offs_j[None, :], val + coef_a, val)

        out = val.to(tl.bfloat16)
        b_base = B_ptr + pid_b * stride_bb
        if EVEN_M:
            tl.store(b_base + offs_i[:, None] * stride_bm + offs_j[None, :] * stride_bn, out)
            if ti != tj:
                tl.store(
                    b_base + offs_j[:, None] * stride_bm + offs_i[None, :] * stride_bn,
                    tl.trans(out),
                )
        else:
            tl.store(
                b_base + offs_i[:, None] * stride_bm + offs_j[None, :] * stride_bn,
                out,
                mask=mask_i[:, None] & mask_j[None, :],
            )
            if ti != tj:
                tl.store(
                    b_base + offs_j[:, None] * stride_bm + offs_i[None, :] * stride_bn,
                    tl.trans(out),
                    mask=mask_j[:, None] & mask_i[None, :],
                )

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
    p0, g0, b0 = params[0], grads[0], bufs[0]
    if not (
        p0.is_cuda
        and p0.dtype in (torch.float32, torch.bfloat16)
        and g0.dtype in (torch.float32, torch.bfloat16)
        and b0.dtype in (torch.float32, torch.bfloat16)
    ):
        return False
    return all(
        p.is_cuda and p.is_contiguous() and p.dtype == p0.dtype
        and g.is_cuda and g.is_contiguous() and g.dtype == g0.dtype
        and b.is_cuda and b.is_contiguous() and b.dtype == b0.dtype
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
    grad_scale: float = 1.0,
) -> tuple[torch.Tensor, bool, torch.Tensor]:
    """Update momentum buffers in-place, pack short-side-first bf16, and compute Frobenius norm-sq."""
    B = len(grads)
    M, N = grads[0].shape
    device = grads[0].device
    transpose_out = M > N
    out_shape = (B, N, M) if transpose_out else (B, M, N)
    out = torch.empty(out_shape, device=device, dtype=torch.bfloat16)
    norm_sq = torch.zeros((B,), device=device, dtype=torch.float32)

    g_ptrs = _cached_ptrs(grads)
    buf_ptrs = _cached_ptrs(bufs)
    BM, BN = 64, 64
    _muon_prep_nesterov_bf16_kernel[(B, triton.cdiv(M, BM), triton.cdiv(N, BN))](
        g_ptrs,
        buf_ptrs,
        out,
        norm_sq,
        M,
        N,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        float(mom),
        float(grad_scale),
        NESTEROV=nesterov,
        TRANSPOSE_OUT=transpose_out,
        G_IS_BF16=(grads[0].dtype == torch.bfloat16),
        BUF_IS_BF16=(bufs[0].dtype == torch.bfloat16),
        BM=BM,
        BN=BN,
        num_warps=4,
    )
    return out, transpose_out, norm_sq


# Exact minimax-optimal bfloat16 quintic coefficients from Amsel et al.,
# "The Polar Express" (arXiv:2505.16932), tuned for lower bound l=1e-3, u=1.
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)
_NS5_COEFFS = (3.4445, -4.7750, 2.0315)


def triton_ns5_short_first(
    X: torch.Tensor,
    *,
    steps: int = 5,
    norm_sq: torch.Tensor | None = None,
    ortho_method: str = "newton_schulz",
) -> torch.Tensor:
    """Zero-copy symmetric hybrid Triton+cuBLAS polar-factor iterations on ``[B, M, N]`` (``M <= N``).

    Supports:
    - ``"newton_schulz"``: classic 5-step quintic Newton-Schulz ``(3.4445, -4.7750, 2.0315)``.
    - ``"polar_express"``: minimax-optimal ``bf16`` schedule (Amsel et al.) with ``1.01``
      spectral-norm safety scaling so ``sigma_max <= 1`` even under bf16 rounding.

    Uses ``X_next = (a*I + b*A + c*A^2) @ X`` via symmetric upper-triangle Triton
    ``_sym_poly_aa_bf16_kernel`` + zero-copy ``torch.bmm``, completely eliminating
    PyTorch ``baddbmm``'s internal ``Memcpy DtoD`` overhead.
    """
    if ortho_method not in ("newton_schulz", "polar_express"):
        raise ValueError(f"unknown ortho_method {ortho_method!r} (expected 'newton_schulz' or 'polar_express')")
    use_pe = ortho_method == "polar_express"
    # Safety factor 1.01 prevents bf16 rounding from pushing sigma_max > 1 in step 1 of Polar Express.
    norm_mult = 1.01 if use_pe else 1.0
    step_coeffs = [
        _POLAR_EXPRESS_COEFFS[min(i, len(_POLAR_EXPRESS_COEFFS) - 1)] if use_pe else _NS5_COEFFS
        for i in range(steps)
    ]

    B_batch, M, N = X.shape
    if norm_sq is not None:
        inv_norm = norm_sq.sqrt_().mul_(norm_mult).clamp_min_(1e-7).reciprocal_().to(X.dtype).view(B_batch, 1, 1)
        X.mul_(inv_norm)
    else:
        norms = torch.linalg.vector_norm(X, dim=(1, 2), keepdim=True).mul_(norm_mult).clamp_min_(1e-7)
        X = X / norms

    A = torch.empty((B_batch, M, M), device=X.device, dtype=X.dtype)
    B_mat = torch.empty_like(A)
    X_next = torch.empty_like(X)

    use_triton_sym = _HAS_TRITON and X.is_cuda and X.dtype == torch.bfloat16 and M >= 64
    if not use_triton_sym:
        for a, b, c in step_coeffs:
            torch.bmm(X, X.transpose(1, 2), out=A)
            torch.bmm(A, A, out=B_mat)
            B_mat.mul_(c).add_(A, alpha=b)
            B_mat.diagonal(dim1=-2, dim2=-1).add_(a)
            torch.bmm(B_mat, X, out=X_next)
            X, X_next = X_next, X
        return X

    BM = 128 if M >= 128 else 64
    BK = 32 if M <= 1024 else 64
    num_m = triton.cdiv(M, BM)
    n_tri = num_m * (num_m + 1) // 2
    even_m = (M % BM) == 0 and (M % BK) == 0
    even_n = (N % BK) == 0
    # Triton symmetric XXT beats cuBLAS when total matrix volume <= ~20M elements;
    # for huge batches/widths (e.g. 360x384x1280 or 14x640x3456), cuBLAS bmm wins.
    use_sym_xxt = (B_batch * M * N) <= 20_000_000

    for a, b, c in step_coeffs:
        if use_sym_xxt:
            _sym_xxt_bf16_kernel[(B_batch, n_tri)](
                X,
                A,
                M,
                N,
                X.stride(0),
                X.stride(1),
                X.stride(2),
                A.stride(0),
                A.stride(1),
                A.stride(2),
                BM=BM,
                BK=BK,
                EVEN_M=even_m,
                EVEN_N=even_n,
                num_warps=4,
                num_stages=3,
            )
        else:
            torch.bmm(X, X.transpose(1, 2), out=A)

        _sym_poly_aa_bf16_kernel[(B_batch, n_tri)](
            A,
            B_mat,
            M,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B_mat.stride(0),
            B_mat.stride(1),
            B_mat.stride(2),
            a,
            b,
            c,
            BM=BM,
            BK=BK,
            EVEN_M=even_m,
            num_warps=4,
            num_stages=3,
        )
        torch.bmm(B_mat, X, out=X_next)
        X, X_next = X_next, X
    return X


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
