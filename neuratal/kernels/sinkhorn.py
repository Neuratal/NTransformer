# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused register-resident Triton Sinkhorn-Knopp kernel (forward + exact backward).

Projects ``[..., N, N]`` matrices onto the Birkhoff polytope (doubly stochastic)
in a single CUDA kernel launch for ``N in (2, 4, 8)``, eliminating ``2 * iters``
separate PyTorch ``logsumexp`` + subtract kernel launches per mHC sublayer.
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
    def _sinkhorn_fwd_kernel(
        LOGITS_ptr,
        P_ptr,
        LFINAL_ptr,
        U_ptr,
        V_ptr,
        M,
        N: tl.constexpr,
        ITERS: tl.constexpr,
        BM: tl.constexpr,
        SAVE_HISTORY: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_r = tl.arange(0, N)
        offs_c = tl.arange(0, N)

        idx_mat = offs_m[:, None, None] * (N * N) + offs_r[None, :, None] * N + offs_c[None, None, :]
        L = tl.load(LOGITS_ptr + idx_mat, mask=mask_m[:, None, None], other=0.0).to(tl.float32)

        for it in range(ITERS):
            # Row normalization: L = L - logsumexp(L, dim=-1)
            m_r = tl.max(L, axis=2)  # [BM, N]
            u = m_r + tl.log(tl.sum(tl.exp(L - m_r[:, :, None]), axis=2))
            if SAVE_HISTORY:
                idx_uv = offs_m[:, None] * (ITERS * N) + it * N + offs_r[None, :]
                tl.store(U_ptr + idx_uv, u, mask=mask_m[:, None])
            L = L - u[:, :, None]

            # Column normalization: L = L - logsumexp(L, dim=-2)
            m_c = tl.max(L, axis=1)  # [BM, N]
            v = m_c + tl.log(tl.sum(tl.exp(L - m_c[:, None, :]), axis=1))
            if SAVE_HISTORY:
                idx_uv = offs_m[:, None] * (ITERS * N) + it * N + offs_c[None, :]
                tl.store(V_ptr + idx_uv, v, mask=mask_m[:, None])
            L = L - v[:, None, :]

        P = tl.exp(L)
        tl.store(P_ptr + idx_mat, P, mask=mask_m[:, None, None])
        if SAVE_HISTORY:
            tl.store(LFINAL_ptr + idx_mat, L, mask=mask_m[:, None, None])

    @triton.jit
    def _sinkhorn_bwd_kernel(
        DP_ptr,
        LFINAL_ptr,
        U_ptr,
        V_ptr,
        DLOGITS_ptr,
        M,
        N: tl.constexpr,
        ITERS: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_r = tl.arange(0, N)
        offs_c = tl.arange(0, N)

        idx_mat = offs_m[:, None, None] * (N * N) + offs_r[None, :, None] * N + offs_c[None, None, :]
        L = tl.load(LFINAL_ptr + idx_mat, mask=mask_m[:, None, None], other=0.0).to(tl.float32)
        dP = tl.load(DP_ptr + idx_mat, mask=mask_m[:, None, None], other=0.0).to(tl.float32)

        # Backprop through P = exp(L_final)
        g = dP * tl.exp(L)

        # Exact reverse-mode through ITERS column/row normalizations
        for rev_i in range(ITERS):
            it = ITERS - 1 - rev_i
            # Undo col norm: q_col = exp(L); g -= sum_col(g) * q_col; L += v_it
            q_col = tl.exp(L)
            g = g - tl.sum(g, axis=1)[:, None, :] * q_col
            idx_v = offs_m[:, None] * (ITERS * N) + it * N + offs_c[None, :]
            v = tl.load(V_ptr + idx_v, mask=mask_m[:, None], other=0.0)
            L = L + v[:, None, :]

            # Undo row norm: q_row = exp(L); g -= sum_row(g) * q_row; L += u_it
            q_row = tl.exp(L)
            g = g - tl.sum(g, axis=2)[:, :, None] * q_row
            idx_u = offs_m[:, None] * (ITERS * N) + it * N + offs_r[None, :]
            u = tl.load(U_ptr + idx_u, mask=mask_m[:, None], other=0.0)
            L = L + u[:, :, None]

        tl.store(DLOGITS_ptr + idx_mat, g, mask=mask_m[:, None, None])


class _TritonSinkhornFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, iters: int) -> torch.Tensor:
        orig_shape = logits.shape
        N = orig_shape[-1]
        flat = logits.float().reshape(-1, N, N).contiguous()
        M = flat.size(0)
        needs_grad = bool(ctx.needs_input_grad[0])

        P = torch.empty_like(flat)
        if needs_grad:
            L_final = torch.empty_like(flat)
            U_hist = torch.empty((M, iters, N), device=flat.device, dtype=torch.float32)
            V_hist = torch.empty((M, iters, N), device=flat.device, dtype=torch.float32)
        else:
            L_final = P
            U_hist = P
            V_hist = P

        if M > 0:
            BM = 1 if M == 1 else (64 if N <= 4 else 32)
            _sinkhorn_fwd_kernel[(triton.cdiv(M, BM),)](
                flat,
                P,
                L_final,
                U_hist,
                V_hist,
                M,
                N=N,
                ITERS=iters,
                BM=BM,
                SAVE_HISTORY=needs_grad,
                num_warps=1 if BM == 1 else 4,
            )

        if needs_grad:
            ctx.save_for_backward(L_final, U_hist, V_hist)
        ctx.iters = iters
        ctx.orig_shape = orig_shape
        ctx.orig_dtype = logits.dtype
        return P.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        L_final, U_hist, V_hist = ctx.saved_tensors
        iters = ctx.iters
        N = ctx.orig_shape[-1]
        dP = grad_output.float().reshape(-1, N, N).contiguous()
        M = dP.size(0)
        dLogits = torch.empty_like(dP)
        if M > 0:
            BM = 1 if M == 1 else (64 if N <= 4 else 32)
            _sinkhorn_bwd_kernel[(triton.cdiv(M, BM),)](
                dP,
                L_final,
                U_hist,
                V_hist,
                dLogits,
                M,
                N=N,
                ITERS=iters,
                BM=BM,
                num_warps=1 if BM == 1 else 4,
            )
        return dLogits.to(ctx.orig_dtype).reshape(ctx.orig_shape), None


def _sinkhorn_fwd_infer(logits: torch.Tensor, iters: int) -> torch.Tensor:
    orig_shape = logits.shape
    N = orig_shape[-1]
    flat = logits.float().reshape(-1, N, N)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    M = flat.size(0)
    P = torch.empty_like(flat)
    if M > 0:
        BM = 1 if M == 1 else (64 if N <= 4 else 32)
        _sinkhorn_fwd_kernel[(triton.cdiv(M, BM),)](
            flat, P, P, P, P, M,
            N=N, ITERS=iters, BM=BM, SAVE_HISTORY=False, num_warps=1 if BM == 1 else 4,
        )
    return P.reshape(orig_shape)


def triton_sinkhorn_knopp(logits: torch.Tensor, iters: int = 10) -> torch.Tensor | None:
    """Fused Triton Sinkhorn-Knopp for square CUDA matrices with ``N in (2, 4, 8)``."""
    if not (
        _HAS_TRITON
        and logits.is_cuda
        and logits.dim() >= 2
        and logits.size(-1) == logits.size(-2)
        and logits.size(-1) in (2, 4, 8)
        and 1 <= iters <= 32
    ):
        return None
    if not (torch.is_grad_enabled() and logits.requires_grad):
        return _sinkhorn_fwd_infer(logits, int(iters))
    return _TritonSinkhornFn.apply(logits, int(iters))
