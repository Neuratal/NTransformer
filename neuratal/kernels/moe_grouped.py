# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Zero-sync Persistent Triton Pointer-Table Grouped GEMM for MoE experts.

Executes all ``E`` routed experts in a single CUDA kernel launch without:
- copying or stacking expert weights (reads each ``nn.Linear.weight`` directly
  via a tiny ``[E]`` int64 device pointer table),
- host-syncing ``offsets.tolist()`` per layer,
- launching ``O(E)`` tiny GEMMs in a Python loop, or
- spawning empty CTAs for unevenly loaded experts (persistent tile scheduler).
"""

from __future__ import annotations

import contextlib

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_INPLACE_GRAD_ACCUM = False
_ACTIVE_FUSED_MOE_OPT = None


def set_active_fused_moe_optimizer(opt) -> None:
    """Register/clear the active in-backward MiniAdamW optimizer for fused MoE dW+update."""
    global _ACTIVE_FUSED_MOE_OPT
    _ACTIVE_FUSED_MOE_OPT = opt


@contextlib.contextmanager
def moe_inplace_grad_accum(enabled: bool = True):
    """Opt-in context for single-GPU grad accumulation directly into micro-batch 0's contiguous dW buffer.

    Note: PyTorch runs CUDA autograd backward on a worker thread, so this flag
    must be module-level rather than thread-local.
    """
    global _INPLACE_GRAD_ACCUM
    prev = _INPLACE_GRAD_ACCUM
    _INPLACE_GRAD_ACCUM = bool(enabled)
    try:
        yield
    finally:
        _INPLACE_GRAD_ACCUM = prev


def _inplace_grad_accum_enabled() -> bool:
    return _INPLACE_GRAD_ACCUM


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    raise ValueError(f"unsupported dtype for Triton grouped GEMM: {dt}")


if _HAS_TRITON:
    @triton.jit
    def _persistent_grouped_gemm_fwd_kernel(
        X_ptr,
        W_ptrs_ptr,
        OFFS_ptr,
        Y_ptr,
        N_out,
        K_in,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_ym,
        stride_yn,
        E: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
        W_CODE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n = tl.cdiv(N_out, BN)
        tile_idx = pid

        for e in range(E):
            m_start = tl.load(OFFS_ptr + e)
            m_end = tl.load(OFFS_ptr + e + 1)
            m_len = m_end - m_start
            num_m = tl.cdiv(m_len, BM)
            num_tiles_e = num_m * num_n
            if tile_idx < num_tiles_e:
                w_addr = tl.load(W_ptrs_ptr + e)
                w_ptr = w_addr.to(
                    tl.pointer_type(
                        tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16)
                    )
                )
                while tile_idx < num_tiles_e:
                    if GROUP_M > 1:
                        num_pid_in_group = GROUP_M * num_n
                        group_id = tile_idx // num_pid_in_group
                        first_m = group_id * GROUP_M
                        group_size_m = tl.minimum(num_m - first_m, GROUP_M)
                        in_group = tile_idx % num_pid_in_group
                        m_tid = first_m + (in_group % group_size_m)
                        n_tid = in_group // group_size_m
                    else:
                        m_tid = tile_idx // num_n
                        n_tid = tile_idx % num_n

                    offs_m = m_start + m_tid * BM + tl.arange(0, BM)
                    mask_m = offs_m < m_end
                    offs_n = n_tid * BN + tl.arange(0, BN)
                    mask_n = offs_n < N_out
                    acc = tl.zeros((BM, BN), dtype=tl.float32)
                    for k in range(0, K_in, BK):
                        offs_k = k + tl.arange(0, BK)
                        if EVEN_K:
                            x_tile = tl.load(
                                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                                mask=mask_m[:, None],
                                other=0.0,
                            )
                            if EVEN_N:
                                w_tile = tl.load(
                                    w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                                ).to(x_tile.dtype)
                            else:
                                w_tile = tl.load(
                                    w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                                    mask=mask_n[:, None],
                                    other=0.0,
                                ).to(x_tile.dtype)
                        else:
                            mask_k = offs_k < K_in
                            x_tile = tl.load(
                                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            w_tile = tl.load(
                                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                                mask=mask_n[:, None] & mask_k[None, :],
                                other=0.0,
                            ).to(x_tile.dtype)
                        acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
                    if EVEN_N:
                        tl.store(
                            Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
                            acc.to(Y_ptr.dtype.element_ty),
                            mask=mask_m[:, None],
                        )
                    else:
                        tl.store(
                            Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
                            acc.to(Y_ptr.dtype.element_ty),
                            mask=mask_m[:, None] & mask_n[None, :],
                        )
                    tile_idx += NUM_CTAS
            tile_idx -= num_tiles_e

    @triton.jit
    def _persistent_grouped_w8a16_gemm_fwd_kernel(
        X_ptr,
        W_ptrs_ptr,
        S_ptrs_ptr,
        OFFS_ptr,
        Y_ptr,
        N_out,
        K_in,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_ym,
        stride_yn,
        E: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        S_CODE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n = tl.cdiv(N_out, BN)
        tile_idx = pid

        for e in range(E):
            m_start = tl.load(OFFS_ptr + e)
            m_end = tl.load(OFFS_ptr + e + 1)
            m_len = m_end - m_start
            num_m = tl.cdiv(m_len, BM)
            num_tiles_e = num_m * num_n
            if tile_idx < num_tiles_e:
                w_ptr = tl.load(W_ptrs_ptr + e).to(tl.pointer_type(tl.int8))
                s_ptr = tl.load(S_ptrs_ptr + e).to(
                    tl.pointer_type(
                        tl.float32 if S_CODE == 0 else (tl.bfloat16 if S_CODE == 1 else tl.float16)
                    )
                )
                while tile_idx < num_tiles_e:
                    m_tid = tile_idx // num_n
                    n_tid = tile_idx % num_n
                    offs_m = m_start + m_tid * BM + tl.arange(0, BM)
                    mask_m = offs_m < m_end
                    offs_n = n_tid * BN + tl.arange(0, BN)
                    mask_n = offs_n < N_out
                    acc = tl.zeros((BM, BN), dtype=tl.float32)
                    for k in range(0, K_in, BK):
                        offs_k = k + tl.arange(0, BK)
                        mask_k = offs_k < K_in
                        x_tile = tl.load(
                            X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                            mask=mask_m[:, None] & mask_k[None, :],
                            other=0.0,
                        )
                        w_tile = tl.load(
                            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                            mask=mask_n[:, None] & mask_k[None, :],
                            other=0,
                        ).to(x_tile.dtype)
                        acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
                    scales = tl.load(s_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
                    acc = acc * scales[None, :]
                    tl.store(
                        Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
                        acc.to(Y_ptr.dtype.element_ty),
                        mask=mask_m[:, None] & mask_n[None, :],
                    )
                    tile_idx += NUM_CTAS
            tile_idx -= num_tiles_e

    @triton.jit
    def _persistent_grouped_gemm_bwd_dx_kernel(
        DY_ptr,
        W_ptrs_ptr,
        OFFS_ptr,
        DX_ptr,
        N_out,
        K_in,
        stride_dym,
        stride_dyn,
        stride_wn,
        stride_wk,
        stride_dxm,
        stride_dxk,
        E: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_K: tl.constexpr,
        W_CODE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_k = tl.cdiv(K_in, BK)
        tile_idx = pid

        for e in range(E):
            m_start = tl.load(OFFS_ptr + e)
            m_end = tl.load(OFFS_ptr + e + 1)
            m_len = m_end - m_start
            num_m = tl.cdiv(m_len, BM)
            num_tiles_e = num_m * num_k
            if tile_idx < num_tiles_e:
                w_addr = tl.load(W_ptrs_ptr + e)
                w_ptr = w_addr.to(
                    tl.pointer_type(
                        tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16)
                    )
                )
                while tile_idx < num_tiles_e:
                    if GROUP_M > 1:
                        num_pid_in_group = GROUP_M * num_k
                        group_id = tile_idx // num_pid_in_group
                        first_m = group_id * GROUP_M
                        group_size_m = tl.minimum(num_m - first_m, GROUP_M)
                        in_group = tile_idx % num_pid_in_group
                        m_tid = first_m + (in_group % group_size_m)
                        k_tid = in_group // group_size_m
                    else:
                        m_tid = tile_idx // num_k
                        k_tid = tile_idx % num_k

                    offs_m = m_start + m_tid * BM + tl.arange(0, BM)
                    mask_m = offs_m < m_end
                    offs_k = k_tid * BK + tl.arange(0, BK)
                    mask_k = offs_k < K_in
                    acc = tl.zeros((BM, BK), dtype=tl.float32)
                    for n in range(0, N_out, BN):
                        offs_n = n + tl.arange(0, BN)
                        if EVEN_N:
                            dy_tile = tl.load(
                                DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                                mask=mask_m[:, None],
                                other=0.0,
                            )
                            if EVEN_K:
                                w_tile = tl.load(
                                    w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                                ).to(dy_tile.dtype)
                            else:
                                w_tile = tl.load(
                                    w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                                    mask=mask_k[None, :],
                                    other=0.0,
                                ).to(dy_tile.dtype)
                        else:
                            mask_n = offs_n < N_out
                            dy_tile = tl.load(
                                DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                                mask=mask_m[:, None] & mask_n[None, :],
                                other=0.0,
                            )
                            w_tile = tl.load(
                                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                                mask=mask_n[:, None] & mask_k[None, :],
                                other=0.0,
                            ).to(dy_tile.dtype)
                        acc += tl.dot(dy_tile, w_tile, out_dtype=tl.float32)
                    if EVEN_K:
                        tl.store(
                            DX_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :] * stride_dxk,
                            acc.to(DX_ptr.dtype.element_ty),
                            mask=mask_m[:, None],
                        )
                    else:
                        tl.store(
                            DX_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :] * stride_dxk,
                            acc.to(DX_ptr.dtype.element_ty),
                            mask=mask_m[:, None] & mask_k[None, :],
                        )
                    tile_idx += NUM_CTAS
            tile_idx -= num_tiles_e

    @triton.jit
    def _grouped_gemm_bwd_dw_contig_kernel(
        DY_ptr,
        X_ptr,
        DW_ptr,
        OFFS_ptr,
        N_out,
        K_in,
        stride_dym,
        stride_dyn,
        stride_xm,
        stride_xk,
        stride_dwe,
        stride_dwn,
        stride_dwk,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_K: tl.constexpr,
        DW_CODE: tl.constexpr,
        ACCUM: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_e = tl.program_id(2)

        m_start = tl.load(OFFS_ptr + pid_e)
        m_end = tl.load(OFFS_ptr + pid_e + 1)
        dw_base = DW_ptr + pid_e * stride_dwe

        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < N_out
        offs_k = pid_k * BK + tl.arange(0, BK)
        mask_k = offs_k < K_in

        acc = tl.zeros((BN, BK), dtype=tl.float32)
        m = m_start
        m_full_end = m_start + ((m_end - m_start) // BM) * BM
        while m < m_full_end:
            offs_m = m + tl.arange(0, BM)
            if EVEN_N:
                dy_t = tl.load(DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn)
            else:
                dy_t = tl.load(
                    DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                    mask=mask_n[None, :],
                    other=0.0,
                )
            if EVEN_K:
                x_t = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
            else:
                x_t = tl.load(
                    X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_k[None, :],
                    other=0.0,
                )
            acc += tl.dot(tl.trans(dy_t), x_t, out_dtype=tl.float32)
            m += BM

        if m < m_end:
            offs_m = m + tl.arange(0, BM)
            mask_m = offs_m < m_end
            dy_t = tl.load(
                DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                mask=mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :]),
                other=0.0,
            )
            x_t = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] if EVEN_K else (mask_m[:, None] & mask_k[None, :]),
                other=0.0,
            )
            acc += tl.dot(tl.trans(dy_t), x_t, out_dtype=tl.float32)

        dw_ptrs = dw_base + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk
        if ACCUM:
            if EVEN_N and EVEN_K:
                acc += tl.load(dw_ptrs).to(tl.float32)
            else:
                acc += tl.load(dw_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

        out_val = acc.to(
            tl.float32 if DW_CODE == 0 else (tl.bfloat16 if DW_CODE == 1 else tl.float16)
        )
        if EVEN_N and EVEN_K:
            tl.store(dw_ptrs, out_val)
        else:
            tl.store(dw_ptrs, out_val, mask=mask_n[:, None] & mask_k[None, :])

    @triton.jit
    def _grouped_gemm_bwd_dw_fused_mini_adamw_kernel(
        DY_ptr,
        X_ptr,
        W_ptrs_ptr,
        MQ_ptrs_ptr,
        MS_ptrs_ptr,
        V_ptrs_ptr,
        NORM_SQ_ptr,
        OFFS_ptr,
        N_out,
        K_in,
        stride_dym,
        stride_dyn,
        stride_xm,
        stride_xk,
        beta1,
        beta2,
        one_minus_beta1,
        one_minus_beta2,
        wd_mult,
        step_size,
        inv_sqrt_bc2,
        eps,
        grad_scale,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        EVEN_N: tl.constexpr,
        W_CODE: tl.constexpr,
        TRACK_NORM: tl.constexpr,
    ):
        """Fused MoE ``dW = dY^T @ X`` + in-register ``MiniAdamW`` weight update.

        Eliminates allocating, writing, and re-reading ``dw_all`` (4.76 GB HBM on
        MoE 1B) AND eliminates ~1,008 separate per-expert optimizer launches!
        Requires ``K_in % BK == 0`` and ``MiniAdamW.block_size == BK`` so every
        row of the ``[BN, BK]`` accumulator maps 1-to-1 to a MiniAdamW block.
        """
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_e = tl.program_id(2)

        m_start = tl.load(OFFS_ptr + pid_e)
        m_end = tl.load(OFFS_ptr + pid_e + 1)

        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < N_out
        offs_k = pid_k * BK + tl.arange(0, BK)

        acc = tl.zeros((BN, BK), dtype=tl.float32)
        m = m_start
        m_full_end = m_start + ((m_end - m_start) // BM) * BM
        while m < m_full_end:
            offs_m = m + tl.arange(0, BM)
            if EVEN_N:
                dy_t = tl.load(DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn)
            else:
                dy_t = tl.load(
                    DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                    mask=mask_n[None, :],
                    other=0.0,
                )
            x_t = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
            acc += tl.dot(tl.trans(dy_t), x_t, out_dtype=tl.float32)
            m += BM

        if m < m_end:
            offs_m = m + tl.arange(0, BM)
            mask_m = offs_m < m_end
            dy_t = tl.load(
                DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                mask=mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :]),
                other=0.0,
            )
            x_t = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            )
            acc += tl.dot(tl.trans(dy_t), x_t, out_dtype=tl.float32)

        if TRACK_NORM:
            gsq = tl.sum(acc * acc) if EVEN_N else tl.sum(tl.where(mask_n[:, None], acc * acc, 0.0))
            slot = (pid_e * 67 + pid_n * 17 + pid_k) & 1023
            tl.atomic_add(NORM_SQ_ptr + slot, gsq)

        acc = acc * grad_scale

        # Load MiniAdamW block states and update m, v BEFORE loading p (reduces register pressure).
        w_ptr = tl.load(W_ptrs_ptr + pid_e).to(
            tl.pointer_type(tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16))
        )
        mq_ptr = tl.load(MQ_ptrs_ptr + pid_e).to(tl.pointer_type(tl.int8))
        ms_ptr = tl.load(MS_ptrs_ptr + pid_e).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + pid_e).to(tl.pointer_type(tl.float32))

        flat_offs = offs_n[:, None] * K_in + offs_k[None, :]
        blk_ids = offs_n * (K_in // BK) + pid_k

        if EVEN_N:
            mq = tl.load(mq_ptr + flat_offs).to(tl.float32)
            ms = tl.load(ms_ptr + blk_ids).to(tl.float32)
            v_prev = tl.load(v_ptr + blk_ids).to(tl.float32)
        else:
            mq = tl.load(mq_ptr + flat_offs, mask=mask_n[:, None], other=0).to(tl.float32)
            ms = tl.load(ms_ptr + blk_ids, mask=mask_n, other=1.0).to(tl.float32)
            v_prev = tl.load(v_ptr + blk_ids, mask=mask_n, other=0.0).to(tl.float32)

        g_sq_mean = tl.sum(acc * acc, axis=1) * (1.0 / BK)
        v = beta2 * v_prev + one_minus_beta2 * g_sq_mean
        if EVEN_N:
            tl.store(v_ptr + blk_ids, v)
        else:
            tl.store(v_ptr + blk_ids, v, mask=mask_n)

        acc = beta1 * (mq * ms[:, None]) + one_minus_beta1 * acc
        new_ms = tl.maximum(tl.max(tl.abs(acc), axis=1) / 127.0, 1e-12)
        m_scaled = acc / new_ms[:, None]
        m_round = tl.where(m_scaled >= 0.0, tl.floor(m_scaled + 0.5), tl.ceil(m_scaled - 0.5))
        new_mq = tl.minimum(tl.maximum(m_round, -127.0), 127.0).to(tl.int8)
        if EVEN_N:
            tl.store(mq_ptr + flat_offs, new_mq)
            tl.store(ms_ptr + blk_ids, new_ms)
            p = tl.load(w_ptr + flat_offs).to(tl.float32)
        else:
            tl.store(mq_ptr + flat_offs, new_mq, mask=mask_n[:, None])
            tl.store(ms_ptr + blk_ids, new_ms, mask=mask_n)
            p = tl.load(w_ptr + flat_offs, mask=mask_n[:, None], other=0.0).to(tl.float32)

        inv_denom = 1.0 / (tl.sqrt(v) * inv_sqrt_bc2 + eps)
        p_new = p * wd_mult - (step_size * inv_denom[:, None]) * acc
        p_out = p_new.to(tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16))
        if EVEN_N:
            tl.store(w_ptr + flat_offs, p_out)
        else:
            tl.store(w_ptr + flat_offs, p_out, mask=mask_n[:, None])

    @triton.jit
    def _moe_inv_perm_kernel(ORDER_ptr, INV_ptr, M, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < M
        src = tl.load(ORDER_ptr + offs, mask=mask, other=0)
        tl.store(INV_ptr + src, offs.to(tl.int32), mask=mask)

    @triton.jit
    def _moe_gather_fwd_kernel(
        X_ptr,
        ORDER_ptr,
        OUT_ptr,
        M_total,
        H,
        stride_xm,
        stride_om,
        K_EFF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_H: tl.constexpr,
        EVEN_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M_total
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        ord_vals = tl.load(ORDER_ptr + offs_m, mask=mask_m, other=0)
        tok_ids = ord_vals // K_EFF
        if EVEN_H:
            vals = tl.load(
                X_ptr + tok_ids[:, None] * stride_xm + offs_h[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            tl.store(
                OUT_ptr + offs_m[:, None] * stride_om + offs_h[None, :],
                vals.to(OUT_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )
        else:
            mask_h = offs_h < H
            mask = mask_m[:, None] & mask_h[None, :]
            vals = tl.load(
                X_ptr + tok_ids[:, None] * stride_xm + offs_h[None, :],
                mask=mask,
                other=0.0,
            )
            tl.store(
                OUT_ptr + offs_m[:, None] * stride_om + offs_h[None, :],
                vals.to(OUT_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _moe_gather_bwd_kernel(
        DOUT_ptr,
        INV_ptr,
        DX_ptr,
        N_tok,
        H,
        stride_dm,
        stride_xm,
        K_EFF: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
        EVEN_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < N_tok
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
        for k in range(K_EFF):
            slots = tl.load(INV_ptr + offs_t * K_EFF + k, mask=mask_t, other=0)
            if EVEN_H:
                v = tl.load(
                    DOUT_ptr + slots[:, None] * stride_dm + offs_h[None, :],
                    mask=mask_t[:, None],
                    other=0.0,
                ).to(tl.float32)
            else:
                v = tl.load(
                    DOUT_ptr + slots[:, None] * stride_dm + offs_h[None, :],
                    mask=mask_t[:, None] & mask_h[None, :],
                    other=0.0,
                ).to(tl.float32)
            acc += v
        if EVEN_H:
            tl.store(
                DX_ptr + offs_t[:, None] * stride_xm + offs_h[None, :],
                acc.to(DX_ptr.dtype.element_ty),
                mask=mask_t[:, None],
            )
        else:
            tl.store(
                DX_ptr + offs_t[:, None] * stride_xm + offs_h[None, :],
                acc.to(DX_ptr.dtype.element_ty),
                mask=mask_t[:, None] & mask_h[None, :],
            )

    @triton.jit
    def _moe_combine_fwd_kernel(
        EXP_ptr,
        W_ptr,
        INV_ptr,
        OUT_ptr,
        N_tok,
        H,
        stride_em,
        stride_om,
        K_EFF: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
        EVEN_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < N_tok
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
        for k in range(K_EFF):
            idx_tk = offs_t * K_EFF + k
            slots = tl.load(INV_ptr + idx_tk, mask=mask_t, other=0)
            wk = tl.load(W_ptr + idx_tk, mask=mask_t, other=0.0).to(tl.float32)
            if EVEN_H:
                v = tl.load(
                    EXP_ptr + slots[:, None] * stride_em + offs_h[None, :],
                    mask=mask_t[:, None],
                    other=0.0,
                ).to(tl.float32)
            else:
                v = tl.load(
                    EXP_ptr + slots[:, None] * stride_em + offs_h[None, :],
                    mask=mask_t[:, None] & mask_h[None, :],
                    other=0.0,
                ).to(tl.float32)
            acc += wk[:, None] * v
        if EVEN_H:
            tl.store(
                OUT_ptr + offs_t[:, None] * stride_om + offs_h[None, :],
                acc.to(OUT_ptr.dtype.element_ty),
                mask=mask_t[:, None],
            )
        else:
            tl.store(
                OUT_ptr + offs_t[:, None] * stride_om + offs_h[None, :],
                acc.to(OUT_ptr.dtype.element_ty),
                mask=mask_t[:, None] & mask_h[None, :],
            )

    @triton.jit
    def _moe_combine_bwd_kernel(
        DOUT_ptr,
        EXP_ptr,
        W_ptr,
        INV_ptr,
        DEXP_ptr,
        DW_ptr,
        N_tok,
        H,
        stride_dom,
        stride_em,
        stride_dem,
        K_EFF: tl.constexpr,
        COMPUTE_DEXP: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < N_tok
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        mask = mask_t[:, None] & mask_h[None, :]

        dout = tl.load(
            DOUT_ptr + offs_t[:, None] * stride_dom + offs_h[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        for k in range(K_EFF):
            idx_tk = offs_t * K_EFF + k
            slots = tl.load(INV_ptr + idx_tk, mask=mask_t, other=0)
            if COMPUTE_DEXP:
                wk = tl.load(W_ptr + idx_tk, mask=mask_t, other=0.0).to(tl.float32)
                dexp = dout * wk[:, None]
                tl.store(
                    DEXP_ptr + slots[:, None] * stride_dem + offs_h[None, :],
                    dexp.to(DEXP_ptr.dtype.element_ty),
                    mask=mask,
                )
            if COMPUTE_DW:
                e_val = tl.load(
                    EXP_ptr + slots[:, None] * stride_em + offs_h[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                dw_k = tl.sum(tl.where(mask, dout * e_val, 0.0), axis=1)
                tl.store(DW_ptr + idx_tk, dw_k.to(DW_ptr.dtype.element_ty), mask=mask_t)

    @triton.jit
    def _moe_decode_gate_up_swiglu_kernel(
        X_ptr,
        TOPK_IDX_ptr,
        GU_PTRS_ptr,
        GU_SPTRS_ptr,
        ACT_ptr,
        I,
        H,
        stride_wn,
        IS_INT8: tl.constexpr,
        W_CODE: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_i = tl.program_id(1)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I

        e_idx = tl.load(TOPK_IDX_ptr + pid_k)
        w_addr = tl.load(GU_PTRS_ptr + e_idx)
        w_ptr = w_addr.to(
            tl.pointer_type(
                tl.int8
                if IS_INT8
                else (tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16))
            )
        )

        acc_g = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_I,), dtype=tl.float32)
        for k_start in range(0, H, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < H
            x_vec = tl.load(
                X_ptr + offs_k, mask=mask_k, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            wg = tl.load(
                w_ptr + offs_i[:, None] * stride_wn + offs_k[None, :],
                mask=mask_i[:, None] & mask_k[None, :],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            wu = tl.load(
                w_ptr + (I + offs_i[:, None]) * stride_wn + offs_k[None, :],
                mask=mask_i[:, None] & mask_k[None, :],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            acc_g += tl.sum(wg * x_vec[None, :], axis=1)
            acc_u += tl.sum(wu * x_vec[None, :], axis=1)

        if IS_INT8:
            s_addr = tl.load(GU_SPTRS_ptr + e_idx)
            s_ptr = s_addr.to(
                tl.pointer_type(
                    tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16)
                )
            )
            acc_g *= tl.load(s_ptr + offs_i, mask=mask_i, other=1.0).to(tl.float32)
            acc_u *= tl.load(s_ptr + I + offs_i, mask=mask_i, other=1.0).to(tl.float32)

        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(ACT_ptr + pid_k * I + offs_i, act.to(ACT_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _moe_decode_down_accum_kernel(
        ACT_ptr,
        TOPK_IDX_ptr,
        TOPK_W_ptr,
        DN_PTRS_ptr,
        DN_SPTRS_ptr,
        OUT_ptr,
        H,
        I,
        stride_wn,
        K_EFF: tl.constexpr,
        IS_INT8: tl.constexpr,
        W_CODE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k_i in range(K_EFF):
            e_idx = tl.load(TOPK_IDX_ptr + k_i)
            w_k = tl.load(TOPK_W_ptr + k_i).to(tl.float32)
            w_addr = tl.load(DN_PTRS_ptr + e_idx)
            w_ptr = w_addr.to(
                tl.pointer_type(
                    tl.int8
                    if IS_INT8
                    else (tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16))
                )
            )
            acc_e = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for i_start in range(0, I, BLOCK_K):
                offs_i = i_start + tl.arange(0, BLOCK_K)
                mask_i = offs_i < I
                a_vec = tl.load(
                    ACT_ptr + k_i * I + offs_i,
                    mask=mask_i,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                wd = tl.load(
                    w_ptr + offs_h[:, None] * stride_wn + offs_i[None, :],
                    mask=mask_h[:, None] & mask_i[None, :],
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc_e += tl.sum(wd * a_vec[None, :], axis=1)

            if IS_INT8:
                s_addr = tl.load(DN_SPTRS_ptr + e_idx)
                s_ptr = s_addr.to(
                    tl.pointer_type(
                        tl.float32 if W_CODE == 0 else (tl.bfloat16 if W_CODE == 1 else tl.float16)
                    )
                )
                acc_e *= tl.load(s_ptr + offs_h, mask=mask_h, other=1.0).to(tl.float32)
            acc += w_k * acc_e

        tl.store(OUT_ptr + offs_h, acc.to(OUT_ptr.dtype.element_ty), mask=mask_h)


def _num_persistent_ctas(device: torch.device, mult: int = 3) -> int:
    try:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        return max(32, sms * mult)
    except Exception:
        return 24 * mult


def _try_get_inplace_dw_buf(
    weights: tuple[torch.Tensor, ...],
    E: int,
    N_out: int,
    K_in: int,
    needs_w: tuple[bool, ...],
) -> torch.Tensor | None:
    if not _INPLACE_GRAD_ACCUM:
        return None
    if torch.is_grad_enabled() or not all(needs_w):
        return None
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return None
    w0 = weights[0]
    g0 = w0.grad
    if (
        g0 is None
        or g0.shape != (N_out, K_in)
        or not g0.is_contiguous()
        or g0.dtype != w0.dtype
        or g0.device != w0.device
    ):
        return None
    expert_elems = N_out * K_in
    expert_bytes = expert_elems * w0.element_size()
    base_ptr = g0.data_ptr()
    storage = g0.untyped_storage()
    if storage.nbytes() < (g0.storage_offset() + E * expert_elems) * w0.element_size():
        return None
    for e in range(E):
        w = weights[e]
        g = w.grad
        if (
            g is None
            or g.data_ptr() != base_ptr + e * expert_bytes
            or g.shape != (N_out, K_in)
            or not g.is_contiguous()
            or getattr(w, "_backward_hooks", None)
            or getattr(w, "_backward_pre_hooks", None)
        ):
            return None
    buf = torch.empty(0, device=w0.device, dtype=w0.dtype)
    buf.set_(storage, g0.storage_offset(), (E, N_out, K_in))
    return buf


class _TritonGroupedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        offs: torch.Tensor,
        w_ptrs: torch.Tensor,
        *weights: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        E = len(weights)
        N_out, K_in = weights[0].shape
        w_code = _dtype_code(weights[0].dtype)
        y = torch.empty((x_c.size(0), N_out), device=x_c.device, dtype=x_c.dtype)

        if x_c.size(0) > 0:
            avg_m = x_c.size(0) // max(1, E)
            if w_code == 0:
                bm, bn, bk, gm, nw, ns, mult = 64, 128, 32, 4, 4, 3, 3
            elif avg_m >= 160:
                if N_out > K_in and (N_out % 128 == 0):
                    bm, bn, bk, gm, nw, ns, mult = 128, 128, 32, 4, 4, 3, 2
                else:
                    bm, bn, bk, gm, nw, ns, mult = 128, 64, 64, 4, 4, 3, 2
            else:
                bm, bn, bk, gm, nw, ns, mult = 64, 64, 64, 1, 4, 3, 3
            n_ctas = _num_persistent_ctas(x_c.device, mult=mult)
            _persistent_grouped_gemm_fwd_kernel[(n_ctas,)](
                x_c,
                w_ptrs,
                offs,
                y,
                N_out,
                K_in,
                x_c.stride(0),
                x_c.stride(1),
                weights[0].stride(0),
                weights[0].stride(1),
                y.stride(0),
                y.stride(1),
                E=E,
                NUM_CTAS=n_ctas,
                BM=bm,
                BN=bn,
                BK=bk,
                GROUP_M=gm,
                EVEN_K=(K_in % bk == 0),
                EVEN_N=(N_out % bn == 0),
                W_CODE=w_code,
                num_warps=nw,
                num_stages=ns,
            )

        ctx.save_for_backward(x_c, offs, w_ptrs, *weights)
        ctx.w_code = w_code
        ctx.N_out = N_out
        ctx.K_in = K_in
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        x_c, offs, w_ptrs = saved[0], saved[1], saved[2]
        weights = saved[3:]
        E = len(weights)
        N_out, K_in = ctx.N_out, ctx.K_in
        w_code = ctx.w_code

        dy = grad_output.to(x_c.dtype).contiguous()
        needs_x = bool(ctx.needs_input_grad[0])
        needs_w = ctx.needs_input_grad[3:]
        needs_any_w = any(needs_w)

        dx = None
        if needs_x:
            dx = torch.empty_like(x_c)
            if x_c.size(0) > 0:
                avg_m = x_c.size(0) // max(1, E)
                if w_code == 0:
                    if N_out > K_in:
                        bm, bk, bn, gm, nw, ns, mult = 128, 64, 64, 4, 4, 3, 2
                    else:
                        bm, bk, bn, gm, nw, ns, mult = 64, 128, 32, 1, 4, 4, 2
                elif avg_m >= 96:
                    if K_in % 128 == 0:
                        bm, bk, bn, gm, nw, ns, mult = 128, 128, 32, 4, 4, 3, 2
                    else:
                        bm, bk, bn, gm, nw, ns, mult = 128, 64, 32, 4, 4, 3, 3
                else:
                    bm, bk, bn, gm, nw, ns, mult = 64, 128, 32, 1, 4, 4, 2
                n_ctas = _num_persistent_ctas(x_c.device, mult=mult)
                _persistent_grouped_gemm_bwd_dx_kernel[(n_ctas,)](
                    dy,
                    w_ptrs,
                    offs,
                    dx,
                    N_out,
                    K_in,
                    dy.stride(0),
                    dy.stride(1),
                    weights[0].stride(0),
                    weights[0].stride(1),
                    dx.stride(0),
                    dx.stride(1),
                    E=E,
                    NUM_CTAS=n_ctas,
                    BM=bm,
                    BK=bk,
                    BN=bn,
                    GROUP_M=gm,
                    EVEN_N=(N_out % bn == 0),
                    EVEN_K=(K_in % bk == 0),
                    W_CODE=w_code,
                    num_warps=nw,
                    num_stages=ns,
                )

        if not needs_any_w:
            return (dx, None, None) + (None,) * E

        # Ultra-fast fused bwd_dw + MiniAdamW epilogue: skips dw_all allocation/HBM write+read
        # and ~1,008 separate per-expert optimizer kernel launches when MiniAdamW(in_backward=True).
        fused_opt = _ACTIVE_FUSED_MOE_OPT
        if (
            fused_opt is not None
            and all(needs_w)
            and not torch.is_grad_enabled()
            and not (torch.distributed.is_available() and torch.distributed.is_initialized())
            and weights[0].grad is None
        ):
            fused_pack = fused_opt._get_fused_moe_pack(weights, K_in)
            if fused_pack is not None:
                (
                    mq_ptrs, ms_ptrs, v_ptrs,
                    beta1, beta2, omb1, omb2, wd_mult, step_size, inv_sqrt_bc2, eps, g_scale,
                    norm_sq_buf, bk_opt,
                ) = fused_pack
                bn_f = 64 if (N_out % 64 == 0) else 32
                bm_f = 64
                ns_f = 3 if bk_opt >= 128 else 2
                track_n = norm_sq_buf is not None
                nsq_ptr = norm_sq_buf if track_n else ms_ptrs
                _grouped_gemm_bwd_dw_fused_mini_adamw_kernel[(triton.cdiv(N_out, bn_f), K_in // bk_opt, E)](
                    dy, x_c,
                    w_ptrs, mq_ptrs, ms_ptrs, v_ptrs, nsq_ptr, offs,
                    N_out, K_in,
                    dy.stride(0), dy.stride(1), x_c.stride(0), x_c.stride(1),
                    beta1, beta2, omb1, omb2, wd_mult, step_size, inv_sqrt_bc2, eps, g_scale,
                    BM=bm_f, BN=bn_f, BK=bk_opt,
                    EVEN_N=(N_out % bn_f == 0),
                    W_CODE=w_code,
                    TRACK_NORM=track_n,
                    num_warps=4,
                    num_stages=ns_f,
                )
                fused_opt._in_bwd_stepped = True
                return (dx, None, None) + (None,) * E

        inplace_buf = _try_get_inplace_dw_buf(weights, E, N_out, K_in, needs_w)
        accum = inplace_buf is not None
        dw_all = inplace_buf if accum else torch.empty(
            (E, N_out, K_in), device=x_c.device, dtype=weights[0].dtype
        )
        if N_out > K_in:
            if w_code != 0 and K_in % 256 == 0:
                bm, bn, bk, n_warps, n_stages = 64, 64, 256, 4, 2
            elif w_code == 0:
                bm, bn, bk, n_warps, n_stages = 64, 128, 64, 4, 3
            else:
                bm, bn, bk, n_warps, n_stages = 64, 64, 64, 4, 3
        else:
            if N_out % 128 == 0 and K_in % 128 == 0:
                bm, bn, bk, n_warps, n_stages = 64, 128, 128, 4, 3
            elif K_in % 128 == 0:
                bm, bn, bk, n_warps, n_stages = 32, 64, 128, 4, 3
            else:
                bm, bn, bk, n_warps, n_stages = 64, 64, 64, 4, 3
        _grouped_gemm_bwd_dw_contig_kernel[(triton.cdiv(N_out, bn), triton.cdiv(K_in, bk), E)](
            dy,
            x_c,
            dw_all,
            offs,
            N_out,
            K_in,
            dy.stride(0),
            dy.stride(1),
            x_c.stride(0),
            x_c.stride(1),
            dw_all.stride(0),
            dw_all.stride(1),
            dw_all.stride(2),
            BM=bm,
            BN=bn,
            BK=bk,
            EVEN_N=(N_out % bn == 0),
            EVEN_K=(K_in % bk == 0),
            DW_CODE=w_code,
            ACCUM=accum,
            num_warps=n_warps,
            num_stages=n_stages,
        )
        if accum:
            return (dx, None, None) + (None,) * E
        dws = dw_all.unbind(0)
        grad_ws = tuple(
            dw if need else None for dw, need in zip(dws, needs_w)
        )
        return (dx, None, None) + grad_ws


def triton_moe_inv_perm(order: torch.Tensor) -> torch.Tensor:
    """Compute ``inv_order[order[i]] = i`` (int32) in a single coalesced Triton kernel."""
    M = order.numel()
    inv = torch.empty(M, device=order.device, dtype=torch.int32)
    if M > 0:
        _moe_inv_perm_kernel[(triton.cdiv(M, 1024),)](order, inv, M, BLOCK=1024, num_warps=4)
    return inv


class _TritonMoEGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        order: torch.Tensor,
        inv_order: torch.Tensor,
        k_eff: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        N_tok, H = x_c.shape
        M = order.numel()
        out = torch.empty((M, H), device=x_c.device, dtype=out_dtype)
        if M > 0 and H > 0:
            BH = 128 if H >= 128 else 64
            _moe_gather_fwd_kernel[(triton.cdiv(M, 16), triton.cdiv(H, BH))](
                x_c, order, out, M, H, x_c.stride(0), out.stride(0),
                K_EFF=k_eff, BLOCK_M=16, BLOCK_H=BH, EVEN_H=(H % BH == 0),
                num_warps=4,
            )
        ctx.save_for_backward(inv_order)
        ctx.N_tok = N_tok
        ctx.H = H
        ctx.k_eff = k_eff
        ctx.x_dtype = x_c.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        (inv_order,) = ctx.saved_tensors
        N_tok, H, k_eff = ctx.N_tok, ctx.H, ctx.k_eff
        dg = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty((N_tok, H), device=dg.device, dtype=ctx.x_dtype)
        if N_tok > 0 and H > 0:
            BH = 128 if H >= 128 else 64
            _moe_gather_bwd_kernel[(triton.cdiv(N_tok, 16), triton.cdiv(H, BH))](
                dg, inv_order, dx, N_tok, H, dg.stride(0), dx.stride(0),
                K_EFF=k_eff, BLOCK_T=16, BLOCK_H=BH, EVEN_H=(H % BH == 0),
                num_warps=4,
            )
        return dx, None, None, None, None


class _TritonMoEWeightedCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        topk_weights: torch.Tensor,
        inv_order: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        e_c = expert_out if expert_out.stride(-1) == 1 else expert_out.contiguous()
        w_c = topk_weights.contiguous()
        N_tok, k_eff = w_c.shape
        H = e_c.size(1)
        out = torch.empty((N_tok, H), device=e_c.device, dtype=out_dtype)
        if N_tok > 0 and H > 0:
            BH = 128 if H >= 128 else 64
            _moe_combine_fwd_kernel[(triton.cdiv(N_tok, 16), triton.cdiv(H, BH))](
                e_c, w_c, inv_order, out, N_tok, H, e_c.stride(0), out.stride(0),
                K_EFF=k_eff, BLOCK_T=16, BLOCK_H=BH, EVEN_H=(H % BH == 0),
                num_warps=4,
            )
        ctx.save_for_backward(e_c, w_c, inv_order)
        ctx.k_eff = k_eff
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        e_c, w_c, inv_order = ctx.saved_tensors
        N_tok, k_eff = w_c.shape
        H = e_c.size(1)
        need_e = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_e or need_w):
            return None, None, None, None
        dg = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        de = torch.empty_like(e_c) if need_e else e_c
        dw = torch.empty_like(w_c) if need_w else w_c
        if N_tok > 0 and H > 0:
            BH_full = triton.next_power_of_2(H)
            block_t = 8 if BH_full <= 512 else (4 if BH_full <= 1024 else 2)
            _moe_combine_bwd_kernel[(triton.cdiv(N_tok, block_t),)](
                dg, e_c, w_c, inv_order, de, dw,
                N_tok, H, dg.stride(0), e_c.stride(0), de.stride(0),
                K_EFF=k_eff,
                COMPUTE_DEXP=need_e,
                COMPUTE_DW=need_w,
                BLOCK_T=block_t,
                BLOCK_H=BH_full,
                num_warps=4 if BH_full <= 1024 else 8,
            )
        return (de if need_e else None), (dw if need_w else None), None, None


def triton_moe_gather(
    x: torch.Tensor,
    order: torch.Tensor,
    inv_order: torch.Tensor,
    k_eff: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-atomic sorted token gather (fwd) + inverse-permutation sum (bwd)."""
    if not (torch.is_grad_enabled() and x.requires_grad):
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        H = x_c.size(1)
        M = order.numel()
        out = torch.empty((M, H), device=x_c.device, dtype=out_dtype)
        if M > 0 and H > 0:
            BH = 128 if H >= 128 else 64
            _moe_gather_fwd_kernel[(triton.cdiv(M, 16), triton.cdiv(H, BH))](
                x_c, order, out, M, H, x_c.stride(0), out.stride(0),
                K_EFF=k_eff, BLOCK_M=16, BLOCK_H=BH, EVEN_H=(H % BH == 0),
                num_warps=4,
            )
        return out
    return _TritonMoEGatherFn.apply(x, order, inv_order, k_eff, out_dtype)


def triton_moe_weighted_combine(
    expert_out: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_order: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-atomic fused weighted MoE unpermute+combine (fwd + bwd)."""
    if not (torch.is_grad_enabled() and (expert_out.requires_grad or topk_weights.requires_grad)):
        e_c = expert_out if expert_out.stride(-1) == 1 else expert_out.contiguous()
        w_c = topk_weights.contiguous()
        N_tok, k_eff = w_c.shape
        H = e_c.size(1)
        out = torch.empty((N_tok, H), device=e_c.device, dtype=out_dtype)
        if N_tok > 0 and H > 0:
            BH = 128 if H >= 128 else 64
            _moe_combine_fwd_kernel[(triton.cdiv(N_tok, 16), triton.cdiv(H, BH))](
                e_c, w_c, inv_order, out, N_tok, H, e_c.stride(0), out.stride(0),
                K_EFF=k_eff, BLOCK_T=16, BLOCK_H=BH, EVEN_H=(H % BH == 0),
                num_warps=4,
            )
        return out
    return _TritonMoEWeightedCombineFn.apply(expert_out, topk_weights, inv_order, out_dtype)


def weights_support_triton_grouped_moe(weights: list[torch.Tensor]) -> bool:
    if not (_HAS_TRITON and weights):
        return False
    dt = weights[0].dtype
    if dt not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    ref_shape = weights[0].shape
    ref_stride = weights[0].stride()
    return all(
        w.is_cuda and w.dtype == dt and w.shape == ref_shape and w.stride() == ref_stride and w.is_contiguous()
        for w in weights
    )


def can_use_triton_grouped_moe(x: torch.Tensor, weights: list[torch.Tensor]) -> bool:
    if not (_HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
        return False
    return weights_support_triton_grouped_moe(weights)


def triton_grouped_linear(
    x: torch.Tensor,
    offs: torch.Tensor,
    w_ptrs: torch.Tensor,
    weights: list[torch.Tensor],
) -> torch.Tensor:
    """Apply per-expert linear ``Y_e = X_e @ W_e^T`` for all experts in one Triton launch."""
    return _TritonGroupedLinearFn.apply(x, offs, w_ptrs, *weights)


def triton_grouped_w8a16_linear(
    x: torch.Tensor,
    offs: torch.Tensor,
    w_ptrs: torch.Tensor,
    s_ptrs: torch.Tensor,
    *,
    E: int,
    N_out: int,
    K_in: int,
    scale_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply per-expert W8A16 linear ``Y_e = X_e @ (W_e * S_e)^T`` without dequantizing weights."""
    x_c = x.contiguous()
    s_code = _dtype_code(scale_dtype)
    y = torch.empty((x_c.size(0), N_out), device=x_c.device, dtype=x_c.dtype)
    if x_c.size(0) > 0:
        n_ctas = _num_persistent_ctas(x_c.device)
        _persistent_grouped_w8a16_gemm_fwd_kernel[(n_ctas,)](
            x_c,
            w_ptrs,
            s_ptrs,
            offs,
            y,
            N_out,
            K_in,
            x_c.stride(0),
            x_c.stride(1),
            K_in,
            1,
            y.stride(0),
            y.stride(1),
            E=E,
            NUM_CTAS=n_ctas,
            BM=32,
            BN=64,
            BK=64,
            S_CODE=s_code,
            num_warps=4,
            num_stages=3,
        )
    return y


def triton_moe_decode_single(
    x: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gu_ptrs: torch.Tensor,
    dn_ptrs: torch.Tensor,
    *,
    H: int,
    I: int,
    is_int8: bool,
    w_code: int,
    gu_scale_ptrs: torch.Tensor | None = None,
    dn_scale_ptrs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync single-token MoE inference via fused pointer-table GEMV + SwiGLU."""
    k_eff = topk_indices.numel()
    x_1d = x.reshape(H) if x.is_contiguous() else x.contiguous().reshape(H)
    act = torch.empty((k_eff, I), device=x.device, dtype=x.dtype)
    out = torch.empty((1, H), device=x.device, dtype=x.dtype)

    BLOCK_I = 8 if I >= 256 else 16
    BLOCK_K_GU = 256 if H >= 256 else (128 if H >= 128 else 64)
    gs_ptrs = gu_scale_ptrs if is_int8 else gu_ptrs
    _moe_decode_gate_up_swiglu_kernel[(k_eff, triton.cdiv(I, BLOCK_I))](
        x_1d, topk_indices, gu_ptrs, gs_ptrs, act,
        I, H, H,
        IS_INT8=is_int8, W_CODE=w_code,
        BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K_GU,
        num_warps=4,
    )

    BLOCK_H = 8 if H <= 512 else 16
    BLOCK_K_DN = 128 if I >= 128 else 64
    ds_ptrs = dn_scale_ptrs if is_int8 else dn_ptrs
    _moe_decode_down_accum_kernel[(triton.cdiv(H, BLOCK_H),)](
        act, topk_indices, topk_weights, dn_ptrs, ds_ptrs, out,
        H, I, I,
        K_EFF=k_eff, IS_INT8=is_int8, W_CODE=w_code,
        BLOCK_H=BLOCK_H, BLOCK_K=BLOCK_K_DN,
        num_warps=4,
    )
    return out
