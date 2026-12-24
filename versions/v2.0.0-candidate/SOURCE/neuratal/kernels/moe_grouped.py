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

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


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
                            other=0.0,
                        ).to(x_tile.dtype)
                        acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32)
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
                    m_tid = tile_idx // num_k
                    k_tid = tile_idx % num_k
                    offs_m = m_start + m_tid * BM + tl.arange(0, BM)
                    mask_m = offs_m < m_end
                    offs_k = k_tid * BK + tl.arange(0, BK)
                    mask_k = offs_k < K_in
                    acc = tl.zeros((BM, BK), dtype=tl.float32)
                    for n in range(0, N_out, BN):
                        offs_n = n + tl.arange(0, BN)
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
        DW_CODE: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        m_start = tl.load(OFFS_ptr + pid_e)
        m_end = tl.load(OFFS_ptr + pid_e + 1)
        dw_base = DW_ptr + pid_e * stride_dwe

        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < N_out
        offs_k = pid_k * BK + tl.arange(0, BK)
        mask_k = offs_k < K_in

        acc = tl.zeros((BN, BK), dtype=tl.float32)
        m = m_start
        while m < m_end:
            offs_m = m + tl.arange(0, BM)
            mask_m = offs_m < m_end
            dy_t = tl.load(
                DY_ptr + offs_m[:, None] * stride_dym + offs_n[None, :] * stride_dyn,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            )
            x_t = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc += tl.dot(tl.trans(dy_t), x_t, out_dtype=tl.float32)
            m += BM

        out_val = acc.to(
            tl.float32 if DW_CODE == 0 else (tl.bfloat16 if DW_CODE == 1 else tl.float16)
        )
        tl.store(
            dw_base + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk,
            out_val,
            mask=mask_n[:, None] & mask_k[None, :],
        )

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


def _num_persistent_ctas(device: torch.device) -> int:
    try:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        return max(32, sms * 3)
    except Exception:
        return 72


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
            n_ctas = _num_persistent_ctas(x_c.device)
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
                BM=64,
                BN=64,
                BK=64,
                W_CODE=w_code,
                num_warps=4,
                num_stages=3,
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
        needs_any_w = any(ctx.needs_input_grad[3:])

        dx = None
        if needs_x:
            dx = torch.empty_like(x_c)
            if x_c.size(0) > 0:
                n_ctas = _num_persistent_ctas(x_c.device)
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
                    BM=64,
                    BK=64,
                    BN=64,
                    W_CODE=w_code,
                    num_warps=4,
                    num_stages=3,
                )

        if not needs_any_w:
            return (dx, None, None) + (None,) * E

        # Single contiguous [E, N_out, K_in] grad buffer -> zero per-expert allocs & zero H2D pointer sync!
        # When N_out > K_in (e.g. gate_up), large BK=256 cuts redundant L2/DRAM reloads of dy [M, N_out] in half.
        dw_all = torch.empty((E, N_out, K_in), device=x_c.device, dtype=weights[0].dtype)
        if N_out > K_in:
            bm, bn, bk, n_warps, n_stages = 64, 64, 256, 4, 2
        else:
            bm, bn, bk, n_warps, n_stages = 64, 64, 64, 4, 3
        _grouped_gemm_bwd_dw_contig_kernel[(E, triton.cdiv(N_out, bn), triton.cdiv(K_in, bk))](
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
            DW_CODE=w_code,
            num_warps=n_warps,
            num_stages=n_stages,
        )
        dws = dw_all.unbind(0)
        grad_ws = tuple(
            dw if need else None for dw, need in zip(dws, ctx.needs_input_grad[3:])
        )
        return (dx, None, None) + grad_ws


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

    BLOCK_I = 16
    BLOCK_K_GU = 128 if H >= 128 else 64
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
