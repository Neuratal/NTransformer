# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton kernels for mHC stream mixing (pre & post, forward + backward).

Replaces tiny ``[B*T, n, n] @ [B*T, n, D]`` cuBLAS ``bmm`` calls (which fall far
below Tensor Core minimum tile size and launch 200+ tiny GEMMs/step) with
bandwidth-bound register-resident vector FMAs for ``n in (2, 4, 8)``.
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
    def _mhc_pre_fwd_kernel(
        S_ptr,
        HPRE_ptr,
        OUT_ptr,
        M,
        D,
        N: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < D

        acc = tl.zeros((BD,), dtype=tl.float32)
        base_s = pid_m * (N * D)
        base_h = pid_m * N
        for i in range(N):
            hi = tl.load(HPRE_ptr + base_h + i).to(tl.float32)
            si = tl.load(S_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += hi * si
        tl.store(OUT_ptr + pid_m * D + offs_d, acc.to(OUT_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _mhc_pre_bwd_kernel(
        S_ptr,
        HPRE_ptr,
        DOUT_ptr,
        DS_ptr,
        DHPRE_ptr,
        M,
        D,
        N: tl.constexpr,
        BD: tl.constexpr,
    ):
        # Single block over full D (BD >= D) avoids atomics for dH_pre!
        pid_m = tl.program_id(0)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D

        dout = tl.load(DOUT_ptr + pid_m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        base_s = pid_m * (N * D)
        base_h = pid_m * N
        for i in range(N):
            hi = tl.load(HPRE_ptr + base_h + i).to(tl.float32)
            si = tl.load(S_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(DS_ptr + base_s + i * D + offs_d, (hi * dout).to(DS_ptr.dtype.element_ty), mask=mask_d)
            dh = tl.sum(tl.where(mask_d, si * dout, 0.0), axis=0)
            tl.store(DHPRE_ptr + base_h + i, dh)

    @triton.jit
    def _mhc_post_fwd_kernel(
        S_ptr,
        SUB_ptr,
        HPOST_ptr,
        HRES_ptr,
        OUT_ptr,
        M,
        D,
        N: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < D

        sub = tl.load(SUB_ptr + pid_m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        base_s = pid_m * (N * D)
        base_hp = pid_m * N
        base_hr = pid_m * (N * N)

        if N == 4:
            # Load all 4 streams ONCE into registers (4x less HBM read traffic)
            s0 = tl.load(S_ptr + base_s + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s1 = tl.load(S_ptr + base_s + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s2 = tl.load(S_ptr + base_s + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s3 = tl.load(S_ptr + base_s + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            for i in range(4):
                hp_i = tl.load(HPOST_ptr + base_hp + i).to(tl.float32)
                r0 = tl.load(HRES_ptr + base_hr + i * 4 + 0).to(tl.float32)
                r1 = tl.load(HRES_ptr + base_hr + i * 4 + 1).to(tl.float32)
                r2 = tl.load(HRES_ptr + base_hr + i * 4 + 2).to(tl.float32)
                r3 = tl.load(HRES_ptr + base_hr + i * 4 + 3).to(tl.float32)
                acc = hp_i * sub + r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3
                tl.store(OUT_ptr + base_s + i * D + offs_d, acc.to(OUT_ptr.dtype.element_ty), mask=mask_d)
        else:
            for i in range(N):
                hp_i = tl.load(HPOST_ptr + base_hp + i).to(tl.float32)
                acc = hp_i * sub
                for j in range(N):
                    hr_ij = tl.load(HRES_ptr + base_hr + i * N + j).to(tl.float32)
                    sj = tl.load(S_ptr + base_s + j * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    acc += hr_ij * sj
                tl.store(OUT_ptr + base_s + i * D + offs_d, acc.to(OUT_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _mhc_post_bwd_kernel(
        S_ptr,
        SUB_ptr,
        HPOST_ptr,
        HRES_ptr,
        DOUT_ptr,
        DS_ptr,
        DSUB_ptr,
        DHPOST_ptr,
        DHRES_ptr,
        M,
        D,
        N: tl.constexpr,
        BD: tl.constexpr,
    ):
        # Single block over full D (BD >= D) -> zero atomics for dH_post & dH_res!
        pid_m = tl.program_id(0)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D

        sub = tl.load(SUB_ptr + pid_m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        base_s = pid_m * (N * D)
        base_hp = pid_m * N
        base_hr = pid_m * (N * N)

        if N == 4:
            # Load all 4 streams & 4 dout rows ONCE into registers (4x less HBM read traffic)
            s0 = tl.load(S_ptr + base_s + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s1 = tl.load(S_ptr + base_s + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s2 = tl.load(S_ptr + base_s + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s3 = tl.load(S_ptr + base_s + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            d0 = tl.load(DOUT_ptr + base_s + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            d1 = tl.load(DOUT_ptr + base_s + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            d2 = tl.load(DOUT_ptr + base_s + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            d3 = tl.load(DOUT_ptr + base_s + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

            hp0 = tl.load(HPOST_ptr + base_hp + 0).to(tl.float32)
            hp1 = tl.load(HPOST_ptr + base_hp + 1).to(tl.float32)
            hp2 = tl.load(HPOST_ptr + base_hp + 2).to(tl.float32)
            hp3 = tl.load(HPOST_ptr + base_hp + 3).to(tl.float32)

            dsub = hp0 * d0 + hp1 * d1 + hp2 * d2 + hp3 * d3
            tl.store(DSUB_ptr + pid_m * D + offs_d, dsub.to(DSUB_ptr.dtype.element_ty), mask=mask_d)

            tl.store(DHPOST_ptr + base_hp + 0, tl.sum(tl.where(mask_d, d0 * sub, 0.0), axis=0))
            tl.store(DHPOST_ptr + base_hp + 1, tl.sum(tl.where(mask_d, d1 * sub, 0.0), axis=0))
            tl.store(DHPOST_ptr + base_hp + 2, tl.sum(tl.where(mask_d, d2 * sub, 0.0), axis=0))
            tl.store(DHPOST_ptr + base_hp + 3, tl.sum(tl.where(mask_d, d3 * sub, 0.0), axis=0))

            # dH_res[i, j] = sum_d dout[i, d] * s[j, d]
            tl.store(DHRES_ptr + base_hr + 0, tl.sum(tl.where(mask_d, d0 * s0, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 1, tl.sum(tl.where(mask_d, d0 * s1, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 2, tl.sum(tl.where(mask_d, d0 * s2, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 3, tl.sum(tl.where(mask_d, d0 * s3, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 4, tl.sum(tl.where(mask_d, d1 * s0, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 5, tl.sum(tl.where(mask_d, d1 * s1, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 6, tl.sum(tl.where(mask_d, d1 * s2, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 7, tl.sum(tl.where(mask_d, d1 * s3, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 8, tl.sum(tl.where(mask_d, d2 * s0, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 9, tl.sum(tl.where(mask_d, d2 * s1, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 10, tl.sum(tl.where(mask_d, d2 * s2, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 11, tl.sum(tl.where(mask_d, d2 * s3, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 12, tl.sum(tl.where(mask_d, d3 * s0, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 13, tl.sum(tl.where(mask_d, d3 * s1, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 14, tl.sum(tl.where(mask_d, d3 * s2, 0.0), axis=0))
            tl.store(DHRES_ptr + base_hr + 15, tl.sum(tl.where(mask_d, d3 * s3, 0.0), axis=0))

            for j in range(4):
                r0j = tl.load(HRES_ptr + base_hr + 0 * 4 + j).to(tl.float32)
                r1j = tl.load(HRES_ptr + base_hr + 1 * 4 + j).to(tl.float32)
                r2j = tl.load(HRES_ptr + base_hr + 2 * 4 + j).to(tl.float32)
                r3j = tl.load(HRES_ptr + base_hr + 3 * 4 + j).to(tl.float32)
                ds_j = r0j * d0 + r1j * d1 + r2j * d2 + r3j * d3
                tl.store(DS_ptr + base_s + j * D + offs_d, ds_j.to(DS_ptr.dtype.element_ty), mask=mask_d)
        else:
            dsub = tl.zeros((BD,), dtype=tl.float32)
            for i in range(N):
                dout_i = tl.load(DOUT_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                hp_i = tl.load(HPOST_ptr + base_hp + i).to(tl.float32)
                dsub += hp_i * dout_i
                dhp_i = tl.sum(tl.where(mask_d, dout_i * sub, 0.0), axis=0)
                tl.store(DHPOST_ptr + base_hp + i, dhp_i)
                for j in range(N):
                    sj = tl.load(S_ptr + base_s + j * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    dhr_ij = tl.sum(tl.where(mask_d, dout_i * sj, 0.0), axis=0)
                    tl.store(DHRES_ptr + base_hr + i * N + j, dhr_ij)
            tl.store(DSUB_ptr + pid_m * D + offs_d, dsub.to(DSUB_ptr.dtype.element_ty), mask=mask_d)

            for j in range(N):
                ds_j = tl.zeros((BD,), dtype=tl.float32)
                for i in range(N):
                    hr_ij = tl.load(HRES_ptr + base_hr + i * N + j).to(tl.float32)
                    dout_i = tl.load(DOUT_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    ds_j += hr_ij * dout_i
                tl.store(DS_ptr + base_s + j * D + offs_d, ds_j.to(DS_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _mhc_summary_norm_fwd_kernel(
        S_ptr,
        W_ptr,
        Y_ptr,
        RSTD_ptr,
        M,
        D,
        eps,
        N: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D
        base_s = pid_m * (N * D)
        inv_n: tl.constexpr = 1.0 / N
        if N == 4:
            s0 = tl.load(S_ptr + base_s + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s1 = tl.load(S_ptr + base_s + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s2 = tl.load(S_ptr + base_s + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s3 = tl.load(S_ptr + base_s + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            mean_x = (s0 + s1 + s2 + s3) * inv_n
        else:
            acc = tl.zeros((BD,), dtype=tl.float32)
            for i in range(N):
                acc += tl.load(S_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            mean_x = acc * inv_n

        rstd = tl.rsqrt(tl.sum(mean_x * mean_x, axis=0) / D + eps)
        if SAVE_RSTD:
            tl.store(RSTD_ptr + pid_m, rstd)
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y = mean_x * rstd * w
        tl.store(Y_ptr + pid_m * D + offs_d, y.to(Y_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _mhc_summary_norm_bwd_kernel(
        S_ptr,
        W_ptr,
        RSTD_ptr,
        DY_ptr,
        DS_ptr,
        PDW_ptr,
        M,
        D,
        N: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BD,), dtype=tl.float32)
        inv_n: tl.constexpr = 1.0 / N

        for m in range(pid, M, GROUP_SIZE):
            base_s = m * (N * D)
            if N == 4:
                s0 = tl.load(S_ptr + base_s + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s1 = tl.load(S_ptr + base_s + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s2 = tl.load(S_ptr + base_s + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s3 = tl.load(S_ptr + base_s + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                mean_x = (s0 + s1 + s2 + s3) * inv_n
            else:
                acc = tl.zeros((BD,), dtype=tl.float32)
                for i in range(N):
                    acc += tl.load(S_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                mean_x = acc * inv_n

            dy = tl.load(DY_ptr + m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + m)
            x_hat = mean_x * rstd
            wdy = dy * w
            c1 = tl.sum(wdy * x_hat, axis=0) / D
            ds_val = (((wdy - x_hat * c1) * rstd) * inv_n).to(DS_ptr.dtype.element_ty)
            for i in range(N):
                tl.store(DS_ptr + base_s + i * D + offs_d, ds_val, mask=mask_d)
            if COMPUTE_DW:
                dw_acc += dy * x_hat

        if COMPUTE_DW:
            tl.store(PDW_ptr + pid * D + offs_d, dw_acc, mask=mask_d)

    @triton.jit
    def _mhc_pre_rmsnorm_fwd_kernel(
        S_ptr,
        HPRE_ptr,
        W_ptr,
        Y_ptr,
        RSTD_ptr,
        M,
        D,
        eps,
        N: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D
        base_s = pid_m * (N * D)
        base_h = pid_m * N
        if N == 4:
            h0 = tl.load(HPRE_ptr + base_h + 0).to(tl.float32)
            h1 = tl.load(HPRE_ptr + base_h + 1).to(tl.float32)
            h2 = tl.load(HPRE_ptr + base_h + 2).to(tl.float32)
            h3 = tl.load(HPRE_ptr + base_h + 3).to(tl.float32)
            s0 = tl.load(S_ptr + base_s + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s1 = tl.load(S_ptr + base_s + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s2 = tl.load(S_ptr + base_s + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s3 = tl.load(S_ptr + base_s + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            sub_in = h0 * s0 + h1 * s1 + h2 * s2 + h3 * s3
        else:
            sub_in = tl.zeros((BD,), dtype=tl.float32)
            for i in range(N):
                hi = tl.load(HPRE_ptr + base_h + i).to(tl.float32)
                si = tl.load(S_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                sub_in += hi * si

        rstd = tl.rsqrt(tl.sum(sub_in * sub_in, axis=0) / D + eps)
        if SAVE_RSTD:
            tl.store(RSTD_ptr + pid_m, rstd)
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y = sub_in * rstd * w
        tl.store(Y_ptr + pid_m * D + offs_d, y.to(Y_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _mhc_pre_rmsnorm_bwd_kernel(
        S_ptr,
        HPRE_ptr,
        W_ptr,
        RSTD_ptr,
        DY_ptr,
        DS_ptr,
        DHPRE_ptr,
        PDW_ptr,
        M,
        D,
        N: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BD,), dtype=tl.float32)

        for m in range(pid, M, GROUP_SIZE):
            base_s = m * (N * D)
            base_h = m * N
            dy = tl.load(DY_ptr + m * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + m)
            if N == 4:
                h0 = tl.load(HPRE_ptr + base_h + 0).to(tl.float32)
                h1 = tl.load(HPRE_ptr + base_h + 1).to(tl.float32)
                h2 = tl.load(HPRE_ptr + base_h + 2).to(tl.float32)
                h3 = tl.load(HPRE_ptr + base_h + 3).to(tl.float32)
                s0 = tl.load(S_ptr + base_s + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s1 = tl.load(S_ptr + base_s + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s2 = tl.load(S_ptr + base_s + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s3 = tl.load(S_ptr + base_s + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                sub_in = h0 * s0 + h1 * s1 + h2 * s2 + h3 * s3
                x_hat = sub_in * rstd
                wdy = dy * w
                c1 = tl.sum(wdy * x_hat, axis=0) / D
                dsub = (wdy - x_hat * c1) * rstd
                tl.store(DS_ptr + base_s + 0 * D + offs_d, (h0 * dsub).to(DS_ptr.dtype.element_ty), mask=mask_d)
                tl.store(DS_ptr + base_s + 1 * D + offs_d, (h1 * dsub).to(DS_ptr.dtype.element_ty), mask=mask_d)
                tl.store(DS_ptr + base_s + 2 * D + offs_d, (h2 * dsub).to(DS_ptr.dtype.element_ty), mask=mask_d)
                tl.store(DS_ptr + base_s + 3 * D + offs_d, (h3 * dsub).to(DS_ptr.dtype.element_ty), mask=mask_d)
                tl.store(DHPRE_ptr + base_h + 0, tl.sum(tl.where(mask_d, s0 * dsub, 0.0), axis=0))
                tl.store(DHPRE_ptr + base_h + 1, tl.sum(tl.where(mask_d, s1 * dsub, 0.0), axis=0))
                tl.store(DHPRE_ptr + base_h + 2, tl.sum(tl.where(mask_d, s2 * dsub, 0.0), axis=0))
                tl.store(DHPRE_ptr + base_h + 3, tl.sum(tl.where(mask_d, s3 * dsub, 0.0), axis=0))
            else:
                sub_in = tl.zeros((BD,), dtype=tl.float32)
                for i in range(N):
                    hi = tl.load(HPRE_ptr + base_h + i).to(tl.float32)
                    si = tl.load(S_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    sub_in += hi * si
                x_hat = sub_in * rstd
                wdy = dy * w
                c1 = tl.sum(wdy * x_hat, axis=0) / D
                dsub = (wdy - x_hat * c1) * rstd
                for i in range(N):
                    hi = tl.load(HPRE_ptr + base_h + i).to(tl.float32)
                    si = tl.load(S_ptr + base_s + i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    tl.store(DS_ptr + base_s + i * D + offs_d, (hi * dsub).to(DS_ptr.dtype.element_ty), mask=mask_d)
                    tl.store(DHPRE_ptr + base_h + i, tl.sum(tl.where(mask_d, si * dsub, 0.0), axis=0))
            if COMPUTE_DW:
                dw_acc += dy * x_hat

        if COMPUTE_DW:
            tl.store(PDW_ptr + pid * D + offs_d, dw_acc, mask=mask_d)

    @triton.jit
    def _mhc_coeffs_fwd_kernel(
        RAW_ptr,
        BPRE_ptr,
        BPOST_ptr,
        BRES_ptr,
        HPRE_ptr,
        HPOST_ptr,
        HRES_ptr,
        LFINAL_ptr,
        U_ptr,
        V_ptr,
        M,
        stride_raw_m,
        N: tl.constexpr,
        ITERS: tl.constexpr,
        BM: tl.constexpr,
        SAVE_HISTORY: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_n = tl.arange(0, N)
        mask_mn = mask_m[:, None]

        # h_pre = softmax(raw[:, :N] + b_pre)
        bp = tl.load(BPRE_ptr + offs_n).to(tl.float32)
        pre_in = tl.load(RAW_ptr + offs_m[:, None] * stride_raw_m + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32) + bp[None, :]
        pre_max = tl.max(pre_in, axis=1)
        pre_exp = tl.exp(pre_in - pre_max[:, None])
        h_pre = pre_exp / tl.sum(pre_exp, axis=1)[:, None]
        tl.store(HPRE_ptr + offs_m[:, None] * N + offs_n[None, :], h_pre, mask=mask_mn)

        # h_post = 2 * sigmoid(raw[:, N:2N] + b_post)
        bpo = tl.load(BPOST_ptr + offs_n).to(tl.float32)
        post_in = tl.load(RAW_ptr + offs_m[:, None] * stride_raw_m + (N + offs_n[None, :]), mask=mask_mn, other=0.0).to(tl.float32) + bpo[None, :]
        h_post = 2.0 * tl.sigmoid(post_in)
        tl.store(HPOST_ptr + offs_m[:, None] * N + offs_n[None, :], h_post, mask=mask_mn)

        # h_res = sinkhorn_knopp(raw[:, 2N:2N+N*N].view(N, N) + b_res)
        offs_r = tl.arange(0, N)
        offs_c = tl.arange(0, N)
        bres = tl.load(BRES_ptr + offs_r[:, None] * N + offs_c[None, :]).to(tl.float32)
        idx_raw_res = offs_m[:, None, None] * stride_raw_m + (2 * N) + offs_r[None, :, None] * N + offs_c[None, None, :]
        L = tl.load(RAW_ptr + idx_raw_res, mask=mask_m[:, None, None], other=0.0).to(tl.float32) + bres[None, :, :]

        for it in range(ITERS):
            m_r = tl.max(L, axis=2)
            u = m_r + tl.log(tl.sum(tl.exp(L - m_r[:, :, None]), axis=2))
            if SAVE_HISTORY:
                idx_uv = offs_m[:, None] * (ITERS * N) + it * N + offs_r[None, :]
                tl.store(U_ptr + idx_uv, u, mask=mask_mn)
            L = L - u[:, :, None]

            m_c = tl.max(L, axis=1)
            v = m_c + tl.log(tl.sum(tl.exp(L - m_c[:, None, :]), axis=1))
            if SAVE_HISTORY:
                idx_uv = offs_m[:, None] * (ITERS * N) + it * N + offs_c[None, :]
                tl.store(V_ptr + idx_uv, v, mask=mask_mn)
            L = L - v[:, None, :]

        P = tl.exp(L)
        idx_mat = offs_m[:, None, None] * (N * N) + offs_r[None, :, None] * N + offs_c[None, None, :]
        tl.store(HRES_ptr + idx_mat, P, mask=mask_m[:, None, None])
        if SAVE_HISTORY:
            tl.store(LFINAL_ptr + idx_mat, L, mask=mask_m[:, None, None])

    @triton.jit
    def _mhc_coeffs_bwd_kernel(
        HPRE_ptr,
        HPOST_ptr,
        LFINAL_ptr,
        U_ptr,
        V_ptr,
        DHPRE_ptr,
        DHPOST_ptr,
        DHRES_ptr,
        DRAW_ptr,
        M,
        stride_draw_m,
        N: tl.constexpr,
        ITERS: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_n = tl.arange(0, N)
        mask_mn = mask_m[:, None]

        # Backprop softmax for h_pre
        hp = tl.load(HPRE_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
        dhp = tl.load(DHPRE_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
        d_pre = hp * (dhp - tl.sum(dhp * hp, axis=1)[:, None])
        tl.store(DRAW_ptr + offs_m[:, None] * stride_draw_m + offs_n[None, :], d_pre, mask=mask_mn)

        # Backprop 2*sigmoid for h_post
        hpo = tl.load(HPOST_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
        dhpo = tl.load(DHPOST_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
        d_post = dhpo * hpo * (1.0 - 0.5 * hpo)
        tl.store(DRAW_ptr + offs_m[:, None] * stride_draw_m + (N + offs_n[None, :]), d_post, mask=mask_mn)

        # Reverse-mode Sinkhorn for h_res
        offs_r = tl.arange(0, N)
        offs_c = tl.arange(0, N)
        idx_mat = offs_m[:, None, None] * (N * N) + offs_r[None, :, None] * N + offs_c[None, None, :]
        L = tl.load(LFINAL_ptr + idx_mat, mask=mask_m[:, None, None], other=0.0).to(tl.float32)
        dP = tl.load(DHRES_ptr + idx_mat, mask=mask_m[:, None, None], other=0.0).to(tl.float32)
        g = dP * tl.exp(L)
        for rev_i in range(ITERS):
            it = ITERS - 1 - rev_i
            q_col = tl.exp(L)
            g = g - tl.sum(g, axis=1)[:, None, :] * q_col
            idx_v = offs_m[:, None] * (ITERS * N) + it * N + offs_c[None, :]
            v = tl.load(V_ptr + idx_v, mask=mask_mn, other=0.0)
            L = L + v[:, None, :]

            q_row = tl.exp(L)
            g = g - tl.sum(g, axis=2)[:, :, None] * q_row
            idx_u = offs_m[:, None] * (ITERS * N) + it * N + offs_r[None, :]
            u = tl.load(U_ptr + idx_u, mask=mask_mn, other=0.0)
            L = L + u[:, :, None]

        idx_draw_res = offs_m[:, None, None] * stride_draw_m + (2 * N) + offs_r[None, :, None] * N + offs_c[None, None, :]
        tl.store(DRAW_ptr + idx_draw_res, g, mask=mask_m[:, None, None])


class _TritonMHCPreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        orig_shape = streams.shape  # [B, T, N, D]
        B, T, N, D = orig_shape
        M = B * T
        s_c = streams.reshape(M, N, D).contiguous()
        hp_c = h_pre.float().reshape(M, N).contiguous()
        out = torch.empty((M, D), device=streams.device, dtype=streams.dtype)
        BD = min(1024, triton.next_power_of_2(D))
        if M > 0:
            _mhc_pre_fwd_kernel[(M, triton.cdiv(D, BD))](
                s_c, hp_c, out, M, D, N=N, BD=BD, num_warps=4 if BD <= 512 else 8,
            )
        ctx.save_for_backward(s_c, hp_c)
        ctx.orig_shape = orig_shape
        ctx.hp_dtype = h_pre.dtype
        return out.reshape(B, T, D)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s_c, hp_c = ctx.saved_tensors
        B, T, N, D = ctx.orig_shape
        M = B * T
        dout = grad_out.reshape(M, D).contiguous()
        ds = torch.empty_like(s_c)
        dhp = torch.empty((M, N), device=s_c.device, dtype=torch.float32)
        BD = triton.next_power_of_2(D)
        if M > 0:
            _mhc_pre_bwd_kernel[(M,)](
                s_c, hp_c, dout, ds, dhp, M, D, N=N, BD=BD, num_warps=4 if BD <= 512 else 8,
            )
        return ds.reshape(B, T, N, D), dhp.to(ctx.hp_dtype).reshape(B, T, N)


class _TritonMHCPostFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        streams: torch.Tensor,
        sub_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        B, T, N, D = streams.shape
        M = B * T
        s_c = streams.reshape(M, N, D).contiguous()
        sub_c = sub_out.reshape(M, D).contiguous()
        hp_c = h_post.float().reshape(M, N).contiguous()
        hr_c = h_res.float().reshape(M, N, N).contiguous()
        out = torch.empty_like(s_c)
        BD = min(1024, triton.next_power_of_2(D))
        if M > 0:
            _mhc_post_fwd_kernel[(M, triton.cdiv(D, BD))](
                s_c, sub_c, hp_c, hr_c, out, M, D, N=N, BD=BD, num_warps=4 if BD <= 512 else 8,
            )
        ctx.save_for_backward(s_c, sub_c, hp_c, hr_c)
        ctx.orig_shape = streams.shape
        ctx.hp_dtype = h_post.dtype
        ctx.hr_dtype = h_res.dtype
        return out.reshape(B, T, N, D)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s_c, sub_c, hp_c, hr_c = ctx.saved_tensors
        B, T, N, D = ctx.orig_shape
        M = B * T
        dout = grad_out.reshape(M, N, D).contiguous()
        ds = torch.empty_like(s_c)
        dsub = torch.empty_like(sub_c)
        dhp = torch.empty((M, N), device=s_c.device, dtype=torch.float32)
        dhr = torch.empty((M, N, N), device=s_c.device, dtype=torch.float32)
        BD = triton.next_power_of_2(D)
        if M > 0:
            _mhc_post_bwd_kernel[(M,)](
                s_c, sub_c, hp_c, hr_c, dout, ds, dsub, dhp, dhr, M, D,
                N=N, BD=BD, num_warps=4 if BD <= 512 else 8,
            )
        return (
            ds.reshape(B, T, N, D),
            dsub.reshape(B, T, D),
            dhp.to(ctx.hp_dtype).reshape(B, T, N),
            dhr.to(ctx.hr_dtype).reshape(B, T, N, N),
        )


def _mhc_pre_infer(streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
    B, T, N, D = streams.shape
    M = B * T
    s_c = streams.reshape(M, N, D) if streams.is_contiguous() else streams.reshape(M, N, D).contiguous()
    hp_c = h_pre.float().reshape(M, N)
    if not hp_c.is_contiguous():
        hp_c = hp_c.contiguous()
    out = torch.empty((M, D), device=streams.device, dtype=streams.dtype)
    BD = min(1024, triton.next_power_of_2(D))
    if M > 0:
        _mhc_pre_fwd_kernel[(M, triton.cdiv(D, BD))](
            s_c, hp_c, out, M, D, N=N, BD=BD, num_warps=4 if BD <= 512 else 8,
        )
    return out.reshape(B, T, D)


def _mhc_post_infer(
    streams: torch.Tensor,
    sub_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    B, T, N, D = streams.shape
    M = B * T
    s_c = streams.reshape(M, N, D) if streams.is_contiguous() else streams.reshape(M, N, D).contiguous()
    sub_c = sub_out.reshape(M, D) if sub_out.is_contiguous() else sub_out.reshape(M, D).contiguous()
    hp_c = h_post.float().reshape(M, N)
    if not hp_c.is_contiguous():
        hp_c = hp_c.contiguous()
    hr_c = h_res.float().reshape(M, N, N)
    if not hr_c.is_contiguous():
        hr_c = hr_c.contiguous()
    out = torch.empty_like(s_c)
    BD = min(1024, triton.next_power_of_2(D))
    if M > 0:
        _mhc_post_fwd_kernel[(M, triton.cdiv(D, BD))](
            s_c, sub_c, hp_c, hr_c, out, M, D, N=N, BD=BD, num_warps=4 if BD <= 512 else 8,
        )
    return out.reshape(B, T, N, D)


def triton_mhc_pre(streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor | None:
    if not (
        _HAS_TRITON
        and streams.is_cuda
        and streams.dim() == 4
        and streams.size(2) in (2, 4, 8)
        and streams.size(3) <= 4096
    ):
        return None
    if not (torch.is_grad_enabled() and (streams.requires_grad or h_pre.requires_grad)):
        return _mhc_pre_infer(streams, h_pre)
    return _TritonMHCPreFn.apply(streams, h_pre)


def triton_mhc_post(
    streams: torch.Tensor,
    sub_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor | None:
    if not (
        _HAS_TRITON
        and streams.is_cuda
        and streams.dim() == 4
        and streams.size(2) in (2, 4, 8)
        and streams.size(3) <= 4096
    ):
        return None
    if not (
        torch.is_grad_enabled()
        and (streams.requires_grad or sub_out.requires_grad or h_post.requires_grad or h_res.requires_grad)
    ):
        return _mhc_post_infer(streams, sub_out, h_post, h_res)
    return _TritonMHCPostFn.apply(streams, sub_out, h_post, h_res)


class _TritonMHCSummaryNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        B, T, N, D = streams.shape
        M = B * T
        s_c = streams.reshape(M, N, D).contiguous()
        y = torch.empty((M, D), device=streams.device, dtype=streams.dtype)
        rstd = torch.empty((M,), device=streams.device, dtype=torch.float32)
        BD = triton.next_power_of_2(D)
        if M > 0:
            _mhc_summary_norm_fwd_kernel[(M,)](
                s_c, weight, y, rstd, M, D, float(eps),
                N=N, SAVE_RSTD=True, BD=BD, num_warps=4 if BD <= 1024 else 8,
            )
        ctx.save_for_backward(s_c, weight, rstd)
        ctx.orig_shape = (B, T, N, D)
        return y.view(B, T, D)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        s_c, weight, rstd = ctx.saved_tensors
        B, T, N, D = ctx.orig_shape
        M = B * T
        dy = grad_y.contiguous().view(M, D)
        ds = torch.empty_like(s_c)
        compute_dw = bool(ctx.needs_input_grad[1])
        if M > 0:
            group_size = min(M, 128)
            BD = triton.next_power_of_2(D)
            pdw = torch.empty((group_size, D), device=s_c.device, dtype=torch.float32) if compute_dw else dy
            _mhc_summary_norm_bwd_kernel[(group_size,)](
                s_c, weight, rstd, dy, ds, pdw, M, D,
                N=N, GROUP_SIZE=group_size, COMPUTE_DW=compute_dw, BD=BD,
                num_warps=4 if BD <= 1024 else 8,
            )
            dw = pdw.sum(dim=0).to(weight.dtype) if compute_dw else None
        else:
            dw = torch.zeros_like(weight) if compute_dw else None
        return ds.view(B, T, N, D) if ctx.needs_input_grad[0] else None, dw, None


class _TritonMHCPreRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams: torch.Tensor, h_pre: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        B, T, N, D = streams.shape
        M = B * T
        s_c = streams.reshape(M, N, D).contiguous()
        hp_c = h_pre.float().reshape(M, N).contiguous()
        y = torch.empty((M, D), device=streams.device, dtype=streams.dtype)
        rstd = torch.empty((M,), device=streams.device, dtype=torch.float32)
        BD = triton.next_power_of_2(D)
        if M > 0:
            _mhc_pre_rmsnorm_fwd_kernel[(M,)](
                s_c, hp_c, weight, y, rstd, M, D, float(eps),
                N=N, SAVE_RSTD=True, BD=BD, num_warps=4 if BD <= 1024 else 8,
            )
        ctx.save_for_backward(s_c, hp_c, weight, rstd)
        ctx.orig_shape = (B, T, N, D)
        ctx.hp_dtype = h_pre.dtype
        return y.view(B, T, D)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        s_c, hp_c, weight, rstd = ctx.saved_tensors
        B, T, N, D = ctx.orig_shape
        M = B * T
        dy = grad_y.contiguous().view(M, D)
        ds = torch.empty_like(s_c)
        dhp = torch.empty((M, N), device=s_c.device, dtype=torch.float32)
        compute_dw = bool(ctx.needs_input_grad[2])
        if M > 0:
            group_size = min(M, 128)
            BD = triton.next_power_of_2(D)
            pdw = torch.empty((group_size, D), device=s_c.device, dtype=torch.float32) if compute_dw else dy
            _mhc_pre_rmsnorm_bwd_kernel[(group_size,)](
                s_c, hp_c, weight, rstd, dy, ds, dhp, pdw, M, D,
                N=N, GROUP_SIZE=group_size, COMPUTE_DW=compute_dw, BD=BD,
                num_warps=4 if BD <= 1024 else 8,
            )
            dw = pdw.sum(dim=0).to(weight.dtype) if compute_dw else None
        else:
            dw = torch.zeros_like(weight) if compute_dw else None
        return (
            ds.view(B, T, N, D) if ctx.needs_input_grad[0] else None,
            dhp.to(ctx.hp_dtype).view(B, T, N) if ctx.needs_input_grad[1] else None,
            dw,
            None,
        )


class _TritonMHCCoeffsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        raw: torch.Tensor,
        b_pre: torch.Tensor,
        b_post: torch.Tensor,
        b_res: torch.Tensor,
        N: int,
        iters: int,
    ):
        B, T, out_dim = raw.shape
        M = B * T
        raw_c = raw.reshape(M, out_dim).contiguous()
        bp_c = b_pre.contiguous()
        bpo_c = b_post.contiguous()
        br_c = b_res.contiguous()
        needs_grad = any(ctx.needs_input_grad[:4])

        h_pre = torch.empty((M, N), device=raw.device, dtype=torch.float32)
        h_post = torch.empty((M, N), device=raw.device, dtype=torch.float32)
        h_res = torch.empty((M, N, N), device=raw.device, dtype=torch.float32)
        if needs_grad:
            L_final = torch.empty((M, N, N), device=raw.device, dtype=torch.float32)
            U_hist = torch.empty((M, iters, N), device=raw.device, dtype=torch.float32)
            V_hist = torch.empty((M, iters, N), device=raw.device, dtype=torch.float32)
        else:
            L_final = h_res
            U_hist = h_pre
            V_hist = h_post

        if M > 0:
            BM = 1 if M == 1 else (64 if N <= 4 else 32)
            _mhc_coeffs_fwd_kernel[(triton.cdiv(M, BM),)](
                raw_c, bp_c, bpo_c, br_c,
                h_pre, h_post, h_res, L_final, U_hist, V_hist,
                M, raw_c.stride(0),
                N=N, ITERS=iters, BM=BM, SAVE_HISTORY=needs_grad,
                num_warps=1 if BM == 1 else 4,
            )

        if needs_grad:
            ctx.save_for_backward(h_pre, h_post, L_final, U_hist, V_hist)
        ctx.meta = (B, T, N, iters, raw.dtype, b_pre.dtype, b_post.dtype, b_res.dtype)
        return h_pre.view(B, T, N), h_post.view(B, T, N), h_res.view(B, T, N, N)

    @staticmethod
    def backward(ctx, grad_h_pre, grad_h_post, grad_h_res):
        h_pre, h_post, L_final, U_hist, V_hist = ctx.saved_tensors
        B, T, N, iters, raw_dt, bp_dt, bpo_dt, br_dt = ctx.meta
        M = B * T
        out_dim = 2 * N + N * N

        dhp = grad_h_pre.float().reshape(M, N).contiguous()
        dhpo = grad_h_post.float().reshape(M, N).contiguous()
        dhr = grad_h_res.float().reshape(M, N, N).contiguous()
        draw = torch.empty((M, out_dim), device=h_pre.device, dtype=torch.float32)

        if M > 0:
            BM = 1 if M == 1 else (64 if N <= 4 else 32)
            _mhc_coeffs_bwd_kernel[(triton.cdiv(M, BM),)](
                h_pre, h_post, L_final, U_hist, V_hist,
                dhp, dhpo, dhr, draw,
                M, draw.stride(0),
                N=N, ITERS=iters, BM=BM,
                num_warps=1 if BM == 1 else 4,
            )

        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            db_all = draw.sum(dim=0)
            db_pre = db_all[:N].to(bp_dt) if ctx.needs_input_grad[1] else None
            db_post = db_all[N : 2 * N].to(bpo_dt) if ctx.needs_input_grad[2] else None
            db_res = db_all[2 * N :].view(N, N).to(br_dt) if ctx.needs_input_grad[3] else None
        else:
            db_pre = db_post = db_res = None

        return (
            draw.to(raw_dt).view(B, T, out_dim) if ctx.needs_input_grad[0] else None,
            db_pre,
            db_post,
            db_res,
            None,
            None,
        )


def triton_mhc_summary_norm(streams: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor | None:
    """Fused ``RMSNorm(streams.mean(dim=-2), weight, eps)``."""
    if not (
        _HAS_TRITON
        and streams.is_cuda
        and weight.is_cuda
        and streams.dim() == 4
        and streams.size(2) in (2, 4, 8)
        and 1 <= streams.size(3) <= 4096
    ):
        return None
    if not (torch.is_grad_enabled() and (streams.requires_grad or weight.requires_grad)):
        B, T, N, D = streams.shape
        M = B * T
        s_c = streams.reshape(M, N, D) if streams.is_contiguous() else streams.reshape(M, N, D).contiguous()
        y = torch.empty((M, D), device=streams.device, dtype=streams.dtype)
        BD = triton.next_power_of_2(D)
        if M > 0:
            _mhc_summary_norm_fwd_kernel[(M,)](
                s_c, weight, y, y, M, D, float(eps),
                N=N, SAVE_RSTD=False, BD=BD, num_warps=4 if BD <= 1024 else 8,
            )
        return y.view(B, T, D)
    return _TritonMHCSummaryNormFn.apply(streams, weight, eps)


def triton_mhc_pre_rmsnorm(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor | None:
    """Fused ``RMSNorm(mhc_pre(streams, h_pre), weight, eps)``."""
    if not (
        _HAS_TRITON
        and streams.is_cuda
        and weight.is_cuda
        and streams.dim() == 4
        and streams.size(2) in (2, 4, 8)
        and 1 <= streams.size(3) <= 4096
    ):
        return None
    if not (torch.is_grad_enabled() and (streams.requires_grad or h_pre.requires_grad or weight.requires_grad)):
        B, T, N, D = streams.shape
        M = B * T
        s_c = streams.reshape(M, N, D) if streams.is_contiguous() else streams.reshape(M, N, D).contiguous()
        hp_c = h_pre.float().reshape(M, N)
        if not hp_c.is_contiguous():
            hp_c = hp_c.contiguous()
        y = torch.empty((M, D), device=streams.device, dtype=streams.dtype)
        BD = triton.next_power_of_2(D)
        if M > 0:
            _mhc_pre_rmsnorm_fwd_kernel[(M,)](
                s_c, hp_c, weight, y, y, M, D, float(eps),
                N=N, SAVE_RSTD=False, BD=BD, num_warps=4 if BD <= 1024 else 8,
            )
        return y.view(B, T, D)
    return _TritonMHCPreRMSNormFn.apply(streams, h_pre, weight, eps)


def triton_mhc_coeffs(
    raw: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    num_streams: int,
    sinkhorn_iters: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused split + bias add + softmax(pre) + 2*sigmoid(post) + Sinkhorn-Knopp(res)."""
    if not (
        _HAS_TRITON
        and raw.is_cuda
        and raw.dim() == 3
        and num_streams in (2, 4, 8)
        and 1 <= sinkhorn_iters <= 32
    ):
        return None
    if not (
        torch.is_grad_enabled()
        and (raw.requires_grad or b_pre.requires_grad or b_post.requires_grad or b_res.requires_grad)
    ):
        B, T, out_dim = raw.shape
        M = B * T
        raw_c = raw.reshape(M, out_dim) if raw.is_contiguous() else raw.reshape(M, out_dim).contiguous()
        h_pre = torch.empty((M, num_streams), device=raw.device, dtype=torch.float32)
        h_post = torch.empty((M, num_streams), device=raw.device, dtype=torch.float32)
        h_res = torch.empty((M, num_streams, num_streams), device=raw.device, dtype=torch.float32)
        if M > 0:
            BM = 1 if M == 1 else (64 if num_streams <= 4 else 32)
            _mhc_coeffs_fwd_kernel[(triton.cdiv(M, BM),)](
                raw_c, b_pre.contiguous(), b_post.contiguous(), b_res.contiguous(),
                h_pre, h_post, h_res, h_res, h_pre, h_post,
                M, raw_c.stride(0),
                N=num_streams, ITERS=sinkhorn_iters, BM=BM, SAVE_HISTORY=False,
                num_warps=1 if BM == 1 else 4,
            )
        return h_pre.view(B, T, num_streams), h_post.view(B, T, num_streams), h_res.view(B, T, num_streams, num_streams)
    return _TritonMHCCoeffsFn.apply(raw, b_pre, b_post, b_res, num_streams, sinkhorn_iters)
