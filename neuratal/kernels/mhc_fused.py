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
