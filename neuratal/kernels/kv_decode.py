# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton KV-cache write (BF16/FP16/FP32 + INT8) and Flash-Decoding Split-K GQA attention.

Eliminates:
  - Per-step ``KVCache(quant="int8")`` full-history BF16 dequantization allocations in HBM.
  - Per-step ``index_copy_`` and boolean ``_mask`` updates in CUDA-graph decode.
  - Masked SDPA scans over padded ``next_pow2(T)`` windows when ``kv_len < window``.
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
    def _kv_write_kernel(
        K_ptr,
        V_ptr,
        KC_ptr,
        VC_ptr,
        KS_ptr,
        VS_ptr,
        POS_ptr,
        start_pos_scalar,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_kcb, stride_kch, stride_kct, stride_kcd,
        stride_vcb, stride_vch, stride_vct, stride_vcd,
        stride_ksb, stride_ksh, stride_kst,
        stride_vsb, stride_vsh, stride_vst,
        HK,
        T_new,
        D,
        HAS_POS_PTR: tl.constexpr,
        IS_INT8: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        t_idx = tl.program_id(1)
        b = pid_bh // HK
        h = pid_bh % HK

        if HAS_POS_PTR:
            start_pos = tl.load(POS_ptr).to(tl.int64)
        else:
            start_pos = tl.full((), start_pos_scalar, tl.int64)
        dst_t = start_pos + t_idx.to(tl.int64)

        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D

        k_src = K_ptr + b * stride_kb + h * stride_kh + t_idx * stride_kt + offs_d * stride_kd
        v_src = V_ptr + b * stride_vb + h * stride_vh + t_idx * stride_vt + offs_d * stride_vd
        k_val = tl.load(k_src, mask=mask_d, other=0.0)
        v_val = tl.load(v_src, mask=mask_d, other=0.0)

        k_dst = KC_ptr + b * stride_kcb + h * stride_kch + dst_t * stride_kct + offs_d * stride_kcd
        v_dst = VC_ptr + b * stride_vcb + h * stride_vch + dst_t * stride_vct + offs_d * stride_vcd

        if IS_INT8:
            kf = k_val.to(tl.float32)
            vf = v_val.to(tl.float32)
            k_abs_max = tl.max(tl.abs(tl.where(mask_d, kf, 0.0)), axis=0)
            v_abs_max = tl.max(tl.abs(tl.where(mask_d, vf, 0.0)), axis=0)
            k_scale = tl.maximum(k_abs_max / 127.0, 1e-8)
            v_scale = tl.maximum(v_abs_max / 127.0, 1e-8)

            # Round half-to-even (matches torch.round) and clamp to [-127, 127]
            kq_f = tl.extra.cuda.libdevice.rint(kf / k_scale)
            vq_f = tl.extra.cuda.libdevice.rint(vf / v_scale)
            kq = tl.minimum(tl.maximum(kq_f, -127.0), 127.0).to(tl.int8)
            vq = tl.minimum(tl.maximum(vq_f, -127.0), 127.0).to(tl.int8)

            tl.store(k_dst, kq, mask=mask_d)
            tl.store(v_dst, vq, mask=mask_d)
            tl.store(KS_ptr + b * stride_ksb + h * stride_ksh + dst_t * stride_kst, k_scale.to(KS_ptr.dtype.element_ty))
            tl.store(VS_ptr + b * stride_vsb + h * stride_vsh + dst_t * stride_vst, v_scale.to(VS_ptr.dtype.element_ty))
        else:
            tl.store(k_dst, k_val.to(KC_ptr.dtype.element_ty), mask=mask_d)
            tl.store(v_dst, v_val.to(VC_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _decode_attn_splitk_kernel(
        Q_ptr,
        KC_ptr,
        VC_ptr,
        KS_ptr,
        VS_ptr,
        KV_LEN_ptr,
        kv_len_scalar,
        PARTIAL_OUT_ptr,
        PARTIAL_M_ptr,
        PARTIAL_L_ptr,
        FINAL_OUT_ptr,
        scaling,
        softcap,
        stride_qb, stride_qh, stride_qd,
        stride_kcb, stride_kch, stride_kct, stride_kcd,
        stride_vcb, stride_vch, stride_vct, stride_vcd,
        stride_ksb, stride_ksh, stride_kst,
        stride_vsb, stride_vsh, stride_vst,
        stride_pob, stride_poh, stride_pos, stride_pod,
        stride_pmb, stride_pmh, stride_pms,
        stride_ob, stride_oh, stride_od,
        HQ,
        G_SIZE,
        D,
        NUM_SPLITS: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        BD: tl.constexpr,
        HAS_LEN_PTR: tl.constexpr,
        LEN_OFFSET: tl.constexpr,
        IS_INT8: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        SINGLE_SPLIT: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // HQ
        hq = pid_bh % HQ
        hk = hq // G_SIZE

        if HAS_LEN_PTR:
            kv_len = tl.load(KV_LEN_ptr).to(tl.int32) + LEN_OFFSET
        else:
            kv_len = kv_len_scalar

        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D

        # Partition [0, kv_len) into NUM_SPLITS contiguous chunks aligned to BLOCK_KV
        total_blocks = tl.cdiv(kv_len, BLOCK_KV)
        blocks_per_split = tl.cdiv(total_blocks, NUM_SPLITS)
        b_start = pid_s * blocks_per_split
        b_end = tl.minimum(b_start + blocks_per_split, total_blocks)

        if b_start >= b_end:
            if not SINGLE_SPLIT:
                pm_off = b * stride_pmb + hq * stride_pmh + pid_s * stride_pms
                tl.store(PARTIAL_M_ptr + pm_off, -1e30)
                tl.store(PARTIAL_L_ptr + pm_off, 0.0)
            return

        q_vec = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros((BD,), dtype=tl.float32)

        kc_base = KC_ptr + b * stride_kcb + hk * stride_kch
        vc_base = VC_ptr + b * stride_vcb + hk * stride_vch
        if IS_INT8:
            ks_base = KS_ptr + b * stride_ksb + hk * stride_ksh
            vs_base = VS_ptr + b * stride_vsb + hk * stride_vsh

        for blk in range(b_start, b_end):
            offs_t = blk * BLOCK_KV + tl.arange(0, BLOCK_KV)
            mask_t = offs_t < kv_len
            mask_td = mask_t[:, None] & mask_d[None, :]

            k_tile = tl.load(
                kc_base + offs_t[:, None] * stride_kct + offs_d[None, :] * stride_kcd,
                mask=mask_td,
                other=0.0,
            ).to(tl.float32)
            v_tile = tl.load(
                vc_base + offs_t[:, None] * stride_vct + offs_d[None, :] * stride_vcd,
                mask=mask_td,
                other=0.0,
            ).to(tl.float32)

            scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scaling
            if IS_INT8:
                ks = tl.load(ks_base + offs_t * stride_kst, mask=mask_t, other=1.0).to(tl.float32)
                vs = tl.load(vs_base + offs_t * stride_vst, mask=mask_t, other=1.0).to(tl.float32)
                scores = scores * ks

            if HAS_SOFTCAP:
                x_sc = scores / softcap
                scores = softcap * (2.0 * tl.sigmoid(2.0 * x_sc) - 1.0)

            scores = tl.where(mask_t, scores, -1e30)
            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_t, tl.exp(scores - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            if IS_INT8:
                p_v = p * vs
            else:
                p_v = p

            acc = acc * alpha + tl.sum(p_v[:, None] * v_tile, axis=0)
            m_i = m_new
            l_i = l_new

        if SINGLE_SPLIT:
            out_vec = acc / tl.maximum(l_i, 1e-12)
            tl.store(
                FINAL_OUT_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od,
                out_vec.to(FINAL_OUT_ptr.dtype.element_ty),
                mask=mask_d,
            )
        else:
            pm_off = b * stride_pmb + hq * stride_pmh + pid_s * stride_pms
            tl.store(PARTIAL_M_ptr + pm_off, m_i)
            tl.store(PARTIAL_L_ptr + pm_off, l_i)
            po_off = b * stride_pob + hq * stride_poh + pid_s * stride_pos + offs_d * stride_pod
            tl.store(PARTIAL_OUT_ptr + po_off, acc, mask=mask_d)

    @triton.jit
    def _decode_attn_reduce_kernel(
        PARTIAL_OUT_ptr,
        PARTIAL_M_ptr,
        PARTIAL_L_ptr,
        FINAL_OUT_ptr,
        stride_pob, stride_poh, stride_pos, stride_pod,
        stride_pmb, stride_pmh, stride_pms,
        stride_ob, stride_oh, stride_od,
        HQ,
        D,
        NUM_SPLITS: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        b = pid_bh // HQ
        hq = pid_bh % HQ

        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D

        pm_base = PARTIAL_M_ptr + b * stride_pmb + hq * stride_pmh
        pl_base = PARTIAL_L_ptr + b * stride_pmb + hq * stride_pmh
        m_vals = tl.load(pm_base + offs_s * stride_pms)
        l_vals = tl.load(pl_base + offs_s * stride_pms)

        m_global = tl.max(m_vals, axis=0)
        weights = tl.where(l_vals > 0.0, tl.exp(m_vals - m_global), 0.0)
        l_global = tl.sum(l_vals * weights, axis=0)

        po_base = PARTIAL_OUT_ptr + b * stride_pob + hq * stride_poh
        acc = tl.zeros((BD,), dtype=tl.float32)
        for s in range(NUM_SPLITS):
            w_s = tl.load(PARTIAL_L_ptr + b * stride_pmb + hq * stride_pmh + s * stride_pms)
            if w_s > 0.0:
                m_s = tl.load(PARTIAL_M_ptr + b * stride_pmb + hq * stride_pmh + s * stride_pms)
                scale_s = tl.exp(m_s - m_global)
                p_out = tl.load(po_base + s * stride_pos + offs_d * stride_pod, mask=mask_d, other=0.0)
                acc += p_out * scale_s

        out_vec = acc / tl.maximum(l_global, 1e-12)
        tl.store(
            FINAL_OUT_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od,
            out_vec.to(FINAL_OUT_ptr.dtype.element_ty),
            mask=mask_d,
        )


def triton_kv_cache_write(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    start_pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> None:
    """Write ``k, v`` ``[B, H_kv, T_new, D]`` into preallocated cache (BF16/FP16/FP32 or INT8)."""
    B, HK, T_new, D = k.shape
    if B * HK * T_new == 0:
        return
    is_int8 = k_scales is not None and v_scales is not None
    has_pos_ptr = pos_tensor is not None
    BD = max(16, triton.next_power_of_2(D))
    ks_t = k_scales if is_int8 else k_cache
    vs_t = v_scales if is_int8 else v_cache

    _kv_write_kernel[(B * HK, T_new)](
        k, v, k_cache, v_cache, ks_t, vs_t,
        pos_tensor if has_pos_ptr else k,
        int(start_pos),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        ks_t.stride(0), ks_t.stride(1), ks_t.stride(2),
        vs_t.stride(0), vs_t.stride(1), vs_t.stride(2),
        HK, T_new, D,
        HAS_POS_PTR=has_pos_ptr,
        IS_INT8=is_int8,
        BD=BD,
        num_warps=4 if BD <= 256 else 8,
    )


def triton_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    scaling: float,
    kv_len: int = 1,
    kv_len_tensor: torch.Tensor | None = None,
    len_offset: int = 0,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    softcap: float | None = None,
    scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    """Split-K Flash-Decoding GQA attention for ``q [B, H_q, 1, D]`` over cached KV."""
    B, HQ, q_len, D = q.shape
    assert q_len == 1, f"triton_decode_attention requires q_len=1, got {q_len}"
    HK = k_cache.size(1)
    G_SIZE = HQ // HK
    is_int8 = k_scales is not None and v_scales is not None
    has_len_ptr = kv_len_tensor is not None
    has_softcap = softcap is not None
    cap_val = float(softcap) if has_softcap else 0.0

    if num_splits is None:
        if has_len_ptr:
            num_splits = 8
        elif kv_len <= 1024:
            num_splits = 1
        elif kv_len <= 2048:
            num_splits = 4
        else:
            num_splits = 8

    BLOCK_KV = 32
    BD = max(16, triton.next_power_of_2(D))
    out = torch.empty((B, HQ, 1, D), device=q.device, dtype=q.dtype)
    q_3d = q.view(B, HQ, D) if q.is_contiguous() else q.squeeze(2)
    out_3d = out.view(B, HQ, D)

    ks_t = k_scales if is_int8 else k_cache
    vs_t = v_scales if is_int8 else v_cache

    if num_splits == 1:
        p_out = out_3d
        p_m = out_3d
        p_l = out_3d
        _decode_attn_splitk_kernel[(B * HQ, 1)](
            q_3d, k_cache, v_cache, ks_t, vs_t,
            kv_len_tensor if has_len_ptr else q,
            int(kv_len),
            p_out, p_m, p_l, out_3d,
            float(scaling), cap_val,
            q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            ks_t.stride(0), ks_t.stride(1), ks_t.stride(2),
            vs_t.stride(0), vs_t.stride(1), vs_t.stride(2),
            0, 0, 0, 0,
            0, 0, 0,
            out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
            HQ, G_SIZE, D,
            NUM_SPLITS=1,
            BLOCK_KV=BLOCK_KV,
            BD=BD,
            HAS_LEN_PTR=has_len_ptr,
            LEN_OFFSET=int(len_offset),
            IS_INT8=is_int8,
            HAS_SOFTCAP=has_softcap,
            SINGLE_SPLIT=True,
            num_warps=4,
        )
        return out

    if scratch is not None:
        p_out, p_m, p_l = scratch
    else:
        p_out = torch.empty((B, HQ, num_splits, D), device=q.device, dtype=torch.float32)
        p_m = torch.empty((B, HQ, num_splits), device=q.device, dtype=torch.float32)
        p_l = torch.empty((B, HQ, num_splits), device=q.device, dtype=torch.float32)

    _decode_attn_splitk_kernel[(B * HQ, num_splits)](
        q_3d, k_cache, v_cache, ks_t, vs_t,
        kv_len_tensor if has_len_ptr else q,
        int(kv_len),
        p_out, p_m, p_l, out_3d,
        float(scaling), cap_val,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        ks_t.stride(0), ks_t.stride(1), ks_t.stride(2),
        vs_t.stride(0), vs_t.stride(1), vs_t.stride(2),
        p_out.stride(0), p_out.stride(1), p_out.stride(2), p_out.stride(3),
        p_m.stride(0), p_m.stride(1), p_m.stride(2),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        HQ, G_SIZE, D,
        NUM_SPLITS=num_splits,
        BLOCK_KV=BLOCK_KV,
        BD=BD,
        HAS_LEN_PTR=has_len_ptr,
        LEN_OFFSET=int(len_offset),
        IS_INT8=is_int8,
        HAS_SOFTCAP=has_softcap,
        SINGLE_SPLIT=False,
        num_warps=4,
    )
    _decode_attn_reduce_kernel[(B * HQ,)](
        p_out, p_m, p_l, out_3d,
        p_out.stride(0), p_out.stride(1), p_out.stride(2), p_out.stride(3),
        p_m.stride(0), p_m.stride(1), p_m.stride(2),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        HQ, D,
        NUM_SPLITS=num_splits,
        BD=BD,
        num_warps=4,
    )
    return out


def can_use_triton_kv_decode(q: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and q.size(-1) <= 256
    )
