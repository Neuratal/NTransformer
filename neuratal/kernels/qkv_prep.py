# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton QKV unpack + optional QK-RMSNorm + RoPE + optional value-residual blend.

Replaces up to 10 separate CUDA kernels and 4+ non-contiguous copies per GQA layer
(split + transpose + q_norm.contiguous() + q_norm + k_norm.contiguous() + k_norm +
value_residual + rope_q + rope_k + split backward copies) with a single fused Triton
forward kernel and a single fused Triton backward kernel writing directly into ``d_qkv``.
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

_MAX_HEAD_DIM = 256


if _HAS_TRITON:
    @triton.jit
    def _qkv_prep_fwd_kernel(
        QKV_ptr,
        COS_ptr,
        SIN_ptr,
        QW_ptr,
        KW_ptr,
        V0_ptr,
        VLOGIT_ptr,
        QO_ptr,
        KO_ptr,
        VO_ptr,
        RSTD_Q_ptr,
        RSTD_K_ptr,
        stride_qkv_b,
        stride_qkv_t,
        stride_cb,
        stride_ct,
        stride_sb,
        stride_st,
        stride_v0_b,
        stride_v0_h,
        stride_v0_t,
        stride_qo_b,
        stride_qo_h,
        stride_qo_t,
        stride_ko_b,
        stride_ko_h,
        stride_ko_t,
        stride_vo_b,
        stride_vo_h,
        stride_vo_t,
        B,
        HQ,
        HK,
        T,
        eps,
        HEAD_DIM: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HAS_QK_NORM: tl.constexpr,
        HAS_V_RES: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)

        total_q = B * HQ
        total_qk = total_q + B * HK

        offs_t = pid_t * BT + tl.arange(0, BT)
        mask_t = offs_t < T

        if pid_bh < total_qk:
            is_q = pid_bh < total_q
            if is_q:
                b = pid_bh // HQ
                h = pid_bh % HQ
                head_off = h * HEAD_DIM
                out_base = QO_ptr + b * stride_qo_b + h * stride_qo_h + offs_t[:, None] * stride_qo_t
                w_ptr = QW_ptr
                rstd_base = RSTD_Q_ptr + (b * HQ + h) * T + offs_t
            else:
                bh_k = pid_bh - total_q
                b = bh_k // HK
                h = bh_k % HK
                head_off = (HQ + h) * HEAD_DIM
                out_base = KO_ptr + b * stride_ko_b + h * stride_ko_h + offs_t[:, None] * stride_ko_t
                w_ptr = KW_ptr
                rstd_base = RSTD_K_ptr + (b * HK + h) * T + offs_t

            in_base = QKV_ptr + b * stride_qkv_b + offs_t[:, None] * stride_qkv_t + head_off
            offs_half = tl.arange(0, BLOCK_HALF)
            mask_half = offs_half < HALF_ROT
            mask_h2 = mask_t[:, None] & mask_half[None, :]

            x1 = tl.load(in_base + offs_half[None, :], mask=mask_h2, other=0.0)
            x2 = tl.load(in_base + HALF_ROT + offs_half[None, :], mask=mask_h2, other=0.0)
            out_dt = x1.dtype

            if ROTARY_DIM < HEAD_DIM:
                pass_len = HEAD_DIM - ROTARY_DIM
                offs_p = tl.arange(0, BLOCK_PASS)
                mask_p = offs_p < pass_len
                mask_p2 = mask_t[:, None] & mask_p[None, :]
                xp = tl.load(in_base + ROTARY_DIM + offs_p[None, :], mask=mask_p2, other=0.0)

            if HAS_QK_NORM:
                x1f = x1.to(tl.float32)
                x2f = x2.to(tl.float32)
                sq = tl.sum(x1f * x1f, axis=1) + tl.sum(x2f * x2f, axis=1)
                if ROTARY_DIM < HEAD_DIM:
                    xpf = xp.to(tl.float32)
                    sq += tl.sum(xpf * xpf, axis=1)
                rstd = tl.rsqrt(sq / HEAD_DIM + eps)
                if SAVE_RSTD:
                    tl.store(rstd_base, rstd, mask=mask_t)
                w1 = tl.load(w_ptr + offs_half, mask=mask_half, other=0.0).to(tl.float32)
                w2 = tl.load(w_ptr + HALF_ROT + offs_half, mask=mask_half, other=0.0).to(tl.float32)
                x1 = (x1f * rstd[:, None] * w1[None, :]).to(out_dt)
                x2 = (x2f * rstd[:, None] * w2[None, :]).to(out_dt)
                if ROTARY_DIM < HEAD_DIM:
                    wp = tl.load(w_ptr + ROTARY_DIM + offs_p, mask=mask_p, other=0.0).to(tl.float32)
                    xp = (xpf * rstd[:, None] * wp[None, :]).to(out_dt)

            c = tl.load(
                COS_ptr + b * stride_cb + offs_t[:, None] * stride_ct + offs_half[None, :],
                mask=mask_h2,
                other=1.0,
            ).to(out_dt)
            s = tl.load(
                SIN_ptr + b * stride_sb + offs_t[:, None] * stride_st + offs_half[None, :],
                mask=mask_h2,
                other=0.0,
            ).to(out_dt)

            y1 = x1 * c - x2 * s
            y2 = x2 * c + x1 * s
            tl.store(out_base + offs_half[None, :], y1, mask=mask_h2)
            tl.store(out_base + HALF_ROT + offs_half[None, :], y2, mask=mask_h2)
            if ROTARY_DIM < HEAD_DIM:
                tl.store(out_base + ROTARY_DIM + offs_p[None, :], xp, mask=mask_p2)
        else:
            bh_v = pid_bh - total_qk
            b = bh_v // HK
            h = bh_v % HK
            head_off = (HQ + HK + h) * HEAD_DIM
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            mask_2d = mask_t[:, None] & mask_d[None, :]
            v = tl.load(
                QKV_ptr + b * stride_qkv_b + offs_t[:, None] * stride_qkv_t + head_off + offs_d[None, :],
                mask=mask_2d,
                other=0.0,
            )
            if HAS_V_RES:
                g = tl.sigmoid(tl.load(VLOGIT_ptr + h).to(tl.float32))
                v0 = tl.load(
                    V0_ptr + b * stride_v0_b + h * stride_v0_h + offs_t[:, None] * stride_v0_t + offs_d[None, :],
                    mask=mask_2d,
                    other=0.0,
                ).to(tl.float32)
                v_out = ((1.0 - g) * v.to(tl.float32) + g * v0).to(v.dtype)
            else:
                v_out = v
            tl.store(
                VO_ptr + b * stride_vo_b + h * stride_vo_h + offs_t[:, None] * stride_vo_t + offs_d[None, :],
                v_out,
                mask=mask_2d,
            )

    @triton.jit
    def _qkv_prep_bwd_kernel(
        QKV_ptr,
        COS_ptr,
        SIN_ptr,
        QW_ptr,
        KW_ptr,
        RSTD_Q_ptr,
        RSTD_K_ptr,
        V0_ptr,
        VLOGIT_ptr,
        DQO_ptr,
        DKO_ptr,
        DVO_ptr,
        DQKV_ptr,
        PDQW_ptr,
        PDKW_ptr,
        DV0_ptr,
        PDVLOGIT_ptr,
        stride_qkv_b,
        stride_qkv_t,
        stride_dqkv_b,
        stride_dqkv_t,
        stride_cb,
        stride_ct,
        stride_sb,
        stride_st,
        stride_v0_b,
        stride_v0_h,
        stride_v0_t,
        stride_dqo_b,
        stride_dqo_h,
        stride_dqo_t,
        stride_dko_b,
        stride_dko_h,
        stride_dko_t,
        stride_dvo_b,
        stride_dvo_h,
        stride_dvo_t,
        stride_dv0_b,
        stride_dv0_h,
        stride_dv0_t,
        B,
        HQ,
        HK,
        T,
        T_GROUPS,
        HEAD_DIM: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HAS_QK_NORM: tl.constexpr,
        COMPUTE_DQW: tl.constexpr,
        COMPUTE_DKW: tl.constexpr,
        HAS_V_RES: tl.constexpr,
        COMPUTE_DV0: tl.constexpr,
        COMPUTE_DVLOGIT: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_g = tl.program_id(1)

        total_q = B * HQ
        total_qk = total_q + B * HK
        n_t_tiles = tl.cdiv(T, BT)

        if pid_bh < total_qk:
            is_q = pid_bh < total_q
            if is_q:
                b = pid_bh // HQ
                h = pid_bh % HQ
                head_off = h * HEAD_DIM
                w_ptr = QW_ptr
                need_dw = COMPUTE_DQW
                pdw_row = (pid_bh * T_GROUPS + pid_g) * HEAD_DIM
                pdw_ptr = PDQW_ptr
            else:
                bh_k = pid_bh - total_q
                b = bh_k // HK
                h = bh_k % HK
                head_off = (HQ + h) * HEAD_DIM
                w_ptr = KW_ptr
                need_dw = COMPUTE_DKW
                pdw_row = (bh_k * T_GROUPS + pid_g) * HEAD_DIM
                pdw_ptr = PDKW_ptr

            offs_half = tl.arange(0, BLOCK_HALF)
            mask_half = offs_half < HALF_ROT
            if ROTARY_DIM < HEAD_DIM:
                pass_len = HEAD_DIM - ROTARY_DIM
                offs_p = tl.arange(0, BLOCK_PASS)
                mask_p = offs_p < pass_len

            if HAS_QK_NORM:
                w1 = tl.load(w_ptr + offs_half, mask=mask_half, other=0.0).to(tl.float32)
                w2 = tl.load(w_ptr + HALF_ROT + offs_half, mask=mask_half, other=0.0).to(tl.float32)
                dw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
                dw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
                if ROTARY_DIM < HEAD_DIM:
                    wp = tl.load(w_ptr + ROTARY_DIM + offs_p, mask=mask_p, other=0.0).to(tl.float32)
                    dwp_acc = tl.zeros((BLOCK_PASS,), dtype=tl.float32)

            t_end = (pid_g + 1) if SINGLE_TILE else n_t_tiles
            t_step = 1 if SINGLE_TILE else T_GROUPS
            for tid in range(pid_g, t_end, t_step):
                offs_t = tid * BT + tl.arange(0, BT)
                mask_t = offs_t < T
                mask_h2 = mask_t[:, None] & mask_half[None, :]

                if is_q:
                    dy_base = DQO_ptr + b * stride_dqo_b + h * stride_dqo_h + offs_t[:, None] * stride_dqo_t
                    rstd_base = RSTD_Q_ptr + (b * HQ + h) * T + offs_t
                else:
                    dy_base = DKO_ptr + b * stride_dko_b + h * stride_dko_h + offs_t[:, None] * stride_dko_t
                    rstd_base = RSTD_K_ptr + (b * HK + h) * T + offs_t

                dy1 = tl.load(dy_base + offs_half[None, :], mask=mask_h2, other=0.0)
                dy2 = tl.load(dy_base + HALF_ROT + offs_half[None, :], mask=mask_h2, other=0.0)
                c = tl.load(
                    COS_ptr + b * stride_cb + offs_t[:, None] * stride_ct + offs_half[None, :],
                    mask=mask_h2,
                    other=1.0,
                ).to(dy1.dtype)
                s = tl.load(
                    SIN_ptr + b * stride_sb + offs_t[:, None] * stride_st + offs_half[None, :],
                    mask=mask_h2,
                    other=0.0,
                ).to(dy1.dtype)

                dqkv_base = DQKV_ptr + b * stride_dqkv_b + offs_t[:, None] * stride_dqkv_t + head_off
                if HAS_QK_NORM:
                    g1 = (dy1 * c + dy2 * s).to(tl.float32)
                    g2 = (dy2 * c - dy1 * s).to(tl.float32)
                    in_base = QKV_ptr + b * stride_qkv_b + offs_t[:, None] * stride_qkv_t + head_off
                    x1 = tl.load(in_base + offs_half[None, :], mask=mask_h2, other=0.0).to(tl.float32)
                    x2 = tl.load(in_base + HALF_ROT + offs_half[None, :], mask=mask_h2, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_base, mask=mask_t, other=0.0)
                    xh1 = x1 * rstd[:, None]
                    xh2 = x2 * rstd[:, None]
                    wdy1 = g1 * w1[None, :]
                    wdy2 = g2 * w2[None, :]
                    dot_sum = tl.sum(wdy1 * xh1, axis=1) + tl.sum(wdy2 * xh2, axis=1)
                    if ROTARY_DIM < HEAD_DIM:
                        mask_p2 = mask_t[:, None] & mask_p[None, :]
                        gp = tl.load(dy_base + ROTARY_DIM + offs_p[None, :], mask=mask_p2, other=0.0).to(tl.float32)
                        xp = tl.load(in_base + ROTARY_DIM + offs_p[None, :], mask=mask_p2, other=0.0).to(tl.float32)
                        xhp = xp * rstd[:, None]
                        wdyp = gp * wp[None, :]
                        dot_sum += tl.sum(wdyp * xhp, axis=1)
                    c1 = dot_sum / HEAD_DIM
                    dx1 = (wdy1 - xh1 * c1[:, None]) * rstd[:, None]
                    dx2 = (wdy2 - xh2 * c1[:, None]) * rstd[:, None]
                    tl.store(dqkv_base + offs_half[None, :], dx1.to(DQKV_ptr.dtype.element_ty), mask=mask_h2)
                    tl.store(dqkv_base + HALF_ROT + offs_half[None, :], dx2.to(DQKV_ptr.dtype.element_ty), mask=mask_h2)
                    if need_dw:
                        dw1_acc += tl.sum(g1 * xh1, axis=0)
                        dw2_acc += tl.sum(g2 * xh2, axis=0)
                    if ROTARY_DIM < HEAD_DIM:
                        dxp = (wdyp - xhp * c1[:, None]) * rstd[:, None]
                        tl.store(dqkv_base + ROTARY_DIM + offs_p[None, :], dxp.to(DQKV_ptr.dtype.element_ty), mask=mask_p2)
                        if need_dw:
                            dwp_acc += tl.sum(gp * xhp, axis=0)
                else:
                    g1 = dy1 * c + dy2 * s
                    g2 = dy2 * c - dy1 * s
                    tl.store(dqkv_base + offs_half[None, :], g1, mask=mask_h2)
                    tl.store(dqkv_base + HALF_ROT + offs_half[None, :], g2, mask=mask_h2)
                    if ROTARY_DIM < HEAD_DIM:
                        mask_p2 = mask_t[:, None] & mask_p[None, :]
                        gp = tl.load(dy_base + ROTARY_DIM + offs_p[None, :], mask=mask_p2, other=0.0)
                        tl.store(dqkv_base + ROTARY_DIM + offs_p[None, :], gp, mask=mask_p2)

            if HAS_QK_NORM and need_dw:
                tl.store(pdw_ptr + pdw_row + offs_half, dw1_acc, mask=mask_half)
                tl.store(pdw_ptr + pdw_row + HALF_ROT + offs_half, dw2_acc, mask=mask_half)
                if ROTARY_DIM < HEAD_DIM:
                    tl.store(pdw_ptr + pdw_row + ROTARY_DIM + offs_p, dwp_acc, mask=mask_p)
        else:
            bh_v = pid_bh - total_qk
            b = bh_v // HK
            h = bh_v % HK
            head_off = (HQ + HK + h) * HEAD_DIM
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM

            if HAS_V_RES:
                g = tl.sigmoid(tl.load(VLOGIT_ptr + h).to(tl.float32))
                dlogit_acc = 0.0

            t_end = (pid_g + 1) if SINGLE_TILE else n_t_tiles
            t_step = 1 if SINGLE_TILE else T_GROUPS
            for tid in range(pid_g, t_end, t_step):
                offs_t = tid * BT + tl.arange(0, BT)
                mask_t = offs_t < T
                mask_2d = mask_t[:, None] & mask_d[None, :]
                dvo = tl.load(
                    DVO_ptr + b * stride_dvo_b + h * stride_dvo_h + offs_t[:, None] * stride_dvo_t + offs_d[None, :],
                    mask=mask_2d,
                    other=0.0,
                )
                dqkv_base = DQKV_ptr + b * stride_dqkv_b + offs_t[:, None] * stride_dqkv_t + head_off
                if HAS_V_RES:
                    dvof = dvo.to(tl.float32)
                    dv_raw = (1.0 - g) * dvof
                    tl.store(dqkv_base + offs_d[None, :], dv_raw.to(DQKV_ptr.dtype.element_ty), mask=mask_2d)
                    if COMPUTE_DV0:
                        dv0 = g * dvof
                        tl.store(
                            DV0_ptr + b * stride_dv0_b + h * stride_dv0_h + offs_t[:, None] * stride_dv0_t + offs_d[None, :],
                            dv0.to(DV0_ptr.dtype.element_ty),
                            mask=mask_2d,
                        )
                    if COMPUTE_DVLOGIT:
                        v_raw = tl.load(
                            QKV_ptr + b * stride_qkv_b + offs_t[:, None] * stride_qkv_t + head_off + offs_d[None, :],
                            mask=mask_2d,
                            other=0.0,
                        ).to(tl.float32)
                        v0 = tl.load(
                            V0_ptr + b * stride_v0_b + h * stride_v0_h + offs_t[:, None] * stride_v0_t + offs_d[None, :],
                            mask=mask_2d,
                            other=0.0,
                        ).to(tl.float32)
                        dlogit_acc += tl.sum(tl.where(mask_2d, dvof * (v0 - v_raw), 0.0))
                else:
                    tl.store(dqkv_base + offs_d[None, :], dvo.to(DQKV_ptr.dtype.element_ty), mask=mask_2d)

            if HAS_V_RES and COMPUTE_DVLOGIT:
                tl.store(PDVLOGIT_ptr + (b * HK + h) * T_GROUPS + pid_g, dlogit_acc * g * (1.0 - g))

    @triton.jit
    def _qkv_decode_kv_write_kernel(
        QKV_ptr,
        COS_ptr,
        SIN_ptr,
        QW_ptr,
        KW_ptr,
        V0_ptr,
        VLOGIT_ptr,
        QO_ptr,
        V0_OUT_ptr,
        KC_ptr,
        VC_ptr,
        KS_ptr,
        VS_ptr,
        POS_ptr,
        start_pos_scalar,
        stride_qkv_b,
        stride_cb,
        stride_sb,
        stride_v0_b,
        stride_v0_h,
        stride_qo_b,
        stride_qo_h,
        stride_v0o_b,
        stride_v0o_h,
        stride_kcb,
        stride_kch,
        stride_kct,
        stride_vcb,
        stride_vch,
        stride_vct,
        stride_ksb,
        stride_ksh,
        stride_kst,
        stride_vsb,
        stride_vsh,
        stride_vst,
        B,
        HQ,
        HK,
        eps,
        HEAD_DIM: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HAS_QK_NORM: tl.constexpr,
        HAS_V_RES: tl.constexpr,
        WRITE_V0_OUT: tl.constexpr,
        HAS_POS_PTR: tl.constexpr,
        IS_INT8_KV: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_PASS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        total_q = B * HQ
        total_qk = total_q + B * HK

        if HAS_POS_PTR:
            dst_t = tl.load(POS_ptr).to(tl.int64)
        else:
            dst_t = tl.full((), start_pos_scalar, tl.int64)

        if pid_bh < total_qk:
            is_q = pid_bh < total_q
            if is_q:
                b = pid_bh // HQ
                h = pid_bh % HQ
                head_off = h * HEAD_DIM
                w_ptr = QW_ptr
            else:
                bh_k = pid_bh - total_q
                b = bh_k // HK
                h = bh_k % HK
                head_off = (HQ + h) * HEAD_DIM
                w_ptr = KW_ptr

            in_base = QKV_ptr + b * stride_qkv_b + head_off
            offs_half = tl.arange(0, BLOCK_HALF)
            mask_half = offs_half < HALF_ROT

            x1 = tl.load(in_base + offs_half, mask=mask_half, other=0.0)
            x2 = tl.load(in_base + HALF_ROT + offs_half, mask=mask_half, other=0.0)
            out_dt = x1.dtype

            if ROTARY_DIM < HEAD_DIM:
                pass_len = HEAD_DIM - ROTARY_DIM
                offs_p = tl.arange(0, BLOCK_PASS)
                mask_p = offs_p < pass_len
                xp = tl.load(in_base + ROTARY_DIM + offs_p, mask=mask_p, other=0.0)

            if HAS_QK_NORM:
                x1f = x1.to(tl.float32)
                x2f = x2.to(tl.float32)
                sq = tl.sum(x1f * x1f, axis=0) + tl.sum(x2f * x2f, axis=0)
                if ROTARY_DIM < HEAD_DIM:
                    xpf = xp.to(tl.float32)
                    sq += tl.sum(xpf * xpf, axis=0)
                rstd = tl.rsqrt(sq / HEAD_DIM + eps)
                w1 = tl.load(w_ptr + offs_half, mask=mask_half, other=0.0).to(tl.float32)
                w2 = tl.load(w_ptr + HALF_ROT + offs_half, mask=mask_half, other=0.0).to(tl.float32)
                x1 = (x1f * rstd * w1).to(out_dt)
                x2 = (x2f * rstd * w2).to(out_dt)
                if ROTARY_DIM < HEAD_DIM:
                    wp = tl.load(w_ptr + ROTARY_DIM + offs_p, mask=mask_p, other=0.0).to(tl.float32)
                    xp = (xpf * rstd * wp).to(out_dt)

            c = tl.load(COS_ptr + b * stride_cb + offs_half, mask=mask_half, other=1.0).to(out_dt)
            s = tl.load(SIN_ptr + b * stride_sb + offs_half, mask=mask_half, other=0.0).to(out_dt)
            y1 = x1 * c - x2 * s
            y2 = x2 * c + x1 * s

            if is_q:
                out_base = QO_ptr + b * stride_qo_b + h * stride_qo_h
                tl.store(out_base + offs_half, y1, mask=mask_half)
                tl.store(out_base + HALF_ROT + offs_half, y2, mask=mask_half)
                if ROTARY_DIM < HEAD_DIM:
                    tl.store(out_base + ROTARY_DIM + offs_p, xp, mask=mask_p)
            else:
                k_dst = KC_ptr + b * stride_kcb + h * stride_kch + dst_t * stride_kct
                if IS_INT8_KV:
                    y1f = y1.to(tl.float32)
                    y2f = y2.to(tl.float32)
                    amax = tl.maximum(
                        tl.max(tl.abs(tl.where(mask_half, y1f, 0.0)), axis=0),
                        tl.max(tl.abs(tl.where(mask_half, y2f, 0.0)), axis=0),
                    )
                    if ROTARY_DIM < HEAD_DIM:
                        xpf2 = xp.to(tl.float32)
                        amax = tl.maximum(amax, tl.max(tl.abs(tl.where(mask_p, xpf2, 0.0)), axis=0))
                    k_scale = tl.maximum(amax / 127.0, 1e-8)
                    q1 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(y1f / k_scale), -127.0), 127.0).to(tl.int8)
                    q2 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(y2f / k_scale), -127.0), 127.0).to(tl.int8)
                    tl.store(k_dst + offs_half, q1, mask=mask_half)
                    tl.store(k_dst + HALF_ROT + offs_half, q2, mask=mask_half)
                    if ROTARY_DIM < HEAD_DIM:
                        qp = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(xpf2 / k_scale), -127.0), 127.0).to(tl.int8)
                        tl.store(k_dst + ROTARY_DIM + offs_p, qp, mask=mask_p)
                    tl.store(KS_ptr + b * stride_ksb + h * stride_ksh + dst_t * stride_kst, k_scale.to(KS_ptr.dtype.element_ty))
                else:
                    tl.store(k_dst + offs_half, y1.to(KC_ptr.dtype.element_ty), mask=mask_half)
                    tl.store(k_dst + HALF_ROT + offs_half, y2.to(KC_ptr.dtype.element_ty), mask=mask_half)
                    if ROTARY_DIM < HEAD_DIM:
                        tl.store(k_dst + ROTARY_DIM + offs_p, xp.to(KC_ptr.dtype.element_ty), mask=mask_p)
        else:
            bh_v = pid_bh - total_qk
            b = bh_v // HK
            h = bh_v % HK
            head_off = (HQ + HK + h) * HEAD_DIM
            offs_d = tl.arange(0, BLOCK_D)
            mask_d = offs_d < HEAD_DIM
            v = tl.load(QKV_ptr + b * stride_qkv_b + head_off + offs_d, mask=mask_d, other=0.0)
            if HAS_V_RES:
                g = tl.sigmoid(tl.load(VLOGIT_ptr + h).to(tl.float32))
                v0 = tl.load(V0_ptr + b * stride_v0_b + h * stride_v0_h + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                v_out = ((1.0 - g) * v.to(tl.float32) + g * v0).to(v.dtype)
            else:
                v_out = v
            if WRITE_V0_OUT:
                tl.store(V0_OUT_ptr + b * stride_v0o_b + h * stride_v0o_h + offs_d, v_out, mask=mask_d)
            v_dst = VC_ptr + b * stride_vcb + h * stride_vch + dst_t * stride_vct
            if IS_INT8_KV:
                vf = v_out.to(tl.float32)
                v_scale = tl.maximum(tl.max(tl.abs(tl.where(mask_d, vf, 0.0)), axis=0) / 127.0, 1e-8)
                vq = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(vf / v_scale), -127.0), 127.0).to(tl.int8)
                tl.store(v_dst + offs_d, vq, mask=mask_d)
                tl.store(VS_ptr + b * stride_vsb + h * stride_vsh + dst_t * stride_vst, v_scale.to(VS_ptr.dtype.element_ty))
            else:
                tl.store(v_dst + offs_d, v_out.to(VC_ptr.dtype.element_ty), mask=mask_d)


def _prep_cos_sin_3d(cos: torch.Tensor, sin: torch.Tensor, B: int, T: int):
    # Normalize cos/sin to [B_eff, T, R] where B_eff is 1 or B, contiguous on last dim
    R = cos.size(-1)
    if cos.dim() == 4:
        # [1 or B, 1, T, R]
        c3 = cos.squeeze(1)
        s3 = sin.squeeze(1)
    elif cos.dim() == 2:
        c3 = cos.unsqueeze(0)
        s3 = sin.unsqueeze(0)
    elif cos.dim() == 3:
        c3, s3 = cos, sin
    else:
        c3 = cos.reshape(-1, T, R)
        s3 = sin.reshape(-1, T, R)
    if c3.stride(-1) != 1:
        c3 = c3.contiguous()
    if s3.stride(-1) != 1:
        s3 = s3.contiguous()
    stride_cb = 0 if c3.size(0) == 1 else c3.stride(0)
    stride_sb = 0 if s3.size(0) == 1 else s3.stride(0)
    return c3, s3, stride_cb, c3.stride(1), stride_sb, s3.stride(1)


class _TritonQKVPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v0: torch.Tensor | None,
        v_res_logit: torch.Tensor | None,
        HQ: int,
        HK: int,
        head_dim: int,
        rotary_dim: int,
        rms_eps: float,
    ):
        qkv_c = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
        B, T, _ = qkv_c.shape
        c3, s3, scb, sct, ssb, sst = _prep_cos_sin_3d(cos, sin, B, T)
        has_qk_norm = q_norm_w is not None and k_norm_w is not None
        has_v_res = v0 is not None and v_res_logit is not None

        q_out = torch.empty((B, HQ, T, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        k_out = torch.empty((B, HK, T, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        v_out = torch.empty((B, HK, T, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)

        if has_qk_norm:
            rstd_q = torch.empty((B, HQ, T), device=qkv_c.device, dtype=torch.float32)
            rstd_k = torch.empty((B, HK, T), device=qkv_c.device, dtype=torch.float32)
            qw_t, kw_t = q_norm_w, k_norm_w
        else:
            rstd_q = q_out
            rstd_k = k_out
            qw_t = q_out
            kw_t = k_out

        if has_v_res:
            v0_c = v0 if v0.stride(-1) == 1 else v0.contiguous()
            vl_t = v_res_logit
            sv0b, sv0h, sv0t = v0_c.stride(0), v0_c.stride(1), v0_c.stride(2)
        else:
            v0_c = v_out
            vl_t = v_out
            sv0b = sv0h = sv0t = 0

        if B * T > 0:
            half = rotary_dim // 2
            pass_len = head_dim - rotary_dim
            BT = 32 if T >= 32 else (16 if T >= 16 else max(1, triton.next_power_of_2(T)))
            BLOCK_HALF = max(16, triton.next_power_of_2(half))
            BLOCK_PASS = max(16, triton.next_power_of_2(pass_len)) if pass_len > 0 else 16
            BLOCK_D = max(16, triton.next_power_of_2(head_dim))
            _qkv_prep_fwd_kernel[(B * (HQ + 2 * HK), triton.cdiv(T, BT))](
                qkv_c, c3, s3, qw_t, kw_t, v0_c, vl_t,
                q_out, k_out, v_out, rstd_q, rstd_k,
                qkv_c.stride(0), qkv_c.stride(1),
                scb, sct, ssb, sst,
                sv0b, sv0h, sv0t,
                q_out.stride(0), q_out.stride(1), q_out.stride(2),
                k_out.stride(0), k_out.stride(1), k_out.stride(2),
                v_out.stride(0), v_out.stride(1), v_out.stride(2),
                B, HQ, HK, T, float(rms_eps),
                HEAD_DIM=head_dim,
                ROTARY_DIM=rotary_dim,
                HALF_ROT=half,
                HAS_QK_NORM=has_qk_norm,
                HAS_V_RES=has_v_res,
                SAVE_RSTD=has_qk_norm,
                BT=BT,
                BLOCK_HALF=BLOCK_HALF,
                BLOCK_PASS=BLOCK_PASS,
                BLOCK_D=BLOCK_D,
                num_warps=4,
            )

        ctx.save_for_backward(
            qkv_c if (has_qk_norm or has_v_res) else qkv_c.new_empty(0),
            c3,
            s3,
            q_norm_w if has_qk_norm else qkv_c.new_empty(0),
            k_norm_w if has_qk_norm else qkv_c.new_empty(0),
            rstd_q if has_qk_norm else qkv_c.new_empty(0),
            rstd_k if has_qk_norm else qkv_c.new_empty(0),
            v0_c if has_v_res else qkv_c.new_empty(0),
            v_res_logit if has_v_res else qkv_c.new_empty(0),
        )
        ctx.meta = (
            B, T, HQ, HK, head_dim, rotary_dim, has_qk_norm, has_v_res,
            qkv_c.dtype, qkv_c.device, scb, sct, ssb, sst,
        )
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor):
        qkv_c, c3, s3, qw, kw, rstd_q, rstd_k, v0_c, v_res_logit = ctx.saved_tensors
        B, T, HQ, HK, head_dim, rotary_dim, has_qk_norm, has_v_res, dt, dev, scb, sct, ssb, sst = ctx.meta

        dqo = grad_q if grad_q.stride(-1) == 1 else grad_q.contiguous()
        dko = grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()
        dvo = grad_v if grad_v.stride(-1) == 1 else grad_v.contiguous()

        need_qkv = bool(ctx.needs_input_grad[0])
        need_qw = bool(has_qk_norm and ctx.needs_input_grad[3])
        need_kw = bool(has_qk_norm and ctx.needs_input_grad[4])
        need_v0 = bool(has_v_res and ctx.needs_input_grad[5])
        need_vl = bool(has_v_res and ctx.needs_input_grad[6])

        dqkv = torch.empty((B, T, (HQ + 2 * HK) * head_dim), device=dev, dtype=dt)
        dv0 = torch.empty_like(v0_c) if need_v0 else dvo

        half = rotary_dim // 2
        pass_len = head_dim - rotary_dim
        BT = 32 if T >= 32 else (16 if T >= 16 else max(1, triton.next_power_of_2(T)))
        n_t_tiles = triton.cdiv(T, BT) if T > 0 else 1
        n_heads_total = B * (HQ + 2 * HK)
        single_tile = not (has_qk_norm or has_v_res)
        if single_tile:
            t_groups = n_t_tiles
        else:
            target_groups = max(1, (96 + max(1, n_heads_total) - 1) // max(1, n_heads_total))
            t_groups = min(n_t_tiles, min(8, max(2, target_groups)))

        pdqw = torch.empty((B * HQ * t_groups, head_dim), device=dev, dtype=torch.float32) if need_qw else dqkv
        pdkw = torch.empty((B * HK * t_groups, head_dim), device=dev, dtype=torch.float32) if need_kw else dqkv
        pdvl = torch.empty((B, HK, t_groups), device=dev, dtype=torch.float32) if need_vl else dqkv

        if B * T > 0:
            BLOCK_HALF = max(16, triton.next_power_of_2(half))
            BLOCK_PASS = max(16, triton.next_power_of_2(pass_len)) if pass_len > 0 else 16
            BLOCK_D = max(16, triton.next_power_of_2(head_dim))
            qkv_t = qkv_c if (has_qk_norm or has_v_res) else dqkv
            sv0b, sv0h, sv0t = (v0_c.stride(0), v0_c.stride(1), v0_c.stride(2)) if has_v_res else (0, 0, 0)
            sdv0b, sdv0h, sdv0t = (dv0.stride(0), dv0.stride(1), dv0.stride(2)) if need_v0 else (0, 0, 0)
            _qkv_prep_bwd_kernel[(n_heads_total, t_groups)](
                qkv_t, c3, s3, qw, kw, rstd_q, rstd_k, v0_c, v_res_logit,
                dqo, dko, dvo, dqkv, pdqw, pdkw, dv0, pdvl,
                qkv_t.stride(0), qkv_t.stride(1),
                dqkv.stride(0), dqkv.stride(1),
                scb, sct, ssb, sst,
                sv0b, sv0h, sv0t,
                dqo.stride(0), dqo.stride(1), dqo.stride(2),
                dko.stride(0), dko.stride(1), dko.stride(2),
                dvo.stride(0), dvo.stride(1), dvo.stride(2),
                sdv0b, sdv0h, sdv0t,
                B, HQ, HK, T, t_groups,
                HEAD_DIM=head_dim,
                ROTARY_DIM=rotary_dim,
                HALF_ROT=half,
                HAS_QK_NORM=has_qk_norm,
                COMPUTE_DQW=need_qw,
                COMPUTE_DKW=need_kw,
                HAS_V_RES=has_v_res,
                COMPUTE_DV0=need_v0,
                COMPUTE_DVLOGIT=need_vl,
                SINGLE_TILE=single_tile,
                BT=BT,
                BLOCK_HALF=BLOCK_HALF,
                BLOCK_PASS=BLOCK_PASS,
                BLOCK_D=BLOCK_D,
                num_warps=4,
            )

        dqw = pdqw.sum(dim=0).to(qw.dtype) if (need_qw and B * T > 0) else (torch.zeros_like(qw) if need_qw else None)
        dkw = pdkw.sum(dim=0).to(kw.dtype) if (need_kw and B * T > 0) else (torch.zeros_like(kw) if need_kw else None)
        dvl = pdvl.sum(dim=(0, 2)).to(v_res_logit.dtype) if (need_vl and B * T > 0) else (torch.zeros_like(v_res_logit) if need_vl else None)
        return (
            dqkv if need_qkv else None,
            None,
            None,
            dqw,
            dkw,
            dv0 if need_v0 else None,
            dvl,
            None, None, None, None, None,
        )


def _qkv_prep_infer(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    v0: torch.Tensor | None,
    v_res_logit: torch.Tensor | None,
    HQ: int,
    HK: int,
    head_dim: int,
    rotary_dim: int,
    rms_eps: float,
):
    qkv_c = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    B, T, _ = qkv_c.shape
    c3, s3, scb, sct, ssb, sst = _prep_cos_sin_3d(cos, sin, B, T)
    has_qk_norm = q_norm_w is not None and k_norm_w is not None
    has_v_res = v0 is not None and v_res_logit is not None

    q_out = torch.empty((B, HQ, T, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
    k_out = torch.empty((B, HK, T, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
    v_out = torch.empty((B, HK, T, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
    qw_t = q_norm_w if has_qk_norm else q_out
    kw_t = k_norm_w if has_qk_norm else k_out
    if has_v_res:
        v0_c = v0 if v0.stride(-1) == 1 else v0.contiguous()
        vl_t = v_res_logit
        sv0b, sv0h, sv0t = v0_c.stride(0), v0_c.stride(1), v0_c.stride(2)
    else:
        v0_c = v_out
        vl_t = v_out
        sv0b = sv0h = sv0t = 0

    if B * T > 0:
        half = rotary_dim // 2
        pass_len = head_dim - rotary_dim
        BT = 16 if T >= 16 else max(1, triton.next_power_of_2(T))
        BLOCK_HALF = max(16, triton.next_power_of_2(half))
        BLOCK_PASS = max(16, triton.next_power_of_2(pass_len)) if pass_len > 0 else 16
        BLOCK_D = max(16, triton.next_power_of_2(head_dim))
        _qkv_prep_fwd_kernel[(B * (HQ + 2 * HK), triton.cdiv(T, BT))](
            qkv_c, c3, s3, qw_t, kw_t, v0_c, vl_t,
            q_out, k_out, v_out, q_out, k_out,
            qkv_c.stride(0), qkv_c.stride(1),
            scb, sct, ssb, sst,
            sv0b, sv0h, sv0t,
            q_out.stride(0), q_out.stride(1), q_out.stride(2),
            k_out.stride(0), k_out.stride(1), k_out.stride(2),
            v_out.stride(0), v_out.stride(1), v_out.stride(2),
            B, HQ, HK, T, float(rms_eps),
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            HALF_ROT=half,
            HAS_QK_NORM=has_qk_norm,
            HAS_V_RES=has_v_res,
            SAVE_RSTD=False,
            BT=BT,
            BLOCK_HALF=BLOCK_HALF,
            BLOCK_PASS=BLOCK_PASS,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
    return q_out, k_out, v_out


def can_use_triton_qkv_prep(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    head_dim: int,
    rotary_dim: int,
) -> bool:
    return (
        _HAS_TRITON
        and qkv.is_cuda
        and cos.is_cuda
        and qkv.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and 2 <= rotary_dim <= head_dim <= _MAX_HEAD_DIM
        and (rotary_dim % 2 == 0)
    )


def triton_qkv_prep(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    rms_eps: float = 1e-5,
    v0: torch.Tensor | None = None,
    v_res_logit: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV unpack + optional QK-RMSNorm + RoPE + optional value residual."""
    needs_grad = torch.is_grad_enabled() and (
        qkv.requires_grad
        or (q_norm_w is not None and q_norm_w.requires_grad)
        or (k_norm_w is not None and k_norm_w.requires_grad)
        or (v0 is not None and v0.requires_grad)
        or (v_res_logit is not None and v_res_logit.requires_grad)
    )
    if not needs_grad:
        return _qkv_prep_infer(
            qkv, cos, sin, q_norm_w, k_norm_w, v0, v_res_logit,
            num_heads, num_kv_heads, head_dim, rotary_dim, rms_eps,
        )
    return _TritonQKVPrepFn.apply(
        qkv, cos, sin, q_norm_w, k_norm_w, v0, v_res_logit,
        num_heads, num_kv_heads, head_dim, rotary_dim, rms_eps,
    )


def triton_qkv_decode_kv_write(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    start_pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    rms_eps: float = 1e-5,
    v0: torch.Tensor | None = None,
    v_res_logit: torch.Tensor | None = None,
    return_v0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused 1-token QKV unpack + QK-norm + RoPE + v_res + direct KV-cache write (BF16/FP16 or INT8)."""
    qkv_c = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    B = qkv_c.size(0)
    c3, s3, scb, _, ssb, _ = _prep_cos_sin_3d(cos, sin, B, 1)
    has_qk_norm = q_norm_w is not None and k_norm_w is not None
    has_v_res = v0 is not None and v_res_logit is not None
    is_int8_kv = k_scales is not None and v_scales is not None
    has_pos_ptr = pos_tensor is not None

    q_out = torch.empty((B, num_heads, 1, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
    v0_out = torch.empty((B, num_kv_heads, 1, head_dim), device=qkv_c.device, dtype=qkv_c.dtype) if return_v0 else None
    v0o_t = v0_out if return_v0 else q_out
    qw_t = q_norm_w if has_qk_norm else q_out
    kw_t = k_norm_w if has_qk_norm else q_out
    if has_v_res:
        v0_c = v0 if v0.stride(-1) == 1 else v0.contiguous()
        vl_t = v_res_logit
        sv0b, sv0h = v0_c.stride(0), v0_c.stride(1)
    else:
        v0_c = q_out
        vl_t = q_out
        sv0b = sv0h = 0

    ks_t = k_scales if is_int8_kv else k_cache
    vs_t = v_scales if is_int8_kv else v_cache

    half = rotary_dim // 2
    pass_len = head_dim - rotary_dim
    BLOCK_HALF = max(16, triton.next_power_of_2(half))
    BLOCK_PASS = max(16, triton.next_power_of_2(pass_len)) if pass_len > 0 else 16
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))

    _qkv_decode_kv_write_kernel[(B * (num_heads + 2 * num_kv_heads),)](
        qkv_c, c3, s3, qw_t, kw_t, v0_c, vl_t,
        q_out, v0o_t, k_cache, v_cache, ks_t, vs_t,
        pos_tensor if has_pos_ptr else q_out,
        int(start_pos),
        qkv_c.stride(0),
        scb, ssb,
        sv0b, sv0h,
        q_out.stride(0), q_out.stride(1),
        v0o_t.stride(0), v0o_t.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        ks_t.stride(0), ks_t.stride(1), ks_t.stride(2),
        vs_t.stride(0), vs_t.stride(1), vs_t.stride(2),
        B, num_heads, num_kv_heads, float(rms_eps),
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROT=half,
        HAS_QK_NORM=has_qk_norm,
        HAS_V_RES=has_v_res,
        WRITE_V0_OUT=return_v0,
        HAS_POS_PTR=has_pos_ptr,
        IS_INT8_KV=is_int8_kv,
        BLOCK_HALF=BLOCK_HALF,
        BLOCK_PASS=BLOCK_PASS,
        BLOCK_D=BLOCK_D,
        num_warps=2 if BLOCK_D <= 128 else 4,
    )
    return q_out, v0_out
