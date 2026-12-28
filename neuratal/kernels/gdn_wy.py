# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused register-resident Triton WY chunk preparation & output RMSNorm*SiLU-gate for Gated DeltaNet.

Replaces ~50 forward / ~70 backward PyTorch ops, 12+ layout permute/reshape copies,
and batched cuSOLVER ``torch.linalg.solve_triangular`` calls per GDN layer with:
  1. ``triton_gdn_wy_prep``: reads ``q_raw, k_raw, v_raw [B, T, H, d]`` and
     ``alpha_raw, beta_raw [B, T, H]`` directly, performs L2-norm, sigmoid, cumsum log-decay,
     exact block-recursive Schur-complement inversion ``T = (I + A)^{-1}``, and produces
     contiguous ``[nc, BH, C, d]`` / ``[nc, BH, C, C]`` scan inputs in ONE launch
     (with exact analytical backward ``dA = -tril_{-1}(T^T dT T^T)`` in ONE launch!).
  2. ``triton_gdn_out_norm_gate``: reads chunk scan output ``[nc, BH, C, d]`` directly,
     applies per-head ``RMSNorm * silu(gate_raw)``, and writes contiguous ``[B, T, H*d]``
     for ``o_proj`` in ONE launch (fwd + bwd).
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
    def _gdn_wy_prep_fwd_kernel(
        QR_ptr, KR_ptr, VR_ptr, AR_ptr, BR_ptr,
        W_ptr, V_ptr, QS_ptr, KS_ptr, QKD_ptr, EXPG_ptr,
        T_ptr, G_ptr, QINV_ptr, KINV_ptr,
        B, T_len, H, nc, C_dim, D_dim,
        stride_qb, stride_qt, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_ab, stride_at, stride_ah,
        stride_bb, stride_bt, stride_bh,
        stride_wc, stride_wbh, stride_wt,
        stride_qkc, stride_qkbh, stride_qkr,
        stride_ec, stride_ebh,
        stride_gc, stride_gbh,
        BC: tl.constexpr,
        BD: tl.constexpr,
        IS_FP32: tl.constexpr,
        SAVE_BWD: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_c = tl.arange(0, BC)
        offs_d = tl.arange(0, BD)
        t_idx = pid_c * C_dim + offs_c
        mask_c = offs_c < C_dim
        mask_t = (t_idx < T_len) & mask_c
        mask_d = offs_d < D_dim
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_cd = mask_c[:, None] & mask_d[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]

        q_raw = tl.load(
            QR_ptr + b * stride_qb + t_idx[:, None] * stride_qt + h * stride_qh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        k_raw = tl.load(
            KR_ptr + b * stride_kb + t_idx[:, None] * stride_kt + h * stride_kh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        v_raw = tl.load(
            VR_ptr + b * stride_vb + t_idx[:, None] * stride_vt + h * stride_vh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)

        a_raw = tl.load(AR_ptr + b * stride_ab + t_idx * stride_at + h * stride_ah, mask=mask_t, other=0.0).to(tl.float32)
        b_raw = tl.load(BR_ptr + b * stride_bb + t_idx * stride_bt + h * stride_bh, mask=mask_t, other=0.0).to(tl.float32)
        alpha = tl.where(mask_t, tl.sigmoid(a_raw), 1.0)
        beta = tl.where(mask_t, tl.sigmoid(b_raw), 0.0)

        log_a = tl.where(mask_c, tl.log(tl.maximum(alpha, 1e-6)), 0.0)
        g = tl.cumsum(log_a, axis=0)
        g_last = tl.sum(log_a, axis=0)
        exp_g = tl.exp(g)
        exp_g_last = tl.exp(g_last)

        # L2 normalize q and k (matches F.normalize(x.float(), dim=-1, eps=1e-12))
        q_invn = tl.where(mask_t, tl.rsqrt(tl.maximum(tl.sum(q_raw * q_raw, axis=1), 1e-24)), 0.0)
        k_invn = tl.where(mask_t, tl.rsqrt(tl.maximum(tl.sum(k_raw * k_raw, axis=1), 1e-24)), 0.0)
        q = q_raw * q_invn[:, None]
        k = k_raw * k_invn[:, None]

        out_dt = W_ptr.dtype.element_ty
        if IS_FP32:
            kk = tl.dot(k, tl.trans(k), input_precision="ieee")
            qk = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            k_m = k.to(out_dt)
            q_m = q.to(out_dt)
            kk = tl.dot(k_m, tl.trans(k_m), out_dtype=tl.float32)
            qk = tl.dot(q_m, tl.trans(k_m), out_dtype=tl.float32)

        r = offs_c[:, None]
        col = offs_c[None, :]
        g_diff = g[:, None] - g[None, :]
        tril = (r >= col) & mask_cc
        strict_tril = (r > col) & mask_cc
        lower_decay = tl.where(tril, tl.exp(tl.where(tril, g_diff, -1e4)), 0.0)
        strict_decay = tl.where(strict_tril, tl.exp(tl.where(strict_tril, g_diff, -1e4)), 0.0)

        qk_decay = qk * lower_decay
        A = (beta[:, None] * kk) * strict_decay

        # Exact block-recursive Schur complement inversion T = (I + A)^{-1} for BC <= 64
        # Every intermediate block has O(1) norm (no catastrophic blowup even when keys align).
        dot_prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"
        T_cur = tl.where(r == col, 1.0, 0.0)
        m1 = ((r >> 1) == (col >> 1)) & ((r & 1) >= 1) & ((col & 1) < 1)
        T_cur = T_cur - tl.where(m1, A, 0.0)

        m2 = ((r >> 2) == (col >> 2)) & ((r & 3) >= 2) & ((col & 3) < 2)
        tmp = tl.dot(T_cur, tl.where(m2, A, 0.0), input_precision=dot_prec)
        T_cur = T_cur - tl.dot(tmp, T_cur, input_precision=dot_prec)

        m4 = ((r >> 3) == (col >> 3)) & ((r & 7) >= 4) & ((col & 7) < 4)
        tmp = tl.dot(T_cur, tl.where(m4, A, 0.0), input_precision=dot_prec)
        T_cur = T_cur - tl.dot(tmp, T_cur, input_precision=dot_prec)

        m8 = ((r >> 4) == (col >> 4)) & ((r & 15) >= 8) & ((col & 15) < 8)
        tmp = tl.dot(T_cur, tl.where(m8, A, 0.0), input_precision=dot_prec)
        T_cur = T_cur - tl.dot(tmp, T_cur, input_precision=dot_prec)

        if BC >= 32:
            m16 = ((r >> 5) == (col >> 5)) & ((r & 31) >= 16) & ((col & 31) < 16)
            tmp = tl.dot(T_cur, tl.where(m16, A, 0.0), input_precision=dot_prec)
            T_cur = T_cur - tl.dot(tmp, T_cur, input_precision=dot_prec)

        if BC >= 64:
            m32 = (r >= 32) & (col < 32)
            tmp = tl.dot(T_cur, tl.where(m32, A, 0.0), input_precision=dot_prec)
            T_cur = T_cur - tl.dot(tmp, T_cur, input_precision=dot_prec)

        kb = k * (beta * exp_g)[:, None]
        vb = v_raw * beta[:, None]
        if IS_FP32:
            W_out = tl.dot(T_cur, kb, input_precision="ieee")
            V_out = tl.dot(T_cur, vb, input_precision="ieee")
        else:
            T_low = T_cur.to(out_dt)
            W_out = tl.dot(T_low, kb.to(out_dt), out_dtype=tl.float32)
            V_out = tl.dot(T_low, vb.to(out_dt), out_dtype=tl.float32)

        q_scaled = q * exp_g[:, None]
        k_scaled = k * tl.exp(tl.minimum(g_last - g, 0.0))[:, None]

        base_cd = pid_c * stride_wc + pid_bh * stride_wbh + offs_c[:, None] * stride_wt + offs_d[None, :]
        base_cc = pid_c * stride_qkc + pid_bh * stride_qkbh + offs_c[:, None] * stride_qkr + offs_c[None, :]

        tl.store(W_ptr + base_cd, W_out.to(out_dt), mask=mask_cd)
        tl.store(V_ptr + base_cd, V_out.to(out_dt), mask=mask_cd)
        tl.store(QS_ptr + base_cd, q_scaled.to(out_dt), mask=mask_cd)
        tl.store(KS_ptr + base_cd, k_scaled.to(out_dt), mask=mask_cd)
        tl.store(QKD_ptr + base_cc, qk_decay.to(out_dt), mask=mask_cc)
        tl.store(EXPG_ptr + pid_c * stride_ec + pid_bh * stride_ebh, exp_g_last)

        if SAVE_BWD:
            tl.store(T_ptr + base_cc, T_cur, mask=mask_cc)
            base_g = pid_c * stride_gc + pid_bh * stride_gbh + offs_c
            tl.store(G_ptr + base_g, g, mask=mask_c)
            tl.store(QINV_ptr + base_g, q_invn, mask=mask_c)
            tl.store(KINV_ptr + base_g, k_invn, mask=mask_c)

    @triton.jit
    def _gdn_wy_prep_bwd_kernel(
        QR_ptr, KR_ptr, VR_ptr, AR_ptr, BR_ptr,
        T_ptr, G_ptr, QINV_ptr, KINV_ptr,
        DW_ptr, DV_ptr, DQS_ptr, DKS_ptr, DQKD_ptr, DEXPG_ptr,
        DQR_ptr, DKR_ptr, DVR_ptr, DAR_ptr, DBR_ptr,
        B, T_len, H, nc, C_dim, D_dim,
        stride_qb, stride_qt, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_ab, stride_at, stride_ah,
        stride_bb, stride_bt, stride_bh,
        stride_dqb, stride_dqt, stride_dqh,
        stride_dkb, stride_dkt, stride_dkh,
        stride_dvb, stride_dvt, stride_dvh,
        stride_dab, stride_dat, stride_dah,
        stride_dbb, stride_dbt, stride_dbh,
        stride_wc, stride_wbh, stride_wt,
        stride_qkc, stride_qkbh, stride_qkr,
        stride_ec, stride_ebh,
        stride_gc, stride_gbh,
        BC: tl.constexpr,
        BD: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_c = tl.arange(0, BC)
        offs_d = tl.arange(0, BD)
        t_idx = pid_c * C_dim + offs_c
        mask_c = offs_c < C_dim
        mask_t = (t_idx < T_len) & mask_c
        mask_d = offs_d < D_dim
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_cd = mask_c[:, None] & mask_d[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]

        base_cd = pid_c * stride_wc + pid_bh * stride_wbh + offs_c[:, None] * stride_wt + offs_d[None, :]
        base_cc = pid_c * stride_qkc + pid_bh * stride_qkbh + offs_c[:, None] * stride_qkr + offs_c[None, :]
        base_g = pid_c * stride_gc + pid_bh * stride_gbh + offs_c

        a_raw = tl.load(AR_ptr + b * stride_ab + t_idx * stride_at + h * stride_ah, mask=mask_t, other=0.0).to(tl.float32)
        b_raw = tl.load(BR_ptr + b * stride_bb + t_idx * stride_bt + h * stride_bh, mask=mask_t, other=0.0).to(tl.float32)
        alpha = tl.where(mask_t, tl.sigmoid(a_raw), 1.0)
        beta = tl.where(mask_t, tl.sigmoid(b_raw), 0.0)

        g = tl.load(G_ptr + base_g, mask=mask_c, other=0.0).to(tl.float32)
        k_invn = tl.load(KINV_ptr + base_g, mask=mask_c, other=0.0).to(tl.float32)
        g_last = tl.sum(tl.where(offs_c == (C_dim - 1), g, 0.0), axis=0)
        exp_g = tl.where(mask_c, tl.exp(g), 0.0)
        exp_g_last = tl.exp(g_last)

        k_raw = tl.load(
            KR_ptr + b * stride_kb + t_idx[:, None] * stride_kt + h * stride_kh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        k = k_raw * k_invn[:, None]

        dot_prec: tl.constexpr = "ieee" if IS_FP32 else "tf32"
        in_dt = DW_ptr.dtype.element_ty

        # Phase 1: W = T @ kb, V_raw = T @ vb, T = (I + A)^{-1}
        T_mat = tl.load(T_ptr + base_cc, mask=mask_cc, other=0.0).to(tl.float32)
        Tt = tl.trans(T_mat)
        dW = tl.load(DW_ptr + base_cd, mask=mask_cd, other=0.0).to(tl.float32)
        kb = k * (beta * exp_g)[:, None]
        if IS_FP32:
            dT = tl.dot(dW, tl.trans(kb), input_precision="ieee")
            d_kb = tl.dot(Tt, dW, input_precision="ieee")
        else:
            dT = tl.dot(dW.to(in_dt), tl.trans(kb.to(in_dt)), out_dtype=tl.float32)
            d_kb = tl.dot(Tt.to(in_dt), dW.to(in_dt), out_dtype=tl.float32)
        d_k_acc = d_kb * (beta * exp_g)[:, None]
        dkb_k = tl.sum(d_kb * k, axis=1)
        d_beta_acc = dkb_k * exp_g
        d_exp_g_acc = dkb_k * beta

        v_raw = tl.load(
            VR_ptr + b * stride_vb + t_idx[:, None] * stride_vt + h * stride_vh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        dV = tl.load(DV_ptr + base_cd, mask=mask_cd, other=0.0).to(tl.float32)
        vb = v_raw * beta[:, None]
        if IS_FP32:
            dT += tl.dot(dV, tl.trans(vb), input_precision="ieee")
            d_vb = tl.dot(Tt, dV, input_precision="ieee")
        else:
            dT += tl.dot(dV.to(in_dt), tl.trans(vb.to(in_dt)), out_dtype=tl.float32)
            d_vb = tl.dot(Tt.to(in_dt), dV.to(in_dt), out_dtype=tl.float32)
        d_v_raw = d_vb * beta[:, None]
        tl.store(
            DVR_ptr + b * stride_dvb + t_idx[:, None] * stride_dvt + h * stride_dvh + offs_d[None, :],
            d_v_raw.to(DVR_ptr.dtype.element_ty),
            mask=mask_td,
        )
        d_beta_acc += tl.sum(d_vb * v_raw, axis=1)

        # Analytical inverse adjoint: dA = -tril_{-1}(T^T @ dT @ T^T)
        r = offs_c[:, None]
        col = offs_c[None, :]
        strict_tril = (r > col) & mask_cc
        dA = -tl.dot(tl.dot(Tt, dT, input_precision=dot_prec), Tt, input_precision=dot_prec)
        dA = tl.where(strict_tril, dA, 0.0)

        # Phase 2: A = (beta * kk) * strict_decay
        if IS_FP32:
            kk = tl.dot(k, tl.trans(k), input_precision="ieee")
        else:
            k_m = k.to(in_dt)
            kk = tl.dot(k_m, tl.trans(k_m), out_dtype=tl.float32)
        g_diff = g[:, None] - g[None, :]
        strict_decay = tl.where(strict_tril, tl.exp(tl.where(strict_tril, g_diff, -1e4)), 0.0)
        kk_sd = kk * strict_decay
        d_beta_acc += tl.sum(dA * kk_sd, axis=1)
        d_g_diff = dA * (beta[:, None] * kk_sd)
        d_kk = dA * (beta[:, None] * strict_decay)
        d_kk_sym = d_kk + tl.trans(d_kk)
        if IS_FP32:
            d_k_acc += tl.dot(d_kk_sym, k, input_precision="ieee")
        else:
            d_k_acc += tl.dot(d_kk_sym.to(in_dt), k.to(in_dt), out_dtype=tl.float32)

        # Phase 3: QKD = qk * lower_decay, QS, KS
        q_invn = tl.load(QINV_ptr + base_g, mask=mask_c, other=0.0).to(tl.float32)
        q_raw = tl.load(
            QR_ptr + b * stride_qb + t_idx[:, None] * stride_qt + h * stride_qh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        q = q_raw * q_invn[:, None]
        dQKD = tl.load(DQKD_ptr + base_cc, mask=mask_cc, other=0.0).to(tl.float32)
        tril = (r >= col) & mask_cc
        lower_decay = tl.where(tril, tl.exp(tl.where(tril, g_diff, -1e4)), 0.0)
        if IS_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            qk = tl.dot(q.to(in_dt), tl.trans(k.to(in_dt)), out_dtype=tl.float32)
        d_g_diff += dQKD * (qk * lower_decay)
        d_g = tl.sum(d_g_diff, axis=1) - tl.sum(d_g_diff, axis=0)
        d_qk = dQKD * lower_decay
        if IS_FP32:
            d_q_acc = tl.dot(d_qk, k, input_precision="ieee")
            d_k_acc += tl.dot(tl.trans(d_qk), q, input_precision="ieee")
        else:
            d_qk_m = d_qk.to(in_dt)
            d_q_acc = tl.dot(d_qk_m, k.to(in_dt), out_dtype=tl.float32)
            d_k_acc += tl.dot(tl.trans(d_qk_m), q.to(in_dt), out_dtype=tl.float32)

        dQS = tl.load(DQS_ptr + base_cd, mask=mask_cd, other=0.0).to(tl.float32)
        d_q_acc += dQS * exp_g[:, None]
        d_exp_g_acc += tl.sum(dQS * q, axis=1)

        eg_rev = tl.where(mask_c, tl.exp(tl.minimum(g_last - g, 0.0)), 0.0)
        dKS = tl.load(DKS_ptr + base_cd, mask=mask_cd, other=0.0).to(tl.float32)
        d_k_acc += dKS * eg_rev[:, None]
        d_rev = tl.sum(dKS * k, axis=1) * eg_rev
        dEXPG = tl.load(DEXPG_ptr + pid_c * stride_ec + pid_bh * stride_ebh).to(tl.float32)
        d_g_last = tl.sum(d_rev, axis=0) + dEXPG * exp_g_last
        d_g = d_g - d_rev + d_exp_g_acc * exp_g + tl.where(offs_c == (C_dim - 1), d_g_last, 0.0)

        # Reverse cumsum & sigmoid/L2-norm Jacobians
        d_g_masked = tl.where(mask_c, d_g, 0.0)
        d_log_a = tl.sum(d_g_masked, axis=0) - tl.cumsum(d_g_masked, axis=0) + d_g_masked
        d_alpha = tl.where(mask_t & (alpha > 1e-6), d_log_a / alpha, 0.0)
        d_a_raw = d_alpha * alpha * (1.0 - alpha)
        d_b_raw = tl.where(mask_t, d_beta_acc, 0.0) * beta * (1.0 - beta)

        d_q_raw = (d_q_acc - q * tl.sum(d_q_acc * q, axis=1)[:, None]) * q_invn[:, None]
        d_k_raw = (d_k_acc - k * tl.sum(d_k_acc * k, axis=1)[:, None]) * k_invn[:, None]

        tl.store(
            DQR_ptr + b * stride_dqb + t_idx[:, None] * stride_dqt + h * stride_dqh + offs_d[None, :],
            d_q_raw.to(DQR_ptr.dtype.element_ty),
            mask=mask_td,
        )
        tl.store(
            DKR_ptr + b * stride_dkb + t_idx[:, None] * stride_dkt + h * stride_dkh + offs_d[None, :],
            d_k_raw.to(DKR_ptr.dtype.element_ty),
            mask=mask_td,
        )
        tl.store(
            DAR_ptr + b * stride_dab + t_idx * stride_dat + h * stride_dah,
            d_a_raw.to(DAR_ptr.dtype.element_ty),
            mask=mask_t,
        )
        tl.store(
            DBR_ptr + b * stride_dbb + t_idx * stride_dbt + h * stride_dbh,
            d_b_raw.to(DBR_ptr.dtype.element_ty),
            mask=mask_t,
        )

    @triton.jit
    def _gdn_out_norm_gate_fwd_kernel(
        ONC_ptr, GATE_ptr, W_ptr, OUT_ptr, RSTD_ptr,
        B, T_len, H, C_dim, D_dim, eps,
        stride_oc, stride_obh, stride_ot,
        stride_gb, stride_gt, stride_gh,
        stride_yb, stride_yt, stride_yh,
        SAVE_RSTD: tl.constexpr,
        BC: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_c = tl.arange(0, BC)
        offs_d = tl.arange(0, BD)
        t_idx = pid_c * C_dim + offs_c
        mask_c = offs_c < C_dim
        mask_t = (t_idx < T_len) & mask_c
        mask_d = offs_d < D_dim
        mask_td = mask_t[:, None] & mask_d[None, :]

        o_val = tl.load(
            ONC_ptr + pid_c * stride_oc + pid_bh * stride_obh + offs_c[:, None] * stride_ot + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        g_raw = tl.load(
            GATE_ptr + b * stride_gb + t_idx[:, None] * stride_gt + h * stride_gh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        rstd = tl.rsqrt(tl.sum(o_val * o_val, axis=1) / D_dim + eps)
        if SAVE_RSTD:
            tl.store(RSTD_ptr + (pid_c * (B * H) + pid_bh) * C_dim + offs_c, rstd, mask=mask_t)
        o_norm = o_val * rstd[:, None] * w[None, :]
        silu_g = g_raw * tl.sigmoid(g_raw)
        y = o_norm * silu_g
        tl.store(
            OUT_ptr + b * stride_yb + t_idx[:, None] * stride_yt + h * stride_yh + offs_d[None, :],
            y.to(OUT_ptr.dtype.element_ty),
            mask=mask_td,
        )

    @triton.jit
    def _gdn_out_norm_gate_bwd_kernel(
        ONC_ptr, GATE_ptr, W_ptr, RSTD_ptr, DY_ptr,
        DONC_ptr, DGATE_ptr, PDW_ptr,
        B, T_len, H, C_dim, D_dim,
        stride_oc, stride_obh, stride_ot,
        stride_gb, stride_gt, stride_gh,
        stride_dyb, stride_dyt, stride_dyh,
        stride_dgb, stride_dgt, stride_dgh,
        COMPUTE_DW: tl.constexpr,
        BC: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_c = tl.arange(0, BC)
        offs_d = tl.arange(0, BD)
        t_idx = pid_c * C_dim + offs_c
        mask_c = offs_c < C_dim
        mask_t = (t_idx < T_len) & mask_c
        mask_d = offs_d < D_dim
        mask_td = mask_t[:, None] & mask_d[None, :]
        mask_cd = mask_c[:, None] & mask_d[None, :]

        o_val = tl.load(
            ONC_ptr + pid_c * stride_oc + pid_bh * stride_obh + offs_c[:, None] * stride_ot + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        g_raw = tl.load(
            GATE_ptr + b * stride_gb + t_idx[:, None] * stride_gt + h * stride_gh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        dy = tl.load(
            DY_ptr + b * stride_dyb + t_idx[:, None] * stride_dyt + h * stride_dyh + offs_d[None, :],
            mask=mask_td, other=0.0,
        ).to(tl.float32)
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_ptr + (pid_c * (B * H) + pid_bh) * C_dim + offs_c, mask=mask_t, other=0.0)

        x_hat = o_val * rstd[:, None]
        o_norm = x_hat * w[None, :]
        sig = tl.sigmoid(g_raw)
        silu_g = g_raw * sig

        d_gate = dy * o_norm * sig * (1.0 + g_raw * (1.0 - sig))
        d_onorm = dy * silu_g
        wdy = d_onorm * w[None, :]
        c1 = tl.sum(wdy * x_hat, axis=1) / D_dim
        d_o = tl.where(mask_td, (wdy - x_hat * c1[:, None]) * rstd[:, None], 0.0)

        tl.store(
            DONC_ptr + pid_c * stride_oc + pid_bh * stride_obh + offs_c[:, None] * stride_ot + offs_d[None, :],
            d_o.to(DONC_ptr.dtype.element_ty),
            mask=mask_cd,
        )
        tl.store(
            DGATE_ptr + b * stride_dgb + t_idx[:, None] * stride_dgt + h * stride_dgh + offs_d[None, :],
            d_gate.to(DGATE_ptr.dtype.element_ty),
            mask=mask_td,
        )
        if COMPUTE_DW:
            dw_part = tl.sum(tl.where(mask_td, d_onorm * x_hat, 0.0), axis=0)
            tl.store(PDW_ptr + (pid_c * (B * H) + pid_bh) * D_dim + offs_d, dw_part, mask=mask_d)


class _TritonGDNWYPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        alpha_raw: torch.Tensor,
        beta_raw: torch.Tensor,
        chunk_size: int,
        scan_dtype: torch.dtype,
    ):
        qr = q_raw if q_raw.stride(-1) == 1 else q_raw.contiguous()
        kr = k_raw if k_raw.stride(-1) == 1 else k_raw.contiguous()
        vr = v_raw if v_raw.stride(-1) == 1 else v_raw.contiguous()
        ar = alpha_raw.contiguous()
        br = beta_raw.contiguous()

        B, T_len, H, D_dim = qr.shape
        BH = B * H
        C_dim = min(int(chunk_size), T_len)
        nc = (T_len + C_dim - 1) // C_dim
        BC = max(16, triton.next_power_of_2(C_dim))
        BD = max(16, triton.next_power_of_2(D_dim))
        is_fp32 = scan_dtype == torch.float32
        needs_grad = any(ctx.needs_input_grad[:5])

        W = torch.empty((nc, BH, C_dim, D_dim), device=qr.device, dtype=scan_dtype)
        V = torch.empty((nc, BH, C_dim, D_dim), device=qr.device, dtype=scan_dtype)
        QS = torch.empty((nc, BH, C_dim, D_dim), device=qr.device, dtype=scan_dtype)
        KS = torch.empty((nc, BH, C_dim, D_dim), device=qr.device, dtype=scan_dtype)
        QKD = torch.empty((nc, BH, C_dim, C_dim), device=qr.device, dtype=scan_dtype)
        EXPG = torch.empty((nc, BH), device=qr.device, dtype=torch.float32)

        if needs_grad:
            T_mat = torch.empty((nc, BH, C_dim, C_dim), device=qr.device, dtype=torch.float32)
            g_buf = torch.empty((nc, BH, C_dim), device=qr.device, dtype=torch.float32)
            qinv = torch.empty((nc, BH, C_dim), device=qr.device, dtype=torch.float32)
            kinv = torch.empty((nc, BH, C_dim), device=qr.device, dtype=torch.float32)
        else:
            T_mat = QKD
            g_buf = EXPG
            qinv = EXPG
            kinv = EXPG

        _gdn_wy_prep_fwd_kernel[(nc, BH)](
            qr, kr, vr, ar, br,
            W, V, QS, KS, QKD, EXPG,
            T_mat, g_buf, qinv, kinv,
            B, T_len, H, nc, C_dim, D_dim,
            qr.stride(0), qr.stride(1), qr.stride(2),
            kr.stride(0), kr.stride(1), kr.stride(2),
            vr.stride(0), vr.stride(1), vr.stride(2),
            ar.stride(0), ar.stride(1), ar.stride(2),
            br.stride(0), br.stride(1), br.stride(2),
            W.stride(0), W.stride(1), W.stride(2),
            QKD.stride(0), QKD.stride(1), QKD.stride(2),
            EXPG.stride(0), EXPG.stride(1),
            g_buf.stride(0) if needs_grad else 0,
            g_buf.stride(1) if needs_grad else 0,
            BC=BC, BD=BD, IS_FP32=is_fp32, SAVE_BWD=needs_grad,
            num_warps=4, num_stages=1,
        )

        if needs_grad:
            ctx.save_for_backward(qr, kr, vr, ar, br, T_mat, g_buf, qinv, kinv)
        ctx.meta = (B, T_len, H, nc, C_dim, D_dim, BC, BD, is_fp32)
        return W, V, QS, KS, QKD, EXPG

    @staticmethod
    def backward(ctx, dW, dV, dQS, dKS, dQKD, dEXPG):
        qr, kr, vr, ar, br, T_mat, g_buf, qinv, kinv = ctx.saved_tensors
        B, T_len, H, nc, C_dim, D_dim, BC, BD, is_fp32 = ctx.meta
        BH = B * H

        dW = dW.contiguous()
        dV = dV.contiguous()
        dQS = dQS.contiguous()
        dKS = dKS.contiguous()
        dQKD = dQKD.contiguous()
        dEXPG = dEXPG.contiguous()

        dqr = torch.empty_like(qr)
        dkr = torch.empty_like(kr)
        dvr = torch.empty_like(vr)
        dar = torch.empty_like(ar)
        dbr = torch.empty_like(br)

        _gdn_wy_prep_bwd_kernel[(nc, BH)](
            qr, kr, vr, ar, br,
            T_mat, g_buf, qinv, kinv,
            dW, dV, dQS, dKS, dQKD, dEXPG,
            dqr, dkr, dvr, dar, dbr,
            B, T_len, H, nc, C_dim, D_dim,
            qr.stride(0), qr.stride(1), qr.stride(2),
            kr.stride(0), kr.stride(1), kr.stride(2),
            vr.stride(0), vr.stride(1), vr.stride(2),
            ar.stride(0), ar.stride(1), ar.stride(2),
            br.stride(0), br.stride(1), br.stride(2),
            dqr.stride(0), dqr.stride(1), dqr.stride(2),
            dkr.stride(0), dkr.stride(1), dkr.stride(2),
            dvr.stride(0), dvr.stride(1), dvr.stride(2),
            dar.stride(0), dar.stride(1), dar.stride(2),
            dbr.stride(0), dbr.stride(1), dbr.stride(2),
            dW.stride(0), dW.stride(1), dW.stride(2),
            dQKD.stride(0), dQKD.stride(1), dQKD.stride(2),
            dEXPG.stride(0), dEXPG.stride(1),
            g_buf.stride(0), g_buf.stride(1),
            BC=BC, BD=BD, IS_FP32=is_fp32,
            num_warps=4, num_stages=1,
        )
        return dqr, dkr, dvr, dar, dbr, None, None


class _TritonGDNOutNormGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        out_nc: torch.Tensor,
        gate_raw: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        onc = out_nc.contiguous()
        gr = gate_raw if gate_raw.stride(-1) == 1 else gate_raw.contiguous()
        B, T_len, H, D_dim = gr.shape
        nc, BH, C_dim, _ = onc.shape
        BC = max(16, triton.next_power_of_2(C_dim))
        BD = max(16, triton.next_power_of_2(D_dim))
        needs_grad = any(ctx.needs_input_grad[:3])

        out = torch.empty((B, T_len, H * D_dim), device=onc.device, dtype=out_dtype)
        out_4d = out.view(B, T_len, H, D_dim)
        rstd = torch.empty((nc, BH, C_dim), device=onc.device, dtype=torch.float32) if needs_grad else onc

        _gdn_out_norm_gate_fwd_kernel[(nc, BH)](
            onc, gr, norm_weight, out_4d, rstd,
            B, T_len, H, C_dim, D_dim, float(eps),
            onc.stride(0), onc.stride(1), onc.stride(2),
            gr.stride(0), gr.stride(1), gr.stride(2),
            out_4d.stride(0), out_4d.stride(1), out_4d.stride(2),
            SAVE_RSTD=needs_grad, BC=BC, BD=BD,
            num_warps=4,
        )
        if needs_grad:
            ctx.save_for_backward(onc, gr, norm_weight, rstd)
        ctx.meta = (B, T_len, H, nc, C_dim, D_dim, BC, BD)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        onc, gr, norm_weight, rstd = ctx.saved_tensors
        B, T_len, H, nc, C_dim, D_dim, BC, BD = ctx.meta
        BH = B * H
        dy = grad_out.contiguous().view(B, T_len, H, D_dim)

        donc = torch.empty_like(onc)
        dgate = torch.empty_like(gr)
        need_dw = bool(ctx.needs_input_grad[2])
        pdw = torch.empty((nc * BH, D_dim), device=onc.device, dtype=torch.float32) if need_dw else donc

        _gdn_out_norm_gate_bwd_kernel[(nc, BH)](
            onc, gr, norm_weight, rstd, dy,
            donc, dgate, pdw,
            B, T_len, H, C_dim, D_dim,
            onc.stride(0), onc.stride(1), onc.stride(2),
            gr.stride(0), gr.stride(1), gr.stride(2),
            dy.stride(0), dy.stride(1), dy.stride(2),
            dgate.stride(0), dgate.stride(1), dgate.stride(2),
            COMPUTE_DW=need_dw, BC=BC, BD=BD,
            num_warps=4,
        )
        dw = pdw.sum(dim=0).to(norm_weight.dtype) if need_dw else None
        return donc, dgate, dw, None, None


def can_use_triton_gdn_wy(q_raw: torch.Tensor, chunk_size: int = 64) -> bool:
    return (
        _HAS_TRITON
        and q_raw.is_cuda
        and q_raw.size(1) >= 2
        and q_raw.size(-1) <= 64
        and chunk_size <= 64
        and q_raw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )


def triton_gdn_wy_prep(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    alpha_raw: torch.Tensor,
    beta_raw: torch.Tensor,
    *,
    chunk_size: int = 64,
    scan_dtype: torch.dtype,
):
    """Fused L2-norm + sigmoid + cumsum + Schur inverse + chunk layout prep."""
    needs_grad = torch.is_grad_enabled() and (
        q_raw.requires_grad
        or k_raw.requires_grad
        or v_raw.requires_grad
        or alpha_raw.requires_grad
        or beta_raw.requires_grad
    )
    if not needs_grad:
        with torch.no_grad():
            return _TritonGDNWYPrepFn.apply(
                q_raw, k_raw, v_raw, alpha_raw, beta_raw, chunk_size, scan_dtype
            )
    return _TritonGDNWYPrepFn.apply(
        q_raw, k_raw, v_raw, alpha_raw, beta_raw, chunk_size, scan_dtype
    )


def triton_gdn_out_norm_gate(
    out_nc: torch.Tensor,
    gate_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused chunk-unchunk + per-head RMSNorm + SiLU gate output kernel."""
    needs_grad = torch.is_grad_enabled() and (
        out_nc.requires_grad or gate_raw.requires_grad or norm_weight.requires_grad
    )
    if not needs_grad:
        with torch.no_grad():
            return _TritonGDNOutNormGateFn.apply(out_nc, gate_raw, norm_weight, eps, out_dtype)
    return _TritonGDNOutNormGateFn.apply(out_nc, gate_raw, norm_weight, eps, out_dtype)
