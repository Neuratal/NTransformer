# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton Chunkwise State-Recurrence Kernel for Gated DeltaNet (Eq. 10).

Eliminates the Python ``for c_idx in range(nc):`` chunk loop and non-contiguous
per-chunk copies by holding the ``[d, d]`` recurrent state ``S`` (and adjoint
``dS`` in backward) resident in registers across all ``nc`` chunks in one
CUDA kernel launch per layer.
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
    def _gdn_chunk_scan_fwd_kernel(
        W_ptr,
        V_ptr,
        QS_ptr,
        KS_ptr,
        QKD_ptr,
        EXPG_ptr,
        S0_ptr,
        O_ptr,
        SF_ptr,
        SHIST_ptr,
        UHIST_ptr,
        nc,
        BH,
        C_dim,
        D_dim,
        stride_wc,
        stride_wbh,
        stride_wt,
        stride_wd,
        stride_qkc,
        stride_qkbh,
        stride_qkr,
        stride_qkt,
        stride_ec,
        stride_ebh,
        stride_sbh,
        stride_sr,
        stride_sd,
        stride_shc,
        stride_shbh,
        BC: tl.constexpr,
        BD: tl.constexpr,
        IS_FP32: tl.constexpr,
        SAVE_HIST: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_c = tl.arange(0, BC)
        mask_c = offs_c < C_dim
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D_dim
        mask_dd = mask_d[:, None] & mask_d[None, :]
        mask_cd = mask_c[:, None] & mask_d[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]

        # Load initial state S [BD, BD] into fp32 registers
        s_idx = pid_bh * stride_sbh + offs_d[:, None] * stride_sr + offs_d[None, :] * stride_sd
        S = tl.load(S0_ptr + s_idx, mask=mask_dd, other=0.0).to(tl.float32)

        for c in range(0, nc):
            if SAVE_HIST:
                sh_idx = c * stride_shc + pid_bh * stride_shbh + offs_d[:, None] * stride_sr + offs_d[None, :] * stride_sd
                tl.store(SHIST_ptr + sh_idx, S, mask=mask_dd)

            base_cd = c * stride_wc + pid_bh * stride_wbh + offs_c[:, None] * stride_wt + offs_d[None, :] * stride_wd
            base_cc = c * stride_qkc + pid_bh * stride_qkbh + offs_c[:, None] * stride_qkr + offs_c[None, :] * stride_qkt

            W_c = tl.load(W_ptr + base_cd, mask=mask_cd, other=0.0)
            V_c = tl.load(V_ptr + base_cd, mask=mask_cd, other=0.0).to(tl.float32)
            QS_c = tl.load(QS_ptr + base_cd, mask=mask_cd, other=0.0)
            KS_c = tl.load(KS_ptr + base_cd, mask=mask_cd, other=0.0)
            QK_c = tl.load(QKD_ptr + base_cc, mask=mask_cc, other=0.0)
            gamma = tl.load(EXPG_ptr + c * stride_ec + pid_bh * stride_ebh).to(tl.float32)

            if IS_FP32:
                S_t = tl.trans(S)
                U_c = V_c - tl.dot(W_c, S_t, input_precision="ieee")
                O_c = tl.dot(QS_c, S_t, input_precision="ieee") + tl.dot(QK_c, U_c, input_precision="ieee")
                S = S * gamma + tl.dot(tl.trans(U_c), KS_c, input_precision="ieee")
            else:
                S_t = tl.trans(S).to(W_c.dtype)
                U_c = V_c - tl.dot(W_c, S_t, out_dtype=tl.float32)
                U_low = U_c.to(W_c.dtype)
                O_c = tl.dot(QS_c, S_t, out_dtype=tl.float32) + tl.dot(QK_c, U_low, out_dtype=tl.float32)
                S = S * gamma + tl.dot(tl.trans(U_low), KS_c, out_dtype=tl.float32)

            tl.store(O_ptr + base_cd, O_c.to(O_ptr.dtype.element_ty), mask=mask_cd)
            if SAVE_HIST:
                tl.store(UHIST_ptr + base_cd, U_c.to(UHIST_ptr.dtype.element_ty), mask=mask_cd)

        tl.store(SF_ptr + s_idx, S, mask=mask_dd)

    @triton.jit
    def _gdn_chunk_scan_bwd_kernel(
        W_ptr,
        QS_ptr,
        KS_ptr,
        QKD_ptr,
        EXPG_ptr,
        SHIST_ptr,
        UHIST_ptr,
        DO_ptr,
        DSF_ptr,
        DW_ptr,
        DV_ptr,
        DQS_ptr,
        DKS_ptr,
        DQKD_ptr,
        DEXPG_ptr,
        DS0_ptr,
        nc,
        BH,
        C_dim,
        D_dim,
        stride_wc,
        stride_wbh,
        stride_wt,
        stride_wd,
        stride_qkc,
        stride_qkbh,
        stride_qkr,
        stride_qkt,
        stride_ec,
        stride_ebh,
        stride_sbh,
        stride_sr,
        stride_sd,
        stride_shc,
        stride_shbh,
        BC: tl.constexpr,
        BD: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_c = tl.arange(0, BC)
        mask_c = offs_c < C_dim
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D_dim
        mask_dd = mask_d[:, None] & mask_d[None, :]
        mask_cd = mask_c[:, None] & mask_d[None, :]
        mask_cc = mask_c[:, None] & mask_c[None, :]

        s_idx = pid_bh * stride_sbh + offs_d[:, None] * stride_sr + offs_d[None, :] * stride_sd
        dS = tl.load(DSF_ptr + s_idx, mask=mask_dd, other=0.0).to(tl.float32)

        for rev_i in range(0, nc):
            c = nc - 1 - rev_i
            sh_idx = c * stride_shc + pid_bh * stride_shbh + offs_d[:, None] * stride_sr + offs_d[None, :] * stride_sd
            base_cd = c * stride_wc + pid_bh * stride_wbh + offs_c[:, None] * stride_wt + offs_d[None, :] * stride_wd
            base_cc = c * stride_qkc + pid_bh * stride_qkbh + offs_c[:, None] * stride_qkr + offs_c[None, :] * stride_qkt

            S_c = tl.load(SHIST_ptr + sh_idx, mask=mask_dd, other=0.0).to(tl.float32)
            U_c = tl.load(UHIST_ptr + base_cd, mask=mask_cd, other=0.0)
            W_c = tl.load(W_ptr + base_cd, mask=mask_cd, other=0.0)
            QS_c = tl.load(QS_ptr + base_cd, mask=mask_cd, other=0.0)
            KS_c = tl.load(KS_ptr + base_cd, mask=mask_cd, other=0.0)
            QK_c = tl.load(QKD_ptr + base_cc, mask=mask_cc, other=0.0)
            dO_c = tl.load(DO_ptr + base_cd, mask=mask_cd, other=0.0)
            gamma = tl.load(EXPG_ptr + c * stride_ec + pid_bh * stride_ebh).to(tl.float32)

            # Adjoint of S_next = S_c * gamma + U_c^T @ KS_c
            d_gamma = tl.sum(dS * S_c)
            tl.store(DEXPG_ptr + c * stride_ec + pid_bh * stride_ebh, d_gamma)

            if IS_FP32:
                dKS_c = tl.dot(U_c, dS, input_precision="ieee")
                dU_s = tl.dot(KS_c, tl.trans(dS), input_precision="ieee")
                dS_prev = dS * gamma + tl.dot(tl.trans(dO_c), QS_c, input_precision="ieee")
                dQS_c = tl.dot(dO_c, S_c, input_precision="ieee")
                dQK_c = tl.dot(dO_c, tl.trans(U_c), input_precision="ieee")
                dU_c = dU_s + tl.dot(tl.trans(QK_c), dO_c, input_precision="ieee")
                dW_c = -tl.dot(dU_c, S_c, input_precision="ieee")
                dS_prev = dS_prev - tl.dot(tl.trans(dU_c), W_c, input_precision="ieee")
            else:
                dt = W_c.dtype
                dS_low = dS.to(dt)
                S_low = S_c.to(dt)
                dKS_c = tl.dot(U_c, dS_low, out_dtype=tl.float32)
                dU_s = tl.dot(KS_c, tl.trans(dS_low), out_dtype=tl.float32)
                dS_prev = dS * gamma + tl.dot(tl.trans(dO_c), QS_c, out_dtype=tl.float32)
                dQS_c = tl.dot(dO_c, S_low, out_dtype=tl.float32)
                dQK_c = tl.dot(dO_c, tl.trans(U_c), out_dtype=tl.float32)
                dU_c = dU_s + tl.dot(tl.trans(QK_c), dO_c, out_dtype=tl.float32)
                dU_low = dU_c.to(dt)
                dW_c = -tl.dot(dU_low, S_low, out_dtype=tl.float32)
                dS_prev = dS_prev - tl.dot(tl.trans(dU_low), W_c, out_dtype=tl.float32)

            tl.store(DW_ptr + base_cd, dW_c.to(DW_ptr.dtype.element_ty), mask=mask_cd)
            tl.store(DV_ptr + base_cd, dU_c.to(DV_ptr.dtype.element_ty), mask=mask_cd)
            tl.store(DQS_ptr + base_cd, dQS_c.to(DQS_ptr.dtype.element_ty), mask=mask_cd)
            tl.store(DKS_ptr + base_cd, dKS_c.to(DKS_ptr.dtype.element_ty), mask=mask_cd)
            tl.store(DQKD_ptr + base_cc, dQK_c.to(DQKD_ptr.dtype.element_ty), mask=mask_cc)
            dS = dS_prev

        tl.store(DS0_ptr + s_idx, dS, mask=mask_dd)

    @triton.jit
    def _gdn_decode_step_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        ALPHA_ptr,
        BETA_ptr,
        GATE_ptr,
        NORM_W_ptr,
        STATE_ptr,
        OUT_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kd,
        stride_vb, stride_vh, stride_vd,
        stride_ab, stride_ah,
        stride_bb, stride_bh,
        stride_gb, stride_gh, stride_gd,
        stride_sb, stride_sh, stride_sr, stride_sd,
        stride_ob, stride_oh, stride_od,
        H,
        D: tl.constexpr,
        BD: tl.constexpr,
        eps,
    ):
        pid_bh = tl.program_id(0)
        b = pid_bh // H
        h = pid_bh % H

        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D
        mask_dd = mask_d[:, None] & mask_d[None, :]

        q_raw = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)
        k_raw = tl.load(K_ptr + b * stride_kb + h * stride_kh + offs_d * stride_kd, mask=mask_d, other=0.0).to(tl.float32)
        v_vec = tl.load(V_ptr + b * stride_vb + h * stride_vh + offs_d * stride_vd, mask=mask_d, other=0.0).to(tl.float32)
        g_vec = tl.load(GATE_ptr + b * stride_gb + h * stride_gh + offs_d * stride_gd, mask=mask_d, other=0.0).to(tl.float32)

        a_logit = tl.load(ALPHA_ptr + b * stride_ab + h * stride_ah).to(tl.float32)
        b_logit = tl.load(BETA_ptr + b * stride_bb + h * stride_bh).to(tl.float32)
        alpha = tl.sigmoid(a_logit)
        beta = tl.sigmoid(b_logit)

        # L2 normalize q and k (matches F.normalize(..., dim=-1, eps=1e-12))
        q_norm = tl.rsqrt(tl.maximum(tl.sum(q_raw * q_raw, axis=0), 1e-24))
        k_norm = tl.rsqrt(tl.maximum(tl.sum(k_raw * k_raw, axis=0), 1e-24))
        q = q_raw * q_norm
        k = k_raw * k_norm

        s_idx = b * stride_sb + h * stride_sh + offs_d[:, None] * stride_sr + offs_d[None, :] * stride_sd
        S = tl.load(STATE_ptr + s_idx, mask=mask_dd, other=0.0).to(tl.float32)

        # Sk = S @ k
        Sk = tl.sum(S * k[None, :], axis=1)
        # S_new = alpha * S - (alpha * beta) * outer(Sk, k) + beta * outer(v, k)
        ab = alpha * beta
        S_new = alpha * S + (-ab * Sk[:, None] + beta * v_vec[:, None]) * k[None, :]
        tl.store(STATE_ptr + s_idx, S_new, mask=mask_dd)

        # o = S_new @ q
        o = tl.sum(S_new * q[None, :], axis=1)

        # Fused RMSNorm2d(o, norm_w, eps) * silu(gate)
        mean_sq = tl.sum(o * o, axis=0) / D
        rstd = tl.rsqrt(mean_sq + eps)
        nw = tl.load(NORM_W_ptr + offs_d, mask=mask_d, other=1.0).to(tl.float32)
        o_normed = o * rstd * nw
        silu_g = g_vec * tl.sigmoid(g_vec)
        out = o_normed * silu_g

        tl.store(
            OUT_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od,
            out.to(OUT_ptr.dtype.element_ty),
            mask=mask_d,
        )


class _TritonGDNChunkScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        W: torch.Tensor,
        V_raw: torch.Tensor,
        q_scaled: torch.Tensor,
        k_scaled: torch.Tensor,
        qk_decay: torch.Tensor,
        exp_g_last: torch.Tensor,
        S0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Shapes: W, V_raw, q_scaled, k_scaled: [nc, BH, C, d]
        # qk_decay: [nc, BH, C, C], exp_g_last: [nc, BH], S0: [BH, d, d]
        W = W.contiguous()
        V_raw = V_raw.contiguous()
        q_scaled = q_scaled.contiguous()
        k_scaled = k_scaled.contiguous()
        qk_decay = qk_decay.contiguous()
        exp_g_last = exp_g_last.float().contiguous()
        S0 = S0.float().contiguous()

        nc, BH, C_dim, D_dim = W.shape
        BC = max(16, triton.next_power_of_2(C_dim))
        BD = max(16, triton.next_power_of_2(D_dim))
        is_fp32 = W.dtype == torch.float32
        needs_grad = any(ctx.needs_input_grad)

        O = torch.empty_like(W)
        SF = torch.empty_like(S0)
        if needs_grad:
            S_hist = torch.empty((nc, BH, D_dim, D_dim), device=W.device, dtype=torch.float32)
            U_hist = torch.empty_like(W)
        else:
            S_hist = SF
            U_hist = O

        _gdn_chunk_scan_fwd_kernel[(BH,)](
            W,
            V_raw,
            q_scaled,
            k_scaled,
            qk_decay,
            exp_g_last,
            S0,
            O,
            SF,
            S_hist,
            U_hist,
            nc,
            BH,
            C_dim,
            D_dim,
            W.stride(0),
            W.stride(1),
            W.stride(2),
            W.stride(3),
            qk_decay.stride(0),
            qk_decay.stride(1),
            qk_decay.stride(2),
            qk_decay.stride(3),
            exp_g_last.stride(0),
            exp_g_last.stride(1),
            S0.stride(0),
            S0.stride(1),
            S0.stride(2),
            S_hist.stride(0) if needs_grad else 0,
            S_hist.stride(1) if needs_grad else 0,
            BC=BC,
            BD=BD,
            IS_FP32=is_fp32,
            SAVE_HIST=needs_grad,
            num_warps=4,
            num_stages=1,
        )

        if needs_grad:
            ctx.save_for_backward(W, q_scaled, k_scaled, qk_decay, exp_g_last, S_hist, U_hist)
        ctx.BC = BC
        ctx.BD = BD
        ctx.is_fp32 = is_fp32
        return O, SF

    @staticmethod
    def backward(ctx, dO: torch.Tensor, dSF: torch.Tensor):
        W, q_scaled, k_scaled, qk_decay, exp_g_last, S_hist, U_hist = ctx.saved_tensors
        nc, BH, C_dim, D_dim = W.shape
        dO = dO.to(W.dtype).contiguous()
        dSF = torch.zeros((BH, D_dim, D_dim), device=W.device, dtype=torch.float32) if dSF is None else dSF.float().contiguous()

        dW = torch.empty_like(W)
        dV = torch.empty_like(W)
        dQS = torch.empty_like(W)
        dKS = torch.empty_like(W)
        dQK = torch.empty_like(qk_decay)
        dEXPG = torch.empty_like(exp_g_last)
        dS0 = torch.empty((BH, D_dim, D_dim), device=W.device, dtype=torch.float32)

        _gdn_chunk_scan_bwd_kernel[(BH,)](
            W,
            q_scaled,
            k_scaled,
            qk_decay,
            exp_g_last,
            S_hist,
            U_hist,
            dO,
            dSF,
            dW,
            dV,
            dQS,
            dKS,
            dQK,
            dEXPG,
            dS0,
            nc,
            BH,
            C_dim,
            D_dim,
            W.stride(0),
            W.stride(1),
            W.stride(2),
            W.stride(3),
            qk_decay.stride(0),
            qk_decay.stride(1),
            qk_decay.stride(2),
            qk_decay.stride(3),
            exp_g_last.stride(0),
            exp_g_last.stride(1),
            dS0.stride(0),
            dS0.stride(1),
            dS0.stride(2),
            S_hist.stride(0),
            S_hist.stride(1),
            BC=ctx.BC,
            BD=ctx.BD,
            IS_FP32=ctx.is_fp32,
            num_warps=4,
            num_stages=1,
        )
        return dW, dV, dQS, dKS, dQK, dEXPG, dS0


def triton_gdn_chunk_scan(
    W: torch.Tensor,
    V_raw: torch.Tensor,
    q_scaled: torch.Tensor,
    k_scaled: torch.Tensor,
    qk_decay: torch.Tensor,
    exp_g_last: torch.Tensor,
    S0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run fused Triton chunkwise GDN state scan if supported on CUDA (C <= 64, d <= 64)."""
    if not (
        _HAS_TRITON
        and W.is_cuda
        and W.size(2) <= 64
        and W.size(3) <= 64
        and W.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    return _TritonGDNChunkScanFn.apply(W, V_raw, q_scaled, k_scaled, qk_decay, exp_g_last, S0)


def can_use_triton_gdn_decode(q_raw: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and q_raw.is_cuda
        and q_raw.size(-1) <= 128
        and q_raw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )


def triton_gdn_decode_step(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    alpha_logits: torch.Tensor,
    beta_logits: torch.Tensor,
    gate_raw: torch.Tensor,
    norm_weight: torch.Tensor,
    state: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Single-token GDN inference step updating ``state`` in-place and returning ``[B, 1, H*D]``."""
    B, _, H, D = q_raw.shape
    q_3d = q_raw.view(B, H, D)
    k_3d = k_raw.view(B, H, D)
    v_3d = v_raw.view(B, H, D)
    g_3d = gate_raw.view(B, H, D)
    a_2d = alpha_logits.view(B, H)
    b_2d = beta_logits.view(B, H)
    out = torch.empty((B, 1, H * D), device=q_raw.device, dtype=q_raw.dtype)
    out_3d = out.view(B, H, D)

    BD = max(16, triton.next_power_of_2(D))
    _gdn_decode_step_kernel[(B * H,)](
        q_3d, k_3d, v_3d, a_2d, b_2d, g_3d, norm_weight, state, out_3d,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        a_2d.stride(0), a_2d.stride(1),
        b_2d.stride(0), b_2d.stride(1),
        g_3d.stride(0), g_3d.stride(1), g_3d.stride(2),
        state.stride(0), state.stride(1), state.stride(2), state.stride(3),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        H, D=D, BD=BD, eps=float(eps),
        num_warps=4,
    )
    return out
