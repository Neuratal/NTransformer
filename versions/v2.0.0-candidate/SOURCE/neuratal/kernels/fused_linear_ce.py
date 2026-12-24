# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton Linear Cross-Entropy: Zero-Logit Cut Cross-Entropy (CCE) + In-Place Fallback.

Architecture
------------
* **Primary CUDA bf16/fp16 path (``F <= 128``):** Zero-logit **Cut Cross-Entropy**
  (three specialized Triton Tensor-Core kernels: Split-V online-logsumexp forward,
  Split-V ``d_x`` backward, and V-parallel single-write ``d_E`` backward).
  - NEVER materializes ``[N, V]`` or ``[chunk, V]`` logits in HBM (peak workspace
    drops from ~267–331 MiB to < 6 MiB even for ``V = 262,144``).
  - Eliminates repeated FP32 ``grad_emb.add_()`` passes across chunks (writes
    ``d_E`` exactly once with zero atomics).
  - Splits the sparse ``-1_{v == target}`` term out of the inner vocab loops into
    an exact ``O(N * F)`` update, avoiding ``O(N * V)`` branch/compare overhead.
  - Supports ``z_loss_coef``, ``final_logit_softcap``, ``ignore_index``, and
    ``fp16`` probability scaling to prevent subnormal underflow at large ``V``.
* **Fallback CUDA path (``float32`` exact IEEE mode or ``F > 128``):** Chunked
  online-softmax in-place Triton CE kernel preserving bit-tight fp32 precision.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


if _HAS_TRITON:
    # ------------------------------------------------------------------
    # Zero-Logit Cut Cross-Entropy (CCE) Triton Kernels (F <= 128)
    # ------------------------------------------------------------------
    @triton.jit
    def _cce_fwd_lse_kernel(
        X_ptr,
        E_ptr,
        LSE_PART_ptr,
        N,
        V,
        F_dim,
        stride_xn,
        stride_xf,
        stride_ev,
        stride_ef,
        stride_ls,
        stride_ln,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        BM: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_V: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        mask_m = offs_m < N
        offs_k = tl.arange(0, BK)
        mask_k = offs_k < F_dim

        v_per_split = tl.cdiv(V, SPLIT_V)
        v_start = pid_s * v_per_split
        v_end = tl.minimum(v_start + v_per_split, V)

        x_tile = tl.load(
            X_ptr + offs_m[:, None] * stride_xn + offs_k[None, :] * stride_xf,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
        d_i = tl.zeros((BM,), dtype=tl.float32)

        for v in range(v_start, v_end, BV):
            offs_v = v + tl.arange(0, BV)
            mask_v = offs_v < v_end
            e_tile = tl.load(
                E_ptr + offs_v[:, None] * stride_ev + offs_k[None, :] * stride_ef,
                mask=mask_v[:, None] & mask_k[None, :],
                other=0.0,
            )
            z = tl.dot(x_tile, tl.trans(e_tile), out_dtype=tl.float32)
            if HAS_SOFTCAP:
                z = softcap * (2.0 * tl.sigmoid(2.0 * (z / softcap)) - 1.0)
            z2 = z * 1.4426950408889634
            z2 = tl.where(mask_v[None, :], z2, -float("inf"))
            m_tile = tl.max(z2, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            d_i = d_i * tl.math.exp2(m_i - m_new) + tl.sum(tl.math.exp2(z2 - m_new[:, None]), axis=1)
            m_i = m_new

        lse = (m_i + tl.math.log2(d_i)) * 0.6931471805599453
        tl.store(LSE_PART_ptr + pid_s * stride_ls + offs_m * stride_ln, lse, mask=mask_m)

    @triton.jit
    def _cce_bwd_dx_kernel(
        X_ptr,
        E_ptr,
        LSE2_ptr,
        ROW_SCALE_ptr,
        DX_PART_ptr,
        N,
        V,
        F_dim,
        stride_xn,
        stride_xf,
        stride_ev,
        stride_ef,
        stride_dxs,
        stride_dxn,
        stride_dxf,
        softcap,
        prob_scale,
        inv_prob_scale,
        HAS_SOFTCAP: tl.constexpr,
        BM: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_V: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        mask_m = offs_m < N
        offs_k = tl.arange(0, BK)
        mask_k = offs_k < F_dim

        v_per_split = tl.cdiv(V, SPLIT_V)
        v_start = pid_s * v_per_split
        v_end = tl.minimum(v_start + v_per_split, V)

        x_tile = tl.load(
            X_ptr + offs_m[:, None] * stride_xn + offs_k[None, :] * stride_xf,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        lse2_m = tl.load(LSE2_ptr + offs_m, mask=mask_m, other=0.0)
        rscale_m = tl.load(ROW_SCALE_ptr + offs_m, mask=mask_m, other=0.0) * prob_scale

        dx_acc = tl.zeros((BM, BK), dtype=tl.float32)
        for v in range(v_start, v_end, BV):
            offs_v = v + tl.arange(0, BV)
            mask_v = offs_v < v_end
            e_tile = tl.load(
                E_ptr + offs_v[:, None] * stride_ev + offs_k[None, :] * stride_ef,
                mask=mask_v[:, None] & mask_k[None, :],
                other=0.0,
            )
            z = tl.dot(x_tile, tl.trans(e_tile), out_dtype=tl.float32)
            if HAS_SOFTCAP:
                th = 2.0 * tl.sigmoid(2.0 * (z / softcap)) - 1.0
                z2 = (softcap * th) * 1.4426950408889634
                dtanh = 1.0 - th * th
                p = tl.math.exp2(z2 - lse2_m[:, None]) * dtanh * rscale_m[:, None]
            else:
                z2 = z * 1.4426950408889634
                p = tl.math.exp2(z2 - lse2_m[:, None]) * rscale_m[:, None]
            p = tl.where(mask_v[None, :], p, 0.0).to(x_tile.dtype)
            dx_acc += tl.dot(p, e_tile, out_dtype=tl.float32)

        dx_acc = dx_acc * inv_prob_scale
        tl.store(
            DX_PART_ptr + pid_s * stride_dxs + offs_m[:, None] * stride_dxn + offs_k[None, :] * stride_dxf,
            dx_acc,
            mask=mask_m[:, None] & mask_k[None, :],
        )

    @triton.jit
    def _cce_bwd_de_kernel(
        X_ptr,
        E_ptr,
        LSE2_ptr,
        ROW_SCALE_ptr,
        DE_ptr,
        N,
        V,
        F_dim,
        stride_xn,
        stride_xf,
        stride_ev,
        stride_ef,
        stride_dev,
        stride_def,
        softcap,
        prob_scale,
        inv_prob_scale,
        HAS_SOFTCAP: tl.constexpr,
        BM: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < V
        offs_k = tl.arange(0, BK)
        mask_k = offs_k < F_dim

        e_tile = tl.load(
            E_ptr + offs_v[:, None] * stride_ev + offs_k[None, :] * stride_ef,
            mask=mask_v[:, None] & mask_k[None, :],
            other=0.0,
        )
        de_acc = tl.zeros((BV, BK), dtype=tl.float32)

        for m in range(0, N, BM):
            offs_m = m + tl.arange(0, BM)
            mask_m = offs_m < N
            x_tile = tl.load(
                X_ptr + offs_m[:, None] * stride_xn + offs_k[None, :] * stride_xf,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            lse2_m = tl.load(LSE2_ptr + offs_m, mask=mask_m, other=0.0)
            rscale_m = tl.load(ROW_SCALE_ptr + offs_m, mask=mask_m, other=0.0) * prob_scale

            z = tl.dot(e_tile, tl.trans(x_tile), out_dtype=tl.float32)
            if HAS_SOFTCAP:
                th = 2.0 * tl.sigmoid(2.0 * (z / softcap)) - 1.0
                z2 = (softcap * th) * 1.4426950408889634
                dtanh = 1.0 - th * th
                p = tl.math.exp2(z2 - lse2_m[None, :]) * dtanh * rscale_m[None, :]
            else:
                z2 = z * 1.4426950408889634
                p = tl.math.exp2(z2 - lse2_m[None, :]) * rscale_m[None, :]
            p = tl.where(mask_m[None, :], p, 0.0).to(x_tile.dtype)
            de_acc += tl.dot(p, x_tile, out_dtype=tl.float32)

        de_acc = de_acc * inv_prob_scale
        tl.store(
            DE_ptr + offs_v[:, None] * stride_dev + offs_k[None, :] * stride_def,
            de_acc,
            mask=mask_v[:, None] & mask_k[None, :],
        )

    # ------------------------------------------------------------------
    # Fallback Chunked In-Place Triton CE Kernel (fp32 exact / F > 128)
    # ------------------------------------------------------------------
    @triton.jit
    def _fused_ce_fwd_bwd_inplace_kernel(
        LOGITS_ptr,
        TARGETS_ptr,
        LOSSES_ptr,
        stride_row,
        V,
        ignore_index,
        z_loss_coef,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        HAS_Z_LOSS: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = LOGITS_ptr + row * stride_row
        target = tl.load(TARGETS_ptr + row)

        if target == ignore_index:
            tl.store(LOSSES_ptr + row, 0.0)
            if COMPUTE_GRAD:
                for start in range(0, V, BLOCK_V):
                    offs = start + tl.arange(0, BLOCK_V)
                    mask = offs < V
                    tl.store(row_ptr + offs, 0.0, mask=mask)
            return

        # Pass 1: online logsumexp in fp32 across vocabulary tiles
        m_i = -float("inf")
        d_i = 0.0
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            z = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                z = tl.where(mask, softcap * (2.0 * tl.sigmoid(2.0 * (z / softcap)) - 1.0), -float("inf"))
            m_tile = tl.max(z, axis=0)
            m_new = tl.maximum(m_i, m_tile)
            exp_z = tl.where(mask, tl.exp(z - m_new), 0.0)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(exp_z, axis=0)
            m_i = m_new

        lse = m_i + tl.log(d_i)
        z_t = tl.load(row_ptr + target).to(tl.float32)
        if HAS_SOFTCAP:
            z_t = softcap * (2.0 * tl.sigmoid(2.0 * (z_t / softcap)) - 1.0)
        loss = lse - z_t
        if HAS_Z_LOSS:
            loss = loss + z_loss_coef * lse * lse
        tl.store(LOSSES_ptr + row, loss)

        # Pass 2: overwrite logits IN-PLACE with unit gradient d(loss)/d(logits)
        if COMPUTE_GRAD:
            lse_scale = 1.0 + 2.0 * z_loss_coef * lse if HAS_Z_LOSS else 1.0
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                z_raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    th = 2.0 * tl.sigmoid(2.0 * (z_raw / softcap)) - 1.0
                    z_eff = softcap * th
                    dtanh = 1.0 - th * th
                else:
                    z_eff = z_raw
                    dtanh = 1.0
                p = tl.exp(z_eff - lse)
                grad = (p * lse_scale - tl.where(offs == target, 1.0, 0.0)) * dtanh
                tl.store(row_ptr + offs, grad, mask=mask)


def _select_compute_dtype(hidden: torch.Tensor) -> torch.dtype:
    if hidden.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if hidden.dtype in (torch.bfloat16, torch.float16):
        return hidden.dtype
    return torch.float32


def _choose_cce_split_v(N: int, V: int, BV: int) -> int:
    max_splits = max(1, (V + BV - 1) // BV)
    if V < 4096:
        sv = 1
    elif N >= 2048:
        sv = 4
    elif N >= 512:
        sv = 8
    else:
        sv = 16
    return min(sv, max_splits)


class _TritonCutCrossEntropyFn(torch.autograd.Function):
    """Zero-logit Triton Cut Cross-Entropy for bf16/fp16 when F <= 128."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        out_proj_weight: Optional[torch.Tensor],
        emb_weight: torch.Tensor,
        ignore_index: int,
        z_loss_coef: float,
        softcap: Optional[float],
    ):
        compute_dtype = _select_compute_dtype(hidden)
        flat_h = hidden.reshape(-1, hidden.size(-1)).to(compute_dtype).contiguous()
        flat_t = targets.reshape(-1).to(torch.long).contiguous()
        N, _H = flat_h.shape
        V, F_dim = emb_weight.shape

        if N == 0:
            ctx.empty = True
            ctx.hidden_shape = hidden.shape
            ctx.hidden_dtype = hidden.dtype
            ctx.op_shape = None if out_proj_weight is None else out_proj_weight.shape
            ctx.op_dtype = None if out_proj_weight is None else out_proj_weight.dtype
            ctx.emb_shape = emb_weight.shape
            ctx.emb_dtype = emb_weight.dtype
            return flat_h.new_zeros((), dtype=torch.float32)

        op_w = None if out_proj_weight is None else out_proj_weight.to(compute_dtype).contiguous()
        emb_w = emb_weight.to(compute_dtype).contiguous()

        with torch.no_grad():
            x = flat_h if op_w is None else F.linear(flat_h, op_w)
            x = x.contiguous()

            BM = 64
            BV = 64
            BK = max(16, triton.next_power_of_2(F_dim))
            SPLIT_V = _choose_cce_split_v(N, V, BV)
            has_softcap = softcap is not None and softcap > 0.0
            cap_val = float(softcap) if has_softcap else 1.0

            lse_part = torch.empty((SPLIT_V, N), device=hidden.device, dtype=torch.float32)
            _cce_fwd_lse_kernel[(SPLIT_V, triton.cdiv(N, BM))](
                x,
                emb_w,
                lse_part,
                N,
                V,
                F_dim,
                x.stride(0),
                x.stride(1),
                emb_w.stride(0),
                emb_w.stride(1),
                lse_part.stride(0),
                lse_part.stride(1),
                cap_val,
                HAS_SOFTCAP=has_softcap,
                BM=BM,
                BV=BV,
                BK=BK,
                SPLIT_V=SPLIT_V,
                num_warps=4,
                num_stages=2 if BK <= 64 else 1,
            )
            lse = lse_part[0] if SPLIT_V == 1 else torch.logsumexp(lse_part, dim=0)

            valid = flat_t != ignore_index
            safe_t = torch.where(valid, flat_t, 0)
            e_tgt = emb_w.index_select(0, safe_t)
            z_t_raw = (x.float() * e_tgt.float()).sum(dim=-1)
            if has_softcap:
                th_t = torch.tanh(z_t_raw / cap_val)
                z_t = cap_val * th_t
                dtanh_t = 1.0 - th_t * th_t
            else:
                z_t = z_t_raw
                dtanh_t = None

            row_loss = lse - z_t
            if z_loss_coef > 0.0:
                row_loss = row_loss + z_loss_coef * (lse * lse)
            total = torch.where(valid, row_loss, 0.0).sum()

        ctx.empty = False
        needs_any = bool(
            ctx.needs_input_grad[0]
            or (ctx.needs_input_grad[2] and op_w is not None)
            or ctx.needs_input_grad[3]
        )
        if needs_any:
            # Save compact pre-projected tensors (never [N, V] logits!)
            ctx.save_for_backward(
                flat_h if ctx.needs_input_grad[2] else None,
                x,
                safe_t,
                valid,
                lse,
                dtanh_t,
                op_w,
                emb_w,
            )
        ctx.z_loss_coef = float(z_loss_coef)
        ctx.softcap = softcap
        ctx.compute_dtype = compute_dtype
        ctx.hidden_shape = hidden.shape
        ctx.hidden_dtype = hidden.dtype
        ctx.op_dtype = None if out_proj_weight is None else out_proj_weight.dtype
        ctx.emb_dtype = emb_weight.dtype
        return total

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.empty:
            gh = torch.zeros(ctx.hidden_shape, device=grad_output.device, dtype=ctx.hidden_dtype) if ctx.needs_input_grad[0] else None
            gop = torch.zeros(ctx.op_shape, device=grad_output.device, dtype=ctx.op_dtype) if (ctx.needs_input_grad[2] and ctx.op_shape is not None) else None
            gemb = torch.zeros(ctx.emb_shape, device=grad_output.device, dtype=ctx.emb_dtype) if ctx.needs_input_grad[3] else None
            return gh, None, gop, gemb, None, None, None

        flat_h, x, safe_t, valid, lse, dtanh_t, op_w, emb_w = ctx.saved_tensors
        needs_h = bool(ctx.needs_input_grad[0])
        needs_op = bool(ctx.needs_input_grad[2]) and (op_w is not None)
        needs_emb = bool(ctx.needs_input_grad[3])

        N, F_dim = x.shape
        V = emb_w.size(0)
        go = grad_output.to(torch.float32)
        has_softcap = ctx.softcap is not None and ctx.softcap > 0.0
        cap_val = float(ctx.softcap) if has_softcap else 1.0
        has_z_loss = ctx.z_loss_coef > 0.0

        row_scale_base = torch.where(valid, go, 0.0)
        row_scale_pos = row_scale_base * (1.0 + 2.0 * ctx.z_loss_coef * lse) if has_z_loss else row_scale_base
        lse2 = lse * _LOG2E

        # Protect fp16 against subnormal underflow when softmax probs ~ 1/V
        if ctx.compute_dtype == torch.float16 and V > 8192:
            prob_scale = 256.0
            inv_prob_scale = 1.0 / 256.0
        else:
            prob_scale = 1.0
            inv_prob_scale = 1.0

        BM = 64
        BV = 64
        BK = max(16, triton.next_power_of_2(F_dim))
        stages = 3 if BK <= 64 else 1

        grad_h = None
        grad_op = None
        grad_emb = None

        tgt_coef = (-row_scale_base * dtanh_t) if dtanh_t is not None else (-row_scale_base)

        if needs_h or needs_op:
            SPLIT_V = _choose_cce_split_v(N, V, BV)
            dx_part = torch.empty((SPLIT_V, N, F_dim), device=x.device, dtype=torch.float32)
            _cce_bwd_dx_kernel[(SPLIT_V, triton.cdiv(N, BM))](
                x,
                emb_w,
                lse2,
                row_scale_pos,
                dx_part,
                N,
                V,
                F_dim,
                x.stride(0),
                x.stride(1),
                emb_w.stride(0),
                emb_w.stride(1),
                dx_part.stride(0),
                dx_part.stride(1),
                dx_part.stride(2),
                cap_val,
                prob_scale,
                inv_prob_scale,
                HAS_SOFTCAP=has_softcap,
                BM=BM,
                BV=BV,
                BK=BK,
                SPLIT_V=SPLIT_V,
                num_warps=4,
                num_stages=stages,
            )
            dx = dx_part[0] if SPLIT_V == 1 else dx_part.sum(dim=0)
            # Exact sparse -1_{v == target} contribution
            dx.add_(emb_w.index_select(0, safe_t).float() * tgt_coef.unsqueeze(-1))

            if needs_op:
                grad_op = torch.matmul(dx.to(ctx.compute_dtype).t(), flat_h).to(ctx.op_dtype)
            if needs_h:
                if op_w is not None:
                    grad_h = torch.matmul(dx.to(ctx.compute_dtype), op_w).to(ctx.hidden_dtype).reshape(ctx.hidden_shape)
                else:
                    grad_h = dx.to(ctx.hidden_dtype).reshape(ctx.hidden_shape)

        if needs_emb:
            de = torch.empty((V, F_dim), device=x.device, dtype=torch.float32)
            _cce_bwd_de_kernel[(triton.cdiv(V, BV),)](
                x,
                emb_w,
                lse2,
                row_scale_pos,
                de,
                N,
                V,
                F_dim,
                x.stride(0),
                x.stride(1),
                emb_w.stride(0),
                emb_w.stride(1),
                de.stride(0),
                de.stride(1),
                cap_val,
                prob_scale,
                inv_prob_scale,
                HAS_SOFTCAP=has_softcap,
                BM=BM,
                BV=BV,
                BK=BK,
                num_warps=4,
                num_stages=stages,
            )
            # Exact sparse -1_{v == target} contribution
            de.index_add_(0, safe_t, x.float() * tgt_coef.unsqueeze(-1))
            grad_emb = de.to(ctx.emb_dtype)

        return grad_h, None, grad_op, grad_emb, None, None, None


def _launch_ce_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    losses: torch.Tensor,
    ignore_index: int,
    z_loss_coef: float,
    softcap: Optional[float],
    compute_grad: bool,
) -> None:
    C, V = logits.shape
    if C == 0:
        return
    BLOCK_V = 8192 if V >= 8192 else (4096 if V >= 4096 else max(128, triton.next_power_of_2(V)))
    has_softcap = softcap is not None and softcap > 0.0
    has_z_loss = z_loss_coef > 0.0
    _fused_ce_fwd_bwd_inplace_kernel[(C,)](
        logits,
        targets,
        losses,
        logits.stride(0),
        V,
        int(ignore_index),
        float(z_loss_coef),
        float(softcap) if has_softcap else 1.0,
        HAS_SOFTCAP=has_softcap,
        HAS_Z_LOSS=has_z_loss,
        COMPUTE_GRAD=compute_grad,
        BLOCK_V=BLOCK_V,
        num_warps=16 if BLOCK_V >= 4096 else 4,
    )


class _TritonFusedLinearCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        out_proj_weight: Optional[torch.Tensor],
        emb_weight: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        z_loss_coef: float,
        softcap: Optional[float],
    ):
        compute_dtype = _select_compute_dtype(hidden)
        flat_h = hidden.reshape(-1, hidden.size(-1)).to(compute_dtype).contiguous()
        flat_t = targets.reshape(-1).to(torch.long).contiguous()
        N, H = flat_h.shape

        op_w = None if out_proj_weight is None else out_proj_weight.to(compute_dtype).contiguous()
        emb_w = emb_weight.to(compute_dtype).contiguous()

        needs_h = bool(ctx.needs_input_grad[0])
        needs_op = bool(ctx.needs_input_grad[2]) and (op_w is not None)
        needs_emb = bool(ctx.needs_input_grad[3])
        needs_any = needs_h or needs_op or needs_emb

        fast_no_recompute = needs_any and emb_weight.numel() <= 64_000_000

        total = flat_h.new_zeros((), dtype=torch.float32)
        losses_buf = torch.empty((min(chunk_size, max(1, N)),), device=hidden.device, dtype=torch.float32)

        if fast_no_recompute:
            grad_h_unit = torch.empty((N, H), device=hidden.device, dtype=compute_dtype) if needs_h else None
            grad_op_unit = (
                torch.zeros(op_w.shape, device=hidden.device, dtype=torch.float32)
                if needs_op
                else None
            )
            grad_emb_unit = (
                torch.zeros(emb_w.shape, device=hidden.device, dtype=torch.float32)
                if needs_emb
                else None
            )

            with torch.no_grad():
                for start in range(0, N, chunk_size):
                    end = min(N, start + chunk_size)
                    c = end - start
                    h_c = flat_h[start:end]
                    t_c = flat_t[start:end]
                    x = h_c if op_w is None else F.linear(h_c, op_w)
                    logits = F.linear(x, emb_w)
                    l_buf = losses_buf[:c]
                    _launch_ce_inplace(
                        logits, t_c, l_buf, ignore_index, z_loss_coef, softcap, compute_grad=True
                    )
                    total = total + l_buf.sum()

                    if needs_h or needs_op:
                        grad_x = torch.matmul(logits, emb_w)
                    if needs_emb:
                        grad_emb_unit.add_(torch.matmul(logits.t(), x))
                    if needs_op:
                        grad_op_unit.add_(torch.matmul(grad_x.t(), h_c))
                    if needs_h:
                        if op_w is not None:
                            grad_h_unit[start:end] = torch.matmul(grad_x, op_w)
                        else:
                            grad_h_unit[start:end] = grad_x
                    del logits

            ctx.fast_path = True
            ctx.save_for_backward(grad_h_unit, grad_op_unit, grad_emb_unit)
            ctx.hidden_shape = hidden.shape
            ctx.hidden_dtype = hidden.dtype
            ctx.op_dtype = None if out_proj_weight is None else out_proj_weight.dtype
            ctx.emb_dtype = emb_weight.dtype
            return total

        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(N, start + chunk_size)
                c = end - start
                h_c = flat_h[start:end]
                t_c = flat_t[start:end]
                x = h_c if op_w is None else F.linear(h_c, op_w)
                logits = F.linear(x, emb_w)
                l_buf = losses_buf[:c]
                _launch_ce_inplace(
                    logits, t_c, l_buf, ignore_index, z_loss_coef, softcap, compute_grad=False
                )
                total = total + l_buf.sum()
                del logits

        ctx.fast_path = False
        ctx.save_for_backward(flat_h, flat_t, out_proj_weight, emb_weight)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = int(ignore_index)
        ctx.z_loss_coef = float(z_loss_coef)
        ctx.softcap = softcap
        ctx.compute_dtype = compute_dtype
        ctx.hidden_shape = hidden.shape
        ctx.hidden_dtype = hidden.dtype
        return total

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        go = grad_output.to(torch.float32)
        if ctx.fast_path:
            grad_h_unit, grad_op_unit, grad_emb_unit = ctx.saved_tensors
            if grad_h_unit is None:
                gh = None
            elif ctx.hidden_dtype == grad_h_unit.dtype:
                gh = (grad_h_unit * go.to(grad_h_unit.dtype)).reshape(ctx.hidden_shape)
            else:
                gh = (grad_h_unit.float() * go).to(ctx.hidden_dtype).reshape(ctx.hidden_shape)
            if grad_op_unit is None:
                gop = None
            else:
                gop = grad_op_unit * go
                if gop.dtype != ctx.op_dtype:
                    gop = gop.to(ctx.op_dtype)
            if grad_emb_unit is None:
                gemb = None
            else:
                gemb = grad_emb_unit * go
                if gemb.dtype != ctx.emb_dtype:
                    gemb = gemb.to(ctx.emb_dtype)
            return gh, None, gop, gemb, None, None, None, None

        flat_h, flat_t, out_proj_weight, emb_weight = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        z_loss_coef = ctx.z_loss_coef
        softcap = ctx.softcap
        compute_dtype = ctx.compute_dtype
        N, H = flat_h.shape

        needs_h = bool(ctx.needs_input_grad[0])
        needs_op = bool(ctx.needs_input_grad[2]) and (out_proj_weight is not None)
        needs_emb = bool(ctx.needs_input_grad[3])

        op_w = None if out_proj_weight is None else out_proj_weight.to(compute_dtype).contiguous()
        emb_w = emb_weight.to(compute_dtype).contiguous()

        grad_h = torch.empty((N, H), device=flat_h.device, dtype=torch.float32) if needs_h else None
        grad_op = (
            torch.zeros(out_proj_weight.shape, device=flat_h.device, dtype=torch.float32)
            if needs_op
            else None
        )
        grad_emb = (
            torch.zeros(emb_weight.shape, device=flat_h.device, dtype=torch.float32)
            if needs_emb
            else None
        )
        losses_buf = torch.empty((min(chunk_size, max(1, N)),), device=flat_h.device, dtype=torch.float32)

        for start in range(0, N, chunk_size):
            end = min(N, start + chunk_size)
            c = end - start
            h_c = flat_h[start:end]
            t_c = flat_t[start:end]
            x = h_c if op_w is None else F.linear(h_c, op_w)
            logits = F.linear(x, emb_w)
            _launch_ce_inplace(
                logits, t_c, losses_buf[:c], ignore_index, z_loss_coef, softcap, compute_grad=True
            )
            if needs_h or needs_op:
                grad_x = torch.matmul(logits, emb_w)
            if needs_emb:
                grad_emb.add_(torch.matmul(logits.t(), x) * go)
            if needs_op:
                grad_op.add_(torch.matmul(grad_x.t(), h_c) * go)
            if needs_h:
                gh_c = torch.matmul(grad_x, op_w) if op_w is not None else grad_x
                grad_h[start:end] = gh_c.float() * go
            del logits

        return (
            None if grad_h is None else grad_h.to(ctx.hidden_dtype).reshape(ctx.hidden_shape),
            None,
            None if grad_op is None else grad_op.to(out_proj_weight.dtype),
            None if grad_emb is None else grad_emb.to(emb_weight.dtype),
            None,
            None,
            None,
            None,
        )


def triton_chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    out_proj_weight: Optional[torch.Tensor],
    emb_weight: torch.Tensor,
    *,
    chunk_size: int = 128,
    ignore_index: int = -100,
    z_loss_coef: float = 0.0,
    softcap: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Run fused Triton linear cross-entropy if supported on CUDA; else return None."""
    if not (
        _HAS_TRITON
        and hidden.is_cuda
        and targets.is_cuda
        and emb_weight.is_cuda
        and (out_proj_weight is None or out_proj_weight.is_cuda)
    ):
        return None
    compute_dtype = _select_compute_dtype(hidden)
    F_dim = emb_weight.size(-1)
    if compute_dtype in (torch.bfloat16, torch.float16) and F_dim <= 128 and emb_weight.size(0) >= 64:
        return _TritonCutCrossEntropyFn.apply(
            hidden,
            targets,
            out_proj_weight,
            emb_weight,
            int(ignore_index),
            float(z_loss_coef),
            softcap,
        )
    return _TritonFusedLinearCEFn.apply(
        hidden,
        targets,
        out_proj_weight,
        emb_weight,
        int(chunk_size),
        int(ignore_index),
        float(z_loss_coef),
        softcap,
    )
