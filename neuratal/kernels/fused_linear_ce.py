# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused Triton Chunked Linear Cross-Entropy (online softmax + in-place grad)."""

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


if _HAS_TRITON:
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

        # Fast zero-recompute path when embedding table fits comfortably (<= 64M elems = 128 MiB bf16)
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

                    # logits now holds unit dL/d(logits) in compute_dtype
                    if needs_h or needs_op:
                        grad_x = torch.matmul(logits, emb_w)  # [c, F]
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

        # Recompute-in-backward path (inference or huge full-width embeddings)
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
    """Run fused Triton chunked linear cross-entropy if supported on CUDA; else return None."""
    if not (
        _HAS_TRITON
        and hidden.is_cuda
        and targets.is_cuda
        and emb_weight.is_cuda
        and (out_proj_weight is None or out_proj_weight.is_cuda)
    ):
        return None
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
