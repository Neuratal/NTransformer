# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Fused single-pass Triton kernel for blockwise 8-bit AdamW (Int8AdamW).

Eliminates ~20 separate PyTorch ops and 6 temporary FP32 allocations per
parameter by performing dequantize -> moment update -> blockwise re-quantize
(signed int8 for m, log-domain uint8 for v) -> decoupled AdamW parameter update
entirely in registers inside one kernel pass per block.
"""

from __future__ import annotations

import math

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
    def _int8_adamw_step_kernel(
        P_ptr,
        G_ptr,
        MQ_ptr,
        MS_ptr,
        VQ_ptr,
        VMIN_ptr,
        VSTEP_ptr,
        n_elements,
        beta1,
        beta2,
        one_minus_beta1,
        one_minus_beta2,
        wd_mult,
        step_size,
        inv_sqrt_bc2,
        eps,
        grad_scale,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        p = tl.load(P_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32) * grad_scale

        # Dequantize signed int8 momentum m
        mq = tl.load(MQ_ptr + offs, mask=mask, other=0).to(tl.float32)
        ms = tl.load(MS_ptr + pid).to(tl.float32)
        m = mq * ms

        # Dequantize log-domain uint8 second moment v (0 reserved for exact zero)
        vq = tl.load(VQ_ptr + offs, mask=mask, other=0).to(tl.float32)
        vmin = tl.load(VMIN_ptr + pid).to(tl.float32)
        vstep = tl.load(VSTEP_ptr + pid).to(tl.float32)
        v_exp = tl.exp(tl.minimum(vmin + (vq - 1.0) * vstep, 30.0))
        v = tl.where(vq > 0.0, v_exp, 0.0)

        # Update moments in fp32 registers
        m = beta1 * m + one_minus_beta1 * g
        v = beta2 * v + one_minus_beta2 * g * g

        # Re-quantize m (symmetric signed int8, [-127, 127])
        abs_m = tl.where(mask, tl.abs(m), 0.0)
        new_ms = tl.maximum(tl.max(abs_m, axis=0) / 127.0, 1e-12)
        m_scaled = m / new_ms
        m_round = tl.where(m_scaled >= 0.0, tl.floor(m_scaled + 0.5), tl.ceil(m_scaled - 0.5))
        new_mq = tl.minimum(tl.maximum(m_round, -127.0), 127.0).to(tl.int8)
        tl.store(MQ_ptr + offs, new_mq, mask=mask)
        tl.store(MS_ptr + pid, new_ms)

        # Re-quantize v (log-domain uint8, 0 = exact zero, 1..255 = log-spaced)
        v_pos = mask & (v > 0.0)
        log_v = tl.log(tl.maximum(v, 1e-30))
        new_vmin = tl.min(tl.where(v_pos, log_v, 1e9), axis=0)
        new_vmax = tl.max(tl.where(v_pos, log_v, -1e9), axis=0)
        has_pos = new_vmin < 1e8
        new_vmin = tl.where(has_pos, new_vmin, 0.0)
        new_vmax = tl.where(has_pos, new_vmax, 0.0)
        new_vstep = tl.maximum((new_vmax - new_vmin) / 254.0, 1e-6)
        q_pos = 1.0 + tl.minimum(tl.maximum(tl.floor((log_v - new_vmin) / new_vstep + 0.5), 0.0), 254.0)
        new_vq = tl.where(v_pos, q_pos, 0.0).to(tl.uint8)
        tl.store(VQ_ptr + offs, new_vq, mask=mask)
        tl.store(VMIN_ptr + pid, new_vmin)
        tl.store(VSTEP_ptr + pid, new_vstep)

        # Decoupled weight decay + bias-corrected AdamW parameter update
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        p_new = p * wd_mult - step_size * (m / denom)
        tl.store(P_ptr + offs, p_new.to(P_ptr.dtype.element_ty), mask=mask)


def triton_int8_adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_min: torch.Tensor,
    v_step: torch.Tensor,
    *,
    step: int,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    eps: float,
    block_size: int,
    grad_scale: float = 1.0,
) -> bool:
    """Execute one fused Triton Int8AdamW step on ``param``. Returns True if Triton ran."""
    if not (
        _HAS_TRITON
        and param.is_cuda
        and grad.is_cuda
        and param.is_contiguous()
        and grad.is_contiguous()
        and block_size in (64, 128, 256, 512, 1024)
    ):
        return False
    n = param.numel()
    if n == 0:
        return True
    nb = (n + block_size - 1) // block_size
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    _int8_adamw_step_kernel[(nb,)](
        param,
        grad,
        m_q,
        m_scale,
        v_q,
        v_min,
        v_step,
        n,
        float(beta1),
        float(beta2),
        float(1.0 - beta1),
        float(1.0 - beta2),
        float(1.0 - lr * weight_decay),
        float(lr / bc1),
        float(1.0 / math.sqrt(bc2)),
        float(eps),
        float(grad_scale),
        BLOCK_SIZE=block_size,
        num_warps=4 if block_size <= 256 else 8,
    )
    return True
