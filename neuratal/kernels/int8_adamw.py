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
        n_blocks,
        beta1,
        beta2,
        one_minus_beta1,
        one_minus_beta2,
        wd_mult,
        step_size,
        inv_sqrt_bc2,
        eps,
        grad_scale,
        NORM_SQ_ptr,
        TRACK_NORM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BPC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BPC + tl.arange(0, BPC)
        blk_mask = blk_ids < n_blocks
        offs = blk_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
        mask = offs < n_elements

        p = tl.load(P_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_raw = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if TRACK_NORM:
            gsq_raw = tl.sum(tl.where(mask, g_raw * g_raw, 0.0))
            # Stripe across 1024 slots to eliminate single-cacheline atomic contention.
            tl.atomic_add(NORM_SQ_ptr + (pid & 1023), gsq_raw)
        g = g_raw * grad_scale

        # Dequantize signed int8 momentum m
        mq = tl.load(MQ_ptr + offs, mask=mask, other=0).to(tl.float32)
        ms = tl.load(MS_ptr + blk_ids, mask=blk_mask, other=1.0).to(tl.float32)
        m = mq * ms[:, None]

        # Dequantize log-domain uint8 second moment v (0 reserved for exact zero)
        vq = tl.load(VQ_ptr + offs, mask=mask, other=0).to(tl.float32)
        vmin = tl.load(VMIN_ptr + blk_ids, mask=blk_mask, other=0.0).to(tl.float32)
        vstep = tl.load(VSTEP_ptr + blk_ids, mask=blk_mask, other=1.0).to(tl.float32)
        v_exp = tl.exp(tl.minimum(vmin[:, None] + (vq - 1.0) * vstep[:, None], 30.0))
        v = tl.where(vq > 0.0, v_exp, 0.0)

        # Update moments in fp32 registers
        m = beta1 * m + one_minus_beta1 * g
        v = beta2 * v + one_minus_beta2 * g * g

        # Re-quantize m (symmetric signed int8, [-127, 127])
        abs_m = tl.where(mask, tl.abs(m), 0.0)
        new_ms = tl.maximum(tl.max(abs_m, axis=1) / 127.0, 1e-12)
        m_scaled = m / new_ms[:, None]
        m_round = tl.where(m_scaled >= 0.0, tl.floor(m_scaled + 0.5), tl.ceil(m_scaled - 0.5))
        new_mq = tl.minimum(tl.maximum(m_round, -127.0), 127.0).to(tl.int8)
        tl.store(MQ_ptr + offs, new_mq, mask=mask)
        tl.store(MS_ptr + blk_ids, new_ms, mask=blk_mask)

        # Re-quantize v (log-domain uint8, 0 = exact zero, 1..255 = log-spaced)
        v_pos = mask & (v > 0.0)
        log_v = tl.log(tl.maximum(v, 1e-30))
        new_vmin = tl.min(tl.where(v_pos, log_v, 1e9), axis=1)
        new_vmax = tl.max(tl.where(v_pos, log_v, -1e9), axis=1)
        has_pos = new_vmin < 1e8
        new_vmin = tl.where(has_pos, new_vmin, 0.0)
        new_vmax = tl.where(has_pos, new_vmax, 0.0)
        new_vstep = tl.maximum((new_vmax - new_vmin) / 254.0, 1e-6)
        q_pos = 1.0 + tl.minimum(
            tl.maximum(tl.floor((log_v - new_vmin[:, None]) / new_vstep[:, None] + 0.5), 0.0),
            254.0,
        )
        new_vq = tl.where(v_pos, q_pos, 0.0).to(tl.uint8)
        tl.store(VQ_ptr + offs, new_vq, mask=mask)
        tl.store(VMIN_ptr + blk_ids, new_vmin, mask=blk_mask)
        tl.store(VSTEP_ptr + blk_ids, new_vstep, mask=blk_mask)

        # Decoupled weight decay + bias-corrected AdamW parameter update
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        p_new = p * wd_mult - step_size * (m / denom)
        tl.store(P_ptr + offs, p_new.to(P_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _int8_adamw_multi_tensor_kernel(
        P_PTRS,
        G_PTRS,
        MQ_PTRS,
        MS_PTRS,
        VQ_PTRS,
        VMIN_PTRS,
        VSTEP_PTRS,
        NUMELS,
        BLK_OFF,
        BLK2T,
        NBLK,
        beta1,
        beta2,
        one_minus_beta1,
        one_minus_beta2,
        wd_mult,
        step_size,
        inv_sqrt_bc2,
        eps,
        grad_scale,
        P_CODE: tl.constexpr,
        G_CODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        GRID: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk = pid
        while blk < NBLK:
            t = tl.load(BLK2T + blk)
            n = tl.load(NUMELS + t)
            local_blk = blk - tl.load(BLK_OFF + t)
            offs = local_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n

            p_ptr = tl.load(P_PTRS + t).to(
                tl.pointer_type(tl.float32 if P_CODE == 0 else (tl.bfloat16 if P_CODE == 1 else tl.float16))
            )
            g_ptr = tl.load(G_PTRS + t).to(
                tl.pointer_type(tl.float32 if G_CODE == 0 else (tl.bfloat16 if G_CODE == 1 else tl.float16))
            )
            mq_ptr = tl.load(MQ_PTRS + t).to(tl.pointer_type(tl.int8))
            ms_ptr = tl.load(MS_PTRS + t).to(tl.pointer_type(tl.float32))
            vq_ptr = tl.load(VQ_PTRS + t).to(tl.pointer_type(tl.uint8))
            vmin_ptr = tl.load(VMIN_PTRS + t).to(tl.pointer_type(tl.float32))
            vstep_ptr = tl.load(VSTEP_PTRS + t).to(tl.pointer_type(tl.float32))

            p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32) * grad_scale

            mq = tl.load(mq_ptr + offs, mask=mask, other=0).to(tl.float32)
            ms = tl.load(ms_ptr + local_blk).to(tl.float32)
            m = mq * ms

            vq = tl.load(vq_ptr + offs, mask=mask, other=0).to(tl.float32)
            vmin = tl.load(vmin_ptr + local_blk).to(tl.float32)
            vstep = tl.load(vstep_ptr + local_blk).to(tl.float32)
            v_exp = tl.exp(tl.minimum(vmin + (vq - 1.0) * vstep, 30.0))
            v = tl.where(vq > 0.0, v_exp, 0.0)

            m = beta1 * m + one_minus_beta1 * g
            v = beta2 * v + one_minus_beta2 * g * g

            abs_m = tl.where(mask, tl.abs(m), 0.0)
            new_ms = tl.maximum(tl.max(abs_m, axis=0) / 127.0, 1e-12)
            m_scaled = m / new_ms
            m_round = tl.where(m_scaled >= 0.0, tl.floor(m_scaled + 0.5), tl.ceil(m_scaled - 0.5))
            new_mq = tl.minimum(tl.maximum(m_round, -127.0), 127.0).to(tl.int8)
            tl.store(mq_ptr + offs, new_mq, mask=mask)
            tl.store(ms_ptr + local_blk, new_ms)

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
            tl.store(vq_ptr + offs, new_vq, mask=mask)
            tl.store(vmin_ptr + local_blk, new_vmin)
            tl.store(vstep_ptr + local_blk, new_vstep)

            denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
            p_new = p * wd_mult - step_size * (m / denom)
            tl.store(p_ptr + offs, p_new.to(p_ptr.dtype.element_ty), mask=mask)
            blk += GRID


def triton_int8_adamw_step_fast(
    param: torch.Tensor,
    grad: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_min: torch.Tensor,
    v_step: torch.Tensor,
    *,
    beta1: float,
    beta2: float,
    one_minus_beta1: float,
    one_minus_beta2: float,
    wd_mult: float,
    step_size: float,
    inv_sqrt_bc2: float,
    eps: float,
    block_size: int,
    grad_scale: float = 1.0,
    norm_sq_buf: torch.Tensor | None = None,
) -> None:
    """Zero-overhead inner launch with precomputed group scalars."""
    n = param.numel()
    if n == 0:
        return
    nb = (n + block_size - 1) // block_size
    if block_size <= 128 and nb >= 8:
        bpc = 8
    elif block_size <= 256 and nb >= 4:
        bpc = 4
    else:
        bpc = 1
    track = norm_sq_buf is not None
    nsq = norm_sq_buf if track else m_scale
    _int8_adamw_step_kernel[(triton.cdiv(nb, bpc),)](
        param,
        grad,
        m_q,
        m_scale,
        v_q,
        v_min,
        v_step,
        n,
        nb,
        beta1,
        beta2,
        one_minus_beta1,
        one_minus_beta2,
        wd_mult,
        step_size,
        inv_sqrt_bc2,
        eps,
        grad_scale,
        nsq,
        TRACK_NORM=track,
        BLOCK_SIZE=block_size,
        BPC=bpc,
        num_warps=4 if block_size <= 256 else 8,
    )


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
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    triton_int8_adamw_step_fast(
        param,
        grad,
        m_q,
        m_scale,
        v_q,
        v_min,
        v_step,
        beta1=float(beta1),
        beta2=float(beta2),
        one_minus_beta1=float(1.0 - beta1),
        one_minus_beta2=float(1.0 - beta2),
        wd_mult=float(1.0 - lr * weight_decay),
        step_size=float(lr / bc1),
        inv_sqrt_bc2=float(1.0 / math.sqrt(bc2)),
        eps=float(eps),
        block_size=block_size,
        grad_scale=float(grad_scale),
    )
    return True


_INT8_DTYPE_CODE = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}


class _Int8MultiTable:
    __slots__ = (
        "numels",
        "blk_off",
        "blk2t",
        "nblk",
        "p_ptrs",
        "g_ptrs",
        "mq_ptrs",
        "ms_ptrs",
        "vq_ptrs",
        "vmin_ptrs",
        "vstep_ptrs",
        "last_g_ptrs",
    )

    def __init__(self, params, mqs, mss, vqs, vmins, vsteps, block_size: int, device: torch.device):
        T = len(params)
        numels_list = [p.numel() for p in params]
        nb = [max(1, (n + block_size - 1) // block_size) for n in numels_list]
        blk_off = [0] * T
        total_blk = sum(nb)
        blk2t = torch.empty(total_blk, dtype=torch.int32, device=device)
        pos = 0
        for i, b in enumerate(nb):
            blk_off[i] = pos
            blk2t[pos : pos + b] = i
            pos += b
        self.numels = torch.tensor(numels_list, dtype=torch.int64, device=device)
        self.blk_off = torch.tensor(blk_off, dtype=torch.int64, device=device)
        self.blk2t = blk2t
        self.nblk = total_blk
        self.p_ptrs = torch.tensor([t.data_ptr() for t in params], dtype=torch.int64, device=device)
        self.mq_ptrs = torch.tensor([t.data_ptr() for t in mqs], dtype=torch.int64, device=device)
        self.ms_ptrs = torch.tensor([t.data_ptr() for t in mss], dtype=torch.int64, device=device)
        self.vq_ptrs = torch.tensor([t.data_ptr() for t in vqs], dtype=torch.int64, device=device)
        self.vmin_ptrs = torch.tensor([t.data_ptr() for t in vmins], dtype=torch.int64, device=device)
        self.vstep_ptrs = torch.tensor([t.data_ptr() for t in vsteps], dtype=torch.int64, device=device)
        self.g_ptrs = torch.empty(T, dtype=torch.int64, device=device)
        self.last_g_ptrs: tuple[int, ...] | None = None

    def update_grads(self, grads: list[torch.Tensor]) -> None:
        gptrs = tuple(g.data_ptr() for g in grads)
        if gptrs != self.last_g_ptrs:
            self.g_ptrs.copy_(torch.tensor(gptrs, dtype=torch.int64), non_blocking=False)
            self.last_g_ptrs = gptrs


_INT8_TABLES: dict[tuple, _Int8MultiTable] = {}


def triton_int8_adamw_multi_tensor(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    mqs: list[torch.Tensor],
    mss: list[torch.Tensor],
    vqs: list[torch.Tensor],
    vmins: list[torch.Tensor],
    vsteps: list[torch.Tensor],
    *,
    beta1: float,
    beta2: float,
    one_minus_beta1: float,
    one_minus_beta2: float,
    wd_mult: float,
    step_size: float,
    inv_sqrt_bc2: float,
    eps: float,
    block_size: int,
    grad_scale: float = 1.0,
) -> None:
    """Update a homogeneous-dtype list of Int8AdamW tensors in ONE persistent Triton launch."""
    if not params:
        return
    p0, g0 = params[0], grads[0]
    dev = p0.device
    tkey = (
        dev,
        p0.dtype,
        g0.dtype,
        block_size,
        tuple(p.data_ptr() for p in params),
        tuple(p.numel() for p in params),
        tuple(t.data_ptr() for t in mqs),
        tuple(t.data_ptr() for t in mss),
        tuple(t.data_ptr() for t in vqs),
        tuple(t.data_ptr() for t in vmins),
        tuple(t.data_ptr() for t in vsteps),
    )
    tbl = _INT8_TABLES.get(tkey)
    if tbl is None:
        if len(_INT8_TABLES) > 32:
            _INT8_TABLES.clear()
        tbl = _Int8MultiTable(params, mqs, mss, vqs, vmins, vsteps, block_size, dev)
        _INT8_TABLES[tkey] = tbl
    tbl.update_grads(grads)

    grid_n = min(tbl.nblk, 1024)
    _int8_adamw_multi_tensor_kernel[(grid_n,)](
        tbl.p_ptrs,
        tbl.g_ptrs,
        tbl.mq_ptrs,
        tbl.ms_ptrs,
        tbl.vq_ptrs,
        tbl.vmin_ptrs,
        tbl.vstep_ptrs,
        tbl.numels,
        tbl.blk_off,
        tbl.blk2t,
        tbl.nblk,
        beta1,
        beta2,
        one_minus_beta1,
        one_minus_beta2,
        wd_mult,
        step_size,
        inv_sqrt_bc2,
        eps,
        grad_scale,
        P_CODE=_INT8_DTYPE_CODE[p0.dtype],
        G_CODE=_INT8_DTYPE_CODE[g0.dtype],
        BLOCK_SIZE=block_size,
        GRID=1024,
        num_warps=4 if block_size <= 256 else 8,
    )
