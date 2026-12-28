# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Ultra-fast blockwise MiniAdamW Triton kernels (single-tensor & 1-launch multi-tensor).

Architecture (Adam-mini / AdamPM + signed-int8 first moment)
------------------------------------------------------------
* First moment ``m``: blockwise symmetric signed ``int8`` (1 B/param + 4 B scale / block).
* Second moment ``v``: ONE FP32 scalar per block (``v_blk = beta2 * v_blk + (1 - beta2) * mean(g^2)``).
* Total optimizer state: **1.031 bytes/param** (87% less VRAM than FP32 AdamW, 50% less
  than Int8AdamW) and **8 bytes/param** HBM traffic with ZERO per-element ``exp``/``log``.
* Multi-tensor persistent pointer-table kernel updates ALL parameters of a dtype
  (e.g. 1,151 MoE expert tensors) in **1 single CUDA kernel launch**.
* Optional ``in_backward`` mode runs single-tensor updates inside
  ``register_post_accumulate_grad_hook`` while ``p.grad`` is still hot in L2 cache,
  eliminating the full-model ``p.grad`` VRAM footprint (~2 GiB freed on 1B models) and
  tracking ``||g||^2`` in-register at zero extra HBM cost.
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

_DTYPE_CODE = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}


if _HAS_TRITON:

    @triton.jit
    def _mini_adamw_step_kernel(
        P_ptr,
        G_ptr,
        MQ_ptr,
        MS_ptr,
        V_ptr,
        NORM_SQ_ptr,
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

        # Blockwise scalar second moment v (Adam-mini / AdamPM — zero exp/log!)
        v_prev = tl.load(V_ptr + blk_ids, mask=blk_mask, other=0.0).to(tl.float32)
        cnt = tl.maximum(tl.sum(mask.to(tl.float32), axis=1), 1.0)
        g_sq_mean = tl.sum(tl.where(mask, g * g, 0.0), axis=1) / cnt
        v = beta2 * v_prev + one_minus_beta2 * g_sq_mean
        tl.store(V_ptr + blk_ids, v, mask=blk_mask)

        # Update first moment m in fp32 registers and re-quantize to signed int8
        m = beta1 * m + one_minus_beta1 * g
        abs_m = tl.where(mask, tl.abs(m), 0.0)
        new_ms = tl.maximum(tl.max(abs_m, axis=1) / 127.0, 1e-12)
        m_scaled = m / new_ms[:, None]
        m_round = tl.where(m_scaled >= 0.0, tl.floor(m_scaled + 0.5), tl.ceil(m_scaled - 0.5))
        new_mq = tl.minimum(tl.maximum(m_round, -127.0), 127.0).to(tl.int8)
        tl.store(MQ_ptr + offs, new_mq, mask=mask)
        tl.store(MS_ptr + blk_ids, new_ms, mask=blk_mask)

        # Decoupled weight decay + bias-corrected update (scalar denom broadcast across block)
        inv_denom = 1.0 / (tl.sqrt(v) * inv_sqrt_bc2 + eps)
        p_new = p * wd_mult - (step_size * inv_denom[:, None]) * m
        tl.store(P_ptr + offs, p_new.to(P_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mini_adamw_multi_tensor_kernel(
        P_PTRS,        # [T] int64
        G_PTRS,        # [T] int64
        MQ_PTRS,       # [T] int64
        MS_PTRS,       # [T] int64
        V_PTRS,        # [T] int64
        NUMELS,        # [T] int64
        BLK_OFF,       # [T] int64
        BLK2T,         # [NBLK] int32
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
            v_ptr = tl.load(V_PTRS + t).to(tl.pointer_type(tl.float32))

            p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32) * grad_scale

            mq = tl.load(mq_ptr + offs, mask=mask, other=0).to(tl.float32)
            ms = tl.load(ms_ptr + local_blk).to(tl.float32)
            m = mq * ms

            v_prev = tl.load(v_ptr + local_blk).to(tl.float32)
            cnt = tl.maximum(tl.sum(mask.to(tl.float32), axis=0), 1.0)
            g_sq_mean = tl.sum(tl.where(mask, g * g, 0.0), axis=0) / cnt
            v = beta2 * v_prev + one_minus_beta2 * g_sq_mean
            tl.store(v_ptr + local_blk, v)

            m = beta1 * m + one_minus_beta1 * g
            abs_m = tl.where(mask, tl.abs(m), 0.0)
            new_ms = tl.maximum(tl.max(abs_m, axis=0) / 127.0, 1e-12)
            m_scaled = m / new_ms
            m_round = tl.where(m_scaled >= 0.0, tl.floor(m_scaled + 0.5), tl.ceil(m_scaled - 0.5))
            new_mq = tl.minimum(tl.maximum(m_round, -127.0), 127.0).to(tl.int8)
            tl.store(mq_ptr + offs, new_mq, mask=mask)
            tl.store(ms_ptr + local_blk, new_ms)

            inv_denom = 1.0 / (tl.sqrt(v) * inv_sqrt_bc2 + eps)
            p_new = p * wd_mult - (step_size * inv_denom) * m
            tl.store(p_ptr + offs, p_new.to(p_ptr.dtype.element_ty), mask=mask)

            blk += GRID


def triton_mini_adamw_step_fast(
    param: torch.Tensor,
    grad: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_blk: torch.Tensor,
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
    n = param.numel()
    if n == 0:
        return
    nb = (n + block_size - 1) // block_size
    if block_size <= 128 and nb >= 16:
        bpc = 16
    elif block_size <= 256 and nb >= 8:
        bpc = 8
    elif block_size <= 512 and nb >= 4:
        bpc = 4
    else:
        bpc = 1
    track = norm_sq_buf is not None
    nsq = norm_sq_buf if track else m_scale  # unused dummy ptr when TRACK_NORM=False
    _mini_adamw_step_kernel[(triton.cdiv(nb, bpc),)](
        param,
        grad,
        m_q,
        m_scale,
        v_blk,
        nsq,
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
        TRACK_NORM=track,
        BLOCK_SIZE=block_size,
        BPC=bpc,
        num_warps=4,
    )


class _MiniMultiTable:
    """Cached pointer-table metadata for 1-launch multi-tensor MiniAdamW updates."""

    __slots__ = (
        "key",
        "numels",
        "blk_off",
        "blk2t",
        "nblk",
        "p_ptrs",
        "g_ptrs",
        "mq_ptrs",
        "ms_ptrs",
        "v_ptrs",
        "last_g_ptrs",
    )

    def __init__(
        self,
        params: list[torch.Tensor],
        mqs: list[torch.Tensor],
        mss: list[torch.Tensor],
        vs: list[torch.Tensor],
        block_size: int,
        device: torch.device,
    ):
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
        self.key = (tuple(p.data_ptr() for p in params), block_size)
        self.numels = torch.tensor(numels_list, dtype=torch.int64, device=device)
        self.blk_off = torch.tensor(blk_off, dtype=torch.int64, device=device)
        self.blk2t = blk2t
        self.nblk = total_blk
        self.p_ptrs = torch.tensor([p.data_ptr() for p in params], dtype=torch.int64, device=device)
        self.mq_ptrs = torch.tensor([t.data_ptr() for t in mqs], dtype=torch.int64, device=device)
        self.ms_ptrs = torch.tensor([t.data_ptr() for t in mss], dtype=torch.int64, device=device)
        self.v_ptrs = torch.tensor([t.data_ptr() for t in vs], dtype=torch.int64, device=device)
        self.g_ptrs = torch.empty(T, dtype=torch.int64, device=device)
        self.last_g_ptrs: tuple[int, ...] | None = None

    def update_grads(self, grads: list[torch.Tensor]) -> None:
        gptrs = tuple(g.data_ptr() for g in grads)
        if gptrs != self.last_g_ptrs:
            self.g_ptrs.copy_(torch.tensor(gptrs, dtype=torch.int64), non_blocking=False)
            self.last_g_ptrs = gptrs


_MINI_TABLES: dict[tuple, _MiniMultiTable] = {}


def triton_mini_adamw_multi_tensor(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    mqs: list[torch.Tensor],
    mss: list[torch.Tensor],
    vs: list[torch.Tensor],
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
    """Update an entire list of same-(p.dtype, g.dtype) tensors in ONE Triton launch."""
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
        tuple(t.data_ptr() for t in vs),
    )
    tbl = _MINI_TABLES.get(tkey)
    if tbl is None:
        if len(_MINI_TABLES) > 32:
            _MINI_TABLES.clear()
        tbl = _MiniMultiTable(params, mqs, mss, vs, block_size, dev)
        _MINI_TABLES[tkey] = tbl
    tbl.update_grads(grads)

    # Fixed GRID constexpr avoids recompilation across different tensor counts.
    grid_n = min(tbl.nblk, 1024)
    _mini_adamw_multi_tensor_kernel[(grid_n,)](
        tbl.p_ptrs,
        tbl.g_ptrs,
        tbl.mq_ptrs,
        tbl.ms_ptrs,
        tbl.v_ptrs,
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
        P_CODE=_DTYPE_CODE[p0.dtype],
        G_CODE=_DTYPE_CODE[g0.dtype],
        BLOCK_SIZE=block_size,
        GRID=1024,
        num_warps=4 if block_size <= 256 else 8,
    )
