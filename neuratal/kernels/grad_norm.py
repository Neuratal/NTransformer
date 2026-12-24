# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Single-launch multi-tensor gradient L2 norm (pointer-table reduction).

Why this exists
---------------
``torch._foreach_norm`` over a parameter list emits **one small reduction kernel
per tensor**.  An MoE model has one weight tensor per expert projection, so a
1B/A107M MoE has 1151 of them: ``_foreach_norm`` becomes ~1151 kernel launches
(~11-13 us of host dispatch each on this class of machine) for ~8 ms of real
memory traffic.  The GPU drains those kernels faster than the host can enqueue
them, so the device sits idle and the *step* loses wall-clock time even though
the arithmetic is trivial.

This module replaces that pattern with a single Triton launch that walks an
``int64`` pointer table (the same technique ``kernels/moe_grouped.py`` already
uses for expert GEMMs).  One launch per distinct gradient dtype (1-3 total),
one small partial-sum buffer, one deterministic host-side ``sum``.

Determinism
-----------
The partial buffer has a fixed length (``GRID``) and a fixed block-to-program
assignment, so a given gradient *set* (same tensors, same numels) always
produces the same floating-point result.  This keeps checkpoint resume
bit-exact relative to an uninterrupted run of the same code.  The summation
*order* differs from ``torch._foreach_norm`` + ``vector_norm``, so values differ
from the previous implementation at the ~1e-7 relative level (documented in
``docs/``); it never changes the clip decision in practice.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# Fixed program count -> deterministic reduction order, independent of input size.
_GRID = 1024
# Elements per (program, iteration) tile.  4096 bf16 = 8 KiB per load.
_BLOCK = 4096

# dtype code consumed by the kernel's constexpr pointer-type branch
_DTYPE_CODE = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}


if _HAS_TRITON:

    @triton.jit
    def _sum_sq_ptr_table_kernel(
        G_PTRS,        # [T] int64   gradient base pointers
        ELEM_OFF,      # [T+1] int64 cumulative element offsets
        BLK_OFF,       # [T] int64   cumulative block index per tensor
        BLK2T,         # [NBLK] int32 tensor index for each block
        OUT,           # [GRID] float32 partial sums
        NBLK,
        DCODE: tl.constexpr,
        BLOCK: tl.constexpr,
        GRID: tl.constexpr,
    ):
        pid = tl.program_id(0)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        blk = pid
        while blk < NBLK:
            t = tl.load(BLK2T + blk)
            base = tl.load(ELEM_OFF + t)
            n = tl.load(ELEM_OFF + t + 1) - base
            local = blk - tl.load(BLK_OFF + t)
            offs = local * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            g_addr = tl.load(G_PTRS + t)
            g_ptr = g_addr.to(
                tl.pointer_type(
                    tl.float32 if DCODE == 0 else (tl.bfloat16 if DCODE == 1 else tl.float16)
                )
            )
            g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            acc += g * g
            blk += GRID
        tl.store(OUT + pid, tl.sum(acc, axis=0))


class _Table:
    """Cached static structure for one dtype group; rebuilt only if numels change."""

    __slots__ = ("numels", "elem_off", "blk_off", "blk2t", "nblk",
                 "ptr_buf", "last_ptrs")

    def __init__(self, numels: tuple[int, ...], device: torch.device):
        T = len(numels)
        nb = [max(1, (n + _BLOCK - 1) // _BLOCK) for n in numels]
        elem_off = [0] * (T + 1)
        blk_off = [0] * T
        blk2t = torch.empty(sum(nb), dtype=torch.int32, device=device)
        pos = 0
        for i, (n, b) in enumerate(zip(numels, nb)):
            blk_off[i] = pos
            elem_off[i + 1] = elem_off[i] + n
            blk2t[pos:pos + b] = i
            pos += b
        self.numels = numels
        self.elem_off = torch.tensor(elem_off, dtype=torch.int64, device=device)
        self.blk_off = torch.tensor(blk_off, dtype=torch.int64, device=device)
        self.blk2t = blk2t
        self.nblk = pos
        self.ptr_buf = torch.empty(T, dtype=torch.int64, device=device)
        self.last_ptrs: tuple[int, ...] | None = None


_TABLE_CACHE: dict[tuple, _Table] = {}


def _ptr_table(gs: list[torch.Tensor], table: _Table) -> torch.Tensor:
    """Upload base pointers, but only when the set of buffers actually moved.

    ``zero_grad(set_to_none=True)`` frees gradients and the caching allocator
    normally hands back the *same* blocks on the next backward, so in steady
    state the pointer table is unchanged and no host->device copy is issued at
    all.
    """
    ptrs = tuple(g.data_ptr() for g in gs)
    if ptrs != table.last_ptrs:
        table.ptr_buf.copy_(torch.tensor(ptrs, dtype=torch.int64), non_blocking=True)
        table.last_ptrs = ptrs
    return table.ptr_buf


def fused_grad_norm_sq(grads: Iterable[torch.Tensor]) -> Optional[torch.Tensor]:
    """Return the sum of squares of all ``grads`` as a 0-dim fp32 CUDA tensor.

    Returns ``None`` when the fast path is unavailable (no Triton, non-CUDA, or
    any non-contiguous / non-float gradient); callers must then fall back.
    """
    if not _HAS_TRITON:
        return None
    groups: dict[torch.dtype, list[torch.Tensor]] = {}
    for g in grads:
        if not g.is_contiguous() or not g.is_floating_point() or g.device.type != "cuda":
            return None
        if g.dtype not in _DTYPE_CODE:
            return None
        groups.setdefault(g.dtype, []).append(g)
    if not groups:
        return torch.zeros((), dtype=torch.float32)

    device = next(iter(groups.values()))[0].device
    total = None
    for dtype, gs in groups.items():
        numels = tuple(g.numel() for g in gs)
        key = (dtype, device, numels)
        table = _TABLE_CACHE.get(key)
        if table is None:
            if len(_TABLE_CACHE) > 8:
                _TABLE_CACHE.clear()
            table = _Table(numels, device)
            _TABLE_CACHE[key] = table
        ptrs = _ptr_table(gs, table)
        out = torch.empty(_GRID, dtype=torch.float32, device=device)
        # Fixed grid: programs with pid >= NBLK fall straight through and store
        # an exact 0.0, so `out.sum()` always reduces the same 1024 slots.
        _sum_sq_ptr_table_kernel[(_GRID,)](
            ptrs, table.elem_off, table.blk_off, table.blk2t, out,
            table.nblk,
            DCODE=_DTYPE_CODE[dtype],
            BLOCK=_BLOCK,
            GRID=_GRID,
            num_warps=8,
        )
        part = out.sum()
        total = part if total is None else total + part
    return total
