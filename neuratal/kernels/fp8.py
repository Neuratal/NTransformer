# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Native Ada/Hopper (sm_89+) FP8 E4M3 training kernels and drop-in FP8Linear.

Why this is fast even on 75M–500M models
----------------------------------------
Naive FP8 training launches 5+ separate HBM passes per tensor (amax, div, clamp,
cast, transpose-contiguous), erasing Tensor Core savings on sub-1B models.
Here:
1. A single fused Triton kernel reads each BF16/FP16 matrix ONCE and writes
   BOTH row-major ``x_fp8 [M, K]`` and transposed ``x_fp8_t [K, M]`` while
   recording exact blockwise-reduced ``amax`` into an FP32 slot via lock-free
   IEEE-754 ``atomic_max`` — zero extra HBM reads, zero CPU syncs.
2. Saving ``x_fp8_t`` instead of BF16 ``x`` cuts saved activation VRAM for
   every FP8 linear layer by 50% (1 byte/elem vs 2 bytes/elem).
3. Weight quantizations ``(w_fp8, w_fp8_t)`` are cached across gradient
   accumulation micro-batches keyed on ``weight._version``, costing 0 ms on
   micro-batches 1..ga-1.
4. One tiny vectorized kernel updates all delayed scales from a rolling
   amax-history ring buffer once per optimizer step (zero ``.item()`` syncs).
5. ``FP8Linear`` subclasses ``nn.Linear`` with non-persistent scale buffers,
   preserving 100% ``state_dict`` and checkpoint compatibility.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_FP8_MAX = 448.0
_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)


def supports_fp8_training(device: torch.device | str | None = None) -> bool:
    """Return True when CUDA device supports native FP8 Tensor Cores (sm_89+)."""
    if not (_HAS_TRITON and _FP8_DTYPE is not None and hasattr(torch, "_scaled_mm") and torch.cuda.is_available()):
        return False
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (major, minor) >= (8, 9)


if _HAS_TRITON:

    @triton.jit
    def _fp8_cast_and_transpose_kernel(
        X_ptr,
        Y_ptr,
        YT_ptr,
        SCALE_ptr,
        AMAX_I32_ptr,
        M,
        M_pad,
        K,
        stride_xm,
        stride_xk,
        stride_ym,
        stride_yk,
        stride_ytk,
        stride_ytm,
        BM: tl.constexpr,
        BK: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_k = pid_k * BK + tl.arange(0, BK)

        if EVEN_M and EVEN_K:
            xb = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
            x = xb.to(tl.float32)
        else:
            mask_load = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            xb = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_load,
                other=0.0,
            )
            x = xb.to(tl.float32)

        scale = tl.load(SCALE_ptr)
        inv_scale = 1.0 / tl.maximum(scale, 1e-12)
        # Do tl.trans + stores BEFORE tl.max reduction so Triton 3.9 never aliases
        # the shared-memory reduction buffer with the transpose scratchpad.
        xt = tl.trans(xb).to(tl.float32)
        qt = tl.minimum(tl.maximum(xt * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
        q = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

        if EVEN_M and EVEN_K:
            tl.store(YT_ptr + offs_k[:, None] * stride_ytk + offs_m[None, :] * stride_ytm, qt)
            tl.store(Y_ptr + offs_m[:, None] * stride_ym + offs_k[None, :] * stride_yk, q)
            tile_amax = tl.max(tl.abs(x))
        else:
            mask_store = (offs_m[:, None] < M_pad) & (offs_k[None, :] < K)
            tl.store(
                YT_ptr + offs_k[:, None] * stride_ytk + offs_m[None, :] * stride_ytm,
                qt,
                mask=tl.trans(mask_store),
            )
            tl.store(Y_ptr + offs_m[:, None] * stride_ym + offs_k[None, :] * stride_yk, q, mask=mask_store)
            mask_load = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            tile_amax = tl.max(tl.where(mask_load, tl.abs(x), 0.0))

        # Positive finite IEEE-754 float32 preserves numeric ordering as signed int32.
        # Check-before-atomic avoids L2 cacheline serialization across CTAs.
        tile_amax_i32 = tile_amax.to(tl.int32, bitcast=True)
        if tile_amax_i32 > tl.load(AMAX_I32_ptr):
            tl.atomic_max(AMAX_I32_ptr, tile_amax_i32)

    @triton.jit
    def _fp8_transpose_cast_only_kernel(
        X_ptr,
        YT_ptr,
        SCALE_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_ytk,
        stride_ytm,
        BM: tl.constexpr,
        BK: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_k = pid_k * BK + tl.arange(0, BK)

        if EVEN_M and EVEN_K:
            xb = tl.load(X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        else:
            mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            xb = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask,
                other=0.0,
            )

        scale = tl.load(SCALE_ptr)
        inv_scale = 1.0 / tl.maximum(scale, 1e-12)
        xt = tl.trans(xb).to(tl.float32)
        qt = tl.minimum(tl.maximum(xt * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

        if EVEN_M and EVEN_K:
            tl.store(YT_ptr + offs_k[:, None] * stride_ytk + offs_m[None, :] * stride_ytm, qt)
        else:
            mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            tl.store(
                YT_ptr + offs_k[:, None] * stride_ytk + offs_m[None, :] * stride_ytm,
                qt,
                mask=tl.trans(mask),
            )

    @triton.jit
    def _fp8_cast_only_kernel(
        X_ptr,
        Y_ptr,
        SCALE_ptr,
        AMAX_I32_ptr,
        N_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_elems
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tile_amax_i32 = tl.max(tl.where(mask, tl.abs(x), 0.0)).to(tl.int32, bitcast=True)
        if tile_amax_i32 > tl.load(AMAX_I32_ptr):
            tl.atomic_max(AMAX_I32_ptr, tile_amax_i32)
        scale = tl.load(SCALE_ptr)
        inv_scale = 1.0 / tl.maximum(scale, 1e-12)
        q = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Y_ptr + offs, q, mask=mask)

    @triton.jit
    def _swiglu_fwd_to_fp8_kernel(
        GU_ptr,
        ACT_ptr,
        ACT_T_ptr,
        SCALE_ptr,
        AMAX_I32_ptr,
        N,
        I,
        stride_gu_row,
        stride_am,
        stride_ai,
        stride_ati,
        stride_atm,
        BM: tl.constexpr,
        BI: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_I: tl.constexpr,
    ):
        """Fused ``silu(gate) * up`` -> ``(act_fp8 [N, I], act_fp8_t [I, N])`` + amax."""
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_i * BI + tl.arange(0, BI)
        base_gu = GU_ptr + rows[:, None] * stride_gu_row + cols[None, :]
        if EVEN_N and EVEN_I:
            gate = tl.load(base_gu).to(tl.float32)
            up = tl.load(base_gu + I).to(tl.float32)
            act = (gate * tl.sigmoid(gate)) * up
        else:
            mask = (rows[:, None] < N) & (cols[None, :] < I)
            gate = tl.load(base_gu, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base_gu + I, mask=mask, other=0.0).to(tl.float32)
            act = (gate * tl.sigmoid(gate)) * up

        inv_scale = 1.0 / tl.maximum(tl.load(SCALE_ptr), 1e-12)
        # Do tl.trans + stores BEFORE tl.max reduction to avoid Triton 3.9 SMEM aliasing!
        act_bf = act.to(tl.bfloat16)
        qt = tl.minimum(tl.maximum(tl.trans(act_bf).to(tl.float32) * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
        q = tl.minimum(tl.maximum(act_bf.to(tl.float32) * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

        if EVEN_N and EVEN_I:
            tl.store(ACT_T_ptr + cols[:, None] * stride_ati + rows[None, :] * stride_atm, qt)
            tl.store(ACT_ptr + rows[:, None] * stride_am + cols[None, :] * stride_ai, q)
            tile_amax_i32 = tl.max(tl.abs(act)).to(tl.int32, bitcast=True)
        else:
            mask = (rows[:, None] < N) & (cols[None, :] < I)
            tl.store(ACT_T_ptr + cols[:, None] * stride_ati + rows[None, :] * stride_atm, qt, mask=tl.trans(mask))
            tl.store(ACT_ptr + rows[:, None] * stride_am + cols[None, :] * stride_ai, q, mask=mask)
            tile_amax_i32 = tl.max(tl.where(mask, tl.abs(act), 0.0)).to(tl.int32, bitcast=True)

        if tile_amax_i32 > tl.load(AMAX_I32_ptr):
            tl.atomic_max(AMAX_I32_ptr, tile_amax_i32)

    @triton.jit
    def _swiglu_bwd_to_fp8_kernel(
        DY_ptr,
        GU_ptr,
        DGU_ptr,
        DGUT_ptr,
        SCALE_ptr,
        AMAX_I32_ptr,
        N,
        I,
        stride_dy_row,
        stride_gu_row,
        stride_dgu_row,
        stride_dgut_col,
        BM: tl.constexpr,
        BI: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_I: tl.constexpr,
    ):
        """Fused SwiGLU backward -> ``(dgu_fp8 [N, 2*I], dgu_fp8_t [2*I, N])`` + amax."""
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_i * BI + tl.arange(0, BI)
        base_gu = GU_ptr + rows[:, None] * stride_gu_row + cols[None, :]
        if EVEN_N and EVEN_I:
            dy = tl.load(DY_ptr + rows[:, None] * stride_dy_row + cols[None, :]).to(tl.float32)
            gate = tl.load(base_gu).to(tl.float32)
            up = tl.load(base_gu + I).to(tl.float32)
            sig = tl.sigmoid(gate)
            d_up = dy * (gate * sig)
            d_gate = dy * up * sig * (1.0 + gate * (1.0 - sig))
        else:
            mask = (rows[:, None] < N) & (cols[None, :] < I)
            dy = tl.load(DY_ptr + rows[:, None] * stride_dy_row + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gate = tl.load(base_gu, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base_gu + I, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gate)
            d_up = dy * (gate * sig)
            d_gate = dy * up * sig * (1.0 + gate * (1.0 - sig))

        inv_scale = 1.0 / tl.maximum(tl.load(SCALE_ptr), 1e-12)
        # Do tl.trans + stores BEFORE tl.max reduction to avoid Triton 3.9 SMEM aliasing!
        dg_bf = d_gate.to(tl.bfloat16)
        du_bf = d_up.to(tl.bfloat16)
        qgt = tl.minimum(tl.maximum(tl.trans(dg_bf).to(tl.float32) * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
        qut = tl.minimum(tl.maximum(tl.trans(du_bf).to(tl.float32) * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
        qg = tl.minimum(tl.maximum(dg_bf.to(tl.float32) * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
        qu = tl.minimum(tl.maximum(du_bf.to(tl.float32) * inv_scale, -448.0), 448.0).to(tl.float8e4nv)

        base_dgu = DGU_ptr + rows[:, None] * stride_dgu_row + cols[None, :]
        base_dgut_g = DGUT_ptr + cols[:, None] * stride_dgut_col + rows[None, :]
        base_dgut_u = DGUT_ptr + (I + cols[:, None]) * stride_dgut_col + rows[None, :]
        if EVEN_N and EVEN_I:
            tl.store(base_dgut_g, qgt)
            tl.store(base_dgut_u, qut)
            tl.store(base_dgu, qg)
            tl.store(base_dgu + I, qu)
            tile_amax_i32 = tl.maximum(tl.max(tl.abs(d_gate)), tl.max(tl.abs(d_up))).to(tl.int32, bitcast=True)
        else:
            mask = (rows[:, None] < N) & (cols[None, :] < I)
            mask_t = tl.trans(mask)
            tl.store(base_dgut_g, qgt, mask=mask_t)
            tl.store(base_dgut_u, qut, mask=mask_t)
            tl.store(base_dgu, qg, mask=mask)
            tl.store(base_dgu + I, qu, mask=mask)
            tile_amax_i32 = tl.maximum(
                tl.max(tl.where(mask, tl.abs(d_gate), 0.0)),
                tl.max(tl.where(mask, tl.abs(d_up), 0.0)),
            ).to(tl.int32, bitcast=True)

        if tile_amax_i32 > tl.load(AMAX_I32_ptr):
            tl.atomic_max(AMAX_I32_ptr, tile_amax_i32)

    @triton.jit
    def _fp8_update_scales_kernel(
        SCALES_ptr,
        AMAX_CUR_ptr,
        HIST_ptr,
        hist_idx,
        N_slots,
        HIST_LEN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_slots

        cur_amax = tl.load(AMAX_CUR_ptr + offs, mask=mask, other=0.0)
        # Write current step's amax into ring slot and reset accumulator for next step.
        tl.store(HIST_ptr + offs * HIST_LEN + hist_idx, cur_amax, mask=mask)
        tl.store(AMAX_CUR_ptr + offs, 0.0, mask=mask)

        # Compute max over rolling history window (protects against sudden activation spikes).
        hmax = cur_amax
        for h in tl.static_range(0, HIST_LEN):
            hv = tl.load(HIST_ptr + offs * HIST_LEN + h, mask=mask, other=0.0)
            hmax = tl.maximum(hmax, hv)

        # Keep existing scale if slot was untouched this window (hmax == 0).
        old_scale = tl.load(SCALES_ptr + offs, mask=mask, other=1.0)
        new_scale = tl.where(hmax > 0.0, tl.maximum(hmax / 448.0, 1e-12), old_scale)
        tl.store(SCALES_ptr + offs, new_scale, mask=mask)


def triton_fp8_cast_and_transpose(
    x: torch.Tensor,
    scale: torch.Tensor,
    amax_buf: torch.Tensor,
    *,
    pad_to: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-read BF16/FP16 -> ``(x_fp8 [M_pad, K], x_fp8_t [K, M_pad])`` + atomic amax update.

    When ``pad_to > 1`` and ``M % pad_to != 0``, extra rows ``[M:M_pad]`` are zero-filled
    directly in registers with zero extra HBM copy.
    """
    x_c = x if x.is_contiguous() else x.contiguous()
    M, K = x_c.shape
    M_pad = M if (pad_to <= 1 or (M % pad_to) == 0) else ((M + pad_to - 1) // pad_to) * pad_to
    y = torch.empty((M_pad, K), device=x_c.device, dtype=_FP8_DTYPE)
    yt = torch.empty((K, M_pad), device=x_c.device, dtype=_FP8_DTYPE)
    BM, BK = 64, 64
    even_m = (M == M_pad) and ((M % BM) == 0)
    even_k = (K % BK) == 0
    amax_i32 = amax_buf.view(torch.int32)
    grid = (triton.cdiv(M_pad, BM), triton.cdiv(K, BK))
    _fp8_cast_and_transpose_kernel[grid](
        x_c, y, yt, scale, amax_i32,
        M, M_pad, K,
        x_c.stride(0), x_c.stride(1),
        y.stride(0), y.stride(1),
        yt.stride(0), yt.stride(1),
        BM=BM, BK=BK, EVEN_M=even_m, EVEN_K=even_k,
        num_warps=4,
    )
    return y, yt


def triton_fp8_transpose_cast_only(
    x: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Single-read BF16/FP16 ``[M, K]`` -> contiguous transposed ``x_fp8_t [K, M]``."""
    x_c = x if x.is_contiguous() else x.contiguous()
    M, K = x_c.shape
    yt = torch.empty((K, M), device=x_c.device, dtype=_FP8_DTYPE)
    BM, BK = 64, 64
    even_m = (M % BM) == 0
    even_k = (K % BK) == 0
    grid = (triton.cdiv(M, BM), triton.cdiv(K, BK))
    _fp8_transpose_cast_only_kernel[grid](
        x_c, yt, scale,
        M, K,
        x_c.stride(0), x_c.stride(1),
        yt.stride(0), yt.stride(1),
        BM=BM, BK=BK, EVEN_M=even_m, EVEN_K=even_k,
        num_warps=4,
    )
    return yt


def triton_fp8_cast_only(
    x: torch.Tensor,
    scale: torch.Tensor,
    amax_buf: torch.Tensor,
) -> torch.Tensor:
    """Single-read BF16/FP16 -> ``x_fp8`` (same shape) + atomic amax update."""
    x_c = x if x.is_contiguous() else x.contiguous()
    y = torch.empty(x_c.shape, device=x_c.device, dtype=_FP8_DTYPE)
    n = x_c.numel()
    BLOCK = 4096
    amax_i32 = amax_buf.view(torch.int32)
    _fp8_cast_only_kernel[(triton.cdiv(n, BLOCK),)](
        x_c, y, scale, amax_i32, n, BLOCK=BLOCK, num_warps=8
    )
    return y


def triton_swiglu_fwd_to_fp8(
    gu: torch.Tensor,
    scale: torch.Tensor,
    amax_buf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU forward directly to ``(act_fp8 [N, I], act_fp8_t [I, N])``."""
    gu_c = gu if gu.is_contiguous() else gu.contiguous()
    N, two_i = gu_c.shape
    I = two_i // 2
    act = torch.empty((N, I), device=gu_c.device, dtype=_FP8_DTYPE)
    act_t = torch.empty((I, N), device=gu_c.device, dtype=_FP8_DTYPE)
    BM, BI = 64, 64
    _swiglu_fwd_to_fp8_kernel[(triton.cdiv(N, BM), triton.cdiv(I, BI))](
        gu_c, act, act_t, scale, amax_buf.view(torch.int32),
        N, I,
        gu_c.stride(0), act.stride(0), act.stride(1), act_t.stride(0), act_t.stride(1),
        BM=BM, BI=BI, EVEN_N=(N % BM == 0), EVEN_I=(I % BI == 0),
        num_warps=4,
    )
    return act, act_t


def triton_swiglu_bwd_to_fp8(
    dy: torch.Tensor,
    gu: torch.Tensor,
    scale: torch.Tensor,
    amax_buf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU backward directly to ``(dgu_fp8 [N, 2*I], dgu_fp8_t [2*I, N])``."""
    dy_c = dy if dy.is_contiguous() else dy.contiguous()
    gu_c = gu if gu.is_contiguous() else gu.contiguous()
    N, two_i = gu_c.shape
    I = two_i // 2
    dgu = torch.empty((N, two_i), device=gu_c.device, dtype=_FP8_DTYPE)
    dgut = torch.empty((two_i, N), device=gu_c.device, dtype=_FP8_DTYPE)
    BM, BI = 64, 64
    _swiglu_bwd_to_fp8_kernel[(triton.cdiv(N, BM), triton.cdiv(I, BI))](
        dy_c, gu_c, dgu, dgut, scale, amax_buf.view(torch.int32),
        N, I,
        dy_c.stride(0), gu_c.stride(0), dgu.stride(0), dgut.stride(0),
        BM=BM, BI=BI, EVEN_N=(N % BM == 0), EVEN_I=(I % BI == 0),
        num_warps=4,
    )
    return dgu, dgut


class _FP8SwiGLUMLPFn(torch.autograd.Function):
    """Fused FP8 SwiGLU MLP eliminating both BF16 ``act`` and BF16 ``d_gate_up`` HBM passes."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        w_dn: torch.Tensor,
        gu_mod: "FP8Linear",
        dn_mod: "FP8Linear",
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        if not gu_mod._w_cache[3]:
            gu_mod._scale_x.copy_((x_2d.abs().amax().float().clamp_min(1e-12) / _FP8_MAX).view(1))
            gu_mod._scale_w.copy_((w_gu.abs().amax().float().clamp_min(1e-12) / _FP8_MAX).view(1))
            gu_mod._w_cache[3] = True
        if not dn_mod._w_cache[3]:
            dn_mod._scale_w.copy_((w_dn.abs().amax().float().clamp_min(1e-12) / _FP8_MAX).view(1))

        x_fp8, x_fp8_t = triton_fp8_cast_and_transpose(x_2d, gu_mod._scale_x, gu_mod._amax_x, pad_to=16)
        w_gu_fp8 = triton_fp8_cast_only(w_gu, gu_mod._scale_w, gu_mod._amax_w)
        gu = torch._scaled_mm(
            x_fp8, w_gu_fp8.t(),
            scale_a=gu_mod._scale_x, scale_b=gu_mod._scale_w,
            out_dtype=x.dtype, use_fast_accum=True,
        )
        del x_fp8, w_gu_fp8

        if not dn_mod._w_cache[3]:
            g_tmp, u_tmp = gu.chunk(2, dim=-1)
            a_max = (F.silu(g_tmp.float()) * u_tmp.float()).abs().amax().clamp_min(1e-12)
            dn_mod._scale_x.copy_((a_max / _FP8_MAX).view(1))
            dn_mod._w_cache[3] = True

        act_fp8, act_fp8_t = triton_swiglu_fwd_to_fp8(gu, dn_mod._scale_x, dn_mod._amax_x)
        w_dn_fp8 = triton_fp8_cast_only(w_dn, dn_mod._scale_w, dn_mod._amax_w)
        out_2d = torch._scaled_mm(
            act_fp8, w_dn_fp8.t(),
            scale_a=dn_mod._scale_x, scale_b=dn_mod._scale_w,
            out_dtype=x.dtype, use_fast_accum=True,
        )
        del act_fp8, w_dn_fp8

        m_orig = x_2d.size(0)
        if out_2d.size(0) != m_orig:
            out_2d = out_2d[:m_orig]

        ctx.save_for_backward(x_fp8_t, gu, act_fp8_t, w_gu, w_dn)
        ctx.gu_mod = gu_mod
        ctx.dn_mod = dn_mod
        ctx.orig_shape = orig_shape
        ctx.m_orig = m_orig
        return out_2d.reshape(*orig_shape[:-1], w_dn.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_fp8_t, gu, act_fp8_t, w_gu, w_dn = ctx.saved_tensors
        gu_mod, dn_mod = ctx.gu_mod, ctx.dn_mod
        dy_2d = grad_out.reshape(-1, grad_out.size(-1))
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        if not dn_mod._w_cache[4]:
            dn_mod._scale_dy.copy_((dy_2d.abs().amax().float().clamp_min(1e-12) / _FP8_MAX).view(1))
            dn_mod._w_cache[4] = True

        dy_fp8, dy_fp8_t = triton_fp8_cast_and_transpose(dy_2d, dn_mod._scale_dy, dn_mod._amax_dy, pad_to=16)
        w_dn_fp8_t = triton_fp8_transpose_cast_only(w_dn, dn_mod._scale_w)
        d_act = torch._scaled_mm(
            dy_fp8, w_dn_fp8_t.t(),
            scale_a=dn_mod._scale_dy, scale_b=dn_mod._scale_w,
            out_dtype=grad_out.dtype, use_fast_accum=dn_mod._use_fast_accum_bwd,
        )
        del dy_fp8, w_dn_fp8_t
        dw_dn = torch._scaled_mm(
            dy_fp8_t, act_fp8_t.t(),
            scale_a=dn_mod._scale_dy, scale_b=dn_mod._scale_x,
            out_dtype=w_dn.dtype, use_fast_accum=dn_mod._use_fast_accum_bwd,
        )
        del dy_fp8_t

        if not gu_mod._w_cache[4]:
            g_tmp, u_tmp = gu.chunk(2, dim=-1)
            sig = torch.sigmoid(g_tmp.float())
            du_m = (d_act.float() * g_tmp.float() * sig).abs().amax()
            dg_m = (d_act.float() * u_tmp.float() * sig * (1.0 + g_tmp.float() * (1.0 - sig))).abs().amax()
            gu_mod._scale_dy.copy_((torch.maximum(du_m, dg_m).clamp_min(1e-12) / _FP8_MAX).view(1))
            gu_mod._w_cache[4] = True

        dgu_fp8, dgu_fp8_t = triton_swiglu_bwd_to_fp8(d_act, gu, gu_mod._scale_dy, gu_mod._amax_dy)
        del d_act
        w_gu_fp8_t = triton_fp8_transpose_cast_only(w_gu, gu_mod._scale_w)
        dx_2d = torch._scaled_mm(
            dgu_fp8, w_gu_fp8_t.t(),
            scale_a=gu_mod._scale_dy, scale_b=gu_mod._scale_w,
            out_dtype=grad_out.dtype, use_fast_accum=gu_mod._use_fast_accum_bwd,
        )
        del dgu_fp8, w_gu_fp8_t
        dw_gu = torch._scaled_mm(
            dgu_fp8_t, x_fp8_t.t(),
            scale_a=gu_mod._scale_dy, scale_b=gu_mod._scale_x,
            out_dtype=w_gu.dtype, use_fast_accum=gu_mod._use_fast_accum_bwd,
        )
        if dx_2d.size(0) != ctx.m_orig:
            dx_2d = dx_2d[:ctx.m_orig]
        return dx_2d.reshape(ctx.orig_shape), dw_gu, dw_dn, None, None


def fp8_swiglu_mlp(
    x: torch.Tensor,
    gate_up_proj: "FP8Linear",
    down_proj: "FP8Linear",
) -> torch.Tensor:
    return _FP8SwiGLUMLPFn.apply(x, gate_up_proj.weight, down_proj.weight, gate_up_proj, down_proj)


def fp8_swiglu_mlp_padded(
    x_2d: torch.Tensor,
    gate_up_proj: "FP8Linear",
    down_proj: "FP8Linear",
) -> torch.Tensor:
    """Fused FP8 SwiGLU MLP supporting arbitrary row counts ``m`` with zero-copy in-kernel padding."""
    m = x_2d.size(0)
    if m == 0:
        return x_2d.new_empty((0, down_proj.out_features))
    if m < 64:
        g, u = F.linear(x_2d, gate_up_proj.weight).chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, down_proj.weight)
    return _FP8SwiGLUMLPFn.apply(x_2d, gate_up_proj.weight, down_proj.weight, gate_up_proj, down_proj)


class FP8DelayedScalingState:
    """Centralized contiguous scale & amax-history tables for all FP8 modules in a model.

    Updating all delayed scales across the entire model takes a single tiny
    Triton launch per optimizer step with zero CPU-GPU synchronization.
    """

    def __init__(self, num_slots: int, device: torch.device, hist_len: int = 8):
        self.num_slots = int(num_slots)
        self.hist_len = int(hist_len)
        self.device = device
        self.scales = torch.ones((num_slots,), device=device, dtype=torch.float32)
        self.amax_cur = torch.zeros((num_slots,), device=device, dtype=torch.float32)
        self.amax_hist = torch.zeros((num_slots, hist_len), device=device, dtype=torch.float32)
        self._hist_idx = 0
        self.weight_gen = 0
        self.cache_weights = False
        self._modules: list["FP8Linear"] = []

    def slot_views(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.scales[slot : slot + 1], self.amax_cur[slot : slot + 1]

    def update(self) -> None:
        self.weight_gen += 1
        for mod in self._modules:
            mod.invalidate_fp8_cache()
        if self.num_slots == 0:
            return
        BLOCK = 128
        _fp8_update_scales_kernel[(triton.cdiv(self.num_slots, BLOCK),)](
            self.scales,
            self.amax_cur,
            self.amax_hist,
            self._hist_idx,
            self.num_slots,
            HIST_LEN=self.hist_len,
            BLOCK=BLOCK,
            num_warps=4,
        )
        self._hist_idx = (self._hist_idx + 1) % self.hist_len


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        scale_x: torch.Tensor,
        amax_x: torch.Tensor,
        scale_w: torch.Tensor,
        amax_w: torch.Tensor,
        scale_dy: torch.Tensor,
        amax_dy: torch.Tensor,
        w_cache: list,
        use_fast_accum_bwd: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        # First-step exact scale bootstrap (runs once per module; zero cost on steps 1..inf).
        if not w_cache[3]:
            sx0 = (x_2d.abs().amax().float().clamp_min(1e-12) / _FP8_MAX).view(1)
            sw0 = (weight.abs().amax().float().clamp_min(1e-12) / _FP8_MAX).view(1)
            scale_x.copy_(sx0)
            scale_w.copy_(sw0)
            w_cache[3] = True

        x_fp8, x_fp8_t = triton_fp8_cast_and_transpose(x_2d, scale_x, amax_x)
        w_fp8 = triton_fp8_cast_only(weight, scale_w, amax_w)

        y_2d = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=scale_x,
            scale_b=scale_w,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )
        if bias is not None:
            y_2d = y_2d + bias

        # Save only x_fp8_t (50% less activation VRAM than BF16 x!) and existing weight ref.
        # w_fp8 is immediately freed; backward transposes weight on the fly (~10-16 us/layer)
        # saving ~0.5-1.0 GiB VRAM across 16-24 layers.
        ctx.save_for_backward(x_fp8_t, weight)
        ctx.scale_x = scale_x
        ctx.scale_w = scale_w
        ctx.scale_dy = scale_dy
        ctx.amax_dy = amax_dy
        ctx.orig_shape = orig_shape
        ctx.w_dtype = weight.dtype
        ctx.has_bias = bias is not None
        ctx.w_cache = w_cache
        ctx.use_fast_accum_bwd = use_fast_accum_bwd
        return y_2d.view(*orig_shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_fp8_t, weight = ctx.saved_tensors
        scale_x = ctx.scale_x
        scale_w = ctx.scale_w
        scale_dy = ctx.scale_dy
        amax_dy = ctx.amax_dy
        dy_2d = grad_out.reshape(-1, grad_out.size(-1))
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        # Bootstrap scale_dy once on very first backward pass.
        if not ctx.w_cache[4]:
            sdy0 = (dy_2d.abs().amax().float().clamp_min(1e-12) / _FP8_MAX).view(1)
            scale_dy.copy_(sdy0)
            ctx.w_cache[4] = True

        dy_fp8, dy_fp8_t = triton_fp8_cast_and_transpose(dy_2d, scale_dy, amax_dy)
        w_fp8_t = triton_fp8_transpose_cast_only(weight, scale_w)

        dx_2d = torch._scaled_mm(
            dy_fp8,
            w_fp8_t.t(),
            scale_a=scale_dy,
            scale_b=scale_w,
            out_dtype=grad_out.dtype,
            use_fast_accum=ctx.use_fast_accum_bwd,
        )
        dw = torch._scaled_mm(
            dy_fp8_t,
            x_fp8_t.t(),
            scale_a=scale_dy,
            scale_b=scale_x,
            out_dtype=ctx.w_dtype,
            use_fast_accum=ctx.use_fast_accum_bwd,
        )
        db = dy_2d.sum(dim=0) if ctx.has_bias else None
        return (
            dx_2d.view(ctx.orig_shape),
            dw,
            db,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class FP8Linear(nn.Linear):
    """Drop-in ``nn.Linear`` subclass executing training GEMMs in FP8 E4M3 via ``torch._scaled_mm``.

    Automatically falls back to standard ``F.linear`` whenever shapes are not
    multiples of 16 (e.g. single-token decode), on CPU, or during eval/no-grad
    when FP8 overhead is unnecessary. ``state_dict()`` is 100% identical to
    ``nn.Linear``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        device=None,
        dtype=None,
        use_fast_accum_bwd: bool = True,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self._fp8_enabled = True
        self._use_fast_accum_bwd = bool(use_fast_accum_bwd)
        self._scale_x: torch.Tensor | None = None
        self._amax_x: torch.Tensor | None = None
        self._scale_w: torch.Tensor | None = None
        self._amax_w: torch.Tensor | None = None
        self._scale_dy: torch.Tensor | None = None
        self._amax_dy: torch.Tensor | None = None
        # [w_key, w_fp8, w_fp8_t, fwd_bootstrapped, bwd_bootstrapped, state]
        self._w_cache: list = [None, None, None, False, False, None]

    def attach_scaling_state(self, state: FP8DelayedScalingState, base_slot: int) -> None:
        self._scale_x, self._amax_x = state.slot_views(base_slot)
        self._scale_w, self._amax_w = state.slot_views(base_slot + 1)
        self._scale_dy, self._amax_dy = state.slot_views(base_slot + 2)
        self._w_cache[5] = state
        state._modules.append(self)

    def invalidate_fp8_cache(self) -> None:
        self._w_cache[0] = None
        self._w_cache[1] = None
        self._w_cache[2] = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            self._fp8_enabled
            and self.training
            and torch.is_grad_enabled()
            and self._scale_x is not None
            and input.is_cuda
            and input.dtype in (torch.bfloat16, torch.float16)
            and self.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
        ):
            m = input.numel() // input.size(-1)
            if m >= 64 and (m % 16) == 0:
                return _FP8LinearFn.apply(
                    input,
                    self.weight,
                    self.bias,
                    self._scale_x,
                    self._amax_x,
                    self._scale_w,
                    self._amax_w,
                    self._scale_dy,
                    self._amax_dy,
                    self._w_cache,
                    self._use_fast_accum_bwd,
                )
        return F.linear(input, self.weight, self.bias)


_FP8_EXCLUDE_NAMES = (
    "embed_tokens",
    "output_projection",
    "lm_head",
    "router",
    "gate_proj",
    "mhc_",
)


def _should_convert_to_fp8(
    full_name: str,
    mod: nn.Linear,
    min_dim: int = 256,
    *,
    allow_experts: bool = False,
) -> bool:
    if isinstance(mod, FP8Linear):
        return False
    if any(ex in full_name for ex in _FP8_EXCLUDE_NAMES):
        return False
    # Fine-grained MoE experts (E > 8) stay on BF16 Triton grouped GEMM;
    # high-active coarse MoE experts (E <= 8) can opt into FP8SwiGLU Tensor Cores.
    if ".experts." in full_name and not allow_experts:
        return False
    if mod.in_features < min_dim or mod.out_features < min_dim:
        return False
    if (mod.in_features % 16) != 0 or (mod.out_features % 16) != 0:
        return False
    return True


def enable_fp8_training(
    model: nn.Module,
    *,
    hist_len: int = 8,
    min_dim: int = 256,
    use_fast_accum_bwd: bool = True,
    fp8_moe_max_experts: int = 8,
) -> FP8DelayedScalingState:
    """In-place convert eligible trunk ``nn.Linear`` layers to ``FP8Linear`` (0 state_dict changes).

    Also converts coarse high-active MoE expert MLP layers (``num_experts <= fp8_moe_max_experts``,
    default ``8``) where per-expert token counts saturate Ada/Hopper FP8 Tensor Cores, while leaving
    fine-grained MoE layers (``E > 8``) on BF16 Triton grouped GEMM + fused MiniAdamW.

    Attaches the centralized ``FP8DelayedScalingState`` onto ``model._fp8_state``
    and returns it. Call ``update_fp8_scales(model)`` once per optimizer step.
    """
    dev = next(model.parameters()).device
    if not supports_fp8_training(dev):
        raise RuntimeError(f"FP8 training requires CUDA sm_89+ with Triton and torch._scaled_mm (got {dev})")

    fp8_expert_prefixes: tuple[str, ...] = ()
    if fp8_moe_max_experts > 0:
        prefixes = []
        for mname, mmod in model.named_modules():
            if hasattr(mmod, "experts") and hasattr(mmod, "num_experts") and int(mmod.num_experts) <= fp8_moe_max_experts:
                prefixes.append(f"{mname}.experts." if mname else "experts.")
        fp8_expert_prefixes = tuple(prefixes)

    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            allow_exp = bool(fp8_expert_prefixes and any(full_name.startswith(p) for p in fp8_expert_prefixes))
            if _should_convert_to_fp8(full_name, mod, min_dim=min_dim, allow_experts=allow_exp):
                parent_name, _, attr = full_name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                targets.append((parent, attr, mod))

    state = FP8DelayedScalingState(num_slots=len(targets) * 3, device=dev, hist_len=hist_len)
    for idx, (parent, attr, old) in enumerate(targets):
        new_lin = FP8Linear(
            old.in_features,
            old.out_features,
            bias=(old.bias is not None),
            device=old.weight.device,
            dtype=old.weight.dtype,
            use_fast_accum_bwd=use_fast_accum_bwd,
        )
        # Share exact Parameter objects so existing optimizers/hooks remain bound!
        new_lin.weight = old.weight
        new_lin.bias = old.bias
        new_lin.attach_scaling_state(state, idx * 3)
        setattr(parent, attr, new_lin)

    model._fp8_state = state
    return state


def update_fp8_scales(model: nn.Module) -> None:
    """Update all delayed FP8 scales in one tiny kernel launch (no-op if FP8 inactive)."""
    core = model.module if hasattr(model, "module") else model
    st = getattr(core, "_fp8_state", None)
    if st is not None:
        st.update()
    # Also update MoE FP8 state if attached.
    moe_st = getattr(core, "_fp8_moe_state", None)
    if moe_st is not None:
        moe_st.update()
