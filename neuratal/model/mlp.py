# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""SwiGLU feed-forward network.

    MLP(x) = W_down @ ( SiLU(W_gate @ x) * (W_up @ x) )

Three bias-free matrices (LLaMA-style). No dropout inside the MLP — the block
applies ``hidden_dropout`` on the residual branch instead.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from neuratal.config import NeuratalConfig
from neuratal.kernels.canon import CanonLayer
from neuratal.kernels.fp8 import FP8Linear, fp8_swiglu_mlp
from neuratal.kernels.decode_gemv import (
    _HAS_TRITON,
    triton_bf16_gate_up_swiglu_gemv,
    triton_w8a16_gate_up_swiglu_gemv,
)
from neuratal.kernels.swiglu import triton_swiglu


class SwiGLU(nn.Module):
    def __init__(
        self,
        config: NeuratalConfig,
        intermediate_size: int | None = None,
        *,
        use_canon: bool | None = None,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else int(intermediate_size)
        )
        if self.intermediate_size < 1:
            raise ValueError(f"intermediate_size must be >= 1, got {self.intermediate_size}")
        # Fused gate+up projection: one GEMM instead of two; mathematically identical
        # (weight rows = cat([W_gate, W_up], dim=0)). Split after projection.
        self.gate_up_proj = nn.Linear(self.hidden_size, 2 * self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        enable_canon = config.use_canon_layers if use_canon is None else bool(use_canon)
        self.canon_d = (
            CanonLayer(2 * self.intermediate_size, kernel_size=config.canon_kernel_size)
            if enable_canon
            else None
        )
        self._slice_intermediate: int | None = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_key_values=None,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        # Any leading dims are allowed: the dense block uses [B, T, D] while
        # expert dispatch uses [tokens, D]. Both are the same row-wise math.
        if x.dim() < 2:
            raise ValueError(f"expected input with at least 2 dims, got {x.dim()}-D")
        I = self.intermediate_size
        I_s = self._slice_intermediate
        is_sliced = I_s is not None and I_s < I
        I_eff = I_s if is_sliced else I

        # Single-token (M=1) fused GEMV + SwiGLU fast path on CUDA (inference/decode)
        if (
            _HAS_TRITON
            and self.canon_d is None
            and x.is_cuda
            and not self.training
            and not torch.is_grad_enabled()
            and x.numel() == x.size(-1)
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            if hasattr(self.gate_up_proj, "weight_int8"):
                act = triton_w8a16_gate_up_swiglu_gemv(
                    x,
                    self.gate_up_proj.weight_int8,
                    self.gate_up_proj.weight_scale,
                    intermediate_eff=I_eff,
                    intermediate_full=I,
                )
                if is_sliced:
                    w_dn = self.down_proj.weight[:, :I_eff]
                    return F.linear(act, w_dn)
                return self.down_proj(act)
            if self.gate_up_proj.weight.dtype == x.dtype:
                act = triton_bf16_gate_up_swiglu_gemv(
                    x,
                    self.gate_up_proj.weight,
                    intermediate_eff=I_eff,
                    intermediate_full=I,
                )
                if is_sliced:
                    return F.linear(act, self.down_proj.weight[:, :I_eff])
                return self.down_proj(act)

        if is_sliced:
            # Zero-copy row slices eliminate torch.cat weight copies during elastic/speculative drafting.
            w_gu = self.gate_up_proj.weight
            gate = F.linear(x, w_gu[:I_eff])
            up = F.linear(x, w_gu[I : I + I_eff])
            if self.canon_d is not None:
                gu = torch.cat([gate, up], dim=-1)
                ck = (layer_idx, "canon_d") if (past_key_values is not None and layer_idx is not None) else None
                gu = self.canon_d(gu, past_key_values=past_key_values, cache_key=ck)
                gate, up = gu.chunk(2, dim=-1)
            return F.linear(F.silu(gate) * up, self.down_proj.weight[:, :I_eff])
        if (
            self.canon_d is None
            and self.training
            and torch.is_grad_enabled()
            and isinstance(self.gate_up_proj, FP8Linear)
            and isinstance(self.down_proj, FP8Linear)
            and self.gate_up_proj._fp8_enabled
            and self.down_proj._fp8_enabled
            and self.gate_up_proj._scale_x is not None
            and self.down_proj._scale_x is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and (self.hidden_size % 16 == 0)
            and (self.intermediate_size % 16 == 0)
            and (x.numel() // x.size(-1)) >= 64
            and ((x.numel() // x.size(-1)) % 16 == 0)
        ):
            return fp8_swiglu_mlp(x, self.gate_up_proj, self.down_proj)
        gu = self.gate_up_proj(x)
        if self.canon_d is not None:
            ck = (layer_idx, "canon_d") if (past_key_values is not None and layer_idx is not None) else None
            gu = self.canon_d(gu, past_key_values=past_key_values, cache_key=ck)
        return self.down_proj(triton_swiglu(gu))

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}"
