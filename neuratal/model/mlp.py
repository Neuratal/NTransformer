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
from neuratal.kernels.swiglu import triton_swiglu


class SwiGLU(nn.Module):
    def __init__(self, config: NeuratalConfig, intermediate_size: int | None = None):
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
        self._slice_intermediate: int | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Any leading dims are allowed: the dense block uses [B, T, D] while
        # expert dispatch uses [tokens, D]. Both are the same row-wise math.
        if x.dim() < 2:
            raise ValueError(f"expected input with at least 2 dims, got {x.dim()}-D")
        I_s = self._slice_intermediate
        if I_s is not None and I_s < self.intermediate_size:
            I = self.intermediate_size
            w_gu = self.gate_up_proj.weight
            w_slice = torch.cat((w_gu[:I_s], w_gu[I : I + I_s]), dim=0)
            w_down = self.down_proj.weight[:, :I_s]
            return F.linear(triton_swiglu(F.linear(x, w_slice)), w_down)
        return self.down_proj(triton_swiglu(self.gate_up_proj(x)))

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}"
