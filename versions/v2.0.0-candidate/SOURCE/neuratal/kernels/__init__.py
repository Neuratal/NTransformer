# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Custom Triton GPU kernels for NTransformer with clean PyTorch fallbacks."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU-only / no-triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def can_use_triton(tensor: torch.Tensor) -> bool:
    """Return True if Triton kernels can execute on ``tensor``."""
    return TRITON_AVAILABLE and tensor.is_cuda


from neuratal.kernels.rmsnorm import triton_fused_add_rmsnorm, triton_rmsnorm
from neuratal.kernels.rope import triton_apply_rope
from neuratal.kernels.swiglu import triton_swiglu
from neuratal.kernels.fused_linear_ce import triton_chunked_linear_cross_entropy

__all__ = [
    "TRITON_AVAILABLE",
    "can_use_triton",
    "triton_rmsnorm",
    "triton_fused_add_rmsnorm",
    "triton_swiglu",
    "triton_apply_rope",
    "triton_chunked_linear_cross_entropy",
]
