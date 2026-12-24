# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Regression tests for the single-launch multi-tensor gradient norm.

``fast_clip_grad_norm_`` used ``torch._foreach_norm``, which returns one norm
*per tensor* in the gradient's own dtype.  For bf16 gradients each sub-norm is
rounded to bf16 (8 significant bits) before the final reduction, so the total
norm carried an error of ~1e-3 relative.  ``kernels/grad_norm.py`` replaces it
with one Triton launch over a pointer table that accumulates in fp32.

These tests pin:
  * accuracy against an fp64 ground truth (the reason the module exists),
  * determinism (checkpoint resume must stay bit-exact),
  * the documented fallbacks (no Triton / CPU / non-contiguous / mixed dtypes),
  * that stale pointer tables are refreshed when the gradient buffers move.
"""

from __future__ import annotations

import pytest
import torch

from neuratal.kernels.grad_norm import fused_grad_norm_sq

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _fp64_norm(grads: list[torch.Tensor]) -> float:
    acc = torch.zeros((), dtype=torch.float64, device=grads[0].device)
    for g in grads:
        acc = acc + (g.double() ** 2).sum()
    return float(acc.sqrt().item())


@cuda_only
@pytest.mark.parametrize(
    "n_tensors,per_tensor,dtype",
    [
        (1, 1, torch.bfloat16),
        (1, 4096, torch.bfloat16),
        (37, 7, torch.bfloat16),
        (240, 4095, torch.bfloat16),      # 1 element past a BLOCK boundary
        (88, 200_000, torch.bfloat16),
        (120, 1000, torch.float32),
        (5, 65_537, torch.float16),
    ],
)
def test_matches_fp64_ground_truth(n_tensors, per_tensor, dtype):
    torch.manual_seed(0)
    grads = [torch.randn(per_tensor, device="cuda", dtype=dtype) * 0.01 for _ in range(n_tensors)]
    got = float(fused_grad_norm_sq(grads).sqrt().item())
    want = _fp64_norm(grads)
    assert abs(got - want) / want < 1e-5, (got, want)


@cuda_only
def test_more_accurate_than_foreach_norm_on_bf16():
    """The whole point: the old path loses ~3 decimal digits to bf16 rounding."""
    torch.manual_seed(1)
    grads = [torch.randn(50_000, device="cuda", dtype=torch.bfloat16) for _ in range(64)]
    want = _fp64_norm(grads)
    per_tensor = torch._foreach_norm(grads, 2.0)
    old = float(torch.linalg.vector_norm(torch.stack(per_tensor).float()).item())
    new = float(fused_grad_norm_sq(grads).sqrt().item())
    assert abs(new - want) / want < 1e-5
    assert abs(new - want) < abs(old - want)


@cuda_only
def test_deterministic_across_repeated_calls():
    torch.manual_seed(2)
    grads = [torch.randn(10_000, device="cuda", dtype=torch.bfloat16) for _ in range(50)]
    vals = {float(fused_grad_norm_sq(grads).item()) for _ in range(20)}
    assert len(vals) == 1, "norm must be bit-stable across calls"


@cuda_only
def test_refreshes_pointer_table_when_buffers_move():
    """A new gradient buffer of the same shape must be picked up, not aliased."""
    torch.manual_seed(3)
    shape = (1000,)
    a = [torch.randn(*shape, device="cuda", dtype=torch.bfloat16)]
    first = float(fused_grad_norm_sq(a).item())

    b = [torch.full(shape, 3.0, device="cuda", dtype=torch.bfloat16)]
    second = float(fused_grad_norm_sq(b).item())
    expected = float((b[0].double() ** 2).sum().item())

    assert first != pytest.approx(second)
    assert second == pytest.approx(expected, rel=1e-5)


@cuda_only
def test_mixed_dtypes_are_summed_together():
    torch.manual_seed(4)
    grads = [
        torch.randn(2048, device="cuda", dtype=torch.bfloat16),
        torch.randn(1024, device="cuda", dtype=torch.float32),
    ]
    got = float(fused_grad_norm_sq(grads).sqrt().item())
    assert abs(got - _fp64_norm(grads)) / _fp64_norm(grads) < 1e-5


@cuda_only
def test_empty_and_fallback_cases():
    assert float(fused_grad_norm_sq([]).item()) == 0.0
    # non-contiguous -> caller must fall back to torch
    t = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16).t()
    assert fused_grad_norm_sq([t]) is None
    # CPU tensors -> fallback
    assert fused_grad_norm_sq([torch.randn(8)]) is None
    # unsupported dtype -> fallback
    assert fused_grad_norm_sq([torch.randn(8, device="cuda", dtype=torch.float64)]) is None


@cuda_only
def test_fast_clip_grad_norm_matches_torch_reference():
    """End-to-end: the engine's clipping must agree with the previous algorithm."""
    from neuratal.training.engine import fast_clip_grad_norm_

    torch.manual_seed(5)
    grads = [torch.randn(4096, device="cuda", dtype=torch.bfloat16) * 4 for _ in range(30)]
    params = [torch.nn.Parameter(torch.zeros(4096, device="cuda", dtype=torch.bfloat16)) for _ in grads]
    for p, g in zip(params, grads):
        p.grad = g.clone()

    _, gn_fast = fast_clip_grad_norm_(params, 1.0, return_float=True, apply_scale=False)
    want = _fp64_norm(grads)
    assert abs(gn_fast - want) / want < 1e-5

    # clipping actually scales, and by the documented coefficient
    coef = 1.0 / (gn_fast + 1e-6)
    fast_clip_grad_norm_(params, 1.0, apply_scale=True)
    clipped = [p.grad for p in params]
    assert abs(_fp64_norm(clipped) - 1.0) < 1e-3
    for original, after in zip(grads, clipped):
        assert torch.allclose(after.float(), (original.float() * coef), rtol=2e-2, atol=2e-2)
