# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Tests for custom Triton GPU kernels and PyTorch CPU fallbacks."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from neuratal.kernels.rmsnorm import triton_fused_add_rmsnorm, triton_rmsnorm
from neuratal.kernels.rope import _pytorch_rope_single, triton_apply_rope
from neuratal.kernels.swiglu import triton_swiglu
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy


@pytest.mark.parametrize("shape", [(2, 13, 64), (3, 37, 384), (1, 5, 768)])
def test_rmsnorm_forward_and_backward_parity(device, shape):
    torch.manual_seed(0)
    D = shape[-1]
    x = torch.randn(shape, device=device, dtype=torch.float32, requires_grad=True)
    w = torch.randn(D, device=device, dtype=torch.float32, requires_grad=True)
    y = triton_rmsnorm(x, w, eps=1e-5)
    g = torch.randn_like(y)
    y.backward(g)

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    y_ref = F.rms_norm(x_ref, (D,), w_ref, 1e-5)
    y_ref.backward(g)

    assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w.grad, w_ref.grad, atol=1e-4, rtol=1e-4)


def test_fused_add_rmsnorm_parity(device):
    torch.manual_seed(1)
    x = torch.randn(2, 17, 128, device=device, requires_grad=True)
    res = torch.randn(2, 17, 128, device=device, requires_grad=True)
    w = torch.randn(128, device=device, requires_grad=True)
    y, h = triton_fused_add_rmsnorm(x, res, w, eps=1e-5)
    gy, gh = torch.randn_like(y), torch.randn_like(h)
    ((y * gy).sum() + (h * gh).sum()).backward()

    x2 = x.detach().clone().requires_grad_(True)
    r2 = res.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    h2 = x2 + r2
    y2 = F.rms_norm(h2, (128,), w2, 1e-5)
    ((y2 * gy).sum() + (h2 * gh).sum()).backward()

    assert torch.allclose(h, h2, atol=1e-6)
    assert torch.allclose(y, y2, atol=1e-5)
    assert torch.allclose(x.grad, x2.grad, atol=1e-5)
    assert torch.allclose(res.grad, r2.grad, atol=1e-5)
    assert torch.allclose(w.grad, w2.grad, atol=1e-4)


@pytest.mark.parametrize("inter", [64, 300, 640])
def test_swiglu_forward_and_backward_parity(device, inter):
    torch.manual_seed(2)
    gu = torch.randn(3, 19, 2 * inter, device=device, requires_grad=True)
    y = triton_swiglu(gu)
    gy = torch.randn_like(y)
    y.backward(gy)

    gu_ref = gu.detach().clone().requires_grad_(True)
    g, u = gu_ref.chunk(2, dim=-1)
    y_ref = F.silu(g) * u
    y_ref.backward(gy)

    assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gu.grad, gu_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("rotary_dim", [32, 64])
def test_rope_forward_and_backward_parity(device, rotary_dim):
    torch.manual_seed(3)
    q = torch.randn(2, 15, 4, 64, device=device).transpose(1, 2).requires_grad_(True)
    k = torch.randn(2, 15, 2, 64, device=device).transpose(1, 2).requires_grad_(True)
    half = rotary_dim // 2
    angles = torch.randn(1, 1, 15, half, device=device)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)

    qr, kr = triton_apply_rope(q, k, cos, sin, rotary_dim)
    gq, gk = torch.randn_like(qr), torch.randn_like(kr)
    ((qr * gq).sum() + (kr * gk).sum()).backward()

    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    qr_ref = _pytorch_rope_single(q2, cos, sin, rotary_dim)
    kr_ref = _pytorch_rope_single(k2, cos, sin, rotary_dim)
    ((qr_ref * gq).sum() + (kr_ref * gk).sum()).backward()

    assert torch.allclose(qr, qr_ref, atol=1e-5)
    assert torch.allclose(kr, kr_ref, atol=1e-5)
    assert torch.allclose(q.grad, q2.grad, atol=1e-5)
    assert torch.allclose(k.grad, k2.grad, atol=1e-5)


@pytest.mark.parametrize("softcap,z_loss", [(None, 0.0), (30.0, 1e-4)])
def test_chunked_linear_ce_parity_softcap_and_zloss(device, softcap, z_loss):
    torch.manual_seed(4)
    h = torch.randn(2, 13, 48, device=device, requires_grad=True)
    op = torch.randn(16, 48, device=device, requires_grad=True)
    emb = torch.randn(513, 16, device=device, requires_grad=True)
    targets = torch.randint(0, 513, (2, 13), device=device)
    targets[0, :3] = -100

    loss_sum, n_tok = chunked_linear_cross_entropy(
        h, targets, op, emb, chunk_size=5, z_loss_coef=z_loss, softcap=softcap
    )
    (loss_sum / n_tok).backward()

    h_r = h.detach().clone().requires_grad_(True)
    op_r = op.detach().clone().requires_grad_(True)
    emb_r = emb.detach().clone().requires_grad_(True)
    logits = F.linear(F.linear(h_r.reshape(-1, 48), op_r), emb_r)
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    flat_t = targets.reshape(-1)
    ref_sum = F.cross_entropy(logits, flat_t, ignore_index=-100, reduction="sum")
    if z_loss > 0.0:
        valid = flat_t != -100
        ref_sum = ref_sum + z_loss * torch.logsumexp(logits[valid], dim=-1).pow(2).sum()
    (ref_sum / n_tok).backward()

    assert torch.allclose(loss_sum, ref_sum, atol=1e-4, rtol=1e-4)
    assert torch.allclose(h.grad, h_r.grad, atol=1e-5)
    assert torch.allclose(op.grad, op_r.grad, atol=1e-5)
    assert torch.allclose(emb.grad, emb_r.grad, atol=1e-5)
