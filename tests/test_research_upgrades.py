# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Unit tests for Gated Attention, Canon Layers, and Polar Express for Muon."""

from __future__ import annotations

import pytest
import torch

from neuratal.config import NeuratalConfig
from neuratal.kernels.canon import CanonLayer, _canon_ref, triton_canon
from neuratal.kernels.muon_fused import _POLAR_EXPRESS_COEFFS, triton_ns5_short_first
from neuratal.model.cache import KVCache
from neuratal.model.graph_decode import GraphDecodeError, GraphDecodeSession
from neuratal.model.model import NeuratalModel
from neuratal.training.optim import build_optimizer


def _small_cfg(**overrides) -> NeuratalConfig:
    base = dict(
        vocab_size=256,
        hidden_size=128,
        embedding_size=32,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        dtype="float32",
    )
    base.update(overrides)
    return NeuratalConfig(**base)


def test_config_defaults_backward_compat_and_validation():
    cfg = _small_cfg()
    assert cfg.gated_attention is None
    assert cfg.use_canon_layers is False
    assert cfg.canon_kernel_size == 4

    # Simulate loading an older config.json lacking the new keys
    old = cfg.to_dict()
    for k in ("gated_attention", "use_canon_layers", "canon_kernel_size"):
        old.pop(k)
    loaded = NeuratalConfig.from_dict(old)
    assert loaded.gated_attention is None
    assert loaded.use_canon_layers is False
    assert loaded.canon_kernel_size == 4

    with pytest.raises(ValueError, match="gated_attention"):
        _small_cfg(gated_attention="invalid")
    with pytest.raises(ValueError, match="canon_kernel_size"):
        _small_cfg(canon_kernel_size=1)


@pytest.mark.parametrize("mode", ["headwise", "elementwise"])
def test_gated_attention_math_and_graph_decode(mode: str):
    torch.manual_seed(0)
    cfg_base = _small_cfg()
    cfg_gate = _small_cfg(gated_attention=mode)
    m_base = NeuratalModel(cfg_base)
    m_gate = NeuratalModel(cfg_gate)
    n_base = sum(p.numel() for p in m_base.parameters())
    n_gate = sum(p.numel() for p in m_gate.parameters())
    expected_delta = cfg_gate.num_hidden_layers * cfg_gate.hidden_size * (
        cfg_gate.num_attention_heads if mode == "headwise" else cfg_gate.hidden_size
    )
    assert n_gate - n_base == expected_delta

    x = torch.randint(0, cfg_gate.vocab_size, (2, 16))
    out = m_gate(x).logits
    assert torch.isfinite(out).all()
    out.sum().backward()
    for layer in m_gate.layers:
        assert layer.attn.gate_proj.weight.grad is not None
        assert torch.isfinite(layer.attn.gate_proj.weight.grad).all()

    if torch.cuda.is_available():
        m_cuda = NeuratalModel(_small_cfg(gated_attention=mode, dtype="bfloat16")).cuda().to(torch.bfloat16).eval()
        prompt = torch.randint(0, 256, (1, 12), device="cuda")
        cache = KVCache(m_cuda.config)
        with torch.inference_mode():
            eager_p = m_cuda(prompt, past_key_values=cache).logits[:, -1, :].float()
            tok = eager_p.argmax(dim=-1, keepdim=True)
            eager_next = m_cuda(tok, past_key_values=cache).logits[:, -1, :].float()
        sess = GraphDecodeSession(m_cuda, prompt, max_new_tokens=4)
        graph_next = sess.step(tok).float()
        assert torch.allclose(graph_next, eager_next, atol=0.1, rtol=0.05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton Canon kernel test")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_canon_triton_fwd_bwd_parity(dtype: torch.dtype):
    torch.manual_seed(42)
    B, T, C, W = 2, 137, 96, 4
    x_ref = torch.randn(B, T, C, device="cuda", dtype=dtype, requires_grad=True)
    w_ref = torch.randn(C, W, device="cuda", dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = w_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(B, T, C, device="cuda", dtype=dtype)

    y_ref = _canon_ref(x_ref, w_ref)
    y_ref.backward(dy)
    y_tri = triton_canon(x_tri, w_tri)
    y_tri.backward(dy)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(y_tri, y_ref, atol=atol, rtol=rtol)
    assert torch.allclose(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    assert torch.allclose(w_tri.grad, w_ref.grad, atol=2e-3 if dtype == torch.float32 else 5e-2, rtol=rtol)


def test_canon_model_identity_cache_parity_and_muon_exclusion():
    torch.manual_seed(7)
    cfg_base = _small_cfg()
    cfg_canon = _small_cfg(use_canon_layers=True, canon_kernel_size=4)
    m_base = NeuratalModel(cfg_base).eval()
    m_canon = NeuratalModel(cfg_canon).eval()
    # Copy base weights into canon model; zero-init canon weights must yield exact identity at step 0.
    m_canon.load_state_dict(m_base.state_dict(), strict=False)
    x = torch.randint(0, cfg_canon.vocab_size, (2, 12))
    with torch.no_grad():
        assert torch.allclose(m_canon(x).logits, m_base(x).logits, atol=1e-5, rtol=1e-5)

    # Non-zero canon weights: verify gradients flow and cached decode == full uncached forward
    with torch.no_grad():
        for name, p in m_canon.named_parameters():
            if "canon_" in name:
                p.normal_(0.0, 0.05)

    # Verify Muon excludes all canon_ parameters
    opt = build_optimizer(m_canon, name="muon_pe", learning_rate=1e-3, muon_ns_steps=4)
    canon_ids = {id(p) for n, p in m_canon.named_parameters() if "canon_" in n}
    muon_ids = {id(p) for g in opt.param_groups if g.get("kind") == "muon" for p in g["params"]}
    assert canon_ids and not (canon_ids & muon_ids)

    m_canon.train()
    m_canon(x).logits.sum().backward()
    for name, p in m_canon.named_parameters():
        if "canon_" in name:
            assert p.grad is not None and p.grad.abs().sum() > 0

    m_canon.eval()
    x1 = torch.randint(0, cfg_canon.vocab_size, (1, 15))
    cache = KVCache(cfg_canon)
    with torch.no_grad():
        full_logits = m_canon(x1).logits
        p_logits = m_canon(x1[:, :9], past_key_values=cache).logits
        step_logits = [p_logits]
        for t in range(9, 15):
            step_logits.append(m_canon(x1[:, t : t + 1], past_key_values=cache).logits)
        cached_logits = torch.cat(step_logits, dim=1)
    assert torch.allclose(cached_logits, full_logits, atol=1e-4, rtol=1e-4)

    if torch.cuda.is_available():
        mc = m_canon.cuda()
        with pytest.raises(GraphDecodeError, match="use_canon_layers"):
            GraphDecodeSession(mc, torch.randint(0, 256, (1, 8), device="cuda"), max_new_tokens=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Polar Express bf16 test")
def test_polar_express_parity_and_orthogonality():
    torch.manual_seed(123)
    B, M, N = 2, 128, 256
    # Construct ill-conditioned matrices spanning singular values in [1e-2, 1.0]
    u, _ = torch.linalg.qr(torch.randn(B, M, M, device="cuda"))
    v, _ = torch.linalg.qr(torch.randn(B, N, M, device="cuda"))
    s = torch.logspace(-2, 0, M, device="cuda").unsqueeze(0).expand(B, M)
    X_fp32 = torch.bmm(u * s.unsqueeze(1), v.transpose(1, 2))
    X_bf = X_fp32.to(torch.bfloat16)

    # Pure FP32 reference for 5-step Polar Express
    X_ref = X_fp32 / (torch.linalg.vector_norm(X_fp32, dim=(1, 2), keepdim=True) * 1.01 + 1e-7)
    for a, b, c in _POLAR_EXPRESS_COEFFS:
        A = X_ref @ X_ref.transpose(1, 2)
        B_mat = a * torch.eye(M, device="cuda").unsqueeze(0) + b * A + c * (A @ A)
        X_ref = B_mat @ X_ref

    pe4 = triton_ns5_short_first(X_bf.clone(), steps=4, ortho_method="polar_express").float()
    pe5 = triton_ns5_short_first(X_bf.clone(), steps=5, ortho_method="polar_express").float()
    ns5 = triton_ns5_short_first(X_bf.clone(), steps=5, ortho_method="newton_schulz").float()

    assert torch.isfinite(pe4).all() and torch.isfinite(pe5).all()
    assert (pe5 - X_ref).abs().median() < 0.05

    eye = torch.eye(M, device="cuda").unsqueeze(0)
    err_pe5 = torch.linalg.matrix_norm(pe5 @ pe5.transpose(1, 2) - eye).mean().item()
    err_ns5 = torch.linalg.matrix_norm(ns5 @ ns5.transpose(1, 2) - eye).mean().item()
    assert err_pe5 < err_ns5, f"expected Polar Express 5-step ({err_pe5:.3f}) < NS5 ({err_ns5:.3f})"
