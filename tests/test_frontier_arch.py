# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Tests for NTransformer v2 frontier architecture modules."""

from __future__ import annotations

import torch

from neuratal import NeuratalConfig, NeuratalModel, generate, load_pretrained, save_pretrained
from neuratal.model.cache import HybridCache
from neuratal.model.gated_delta_net import GatedDeltaNetAttention, _wy_chunkwise_delta_rule
from neuratal.model.mhc import sinkhorn_knopp


def test_sinkhorn_knopp_doubly_stochastic():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 4, 4)
    P = sinkhorn_knopp(logits, iters=12)
    assert (P >= 0).all()
    assert torch.allclose(P.sum(dim=-1), torch.ones(2, 5, 4), atol=1e-4)
    assert torch.allclose(P.sum(dim=-2), torch.ones(2, 5, 4), atol=1e-4)


def test_mhc_16_layer_gradient_stability():
    torch.manual_seed(0)
    cfg = NeuratalConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=16,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        embedding_size=16, max_position_embeddings=64,
        num_residual_streams=4, mhc_sinkhorn_iters=10,
        qk_norm=True, use_value_residual=True, residual_init_scale=True,
    )
    model = NeuratalModel(cfg)
    ids = torch.randint(0, 256, (2, 16))
    logits = model(ids, use_cache=False).logits
    loss = logits.float().square().mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.norm().item() < 100.0, f"gradient explosion in {name}: {p.grad.norm().item()}"


def test_wy_chunkwise_gdn_matches_sequential_fwd_and_bwd(device):
    torch.manual_seed(7)
    B, T, H, d = 2, 95, 4, 24  # non-multiple of 64
    q = torch.nn.functional.normalize(torch.randn(B, T, H, d, device=device), dim=-1).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, d, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, H, d, device=device, requires_grad=True)
    alpha = torch.sigmoid(torch.randn(B, T, H, device=device)).detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H, device=device)).detach().requires_grad_(True)
    s0 = torch.randn(B, H, d, d, device=device, requires_grad=True)

    gdn = GatedDeltaNetAttention(NeuratalConfig(
        hidden_size=H * d, num_attention_heads=H, num_key_value_heads=H, attention_type="gated_delta"
    )).to(device)
    o_wy, s_wy = _wy_chunkwise_delta_rule(q, k, v, alpha, beta, s0, chunk_size=64)
    go, gs = torch.randn_like(o_wy), torch.randn_like(s_wy)
    ((o_wy * go).sum() + (s_wy * gs).sum()).backward()
    grads_wy = [t.grad.clone() for t in (q, k, v, alpha, beta, s0)]

    for t in (q, k, v, alpha, beta, s0):
        t.grad = None
    o_seq, s_seq = gdn._forward_sequential(q, k, v, alpha, beta, s0)
    ((o_seq * go).sum() + (s_seq * gs).sum()).backward()
    grads_seq = [t.grad.clone() for t in (q, k, v, alpha, beta, s0)]

    assert torch.allclose(o_wy, o_seq, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_wy, s_seq, atol=1e-4, rtol=1e-4)
    for gw, gs_t in zip(grads_wy, grads_seq):
        assert torch.allclose(gw, gs_t, atol=1e-4, rtol=1e-4)


def test_hybrid_value_res_softcap_cached_parity_and_roundtrip(tmp_path, device):
    torch.manual_seed(1)
    cfg = NeuratalConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        embedding_size=16, max_position_embeddings=64,
        attention_type="hybrid", hybrid_gdn_ratio=3,
        qk_norm=True, use_value_residual=True,
        attn_logit_softcap=25.0, final_logit_softcap=30.0,
        rope_scaling_type="yarn", rope_scaling_factor=2.0, rope_original_max_position_embeddings=32,
        num_mtp_heads=2,
    )
    model = NeuratalModel(cfg).to(device).eval()
    ids = torch.randint(0, 256, (1, 10), device=device)

    with torch.no_grad():
        ref = model(ids, use_cache=False).logits
        assert ref.abs().max().item() <= 30.0 + 1e-4
        cache = HybridCache(cfg)
        steps = [model(ids[:, t:t + 1], past_key_values=cache).logits for t in range(10)]
        stacked = torch.cat(steps, dim=1)
    assert torch.allclose(ref, stacked, atol=1e-4, rtol=1e-4)

    gen = generate(model, ids[:, :4], max_new_tokens=5)
    assert gen.shape == (1, 9)

    save_pretrained(model, tmp_path)
    loaded = load_pretrained(tmp_path, map_location=device).eval()
    with torch.no_grad():
        out_loaded = loaded(ids, use_cache=False).logits
    assert torch.allclose(ref, out_loaded, atol=1e-5)


def test_aux_free_sigmoid_moe_bias_balances_and_serializes(tmp_path):
    torch.manual_seed(2)
    cfg = NeuratalConfig(
        vocab_size=128, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        embedding_size=16, max_position_embeddings=32,
        num_experts=4, num_experts_per_token=1,
        router_type="sigmoid_topk", router_load_balancing="aux_free",
        router_bias_update_rate=0.05, shared_expert=True,
    )
    model = NeuratalModel(cfg).train()
    # Force heavy imbalance toward expert 0 initially
    with torch.no_grad():
        for layer in model.layers:
            layer.mlp.router.weight.zero_()
            layer.mlp.router.weight[0].fill_(2.0)

    ids = torch.randint(0, 128, (4, 16))
    for _ in range(25):
        h, st = model(ids, output_hidden_only=True, return_aux=True)
        assert float(st.aux_loss.item()) == 0.0  # auxiliary-loss-free!
        model.update_moe_biases()

    # Bias should have pushed expert 0 down and increased active experts
    assert model.layers[0].mlp.expert_bias[0].item() < 0.0
    assert int((st.counts > 0).sum().item()) > 1

    save_pretrained(model, tmp_path)
    loaded = load_pretrained(tmp_path)
    assert torch.allclose(loaded.layers[0].mlp.expert_bias, model.layers[0].mlp.expert_bias)
