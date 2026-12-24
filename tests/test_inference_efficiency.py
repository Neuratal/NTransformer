# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Tests for INT8 KV cache, W8A16 quantization, speculative decoding, and sampling options."""

from __future__ import annotations

import torch

from neuratal import (
    HybridCache,
    KVCache,
    NeuratalConfig,
    NeuratalModel,
    generate,
    generate_speculative,
    quantize_model_int8,
)


def test_int8_kv_cache_halves_memory_and_preserves_accuracy(device):
    torch.manual_seed(0)
    cfg = NeuratalConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        embedding_size=16, max_position_embeddings=64, dtype="bfloat16",
    )
    model = NeuratalModel(cfg).to(device).eval()
    ids = torch.randint(0, 256, (1, 16), device=device)

    c_bf16 = KVCache(cfg, quant="none")
    c_int8 = KVCache(cfg, quant="int8")
    with torch.no_grad():
        out_bf16 = model(ids, past_key_values=c_bf16).logits.float()
        out_int8 = model(ids, past_key_values=c_int8).logits.float()

    assert c_int8.memory_bytes() < c_bf16.memory_bytes() * 0.6
    cos = torch.nn.functional.cosine_similarity(out_bf16.view(-1), out_int8.view(-1), dim=0).item()
    assert cos > 0.995


def test_hybrid_int8_kv_cache_works(device):
    cfg = NeuratalConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        embedding_size=16, max_position_embeddings=32,
        attention_type="hybrid", kv_cache_quant="int8",
    )
    model = NeuratalModel(cfg).to(device).eval()
    ids = torch.randint(0, 128, (1, 8), device=device)
    cache = HybridCache(cfg)
    with torch.no_grad():
        out = model(ids, past_key_values=cache).logits
    assert torch.isfinite(out).all()
    assert cache.get_seq_length() == 8


def test_w8a16_int8_quantization_reduces_bytes_and_matches_logits(device):
    torch.manual_seed(1)
    cfg = NeuratalConfig(
        vocab_size=256, hidden_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=256,
        embedding_size=32, max_position_embeddings=64,
        dtype=("bfloat16" if device.type == "cuda" else "float32"),
    )
    model = NeuratalModel(cfg).to(device).eval()
    q_model = quantize_model_int8(model).eval()

    orig_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    q_bytes = (
        sum(p.numel() * p.element_size() for p in q_model.parameters())
        + sum(b.numel() * b.element_size() for b in q_model.buffers())
    )
    assert q_bytes < orig_bytes * 0.70

    ids = torch.randint(0, 256, (2, 17), device=device)
    with torch.no_grad():
        l1 = model(ids, use_cache=False).logits.float()
        l2 = q_model(ids, use_cache=False).logits.float()
    cos = torch.nn.functional.cosine_similarity(l1.view(-1), l2.view(-1), dim=0).item()
    assert cos > 0.998


def test_speculative_decoding_greedy_exact_and_sampling_valid(device):
    torch.manual_seed(2)
    for attn_type in ("gqa", "hybrid"):
        cfg = NeuratalConfig(
            vocab_size=256, hidden_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
            embedding_size=16, max_position_embeddings=64,
            attention_type=attn_type,
        )
        model = NeuratalModel(cfg).to(device).eval()
        prompt = torch.randint(0, 256, (1, 8), device=device)
        ref = generate(model, prompt, max_new_tokens=15)
        spec, stats = generate_speculative(
            model, prompt, max_new_tokens=15, draft_slice=0.5,
            num_speculative_tokens=4, return_stats=True,
        )
        assert torch.equal(ref, spec)
        assert stats["generated_tokens"] == 15

    gen = torch.Generator(device=device).manual_seed(123)
    out_samp = generate_speculative(
        model, prompt, max_new_tokens=10, draft_slice=0.5,
        do_sample=True, temperature=0.8, top_k=20, top_p=0.9, generator=gen,
    )
    assert out_samp.shape == (1, 18)


def test_top_p_min_p_and_repetition_penalty_sampling(device):
    torch.manual_seed(3)
    cfg = NeuratalConfig(
        vocab_size=128, hidden_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, intermediate_size=64,
        embedding_size=16, max_position_embeddings=32,
    )
    model = NeuratalModel(cfg).to(device).eval()
    prompt = torch.randint(0, 128, (1, 5), device=device)
    out = generate(
        model, prompt, max_new_tokens=6, do_sample=True,
        temperature=0.9, top_k=20, top_p=0.9, min_p=0.05, repetition_penalty=1.15,
    )
    assert out.shape == (1, 11)


def test_w8a16_prefill_and_decode_with_bias_parity(device):
    torch.manual_seed(7)
    from neuratal.model.quant import Int8Linear

    lin = torch.nn.Linear(128, 96, bias=True, device=device, dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32))
    qlin = Int8Linear.from_linear(lin)
    for m_rows in (1, 4, 17, 65):
        x = torch.randn(1, m_rows, 128, device=device, dtype=lin.weight.dtype)
        with torch.no_grad():
            y_ref = lin(x).float()
            y_q = qlin(x).float()
        cos = torch.nn.functional.cosine_similarity(y_ref.view(-1), y_q.view(-1), dim=0).item()
        assert cos > 0.999


def test_int8_kv_cache_eager_decode_parity(device):
    torch.manual_seed(8)
    cfg = NeuratalConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        embedding_size=16, max_position_embeddings=128,
        dtype=("bfloat16" if device.type == "cuda" else "float32"),
    )
    model = NeuratalModel(cfg).to(device).eval()
    prompt = torch.randint(0, 256, (1, 32), device=device)

    c_ref = KVCache(cfg, quant="none")
    c_i8 = KVCache(cfg, quant="int8")
    with torch.no_grad():
        l_ref = model(prompt, past_key_values=c_ref, last_position_only=True).logits.float()
        l_i8 = model(prompt, past_key_values=c_i8, last_position_only=True).logits.float()
        for t in range(4):
            tok = torch.tensor([[t + 10]], device=device)
            l_ref = model(tok, past_key_values=c_ref, last_position_only=True).logits.float()
            l_i8 = model(tok, past_key_values=c_i8, last_position_only=True).logits.float()
    cos = torch.nn.functional.cosine_similarity(l_ref.view(-1), l_i8.view(-1), dim=0).item()
    assert cos > 0.998


def test_moe_w8a16_prefill_and_decode_parity(device):
    torch.manual_seed(9)
    cfg = NeuratalConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        num_experts=6, num_experts_per_token=2, expert_hidden_dim=128,
        shared_expert=True, shared_expert_hidden_dim=64,
        router_type="sigmoid_topk", router_load_balancing="aux_free",
        embedding_size=16, max_position_embeddings=64,
        dtype=("bfloat16" if device.type == "cuda" else "float32"),
    )
    model = NeuratalModel(cfg).to(device).eval()
    q_model = quantize_model_int8(model).eval()
    prompt = torch.randint(0, 256, (1, 20), device=device)
    with torch.no_grad():
        ref = model(prompt, use_cache=False).logits.float()
        got = q_model(prompt, use_cache=False).logits.float()
    cos = torch.nn.functional.cosine_similarity(ref.view(-1), got.view(-1), dim=0).item()
    assert cos > 0.997
    out_q = generate(q_model, prompt, max_new_tokens=6)
    assert out_q.shape == (1, 26)


def test_gdn_single_token_decode_matches_full_forward(device):
    torch.manual_seed(10)
    cfg = NeuratalConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
        embedding_size=16, max_position_embeddings=64,
        attention_type="hybrid", hybrid_gdn_ratio=3,
        num_residual_streams=2, qk_norm=True, use_value_residual=True,
        attn_logit_softcap=50.0, final_logit_softcap=30.0,
        dtype=("bfloat16" if device.type == "cuda" else "float32"),
    )
    model = NeuratalModel(cfg).to(device).eval()
    seq = torch.randint(0, 256, (1, 10), device=device)
    with torch.no_grad():
        full_logits = model(seq, use_cache=False).logits[:, -1, :].float()
        cache = model(seq[:, :-1], use_cache=True).past_key_values
        step_logits = model(seq[:, -1:], past_key_values=cache, last_position_only=True).logits[:, -1, :].float()
    cos = torch.nn.functional.cosine_similarity(full_logits.view(-1), step_logits.view(-1), dim=0).item()
    assert cos > 0.999

