# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Regression tests for bugs found and fixed during the v2.2.2 hardening sprint."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from neuratal.config import NeuratalConfig
from neuratal.elastic import ElasticSliceSpec, slice_model
from neuratal.model.cache import HybridCache, KVCache
from neuratal.model.generation import generate
from neuratal.model.model import NeuratalModel
from neuratal.model.moe import MoEFFN
from neuratal.model.speculative import generate_speculative
from neuratal.training.data import SyntheticTokenDataset
from neuratal.training.engine import TrainConfig, train

_CUDA = torch.cuda.is_available()


def _tiny_gqa_cfg(**overrides) -> NeuratalConfig:
    base = dict(
        vocab_size=256,
        hidden_size=128,
        embedding_size=32,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        dtype="bfloat16" if _CUDA else "float32",
    )
    base.update(overrides)
    return NeuratalConfig(**base)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA for CUDA-graph decode")
def test_cuda_graph_generate_sampling_and_repetition_penalty():
    torch.manual_seed(0)
    cfg = _tiny_gqa_cfg(dtype="bfloat16")
    m = NeuratalModel(cfg).to(torch.bfloat16).cuda().eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 8), device="cuda")

    gen1 = torch.Generator(device="cuda").manual_seed(42)
    out_samp = generate(
        m, ids, max_new_tokens=6, do_sample=True, top_k=16, top_p=0.9,
        generator=gen1, experimental_cuda_graphs=True,
    )
    assert out_samp.shape == (1, 14)

    out_rep = generate(
        m, ids, max_new_tokens=6, do_sample=False, repetition_penalty=1.25,
        experimental_cuda_graphs=True,
    )
    out_rep_eager = generate(
        m, ids, max_new_tokens=6, do_sample=False, repetition_penalty=1.25,
        experimental_cuda_graphs=False,
    )
    assert out_rep.shape == (1, 14)
    assert torch.equal(out_rep, out_rep_eager)


def test_moe_with_canon_layers_cpu_and_cuda_parity():
    torch.manual_seed(7)
    cfg = _tiny_gqa_cfg(
        num_hidden_layers=2,
        num_experts=4,
        num_experts_per_token=2,
        expert_hidden_dim=128,
        shared_expert=True,
        shared_expert_hidden_dim=128,
        use_canon_layers=True,
        dtype="float32",
    )
    m_cpu = NeuratalModel(cfg)
    with torch.no_grad():
        for name, p in m_cpu.named_parameters():
            if "canon_" in name:
                p.normal_(0.0, 0.1)

    # Routed experts must NOT have canon_d (2-D unordered slices); shared_expert keeps it.
    for layer in m_cpu.layers:
        assert layer.mlp.shared_expert.canon_d is not None
        for exp in layer.mlp.experts:
            assert exp.canon_d is None

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    out_cpu = m_cpu(x).logits
    assert torch.isfinite(out_cpu).all()
    out_cpu.sum().backward()
    for name, p in m_cpu.named_parameters():
        if "canon_" in name:
            assert p.grad is not None and p.grad.abs().sum() > 0

    # Cached decode must match full uncached forward (tests shared_expert canon_d state).
    m_cpu.eval()
    x1 = torch.randint(0, cfg.vocab_size, (1, 10))
    cache = KVCache(cfg)
    with torch.no_grad():
        full_l = m_cpu(x1).logits
        p_l = m_cpu(x1[:, :6], past_key_values=cache).logits
        steps = [p_l] + [m_cpu(x1[:, t : t + 1], past_key_values=cache).logits for t in range(6, 10)]
        cat_l = torch.cat(steps, dim=1)
    assert torch.allclose(cat_l, full_l, atol=1e-4, rtol=1e-4)

    # Masked token positions (including shared_expert) must remain exact zero.
    moe = m_cpu.layers[0].mlp
    xm = torch.randn(2, 6, cfg.hidden_size)
    mask = torch.tensor([[True, True, False, True, False, True], [False, True, True, False, True, False]])
    ym, _ = moe(xm, token_mask=mask, compute_aux=False)
    assert (ym[~mask] == 0.0).all()

    if _CUDA:
        m_cu = copy.deepcopy(m_cpu).cuda().eval()
        with torch.no_grad():
            out_cu = m_cu(x.cuda()).logits.cpu()
            out_ref = m_cpu(x).logits
        assert torch.allclose(out_cu, out_ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_gqa_eval_with_grad_enabled_preserves_gradients():
    cfg = _tiny_gqa_cfg(dtype="bfloat16")
    m = NeuratalModel(cfg).to(torch.bfloat16).cuda().eval()
    cache = KVCache(cfg)
    with torch.no_grad():
        m(torch.randint(0, cfg.vocab_size, (1, 4), device="cuda"), past_key_values=cache)

    class _DummyRope(torch.nn.Module):
        rotary_dim = 32

        def _slice(self, p):
            return (
                torch.ones(1, 1, 1, 32, device="cuda"),
                torch.zeros(1, 1, 1, 32, device="cuda"),
            )

        def apply_rotary_pos_emb(self, q, k, c, s):
            return q, k

        def forward(self, q, k, p):
            return q, k

    m.layers[0].attn.rope = _DummyRope()
    x = torch.randn(1, 1, cfg.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = m.layers[0].attn(x, torch.tensor([4], device="cuda"), past_key_values=cache, layer_idx=0)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert m.layers[0].attn.qkv_proj.weight.grad is not None


def test_slice_model_preserves_all_canon_weights():
    cfg = _tiny_gqa_cfg(use_canon_layers=True, dtype="float32")
    m = NeuratalModel(cfg)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "canon_" in name:
                p.copy_(torch.linspace(0.1, 0.9, p.numel()).view_as(p))

    sub = slice_model(m, ElasticSliceSpec(intermediate_size=128), importance="prefix")
    assert torch.equal(sub.layers[0].canon_a.weight, m.layers[0].canon_a.weight)
    assert torch.equal(sub.layers[0].attn.canon_b.weight, m.layers[0].attn.canon_b.weight)
    assert torch.equal(sub.layers[0].canon_c.weight, m.layers[0].canon_c.weight)
    # Gate [:128] and Up [256:384] halves must match exactly
    expected_cd = torch.cat([
        m.layers[0].mlp.canon_d.weight[:128],
        m.layers[0].mlp.canon_d.weight[256:384],
    ], dim=0)
    assert torch.equal(sub.layers[0].mlp.canon_d.weight, expected_cd)


def test_hybrid_cache_validation_and_speculative_validation():
    cfg_h = _tiny_gqa_cfg(attention_type="hybrid", hybrid_gdn_ratio=1, num_hidden_layers=2, dtype="float32")
    hc = HybridCache(cfg_h)
    k = torch.randn(1, cfg_h.num_key_value_heads, 2, cfg_h.head_dim)
    # Layer 0 is gated_delta, layer 1 is gqa
    with pytest.raises(ValueError, match="not a 'gqa' layer"):
        hc.update(0, k, k)
    with pytest.raises(ValueError, match="out of range"):
        hc.update(5, k, k)
    with pytest.raises(ValueError, match="mismatch"):
        hc.update(1, k, k[:, :, :1, :])
    with pytest.raises(ValueError, match="kv_heads"):
        hc.update(1, k[:, :1, :, :], k[:, :1, :, :])

    m = NeuratalModel(_tiny_gqa_cfg(dtype="float32")).eval()
    ids = torch.randint(0, 256, (1, 4))
    with pytest.raises(ValueError, match="temperature"):
        generate_speculative(m, ids, max_new_tokens=2, do_sample=True, temperature=0.0)
    with pytest.raises(ValueError, match="top_k"):
        generate_speculative(m, ids, max_new_tokens=2, do_sample=True, top_k=0)
    with pytest.raises(ValueError, match="top_p"):
        generate_speculative(m, ids, max_new_tokens=2, do_sample=True, top_p=1.5)


def test_engine_records_wsd_scheduler_and_skips_empty_val(tmp_path: Path):
    cfg = _tiny_gqa_cfg(dtype="float32")
    m = NeuratalModel(cfg)
    ds = SyntheticTokenDataset(num_sequences=16, sequence_length=16, vocab_size=cfg.vocab_size, seed=0)
    val_ds = SyntheticTokenDataset(num_sequences=1, sequence_length=16, vocab_size=cfg.vocab_size, seed=9)
    tcfg = TrainConfig(
        batch_size=4,
        sequence_length=16,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        warmup_steps=1,
        scheduler="wsd",
        wsd_decay_steps=1,
        precision="float32",
        log_every_steps=1,
        eval_every_steps=2,
        checkpoint_every_steps=2,
        save_final_checkpoint=True,
        max_steps=3,
        out_dir=str(tmp_path / "wsd_run"),
        device="cpu",
    )
    _, hist = train(m, ds, val_ds, tcfg, max_steps=3)
    meta = json.loads((tmp_path / "wsd_run" / "ckpt-2" / "trainer_meta.json").read_text())
    meta_f = json.loads((tmp_path / "wsd_run" / "ckpt-final" / "trainer_meta.json").read_text())
    assert meta["scheduler"] == "wsd"
    assert meta_f["scheduler"] == "wsd"
    val_entries = [h for h in hist if "val_loss" in h]
    assert len(val_entries) == 1 and val_entries[0]["val_loss"] > 0.0
