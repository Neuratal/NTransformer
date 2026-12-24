# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Tests for Elastic / Matryoshka model slicing (Dense & MoE, 50B-A5B -> 25B-A2.5B)."""

from __future__ import annotations

import torch

from neuratal import (
    ElasticSliceSpec,
    NeuratalConfig,
    NeuratalModel,
    elastic_slice,
    get_frontier_preset,
    load_pretrained,
    save_pretrained,
    slice_model,
)
from neuratal.training.data import SyntheticTokenDataset
from neuratal.training.engine import TrainConfig, train


def test_meta_device_50b_a5b_slices_to_25b_a25b():
    p50 = get_frontier_preset("frontier-50b-a5b")
    assert 45e9 < p50.parameter_count < 55e9
    assert 4.5e9 < p50.active_parameter_count < 5.5e9

    with torch.device("meta"):
        m50 = NeuratalModel(p50.config)

    sub_half = slice_model(m50, ElasticSliceSpec.from_ratio(0.5, p50.config))
    bd_half = sub_half.parameter_breakdown()
    assert 22e9 < bd_half["total"] < 28e9
    assert 2.2e9 < bd_half["active_per_token"] < 3.0e9

    sub_exact = slice_model(
        m50,
        ElasticSliceSpec(num_experts=35, top_k=3, expert_hidden_dim=3328, shared_expert_hidden_dim=512),
    )
    bd_exact = sub_exact.parameter_breakdown()
    assert 21e9 < bd_exact["total"] < 26e9
    assert 2.3e9 < bd_exact["active_per_token"] < 2.8e9


def test_runtime_elastic_slice_matches_standalone_prefix_slice(tmp_path, device):
    for moe in (False, True):
        torch.manual_seed(0)
        cfg = NeuratalConfig(
            vocab_size=256, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
            embedding_size=16, max_position_embeddings=64,
            num_experts=(6 if moe else 0),
            num_experts_per_token=(2 if moe else 1),
            expert_hidden_dim=(96 if moe else None),
            shared_expert=moe,
            shared_expert_hidden_dim=(64 if moe else None),
            router_type=("sigmoid_topk" if moe else "topk"),
            router_load_balancing=("aux_free" if moe else "aux_loss"),
        )
        model = NeuratalModel(cfg).to(device).eval()
        ids = torch.randint(0, 256, (2, 12), device=device)
        spec = ElasticSliceSpec.from_ratio(0.5, cfg)

        with torch.no_grad():
            with elastic_slice(model, spec):
                out_rt = model(ids, use_cache=False).logits
            sub = slice_model(model, spec, importance="prefix").eval()
            out_st = sub(ids, use_cache=False).logits

        assert torch.allclose(out_rt, out_st, atol=1e-5)

        # Standalone sliced model must serialize and reload cleanly
        sub_dir = tmp_path / ("moe" if moe else "dense")
        save_pretrained(sub, sub_dir)
        reloaded = load_pretrained(sub_dir, map_location=device).eval()
        with torch.no_grad():
            assert torch.allclose(out_st, reloaded(ids, use_cache=False).logits, atol=1e-6)


def test_magnitude_and_activation_slicing_paths(device):
    torch.manual_seed(3)
    cfg = NeuratalConfig(
        vocab_size=128, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        embedding_size=16, max_position_embeddings=32,
        num_experts=4, num_experts_per_token=2, expert_hidden_dim=64,
    )
    model = NeuratalModel(cfg).to(device).eval()
    cal_ids = torch.randint(0, 128, (2, 16), device=device)

    sub_mag = slice_model(model, 0.5, importance="magnitude")
    sub_act = slice_model(model, 0.5, importance="activation", calibration_ids=cal_ids)
    assert sub_mag.config.num_experts == 2
    assert sub_act.config.num_experts == 2
    assert torch.isfinite(sub_mag(cal_ids, use_cache=False).logits).all()
    assert torch.isfinite(sub_act(cal_ids, use_cache=False).logits).all()


def test_elastic_cotraining_trains_full_and_submodel(tmp_path):
    torch.manual_seed(42)
    cfg = NeuratalConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        embedding_size=16, max_position_embeddings=32,
        num_experts=4, num_experts_per_token=2, expert_hidden_dim=64,
    )
    model = NeuratalModel(cfg)
    # Repeating 4-token cycle so both full & sliced models learn and memorize cleanly
    pattern = torch.tensor([0, 1, 2, 3]).repeat(32)
    from neuratal.training.data import TokenDataset
    ds = TokenDataset(pattern, sequence_length=16)

    tc = TrainConfig(
        batch_size=2, sequence_length=16, learning_rate=1e-2, warmup_steps=2,
        gradient_accumulation_steps=1, precision="float32",
        eval_every_steps=999, log_every_steps=10, checkpoint_every_steps=999,
        max_steps=40, out_dir=str(tmp_path), device="cpu",
        elastic_training=True, elastic_sub_configs=[0.5], elastic_distill_coef=0.1,
    )
    trained, history = train(model, ds, None, tc)
    assert history[-1]["step"] == 40
    sub = slice_model(trained, 0.5, importance="prefix").eval()
    sample = pattern[:16].unsqueeze(0)
    with torch.no_grad():
        logits_full = trained.eval()(sample[:, :-1], use_cache=False).logits
        loss_full = float(torch.nn.functional.cross_entropy(
            logits_full.reshape(-1, 64), sample[:, 1:].reshape(-1)
        ).item())
        logits_sub = sub(sample[:, :-1], use_cache=False).logits
        loss_sub = float(torch.nn.functional.cross_entropy(
            logits_sub.reshape(-1, 64), sample[:, 1:].reshape(-1)
        ).item())
    # Random init loss on V=64 is ln(64)=4.16; elastic co-trained slice should drop well below 2.0 and track full
    assert loss_sub < 2.0
    assert loss_sub <= loss_full + 0.5
