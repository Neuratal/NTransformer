# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Tests for Muon, Int8AdamW, WSD schedule, gradient checkpointing fix, and spike guard."""

from __future__ import annotations

import pytest
import torch

from neuratal import (
    Int8AdamW,
    MuonAdamW,
    NeuratalConfig,
    NeuratalModel,
    WarmupStableDecaySchedule,
)
from neuratal.training.checkpoint import resume_training_checkpoint, save_training_checkpoint
from neuratal.training.data import SyntheticTokenDataset, TokenDataset
from neuratal.training.engine import TrainConfig, train
from neuratal.training.optim import build_optimizer


@pytest.mark.parametrize("opt_name,opt_cls", [("muon", MuonAdamW), ("adamw_int8", Int8AdamW)])
def test_muon_and_int8_adamw_train_and_checkpoint_resume(tmp_path, opt_name, opt_cls):
    torch.manual_seed(0)
    cfg = NeuratalConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        embedding_size=16, max_position_embeddings=32,
        num_experts=4, num_experts_per_token=2,
    )
    model = NeuratalModel(cfg)
    opt = build_optimizer(model, name=opt_name, learning_rate=1e-3)
    assert isinstance(opt, opt_cls)

    pattern = torch.arange(16).repeat(8)
    ds = TokenDataset(pattern, sequence_length=16)
    tc = TrainConfig(
        batch_size=2, sequence_length=16, learning_rate=3e-3, warmup_steps=2,
        gradient_accumulation_steps=1, precision="float32",
        optimizer=opt_name, scheduler="wsd", wsd_decay_steps=2,
        eval_every_steps=999, log_every_steps=2, checkpoint_every_steps=4,
        max_steps=6, out_dir=str(tmp_path / opt_name), device="cpu",
    )
    trained, history = train(model, ds, None, tc)
    losses = [h["main_loss"] for h in history if "main_loss" in h]
    assert losses[-1] < losses[0]

    ckpt = tmp_path / opt_name / "ckpt-4"
    assert ckpt.is_dir()
    model2 = NeuratalModel(cfg)
    tc2 = TrainConfig(
        batch_size=2, sequence_length=16, learning_rate=3e-3, warmup_steps=2,
        gradient_accumulation_steps=1, precision="float32",
        optimizer=opt_name, scheduler="wsd", wsd_decay_steps=2,
        eval_every_steps=999, log_every_steps=1, checkpoint_every_steps=999,
        max_steps=6, out_dir=str(tmp_path / f"{opt_name}_res"), device="cpu",
    )
    _, hist2 = train(model2, ds, None, tc2, resume_from=str(ckpt))
    assert hist2[-1]["step"] == 6


def test_int8_adamw_memory_savings():
    cfg = NeuratalConfig(
        vocab_size=1024, hidden_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=256,
        embedding_size=32, max_position_embeddings=64,
    )
    m1 = NeuratalModel(cfg)
    o_fp32 = build_optimizer(m1, name="adamw")
    for p in m1.parameters():
        p.grad = torch.randn_like(p)
    o_fp32.step()
    bytes_fp32 = sum(
        v.numel() * v.element_size()
        for st in o_fp32.state.values()
        for v in st.values()
        if torch.is_tensor(v)
    )

    m2 = NeuratalModel(cfg)
    o_int8 = build_optimizer(m2, name="adamw_int8")
    for p in m2.parameters():
        p.grad = torch.randn_like(p)
    o_int8.step()
    bytes_int8 = sum(
        v.numel() * v.element_size()
        for st in o_int8.state.values()
        for v in st.values()
        if torch.is_tensor(v)
    )
    assert bytes_int8 < bytes_fp32 * 0.35


def test_wsd_schedule_contract():
    m = torch.nn.Linear(4, 4)
    opt = build_optimizer(m, learning_rate=1e-3)
    sched = WarmupStableDecaySchedule(opt, warmup_steps=2, total_steps=10, decay_steps=3, min_lr_ratio=0.1)
    assert sched.lr_at(0)[0] == pytest.approx(5e-4)
    assert sched.lr_at(2)[0] == pytest.approx(1e-3)
    assert sched.lr_at(6)[0] == pytest.approx(1e-3)  # stable plateau
    assert sched.lr_at(10)[0] == pytest.approx(1e-4)  # min_lr floor
    sd = sched.state_dict()
    sched2 = WarmupStableDecaySchedule(opt, warmup_steps=2, total_steps=10, decay_steps=3, min_lr_ratio=0.1)
    sched2.load_state_dict(sd)
    assert sched2.decay_steps == 3


def test_gradient_checkpointing_reduces_cuda_peak_memory(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    peaks = {}
    for ckpt in (False, True):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = NeuratalConfig(
            vocab_size=2048, hidden_size=256, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=768,
            embedding_size=32, max_position_embeddings=512,
            num_experts=4, num_experts_per_token=2,
            gradient_checkpointing=ckpt,
        )
        m = NeuratalModel(cfg).to("cuda")
        ds = SyntheticTokenDataset(4, 256, vocab_size=2048, seed=0)
        tc = TrainConfig(
            batch_size=2, sequence_length=256, learning_rate=1e-4, warmup_steps=1,
            gradient_accumulation_steps=1, precision="bfloat16",
            eval_every_steps=999, log_every_steps=999, checkpoint_every_steps=999,
            max_steps=2, out_dir=str(tmp_path / f"ckpt_{ckpt}"), device="cuda",
        )
        train(m, ds, None, tc)
        torch.cuda.synchronize()
        peaks[ckpt] = torch.cuda.max_memory_allocated()
        del m
        torch.cuda.empty_cache()
    assert peaks[True] < peaks[False]


def test_grad_spike_guard_skips_spike(monkeypatch, tmp_path):
    torch.manual_seed(0)
    cfg = NeuratalConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, intermediate_size=32,
        embedding_size=8, max_position_embeddings=32,
    )
    model = NeuratalModel(cfg)
    real_clip = torch.nn.utils.clip_grad_norm_
    calls = {"n": 0}

    def spiked_clip(params, max_norm):
        calls["n"] += 1
        real_val = real_clip(params, max_norm)
        if calls["n"] == 7:
            return torch.tensor(500.0)
        return real_val

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spiked_clip)
    ds = SyntheticTokenDataset(4, 8, vocab_size=64, seed=1)
    tc = TrainConfig(
        batch_size=1, sequence_length=8, learning_rate=1e-3, warmup_steps=1,
        gradient_accumulation_steps=1, precision="float32",
        grad_spike_threshold=5.0,
        eval_every_steps=99, log_every_steps=1, checkpoint_every_steps=99,
        max_steps=7, out_dir=str(tmp_path), device="cpu",
    )
    _, history = train(model, ds, None, tc)
    assert any(h.get("skipped") for h in history)
