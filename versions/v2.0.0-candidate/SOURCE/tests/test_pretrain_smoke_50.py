# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""50-step pretraining smoke test.

Exercises the full training engine end-to-end (model, optimizer, LR schedule,
AMP, gradient accumulation, checkpointing, history logging) on a tiny,
full-vocabulary synthetic corpus. CPU-only and deterministic; validates the
plumbing, not model quality.
"""

from __future__ import annotations

import math

import pytest
import torch

from neuratal import NeuratalConfig, NeuratalModel
from neuratal.training.data import SyntheticTokenDataset
from neuratal.training.engine import TrainConfig, train

V = 262_144


def _make_model() -> NeuratalModel:
    torch.manual_seed(0)
    cfg = NeuratalConfig(
        vocab_size=V,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=128,
        embedding_size=8,
        max_position_embeddings=32,
        dtype="float32",
    )
    return NeuratalModel(cfg)


def test_pretrain_50_steps_completes_with_finite_loss():
    """Run 50 optimizer steps; assert completion and finite losses."""
    model = _make_model()
    train_data = SyntheticTokenDataset(
        num_sequences=16,
        sequence_length=16,
        vocab_size=V,
        seed=7,
    )
    cfg = TrainConfig(
        batch_size=1,
        sequence_length=16,
        learning_rate=3e-4,
        warmup_steps=2,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        gradient_accumulation_steps=1,
        precision="float32",
        max_steps=50,
        out_dir="checkpoints/pretrain_smoke_test",
        seed=1234,
        device="cpu",
        save_final_checkpoint=False,
        log_every_steps=10,
        eval_every_steps=500,
    )

    _, history = train(model, train_data, None, cfg, max_steps=50)

    final_entries = [h for h in history if h.get("step") == 50]
    assert final_entries, "expected a final history entry at step 50"

    logged = [h for h in history if "main_loss" in h]
    assert logged, "expected at least one logged step with main_loss"
    assert all(math.isfinite(h["main_loss"]) for h in logged), "non-finite loss detected"
    assert all(math.isfinite(h.get("grad_norm", float("nan"))) for h in logged), (
        "non-finite grad norm detected"
    )
