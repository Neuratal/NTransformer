# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Standalone pretraining driver for NTransformer.

Wires the existing training engine (``neuratal.training.engine.train``) to a
small synthetic corpus so the full training loop — model, optimizer, LR
schedule, gradient accumulation, AMP, checkpointing and history logging — can
be executed end-to-end from a single command.

No real corpus is downloaded or used. ``SyntheticTokenDataset`` produces a
deterministic pseudo-random token stream over the full 262,144-token NTokenizer
vocabulary; this validates the plumbing, not model quality.

Example (50-step smoke test on CPU):

    python train_pretrain.py --steps 50 --device cpu --precision float32 \
        --out-dir checkpoints/pretrain_smoke

Example (CUDA, bf16):

    python train_pretrain.py --steps 50 --device cuda --precision bfloat16 \
        --out-dir checkpoints/pretrain_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# Allow running both as ``python train_pretrain.py`` from the project root and
# as an installed package entry point.
try:
    from neuratal import NeuratalConfig, NeuratalModel, get_preset
    from neuratal.training.data import SyntheticTokenDataset
    from neuratal.training.engine import TrainConfig, train
except ImportError:  # pragma: no cover - fallback for ad-hoc execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from neuratal import NeuratalConfig, NeuratalModel  # type: ignore[no-redef]
    from neuratal.training.data import SyntheticTokenDataset  # type: ignore[no-redef]
    from neuratal.training.engine import TrainConfig, train  # type: ignore[no-redef]

V = 262_144  # full NTokenizer v0.3-polished vocabulary


def build_model_config(
    *,
    hidden_size: int = 128,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    intermediate_size: int = 512,
    embedding_size: int = 16,
    max_position_embeddings: int = 512,
    vocab_size: int = V,
    frontier: bool = False,
    moe: bool = False,
    gradient_checkpointing: bool = False,
) -> NeuratalConfig:
    """Build a small, full-vocabulary pretrain config.

    Factorized tied embeddings (``embedding_size < hidden_size``) keep the
    embedding matrix cheap relative to the 262k vocab while still exercising
    the tied-output-projection code path.
    """
    extra: dict = {}
    if frontier:
        extra.update(
            qk_norm=True,
            use_value_residual=True,
            attn_logit_softcap=50.0,
            final_logit_softcap=30.0,
            residual_init_scale=True,
        )
    if moe:
        extra.update(
            num_experts=4,
            num_experts_per_token=2,
            expert_hidden_dim=intermediate_size,
            router_type="sigmoid_topk" if frontier else "topk",
            router_load_balancing="aux_free" if frontier else "aux_loss",
            shared_expert=frontier,
        )
    return NeuratalConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        intermediate_size=intermediate_size,
        embedding_size=embedding_size,
        max_position_embeddings=max_position_embeddings,
        attention_implementation="sdpa",
        attention_type="hybrid" if (frontier and num_hidden_layers >= 4) else "gqa",
        gradient_checkpointing=gradient_checkpointing,
        dtype="float32",
        **extra,
    )


def build_train_config(
    *,
    max_steps: int = 50,
    batch_size: int = 2,
    sequence_length: int = 64,
    learning_rate: float = 3e-4,
    warmup_steps: int = 5,
    precision: str = "float32",
    out_dir: str = "checkpoints/pretrain_smoke",
    seed: int = 1234,
    device: str = "cpu",
    optimizer: str = "adamw",
    elastic_training: bool = False,
    fp8: bool = False,
    step_in_backward: bool = False,
) -> TrainConfig:
    """Build a bounded training config for a smoke/pretrain run."""
    return TrainConfig(
        batch_size=batch_size,
        sequence_length=sequence_length,
        learning_rate=learning_rate,
        min_lr_ratio=0.1,
        warmup_steps=warmup_steps,
        weight_decay=0.1,
        grad_clip_norm=1.0,
        gradient_accumulation_steps=1,
        optimizer=optimizer,
        step_in_backward=step_in_backward,
        elastic_training=elastic_training,
        precision=precision,
        fp8=fp8,
        eval_every_steps=500,
        log_every_steps=10,
        checkpoint_every_steps=500,
        max_steps=max_steps,
        out_dir=out_dir,
        seed=seed,
        device=device,
        save_final_checkpoint=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a bounded NTransformer pretraining smoke/production step."
    )
    parser.add_argument("--steps", type=int, default=50, help="optimizer steps to run")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda | cpu (default: cuda if available, else cpu)",
    )
    parser.add_argument(
        "--precision",
        default="bfloat16" if torch.cuda.is_available() else "float32",
        help="float32 | bfloat16 | float16 (default: bfloat16 on CUDA, float32 on CPU)",
    )
    parser.add_argument(
        "--out-dir",
        default="checkpoints/pretrain_smoke",
        help="checkpoint / history output directory",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--intermediate-size", type=int, default=512)
    parser.add_argument("--embedding-size", type=int, default=16)
    parser.add_argument("--max-positions", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=V)
    parser.add_argument(
        "--optimizer",
        default="adamw",
        choices=["adamw", "adamw_int8", "adamw_mini", "muon", "muon_pe", "normuon", "sgd"],
    )
    parser.add_argument("--fp8", action="store_true", help="enable native sm_89+ FP8 E4M3 training")
    parser.add_argument("--step-in-backward", action="store_true", help="enable L2-hot in-backward updates + fused MoE dW+MiniAdamW")
    parser.add_argument("--frontier", action="store_true", help="enable frontier architecture features")
    parser.add_argument("--moe", action="store_true", help="enable Mixture-of-Experts FFN")
    parser.add_argument("--elastic", action="store_true", help="enable Matryoshka/elastic co-training")
    parser.add_argument("--grad-checkpointing", action="store_true", help="enable activation checkpointing")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> tuple[NeuratalModel, list[dict]]:
    args = parse_args(argv)

    model_cfg = build_model_config(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        intermediate_size=args.intermediate_size,
        embedding_size=args.embedding_size,
        max_position_embeddings=args.max_positions,
        vocab_size=args.vocab_size,
        frontier=args.frontier,
        moe=args.moe,
        gradient_checkpointing=args.grad_checkpointing,
    )
    model = NeuratalModel(model_cfg)

    train_cfg = build_train_config(
        max_steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        precision=args.precision,
        out_dir=args.out_dir,
        seed=args.seed,
        device=args.device,
        optimizer=args.optimizer,
        elastic_training=args.elastic,
        fp8=args.fp8,
        step_in_backward=args.step_in_backward,
    )

    num_sequences = max(4 * args.batch_size, 64)
    train_data = SyntheticTokenDataset(
        num_sequences=num_sequences,
        sequence_length=train_cfg.sequence_length,
        vocab_size=args.vocab_size,
        seed=args.seed,
    )

    print(
        "[train_pretrain] device={device} precision={precision} steps={steps} "
        "model={hidden}H/{layers}L/{heads}h vocab={V} seq={seqlen} bs={bs}".format(
            device=args.device,
            precision=args.precision,
            steps=args.steps,
            hidden=args.hidden_size,
            layers=args.layers,
            heads=args.heads,
            V=args.vocab_size,
            seqlen=train_cfg.sequence_length,
            bs=args.batch_size,
        ),
        flush=True,
    )

    model, history = train(model, train_data, None, train_cfg, max_steps=args.steps)

    print(
        "[train_pretrain] done: final_step={step} tokens_seen={tokens} out_dir={out}".format(
            step=history[-1]["step"],
            tokens=history[-1]["tokens_seen"],
            out=train_cfg.out_dir,
        ),
        flush=True,
    )
    return model, history


if __name__ == "__main__":
    main()
