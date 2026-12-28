# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Quota-aware auto-resuming pretraining driver for NTransformer.

Features:
- Sets ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` before CUDA init (when unset).
- Supports RTX 4060 MoE presets (``moe_1b_a100m``, ``moe_500m_a50m``, ``moe_370m_a37m``,
  ``moe_280m_a28m``, ``moe_220m_a22m``, ``dense_75m``) plus ``neuratal.presets`` names.
- Supports pre-tokenized binary memmap datasets (``--dataset-bin``) via
  :class:`neuratal.integration.tokenizer_optimized.MemmapTokenDataset` or synthetic tokens.
- Runs active training until ``--quota-seconds`` / ``--quota-hours`` expires (or
  ``SIGINT``/``SIGTERM`` arrives), finishes the active step cleanly, saves checkpoint +
  ``quota_state.json``, sends an ntfy notification, sleeps through cooldown, and
  automatically resumes from the saved checkpoint until ``--max-steps`` complete.
- Sends validation/cycle ntfy summaries (``step``, ``loss``, ``val_loss``, ``tok/s``,
  ``peak_vram_mib``, ``eta``). Use ``--dry-run-ntfy`` to record payloads locally.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import signal
import sys
import time
import urllib.error
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuratal import (  # noqa: E402
    NeuratalConfig,
    NeuratalModel,
    get_moe_preset,
    get_preset,
    load_pretrained,
)
from neuratal.integration.tokenizer_optimized import MemmapTokenDataset  # noqa: E402
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy  # noqa: E402
from neuratal.training.data import SyntheticTokenDataset, collate  # noqa: E402
from neuratal.training.engine import TrainConfig, train  # noqa: E402


# Default RTX 4060 (8 GiB VRAM) tuned hyperparameters incorporating P1/P2/micro-opt wins.
_CUSTOM_CONFIG_DEFAULTS: dict[str, dict[str, Any]] = {
    "moe_1b_a100m": {
        "batch_size": 8,
        "sequence_length": 512,
        "grad_accum": 1,
        "optimizer": "adamw_int8",
        "learning_rate": 6e-4,
        "grad_ckpt": False,
    },
    "moe_500m_a50m": {
        "batch_size": 8,
        "sequence_length": 512,
        "grad_accum": 1,
        "optimizer": "adamw_int8",
        "learning_rate": 6e-4,
        "grad_ckpt": False,
    },
    "moe_370m_a37m": {
        "batch_size": 8,
        "sequence_length": 512,
        "grad_accum": 1,
        "optimizer": "adamw_int8",
        "learning_rate": 8e-4,
        "grad_ckpt": False,
    },
    "moe_280m_a28m": {
        "batch_size": 8,
        "sequence_length": 512,
        "grad_accum": 1,
        "optimizer": "adamw_int8",
        "learning_rate": 8e-4,
        "grad_ckpt": False,
    },
    "moe_220m_a22m": {
        "batch_size": 8,
        "sequence_length": 512,
        "grad_accum": 1,
        "optimizer": "adamw_int8",
        "learning_rate": 8e-4,
        "grad_ckpt": False,
    },
    "dense_75m": {
        "batch_size": 8,
        "sequence_length": 512,
        "grad_accum": 1,
        "optimizer": "adamw_int8",
        "learning_rate": 6e-4,
        "grad_ckpt": False,
    },
}


def _build_named_config(
    name: str,
    *,
    grad_ckpt_override: Optional[bool] = None,
    num_checkpointed_layers: Optional[int] = None,
    checkpoint_ratio: Optional[float] = None,
    vocab_override: Optional[int] = None,
) -> tuple[NeuratalConfig, dict[str, Any]]:
    key = name.lower()
    defaults = dict(_CUSTOM_CONFIG_DEFAULTS.get(key, {
        "batch_size": 2,
        "sequence_length": 512,
        "grad_accum": 4,
        "optimizer": "adamw",
        "learning_rate": 3e-4,
        "grad_ckpt": False,
    }))

    if key == "moe_1b_a100m":
        cfg = NeuratalConfig(
            vocab_size=262_144,
            hidden_size=640,
            embedding_size=64,
            num_hidden_layers=14,
            num_attention_heads=10,
            num_key_value_heads=2,
            num_experts=36,
            num_experts_per_token=2,
            expert_hidden_dim=1024,
            shared_expert=True,
            shared_expert_hidden_dim=768,
            router_type="sigmoid_topk",
            router_load_balancing="aux_free",
            qk_norm=True,
            use_value_residual=True,
            max_position_embeddings=1024,
            gradient_checkpointing=True,
        )
    elif key == "moe_500m_a50m":
        cfg = NeuratalConfig(
            vocab_size=262_144,
            hidden_size=512,
            embedding_size=64,
            num_hidden_layers=10,
            num_attention_heads=8,
            num_key_value_heads=2,
            num_experts=36,
            num_experts_per_token=2,
            expert_hidden_dim=896,
            shared_expert=True,
            shared_expert_hidden_dim=640,
            router_type="sigmoid_topk",
            router_load_balancing="aux_free",
            qk_norm=True,
            use_value_residual=True,
            max_position_embeddings=1024,
        )
    elif key == "moe_370m_a37m":
        cfg = NeuratalConfig(
            vocab_size=262_144,
            hidden_size=384,
            embedding_size=64,
            num_hidden_layers=10,
            num_attention_heads=6,
            num_key_value_heads=2,
            num_experts=40,
            num_experts_per_token=2,
            expert_hidden_dim=768,
            shared_expert=False,
            router_type="sigmoid_topk",
            router_load_balancing="aux_free",
            qk_norm=True,
            use_value_residual=True,
            max_position_embeddings=1024,
        )
    elif key == "moe_280m_a28m":
        cfg = NeuratalConfig(
            vocab_size=262_144,
            hidden_size=384,
            embedding_size=32,
            num_hidden_layers=10,
            num_attention_heads=6,
            num_key_value_heads=2,
            num_experts=36,
            num_experts_per_token=2,
            expert_hidden_dim=640,
            shared_expert=True,
            shared_expert_hidden_dim=512,
            router_type="sigmoid_topk",
            router_load_balancing="aux_free",
            qk_norm=True,
            use_value_residual=True,
            max_position_embeddings=1024,
        )
    elif key == "moe_220m_a22m":
        cfg = NeuratalConfig(
            vocab_size=262_144,
            hidden_size=256,
            embedding_size=64,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=64,
            num_experts_per_token=2,
            expert_hidden_dim=512,
            shared_expert=False,
            router_type="sigmoid_topk",
            router_load_balancing="aux_free",
            qk_norm=True,
            use_value_residual=True,
            max_position_embeddings=1024,
        )
    elif key == "dense_75m":
        cfg = get_preset("75m").config
    elif key == "tiny_smoke":
        cfg = NeuratalConfig(
            vocab_size=vocab_override or 1024,
            hidden_size=64,
            embedding_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            max_position_embeddings=256,
        )
        defaults.update({"batch_size": 2, "sequence_length": 32, "grad_accum": 1, "optimizer": "adamw", "learning_rate": 3e-4, "grad_ckpt": False})
    else:
        try:
            cfg = get_preset(name).config
        except KeyError:
            cfg = get_moe_preset(name).config

    d = cfg.to_dict()
    if grad_ckpt_override is not None:
        d["gradient_checkpointing"] = grad_ckpt_override
        defaults["grad_ckpt"] = grad_ckpt_override
    else:
        # The per-preset config block may declare gradient_checkpointing=True (the
        # 1B MoE preset does, because it is the largest model that has to share a
        # 7.6 GiB laptop card).  This assignment is the training recipe's decision
        # and wins, but it must never *silently* discard the model definition.
        declared = bool(d.get("gradient_checkpointing", False))
        wanted = bool(defaults["grad_ckpt"])
        if declared and not wanted:
            warnings.warn(
                f"preset {key!r} declares gradient_checkpointing=True, but the preset's "
                f"training defaults set grad_ckpt=False; proceeding WITHOUT gradient "
                f"checkpointing (higher throughput, higher VRAM). Pass --grad-ckpt to enable it.",
                stacklevel=2,
            )
        d["gradient_checkpointing"] = wanted
    if num_checkpointed_layers is not None:
        d["num_checkpointed_layers"] = num_checkpointed_layers
        d["gradient_checkpointing"] = num_checkpointed_layers > 0
    if checkpoint_ratio is not None:
        d["checkpoint_ratio"] = checkpoint_ratio
        d["gradient_checkpointing"] = checkpoint_ratio > 0.0
    if vocab_override is not None:
        d["vocab_size"] = vocab_override
    return NeuratalConfig.from_dict(d), defaults


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} saat"
    if seconds >= 60:
        return f"{seconds / 60:.1f} dk"
    return f"{seconds:.1f} sn"


def resolve_ntfy_url(ntfy_url: Optional[str], ntfy_topic: Optional[str]) -> Optional[str]:
    if ntfy_url:
        return ntfy_url.strip()
    if ntfy_topic:
        topic = ntfy_topic.strip().lstrip("/")
        return f"https://ntfy.sh/{topic}"
    env_url = os.environ.get("NEURATAL_NTFY_URL", "").strip()
    return env_url or None


def send_ntfy(
    url: Optional[str],
    title: str,
    message: str,
    *,
    priority: str = "default",
    dry_run: bool = False,
    dry_run_log: Optional[Path] = None,
) -> dict[str, Any]:
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "url": url or "dry-run://ntfy",
        "title": title,
        "priority": priority,
        "message": message,
        "dry_run": bool(dry_run or not url),
    }
    if dry_run or not url:
        print(f"[ntfy:dry-run] {title} | {message}", flush=True)
        if dry_run_log is not None:
            dry_run_log.parent.mkdir(parents=True, exist_ok=True)
            with open(dry_run_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return payload

    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        method="POST",
        headers={
            "Title": title,
            "Priority": priority,
            "Content-Type": "text/plain; charset=utf-8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload["http_status"] = int(resp.status)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        payload["error"] = str(exc)
        print(f"[ntfy:warn] failed to notify {url}: {exc}", flush=True)
    return payload


@torch.no_grad()
def _compute_val_loss(model: NeuratalModel, val_ds, batch_size: int, device: str, precision: str) -> float:
    from torch.utils.data import DataLoader

    was_training = model.training
    model.eval()
    use_amp = precision in ("bfloat16", "float16") and torch.device(device).type == "cuda"
    amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
    dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate, drop_last=True)
    op_w = model.output_projection.out_proj.weight if model.output_projection.out_proj is not None else None
    emb_w = model.embed_tokens.embedding_weight
    softcap = model.config.final_logit_softcap
    tot, cnt = 0.0, 0
    for batch in dl:
        ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.autocast(device_type=torch.device(device).type, dtype=amp_dtype, enabled=use_amp):
            hidden = model(input_ids=ids, output_hidden_only=True, return_aux=False)
            l_sum, n_tok = chunked_linear_cross_entropy(hidden, labels, op_w, emb_w, softcap=softcap)
        tot += float(l_sum.item())
        cnt += int(n_tok.item())
    model.train(was_training)
    return round(tot / max(1, cnt), 4)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quota-aware auto-resuming NTransformer pretrainer")
    p.add_argument("--config", default="moe_220m_a22m", help="preset/MoE config name")
    p.add_argument("--checkpoint-dir", "--out-dir", dest="checkpoint_dir", default="checkpoints/quota_run")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--quota-seconds", type=float, default=None, help="active quota window before cooldown (overrides --quota-hours)")
    p.add_argument("--quota-hours", type=float, default=5.0, help="default 5.0 hours")
    p.add_argument("--cooldown-seconds", type=float, default=None, help="cooldown sleep duration (overrides --cooldown-hours)")
    p.add_argument("--cooldown-hours", type=float, default=72.0, help="default 72.0 hours (3 days)")
    p.add_argument("--ntfy-url", default=None, help="full ntfy URL (or NEURATAL_NTFY_URL env)")
    p.add_argument("--ntfy-topic", default=None, help="ntfy.sh topic name (maps to https://ntfy.sh/<topic>)")
    p.add_argument("--dry-run-ntfy", action="store_true", help="log ntfy payloads locally instead of sending HTTP POST")
    p.add_argument("--dataset-bin", default=None, help="optional pre-tokenized .bin memmap dataset path")
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--sequence-length", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument(
        "--optimizer",
        default=None,
        choices=["adamw", "adamw_int8", "adamw_mini", "muon", "muon_pe", "normuon", "sgd"],
    )
    p.add_argument("--fp8", action="store_true", help="enable native sm_89+ FP8 E4M3 training")
    p.add_argument("--step-in-backward", action="store_true", help="enable L2-hot in-backward updates + fused MoE dW+MiniAdamW")
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--eval-every-steps", type=int, default=50)
    p.add_argument("--log-every-steps", type=int, default=10)
    p.add_argument("--checkpoint-every-steps", type=int, default=200)
    p.add_argument("--precision", default=None, choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--grad-checkpointing", action="store_true", default=None)
    p.add_argument("--no-grad-checkpointing", action="store_false", dest="grad_checkpointing")
    p.add_argument("--num-checkpointed-layers", type=int, default=None)
    p.add_argument("--checkpoint-ratio", type=float, default=None)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args(argv)


def run_quota_aware_training(args: argparse.Namespace) -> dict[str, Any]:
    quota_s = float(args.quota_seconds) if args.quota_seconds is not None else float(args.quota_hours) * 3600.0
    cooldown_s = float(args.cooldown_seconds) if args.cooldown_seconds is not None else float(args.cooldown_hours) * 3600.0
    ckpt_root = Path(args.checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    state_path = ckpt_root / "quota_state.json"
    ntfy_log = ckpt_root / "ntfy_dry_run.jsonl"
    ntfy_url = resolve_ntfy_url(args.ntfy_url, args.ntfy_topic)

    precision = args.precision or ("bfloat16" if torch.device(args.device).type == "cuda" else "float32")
    model_cfg, defs = _build_named_config(
        args.config,
        grad_ckpt_override=args.grad_checkpointing,
        num_checkpointed_layers=args.num_checkpointed_layers,
        checkpoint_ratio=args.checkpoint_ratio,
        vocab_override=args.vocab_size,
    )
    d = model_cfg.to_dict()
    d["dtype"] = precision
    model_cfg = NeuratalConfig.from_dict(d)

    batch_size = args.batch_size or defs["batch_size"]
    seq_len = args.sequence_length or defs["sequence_length"]
    grad_accum = args.grad_accum or defs["grad_accum"]
    opt_name = args.optimizer or defs["optimizer"]
    lr = args.learning_rate or defs["learning_rate"]
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else max(1, min(100, args.max_steps // 10))
    tokens_per_step = batch_size * seq_len * grad_accum

    if args.dataset_bin:
        full_ds = MemmapTokenDataset(args.dataset_bin, sequence_length=seq_len)
        n_tot = len(full_ds)
        if n_tot >= max(20, batch_size * 4):
            n_val = max(batch_size, n_tot // 20)
            train_ds = torch.utils.data.Subset(full_ds, range(0, n_tot - n_val))
            val_ds = torch.utils.data.Subset(full_ds, range(n_tot - n_val, n_tot))
        else:
            train_ds = full_ds
            val_ds = full_ds
    else:
        num_seq = max(64, batch_size * grad_accum * 8)
        train_ds = SyntheticTokenDataset(
            num_sequences=num_seq,
            sequence_length=seq_len,
            vocab_size=model_cfg.vocab_size,
            seed=args.seed,
        )
        val_ds = SyntheticTokenDataset(
            num_sequences=max(batch_size * 2, 16),
            sequence_length=seq_len,
            vocab_size=model_cfg.vocab_size,
            seed=args.seed + 1,
        )

    # Discover existing checkpoint for auto-resume across restarts
    latest_ckpt = ckpt_root / "ckpt-final"
    resume_ckpt: Optional[Path] = latest_ckpt if (latest_ckpt / "trainer_state.pt").is_file() else None
    completed_steps = 0
    total_tokens_seen = 0
    if state_path.is_file():
        prev_state = json.loads(state_path.read_text())
        completed_steps = int(prev_state.get("completed_steps", 0))
        total_tokens_seen = int(prev_state.get("tokens_seen", 0))
        if prev_state.get("latest_checkpoint") and (Path(prev_state["latest_checkpoint"]) / "trainer_state.pt").is_file():
            resume_ckpt = Path(prev_state["latest_checkpoint"])

    stop_requested = False
    active_tcfg: Optional[TrainConfig] = None

    def _on_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        if active_tcfg is not None:
            active_tcfg.deadline_unix = 0.0
        print(f"\n[quota] signal {signum} received; saving cleanly at step boundary...", flush=True)

    prev_sigint = signal.signal(signal.SIGINT, _on_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)

    cycle = 0
    zero_step_cycles = 0
    cycle_logs: list[dict[str, Any]] = []
    sent_notifications: list[dict[str, Any]] = []

    try:
        while completed_steps < args.max_steps and not stop_requested:
            cycle += 1
            if resume_ckpt is not None:
                model = load_pretrained(resume_ckpt, map_location=args.device)
            else:
                torch.manual_seed(args.seed)
                model = NeuratalModel(model_cfg).to(args.device)

            tcfg = TrainConfig(
                batch_size=batch_size,
                sequence_length=seq_len,
                learning_rate=lr,
                min_lr_ratio=0.1,
                warmup_steps=warmup_steps,
                weight_decay=0.1,
                grad_clip_norm=1.0,
                gradient_accumulation_steps=grad_accum,
                optimizer=opt_name,
                step_in_backward=bool(getattr(args, "step_in_backward", False)),
                precision=precision,
                fp8=bool(getattr(args, "fp8", False)),
                allow_tf32=True,
                eval_every_steps=args.eval_every_steps,
                log_every_steps=1 if (args.max_steps <= 50 or quota_s < 60) else args.log_every_steps,
                checkpoint_every_steps=args.checkpoint_every_steps,
                deadline_unix=None,
                quota_active_seconds=quota_s if quota_s > 0 else None,
                save_final_checkpoint=True,
                max_steps=args.max_steps,
                out_dir=str(ckpt_root),
                seed=args.seed,
                device=args.device,
            )
            active_tcfg = tcfg

            if torch.device(args.device).type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model, history = train(
                model,
                train_ds,
                val_ds,
                tcfg,
                max_steps=args.max_steps,
                resume_from=str(resume_ckpt) if resume_ckpt is not None else None,
            )
            wall_s = time.perf_counter() - t0
            active_tcfg = None

            final_rec = next((h for h in reversed(history) if h.get("final")), {"step": completed_steps, "tokens_seen": total_tokens_seen})
            new_steps = int(final_rec["step"])
            new_tokens = int(final_rec["tokens_seen"])
            steps_this_cycle = max(0, new_steps - completed_steps)
            toks_this_cycle = max(0, new_tokens - total_tokens_seen)
            completed_steps = new_steps
            total_tokens_seen = new_tokens
            resume_ckpt = ckpt_root / "ckpt-final"
            if steps_this_cycle == 0 and not stop_requested:
                zero_step_cycles += 1
                if zero_step_cycles >= 3:
                    raise RuntimeError(
                        f"quota_seconds={quota_s} completed 0 optimizer steps for {zero_step_cycles} consecutive cycles; increase --quota-seconds"
                    )
            else:
                zero_step_cycles = 0

            loss_entries = [h["main_loss"] for h in history if "main_loss" in h]
            last_loss = loss_entries[-1] if loss_entries else None
            val_entries = [h["val_loss"] for h in history if "val_loss" in h]
            val_loss = val_entries[-1] if val_entries else _compute_val_loss(model, val_ds, batch_size, args.device, precision)
            peak_vram_mib = (
                round(torch.cuda.max_memory_allocated() / 2**20, 2)
                if torch.device(args.device).type == "cuda"
                else 0.0
            )
            tok_s = round(toks_this_cycle / max(wall_s, 1e-6), 1)
            rem_steps = max(0, args.max_steps - completed_steps)
            eta_s = round((rem_steps * tokens_per_step) / max(tok_s, 1.0), 1) if tok_s > 0 else 0.0

            summary_msg = (
                f"config={args.config} step={completed_steps}/{args.max_steps} "
                f"loss={last_loss} val_loss={val_loss} tok/s={tok_s} "
                f"peak_vram_mib={peak_vram_mib} eta={_format_duration(eta_s)}"
            )
            sent_notifications.append(
                send_ntfy(
                    ntfy_url,
                    f"NTransformer Eval/Cycle {cycle} ({args.config})",
                    summary_msg,
                    dry_run=args.dry_run_ntfy,
                    dry_run_log=ntfy_log,
                )
            )

            cycle_logs.append({
                "cycle": cycle,
                "steps_this_cycle": steps_this_cycle,
                "completed_steps": completed_steps,
                "tokens_seen": total_tokens_seen,
                "wall_s": round(wall_s, 3),
                "tok_s": tok_s,
                "last_loss": last_loss,
                "val_loss": val_loss,
                "peak_vram_mib": peak_vram_mib,
                "eta_s": eta_s,
            })

            state_payload = {
                "config": args.config,
                "max_steps": args.max_steps,
                "completed_steps": completed_steps,
                "tokens_seen": total_tokens_seen,
                "latest_checkpoint": str(resume_ckpt),
                "cycles_completed": cycle,
                "status": "completed" if completed_steps >= args.max_steps else ("interrupted" if stop_requested else "paused_cooldown"),
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "cycles": cycle_logs,
            }
            state_path.write_text(json.dumps(state_payload, indent=2))

            del model
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()

            if completed_steps >= args.max_steps:
                sent_notifications.append(
                    send_ntfy(
                        ntfy_url,
                        f"NTransformer Training Complete ({args.config})",
                        f"Tamamlandı: {completed_steps}/{args.max_steps} step ({total_tokens_seen:,} token). Final val_loss={val_loss}.",
                        priority="high",
                        dry_run=args.dry_run_ntfy,
                        dry_run_log=ntfy_log,
                    )
                )
                break

            if stop_requested:
                break

            pause_msg = f"Quota bitti, {_format_duration(cooldown_s)} bekliyor, {completed_steps}/{args.max_steps} step tamamlandı"
            sent_notifications.append(
                send_ntfy(
                    ntfy_url,
                    f"NTransformer Quota Paused ({args.config})",
                    pause_msg,
                    priority="high",
                    dry_run=args.dry_run_ntfy,
                    dry_run_log=ntfy_log,
                )
            )
            # Interruptible cooldown sleep
            sleep_end = time.monotonic() + cooldown_s
            while not stop_requested and time.monotonic() < sleep_end:
                time.sleep(min(0.25, max(0.0, sleep_end - time.monotonic())))

    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    final_state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    final_state["notifications_count"] = len(sent_notifications)
    state_path.write_text(json.dumps(final_state, indent=2))
    return final_state


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    return run_quota_aware_training(args)


if __name__ == "__main__":
    main()
