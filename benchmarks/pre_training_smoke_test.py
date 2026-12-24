# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""RTX 4060 Pre-Training Final Smoke Test Gate across all 5 MoE configs.

Verifies per config:
  1. Training stability & convergence (warmup+cosine LR, grad_accum>1, finite losses,
     healthy grad norms, zero NaN/Inf skipped steps, MoE active-expert & load-balance health).
  2. Held-out validation loss/PPL drop (step 0 vs final step).
  3. Checkpoint save/load exact logit parity + 2-step resume integrity.
  4. Post-training inference with kv_cache_quant="int8" + CUDA Graph decode
     (eager == graph greedy parity, tok/s, VRAM, and real NTokenizer v0.3 decode).
  5. Explicit PASS / FAIL gate verdict.

Usage:
    .venv/bin/python benchmarks/pre_training_smoke_test.py --out benchmarks/pre_training_smoke_report.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NTOK_ROOT = ROOT.parent / "NTokenizer"
if (NTOK_ROOT / "python").is_dir():
    sys.path.insert(0, str(NTOK_ROOT / "python"))

import torch

from benchmarks.benchmark_inference_suite import build_moe_280m_a28m, model_memory_mib
from benchmarks.benchmark_perf_suite import NTOK_ARTIFACT, build_moe_1b_a100m, load_real_ntok_corpus
from benchmarks.smoke_test_all_configs import (
    build_moe_220m_a22m,
    build_moe_370m_a37m,
    build_moe_500m_a50m,
)
from neuratal import (
    NeuratalConfig,
    NeuratalModel,
    generate,
    load_pretrained,
    parameter_breakdown_meta,
)
from neuratal.integration import NTokenizerAdapter
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import TokenDataset, collate, train_validation_split
from neuratal.training.engine import TrainConfig, train

PROMPT_TEXT = "The quick brown fox jumps over the lazy dog while"


def _cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def evaluate_val_loss(model: NeuratalModel, val_ds: TokenDataset, batch_size: int) -> tuple[float, float]:
    from torch.utils.data import DataLoader

    was_training = model.training
    model.eval()
    dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate, drop_last=True)
    op_w = model.output_projection.out_proj.weight if model.output_projection.out_proj is not None else None
    emb_w = model.embed_tokens.embedding_weight
    softcap = model.config.final_logit_softcap
    tot, cnt = 0.0, 0
    for batch in dl:
        ids = batch["input_ids"].to("cuda", non_blocking=True)
        labels = batch["labels"].to("cuda", non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(input_ids=ids, output_hidden_only=True, return_aux=False)
            l_sum, n_tok = chunked_linear_cross_entropy(hidden, labels, op_w, emb_w, softcap=softcap)
        tot += float(l_sum.item())
        cnt += int(n_tok.item())
    model.train(was_training)
    val_loss = tot / max(1, cnt)
    val_ppl = round(math.exp(min(val_loss, 20.0)), 2)
    return round(val_loss, 4), val_ppl


def run_config_gate(
    name: str,
    base_cfg: NeuratalConfig,
    corpus_tokens: torch.Tensor,
    tok: NTokenizerAdapter,
    *,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    steps: int,
    optimizer_name: str,
    learning_rate: float,
    grad_ckpt: bool,
) -> dict:
    _cleanup()
    d = base_cfg.to_dict()
    d["dtype"] = "bfloat16"
    d["gradient_checkpointing"] = grad_ckpt
    cfg = NeuratalConfig.from_dict(d)
    bd = parameter_breakdown_meta(cfg)

    full_ds = TokenDataset(corpus_tokens, seq_len)
    train_ds, val_ds = train_validation_split(full_ds, val_fraction=0.05)
    val_ds = TokenDataset(val_ds.data[: 24 * seq_len + 1], seq_len)

    warmup_steps = max(4, steps // 10)
    expected_tokens = steps * batch_size * seq_len * grad_accum

    print(
        f"\n================ [{name}] total={bd['total']/1e6:.1f}M active={bd['active_per_token']/1e6:.1f}M "
        f"({optimizer_name}, B={batch_size}, T={seq_len}, ga={grad_accum}, steps={steps}, ckpt={grad_ckpt}) ================",
        flush=True,
    )

    tmp_parent = ROOT / "benchmarks" / ".cache"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"gate_{name}_", dir=tmp_parent) as tmpdir:
        torch.manual_seed(1234)
        model = NeuratalModel(cfg).to("cuda")
        val_before, ppl_before = evaluate_val_loss(model, val_ds, batch_size)
        print(f"  [step 0] val_loss_before={val_before:.4f} (ppl={ppl_before})", flush=True)

        tcfg = TrainConfig(
            batch_size=batch_size,
            sequence_length=seq_len,
            learning_rate=learning_rate,
            min_lr_ratio=0.1,
            warmup_steps=warmup_steps,
            weight_decay=0.1,
            grad_clip_norm=1.0,
            gradient_accumulation_steps=grad_accum,
            optimizer=optimizer_name,
            precision="bfloat16",
            allow_tf32=True,
            eval_every_steps=steps + 1000,
            log_every_steps=1,
            checkpoint_every_steps=steps + 1000,
            save_final_checkpoint=True,
            max_steps=steps,
            out_dir=tmpdir,
            seed=1234,
            device="cuda",
        )

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model, history = train(model, train_ds, None, tcfg, max_steps=steps)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_train_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2)

        val_after, ppl_after = evaluate_val_loss(model, val_ds, batch_size)
        print(f"  [step {steps}] val_loss_after={val_after:.4f} (ppl={ppl_after}) | wall={wall_s:.2f}s | peak={peak_train_mib:.1f} MiB", flush=True)

        # Save test logits from trained model BEFORE freeing it (keeps 8 GiB VRAM safe for 1B)
        prompt_ids_list = tok.encode(PROMPT_TEXT)
        prompt_t = torch.tensor([prompt_ids_list], device="cuda")
        model.eval()
        with torch.inference_mode():
            orig_logits = model(prompt_t, use_cache=False, last_position_only=True).logits[:, -1, :].float().clone()

        del model
        _cleanup()

        # Reload checkpoint into fresh model instance -> verify exact logit parity
        ckpt_dir = Path(tmpdir) / "ckpt-final"
        model2 = load_pretrained(ckpt_dir, map_location="cuda")
        model2.eval()
        with torch.inference_mode():
            reloaded_logits = model2(prompt_t, use_cache=False, last_position_only=True).logits[:, -1, :].float()
            finite_logits = bool(torch.isfinite(reloaded_logits).all().item())
            max_abs_logit_diff = float((orig_logits - reloaded_logits).abs().max().item())
        del orig_logits, reloaded_logits

        # Resume 2 extra steps on reloaded checkpoint
        tcfg_res = TrainConfig(**{
            **tcfg.__dict__,
            "max_steps": steps + 2,
            "save_final_checkpoint": False,
            "eval_every_steps": steps + 1000,
            "log_every_steps": 1,
        })
        model2, hist_res = train(model2, train_ds, None, tcfg_res, max_steps=steps + 2, resume_from=str(ckpt_dir))
        res_entries = [h for h in hist_res if "main_loss" in h]
        res_skipped = sum(1 for h in hist_res if h.get("skipped"))
        res_final = [h for h in hist_res if h.get("final")]
        resume_ok = bool(
            res_entries
            and len(res_entries) == 2
            and res_skipped == 0
            and all(math.isfinite(h["main_loss"]) for h in res_entries)
            and res_final
            and res_final[-1]["step"] == steps + 2
        )

        # Post-training inference test with kv_cache_quant="int8" + CUDA Graph decode
        model2.eval()
        model2.config.kv_cache_quant = "int8"
        model2.config.gradient_checkpointing = False
        _cleanup()
        with torch.inference_mode():
            # Warmup
            _ = generate(model2, prompt_t, max_new_tokens=32)
            _ = generate(model2, prompt_t, max_new_tokens=32, experimental_cuda_graphs=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            t_e0 = time.perf_counter()
            out_eager = generate(model2, prompt_t, max_new_tokens=32)
            torch.cuda.synchronize()
            eager_ms = (time.perf_counter() - t_e0) * 1e3

            t_g0 = time.perf_counter()
            out_graph = generate(model2, prompt_t, max_new_tokens=32, experimental_cuda_graphs=True)
            torch.cuda.synchronize()
            graph_ms = (time.perf_counter() - t_g0) * 1e3

            peak_infer_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2)
            eager_vs_graph_match = bool(torch.equal(out_eager, out_graph))
            gen_ids = out_graph[0, len(prompt_ids_list):].tolist()
            gen_text = tok.decode(gen_ids)

        del model2
        _cleanup()

    # Extract metrics from training history
    train_entries = [h for h in history if "main_loss" in h]
    skipped = sum(1 for h in history if h.get("skipped"))
    final_rec = [h for h in history if h.get("final")][-1]
    tokens_seen = int(final_rec["tokens_seen"])

    def _entry_at(frac: float) -> dict:
        idx = min(len(train_entries) - 1, max(0, int(round((len(train_entries) - 1) * frac))))
        return train_entries[idx]

    q_entries = [_entry_at(f) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    loss_curve = [{"step": e["step"], "loss": round(e["main_loss"], 4)} for e in q_entries]
    gnorms = [e["grad_norm"] for e in train_entries if e.get("grad_norm") is not None]
    lrs = [e["lr"] for e in train_entries]
    peak_lr = max(lrs)
    peak_lr_step = train_entries[lrs.index(peak_lr)]["step"]

    active_exps = [e["active_experts"] for e in train_entries if "active_experts" in e]
    imbalances = [e["expert_load_imbalance"] for e in train_entries if "expert_load_imbalance" in e]
    dropped = sum(e.get("dropped_tokens", 0) for e in train_entries)

    checks = {
        "train_loss_dropped": train_entries[-1]["main_loss"] < train_entries[0]["main_loss"],
        "val_loss_dropped": val_after < val_before,
        "zero_nan_inf_steps": skipped == 0 and all(math.isfinite(e["main_loss"]) for e in train_entries),
        "healthy_grad_norms": bool(gnorms) and all(math.isfinite(g) and g < 100.0 for g in gnorms),
        "lr_warmup_and_decay_verified": (lrs[0] < peak_lr) and (lrs[-1] < peak_lr) and (abs(lrs[-1] - learning_rate * 0.1) < learning_rate * 0.05),
        "tokens_seen_exact": tokens_seen == expected_tokens,
        "moe_experts_healthy": bool(active_exps) and min(active_exps) >= cfg.num_experts // 2 and dropped == 0,
        "checkpoint_parity_exact": max_abs_logit_diff == 0.0 and finite_logits,
        "checkpoint_resume_ok": resume_ok,
        "int8_kv_graph_decode_parity": eager_vs_graph_match and len(gen_ids) == 32,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"

    print(
        f"  [VERDICT {verdict}] train_loss {loss_curve[0]['loss']}->{loss_curve[-1]['loss']} | "
        f"val_loss {val_before}->{val_after} | ckpt_diff={max_abs_logit_diff:.2e} | "
        f"resume={resume_ok} | int8kv_graph={round(32/(graph_ms/1e3),1)} tok/s (match={eager_vs_graph_match})",
        flush=True,
    )

    return {
        "verdict": verdict,
        "checks": checks,
        "parameter_breakdown": bd,
        "training_config": {
            "batch_size": batch_size,
            "sequence_length": seq_len,
            "grad_accum": grad_accum,
            "tokens_per_step": batch_size * seq_len * grad_accum,
            "steps": steps,
            "total_tokens": expected_tokens,
            "optimizer": optimizer_name,
            "learning_rate": learning_rate,
            "warmup_steps": warmup_steps,
            "min_lr_ratio": 0.1,
            "gradient_checkpointing": grad_ckpt,
            "precision": "bfloat16",
        },
        "training_metrics": {
            "wall_s": round(wall_s, 2),
            "ms_per_step": round(wall_s * 1000.0 / steps, 2),
            "tokens_per_sec": round(tokens_seen / wall_s, 1),
            "peak_vram_mib": peak_train_mib,
            "tokens_seen": tokens_seen,
            "skipped_nonfinite_steps": skipped,
            "loss_curve": loss_curve,
            "grad_norm_stats": {
                "min": round(min(gnorms), 3),
                "median": round(statistics.median(gnorms), 3),
                "max": round(max(gnorms), 3),
                "final": round(gnorms[-1], 3),
            },
            "lr_schedule": {
                "step_1_lr": round(lrs[0], 7),
                "peak_lr": round(peak_lr, 7),
                "peak_step": peak_lr_step,
                "final_lr": round(lrs[-1], 7),
            },
            "moe_health": {
                "num_experts": cfg.num_experts,
                "active_experts_min": min(active_exps),
                "active_experts_mean": round(sum(active_exps) / len(active_exps), 1),
                "active_experts_final": active_exps[-1],
                "imbalance_median": round(statistics.median(imbalances), 2),
                "imbalance_final": round(imbalances[-1], 2),
                "dropped_tokens": dropped,
                "final_aux_loss": train_entries[-1].get("aux_loss"),
                "final_router_z_loss": train_entries[-1].get("router_z_loss"),
            },
        },
        "validation": {
            "val_loss_before": val_before,
            "val_ppl_before": ppl_before,
            "val_loss_after": val_after,
            "val_ppl_after": ppl_after,
            "delta_val_loss": round(val_after - val_before, 4),
        },
        "checkpoint_and_resume": {
            "save_load_max_abs_logit_diff": max_abs_logit_diff,
            "resume_steps_completed": res_final[-1]["step"] if res_final else None,
            "resume_tokens_seen": res_final[-1]["tokens_seen"] if res_final else None,
            "resume_skipped_steps": res_skipped,
            "resume_ok": resume_ok,
        },
        "post_training_inference": {
            "kv_cache_quant": "int8",
            "prompt_text": PROMPT_TEXT,
            "prompt_tokens": len(prompt_ids_list),
            "generated_token_ids": gen_ids,
            "generated_text_preview": gen_text[:200],
            "finite_logits": finite_logits,
            "eager_vs_graph_match": eager_vs_graph_match,
            "eager_e2e_tok_s": round(32 / (eager_ms / 1000.0), 2),
            "graph_e2e_tok_s": round(32 / (graph_ms / 1000.0), 2),
            "peak_infer_vram_mib": peak_infer_mib,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args()

    corpus_tokens, corpus_meta = load_real_ntok_corpus()
    tok = NTokenizerAdapter(NTOK_ARTIFACT)

    plan = [
        ("moe_1b_a100m", build_moe_1b_a100m(), dict(batch_size=2, seq_len=512, grad_accum=4, steps=80, optimizer_name="adamw_int8", learning_rate=6e-4, grad_ckpt=True)),
        ("moe_500m_a50m", build_moe_500m_a50m(), dict(batch_size=2, seq_len=512, grad_accum=4, steps=100, optimizer_name="adamw_int8", learning_rate=6e-4, grad_ckpt=True)),
        ("moe_370m_a37m", build_moe_370m_a37m(), dict(batch_size=4, seq_len=512, grad_accum=2, steps=120, optimizer_name="adamw", learning_rate=8e-4, grad_ckpt=False)),
        ("moe_280m_a28m", build_moe_280m_a28m(), dict(batch_size=4, seq_len=512, grad_accum=2, steps=120, optimizer_name="muon", learning_rate=8e-4, grad_ckpt=False)),
        ("moe_220m_a22m", build_moe_220m_a22m(), dict(batch_size=4, seq_len=512, grad_accum=2, steps=120, optimizer_name="adamw", learning_rate=8e-4, grad_ckpt=False)),
    ]

    t_suite_start = time.perf_counter()
    results = {}
    for name, cfg, kw in plan:
        results[name] = run_config_gate(name, cfg, corpus_tokens, tok, **kw)
    total_wall_s = round(time.perf_counter() - t_suite_start, 2)

    all_pass = all(r["verdict"] == "PASS" for r in results.values())
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall_verdict": "PASS" if all_pass else "FAIL",
        "total_wall_s": total_wall_s,
        "corpus": corpus_meta,
        "configs": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n=== OVERALL GATE: {payload['overall_verdict']} | Total Wall: {total_wall_s}s | Saved -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
