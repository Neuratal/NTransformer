# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Phase-2 dense baseline benchmark at the SAME settings as the MoE benchmark
(B=8, ga=1, ckpt=False, BF16, adamw_int8, T=512) for an apples-to-apples
MoE-vs-dense comparison on this hardware (RTX 4060 Laptop, 7.625 GiB VRAM).

Tests small first (75M -> 100M -> 150M -> 200M), stops if VRAM > 6.8 GiB.
Writes benchmarks/results/dense_phase2_<runid>.json.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from neuratal import NeuratalConfig, NeuratalModel, get_preset
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import TokenDataset
from neuratal.training.optim import build_optimizer

RESULTS_DIR = ROOT / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

V = 262_144
F = 64
SEQ_LEN = 512
BATCH_SIZE = 8
GRAD_ACCUM = 1
TOKENS_PER_STEP = BATCH_SIZE * SEQ_LEN * GRAD_ACCUM  # 4096
WARMUP_STEPS = 5
TIMED_STEPS = 50
RUNS = 3
VRAM_LIMIT_GIB = 6.8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1

# Dense configs to verify, smallest first.
DENSE_CONFIGS = {
    "dense_75m": dict(preset="75m", label="Dense 75M (preset)"),
    "dense_100m": dict(preset="100m", label="Dense 100M (preset)"),
    # Constructed 150M / 200M dense geometries (not in presets).
    "dense_150m": dict(
        hidden_size=896, num_hidden_layers=14, num_attention_heads=14,
        num_key_value_heads=2, intermediate_size=2432, embedding_size=F,
        max_position_embeddings=1024, label="Dense ~150M (constructed)",
    ),
    "dense_200m": dict(
        hidden_size=1024, num_hidden_layers=14, num_attention_heads=16,
        num_key_value_heads=2, intermediate_size=2816, embedding_size=F,
        max_position_embeddings=1024, label="Dense ~200M (constructed)",
    ),
}


class GPUSampler:
    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples = []
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used",
                     "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=1.0, text=True).strip()
                if out:
                    util, power, mem = out.splitlines()[0].split(",")
                    self.samples.append(
                        {"util": int(util.strip()), "power": float(power.strip()), "mem_mib": float(mem.strip())})
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def summary(self):
        if not self.samples:
            return None
        return {
            "gpu_util_pct": round(statistics.mean(s["util"] for s in self.samples), 1),
            "power_w": {
                "min": round(min(s["power"] for s in self.samples), 1),
                "med": round(statistics.median(s["power"] for s in self.samples), 1),
                "max": round(max(s["power"] for s in self.samples), 1),
            },
        }


def build_cfg(key):
    p = DENSE_CONFIGS[key]
    if "preset" in p:
        return get_preset(p["preset"]).config
    return NeuratalConfig(
        vocab_size=V, hidden_size=p["hidden_size"], num_hidden_layers=p["num_hidden_layers"],
        num_attention_heads=p["num_attention_heads"], num_key_value_heads=p["num_key_value_heads"],
        intermediate_size=p["intermediate_size"], embedding_size=p["embedding_size"],
        max_position_embeddings=p["max_position_embeddings"], gradient_checkpointing=False,
    )


def run_config(name, cfg, corpus_tokens):
    torch.manual_seed(42)
    with torch.device("meta"):
        m = NeuratalModel(cfg)
        n_params = sum(p.numel() for p in m.parameters())
    model = NeuratalModel(cfg).to(device="cuda", dtype=torch.bfloat16)
    opt = build_optimizer(model, name="adamw_int8", learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    op_w = model.output_projection.out_proj.weight
    emb_w = model.embed_tokens.embedding_weight

    ds = TokenDataset(corpus_tokens, SEQ_LEN)
    batches = []
    for i in range(16):
        items = [ds[(i * BATCH_SIZE + j) % len(ds)] for j in range(BATCH_SIZE)]
        ids_cpu = torch.stack([it["input_ids"] for it in items]).pin_memory()
        lbl_cpu = torch.stack([it["labels"] for it in items]).pin_memory()
        batches.append((ids_cpu, lbl_cpu))

    def run_one(timed):
        opt.zero_grad(set_to_none=True)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        step_ms, losses = [], []
        b_idx = 0
        for _ in range(TIMED_STEPS):
            ids_cpu, lbl_cpu = batches[b_idx % len(batches)]
            b_idx += 1
            ids = ids_cpu.to("cuda", non_blocking=True)
            lbl = lbl_cpu.to("cuda", non_blocking=True)
            if timed:
                ev_start.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, output_hidden_only=True, return_aux=False)
                h = out[0] if isinstance(out, (tuple, list)) else out
                l, n = chunked_linear_cross_entropy(h, lbl, op_w, emb_w, softcap=None)
                loss = l / n.clamp_min(1)
            if timed:
                ev_end.record()
            loss.backward()
            if timed:
                torch.cuda.synchronize()
                step_ms.append(ev_start.elapsed_time(ev_end))
            losses.append(float(loss.detach()))
        opt.step()
        return step_ms, losses

    for _ in range(WARMUP_STEPS):
        run_one(False)
    torch.cuda.synchronize()

    all_step_ms, all_losses = [], []
    peak_vram_gib = 0.0
    with GPUSampler() as sampler:
        for _ in range(RUNS):
            torch.cuda.reset_peak_memory_stats()
            step_ms, losses = run_one(True)
            torch.cuda.synchronize()
            all_step_ms.extend(step_ms)
            all_losses.extend(losses)
            peak_vram_gib = max(peak_vram_gib, torch.cuda.max_memory_allocated() / 2 ** 30)

    all_step_ms.sort()
    n = len(all_step_ms)
    med = statistics.median(all_step_ms) if n else 0
    toks_per_step_vals = [TOKENS_PER_STEP / (ms / 1000.0) for ms in all_step_ms]
    p50 = all_step_ms[int(n * 0.5)] if n else 0
    p99 = all_step_ms[int(n * 0.99)] if n else 0

    total_vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    return {
        "name": name,
        "label": DENSE_CONFIGS[name]["label"],
        "total_params": int(n_params),
        "batch_size": BATCH_SIZE,
        "seq_len": SEQ_LEN,
        "grad_accum": GRAD_ACCUM,
        "tokens_per_step": TOKENS_PER_STEP,
        "optimizer": "adamw_int8",
        "precision": "bfloat16",
        "gradient_checkpointing": False,
        "timed_steps": TIMED_STEPS,
        "runs": RUNS,
        "total_timed_steps": len(all_step_ms),
        "step_ms": {"min": round(min(all_step_ms), 2), "med": round(med, 2),
                    "max": round(max(all_step_ms), 2), "p50": round(p50, 2), "p99": round(p99, 2)},
        "tok_s": {"min": round(min(toks_per_step_vals), 1),
                  "med": round(TOKENS_PER_STEP / (med / 1000.0), 1),
                  "max": round(max(toks_per_step_vals), 1)},
        "peak_vram_allocated_gib": round(peak_vram_gib, 3),
        "gpu_total_vram_gib": round(total_vram, 3),
        "vram_limit_gib": VRAM_LIMIT_GIB,
        "within_vram_limit": peak_vram_gib <= VRAM_LIMIT_GIB,
        "safe": peak_vram_gib <= VRAM_LIMIT_GIB,
        "gpu": sampler.summary(),
        "loss": {"first": round(all_losses[0], 4), "last": round(all_losses[-1], 4),
                 "finite": all(x == x and abs(x) != float("inf") for x in all_losses),
                 "min": round(min(all_losses), 4), "max": round(max(all_losses), 4)},
    }


def main():
    hw = {"gpu_name": torch.cuda.get_device_name(0),
          "total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 3),
          "torch": torch.__version__, "cuda": torch.version.cuda}
    print("=== HARDWARE ===", json.dumps(hw), flush=True)
    corpus_cache = ROOT / "benchmarks" / ".cache" / "real_ntok_v03_corpus.pt"
    corpus_tokens = torch.load(corpus_cache, map_location="cpu", weights_only=True)["tokens"]
    print("=== REAL CORPUS (cached) ===", flush=True)

    results = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": hw,
        "protocol": {"batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "grad_accum": GRAD_ACCUM,
                     "tokens_per_step": TOKENS_PER_STEP, "optimizer": "adamw_int8",
                     "precision": "bfloat16", "gradient_checkpointing": False,
                     "timed_steps_per_run": TIMED_STEPS, "runs": RUNS,
                     "vram_limit_gib": VRAM_LIMIT_GIB},
        "configs": {},
    }
    order = ["dense_75m", "dense_100m", "dense_150m", "dense_200m"]
    for key in order:
        cfg = build_cfg(key)
        print(f"\n=== BENCHMARK {key} ===", flush=True)
        try:
            res = run_config(key, cfg, corpus_tokens)
            results["configs"][key] = res
            print(json.dumps({
                "name": res["name"], "total_params_M": round(res["total_params"] / 1e6, 1),
                "step_ms_med": res["step_ms"]["med"], "tok_s_med": res["tok_s"]["med"],
                "peak_vram_gib": res["peak_vram_allocated_gib"],
                "within_vram_limit": res["within_vram_limit"], "safe": res["safe"],
            }, indent=2), flush=True)
            if not res["safe"]:
                print(f"!!! {key} exceeded VRAM limit; stopping further dense configs.", flush=True)
                break
        except Exception as exc:  # noqa: BLE001
            print(f"!!! {key} FAILED: {exc}", flush=True)
            results["configs"][key] = {"error": str(exc)}
            break
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"dense_phase2_{run_id}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path}", flush=True)
    return results


if __name__ == "__main__":
    main()
