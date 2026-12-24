# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Phase 1 Reassessment Benchmark: 50 timed steps x 3 independent runs across all 6 configs.

Measures min/median/max throughput, p50/p95/p99 latency, peak VRAM (<= 6.8 GiB),
peak host RAM (<= 13.0 GiB), CUDA allocator retries, non-finite step counts,
Memmap vs online tokenization overhead, and eager-vs-graph decode & numeric parity.
"""

from __future__ import annotations

import os

if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import gc
import json
import math
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NTOK_ROOT = ROOT.parent / "NTokenizer"
if (NTOK_ROOT / "python").is_dir():
    sys.path.insert(0, str(NTOK_ROOT / "python"))

import numpy as np
import torch

from benchmarks.benchmark_perf_suite import NTOK_ARTIFACT, load_real_ntok_corpus
from neuratal import NeuratalConfig, NeuratalModel, parameter_breakdown_meta
from neuratal.model.generation import generate
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import MemmapTokenDataset, TokenDataset, collate
from neuratal.training.engine import (
    _FastTokenBatchIterator,
    _ORIG_CLIP_GRAD_NORM,
    _hybrid_pcore_affinity,
    _tf32_context,
    _training_gc_context,
    fast_clip_grad_norm_,
)
from neuratal.training.optim import Int8AdamW, WarmupCosineSchedule, build_optimizer
from train_quota_aware import _build_named_config

VRAM_LIMIT_MIB = 6.8 * 1024.0   # 6963.2 MiB
RAM_LIMIT_MIB = 13.0 * 1024.0   # 13312.0 MiB


def _vmhwm_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def _rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


class _PowerSampler:
    def __init__(self, interval_ms: int = 150):
        self.interval_ms = interval_ms
        self._powers: list[float] = []
        self._temps: list[float] = []
        self._clocks: list[float] = []
        self._proc = None
        self._thread = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,temperature.gpu,clocks.gr",
                "--format=csv,noheader,nounits",
                "-lms",
                str(self.interval_ms),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 3:
                continue
            try:
                self._powers.append(float(parts[0]))
                self._temps.append(float(parts[1]))
                self._clocks.append(float(parts[2]))
            except ValueError:
                pass

    def stop_summary(self) -> dict:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1)
        return {
            "power_w_mean": round(statistics.fmean(self._powers), 2) if self._powers else None,
            "power_w_max": round(max(self._powers), 2) if self._powers else None,
            "temp_c_max": round(max(self._temps), 1) if self._temps else None,
            "clock_mhz_mean": round(statistics.fmean(self._clocks), 0) if self._clocks else None,
        }


def _cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(float(s[idx]), 2)


def run_single(
    name: str,
    corpus_tokens: torch.Tensor,
    *,
    run_idx: int,
    batch_size: int = 8,
    grad_accum: int = 1,
    grad_ckpt: bool = False,
    steps: int = 50,
    warmup_steps: int = 5,
    seq_len: int = 512,
) -> dict:
    _cleanup()
    base_cfg, defs = _build_named_config(name)
    d = base_cfg.to_dict()
    d["dtype"] = "bfloat16"
    d["gradient_checkpointing"] = grad_ckpt
    cfg = NeuratalConfig.from_dict(d)
    bd = parameter_breakdown_meta(cfg)
    opt_name = defs["optimizer"]
    lr = defs["learning_rate"]

    seed = 1234 + run_idx * 17
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = NeuratalModel(cfg).to("cuda")
    optimizer = build_optimizer(model, opt_name, learning_rate=lr, weight_decay=0.1)
    scheduler = WarmupCosineSchedule(
        optimizer, warmup_steps=max(2, steps // 10), total_steps=steps + warmup_steps, min_lr_ratio=0.1
    )

    ds = TokenDataset(corpus_tokens, seq_len)
    base_it = _FastTokenBatchIterator(ds, batch_size, shuffle=True, pin_memory=True)

    op_w = model.output_projection.out_proj.weight if model.output_projection.out_proj is not None else None
    emb_w = model.embed_tokens.embedding_weight
    softcap = cfg.final_logit_softcap
    tokens_per_step = batch_size * seq_len * grad_accum

    step_ms: list[float] = []
    losses: list[float] = []
    nan_inf = 0
    skipped = 0
    sampler = _PowerSampler(150)
    sampler.start()

    defer_clip = isinstance(optimizer, Int8AdamW) and (torch.nn.utils.clip_grad_norm_ is _ORIG_CLIP_GRAD_NORM)

    with _tf32_context(True), _hybrid_pcore_affinity(True), _training_gc_context(True):
        for s in range(1, warmup_steps + steps + 1):
            if s == warmup_steps + 1:
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss_t = torch.zeros((), device="cuda")
            for _ in range(grad_accum):
                b = next(base_it)
                ids = b["input_ids"].to("cuda", non_blocking=True)
                labels = b["labels"].to("cuda", non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden, moe_stats = model(input_ids=ids, output_hidden_only=True, return_aux=True)
                    tl, nt = chunked_linear_cross_entropy(hidden, labels, op_w, emb_w, softcap=softcap)
                    loss = tl / nt.clamp_min(1)
                    if moe_stats is not None:
                        if moe_stats.aux_loss is not None:
                            loss = loss + moe_stats.aux_loss
                        if moe_stats.z_loss is not None:
                            loss = loss + moe_stats.z_loss
                step_loss_t = step_loss_t + loss.detach() / grad_accum
                (loss / grad_accum).backward()

            _, gn = fast_clip_grad_norm_(
                model.parameters(), 1.0, return_float=True, apply_scale=not defer_clip
            )
            if math.isfinite(gn):
                if defer_clip:
                    cs = (1.0 / (gn + 1e-6)) if gn > 1.0 else 1.0
                    optimizer.step(grad_scale=min(1.0, cs))
                else:
                    optimizer.step()
                scheduler.step()
            else:
                nan_inf += 1
                skipped += 1
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1e3
            lv = float(step_loss_t.item())
            if not math.isfinite(lv):
                nan_inf += 1
            if s > warmup_steps:
                step_ms.append(dt_ms)
                losses.append(lv)

    gpu_tele = sampler.stop_summary()
    mstats = torch.cuda.memory_stats()
    peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    res_mib = round(torch.cuda.max_memory_reserved() / 2**20, 2)
    retries = int(mstats.get("num_alloc_retries", 0))
    p50 = _pct(step_ms, 0.50)
    p99 = _pct(step_ms, 0.99)
    mean_ms = statistics.fmean(step_ms)
    tok_s = round(tokens_per_step / (mean_ms / 1e3), 1)
    p50_tok_s = round(tokens_per_step / (p50 / 1e3), 1)
    rss_now = _rss_mib()
    hwm = _vmhwm_mib()

    res = {
        "run_idx": run_idx,
        "tok_s": tok_s,
        "p50_tok_s": p50_tok_s,
        "mean_ms": round(mean_ms, 2),
        "min_ms": round(min(step_ms), 2),
        "p50_ms": p50,
        "p95_ms": _pct(step_ms, 0.95),
        "p99_ms": p99,
        "max_ms": round(max(step_ms), 2),
        "p99_p50": round(p99 / p50, 3) if p50 > 0 else 0.0,
        "peak_vram_mib": peak_mib,
        "peak_reserved_mib": res_mib,
        "ram_rss_mib": rss_now,
        "ram_hwm_mib": hwm,
        "alloc_retries": retries,
        "nan_inf": nan_inf,
        "skipped": skipped,
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
        "total_params": bd["total"],
        "active_params": bd["active_per_token"],
        "optimizer": opt_name,
        **gpu_tele,
    }
    print(
        f"  [{name:14s} run {run_idx}] tok/s={tok_s:8.1f} mean={mean_ms:6.2f}ms "
        f"(p50={p50:6.2f} p99={p99:6.2f}) vram={peak_mib:6.1f}MiB rss={rss_now:6.1f}MiB "
        f"P={gpu_tele['power_w_mean']}W loss={losses[0]:.3f}->{losses[-1]:.3f}",
        flush=True,
    )
    del model, optimizer, scheduler, base_it, ds
    _cleanup()
    return res


def bench_data_and_tokenizer(corpus_tokens: torch.Tensor) -> dict:
    from torch.utils.data import DataLoader

    B, T = 8, 512
    ds_mem = TokenDataset(corpus_tokens, T)
    fast_it = _FastTokenBatchIterator(ds_mem, B, shuffle=True, pin_memory=True)
    for _ in range(10):
        next(fast_it)
    t0 = time.perf_counter()
    for _ in range(200):
        next(fast_it)
    fast_ms = (time.perf_counter() - t0) / 200 * 1e3

    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "corpus.bin"
        corpus_tokens.numpy().astype(np.uint32).tofile(bin_path)
        ds_mm = MemmapTokenDataset(str(bin_path), T, dtype="uint32")
        dl_mm = DataLoader(ds_mm, batch_size=B, shuffle=True, num_workers=0, collate_fn=collate, drop_last=True, pin_memory=True)
        it_mm = iter(dl_mm)
        for _ in range(10):
            next(it_mm)
        t0 = time.perf_counter()
        for _ in range(200):
            try:
                next(it_mm)
            except StopIteration:
                it_mm = iter(dl_mm)
                next(it_mm)
        memmap_dl_ms = (time.perf_counter() - t0) / 200 * 1e3

    online_tok_ms_per_4096 = None
    online_tok_s = None
    tok_status = "unavailable"
    if NTOK_ARTIFACT.exists():
        try:
            from neuratal.integration.tokenizer_optimized import OptimizedNTokenizer
            tok = OptimizedNTokenizer(NTOK_ARTIFACT)
            # 16 chunks of ~256 tokens ~ 4096 tokens
            sample_texts = ["Neuratal builds high-throughput Mixture-of-Experts transformers and custom Triton kernels on consumer GPUs. " * 14] * 16
            tok_warm = tok.encode_batch(sample_texts)
            total_toks = sum(len(x) for x in tok_warm)
            t0 = time.perf_counter()
            for _ in range(20):
                tok.encode_batch(sample_texts)
            dt = (time.perf_counter() - t0) / 20
            online_tok_ms_per_4096 = round(dt * 1e3 * (4096.0 / max(1, total_toks)), 3)
            online_tok_s = round(total_toks / dt, 1)
            tok_status = "measured"
        except Exception as e:
            tok_status = f"error:{e}"

    return {
        "fast_token_iterator_ms_per_batch": round(fast_ms, 4),
        "memmap_dataloader_w0_ms_per_batch": round(memmap_dl_ms, 4),
        "online_ntokenizer_status": tok_status,
        "online_ntokenizer_tok_s": online_tok_s,
        "online_ntokenizer_ms_per_4096_tok": online_tok_ms_per_4096,
    }


def verify_parity_and_decode_graphs() -> dict:
    results: dict = {}

    # 1. Zero-sync MoE scatter_add_ vs torch.bincount exact equality
    idx = torch.randint(0, 64, (8 * 512 * 4,), device="cuda", dtype=torch.int64)
    ref_counts = torch.bincount(idx, minlength=64)
    ones_s = torch.ones((), dtype=torch.int64, device="cuda")
    got_counts = torch.zeros(64, dtype=torch.int64, device="cuda")
    got_counts.scatter_add_(0, idx, ones_s.expand_as(idx))
    results["moe_scatter_add_exact_eq"] = bool(torch.equal(ref_counts, got_counts))

    # 2. Int8AdamW fused grad_scale vs _foreach_mul_ parity
    torch.manual_seed(42)
    p_ref = torch.nn.Parameter(torch.randn(512, 256, device="cuda", dtype=torch.bfloat16))
    p_fused = torch.nn.Parameter(p_ref.detach().clone())
    g_raw = torch.randn_like(p_ref) * 8.0
    opt_ref = Int8AdamW([p_ref], lr=1e-3, weight_decay=0.1)
    opt_fused = Int8AdamW([p_fused], lr=1e-3, weight_decay=0.1)
    for _ in range(3):
        p_ref.grad = g_raw.clone()
        p_fused.grad = g_raw.clone()
        fast_clip_grad_norm_([p_ref], 1.0)
        opt_ref.step()
        _, gn = fast_clip_grad_norm_([p_fused], 1.0, return_float=True, apply_scale=False)
        opt_fused.step(grad_scale=min(1.0, 1.0 / (gn + 1e-6)))
    results["int8_adamw_grad_scale_max_diff"] = round(float((p_ref.float() - p_fused.float()).abs().max().item()), 6)
    del p_ref, p_fused, g_raw, opt_ref, opt_fused
    _cleanup()

    # 3. Eager vs CUDA-graph decode parity & latency across dense_75m and moe_220m_a22m
    decode_rows = {}
    for nm in ("dense_75m", "moe_220m_a22m"):
        base_cfg, _ = _build_named_config(nm)
        d = base_cfg.to_dict()
        d["dtype"] = "bfloat16"
        cfg = NeuratalConfig.from_dict(d)
        torch.manual_seed(7)
        model = NeuratalModel(cfg).to("cuda").eval()
        prompt = torch.randint(1, min(1000, cfg.vocab_size), (1, 16), device="cuda")

        with torch.autocast("cuda", dtype=torch.bfloat16):
            eager_warm = generate(model, prompt, max_new_tokens=16, do_sample=False, experimental_cuda_graphs=False)
            graph_warm = generate(model, prompt, max_new_tokens=16, do_sample=False, experimental_cuda_graphs=True)

            eager_times = []
            graph_times = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_eager = generate(model, prompt, max_new_tokens=32, do_sample=False, experimental_cuda_graphs=False)
                torch.cuda.synchronize()
                eager_times.append((time.perf_counter() - t0) * 1e3)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_graph = generate(model, prompt, max_new_tokens=32, do_sample=False, experimental_cuda_graphs=True)
                torch.cuda.synchronize()
                graph_times.append((time.perf_counter() - t0) * 1e3)

        eager_toks = out_eager[0].tolist()
        graph_toks = out_graph[0].tolist()
        exact_match = (eager_toks == graph_toks)
        eager_ms = statistics.median(eager_times)
        graph_ms = statistics.median(graph_times)
        decode_rows[nm] = {
            "exact_greedy_match": exact_match,
            "eager_32tok_med_ms": round(eager_ms, 2),
            "graph_32tok_med_ms": round(graph_ms, 2),
            "eager_tok_s": round(32.0 / (eager_ms / 1e3), 1),
            "graph_tok_s": round(32.0 / (graph_ms / 1e3), 1),
        }
        del model, prompt, eager_warm, graph_warm, out_eager, out_graph
        _cleanup()
    results["decode_eager_vs_graph"] = decode_rows
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "phase1_reassessment_report.json"))
    args = parser.parse_args()

    corpus, corpus_info = load_real_ntok_corpus(600_000)

    # Load previous baseline from final_optimization_report.json if present
    prev_baseline = {}
    prev_path = ROOT / "benchmarks" / "final_optimization_report.json"
    if prev_path.exists():
        prev_json = json.loads(prev_path.read_text())
        for nm, comp in prev_json.get("comparison", {}).items():
            if isinstance(comp, dict) and "after" in comp:
                prev_baseline[nm] = comp["after"]
        for r in prev_json.get("after", []):
            prev_baseline.setdefault(r["name"], r)

    models = [
        "dense_75m",
        "moe_220m_a22m",
        "moe_280m_a28m",
        "moe_370m_a37m",
        "moe_500m_a50m",
        "moe_1b_a100m",
    ]

    print(f"=== Phase 1C Reassessment: {args.steps} timed steps x {args.runs} runs (B=8, T=512, ga=1, ckpt=False, BF16) ===", flush=True)
    summaries: list[dict] = []
    for name in models:
        print(f"\n--- Benchmarking {name} ---", flush=True)
        run_results = [
            run_single(
                name, corpus, run_idx=i + 1, steps=args.steps, warmup_steps=args.warmup_steps
            )
            for i in range(args.runs)
        ]
        tok_rates = sorted(r["tok_s"] for r in run_results)
        mean_mss = sorted(r["mean_ms"] for r in run_results)
        p50_mss = sorted(r["p50_ms"] for r in run_results)
        p99_mss = sorted(r["p99_ms"] for r in run_results)
        max_vram = max(r["peak_vram_mib"] for r in run_results)
        max_ram_rss = max(r["ram_rss_mib"] for r in run_results)
        max_ram_hwm = max(r["ram_hwm_mib"] for r in run_results)
        tot_retries = sum(r["alloc_retries"] for r in run_results)
        tot_nan = sum(r["nan_inf"] for r in run_results)

        med_tok_s = round(statistics.median(tok_rates), 1)
        prev = prev_baseline.get(name, {})
        prev_tok_s = prev.get("tok_s")
        delta_pct = round(((med_tok_s / prev_tok_s) - 1.0) * 100.0, 2) if prev_tok_s else None

        summary = {
            "name": name,
            "optimizer": run_results[0]["optimizer"],
            "total_params": run_results[0]["total_params"],
            "active_params": run_results[0]["active_params"],
            "tok_s_min": tok_rates[0],
            "tok_s_med": med_tok_s,
            "tok_s_max": tok_rates[-1],
            "mean_ms_min": mean_mss[0],
            "mean_ms_med": round(statistics.median(mean_mss), 2),
            "mean_ms_max": mean_mss[-1],
            "p50_ms_med": round(statistics.median(p50_mss), 2),
            "p99_ms_med": round(statistics.median(p99_mss), 2),
            "peak_vram_mib": max_vram,
            "peak_ram_rss_mib": max_ram_rss,
            "peak_ram_hwm_mib": max_ram_hwm,
            "alloc_retries": tot_retries,
            "nan_inf": tot_nan,
            "vram_under_6_8g": max_vram <= VRAM_LIMIT_MIB,
            "ram_under_13_0g": max_ram_rss <= RAM_LIMIT_MIB,
            "prev_baseline_tok_s": prev_tok_s,
            "delta_vs_baseline_pct": delta_pct,
            "runs": run_results,
        }
        summaries.append(summary)
        delta_str = f"{delta_pct:+}%" if delta_pct is not None else "n/a"
        print(
            f"  => SUMMARY {name}: min/med/max tok/s = {summary['tok_s_min']}/{summary['tok_s_med']}/{summary['tok_s_max']} "
            f"(delta vs prev: {delta_str}) | VRAM={max_vram:.1f}MiB RSS={max_ram_rss:.1f}MiB retries={tot_retries} nan={tot_nan}",
            flush=True,
        )

    print("\n--- Benchmarking DataLoader / Memmap / Online NTokenizer & Parity ---", flush=True)
    data_tok = bench_data_and_tokenizer(corpus)
    parity = verify_parity_and_decode_graphs()

    try:
        gpu_status = subprocess.check_output(["bash", str(ROOT / "scripts" / "gpu_tune_rtx4060.sh"), "status"], text=True)
    except Exception as e:
        gpu_status = f"unavailable: {e}"

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "protocol": {
            "batch_size": 8,
            "sequence_length": 512,
            "grad_accum": 1,
            "tokens_per_step": 4096,
            "precision": "bfloat16",
            "gradient_checkpointing": False,
            "timed_steps_per_run": args.steps,
            "warmup_steps": args.warmup_steps,
            "runs_per_model": args.runs,
            "vram_limit_mib": VRAM_LIMIT_MIB,
            "ram_limit_mib": RAM_LIMIT_MIB,
        },
        "corpus": corpus_info,
        "host_status": gpu_status.strip(),
        "data_and_tokenizer": data_tok,
        "parity_and_decode": parity,
        "models": summaries,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
