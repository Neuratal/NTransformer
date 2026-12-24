# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Per-step spike & bottleneck profiler for moe_1b_a100m and moe_500m_a50m.

Captures every single step (default: 50 steps) with:
- Step wall time (ms), tok/s, data_ms, fwd_bwd_ms, clip_ms, opt_ms
- torch.cuda.memory_stats() deltas: num_alloc_retries, num_ooms, active/reserved peak, frag ratio
- Concurrent nvidia-smi telemetry (power.draw, temperature.gpu, clocks.gr, pstate, throttle_reasons)

Usage:
    .venv/bin/python benchmarks/profile_1b_500m_spikes.py --phase before --out benchmarks/.cache/spike_before.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NTOK_ROOT = ROOT.parent / "NTokenizer"
if (NTOK_ROOT / "python").is_dir():
    sys.path.insert(0, str(NTOK_ROOT / "python"))

import torch

from benchmarks.benchmark_perf_suite import NTOK_ARTIFACT, build_moe_1b_a100m, load_real_ntok_corpus
from benchmarks.smoke_test_all_configs import build_moe_500m_a50m
from neuratal import NeuratalConfig, NeuratalModel, parameter_breakdown_meta
from neuratal.integration import NTokenizerAdapter
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import TokenDataset
from neuratal.training.engine import (
    _FastTokenBatchIterator,
    _hybrid_pcore_affinity,
    _tf32_context,
    _training_gc_context,
    fast_clip_grad_norm_,
)
from neuratal.training.optim import WarmupCosineSchedule, build_optimizer


class NvidiaSmiSampler:
    """Continuous non-blocking nvidia-smi telemetry reader (~150ms interval)."""

    def __init__(self, interval_ms: int = 150):
        self.interval_ms = interval_ms
        self._samples: list[dict] = []
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=power.draw,temperature.gpu,clocks.gr,pstate,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
            "-lms",
            str(self.interval_ms),
        ]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 5:
                continue
            try:
                sample = {
                    "t": time.perf_counter(),
                    "power_w": float(parts[0]),
                    "temp_c": float(parts[1]),
                    "clock_mhz": float(parts[2]),
                    "pstate": parts[3],
                    "throttle": parts[4],
                }
                with self._lock:
                    self._samples.append(sample)
            except ValueError:
                continue

    def window(self, t_start: float, t_end: float) -> dict:
        with self._lock:
            rows = [s for s in self._samples if t_start <= s["t"] <= t_end]
            if not rows and self._samples:
                rows = [self._samples[-1]]
        if not rows:
            return {"power_w": None, "temp_c": None, "clock_mhz": None, "pstate": None, "throttle": None}
        # Report representative max power / temp / min clock / non-idle throttle reasons during step
        powers = [r["power_w"] for r in rows]
        temps = [r["temp_c"] for r in rows]
        clocks = [r["clock_mhz"] for r in rows]
        throttles = sorted({r["throttle"] for r in rows if r["throttle"]})
        pstates = sorted({r["pstate"] for r in rows if r["pstate"]})
        return {
            "power_w_mean": round(statistics.fmean(powers), 2),
            "power_w_max": round(max(powers), 2),
            "temp_c": round(max(temps), 1),
            "clock_mhz_min": round(min(clocks), 0),
            "clock_mhz_mean": round(statistics.fmean(clocks), 0),
            "pstates": pstates,
            "throttle_reasons": throttles,
        }

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=1)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(float(s[idx]), 2)


def _summarize_vals(vals: list[float]) -> dict:
    if not vals:
        return {}
    p50 = _pct(vals, 0.50)
    p95 = _pct(vals, 0.95)
    p99 = _pct(vals, 0.99)
    mx = round(float(max(vals)), 2)
    return {
        "min_ms": round(float(min(vals)), 2),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "max_ms": mx,
        "mean_ms": round(float(statistics.fmean(vals)), 2),
        "spike_ratio_p99_p50": round(p99 / p50, 3) if p50 > 0 else 0.0,
        "spike_ratio_max_p50": round(mx / p50, 3) if p50 > 0 else 0.0,
    }


def _cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def profile_config(
    name: str,
    base_cfg: NeuratalConfig,
    corpus_tokens: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    optimizer_name: str,
    learning_rate: float,
    grad_ckpt: bool,
    empty_cache_interval: int = 0,
    apply_engine_fixes: bool = False,
) -> dict:
    _cleanup()
    d = base_cfg.to_dict()
    d["dtype"] = "bfloat16"
    d["gradient_checkpointing"] = grad_ckpt
    cfg = NeuratalConfig.from_dict(d)
    bd = parameter_breakdown_meta(cfg)

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    model = NeuratalModel(cfg).to("cuda")
    optimizer = build_optimizer(model, optimizer_name, learning_rate=learning_rate, weight_decay=0.1)
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps=max(4, steps // 10), total_steps=steps, min_lr_ratio=0.1)

    ds = TokenDataset(corpus_tokens, seq_len)
    data_iter = _FastTokenBatchIterator(ds, batch_size, shuffle=True, pin_memory=True)

    op_w = model.output_projection.out_proj.weight if model.output_projection.out_proj is not None else None
    emb_w = model.embed_tokens.embedding_weight
    softcap = model.config.final_logit_softcap

    tokens_per_step = batch_size * seq_len * grad_accum
    step_records: list[dict] = []

    sampler = NvidiaSmiSampler(interval_ms=120)
    sampler.start()
    time.sleep(0.2)

    print(
        f"\n=== PROFILING [{name}] opt={optimizer_name} B={batch_size} T={seq_len} ga={grad_accum} "
        f"ckpt={grad_ckpt} steps={steps} alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')!r} ===",
        flush=True,
    )

    prev_stats = torch.cuda.memory_stats()
    prev_retries = int(prev_stats.get("num_alloc_retries", 0))
    prev_ooms = int(prev_stats.get("num_ooms", 0))

    total_t0 = time.perf_counter()
    with (
        _tf32_context(apply_engine_fixes),
        _hybrid_pcore_affinity(apply_engine_fixes),
        _training_gc_context(apply_engine_fixes),
    ):
      for step_idx in range(1, steps + 1):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        step_t0 = time.perf_counter()

        model.train()
        optimizer.zero_grad(set_to_none=True)

        data_ms = 0.0
        fwd_bwd_ms = 0.0
        for _ in range(grad_accum):
            td0 = time.perf_counter()
            batch = next(data_iter)
            ids = batch["input_ids"].to("cuda", non_blocking=True)
            labels = batch["labels"].to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            data_ms += (time.perf_counter() - td0) * 1e3

            ev_fb0 = torch.cuda.Event(enable_timing=True)
            ev_fb1 = torch.cuda.Event(enable_timing=True)
            ev_fb0.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, moe_stats = model(input_ids=ids, output_hidden_only=True, return_aux=True)
                total_loss, n_tok = chunked_linear_cross_entropy(hidden, labels, op_w, emb_w, softcap=softcap)
                lm_loss = total_loss / n_tok.clamp_min(1)
                aux_loss = moe_stats.aux_loss if (moe_stats is not None and moe_stats.aux_loss is not None) else 0.0
                z_loss = moe_stats.z_loss if (moe_stats is not None and moe_stats.z_loss is not None) else 0.0
                loss = lm_loss + aux_loss + z_loss
            (loss / grad_accum).backward()
            ev_fb1.record()
            torch.cuda.synchronize()
            fwd_bwd_ms += ev_fb0.elapsed_time(ev_fb1)

        ev_c0 = torch.cuda.Event(enable_timing=True)
        ev_c1 = torch.cuda.Event(enable_timing=True)
        ev_c0.record()
        _, gn_val = fast_clip_grad_norm_(model.parameters(), 1.0, return_float=True)
        ev_c1.record()

        ev_o0 = torch.cuda.Event(enable_timing=True)
        ev_o1 = torch.cuda.Event(enable_timing=True)
        ev_o0.record()
        if math.isfinite(gn_val):
            optimizer.step()
            scheduler.step()
        ev_o1.record()

        if empty_cache_interval > 0 and step_idx % empty_cache_interval == 0:
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        step_t1 = time.perf_counter()

        step_ms = (step_t1 - step_t0) * 1e3
        clip_ms = ev_c0.elapsed_time(ev_c1)
        opt_ms = ev_o0.elapsed_time(ev_o1)
        tok_s = tokens_per_step / (step_ms / 1e3)

        mstats = torch.cuda.memory_stats()
        cur_retries = int(mstats.get("num_alloc_retries", 0))
        cur_ooms = int(mstats.get("num_ooms", 0))
        d_retries = cur_retries - prev_retries
        d_ooms = cur_ooms - prev_ooms
        prev_retries = cur_retries
        prev_ooms = cur_ooms

        active_peak_mib = round(mstats.get("active_bytes.all.peak", 0) / 2**20, 2)
        reserved_peak_mib = round(mstats.get("reserved_bytes.all.peak", 0) / 2**20, 2)
        frag_ratio = round(reserved_peak_mib / active_peak_mib, 3) if active_peak_mib > 0 else 1.0

        nv = sampler.window(step_t0, step_t1)
        rec = {
            "step": step_idx,
            "step_ms": round(step_ms, 2),
            "tok_s": round(tok_s, 1),
            "data_ms": round(data_ms, 2),
            "fwd_bwd_ms": round(fwd_bwd_ms, 2),
            "clip_ms": round(clip_ms, 2),
            "opt_ms": round(opt_ms, 2),
            "d_alloc_retries": d_retries,
            "d_ooms": d_ooms,
            "active_peak_mib": active_peak_mib,
            "reserved_peak_mib": reserved_peak_mib,
            "frag_ratio": frag_ratio,
            "loss": round(float(lm_loss.detach().item()), 4),
            "gnorm": round(float(gn_val), 3),
            "gpu": nv,
        }
        step_records.append(rec)
        if step_idx <= 5 or step_idx % 10 == 0 or d_retries > 0 or step_ms > 1.25 * (statistics.median([r["step_ms"] for r in step_records]) if len(step_records) > 2 else step_ms):
            print(
                f"  step={step_idx:2d} wall={step_ms:7.1f}ms ({tok_s:7.0f} tok/s) "
                f"[data={data_ms:4.1f} fb={fwd_bwd_ms:6.1f} clip={clip_ms:4.1f} opt={opt_ms:5.1f}] "
                f"retries={d_retries} act={active_peak_mib:.0f}MiB res={reserved_peak_mib:.0f}MiB "
                f"P={nv.get('power_w_max')}W T={nv.get('temp_c')}C clk={nv.get('clock_mhz_min')}..{nv.get('clock_mhz_mean')}MHz thr={nv.get('throttle_reasons')}",
                flush=True,
            )

    total_wall = time.perf_counter() - total_t0
    sampler.stop()

    all_ms = [r["step_ms"] for r in step_records]
    steady_ms = [r["step_ms"] for r in step_records[2:]] if len(step_records) > 4 else all_ms
    fb_ms = [r["fwd_bwd_ms"] for r in step_records[2:]] if len(step_records) > 4 else [r["fwd_bwd_ms"] for r in step_records]
    opt_ms_list = [r["opt_ms"] for r in step_records[2:]] if len(step_records) > 4 else [r["opt_ms"] for r in step_records]
    clip_ms_list = [r["clip_ms"] for r in step_records[2:]] if len(step_records) > 4 else [r["clip_ms"] for r in step_records]
    data_ms_list = [r["data_ms"] for r in step_records[2:]] if len(step_records) > 4 else [r["data_ms"] for r in step_records]

    total_retries = sum(r["d_alloc_retries"] for r in step_records)
    total_ooms = sum(r["d_ooms"] for r in step_records)
    steady_tok_s = round(tokens_per_step / (statistics.fmean(steady_ms) / 1e3), 1)
    overall_tok_s = round((steps * tokens_per_step) / total_wall, 1)
    peak_act = max(r["active_peak_mib"] for r in step_records)
    peak_res = max(r["reserved_peak_mib"] for r in step_records)

    top_spikes = sorted(step_records, key=lambda r: r["step_ms"], reverse=True)[:8]

    del model, optimizer, scheduler
    _cleanup()

    return {
        "name": name,
        "params": {
            "total": bd["total"],
            "active_per_token": bd["active_per_token"],
        },
        "config": {
            "optimizer": optimizer_name,
            "batch_size": batch_size,
            "sequence_length": seq_len,
            "grad_accum": grad_accum,
            "tokens_per_step": tokens_per_step,
            "steps": steps,
            "gradient_checkpointing": grad_ckpt,
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
            "empty_cache_interval": empty_cache_interval,
            "apply_engine_fixes": apply_engine_fixes,
        },
        "summary": {
            "total_wall_s": round(total_wall, 2),
            "overall_tok_s": overall_tok_s,
            "steady_tok_s": steady_tok_s,
            "all_steps_timing": _summarize_vals(all_ms),
            "steady_steps_timing": _summarize_vals(steady_ms),
            "phase_medians_steady_ms": {
                "data_ms": round(statistics.median(data_ms_list), 2),
                "fwd_bwd_ms": round(statistics.median(fb_ms), 2),
                "clip_ms": round(statistics.median(clip_ms_list), 2),
                "opt_ms": round(statistics.median(opt_ms_list), 2),
            },
            "total_alloc_retries": total_retries,
            "total_ooms": total_ooms,
            "peak_active_mib": peak_act,
            "peak_reserved_mib": peak_res,
            "max_frag_ratio": round(max(r["frag_ratio"] for r in step_records), 3),
            "throttle_reasons_seen": sorted({t for r in step_records for t in (r["gpu"].get("throttle_reasons") or [])}),
            "temp_c_range": [
                min((r["gpu"]["temp_c"] for r in step_records if r["gpu"]["temp_c"] is not None), default=None),
                max((r["gpu"]["temp_c"] for r in step_records if r["gpu"]["temp_c"] is not None), default=None),
            ],
            "clock_mhz_range": [
                min((r["gpu"]["clock_mhz_min"] for r in step_records if r["gpu"]["clock_mhz_min"] is not None), default=None),
                max((r["gpu"]["clock_mhz_mean"] for r in step_records if r["gpu"]["clock_mhz_mean"] is not None), default=None),
            ],
        },
        "top_slowest_steps": top_spikes,
        "steps": step_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="before")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--out", required=True)
    parser.add_argument("--configs", default="moe_1b_a100m,moe_500m_a50m")
    parser.add_argument("--b500", type=int, default=2)
    parser.add_argument("--ga500", type=int, default=4)
    parser.add_argument("--ckpt500", action="store_true", default=True)
    parser.add_argument("--no-ckpt500", action="store_false", dest="ckpt500")
    parser.add_argument("--b1b", type=int, default=2)
    parser.add_argument("--ga1b", type=int, default=4)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--apply-engine-fixes", action="store_true")
    parser.add_argument("--empty-cache-interval", type=int, default=0)
    args = parser.parse_args()

    corpus_tokens, _ = load_real_ntok_corpus(600_000)

    selected = [c.strip() for c in args.configs.split(",") if c.strip()]
    out: dict = {
        "phase": args.phase,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": torch.cuda.get_device_name(0),
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "results": {},
    }

    if "moe_1b_a100m" in selected:
        out["results"]["moe_1b_a100m"] = profile_config(
            "moe_1b_a100m",
            build_moe_1b_a100m(),
            corpus_tokens,
            steps=args.steps,
            batch_size=args.b1b,
            seq_len=args.seq,
            grad_accum=args.ga1b,
            optimizer_name="adamw_int8",
            learning_rate=6e-4,
            grad_ckpt=True,
            empty_cache_interval=args.empty_cache_interval,
            apply_engine_fixes=args.apply_engine_fixes,
        )

    if "moe_500m_a50m" in selected:
        out["results"]["moe_500m_a50m"] = profile_config(
            "moe_500m_a50m",
            build_moe_500m_a50m(),
            corpus_tokens,
            steps=args.steps,
            batch_size=args.b500,
            seq_len=args.seq,
            grad_accum=args.ga500,
            optimizer_name="adamw_int8",
            learning_rate=6e-4,
            grad_ckpt=args.ckpt500,
            empty_cache_interval=args.empty_cache_interval,
            apply_engine_fixes=args.apply_engine_fixes,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {args.phase} profile -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
