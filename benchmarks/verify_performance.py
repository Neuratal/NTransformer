# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Independent performance verification harness (2026-12-16).

Reproduces the project's own measurement protocol exactly as implemented by
``benchmarks/benchmark_phase1_reassessment.py::run_single`` (B=8, T=512, bf16
autocast, grad_accum=1, real NTokenizer corpus, CUDA-event phase timers around
fwd / CE / bwd / clip / opt) and adds the ablations needed to answer "how much
faster can this train from now on".

Every number written by this script is measured on the machine described in
``results/environment.json``; nothing is extrapolated.

Subcommands
-----------
  roofline   measure achievable HBM bandwidth and bf16 matmul throughput
  baseline   the six shipped presets at the project protocol
  opt        same 280M architecture across optimizers (isolates Muon's cost)
  ga         gradient-accumulation sweep (amortises per-step fixed cost)

Example
-------
    python benchmarks/verify_performance.py baseline --repeats 2
    python benchmarks/verify_performance.py opt
    python benchmarks/verify_performance.py ga --models moe_1b_a100m
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neuratal.config import NeuratalConfig                                    # noqa: E402
from neuratal.model.model import NeuratalModel                                # noqa: E402
from neuratal.presets import parameter_breakdown_meta                         # noqa: E402
from neuratal.training.data import TokenDataset                               # noqa: E402
from neuratal.training.engine import (                                        # noqa: E402
    _FastTokenBatchIterator,
    _ORIG_CLIP_GRAD_NORM,
    _hybrid_pcore_affinity,
    _tf32_context,
    _training_gc_context,
    fast_clip_grad_norm_,
)
from neuratal.training.optim import (                                         # noqa: E402
    Int8AdamW,
    WarmupCosineSchedule,
    build_optimizer,
)
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy   # noqa: E402
from train_quota_aware import _build_named_config                             # noqa: E402

RESULTS = ROOT / "benchmarks" / "verification" / "results"
CORPUS = ROOT / "benchmarks" / ".cache" / "real_ntok_v03_corpus.pt"
PRESETS = ["dense_75m", "moe_220m_a22m", "moe_280m_a28m",
           "moe_370m_a37m", "moe_500m_a50m", "moe_1b_a100m"]


# --------------------------------------------------------------------------- #
# infrastructure
# --------------------------------------------------------------------------- #
def load_corpus(n_tokens: int | None = 600_000) -> torch.Tensor:
    d = torch.load(CORPUS, map_location="cpu")
    tok = d["tokens"] if isinstance(d, dict) else d
    return tok[:n_tokens] if n_tokens else tok


def _cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def environment() -> dict:
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": props.name,
        "sm_count": props.multi_processor_count,
        "l2_bytes": props.L2_cache_size,
        "vram_bytes": props.total_memory,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cpu": platform.processor() or "unknown",
        "cpu_count": torch.get_num_threads(),
        "os": platform.platform(),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _bench_cuda(fn, n: int = 30, warm: int = 8) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


# --------------------------------------------------------------------------- #
# roofline
# --------------------------------------------------------------------------- #
def cmd_roofline(_args) -> dict:
    _cleanup()
    out = {"environment": environment()}
    n = 512 * 1024 * 1024
    a = torch.empty(n, dtype=torch.float32, device="cuda")
    b = torch.empty(n, dtype=torch.float32, device="cuda")
    c = torch.empty(n, dtype=torch.float32, device="cuda")
    out["copy_gbs"] = round(2 * n * 4 / (_bench_cuda(lambda: b.copy_(a)) / 1e3) / 1e9, 1)
    out["add_gbs"] = round(3 * n * 4 / (_bench_cuda(lambda: torch.add(a, b, out=c)) / 1e3) / 1e9, 1)
    out["sum_gbs"] = round(n * 4 / (_bench_cuda(lambda: torch.sum(a)) / 1e3) / 1e9, 1)
    del a, b, c
    torch.cuda.empty_cache()

    for m, k, nn in ((4096, 4096, 4096), (8192, 2048, 8192)):
        A = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        B = torch.randn(k, nn, device="cuda", dtype=torch.bfloat16)
        C = torch.empty(m, nn, device="cuda", dtype=torch.bfloat16)
        ms = _bench_cuda(lambda: torch.mm(A, B, out=C))
        out[f"mm_bf16_{m}x{nn}x{k}_tflops"] = round(2 * m * nn * k / (ms / 1e3) / 1e12, 1)
        del A, B, C
        torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- #
# one training step (exactly the engine's arithmetic)
# --------------------------------------------------------------------------- #
def _step(model, opt, sched, it, cfg, *, grad_accum: int, defer: bool, events):
    model.train()
    opt.zero_grad(set_to_none=True)
    op_w = model.output_projection.out_proj.weight if model.output_projection.out_proj is not None else None
    emb_w = model.embed_tokens.embedding_weight
    softcap = cfg.final_logit_softcap
    step_loss = torch.zeros((), device="cuda")
    for _ in range(grad_accum):
        batch = next(it)
        ids = batch["input_ids"].to("cuda", non_blocking=True)
        labels = batch["labels"].to("cuda", non_blocking=True)
        if events is not None:
            events[0].record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, moe_stats = model(input_ids=ids, output_hidden_only=True, return_aux=True)
            if events is not None:
                events[1].record()
            tl, nt = chunked_linear_cross_entropy(hidden, labels, op_w, emb_w, softcap=softcap)
            loss = tl / nt.clamp_min(1)
            if moe_stats is not None:
                if moe_stats.aux_loss is not None:
                    loss = loss + moe_stats.aux_loss
                if moe_stats.z_loss is not None:
                    loss = loss + moe_stats.z_loss
            if events is not None:
                events[2].record()
        step_loss = step_loss + loss.detach() / grad_accum
        (loss / grad_accum).backward()
        if events is not None:
            events[3].record()
        # Drop every reference to this micro-batch's graph before the next
        # forward.  Without this, `loss`/`hidden` from micro-batch k stay bound
        # while micro-batch k+1 runs its forward, which on the 1B preset (6.15
        # GiB at grad_accum=1) is enough to OOM a 7.62 GiB card.
        del loss, tl, nt, hidden, moe_stats

    _, gn = fast_clip_grad_norm_(model.parameters(), 1.0, return_float=True, apply_scale=not defer)
    if events is not None:
        events[4].record()
    if math.isfinite(gn):
        if defer:
            opt.step(grad_scale=min(1.0, 1.0 / (gn + 1e-6)) if gn > 1.0 else 1.0)
        else:
            opt.step()
        sched.step()
        applied = True
    else:
        applied = False
    if events is not None:
        events[5].record()
    return float(step_loss.item()), applied


def _build(name: str, corpus, *, seq_len: int, batch_size: int, seed: int = 1234,
           optimizer: str | None = None, grad_ckpt: bool = False):
    base_cfg, defs = _build_named_config(name)
    d = base_cfg.to_dict()
    d["dtype"] = "bfloat16"
    d["gradient_checkpointing"] = grad_ckpt
    cfg = NeuratalConfig.from_dict(d)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = NeuratalModel(cfg).to("cuda")
    opt_name = optimizer or defs["optimizer"]
    opt = build_optimizer(model, opt_name, learning_rate=defs["learning_rate"], weight_decay=0.1)
    sched = WarmupCosineSchedule(opt, warmup_steps=2, total_steps=100_000, min_lr_ratio=0.1)
    it = _FastTokenBatchIterator(TokenDataset(corpus, seq_len), batch_size,
                                 shuffle=True, pin_memory=True)
    return model, opt, sched, it, cfg, defs, opt_name


def run_single(name: str, corpus, *, steps: int = 10, warmup: int = 4,
               batch_size: int = 8, seq_len: int = 512, grad_accum: int = 1,
               optimizer: str | None = None, grad_ckpt: bool = False,
               phase: bool = True, seed: int = 1234) -> dict:
    _cleanup()
    model, opt, sched, it, cfg, defs, opt_name = _build(
        name, corpus, seq_len=seq_len, batch_size=batch_size, seed=seed,
        optimizer=optimizer, grad_ckpt=grad_ckpt)
    bd = parameter_breakdown_meta(cfg)
    defer = isinstance(opt, Int8AdamW) and (torch.nn.utils.clip_grad_norm_ is _ORIG_CLIP_GRAD_NORM)
    tokens_per_step = batch_size * seq_len * grad_accum
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)] if phase else None

    step_ms: list[float] = []
    losses: list[float] = []
    ph = {k: [] for k in ("fwd", "ce", "bwd", "clip", "opt")}
    skipped = 0

    with _tf32_context(True), _hybrid_pcore_affinity(True), _training_gc_context(True):
        for s in range(1, warmup + steps + 1):
            if s == warmup + 1:
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_val, applied = _step(model, opt, sched, it, cfg,
                                      grad_accum=grad_accum, defer=defer, events=ev)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1e3
            if not applied:
                skipped += 1
            if s > warmup:
                step_ms.append(dt)
                losses.append(loss_val)
                if phase:
                    for k, i in (("fwd", 0), ("ce", 1), ("bwd", 2), ("clip", 3), ("opt", 4)):
                        ph[k].append(ev[i].elapsed_time(ev[i + 1]) / grad_accum
                                     if k in ("fwd", "ce", "bwd") else ev[i].elapsed_time(ev[i + 1]))

    out = {
        "name": name,
        "optimizer": opt_name,
        "total_params": bd["total"],
        "active_params": bd["active_per_token"],
        "n_param_tensors": sum(1 for p in model.parameters() if p.requires_grad),
        "batch_size": batch_size, "seq_len": seq_len, "grad_accum": grad_accum,
        "tokens_per_step": tokens_per_step,
        "mean_ms": round(statistics.fmean(step_ms), 2),
        "median_ms": round(statistics.median(step_ms), 2),
        "min_ms": round(min(step_ms), 2),
        "tok_s": round(tokens_per_step / (statistics.fmean(step_ms) / 1e3), 1),
        "tok_s_min": round(tokens_per_step / (min(step_ms) / 1e3), 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
        "skipped_steps": skipped,
        "loss_first": round(losses[0], 4) if losses else None,
        "loss_last": round(losses[-1], 4) if losses else None,
        "grad_ckpt": grad_ckpt,
        "steps": steps, "warmup_steps": warmup,
    }
    if phase:
        for k in ph:
            out[k + "_ms"] = round(statistics.median(ph[k]), 3) if ph[k] else None
        out["phase_sum_ms"] = round(sum(out[k + "_ms"] for k in ph), 3)
        out["host_gap_ms"] = round(out["mean_ms"] - out["phase_sum_ms"], 2)
        out["gpu_busy_pct"] = round(100 * out["phase_sum_ms"] / out["mean_ms"], 1)
    del model, opt, sched, it
    _cleanup()
    return out


def _repeat(name: str, corpus, repeats: int, **kw) -> dict:
    rows = [run_single(name, corpus, seed=1234 + i * 17, **kw) for i in range(repeats)]
    ms = [r["mean_ms"] for r in rows]
    out = {
        "name": name,
        "optimizer": rows[0]["optimizer"],
        "grad_accum": rows[0]["grad_accum"],
        "tokens_per_step": rows[0]["tokens_per_step"],
        "total_params": rows[0]["total_params"],
        "active_params": rows[0]["active_params"],
        "n_param_tensors": rows[0]["n_param_tensors"],
        "mean_ms": round(statistics.median(ms), 2),
        "min_ms": round(min(r["min_ms"] for r in rows), 2),
        "tok_s": round(rows[0]["tokens_per_step"] / (statistics.median(ms) / 1e3), 1),
        "tok_s_min": round(rows[0]["tokens_per_step"] / (min(r["min_ms"] for r in rows) / 1e3), 1),
        "spread_pct": round(100 * (max(ms) - min(ms)) / min(ms), 2),
        "peak_vram_mib": max(r["peak_vram_mib"] for r in rows),
        "within_3pct": (max(ms) - min(ms)) / min(ms) < 0.03,
        "rows": rows,
    }
    for k in ("fwd", "ce", "bwd", "clip", "opt"):
        vals = [r[k + "_ms"] for r in rows if r.get(k + "_ms") is not None]
        out[k + "_ms"] = round(statistics.median(vals), 3) if vals else None
    if out.get("phase_sum_ms") is None and rows[0].get("phase_sum_ms") is not None:
        out["phase_sum_ms"] = round(sum(out[k + "_ms"] for k in ("fwd", "ce", "bwd", "clip", "opt")), 3)
        out["host_gap_ms"] = round(out["mean_ms"] - out["phase_sum_ms"], 2)
        out["gpu_busy_pct"] = round(100 * out["phase_sum_ms"] / out["mean_ms"], 1)
    return out


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_baseline(args) -> dict:
    corpus = load_corpus()
    rows = [_repeat(n, corpus, args.repeats, steps=args.steps, warmup=args.warmup,
                    batch_size=args.batch_size, seq_len=args.seq_len,
                    grad_accum=args.grad_accum)
            for n in (args.models or PRESETS)]
    for r in rows:
        print(f"{r['name']:<18} {r['tok_s']:>9,.0f} tok/s  {r['mean_ms']:>7.1f} ms  "
              f"spread {r['spread_pct']:>4.2f}%  vram {r['peak_vram_mib']/1024:>4.2f} GiB", flush=True)
    return {"environment": environment(), "models": rows}


def cmd_opt(args) -> dict:
    corpus = load_corpus()
    out = {}
    for name in (args.models or ["moe_280m_a28m"]):
        per = {}
        for optname in args.optimizers:
            r = _repeat(name, corpus, args.repeats, steps=args.steps, warmup=args.warmup,
                        batch_size=args.batch_size, seq_len=args.seq_len, optimizer=optname)
            per[optname] = r
            print(f"{name:<16} {optname:<12} {r['tok_s']:>9,.0f} tok/s  opt {r['opt_ms']:>7.2f} ms "
                  f"({100*r['opt_ms']/r['mean_ms']:>4.1f}% of step)  vram {r['peak_vram_mib']/1024:.2f} GiB",
                  flush=True)
        base = per["muon"]["mean_ms"] if "muon" in per else None
        if base:
            for optname, r in per.items():
                r["speedup_vs_muon"] = round(base / r["mean_ms"], 2)
        out[name] = per
    return {"environment": environment(), "models": out}


def cmd_ga(args) -> dict:
    corpus = load_corpus()
    out = {}
    for name in (args.models or ["moe_220m_a22m", "moe_1b_a100m"]):
        per = {}
        for ga in args.accum:
            r = _repeat(name, corpus, args.repeats, steps=args.steps, warmup=args.warmup,
                        batch_size=args.batch_size, seq_len=args.seq_len, grad_accum=ga)
            per[str(ga)] = r
            print(f"{name:<18} ga={ga} {r['tok_s']:>9,.0f} tok/s  {r['mean_ms']:>7.1f} ms/step  "
                  f"spread {r['spread_pct']:>4.2f}%  vram {r['peak_vram_mib']/1024:.2f} GiB", flush=True)
        base = per["1"]["tok_s"]
        for ga, r in per.items():
            r["speedup_vs_ga1"] = round(r["tok_s"] / base, 3)
        out[name] = per
    return {"environment": environment(), "models": out}


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * (len(s) - 1)))]


def cmd_clip_ab(args) -> dict:
    """Interleaved per-step A/B of the fused grad-norm kernel vs the torch path.

    The kill switch ``NEURATAL_FUSED_CLIP=0`` restores the pre-fix code path
    (``torch._foreach_norm`` + stack + vector_norm), so both arms share the
    same model instance, weights, data order and thermal state.  Arms alternate
    every step to cancel drift.
    """
    corpus = load_corpus()
    out = {"environment": environment(), "models": {}}
    for name in (args.models or PRESETS):
        _cleanup()
        model, opt, sched, it, cfg, defs, opt_name = _build(
            name, corpus, seq_len=args.seq_len, batch_size=args.batch_size)
        defer = isinstance(opt, Int8AdamW) and (
            torch.nn.utils.clip_grad_norm_ is _ORIG_CLIP_GRAD_NORM)
        samples: dict[str, list[float]] = {"off": [], "on": []}
        tokens = args.batch_size * args.seq_len
        with _tf32_context(True), _hybrid_pcore_affinity(True), _training_gc_context(True):
            for i in range(args.warmup * 2 + args.steps * 2):
                arm = "on" if i % 2 == 0 else "off"
                os.environ["NEURATAL_FUSED_CLIP"] = "1" if arm == "on" else "0"
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _step(model, opt, sched, it, cfg, grad_accum=1, defer=defer, events=None)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1e3
                if i >= args.warmup * 2:
                    samples[arm].append(dt)
        os.environ["NEURATAL_FUSED_CLIP"] = "1"
        arms = {}
        for arm, xs in samples.items():
            arms[arm] = {
                "min_ms": round(min(xs), 3),
                "p10_ms": round(_pct(xs, 0.10), 3),
                "median_ms": round(statistics.median(xs), 3),
                "mean_ms": round(statistics.fmean(xs), 3),
                "tok_s_min": round(tokens / (min(xs) / 1e3), 1),
                "tok_s_p10": round(tokens / (_pct(xs, 0.10) / 1e3), 1),
                "tok_s_median": round(tokens / (statistics.median(xs) / 1e3), 1),
                "samples_ms": [round(x, 3) for x in xs],
            }
        deltas = {}
        for stat in ("min", "p10", "median", "mean"):
            before = arms["off"][f"{stat}_ms"]
            after = arms["on"][f"{stat}_ms"]
            deltas[stat] = round(100.0 * (before - after) / before, 2)
        out["models"][name] = {
            "name": name,
            "optimizer": opt_name,
            "tokens_per_step": tokens,
            "arms": arms,
            "gain_pct_positive_is_faster": deltas,
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        }
        d = deltas
        print(f"{name:<18} off {arms['off']['tok_s_min']:>9,.0f} -> on {arms['on']['tok_s_min']:>9,.0f} tok/s "
              f"(min {d['min']:+.2f}%, p10 {d['p10']:+.2f}%, med {d['median']:+.2f}%)", flush=True)
        del model, opt, sched, it
        _cleanup()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--steps", type=int, default=10)
        sp.add_argument("--warmup", type=int, default=4)
        sp.add_argument("--repeats", type=int, default=2)
        sp.add_argument("--batch-size", type=int, default=8)
        sp.add_argument("--seq-len", type=int, default=512)
        sp.add_argument("--models", nargs="*", default=None)
        sp.add_argument("--out", default=None)

    sp = sub.add_parser("roofline")
    sp.add_argument("--out", default=None)
    sp = sub.add_parser("baseline")
    common(sp)
    sp.add_argument("--grad-accum", type=int, default=1)
    sp = sub.add_parser("opt")
    common(sp)
    sp.add_argument("--optimizers", nargs="*", default=["muon", "adamw", "adamw_int8"])
    sp = sub.add_parser("ga")
    common(sp)
    sp.add_argument("--accum", nargs="*", type=int, default=[1, 2, 4])
    sp = sub.add_parser("clip-ab")
    common(sp)

    args = p.parse_args()
    fn = {"roofline": cmd_roofline, "baseline": cmd_baseline, "opt": cmd_opt,
          "ga": cmd_ga, "clip-ab": cmd_clip_ab}[args.cmd]
    result = fn(args)
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = Path(args.out) if args.out else RESULTS / f"{args.cmd}.json"
    dest.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
