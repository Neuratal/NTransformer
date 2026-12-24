# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Comprehensive, reproducible performance & real-training benchmark suite.

Measures:
  1. Isolated training step speed, phase breakdown (data/fwd/CE/bwd/clip/opt),
     VRAM (peak allocated, peak reserved, average, params/grads/opt/activations),
     GPU utilization (CUDA active time % + nvidia-smi polling), and top CUDA ops
     across Dense, MoE, Frontier (GDN+mHC+Softcap), AdamW, Muon, and Int8AdamW.
  2. Real end-to-end training runs through ``neuratal.training.engine.train()``
     on a real multilingual+code corpus tokenized with the real NTokenizer v0.3
     (262,144 vocab), verifying loss convergence, validation perplexity, gradient
     stability, and checkpoint save/resume integrity.

Usage:
    .venv/bin/python benchmarks/benchmark_perf_suite.py --out benchmarks/baseline.json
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

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from neuratal import NeuratalConfig, NeuratalModel, get_preset
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import TokenDataset, train_validation_split
from neuratal.training.engine import TrainConfig, fast_clip_grad_norm_, train
from neuratal.training.optim import build_optimizer

CORPUS_CACHE = ROOT / "benchmarks" / ".cache" / "real_ntok_v03_corpus.pt"
NTOK_ARTIFACT = NTOK_ROOT / "output" / "v0.3" / "ntokenizer-0.3-256k.ntok"
BENCH_TEXT_DIR = NTOK_ROOT / "data" / "main" / "clean" / "benchmark"


# ---------------------------------------------------------------------------
# GPU Utilization sampler (nvidia-smi background thread)
# ---------------------------------------------------------------------------
class GPUSampler:
    def __init__(self, interval_s: float = 0.15):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: list[int] = []
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.0,
                ).strip()
                if out:
                    self.samples.append(int(out.splitlines()[0].strip()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GPUSampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def mean_util(self) -> float | None:
        return round(sum(self.samples) / len(self.samples), 1) if self.samples else None


# ---------------------------------------------------------------------------
# Real NTokenizer v0.3 corpus preparation (deterministic, cached)
# ---------------------------------------------------------------------------
def load_real_ntok_corpus(target_tokens: int = 1_200_000) -> tuple[torch.Tensor, dict]:
    """Load or build cached real NTokenizer v0.3 corpus from real benchmark texts."""
    if CORPUS_CACHE.is_file():
        blob = torch.load(CORPUS_CACHE, map_location="cpu", weights_only=True)
        return blob["tokens"], blob["meta"]

    from neuratal.integration import NTokenizerAdapter

    if not NTOK_ARTIFACT.is_file():
        raise FileNotFoundError(f"NTokenizer v0.3 model missing at {NTOK_ARTIFACT}")
    tok = NTokenizerAdapter(NTOK_ARTIFACT)
    eos = int(tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 262138)

    preferred = [
        "enwiki_data_main_clean_enwiki_en-0001.txt",
        "tr_wiki2_data_main_clean_wiki_tr_wiki2_tr_wiki2-0001.txt",
        "en_books_data_main_clean_wiki_en_books_en_books-0001.txt",
        "en_news_data_main_clean_wiki_en_news_en_news-0001.txt",
        "cpython_code_data_main_raw_cpython_full_python-cpython-a4ed346_Lib_test_test_asyncio_test_tasks.txt",
        "enwiki_data_main_clean_enwiki_en-0002.txt",
        "tr_wiki2_data_main_clean_wiki_tr_wiki2_tr_wiki2-0002.txt",
    ]
    ids: list[int] = []
    used_files: list[str] = []
    for fname in preferred:
        p = BENCH_TEXT_DIR / fname
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        # Encode in 128 KiB chunks so memory stays bounded
        step = 131_072
        for pos in range(0, len(text), step):
            chunk = text[pos : pos + step]
            if chunk.strip():
                ids.extend(tok.encode(chunk))
                ids.append(eos)
            if len(ids) >= target_tokens:
                break
        used_files.append(fname)
        if len(ids) >= target_tokens:
            break

    tokens = torch.tensor(ids[:target_tokens], dtype=torch.int32)
    meta = {
        "tokenizer": str(NTOK_ARTIFACT.name),
        "vocab_size": tok.vocab_size,
        "num_tokens": int(tokens.numel()),
        "sources": used_files,
    }
    CORPUS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tokens": tokens, "meta": meta}, CORPUS_CACHE)
    return tokens, meta


# ---------------------------------------------------------------------------
# Model builders (identical across baseline and every optimization cycle)
# ---------------------------------------------------------------------------
def build_dense_75m() -> NeuratalConfig:
    return get_preset("75m").config


def build_frontier_75m() -> NeuratalConfig:
    base = get_preset("75m").config.to_dict()
    base.update(
        attention_type="hybrid",
        hybrid_gdn_ratio=3,
        num_residual_streams=4,
        mhc_sinkhorn_iters=10,
        qk_norm=True,
        use_value_residual=True,
        attn_logit_softcap=50.0,
        final_logit_softcap=30.0,
        residual_init_scale=True,
    )
    return NeuratalConfig.from_dict(base)


def build_moe_280m_a28m() -> NeuratalConfig:
    return NeuratalConfig(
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
        shared_expert_hidden_dim=128,
        router_type="sigmoid_topk",
        router_load_balancing="aux_free",
        qk_norm=True,
        use_value_residual=True,
        max_position_embeddings=1024,
    )


def build_moe_1b_a100m() -> NeuratalConfig:
    return NeuratalConfig(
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


def get_hardware_info() -> dict:
    props = torch.cuda.get_device_properties(0)
    # Verify actual SDPA Flash backend eligibility for GQA shapes
    q = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 2, 512, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 2, 512, 64, device="cuda", dtype=torch.bfloat16)
    flash_ok = False
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        flash_ok = True
    except Exception:
        flash_ok = False
    del q, k, v
    torch.cuda.empty_cache()

    git_rev = "unknown"
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        pass

    return {
        "git_commit": git_rev,
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_gib": round(props.total_memory / 2**30, 3),
        "sm_count": props.multi_processor_count,
        "l2_cache_mib": round(props.L2_cache_size / 2**20, 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "sdpa_flash_gqa_verified": flash_ok,
    }


# ---------------------------------------------------------------------------
# Step & phase profiler benchmark
# ---------------------------------------------------------------------------
def bench_step(
    name: str,
    cfg: NeuratalConfig,
    *,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    optimizer_name: str,
    model_dtype: torch.dtype = torch.float32,
    warmup: int = 3,
    repeats: int = 7,
    collect_profiler: bool = True,
    corpus_tokens: torch.Tensor,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda")
    torch.manual_seed(42)
    model = NeuratalModel(cfg).to(device=device, dtype=model_dtype)
    opt = build_optimizer(model, name=optimizer_name, learning_rate=3e-4, weight_decay=0.1)
    n_params = sum(p.numel() for p in model.parameters())
    op_w = model.output_projection.out_proj.weight if model.output_projection.out_proj is not None else None
    emb_w = model.embed_tokens.embedding_weight
    softcap = cfg.final_logit_softcap

    # Prepare pinned real-token batches to measure realistic H2D transfer too
    ds = TokenDataset(corpus_tokens, seq_len)
    batches = []
    for i in range(max(grad_accum * 2, 8)):
        items = [ds[(i * batch_size + j) % len(ds)] for j in range(batch_size)]
        ids_cpu = torch.stack([it["input_ids"] for it in items]).pin_memory()
        lbl_cpu = torch.stack([it["labels"] for it in items]).pin_memory()
        batches.append((ids_cpu, lbl_cpu))

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_data = torch.cuda.Event(enable_timing=True)
    ev_fwd = torch.cuda.Event(enable_timing=True)
    ev_ce = torch.cuda.Event(enable_timing=True)
    ev_bwd = torch.cuda.Event(enable_timing=True)
    ev_clip = torch.cuda.Event(enable_timing=True)
    ev_opt = torch.cuda.Event(enable_timing=True)

    b_idx = 0

    def run_one(timed_phases: bool = False):
        nonlocal b_idx
        opt.zero_grad(set_to_none=True)
        d_ms = f_ms = c_ms = b_ms = 0.0
        for _ in range(grad_accum):
            ids_cpu, lbl_cpu = batches[b_idx % len(batches)]
            b_idx += 1
            if timed_phases:
                ev_start.record()
            ids = ids_cpu.to(device, non_blocking=True)
            lbl = lbl_cpu.to(device, non_blocking=True)
            if timed_phases:
                ev_data.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, moe_stats = model(ids, output_hidden_only=True, return_aux=True)
                if timed_phases:
                    ev_fwd.record()
                l, n = chunked_linear_cross_entropy(h, lbl, op_w, emb_w, softcap=softcap)
                loss = l / n.clamp_min(1)
                if moe_stats is not None:
                    if moe_stats.aux_loss is not None:
                        loss = loss + moe_stats.aux_loss
                    if moe_stats.z_loss is not None:
                        loss = loss + moe_stats.z_loss
            if timed_phases:
                ev_ce.record()
            (loss / grad_accum).backward()
            if timed_phases:
                ev_bwd.record()
                torch.cuda.synchronize()
                d_ms += ev_start.elapsed_time(ev_data)
                f_ms += ev_data.elapsed_time(ev_fwd)
                c_ms += ev_fwd.elapsed_time(ev_ce)
                b_ms += ev_ce.elapsed_time(ev_bwd)

        if timed_phases:
            ev_bwd.record()
        fast_clip_grad_norm_(model.parameters(), 1.0)
        if timed_phases:
            ev_clip.record()
        opt.step()
        model.update_moe_biases()
        if timed_phases:
            ev_opt.record()
            torch.cuda.synchronize()
            return {
                "data_h2d_ms": d_ms,
                "forward_trunk_ms": f_ms,
                "ce_ms": c_ms,
                "backward_trunk_ms": b_ms,
                "grad_clip_ms": ev_bwd.elapsed_time(ev_clip),
                "optimizer_step_ms": ev_clip.elapsed_time(ev_opt),
            }
        return None

    # Warmup
    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True) if False else open(os.devnull):
        pass
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        for _ in range(warmup):
            run_one(False)
        torch.cuda.synchronize()

        # Measure full uninstrumented step times (no mid-step syncs!) + VRAM + GPU util
        torch.cuda.reset_peak_memory_stats()
        step_times_ms: list[float] = []
        vram_samples_mib: list[float] = []
        with GPUSampler(0.1) as sampler:
            for _ in range(repeats):
                t0 = time.perf_counter()
                run_one(False)
                torch.cuda.synchronize()
                step_times_ms.append((time.perf_counter() - t0) * 1e3)
                vram_samples_mib.append(torch.cuda.memory_allocated() / 2**20)

        peak_alloc_gib = torch.cuda.max_memory_allocated() / 2**30
        peak_res_gib = torch.cuda.max_memory_reserved() / 2**30
        avg_vram_gib = (sum(vram_samples_mib) / len(vram_samples_mib)) / 1024.0
        gpu_util = sampler.mean_util()

        # Phase breakdown (median of 3 runs)
        phase_runs = [run_one(True) for _ in range(3)]
        phase_ms = {
            k: round(statistics.median([r[k] for r in phase_runs]), 2)
            for k in phase_runs[0]
        }

        # Top CUDA ops via torch.profiler (1 step)
        top_ops = []
        if collect_profiler:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
                run_one(False)
                torch.cuda.synchronize()
            events = prof.key_averages()
            tot_cuda = sum(e.self_device_time_total for e in events) or 1.0
            for e in sorted(events, key=lambda x: x.self_device_time_total, reverse=True)[:12]:
                if e.self_device_time_total <= 0:
                    continue
                top_ops.append({
                    "name": e.key[:90],
                    "cuda_ms": round(e.self_device_time_total / 1e3, 3),
                    "cuda_pct": round(100.0 * e.self_device_time_total / tot_cuda, 2),
                    "cpu_ms": round(e.self_cpu_time_total / 1e3, 3),
                    "calls": int(e.count),
                })

        param_mib = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
        grad_mib = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None) / 2**20
        opt_mib = sum(
            v.numel() * v.element_size()
            for st in opt.state.values()
            for v in st.values()
            if torch.is_tensor(v)
        ) / 2**20

        med_ms = statistics.median(step_times_ms)
        toks_per_step = batch_size * seq_len * grad_accum
        result = {
            "name": name,
            "params": int(n_params),
            "model_dtype": str(model_dtype).replace("torch.", ""),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "grad_accum": grad_accum,
            "tokens_per_step": toks_per_step,
            "optimizer": optimizer_name,
            "median_step_ms": round(med_ms, 2),
            "min_step_ms": round(min(step_times_ms), 2),
            "max_step_ms": round(max(step_times_ms), 2),
            "steps_per_sec": round(1000.0 / med_ms, 2),
            "tokens_per_sec": round(toks_per_step / (med_ms / 1000.0), 1),
            "peak_vram_allocated_gib": round(peak_alloc_gib, 3),
            "peak_vram_reserved_gib": round(peak_res_gib, 3),
            "avg_vram_allocated_gib": round(avg_vram_gib, 3),
            "gpu_util_pct": gpu_util,
            "memory_breakdown_mib": {
                "params": round(param_mib, 1),
                "grads": round(grad_mib, 1),
                "optimizer_state": round(opt_mib, 1),
                "activations_and_temp": round(max(0.0, peak_alloc_gib * 1024.0 - param_mib - grad_mib - opt_mib), 1),
            },
            "phase_ms": phase_ms,
            "top_cuda_ops": top_ops,
        }
        print(
            f"  [{name:34s}] {result['median_step_ms']:7.2f} ms | "
            f"{result['tokens_per_sec']:8.1f} tok/s | peak={result['peak_vram_allocated_gib']:.3f} GiB | "
            f"gpu={gpu_util}% | fwd={phase_ms['forward_trunk_ms']} ce={phase_ms['ce_ms']} "
            f"bwd={phase_ms['backward_trunk_ms']} clip={phase_ms['grad_clip_ms']} opt={phase_ms['optimizer_step_ms']}",
            flush=True,
        )
        return result
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_tf32
        del model, opt, batches, ds
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Real end-to-end training benchmark (engine.train on real NTokenizer corpus)
# ---------------------------------------------------------------------------
def bench_real_training(
    name: str,
    cfg: NeuratalConfig,
    corpus_tokens: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    steps: int,
    eval_every: int,
    optimizer_name: str,
    learning_rate: float = 6e-4,
    verify_resume: bool = False,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    full_ds = TokenDataset(corpus_tokens, seq_len)
    train_ds, val_ds = train_validation_split(full_ds, val_fraction=0.05)
    # Cap val_ds to 32 sequences so eval is fast & deterministic
    val_ds = TokenDataset(val_ds.data[: 32 * seq_len + 1], seq_len)

    tmp_parent = ROOT / "benchmarks" / ".cache"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"ntrans_{name}_", dir=tmp_parent) as tmpdir:
        torch.manual_seed(1234)
        model = NeuratalModel(cfg)
        tcfg = TrainConfig(
            batch_size=batch_size,
            sequence_length=seq_len,
            learning_rate=learning_rate,
            min_lr_ratio=0.1,
            warmup_steps=max(4, steps // 10),
            weight_decay=0.1,
            grad_clip_norm=1.0,
            gradient_accumulation_steps=grad_accum,
            optimizer=optimizer_name,
            precision="bfloat16",
            allow_tf32=True,
            eval_every_steps=eval_every,
            log_every_steps=max(5, eval_every // 2),
            checkpoint_every_steps=steps + 1000,
            save_final_checkpoint=verify_resume,
            max_steps=steps,
            out_dir=tmpdir,
            seed=1234,
            device="cuda",
        )
        with GPUSampler(0.2) as sampler:
            t0 = time.perf_counter()
            model, history = train(model, train_ds, val_ds, tcfg, max_steps=steps)
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
        gpu_util = sampler.mean_util()
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        res_gib = torch.cuda.max_memory_reserved() / 2**30

        resume_ok = None
        if verify_resume:
            ckpt_dir = Path(tmpdir) / "ckpt-final"
            from neuratal.serialization.checkpoint import load_pretrained
            model2 = load_pretrained(ckpt_dir, map_location="cuda")
            tcfg2 = TrainConfig(**{**tcfg.__dict__, "max_steps": steps + 4, "save_final_checkpoint": False, "eval_every_steps": 1000})
            _, hist2 = train(model2, train_ds, None, tcfg2, max_steps=steps + 4, resume_from=str(ckpt_dir))
            resume_ok = bool(hist2 and hist2[-1].get("step") == steps + 4)
            del model2

    train_entries = [h for h in history if "main_loss" in h]
    val_entries = [h for h in history if "val_loss" in h]
    skipped = sum(1 for h in history if h.get("skipped"))
    tokens_seen = batch_size * seq_len * grad_accum * steps
    final_val = val_entries[-1]["val_loss"] if val_entries else None
    ppl = round(math.exp(min(final_val, 20.0)), 2) if final_val is not None else None
    max_gn = max((h["grad_norm"] for h in train_entries if h.get("grad_norm") is not None), default=None)

    res = {
        "name": name,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "wall_s": round(wall_s, 2),
        "steps_per_sec": round(steps / wall_s, 2),
        "effective_tok_s": round(tokens_seen / wall_s, 1),
        "peak_vram_allocated_gib": round(peak_gib, 3),
        "peak_vram_reserved_gib": round(res_gib, 3),
        "gpu_util_pct": gpu_util,
        "first_train_loss": train_entries[0]["main_loss"] if train_entries else None,
        "final_train_loss": train_entries[-1]["main_loss"] if train_entries else None,
        "val_loss_curve": [[h["step"], round(h["val_loss"], 4)] for h in val_entries],
        "final_val_loss": round(final_val, 4) if final_val is not None else None,
        "final_val_ppl": ppl,
        "max_grad_norm": round(max_gn, 3) if max_gn is not None else None,
        "skipped_nonfinite_steps": skipped,
        "checkpoint_resume_ok": resume_ok,
    }
    print(
        f"  [REAL {name:28s}] {wall_s:6.2f}s | {res['effective_tok_s']:7.1f} tok/s | "
        f"peak={peak_gib:.3f} GiB | val_loss={res['final_val_loss']} (ppl={ppl}) | "
        f"train={res['first_train_loss']}->{res['final_train_loss']} | resume={resume_ok}",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--quick", action="store_true", help="skip 1B step bench and shorten real runs")
    args = ap.parse_args()

    hw = get_hardware_info()
    print("=== HARDWARE ===", json.dumps(hw, indent=2), flush=True)

    corpus_tokens, corpus_meta = load_real_ntok_corpus(target_tokens=1_200_000)
    print("=== REAL CORPUS ===", json.dumps(corpus_meta), flush=True)

    print("\n=== STEP & PHASE BENCHMARKS ===", flush=True)
    steps_res = {}
    steps_res["dense_75m_b4_t1024_adamw"] = bench_step(
        "dense_75m_b4_t1024_adamw", build_dense_75m(),
        batch_size=4, seq_len=1024, grad_accum=1, optimizer_name="adamw",
        corpus_tokens=corpus_tokens,
    )
    steps_res["dense_75m_b2_t512_muon"] = bench_step(
        "dense_75m_b2_t512_muon", build_dense_75m(),
        batch_size=2, seq_len=512, grad_accum=1, optimizer_name="muon",
        corpus_tokens=corpus_tokens,
    )
    steps_res["dense_75m_b2_t512_int8adamw"] = bench_step(
        "dense_75m_b2_t512_int8adamw", build_dense_75m(),
        batch_size=2, seq_len=512, grad_accum=1, optimizer_name="adamw_int8",
        corpus_tokens=corpus_tokens,
    )
    steps_res["frontier_75m_gdn_mhc_muon"] = bench_step(
        "frontier_75m_gdn_mhc_muon", build_frontier_75m(),
        batch_size=2, seq_len=512, grad_accum=1, optimizer_name="muon",
        corpus_tokens=corpus_tokens,
    )
    steps_res["moe_280m_a28m_b4_t512_adamw"] = bench_step(
        "moe_280m_a28m_b4_t512_adamw", build_moe_280m_a28m(),
        batch_size=4, seq_len=512, grad_accum=2, optimizer_name="adamw",
        corpus_tokens=corpus_tokens,
    )
    if not args.quick:
        steps_res["moe_1b_a100m_b2_t512_int8"] = bench_step(
            "moe_1b_a100m_b2_t512_int8", build_moe_1b_a100m(),
            batch_size=2, seq_len=512, grad_accum=4, optimizer_name="adamw_int8",
            model_dtype=torch.bfloat16, warmup=2, repeats=4, collect_profiler=False,
            corpus_tokens=corpus_tokens,
        )

    print("\n=== REAL END-TO-END TRAINING (NTokenizer v0.3 + Real Corpus) ===", flush=True)
    real_res = {}
    n_dense = 30 if args.quick else 60
    n_other = 20 if args.quick else 40
    real_res["real_dense_75m_adamw"] = bench_real_training(
        "real_dense_75m_adamw", build_dense_75m(), corpus_tokens,
        batch_size=4, seq_len=512, grad_accum=2, steps=n_dense, eval_every=n_dense // 2,
        optimizer_name="adamw", learning_rate=8e-4, verify_resume=True,
    )
    real_res["real_moe_280m_a28m_adamw"] = bench_real_training(
        "real_moe_280m_a28m_adamw", build_moe_280m_a28m(), corpus_tokens,
        batch_size=4, seq_len=512, grad_accum=2, steps=n_other, eval_every=n_other // 2,
        optimizer_name="adamw", learning_rate=8e-4, verify_resume=False,
    )
    real_res["real_frontier_75m_muon"] = bench_real_training(
        "real_frontier_75m_muon", build_frontier_75m(), corpus_tokens,
        batch_size=2, seq_len=512, grad_accum=4, steps=n_other, eval_every=n_other // 2,
        optimizer_name="muon", learning_rate=8e-4, verify_resume=False,
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": hw,
        "corpus": corpus_meta,
        "step_benchmarks": steps_res,
        "real_training_runs": real_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
