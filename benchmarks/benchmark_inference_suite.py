# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Comprehensive inference performance & VRAM benchmark suite.

Measures across Dense 75M, MoE 280M (A28M), and Frontier 75M (GDN+mHC+Softcap):
  1. Prefill TTFT & tok/s at short/medium/long context lengths (128, 512, 1024/2048).
  2. Autoregressive decode tok/s & ms/tok (eager vs CUDA graph, short vs long context).
  3. VRAM footprint (weights MiB, KV/hybrid cache MiB, peak allocated/reserved MiB).
  4. Quantized inference: INT8 KV cache (`kv_cache_quant="int8"`) & W8A16 (`quantize_model_int8`).
  5. Speculative decoding (`generate_speculative`) on Dense 75M.
  6. Top CUDA/CPU ops via `torch.profiler` on the decode hot path.

Usage:
    .venv/bin/python benchmarks/benchmark_inference_suite.py --out benchmarks/inference_baseline.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.profiler import ProfilerActivity, profile

from neuratal import (
    NeuratalConfig,
    NeuratalModel,
    create_cache,
    generate,
    generate_speculative,
    get_preset,
    quantize_model_int8,
)

V = 262_144
EOS_ID = 262_138


def build_dense_75m(*, kv_cache_quant: str = "none") -> NeuratalConfig:
    d = get_preset("75m").config.to_dict()
    d["dtype"] = "bfloat16"
    d["kv_cache_quant"] = kv_cache_quant
    return NeuratalConfig.from_dict(d)


def build_frontier_75m(*, kv_cache_quant: str = "none") -> NeuratalConfig:
    d = get_preset("75m").config.to_dict()
    d.update(
        dtype="bfloat16",
        attention_type="hybrid",
        hybrid_gdn_ratio=3,
        num_residual_streams=4,
        mhc_sinkhorn_iters=10,
        qk_norm=True,
        use_value_residual=True,
        attn_logit_softcap=50.0,
        final_logit_softcap=30.0,
        residual_init_scale=True,
        kv_cache_quant=kv_cache_quant,
    )
    return NeuratalConfig.from_dict(d)


def build_moe_280m_a28m(*, kv_cache_quant: str = "none") -> NeuratalConfig:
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
        dtype="bfloat16",
        kv_cache_quant=kv_cache_quant,
    )


def model_memory_mib(model: torch.nn.Module) -> float:
    p_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    b_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return round((p_bytes + b_bytes) / 2**20, 2)


def get_hardware_info() -> dict:
    props = torch.cuda.get_device_properties(0)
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
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def bench_prefill(
    model: NeuratalModel,
    prompt_len: int,
    *,
    warmup: int = 2,
    repeats: int = 5,
) -> dict:
    device = torch.device("cuda")
    torch.manual_seed(42)
    prompt = torch.randint(0, V, (1, prompt_len), device=device)
    cache = create_cache(model.config)

    def run_once():
        cache.reset()
        out = model(prompt, past_key_values=cache, last_position_only=True)
        tok = out.logits[:, -1, :].argmax(dim=-1)
        return tok

    for _ in range(warmup):
        run_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times_ms: list[float] = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = run_once()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1e3)

    med_ms = statistics.median(times_ms)
    res = {
        "prompt_len": prompt_len,
        "ttft_ms": round(med_ms, 3),
        "min_ms": round(min(times_ms), 3),
        "prefill_tok_s": round(prompt_len / (med_ms / 1000.0), 1),
        "cache_mib": round(cache.memory_bytes() / 2**20, 2),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
    }
    del cache, prompt
    torch.cuda.empty_cache()
    return res


@torch.inference_mode()
def bench_decode(
    model: NeuratalModel,
    prompt_len: int,
    gen_len: int,
    *,
    experimental_cuda_graphs: bool = False,
    speculative: bool = False,
    warmup: int = 2,
    repeats: int = 5,
    eos_token_id: int | None = EOS_ID,
) -> dict:
    device = torch.device("cuda")
    torch.manual_seed(42)
    prompt = torch.randint(0, V, (1, prompt_len), device=device)

    def run_once():
        if speculative:
            return generate_speculative(
                model, prompt, max_new_tokens=gen_len, draft_slice=0.5,
                num_speculative_tokens=4, eos_token_id=eos_token_id,
            )
        return generate(
            model, prompt, max_new_tokens=gen_len,
            eos_token_id=eos_token_id,
            experimental_cuda_graphs=experimental_cuda_graphs,
        )

    try:
        for _ in range(warmup):
            out = run_once()
    except Exception as exc:
        return {"supported": False, "error": f"{type(exc).__name__}: {exc}"}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    total_times_ms: list[float] = []
    gen_counts: list[int] = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = run_once()
        torch.cuda.synchronize()
        total_times_ms.append((time.perf_counter() - t0) * 1e3)
        gen_counts.append(int(out.size(1) - prompt_len))

    # Measure isolated prefill to separate decode-only throughput
    prefill = bench_prefill(model, prompt_len, warmup=1, repeats=max(3, repeats))
    med_total_ms = statistics.median(total_times_ms)
    med_tokens = statistics.median(gen_counts)
    # Subtract prefill TTFT (for graph mode, graph capture is part of session overhead; also report end-to-end gen tok/s)
    decode_only_ms = max(1e-3, med_total_ms - prefill["ttft_ms"])
    ms_per_tok_e2e = med_total_ms / max(1, med_tokens)
    ms_per_tok_decode = decode_only_ms / max(1, med_tokens)

    res = {
        "supported": True,
        "prompt_len": prompt_len,
        "gen_tokens": int(med_tokens),
        "total_ms": round(med_total_ms, 2),
        "prefill_ms": prefill["ttft_ms"],
        "decode_only_ms": round(decode_only_ms, 2),
        "e2e_tok_s": round(med_tokens / (med_total_ms / 1000.0), 2),
        "decode_tok_s": round(med_tokens / (decode_only_ms / 1000.0), 2),
        "ms_per_tok_decode": round(ms_per_tok_decode, 3),
        "ms_per_tok_e2e": round(ms_per_tok_e2e, 3),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
    }
    del prompt
    torch.cuda.empty_cache()
    return res


@torch.inference_mode()
def profile_decode_ops(model: NeuratalModel, prompt_len: int = 128, steps: int = 8) -> list[dict]:
    device = torch.device("cuda")
    torch.manual_seed(42)
    prompt = torch.randint(0, V, (1, prompt_len), device=device)
    cache = create_cache(model.config)
    _ = model(prompt, past_key_values=cache, last_position_only=True)
    tok = torch.tensor([[123]], device=device)
    for _ in range(2):
        _ = model(tok, past_key_values=cache, last_position_only=True)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(steps):
            _ = model(tok, past_key_values=cache, last_position_only=True)
        torch.cuda.synchronize()

    events = prof.key_averages()
    tot_cuda = sum(e.self_device_time_total for e in events) or 1.0
    top_ops = []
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
    del cache, prompt, tok
    torch.cuda.empty_cache()
    return top_ops


def run_model_suite(name: str, cfg: NeuratalConfig, *, quantize_w8a16: bool = False,
                    prefill_lens: list[int], decode_cases: list[dict],
                    do_profile: bool = False) -> dict:
    _cleanup()
    torch.manual_seed(42)
    model = NeuratalModel(cfg).to("cuda").eval()
    if quantize_w8a16:
        model = quantize_model_int8(model, inplace=True).eval()
    torch.cuda.synchronize()

    w_mib = model_memory_mib(model)
    print(f"\n=== [{name}] weights={w_mib:.2f} MiB ===", flush=True)

    prefills = {}
    for plen in prefill_lens:
        p = bench_prefill(model, plen)
        prefills[str(plen)] = p
        print(f"  prefill T={plen:4d}: {p['ttft_ms']:7.2f} ms | {p['prefill_tok_s']:9.1f} tok/s | "
              f"cache={p['cache_mib']:.1f} MiB | peak={p['peak_alloc_mib']:.1f} MiB", flush=True)

    decodes = {}
    for case in decode_cases:
        cname = case["name"]
        d = bench_decode(
            model,
            case["prompt_len"],
            case["gen_len"],
            experimental_cuda_graphs=case.get("cuda_graph", False),
            speculative=case.get("speculative", False),
        )
        decodes[cname] = d
        if d.get("supported"):
            print(f"  decode {cname:24s}: {d['decode_tok_s']:7.2f} tok/s ({d['ms_per_tok_decode']:.3f} ms/tok) | "
                  f"e2e={d['e2e_tok_s']:7.2f} tok/s | peak={d['peak_alloc_mib']:.1f} MiB", flush=True)
        else:
            print(f"  decode {cname:24s}: UNSUPPORTED ({d.get('error')})", flush=True)

    prof_ops = profile_decode_ops(model) if do_profile else []

    del model
    _cleanup()
    return {
        "weights_mib": w_mib,
        "kv_cache_quant": cfg.kv_cache_quant,
        "w8a16": quantize_w8a16,
        "prefill": prefills,
        "decode": decodes,
        "top_decode_ops": prof_ops,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    hw = get_hardware_info()
    print("=== HARDWARE ===", json.dumps(hw, indent=2), flush=True)

    results = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": hw,
        "suites": {},
    }

    dense_cases = [
        {"name": "eager_p128_g64", "prompt_len": 128, "gen_len": 64},
        {"name": "graph_p128_g64", "prompt_len": 128, "gen_len": 64, "cuda_graph": True},
        {"name": "eager_p1024_g128", "prompt_len": 1024, "gen_len": 128},
        {"name": "graph_p1024_g128", "prompt_len": 1024, "gen_len": 128, "cuda_graph": True},
        {"name": "spec_p128_g64", "prompt_len": 128, "gen_len": 64, "speculative": True},
    ]

    results["suites"]["dense_75m_bf16"] = run_model_suite(
        "dense_75m_bf16",
        build_dense_75m(kv_cache_quant="none"),
        prefill_lens=[128, 512, 2048],
        decode_cases=dense_cases,
        do_profile=True,
    )

    results["suites"]["dense_75m_bf16_int8kv"] = run_model_suite(
        "dense_75m_bf16_int8kv",
        build_dense_75m(kv_cache_quant="int8"),
        prefill_lens=[128, 512, 2048],
        decode_cases=[
            {"name": "eager_p128_g64", "prompt_len": 128, "gen_len": 64},
            {"name": "graph_p128_g64", "prompt_len": 128, "gen_len": 64, "cuda_graph": True},
            {"name": "eager_p1024_g128", "prompt_len": 1024, "gen_len": 128},
            {"name": "graph_p1024_g128", "prompt_len": 1024, "gen_len": 128, "cuda_graph": True},
        ],
    )

    results["suites"]["dense_75m_w8a16_bf16kv"] = run_model_suite(
        "dense_75m_w8a16_bf16kv",
        build_dense_75m(kv_cache_quant="none"),
        quantize_w8a16=True,
        prefill_lens=[128, 512, 2048],
        decode_cases=[
            {"name": "eager_p128_g64", "prompt_len": 128, "gen_len": 64},
            {"name": "graph_p128_g64", "prompt_len": 128, "gen_len": 64, "cuda_graph": True},
            {"name": "eager_p1024_g128", "prompt_len": 1024, "gen_len": 128},
        ],
        do_profile=True,
    )

    results["suites"]["dense_75m_w8a16_int8kv"] = run_model_suite(
        "dense_75m_w8a16_int8kv",
        build_dense_75m(kv_cache_quant="int8"),
        quantize_w8a16=True,
        prefill_lens=[128, 512, 2048],
        decode_cases=[
            {"name": "eager_p128_g64", "prompt_len": 128, "gen_len": 64},
            {"name": "eager_p1024_g128", "prompt_len": 1024, "gen_len": 128},
        ],
    )

    results["suites"]["moe_280m_a28m_bf16"] = run_model_suite(
        "moe_280m_a28m_bf16",
        build_moe_280m_a28m(kv_cache_quant="none"),
        prefill_lens=[128, 512],
        decode_cases=[
            {"name": "eager_p128_g64", "prompt_len": 128, "gen_len": 64},
            {"name": "graph_p128_g64", "prompt_len": 128, "gen_len": 64, "cuda_graph": True},
        ],
        do_profile=True,
    )

    results["suites"]["moe_280m_a28m_w8a16"] = run_model_suite(
        "moe_280m_a28m_w8a16",
        build_moe_280m_a28m(kv_cache_quant="none"),
        quantize_w8a16=True,
        prefill_lens=[128, 512],
        decode_cases=[
            {"name": "eager_p128_g64", "prompt_len": 128, "gen_len": 64},
        ],
    )

    results["suites"]["frontier_75m_bf16"] = run_model_suite(
        "frontier_75m_bf16",
        build_frontier_75m(kv_cache_quant="none"),
        prefill_lens=[128, 512, 2048],
        decode_cases=[
            {"name": "eager_p128_g64", "prompt_len": 128, "gen_len": 64},
            {"name": "eager_p512_g64", "prompt_len": 512, "gen_len": 64},
        ],
        do_profile=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved inference benchmark results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
