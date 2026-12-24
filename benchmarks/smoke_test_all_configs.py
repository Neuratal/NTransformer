# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Per-config training + inference smoke tests & A100-80GB-SXM4 training time estimates.

Covers:
  - Existing workloads: dense_75m_bf16, dense_75m_w8a16_int8kv,
    moe_280m_a28m_bf16, moe_280m_a28m_w8a16, frontier_75m_bf16
  - Requested MoE scale configs (vocab_size=262_144, embedding_size=64):
    1B-A100M, 500M-A50M, 370M-A37M, 220M-A22M

Usage:
    .venv/bin/python benchmarks/smoke_test_all_configs.py --out benchmarks/smoke_test_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.benchmark_inference_suite import (
    build_dense_75m,
    build_frontier_75m,
    build_moe_280m_a28m,
    model_memory_mib,
)
from benchmarks.benchmark_perf_suite import build_moe_1b_a100m, load_real_ntok_corpus
from neuratal import (
    NeuratalConfig,
    NeuratalModel,
    create_cache,
    generate,
    parameter_breakdown_meta,
    quantize_model_int8,
)
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import TokenDataset
from neuratal.training.engine import fast_clip_grad_norm_
from neuratal.training.optim import build_optimizer

V = 262_144
A100_BF16_PEAK_TFLOPS = 312.0  # NVIDIA A100-80GB-SXM4 dense BF16 Tensor Core spec


def build_moe_500m_a50m() -> NeuratalConfig:
    return NeuratalConfig(
        vocab_size=262_144,
        hidden_size=512,
        embedding_size=64,
        num_hidden_layers=10,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=36,
        num_experts_per_token=2,
        expert_hidden_dim=864,
        shared_expert=True,
        shared_expert_hidden_dim=192,
        router_type="sigmoid_topk",
        router_load_balancing="aux_free",
        qk_norm=True,
        use_value_residual=True,
        max_position_embeddings=1024,
        dtype="bfloat16",
        gradient_checkpointing=True,
    )


def build_moe_370m_a37m() -> NeuratalConfig:
    return NeuratalConfig(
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
        dtype="bfloat16",
    )


def build_moe_220m_a22m() -> NeuratalConfig:
    return NeuratalConfig(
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
        dtype="bfloat16",
    )


def _cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def measure_empirical_bf16_gemm_peak() -> float:
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 20
    tflops = (2 * (4096 ** 3)) / dt / 1e12
    del a, b
    _cleanup()
    return round(tflops, 2)


def run_training_smoke(
    name: str,
    cfg: NeuratalConfig,
    corpus_tokens: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    optimizer_name: str,
    steps: int = 8,
    model_dtype: torch.dtype = torch.bfloat16,
    active_params: int,
    rtx4060_gemm_peak_tflops: float,
) -> dict:
    _cleanup()
    device = torch.device("cuda")
    torch.manual_seed(42)
    model = NeuratalModel(cfg).to(device=device, dtype=model_dtype)
    opt = build_optimizer(model, name=optimizer_name, learning_rate=6e-4, weight_decay=0.1)
    op_w = model.output_projection.out_proj.weight if model.output_projection.out_proj is not None else None
    emb_w = model.embed_tokens.embedding_weight
    softcap = cfg.final_logit_softcap

    ds = TokenDataset(corpus_tokens, seq_len)
    batches = []
    for i in range(steps + 2):
        items = [ds[(i * batch_size + j) % len(ds)] for j in range(batch_size)]
        ids = torch.stack([it["input_ids"] for it in items]).to(device)
        lbl = torch.stack([it["labels"] for it in items]).to(device)
        batches.append((ids, lbl))

    losses: list[float] = []
    step_ms: list[float] = []
    try:
        for s in range(steps + 2):
            ids, lbl = batches[s]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, moe_stats = model(ids, output_hidden_only=True, return_aux=True)
                l, n = chunked_linear_cross_entropy(h, lbl, op_w, emb_w, softcap=softcap)
                main_loss = l / n.clamp_min(1)
                loss = main_loss
                if moe_stats is not None:
                    if moe_stats.aux_loss is not None:
                        loss = loss + moe_stats.aux_loss
                    if moe_stats.z_loss is not None:
                        loss = loss + moe_stats.z_loss
            loss.backward()
            fast_clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_moe_biases()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1e3
            if s >= 2:  # first 2 steps compile/warmup
                step_ms.append(dt_ms)
            losses.append(float(main_loss.detach().item()))
    finally:
        peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        del model, opt, batches, ds
        _cleanup()

    med_ms = statistics.median(step_ms)
    toks_per_step = batch_size * seq_len
    tok_s = toks_per_step / (med_ms / 1000.0)
    # Standard 6*N_active*D FLOPs (note: gradient_checkpointing=True adds ~2*N_active recompute)
    flops_per_tok = (8.0 if cfg.gradient_checkpointing else 6.0) * active_params
    achieved_tflops = (flops_per_tok * tok_s) / 1e12
    achieved_6n_tflops = (6.0 * active_params * tok_s) / 1e12
    mfu_pct = 100.0 * achieved_tflops / max(1e-6, rtx4060_gemm_peak_tflops)

    return {
        "supported": True,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "optimizer": optimizer_name,
        "model_dtype": str(model_dtype).replace("torch.", ""),
        "gradient_checkpointing": bool(cfg.gradient_checkpointing),
        "steps_timed": len(step_ms),
        "loss_step_1": round(losses[0], 4),
        "loss_final": round(losses[-1], 4),
        "all_finite": all(torch.isfinite(torch.tensor(losses)).tolist()),
        "loss_decreased": losses[-1] < losses[0],
        "median_step_ms": round(med_ms, 2),
        "tokens_per_sec": round(tok_s, 1),
        "peak_vram_mib": peak_mib,
        "achieved_6n_tflops": round(achieved_6n_tflops, 2),
        "achieved_effective_tflops": round(achieved_tflops, 2),
        "rtx4060_mfu_pct": round(mfu_pct, 1),
    }


@torch.inference_mode()
def run_inference_smoke(
    name: str,
    cfg: NeuratalConfig,
    *,
    quantize_w8a16: bool = False,
    prompt_len: int = 64,
    gen_len: int = 32,
) -> dict:
    _cleanup()
    device = torch.device("cuda")
    torch.manual_seed(42)
    d = cfg.to_dict()
    d["dtype"] = "bfloat16"
    d["gradient_checkpointing"] = False
    icfg = NeuratalConfig.from_dict(d)
    model = NeuratalModel(icfg).to(device).eval()
    if quantize_w8a16:
        model = quantize_model_int8(model, inplace=True).eval()
    w_mib = model_memory_mib(model)

    prompt = torch.randint(0, V, (1, prompt_len), device=device)
    cache = create_cache(model.config)
    for _ in range(2):
        cache.reset()
        logits = model(prompt, past_key_values=cache, last_position_only=True).logits
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache.reset()
    logits = model(prompt, past_key_values=cache, last_position_only=True).logits
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1e3
    finite_logits = bool(torch.isfinite(logits).all().item())
    del cache

    # Eager decode
    for _ in range(2):
        _ = generate(model, prompt, max_new_tokens=gen_len)
    torch.cuda.synchronize()
    eager_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        out_eager = generate(model, prompt, max_new_tokens=gen_len)
        torch.cuda.synchronize()
        eager_times.append((time.perf_counter() - t0) * 1e3)
    eager_e2e_ms = statistics.median(eager_times)
    eager_decode_ms = max(1e-3, eager_e2e_ms - ttft_ms)

    # CUDA Graph decode
    torch.cuda.reset_peak_memory_stats()
    graph_ok = True
    graph_match = None
    graph_decode_tok_s = None
    graph_e2e_tok_s = None
    try:
        for _ in range(2):
            _ = generate(model, prompt, max_new_tokens=gen_len, experimental_cuda_graphs=True)
        torch.cuda.synchronize()
        g_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            out_graph = generate(model, prompt, max_new_tokens=gen_len, experimental_cuda_graphs=True)
            torch.cuda.synchronize()
            g_times.append((time.perf_counter() - t0) * 1e3)
        graph_match = bool(torch.equal(out_eager, out_graph))
        g_e2e_ms = statistics.median(g_times)
        g_dec_ms = max(1e-3, g_e2e_ms - ttft_ms)
        graph_decode_tok_s = round(gen_len / (g_dec_ms / 1000.0), 2)
        graph_e2e_tok_s = round(gen_len / (g_e2e_ms / 1000.0), 2)
    except Exception as exc:
        graph_ok = False
        graph_match = f"error: {exc}"

    peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    del model, prompt
    _cleanup()

    return {
        "weights_mib": w_mib,
        "prefill_ttft_ms": round(ttft_ms, 2),
        "finite_logits": finite_logits,
        "eager_decode_tok_s": round(gen_len / (eager_decode_ms / 1000.0), 2),
        "eager_e2e_tok_s": round(gen_len / (eager_e2e_ms / 1000.0), 2),
        "graph_supported": graph_ok,
        "graph_decode_tok_s": graph_decode_tok_s,
        "graph_e2e_tok_s": graph_e2e_tok_s,
        "eager_vs_graph_match": graph_match,
        "peak_infer_vram_mib": peak_mib,
    }


def _fmt_dur(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    if seconds < 3600:
        return f"{seconds / 60:.2f}m"
    if seconds < 86400:
        return f"{seconds / 3600:.2f}h"
    return f"{seconds / 86400:.2f}d"


def compute_a100_estimates(name: str, total_params: int, active_params: int, literal_tokens: int) -> dict:
    budgets = {
        f"literal_{literal_tokens // 1_000_000}M": literal_tokens,
        "chinchilla_20x_active": 20 * active_params,
        "chinchilla_20x_total": 20 * total_params,
        "10B_tokens": 10_000_000_000,
        "20B_tokens": 20_000_000_000,
        "100B_tokens": 100_000_000_000,
    }
    rows = {}
    for b_name, tokens in budgets.items():
        total_flops = 6.0 * active_params * tokens  # standard 6 * N_active * D
        scenarios = {}
        for n_gpus in (1, 8):
            for mfu in (0.35, 0.45):
                eff_flops_s = n_gpus * A100_BF16_PEAK_TFLOPS * 1e12 * mfu
                sec = total_flops / eff_flops_s
                scenarios[f"{n_gpus}xA100_mfu{int(mfu*100)}"] = {
                    "seconds": round(sec, 2),
                    "readable": _fmt_dur(sec),
                    "tok_s": round(tokens / sec, 0),
                }
        rows[b_name] = {"tokens": tokens, "total_petaflops": round(total_flops / 1e15, 3), "scenarios": scenarios}
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gemm_peak = measure_empirical_bf16_gemm_peak()
    print(f"Empirical RTX 4060 Laptop BF16 GEMM peak: {gemm_peak} TFLOPS", flush=True)
    corpus_tokens, _ = load_real_ntok_corpus()

    configs = [
        ("dense_75m_bf16", build_dense_75m(), {"train": True, "bs": 4, "seq": 512, "opt": "adamw", "w8": False}),
        ("dense_75m_w8a16_int8kv", build_dense_75m(kv_cache_quant="int8"), {"train": False, "w8": True}),
        ("moe_280m_a28m_bf16", build_moe_280m_a28m(), {"train": True, "bs": 4, "seq": 512, "opt": "adamw", "w8": False}),
        ("moe_280m_a28m_w8a16", build_moe_280m_a28m(), {"train": False, "w8": True}),
        ("frontier_75m_bf16", build_frontier_75m(), {"train": True, "bs": 2, "seq": 512, "opt": "muon", "w8": False}),
        ("moe_1b_a100m", build_moe_1b_a100m(), {"train": True, "bs": 2, "seq": 512, "opt": "adamw_int8", "w8": False, "lit_tok": 100_000_000}),
        ("moe_500m_a50m", build_moe_500m_a50m(), {"train": True, "bs": 2, "seq": 512, "opt": "adamw_int8", "w8": False, "lit_tok": 50_000_000}),
        ("moe_370m_a37m", build_moe_370m_a37m(), {"train": True, "bs": 4, "seq": 512, "opt": "adamw", "w8": False, "lit_tok": 37_000_000}),
        ("moe_220m_a22m", build_moe_220m_a22m(), {"train": True, "bs": 4, "seq": 512, "opt": "adamw", "w8": False, "lit_tok": 22_000_000}),
    ]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rtx4060_empirical_bf16_gemm_tflops": gemm_peak,
        "a100_80gb_sxm4_bf16_peak_tflops": A100_BF16_PEAK_TFLOPS,
        "configs": {},
        "a100_estimates": {},
    }

    for name, cfg, spec in configs:
        bd = parameter_breakdown_meta(cfg)
        print(f"\n=== [{name}] total={bd['total']/1e6:.2f}M active={bd['active_per_token']/1e6:.2f}M ===", flush=True)
        train_res = None
        if spec["train"]:
            train_res = run_training_smoke(
                name, cfg, corpus_tokens,
                batch_size=spec["bs"], seq_len=spec["seq"], optimizer_name=spec["opt"],
                active_params=bd["active_per_token"], rtx4060_gemm_peak_tflops=gemm_peak,
            )
            print(
                f"  TRAIN: {train_res['median_step_ms']} ms/step | {train_res['tokens_per_sec']} tok/s | "
                f"VRAM={train_res['peak_vram_mib']} MiB | loss {train_res['loss_step_1']}->{train_res['loss_final']} "
                f"(finite={train_res['all_finite']}, dec={train_res['loss_decreased']}) | "
                f"6N={train_res['achieved_6n_tflops']} TFLOPS (MFU={train_res['rtx4060_mfu_pct']}%)",
                flush=True,
            )
        infer_res = run_inference_smoke(name, cfg, quantize_w8a16=spec["w8"])
        print(
            f"  INFER: weights={infer_res['weights_mib']} MiB | TTFT={infer_res['prefill_ttft_ms']} ms | "
            f"eager={infer_res['eager_decode_tok_s']} tok/s | graph={infer_res['graph_decode_tok_s']} tok/s | "
            f"match={infer_res['eager_vs_graph_match']} | VRAM={infer_res['peak_infer_vram_mib']} MiB",
            flush=True,
        )
        report["configs"][name] = {
            "parameter_breakdown": bd,
            "training_smoke": train_res,
            "inference_smoke": infer_res,
        }
        if "lit_tok" in spec:
            report["a100_estimates"][name] = compute_a100_estimates(
                name, bd["total"], bd["active_per_token"], spec["lit_tok"]
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved smoke test + A100 estimates -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
