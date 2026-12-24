# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Empirical GPU proof suite for NTransformer v2.0.

Measures real hardware speed, VRAM, convergence, stability, and elastic slicing
quality on CUDA, and writes structured evidence to
``benchmarks/results/v2_proof_latest.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuratal import (
    ElasticSliceSpec,
    NeuratalConfig,
    NeuratalModel,
    generate,
    generate_speculative,
    get_frontier_preset,
    get_preset,
    quantize_model_int8,
    slice_model,
)
from neuratal.model.cache import HybridCache, KVCache
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import TokenDataset, train_validation_split
from neuratal.training.engine import TrainConfig, train
from neuratal.training.optim import build_optimizer


def build_repo_byte_corpus(max_bytes: int = 400_000) -> torch.Tensor:
    """Build a real deterministic text corpus from repository docs & Python sources."""
    root = Path(__file__).resolve().parents[1]
    chunks: list[bytes] = []
    for p in sorted(list((root / "neuratal").rglob("*.py")) + list((root / "docs").glob("*.md"))):
        try:
            chunks.append(p.read_bytes())
        except OSError:
            continue
        if sum(len(c) for c in chunks) >= max_bytes:
            break
    raw = b"\n".join(chunks)[:max_bytes]
    return torch.tensor(list(raw), dtype=torch.int64)


def eval_lm_loss(model: NeuratalModel, ds: TokenDataset, device: torch.device, max_batches: int = 8) -> float:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    with torch.no_grad():
        for idx in range(min(len(ds), max_batches)):
            item = ds[idx]
            ids = item["input_ids"].unsqueeze(0).to(device)
            labels = item["labels"].unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids, use_cache=False).logits.float()
                l = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="sum")
            tot_loss += float(l.item())
            tot_tok += labels.numel()
    return tot_loss / max(1, tot_tok)


def proof_1_training_and_kernels(device: torch.device) -> dict:
    print("\n=== PROOF 1: Training Speed, VRAM & Kernel Benchmarks ===")
    cfg75 = get_preset("75m").config
    ids = torch.randint(0, cfg75.vocab_size, (2, 512), device=device)
    labels = torch.randint(0, cfg75.vocab_size, (2, 512), device=device)
    res: dict = {
        "baseline_v14": {
            "train_75m_ms": 136.1,
            "train_75m_tok_s": 7526,
            "train_75m_peak_gib": 2.481,
            "train_75m_grad_ckpt_peak_gib": 2.481,
            "chunked_ce_ms": 76.09,
            "chunked_ce_peak_mib": 1157.5,
            "gdn_2l_prefill_ms": 107.8,
        }
    }

    # 1a. 75M train step (adamw, adamw with grad_ckpt, adamw_int8)
    for tag, opt_name, ckpt in [
        ("v2_75m_adamw", "adamw", False),
        ("v2_75m_adamw_grad_ckpt", "adamw", True),
        ("v2_75m_adamw_int8", "adamw_int8", False),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = NeuratalConfig.from_dict({**cfg75.to_dict(), "gradient_checkpointing": ckpt})
        m = NeuratalModel(cfg).to(device)
        opt = build_optimizer(m, name=opt_name, learning_rate=3e-4)

        def one_step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = m(ids, output_hidden_only=True, return_aux=True)
                l, n = chunked_linear_cross_entropy(
                    h, labels, m.output_projection.out_proj.weight, m.embed_tokens.embedding_weight
                )
                loss = l / n.clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        for _ in range(3):
            one_step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(8):
            one_step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 8 * 1e3
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        opt_mib = sum(
            v.numel() * v.element_size()
            for st in opt.state.values()
            for v in st.values()
            if torch.is_tensor(v)
        ) / 2**20
        res[tag] = {
            "ms": round(ms, 2),
            "tok_s": round(1024 / (ms / 1e3), 1),
            "peak_gib": round(peak_gib, 3),
            "opt_state_mib": round(opt_mib, 1),
        }
        print(f"  {tag:24s}: {ms:5.1f} ms ({1024/(ms/1e3):6.0f} tok/s), peak={peak_gib:.3f} GiB, opt={opt_mib:.1f} MiB")
        del m, opt
        torch.cuda.empty_cache()

    # 1b. Standalone Fused Triton Linear CE (N=1024, V=262k, F=64)
    h_ce = torch.randn(2, 512, 640, device=device, dtype=torch.bfloat16, requires_grad=True)
    op_ce = torch.randn(64, 640, device=device, dtype=torch.float32, requires_grad=True)
    emb_ce = torch.randn(262144, 64, device=device, dtype=torch.float32, requires_grad=True)
    for cs in (128, 256):
        for _ in range(3):
            h_ce.grad = op_ce.grad = emb_ce.grad = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, n = chunked_linear_cross_entropy(h_ce, labels, op_ce, emb_ce, chunk_size=cs)
                (l / n).backward()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(10):
            h_ce.grad = op_ce.grad = emb_ce.grad = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, n = chunked_linear_cross_entropy(h_ce, labels, op_ce, emb_ce, chunk_size=cs)
                (l / n).backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 10 * 1e3
        mib = torch.cuda.max_memory_allocated() / 2**20
        res[f"v2_ce_cs{cs}"] = {"ms": round(ms, 2), "peak_mib": round(mib, 1)}
        print(f"  v2_ce_cs{cs}             : {ms:5.2f} ms (was 76.09 ms -> {76.09/ms:.2f}x), peak={mib:.1f} MiB (was 1157.5 MiB)")
    del h_ce, op_ce, emb_ce
    torch.cuda.empty_cache()

    # 1c. WY-Chunkwise GDN 2L Prefill (B=2, T=512)
    gdn_cfg = NeuratalConfig(
        vocab_size=1024, hidden_size=512, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=8, intermediate_size=1408,
        embedding_size=64, max_position_embeddings=512, attention_type="gated_delta",
    )
    gdn_m = NeuratalModel(gdn_cfg).to(device, torch.bfloat16).eval()
    gids = torch.randint(0, 1024, (2, 512), device=device)
    with torch.no_grad():
        gdn_m.forward_hidden(gids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            gdn_m.forward_hidden(gids)
        torch.cuda.synchronize()
    gdn_ms = (time.perf_counter() - t0) / 10 * 1e3
    res["v2_gdn_2l_prefill_ms"] = round(gdn_ms, 2)
    print(f"  v2_gdn_2l_prefill       : {gdn_ms:5.2f} ms (was 107.8 ms -> {107.8/gdn_ms:.1f}x faster!)")
    del gdn_m
    torch.cuda.empty_cache()
    return res


def proof_2_convergence_and_stability(device: torch.device, corpus: torch.Tensor, tmp_dir: Path) -> dict:
    print("\n=== PROOF 2: Real-Text Convergence & Stability (AdamW vs Muon vs Frontier+Muon vs Int8AdamW) ===")
    train_ds, val_ds = train_validation_split(TokenDataset(corpus, sequence_length=128), val_fraction=0.1)
    res: dict = {}

    base_kw = dict(
        vocab_size=256, hidden_size=256, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=640,
        embedding_size=64, max_position_embeddings=256,
    )
    frontier_kw = dict(
        **base_kw,
        qk_norm=True, use_value_residual=True, attn_logit_softcap=50.0,
        final_logit_softcap=30.0, num_residual_streams=2, residual_init_scale=True,
    )

    runs = [
        ("baseline_adamw", base_kw, "adamw", 1e-3),
        ("baseline_muon", base_kw, "muon", 1e-3),
        ("frontier_muon", frontier_kw, "muon", 1e-3),
        ("frontier_int8_adamw", frontier_kw, "adamw_int8", 1e-3),
    ]
    for name, mkw, opt_name, lr in runs:
        torch.manual_seed(42)
        m = NeuratalModel(NeuratalConfig(**mkw)).to(device)
        tc = TrainConfig(
            batch_size=8, sequence_length=128, learning_rate=lr, min_lr_ratio=0.1,
            warmup_steps=10, weight_decay=0.05, grad_clip_norm=1.0,
            gradient_accumulation_steps=1, precision="bfloat16",
            optimizer=opt_name, scheduler="wsd", wsd_decay_steps=20,
            eval_every_steps=999, log_every_steps=20, checkpoint_every_steps=999,
            max_steps=80, out_dir=str(tmp_dir / name), device="cuda", seed=42,
        )
        t0 = time.perf_counter()
        m, hist = train(m, train_ds, None, tc)
        dt = time.perf_counter() - t0
        val_loss = eval_lm_loss(m, val_ds, device, max_batches=16)
        gnorms = [h["grad_norm"] for h in hist if "grad_norm" in h and h["grad_norm"] is not None]
        losses = [h["main_loss"] for h in hist if "main_loss" in h]
        res[name] = {
            "final_train_loss": round(losses[-1], 4),
            "val_loss": round(val_loss, 4),
            "max_grad_norm": round(max(gnorms), 4),
            "elapsed_s": round(dt, 2),
        }
        print(f"  {name:20s}: val_loss={val_loss:.4f}, train_loss={losses[-1]:.4f}, max_gnorm={max(gnorms):.2f}, time={dt:.2f}s")
        del m
        torch.cuda.empty_cache()
    return res


def proof_3_elastic_moe_slicing(device: torch.device, corpus: torch.Tensor, tmp_dir: Path) -> dict:
    print("\n=== PROOF 3: Elastic MoE Slicing Quality & 50B-A5B -> 25B-A2.5B Meta Verification ===")
    train_ds, val_ds = train_validation_split(TokenDataset(corpus, sequence_length=128), val_fraction=0.1)
    moe_cfg = NeuratalConfig(
        vocab_size=256, hidden_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=640,
        embedding_size=64, max_position_embeddings=256,
        num_experts=8, num_experts_per_token=2, expert_hidden_dim=384,
        router_type="topk", router_load_balancing="aux_loss",
        shared_expert=False,
        qk_norm=True, use_value_residual=True, residual_init_scale=True,
    )

    results: dict = {}
    for mode, elastic_flag in [("standard_moe", False), ("elastic_cotrained_moe", True)]:
        torch.manual_seed(7)
        m = NeuratalModel(moe_cfg).to(device)
        tc = TrainConfig(
            batch_size=8, sequence_length=128, learning_rate=3e-3, min_lr_ratio=0.1,
            warmup_steps=15, weight_decay=0.05, grad_clip_norm=1.0,
            gradient_accumulation_steps=1, precision="bfloat16",
            optimizer="adamw", elastic_training=elastic_flag,
            elastic_sub_configs=([ElasticSliceSpec(num_experts=4, top_k=1, expert_hidden_dim=192)] if elastic_flag else None),
            elastic_distill_coef=(0.1 if elastic_flag else 0.0),
            eval_every_steps=999, log_every_steps=100, checkpoint_every_steps=999,
            max_steps=200, out_dir=str(tmp_dir / mode), device="cuda", seed=7,
        )
        m, _ = train(m, train_ds, None, tc)
        full_val = eval_lm_loss(m, val_ds, device, max_batches=16)
        spec_half = ElasticSliceSpec(num_experts=4, top_k=1, expert_hidden_dim=192)
        sub_prefix = slice_model(m, spec_half, importance="prefix")
        sub_prefix_val = eval_lm_loss(sub_prefix, val_ds, device, max_batches=16)
        sub_mag = slice_model(m, spec_half, importance="magnitude")
        sub_mag_val = eval_lm_loss(sub_mag, val_ds, device, max_batches=16)
        results[mode] = {
            "full_100pct_val_loss": round(full_val, 4),
            "sliced_50pct_prefix_val_loss": round(sub_prefix_val, 4),
            "sliced_50pct_magnitude_val_loss": round(sub_mag_val, 4),
            "full_params": m.num_parameters(),
            "sliced_params": sub_prefix.num_parameters(),
        }
        print(
            f"  {mode:22s}: full_val={full_val:.4f} | 50%-prefix_val={sub_prefix_val:.4f} "
            f"| 50%-mag_val={sub_mag_val:.4f}"
        )
        del m, sub_prefix, sub_mag
        torch.cuda.empty_cache()

    # Self-Speculative Elastic Decoding speedup benchmark on 12-layer model (3-layer elastic draft vs 12-layer target)
    spec_cfg = NeuratalConfig(
        vocab_size=256, hidden_size=256, num_hidden_layers=12,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=640,
        embedding_size=64, max_position_embeddings=256,
        qk_norm=True, use_value_residual=True, residual_init_scale=True,
    )
    torch.manual_seed(11)
    ms = NeuratalModel(spec_cfg).to(device)
    draft_spec = ElasticSliceSpec.from_ratio(0.25, spec_cfg, slice_depth=True)  # 3 layers, 25% FFN
    tc_s = TrainConfig(
        batch_size=8, sequence_length=128, learning_rate=3e-3, min_lr_ratio=0.1,
        warmup_steps=10, weight_decay=0.05, grad_clip_norm=1.0,
        gradient_accumulation_steps=1, precision="bfloat16",
        optimizer="adamw", elastic_training=True,
        elastic_sub_configs=[draft_spec], elastic_distill_coef=0.1,
        eval_every_steps=999, log_every_steps=100, checkpoint_every_steps=999,
        max_steps=120, out_dir=str(tmp_dir / "elastic_12l"), device="cuda", seed=11,
    )
    ms, _ = train(ms, train_ds, None, tc_s)
    ms = ms.to(torch.bfloat16).eval()
    prompt = val_ds[0]["input_ids"][:32].unsqueeze(0).to(device)
    with torch.inference_mode():
        _ = generate(ms, prompt, max_new_tokens=16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref_gen = generate(ms, prompt, max_new_tokens=48)
        torch.cuda.synchronize()
        dt_eager = time.perf_counter() - t0
        t0 = time.perf_counter()
        spec_gen, spec_stats = generate_speculative(
            ms, prompt, max_new_tokens=48, draft_slice=draft_spec,
            num_speculative_tokens=4, return_stats=True,
        )
        torch.cuda.synchronize()
        dt_spec = time.perf_counter() - t0
    results["self_speculative_elastic"] = {
        "greedy_bitwise_equal": bool(torch.equal(ref_gen, spec_gen)),
        "eager_tok_s": round(48 / dt_eager, 1),
        "speculative_tok_s": round(48 / dt_spec, 1),
        **spec_stats,
    }
    print(
        f"  Self-Speculative Elastic (12L->3L): exact={torch.equal(ref_gen, spec_gen)}, "
        f"accept_rate={spec_stats['acceptance_rate']*100:.1f}%, "
        f"tok/target_call={spec_stats['tokens_per_target_call']:.2f}, "
        f"eager={48/dt_eager:.1f} vs spec={48/dt_spec:.1f} tok/s"
    )
    del ms
    torch.cuda.empty_cache()

    # Meta-device 50B-A5B -> 25B-A2.5B proof
    p50 = get_frontier_preset("frontier-50b-a5b")
    with torch.device("meta"):
        m50 = NeuratalModel(p50.config)
    sub25_half = slice_model(m50, ElasticSliceSpec.from_ratio(0.5, p50.config))
    sub25_exact = slice_model(
        m50,
        ElasticSliceSpec(num_experts=35, top_k=3, expert_hidden_dim=3328, shared_expert_hidden_dim=512),
    )
    results["meta_50b_a5b_to_25b_a25b"] = {
        "parent_total": p50.parameter_count,
        "parent_active": p50.active_parameter_count,
        "half_ratio_total": sub25_half.parameter_breakdown()["total"],
        "half_ratio_active": sub25_half.parameter_breakdown()["active_per_token"],
        "exact_25b_a25b_total": sub25_exact.parameter_breakdown()["total"],
        "exact_25b_a25b_active": sub25_exact.parameter_breakdown()["active_per_token"],
    }
    print(
        f"  Meta 50B-A5B: total={p50.parameter_count/1e9:.2f}B active={p50.active_parameter_count/1e9:.2f}B "
        f"-> 50% slice: total={sub25_exact.parameter_breakdown()['total']/1e9:.2f}B "
        f"active={sub25_exact.parameter_breakdown()['active_per_token']/1e9:.2f}B"
    )
    return results


class StandardUntiedLlamaBaseline(nn.Module):
    """Standard untied full-width Transformer baseline (e.g., Llama-style) for fair VRAM comparison."""

    def __init__(self, vocab: int, D: int, L: int, H: int, H_kv: int, I: int, max_pos: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, D)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "qkv": nn.Linear(D, (H + 2 * H_kv) * (D // H), bias=False),
                "o": nn.Linear(D, D, bias=False),
                "gu": nn.Linear(D, 2 * I, bias=False),
                "down": nn.Linear(I, D, bias=False),
                "n1": nn.RMSNorm(D),
                "n2": nn.RMSNorm(D),
            })
            for _ in range(L)
        ])
        self.norm = nn.RMSNorm(D)
        self.lm_head = nn.Linear(D, vocab, bias=False)
        self.H, self.H_kv, self.hd = H, H_kv, D // H
        self.max_pos = max_pos

    def forward_decode_vram(self, ids: torch.Tensor, kv_len: int) -> torch.Tensor:
        B, T = ids.shape
        x = self.embed(ids)
        k_caches = [torch.zeros(B, self.H_kv, self.max_pos, self.hd, device=ids.device, dtype=x.dtype) for _ in self.layers]
        v_caches = [torch.zeros(B, self.H_kv, self.max_pos, self.hd, device=ids.device, dtype=x.dtype) for _ in self.layers]
        for idx, l in enumerate(self.layers):
            h = l["n1"](x)
            qkv = l["qkv"](h)
            q, k, v = qkv.split([self.H * self.hd, self.H_kv * self.hd, self.H_kv * self.hd], dim=-1)
            q = q.view(B, T, self.H, self.hd).transpose(1, 2)
            k = k.view(B, T, self.H_kv, self.hd).transpose(1, 2)
            v = v.view(B, T, self.H_kv, self.hd).transpose(1, 2)
            k_caches[idx][:, :, :T] = k
            v_caches[idx][:, :, :T] = v
            att = F.scaled_dot_product_attention(q, k_caches[idx][:, :, :T], v_caches[idx][:, :, :T], is_causal=True, enable_gqa=True)
            x = x + l["o"](att.transpose(1, 2).reshape(B, T, -1))
            g, u = l["gu"](l["n2"](x)).chunk(2, dim=-1)
            x = x + l["down"](F.silu(g) * u)
        return self.lm_head(self.norm(x[:, -1:, :]))


def proof_4_inference_vram_and_speed(device: torch.device) -> dict:
    print("\n=== PROOF 4: Inference VRAM vs Standard Transformer & Decode tok/s ===")
    res: dict = {}

    # 4a. Head-to-head VRAM at matched geometry (D=640, L=14, H=10, H_kv=2, I=1728, V=262144, ctx=4096)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    std = StandardUntiedLlamaBaseline(262_144, 640, 14, 10, 2, 1728, 4096).to(device, torch.bfloat16).eval()
    prompt = torch.randint(0, 262_144, (1, 128), device=device)
    with torch.inference_mode():
        _ = std.forward_decode_vram(prompt, 4096)
    torch.cuda.synchronize()
    std_peak_mib = torch.cuda.max_memory_allocated() / 2**20
    del std
    torch.cuda.empty_cache()

    # NTransformer v2 BF16 (factorized tied embeddings + shared RoPE)
    cfg75_bf16 = NeuratalConfig.from_dict({
        **get_preset("75m").config.to_dict(),
        "max_position_embeddings": 4096,
        "cache_capacity": 4096,
        "dtype": "bfloat16",
    })
    torch.cuda.reset_peak_memory_stats()
    m_bf16 = NeuratalModel(cfg75_bf16).to(device).eval()
    with torch.inference_mode():
        _ = m_bf16(prompt, past_key_values=KVCache(cfg75_bf16), last_position_only=True)
    torch.cuda.synchronize()
    nt_bf16_peak_mib = torch.cuda.max_memory_allocated() / 2**20

    # NTransformer v2 Hybrid GDN:GQA + INT8 KV Cache
    cfg_hyb = NeuratalConfig.from_dict({
        **cfg75_bf16.to_dict(),
        "attention_type": "hybrid",
        "hybrid_gdn_ratio": 3,
        "kv_cache_quant": "int8",
    })
    del m_bf16
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m_hyb = NeuratalModel(cfg_hyb).to(device).eval()
    with torch.inference_mode():
        _ = m_hyb(prompt, past_key_values=HybridCache(cfg_hyb), last_position_only=True)
    torch.cuda.synchronize()
    nt_hyb_int8kv_peak_mib = torch.cuda.max_memory_allocated() / 2**20

    # NTransformer v2 W8A16 INT8 Weights + INT8 KV Cache
    m_hyb_q = quantize_model_int8(m_hyb).eval()
    del m_hyb
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        _ = m_hyb_q(prompt, past_key_values=HybridCache(cfg_hyb), last_position_only=True)
    torch.cuda.synchronize()
    nt_w8_int8kv_peak_mib = torch.cuda.max_memory_allocated() / 2**20
    del m_hyb_q
    torch.cuda.empty_cache()

    res["vram_comparison_mib"] = {
        "standard_untied_llama_bf16": round(std_peak_mib, 1),
        "ntransformer_v2_bf16": round(nt_bf16_peak_mib, 1),
        "ntransformer_v2_hybrid_int8kv": round(nt_hyb_int8kv_peak_mib, 1),
        "ntransformer_v2_w8a16_int8kv": round(nt_w8_int8kv_peak_mib, 1),
        "savings_bf16_pct": round((1 - nt_bf16_peak_mib / std_peak_mib) * 100, 1),
        "savings_w8_int8kv_pct": round((1 - nt_w8_int8kv_peak_mib / std_peak_mib) * 100, 1),
    }
    print(
        f"  VRAM (75M-class, ctx=4096): Standard Untied={std_peak_mib:.1f} MiB | "
        f"NTransformer BF16={nt_bf16_peak_mib:.1f} MiB (-{res['vram_comparison_mib']['savings_bf16_pct']}%) | "
        f"Hybrid+INT8KV={nt_hyb_int8kv_peak_mib:.1f} MiB | "
        f"W8A16+INT8KV={nt_w8_int8kv_peak_mib:.1f} MiB (-{res['vram_comparison_mib']['savings_w8_int8kv_pct']}%)"
    )

    # 4b. Decode speed (Eager vs Fixed Graph Decode vs Speculative)
    m75 = NeuratalModel(get_preset("75m").config).to(device, torch.bfloat16).eval()
    with torch.inference_mode():
        _ = generate(m75, prompt, max_new_tokens=16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = generate(m75, prompt, max_new_tokens=128)
    torch.cuda.synchronize()
    dt_eager = time.perf_counter() - t0
    eager_peak = torch.cuda.max_memory_allocated() / 2**20

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = generate(m75, prompt, max_new_tokens=128, experimental_cuda_graphs=True)
    torch.cuda.synchronize()
    dt_graph = time.perf_counter() - t0
    graph_peak = torch.cuda.max_memory_allocated() / 2**20

    res["decode_75m_bf16"] = {
        "baseline_v14_eager_tok_s": 305.0,
        "baseline_v14_eager_peak_mib": 316.1,
        "baseline_v14_graph_tok_s": 511.7,
        "baseline_v14_graph_peak_mib": 444.2,
        "v2_eager_tok_s": round(128 / dt_eager, 1),
        "v2_eager_peak_mib": round(eager_peak, 1),
        "v2_graph_tok_s": round(128 / dt_graph, 1),
        "v2_graph_peak_mib": round(graph_peak, 1),
    }
    print(
        f"  Decode 75M BF16 (128 tok): eager={128/dt_eager:.1f} tok/s ({eager_peak:.1f} MiB) | "
        f"graph={128/dt_graph:.1f} tok/s ({graph_peak:.1f} MiB, was 511.7 tok/s / 444.2 MiB)"
    )
    return res


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_v2_proof.py requires CUDA")
    device = torch.device("cuda")
    print(f"Running NTransformer v2.0 Empirical Proof Suite on {torch.cuda.get_device_name(0)}")

    tmp_dir = Path("/tmp/ntransformer_v2_proof")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    corpus = build_repo_byte_corpus()

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "proof_1_training_and_kernels": proof_1_training_and_kernels(device),
        "proof_2_convergence_and_stability": proof_2_convergence_and_stability(device, corpus, tmp_dir),
        "proof_3_elastic_moe_slicing": proof_3_elastic_moe_slicing(device, corpus, tmp_dir),
        "proof_4_inference_vram_and_speed": proof_4_inference_vram_and_speed(device),
    }

    out_path = Path(__file__).resolve().parent / "results" / "v2_proof_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full proof report to {out_path}")


if __name__ == "__main__":
    main()
