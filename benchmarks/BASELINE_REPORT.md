# NTransformer v2.0.0 Baseline Performance Report

- **Timestamp (UTC):** 2026-12-11T17:11:10Z
- **Git Commit:** `d1cac14` (`perf/training-optimization`)
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` / `7.625 GiB` usable, CC `8.9`, 24 SMs, `32 MiB` L2), Intel Core i7-12700H, `14 GiB` RAM, Linux 7.0
- **Software:** Python `3.14.4`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `92600`, Triton `3.9.0`, BF16 `True`, SDPA Flash GQA `Verified True`
- **Real Corpus:** `1,200,000` real tokens from `enwiki`, `tr_wiki2`, `en_books` tokenized with real `NTokenizer v0.3` (`ntokenizer-0.3-256k.ntok`, `vocab_size=262,144`)
- **Raw Data:** [`benchmarks/baseline.json`](baseline.json)

## 1. Step & Phase Profiler Baseline

| Benchmark | Step (ms) | Steps/s | Tokens/s | Peak VRAM (GiB) | GPU Util | Fwd (ms) | CE (ms) | Bwd (ms) | Clip (ms) | Opt (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_75m_b4_t1024_adamw` | 167.72 | 5.96 | 24,421.2 | 2.325 | 93.9% | 27.52 | **71.08** | 54.60 | 4.56 | 9.53 |
| `dense_75m_b2_t512_muon` | 123.12 | 8.12 | 8,316.8 | 1.540 | 98.1% | 8.41 | 18.29 | 15.74 | 4.47 | **75.93** |
| `dense_75m_b2_t512_int8adamw` | 118.11 | 8.47 | 8,670.0 | 1.193 | 87.4% | 8.31 | 18.23 | 15.68 | 4.49 | **71.58** |
| `frontier_75m_gdn_mhc_muon` | 314.75 | 3.18 | 3,253.4 | 2.767 | **74.4%** | **78.80** | 18.48 | **103.44** | 5.71 | **101.70** |
| `moe_280m_a28m_b4_t512_adamw` | 213.74 | 4.68 | 19,163.8 | 4.638 | **64.9%** | **61.53** | **61.73** | **59.71** | 7.34 | 13.05 |
| `moe_1b_a100m_b2_t512_int8` | 968.03 | 1.03 | 4,231.3 | 5.783 | **54.8%** | **181.44** | 71.87 | **403.36** | 13.96 | **259.02** |

## 2. Real End-to-End Training Baseline (`engine.train` on Real NTokenizer v0.3 Corpus)

| Real Training Run | Steps | Tokens | Wall (s) | Eff. Tok/s | Peak VRAM (GiB) | Train Loss | Final Val Loss | Val PPL | Max Grad Norm | Resume |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `real_dense_75m_adamw` | 60 | 245,760 | 12.49 | 19,681.0 | 2.068 | 10.359 -> 9.791 | 8.8816 | 7,198.03 | 2.35 | OK |
| `real_moe_280m_a28m_adamw` | 40 | 163,840 | 13.54 | 12,100.7 | 4.992 | 12.110 -> 9.442 | 9.5515 | 14,065.16 | 2.69 | — |
| `real_frontier_75m_muon` | 40 | 163,840 | 40.86 | 4,010.2 | 3.101 | 12.399 -> 9.407 | 9.5388 | 13,888.48 | 12.75 | — |

## 3. Ranked Primary Bottlenecks Identified by Profiler

1. **Cross-Entropy Head (`42.4%` of Dense 75M step = `71.08 ms`, `61.73 ms` in 280M MoE):** Materializes `[chunk, 262144]` logits in HBM (6+ HBM passes = ~14 GB/step) plus 16× FP32 `grad_emb_unit.add_` calls. **Fix:** Zero-logit Triton Cut Cross-Entropy (never materializes `[N, V]` in HBM; single-write `d_E` + `d_x` in Tensor Cores).
2. **Optimizers (`MuonAdamW = 75.93 ms` / `61.7%`; `Int8AdamW = 71.58 ms` / `60.6%`; `1B Int8AdamW = 259.02 ms`):** `MuonAdamW` uses non-contiguous transposes, unfused `add`/`mul` instead of `baddbmm`, and per-param Python loops for AdamW groups & momentum; `Int8AdamW` runs 20+ PyTorch ops/param with temporary FP32 dequant buffers. **Fix:** Fused Triton blockwise `Int8AdamW` kernel + `baddbmm`/contiguous/fused-AdamW/`_foreach` `MuonAdamW`.
3. **MoE Dispatch (`GPU Util 54.8%–64.9%`, `181.4 + 403.4 ms` in 1B MoE):** `offsets.tolist()` forces a hard CPU-GPU sync per MoE layer + Python loop over 36 experts launches 600+ tiny GEMMs and 2,200+ `copy_` ops. **Fix:** Zero-sync `torch._grouped_mm` grouped expert execution.
4. **Frontier Architecture (`frontier_75m`: `78.8 + 103.4 ms` trunk vs `8.4 + 15.7 ms` GQA = `7.5×` slower!):** `GatedDeltaNetAttention` casts all 7 projection weights to `.float()` every step and runs pure-PyTorch chunk loop + `RMSNorm2d`; `MHCSublayer` launches 20 `logsumexp`/sub kernels per sublayer; `attn_logit_softcap` disables Flash Attention for O(T²) FP32 attention. **Fix:** BF16 fused GDN projections + Triton `RMSNorm` + optimized WY chunk scan, fused Triton register-resident Sinkhorn-Knopp (`mHC`), and Flash/Triton softcap attention.
5. **Training Loop, Grad Clip, Cross-Block Fusion & Data Pipeline:** Unconditional `_foreach_mul_` in `clip_grad_norm_` (`4.5–14 ms`), unfused post-MLP residual add + next-layer `attention_norm`, per-sample Python `DataLoader` indexing, and optional `torch.compile` support.
