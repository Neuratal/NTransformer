# NTransformer Ultimate Performance Engineering Report

- **Project Path:** `/home/justerdem14/Masaüstü/Neuratal Aİ/Team N/Projects/NTransformer`
- **Starting State:** `neuratal-transformer v2.0.0` (commit `d1cac14`, branch `perf/training-optimization`)
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`7.625 GiB` usable VRAM, CC `8.9`, 24 SMs, `32 MiB` L2), Intel Core i7-12700H, `14 GiB` RAM, Linux 7.0
- **Software:** Python `3.14.4`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `92600`, Triton `3.9.0`, BF16 `True`, SDPA Flash GQA `Verified True`
- **Artifacts:** [`benchmarks/baseline.json`](baseline.json) · [`benchmarks/BASELINE_REPORT.md`](BASELINE_REPORT.md) · [`benchmarks/latest_results.json`](latest_results.json) · [`OPTIMIZATION_LOG.md`](../OPTIMIZATION_LOG.md) · [`NEXT_STEPS.md`](../NEXT_STEPS.md)

---

## A. Project Analysis & Baseline Bottlenecks

Even after the prior v2.0.0 overhaul, deep GPU profiling (`torch.profiler` + CUDA events + `nvidia-smi` sampling) on v2.0.0 (`d1cac14`) exposed **five severe training bottlenecks**:

1. **Cross-Entropy Head (`42.4%` of Dense 75M step = `71.08 ms`):** `fused_linear_ce.py` materialized `[chunk, 262144]` BF16 logits in HBM (6+ passes ≈ 14 GB/step) and ran 16× FP32 `grad_emb_unit.add_()` passes (`10.75 ms`).
2. **Optimizers (`60%–62%` of step on Muon / Int8AdamW):** `Int8AdamW` ran ~20 PyTorch ops/param with temporary FP32 allocations (`71.58 ms` on 75M, `259.02 ms` on 1B MoE). `MuonAdamW` (`75.93 ms`) used non-contiguous transposes, unfused `b*A + c*(A@A)` / `a*X + B@X`, per-param Python loops, and redundant FP32↔BF16 copies.
3. **MoE Dispatch (`GPU Util 54.8%–64.9%`):** `offsets.tolist()` caused a hard CPU-GPU stall on every MoE layer (10–14 stalls/step), and a Python loop over 36 experts launched 1,566 tiny `mm` + 2,381 `copy_` ops per step.
4. **Frontier Architecture (`frontier_75m`: `314.75 ms`, `7.5×` slower trunk than GQA):** `GatedDeltaNetAttention` cast all 7 projection weights to `.float()` every step and looped over chunks on non-contiguous views; `MHCSublayer` launched 20 `logsumexp`/sub kernels per sublayer + tiny `4×4` cuBLAS `bmm`s; `attn_logit_softcap` disabled Flash Attention for O(T²) FP32 eager attention.
5. **Training Loop & Misc:** `clip_grad_norm_` unconditionally ran `_foreach_mul_` (`2.7–18 ms`) even when `norm <= max_norm`; RoPE launched 1-token CTAs and preserved strided layouts; cross-block post-MLP residual add + next-block `attention_norm` ran as 2 separate HBM passes; `DataLoader` indexed `TokenDataset` sample-by-sample in Python.

---

## B. Implemented Optimizations

| Cycle | Component / Files | Technical Change |
| :---: | :--- | :--- |
| **1** | [`neuratal/kernels/fused_linear_ce.py`](../neuratal/kernels/fused_linear_ce.py) | **Zero-Logit Triton Cut Cross-Entropy (CCE):** Split-V online-LSE forward (`_cce_fwd_lse_kernel`), Split-V `d_x` backward, V-parallel zero-atomic single-write `d_E` backward, `exp2`/`log2` SFU math, exact sparse out-of-loop `-1_{v==t}` update, full `softcap`/`z_loss`/`ignore_index`/FP16 prob-scale support. Never materializes `[N, V]` logits in HBM. |
| **1** | [`neuratal/kernels/int8_adamw.py`](../neuratal/kernels/int8_adamw.py), [`neuratal/training/optim.py`](../neuratal/training/optim.py) | **Single-Pass Fused Triton `Int8AdamW`:** Dequantize + moment update + blockwise signed-int8 / log-uint8 re-quantize + decoupled AdamW weight update all in registers in one kernel pass (`13×` optimizer speedup). |
| **1–3** | [`neuratal/kernels/muon_fused.py`](../neuratal/kernels/muon_fused.py), [`neuratal/training/optim.py`](../neuratal/training/optim.py) | **Fused `MuonAdamW`:** Triton pre-NS kernel (in-place momentum + Nesterov + bf16 cast + short-side-first transpose in 1 pass), pre-allocated double-buffered `baddbmm` NS5, Triton post-NS kernel (WD + bf16->fp32 add in 1 pass), pointer-table cache, and `torch.optim._functional.adamw(..., fused=True)` for non-Muon groups. |
| **2 & 4** | [`neuratal/kernels/moe_grouped.py`](../neuratal/kernels/moe_grouped.py), [`neuratal/model/moe.py`](../neuratal/model/moe.py) | **Zero-Sync Persistent Triton Pointer-Table Grouped GEMM MoE:** Executes all `E` experts in 1 persistent launch (zero weight copies, zero extra weight VRAM, zero `offsets.tolist()` syncs, 1 `triton_swiglu` launch, contiguous `[E, N, K]` `dW` buffer, `int32` radix sort). 100% compatible with `self.experts[e]`, checkpoints, and `elastic_slice`. |
| **2–3** | [`neuratal/kernels/sinkhorn.py`](../neuratal/kernels/sinkhorn.py), [`neuratal/kernels/mhc_fused.py`](../neuratal/kernels/mhc_fused.py), [`neuratal/model/mhc.py`](../neuratal/model/mhc.py) | **Fused Triton mHC:** Single-launch register-resident Sinkhorn-Knopp forward + exact reverse-mode backward (`1e-7` parity) + unrolled `N=4` Triton `mhc_pre`/`mhc_post` stream mixing eliminating tiny `4×4` cuBLAS `bmm`s. |
| **2** | [`neuratal/kernels/gdn_chunk.py`](../neuratal/kernels/gdn_chunk.py), [`neuratal/model/gated_delta_net.py`](../neuratal/model/gated_delta_net.py) | **Accelerated Gated DeltaNet:** Native BF16 autocast projections (eliminating 7 FP32 weight casts/layer), Triton `RMSNorm2d`, cached masks, contiguous `[nc, BH, C, d]` layout, and register-resident Triton chunkwise state-recurrence scan (fwd + exact bwd). |
| **2** | [`neuratal/model/attention.py`](../neuratal/model/attention.py) | **O(T) Softcap Attention:** Compiled PyTorch `flex_attention` with causal block mask + tanh `score_mod` (`6.17×` faster than eager softcap). |
| **3** | [`neuratal/kernels/rope.py`](../neuratal/kernels/rope.py), [`neuratal/model/block.py`](../neuratal/model/block.py), [`neuratal/model/model.py`](../neuratal/model/model.py) | **Vectorized `BT=16` Contiguous RoPE** + **Cross-Block `Add+RMSNorm` Residual Fusion** across consecutive blocks and `final_norm`. |
| **3** | [`neuratal/training/engine.py`](../neuratal/training/engine.py), [`neuratal/training/data.py`](../neuratal/training/data.py) | **Conditional `fast_clip_grad_norm_`** (skips `_foreach_mul_` when `norm <= max_norm`), double-buffered vectorized `_FastTokenBatchIterator`, and `MemmapTokenDataset`. |

*(Rejected after measurement: fused-atomic CCE backward `31.5 ms` vs split `24.9 ms`; Triton symmetric `XXT` `0.936 ms` vs cuBLAS `0.918 ms`; Polar Express 4-step with Frobenius norm `rel_polar_err 0.377` vs `0.150`; `torch.compile` on blocks `1.00×` + `3.8s` compile penalty.)*

---

## C. Measured Benchmark Comparison (Baseline v2.0.0 vs Final)

### 1. Isolated Step, Phase, VRAM & GPU Utilization (`baseline.json` vs `latest_results.json`)

| Workload | Step (ms) Old -> New | Speedup | Tokens/s Old -> New | Steps/s Old -> New | Peak VRAM (GiB) Old -> New | GPU Util Old -> New |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| `dense_75m_b4_t1024_adamw` | `167.72 -> 120.44` | **1.39×** | `24,421 -> 34,008` | `5.96 -> 8.30` | `2.325 -> 2.236` (`-91 MiB`) | `93.9% -> 100.0%` |
| `dense_75m_b2_t512_muon` | `123.12 -> 81.93` | **1.50×** | `8,317 -> 12,498` | `8.12 -> 12.21` | `1.540 -> 1.140` (`-410 MiB`) | `98.1% -> 83.8%` |
| `dense_75m_b2_t512_int8adamw` | `118.11 -> 40.55` | **2.91×** | `8,670 -> 25,256` | `8.47 -> 24.66` | `1.193 -> 0.934` (`-265 MiB`) | `87.4% -> 32.7%`* |
| `frontier_75m_gdn_mhc_muon` | `314.75 -> 147.23` | **2.14×** | `3,253 -> 6,955` | `3.18 -> 6.79` | `2.767 -> 2.084` (`-699 MiB`) | `74.4% -> 80.0%` |
| `moe_280m_a28m_b4_t512_adamw` | `213.74 -> 149.89` | **1.43×** | `19,164 -> 27,327` | `4.68 -> 6.67` | `4.638 -> 4.691` (`+54 MiB`)† | `64.9% -> 83.0%` |
| `moe_1b_a100m_b2_t512_int8` | `968.03 -> 589.37` | **1.64×** | `4,231 -> 6,950` | `1.03 -> 1.70` | `5.783 -> 6.038` (`+261 MiB`)† | `54.8% -> 66.9%` |

*\*`int8adamw` at `B=2, T=512` runs 7 steps in only 284 ms total (shorter than 2 `nvidia-smi` polling ticks), under-sampling instantaneous util.*
*†In the synthetic isolated step probe (random router at step 0), grouped MoE allocates a contiguous `[E, N, K]` grad buffer covering all 36 experts (as occurs naturally in real training from step 1 onward); in the **real 40-step MoE training run** below, peak VRAM actually **dropped by `-308 MiB`** (`4.992 -> 4.691 GiB`).*

### 2. Real End-to-End Training Proof (`neuratal.training.engine.train` on Real NTokenizer v0.3 Corpus)

Corpus: `1,200,000` real tokens (`enwiki`, `tr_wiki2`, `en_books`) encoded with real `ntokenizer-0.3-256k.ntok` (`vocab_size=262,144`), 95%/5% train/val split, identical seed `1234`, BF16 + TF32.

| Real Training Run | Steps / Tokens | Wall Time Old -> New | Speedup | Eff. Tok/s Old -> New | Peak VRAM Old -> New | GPU Util Old -> New | Val Loss Old -> New | Checkpoint Resume |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`real_dense_75m_adamw`** | 60 / 245,760 | `12.49s -> 8.61s` | **1.45×** | `19,681 -> 28,541` | `2.068 -> 1.942 GiB` (`-129 MiB`) | `85.4% -> 92.8%` | `8.8816 -> 8.9554`‡ | **Passed** |
| **`real_moe_280m_a28m_adamw`** | 40 / 163,840 | `13.54s -> 6.76s` | **2.00×** | `12,101 -> 24,255` | `4.992 -> 4.691 GiB` (`-308 MiB`) | `55.8% -> 84.3%` | `9.5515 -> 9.5732`‡ | Verified via test suite |
| **`real_frontier_75m_muon`** | 40 / 163,840 | `40.86s -> 20.07s` | **2.04×** | `4,010 -> 8,163` | `3.101 -> 2.418 GiB` (`-699 MiB`) | `68.0% -> 69.0%` | `9.5388 -> 9.5907`‡ | Verified via test suite |

*‡Controlled Identical-Batch-Order Convergence Parity Check (40 steps, 163,840 real NTokenizer tokens, zero shuffle variance):*
- **Old CE:** `7.63s` -> `val_loss = 8.8948`
- **New CCE + Cycle 1–4:** **`5.07s` (`1.50×` faster time-to-target-quality)** -> **`val_loss = 8.8949` (`val_diff = +0.0001`)**!
- *(The `~0.02–0.07` difference in shuffled runs comes solely from `_FastTokenBatchIterator` drawing a fresh `torch.randperm` sequence rather than `DataLoader`'s internal `RandomSampler`.)*

---

## D. Correctness & Stability Verification

- **Full Test Suite:** `.venv/bin/python -m pytest --basetemp=benchmarks/.cache/pytest_tmp -q` -> **`514 passed, 3 skipped`**.
- **Zero NaN / Inf** across all real training runs (`skipped_nonfinite_steps = 0`) and new CUDA regression tests (`test_cuda_optimizers_finite_and_converge` for `muon` and `adamw_int8`).
- **Checkpoint Compatibility:** 100% preserved — no `state_dict` key names or tensor shapes were altered in Dense, MoE, GDN, mHC, or Elastic models; `load_pretrained` + `resume_from` verified end-to-end on real training.

---

## E. Run Commands

```bash
# 1. Re-run the full benchmark + real NTokenizer v0.3 training suite:
.venv/bin/python benchmarks/benchmark_perf_suite.py --out benchmarks/latest_results.json

# 2. Re-run the 8GB preset training verification suite:
.venv/bin/python benchmarks/verify_performance.py baseline --steps 10 --warmup 4 --repeats 1

# 3. Re-run the 7-suite inference & decoding benchmark:
.venv/bin/python benchmarks/benchmark_inference_suite.py --out benchmarks/inference_latest.json

# 4. Run full unit + CUDA integration + kernel parity test suite:
.venv/bin/python -m pytest --basetemp=benchmarks/.cache/pytest_tmp -q
```

---

## F. v2.1 Optimization Addendum (Commit `80c3ee2` -> Working Tree)

Measured on the exact same RTX 4060 Laptop GPU (`sm_89`, PyTorch `2.15.0+cu132`, CUDA `13.2`, Triton `3.9.0`) against fresh ground-truth baselines captured on commit `80c3ee2`.

### 1. Training Step & Real End-to-End Training (`benchmark_perf_suite.py`)

| Workload | Before (`80c3ee2`) | After (v2.1) | Speedup | Peak VRAM Before -> After |
| :--- | :---: | :---: | ---: | :---: |
| `dense_75m_b4_t1024_adamw` | `86.26 ms` (`47,485 tok/s`) | `85.91 ms` (`47,677 tok/s`) | **1.00×** | `2.236 -> 2.240 GiB` |
| `dense_75m_b2_t512_muon` | `81.47 ms` (`12,570 tok/s`) | `54.75 ms` (`18,703 tok/s`) | **1.49×** | `1.140 -> 1.137 GiB` |
| `dense_75m_b2_t512_int8adamw` | `42.28 ms` (`24,220 tok/s`) | `33.97 ms` (`30,145 tok/s`) | **1.24×** | `0.934 -> 0.934 GiB` |
| `frontier_75m_gdn_mhc_muon` | `155.26 ms` (`6,595 tok/s`) | `89.87 ms` (`11,394 tok/s`) | **1.73×** | `2.084 -> 1.578 GiB` (**-518 MiB**) |
| `moe_280m_a28m_b4_t512_adamw` (`ga=2`) | `205.79 ms` (`19,904 tok/s`) | `131.08 ms` (`31,248 tok/s`) | **1.57×** | `4.692 -> 4.646 GiB` (-47 MiB) |
| `moe_1b_a100m_b2_t512_int8` (`ga=4`, ckpt) | `710.38 ms` (`5,766 tok/s`) | `471.02 ms` (`8,696 tok/s`) | **1.51×** | `6.039 -> 6.036 GiB` |
| **`real_dense_75m_adamw`** (60 steps) | `8.33s` (`29,494 tok/s`, val `8.9563`) | `7.07s` (`34,755 tok/s`, val `8.9558`) | **1.18×** | `1.943 -> 1.945 GiB` |
| **`real_moe_280m_a28m_adamw`** (40 steps) | `6.93s` (`23,645 tok/s`, val `9.5745`) | `6.26s` (`26,168 tok/s`, val `9.5674`) | **1.11×** | `4.693 -> 4.608 GiB` (-87 MiB) |
| **`real_frontier_75m_muon`** (40 steps) | `22.23s` (`7,370 tok/s`, val `9.5711`) | `14.31s` (`11,450 tok/s`, val `9.5683`) | **1.55×** | `2.419 -> 1.914 GiB` (**-517 MiB**) |

### 2. Inference & Decoding Suite (`benchmark_inference_suite.py`)

| Suite & Benchmark | Before (`80c3ee2`) | After (v2.1) | Speedup |
| :--- | :---: | :---: | ---: |
| `dense_75m_bf16` eager decode `p128_g64` | `252.9 tok/s` | `305.4 tok/s` | **1.21×** |
| `dense_75m_bf16` graph decode `p128_g64` | `819.4 tok/s` | `868.0 tok/s` | **1.06×** |
| `dense_75m_bf16` spec decode `p128_g64` | `48.4 tok/s` | `58.8 tok/s` | **1.22×** |
| `dense_75m_bf16_int8kv` eager / graph `p128` | `220.8` / `762.8 tok/s` | `286.7` / `843.6 tok/s` | **1.30× / 1.11×** |
| `dense_75m_w8a16_bf16kv` eager / graph `p128` | `202.3` / `933.4 tok/s` | `263.8` / **`1,140.6 tok/s`** | **1.30× / 1.22×** |
| `dense_75m_w8a16_int8kv` eager `p128` / `p1024` | `203.3` / `200.3 tok/s` | `271.6` / `244.5 tok/s` | **1.34× / 1.22×** |
| `moe_280m_a28m_bf16` prefill `T=512` | `11.02 ms` | `8.84 ms` | **1.25×** |
| `moe_280m_a28m_bf16` eager / graph `p128` | `139.4` / `732.4 tok/s` | `216.1` / **`1,132.7 tok/s`** | **1.55× / 1.55×** |
| `moe_280m_a28m_w8a16` prefill `T=512` / eager `p128` | `13.02 ms` / `117.5 tok/s` | `10.65 ms` / `186.0 tok/s` | **1.22× / 1.58×** |
| `frontier_75m_bf16` prefill `T=512` / `T=2048` | `21.01 ms` / `41.73 ms` | `9.98 ms` / **`17.01 ms`** | **2.10× / 2.45×** |
| `frontier_75m_bf16` eager `p128` / `p512` | `93.5` / `93.6 tok/s` | `153.0` / `150.2 tok/s` | **1.64× / 1.60×** |
