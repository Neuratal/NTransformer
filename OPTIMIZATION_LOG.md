# NTransformer Performance Engineering Log

Tracks every optimization cycle, hypothesis, implementation, failed/reverted experiment, correctness verification, and measured delta against `benchmarks/baseline.json` (v2.0.0, commit `d1cac14`).

## Baseline (`d1cac14`, v2.0.0)
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`7.625 GiB`, CC 8.9, 24 SMs, `32 MiB` L2), i7-12700H, `14 GiB` RAM
- **Stack:** Python `3.14.4`, PyTorch `2.15.0+cu132`, CUDA `13.2`, Triton `3.9.0`, SDPA Flash GQA verified `True`
- **Real Corpus:** `1,200,000` real tokens from `enwiki`, `tr_wiki2`, `en_books` via real `NTokenizer v0.3` (`262,144` vocab)
- **Raw Data:** `benchmarks/baseline.json`, `benchmarks/BASELINE_REPORT.md`

---

## Cycle 1 — Zero-Logit Cut Cross-Entropy + Fused Triton Int8AdamW + MuonAdamW First Pass
- **Bottlenecks targeted:**
  1. Cross-Entropy (`71.08 ms` = 42.4% of Dense 75M step) materialized `[chunk, 262144]` logits in HBM (6+ passes = ~14 GB/step) and ran 16× FP32 `grad_emb_unit.add_()`.
  2. `Int8AdamW.step()` (`71.58 ms` on 75M, `259.02 ms` on 1B MoE) ran ~20 PyTorch ops/param with temporary FP32 dequant allocations.
  3. `MuonAdamW.step()` (`75.93 ms` on 75M) used non-contiguous transposes, unfused `b*A + c*(A@A)` / `a*X + B@X`, and per-param Python loops.
- **Changes:**
  - `neuratal/kernels/fused_linear_ce.py`: Implemented Zero-Logit Triton Cut Cross-Entropy (`_cce_fwd_lse_kernel`, `_cce_bwd_dx_kernel`, `_cce_bwd_de_kernel`) with Split-V L2-friendly tiling, `exp2`/`log2` fast SFU math, out-of-loop exact sparse `-1_{v==t}` update, `softcap` + `z_loss` + `ignore_index`, and FP16 probability scaling.
  - `neuratal/kernels/int8_adamw.py`: Single-pass register-resident Triton blockwise Int8AdamW kernel.
  - `neuratal/training/optim.py`: Wired Triton `Int8AdamW`, contiguous `baddbmm` Newton-Schulz, and fused AdamW for non-Muon groups.
- **Experiments rejected:**
  - Fused single-pass `dx+dE` CCE backward with staggered `tl.atomic_add`: `31.48 ms` vs split zero-atomic `24.94 ms` (`1.26×` slower due to register pressure & atomic traffic) -> **Rejected**.
- **Measured Results (Cycle 1 vs Baseline):**
  - `dense_75m_b4_t1024_adamw`: `167.72 ms -> 119.71 ms` (**1.40×**), VRAM `2.325 -> 2.168 GiB` (`-161 MiB`).
  - `dense_75m_b2_t512_int8adamw`: `118.11 ms -> 40.11 ms` (**2.94×**; opt `71.58 -> 5.52 ms` = **13.0×**!), VRAM `1.193 -> 0.917 GiB` (`-283 MiB`).
  - `moe_1b_a100m_b2_t512_int8`: `968.03 ms -> 688.93 ms` (**1.41×**; opt `259.02 -> 19.63 ms` = **13.2×**!).
  - `dense_75m_b2_t512_muon`: `123.12 ms -> 93.97 ms` (**1.31×**).
- **Parity:** All 6 CCE configs (`bf16`/`fp16`, `F=32/64/128`, `softcap`, `z_loss`) verified vs FP32 reference; Triton `Int8AdamW` vs CPU 5-step max diff `7.15e-07`.

---

## Cycle 2 — Zero-Sync Persistent Triton Pointer-Table Grouped GEMM MoE + Fused Sinkhorn + Triton GDN Chunk Scan + FlexAttention Softcap
- **Bottlenecks targeted (from Cycle 1 re-profile):**
  1. MoE (`moe_280m`: GPU util `49.7%`, `1,566 mm` + `2,381 copy_` + 10 `offsets.tolist()` syncs/step; `moe_1b`: GPU util `48.0%`, `fwd+bwd = 605 ms`).
  2. Frontier 75M (`fwd=77.8 ms, bwd=110.7 ms`): FP32 weight casts in GDN projections, 1,292 `bmm` + 3,654 `copy_` from Python chunk loop and 20-launch Sinkhorn, O(T²) FP32 softcap attention.
- **Changes:**
  - `neuratal/kernels/moe_grouped.py` + `neuratal/model/moe.py`: Persistent zero-sync Triton pointer-table grouped GEMM (0 weight copies, 0 extra weight VRAM, 100% `self.experts[e]`/`state_dict`/`elastic_slice` compatible, 1 `triton_swiglu` launch instead of `E` launches).
  - `neuratal/kernels/sinkhorn.py` + `neuratal/model/mhc.py`: Single-launch register-resident Triton Sinkhorn-Knopp forward + exact reverse-mode backward (`1e-7` parity).
  - `neuratal/kernels/gdn_chunk.py` + `neuratal/model/gated_delta_net.py`: Native BF16 autocast projections, Triton `RMSNorm2d`, cached masks, contiguous `[nc, BH, C, d]` layout, fused Triton GDN state-recurrence scan (`num_stages=1` for RTX 4060 101 KB SRAM).
  - `neuratal/model/attention.py`: Compiled PyTorch `flex_attention` for causal `attn_logit_softcap` (`6.17×` faster O(T) attention).
- **Measured Results (Cycle 2 vs Cycle 1 / Baseline):**
  - `moe_280m_a28m_b4_t512_adamw`: `213.74 -> 187.04 -> 165.27 ms` (**1.29×**; GPU util `64.9% -> 87.6%`).
  - `moe_1b_a100m_b2_t512_int8`: `968.03 -> 688.93 -> 563.50 ms` (**1.72×**; GPU util `54.8% -> 72.6%`).
  - `frontier_75m_gdn_mhc_muon`: `314.75 -> 274.69 -> 245.28 ms` (**1.28×**), VRAM `2.767 -> 2.083 GiB` (`-700 MiB`).
- **Parity:** 114/114 MoE/Frontier/GDN/Attention tests passed; MoE grouped Triton vs Ref `out_rel=0.00e+00`, `dx_rel=0.00e+00`, `max_dw_rel=1.67e-03`.

---

## Cycle 3 — Fused Triton mHC Mixing + Fused Triton Muon Pre/Post + Vectorized RoPE + Cross-Block Fusion + Conditional Grad Clip + Fast Token Loader
- **Bottlenecks targeted (from Cycle 2 re-profile & micro-profiler):**
  1. `mHC.pre` + `mHC.post` (`28 × 1.61 ms = 45.1 ms` in Frontier 75M) called cuBLAS `bmm` on `4×4` matrices (below Tensor Core minimum, 346 tiny `bmm` + 1,525 `copy_`).
  2. `MuonAdamW.step()` still spent `~22.8 ms` on FP32 `updates` alloc, `torch.stack`, `transpose.contiguous()`, `orthos.to(fp32)`, and separate `_foreach_mul_`/`_foreach_add_`.
  3. `rope.py` launched 1-token CTAs (`40,960` CTAs) and preserved non-contiguous strides.
  4. `clip_grad_norm_` unconditionally launched `_foreach_mul_` even when `grad_norm <= max_norm`.
  5. `DataLoader` indexed `TokenDataset` sample-by-sample in Python.
- **Changes:**
  - `neuratal/kernels/mhc_fused.py` + `neuratal/model/mhc.py`: Register-resident unrolled `N=4` Triton `mhc_pre` and `mhc_post` fwd+bwd kernels (zero `bmm`, 4× less HBM reads).
  - `neuratal/kernels/muon_fused.py` + `neuratal/training/optim.py`: Fused Triton `muon_prep_nesterov_bf16` (updates momentum + casts + transposes in 1 pass), pre-allocated double-buffered `baddbmm` NS5, fused Triton `muon_apply_update` (WD + bf16->fp32 add in 1 pass), plus pointer-table caching.
  - `neuratal/kernels/rope.py`: Vectorized `BT=16` RoPE writing contiguous `[B, H, T, D]` directly for Flash SDPA.
  - `neuratal/model/block.py` + `neuratal/model/model.py`: Cross-block `residual + mlp_out` fused into next block's `attention_norm` (and `final_norm`).
  - `neuratal/training/engine.py` + `neuratal/training/data.py`: `fast_clip_grad_norm_` (skips `_foreach_mul_` when `norm <= max_norm`), double-buffered vectorized `_FastTokenBatchIterator`, and `MemmapTokenDataset`.
  - `neuratal/model/moe.py`: `int32` radix sort for router `argsort`.
- **Experiments tested & rejected:**
  - **Symmetric Triton `X @ X^T` (`sym64`)**: `0.936 ms` vs cuBLAS `bmm` `0.918 ms` (`0.98×`) -> **Rejected**, kept cuBLAS `bmm`.
  - **Polar Express 4-step with Frobenius norm**: faster (`14.95 ms` vs `18.48 ms`) but degraded orthogonality (`rel_polar_err 0.377` vs `0.150`) -> **Rejected**, kept exact pre-allocated NS5.
  - **`torch.compile` on `NeuratalBlock`**: `119.56 ms` vs `119.00 ms` eager (`1.00×` + `3.8s` compile cost) because all block ops are already hand-fused Triton/cuBLAS/FlashAttention -> **Not forced on**.
- **Real-Training Bug Caught & Fixed:**
  - Real training of `real_frontier_75m_muon` caught step-2 NaN caused by calling low-level `torch._fused_adamw_` with `step=0` (without incrementing `state_steps`, causing `0/0` bias-correction div-by-zero). Replaced with `torch.optim._functional.adamw(..., fused=True)` and added CUDA regression test `test_cuda_optimizers_finite_and_converge`.

---

## Cycle 4 — Contiguous MoE `dW` Buffer (Zero H2D Pointer Sync) & Convergence Parity Verification
- **Change:** `neuratal/kernels/moe_grouped.py` replaced 36× per-expert `empty_like` + synchronous H2D `dw_ptrs` copy with a single contiguous `[E, N_out, K_in]` buffer (`_grouped_gemm_bwd_dw_contig_kernel`) + zero-copy `.unbind(0)`.
- **Tile sweep:** Verified `BM=64, BN=64, BK=64, num_warps=4, num_stages=3` is optimal on RTX 4060 (`0.458 ms fwd, 0.437 ms dW` vs `0.585 ms` for `BN=128`).
- **Final Real-Training Verification (`benchmarks/latest_results.json`):**
  - `real_dense_75m_adamw`: `12.49s -> 8.61s` (**1.45×**), `peak 2.068 -> 1.942 GiB`, GPU util `85.4% -> 92.8%`, `resume=True`.
  - `real_moe_280m_a28m_adamw`: `13.54s -> 6.76s` (**2.00×**), `peak 4.992 -> 4.691 GiB`, GPU util `55.8% -> 84.3%`.
  - `real_frontier_75m_muon`: `40.86s -> 20.07s` (**2.04×**), `peak 3.101 -> 2.418 GiB` (`-699 MiB`).
  - **Identical-batch-order 40-step convergence parity (163,840 real NTokenizer tokens):** Old CE `val_loss=8.8948` (`7.63s`) vs New CCE `val_loss=8.8949` (`5.07s`, **1.50× faster**, `val_diff = +0.0001`).
- **Full Test Suite:** **`514 passed, 3 skipped`**.
