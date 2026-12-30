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

---

## v2.1 Performance Engineering Campaign (Cycles 1–7 on top of `80c3ee2`)

Fresh ground-truth baselines were captured on commit `80c3ee2` (same RTX 4060 Laptop GPU, PyTorch `2.15.0+cu132`, CUDA `13.2`, Triton `3.9.0`) across `benchmark_perf_suite.py`, `verify_performance.py`, and `benchmark_inference_suite.py`.

### Campaign Cycle 1 — Muon NS5 Zero-Copy Symmetric Poly + Universal Fused Clip Scaling
- **Files:** `neuratal/kernels/muon_fused.py`, `neuratal/kernels/int8_adamw.py`, `neuratal/training/optim.py`, `neuratal/training/engine.py`
- **Changes:**
  - Folded clip `grad_scale` and Frobenius `norm_sq` atomic accumulation directly into `_muon_prep_nesterov_bf16_kernel`.
  - Added symmetric Triton `_sym_xxt_bf16_kernel` (`B*M*N <= 20M`), fused symmetric polynomial `_sym_poly_aa_bf16_kernel` (`B_eff = a*I + b*A + c*A^2`), and zero-copy `triton_ns5_short_first(...)` replacing `torch.baddbmm` (eliminating 40–103 `Memcpy DtoD` calls taking `6.1–8.4 ms`).
  - Wired `defer_clip_scale` across all three CUDA optimizers (`Int8AdamW`, `MuonAdamW`, and fused `torch.optim.AdamW` via 0-D `_clip_inv_scale_buf`/`_clip_found_inf_buf`).
  - Hoisted per-group scalar precomputations in `Int8AdamW` (`triton_int8_adamw_step_fast`).
- **Rejected:** Multi-tensor pointer-table `Int8AdamW` (both `blk2t` and binary-search variants regressed real training due to dynamic `p.grad` pointer table rebuilds + synchronous H2D copies vs asynchronous per-tensor kernels already at `225 GB/s` HBM roofline).

### Campaign Cycle 2 — Cut Cross-Entropy v2 + Full-Width cuBLAS `addmm_`
- **Files:** `neuratal/kernels/fused_linear_ce.py`
- **Changes:**
  - Per-kernel optimal RTX 4060 tiles (`F<=32` / `F==64`), `EVEN_K` unmasked loads, interior unmasked loops, and folded `eff_lse2` + single `GO_ptr` load when `HAS_Z_LOSS=False` (`1.20×–1.21×` faster factorized CCE).
  - Adaptive 64 MiB logits chunk budget + cuBLAS `grad_emb_unit.addmm_(logits.t(), x)` for full-width (`F > 128`) bf16 models (`37.59 -> 17.16 ms` = **2.19×** on `N=4096, V=32768, F=768`, `-100 MiB` VRAM).
- **Rejected:** Single-pass zero-atomic L2-resident fused `dx+dE` CCE backward (`13.08 ms` vs `9.74 ms` tuned split).

### Campaign Cycle 3 — MoE Grouped GEMM v2 + Zero-Atomic Permute/Combine + In-Place `ga > 1` `dW` Accum
- **Files:** `neuratal/kernels/moe_grouped.py`, `neuratal/model/moe.py`, `neuratal/training/engine.py`
- **Changes:**
  - Adaptive `GROUP_M` L2-swizzled tiles + `EVEN_K`/`EVEN_N` for `fwd`, `bwd_dx` (`11.10 -> 5.36 ms`, **2.07×**), and `bwd_dw` (fixing `BK=256` padding waste on `K_in=384` while preserving `BK=256` on `K_in % 256 == 0`).
  - Zero-atomic inverse-permutation Triton kernels (`triton_moe_inv_perm`, `triton_moe_gather`, `triton_moe_weighted_combine`) replacing `index_select` backward atomics, `contrib`, `new_zeros`, and `index_add` (**3.1×** faster, FP32-exact `de=0.0, dw=7.6e-6`).
  - Safe opt-in `moe_inplace_grad_accum` (`ACCUM=True` directly into micro-batch 0's contiguous `[E, N_out, K_in]` `dw_all` storage on single-GPU `ga > 1`, guarded against DDP, backward hooks, `autograd.grad`, and `elastic_training`), saving `11.4 ms` on `moe_280m ga=4` and eliminating 720–1,536 `aten::add_` kernels.
  - Skipped `MoEStats` when `not need_stats and not compute_aux` and wrapped detached diagnostics in `torch.no_grad()`.

### Campaign Cycle 4 — Core Attention & Block Fusions
- **Files:** `neuratal/kernels/rmsnorm.py`, `neuratal/kernels/rope.py`, `neuratal/kernels/qkv_prep.py`, `neuratal/model/attention.py`
- **Changes:**
  - Fused residual `grad_h` accumulation (`HAS_GRAD_H`) + `EVEN_D` + tuned `group_size`/`num_warps` into `_rmsnorm_bwd_kernel` (eliminates 28× `CUDAFunctor_add` kernels).
  - Single-launch fused Q+K RoPE in both forward and backward in `rope.py`.
  - New `triton_qkv_prep` (`BT=32`, `SINGLE_TILE` fast path) fusing QKV unpack + QK-RMSNorm + RoPE + value-residual blend and direct `d_qkv` backward (**9.34×** faster on `moe_280m` QKV prep, `-1.52 ms` fwd+bwd, `-40 to -100 MiB` VRAM).

### Campaign Cycle 5 — Frontier Architecture Acceleration (GDN WY Schur-Inverse + Fused mHC)
- **Files:** `neuratal/kernels/gdn_wy.py`, `neuratal/model/gated_delta_net.py`, `neuratal/kernels/mhc_fused.py`, `neuratal/kernels/sinkhorn.py`, `neuratal/model/mhc.py`, `neuratal/model/block.py`, `neuratal/model/graph_decode.py`
- **Changes:**
  - `triton_gdn_wy_prep`: single-launch register-resident L2-norm + sigmoid + cumsum + 6-stage block-recursive Schur-complement inversion `T = (I + A)^{-1}` + analytical backward `dA = -tril_{-1}(T^T dT T^T)` (zero cuSOLVER, zero permute/pad copies, `1.0e-6..4.4e-6` FP32 parity even on padded `T=70`/`T=19` and aligned keys).
  - `triton_gdn_out_norm_gate`: single-launch unchunk + `RMSNorm2d * silu(gate_raw)` (fwd + bwd). Combined GDN layer speedup: **7.17×** (`5.797 -> 0.808 ms` BF16).
  - Fused mHC kernels: `triton_mhc_summary_norm`, `triton_mhc_coeffs` (with `BM=1` for decode), and `triton_mhc_pre_rmsnorm` (`3.9e-7` FP32 parity).
  - `frontier_75m_gdn_mhc_muon`: `155.26 -> 89.87 ms` (**1.73×**, `-518 MiB` VRAM); `real_frontier_75m_muon`: `22.23s -> 14.31s` (**1.55×**, `-516 MiB` VRAM).

### Campaign Cycle 6 — Inference & Decoding Overhaul
- **Files:** `neuratal/kernels/decode_gemv.py`, `neuratal/kernels/qkv_prep.py`, `neuratal/kernels/kv_decode.py`, `neuratal/kernels/moe_grouped.py`, `neuratal/model/mlp.py`, `neuratal/model/moe.py`, `neuratal/model/output.py`, `neuratal/model/quant.py`, `neuratal/model/cache.py`, `neuratal/model/attention.py`, `neuratal/model/graph_decode.py`, `neuratal/model/generation.py`, `neuratal/model/speculative.py`
- **Changes:**
  - Fused `M=1` BF16/W8A16 `gate_up + SwiGLU` GEMV (**5.33×** vs cuBLAS+SwiGLU) with zero-copy elastic slicing (eliminating `torch.cat` of MLP weights during speculative drafting).
  - Fused `M=1` `lm_head` GEMV + softcap with direct zero-copy `project_1tok_into` into `GraphDecodeSession._static_logits` and in-graph greedy `argmax`.
  - Tuned W8A16 `M=1` GEMV (`bn=4, bk=256, nw=2`, **2×+** faster) and MoE decode `gate_up_swiglu` (`bi=8, bk=256`).
  - Single-CTA fused MoE decode router + top-k (**4.57×** faster, bit-exact `idx_eq=True, w_err=0.0`).
  - Fused `triton_qkv_decode_kv_write` (unpack + QK-norm + RoPE + v_res + direct BF16/INT8 KV-cache write) shared identically across eager and CUDA-graph decode (preserving bitwise eager/graph parity).
  - Raised `SINGLE_SPLIT` decode attention threshold to `kv_len <= 1024` (**1.30×** faster attention).
  - Vectorized greedy verification and avoided fp32 logit casts in `speculative.py`.
- **Headline Inference Results (vs `80c3ee2` baseline):**
  - `dense_75m_w8a16_bf16kv` graph decode: `933.4 -> 1,140.6 tok/s` (**1.22×**, `0.877 ms/tok`)
  - `moe_280m_a28m_bf16` graph decode: `732.4 -> 1,132.7 tok/s` (**1.55×**, `0.883 ms/tok`), eager `139.4 -> 216.1 tok/s` (**1.55×**)
  - `moe_280m_a28m_w8a16` eager decode: `117.5 -> 186.0 tok/s` (**1.58×**)
  - `frontier_75m_bf16` prefill `T=2048`: `41.73 -> 17.01 ms` (**2.45×**, `120,380 tok/s`); eager decode `93.5 -> 153.0 tok/s` (**1.64×**); graph decode `398.9 tok/s`.
  - `dense_75m_bf16` eager decode `252.9 -> 305.4 tok/s` (**1.21×**), speculative `48.4 -> 58.8 tok/s` (**1.22×**).

### Campaign Cycle 7 — Re-Profile Audit & Full Verification
- Re-profiling confirmed all three primary training architectures (`dense_75m`, `moe_280m`, `frontier_75m`) are now hardware-roofline saturated (`48.0 TFLOPS` Muon NS5, `225–242 GB/s` SwiGLU/Int8AdamW/lm_head).
- Added comprehensive regression parity suite `tests/test_perf_kernels.py`.

---

## v2.2 Ultra-Fast Training & Custom Optimizer Campaign (Dense + MoE Breakthrough)

Hardware roofline probe on RTX 4060 Laptop (`sm_89`, Ada Lovelace): `cuBLAS BF16 = 45.3 TFLOPS` vs `cuBLAS FP8 E4M3 (torch._scaled_mm, fast_accum) = 116.2 TFLOPS` (`2.56×`; real MLP shapes `79.7–82.7 TFLOPS` = `2.03×–2.33×`).

### New Kernels, Optimizers & Research Upgrades
1. **Native `sm_89+` FP8 E4M3 Training Engine + Fused `FP8SwiGLU` MLP (`neuratal/kernels/fp8.py`, `neuratal/model/mlp.py`):**
   - `FP8Linear` (`nn.Linear` subclass, 100% `state_dict` compatible, automatic eval/decode fallback) + single-launch centralized `FP8DelayedScalingState` (`hist_len=8`, zero CPU syncs).
   - Bit-exact single-read `(x_fp8, x_fp8_t)` + check-before-atomic amax kernels (resolved Triton 3.9 SMEM-aliasing race between `tl.max` and `tl.trans` — verified bit-exact across 900/900 stress runs).
   - Fused `_FP8SwiGLUMLPFn` deleting both BF16 `act` and BF16 `d_gate_up` HBM roundtrips (`-0.25 to -0.79 GiB` VRAM vs BF16!).
2. **Custom `MiniAdamW` Optimizer + Vectorized `Int8AdamW` + 1-Launch Multi-Tensor + `step_in_backward` (`neuratal/kernels/mini_adamw.py`, `neuratal/kernels/int8_adamw.py`, `neuratal/training/optim.py`):**
   - Built `MiniAdamW` from scratch following the exact Adam-mini (ICLR 2025) rule: blockwise signed `int8` `m` + 1 FP32 scalar `v` per `128`-element block (`1.06 B/param`, 0 `exp`/`log`) on 2-D trunk & expert matrices, while preserving element-wise `Int8` `v` on `embed_tokens`, `output_projection`, `lm_head`, `router`, and 1-D params.
   - Vectorized `BPC=16` CTA layout pushed `_mini_adamw_step_kernel` from `122.5 GB/s` to **`266.5 GB/s`** (**`2.18×`** — >100% HBM peak via L2 assist) and vectorized `Int8AdamW` (`BPC=8`).
   - Added 1-launch persistent pointer-table multi-tensor kernels to both `MiniAdamW` and `Int8AdamW` (`1,151 → 1` launch on MoE 1B).
   - Added `step_in_backward=True` (`post_accumulate_grad_hook`, updates while `p.grad` is L2-hot, frees `p.grad = None`, 1024-slot striped norm tracking). Freed `~1.1–1.5 GiB` grad VRAM so **MoE 1B A100M now trains WITHOUT gradient checkpointing (`4.90 GiB`)** and **MoE 1.8B A200M (64 experts, top-4) fits and trains on 8 GB VRAM**.
3. **Fused MoE `bwd_dw + MiniAdamW` Epilogue (`neuratal/kernels/moe_grouped.py`):**
   - `_grouped_gemm_bwd_dw_fused_mini_adamw_kernel` with L2-friendly `pid_e`-outermost grid (`BM=32, BN=32, BK=128, ns=2`) and register-ordered epilogue computes `dW = dY^T @ X` and updates `W_e, m_q, m_scale, v_blk` directly from FP32 registers — deleting `dw_all` (`4.76 GB/step` HBM + `1,008` launches on MoE 1B; max weight diff vs unfused `< 5e-4`).
4. **Universal Fused `triton_qkv_prep` (`neuratal/model/attention.py`):**
   - Enabled fused QKV unpack + RoPE across all CUDA GQA layers (with or without `qk_norm`), cutting QKV+RoPE overhead by **`2.82×`** (`11.23 → 3.98 ms` on Dense 300M).
5. **Research Quality/Speed Upgrades (`neuratal/kernels/canon.py`, `neuratal/kernels/muon_fused.py`, `neuratal/model/attention.py`):**
   - Qwen G1 Gated Attention (`gated_attention="headwise"|"elementwise"`), Allen-Zhu Canon-ABCD fused Triton layers (`11.3×` faster than `F.conv1d`), and Polar Express 4-step Muon (`muon_pe`) + `normuon`.
6. **Rejected after measurement:**
   - Per-layer BF16→FP8 expert weight packing (`moe_fp8.py`): doubled weight HBM reads on bandwidth-bound small-`avg_m` MoE GEMMs (`0.51×` regression) → deleted.
   - Fused MoE `gate_up+SwiGLU` / `down_dx+SwiGLU`: shrinking `128×128` GEMM tiles to fit epilogue registers lost more Tensor Core speed (`0.717 → 0.856 ms` fwd, `0.334 → 0.446 ms` bwd) than L2-cached `triton_swiglu` cost → reverted.

### Measured Results (RTX 4060 Laptop 8 GB, Same-Session Final Code)
- **Dense (vs v2.1 BF16 `Int8AdamW` → v2.2 `FP8+SwiGLU + MiniAdamW in_bwd`):**
  - `Dense 75M`: `72.3 → 53.3 ms` (**`1.36×`** vs v2.1 / `1.30×` vs v2.2-BF16; `76,879 tok/s`, `1.22 GiB`, `3.6 h/1B`)
  - `Dense 150M`: `127.5 → 95.8 ms` (**`1.33×`** vs v2.2-BF16; `42,744 tok/s`, `1.95 GiB`, `6.5 h/1B`)
  - `Dense 200M`: `165.8 → 116.1 ms` (**`1.43×`** vs v2.1 / `1.37×` vs v2.2-BF16; `35,286 tok/s`, `2.32 GiB`, `7.9 h/1B`)
  - `Dense 300M`: `240.5 → 163.6 ms` (**`1.47×`** vs v2.1 / `1.40×` vs v2.2-BF16; `25,041 tok/s`, `3.33 GiB`, `11.1 h/1B`)
  - `Dense 500M`: `378.4 → 243.5 ms` (**`1.55×`** vs v2.1 / `1.48×` vs v2.2-BF16; `16,824 tok/s`, `4.48 GiB`, `16.5 h/1B`)
- **MoE (vs v2.1 BF16 `Int8AdamW` → v2.2 `FP8 + Fused MoE bwd_dw+MiniAdamW`):**
  - `MoE 280M A28M`: `88.3 → 49.8 ms` (**`1.77×`** vs v2.1 / `1.19×` vs v2.2-BF16; `82,185 tok/s`, `1.68 GiB`, `3.4 h/1B`)
  - `MoE 500M A50M`: `98.0 (v2.2-BF16) → 79.8 ms` (**`1.23×`** vs v2.2-BF16; `51,343 tok/s`, `2.71 GiB`, `5.4 h/1B`)
  - `MoE 1B A100M`: `321.1 (v2.1 ckpt) → 137.2 ms (NO-CKPT!)` (**`2.34×`** vs v2.1 / `1.52×` vs v2.2-BF16; `29,845 tok/s`, `4.90 GiB` vs `6.40 GiB`, `9.3 h/1B` vs `21.8 h/1B`!)
  - `MoE 1.8B A200M` *(64 experts, top-4, 1,813.5M params)*: **NEW — fits & trains on 8 GB VRAM!** (`199.4 ms`, `10,271 tok/s`, `5.49 GiB`, `27.0 h/1B`!)
- **200-Step Real `NTokenizer v0.3` Corpus Convergence Proof:**
  - `Dense 75M`: `BF16+int8` (`15.6s`, `val@200 = 9.2818`) vs `FP8+SwiGLU+mini_in_bwd` (`12.1s`, `9.3867`) vs **`FP8+SwiGLU+muon_pe(4)` (`16.2s`, `val@200 = 8.5415`, `-0.7403` lower val loss — already `8.3055` at step 100!)**.
  - `MoE 280M`: `BF16+int8` (`14.0s`, `val@200 = 8.9153`) vs **`FP8+FusedMoE mini_in_bwd` (`12.0s`, `val@200 = 8.8287`, `-0.0866` better val loss AND faster!)**.

---

## v2.2.1 High-Active Coarse FP8 MoE & Chunked BF16 Muon (24h ParameterMaxxer Campaign)

### New Kernel & Optimizer Unlocks
1. **Coarse High-Active `FP8SwiGLU` MoE + Zero-Copy In-Kernel Padded Cast (`neuratal/kernels/fp8.py`, `neuratal/model/moe.py`):**
   - Discovered a hardware compute-vs-bandwidth phase transition on Ada `sm_89`: while fine-grained MoEs (`E > 8`) are weight-HBM-bound and stay faster on BF16 Triton Grouped GEMM, coarse high-active MoEs (`E <= 8`, `avg_m >= 1024`) are compute-bound and gain **`1.74×`** (`E=4`) / **`1.24×`** (`E=8`) in MLP micro-benchmarks via per-expert `FP8SwiGLU` Tensor Cores.
   - Added `pad_to=16` zero-copy register padding directly inside `_fp8_cast_and_transpose_kernel` and `_FP8SwiGLUMLPFn` (eliminating `F.pad` HBM copies on odd per-expert token counts; exact zero rows, verified bit-exact transpose + `rel_y=0.0374, rel_dx=0.0381, max_rel_dw=0.0659` parity).
   - Automatic dispatch in `MoEFFN` (`E_eff <= 8 and total_assignments >= E_eff * 1024`) + `fp8_moe_max_experts: int = 8` in `enable_fp8_training` (100% `state_dict` compatible, automatic eval/decode fallback).
   - **End-to-End Speedups (`B=12, T=512`, `MiniAdamW in_bwd`, identical GPU):**
     - `MoE E4k1 ed2816` (`463.7M / A152.2M`): `20,966 -> 28,660 tok/s` (**`+36.7%`**, `-0.20 GiB` VRAM)
     - `MoE E4k2 ed1408` (`256.1M / A152.2M`): `20,800 -> 25,537 tok/s` (**`+22.8%`**, `-0.24 GiB` VRAM)
     - `MoE E8k2 ed1408` (`463.7M / A152.3M`): `20,181 -> 24,460 tok/s` (**`+21.2%`**, `-0.14 GiB` VRAM)
2. **Chunked BF16 `MuonAdamW` (`neuratal/kernels/muon_fused.py`, `neuratal/training/optim.py`, `neuratal/training/engine.py`):**
   - Added `BUF_IS_BF16` support to `_muon_prep_nesterov_bf16_kernel` (`muon_momentum_dtype="auto"` defaults to `bfloat16` momentum on CUDA BF16 weights, matching Moonlight/Kimi-K2/modded-nanogpt; seamlessly steps legacy `float32` checkpoint states) and bounded Newton-Schulz bucket chunking (`max_bucket_elems=36_000_000`).
   - Cuts Muon optimizer state VRAM by **50%** and transient NS workspace peak by **`~1.0 GiB`** on MoE models, unlocking **`Muon PE(4)`** on `324M–578M` High-Active FP8 MoE models inside `8 GB` VRAM (`464M` MoE: OOM -> `5.52 GiB`; `578M` MoE: OOM -> `6.20 GiB`).
   - **Real-Corpus Parity Proof (`Dense 141M +G1QKV`, `1.04M` unique tokens):** `BF16` momentum `val=8.3909` (`30,384 t/s`, `3.10 GiB`) vs `FP32` momentum `val=8.3939` (`29,023 t/s`, `3.33 GiB`) — zero quality loss, `+4.7%` faster, lower VRAM.

### 24-Hour ParameterMaxxer Real-Corpus Showdown (RTX 4060 Laptop 8 GB, `NTokenizer v0.3` Single-Epoch)
- **Ablation Proofs (`1.04M` unique tokens, `40.9k` unseen val):**
  - `+G1(headwise) + QK-Norm + ValueResidual` on `Dense 141M`: `val 8.5575 -> 8.3909` (**`-0.1666` nats**) for `+0.2M` params.
  - `BF16 Muon PE(4)` vs `MiniAdamW` on `Dense 152M`: equal-wall `9.3093 -> 8.8536` (**`-0.4557` nats**), equal-token `8.6144 -> 8.3722` (**`-0.2422` nats**).
  - `top-2` (`E4k2` `8.3782`, `E8k2` `8.4110`) crushed `top-1` (`E4k1` `8.6639`, `-0.29` nats).
- **Complete-Cosine Equal-Wall-Clock (`30s`, `ga=4`, `51.2k` unseen val, strictly single-epoch):**
  - **#1 Dense ParameterMaxxer:** `Dense 141.1M` (`H=1024, L=11, I=2816`, `+G1QKV`, `FP8`, `BF16 Muon PE(4)`, `ga=8`, `lr=1.5e-3`): **`VAL = 8.5833` (#1 overall)**, `36,842 tok/s` at 80°C heat-soak (`T=1024`), `3.61 GiB`, `20N = 21.3h` nominal / **`23.6h` real (`-10%`)**. (`V=32k`: `Dense 149.0M`, `L=13`, `40,861 tok/s`, `22.5h` real).
  - **#1 MoE Active+Total ParameterMaxxer:**
    - Safest/Highest-Quality 24h MoE: `FP8-MoE E4k2 196.4M-A118.6M` (`L=9, ed=1408`, `34,518 tok/s` at `ga=8`, `4.24 GiB`, **`21.2h` real on `20A`**, `1.34B` tok/expert; `L=10` `216.4M-A129.9M` achieved **`VAL = 8.6561`**, #1 MoE).
    - Max Total+Active 24h MoE: `FP8-MoE E8k2 323.9M-A111.5M` (`L=9, ed=1280`, `30,471–30,839 tok/s` at `ga=8`, `5.39 GiB`, **`22.6h` real on `20A`**, `600M` tok/expert, **`VAL = 8.7032`**).
- **Full Test Suite:** **`574 passed, 3 skipped, 0 failed`** (`PYTHONPATH=. .venv/bin/python -m pytest -q`, `1m28s`, exit code `0`).

---

## v2.2.2 Autonomous Bug-Hunt Hardening & Triton Tile-Tuning Sprint

Conducted a full top-to-bottom mathematical correctness, training/inference reliability, and Triton kernel profiling audit on top of `v2.2.1` (`9f051c1`, RTX 4060 Laptop 8 GB, `torch 2.15.0+cu132`, `CUDA 13.2`, `Triton 3.9.0`).

### 7 Confirmed P0/P1 Correctness & Reliability Fixes (`tests/test_sprint_regressions.py`)
1. **P0 — CUDA-Graph `generate()` Sampling & Repetition-Penalty Crash (`generation.py`, `graph_decode.py`):**
   - `GraphDecodeSession.step_tensor()` returns 2-D `[1, vocab_size]` logits; `generate()` called `.unsqueeze(0)` turning them into 3-D `[1, 1, vocab_size]`, crashing `do_sample=True` (`torch.multinomial`) and `repetition_penalty != 1.0`. Fixed shape handling and return-shape docstrings.
2. **P0 — `MoE + use_canon_layers=True` CPU Crash & Silent CUDA≠CPU Mismatch (`mlp.py`, `moe.py`, `block.py`):**
   - Routed experts receive unordered 2-D `[n_e, H]` slices where causal 1-D sequence convs are ill-defined (crashed CPU with `ValueError`, silently skipped on CUDA Triton grouped MoE with zero grad). Added `use_canon` to `SwiGLU`, disabled `canon_d` on routed experts, kept `canon_d` on `shared_expert` running on 3-D zero-masked `x * mask_3d` (no padding leakage across causal taps), threaded `past_key_values`/`layer_idx`, and bypassed the 1-tok decode fast path when `shared_expert.canon_d` is active.
3. **P0 — Pinned Host-Buffer Async H2D DMA Race (`training/engine.py`):**
   - Added per-slot `torch.cuda.Event` fences (`record_slot_copy` + `ev.synchronize()`) between `_FastTokenBatchIterator` and `_CUDAPrefetchIterator` so CPU cannot overwrite a recycled pinned slot while async `non_blocking=True` DMA is still reading it.
4. **P1 — WSD Checkpoint Metadata (`training/engine.py`):**
   - Passed `scheduler_name=cfg.scheduler` to both periodic and final `save_training_checkpoint` calls (WSD runs previously wrote `"warmup_cosine"`).
5. **P1 — Silent Gradient Drop in `GQA.forward` (`model/attention.py`):**
   - Guarded `write_only` + `triton_decode_attention` with `and not torch.is_grad_enabled()`.
6. **P1 — Silent Canon Weight Drop in `elastic.slice_model()` (`elastic.py`):**
   - Preserved `canon_a`, `canon_c`, and neuron-sliced gate+up `canon_d` weights.
7. **P1 — Validation & Edge-Case Hardening (`engine.py`, `cache.py`, `speculative.py`):**
   - Prevented silent `val_loss=0.0000` when `len(val_data) < batch_size`; guarded `grad_norm_ema` with `if is_finite:`; added `layer_idx`/layer-type/shape checks to `HybridCache`; added `temperature`/`top_k`/`top_p` validation in `generate_speculative`.

### Verified Triton Kernel Tile Improvements (RTX 4060 Laptop 8 GB)
- **Fused MoE `bwd_dw + MiniAdamW` (`neuratal/kernels/moe_grouped.py`):**
  - Upgraded `_grouped_gemm_bwd_dw_fused_mini_adamw_kernel` from `(BM=32, BN=32, ns=2)` → `(BM=64, BN=64 [32 if N_out%64!=0], ns=3 if bk_opt>=128 else 2)`.
  - Micro-bench: won/tied **12/12** shape×BK configs (`1.12×–1.37×`).
  - Fused kernel time (`MoE 280M`): `13.689 → 10.874 ms` (**`-20.6%`**).
  - End-to-end **`MoE 280M` (`FP8 + MiniAdamW in_bwd`, `B=8, T=512`)**: `80.1 ms (51,166 tok/s)` → **`63.3 ms (64,753 tok/s)` (`1.265×` / `+26.6%`)**.
- **Factorized Cut Cross-Entropy (`neuratal/kernels/fused_linear_ce.py`):**
  - Tuned `fwd` (`64×128`), `bwd_de` (`64×128 ns=2`, **`-11.2%`** at `N=4096, F=64`), and `bwd_dx` (`64×128` for `N <= 4096`).
  - End-to-end **`Dense 141M` (`T=2048, FP8, MiniAdamW`)**: `172.4 → 154.4 ms` (`35,644 → 39,796 tok/s`, **`+11.7%`**).
  - **Self-review catch & revert:** `_cce_bwd_dx_kernel` with `(BM=64, BV=128, pref_sv=4)` regressed **`+7.0%`** at `N=6144, F=64` (`7.99 → 8.55 ms`); restored `(BM=128, BV=64, pref_sv=8)` for `BK <= 64 and N > 4096`.
- **Post-fix CUDA-Graph Decode Verification (BF16, RTX 4060 Laptop 8 GB):**
  - `MoE 280M BF16`: **`1,461.5 tok/s`** (`4.35×` vs eager `289.2`)
  - `Dense 75M BF16`: **`1,131.9 tok/s`** (`3.86×` vs eager `284.5`)
  - `Dense 141M +G1QKV BF16`: **`671.7–708.1 tok/s`** (`7.48×` vs eager `94.7`)
- **Full Test Suite:** **`580 passed, 3 skipped, 0 failed`**.
