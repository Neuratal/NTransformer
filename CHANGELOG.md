# Changelog — NTransformer

## [2.2.2] — 2026-12-30

Hardening & kernel tile-tuning release following a full top-to-bottom autonomous
correctness audit and profiler pass on top of `v2.2.1` (`9f051c1`). Full logs and
measurements: [`OPTIMIZATION_LOG.md`](OPTIMIZATION_LOG.md).

### Fixed
- **P0 — CUDA-graph `generate()` crash with sampling or repetition penalty**
  (`neuratal/model/generation.py`, `neuratal/model/graph_decode.py`):
  `step_tensor()` already returns 2-D `[1, vocab_size]` logits; an extra
  `.unsqueeze(0)` made them 3-D `[1, 1, vocab_size]`, crashing `do_sample=True`
  (`torch.multinomial` expects `<= 2-D`) and `repetition_penalty != 1.0`.
  Removed the extra unsqueeze and corrected `GraphDecodeSession` return-shape docstrings.
- **P0 — `MoE + use_canon_layers=True` CPU crash & silent CUDA≠CPU divergence**
  (`neuratal/model/mlp.py`, `neuratal/model/moe.py`, `neuratal/model/block.py`):
  routed experts receive unordered 2-D `[n_e, H]` slices where causal 1-D sequence
  convolutions are ill-defined — crashing CPU with `ValueError` while CUDA Triton
  grouped MoE silently skipped `canon_d` with zero gradients. Added `use_canon` to
  `SwiGLU.__init__`, disabled `canon_d` on routed experts, kept `canon_d` on
  `shared_expert` running on 3-D zero-masked inputs (`x * mask_3d`) so padding
  cannot leak across causal taps, threaded `past_key_values`/`layer_idx`, and
  bypassed the 1-token decode fast path when `shared_expert.canon_d` is active.
- **P0 — Pinned host-buffer DMA race in `_CUDAPrefetchIterator`**
  (`neuratal/training/engine.py`): added per-slot `torch.cuda.Event`
  synchronization (`record_slot_copy` + `ev.synchronize()`) between
  `_FastTokenBatchIterator` and `_CUDAPrefetchIterator` so CPU cannot overwrite
  a recycled pinned host buffer while an async `non_blocking=True` H2D DMA copy
  is still reading it.
- **P1 — WSD checkpoints misrecording scheduler as `"warmup_cosine"`**
  (`neuratal/training/engine.py`): passed `scheduler_name=cfg.scheduler` to both
  periodic and final `save_training_checkpoint` calls.
- **P1 — Silent gradient drop in `GQA.forward` under `eval()` + `grad_enabled`**
  (`neuratal/model/attention.py`): gated the `write_only` + `triton_decode_attention`
  inference fast path with `and not torch.is_grad_enabled()`.
- **P1 — Silent Canon weight drop in `elastic.slice_model()`**
  (`neuratal/elastic.py`): preserved `canon_a`, `canon_c`, and neuron-sliced
  gate+up `canon_d` weights when slicing models.
- **P1 — Validation & edge-case hardening**
  (`neuratal/training/engine.py`, `neuratal/model/cache.py`, `neuratal/model/speculative.py`):
  prevented silent `val_loss=0.0000` when `len(val_data) < batch_size`, guarded
  `grad_norm_ema` updates with `if is_finite:`, added `layer_idx`/layer-type/shape
  validation to `HybridCache`, and validated `temperature`/`top_k`/`top_p` in
  `generate_speculative(..., do_sample=True)`.

### Performance
- **Fused MoE `bwd_dw + MiniAdamW` `64×64` tile upgrade** (`neuratal/kernels/moe_grouped.py`):
  upgraded `_grouped_gemm_bwd_dw_fused_mini_adamw_kernel` from `(BM=32, BN=32, ns=2)`
  to `(BM=64, BN=64 [32 when N_out % 64 != 0], ns=3 if bk_opt >= 128 else 2)`:
  won/tied **12/12** shape×BK micro-benchmarks (`1.12×–1.37×`), cut fused kernel time
  by **`-20.6%`** (`13.689 → 10.874 ms`), and sped up **`MoE 280M` (`FP8 + MiniAdamW in_bwd`)**
  end-to-end from `80.1 ms (51,166 tok/s)` → **`63.3 ms (64,753 tok/s)` (`1.265×` / `+26.6%`)**.
- **Factorized Cut Cross-Entropy tile tuning** (`neuratal/kernels/fused_linear_ce.py`):
  switched `fwd` to `64×128`, `bwd_de` to `64×128 ns=2` (`-11.2%` at `N=4096, F=64`),
  and `bwd_dx` to `64×128` for `N <= 4096` (keeping `128×64 pref_sv=8` for `N > 4096`
  after self-review caught a `+7.0%` regression at `N=6144`). Sped up
  **`Dense 141M` (`T=2048, FP8, MiniAdamW`)** from `172.4 → 154.4 ms`
  (`35,644 → 39,796 tok/s`, **`+11.7%`**).

### Verified
- **New Regression Suite:** `tests/test_sprint_regressions.py` covering every fixed bug.
- **CUDA-Graph Decode (post-fix, RTX 4060 Laptop 8 GB):**
  `MoE 280M BF16` **`1,461.5 tok/s`** (`4.35×` vs eager),
  `Dense 75M BF16` **`1,131.9 tok/s`** (`3.86×` vs eager),
  `Dense 141M +G1QKV BF16` **`671.7–708.1 tok/s`** (`7.48×` vs eager).
- **Full Test Suite:** **`580 passed, 3 skipped, 0 failed`**.

## [2.2.1] — 2026-12-28

Public **v2.2.1** release landing three consecutive engineering campaigns
(**v2.1 + v2.2 + v2.2.1**) on top of `v2.0.0` (`80c3ee2`). Full logs and
raw verification proofs: [`OPTIMIZATION_LOG.md`](OPTIMIZATION_LOG.md) and
[`benchmarks/OPTIMIZATION_REPORT.md`](benchmarks/OPTIMIZATION_REPORT.md).

### Added
- **Native `sm_89+` FP8 E4M3 training + fused `FP8SwiGLU` MLP** (`neuratal/kernels/fp8.py`, `neuratal/model/mlp.py`):
  `FP8Linear` (`nn.Linear` subclass, 100% `state_dict` compatible), single-launch
  `FP8DelayedScalingState`, bit-exact single-read `(x_fp8, x_fp8_t)` kernels
  (working around Triton 3.9 SMEM-aliasing, verified 900/900), and fused
  `_FP8SwiGLUMLPFn` deleting BF16 `act`/`d_gate_up` HBM roundtrips (`−0.25 to −0.79 GiB`).
  Hardware roofline on RTX 4060 Laptop: `45.3 TFLOPS` BF16 → `116.2 TFLOPS` FP8 (`2.56×`).
- **Custom `MiniAdamW` optimizer + `step_in_backward` + 1-launch multi-tensor** (`neuratal/kernels/mini_adamw.py`, `neuratal/kernels/int8_adamw.py`, `neuratal/training/optim.py`):
  Adam-mini (ICLR 2025) blockwise scalar `v` (`1.06 B/param`) on 2D trunk/experts,
  element-wise `v` on embeddings/head/router/1D; vectorized `BPC=16` reaches
  **`266.5 GB/s`** (`2.18×`, >100% HBM peak via L2 assist); `step_in_backward=True`
  frees `~1.1–1.5 GiB` grad VRAM so **MoE 1B A100M trains without gradient checkpointing**
  (`4.90 GiB`, `29.8k tok/s`, **`2.34×`** vs v2.1) and **MoE 1.8B A200M fits & trains on 8 GB VRAM** (`5.49 GiB`).
- **Fused MoE `bwd_dw + MiniAdamW` epilogue** (`neuratal/kernels/moe_grouped.py`):
  computes `dW = dY^T @ X` and updates `W_e, m_q, m_scale, v_blk` directly in FP32
  registers, deleting `dw_all` (`−4.76 GB/step` HBM + `−1,008` launches on MoE 1B).
- **Coarse high-active `FP8SwiGLU` MoE + zero-copy `pad_to=16` cast** (`neuratal/kernels/fp8.py`, `neuratal/model/moe.py`):
  automatic dispatch for `E_eff <= 8` (`+36.7%` on `E4k1`, `+22.8%` on `E4k2`, `+21.2%` on `E8k2`).
- **Chunked BF16 `MuonAdamW` + Polar Express 4-step (`muon_pe`) + `normuon`** (`neuratal/kernels/muon_fused.py`, `neuratal/training/optim.py`):
  zero-copy symmetric Triton NS/PE polynomial, `−50%` Muon state VRAM + `~1.0 GiB`
  lower NS workspace peak, real-corpus parity verified (`val 8.3909` vs `8.3939`, `+4.7%` faster).
  On `Dense 152M`: **`−0.4557` nats** vs `MiniAdamW` equal-wall (`−0.2422` nats equal-token).
- **Research architecture upgrades**: Qwen **G1 Gated Attention** (`gated_attention="headwise"|"elementwise"`),
  **Canon-ABCD** fused Triton layers (`neuratal/kernels/canon.py`, `11.3×` faster than `F.conv1d`).
  `+G1(headwise) + QK-Norm + ValueResidual` improves real-corpus val loss by **`−0.1666` nats** for `+0.2M` params.
- **Core & Frontier v2.1 kernel suite**: Cut Cross-Entropy v2 + full-width cuBLAS `addmm_` (`2.19×`),
  zero-atomic MoE permute/combine (`3.1×`), universal fused `triton_qkv_prep` (`9.34×` on MoE / `2.82×` on Dense 300M),
  single-launch GDN WY Schur-inverse (`neuratal/kernels/gdn_wy.py`, **`7.17×`** GDN layer speedup),
  fused mHC kernels (`1.73×` Frontier training, `−518 MiB`).
- **Inference & CUDA-Graph decode overhaul** (`neuratal/kernels/decode_gemv.py`, `neuratal/model/graph_decode.py`):
  fused `M=1` BF16/W8A16 `gate_up+SwiGLU` GEMV (`5.33×`), fused `lm_head` GEMV + in-graph `argmax`,
  single-CTA MoE decode router (`4.57×`), fused `triton_qkv_decode_kv_write`:
  `dense_75m_w8a16` graph decode **`1,140.6 tok/s`** (`1.22×`),
  `moe_280m_a28m` graph decode **`1,132.7 tok/s`** (`1.55×`),
  `frontier_75m` prefill `T=2048` **`2.45×`** (`120.4k tok/s`).
- **New regression & parity suites**: `tests/test_perf_kernels.py`, `tests/test_fp8_and_optimizers.py`, `tests/test_research_upgrades.py`.

### Verified
- **24h 8 GB Dense ParameterMaxxer:** `Dense 141.1M` (`H=1024, L=11, I=2816`, `+G1QKV`, `FP8`, `BF16 Muon PE(4)`, `V=262K`) hits **`36,842 tok/s`** at 80°C heat-soak (`3.61 GiB`, `20N = 23.6h` real); `V=32K` **`Dense 149.0M`** (`L=13`) hits **`40,861 tok/s`** (`22.5h` real).
- **Full Test Suite:** **`574 passed, 3 skipped, 0 failed`**.

## [2.0.0] — 2026-12-24

Public **v2.0.0** release combining the custom Triton kernel overhaul
(`neuratal/kernels/`), zero-logit Cut Cross-Entropy, single-pass fused
`Int8AdamW`, fused `MuonAdamW`, zero-sync persistent Grouped-GEMM MoE,
accelerated Gated DeltaNet + mHC/Sinkhorn, compiled `flex_attention` softcap,
fp32 single-launch gradient clipping, and independent verification harness.
Full audits: [`benchmarks/OPTIMIZATION_REPORT.md`](benchmarks/OPTIMIZATION_REPORT.md)
and [`docs/performance_verification_2026-12-16.md`](docs/performance_verification_2026-12-16.md).

### Added
- **Zero-logit Triton Cut Cross-Entropy** (`neuratal/kernels/fused_linear_ce.py`):
  never materializes `[N, V]` logits in HBM (split-V online-LSE fwd, split-V
  `d_x`, zero-atomic single-write `d_E`, full `softcap`/`z_loss` parity).
- **Single-pass fused Triton `Int8AdamW`** (`neuratal/kernels/int8_adamw.py`):
  **13.0×–13.2× faster optimizer step** (`71.58 → 5.52 ms` on 75M,
  `259.02 → 19.63 ms` on 1B MoE) with blockwise signed-int8 / log-uint8
  re-quantization in registers.
- **Fused `MuonAdamW`** (`neuratal/kernels/muon_fused.py`) with pre/post
  Newton-Schulz Triton kernels and double-buffered `baddbmm`.
- **Zero-sync persistent Triton Grouped-GEMM MoE** (`neuratal/kernels/moe_grouped.py`):
  all experts in one persistent launch, zero `offsets.tolist()` CPU-GPU stalls,
  100% checkpoint-compatible with `self.experts[e]`.
- **Frontier kernels**: fused Sinkhorn-Knopp (`sinkhorn.py`), unrolled `N=4`
  `mHC` stream mixing (`mhc_fused.py`), chunkwise Gated DeltaNet scan
  (`gdn_chunk.py`), and compiled `flex_attention` causal softcap (**6.17×**
  faster than eager).
- **Fused gradient-norm kernel** (`neuratal/kernels/grad_norm.py`, fp32
  accumulation, `NEURATAL_FUSED_CLIP=0` kill switch, 13 tests).
- **Fast data & loop paths**: vectorized `_FastTokenBatchIterator`,
  `MemmapTokenDataset`, vectorized `BT=16` RoPE, and cross-block `Add+RMSNorm`.
- **Verification & real-world benchmarks**: `benchmarks/verify_performance.py`,
  `benchmarks/verification/results/`, `docs/performance_verification_2026-12-16.md`,
  and honest 20-hour RTX 4060 pretraining findings.

### Changed
- Real end-to-end training speedups on real NTokenizer v0.3 corpus (RTX 4060 Laptop):
  `real_dense_75m_adamw` **1.45×** (`19,681 → 28,541 tok/s`),
  `real_moe_280m_a28m_adamw` **2.00×** (`12,101 → 24,255 tok/s`, `−308 MiB`),
  `real_frontier_75m_muon` **2.04×** (`4,010 → 8,163 tok/s`, `−699 MiB`).
- `train_quota_aware.py` `moe_280m_a28m` preset optimizer `muon` →
  `adamw_int8` (**2.74× mean / 2.90× min** tok/s, `19.5k → 56.8k min`, VRAM
  `3.32 → 2.07 GiB`). All six custom presets now default to `adamw_int8`.
- `train_quota_aware.py`: warns when a preset's `gradient_checkpointing`
  declaration is overridden by training defaults (behavior unchanged).
- `docs/comparison.md`, `README.md`, and `pyproject.toml` updated with v2.0.0
  evidence, measured RTX 4060 throughput tables, and honest framework comparisons.

### Verified
- Full suite: **551 passed, 3 skipped** (zero regressions; zero NaN/Inf across
  all real training runs; checkpoint compatibility 100% preserved).

## [1.4.0] — 2026-11-19

Stable software release.

- Internal audit reports retained at `docs/internal/` for transparency.
### Added
- **Long-context paths** (v1.4): gradient checkpointing for 16K/32K training;
  last-position-only forward pass for bounded memory.
- SPDX license identifiers and Apache-2.0 headers on all Python sources.
- `LICENSE` (Apache-2.0) at repository root; `NOTICE` added.
- `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`.
- `docs/architecture.md`, `docs/context-length.md`, `docs/inference.md`,
  `docs/training.md`, `docs/benchmarking.md`, `docs/comparison.md`,
  `docs/limitations.md`, `docs/tokenizer-integration.md`.
- Engine-final history entry with `{step, tokens_seen, final: true}` appended
  on loop exit.
- `TrainConfig` gains `deadline_unix`, `progress_log_seconds`,
  `save_final_checkpoint`.

### Changed
- License finalized to Apache-2.0 (dual MIT OR Apache removed).
- `pyproject.toml` metadata corrected and expanded (license, classifiers, URLs, keywords).
- README rewritten to honest-release quality: no quality claims on untrained
  weights, full feature matrix, complete NTokenizer boundary documentation.
- Benchmark numbers re-read from `benchmarks/results/`; no extrapolation.
- Examples tested end-to-end on v1.4.0 source.
- Version bumped 1.4.0rc1 → 1.4.0.

### Verified
- Full suite: 460 passed, 3 skipped (no GPU regression).
- 16K/32K correctness paths tested.
- NTokenizer end-to-end integration test green.

### Not included
- Trained weights. No quality claims are made.
- Multi-GPU/NCCL training evidence (CPU `gloo` DDP only).
- New benchmark hardware results (pending).

## [1.4.0rc1] — 2026-11-17

- Bug remediation release candidate; all tracked issues resolved.
- Long-context preparation; preliminary 16K/32K attention paths.
- Test suite: 460 passed, 3 skipped.

See `versions/v1.4.0-candidate/` for the frozen snapshot.

## [1.3.0] — 2026-11-16

- Scheduler resume verification (bit-exact), sharded safetensors atomic writes,
  checkpoint integrity reporting.

See `versions/v1.3.0-candidate/`.

## [1.2.0] — 2026-11-15

- Full file-by-file audit; bug registry confirmed; release notes.

See `versions/v1.2.0-candidate/`.

## [1.1.0rc1] — 2026-11-14

- v1.1 release candidate; registry audit and MoE path hardening.

## [1.0.0rc1] — 2026-11-13

- Initial stable-engine snapshot.

## [0.4] — 2026-11-12

- Static-shape CUDA-graph decode (opt-in).
