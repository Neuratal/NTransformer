# Changelog — NTransformer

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
