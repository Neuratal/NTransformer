# Versioned releases — NTransformer

Sequential, immutable snapshots of the implementation. **None are ever deleted or overwritten.**

| Version | Frozen at | Content | Status |
|---|---|---|---|
| v0.2-baseline | `c31418e` | V1 Transformer + NTokenizer integration phase (immutable baseline) | baseline; historical reference |
| v0.3 | `e3633be` | fused qkv_proj + gate_up_proj | promoted (superseded) |
| v0.4 | `a6b263c` | opt-in static-shape CUDA-graph decode (default eager unchanged) | **best** |
| v0.5-candidate | `cdd5565` | Gated DeltaNet mixer opt-in (memory win 32x; latency regression) | rejected for general adoption |
| v0.6-candidate | `d148e08` | MLA/latent-KV opt-in (4x KV bytes/token; decode slower) | rejected for adoption at this scale |
| v0.7-candidate | `03e4dd3` | Sliding-window attention opt-in (20-40% slower @2048) | rejected on 3-seed timing |
| v0.6.1-candidate | `f17a75f` | WY chunkwise GDN (5-13x over sequential GDN) | not promoted; loses vs GQA latency at this scale |
| v0.7.1-candidate | `0b9945f` | SWA + bounds-check scoping fix (no semantic change) | rejected; supersedes v0.7-candidate only for the config fix |

Versioning follows this repository's history: the package entered this phase
as v0.1.0 (Transformers) → integration work → frozen `v0.2-baseline`. Candidates
are named v0.3, v0.4, … in order of promotion attempts; a candidate is never
promoted to `best` without (a) all tests green and (b) measurable, reproducible
improvement in at least one benchmark axis without regression on correctness.

Each snapshot contains SOURCE (frozen copy), commit.txt, environment.json,
test_results.txt, file_manifest.json (SHA-256), CHANGELOG.md, LIMITATIONS.md,
benchmark_results/. Decisions live in `registry/best_version.json` and the
per-version CHANGELOG.

| v1.4.0 | `ee7ea0e` | First public release; Apache-2.0, docs complete, 16K/32K long context | public release |
| v2.0.0 | `5b284cf` | First v2 public release: Triton Cut-CE, single-pass `Int8AdamW` (13× opt), fused `MuonAdamW`, zero-sync Grouped-GEMM MoE, Gated DeltaNet + mHC/Sinkhorn, `flex_attention` softcap (6.17×), fp32 fused grad-norm; 551 tests passed; verified on RTX 4060 Laptop (20h 03m real pretrain) | public release (superseded) |
| v2.2.1 | `9f051c1` | **v2.1 + v2.2 + v2.2.1 overhaul:** Native `sm_89+` FP8 E4M3 + fused `FP8SwiGLU`, custom `MiniAdamW` (`266.5 GB/s`) + `step_in_backward`, fused MoE `bwd_dw+MiniAdamW`, Coarse FP8 MoE (`+36.7%`), chunked BF16 `Muon PE(4)` (`−50%` state VRAM), G1 Gated Attention, Canon-ABCD, GDN WY Schur-inverse (`7.17×`), `1,140+ tok/s` CUDA-graph decode, MoE 1.8B fitting on 8 GB VRAM; **574 passed, 3 skipped** | public release (superseded) |
| v2.2.2 | `master` | **Autonomous bug-hunt hardening & Triton tile tuning:** 7 P0/P1 correctness fixes (CUDA-graph sampling/repetition-penalty 3-D logit crash, `MoE + Canon` CPU crash & silent CUDA parity mismatch, pinned-buffer async H2D DMA event fence, WSD checkpoint scheduler metadata, GQA `eval()`+grad fast-path guard, `slice_model()` Canon preservation, `HybridCache`/speculative/small-val validation); `64×64` fused MoE `bwd_dw+MiniAdamW` (**`+26.6%`** E2E on MoE 280M), tuned Cut-CE (`+11.7%` on Dense 141M `T=2048`), MoE 280M graph decode **`1,461.5 tok/s`**; **580 passed, 3 skipped** | **public release (latest)** |
