# v2.0.0-candidate — changes vs v1.4.0

Snapshot of the unreleased v2.0.0 working tree (`d1cac1445d4b8c5f894b7da04b1e816e27935a77`
+ uncommitted Cycles 1–4 work) after the independent performance
verification of 2026-12-16. **Not promoted.**

See the root `CHANGELOG.md` (which still ends at 1.4.0 — metadata version
drift reported in the verification report) and
`reports/PERFORMANCE_VERIFICATION_2026-12-16.md` for the full audit.

### Included (uncommitted v2.0.0 tree)
- Grouped MoE decoder presets (`dense_75m`, `moe_220m_a22m`,
  `moe_280m_a28m`, `moe_370m_a37m`, `moe_500m_a50m`, `moe_1b_a100m`) with
  per-expert `nn.ModuleList`, pointer-table grouped Triton kernels, fused
  linear cross-entropy, `Int8AdamW`, `MuonAdamW`, factorized tied heads.
- Benchmark harness `benchmarks/verify_performance.py` with reproducible
  `roofline`, `baseline`, `opt`, `ga`, `clip-ab` subcommands and raw JSON
  results in `benchmark_results/`.

### Added by the verification pass
- **Fused gradient-norm kernel** `neuratal/kernels/grad_norm.py`: one-launch
  pointer-table sum-of-squares over all gradient tensors, fp32 accumulation
  and a fixed deterministic reduction; wired into
  `neuratal/training/engine.py::_fused_grad_norm_sq()` /
  `fast_clip_grad_norm_` with `NEURATAL_FUSED_CLIP=0` kill switch and torch
  fallback. Fixes bf16 norm quantisation (~1e-3 rel → ~1e-7 rel); throughput
  change is within noise (paired per-step A/B in `clip-ab.json`). 13 new tests
  in `tests/test_grad_norm_kernel.py`.
- **`train_quota_aware.py` config-contradiction warning**: when the
  `moe_1b_a100m` preset declares `gradient_checkpointing=True` but the
  training defaults force `grad_ckpt=False`, a `UserWarning` is emitted
  instead of silently discarding the declaration (behavior unchanged).

### Decisions reported and later applied
- `moe_280m_a28m` shipped `muon` (19,543 tok/s min). Same architecture with
  `adamw_int8` reaches 59,054 tok/s min (2.74× mean / 2.90× min). **Applied
  on 2026-12-16 at user request**: the preset's `"optimizer"` was changed to
  `"adamw_int8"` in `train_quota_aware.py` (lr 8e-4 unchanged; one line).
  Fresh preset measurement `benchmark_results/baseline_280m_post_switch.json`:
  mean 90.47 ms / 45,272 tok/s, min 72.17 ms / **56,755 tok/s**, spread 2.18 %,
  VRAM 2.07 GiB, 0 skipped, loss finite. Tests: 551 passed, 3 skipped.
  This is an optimizer-algorithm/training-dynamics change; long-run
  convergence quality vs Muon was not evaluated.
- **All presets now `adamw_int8`**: `dense_75m`, `moe_220m_a22m`,
  `moe_370m_a37m` also switched from `adamw`. Event-timed clip+opt savings:
  dense 7.18 → 4.62 ms, 220M 19.94 → 18.22 ms, 370M 33.56 → 21.97 ms;
  VRAM 1.69 → 1.55, 1.81 → 1.41, 3.06 → 2.38 GiB
  (`benchmark_results/baseline_int8_switch.json`, `opt_int8_ab.json`).
  220M's Int8AdamW optimizer phase is slightly slower (1,091 tensors); gain is
  from folded one-pass clip. 551 passed, 3 skipped.
- `grad_accum > 1` on 220M is +14 % (ga=2) / +26 % (ga=4) min-based but
  changes effective batch; on 1B ga≥2 OOMs on 7.62 GiB without gradient
  checkpointing.
- `estimate.py` pessimism (3.1× for 1B) documented; formulas left unchanged
  because tests assert its worst-case assumptions.

### Verification
- 551 tests, 0 failures, 3 skipped (`test_results.txt`,
  `benchmark_results/junit.xml`).
- Six-model baseline, roofline, optimizer sweep, grad-accum sweep, and
  interleaved clip A/B under `benchmark_results/`.
