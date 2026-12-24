# Verification results — 2026-12-16

Raw, unedited measurement output for the independent performance audit
(`docs/performance_verification_2026-12-16.md`). All JSON was produced by
`benchmarks/verify_performance.py` on the development machine
(RTX 4060 Laptop 8 GiB, Python 3.14.4, torch 2.15.0+cu132).

## Files

| File | What |
|---|---|
| `results/roofline.json` | Measured device copy/add/sum GB/s and bf16 matmul TFLOP/s |
| `results/baseline.json` | Six shipped presets, project protocol (B=8, T=512, bf16, ga=1, 4 warmup + 10 steps, 2 repeats), phases via CUDA events; with fused grad-norm; **taken before the 280M optimizer switch** (280M row is `muon`) |
| `results/baseline_280m_post_switch.json` | Fresh `moe_280m_a28m` preset measurement **after** switching its optimizer to `adamw_int8` (mean 90.47 ms / 45,272 tok/s, min 72.17 ms / 56,755 tok/s, spread 2.18 %, VRAM 2.07 GiB, 0 skipped) |
| `results/baseline_pre_fix.json` | Same protocol with `NEURATAL_FUSED_CLIP=0` (pre-fix path); affected by desktop contention (spreads 9.6–20.3 %) — use paired `clip-ab.json` for the delta |
| `results/clip-ab.json` | Interleaved per-step A/B, fused norm on vs off, same model instance (min/p10/median per arm) |
| `results/opt.json` | `moe_280m_a28m` same architecture across `muon` / `adamw` / `adamw_int8` (controlled same-session sweep) |
| `results/baseline_int8_switch.json` | Fresh baseline of the three presets switched `adamw` → `adamw_int8` (`dense_75m`, `moe_220m_a22m`, `moe_370m_a37m`); noisy desktop session — wall means cross-session not comparable, phases/VRAM are |
| `results/opt_int8_ab.json` | Same-session `adamw` vs `adamw_int8` sweep for those three models (contended; use paired min/phases) |
| `results/ga.json` | `moe_220m_a22m` grad_accum 1 / 2 / 4 |
| `results/junit.xml` | Full test-suite result (551 tests, 3 skipped, 0 failures) |

## Reproduce

```bash
./.venv/bin/python benchmarks/verify_performance.py roofline
./.venv/bin/python benchmarks/verify_performance.py baseline
NEURATAL_FUSED_CLIP=0 ./.venv/bin/python benchmarks/verify_performance.py baseline \
    --out benchmarks/verification/results/baseline_pre_fix.json
./.venv/bin/python benchmarks/verify_performance.py opt
./.venv/bin/python benchmarks/verify_performance.py ga
./.venv/bin/python benchmarks/verify_performance.py clip-ab --steps 12 --warmup 4
```

## Notes on noise

- The laptop has background CPU load (desktop, browser) that varies between
  runs. Without load, repeat spreads are <1 %; with load they can reach 10–20 %.
- Contention only adds time, so `min_ms` (or p10) is the robust estimator for
  comparing arms. `clip-ab` interleaves arms on the same model instance and
  alternates every step so drift cancels.
- 1B `grad_accum >= 2` OOMs on this 7.62 GiB card at the current (non
  gradient-checkpointed) preset setting; observed in a clean subprocess.
