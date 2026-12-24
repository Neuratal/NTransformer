# v2.0.0-candidate — known limitations (honest)

- **Unreleased, uncommitted working tree**: snapshot freezes the v2.0.0-dev
  tree (Cycles 1–4 MoE work) on top of `d1cac14`; `pyproject.toml` /
  `neuratal.__version__` say 2.0.0 while root `CHANGELOG.md` still ends at
  1.4.0 (metadata drift, reported).
- Single-GPU only: all measurements are RTX 4060 Laptop 8 GiB (7.62 GiB
  usable VRAM, 24 SMs, ~224 GB/s measured copy). Multi-GPU/NCCL, FP8/TF32
  training, and multi-node paths are **unmeasured** here.
- `moe_1b_a100m` fits at B=8, T=512, grad_accum=1 (6.15 GiB) but OOMs for
  grad_accum ≥ 2 because the preset's `gradient_checkpointing=True` is
  overridden to False by `train_quota_aware.py` defaults (now warned, not
  changed). Dense/MoE memory ceilings (~500M / ~1B total) are empirical on
  this card.
- `moe_280m_a28m` now uses `adamw_int8` (switched from `muon` on 2026-12-16 on
  request; 2.74× mean / 2.90× min faster, VRAM 3.32 → 2.07 GiB). Long-run
  convergence quality vs Muon was not evaluated — only throughput, finite
  loss, zero skipped steps and checkpoint/resume tests.
- All six custom presets now default to `adamw_int8` (follow-up switch of
  `dense_75m`, `moe_220m_a22m`, `moe_370m_a37m` from `adamw`). Quantized
  optimizer-state convergence over long runs (billions of tokens) is still
  not validated; the switch was driven by measured speed/VRAM gains
  (370M −11.6 ms/step, dense/220M ~−2 ms/step, 0.14–0.68 GiB less VRAM).
  The generic fallback for custom configs outside the preset table remains
  `adamw`.
- `grad_accum` sweep improvements (+14 %/+26 %) change effective batch size;
  not a free throughput fix. Other batch/seq scaling (B=16/32, T=1024/2048)
  was not measured.
- `neuratal/estimate.py` over-predicts memory ~3.1× for 1B (19.6 GiB
  estimated vs 6.15 GiB measured); formulas intentionally left unchanged
  (tests assert worst-case assumptions). Doc-accuracy gap only.
- The fused gradient-norm kernel improves norm accuracy (fp32 accumulation)
  but does not measurably change throughput; steps whose gradient norm is
  within ~1e-3 of the clip threshold can take a different clip decision than
  the old bf16-quantised path. Deterministic and resume-safe.
- Throughput on this desktop is noisy under background load; before/after
  claims rely on interleaved paired A/B and min/p10, not single-run medians.
- Checkpoint/eval periodic overhead (N6), dataloader streaming (N5),
  tokenizer pipeline (N10), selective gradient checkpointing recompute cost
  (N7), and deeper attention/GDN kernel tuning (N3) are not measured.
- Historical v1.4.0 limitations still apply where not superseded: untrained
  research framework, no multi-GPU validation, no crash-consistency fault
  injection, no sharded-index authentication.
