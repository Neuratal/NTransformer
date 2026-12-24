# Documentation index — NTransformer

Start here. Current guides are listed first; historical audit artifacts are
retained for transparency but are **not** current claims.

## Current / canonical

| Doc | What it covers |
|---|---|
| [Architecture](architecture.md) | Model structure, modules, config |
| [Training](training.md) | Data, optimizer, checkpointing, resume |
| [Inference](inference.md) | Generation, KV cache, decode paths |
| [Context length](context-length.md) | 16K / 32K paths and memory requirements |
| [Tokenizer integration](tokenizer-integration.md) · [NTokenizer compatibility](ntokenizer_compatibility.md) | NTokenizer v0.3 binding and fingerprints |
| [MoE integration](moe_integration.md) | Opt-in experts design |
| [Benchmarking](benchmarking.md) · [Benchmark methodology](benchmark_methodology.md) | How measurements are taken |
| [Benchmark results](benchmark_results.md) | Published measurement snapshot (historical figures; see audit report for current) |
| [Limitations](limitations.md) | Known gaps and non-goals |
| [Comparison](comparison.md) | Side-by-side with other stacks |
| [Performance verification 2026-12-16](performance_verification_2026-12-16.md) | **Independent audit**: F1–F8 verdicts, N1–N10 coverage, measured before/after and roofline floors |
| [Optimization log](optimization_log.md) | Cycle-by-cycle engineering log (may lag the latest audit) |

## Historical / superseded audits — do not cite as current

These documents describe earlier milestones (v1.2–v1.4 hardening) and are kept
unchanged for provenance. Where they conflict with tests or the 2026-12-16
verification report, the report and tests win.

| Doc | Status |
|---|---|
| [architecture_audit.md](architecture_audit.md) | Historical v0.x correctness audit (superseded) |
| [final_engineering_audit.md](final_engineering_audit.md) | Historical v1.4 audit (superseded) |
| [final_report.md](final_report.md) | Historical performance report (superseded) |
| [release_readiness.md](release_readiness.md) | Historical release checklist (superseded) |
| [release_notes_v1.2.0.md](release_notes_v1.2.0.md) | Historical release notes |
| [bug_registry.md](bug_registry.md) | Historical registry (superseded by tests + latest audit) |
| [rnd_report.md](rnd_report.md) · [research_notes.md](research_notes.md) · [research_matrix.md](research_matrix.md) | Research notes at time of writing |
| [training_plan.md](training_plan.md) · [scheduler_resume_verification.md](scheduler_resume_verification.md) · [checkpoint_integrity.md](checkpoint_integrity.md) | Verification notes from the v1.x phase |
| [seo_integration.md](seo_integration.md) | Historical integration note |
| [ultimate_audit/](ultimate_audit/) | Historical final-audit bundle (superseded) |
| [internal/](internal/) | Internal audit artifacts (2026-11-14 .. 2026-11-19), reference only |

## Repository root docs

- [README](../README.md) — project overview / quick start
- [CHANGELOG](../CHANGELOG.md) — released versions (latest public: 1.4.0; working tree is 2.0.0-dev)
- [Benchmarks](../benchmarks/verification/README.md) — raw verification data
- [Versions](../versions/README.md) — frozen source snapshots

> Metadata note: `pyproject.toml` and `neuratal.__version__` say **2.0.0**
> (unreleased Cycles 1–4 MoE work). Root `CHANGELOG.md` now carries an
> `[Unreleased] — 2.0.0 (candidate)` section while its latest public release
> remains **1.4.0**. This drift is reported in the 2026-12-16 audit and is not
> a functional issue; the frozen snapshot is `versions/v2.0.0-candidate/`.
> Follow-up: `moe_280m_a28m` optimizer was switched `muon` → `adamw_int8`
> (2.74× mean / 2.90× min; §1.2), then all remaining `adamw` presets
> (`dense_75m`, `moe_220m_a22m`, `moe_370m_a37m`) were also switched to
> `adamw_int8` on 2026-12-16 (§1.4) — all six custom presets now use Int8AdamW.
