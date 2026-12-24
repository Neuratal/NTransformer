# Independent performance verification — 2026-12-16

Scope: independently verify CTO-001 findings **F1–F8**, investigate **N1–N10**,
land any measurable code-level fixes, and answer *"how much faster can this
transformer train from now on"* with measured numbers on the development
machine (RTX 4060 Laptop, 8 GiB).

> Every number below marked **[M]** is measured on this machine and stored in
> `benchmarks/verification/results/`. Anything unmeasured is explicitly marked
> **NOT MEASURED**; analytical floors are marked **[F]** (derived from measured
> bandwidth/FLOP ceilings, not measured runtime).

---

## 1. Answer in one table

Protocol: B=8, T=512, bf16 autocast, `grad_accum=1`, real NTokenizer v0.3
corpus (`benchmarks/.cache/real_ntok_v03_corpus.pt`, 1.2M tokens), 4 warmup +
10 measured steps, whole-step wall time with device synchronisation (identical
to the project's own `benchmark_phase1_reassessment.py::run_single`), median of
2 repeats; per-phase timers use `torch.cuda.Event`.

Because desktop load (Firefox/GNOME/Zoom) can add 20–50 % to individual steps,
the *paired* before/after columns use the interleaved per-step A/B
(`NEURATAL_FUSED_CLIP` kill switch toggled every step on the same model, 12
measured steps/arm) and report the **minimum** step time — contention is
strictly additive, so the minimum is the fair estimator. Median-protocol
numbers are shown for cross-check.

### 1.1 "Today" → "after fixes" (all landed fixes; min-based paired A/B) [M]

The only landed runtime change is the fused single-launch gradient-norm kernel
(plus its accuracy fix). For 5/6 presets there is **no measurable throughput
gain** (deltas within noise); the fix is kept because the old path's norm was
quantised to bf16 (~1e-4–1.4e-3 relative error) and the new one is fp32-accurate
(~1e-8–2e-7). See §8. **Post-report update:** `moe_280m_a28m`'s preset
optimizer was switched from `muon` to `adamw_int8` on explicit user request
(one line in `train_quota_aware.py`; see §1.2). Its row below reflects that
switch using the fresh preset measurement `results/baseline_280m_post_switch.json`
(min 72.17 ms = 56,755 tok/s; mean 90.47 ms = 45,272 tok/s, spread 2.18 %; VRAM
2.07 GiB; 0 skipped steps, finite loss). The paired code-fix delta for the
other five remains noise as stated.

| Model | Optimizer | Today tok/s (min) | After fixes tok/s (min) | Δ | 10B tok: today → after (hours) |
|---|---|---:|---:|---:|---:|
| `dense_75m` | `adamw` | 52,066 | 53,493 | +2.7 % (noise) | 53.3 → 51.9 |
| `moe_220m_a22m` | `adamw` | 63,612 | 62,933 | −1.1 % (noise) | 43.7 → 44.1 |
| `moe_280m_a28m` | `adamw_int8` (was `muon`) | 19,543 | **56,755** | **+190 % (2.90×)** | **142.1 → 49.0** |
| `moe_370m_a37m` | `adamw` | 42,617 | 42,559 | −0.1 % (noise) | 65.2 → 65.3 |
| `moe_500m_a50m` | `adamw_int8` | 35,891 | 36,059 | +0.5 % (noise) | 77.4 → 77.0 |
| `moe_1b_a100m` | `adamw_int8` | 20,299 | 20,330 | +0.2 % (noise) | 136.8 → 136.6 |

The controlled same-session optimizer sweep (`results/opt.json`) puts
`adamw_int8` at 54,928 tok/s mean / 59,054 min (50.6 / 47.0 h for 10B) versus
`muon` 20,041 mean / 20,382 min (138.6 / 136.3 h) — **2.74× mean / 2.90× min**.
The fresh preset run was taken in a colder lower-clock GPU state (its phase
medians sum to 90.4 ms: fwd 20.4, ce 3.5, bwd 46.7, clip 3.2, opt 16.6), so its
mean is higher while its min agrees with the sweep; the min-based ratio is the
same 2.90×. Paired A/B code-fix median deltas across the other presets range
−1.2 % … +8.1 % (p10 −0.7 % … +0.7 %), i.e. the fused kernel's runtime effect
is indistinguishable from machine noise. **No landed code change gives a real
throughput gain; the one real speed win is the optimizer switch.**

### 1.2 The one real speed lever — optimizer switch on `moe_280m_a28m` [M]

`moe_280m_a28m` was the **only** preset shipping `optimizer="muon"`. Same
architecture, same seed/protocol/lr (8e-4), only the optimizer differs
(`results/opt.json`):

| Optimizer | Step mean ms | tok/s (mean) | tok/s (min) | opt ms (% of step) | VRAM GiB | 10B tok (mean / min hours) |
|---|---:|---:|---:|---:|---:|---:|
| `muon` (preset today) | 204.38 | 20,041 | 20,382 | 142.11 (69.5 %) | 3.32 | 138.6 / 136.3 |
| `adamw` | 83.97 | 48,779 | 52,192 | 20.40 (24.3 %) | 2.59 | 56.95 / 53.22 |
| `adamw_int8` | **74.57** | **54,928** | **59,054** | **12.79 (17.2 %)** | **2.07** | **50.57 / 47.04** |

→ **2.74× mean / 2.90× min** speedup (204.4 → 74.6 ms/step) and 1.25 GiB less
VRAM if the preset's optimizer is changed to `adamw_int8`. Cause is
algorithmic, not an implementation bug: Muon's 5-step Newton–Schulz
orthogonalises 1,008 expert matrices per step (360 × `(1280, 384)` and
360 × `(384, 640)` plus dense matrices), i.e. ~12.7 TFLOP of batched matmul
work each optimizer step. **Decision applied on 2026-12-16 at user request:**
`train_quota_aware.py` `_CUSTOM_CONFIG_DEFAULTS["moe_280m_a28m"]["optimizer"]`
is now `"adamw_int8"` (learning rate unchanged at 8e-4). This changes
training dynamics/optimizer algorithm, so long-run convergence quality vs Muon
was not evaluated; only throughput, finite loss, zero skipped steps and
checkpoint/resume tests cover it. The preset re-measurement is in
`results/baseline_280m_post_switch.json` (optimizer=adamw_int8, VRAM 2.07 GiB,
min 72.17 ms → 56,755 tok/s; mean 90.47 ms under colder GPU clocks).

### 1.3 Protocol median cross-check (pre-switch tree, `results/baseline.json`) [M]

> The `moe_280m_a28m` row below is the pre-switch (`muon`) measurement kept
> for the protocol cross-check; the shipped preset now uses `adamw_int8`
> (fresh measurement in `results/baseline_280m_post_switch.json`: 45,272 tok/s
> mean / 56,755 min, VRAM 2.07 GiB).

| Model | Step mean ms | tok/s (median-protocol) | tok/s (min) | Repeat spread | Peak VRAM GiB | 10B tok (median / min h) |
|---|---:|---:|---:|---:|---:|---:|
| `dense_75m` | 80.37 | 50,964 | 54,173 | 8.16 % | 1.69 | 54.5 / 51.3 |
| `moe_220m_a22m` | 64.45 | 63,553 | 67,904 | 7.37 % | 1.81 | 43.7 / 40.9 |
| `moe_280m_a28m` | 214.59 | 19,087 | 20,478 | 1.49 % | 3.32 | 145.5 / 135.6 |
| `moe_370m_a37m` | 93.83 | 43,653 | 46,314 | 3.40 % | 3.06 | 63.6 / 60.0 |
| `moe_500m_a50m` | 111.53 | 36,726 | 37,112 | 0.13 % | 3.35 | 75.6 / 74.8 |
| `moe_1b_a100m` | 200.62 | 20,417 | 21,189 | 0.73 % | 6.15 | 136.1 / 131.1 |

Reproduces the project's report within 3–7 % (this machine state is slightly
slower), and reproduces the 1B peak VRAM (6.15 GiB = 6,297 MiB) exactly.
A separate pre-fix protocol run (`results/baseline_pre_fix.json`) suffered
desktop contention (repeat spreads 9.6–20.3 %); it is kept for transparency but
is **not** used for the before/after claim — the interleaved A/B is.

### 1.4 Follow-up: all six presets switched to `adamw_int8` (2026-12-16) [M, noisy session]

On user request the three remaining `adamw` presets (`dense_75m`,
`moe_220m_a22m`, `moe_370m_a37m`) were also switched to `adamw_int8` in
`train_quota_aware.py`; all six custom presets now use Int8AdamW. Raw data:
`results/baseline_int8_switch.json` (new preset baseline; desktop load was high
and GPU clocks were in a lower state, so wall means are **not** directly
comparable across sessions — compare event-timed optimizer/clip phases and the
paired same-session `results/opt_int8_ab.json`).

| Model | Opt | Event-timed clip+opt before → after (ms) | Paired min tok/s (adamw → int8, `opt_int8_ab`) | VRAM before → after (GiB) | New baseline mean / min tok/s (`baseline_int8_switch`) |
|---|---|---:|---:|---:|---:|
| `dense_75m` | adamw → int8 | 7.18 → 4.62 (**−2.6 ms**, −3 %) | 49,178 → 50,128 (+1.9 %) | 1.69 → 1.55 | 48,180 / 52,119 |
| `moe_220m_a22m` | adamw → int8 | 19.94 → 18.22 (**−1.7 ms**, −3 %) | 55,314 → 59,466 (+7.5 %, noisy) | 1.81 → 1.41 | 58,678 / 63,445 |
| `moe_370m_a37m` | adamw → int8 | 33.56 → 21.97 (**−11.6 ms**, −12 %) | 39,655 → 45,395 (+14.5 %) | 3.06 → 2.38 | 42,214 / 47,534 |

Honest correction to the pre-measurement estimate: 220M did **not** gain the
~8 ms optimizer saving expected from the bandwidth floor — it has 1,091
parameter tensors, so `Int8AdamW`'s optimizer phase was slightly slower
(15.2 → 16.0 ms); its gain is only the one-pass folded clip (4.74 → 2.20 ms).
370M has 883 tensors over 374.8M params and does gain strongly (−11.6 ms).
All three also save VRAM (0.14 / 0.40 / 0.68 GiB). Conclusion for the 17-hour
Chinchilla question is unchanged: `moe_220m_a22m` remains the largest preset
that fits 17 h; new measured min 63,445 tok/s → ~3.88B tokens in 17 h
(17.7 tok/param total; 20×non-embedding = 4.06B needs ~17.8 h).

---

## 2. Hardware reality & measured roofline

Environment: RTX 4060 Laptop GPU (Ada, sm_89, 24 SMs, 32 MiB L2, 7.62 GiB
usable VRAM), i7-12700H (20 threads), 14 GiB RAM, Python 3.14.4, torch
2.15.0+cu132, CUDA 13.2, Triton 3.9.0. `nvidia-smi` reports a **70 W configured
cap with Dynamic Boost up to 105 W** (not a fixed 105 W cap); 86–88 W observed
under load in earlier runs, ~68 °C, no thermal throttling.

Measured ceilings (`results/roofline.json`) [M]:

| Primitive | Measured |
|---|---:|
| Device copy bandwidth | **223.8 GB/s** |
| `add` bandwidth | 228.0 GB/s |
| `sum` read bandwidth | 248.6 GB/s |
| bf16 matmul 4096³ | **50.4 TFLOP/s** |
| bf16 matmul 8192×8192×2048 | 46.8 TFLOP/s |

The theoretical 256 GB/s GDDR6 figure is not achievable; all floors below use
the measured 223.8 GB/s and 50.4 TFLOP/s.

---

## 3. Where the step time goes, and how much is physics

Phase medians from `results/baseline.json` [M] (ms/step):

| Model | fwd | CE (fwd) | bwd | clip | opt | sum | host gap | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_75m` | 18.84 | 4.27 | 48.73 | 2.17 | 5.01 | 79.03 | 1.35 | 98.3 % |
| `moe_220m_a22m` | 11.90 | 3.91 | 25.11 | 4.74 | 15.20 | 60.87 | 3.58 | 94.4 % |
| `moe_280m_a28m` | 17.32 | 2.92 | 33.95 | 3.96 | 141.93 | 200.09 | 14.51 | 93.2 % |
| `moe_370m_a37m` | 15.75 | 3.81 | 38.18 | 10.31 | 23.25 | 91.30 | 2.53 | 97.3 % |
| `moe_500m_a50m` | 23.84 | 4.04 | 52.65 | 4.81 | 22.97 | 108.32 | 3.21 | 97.1 % |
| `moe_1b_a100m` | 42.64 | 4.04 | 89.97 | 9.34 | 45.97 | 191.96 | 8.66 | 95.7 % |

### 3.1 Optimizer is at the memory-bandwidth wall for 5/6 presets [M]+[F]

Effective traffic per parameter: PyTorch `AdamW` on bf16 params keeps bf16
moments → ~14 B/param (p read/write, grad read, m/v read/write); `Int8AdamW` →
~10 B/param. Using measured copy bandwidth:

| Model | Optimizer | Floor ms [F] | Measured opt ms [M] | % of BW wall | Verdict |
|---|---|---:|---:|---:|---|
| `dense_75m` | adamw | 4.82 | 5.01 | 96 % | at wall |
| `moe_220m_a22m` | adamw | 13.75 | 15.20 | 90 % | at wall |
| `moe_280m_a28m` | muon | 17.76 (BW) | 141.93 | 13 % | **FLOP-bound by Newton–Schulz** |
| `moe_370m_a37m` | adamw | 23.45 | 23.25 | 101 % | at wall |
| `moe_500m_a50m` | adamw_int8 | 23.63 | 22.97 | 103 % | at wall |
| `moe_1b_a100m` | adamw_int8 | 46.58 | 45.97 | 101 % | at wall |

### 3.2 Gradient norm + clip is at the read-bandwidth floor [M]+[F]

One pass over all gradients is the minimum for exact global-norm clipping:
`2 B × total_params / 223.8 GB/s`.

| Model | One-pass read floor ms [F] | Measured clip ms [M] | Note |
|---|---:|---:|---|
| `dense_75m` | 0.69 | 2.17 | norm + clip scale pass (`_foreach_mul_`) |
| `moe_220m_a22m` | 1.96 | 4.74 | clip-scale pass on steps with norm > 1 |
| `moe_280m_a28m` | 2.54 | 3.96 | |
| `moe_370m_a37m` | 3.35 | 10.31 | 2-pass (norm + scale) ≈ 10.05 ms floor |
| `moe_500m_a50m` | 4.73 | 4.81 | **98 % of one-pass floor** |
| `moe_1b_a100m` | 9.32 | 9.34 | **100 % of one-pass floor** |

`Int8AdamW` folds the clip scale into its update kernel (`apply_scale=False`),
so its clip cost is literally one read pass and it is already at 99–100 % of
the hardware read limit.

### 3.3 Compute phase (fwd + CE-fwd + bwd) [M]/[F]

Approximate MFU using 6·P_active·N over the compute phase (CE's 3 logits passes
not included in the numerator):

| Model | Compute phase ms | 6·P_active·N TFLOP | Achieved TFLOP/s | % of 50.4 peak |
|---|---:|---:|---:|---:|
| `dense_75m` | 71.84 | 1.895 | 26.4 | 52 % |
| `moe_220m_a22m` | 40.92 | 0.610 | 14.9 | 30 % |
| `moe_280m_a28m` | 54.19 | 0.814 | 15.0 | 30 % |
| `moe_370m_a37m` | 57.74 | 0.949 | 16.4 | 33 % |
| `moe_500m_a50m` | 80.53 | 1.498 | 18.6 | 37 % |
| `moe_1b_a100m` | 136.65 | 2.621 | 19.2 | 38 % |

30–38 % MFU on grouped MoE GEMMs with ~128–228 tokens/expert on 24 SMs is the
normal empirical kernel ceiling (verified tile sweep: BM=64, BN=64, BK=64,
warps=4, stages=3 optimal). This is **not** a code defect with 2× headroom.
For reference, the CCE head is a fixed ~16 ms fwd+bwd (only its ~4 ms forward
appears in the `CE` column; its backward recompute lives in `bwd`); best tiling
measured earlier in this audit was 15.58 ms vs 16.18 ms current (<4 %).

### 3.4 Physically irreducible vs. removable [F]/[M]

| Component | Status |
|---|---|
| Optimizer HBM traffic (14 / 10 B per param) | **Irreducible** without changing precision/optimizer — measured at 90–103 % of wall |
| Gradient norm read pass | **Irreducible** for exact global clipping (1–2 bytes per param); measured at 98–100 % of floor on 500M/1B |
| Muon NS5 matmuls on 280M | **Algorithmic cost** of Muon on MoE — removable only by changing optimizer (2.74× win) |
| CE logits math/memory (262k vocab) | **Irreducible** for the exact loss; tiling-optimal, chunk-size-invariant |
| Transformer compute (GEMM/attention) | Normal 30–52 % MFU at these shapes; no measured >=10 % kernel headroom |
| Host gap | 1.4–8.7 ms (GPU busy 93–98 %); CUDA-graph replay previously no win |

---

## 4. CTO findings F1–F8 — verdicts

| # | Claim | Verdict | Evidence / correction |
|---|---|---|---|
| **F1** | `float(total_norm.item())` hard sync each step; removing sync → +8.7 % (220M) | **Confirmed line exists; impact overstated** | `engine.py:84` does sync every step. Earlier arm removing *both* per-step barriers (norm `.item()` + loss `.item()`) gave only **+2.8 % min / +4.0 % p10** on 220M (measured earlier this audit). The per-tensor cost is mostly `torch._foreach_norm` dispatch, not the sync; new fused kernel removes per-tensor norms and fixes bf16 norm quantisation, but paired step A/B shows throughput change within noise. Kept the non-finite-grad gate. |
| **F2** | Per-expert `nn.ModuleList` → 1,091–1,151 param tensors → optimizer host cost scales with tensor count | **Confirmed tensor count; optimizer impact not present on wall clock** | Tensor counts measured: 88 / 1,091 / 823 / 883 / 823 / 1,151. Optimizer wall times for AdamW/Int8AdamW sit at 90–103 % of the bandwidth floor, so CPU dispatch is hidden behind HBM traffic at these sizes. Stacked 3-D expert tensor / `grouped_mm` was rejected: API/state-dict break with no measured gain. |
| **F3** | 262k LM head is a fixed ~16.7 ms/step, not tunable by `ce_chunk_size` | **Confirmed** | CE forward ~4 ms + backward recompute inside `bwd` ≈ 16 ms total; logits traffic 4096×262,144×2 B ≈ 2 GiB/pass dominates. Chunk-size sweep flat (16.7–18.4 ms); tile sweep best 15.58 vs 16.18 ms current (<4 %). Not a target. |
| **F4** | `grad_accum` improves tok/s | **Confirmed, with batch-size caveat** | 220M min-based: ga=1 **65,171** → ga=2 **74,378** (+14.1 %) → ga=4 **82,002** (+25.8 %) tok/s; per-4096-token step 62.9 → 55.1 → 50.0 ms. But ga multiplies the effective batch (8192 / 16,384 tokens per optimizer step) → optimization-quality trade, not free. 1B: ga=1 fits at 6.15 GiB; ga≥2 **OOMs** on 7.62 GiB without gradient checkpointing (accumulated grads + next micro-batch activations exceed VRAM). |
| **F5** | Host/GPU balance: GPU really busy, nothing left on host | **Confirmed** | GPU busy 93.2–98.3 % from phase sums; host gap 1.4–8.7 ms. CUDA-graph replay earlier gave 84.3 vs 78.8 ms (no win). |
| **F6** | Memory ceiling: 1B MoE fits at 6.15/7.62 GiB; dense ~1B OOM; dense ≈500M, MoE ≈1B total ceiling | **Confirmed** | Peak 1B = 6.15 GiB measured. 1B ga≥2 OOM. Note 1B's preset declares `gradient_checkpointing=True` but the training defaults silently forced it off — see config bug below; a warning is now emitted. |
| **F7** | Muon hurts on this card (280M/A28M 19.9k vs 370M/A37M 41.4k with AdamW) | **Confirmed, cause corrected; switch applied on request** | Not "SM count" — Muon NS5 runs ~12.7 TFLOP of batched matmuls on 1,008 expert matrices per step. Same-model sweep: muon 20,041 → adamw 48,779 → adamw_int8 **54,928 tok/s** = **2.74×** (min 2.90×), VRAM 3.32 → 2.07 GiB. Only `moe_280m_a28m` shipped `muon`; preset switched to `adamw_int8` on 2026-12-16 (re-measured min 56,755 tok/s, VRAM 2.07 GiB). |
| **F8** | `estimate.py` ~4× pessimistic (dense 75M 6.55 GiB vs 1.69 GiB) | **Confirmed: 3.1× pessimistic for 1B** | 1B estimate 19.6 GiB vs 6.15 GiB measured. Phantom parts: fp32 AdamW m+v (7.77 GiB) ignoring configured `adamw_int8` (~2.0 GiB), fp32 master weights (3.88 GiB, not used by PyTorch AdamW on bf16), full logits 2.0 GiB (chunked CE never materialises them), activation formula 2.03 GiB. `estimate()` is called by no production code (tests/docs only) → docs-accuracy issue; formulas left unchanged because tests assert its documented worst-case assumptions. |

### Config bug found during verification (fixed)
All six presets silently received `gradient_checkpointing=False`.
`train_quota_aware.py` unconditionally did
`d["gradient_checkpointing"] = defaults["grad_ckpt"]` (default False),
discarding the `gradient_checkpointing=True` declared inside the
`moe_1b_a100m` preset block. Effective behavior was preserved (keeps
throughput/memory behavior) but a `UserWarning` is now emitted whenever a
preset's declaration contradicts the defaults. The pre-existing gap in
`grad_accum` (1B ga≥2 OOM) is exactly why the 1B preset wanted checkpointing.

---

## 5. N1–N10 coverage

| # | Topic | Status | Finding |
|---|---|---|---|
| **N1** | `torch.compile` | NOT MEASURED in this pass | No reason to expect gain: GPU busy 93–98 %, host gap ≤8.7 ms; project log already records compile at 1.00× and CUDA-graph replay was slower. |
| **N2** | Grouped MoE GEMM efficiency | Measured (tiling verified earlier; MFU here) | Tile sweep confirms BM=64/BN=64/BK=64/warps=4/stages=3 optimal; compute MFU 30–38 % for MoE (52 % dense) at ~128–228 tok/expert — normal for these shapes, not a loss. |
| **N3** | Attention / GDN chunk kernel internals | NOT MEASURED (isolated) | Contained in fwd/bwd; overlapped GPU busy 93–98 %, no standalone profile of a large gap. |
| **N4** | DDP/NCCL multi-GPU path | NOT MEASURED | Single GPU only here; CPU gloo tests only. |
| **N5** | `num_workers>0` / disk streaming | NOT MEASURED | Benchmark uses in-memory corpus; production dataloader throughput unmeasured. |
| **N6** | Checkpoint/eval loop overhead (every 500/200 steps) | NOT MEASURED | Per-step benchmark excludes it; average-throughput impact unknown (not in per-step answer). |
| **N7** | Gradient-checkpointing recompute ratio | NOT MEASURED (systematic) | Only the OOM boundary was observed; 1B's declared grad-ckpt was silently overridden (now warned). |
| **N8** | Batch/seq scaling (B=16/32, T=1024/2048) | Partially measured | Only ga sweep at B=8/T=512 measured (+14 % ga2, +26 % ga4 min on 220M; 1B ga≥2 OOM). Larger B/T NOT MEASURED. |
| **N9** | FP8 / TF32 / activation offload | NOT MEASURED | TF32 is only enabled in the harness context; Ada FP8 via torchao not tested; NEXT_STEPS' 1.4–1.7× FP8 expectation is unverified here. |
| **N10** | Tokenizer production pipeline | NOT MEASURED | Out of training-step scope; in-memory 1.2M-token corpus only. |

---

## 6. Changes landed

| File | Change | Numerical effect | Tests |
|---|---|---|---|
| `neuratal/kernels/grad_norm.py` (new) | Single-launch Triton pointer-table sum-of-squares over all gradients, fp32 accumulation, fixed `_GRID=1024` deterministic reduction; pointer table re-uploaded only when buffer addresses change. | Norm accuracy improves from bf16-per-tensor error (~1e-4–1.4e-3 rel) to ~1e-8–2e-7 vs fp64; clip decision can differ only within ~1e-3 of the threshold (≤0.1 % scaling difference). Deterministic, resume bit-exact. | 13 new tests in `tests/test_grad_norm_kernel.py` |
| `neuratal/training/engine.py` | `fast_clip_grad_norm_` tries `_fused_grad_norm_sq()` first; `NEURATAL_FUSED_CLIP=0` env kill switch; falls back to torch `_foreach_norm` path; still honors monkeypatched `clip_grad_norm_` (used by tests). | see above | existing engine tests + new kernel tests |
| `train_quota_aware.py` | Added `import warnings` + `warnings.warn(...)` when a preset's `gradient_checkpointing` declaration contradicts defaults; behavior unchanged. | none | full suite |
| `benchmarks/verify_performance.py` (new) | Reproducible measurement harness: `roofline`, `baseline`, `opt`, `ga`, `clip-ab`; writes raw JSON to `benchmarks/verification/results/`. | none | runnable directly |
| `train_quota_aware.py` (2026-12-16 follow-up) | `moe_280m_a28m` preset optimizer `muon` → `adamw_int8` (lr 8e-4 unchanged). Optimizer algorithm change (not a code fix); tests still 551 passed / 3 skipped. | Training dynamics change (AdamW-style adaptive moments instead of Muon orthogonalised updates); measured 2.74× mean / 2.90× min tok/s, VRAM 3.32 → 2.07 GiB, 10B-token min-based hours 142.1 → 49.0 (fresh preset run) / 47.0 (controlled sweep). | full suite 551 passed |
| `benchmarks/verification/results/` | Raw measurements: `roofline.json`, `baseline.json`, `baseline_pre_fix.json`, `clip-ab.json`, `opt.json`, `ga.json`, `junit.xml`. | — | — |

Test suite: **551 passed, 0 failed, 3 skipped** (64.0 s; `junit.xml`).
(Issue with `/tmp` quota was environmental; cleaned `/tmp/pytest-of-justerdem14` before run.)

### Accuracy test evidence
- `torch._foreach_norm` returns per-tensor norms in the **gradient dtype**
  (bf16), so stacking their fp32 sum inherits each term's rounding error
  (measured 1e-4–1.4e-3 relative on bf16 grad sets).
- New kernel accumulates squares in fp32 and reduces over a fixed 1,024-slot
  partial buffer in a fixed order each call → same result every call
  (determinism test) and matches fp64 ground truth to ~1e-8–2e-7.
- Mixed dtypes, non-contiguous, CPU, float64 grads fall back cleanly to torch.

---

## 7. grad_accum trade-off (F4) [M]

`moe_220m_a22m`, B=8, T=512, min-based per-arm (`results/ga.json`):

| grad_accum | tokens/opt step | min ms/step | tok/s (min) | tok/s (mean) | ms per 4096 tok | 10B tok hours (min) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 62.85 | 65,171 | 52,392 (spread 14.6 %) | 62.85 | 42.6 |
| 2 | 8,192 | 110.14 | 74,378 | 60,496 | 55.07 | 37.4 |
| 4 | 16,384 | 199.80 | 82,002 | 70,455 | 49.95 | 33.9 |

Min-based +14.1 % (ga=2), +25.8 % (ga=4). This amortises per-step fixed cost
(clip + optimizer + host gap), but changes effective batch size — a
quality/hyperparameter trade. 1B: ga=1 6.15 GiB fits; ga=2 OOMs on 7.62 GiB
(verified in a clean process; grad accumulation holds ~2 GiB of gradients alive
while the next 2.1 GiB activation set is live; the preset's intended
`gradient_checkpointing=True` is what would make it fit).

---

## 8. Noise and measurement caveats

- Isolated 10-step medians with two repeats reproduced the project's numbers
  within 3–7 % (always slightly slower) and 1B peak VRAM exactly.
- With Firefox/GNOME/Zoom active, load average reached 3–5 and individual
  steps spread 20–50 %; repeat spreads up to 20 % appeared. On a quiet
  earlier run, repeat spreads were 0.44–0.88 %.
- Therefore: median-protocol numbers are reported as asked, but any before/
  after comparison uses **interleaved per-step A/B on one model instance** and
  the **minimum** (p10 also shown). The earlier 8–17 % deltas attributed to the
  fused norm kernel were noise; the honest speed delta from that change is ~0.
- The harness adds one loss `.item()` inside the timed step that the real
  `_run_train_loop` accumulates on device; this makes absolute tok/s slightly
  pessimistic (~1–3 %), symmetric across arms.

---

## 9. Files

- Raw results: `benchmarks/verification/results/*.json` (incl. `baseline_280m_post_switch.json`, `junit.xml`)
- Harness: `benchmarks/verify_performance.py`
- Reproduction notes: `benchmarks/verification/README.md`
- Frozen candidate snapshot: `versions/v2.0.0-candidate/`
  (`SOURCE/`, `file_manifest.json`, `benchmark_results/`, …)
- Docs index / superseded audit map: `docs/README.md`
