# NTransformer (Neuratal Transformer) v2.2.2

**An ultra-fast, transparent PyTorch + Triton + FP8 decoder-only Transformer architecture, training engine, and CUDA-graph decode stack — built to push single GPUs (from an 8 GB RTX 4060 Laptop to an 80 GB H100) right up to hardware roofline.**

Train **Dense (GQA, RoPE, SwiGLU, RMSNorm, G1 Gated Attention, Canon-ABCD)**, **sparse & coarse Mixture-of-Experts (Grouped-GEMM & FP8SwiGLU MoE)**, and **Frontier (Gated DeltaNet + mHC/Sinkhorn + softcap `flex_attention`)** models with custom fused Triton kernels, **`MiniAdamW` (`266.5 GB/s`)**, and **chunked BF16 `Muon PE(4)`**.

[![Release](https://img.shields.io/badge/release-v2.2.2-brightgreen.svg)](https://github.com/Neuratal/NTransformer/releases/tag/v2.2.2)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-580%20passed%20%C2%B7%203%20skipped-brightgreen.svg)](tests/)
[![GPU](https://img.shields.io/badge/verified-RTX%204060%208GB%20%28sm__89%2B%29-76B900.svg)](#measured-benchmarks-rtx-4060-laptop-8-gb)

<p align="center">
  <img src="docs/assets/but_it_refused.jpg" alt="But it refused - NTransformer v2.2.2" width="520">
</p>

---

## What's New in v2.2.2 — Autonomous Audit, 7 Real Bug Fixes & `+26.6%` Fused MoE

Right before starting our next long pretraining run on `v2.2.1`, we ran a paranoid top-to-bottom autonomous correctness audit and profiler pass — and caught **7 real P0/P1 bugs** plus two Triton tile bottlenecks hiding in plain sight:

| `v2.2.2` Upgrade | Before (`v2.2.1`) | After (**`v2.2.2`**) | Gain / Impact |
|---|---:|---:|---|
| **`MoE 280M` (`FP8 + MiniAdamW in_bwd`)** | `80.1 ms` (`51.2k tok/s`) | **`63.3 ms` (`64.8k tok/s`)** | **`+26.6%` E2E** (`64×64` fused `bwd_dw+MiniAdamW`, `-20.6%` kernel, won/tied 12/12 shapes) |
| **`Dense 141M` (`T=2048, FP8, MiniAdamW`)** | `172.4 ms` (`35.6k tok/s`) | **`154.4 ms` (`39.8k tok/s`)** | **`+11.7%` E2E** (`64×128` Cut-CE tiles for `N≤4096`; kept `128×64` for `N>4096` after catching a `+7%` regression) |
| **`MoE 280M BF16` CUDA-Graph Decode** | `289.2 tok/s` (eager) | **`1,461.5 tok/s`** | **`4.35×` vs eager** *(+ `Dense 141M +G1QKV`: **`708.1 tok/s`**, `7.48×` vs eager)* |
| **CUDA-Graph `generate()` Sampling & Rep. Penalty** | 3-D `[1,1,V]` crash | **Fixed + bit-exact** | Removed extra `.unsqueeze(0)` breaking `do_sample=True` & `repetition_penalty != 1.0` |
| **`MoE + Canon-ABCD` (`use_canon_layers=True`)** | CPU crash / silent CUDA skip | **CPU=CUDA parity + cached decode** | Disabled ill-defined 2-D `canon_d` on routed experts; kept 3-D zero-masked `canon_d` on `shared_expert` |
| **Pinned Host-Buffer Prefetcher DMA Race** | 2-slot race window | **Event-fenced** | Per-slot `torch.cuda.Event` sync prevents CPU overwriting pinned buffers mid-H2D DMA |
| **WSD Checkpoints, `eval()` Grads, Elastic & Validation** | 4 silent edge-case bugs | **All 4 fixed + tested** | WSD `scheduler_name` saved honestly, `GQA` `eval()`+grad guarded, `slice_model()` preserves Canon, `HybridCache`/speculative/small-val validated |

*(All `v2.1 + v2.2 + v2.2.1` architectural and roofline gains remain intact below — test suite now at **`580 passed, 3 skipped, 0 failed`**.)*

---

## Core Engine Highlights *(v2.1 + v2.2 + v2.2.1 Foundation)*

In `v2.0.0` we said *"next round is going bigger, Dense, and wiser."* Before training our next model, we spent days ripping apart every remaining millisecond and megabyte on an **RTX 4060 Laptop (`7.625 GiB` usable VRAM, `sm_89`)** until all three training architectures hit hardware roofline (**`48.0 TFLOPS` BF16 Muon**, **`50.5 TFLOPS` real Dense FP8**, **`266.5 GB/s` L2-assisted optimizer bandwidth**):

### Headline v2.2.1 Speedups *(Measured on RTX 4060 Laptop 8 GB, `torch 2.15.0+cu132`, `CUDA 13.2`, `Triton 3.9.0`)*

| Breakthrough / Workload | Before | After (**v2.2.1**) | Gain | VRAM / Notes |
|---|---:|---:|---:|---|
| **Native `sm_89+` FP8 Tensor Core peak** | `45.3 TF` (BF16) | **`116.2 TF` (FP8 E4M3)** | **`2.56×`** | real MLP `79.7–82.7 TF` (`2.0–2.3×`) |
| **`Dense 500M`** *(v2.1 BF16 → v2.2 FP8+MiniAdamW)* | `378.4 ms` | **`243.5 ms` (`16.8k tok/s`)** | **`1.55×`** | **`4.48 GiB`** (`50.5 TF` real = `43.4%` MFU!) |
| **`Dense 300M` / `200M` / `150M` / `75M` FP8** | v2.1 BF16 | **`25.0k / 35.3k / 42.7k / 76.9k tok/s`** | **`1.33×–1.47×`** | `3.33 / 2.32 / 1.95 / 1.22 GiB` |
| **`MoE 1B A100M`** *(v2.1 ckpt → v2.2 NO-CKPT!)* | `321.1 ms` | **`137.2 ms` (`29.8k tok/s`)** | **`2.34×`** | **`4.90 GiB`** *(was `6.40 GiB`, no grad ckpt!)* |
| **`MoE 280M A28M`** *(v2.1 → v2.2 Fused MoE)* | `88.3 ms` | **`49.8 ms` (`82.2k tok/s`)** | **`1.77×`** | **`1.68 GiB`** (`3.4 h / 1B tok`) |
| **`MoE 1.8B A200M`** *(64 experts, top-4)* | OOM on 8 GB | **Fits & trains (`10.3k tok/s`)** | **NEW** | **`5.49 GiB`** via `MiniAdamW step_in_backward` |
| **Coarse High-Active `FP8SwiGLU` MoE** | BF16 Grouped | **`28.7k` (`E4k1`) / `25.5k` (`E4k2`)** | **`+21%–37%`** | `−0.14 to −0.24 GiB`, zero-copy `pad_to=16` |
| **Custom `MiniAdamW` kernel** *(vectorized `BPC=16`)* | `122.5 GB/s` | **`266.5 GB/s`** | **`2.18×`** | **`1.06 B/param`**, >100% HBM peak via L2 |
| **Fused MoE `bwd_dw + MiniAdamW` epilogue** | unfused `dw_all` | **in-register update** | **`−4.76 GB/step`** | removes `1,008` launches on MoE 1B |
| **Chunked BF16 `Muon PE(4)`** *(vs `MiniAdamW`)* | `9.3093` val | **`8.8536` val (`−0.4557` nats!)** | **`−50%` opt VRAM** | equal-wall (`−0.2422` nats equal-tok!) |
| **`+G1(headwise) + QK-Norm + ValueResidual`** | `8.5575` val | **`8.3909` val (`−0.1666` nats!)** | `+0.2M` params | proven on real `NTokenizer v0.3` corpus |
| **Gated DeltaNet WY Schur-Inverse** *(layer)* | `5.797 ms` | **`0.808 ms`** | **`7.17×`** | Frontier 75M real train **`1.55×`**, `−516 MiB` |
| **Cut Cross-Entropy v2** *(full-width `F=768`)* | `37.59 ms` | **`17.16 ms`** | **`2.19×`** | `−100 MiB` VRAM, never allocates full logits |
| **CUDA-Graph Decode** *(`dense_75m` / `moe_280m`)* | `933 / 732 tok/s` | **`1,140.6` / `1,132.7 tok/s`** | **`1.22× / 1.55×`** | `0.88 ms/tok`, fused `M=1` GEMV (`5.33×`) |

*(Plus all v2.0.0 foundations retained: **`13.0×–13.2×`** fused `Int8AdamW`, **`6.17×`** compiled `flex_attention` softcap, zero-sync persistent Grouped-GEMM MoE, and fp32 single-launch gradient clipping.)*

> Full raw logs & every rejected experiment: [`OPTIMIZATION_LOG.md`](OPTIMIZATION_LOG.md) · [`benchmarks/OPTIMIZATION_REPORT.md`](benchmarks/OPTIMIZATION_REPORT.md) · [`docs/performance_verification_2026-12-16.md`](docs/performance_verification_2026-12-16.md) · [`NEXT_STEPS.md`](NEXT_STEPS.md)

---

## Measured Benchmarks (RTX 4060 Laptop 8 GB)

### 24-Hour Single-Laptop `1× Chinchilla` ParameterMaxxer Winners *(80°C Heat-Soak, Real Corpus)*

| Architecture | Config (`+G1QKV`, `FP8`, `BF16 Muon PE(4)`) | Vocab | Speed (`tok/s`) | Peak VRAM | `1× Ch.` Time *(−10%)* | Equal-Wall `VAL` |
|---|---|---:|---:|---:|---:|---:|
| **`Dense 149.0M`** *(EN 32K)* | `H=1024, L=13, I=2816` | `32K` | **`40,861`** | `~3.5 GiB` | **`22.5 h`** (`2.98B` tok) | — *(+2 layers)* |
| **`Dense 141.1M` (#1 Overall)** | `H=1024, L=11, I=2816` | `262K` | **`36,842`** | `3.61 GiB` | **`23.6 h`** (`2.82B` tok) | **`8.5833`** |
| `FP8-MoE E4k2 196.4M-A118.6M` | `L=9, ed=1408` | `262K` | `34,518` | `4.24 GiB` | `21.2 h` (`20A`) | `L=10: 8.6561` |
| `FP8-MoE E8k2 323.9M-A111.5M` | `L=9, ed=1280` | `262K` | `~30,655` | `5.39 GiB` | `22.6 h` (`20A`) | `8.7032` |

### 200-Step Real-Corpus Convergence Proof (`NTokenizer v0.3`)
- **`Dense 75M`:** `BF16 + Int8AdamW` (`15.6s`, `val@200 = 9.2818`) → **`FP8 + FP8SwiGLU + Muon PE(4)` (`16.2s`, `val@200 = 8.5415`, `−0.7403` lower val loss!)**
- **`MoE 280M`:** `BF16 + Int8AdamW` (`14.0s`, `val@200 = 8.9153`) → **`FP8 + Fused MoE MiniAdamW` (`12.0s`, `val@200 = 8.8287`, faster AND `−0.0866` better!)**

---

## Custom Triton Kernels & Optimizers (`neuratal/kernels/`)

- **`fp8.py`:** Native `sm_89+` FP8 E4M3 `FP8Linear`, delayed scaling, bit-exact `(x_fp8, x_fp8_t)` + `pad_to=16`, fused `FP8SwiGLU` MLP (`100%` `state_dict` compatible).
- **`mini_adamw.py` & `int8_adamw.py`:** Custom Adam-mini (`1.06 B/param`, `266.5 GB/s`), 1-launch persistent multi-tensor step, and `step_in_backward=True` L2-hot parameter updates.
- **`muon_fused.py`:** Chunked BF16 `MuonAdamW`, zero-copy symmetric Triton NS5 / Polar Express 4-step (`muon_pe`), and `normuon`.
- **`fused_linear_ce.py`:** Zero-logit Cut Cross-Entropy v2 + full-width cuBLAS `addmm_` (`2.19×`).
- **`moe_grouped.py`:** Zero-sync persistent Grouped-GEMM MoE, zero-atomic gather/combine (`3.1×`), in-place `ga > 1` `dW` accum, and fused `bwd_dw + MiniAdamW` epilogue.
- **`qkv_prep.py`, `canon.py`, `gdn_wy.py`, `gdn_chunk.py`, `sinkhorn.py`, `mhc_fused.py`:** Universal fused QKV+QK-Norm+RoPE+v_res (`9.34×`), Canon-ABCD (`11.3×`), GDN WY Schur-inverse (`7.17×`), fused mHC/Sinkhorn.
- **`decode_gemv.py`, `kv_decode.py`, `grad_norm.py`:** `1,140+ tok/s` CUDA-graph decode kernels and fp32 single-launch gradient clipping.

---

## Comparison with Well-Known Frameworks

Full honest matrix in [`docs/comparison.md`](docs/comparison.md):
- **vs Hugging Face Transformers / Unsloth:** HF is the massive model zoo & serving ecosystem; Unsloth excels at LoRA/QLoRA fine-tuning. **NTransformer v2.2.2** is a lean, zero-black-box **from-scratch pretraining & decode engine** shipping FP8, `MiniAdamW`, BF16 `Muon PE(4)`, Cut-CE, Grouped/Coarse MoE, Gated DeltaNet, G1 Gated Attention, and Canon in one readable Apache-2.0 repo.
- **vs Megatron-LM / Transformer Engine:** Those own multi-node H100/B200 clusters (TP/PP/EP/NCCL). **NTransformer** pushes a **single 8 GB laptop GPU** (or single datacenter GPU) straight to hardware roofline without cluster complexity. *(Multi-GPU NCCL is not done yet; CPU `gloo` DDP is verified.)*
- **vs nanoGPT:** nanoGPT is a minimalist GPT-2 teaching script. **NTransformer** is a full modern kernel & optimizer engine with `580` passing tests and bit-exact deterministic resume.

---

## Installation & Quick Start

Requires Python ≥ 3.10. Verified on Linux with Python `3.14.4`, PyTorch `2.15.0+cu132`, CUDA `13.2`, Triton `3.9.0`.

```bash
pip install -e .             # runtime: torch>=2.4, safetensors>=0.4
pip install -e .[dev]        # + pytest, numpy
```

```python
import torch
from neuratal import NeuratalModel, NeuratalConfig
from neuratal.training.data import SyntheticTokenDataset
from neuratal.training.engine import TrainConfig, train

cfg_model = NeuratalConfig(
    vocab_size=32_768, hidden_size=1024, embedding_size=None,
    num_hidden_layers=13, num_attention_heads=16, num_key_value_heads=4,
    intermediate_size=2816, max_position_embeddings=2048,
    qk_norm=True, use_value_residual=True, gated_attention="headwise",
)
model = NeuratalModel(cfg_model).to("cuda", torch.bfloat16)
ds = SyntheticTokenDataset(64, 512, vocab_size=32_768, seed=1)
cfg_train = TrainConfig(
    precision="bfloat16", fp8=True, optimizer="muon_pe", muon_ns_steps=4,
    max_steps=10, warmup_steps=2, out_dir="checkpoints/demo", device="cuda",
)
model, history = train(model, ds, None, cfg_train)
```

```bash
python -m pytest tests/ -q                                   # 580 passed, 3 skipped
python benchmarks/benchmark_perf_suite.py --out benchmarks/latest_results.json
```

---

## Documentation

- [Optimization Log (v2.0 → v2.2.2)](OPTIMIZATION_LOG.md) · [Optimization Report](benchmarks/OPTIMIZATION_REPORT.md) · [Next Steps](NEXT_STEPS.md)
- [Performance Verification (2026-12-16)](docs/performance_verification_2026-12-16.md)
- [Framework Comparison](docs/comparison.md) · [Architecture](docs/architecture.md) · [Training](docs/training.md) · [Inference](docs/inference.md)
- [Context Length (16K/32K)](docs/context-length.md) · [Tokenizer Integration](docs/tokenizer-integration.md) · [Limitations](docs/limitations.md) · [Changelog](CHANGELOG.md)

**Related Neuratal projects:** [NTokenizer (GitHub)](https://github.com/Neuratal/neuratal-tokenizer) · [NTokenizer (Hugging Face)](https://huggingface.co/Neuratal/ntokenizer) · [NTransformer (Hugging Face)](https://huggingface.co/Neuratal/ntransformer)

---

## First Model Trained with NTransformer (Honest Research Checkpoint)

- **[Yuki Base — `Neuratal/yuki-nos1-205m-a10m-base` (Hugging Face)](https://huggingface.co/Neuratal/yuki-nos1-205m-a10m-base)** — our first from-scratch `205M-A10M` sparse MoE base model (`385K` steps, `6.31B` CC0/public-domain tokens, `20h 03m` on a single RTX 4060 Laptop, `2.75 GiB` VRAM, `64/64` active experts, `0` dropped tokens). Published openly under **CC0-1.0** with its full post-mortem (`~10M` active + `embedding_size=64` hit a hard ceiling).

---

## A Note From Behind the Keyboard

I'll be completely honest with you: after shipping `v2.2.1`, I genuinely thought we were done tweaking the engine and ready to hit "go" on our next big pretraining run.

Famous last words.

Out of pure paranoia (and a healthy distrust of my own past confidence), we tore the entire repository open for an autonomous bug-hunt and profiler audit — and *oh boy*, am I glad we didn't skip it:

- A single `.unsqueeze(0)` was quietly turning CUDA-graph logits into 3-D pasta the second anyone dared enable `do_sample=True` or `repetition_penalty` — because apparently my past self assumed nobody would ever want to *sample* from a language model.
- Turning on `MoE + Canon` crashed on CPU with a polite `ValueError`, while on CUDA the Triton grouped MoE just smiled, nodded, skipped `canon_d` completely, and handed back zero gradients like nothing happened.
- Our 2-slot pinned host-buffer prefetcher was politely asking CPU and async H2D DMA not to trample each other using nothing but vibes and good fortune. It now has actual `torch.cuda.Event` fences.
- WSD runs were proudly signing every checkpoint's `trainer_meta.json` as `"warmup_cosine"` — identity crisis resolved.
- And while we were under the hood, we noticed our fused MoE `bwd_dw + MiniAdamW` kernel was feeding Tensor Cores `32×32` appetizer tiles when they wanted `64×64`. Fixing that gave **`MoE 280M` another `+26.6%` end-to-end speedup** (`51.2k → 64.8k tok/s`), Cut-CE tile tuning gave **`Dense 141M` (`T=2048`) `+11.7%`**, and yes — we also caught ourselves making `CCE bwd_dx` 7% *slower* at `N=6144` and reverted that branch immediately, because benchmarks beat ego every day of the week.

Is `v2.2.2` perfect? Probably not — software never is, and any repo that tells you it has zero bugs is either lying or hasn't written tests yet. But every single fix here is backed by a real reproduction, a regression test (`580 passed`), and honest numbers straight off an 8 GB laptop GPU that still refuses to act its size.

Thank you to everyone who starred, forked, poked at the kernels, or just quietly cheered from the sidelines. Now — *for real this time* (probably) — we're taking `v2.2.2` into **`Neuratal-NOS2-400M-G`**.

***\* But it refused.***

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Built by **Neuratal** (`neuratal.com`).
