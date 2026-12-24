# NTransformer (Neuratal Transformer) v2.0.0

**A fast, transparent PyTorch + Triton decoder-only Transformer architecture and LLM training engine for single-GPU (8 GB VRAM+) pretraining, MoE research, and NTokenizer integration — built by Neuratal.**

Train real **Dense (GQA, RoPE, SwiGLU, RMSNorm)**, **sparse Mixture-of-Experts (Grouped-GEMM MoE)**, and **Frontier (Gated DeltaNet + mHC/Sinkhorn + softcap `flex_attention`)** models with custom fused Triton kernels that **actually fly on an RTX 4060 Laptop**.

[![Release](https://img.shields.io/badge/release-v2.0.0-brightgreen.svg)](https://github.com/Neuratal/NTransformer/releases/tag/v2.0.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-551%20passed%20%C2%B7%203%20skipped-brightgreen.svg)](tests/)
[![GPU](https://img.shields.io/badge/verified-RTX%204060%20Laptop%208GB-76B900.svg)](#measured-benchmarks-rtx-4060-laptop-8-gb)

<p align="center">
  <img src="docs/assets/but_it_refused.jpg" alt="But it refused - NTransformer v2.0.0" width="520">
</p>

---

## Why NTransformer v2.0.0?

Most modern LLM training engines assume multi-GPU H100 clusters, hide critical math behind giant abstractions, or publish cherry-picked numbers. **NTransformer v2.0.0** takes the opposite path: **readable code, custom fused Triton kernels, ruthless honesty, and real measured proofs on a single 8 GB laptop GPU.**

### Headline v2.0.0 Speedups *(Measured on RTX 4060 Laptop 8 GB, `torch 2.15.0+cu132`, `Triton 3.9.0`, `BF16`)*

| Optimization / Workload | Before | After (**v2.0.0**) | Speedup | VRAM Impact |
|---|---:|---:|---:|---:|
| **`Int8AdamW` optimizer kernel** *(75M)* | `71.58 ms` | **`5.52 ms`** | **`13.0×`** | register-fused |
| **`Int8AdamW` optimizer kernel** *(1B MoE)* | `259.02 ms` | **`19.63 ms`** | **`13.2×`** | register-fused |
| **Causal `attn_logit_softcap`** *(compiled `flex_attention`)* | eager `O(T²)` | **`flex_attention` `O(T)`** | **`6.17×`** | flash-scale |
| **`dense_75m` (`B=2, T=512, Int8AdamW`) step** | `118.11 ms` | **`40.55 ms`** | **`2.91×`** | `1.19 → 0.93 GiB` |
| **`moe_280m_a28m` preset** *(`muon → adamw_int8`)* | `19.5k tok/s` | **`56.8k tok/s` (min)** | **`2.90×`** *(2.74× mean)* | `3.32 → 2.07 GiB` |
| **Real training: `frontier_75m` (`GatedDeltaNet+mHC`)** | `4,010 tok/s` | **`8,163 tok/s`** | **`2.04×`** | **`−699 MiB`** |
| **Real training: `moe_280m_a28m` (real corpus)** | `12,101 tok/s` | **`24,255 tok/s`** | **`2.00×`** | **`−308 MiB`** |
| **Real training: `dense_75m` (`adamw`, real corpus)** | `19,681 tok/s` | **`28,541 tok/s`** | **`1.45×`** | **`−129 MiB`** |
| **Parity check** *(40 steps, exact batch order)* | `val_loss 8.8948` (`7.63s`) | **`8.8949` (`5.07s`)** | **`1.50×`** | `Δ = +0.0001` |

> Full raw JSON reports & methodology: [`benchmarks/OPTIMIZATION_REPORT.md`](benchmarks/OPTIMIZATION_REPORT.md) · [`docs/performance_verification_2026-12-16.md`](docs/performance_verification_2026-12-16.md) · [`OPTIMIZATION_LOG.md`](OPTIMIZATION_LOG.md)

---

## Real-World Throughput on Our Hardware (`RTX 4060 Laptop, 7.625 GiB usable VRAM`)

Every figure below is **actually measured on this single laptop** — no extrapolation, no marketing multipliers:

### Dense Models (`vocab=32,768`, full-width `embedding_size=hidden_size`, `BF16`, `Int8AdamW`, `chunked CE`)

| Geometry | Params | Grad Ckpt | Seq / BS | Peak VRAM | Speed (`tok/s`) | 1× Chinchilla (`20×N`) | Realistic Time *(−10%)* |
|---|---:|:---:|:---:|---:|---:|---:|---:|
| `d=576, L=16, H=9/3` | `75.5M` | No | `2048 / 8` | `5,938 MiB` | **`39,718`** | `1.51B` | `11.7 h` |
| `d=640, L=16, H=10/2` | `91.8M` | No | `2048 / 8` | `6,544 MiB` | **`35,950`** | `1.84B` | `15.8 h` |
| `d=768, L=12, H=12/4` | `100.7M` | No | `2048 / 6` | `4,745 MiB` | **`33,297`** | `2.01B` | `18.7 h` |
| **`d=768, L=14, H=12/4`** | **`113.3M`** | **No** | **`2048 / 6`** | **`5,468 MiB`** | **`29,811`** | **`2.27B`** | **`23.5 h`** |
| `d=768, L=14` | `113.3M` | No | `1024 / 12` | `5,468 MiB` | **`31,424`** | `2.27B` | `22.3 h` |
| `d=768, L=24` | `176.2M` | No | `2048 / 4` | `6,364 MiB` | **`18,525`** | `3.52B` | `58.7 h` |
| `d=896, L=26` | `256.0M` | Yes | `2048 / 4` | `1,848 MiB` | **`12,213`** | `5.12B` | `129.4 h` |
| `d=960, L=32` | `346.1M` | Yes | `2048 / 4` | `2,401 MiB` | **`8,811`** | `6.92B` | `242.5 h` |
| `d=1024, L=28` | `371.3M` | Yes | `2048 / 2` | `2,344 MiB` | **`8,908`** | `7.43B` | `257.3 h` |

### Completed Real 20-Hour Pretraining Proof (`Yuki / NOS-1`, `205M-A10M` Sparse MoE)

- **Architecture:** `8` MoE layers, `64` experts (`top-2`, `sigmoid_topk`, `aux_free`), `d=256`, `vocab=32,768`, **native `8,192` context** (`205,166,350` total / `~10.13M` active params)
- **Measured Run:** `385,000 / 385,000` steps · **`6,308,528,128` (`6.31B`) tokens** · **`20h 03m`** (`72,182.9 s`)
- **Throughput / VRAM:** **`~87.4k tok/s` average** (`~115.5k tok/s` peak calibration) · **`2,815.92 MiB` (`2.75 GiB`) peak VRAM**
- **Stability:** `64/64` active experts throughout all `1,925` log points · **`0` dropped tokens** · `router_collapse_alert=false` · `val_loss 3.7717`
- **Honest Lesson:** The **engine** passed flawlessly — the **model capacity** (`~10.13M` active, `~3.7M` shared attention backbone) hit a hard ceiling for open-ended natural conversation. Next round is **bigger, Dense, and wiser.**

---

## Core Features & Custom Triton Kernels (`neuratal/kernels/`)

- **Zero-logit Triton Cut Cross-Entropy** (`fused_linear_ce.py`): Split-V online-LSE forward, split-V `d_x`, zero-atomic single-write `d_E`. **Never materializes `[B, T, V]` logits in HBM** — trains `262,144`-vocab models inside 8 GB VRAM.
- **Single-Pass Fused Triton `Int8AdamW`** (`int8_adamw.py`): Blockwise signed-int8 / log-uint8 moments dequantized, updated, re-quantized, and applied in registers in one launch (`13×` speedup).
- **Fused `MuonAdamW`** (`muon_fused.py`): Triton pre/post Newton-Schulz kernels + double-buffered `baddbmm` NS5 orthogonalization.
- **Zero-Sync Persistent Grouped-GEMM MoE** (`moe_grouped.py`): All experts execute in one persistent Triton launch with zero `offsets.tolist()` CPU-GPU stalls and full checkpoint compatibility.
- **Frontier Architecture Support**: Chunkwise Triton **Gated DeltaNet** (`gdn_chunk.py`), fused register-resident **Sinkhorn-Knopp** (`sinkhorn.py`) & unrolled `N=4` **mHC** (`mhc_fused.py`), and compiled **`flex_attention` softcap**.
- **Single-Launch fp32 Gradient Clipping** (`grad_norm.py`): Accurate fp32 sum-of-squares norm + conditional scaling (`NEURATAL_FUSED_CLIP=0` kill switch).
- **Deterministic Checkpointing & Resume**: Atomic safetensors + bit-exact scheduler/optimizer/RNG/counter restoration + optional sharded writes (`save_pretrained_sharded`).
- **Native NTokenizer Integration**: SHA-256 fingerprint-verified checkpoints, verbatim token IDs, zero hidden re-tokenization.
- **Long-Context Paths**: `2K / 8K / 16K / 32K` training (via gradient checkpointing) and KV-cache inference (incl. opt-in CUDA-graph decode).

---

## Comparison with Well-Known Frameworks

Summary — full honest breakdown in [`docs/comparison.md`](docs/comparison.md):

- **vs Hugging Face Transformers:** HF is the massive model zoo & serving ecosystem. **NTransformer** is a lean, hackable single-GPU pretraining core with built-in Triton Cut-CE, `Int8AdamW`, `MuonAdamW`, Grouped-GEMM MoE, and frontier blocks out of the box.
- **vs Megatron-LM / Transformer Engine:** Those dominate multi-node H100/B200 clusters with TP/PP/EP/FP8. **NTransformer** shines where clusters aren't in the picture — verified **8 GB laptop pretraining** with readable code. *(Multi-GPU NCCL is not implemented yet; CPU `gloo` DDP is verified.)*
- **vs nanoGPT:** nanoGPT is a minimalist GPT-2 teaching script. **NTransformer** is a full engineering engine: GQA, RoPE, SwiGLU, RMSNorm, MoE, Gated DeltaNet, mHC, deterministic resume, and custom Triton kernels.
- **vs Unsloth:** Unsloth excels at LoRA/QLoRA fine-tuning of existing pretrained models. **NTransformer** focuses on **from-scratch pretraining & architecture R&D**.

---

## Installation

Requires Python ≥ 3.10. Verified on Linux with Python `3.14.4`, PyTorch `2.15.0+cu132`, CUDA `13.2`, Triton `3.9.0`.

```bash
pip install -e .             # runtime: torch>=2.4, safetensors>=0.4
pip install -e .[dev]        # + pytest, numpy
```

---

## Quick Start

```python
import torch
from neuratal import NeuratalModel, NeuratalConfig, generate

model = NeuratalModel(NeuratalConfig()).eval()
ids = torch.tensor([[168069, 5431, 33]])       # token IDs consumed verbatim
out = generate(model, ids, max_new_tokens=16)
print(out.shape)  # (1, 19)
```

### Synthetic training smoke check

```python
import torch
from neuratal import NeuratalModel, get_preset
from neuratal.training.data import SyntheticTokenDataset
from neuratal.training.engine import TrainConfig, train

model = NeuratalModel(get_preset("75m").config).to("cuda", torch.bfloat16)
ds = SyntheticTokenDataset(16, 32, vocab_size=262_144, seed=1)
cfg = TrainConfig(
    precision="bfloat16",
    max_steps=10,
    warmup_steps=2,
    optimizer="adamw_int8",
    out_dir="checkpoints/demo",
    device="cuda",
)
model, history = train(model, ds, None, cfg)
```

### Reproduce v2.0.0 benchmarks & tests

```bash
python -m pytest tests/ -q                                   # 551 passed, 3 skipped
python benchmarks/benchmark_perf_suite.py --out benchmarks/latest_results.json
```

---

## What It Is — and What It Isn't

- **Is:** A rock-solid, Apache-2.0, single-GPU PyTorch + Triton LLM pretraining and experimentation framework with transparent benchmarks and real 20h+ pretraining proof.
- **Isn't:** A pretrained model release (no weights bundled), a production serving stack (like vLLM), or a multi-GPU NCCL cluster framework (yet).

---

## Documentation

- [Optimization Report (v2.0.0)](benchmarks/OPTIMIZATION_REPORT.md) · [Optimization Log](OPTIMIZATION_LOG.md)
- [Performance Verification (2026-12-16)](docs/performance_verification_2026-12-16.md)
- [Framework Comparison](docs/comparison.md) · [Architecture](docs/architecture.md) · [Training](docs/training.md) · [Inference](docs/inference.md)
- [Context Length (16K/32K)](docs/context-length.md) · [Tokenizer Integration](docs/tokenizer-integration.md) · [Limitations](docs/limitations.md)
- [Documentation Index](docs/README.md) · [Changelog](CHANGELOG.md)

**Related Neuratal projects:** [NTokenizer (GitHub)](https://github.com/Neuratal/neuratal-tokenizer) · [NTokenizer (Hugging Face)](https://huggingface.co/Neuratal/ntokenizer)

---

## First Model Trained with NTransformer (Honest Research Checkpoint)

- **[Yuki Base — `Neuratal/yuki-nos1-205m-a10m-base` (Hugging Face)](https://huggingface.co/Neuratal/yuki-nos1-205m-a10m-base)** — our first from-scratch `205M-A10M` sparse MoE base model (`385K` steps, `6.31B` CC0/public-domain tokens, `20h 03m` on a single RTX 4060 Laptop, `2.75 GiB` VRAM, `64/64` active experts, `0` dropped tokens). Published openly under **CC0-1.0** with its full post-mortem & mistakes (`~10M` active params + `embedding_size=64` hit a hard ceiling for natural conversation). Next round: **bigger, Dense, and wiser.**

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Built by **Neuratal** (`neuratal.com`).
