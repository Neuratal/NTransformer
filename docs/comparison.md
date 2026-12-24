# NTransformer v2.0.0 vs Other Frameworks

This page is an honest side-by-side. Every framework below solves a different
part of the LLM stack, so **none of them is a drop-in peer**. Use this to pick
the right tool for *your* hardware and goals.

## Comparison at a glance

| Feature | **NTransformer v2.0.0** | Hugging Face Transformers | NVIDIA Transformer Engine | Megatron-LM | nanoGPT | Unsloth |
|---|---|---|---|---|---|---|
| **Sweet spot** | Fast, readable single-GPU (8 GB+) **pretraining & R&D core** with custom Triton kernels | Model zoo, serving & fine-tuning ecosystem | FP8/FP4 kernel acceleration layer for Hopper/Blackwell | Frontier multi-node distributed training | Minimal educational GPT-2 loop | Fast LoRA/QLoRA fine-tuning of pretrained LLMs |
| **Decoder-only GQA / RoPE / SwiGLU / RMSNorm** | ✅ Built-in | ✅ (many families) | ➖ (bring your own) | ✅ | ❌ (add yourself) | ✅ (via HF models) |
| **Zero-logit Cut Cross-Entropy (Triton)** | ✅ Built-in (never allocates `[N, V]` logits) | ➖ (manual / selective) | ✅ (fused) | ✅ | ❌ | ✅ (for supported models) |
| **Single-pass Triton `Int8AdamW`** | ✅ Built-in (`13×` faster opt step) | ❌ (needs bitsandbytes) | ❌ | ❌ | ❌ | ➖ (uses 8-bit AdamW via bitsandbytes) |
| **Fused `MuonAdamW` optimizer** | ✅ Built-in | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Zero-sync Grouped-GEMM MoE (Triton)** | ✅ Built-in (1 persistent launch, no CPU sync) | ➖ (eager/external kernels) | ✅ | ✅ | ❌ | ➖ (limited) |
| **Frontier blocks (`Gated DeltaNet`, `mHC` Sinkhorn, `flex_attention` softcap)** | ✅ Built-in (fused Triton) | ➖ (select families) | ➖ (partial) | ➖ (partial) | ❌ | ❌ |
| **Real 20h+ 8 GB Laptop pretraining proof** | ✅ **6.31B tokens** (`20h 03m`, `2.75 GiB` VRAM, `0` drops) | ➖ (depends on setup) | ➖ (targets datacenter) | ❌ (targets clusters) | ➖ (small demos) | ➖ (fine-tune focused) |
| **Custom tokenizer fingerprint binding** | ✅ (NTokenizer v0.3 / v3 SHA-256) | ➖ (HF tokenizers) | ➖ | ➖ | ❌ | ➖ |
| **Safetensors + deterministic resume** | ✅ (atomic, bit-exact scheduler) | ✅ | ➖ | ✅ (Megatron Bridge) | ❌ (pickle) | ✅ |
| **Multi-GPU NCCL / TP / PP / EP** | ⚠️ CPU `gloo` DDP only (**not** multi-GPU NCCL) | ✅ (DDP / DeepSpeed / FSDP) | ✅ | ✅ **Industry standard** | ✅ (DDP) | ➖ (pro/single-GPU focus) |
| **Native FP8 / FP4 Hopper-Blackwell** | ❌ BF16 / FP16 | ➖ (via TE/plugins) | ✅ **Industry standard** | ✅ | ❌ | ➖ |
| **Pretrained weights bundled** | ❌ (engine only) | ✅ **Massive zoo** | ❌ | ❌ | ❌ | ✅ (loads HF zoo) |
| **License** | **Apache-2.0** | Apache-2.0 | Apache-2.0 | Apache-2.0 | MIT | Apache-2.0 / LGPL |

Legend: ✅ = built-in & verified, ➖ = partial / external / depends on setup, ⚠️ = limited, ❌ = absent.

## Where NTransformer v2.0.0 genuinely punches above its weight

1. **8 GB single-GPU engineering.** Most "fast LLM training" frameworks assume A100/H100 clusters. NTransformer v2.0.0 trains a **205M-A10M MoE at ~87.4k avg / 115.5k peak tok/s using only 2.75 GiB VRAM** — and a **113.3M Dense model at ~29.8k tok/s using 5.34 GiB VRAM** — on a single **RTX 4060 Laptop** with real Triton kernels you can read line by line.
2. **All killer kernels in one readable Apache-2.0 repo.** Zero-logit Cut Cross-Entropy, single-pass `Int8AdamW` (`13×` optimizer speedup), fused `MuonAdamW`, zero-sync persistent Grouped-GEMM MoE, chunked Gated DeltaNet, fused Sinkhorn `mHC`, and compiled `flex_attention` softcap (`6.17×` faster than eager) — all verified on real hardware with published raw JSON logs.
3. **Radical honesty.** Every rejected experiment stays documented (`OPTIMIZATION_LOG.md`), every speedup has exact before/after timestamps, and we never hide what failed — including the fact that `10M` active parameters couldn't solve natural conversation yet.

## Where bigger frameworks win (pick them instead when…)

- **You want pretrained models or huge ecosystem plugins:** pick **Hugging Face Transformers** (or **Unsloth** for fast LoRA/QLoRA fine-tuning).
- **You're scaling multi-node 7B–700B+ runs with TP/PP/EP/NCCL:** pick **Megatron-LM** + **NVIDIA Transformer Engine**.
- **You want a single 300-line file strictly to learn basic GPT-2:** pick **nanoGPT**.
- **You want a fast, hackable, zero-black-box PyTorch + Triton engine that actually flies on an 8 GB laptop GPU:** **NTransformer v2.0.0** is built for exactly that.
