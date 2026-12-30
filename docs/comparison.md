# NTransformer v2.2.2 vs Other Frameworks

This page is an honest side-by-side. Every framework below solves a different
part of the LLM stack, so **none of them is a drop-in peer**. Use this to pick
the right tool for *your* hardware and goals.

## Comparison at a glance

| Feature | **NTransformer v2.2.2** | Hugging Face Transformers | NVIDIA Transformer Engine | Megatron-LM | nanoGPT | Unsloth |
|---|---|---|---|---|---|---|
| **Sweet spot** | Ultra-fast, readable single-GPU (8 GB+) **from-scratch pretraining & decode core** with custom Triton + FP8 kernels | Model zoo, serving & fine-tuning ecosystem | FP8/FP4 kernel acceleration layer for Hopper/Blackwell | Frontier multi-node distributed training | Minimal educational GPT-2 loop | Fast LoRA/QLoRA fine-tuning of pretrained LLMs |
| **Decoder-only GQA / RoPE / SwiGLU / RMSNorm** | ✅ Built-in | ✅ (many families) | ➖ (bring your own) | ✅ | ❌ (add yourself) | ✅ (via HF models) |
| **Native `sm_89+` FP8 E4M3 + fused `FP8SwiGLU`** | ✅ Built-in (`2.56×` peak Tensor Core, `−0.79 GiB` VRAM) | ➖ (via TE/plugins) | ✅ **Industry standard** | ✅ (via TE) | ❌ | ➖ |
| **Zero-logit Cut Cross-Entropy (Triton)** | ✅ Built-in v2 + full-width cuBLAS (`2.19×` faster) | ➖ (manual / selective) | ✅ (fused) | ✅ | ❌ | ✅ (supported models) |
| **Custom `MiniAdamW` (`266.5 GB/s`) + `Int8AdamW` (`13×`) + `step_in_backward`** | ✅ Built-in (`1.06 B/param`, frees `~1.5 GiB` grad VRAM) | ❌ (needs bitsandbytes) | ❌ | ❌ | ❌ | ➖ (bitsandbytes) |
| **Chunked BF16 `Muon PE(4)` & `NorMuon`** | ✅ Built-in (`−50%` state VRAM, zero-copy Triton NS/PE) | ❌ | ❌ | ❌ | ❌ | ❌ |
| **Grouped-GEMM & Coarse FP8 MoE (Triton)** | ✅ Built-in (fused `bwd_dw+MiniAdamW`, **MoE 1.8B fits 8 GB!**) | ➖ (eager/external) | ✅ | ✅ | ❌ | ➖ (limited) |
| **Frontier blocks (`Gated DeltaNet` WY Schur, `mHC`, `G1` Gated Attn, `Canon`, `flex_attention` softcap)** | ✅ Built-in (fused Triton) | ➖ (select families) | ➖ (partial) | ➖ (partial) | ❌ | ❌ |
| **CUDA-Graph Decode (`1,130–1,461 tok/s`)** | ✅ Built-in (fused `M=1` GEMV, W8A16, INT8 KV, sampling & rep. penalty) | ➖ (static cache) | ➖ | ➖ | ❌ | ➖ |
| **Custom tokenizer fingerprint binding** | ✅ (NTokenizer v0.3 / v3 SHA-256) | ➖ (HF tokenizers) | ➖ | ➖ | ❌ | ➖ |
| **Safetensors + deterministic resume** | ✅ (atomic, bit-exact scheduler) | ✅ | ➖ | ✅ (Megatron Bridge) | ❌ (pickle) | ✅ |
| **Multi-GPU NCCL / TP / PP / EP** | ⚠️ CPU `gloo` DDP only (**not** multi-GPU NCCL) | ✅ (DDP / DeepSpeed / FSDP) | ✅ | ✅ **Industry standard** | ✅ (DDP) | ➖ (single-GPU focus) |
| **Pretrained weights bundled** | ❌ (engine only) | ✅ **Massive zoo** | ❌ | ❌ | ❌ | ✅ (loads HF zoo) |
| **License** | **Apache-2.0** | Apache-2.0 | Apache-2.0 | Apache-2.0 | MIT | Apache-2.0 / LGPL |

Legend: ✅ = built-in & verified, ➖ = partial / external / depends on setup, ⚠️ = limited, ❌ = absent.

## Where NTransformer v2.2.2 genuinely punches above its weight

1. **Unmatched 8 GB single-GPU efficiency.** Most "fast LLM training" stacks assume H100 clusters. NTransformer v2.2.2 trains **Dense 149M at `40.9k tok/s` (`22.5h` for `1× Chinchilla`)**, **Dense 500M at `16.8k tok/s` (`4.48 GiB`)**, **MoE 1B A100M without gradient checkpointing (`29.8k tok/s`, `4.90 GiB`)**, and **fits a 1.8B MoE inside 8 GB VRAM** on an RTX 4060 Laptop — while decoding at **`1,130–1,461 tok/s`** via CUDA graphs.
2. **Frontier optimizers & kernels in one readable Apache-2.0 repo.** Native FP8 + `FP8SwiGLU`, custom `MiniAdamW` (`266.5 GB/s`), chunked BF16 `Muon PE(4)`, `64×64` fused MoE `bwd_dw+MiniAdamW`, G1 Gated Attention, Canon-ABCD, GDN WY Schur-inverse (`7.17×`), and zero-logit Cut-CE — all verified with `580` passing tests and raw logs.
3. **Radical honesty.** Rejected optimizations stay documented in [`OPTIMIZATION_LOG.md`](../OPTIMIZATION_LOG.md), and every speedup is paired with exact before/after hardware numbers.

## Where bigger frameworks win (pick them instead when…)

- **You want pretrained models or huge ecosystem plugins:** pick **Hugging Face Transformers** (or **Unsloth** for LoRA/QLoRA fine-tuning).
- **You're scaling multi-node 7B–700B+ clusters with TP/PP/EP/NCCL:** pick **Megatron-LM** + **NVIDIA Transformer Engine**.
- **You want a single 300-line file strictly to learn basic GPT-2:** pick **nanoGPT**.
- **You want a fast, hackable, zero-black-box PyTorch + Triton + FP8 engine that pushes consumer and single datacenter GPUs to hardware roofline:** **NTransformer v2.2.2** is built for exactly that.
