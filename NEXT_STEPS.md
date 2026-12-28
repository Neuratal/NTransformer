# Remaining Bottlenecks & Next Optimization Opportunities

Based on the post-v2.2 profiling audit on NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, 24 SMs, `256 GB/s` peak HBM / `266 GB/s` L2-assisted copy bandwidth, `45.3 TFLOPS` BF16 / `116.2 TFLOPS` FP8 Tensor Core peak, `7.625 GiB` VRAM).

## What Has Been Solved in v2.1 & v2.2
- **Native Ada/Hopper (`sm_89+`) FP8 E4M3 Training (`neuratal/kernels/fp8.py`, `neuratal/model/mlp.py`):** Fused single-read `(x_fp8, x_fp8_t)` + check-before-atomic delayed amax scaling, bit-exact transpose kernels (avoiding Triton 3.9 SMEM-aliasing bug), 50% lower linear activation VRAM, and **Fused `FP8SwiGLU` MLP** deleting both BF16 `act` and BF16 `d_gate_up` HBM roundtrips.
- **Custom `MiniAdamW` Optimizer + Vectorized `Int8AdamW` + `step_in_backward` (`neuratal/kernels/mini_adamw.py`, `neuratal/kernels/int8_adamw.py`, `neuratal/training/optim.py`):** Adam-mini (ICLR 2025) split (`1.06 B/param` on 2-D trunk/experts, element-wise `v` on embeddings/head/router/1-D), 16-block-per-CTA vectorized kernels (`266 GB/s` — over 100% HBM peak via L2 assist), 1-launch persistent multi-tensor kernels (`1,151 → 1` launch on MoE), and L2-hot `step_in_backward` freeing ~1–2 GiB grad VRAM (letting MoE 1B train without gradient checkpointing on 8 GB VRAM and fitting MoE 1.8B on 8 GB).
- **Fused MoE `bwd_dw + MiniAdamW` Epilogue (`neuratal/kernels/moe_grouped.py`):** L2-ordered (`pid_e` outermost) register-resident `dW = dY^T @ X` + in-register `MiniAdamW` weight update deleting `dw_all` (`4.76 GB/step` HBM + `1,008` launches on MoE 1B).
- **Universal Fused QKV Prep (`neuratal/model/attention.py`, `neuratal/kernels/qkv_prep.py`):** Enabled fused `triton_qkv_prep` across all CUDA GQA layers (with or without `qk_norm`), cutting QKV+RoPE overhead by `2.82×`.
- **Research Quality/Speed Upgrades (`neuratal/kernels/canon.py`, `neuratal/kernels/muon_fused.py`, `neuratal/model/attention.py`):** Qwen G1 Gated Attention (`gated_attention="headwise"|"elementwise"`), Allen-Zhu Canon-ABCD fused Triton layers (`11.3×` faster than `F.conv1d`), and Polar Express 4-step Muon (`muon_pe` — `-0.74` lower real-corpus val loss than AdamW when paired with FP8).
- **v2.1 Foundations Retained:** Zero-logit Cut Cross-Entropy v2, zero-atomic MoE gather/combine, GDN WY Schur-inverse (`7.17×`), fused mHC, and >1,130 tok/s CUDA-graph decode.

## Remaining Hardware-Roofline & Architectural Opportunities
1. **Blackwell (`sm_100`) / Hopper (`sm_90`) MXFP8 & FP8 Grouped MoE (`torch._scaled_grouped_mm`):**
   - On Ada `sm_89` (RTX 4060), MoE expert GEMMs (`avg_m ~227`) are weight-HBM-bandwidth bound (`BF16` weights read directly beat per-layer BF16→FP8 packing). On Hopper/Blackwell (`sm_90+`) or with persistent FP8 master/shadow weights + native `W8A8` grouped GEMM (DeepSeek-V3 style `1×128` blockwise FP8), MoE expert forward/backward can gain another `1.4×–1.8×`.
2. **Multi-GPU Scaling (`world_size > 1`):**
   - FSDP2 (`fully_shard`) + Expert Parallelism (all-to-all token dispatch) + communication/compute overlap for multi-billion-parameter Dense and MoE training across multi-GPU nodes.
3. **Fused GDN `qkvg` Input Projection (Schema-Changing v3.0 Option):**
   - `GatedDeltaNetAttention` currently issues 6 separate linear projections to preserve v2.0 `state_dict` keys. Packing `q/k/v/gate` into one `qkvg_proj` in a v3.0 schema would cut GDN eager decode launches by `4×`.
4. **CUDA-Graph Speculative Drafting & Tree Verification:**
   - Capturing the sliced elastic draft model in a lightweight `GraphDecodeSession` (reusing the same weight storage with `_slice_intermediate` active) would eliminate eager draft launch overhead and push speculative decoding past `1,500+ tok/s`.
