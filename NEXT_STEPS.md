# Remaining Bottlenecks & Next Optimization Opportunities

Based on the final Cycle 4 profiler results (`benchmarks/latest_results.json`) on NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, 24 SMs, `256 GB/s` HBM, `7.625 GiB` VRAM).

## Remaining Measured Bottlenecks
1. **Dense 75M Trunk GEMMs & CCE Compute (`120.44 ms` at `B=4, T=1024`, `100.0%` GPU util):**
   - `aten::mm` (`51.2 ms`) + FlashAttention (`~11 ms`) + CCE Tensor-Core GEMMs (`~24.5 ms`) + Fused AdamW (`9.47 ms`) account for > 85% of the step at 100% GPU utilization — approaching RTX 4060 Laptop BF16 Tensor Core / power-limit ceiling.
   - **Next opportunity:** FP8 Tensor Core training (`torchao` / TransformerEngine `e4m3`/`e5m2` on Ada Lovelace `sm_89` Tensor Cores) for an additional ~1.4×–1.7× GEMM speedup (requires per-block/delayed scaling validation for convergence parity).
2. **Muon Newton-Schulz Compute (`46.8 ms` on 75M, `60.8 ms` on Frontier 75M):**
   - Pre/post copy overhead was reduced from `~23 ms` to `~6 ms`; `~40 ms` is now pure 5-step quintic `bmm`/`baddbmm` Tensor Core FLOPs (dominated by `14 × [3456, 640]` `gate_up_proj`).
   - **Next opportunities:**
     - **Polar Express with proper spectral/power-iteration pre-scaling** (3–4 steps instead of 5, `-20%` to `-40%` NS FLOPs) — must be validated on long real-corpus runs for convergence parity.
     - **Amortized larger `grad_accum`** (e.g. `ga=8` or `16` = 32K–64K tokens/step) amortizes Muon's fixed `47 ms` cost to `< 5%` of total training time.
3. **MoE Multi-Microbatch Gradient Accumulation (`moe_1b_a100m`, `bwd=336.5 ms` across `ga=4`):**
   - Each micro-batch returns `[E, N_out, K_in]` expert grads; PyTorch autograd runs `E * 2 * L` `aten::add_` kernels on micro-batches `2..ga` (~45–60 ms on 1B MoE).
   - **Next opportunity:** Contiguous 3-D stacked expert parameter storage (`w_gate_up [E, 2I, H]`, `w_down [E, H, I]`) paired with `torch._grouped_mm` and a state-dict migration shim (eliminates 36× per-expert autograd accumulation nodes AND enables cuBLASLt FP8 grouped GEMM), if breaking direct `moe.experts[e]` leaf-parameter tests is acceptable in a future v3.0 major release.
4. **Gated DeltaNet Chunk Preparation (`frontier_75m`, `fwd=28.9 ms`, `bwd=44.1 ms`):**
   - The chunk state scan is now a single Triton kernel, leaving `q/k/v/gate` separate linear projections and `solve_triangular` + `g_diff`/`exp` WY setup as the main remaining GDN cost.
   - **Next opportunity:** Fused `qkvg` single GEMM (similar to `GQAAttention.qkv_proj`) + fused Triton WY-prep kernel computing `T = (I + A)^{-1}` directly in SRAM via 64×64 forward substitution (replacing `torch.linalg.solve_triangular`).
5. **Multi-GPU Scaling (`world_size > 1`):**
   - Current single-GPU optimizations combine cleanly with `ddp_model.no_sync()`; for > 1B models across multiple GPUs, FSDP2 (`fully_shard`) + Expert Parallelism (all-to-all token dispatch) is the natural next step.
