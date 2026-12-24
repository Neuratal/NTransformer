# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Neuratal MoE 200M model configuration.

Verified Phase-2 configuration class (benchmarked on RTX 4060 Laptop, B=8,
ga=1, BF16, adamw_int8, T=512). With the legacy 262k vocab this measured:

    total params  : 203,637,248  (~203.6M)
    active/token  : 49,496,576   (~49.5M)
    peak VRAM     : 2.54 GiB     (well under the 6.8 GiB cap)
    tok/s         : 161,355 med  (155,402–165,257 range)

With the custom 48k vocab (this config) the embedding matrix shrinks from
16.8M to 3.1M params, giving:

    total params  : 189,932,032  (~189.9M, still ~200M class)
    active/token  : 35,791,360   (~35.8M)
    peak VRAM     : ~2.0 GiB expected (even more headroom)

Geometry: D=512, L=16, H=8, KV=2, E=16 experts, top-k=2, EH=448,
MoE on all 16 layers, vocab=48,000 (custom NTokenizer).

NOTE (discrepancy vs. launch-package spec item 3):
The spec also lists "d_model=1024, n_layers=24, n_heads=16". That geometry is
NOT the verified 203.6M MoE 200M config and would produce a materially larger
model that has NOT been measured for VRAM fit or throughput. This file uses the
measured Phase-2 config (D=512, L=16, H=8, E=16) as the authoritative source,
because it is the only one verified to fit the 6.8 GiB VRAM cap and meet the
16.5 h training ceiling. If you intend the d_model=1024/L=24 geometry, re-run
the Phase-2 benchmark protocol against it first.
"""

from __future__ import annotations

from neuratal.config import NeuratalConfig

V = 48_000  # custom NTokenizer 48K vocab

MOE200M_CONFIG = NeuratalConfig(
    vocab_size=V,
    hidden_size=512,
    num_hidden_layers=16,
    num_attention_heads=8,
    num_key_value_heads=2,
    # intermediate_size=448 (= expert_hidden_dim). Not used by MoE layers
    # (expert_hidden_dim drives expert width); kept for any dense fallback
    # layers. Matches the benchmarked Phase-2 config exactly.
    intermediate_size=448,
    embedding_size=64,           # factorized tied embedding (F < D)
    max_position_embeddings=1024,
    num_experts=16,
    num_experts_per_token=2,     # top-2 routing
    expert_hidden_dim=448,
    router_type="topk",          # softmax top-k router
    router_load_balancing="aux_free",   # DeepSeek-V3-style aux-free load balancing
    shared_expert=False,
    gradient_checkpointing=False,
    dtype="bfloat16",
    attention_implementation="sdpa",
    attention_type="gqa",
    tie_word_embeddings=True,
)


def get_moe200m_config() -> NeuratalConfig:
    """Return the verified MoE 200M NeuratalConfig."""
    return MOE200M_CONFIG


if __name__ == "__main__":
    import torch

    from neuratal.model.model import NeuratalModel

    with torch.device("meta"):
        m = NeuratalModel(MOE200M_CONFIG)
        total = sum(p.numel() for p in m.parameters())
        bd = m.parameter_breakdown()
    print(f"total params: {total:,} ({total/1e6:.1f}M)")
    print(f"active/token: {bd['active_per_token']:,} ({bd['active_per_token']/1e6:.1f}M)")
