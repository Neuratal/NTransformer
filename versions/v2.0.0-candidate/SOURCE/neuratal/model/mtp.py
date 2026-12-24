# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Multi-Token Prediction (MTP) heads (DeepSeek-V3 style).

Each MTP head k (1..K) fuses the main trunk hidden state with the k-shifted
next-token embedding via RMSNorm + linear projection [2D -> D], passes through a
lightweight causal Transformer block, and projects logits through the model's
shared tied OutputProjection + embedding matrix.
"""

from __future__ import annotations

import torch
from torch import nn

from neuratal.config import NeuratalConfig
from neuratal.model.block import NeuratalBlock
from neuratal.model.normalization import RMSNorm


class MTPHead(nn.Module):
    """Single Multi-Token Prediction depth head."""

    def __init__(self, config: NeuratalConfig, *, shared_rope=None):
        super().__init__()
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fusion_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        # Build a non-MoE, single-stream block for lightweight MTP prediction
        block_cfg = NeuratalConfig.from_dict({
            **config.to_dict(),
            "num_experts": 0,
            "moe_layer_indices": None,
            "moe_layer_frequency": None,
            "shared_expert": False,
            "num_residual_streams": 1,
            "num_mtp_heads": 0,
        })
        self.block = NeuratalBlock(block_cfg, layer_idx=0, shared_rope=shared_rope)
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_token_embeds: torch.Tensor,
        positions: torch.Tensor,
        *,
        rotary_cos_sin=None,
    ) -> torch.Tensor:
        cat = torch.cat([self.hidden_norm(prev_hidden), self.embed_norm(next_token_embeds)], dim=-1)
        h = self.fusion_proj(cat)
        h = self.block(h, positions, rotary_cos_sin=rotary_cos_sin)
        return self.final_norm(h)
