# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""NeuratalBlock — pre-norm Transformer block (attention + SwiGLU MLP).

    h = h + hidden_dropout( Attn( RMSNorm(h) ) )
    h = h + hidden_dropout( MLP( RMSNorm(h) ) )

Residual connections, two RMSNorms per block, no post-norm. The block owns no
positional or cache state; RoPE positions and the KV cache are threaded through
from the model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from neuratal.config import NeuratalConfig
from neuratal.kernels.canon import CanonLayer
from neuratal.kernels.rmsnorm import triton_fused_add_rmsnorm
from neuratal.model.attention import GQAAttention
from neuratal.model.gated_delta_net import GatedDeltaNetAttention
from neuratal.model.mhc import MHCSublayer
from neuratal.model.mlp import SwiGLU
from neuratal.model.moe import MoEFFN, MoEStats
from neuratal.model.normalization import RMSNorm


class NeuratalBlock(nn.Module):
    def __init__(self, config: NeuratalConfig, layer_idx: int, *, shared_rope=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        layer_attn_type = config.layer_attention_type(layer_idx)
        self.attn = (
            GatedDeltaNetAttention(config)
            if layer_attn_type == "gated_delta"
            else GQAAttention(config, shared_rope=shared_rope, layer_idx=layer_idx)
        )
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.is_moe = bool(config.is_moe and layer_idx in config.moe_layer_indices)
        self.mlp = MoEFFN(config) if self.is_moe else SwiGLU(config)
        # Allen-Zhu Canon-A (pre-attention) and Canon-C (pre-MLP).
        if config.use_canon_layers:
            self.canon_a = CanonLayer(config.hidden_size, kernel_size=config.canon_kernel_size)
            self.canon_c = CanonLayer(config.hidden_size, kernel_size=config.canon_kernel_size)
        else:
            self.canon_a = None
            self.canon_c = None
        self.hidden_dropout = float(config.hidden_dropout)
        self.num_residual_streams = int(config.num_residual_streams)
        if self.num_residual_streams > 1:
            self.mhc_attn = MHCSublayer(
                config.hidden_size,
                self.num_residual_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
                eps=config.rms_norm_eps,
            )
            self.mhc_mlp = MHCSublayer(
                config.hidden_size,
                self.num_residual_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
                eps=config.rms_norm_eps,
            )
        else:
            self.mhc_attn = None
            self.mhc_mlp = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        *,
        past_key_values=None,
        token_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        rotary_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        v0: torch.Tensor | None = None,
        return_v0: bool = False,
        residual_delta: torch.Tensor | None = None,
        return_residual_delta: bool = False,
    ):
        """Run the block."""
        if self.mhc_attn is not None:
            attn_normed, h_post_a, h_res_a = self.mhc_attn.pre_norm(hidden_states, self.attention_norm)
        elif residual_delta is not None:
            attn_normed, hidden_states = triton_fused_add_rmsnorm(
                residual_delta, hidden_states, self.attention_norm.weight, self.attention_norm.eps
            )
        else:
            attn_normed = self.attention_norm(hidden_states)

        if self.canon_a is not None:
            ck_a = (self.layer_idx, "canon_a") if past_key_values is not None else None
            attn_normed = self.canon_a(attn_normed, past_key_values=past_key_values, cache_key=ck_a)
        attn_kwargs = {"past_key_values": past_key_values, "layer_idx": self.layer_idx}
        v0_out = None
        if isinstance(self.attn, GQAAttention):
            attn_kwargs["rotary_cos_sin"] = rotary_cos_sin
            attn_kwargs["v0"] = v0
            attn_kwargs["return_v0"] = return_v0
        attn_res = self.attn(attn_normed, positions, **attn_kwargs)
        if return_v0 and isinstance(attn_res, tuple):
            attn_out, v0_out = attn_res
        else:
            attn_out = attn_res
        if self.hidden_dropout > 0.0 and self.training:
            attn_out = F.dropout(attn_out, p=self.hidden_dropout, training=True)
        if self.mhc_attn is not None:
            hidden_states = self.mhc_attn.post(hidden_states, attn_out, h_post_a, h_res_a)
            mlp_normed, h_post_m, h_res_m = self.mhc_mlp.pre_norm(hidden_states, self.mlp_norm)
        elif (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and not (self.hidden_dropout > 0.0 and self.training)
        ):
            mlp_normed, hidden_states = triton_fused_add_rmsnorm(
                attn_out, hidden_states, self.mlp_norm.weight, self.mlp_norm.eps
            )
        else:
            hidden_states = hidden_states + attn_out
            mlp_normed = self.mlp_norm(hidden_states)

        if self.canon_c is not None:
            ck_c = (self.layer_idx, "canon_c") if past_key_values is not None else None
            mlp_normed = self.canon_c(mlp_normed, past_key_values=past_key_values, cache_key=ck_c)
        stats: MoEStats | None = None
        if self.is_moe:
            if (
                not return_aux
                and not self.training
                and token_mask is None
                and mlp_normed.size(0) == 1
                and mlp_normed.size(1) == 1
                and self.mlp._can_use_triton_decode_1tok(mlp_normed)
                and (
                    self.mlp.shared_expert is None
                    or getattr(self.mlp.shared_expert, "canon_d", None) is None
                )
            ):
                mlp_out = self.mlp.forward_decode_1tok(mlp_normed)
            else:
                mlp_out, stats = self.mlp(
                    mlp_normed,
                    compute_aux=return_aux,
                    token_mask=token_mask,
                    need_stats=return_aux,
                    past_key_values=past_key_values,
                    layer_idx=self.layer_idx,
                )
        else:
            mlp_out = self.mlp(mlp_normed, past_key_values=past_key_values, layer_idx=self.layer_idx)
        if self.hidden_dropout > 0.0 and self.training:
            mlp_out = F.dropout(mlp_out, p=self.hidden_dropout, training=True)
        out_delta: torch.Tensor | None = None
        if self.mhc_mlp is not None:
            hidden_states = self.mhc_mlp.post(hidden_states, mlp_out, h_post_m, h_res_m)
        elif return_residual_delta:
            out_delta = mlp_out
        else:
            hidden_states = hidden_states + mlp_out

        if return_residual_delta:
            if return_aux and return_v0:
                return hidden_states, out_delta, stats, v0_out
            if return_aux:
                return hidden_states, out_delta, stats
            if return_v0:
                return hidden_states, out_delta, v0_out
            return hidden_states, out_delta

        if return_aux and return_v0:
            return hidden_states, stats, v0_out
        if return_aux:
            return hidden_states, stats
        if return_v0:
            return hidden_states, v0_out
        return hidden_states
