# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""NeuratalModel — decoder-only autoregressive Transformer (pre-norm).

Topology per forward pass:

    ids -> FactorizedEmbedding (+ in_proj) -> N x NeuratalBlock -> RMSNorm
         -> OutputProjection (tied matrix, passed at call time) -> logits

The tied embedding matrix exists exactly once in the module tree, so it is
counted once by ``numel()``/``state_dict()``. ``parameter_report()`` attributes
every parameter to a role for auditing (embeddings / projections / attention /
MLP / normalization / other); the blocks sum exactly to the model total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from neuratal.config import NeuratalConfig
from neuratal.kernels.rmsnorm import triton_fused_add_rmsnorm
from neuratal.model.block import NeuratalBlock
from neuratal.model.cache import KVCache, create_cache
from neuratal.model.embeddings import FactorizedEmbedding
from neuratal.model.moe import MoEStats, merge_moe_stats
from neuratal.model.mtp import MTPHead
from neuratal.model.normalization import RMSNorm
from neuratal.model.output import OutputProjection
from neuratal.model.positional import RotaryEmbedding


_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    past_key_values: Optional[KVCache]


class NeuratalModel(nn.Module):
    def __init__(self, config: NeuratalConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = FactorizedEmbedding(config)
        # Single shared RoPE table across all GQA layers (non-persistent buffers -> state_dict unchanged).
        self.rotary_emb = RotaryEmbedding(config)
        self.layers = nn.ModuleList(
            NeuratalBlock(config, layer_idx=i, shared_rope=self.rotary_emb)
            for i in range(config.num_hidden_layers)
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output_projection = OutputProjection(config)
        self._slice_layer_indices: Optional[list[int]] = None
        self.mtp_heads = (
            nn.ModuleList(
                MTPHead(config, shared_rope=self.rotary_emb) for _ in range(config.num_mtp_heads)
            )
            if config.num_mtp_heads > 0
            else None
        )
        self.apply(self._init_module)
        if config.num_residual_streams > 1:
            for layer in self.layers:
                if layer.mhc_attn is not None and layer.mhc_attn.proj.weight.device.type != "meta":
                    nn.init.zeros_(layer.mhc_attn.proj.weight)
                if layer.mhc_mlp is not None and layer.mhc_mlp.proj.weight.device.type != "meta":
                    nn.init.zeros_(layer.mhc_mlp.proj.weight)
        if config.residual_init_scale:
            self._apply_residual_init_scale()
        self.to(_DTYPE_MAP[config.dtype])

    # ------------------------------------------------------------------
    def _init_module(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Meta tensors carry no storage; running normal_ on them dispatches
            # through the slow fake-tensor paths (seconds per large preset) for
            # nothing. Skip initialization entirely in that case.
            if module.weight.device.type == "meta":
                return
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def _apply_residual_init_scale(self) -> None:
        scale = 1.0 / math.sqrt(2.0 * self.config.num_hidden_layers)
        for layer in self.layers:
            if hasattr(layer.attn, "o_proj") and layer.attn.o_proj.weight.device.type != "meta":
                layer.attn.o_proj.weight.data.mul_(scale)
            if layer.is_moe:
                if layer.mlp.router.weight.device.type != "meta":
                    nn.init.normal_(layer.mlp.router.weight, mean=0.0, std=min(0.01, self.config.init_std))
                for exp in layer.mlp.experts:
                    if exp.down_proj.weight.device.type != "meta":
                        exp.down_proj.weight.data.mul_(scale)
                if layer.mlp.shared_expert is not None and layer.mlp.shared_expert.down_proj.weight.device.type != "meta":
                    layer.mlp.shared_expert.down_proj.weight.data.mul_(scale)
            elif hasattr(layer.mlp, "down_proj") and layer.mlp.down_proj.weight.device.type != "meta":
                layer.mlp.down_proj.weight.data.mul_(scale)

    def update_moe_biases(self) -> None:
        """Update DeepSeek-V3 aux-free expert biases across all MoE layers."""
        for layer in self.layers:
            if layer.is_moe:
                layer.mlp.update_expert_bias()

    # ------------------------------------------------------------------
    def _run_layers(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        rotary_cos_sin,
        *,
        past_key_values=None,
        token_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        use_ckpt: bool = False,
    ):
        cfg = self.config
        n_streams = int(cfg.num_residual_streams)
        if n_streams > 1:
            hidden = hidden.unsqueeze(-2).expand(-1, -1, n_streams, -1).contiguous()

        active_indices = (
            self._slice_layer_indices
            if self._slice_layer_indices is not None
            else list(range(len(self.layers)))
        )
        use_vres = bool(cfg.use_value_residual)
        first_gqa_idx = (
            next((i for i in active_indices if cfg.layer_attention_type(i) == "gqa"), -1)
            if use_vres
            else -1
        )
        v0: Optional[torch.Tensor] = None
        stats: list[MoEStats] = []
        cos_t, sin_t = rotary_cos_sin if rotary_cos_sin is not None else (None, None)
        if not use_ckpt:
            n_ckpt_layers = 0
        elif cfg.num_checkpointed_layers is not None:
            n_ckpt_layers = min(len(active_indices), int(cfg.num_checkpointed_layers))
        elif cfg.checkpoint_ratio is not None:
            n_ckpt_layers = min(len(active_indices), max(0, round(len(active_indices) * float(cfg.checkpoint_ratio))))
        else:
            n_ckpt_layers = len(active_indices)

        can_fuse_cross = (
            n_streams == 1
            and n_ckpt_layers == 0
            and hidden.is_cuda
            and hidden.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and float(cfg.hidden_dropout) == 0.0
            and len(active_indices) > 0
        )
        pending_delta: Optional[torch.Tensor] = None

        for layer_pos, idx in enumerate(active_indices):
            layer = self.layers[idx]
            want_v0 = use_vres and (idx == first_gqa_idx)
            pass_v0 = v0 if (use_vres and idx > first_gqa_idx) else None
            layer_use_ckpt = layer_pos < n_ckpt_layers

            if layer_use_ckpt:
                if layer.is_moe and return_aux:
                    captured: list[MoEStats] = []

                    def _run_moe(h, pos, cos, sin, v0_in, _layer=layer, _cap=captured, _wv0=want_v0):
                        cs = (cos, sin) if cos is not None else None
                        res = _layer(
                            h, pos, past_key_values=None, return_aux=True,
                            rotary_cos_sin=cs, v0=v0_in, return_v0=_wv0,
                        )
                        if _wv0:
                            out, st, v0_out = res
                        else:
                            out, st = res
                            v0_out = out.new_zeros(())
                        if not _cap and st is not None:
                            _cap.append(st)
                        aux_t = st.aux_loss if (st is not None and st.aux_loss is not None) else out.new_zeros(())
                        z_t = st.z_loss if (st is not None and st.z_loss is not None) else out.new_zeros(())
                        return out, aux_t, z_t, v0_out

                    hidden, aux_t, z_t, v0_res = checkpoint(
                        _run_moe, hidden, positions, cos_t, sin_t, pass_v0, use_reentrant=False,
                    )
                    if want_v0:
                        v0 = v0_res
                    if captured:
                        base_st = captured[0]
                        stats.append(MoEStats(
                            counts=base_st.counts,
                            probs=base_st.probs,
                            entropy=base_st.entropy,
                            dropped=base_st.dropped,
                            num_tokens=base_st.num_tokens,
                            num_assignments=base_st.num_assignments,
                            aux_loss=aux_t if base_st.aux_loss is not None else None,
                            z_loss=z_t if base_st.z_loss is not None else None,
                        ))
                else:
                    def _run_dense(h, pos, cos, sin, v0_in, _layer=layer, _wv0=want_v0):
                        cs = (cos, sin) if cos is not None else None
                        return _layer(h, pos, rotary_cos_sin=cs, v0=v0_in, return_v0=_wv0)

                    res = checkpoint(
                        _run_dense, hidden, positions, cos_t, sin_t, pass_v0, use_reentrant=False,
                    )
                    if want_v0:
                        hidden, v0 = res
                    else:
                        hidden = res
            else:
                res = layer(
                    hidden, positions,
                    past_key_values=past_key_values,
                    token_mask=token_mask,
                    return_aux=return_aux,
                    rotary_cos_sin=rotary_cos_sin,
                    v0=pass_v0,
                    return_v0=want_v0,
                    residual_delta=pending_delta,
                    return_residual_delta=can_fuse_cross,
                )
                if can_fuse_cross:
                    if return_aux and want_v0:
                        hidden, pending_delta, layer_stats, v0 = res
                        if layer_stats is not None:
                            stats.append(layer_stats)
                    elif return_aux:
                        hidden, pending_delta, layer_stats = res
                        if layer_stats is not None:
                            stats.append(layer_stats)
                    elif want_v0:
                        hidden, pending_delta, v0 = res
                    else:
                        hidden, pending_delta = res
                else:
                    if return_aux and want_v0:
                        hidden, layer_stats, v0 = res
                        if layer_stats is not None:
                            stats.append(layer_stats)
                    elif return_aux:
                        hidden, layer_stats = res
                        if layer_stats is not None:
                            stats.append(layer_stats)
                    elif want_v0:
                        hidden, v0 = res
                    else:
                        hidden = res

        if n_streams > 1:
            hidden = hidden.mean(dim=-2)
        if pending_delta is not None:
            hidden, _ = triton_fused_add_rmsnorm(
                pending_delta, hidden, self.final_norm.weight, self.final_norm.eps
            )
        else:
            hidden = self.final_norm(hidden)
        return hidden, stats

    def _encode(
        self,
        input_ids: torch.Tensor,
        *,
        token_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """ids -> embeddings -> blocks -> final RMSNorm (pre-head)."""
        seq_len = input_ids.size(1)
        rotary_cos_sin = (
            self.rotary_emb._slice_range(0, seq_len)
            if self.config.attention_type != "gated_delta"
            else None
        )
        hidden = self.embed_tokens(input_ids)
        use_ckpt = self.config.gradient_checkpointing and torch.is_grad_enabled() and token_mask is None
        positions = (
            None
            if (self.config.attention_type == "gqa" and not use_ckpt)
            else torch.arange(0, seq_len, device=input_ids.device)
        )
        hidden, stats = self._run_layers(
            hidden, positions, rotary_cos_sin,
            past_key_values=None, token_mask=token_mask,
            return_aux=return_aux, use_ckpt=use_ckpt,
        )
        if return_aux:
            return hidden, merge_moe_stats(stats)
        return hidden

    def forward_mtp_hidden(
        self,
        trunk_hidden: torch.Tensor,
        full_ids: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Compute Multi-Token Prediction hidden states for depths 1..K.

        ``trunk_hidden`` has shape ``[B, T, D]`` for ``input_ids = full_ids[:, :T]``;
        each head ``k`` (1-indexed) uses token embeddings shifted by ``k`` positions.
        """
        if not self.mtp_heads:
            return []
        T = trunk_hidden.size(1)
        outs: list[torch.Tensor] = []
        prev_h = trunk_hidden
        for k_idx, head in enumerate(self.mtp_heads, start=1):
            if T - k_idx < 1:
                break
            cur_h = prev_h[:, : T - k_idx, :]
            next_tok = full_ids[:, k_idx : T]
            next_emb = self.embed_tokens(next_tok)
            pos = torch.arange(0, T - k_idx, device=trunk_hidden.device)
            cs = (
                self.rotary_emb._slice(pos)
                if self.config.attention_type != "gated_delta"
                else None
            )
            h_k = head(cur_h, next_emb, pos, rotary_cos_sin=cs)
            outs.append(h_k)
            prev_h = h_k
        return outs

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        token_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """Encode token ids into final-norm hidden states (pre-head).

        Used by training code that must avoid materializing [B, T, vocab]
        logits (chunked cross-entropy). Semantics: exactly the pre-head half
        of forward() — ids -> embeddings -> blocks -> final RMSNorm.

        With ``return_aux=True`` the return value is ``(hidden, MoEStats|None)``;
        the stats carry the differentiable router auxiliary/z losses plus
        detached utilization diagnostics. Dense models return ``None`` stats.
        """
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be 2-D [batch, sequence], got {tuple(input_ids.shape)}")
        if input_ids.size(1) < 1:
            raise ValueError("input_ids must contain at least one token")
        return self._encode(input_ids, token_mask=token_mask, return_aux=return_aux)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: Optional[KVCache] = None,
        use_cache: Optional[bool] = None,
        output_hidden_only: bool = False,
        return_aux: bool = False,
        token_mask: Optional[torch.Tensor] = None,
        last_position_only: bool = False,
    ):
        """Model forward.

        ``output_hidden_only=True`` returns the pre-head hidden states (or a
        ``(hidden, MoEStats)`` pair with ``return_aux=True``).  This exists so
        training can keep the chunked cross-entropy path while still entering
        through ``DistributedDataParallel.forward`` (DDP's reducer preparation
        happens there; bypassing it by calling a submodule method directly is a
        real correctness bug for multi-GPU training).

        ``last_position_only=True`` projects **only the final position**
        through the output head, returning logits of shape ``[batch, 1, vocab]``.
        This is the autoregressive-decode fast path: sampling needs only the
        last position's logits, so the full ``[batch, seq, vocab]`` tensor is
        never materialized (at 16K x 262144 vocabulary the full tensor is
        ~8 GiB in bf16). Math is identical for the final position; earlier
        positions are not projected. Incompatible with ``output_hidden_only``.
        """
        if last_position_only and output_hidden_only:
            raise ValueError("last_position_only=True is incompatible with output_hidden_only=True")
        if not isinstance(last_position_only, bool):
            raise ValueError(f"last_position_only must be a bool, got {last_position_only!r}")
        if input_ids.dim() != 2:
            raise ValueError(
                f"input_ids must be 2-D [batch, sequence], got shape {tuple(input_ids.shape)}"
            )
        seq_len = input_ids.size(1)
        if seq_len < 1:
            raise ValueError("input_ids must contain at least one token")

        cfg = self.config
        if output_hidden_only:
            if seq_len > cfg.max_position_embeddings:
                raise ValueError(
                    f"sequence would exceed max_position_embeddings: new tokens={seq_len}, "
                    f"max_position_embeddings={cfg.max_position_embeddings}"
                )
            return self._encode(input_ids, token_mask=token_mask, return_aux=return_aux)
        if return_aux:
            raise ValueError("return_aux=True is only valid with output_hidden_only=True")
        effective_use_cache = cfg.use_cache if use_cache is None else use_cache
        if past_key_values is None and effective_use_cache:
            past_key_values = create_cache(cfg)

        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        if past_length + seq_len > cfg.max_position_embeddings:
            raise ValueError(
                f"sequence would exceed max_position_embeddings: past={past_length}, "
                f"new tokens={seq_len}, max_position_embeddings={cfg.max_position_embeddings}"
            )
        rotary_cos_sin = (
            self.rotary_emb._slice_range(past_length, seq_len)
            if cfg.attention_type != "gated_delta"
            else None
        )

        hidden = self.embed_tokens(input_ids)
        use_ckpt = (self.config.gradient_checkpointing and torch.is_grad_enabled()
                    and past_key_values is None)
        positions = (
            None
            if (cfg.attention_type == "gqa" and not use_ckpt)
            else torch.arange(past_length, past_length + seq_len, device=input_ids.device)
        )
        hidden, _ = self._run_layers(
            hidden, positions, rotary_cos_sin,
            past_key_values=past_key_values, token_mask=None,
            return_aux=False, use_ckpt=use_ckpt,
        )

        head_hidden = hidden[:, -1:, :] if last_position_only else hidden
        logits = self.output_projection(head_hidden, self.embed_tokens.embedding_weight)
        if past_key_values is not None:
            past_key_values.commit(seq_len)
        return CausalLMOutput(
            logits=logits,
            past_key_values=past_key_values if past_key_values is not None else None,
        )

    # ------------------------------------------------------------------
    def parameter_report(self) -> dict[str, int]:
        """Per-role parameter counts. Sums exactly to the total (tied matrix counted once)."""
        report = {
            "embedding_matrix": 0,
            "input_projection": 0,
            "output_projection": 0,
            "attention": 0,
            "mlp": 0,
            "moe_router": 0,
            "moe_experts": 0,
            "moe_shared_expert": 0,
            "normalization": 0,
            "other": 0,
        }
        total = 0
        for name, param in self.named_parameters():
            n = param.numel()
            total += n
            if name.startswith("embed_tokens.token_embedding"):
                report["embedding_matrix"] += n
            elif name.startswith("embed_tokens.in_proj"):
                report["input_projection"] += n
            elif name.startswith("output_projection"):
                report["output_projection"] += n
            elif ".attn." in name:
                report["attention"] += n
            elif ".mlp.router." in name:
                report["moe_router"] += n
            elif ".mlp.experts." in name:
                report["moe_experts"] += n
            elif ".mlp.shared_expert." in name:
                report["moe_shared_expert"] += n
            elif ".mlp." in name:
                report["mlp"] += n
            elif "norm" in name:
                report["normalization"] += n
            else:
                report["other"] += n
        report["total"] = total
        return report

    def num_parameters(self) -> int:
        """Total trainable parameters; shared tensors counted once."""
        return sum(p.numel() for _, p in self.named_parameters())

    def active_parameters_per_token(self) -> int:
        """Parameters activated for one token (dense: equal to ``num_parameters``).

        All non-expert parameters are active.  For each MoE layer only ``top_k``
        of ``num_experts`` equally-sized experts act on a token; the router and
        the optional shared expert are always active.  This is an
        architecture-level count, not a measured FLOP count.
        """
        cfg = self.config
        if not cfg.is_moe:
            return self.num_parameters()
        total = self.num_parameters()
        expert_total = sum(
            p.numel() for name, p in self.named_parameters() if ".mlp.experts." in name
        )
        active = total - expert_total
        for layer in self.layers:
            if not getattr(layer, "is_moe", False):
                continue
            layer_expert = sum(p.numel() for p in layer.mlp.experts.parameters())
            per_expert = layer_expert // layer.mlp.num_experts
            active += layer.mlp.top_k * per_expert
        return active

    def parameter_breakdown(self) -> dict[str, int]:
        """Total/active MoE accounting plus the role report (honest, no estimates)."""
        report = self.parameter_report()
        breakdown = dict(report)
        breakdown["active_per_token"] = self.active_parameters_per_token()
        breakdown["moe_layers"] = int(self.config.num_moe_layers)
        breakdown["num_experts"] = int(self.config.num_experts)
        breakdown["top_k"] = int(self.config.num_experts_per_token) if self.config.is_moe else 0
        return breakdown
