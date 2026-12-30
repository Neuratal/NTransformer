# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Mixture-of-Experts feed-forward network (opt-in reference implementation).

Design goals
------------
* **Correct and readable first.**  Expert dispatch is tensor-based: tokens are
  sorted by expert id once, then each expert processes a contiguous slice with
  a single batched GEMM.  The only Python loop is over experts (never over
  tokens), which is the standard reference-dispatch shape.
* **Dense path untouched.**  This module is instantiated only when
  ``config.num_experts >= 2`` and the layer is selected by
  ``config.moe_layer_indices``.
* **Router numerics in fp32.**  Router logits/softmax and both auxiliary losses
  are computed in fp32 regardless of the model dtype (bf16 router softmax is
  not trustworthy).  Gate weights are cast back to the expert activation dtype
  only for the final weighted sum.
* **No training loss at inference.**  ``compute_aux=False`` still returns
  utilization metrics but never builds the auxiliary-loss graph.  Generation
  and evaluation do not pay for training-only terms.
* **Capacity is explicit.**  ``capacity_factor=None`` means no dropping (the
  default reference behaviour).  When set, tokens beyond
  ``capacity_factor * tokens * top_k / num_experts`` assignments per expert are
  dropped and counted; they contribute no expert output and no main-loss
  gradient.  Padding-masked tokens are excluded before routing.

The auxiliary load-balancing loss is the Switch-Transformer form

    aux = coef * E * sum_e (f_e * P_e)

where ``f_e`` is the fraction of top-k assignments routed to expert ``e`` and
``P_e`` is the mean router probability of expert ``e`` over tokens.  The
optional z-loss is ``coef * mean(logsumexp(router_logits)^2)``.  Both are
computed from pre-capacity assignments, which is the usual convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from neuratal.config import NeuratalConfig
from neuratal.kernels.decode_gemv import (
    can_use_triton_moe_router_decode,
    triton_moe_decode_router_topk,
)
from neuratal.kernels.fp8 import FP8Linear, fp8_swiglu_mlp_padded
from neuratal.kernels.moe_grouped import (
    _HAS_TRITON,
    _dtype_code,
    can_use_triton_grouped_moe,
    triton_grouped_linear,
    triton_grouped_w8a16_linear,
    triton_moe_decode_single,
    triton_moe_gather,
    triton_moe_inv_perm,
    triton_moe_weighted_combine,
    weights_support_triton_grouped_moe,
)
from neuratal.kernels.swiglu import triton_swiglu
from neuratal.model.mlp import SwiGLU


@dataclass
class MoEStats:
    """Per-layer (or merged) MoE diagnostics.

    ``aux_loss`` / ``z_loss`` are differentiable scalars when ``compute_aux``
    was requested; otherwise they are ``None``.  All metric tensors are
    detached, so callers can log them without extending the autograd graph.
    """

    counts: torch.Tensor          # [E] float32: top-k assignments per expert
    probs: torch.Tensor           # [E] float32: mean router probability per expert
    entropy: torch.Tensor         # scalar: mean routing entropy (nats)
    dropped: torch.Tensor         # scalar: dropped assignments (capacity only)
    num_tokens: int
    num_assignments: int
    aux_loss: Optional[torch.Tensor] = None
    z_loss: Optional[torch.Tensor] = None


def merge_moe_stats(stats: list[MoEStats]) -> Optional[MoEStats]:
    """Aggregate per-layer stats into one training-log record."""
    if not stats:
        return None
    aux = [s.aux_loss for s in stats if s.aux_loss is not None]
    z = [s.z_loss for s in stats if s.z_loss is not None]
    counts = torch.stack([s.counts for s in stats], dim=0).sum(dim=0)
    probs = torch.stack([s.probs for s in stats], dim=0).mean(dim=0)
    entropy = torch.stack([s.entropy for s in stats]).mean()
    dropped = torch.stack([s.dropped for s in stats]).sum()
    return MoEStats(
        counts=counts,
        probs=probs,
        entropy=entropy,
        dropped=dropped,
        num_tokens=sum(s.num_tokens for s in stats),
        num_assignments=sum(s.num_assignments for s in stats),
        aux_loss=torch.stack(aux).sum() if aux else None,
        z_loss=torch.stack(z).sum() if z else None,
    )


class MoEFFN(nn.Module):
    """Top-k routed SwiGLU experts with an fp32 router."""

    def __init__(self, config: NeuratalConfig):
        super().__init__()
        if not config.is_moe:
            raise ValueError("MoEFFN requires config.num_experts >= 2")
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_token
        self.expert_hidden_dim = int(config.expert_hidden_dim)
        self.router_type = config.router_type
        self.router_load_balancing = config.router_load_balancing
        self.router_bias_update_rate = float(config.router_bias_update_rate)
        self.capacity_factor = config.capacity_factor
        self.min_capacity = int(config.min_capacity)
        self.router_aux_loss_coef = float(config.router_aux_loss_coef)
        self.router_z_loss_coef = float(config.router_z_loss_coef)

        # No bias: bias shifts are not needed and keep the router auditable.
        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        if self.router_load_balancing == "aux_free":
            self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        else:
            self.register_buffer("expert_bias", None)
        self._last_counts: Optional[torch.Tensor] = None
        self._slice_num_experts: Optional[int] = None
        self._slice_top_k: Optional[int] = None
        self._slice_expert_hidden: Optional[int] = None
        self._slice_shared_hidden: Optional[int] = None
        self._w_ptrs_cache: dict[tuple, torch.Tensor] = {}
        self._ones_scalar_cache: dict[torch.device, torch.Tensor] = {}
        self._weight_lists_cache: Optional[tuple[int, int, int, list[torch.Tensor], list[torch.Tensor], bool]] = None
        # Routed experts operate on unordered 2-D token slices, not causal sequences,
        # so Canon-D is enabled only on the sequence-ordered shared expert (when active).
        self.experts = nn.ModuleList(
            SwiGLU(config, intermediate_size=self.expert_hidden_dim, use_canon=False)
            for _ in range(self.num_experts)
        )
        self.shared_expert = (
            SwiGLU(config, intermediate_size=int(config.shared_expert_hidden_dim))
            if config.shared_expert
            else None
        )

    @torch.no_grad()
    def update_expert_bias(self) -> None:
        """DeepSeek-V3 auxiliary-loss-free bias update based on last step routing counts."""
        if self.expert_bias is None or self._last_counts is None:
            return
        counts = self._last_counts.to(self.expert_bias.device, dtype=torch.float32)
        mean_count = counts.mean()
        self.expert_bias.add_(self.router_bias_update_rate * torch.sign(mean_count - counts))
        self._last_counts = None

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        *,
        compute_aux: bool = True,
        token_mask: Optional[torch.Tensor] = None,
        need_stats: bool = True,
        past_key_values=None,
        layer_idx: Optional[int] = None,
    ) -> tuple[torch.Tensor, Optional[MoEStats]]:
        """Apply routed experts.

        Args:
            x: ``[batch, seq, hidden]`` hidden states.
            compute_aux: build the differentiable auxiliary/z losses.
            token_mask: optional ``[batch, seq]`` boolean mask; ``True`` marks
                real tokens.  Masked positions are excluded from routing and
                their output is exactly zero (they still pass through the
                residual connection outside this module).
        """
        if x.dim() != 3:
            raise ValueError(f"expected 3-D input [batch, seq, hidden], got {x.dim()}-D")
        if x.size(-1) != self.hidden_size:
            raise ValueError(f"expected hidden size {self.hidden_size}, got {x.size(-1)}")

        batch, seq, hidden = x.shape
        flat = x.reshape(-1, hidden)

        if token_mask is None:
            valid_index = None
            routed = flat
        else:
            if token_mask.dim() == 3 and token_mask.size(-1) == 1:
                token_mask = token_mask.squeeze(-1)
            if token_mask.shape != (batch, seq):
                raise ValueError(
                    f"token_mask must have shape {(batch, seq)}, got {tuple(token_mask.shape)}"
                )
            valid = token_mask.reshape(-1).to(torch.bool)
            valid_index = torch.nonzero(valid, as_tuple=False).squeeze(1)
            routed = flat.index_select(0, valid_index)

        routed_out, stats = self._forward_tokens(routed, compute_aux=compute_aux, need_stats=need_stats)

        if valid_index is None:
            out = routed_out.reshape(batch, seq, hidden)
            if self.shared_expert is not None:
                out = out + self.shared_expert(x, past_key_values=past_key_values, layer_idx=layer_idx)
        else:
            # index_copy (out-of-place) keeps autograd well-defined and leaves
            # masked positions at exactly zero.
            out = flat.new_zeros((flat.size(0), hidden)).index_copy(0, valid_index, routed_out)
            out = out.reshape(batch, seq, hidden)
            if self.shared_expert is not None:
                mask_3d = token_mask.view(batch, seq, 1).to(x.dtype)
                # Zero masked tokens before shared_expert so causal Canon-D taps
                # cannot leak padding values into subsequent valid positions.
                shared_in = x * mask_3d
                shared_out = self.shared_expert(
                    shared_in, past_key_values=past_key_values, layer_idx=layer_idx
                )
                out = out + shared_out * mask_3d
        return out, stats

    def _get_weight_ptrs(self, tag: str, weights: list[torch.Tensor]) -> torch.Tensor:
        ptrs_tuple = tuple(w.data_ptr() for w in weights)
        key = (tag, weights[0].device, ptrs_tuple)
        cached = self._w_ptrs_cache.get(key)
        if cached is None or cached.is_inference():
            # Allocate outside inference_mode so cached pointer tables stay usable
            # if inference/eval runs before autograd training on the same module.
            with torch.inference_mode(False):
                cached = torch.tensor(ptrs_tuple, device=weights[0].device, dtype=torch.int64)
            if len(self._w_ptrs_cache) > 8:
                self._w_ptrs_cache.clear()
            self._w_ptrs_cache[key] = cached
        return cached

    def _can_use_triton_decode_1tok(self, x: torch.Tensor) -> bool:
        if not (_HAS_TRITON and x.is_cuda and self.capacity_factor is None and self._slice_expert_hidden is None):
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        e0 = self.experts[0]
        if hasattr(e0.gate_up_proj, "weight_int8"):
            return e0.gate_up_proj.weight_scale.dtype in (torch.float32, torch.bfloat16, torch.float16)
        return e0.gate_up_proj.weight.dtype in (torch.float32, torch.bfloat16, torch.float16)

    def _run_triton_decode_1tok(self, x_2d: torch.Tensor, topk_indices_1d: torch.Tensor, topk_weights_1d: torch.Tensor, E_eff: int) -> torch.Tensor:
        e0 = self.experts[0]
        is_int8 = hasattr(e0.gate_up_proj, "weight_int8")
        if is_int8:
            gu_w = [self.experts[e].gate_up_proj.weight_int8 for e in range(E_eff)]
            gu_s = [self.experts[e].gate_up_proj.weight_scale for e in range(E_eff)]
            dn_w = [self.experts[e].down_proj.weight_int8 for e in range(E_eff)]
            dn_s = [self.experts[e].down_proj.weight_scale for e in range(E_eff)]
            gu_ptrs = self._get_weight_ptrs("gu_i8", gu_w)
            gu_sptrs = self._get_weight_ptrs("gu_sc", gu_s)
            dn_ptrs = self._get_weight_ptrs("dn_i8", dn_w)
            dn_sptrs = self._get_weight_ptrs("dn_sc", dn_s)
            w_code = _dtype_code(e0.gate_up_proj.weight_scale.dtype)
        else:
            gu_w = [self.experts[e].gate_up_proj.weight for e in range(E_eff)]
            dn_w = [self.experts[e].down_proj.weight for e in range(E_eff)]
            gu_ptrs = self._get_weight_ptrs("gu", gu_w)
            dn_ptrs = self._get_weight_ptrs("dn", dn_w)
            gu_sptrs = None
            dn_sptrs = None
            w_code = _dtype_code(e0.gate_up_proj.weight.dtype)

        out = triton_moe_decode_single(
            x_2d, topk_indices_1d, topk_weights_1d,
            gu_ptrs, dn_ptrs,
            H=self.hidden_size, I=self.expert_hidden_dim,
            is_int8=is_int8, w_code=w_code,
            gu_scale_ptrs=gu_sptrs, dn_scale_ptrs=dn_sptrs,
        )
        return out

    def forward_decode_1tok(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-sync single-token MoE forward (CUDA-graph capturable, no MoEStats)."""
        x_2d = x.reshape(1, self.hidden_size)
        E_eff = self._slice_num_experts if self._slice_num_experts is not None else self.num_experts
        k_eff = min(self._slice_top_k if self._slice_top_k is not None else self.top_k, E_eff)
        if can_use_triton_moe_router_decode(x_2d, E_eff, k_eff):
            if hasattr(self.router, "weight_int8"):
                rw = self.router.weight_int8
                rs = self.router.weight_scale
            else:
                rw = self.router.weight
                rs = None
            topk_idx, topk_w = triton_moe_decode_router_topk(
                x_2d, rw,
                E_eff=E_eff, k_eff=k_eff,
                router_type=self.router_type,
                expert_bias=self.expert_bias,
                router_scale=rs,
            )
            out = self._run_triton_decode_1tok(x_2d, topk_idx, topk_w, E_eff)
            if self.shared_expert is not None:
                out = out + self.shared_expert(x_2d)
            return out.reshape(1, 1, self.hidden_size)
        router_w = self.router.weight[:E_eff].float() if E_eff < self.num_experts else self.router.weight.float()
        logits = F.linear(x_2d.float(), router_w)
        probs = torch.sigmoid(logits) if self.router_type == "sigmoid_topk" else torch.softmax(logits, dim=-1)
        if self.expert_bias is not None:
            bias_w = self.expert_bias[:E_eff].float() if E_eff < self.num_experts else self.expert_bias.float()
            _, topk_indices = torch.topk(probs + bias_w.unsqueeze(0), k_eff, dim=-1)
            topk_weights = torch.gather(probs, dim=-1, index=topk_indices)
        else:
            topk_weights, topk_indices = torch.topk(probs, k_eff, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out = self._run_triton_decode_1tok(x_2d, topk_indices[0], topk_weights[0], E_eff)
        if self.shared_expert is not None:
            out = out + self.shared_expert(x_2d)
        return out.reshape(1, 1, self.hidden_size)

    # ------------------------------------------------------------------
    def _forward_tokens(
        self, x: torch.Tensor, *, compute_aux: bool, need_stats: bool = True
    ) -> tuple[torch.Tensor, Optional[MoEStats]]:
        num_tokens = x.size(0)
        device = x.device
        E_eff = self._slice_num_experts if self._slice_num_experts is not None else self.num_experts
        k_eff = min(self._slice_top_k if self._slice_top_k is not None else self.top_k, E_eff)
        if num_tokens == 0:
            zeros = x.new_zeros((0, self.hidden_size))
            stats = MoEStats(
                counts=torch.zeros(self.num_experts, device=device),
                probs=torch.zeros(self.num_experts, device=device),
                entropy=torch.zeros((), device=device),
                dropped=torch.zeros((), device=device),
                num_tokens=0,
                num_assignments=0,
                aux_loss=torch.zeros((), device=device) if compute_aux else None,
                z_loss=torch.zeros((), device=device) if compute_aux else None,
            )
            return zeros, stats

        # --- router (always fp32) ---
        if hasattr(self.router, "weight_int8"):
            router_w = self.router.weight[:E_eff].float() if E_eff < self.num_experts else self.router.weight.float()
        else:
            router_w = self.router.weight[:E_eff].float() if E_eff < self.num_experts else self.router.weight.float()
        logits = F.linear(x.float(), router_w)  # [N, E_eff]
        if self.router_type == "sigmoid_topk":
            probs = torch.sigmoid(logits)
        else:
            probs = torch.softmax(logits, dim=-1)

        if self.expert_bias is not None:
            bias_w = self.expert_bias[:E_eff].float() if E_eff < self.num_experts else self.expert_bias.float()
            choice_scores = probs + bias_w.unsqueeze(0)
            _, topk_indices = torch.topk(choice_scores, k_eff, dim=-1)
            topk_weights = torch.gather(probs, dim=-1, index=topk_indices)
        else:
            topk_weights, topk_indices = torch.topk(probs, k_eff, dim=-1)
        # Normalize the selected gates to sum to one. Top-1 becomes exactly 1.
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Single-token fast path (zero host-sync Triton path on CUDA)
        if num_tokens == 1 and self.capacity_factor is None:
            if self._can_use_triton_decode_1tok(x):
                out = self._run_triton_decode_1tok(x, topk_indices[0], topk_weights[0], E_eff)
            else:
                idx_list = topk_indices[0].tolist()
                w_row = topk_weights[0]
                out = None
                for k_i, e_idx in enumerate(idx_list):
                    e_out = self.experts[e_idx](x) * w_row[k_i].to(x.dtype)
                    out = e_out if out is None else (out + e_out)

            if not need_stats and not compute_aux and not (self.training and self.expert_bias is not None):
                return out, None
            counts_eff = x.new_zeros(E_eff, dtype=torch.float32)
            counts_eff.scatter_add_(0, topk_indices[0], torch.ones(k_eff, device=device, dtype=torch.float32))
            if self.training and self.expert_bias is not None and E_eff == self.num_experts:
                self._last_counts = counts_eff.detach() if self._last_counts is None else (self._last_counts + counts_eff.detach())
            mean_prob_eff = probs.mean(dim=0)
            p_norm = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            entropy = -(p_norm.clamp_min(1e-9).log() * p_norm).sum(dim=-1).mean()
            aux_loss = None
            z_loss = None
            if compute_aux:
                if self.router_load_balancing == "aux_free":
                    aux_loss = x.new_zeros((), dtype=torch.float32)
                else:
                    aux_loss = self.router_aux_loss_coef * E_eff * ((counts_eff / max(1, k_eff)) * mean_prob_eff).sum()
                z_loss = self.router_z_loss_coef * torch.logsumexp(logits, dim=-1).pow(2).mean()
            counts_log = counts_eff if E_eff == self.num_experts else F.pad(counts_eff, (0, self.num_experts - E_eff))
            probs_log = mean_prob_eff if E_eff == self.num_experts else F.pad(mean_prob_eff, (0, self.num_experts - E_eff))
            stats = MoEStats(
                counts=counts_log.detach(),
                probs=probs_log.detach(),
                entropy=entropy.detach(),
                dropped=x.new_zeros((), dtype=torch.float32),
                num_tokens=1,
                num_assignments=k_eff,
                aux_loss=aux_loss,
                z_loss=z_loss,
            )
            return out, stats

        flat_indices = topk_indices.reshape(-1)          # [N * k]
        flat_weights = topk_weights.reshape(-1)          # [N * k]
        # --- dispatch: sort assignments by expert once ---
        # scatter_add_ avoids torch.bincount's two CUDA stream syncs per MoE layer.
        if flat_indices.is_cuda:
            ones_s = self._ones_scalar_cache.get(flat_indices.device)
            if ones_s is None:
                ones_s = torch.ones((), dtype=torch.int64, device=flat_indices.device)
                self._ones_scalar_cache[flat_indices.device] = ones_s
            counts_i64 = torch.zeros(E_eff, dtype=torch.int64, device=flat_indices.device)
            idx_i64 = flat_indices if flat_indices.dtype == torch.int64 else flat_indices.to(torch.int64)
            counts_i64.scatter_add_(0, idx_i64, ones_s.expand_as(idx_i64))
        else:
            counts_i64 = torch.bincount(flat_indices, minlength=E_eff)  # int64
        counts = counts_i64.to(torch.float32)
        if self.training and self.expert_bias is not None and E_eff == self.num_experts:
            self._last_counts = counts.detach() if self._last_counts is None else (self._last_counts + counts.detach())
        order = torch.argsort(flat_indices.to(torch.int32) if E_eff <= 32767 else flat_indices, stable=True)

        # Fast zero-sync Triton Pointer-Table Grouped GEMM path (CUDA bf16/fp16, no capacity dropping)
        work_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        experts_are_int8 = hasattr(self.experts[0].gate_up_proj, "weight_int8")
        if experts_are_int8:
            use_grouped_triton = False
            use_grouped_w8a16 = (
                _HAS_TRITON
                and x.is_cuda
                and not self.training
                and self.capacity_factor is None
                and self._slice_expert_hidden is None
                and work_dtype in (torch.bfloat16, torch.float16)
            )
        else:
            use_grouped_w8a16 = False
            e0_gu = self.experts[0].gate_up_proj.weight
            e0_dn = self.experts[0].down_proj.weight
            cached_wl = self._weight_lists_cache
            if (
                cached_wl is not None
                and cached_wl[0] == E_eff
                and cached_wl[1] == e0_gu.data_ptr()
                and cached_wl[2] == e0_dn.data_ptr()
                and cached_wl[3][0].device == e0_gu.device
                and cached_wl[3][0].dtype == e0_gu.dtype
            ):
                gu_weights, dn_weights, weights_triton_ok = cached_wl[3], cached_wl[4], cached_wl[5]
            else:
                gu_weights = [self.experts[e].gate_up_proj.weight for e in range(E_eff)]
                dn_weights = [self.experts[e].down_proj.weight for e in range(E_eff)]
                weights_triton_ok = (
                    weights_support_triton_grouped_moe(gu_weights)
                    and weights_support_triton_grouped_moe(dn_weights)
                )
                self._weight_lists_cache = (
                    E_eff, e0_gu.data_ptr(), e0_dn.data_ptr(), gu_weights, dn_weights, weights_triton_ok
                )
            use_grouped_triton = (
                self.capacity_factor is None
                and self._slice_expert_hidden is None
                and x.is_cuda
                and work_dtype in (torch.bfloat16, torch.float16)
                and weights_triton_ok
            )

        total_assignments = num_tokens * k_eff
        use_zero_atomic_permute = self.hidden_size <= 4096
        if use_grouped_w8a16:
            offs = torch.zeros(E_eff + 1, device=device, dtype=torch.int32)
            offs[1:] = counts_i64.cumsum(dim=0).to(torch.int32)
            if use_zero_atomic_permute:
                inv_order = triton_moe_inv_perm(order)
                gathered = triton_moe_gather(x, order, inv_order, k_eff, work_dtype)
            else:
                sorted_tokens = torch.div(order, k_eff, rounding_mode="floor")
                sorted_weights = flat_weights.index_select(0, order)
                gathered = x.index_select(0, sorted_tokens)
                if gathered.dtype != work_dtype:
                    gathered = gathered.to(work_dtype)
            gu_w = [self.experts[e].gate_up_proj.weight_int8 for e in range(E_eff)]
            gu_s = [self.experts[e].gate_up_proj.weight_scale for e in range(E_eff)]
            dn_w = [self.experts[e].down_proj.weight_int8 for e in range(E_eff)]
            dn_s = [self.experts[e].down_proj.weight_scale for e in range(E_eff)]
            gu_w_ptrs = self._get_weight_ptrs("gu_i8", gu_w)
            gu_s_ptrs = self._get_weight_ptrs("gu_sc", gu_s)
            dn_w_ptrs = self._get_weight_ptrs("dn_i8", dn_w)
            dn_s_ptrs = self._get_weight_ptrs("dn_sc", dn_s)
            s_dtype = self.experts[0].gate_up_proj.weight_scale.dtype
            gate_up = triton_grouped_w8a16_linear(
                gathered, offs, gu_w_ptrs, gu_s_ptrs,
                E=E_eff, N_out=2 * self.expert_hidden_dim, K_in=self.hidden_size, scale_dtype=s_dtype,
            )
            act = triton_swiglu(gate_up)
            expert_out = triton_grouped_w8a16_linear(
                act, offs, dn_w_ptrs, dn_s_ptrs,
                E=E_eff, N_out=self.hidden_size, K_in=self.expert_hidden_dim, scale_dtype=s_dtype,
            )
            if use_zero_atomic_permute:
                out = triton_moe_weighted_combine(expert_out, topk_weights, inv_order, x.dtype)
            else:
                contrib = expert_out * sorted_weights.to(expert_out.dtype).unsqueeze(-1)
                out = x.new_zeros((num_tokens, self.hidden_size), dtype=contrib.dtype)
                out = out.index_add(0, sorted_tokens, contrib)
                if out.dtype != x.dtype:
                    out = out.to(x.dtype)
            dropped = x.new_zeros((), dtype=torch.float32)
        elif use_grouped_triton:
            # Build [E_eff + 1] int32 boundary offsets entirely on GPU (ZERO host sync!)
            offs = torch.zeros(E_eff + 1, device=device, dtype=torch.int32)
            offs[1:] = counts_i64.cumsum(dim=0).to(torch.int32)
            if use_zero_atomic_permute:
                inv_order = triton_moe_inv_perm(order)
                gathered = triton_moe_gather(x, order, inv_order, k_eff, work_dtype)
            else:
                sorted_tokens = torch.div(order, k_eff, rounding_mode="floor")
                sorted_weights = flat_weights.index_select(0, order)
                gathered = x.index_select(0, sorted_tokens)
                if gathered.dtype != work_dtype:
                    gathered = gathered.to(work_dtype)
            e0 = self.experts[0]
            use_fp8_experts = (
                self.training
                and torch.is_grad_enabled()
                and E_eff <= 8
                and total_assignments >= E_eff * 1024
                and isinstance(e0.gate_up_proj, FP8Linear)
                and isinstance(e0.down_proj, FP8Linear)
                and e0.gate_up_proj._fp8_enabled
                and e0.down_proj._fp8_enabled
                and e0.gate_up_proj._scale_x is not None
                and e0.down_proj._scale_x is not None
                and getattr(e0, "canon_d", None) is None
                and work_dtype in (torch.bfloat16, torch.float16)
                and (self.hidden_size % 16 == 0)
                and (self.expert_hidden_dim % 16 == 0)
            )
            if use_fp8_experts:
                counts_list = counts_i64.tolist()
                chunks: list[torch.Tensor] = []
                cursor = 0
                for e_idx in range(E_eff):
                    cnt = counts_list[e_idx]
                    if cnt > 0:
                        exp = self.experts[e_idx]
                        chunks.append(
                            fp8_swiglu_mlp_padded(
                                gathered[cursor : cursor + cnt],
                                exp.gate_up_proj,
                                exp.down_proj,
                            )
                        )
                        cursor += cnt
                expert_out = (
                    torch.cat(chunks, dim=0)
                    if len(chunks) > 1
                    else (chunks[0] if chunks else gathered.new_empty((0, self.hidden_size)))
                )
            else:
                gu_ptrs = self._get_weight_ptrs("gu", gu_weights)
                dn_ptrs = self._get_weight_ptrs("dn", dn_weights)
                gate_up = triton_grouped_linear(gathered, offs, gu_ptrs, gu_weights)
                act = triton_swiglu(gate_up)
                expert_out = triton_grouped_linear(act, offs, dn_ptrs, dn_weights)
            if use_zero_atomic_permute:
                out = triton_moe_weighted_combine(expert_out, topk_weights, inv_order, x.dtype)
            else:
                contrib = expert_out * sorted_weights.to(expert_out.dtype).unsqueeze(-1)
                out = x.new_zeros((num_tokens, self.hidden_size), dtype=contrib.dtype)
                out = out.index_add(0, sorted_tokens, contrib)
                if out.dtype != x.dtype:
                    out = out.to(x.dtype)
            dropped = x.new_zeros((), dtype=torch.float32)
        else:
            sorted_tokens = torch.div(order, k_eff, rounding_mode="floor")
            sorted_weights = flat_weights.index_select(0, order)
            offsets = counts_i64.cumsum(dim=0) - counts_i64
            offsets_list = offsets.tolist()  # one host sync, not one per expert
            total_assignments = num_tokens * k_eff
            bounds = offsets_list + [total_assignments]

            keep = None
            if self.capacity_factor is not None:
                sorted_experts = flat_indices.index_select(0, order)
                capacity = max(
                    self.min_capacity,
                    int(math.ceil(self.capacity_factor * num_tokens * k_eff / E_eff)),
                )
                positions = torch.arange(
                    total_assignments, device=device, dtype=torch.long
                ) - offsets.index_select(0, sorted_experts)
                keep = positions < capacity
            dropped = (
                x.new_zeros((), dtype=torch.float32)
                if keep is None
                else (total_assignments - keep.sum()).to(torch.float32)
            )

            # One gather of the routed tokens, one scatter-add at the end.
            gathered = x.index_select(0, sorted_tokens)
            contrib_pieces: list[torch.Tensor] = []
            kept_token_pieces: list[torch.Tensor] = []
            for expert_idx in range(E_eff):
                start = bounds[expert_idx]
                end = bounds[expert_idx + 1]
                if end <= start:
                    continue
                expert_in = gathered[start:end]
                weights = sorted_weights[start:end]
                token_ids = sorted_tokens[start:end]
                if keep is not None:
                    keep_slice = keep[start:end]
                    expert_in = expert_in[keep_slice]
                    weights = weights[keep_slice]
                    token_ids = token_ids[keep_slice]
                if token_ids.numel() == 0:
                    continue
                expert_out = self.experts[expert_idx](expert_in)
                contrib_pieces.append(expert_out * weights.to(expert_out.dtype).unsqueeze(-1))
                kept_token_pieces.append(token_ids)

            out = x.new_zeros((num_tokens, self.hidden_size))
            if contrib_pieces:
                contrib = torch.cat(contrib_pieces, dim=0)
                scatter = sorted_tokens if keep is None else torch.cat(kept_token_pieces, dim=0)
                out = out.index_add(0, scatter, contrib)

        if not need_stats and not compute_aux:
            return out, None

        # --- diagnostics / auxiliary losses ---
        aux_loss = None
        z_loss = None
        need_diff_mean_prob = compute_aux and (self.router_load_balancing != "aux_free")
        if need_diff_mean_prob:
            mean_prob = probs.mean(dim=0)
            f = counts / float(max(1, total_assignments))
            aux_loss = self.router_aux_loss_coef * E_eff * (f * mean_prob).sum()
        elif compute_aux:
            aux_loss = x.new_zeros((), dtype=torch.float32)

        if compute_aux:
            if self.router_z_loss_coef != 0.0:
                z_loss = self.router_z_loss_coef * torch.logsumexp(logits, dim=-1).pow(2).mean()
            else:
                z_loss = x.new_zeros((), dtype=torch.float32)

        with torch.no_grad():
            mean_prob_det = mean_prob.detach() if need_diff_mean_prob else probs.detach().mean(dim=0)
            p_det = probs.detach()
            p_norm = p_det if self.router_type == "topk" else (p_det / p_det.sum(dim=-1, keepdim=True).clamp_min(1e-9))
            entropy = -(p_norm.clamp_min(1e-9).log() * p_norm).sum(dim=-1).mean()
            counts_log = counts.detach() if E_eff == self.num_experts else F.pad(counts.detach(), (0, self.num_experts - E_eff))
            probs_log = mean_prob_det if E_eff == self.num_experts else F.pad(mean_prob_det, (0, self.num_experts - E_eff))

        stats = MoEStats(
            counts=counts_log,
            probs=probs_log,
            entropy=entropy,
            dropped=dropped.detach(),
            num_tokens=num_tokens,
            num_assignments=total_assignments,
            aux_loss=aux_loss,
            z_loss=z_loss,
        )
        return out, stats

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, num_experts={self.num_experts}, "
            f"top_k={self.top_k}, expert_hidden_dim={self.expert_hidden_dim}, "
            f"router={self.router_type}, capacity_factor={self.capacity_factor}, "
            f"shared_expert={self.shared_expert is not None}"
        )
