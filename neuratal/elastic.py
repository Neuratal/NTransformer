# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Elastic / Matryoshka Model Slicing for Dense and MoE Transformers.

Supports two complementary workflows:
1. **Runtime zero-copy slicing** (``with elastic_slice(model, spec): ...``):
   Evaluates or co-trains nested sub-networks in-place without copying weights.
2. **Standalone submodel extraction** (``slice_model(model, spec, ...)``):
   Produces an independent, checkpointable ``NeuratalModel`` with a valid
   ``NeuratalConfig`` at reduced parameter/active footprint (e.g. splitting a
   trained 50B-A5B MoE into a standalone 25B-A2.5B model).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from neuratal.config import NeuratalConfig
from neuratal.model.model import NeuratalModel


def _round_to_multiple(val: float, mult: int, minimum: int) -> int:
    rounded = int(round(val / mult) * mult)
    return max(minimum, rounded)


@dataclass(frozen=True)
class ElasticSliceSpec:
    """Target sub-network dimensions or ratios for elastic slicing."""

    ffn_ratio: float = 1.0
    intermediate_size: Optional[int] = None
    expert_ratio: float = 1.0
    num_experts: Optional[int] = None
    top_k: Optional[int] = None
    expert_hidden_ratio: float = 1.0
    expert_hidden_dim: Optional[int] = None
    shared_expert_ratio: float = 1.0
    shared_expert_hidden_dim: Optional[int] = None
    depth_ratio: float = 1.0
    layer_indices: Optional[tuple[int, ...]] = None
    kv_head_ratio: float = 1.0
    num_key_value_heads: Optional[int] = None

    @classmethod
    def from_ratio(
        cls,
        ratio: float,
        config: NeuratalConfig,
        *,
        slice_depth: bool = False,
        slice_heads: bool = False,
    ) -> "ElasticSliceSpec":
        """Build a clean, valid slice spec targeting roughly ``ratio`` of parent capacity."""
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"ratio must be in (0, 1], got {ratio}")
        if ratio == 1.0:
            return cls()

        ffn_mult = 64 if config.intermediate_size >= 256 else 8
        target_inter = min(
            config.intermediate_size,
            _round_to_multiple(config.intermediate_size * ratio, ffn_mult, minimum=min(8, config.intermediate_size)),
        )

        target_experts = None
        target_topk = None
        target_exp_h = None
        target_shared_h = None
        if config.is_moe:
            target_experts = max(2, min(config.num_experts, int(round(config.num_experts * ratio))))
            target_topk = max(1, min(target_experts, int(round(config.num_experts_per_token * ratio))))
            exp_h = int(config.expert_hidden_dim or config.intermediate_size)
            exp_mult = 64 if exp_h >= 256 else 8
            # Keep expert width when slicing expert count so capacity drops cleanly by ~ratio;
            # user can also pass explicit expert_hidden_ratio if desired.
            target_exp_h = exp_h
            if config.shared_expert:
                sh = int(config.shared_expert_hidden_dim or exp_h)
                sh_mult = 64 if sh >= 256 else 8
                target_shared_h = min(sh, _round_to_multiple(sh * ratio, sh_mult, minimum=min(8, sh)))

        target_layers = None
        if slice_depth and config.num_hidden_layers > 1:
            keep_l = max(1, min(config.num_hidden_layers, int(round(config.num_hidden_layers * ratio))))
            if keep_l < config.num_hidden_layers:
                # Strided layer selection preserving first and last layers
                if keep_l == 1:
                    target_layers = (0,)
                else:
                    idxs = sorted({
                        round(i * (config.num_hidden_layers - 1) / (keep_l - 1))
                        for i in range(keep_l)
                    })
                    target_layers = tuple(idxs)

        target_kv = None
        if slice_heads and config.num_key_value_heads > 1:
            target_kv = max(1, min(config.num_key_value_heads, int(round(config.num_key_value_heads * ratio))))

        return cls(
            ffn_ratio=ratio,
            intermediate_size=target_inter,
            expert_ratio=ratio if config.is_moe else 1.0,
            num_experts=target_experts,
            top_k=target_topk,
            expert_hidden_ratio=1.0,
            expert_hidden_dim=target_exp_h,
            shared_expert_ratio=ratio if (config.is_moe and config.shared_expert) else 1.0,
            shared_expert_hidden_dim=target_shared_h,
            depth_ratio=ratio if slice_depth else 1.0,
            layer_indices=target_layers,
            kv_head_ratio=ratio if slice_heads else 1.0,
            num_key_value_heads=target_kv,
        )


def resolve_slice_plan(config: NeuratalConfig, spec: ElasticSliceSpec | float) -> tuple[NeuratalConfig, dict[str, Any]]:
    """Resolve ``spec`` into a validated target ``NeuratalConfig`` and slice plan dict."""
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        spec = ElasticSliceSpec.from_ratio(float(spec), config)

    # Depth
    if spec.layer_indices is not None:
        keep_layers = sorted(set(int(i) for i in spec.layer_indices))
        if not keep_layers or keep_layers[0] < 0 or keep_layers[-1] >= config.num_hidden_layers:
            raise ValueError(f"invalid layer_indices {spec.layer_indices} for {config.num_hidden_layers} layers")
    elif spec.depth_ratio < 1.0:
        keep_n = max(1, min(config.num_hidden_layers, int(round(config.num_hidden_layers * spec.depth_ratio))))
        if keep_n == config.num_hidden_layers:
            keep_layers = list(range(config.num_hidden_layers))
        elif keep_n == 1:
            keep_layers = [0]
        else:
            keep_layers = sorted({
                round(i * (config.num_hidden_layers - 1) / (keep_n - 1))
                for i in range(keep_n)
            })
    else:
        keep_layers = list(range(config.num_hidden_layers))

    # Heads: keep num_attention_heads / hidden_size constant; allow slicing KV heads
    if spec.num_key_value_heads is not None:
        target_kv = int(spec.num_key_value_heads)
    elif spec.kv_head_ratio < 1.0:
        target_kv = max(1, int(round(config.num_key_value_heads * spec.kv_head_ratio)))
    else:
        target_kv = config.num_key_value_heads
    if not (1 <= target_kv <= config.num_key_value_heads):
        raise ValueError(f"target num_key_value_heads={target_kv} out of [1, {config.num_key_value_heads}]")
    if target_kv != config.num_key_value_heads:
        raise ValueError(
            "Standalone KV-head slicing without changing num_attention_heads is not supported "
            "(leave num_key_value_heads/kv_head_ratio at 1.0)"
        )
    target_heads = config.num_attention_heads

    # Dense FFN width
    if spec.intermediate_size is not None:
        target_inter = int(spec.intermediate_size)
    elif spec.ffn_ratio < 1.0:
        mult = 64 if config.intermediate_size >= 256 else 8
        target_inter = _round_to_multiple(config.intermediate_size * spec.ffn_ratio, mult, minimum=min(8, config.intermediate_size))
    else:
        target_inter = config.intermediate_size
    if not (1 <= target_inter <= config.intermediate_size):
        raise ValueError(f"target intermediate_size={target_inter} out of [1, {config.intermediate_size}]")

    # MoE dimensions
    target_moe_indices = None
    target_num_experts = 0
    target_top_k = config.num_experts_per_token
    target_exp_h = config.expert_hidden_dim
    target_shared_h = config.shared_expert_hidden_dim

    if config.is_moe:
        orig_moe_set = set(config.moe_layer_indices or [])
        remapped_moe = [new_idx for new_idx, old_idx in enumerate(keep_layers) if old_idx in orig_moe_set]
        if remapped_moe:
            target_moe_indices = remapped_moe
            if spec.num_experts is not None:
                target_num_experts = int(spec.num_experts)
            elif spec.expert_ratio < 1.0:
                target_num_experts = max(2, int(round(config.num_experts * spec.expert_ratio)))
            else:
                target_num_experts = config.num_experts
            if not (2 <= target_num_experts <= config.num_experts):
                raise ValueError(f"target num_experts={target_num_experts} out of [2, {config.num_experts}]")

            if spec.top_k is not None:
                target_top_k = int(spec.top_k)
            else:
                target_top_k = min(config.num_experts_per_token, target_num_experts)
            if not (1 <= target_top_k <= target_num_experts):
                raise ValueError(f"target top_k={target_top_k} out of [1, {target_num_experts}]")

            orig_exp_h = int(config.expert_hidden_dim or config.intermediate_size)
            if spec.expert_hidden_dim is not None:
                target_exp_h = int(spec.expert_hidden_dim)
            elif spec.expert_hidden_ratio < 1.0:
                mult = 64 if orig_exp_h >= 256 else 8
                target_exp_h = _round_to_multiple(orig_exp_h * spec.expert_hidden_ratio, mult, minimum=min(8, orig_exp_h))
            else:
                target_exp_h = orig_exp_h
            if not (1 <= target_exp_h <= orig_exp_h):
                raise ValueError(f"target expert_hidden_dim={target_exp_h} out of [1, {orig_exp_h}]")

            if config.shared_expert:
                orig_sh = int(config.shared_expert_hidden_dim or orig_exp_h)
                if spec.shared_expert_hidden_dim is not None:
                    target_shared_h = int(spec.shared_expert_hidden_dim)
                elif spec.shared_expert_ratio < 1.0:
                    mult = 64 if orig_sh >= 256 else 8
                    target_shared_h = _round_to_multiple(orig_sh * spec.shared_expert_ratio, mult, minimum=min(8, orig_sh))
                else:
                    target_shared_h = orig_sh
                if not (1 <= target_shared_h <= orig_sh):
                    raise ValueError(f"target shared_expert_hidden_dim={target_shared_h} out of [1, {orig_sh}]")

    cfg_dict = config.to_dict()
    cfg_dict["num_hidden_layers"] = len(keep_layers)
    cfg_dict["intermediate_size"] = target_inter
    cfg_dict["num_key_value_heads"] = target_kv
    cfg_dict["num_attention_heads"] = target_heads
    cfg_dict["moe_layer_frequency"] = None
    if target_moe_indices:
        cfg_dict["num_experts"] = target_num_experts
        cfg_dict["num_experts_per_token"] = target_top_k
        cfg_dict["expert_hidden_dim"] = target_exp_h
        cfg_dict["moe_layer_indices"] = target_moe_indices
        cfg_dict["shared_expert_hidden_dim"] = target_shared_h
    else:
        cfg_dict["num_experts"] = 0
        cfg_dict["moe_layer_indices"] = None
        cfg_dict["shared_expert"] = False
        cfg_dict["expert_hidden_dim"] = None
        cfg_dict["shared_expert_hidden_dim"] = None

    target_cfg = NeuratalConfig.from_dict(cfg_dict)
    plan = {
        "keep_layers": keep_layers,
        "intermediate_size": target_inter,
        "num_key_value_heads": target_kv,
        "num_attention_heads": target_heads,
        "num_experts": target_num_experts,
        "top_k": target_top_k,
        "expert_hidden_dim": target_exp_h,
        "shared_expert_hidden_dim": target_shared_h,
    }
    return target_cfg, plan


@contextlib.contextmanager
def elastic_slice(model: NeuratalModel, spec: ElasticSliceSpec | float):
    """Context manager enabling zero-copy runtime elastic execution of ``model``."""
    target_cfg, plan = resolve_slice_plan(model.config, spec)
    if plan["num_key_value_heads"] != model.config.num_key_value_heads:
        raise ValueError(
            "Runtime elastic_slice keeps hidden_size constant and does not slice KV heads "
            "(use slice_model() for standalone head-sliced extraction)."
        )

    prev_layers = getattr(model, "_slice_layer_indices", None)
    saved_blocks: list[tuple[Any, dict[str, Any]]] = []

    try:
        model._slice_layer_indices = (
            plan["keep_layers"] if len(plan["keep_layers"]) < len(model.layers) else None
        )
        for idx in plan["keep_layers"]:
            layer = model.layers[idx]
            if layer.is_moe:
                mlp = layer.mlp
                saved_blocks.append((mlp, {
                    "_slice_num_experts": mlp._slice_num_experts,
                    "_slice_top_k": mlp._slice_top_k,
                    "_slice_expert_hidden": mlp._slice_expert_hidden,
                    "_slice_shared_hidden": mlp._slice_shared_hidden,
                }))
                mlp._slice_num_experts = (
                    plan["num_experts"] if plan["num_experts"] < mlp.num_experts else None
                )
                mlp._slice_top_k = (
                    plan["top_k"] if plan["top_k"] < mlp.top_k else None
                )
                mlp._slice_expert_hidden = (
                    plan["expert_hidden_dim"]
                    if plan["expert_hidden_dim"] < mlp.expert_hidden_dim
                    else None
                )
                if mlp.shared_expert is not None:
                    sh_full = mlp.shared_expert.intermediate_size
                    mlp._slice_shared_hidden = (
                        plan["shared_expert_hidden_dim"]
                        if plan["shared_expert_hidden_dim"] < sh_full
                        else None
                    )
                    saved_blocks.append((mlp.shared_expert, {
                        "_slice_intermediate": mlp.shared_expert._slice_intermediate,
                    }))
                    mlp.shared_expert._slice_intermediate = mlp._slice_shared_hidden
                for e_idx in range(plan["num_experts"]):
                    exp = mlp.experts[e_idx]
                    saved_blocks.append((exp, {"_slice_intermediate": exp._slice_intermediate}))
                    exp._slice_intermediate = mlp._slice_expert_hidden
            else:
                mlp = layer.mlp
                saved_blocks.append((mlp, {"_slice_intermediate": mlp._slice_intermediate}))
                mlp._slice_intermediate = (
                    plan["intermediate_size"]
                    if plan["intermediate_size"] < mlp.intermediate_size
                    else None
                )
        yield target_cfg
    finally:
        model._slice_layer_indices = prev_layers
        for mod, attrs in saved_blocks:
            for k, v in attrs.items():
                setattr(mod, k, v)


def _rank_swiglu_neurons(mlp, act_scores: Optional[torch.Tensor] = None) -> torch.Tensor:
    I = mlp.intermediate_size
    w_gu = mlp.gate_up_proj.weight.data
    w_gate = w_gu[:I]
    w_up = w_gu[I:]
    w_down = mlp.down_proj.weight.data
    score = (
        w_gate.float().norm(dim=1)
        * w_up.float().norm(dim=1)
        * w_down.float().norm(dim=0)
    )
    if act_scores is not None:
        score = score * act_scores.to(score.device, dtype=torch.float32).clamp_min(1e-8)
    return torch.argsort(score, descending=True)


def _copy_swiglu_sliced(src_mlp, dst_mlp, keep_indices: torch.Tensor) -> None:
    I_src = src_mlp.intermediate_size
    I_dst = dst_mlp.intermediate_size
    idx = keep_indices[:I_dst].to(src_mlp.gate_up_proj.weight.device)
    w_gu = src_mlp.gate_up_proj.weight.data
    w_gate_s = w_gu[:I_src].index_select(0, idx)
    w_up_s = w_gu[I_src:].index_select(0, idx)
    dst_mlp.gate_up_proj.weight.data.copy_(torch.cat([w_gate_s, w_up_s], dim=0))
    dst_mlp.down_proj.weight.data.copy_(src_mlp.down_proj.weight.data[:, idx])
    if getattr(dst_mlp, "canon_d", None) is not None and getattr(src_mlp, "canon_d", None) is not None:
        w_cd = src_mlp.canon_d.weight.data
        cd_idx = torch.cat([idx, idx + I_src], dim=0)
        dst_mlp.canon_d.weight.data.copy_(w_cd.index_select(0, cd_idx))


@torch.no_grad()
def _collect_calibration_stats(model: NeuratalModel, calibration_ids: torch.Tensor) -> dict[int, dict[str, torch.Tensor]]:
    """Collect router selection counts & mean intermediate activation magnitudes per layer."""
    stats: dict[int, dict[str, torch.Tensor]] = {}
    hooks = []
    was_training = model.training
    model.eval()
    try:
        for idx, layer in enumerate(model.layers):
            layer_rec: dict[str, torch.Tensor] = {}
            stats[idx] = layer_rec
            if layer.is_moe:
                def _make_moe_hook(rec, mlp):
                    def _hook(_mod, inp, _out):
                        x = inp[0].reshape(-1, mlp.hidden_size).float()
                        logits = F.linear(x, mlp.router.weight.float())
                        probs = torch.sigmoid(logits) if mlp.router_type == "sigmoid_topk" else torch.softmax(logits, dim=-1)
                        if mlp.expert_bias is not None:
                            _, topk_i = torch.topk(probs + mlp.expert_bias.float(), mlp.top_k, dim=-1)
                        else:
                            _, topk_i = torch.topk(probs, mlp.top_k, dim=-1)
                        counts = torch.bincount(topk_i.reshape(-1), minlength=mlp.num_experts).float()
                        rec["expert_counts"] = rec.get("expert_counts", torch.zeros_like(counts)) + counts
                    return _hook
                hooks.append(layer.mlp.register_forward_hook(_make_moe_hook(layer_rec, layer.mlp)))
            else:
                def _make_mlp_hook(rec, mlp):
                    def _hook(_mod, inp, _out):
                        x = inp[0].reshape(-1, mlp.hidden_size)
                        g, u = mlp.gate_up_proj(x).chunk(2, dim=-1)
                        a = (F.silu(g.float()) * u.float()).abs().mean(dim=0)
                        rec["act_mag"] = rec.get("act_mag", torch.zeros_like(a)) + a
                    return _hook
                hooks.append(layer.mlp.register_forward_hook(_make_mlp_hook(layer_rec, layer.mlp)))
        model(calibration_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    return stats


@torch.no_grad()
def slice_model(
    model: NeuratalModel,
    spec: ElasticSliceSpec | float,
    *,
    importance: str = "prefix",
    calibration_ids: Optional[torch.Tensor] = None,
) -> NeuratalModel:
    """Extract a standalone, checkpointable sub-model from ``model``.

    Args:
        model: source ``NeuratalModel`` (may reside on CPU, CUDA, or ``meta`` device).
        spec: ``ElasticSliceSpec`` or float width/expert ratio in ``(0, 1]``.
        importance: ``"prefix"`` (exact Matryoshka slice), ``"magnitude"``
            (weight-norm ranked), or ``"activation"`` (calibration-guided).
        calibration_ids: optional ``[B, T]`` token ids required when
            ``importance="activation"`` (falls back to magnitude if omitted).
    """
    if importance not in ("prefix", "magnitude", "activation"):
        raise ValueError(f"importance must be 'prefix', 'magnitude', or 'activation', got {importance!r}")

    target_cfg, plan = resolve_slice_plan(model.config, spec)
    param_device = next(model.parameters()).device
    is_meta = param_device.type == "meta"

    if is_meta:
        with torch.device("meta"):
            return NeuratalModel(target_cfg)

    cal_stats: dict[int, dict[str, torch.Tensor]] = {}
    if importance == "activation" and calibration_ids is not None:
        cal_stats = _collect_calibration_stats(model, calibration_ids.to(param_device))

    sub = NeuratalModel(target_cfg).to(device=param_device, dtype=next(model.parameters()).dtype)

    # Tied embeddings & output projection
    sub.embed_tokens.token_embedding.weight.data.copy_(model.embed_tokens.token_embedding.weight.data)
    if sub.embed_tokens.in_proj is not None and model.embed_tokens.in_proj is not None:
        sub.embed_tokens.in_proj.weight.data.copy_(model.embed_tokens.in_proj.weight.data)
    if sub.output_projection.out_proj is not None and model.output_projection.out_proj is not None:
        sub.output_projection.out_proj.weight.data.copy_(model.output_projection.out_proj.weight.data)
    sub.final_norm.weight.data.copy_(model.final_norm.weight.data)

    for new_idx, old_idx in enumerate(plan["keep_layers"]):
        src_l = model.layers[old_idx]
        dst_l = sub.layers[new_idx]
        dst_l.attention_norm.weight.data.copy_(src_l.attention_norm.weight.data)
        dst_l.mlp_norm.weight.data.copy_(src_l.mlp_norm.weight.data)
        if getattr(dst_l, "canon_a", None) is not None and getattr(src_l, "canon_a", None) is not None:
            dst_l.canon_a.weight.data.copy_(src_l.canon_a.weight.data)
        if getattr(dst_l, "canon_c", None) is not None and getattr(src_l, "canon_c", None) is not None:
            dst_l.canon_c.weight.data.copy_(src_l.canon_c.weight.data)
        if dst_l.mhc_attn is not None and src_l.mhc_attn is not None:
            dst_l.mhc_attn.load_state_dict(src_l.mhc_attn.state_dict())
            dst_l.mhc_mlp.load_state_dict(src_l.mhc_mlp.state_dict())

        # Attention weights
        dst_l.attn.load_state_dict(src_l.attn.state_dict())

        # MLP / MoE weights
        l_cal = cal_stats.get(old_idx, {})
        if dst_l.is_moe and src_l.is_moe:
            E_src = src_l.mlp.num_experts
            E_dst = dst_l.mlp.num_experts
            if importance == "prefix":
                exp_order = torch.arange(E_src, device=param_device)
            elif importance == "activation" and "expert_counts" in l_cal:
                score = l_cal["expert_counts"].to(param_device)
                exp_order = torch.argsort(score, descending=True)
            else:
                # magnitude
                norms = torch.tensor(
                    [
                        float(e.gate_up_proj.weight.data.float().norm() + e.down_proj.weight.data.float().norm())
                        for e in src_l.mlp.experts
                    ],
                    device=param_device,
                )
                exp_order = torch.argsort(norms, descending=True)

            keep_exp = exp_order[:E_dst]
            dst_l.mlp.router.weight.data.copy_(src_l.mlp.router.weight.data.index_select(0, keep_exp))
            if dst_l.mlp.expert_bias is not None and src_l.mlp.expert_bias is not None:
                dst_l.mlp.expert_bias.data.copy_(src_l.mlp.expert_bias.data.index_select(0, keep_exp))

            for dst_e_idx, src_e_idx in enumerate(keep_exp.tolist()):
                src_e = src_l.mlp.experts[src_e_idx]
                dst_e = dst_l.mlp.experts[dst_e_idx]
                if importance == "prefix":
                    n_order = torch.arange(src_e.intermediate_size, device=param_device)
                else:
                    n_order = _rank_swiglu_neurons(src_e)
                _copy_swiglu_sliced(src_e, dst_e, n_order)

            if dst_l.mlp.shared_expert is not None and src_l.mlp.shared_expert is not None:
                src_sh = src_l.mlp.shared_expert
                dst_sh = dst_l.mlp.shared_expert
                if importance == "prefix":
                    sh_order = torch.arange(src_sh.intermediate_size, device=param_device)
                else:
                    sh_order = _rank_swiglu_neurons(src_sh)
                _copy_swiglu_sliced(src_sh, dst_sh, sh_order)
        elif not dst_l.is_moe and not src_l.is_moe:
            if importance == "prefix":
                n_order = torch.arange(src_l.mlp.intermediate_size, device=param_device)
            else:
                n_order = _rank_swiglu_neurons(src_l.mlp, l_cal.get("act_mag"))
            _copy_swiglu_sliced(src_l.mlp, dst_l.mlp, n_order)

    if sub.mtp_heads is not None and model.mtp_heads is not None:
        sub.mtp_heads.load_state_dict(model.mtp_heads.state_dict())

    return sub
