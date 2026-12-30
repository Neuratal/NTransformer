# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Grouped-Query Attention (GQA) with causal masking.

Correctness rules enforced here (see docs/architecture_audit.md §5.2)
--------------------------------------------------------------------
SDPA's ``is_causal=True`` is only valid when ``q_len == kv_len``. For cached
decoding (``q_len < kv_len``) PyTorch aligns the causal mask *upper-left*,
which is wrong — the mask must be aligned to the absolute cache offset
(*lower-right*). We therefore dispatch on shapes:

* ``q_len == kv_len``  -> ``is_causal=True`` (no mask tensor; flash eligible)
* ``q_len == 1``       -> no mask (every past key is legitimately visible)
* otherwise (1 < q_len < kv_len, i.e. chunked prefill) -> explicit
  lower-right-aligned boolean mask ``key_pos <= query_pos``; this path may
  fall back off the flash backend inside SDPA, with identical math.

GQA
---
Groups of ``num_query_groups = H // H_kv`` query heads share each KV head.
We pass ``enable_gqa=True`` to SDPA when available (bit-identical to manual
expansion on the tested build, torch 2.15.0+cu132, all backends). If SDPA
rejects it at runtime, we fall back explicitly to ``repeat_interleave`` with a
one-time warning — never silently. ``reference_attention`` (pure PyTorch,
fp32 softmax) is kept for correctness testing and debug deployments; select
it via ``config.attention_implementation="reference"``. It is not a fast path.
"""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from neuratal.config import NeuratalConfig
from neuratal.kernels.canon import CanonLayer
from neuratal.kernels.kv_decode import can_use_triton_kv_decode, triton_decode_attention
from neuratal.kernels.qkv_prep import (
    can_use_triton_qkv_prep,
    triton_qkv_decode_kv_write,
    triton_qkv_prep,
)
from neuratal.model.normalization import RMSNorm
from neuratal.model.positional import RotaryEmbedding

_FLEX_ATTN_COMPILED = None
_FLEX_SOFTCAP_MODS: dict[float, object] = {}
_FLEX_CAUSAL_MASKS: dict[tuple[int, str], object] = {}


def _try_flex_softcap_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cap: float,
    enable_gqa: bool,
) -> torch.Tensor | None:
    """Use compiled PyTorch FlexAttention for O(T) Flash-speed causal logit softcap."""
    global _FLEX_ATTN_COMPILED
    if not (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.size(2) == k.size(2)
        and q.size(2) >= 64
        and q.size(-1) in (32, 64, 128)
    ):
        return None
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except Exception:
        return None
    if _FLEX_ATTN_COMPILED is None:
        _FLEX_ATTN_COMPILED = torch.compile(flex_attention)
    mod = _FLEX_SOFTCAP_MODS.get(cap)
    if mod is None:
        _cap = float(cap)

        def _score_mod(score, b, h, q_idx, kv_idx):
            return _cap * torch.tanh(score / _cap)

        _FLEX_SOFTCAP_MODS[cap] = _score_mod
        mod = _score_mod
    T = q.size(2)
    mkey = (T, str(q.device))
    bm = _FLEX_CAUSAL_MASKS.get(mkey)
    if bm is None:
        def _causal(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        bm = create_block_mask(_causal, B=None, H=None, Q_LEN=T, KV_LEN=T, device=q.device)
        if len(_FLEX_CAUSAL_MASKS) > 16:
            _FLEX_CAUSAL_MASKS.clear()
        _FLEX_CAUSAL_MASKS[mkey] = bm
    return _FLEX_ATTN_COMPILED(q, k, v, score_mod=mod, block_mask=bm, enable_gqa=enable_gqa)


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_query_groups: int,
    scaling: float,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch attention (fp32 scores and softmax). A correctness reference, not a fast path."""
    if num_query_groups > 1:
        k = k.repeat_interleave(num_query_groups, dim=1)
        v = v.repeat_interleave(num_query_groups, dim=1)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scaling
    q_len, kv_len = q.size(2), k.size(2)
    offset = kv_len - q_len
    i = torch.arange(q_len, device=q.device).unsqueeze(1)
    j = torch.arange(kv_len, device=q.device).unsqueeze(0)
    disallowed = j > i + offset  # strictly the future, in absolute positions
    scores = scores.float().masked_fill(disallowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    if dropout_p > 0.0 and training:
        probs = F.dropout(probs, p=dropout_p, training=True)
    return torch.matmul(probs.to(v.dtype), v)


def build_lower_right_mask(q_len: int, kv_len: int, device: torch.device | str) -> torch.Tensor:
    """Boolean SDPA mask (True = attend) aligned to the cache offset, shape [q_len, kv_len]."""
    offset = kv_len - q_len
    if offset < 0:
        raise ValueError(f"kv_len ({kv_len}) must be >= q_len ({q_len})")
    i = torch.arange(q_len, device=device).unsqueeze(1)
    j = torch.arange(kv_len, device=device).unsqueeze(0)
    return j <= i + offset


class GQAAttention(nn.Module):
    def __init__(
        self,
        config: NeuratalConfig,
        *,
        shared_rope: RotaryEmbedding | None = None,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_query_groups = self.num_heads // self.num_kv_heads
        self.hidden_size = config.hidden_size
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        qkv_out = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        # Fused QKV projection: one GEMM instead of three; mathematically identical
        # (weight rows = cat([W_q, W_k, W_v], dim=0)). Split after projection.
        self.qkv_proj = nn.Linear(self.hidden_size, qkv_out, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # Qwen G1 Gated Attention (NeurIPS 2025 Best Paper): query-dependent sigmoid
        # gate applied post-SDPA before o_proj. Standard init_std gives sigmoid(0) ~= 0.5.
        self.gated_attention_mode = config.gated_attention
        if self.gated_attention_mode == "headwise":
            self.gate_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        elif self.gated_attention_mode == "elementwise":
            self.gate_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        else:
            self.gate_proj = None

        # Allen-Zhu Canon-B: residual causal depthwise conv on fused QKV projection.
        self.canon_b = (
            CanonLayer(qkv_out, kernel_size=config.canon_kernel_size)
            if config.use_canon_layers
            else None
        )

        self.q_norm = (
            RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm = (
            RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.attn_logit_softcap = config.attn_logit_softcap

        first_gqa_idx = next(
            (i for i in range(config.num_hidden_layers) if config.layer_attention_type(i) == "gqa"),
            0,
        )
        self.use_value_residual = bool(config.use_value_residual and layer_idx > first_gqa_idx)
        if self.use_value_residual:
            self.v_res_logit = nn.Parameter(torch.full((self.num_kv_heads,), -2.0))
        else:
            self.register_parameter("v_res_logit", None)

        self.rope = shared_rope if shared_rope is not None else RotaryEmbedding(config)
        self.attention_dropout = float(config.attention_dropout)
        self.attention_implementation = config.attention_implementation
        self._warned_gqa_fallback = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        *,
        past_key_values=None,
        layer_idx: int | None = None,
        rotary_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        v0: torch.Tensor | None = None,
        return_v0: bool = False,
    ):
        if hidden_states.dim() != 3:
            raise ValueError(f"hidden_states must be 3-D [batch, seq, hidden], got {hidden_states.dim()}-D")
        if hidden_states.size(-1) != self.hidden_size:
            raise ValueError(f"expected hidden size {self.hidden_size}, got {hidden_states.size(-1)}")
        batch_size, q_len, _ = hidden_states.shape

        qkv = self.qkv_proj(hidden_states)
        if self.canon_b is not None:
            ck = (layer_idx, "canon_b") if (past_key_values is not None and layer_idx is not None) else None
            qkv = self.canon_b(qkv, past_key_values=past_key_values, cache_key=ck)
        use_v_res = bool(self.use_value_residual and v0 is not None)

        # Ultra-fast single-token decode path: fuse QKV unpack + QK-norm + RoPE + v_res + direct KV-cache write!
        if (
            q_len == 1
            and past_key_values is not None
            and not self.training
            and not torch.is_grad_enabled()
            and self.attention_implementation == "sdpa"
            and hasattr(past_key_values, "prepare_write_1tok")
            and qkv.is_cuda
            and (rotary_cos_sin is not None or type(self.rope) is RotaryEmbedding)
            and not (return_v0 and use_v_res)
        ):
            if layer_idx is None:
                raise ValueError("layer_idx is required when past_key_values is provided")
            cos, sin = rotary_cos_sin if rotary_cos_sin is not None else self.rope._slice(positions)
            if (
                can_use_triton_qkv_prep(qkv, cos, self.head_dim, self.rope.rotary_dim)
                and self.head_dim <= 256
                and qkv.dtype in (torch.bfloat16, torch.float16, torch.float32)
            ):
                start_pos, kv_len, k_buf, v_buf, k_scales, v_scales = past_key_values.prepare_write_1tok(
                    layer_idx, batch_size, qkv.device, qkv.dtype
                )
                q, v0_out = triton_qkv_decode_kv_write(
                    qkv, cos, sin, k_buf, v_buf,
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    rotary_dim=self.rope.rotary_dim,
                    start_pos=start_pos,
                    k_scales=k_scales,
                    v_scales=v_scales,
                    q_norm_w=self.q_norm.weight if self.q_norm is not None else None,
                    k_norm_w=self.k_norm.weight if self.k_norm is not None else None,
                    rms_eps=self.q_norm.eps if self.q_norm is not None else 1e-5,
                    v0=v0 if use_v_res else None,
                    v_res_logit=self.v_res_logit if use_v_res else None,
                    return_v0=return_v0,
                )
                attn_output = triton_decode_attention(
                    q, k_buf, v_buf,
                    scaling=self.scaling,
                    kv_len=kv_len,
                    k_scales=k_scales,
                    v_scales=v_scales,
                    softcap=self.attn_logit_softcap,
                )
                attn_output = attn_output.transpose(1, 2).reshape(batch_size, 1, self.num_heads * self.head_dim)
                if self.gate_proj is not None:
                    attn_output = self._apply_output_gate(attn_output, hidden_states)
                out = self.o_proj(attn_output)
                if return_v0:
                    return out, v0_out
                return out

        can_fuse_qkv = (
            qkv.is_cuda
            and (rotary_cos_sin is not None or type(self.rope) is RotaryEmbedding)
            and not (return_v0 and use_v_res)
        )
        if can_fuse_qkv:
            cos, sin = rotary_cos_sin if rotary_cos_sin is not None else self.rope._slice(positions)
            can_fuse_qkv = can_use_triton_qkv_prep(qkv, cos, self.head_dim, self.rope.rotary_dim)

        if can_fuse_qkv:
            q, k, v = triton_qkv_prep(
                qkv,
                cos,
                sin,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                rotary_dim=self.rope.rotary_dim,
                q_norm_w=self.q_norm.weight if self.q_norm is not None else None,
                k_norm_w=self.k_norm.weight if self.k_norm is not None else None,
                rms_eps=self.q_norm.eps if self.q_norm is not None else 1e-5,
                v0=v0 if use_v_res else None,
                v_res_logit=self.v_res_logit if use_v_res else None,
            )
            v0_out = v if return_v0 else None
        else:
            q, k, v = torch.split(
                qkv, [self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim,
                      self.num_kv_heads * self.head_dim], dim=-1)
            q = q.reshape(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.reshape(batch_size, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.reshape(batch_size, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            if self.q_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)

            v0_out = v if return_v0 else None
            if use_v_res:
                g = torch.sigmoid(self.v_res_logit).view(1, -1, 1, 1).to(v.dtype)
                v = (1.0 - g) * v + g * v0

            if rotary_cos_sin is not None:
                cos, sin = rotary_cos_sin
                q, k = self.rope.apply_rotary_pos_emb(q, k, cos, sin)
            else:
                q, k = self.rope(q, k, positions)

        if past_key_values is not None:
            if layer_idx is None:
                raise ValueError("layer_idx is required when past_key_values is provided")
            if (
                q_len == 1
                and not self.training
                and not torch.is_grad_enabled()
                and self.attention_implementation == "sdpa"
                and hasattr(past_key_values, "write_only")
                and can_use_triton_kv_decode(q)
            ):
                kv_len = past_key_values.write_only(layer_idx, k, v)
                k_buf, v_buf, k_scales, v_scales = past_key_values.get_decode_buffers(layer_idx)
                attn_output = triton_decode_attention(
                    q, k_buf, v_buf,
                    scaling=self.scaling,
                    kv_len=kv_len,
                    k_scales=k_scales,
                    v_scales=v_scales,
                    softcap=self.attn_logit_softcap,
                )
            else:
                k, v = past_key_values.update(layer_idx, k, v)
                kv_len = k.size(2)
                attn_output = self._core_attention(q, k, v, kv_len)
        else:
            kv_len = k.size(2)
            attn_output = self._core_attention(q, k, v, kv_len)

        attn_output = attn_output.transpose(1, 2).reshape(batch_size, q_len, self.num_heads * self.head_dim)
        if self.gate_proj is not None:
            attn_output = self._apply_output_gate(attn_output, hidden_states)
        out = self.o_proj(attn_output)
        if return_v0:
            return out, v0_out
        return out

    def _apply_output_gate(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate_proj(hidden_states)).to(attn_output.dtype)
        if self.gated_attention_mode == "headwise":
            b, t, _ = attn_output.shape
            return (attn_output.view(b, t, self.num_heads, self.head_dim) * g.unsqueeze(-1)).reshape(
                b, t, self.num_heads * self.head_dim
            )
        return attn_output * g

    # ------------------------------------------------------------------
    def _core_attention(self, q, k, v, kv_len: int) -> torch.Tensor:
        q_len = q.size(2)
        dropout_p = self.attention_dropout if self.training else 0.0

        if self.attention_implementation == "reference":
            return reference_attention(
                q, k, v,
                num_query_groups=self.num_query_groups,
                scaling=self.scaling,
                dropout_p=dropout_p,
                training=self.training,
            )

        if self.attn_logit_softcap is not None:
            cap = float(self.attn_logit_softcap)
            if dropout_p == 0.0 and q_len == kv_len:
                flex_out = _try_flex_softcap_attention(
                    q, k, v, cap=cap, enable_gqa=(self.num_heads != self.num_kv_heads)
                )
                if flex_out is not None:
                    return flex_out
            k_exp = k.repeat_interleave(self.num_query_groups, dim=1) if self.num_query_groups > 1 else k
            v_exp = v.repeat_interleave(self.num_query_groups, dim=1) if self.num_query_groups > 1 else v
            scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * self.scaling
            scores = cap * torch.tanh(scores / cap)
            if q_len == kv_len and q_len > 1:
                disallowed = torch.triu(
                    torch.ones(q_len, kv_len, device=q.device, dtype=torch.bool), diagonal=1
                )
                scores = scores.masked_fill(disallowed, float("-inf"))
            elif 1 < q_len < kv_len:
                allowed = build_lower_right_mask(q_len, kv_len, q.device)
                scores = scores.masked_fill(~allowed, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            if dropout_p > 0.0 and self.training:
                probs = F.dropout(probs, p=dropout_p, training=True)
            return torch.matmul(probs.to(v_exp.dtype), v_exp)

        # SDPA path — position-regime dispatch (never blind is_causal)
        kwargs: dict = {"dropout_p": dropout_p}
        if q_len == kv_len:
            kwargs["is_causal"] = True
        elif q_len == 1:
            pass  # single-token decode: all cached positions are visible
        else:
            kwargs["attn_mask"] = build_lower_right_mask(q_len, kv_len, q.device)

        needs_gqa = self.num_heads != self.num_kv_heads
        if needs_gqa:
            kwargs["enable_gqa"] = True
        try:
            return F.scaled_dot_product_attention(q, k, v, **kwargs)
        except (RuntimeError, TypeError) as exc:
            if not needs_gqa:
                raise
            # Explicit, tested fallback: expand KV heads manually (identical math).
            self._warn_gqa_fallback(exc)
            kwargs.pop("enable_gqa")
            k_exp = k.repeat_interleave(self.num_query_groups, dim=1)
            v_exp = v.repeat_interleave(self.num_query_groups, dim=1)
            return F.scaled_dot_product_attention(q, k_exp, v_exp, **kwargs)

    def _warn_gqa_fallback(self, exc: Exception) -> None:
        if not self._warned_gqa_fallback:
            warnings.warn(
                f"SDPA rejected enable_gqa ({exc}); falling back to explicit repeat_interleave "
                "KV expansion. Math is identical, but this path is slower.",
                UserWarning,
                stacklevel=3,
            )
            self._warned_gqa_fallback = True

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, num_heads={self.num_heads}, "
            f"num_key_value_heads={self.num_kv_heads}, head_dim={self.head_dim}, "
            f"implementation={self.attention_implementation}"
        )
