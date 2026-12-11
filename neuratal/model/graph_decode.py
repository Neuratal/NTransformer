# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Static-shape CUDA-graph decode session (opt-in fast path).

Eliminates Python dispatch overhead during single-batch decoding.
Uses ``last_position_only=True`` and a single prefill pass (warming up on
the next unused KV slot ``prompt_len`` so the prefilled prefix ``0..prompt_len-1``
is never overwritten), eliminating the double-prefill and full-logits peak.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from neuratal.model.cache import KVCache
from neuratal.model.model import NeuratalModel


def next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


class GraphDecodeError(RuntimeError):
    """Raised when the static-graph path cannot be used (CUDA-only, B=1, GQA)."""


class GraphDecodeSession:
    """Capture and replay the single-token decode step for one generation."""

    def __init__(self, model: NeuratalModel, prompt_ids: torch.Tensor, max_new_tokens: int):
        cfg = model.config
        if not torch.cuda.is_available() or prompt_ids.device.type != "cuda":
            raise GraphDecodeError("CUDA graphs require a CUDA device (eager path remains the default)")
        if cfg.attention_type != "gqa":
            raise GraphDecodeError(f"graph decode requires attention_type='gqa', got {cfg.attention_type!r}")
        if getattr(cfg, "num_residual_streams", 1) > 1 or getattr(cfg, "use_value_residual", False):
            raise GraphDecodeError("graph decode currently supports single-stream GQA without value residual")
        if prompt_ids.dim() != 2 or prompt_ids.size(0) != 1:
            raise GraphDecodeError(f"static graph decode requires batch size 1, got shape {tuple(prompt_ids.shape)}")
        if prompt_ids.dtype not in (torch.int32, torch.int64):
            raise GraphDecodeError(f"prompt_ids must have an integer dtype, got {prompt_ids.dtype}")
        if not cfg.use_cache:
            raise GraphDecodeError("graph decode requires config.use_cache=True")
        if cfg.attention_dropout > 0.0 or cfg.hidden_dropout > 0.0:
            raise GraphDecodeError(
                "graph decode does not apply dropout (graph body is deterministic); "
                f"set attention_dropout/hidden_dropout to 0 (got {cfg.attention_dropout}, {cfg.hidden_dropout})"
            )
        if max_new_tokens < 1:
            raise GraphDecodeError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        prompt_len = prompt_ids.size(1)
        window = next_pow2(prompt_len + max_new_tokens + 1)
        if window > cfg.cache_capacity:
            raise GraphDecodeError(
                f"static window {window} exceeds cache_capacity {cfg.cache_capacity}; "
                "lower max_new_tokens or raise cache_capacity"
            )

        self.model = model
        self.window = window
        self.start_len = prompt_len
        self.length = prompt_len
        self.cfg = cfg
        self.device = prompt_ids.device

        self.cache = KVCache(cfg)
        self._static_ids = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros(1, dtype=torch.long, device=self.device)
        self._mask = torch.zeros(self.window, dtype=torch.bool, device=self.device)
        self._static_logits = torch.zeros(1, cfg.vocab_size, dtype=torch.float32, device=self.device)

        # Single prefill; use last_position_only for longer prompts (small prompts keep
        # full-projection bitwise parity with default model(prompt) calls).
        with torch.inference_mode():
            out = model(
                prompt_ids,
                past_key_values=self.cache,
                last_position_only=(prompt_len > 32),
            )
        self._prefill_logits = out.logits[:, -1, :].float().clone()

        def body():
            hidden = model.embed_tokens(self._static_ids)
            cos_sin = model.rotary_emb._slice(self._static_pos) if hasattr(model, "rotary_emb") else None
            for layer in model.layers:
                attn = layer.attn
                h = layer.attention_norm(hidden)
                qkv = attn.qkv_proj(h)
                q, k, v = torch.split(
                    qkv,
                    [attn.num_heads * attn.head_dim,
                     attn.num_kv_heads * attn.head_dim,
                     attn.num_kv_heads * attn.head_dim],
                    dim=-1,
                )
                q = q.reshape(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = k.reshape(1, 1, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                v = v.reshape(1, 1, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                if getattr(attn, "q_norm", None) is not None:
                    q = attn.q_norm(q)
                    k = attn.k_norm(k)
                if cos_sin is not None:
                    cos, sin = cos_sin
                else:
                    cos, sin = attn.rope._slice(self._static_pos)
                q, k = attn.rope.apply_rotary_pos_emb(q, k, cos, sin)
                k_buf = self.cache._keys[layer.layer_idx]
                v_buf = self.cache._values[layer.layer_idx]
                k_buf.index_copy_(2, self._static_pos, k)
                v_buf.index_copy_(2, self._static_pos, v)
                if getattr(attn, "attn_logit_softcap", None) is not None:
                    # Explicit attention when softcap is enabled
                    k_win = k_buf[:, :, : self.window]
                    v_win = v_buf[:, :, : self.window]
                    if attn.num_query_groups > 1:
                        k_win = k_win.repeat_interleave(attn.num_query_groups, dim=1)
                        v_win = v_win.repeat_interleave(attn.num_query_groups, dim=1)
                    scores = torch.matmul(q.float(), k_win.float().transpose(-2, -1)) * attn.scaling
                    cap = attn.attn_logit_softcap
                    scores = cap * torch.tanh(scores / cap)
                    scores = scores.masked_fill(~self._mask.view(1, 1, 1, -1), float("-inf"))
                    attn_out = torch.matmul(torch.softmax(scores, dim=-1).to(v_win.dtype), v_win)
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q, k_buf[:, :, : self.window], v_buf[:, :, : self.window],
                        attn_mask=self._mask, enable_gqa=(attn.num_heads != attn.num_kv_heads),
                    )
                attn_out = attn_out.transpose(1, 2).reshape(1, 1, attn.num_heads * attn.head_dim)
                hidden = hidden + attn.o_proj(attn_out)
                h2 = layer.mlp_norm(hidden)
                hidden = hidden + layer.mlp(h2)
            hidden = model.final_norm(hidden)
            logits = model.output_projection(hidden, model.embed_tokens.embedding_weight)
            self._static_logits.copy_(logits[:, -1, :])

        self._body = body

        # Warm up writing ONLY to slot `prompt_len` so prefilled prefix [0:prompt_len] is untouched!
        self._static_pos.fill_(prompt_len)
        self._mask.zero_()
        self._mask[: prompt_len + 1] = True
        scratch = torch.cuda.Stream()
        scratch.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(scratch):
            with torch.inference_mode():
                for _ in range(3):
                    self._body()
        torch.cuda.current_stream().wait_stream(scratch)

        with torch.inference_mode():
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._body()

    # ------------------------------------------------------------------
    @property
    def prefill_logits(self) -> torch.Tensor:
        return self._prefill_logits

    def step(self, token_id: int) -> torch.Tensor:
        """Decode one token; returns its fp32 logits [vocab_size]."""
        self._static_ids[0, 0] = token_id
        self._static_pos.fill_(self.length)
        self._mask.zero_()
        self._mask[: self.length + 1] = True
        with torch.inference_mode():
            self._graph.replay()
        self.length += 1
        return self._static_logits

    def step_tensor(self, token_tensor: torch.Tensor) -> torch.Tensor:
        """Zero-sync decode from a 0-D or 1-element CUDA tensor."""
        self._static_ids.view(-1).copy_(token_tensor.view(-1))
        self._static_pos.fill_(self.length)
        self._mask.zero_()
        self._mask[: self.length + 1] = True
        with torch.inference_mode():
            self._graph.replay()
        self.length += 1
        return self._static_logits

    def close(self) -> None:
        self._graph = None
        self.cache = None
