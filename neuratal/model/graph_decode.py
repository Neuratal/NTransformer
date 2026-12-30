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

from neuratal.kernels.gdn_chunk import can_use_triton_gdn_decode, triton_gdn_decode_step
from neuratal.kernels.kv_decode import can_use_triton_kv_decode, triton_decode_attention, triton_kv_cache_write
from neuratal.kernels.qkv_prep import (
    can_use_triton_qkv_prep,
    triton_qkv_decode_kv_write,
    triton_qkv_prep,
)
from neuratal.kernels.rmsnorm import triton_fused_add_rmsnorm
from neuratal.model.attention import GQAAttention
from neuratal.model.cache import create_cache
from neuratal.model.model import NeuratalModel


def next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


class GraphDecodeError(RuntimeError):
    """Raised when the static-graph path cannot be used (CUDA-only, B=1)."""


class GraphDecodeSession:
    """Capture and replay the single-token decode step for one generation."""

    def __init__(
        self,
        model: NeuratalModel,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        greedy: bool = False,
    ):
        cfg = model.config
        if not torch.cuda.is_available() or prompt_ids.device.type != "cuda":
            raise GraphDecodeError("CUDA graphs require a CUDA device (eager path remains the default)")
        if cfg.attention_type not in ("gqa", "gated_delta", "hybrid"):
            raise GraphDecodeError(f"unsupported attention_type for graph decode: {cfg.attention_type!r}")
        if getattr(cfg, "use_canon_layers", False):
            raise GraphDecodeError("graph decode does not yet support use_canon_layers=True (use eager decode)")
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
        has_gqa = any(cfg.layer_attention_type(i) == "gqa" for i in range(cfg.num_hidden_layers))
        if has_gqa and window > cfg.cache_capacity:
            raise GraphDecodeError(
                f"static window {window} exceeds cache_capacity {cfg.cache_capacity}; "
                "lower max_new_tokens or raise cache_capacity"
            )
        if prompt_len + max_new_tokens > cfg.max_position_embeddings:
            raise GraphDecodeError(
                f"sequence length {prompt_len + max_new_tokens} exceeds max_position_embeddings {cfg.max_position_embeddings}"
            )

        self.model = model
        self.window = window
        self.start_len = prompt_len
        self.length = prompt_len
        self.cfg = cfg
        self.device = prompt_ids.device

        self.cache = create_cache(cfg)
        self._static_ids = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros(1, dtype=torch.long, device=self.device)
        self._static_logits = torch.zeros(1, cfg.vocab_size, dtype=torch.float32, device=self.device)
        self._greedy = bool(greedy)
        self._static_next_tok = torch.zeros(1, dtype=torch.long, device=self.device) if self._greedy else None

        num_splits = 1 if window <= 1024 else (4 if window <= 2048 else 8)
        self._num_splits = num_splits
        if has_gqa and num_splits > 1:
            self._attn_scratch = (
                torch.empty((1, cfg.num_attention_heads, num_splits, cfg.head_dim), device=self.device, dtype=torch.float32),
                torch.empty((1, cfg.num_attention_heads, num_splits), device=self.device, dtype=torch.float32),
                torch.empty((1, cfg.num_attention_heads, num_splits), device=self.device, dtype=torch.float32),
            )
        else:
            self._attn_scratch = None

        # Single prefill; use last_position_only for longer prompts (small prompts keep
        # full-projection bitwise parity with default model(prompt) calls).
        with torch.inference_mode():
            out = model(
                prompt_ids,
                past_key_values=self.cache,
                last_position_only=(prompt_len > 32),
            )
        self._prefill_logits = out.logits[:, -1, :].float().clone()

        n_streams = int(getattr(cfg, "num_residual_streams", 1))
        use_vres = bool(getattr(cfg, "use_value_residual", False))
        active_layers = list(model.layers)
        first_gqa_idx = next(
            (i for i, l in enumerate(active_layers) if isinstance(l.attn, GQAAttention)),
            -1,
        ) if use_vres else -1

        if has_gqa:
            probe_k = next(
                (self.cache._keys[i] for i in range(cfg.num_hidden_layers) if self.cache._keys[i] is not None),
                None,
            )
            if probe_k is None or not (can_use_triton_kv_decode(probe_k) or self.cache.quant == "int8"):
                raise GraphDecodeError("graph decode requires Triton KV decode support on CUDA")

        def body():
            hidden = model.embed_tokens(self._static_ids)
            if n_streams > 1:
                hidden = hidden.unsqueeze(-2).expand(-1, -1, n_streams, -1).contiguous()
            cos_sin = model.rotary_emb._slice(self._static_pos) if (has_gqa and hasattr(model, "rotary_emb")) else None
            pending_delta = None
            v0 = None

            for idx, layer in enumerate(active_layers):
                if layer.mhc_attn is not None:
                    h, h_post_a, h_res_a = layer.mhc_attn.pre_norm(hidden, layer.attention_norm)
                elif pending_delta is not None:
                    h, hidden = triton_fused_add_rmsnorm(
                        pending_delta, hidden, layer.attention_norm.weight, layer.attention_norm.eps
                    )
                else:
                    h = layer.attention_norm(hidden)

                attn = layer.attn
                if isinstance(attn, GQAAttention):
                    qkv = attn.qkv_proj(h)
                    if cos_sin is not None:
                        cos, sin = cos_sin
                    else:
                        cos, sin = attn.rope._slice(self._static_pos)
                    layer_v_res = bool(getattr(attn, "use_value_residual", False) and v0 is not None)
                    k_buf, v_buf, k_scales, v_scales = self.cache.get_decode_buffers(layer.layer_idx)
                    if can_use_triton_qkv_prep(qkv, cos, attn.head_dim, attn.rope.rotary_dim):
                        want_v0 = bool(use_vres and idx == first_gqa_idx)
                        q, v0_new = triton_qkv_decode_kv_write(
                            qkv, cos, sin, k_buf, v_buf,
                            num_heads=attn.num_heads,
                            num_kv_heads=attn.num_kv_heads,
                            head_dim=attn.head_dim,
                            rotary_dim=attn.rope.rotary_dim,
                            pos_tensor=self._static_pos,
                            k_scales=k_scales,
                            v_scales=v_scales,
                            q_norm_w=attn.q_norm.weight if getattr(attn, "q_norm", None) is not None else None,
                            k_norm_w=attn.k_norm.weight if getattr(attn, "k_norm", None) is not None else None,
                            rms_eps=attn.q_norm.eps if getattr(attn, "q_norm", None) is not None else 1e-5,
                            v0=v0 if layer_v_res else None,
                            v_res_logit=attn.v_res_logit if layer_v_res else None,
                            return_v0=want_v0,
                        )
                        if want_v0:
                            v0 = v0_new
                    else:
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

                        if use_vres and idx == first_gqa_idx:
                            v0 = v
                        elif layer_v_res:
                            g = torch.sigmoid(attn.v_res_logit).view(1, -1, 1, 1).to(v.dtype)
                            v = (1.0 - g) * v + g * v0
                        q, k = attn.rope.apply_rotary_pos_emb(q, k, cos, sin)
                        triton_kv_cache_write(
                            k, v, k_buf, v_buf,
                            pos_tensor=self._static_pos,
                            k_scales=k_scales,
                            v_scales=v_scales,
                        )
                    attn_out = triton_decode_attention(
                        q, k_buf, v_buf,
                        scaling=attn.scaling,
                        kv_len_tensor=self._static_pos,
                        len_offset=1,
                        k_scales=k_scales,
                        v_scales=v_scales,
                        softcap=getattr(attn, "attn_logit_softcap", None),
                        scratch=self._attn_scratch,
                        num_splits=self._num_splits,
                    )
                    attn_out = attn_out.transpose(1, 2).reshape(1, 1, attn.num_heads * attn.head_dim)
                    if getattr(attn, "gate_proj", None) is not None:
                        attn_out = attn._apply_output_gate(attn_out, h)
                    attn_proj = attn.o_proj(attn_out)
                else:
                    # GatedDeltaNetAttention single-token fused decode
                    q_raw = attn.q_proj(h).view(1, 1, attn.num_heads, attn.head_dim)
                    k_raw = attn.k_proj(h).view(1, 1, attn.num_heads, attn.head_dim)
                    v_raw = attn.v_proj(h).view(1, 1, attn.num_heads, attn.head_dim)
                    alpha_raw = attn.alpha_proj(h)
                    beta_raw = attn.beta_proj(h)
                    gate_raw = attn.gate_proj(h).view(1, 1, attn.num_heads, attn.head_dim)
                    gdn_state = self.cache.layer_state(layer.layer_idx)
                    if not can_use_triton_gdn_decode(q_raw):
                        raise GraphDecodeError("GDN graph decode requires Triton CUDA kernel support")
                    out_flat = triton_gdn_decode_step(
                        q_raw, k_raw, v_raw,
                        alpha_raw, beta_raw, gate_raw,
                        attn.out_norm.weight, gdn_state, attn.out_norm.eps,
                    )
                    attn_proj = attn.o_proj(out_flat).to(h.dtype)

                if layer.mhc_attn is not None:
                    hidden = layer.mhc_attn.post(hidden, attn_proj, h_post_a, h_res_a)
                    h2, h_post_m, h_res_m = layer.mhc_mlp.pre_norm(hidden, layer.mlp_norm)
                    mlp_out = layer.mlp.forward_decode_1tok(h2) if layer.is_moe else layer.mlp(h2)
                    hidden = layer.mhc_mlp.post(hidden, mlp_out, h_post_m, h_res_m)
                else:
                    h2, hidden = triton_fused_add_rmsnorm(
                        attn_proj, hidden, layer.mlp_norm.weight, layer.mlp_norm.eps
                    )
                    pending_delta = layer.mlp.forward_decode_1tok(h2) if layer.is_moe else layer.mlp(h2)

            if n_streams > 1:
                hidden = hidden.mean(dim=-2)
            if pending_delta is not None:
                hidden, _ = triton_fused_add_rmsnorm(
                    pending_delta, hidden, model.final_norm.weight, model.final_norm.eps
                )
            else:
                hidden = model.final_norm(hidden)
            model.output_projection.project_1tok_into(
                hidden, model.embed_tokens.embedding_weight, self._static_logits
            )
            if self._greedy:
                torch.argmax(self._static_logits, dim=-1, out=self._static_next_tok)

        self._body = body

        # Snapshot recurrent GDN states (if any) so warmup & capture leave prefill state intact!
        saved_states = (
            [s.clone() if s is not None else None for s in self.cache._states]
            if hasattr(self.cache, "_states") and self.cache._states
            else None
        )

        # Warm up writing ONLY to slot `prompt_len` so prefilled prefix [0:prompt_len] is untouched!
        self._static_pos.fill_(prompt_len)
        scratch = torch.cuda.Stream()
        scratch.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(scratch):
            with torch.inference_mode():
                for _ in range(2):
                    self._body()
        torch.cuda.current_stream().wait_stream(scratch)

        with torch.inference_mode():
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._body()

        # Restore exact post-prefill recurrent states before returning session!
        if saved_states is not None:
            with torch.inference_mode():
                for i, st in enumerate(saved_states):
                    if st is not None:
                        self.cache._states[i].copy_(st)

    # ------------------------------------------------------------------
    @property
    def prefill_logits(self) -> torch.Tensor:
        return self._prefill_logits

    def step(self, token_id: int) -> torch.Tensor:
        """Decode one token; returns its fp32 logits [1, vocab_size]."""
        self._static_ids[0, 0] = token_id
        self._static_pos.fill_(self.length)
        with torch.inference_mode():
            self._graph.replay()
        self.length += 1
        return self._static_logits

    def step_tensor(self, token_tensor: torch.Tensor) -> torch.Tensor:
        """Zero-sync decode from a 0-D or 1-element CUDA tensor; returns [1, vocab_size] fp32 logits."""
        self._static_ids.view(-1).copy_(token_tensor.view(-1))
        self._static_pos.fill_(self.length)
        with torch.inference_mode():
            self._graph.replay()
        self.length += 1
        return self._static_logits

    def step_greedy(self, token_tensor: torch.Tensor) -> torch.Tensor:
        """Replay graph with fused in-graph argmax, returning next token id tensor [1]."""
        self._static_ids.view(-1).copy_(token_tensor.view(-1))
        self._static_pos.fill_(self.length)
        with torch.inference_mode():
            self._graph.replay()
        self.length += 1
        return self._static_next_tok

    def close(self) -> None:
        self._graph = None
        self.cache = None
        self._attn_scratch = None
