# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Rotary Position Embeddings (RoPE), GPT-NeoX / LLaMA rotate-half layout.

* Applied to Q and K only, on the first ``rotary_dim`` channels of each head;
  channels ``[rotary_dim, head_dim)`` pass through untouched (partial-rotary
  support).
* cos/sin are computed in float32, cached as non-persistent buffers (never
  serialized; they are pure functions of ``rope_theta`` and positions), and
  cast to the query/key dtype at apply time.
* Absolute positions are mandatory: for cached decoding the caller passes the
  absolute ``positions`` tensor (``arange(past_length, past_length + T)``), so
  rotating K before appending it to the cache is always correct.
* Requesting positions beyond ``max_position_embeddings`` is an explicit
  error, never a silent wrap-around.

Future RoPE variants should subclass :class:`RotaryEmbeddingBase` and keep the
``forward(q, k, positions)`` signature so call sites do not change.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from neuratal.config import NeuratalConfig
from neuratal.kernels.rope import triton_apply_rope


class RotaryEmbeddingBase(nn.Module):
    """Interface for rotary embeddings: apply rotation to Q and K given absolute positions."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        raise NotImplementedError


class RotaryEmbedding(RotaryEmbeddingBase):
    def __init__(self, config: NeuratalConfig):
        super().__init__()
        self.rotary_dim = config.rotary_dim
        self.head_dim = config.head_dim
        self.theta = float(config.rope_theta)
        self.max_position_embeddings = config.max_position_embeddings
        self.scaling_type = config.rope_scaling_type
        self.scaling_factor = float(config.rope_scaling_factor)

        inv_freq, mscale = self._build_inv_freq(config)
        t = torch.arange(self.max_position_embeddings, dtype=torch.float32)
        if self.scaling_type == "linear" and self.scaling_factor > 1.0:
            t = t / self.scaling_factor
        freqs = torch.outer(t, inv_freq)  # [max_pos, rotary_dim / 2]
        # rotate-half layout: [cos | cos] concatenated so the full rotary_dim is covered
        cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1) * mscale  # [max_pos, rotary_dim]
        sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1) * mscale
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _build_inv_freq(config: NeuratalConfig) -> tuple[torch.Tensor, float]:
        r = config.rotary_dim
        theta = float(config.rope_theta)
        scaling_type = config.rope_scaling_type
        factor = float(config.rope_scaling_factor)
        dim_idx = torch.arange(0, r, 2, dtype=torch.float32)

        if scaling_type == "ntk" and factor > 1.0:
            theta = theta * (factor ** (r / max(1, r - 2)))
            return 1.0 / (theta ** (dim_idx / r)), 1.0

        if scaling_type == "yarn" and factor > 1.0:
            orig_max = float(config.rope_original_max_position_embeddings or config.max_position_embeddings)
            base_inv = 1.0 / (theta ** (dim_idx / r))
            wavelengths = 2.0 * math.pi / base_inv
            beta_fast, beta_slow = 32.0, 1.0
            low_w = orig_max / beta_fast
            high_w = orig_max / beta_slow
            ramp = ((wavelengths - low_w) / max(1e-6, high_w - low_w)).clamp(0.0, 1.0)
            # ramp=0 -> high-freq (keep unscaled); ramp=1 -> low-freq (scale by 1/factor)
            inv_freq = base_inv * ((1.0 - ramp) + ramp / factor)
            mscale = 0.1 * math.log(factor) + 1.0
            return inv_freq, mscale

        inv_freq = 1.0 / (theta ** (dim_idx / r))
        return inv_freq, 1.0

    def _apply(self, fn, recurse=True):
        # RoPE tables are fp32 by design: keep them fp32 across .to(dtype)/.half() calls.
        ret = super()._apply(fn, recurse)
        self.cos_cached = self.cos_cached.float()
        self.sin_cached = self.sin_cached.float()
        self.inv_freq = self.inv_freq.float()
        return ret

    def _slice(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.dim() != 1:
            raise ValueError(f"positions must be 1-D [sequence], got shape {tuple(positions.shape)}")
        if positions.numel() == 0:
            raise ValueError("positions must not be empty")
        if positions.device.type == "cpu":
            # Host-side validation is free on CPU and never executed on the CUDA hot path,
            # where it would force a device sync per layer per forward. On CUDA, the model's
            # int-level capacity check (model.forward) enforces the limit without syncs;
            # direct CUDA misuse still fails loudly via index_select bounds asserts.
            min_pos, max_pos = int(positions.min().item()), int(positions.max().item())
            if min_pos < 0:
                raise ValueError(f"positions must be >= 0, got {min_pos}")
            if max_pos >= self.max_position_embeddings:
                raise ValueError(
                    f"positions exceed max_position_embeddings ({self.max_position_embeddings}): {max_pos}"
                )
        cos = self.cos_cached.index_select(0, positions.to(torch.long))
        sin = self.sin_cached.index_select(0, positions.to(torch.long))
        # [1, 1, T, rotary_dim] for broadcasting over [batch, heads, T, rotary_dim]
        return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)

    def _slice_range(self, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-copy contiguous slice for sequential positions [start, start + length)."""
        end = start + length
        if start < 0 or end > self.max_position_embeddings:
            raise ValueError(
                f"positions [{start}, {end}) out of range for max_position_embeddings={self.max_position_embeddings}"
            )
        cos = self.cos_cached[start:end].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[start:end].unsqueeze(0).unsqueeze(0)
        return cos, sin

    def _apply_rotation(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        r = self.rotary_dim
        x_rot, x_pass = x[..., :r], x[..., r:]
        half = r // 2
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        rotated = torch.cat((-x2, x1), dim=-1)
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
        out = x_rot * cos + rotated * sin
        return torch.cat((out, x_pass), dim=-1) if x_pass.numel() else out

    def apply_rotary_pos_emb(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.is_cuda and k.is_cuda and cos.is_cuda:
            return triton_apply_rope(q, k, cos, sin, self.rotary_dim)
        return self._apply_rotation(q, cos, sin), self._apply_rotation(k, cos, sin)

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        if q.dim() != 4 or k.dim() != 4:
            raise ValueError(f"q and k must be 4-D [batch, heads, seq, head_dim], got {q.dim()}-D and {k.dim()}-D")
        if q.size(0) != k.size(0):
            raise ValueError(f"q and k batch mismatch: {q.size(0)} vs {k.size(0)}")
        if q.size(2) != k.size(2):
            raise ValueError(f"q and k sequence mismatch: {q.size(2)} vs {k.size(2)}")
        if q.size(-1) != k.size(-1):
            raise ValueError(f"q and k head_dim mismatch: {q.size(-1)} vs {k.size(-1)}")
        cos, sin = self._slice(positions)
        return self.apply_rotary_pos_emb(q, k, cos, sin)

    def extra_repr(self) -> str:
        return f"rotary_dim={self.rotary_dim}, theta={self.theta}, max_position_embeddings={self.max_position_embeddings}"
