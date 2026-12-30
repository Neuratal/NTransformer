# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""KV cache & hybrid/recurrent cache for incremental decoding.

Behavior contract
-----------------
* Buffers are preallocated to ``cache_capacity`` (defaults to
  ``max_position_embeddings``) on first use — no per-step reallocations.
* ``update(layer_idx, key, value)`` writes the new K/V at the current cache
  offset and returns the full ``[:, :, :length]`` view for that layer.
* Optional ``quant="int8"`` stores K/V in per-head-token symmetric int8 with
  low-overhead scales, cutting KV cache VRAM nearly in half (~48% reduction).
* Advancement is explicit: the model calls :meth:`commit` once per forward
  pass with the number of query tokens.
* Overflow is a hard error (:class:`CacheOverflowError`), never truncation.
* :meth:`reset` reuses the buffers and rewinds the length to zero.
"""

from __future__ import annotations

from typing import Optional

import torch

from neuratal.config import NeuratalConfig
from neuratal.kernels.kv_decode import can_use_triton_kv_decode, triton_kv_cache_write


class CacheOverflowError(RuntimeError):
    """Raised when a prefill/decode step would exceed the cache capacity."""


def _quantize_kv_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return q, scale.to(x.dtype)


def _dequantize_kv_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(scale.dtype) * scale


class KVCache:
    def __init__(self, config: NeuratalConfig, *, quant: Optional[str] = None):
        self.capacity = int(config.cache_capacity or config.max_position_embeddings)
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.quant = quant if quant is not None else getattr(config, "kv_cache_quant", "none")
        if self.quant not in ("none", "int8"):
            raise ValueError(f"kv_cache_quant must be 'none' or 'int8', got {self.quant!r}")
        self.dtype = None  # resolved on initialize()
        self.device = None
        self.batch_size = None
        self._keys: list[torch.Tensor] = []
        self._values: list[torch.Tensor] = []
        self._key_scales: list[torch.Tensor] = []
        self._value_scales: list[torch.Tensor] = []
        self._length = 0
        self._pending = 0  # tokens written by update() awaiting commit()
        self._canon_states: dict[tuple[int, str], torch.Tensor] = {}

    # ------------------------------------------------------------------
    @property
    def is_initialized(self) -> bool:
        return bool(self._keys)

    def get_seq_length(self) -> int:
        return self._length

    def initialize(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> None:
        if self.is_initialized:
            raise RuntimeError("KVCache is already initialized; call reset() instead of re-initializing")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        shape = (batch_size, self.num_kv_heads, self.capacity, self.head_dim)
        if self.quant == "int8":
            s_shape = (batch_size, self.num_kv_heads, self.capacity, 1)
            self._keys = [torch.zeros(shape, device=device, dtype=torch.int8) for _ in range(self.num_layers)]
            self._values = [torch.zeros(shape, device=device, dtype=torch.int8) for _ in range(self.num_layers)]
            self._key_scales = [torch.ones(s_shape, device=device, dtype=dtype) for _ in range(self.num_layers)]
            self._value_scales = [torch.ones(s_shape, device=device, dtype=dtype) for _ in range(self.num_layers)]
        else:
            self._keys = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(self.num_layers)]
            self._values = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(self.num_layers)]
            self._key_scales = []
            self._value_scales = []
        self.batch_size, self.device, self.dtype = batch_size, torch.device(device), dtype

    # ------------------------------------------------------------------
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor):
        if key.shape != value.shape:
            raise ValueError(f"key/value shape mismatch: {tuple(key.shape)} vs {tuple(value.shape)}")
        if key.dim() != 4:
            raise ValueError(f"key/value must be 4-D [batch, kv_heads, seq, head_dim], got {key.dim()}-D")
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(f"layer_idx out of range: {layer_idx} (num_layers={self.num_layers})")
        if not self.is_initialized:
            self.initialize(key.size(0), key.device, key.dtype)
        elif key.size(0) != self.batch_size:
            raise RuntimeError(
                f"batch size changed from {self.batch_size} to {key.size(0)}; "
                "create a new KVCache (or reset and re-initialize) for a different batch"
            )
        elif key.device != self.device or key.dtype != self.dtype:
            raise RuntimeError(
                f"cache device/dtype mismatch: cache is ({self.device}, {self.dtype}), "
                f"got ({key.device}, {key.dtype})"
            )
        expected_heads = self.num_kv_heads
        if key.size(1) != expected_heads or key.size(3) != self.head_dim:
            raise ValueError(
                f"key shape must be [batch={self.batch_size}, kv_heads={expected_heads}, "
                f"seq, head_dim={self.head_dim}], got {tuple(key.shape)}"
            )

        new_tokens = key.size(2)
        start = self._length
        end = start + new_tokens
        if end > self.capacity:
            raise CacheOverflowError(
                f"KV cache overflow at layer {layer_idx}: capacity={self.capacity}, "
                f"current length={self._length}, incoming tokens={new_tokens}"
            )
        self._pending = new_tokens  # constant across layers within one forward pass
        if self.quant == "int8":
            if key.is_cuda and can_use_triton_kv_decode(key):
                triton_kv_cache_write(
                    key, value,
                    self._keys[layer_idx], self._values[layer_idx],
                    start_pos=start,
                    k_scales=self._key_scales[layer_idx],
                    v_scales=self._value_scales[layer_idx],
                )
            else:
                kq, ks = _quantize_kv_int8(key)
                vq, vs = _quantize_kv_int8(value)
                self._keys[layer_idx][:, :, start:end] = kq
                self._values[layer_idx][:, :, start:end] = vq
                self._key_scales[layer_idx][:, :, start:end] = ks
                self._value_scales[layer_idx][:, :, start:end] = vs
            return (
                _dequantize_kv_int8(self._keys[layer_idx][:, :, :end], self._key_scales[layer_idx][:, :, :end]),
                _dequantize_kv_int8(self._values[layer_idx][:, :, :end], self._value_scales[layer_idx][:, :, :end]),
            )
        self._keys[layer_idx][:, :, start:end] = key
        self._values[layer_idx][:, :, start:end] = value
        return self._keys[layer_idx][:, :, :end], self._values[layer_idx][:, :, :end]

    def write_only(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> int:
        """Write ``key, value`` into the cache without returning dequantized history; returns new ``kv_len``."""
        if key.shape != value.shape or key.dim() != 4:
            raise ValueError(f"invalid key/value shapes: {tuple(key.shape)} vs {tuple(value.shape)}")
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(f"layer_idx out of range: {layer_idx}")
        if not self.is_initialized:
            self.initialize(key.size(0), key.device, key.dtype)
        elif key.size(0) != self.batch_size:
            raise RuntimeError(f"batch size changed from {self.batch_size} to {key.size(0)}")
        elif key.device != self.device or key.dtype != self.dtype:
            raise RuntimeError(f"cache device/dtype mismatch: ({self.device}, {self.dtype}) vs ({key.device}, {key.dtype})")
        new_tokens = key.size(2)
        start = self._length
        end = start + new_tokens
        if end > self.capacity:
            raise CacheOverflowError(
                f"KV cache overflow at layer {layer_idx}: capacity={self.capacity}, "
                f"current length={self._length}, incoming tokens={new_tokens}"
            )
        self._pending = new_tokens
        if key.is_cuda and can_use_triton_kv_decode(key):
            triton_kv_cache_write(
                key, value,
                self._keys[layer_idx], self._values[layer_idx],
                start_pos=start,
                k_scales=self._key_scales[layer_idx] if self.quant == "int8" else None,
                v_scales=self._value_scales[layer_idx] if self.quant == "int8" else None,
            )
        elif self.quant == "int8":
            kq, ks = _quantize_kv_int8(key)
            vq, vs = _quantize_kv_int8(value)
            self._keys[layer_idx][:, :, start:end] = kq
            self._values[layer_idx][:, :, start:end] = vq
            self._key_scales[layer_idx][:, :, start:end] = ks
            self._value_scales[layer_idx][:, :, start:end] = vs
        else:
            self._keys[layer_idx][:, :, start:end] = key
            self._values[layer_idx][:, :, start:end] = value
        return end

    def get_decode_buffers(self, layer_idx: int):
        if self.quant == "int8":
            return (
                self._keys[layer_idx],
                self._values[layer_idx],
                self._key_scales[layer_idx],
                self._value_scales[layer_idx],
            )
        return self._keys[layer_idx], self._values[layer_idx], None, None

    def prepare_write_1tok(
        self, layer_idx: int, batch_size: int, device: torch.device, dtype: torch.dtype
    ):
        """Validate & initialize cache for a fused single-token write; returns (start_pos, kv_len, k_buf, v_buf, ks, vs)."""
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(f"layer_idx out of range: {layer_idx}")
        if not self.is_initialized:
            self.initialize(batch_size, device, dtype)
        elif batch_size != self.batch_size:
            raise RuntimeError(f"batch size changed from {self.batch_size} to {batch_size}")
        elif device != self.device or dtype != self.dtype:
            raise RuntimeError(f"cache device/dtype mismatch: ({self.device}, {self.dtype}) vs ({device}, {dtype})")
        start = self._length
        end = start + 1
        if end > self.capacity:
            raise CacheOverflowError(
                f"KV cache overflow at layer {layer_idx}: capacity={self.capacity}, "
                f"current length={self._length}, incoming tokens=1"
            )
        self._pending = 1
        k_buf, v_buf, ks, vs = self.get_decode_buffers(layer_idx)
        return start, end, k_buf, v_buf, ks, vs

    def commit(self, num_tokens: int) -> None:
        """Advance the cache by ``num_tokens``. Must be called exactly once per forward pass."""
        if num_tokens < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens}")
        if self._pending == 0:
            raise RuntimeError("commit() without a preceding update() in this forward pass")
        if num_tokens != self._pending:
            raise RuntimeError(
                f"commit({num_tokens}) does not match the number of tokens written by update() "
                f"({self._pending})"
            )
        self._length += num_tokens
        self._pending = 0

    def reset(self) -> None:
        """Rewind length to zero, keeping the allocated buffers."""
        self._length = 0
        self._pending = 0
        self._canon_states.clear()

    def memory_bytes(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self._keys)
        total += sum(t.numel() * t.element_size() for t in self._values)
        total += sum(t.numel() * t.element_size() for t in self._key_scales)
        total += sum(t.numel() * t.element_size() for t in self._value_scales)
        total += sum(t.numel() * t.element_size() for t in self._canon_states.values())
        return total

    def __repr__(self) -> str:
        return (
            f"KVCache(capacity={self.capacity}, length={self._length}, "
            f"layers={self.num_layers}, kv_heads={self.num_kv_heads}, quant={self.quant!r}, "
            f"initialized={self.is_initialized})"
        )


class HybridCache:
    """Unified cache for ``attention_type == 'hybrid'`` (mixed GQA + Gated DeltaNet layers)."""

    def __init__(self, config: NeuratalConfig, *, quant: Optional[str] = None):
        self.config = config
        self.capacity = int(config.cache_capacity or config.max_position_embeddings)
        self.num_layers = config.num_hidden_layers
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.max_position_embeddings = config.max_position_embeddings
        self.quant = quant if quant is not None else getattr(config, "kv_cache_quant", "none")
        if self.quant not in ("none", "int8"):
            raise ValueError(f"kv_cache_quant must be 'none' or 'int8', got {self.quant!r}")
        self.layer_types = [config.layer_attention_type(i) for i in range(self.num_layers)]

        self._keys: list[Optional[torch.Tensor]] = []
        self._values: list[Optional[torch.Tensor]] = []
        self._key_scales: list[Optional[torch.Tensor]] = []
        self._value_scales: list[Optional[torch.Tensor]] = []
        self._states: list[Optional[torch.Tensor]] = []
        self._length = 0
        self._pending = 0
        self._canon_states: dict[tuple[int, str], torch.Tensor] = {}
        self.batch_size = None
        self.device = None
        self.dtype = None

    @property
    def is_initialized(self) -> bool:
        return bool(self._keys or self._states)

    def get_seq_length(self) -> int:
        return self._length

    def initialize(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> None:
        if self.is_initialized:
            raise RuntimeError("HybridCache is already initialized; call reset() instead")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        kv_shape = (batch_size, self.num_kv_heads, self.capacity, self.head_dim)
        s_shape = (batch_size, self.num_kv_heads, self.capacity, 1)
        state_shape = (batch_size, self.num_heads, self.head_dim, self.head_dim)
        self._keys = [None] * self.num_layers
        self._values = [None] * self.num_layers
        self._key_scales = [None] * self.num_layers
        self._value_scales = [None] * self.num_layers
        self._states = [None] * self.num_layers
        for i, lt in enumerate(self.layer_types):
            if lt == "gqa":
                if self.quant == "int8":
                    self._keys[i] = torch.zeros(kv_shape, device=device, dtype=torch.int8)
                    self._values[i] = torch.zeros(kv_shape, device=device, dtype=torch.int8)
                    self._key_scales[i] = torch.ones(s_shape, device=device, dtype=dtype)
                    self._value_scales[i] = torch.ones(s_shape, device=device, dtype=dtype)
                else:
                    self._keys[i] = torch.zeros(kv_shape, device=device, dtype=dtype)
                    self._values[i] = torch.zeros(kv_shape, device=device, dtype=dtype)
            else:
                self._states[i] = torch.zeros(state_shape, device=device, dtype=torch.float32)
        self.batch_size, self.device, self.dtype = batch_size, torch.device(device), dtype

    # GQA KV interface
    def _validate_gqa_layer(self, layer_idx: int) -> None:
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(f"layer_idx out of range: {layer_idx} (num_layers={self.num_layers})")
        if self.layer_types[layer_idx] != "gqa":
            raise ValueError(f"layer {layer_idx} is {self.layer_types[layer_idx]!r}, not a 'gqa' layer")

    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor):
        if key.shape != value.shape:
            raise ValueError(f"key/value shape mismatch: {tuple(key.shape)} vs {tuple(value.shape)}")
        if key.dim() != 4:
            raise ValueError(f"key/value must be 4-D [batch, kv_heads, seq, head_dim], got {key.dim()}-D")
        self._validate_gqa_layer(layer_idx)
        if key.size(1) != self.num_kv_heads or key.size(3) != self.head_dim:
            raise ValueError(
                f"key shape must be [batch, kv_heads={self.num_kv_heads}, seq, head_dim={self.head_dim}], "
                f"got {tuple(key.shape)}"
            )
        if not self.is_initialized:
            self.initialize(key.size(0), key.device, key.dtype)
        elif key.size(0) != self.batch_size:
            raise RuntimeError(f"batch size changed from {self.batch_size} to {key.size(0)}")
        elif key.device != self.device or key.dtype != self.dtype:
            raise RuntimeError(f"cache device/dtype mismatch: ({self.device}, {self.dtype}) vs ({key.device}, {key.dtype})")
        new_tokens = key.size(2)
        start = self._length
        end = start + new_tokens
        if end > self.capacity:
            raise CacheOverflowError(
                f"KV cache overflow at layer {layer_idx}: capacity={self.capacity}, "
                f"current length={self._length}, incoming tokens={new_tokens}"
            )
        self._pending = new_tokens
        if self.quant == "int8":
            if key.is_cuda and can_use_triton_kv_decode(key):
                triton_kv_cache_write(
                    key, value,
                    self._keys[layer_idx], self._values[layer_idx],
                    start_pos=start,
                    k_scales=self._key_scales[layer_idx],
                    v_scales=self._value_scales[layer_idx],
                )
            else:
                kq, ks = _quantize_kv_int8(key)
                vq, vs = _quantize_kv_int8(value)
                self._keys[layer_idx][:, :, start:end] = kq
                self._values[layer_idx][:, :, start:end] = vq
                self._key_scales[layer_idx][:, :, start:end] = ks
                self._value_scales[layer_idx][:, :, start:end] = vs
            return (
                _dequantize_kv_int8(self._keys[layer_idx][:, :, :end], self._key_scales[layer_idx][:, :, :end]),
                _dequantize_kv_int8(self._values[layer_idx][:, :, :end], self._value_scales[layer_idx][:, :, :end]),
            )
        self._keys[layer_idx][:, :, start:end] = key
        self._values[layer_idx][:, :, start:end] = value
        return self._keys[layer_idx][:, :, :end], self._values[layer_idx][:, :, :end]

    def write_only(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> int:
        if key.shape != value.shape or key.dim() != 4:
            raise ValueError(f"invalid key/value shapes: {tuple(key.shape)} vs {tuple(value.shape)}")
        self._validate_gqa_layer(layer_idx)
        if key.size(1) != self.num_kv_heads or key.size(3) != self.head_dim:
            raise ValueError(
                f"key shape must be [batch, kv_heads={self.num_kv_heads}, seq, head_dim={self.head_dim}], "
                f"got {tuple(key.shape)}"
            )
        if not self.is_initialized:
            self.initialize(key.size(0), key.device, key.dtype)
        elif key.size(0) != self.batch_size:
            raise RuntimeError(f"batch size changed from {self.batch_size} to {key.size(0)}")
        elif key.device != self.device or key.dtype != self.dtype:
            raise RuntimeError(f"cache device/dtype mismatch: ({self.device}, {self.dtype}) vs ({key.device}, {key.dtype})")
        new_tokens = key.size(2)
        start = self._length
        end = start + new_tokens
        if end > self.capacity:
            raise CacheOverflowError(
                f"KV cache overflow at layer {layer_idx}: capacity={self.capacity}, "
                f"current length={self._length}, incoming tokens={new_tokens}"
            )
        self._pending = new_tokens
        if key.is_cuda and can_use_triton_kv_decode(key):
            triton_kv_cache_write(
                key, value,
                self._keys[layer_idx], self._values[layer_idx],
                start_pos=start,
                k_scales=self._key_scales[layer_idx] if self.quant == "int8" else None,
                v_scales=self._value_scales[layer_idx] if self.quant == "int8" else None,
            )
        elif self.quant == "int8":
            kq, ks = _quantize_kv_int8(key)
            vq, vs = _quantize_kv_int8(value)
            self._keys[layer_idx][:, :, start:end] = kq
            self._values[layer_idx][:, :, start:end] = vq
            self._key_scales[layer_idx][:, :, start:end] = ks
            self._value_scales[layer_idx][:, :, start:end] = vs
        else:
            self._keys[layer_idx][:, :, start:end] = key
            self._values[layer_idx][:, :, start:end] = value
        return end

    def get_decode_buffers(self, layer_idx: int):
        if self.quant == "int8":
            return (
                self._keys[layer_idx],
                self._values[layer_idx],
                self._key_scales[layer_idx],
                self._value_scales[layer_idx],
            )
        return self._keys[layer_idx], self._values[layer_idx], None, None

    def prepare_write_1tok(
        self, layer_idx: int, batch_size: int, device: torch.device, dtype: torch.dtype
    ):
        """Validate & initialize hybrid cache for a fused single-token GQA write."""
        self._validate_gqa_layer(layer_idx)
        if not self.is_initialized:
            self.initialize(batch_size, device, dtype)
        elif batch_size != self.batch_size:
            raise RuntimeError(f"batch size changed from {self.batch_size} to {batch_size}")
        elif device != self.device or dtype != self.dtype:
            raise RuntimeError(f"cache device/dtype mismatch: ({self.device}, {self.dtype}) vs ({device}, {dtype})")
        start = self._length
        end = start + 1
        if end > self.capacity:
            raise CacheOverflowError(
                f"KV cache overflow at layer {layer_idx}: capacity={self.capacity}, "
                f"current length={self._length}, incoming tokens=1"
            )
        self._pending = 1
        k_buf, v_buf, ks, vs = self.get_decode_buffers(layer_idx)
        return start, end, k_buf, v_buf, ks, vs

    # DeltaNet state interface
    def layer_state(self, layer_idx: int) -> torch.Tensor:
        return self._states[layer_idx]

    def write_layer(self, layer_idx: int, state: torch.Tensor) -> None:
        self._states[layer_idx] = state

    def mark_pending(self, num_tokens: int) -> None:
        self._pending = num_tokens

    def commit(self, num_tokens: int) -> None:
        if num_tokens < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens}")
        if self._pending == 0:
            raise RuntimeError("commit() without a preceding update() in this forward pass")
        if num_tokens != self._pending:
            raise RuntimeError(f"commit({num_tokens}) != tokens written ({self._pending})")
        new_length = self._length + num_tokens
        if new_length > self.max_position_embeddings:
            raise ValueError(
                f"HybridCache stream length {new_length} exceeds max_position_embeddings={self.max_position_embeddings}"
            )
        self._length = new_length
        self._pending = 0

    def reset(self) -> None:
        self._length = 0
        self._pending = 0
        self._canon_states.clear()
        for st in self._states:
            if st is not None:
                st.zero_()

    def memory_bytes(self) -> int:
        total = 0
        for lst in (self._keys, self._values, self._key_scales, self._value_scales, self._states):
            for t in lst:
                if t is not None:
                    total += t.numel() * t.element_size()
        total += sum(t.numel() * t.element_size() for t in self._canon_states.values())
        return total


def create_cache(config: NeuratalConfig, *, quant: Optional[str] = None):
    """Instantiate the matching inference cache for ``config.attention_type``."""
    if config.attention_type == "gated_delta":
        from neuratal.model.gated_delta_net import DeltaNetCache

        return DeltaNetCache(config)
    if config.attention_type == "hybrid":
        return HybridCache(config, quant=quant)
    return KVCache(config, quant=quant)
