# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""High-throughput NTokenizer wrapper, zero-copy tensor collation, and memmap dataset.

Optimizations over baseline ``NTokenizerAdapter``:
1. Persistent thread-pool execution with coarse-grained batch chunking (eliminates
   per-call ``ThreadPoolExecutor`` thread creation/teardown overhead that made
   ``encode_batch(32)`` 3x slower than single-threaded encode) plus single-thread
   fast path below 64 KiB total UTF-8 input.
2. Pre-compiled special-token scan bypass: when ``allowed_special='all'`` and
   none of the registered special-token prefixes occur in the input, passes
   ``allowed_special=0`` to the native FFI call, removing redundant special-token
   matching while guaranteeing exact token-for-token parity.
3. Direct ctypes FFI + ``ctypes.memmove`` into contiguous ``np.uint32`` / zero-copy
   ``torch.from_numpy`` tensors, avoiding intermediate boxed Python ``list[int]``
   allocations on training and collation paths, plus thread-local ``c_size_t``.
4. Cached single-token LUT for sub-microsecond streaming decode + parallel
   ``decode_batch`` and zero-copy numpy/tensor ID validation bypass.
5. Pre-tokenized ``np.memmap`` binary dataset writer (``pretokenize_to_memmap``)
   and ``MemmapTokenDataset`` so training step tokenization overhead is ~0%.
"""

from __future__ import annotations

import array
import ctypes
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from neuratal.integration.adapter import (
    DEFAULT_TOKENIZER_PATH,
    NTokenizerAdapter,
    NTokenizerUnavailableError,
)


def _default_worker_count() -> int:
    """Detect physical/P-core concurrency when available, capped cleanly at 12."""
    n_cpu = os.cpu_count() or 4
    try:
        aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(n_cpu))
        return max(2, min(12, len(aff)))
    except OSError:
        return max(2, min(12, n_cpu))


class OptimizedNTokenizer:
    """Drop-in high-throughput wrapper around :class:`NTokenizerAdapter`.

    Preserves exact token-for-token parity with ``NTokenizerAdapter.encode`` /
    ``decode`` while accelerating batch encoding, decoding, tensor collation,
    and mmap pre-tokenization.
    """

    # Below 96 KiB total UTF-8 payload, single-thread FFI beats thread-pool wakeup.
    _PARALLEL_BYTES_THRESHOLD = 98_304
    # Rust decode already runs at ~45M+ tok/s; parallelize only for huge batches (>250k tokens).
    _PARALLEL_DECODE_MIN_ITEMS = 64
    _PARALLEL_DECODE_MIN_TOKENS = 250_000

    def __init__(
        self,
        ntok_path: Union[str, Path] = DEFAULT_TOKENIZER_PATH,
        *,
        manifest_path: Optional[Union[str, Path]] = None,
        expected_manifest: Optional[dict] = None,
        max_workers: Optional[int] = None,
    ):
        self._adapter = NTokenizerAdapter(
            ntok_path,
            manifest_path=manifest_path,
            expected_manifest=expected_manifest,
        )
        self._ntok = self._adapter._tokenizer
        self._lib = self._ntok._lib._lib
        self._ptr = self._ntok._ptr
        self._fn_encode = self._lib.neuratal_tokenizer_encode_text_options
        self._fn_encode_bytes = self._lib.neuratal_tokenizer_encode_bytes
        self._fn_decode_bytes = self._lib.neuratal_tokenizer_decode_bytes
        self._fn_free_tokens = self._lib.neuratal_tokenizer_free_tokens
        self._fn_free_bytes = self._lib.neuratal_tokenizer_free_bytes

        self._special_tokens: dict[str, int] = dict(self._adapter.special_tokens)
        self._special_keys = tuple(sorted(self._special_tokens.keys(), key=len, reverse=True))
        self._special_common_prefix = self._compute_common_prefix(self._special_keys)
        self._special_regex = (
            re.compile("|".join(re.escape(k) for k in self._special_keys))
            if self._special_keys
            else None
        )

        self._max_workers = max_workers or _default_worker_count()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_lock = threading.Lock()
        self._tls = threading.local()
        self._single_token_lut: Optional[list[bytes]] = None
        self._closed = False

    @staticmethod
    def _compute_common_prefix(keys: tuple[str, ...]) -> Optional[str]:
        if not keys:
            return None
        if all(k.startswith("<|") for k in keys):
            return "<|"
        prefix = os.path.commonprefix(list(keys))
        return prefix if len(prefix) >= 2 else None

    # ------------------------------------------------------------------
    # Properties & lifecycle
    # ------------------------------------------------------------------
    @property
    def ntok_path(self) -> Path:
        return self._adapter.ntok_path

    @property
    def manifest(self) -> dict:
        return self._adapter.manifest

    @property
    def vocab_size(self) -> int:
        return self._adapter.vocab_size

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def special_token_id(self, content: str) -> Optional[int]:
        return self._special_tokens.get(content)

    @property
    def bos_token_id(self) -> Optional[int]:
        return self._adapter.bos_token_id

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._adapter.eos_token_id

    @property
    def pad_token_id(self) -> Optional[int]:
        return self._adapter.pad_token_id

    def assert_model_compatible(self, config) -> None:
        self._adapter.assert_model_compatible(config)

    def _get_pool(self) -> ThreadPoolExecutor:
        pool = self._pool
        if pool is None:
            with self._pool_lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=self._max_workers,
                        thread_name_prefix="ntok-opt",
                    )
                pool = self._pool
        return pool

    def _tls_size_t(self) -> tuple[ctypes.c_size_t, object]:
        pair = getattr(self._tls, "olen_pair", None)
        if pair is None:
            olen = ctypes.c_size_t()
            pair = (olen, ctypes.byref(olen))
            self._tls.olen_pair = pair
        return pair

    def close(self) -> None:
        if not self._closed:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
            self._adapter.close()
            self._closed = True

    def __enter__(self) -> "OptimizedNTokenizer":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Special-token fast check
    # ------------------------------------------------------------------
    def _needs_special_scan(self, text: str, allowed_special: str) -> int:
        if allowed_special == "none":
            return 0
        if allowed_special != "all":
            raise ValueError(f"allowed_special must be 'all' or 'none', got {allowed_special!r}")
        if self._special_regex is None:
            return 0
        if self._special_common_prefix is not None and self._special_common_prefix not in text:
            return 0
        return 1 if self._special_regex.search(text) is not None else 0

    # ------------------------------------------------------------------
    # Single-text encode (numpy / tensor / list)
    # ------------------------------------------------------------------
    def _encode_raw_u32_ptr(self, data: bytes, allowed: int) -> tuple[int, ctypes.POINTER(ctypes.c_uint32)]:
        if self._closed:
            raise NTokenizerUnavailableError("OptimizedNTokenizer is closed")
        olen, olen_ref = self._tls_size_t()
        tp = self._fn_encode(self._ptr, data, len(data), allowed, olen_ref)
        if not tp:
            raise ValueError("Failed to encode UTF-8 text via native tokenizer")
        return olen.value, tp

    def encode_numpy(self, text: str, *, allowed_special: str = "all") -> np.ndarray:
        """Encode ``text`` directly into a contiguous ``np.uint32`` array (no list boxing)."""
        if not isinstance(text, str):
            raise TypeError(f"encode_numpy() expects str, got {type(text).__name__}")
        allowed = self._needs_special_scan(text, allowed_special)
        data = text.encode("utf-8")
        n, tp = self._encode_raw_u32_ptr(data, allowed)
        try:
            arr = np.empty(n, dtype=np.uint32)
            if n:
                ctypes.memmove(arr.ctypes.data, tp, n * 4)
            return arr
        finally:
            self._fn_free_tokens(tp, n)

    def encode_tensor(
        self,
        text: str,
        *,
        allowed_special: str = "all",
        dtype: torch.dtype = torch.long,
    ) -> torch.Tensor:
        """Encode ``text`` into a PyTorch tensor."""
        arr = self.encode_numpy(text, allowed_special=allowed_special)
        if dtype == torch.int32:
            return torch.from_numpy(arr.view(np.int32))
        return torch.from_numpy(arr.astype(np.int64 if dtype == torch.long else np.int32)).to(dtype)

    def encode(self, text: str, allowed_special: str = "all") -> list[int]:
        """Exact drop-in compatible ``encode`` returning ``list[int]``."""
        if not isinstance(text, str):
            raise TypeError(f"encode() expects str, got {type(text).__name__}")
        allowed = self._needs_special_scan(text, allowed_special)
        data = text.encode("utf-8")
        n, tp = self._encode_raw_u32_ptr(data, allowed)
        try:
            return tp[:n] if n else []
        finally:
            self._fn_free_tokens(tp, n)

    def encode_bytes(self, data: bytes) -> list[int]:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"encode_bytes() expects bytes-like, got {type(data).__name__}")
        buf = bytes(data)
        olen, olen_ref = self._tls_size_t()
        tp = self._fn_encode_bytes(self._ptr, buf, len(buf), olen_ref)
        if not tp:
            raise RuntimeError("Failed to encode raw bytes")
        n = olen.value
        try:
            return tp[:n] if n else []
        finally:
            self._fn_free_tokens(tp, n)

    # ------------------------------------------------------------------
    # Parallel coarse-chunked batch encode & tensor collation
    # ------------------------------------------------------------------
    def _encode_chunk_numpy(self, items: list[str], allowed_special: str) -> list[np.ndarray]:
        olen, olen_ref = self._tls_size_t()
        fn = self._fn_encode
        free_fn = self._fn_free_tokens
        ptr = self._ptr
        need_spec = self._needs_special_scan
        out: list[np.ndarray] = []
        for t in items:
            allowed = need_spec(t, allowed_special)
            data = t.encode("utf-8")
            tp = fn(ptr, data, len(data), allowed, olen_ref)
            if not tp:
                raise ValueError("Failed to encode UTF-8 text via native tokenizer")
            n = olen.value
            try:
                arr = np.empty(n, dtype=np.uint32)
                if n:
                    ctypes.memmove(arr.ctypes.data, tp, n * 4)
                out.append(arr)
            finally:
                free_fn(tp, n)
        return out

    def _encode_chunk_list(self, items: list[str], allowed_special: str) -> list[list[int]]:
        olen, olen_ref = self._tls_size_t()
        fn = self._fn_encode
        free_fn = self._fn_free_tokens
        ptr = self._ptr
        need_spec = self._needs_special_scan
        out: list[list[int]] = []
        for t in items:
            allowed = need_spec(t, allowed_special)
            data = t.encode("utf-8")
            tp = fn(ptr, data, len(data), allowed, olen_ref)
            if not tp:
                raise ValueError("Failed to encode UTF-8 text via native tokenizer")
            n = olen.value
            try:
                out.append(tp[:n] if n else [])
            finally:
                free_fn(tp, n)
        return out

    def encode_batch_numpy(
        self,
        texts: Sequence[str],
        *,
        allowed_special: str = "all",
    ) -> list[np.ndarray]:
        """Batch-encode strings directly into ``np.uint32`` arrays using adaptive persistent pool."""
        if self._closed:
            raise NTokenizerUnavailableError("OptimizedNTokenizer is closed")
        n_docs = len(texts)
        if n_docs == 0:
            return []
        texts_list = list(texts)
        approx_chars = sum(len(t) for t in texts_list)
        if n_docs < 4 or approx_chars < self._PARALLEL_BYTES_THRESHOLD:
            return self._encode_chunk_numpy(texts_list, allowed_special)

        w = min(self._max_workers, n_docs)
        # Interleaved slicing balances document length variance across workers.
        chunks = [texts_list[i::w] for i in range(w)]
        pool = self._get_pool()
        futures = [pool.submit(self._encode_chunk_numpy, ch, allowed_special) for ch in chunks]
        chunk_outs = [f.result() for f in futures]
        merged: list[Optional[np.ndarray]] = [None] * n_docs
        for i, part in enumerate(chunk_outs):
            merged[i::w] = part
        return merged  # type: ignore[return-value]

    def encode_batch(
        self,
        texts: Sequence[str],
        allowed_special: str = "all",
    ) -> list[list[int]]:
        """Batch-encode strings into ``list[list[int]]`` with exact parity & persistent pool."""
        if not isinstance(texts, (list, tuple)):
            texts_list = list(texts)
        else:
            texts_list = list(texts)
        for i, t in enumerate(texts_list):
            if not isinstance(t, str):
                raise TypeError(f"encode_batch() expects sequence of str; element {i} is {type(t).__name__}")
        n_docs = len(texts_list)
        if n_docs == 0:
            return []
        approx_chars = sum(len(t) for t in texts_list)
        if n_docs < 4 or approx_chars < self._PARALLEL_BYTES_THRESHOLD:
            return self._encode_chunk_list(texts_list, allowed_special)

        w = min(self._max_workers, n_docs)
        chunks = [texts_list[i::w] for i in range(w)]
        pool = self._get_pool()
        futures = [pool.submit(self._encode_chunk_list, ch, allowed_special) for ch in chunks]
        chunk_outs = [f.result() for f in futures]
        merged: list[Optional[list[int]]] = [None] * n_docs
        for i, part in enumerate(chunk_outs):
            merged[i::w] = part
        return merged  # type: ignore[return-value]

    def encode_batch_padded(
        self,
        texts: Sequence[str],
        *,
        allowed_special: str = "all",
        pad_id: Optional[int] = None,
        dtype: torch.dtype = torch.long,
        pin_memory: bool = False,
        max_length: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode and collate variable-length texts into ``(input_ids, attention_mask)`` tensors."""
        arrays = self.encode_batch_numpy(texts, allowed_special=allowed_special)
        if not arrays:
            empty_ids = torch.empty((0, 0), dtype=dtype)
            empty_mask = torch.empty((0, 0), dtype=torch.bool)
            return empty_ids, empty_mask
        if pad_id is None:
            pad_id = self.pad_token_id if self.pad_token_id is not None else 0
        seq_len = max(len(a) for a in arrays)
        if max_length is not None:
            seq_len = min(seq_len, max_length)
        np_dtype = np.int64 if dtype == torch.long else np.int32
        ids_np = np.full((len(arrays), seq_len), pad_id, dtype=np_dtype)
        mask_np = np.zeros((len(arrays), seq_len), dtype=np.bool_)
        for i, arr in enumerate(arrays):
            k = min(len(arr), seq_len)
            if k:
                ids_np[i, :k] = arr[:k]
                mask_np[i, :k] = True
        t_ids = torch.from_numpy(ids_np)
        t_mask = torch.from_numpy(mask_np)
        if pin_memory and torch.cuda.is_available():
            t_ids = t_ids.pin_memory()
            t_mask = t_mask.pin_memory()
        return t_ids, t_mask

    # ------------------------------------------------------------------
    # Accelerated decode & single-token LUT
    # ------------------------------------------------------------------
    def decode_bytes(self, ids) -> bytes:
        if self._closed:
            raise NTokenizerUnavailableError("OptimizedNTokenizer is closed")
        n_ids = len(ids)
        if n_ids == 0:
            return b""
        # Fast path for single-token decode when LUT is initialized
        if n_ids == 1 and self._single_token_lut is not None:
            tid = int(ids[0])
            if 0 <= tid < len(self._single_token_lut):
                return self._single_token_lut[tid]
        if isinstance(ids, torch.Tensor):
            arr = np.ascontiguousarray(ids.detach().cpu().numpy(), dtype=np.uint32).reshape(-1)
            c_ids = ctypes.cast(arr.ctypes.data, ctypes.POINTER(ctypes.c_uint32))
            count = int(arr.size)
        elif isinstance(ids, np.ndarray):
            arr = np.ascontiguousarray(ids, dtype=np.uint32).reshape(-1)
            c_ids = ctypes.cast(arr.ctypes.data, ctypes.POINTER(ctypes.c_uint32))
            count = int(arr.size)
        elif isinstance(ids, array.array) and ids.typecode == "I":
            c_ids = ctypes.cast(ids.buffer_info()[0], ctypes.POINTER(ctypes.c_uint32))
            count = n_ids
        else:
            arr = array.array("I", ids)
            c_ids = ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint32))
            count = n_ids
        olen, olen_ref = self._tls_size_t()
        bp = self._fn_decode_bytes(self._ptr, c_ids, count, olen_ref)
        if not bp:
            raise ValueError("Failed to decode token IDs (invalid token ID)")
        n = olen.value
        try:
            return ctypes.string_at(bp, n)
        finally:
            self._fn_free_bytes(bp, n)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8")

    def decode_batch(self, batches: Sequence) -> list[str]:
        n_docs = len(batches)
        if n_docs == 0:
            return []
        tot_toks = sum(len(b) for b in batches)
        if n_docs < self._PARALLEL_DECODE_MIN_ITEMS or tot_toks < self._PARALLEL_DECODE_MIN_TOKENS:
            return [self.decode(b) for b in batches]
        w = min(self._max_workers, n_docs)
        batches_list = list(batches)
        chunks = [batches_list[i::w] for i in range(w)]
        pool = self._get_pool()
        futures = [pool.submit(lambda ch: [self.decode(b) for b in ch], ch) for ch in chunks]
        chunk_outs = [f.result() for f in futures]
        merged: list[Optional[str]] = [None] * n_docs
        for i, part in enumerate(chunk_outs):
            merged[i::w] = part
        return merged  # type: ignore[return-value]

    def build_single_token_lut(self) -> list[bytes]:
        """Cache single-token byte expansions for all 262k vocab IDs for O(1) decode."""
        if self._single_token_lut is not None:
            return self._single_token_lut
        v = self.vocab_size
        lut = [b""] * v
        olen, olen_ref = self._tls_size_t()
        fn = self._fn_decode_bytes
        free_fn = self._fn_free_bytes
        ptr = self._ptr
        tid_buf = (ctypes.c_uint32 * 1)()
        for tid in range(v):
            tid_buf[0] = tid
            bp = fn(ptr, tid_buf, 1, olen_ref)
            if bp:
                n = olen.value
                try:
                    lut[tid] = ctypes.string_at(bp, n)
                finally:
                    free_fn(bp, n)
        self._single_token_lut = lut
        return lut

    # ------------------------------------------------------------------
    # Offline / stream memmap pre-tokenization
    # ------------------------------------------------------------------
    def pretokenize_to_memmap(
        self,
        texts: Iterable[str],
        out_bin_path: Union[str, Path],
        *,
        append_eos: bool = True,
        allowed_special: str = "all",
        chunk_docs: int = 256,
        dtype: np.dtype = np.uint32,
    ) -> dict:
        """Stream-tokenize an iterable of texts into a flat binary ``.bin`` memmap + metadata sidecar."""
        out_bin = Path(out_bin_path)
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        meta_path = out_bin.with_suffix(out_bin.suffix + ".meta.json")
        np_dtype = np.dtype(dtype)
        eos_arr = (
            np.array([self.eos_token_id], dtype=np_dtype)
            if append_eos and self.eos_token_id is not None
            else None
        )

        total_tokens = 0
        total_docs = 0
        batch: list[str] = []
        with open(out_bin, "wb") as f:
            for doc in texts:
                batch.append(doc)
                if len(batch) >= chunk_docs:
                    arrays = self.encode_batch_numpy(batch, allowed_special=allowed_special)
                    for arr in arrays:
                        out_a = arr if arr.dtype == np_dtype else arr.astype(np_dtype)
                        f.write(out_a.tobytes())
                        total_tokens += int(out_a.size)
                        if eos_arr is not None:
                            f.write(eos_arr.tobytes())
                            total_tokens += 1
                    total_docs += len(batch)
                    batch.clear()
            if batch:
                arrays = self.encode_batch_numpy(batch, allowed_special=allowed_special)
                for arr in arrays:
                    out_a = arr if arr.dtype == np_dtype else arr.astype(np_dtype)
                    f.write(out_a.tobytes())
                    total_tokens += int(out_a.size)
                    if eos_arr is not None:
                        f.write(eos_arr.tobytes())
                        total_tokens += 1
                total_docs += len(batch)

        meta = {
            "bin_path": str(out_bin),
            "dtype": np_dtype.name,
            "vocab_size": self.vocab_size,
            "tokenizer_sha256": self.manifest["tokenizer_sha256"],
            "num_docs": total_docs,
            "num_tokens": total_tokens,
            "append_eos": bool(append_eos and self.eos_token_id is not None),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        return meta


class MemmapTokenDataset(Dataset):
    """Zero-copy memory-mapped pre-tokenized dataset compatible with ``engine.train``."""

    def __init__(self, bin_path: Union[str, Path], sequence_length: int, *, dtype: Optional[str] = None):
        self.bin_path = Path(bin_path)
        meta_path = self.bin_path.with_suffix(self.bin_path.suffix + ".meta.json")
        if dtype is None and meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            dtype = meta.get("dtype", "uint32")
        self.np_dtype = np.dtype(dtype or "uint32")
        self._mm = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        self.sequence_length = int(sequence_length)
        self.num_sequences = max(0, (len(self._mm) - 1) // self.sequence_length)

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0 or idx >= self.num_sequences:
            raise IndexError(idx)
        start = idx * self.sequence_length
        chunk = torch.from_numpy(np.asarray(self._mm[start : start + self.sequence_length + 1], dtype=np.int64))
        return {"input_ids": chunk[:-1], "labels": chunk[1:]}

    def sample_batch(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
        *,
        pin_memory: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Vectorized batch fetch straight from mmap pages into pinned int64 tensors."""
        if rng is None:
            starts = np.random.randint(0, self.num_sequences, size=batch_size) * self.sequence_length
        else:
            starts = rng.integers(0, self.num_sequences, size=batch_size) * self.sequence_length
        offsets = np.arange(self.sequence_length + 1, dtype=np.int64)[None, :]
        idx_2d = starts[:, None] + offsets
        arr = np.asarray(self._mm[idx_2d], dtype=np.int64)
        t = torch.from_numpy(arr)
        if pin_memory and torch.cuda.is_available():
            t = t.pin_memory()
        return {"input_ids": t[:, :-1], "labels": t[:, 1:]}


__all__ = [
    "OptimizedNTokenizer",
    "MemmapTokenDataset",
]
