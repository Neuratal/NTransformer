# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Tests for OptimizedNTokenizer, root re-export, special tokens, collation, and memmap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import tokenizer_optimized as root_tok_opt
from neuratal.integration import NTokenizerAdapter
from neuratal.integration.adapter import DEFAULT_TOKENIZER_PATH
from neuratal.integration.tokenizer_optimized import MemmapTokenDataset, OptimizedNTokenizer


def _has_ntok() -> bool:
    return Path(DEFAULT_TOKENIZER_PATH).is_file()


pytestmark = pytest.mark.skipif(not _has_ntok(), reason="NTokenizer artifact/bindings unavailable")


def test_root_reexport_matches_package():
    assert root_tok_opt.OptimizedNTokenizer is OptimizedNTokenizer
    assert root_tok_opt.MemmapTokenDataset is MemmapTokenDataset


def test_encode_decode_exact_parity_and_special_tokens():
    samples = [
        "Hello, world!",
        "Merhaba, dünya! Bugün nasılsın?",
        "<|bos|>def add(a, b):\n    return a + b<|eos|>",
        "<|system|>hi<|user|>12345 ✓🚀<|assistant|>",
        "",
    ]
    with NTokenizerAdapter(DEFAULT_TOKENIZER_PATH) as base, OptimizedNTokenizer(DEFAULT_TOKENIZER_PATH) as opt:
        for s in samples:
            for mode in ("all", "none"):
                b_ids = base._tokenizer.encode(s, allowed_special=mode)
                assert opt.encode(s, allowed_special=mode) == b_ids
                assert opt.encode_numpy(s, allowed_special=mode).tolist() == b_ids
                t = opt.encode_tensor(s, allowed_special=mode, dtype=torch.int32)
                assert t.dtype == torch.int32 and t.tolist() == b_ids
                assert opt.decode(b_ids) == base.decode(b_ids)
                assert opt.decode(np.asarray(b_ids, dtype=np.uint32)) == base.decode(b_ids)
                assert opt.decode(torch.tensor(b_ids, dtype=torch.long)) == base.decode(b_ids)

        b_batch = base.encode_batch(samples * 6)
        assert opt.encode_batch(samples * 6) == b_batch
        assert opt.decode_batch(b_batch) == [base.decode(x) for x in b_batch]

        ids_t, mask_t = opt.encode_batch_padded(samples[:4])
        assert ids_t.shape[0] == 4 and mask_t.shape == ids_t.shape
        for i, seq in enumerate(b_batch[:4]):
            assert ids_t[i, : len(seq)].tolist() == seq
            assert bool(mask_t[i, : len(seq)].all())
            assert not bool(mask_t[i, len(seq) :].any())


def test_pretokenize_to_memmap_and_dataset(tmp_path):
    docs = [f"Document {i}: Transformer attention scales cleanly with tokens." for i in range(40)]
    bin_file = tmp_path / "corpus.bin"
    with NTokenizerAdapter(DEFAULT_TOKENIZER_PATH) as base, OptimizedNTokenizer(DEFAULT_TOKENIZER_PATH) as opt:
        meta = opt.pretokenize_to_memmap(docs, bin_file, append_eos=True, chunk_docs=8)
        assert meta["num_docs"] == 40
        assert meta["num_tokens"] > 200
        expected_first = base.encode(docs[0]) + [base.eos_token_id]

        ds = MemmapTokenDataset(bin_file, sequence_length=32)
        assert len(ds) >= 5
        assert ds._mm[: len(expected_first)].tolist() == expected_first
        item = ds[0]
        assert item["input_ids"].shape == (32,) and item["labels"].shape == (32,)
        batch = ds.sample_batch(3, rng=np.random.default_rng(7))
        assert batch["input_ids"].shape == (3, 32) and batch["labels"].shape == (3, 32)
