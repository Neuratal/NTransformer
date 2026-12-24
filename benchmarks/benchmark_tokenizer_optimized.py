# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Before/After benchmark and parity gate for OptimizedNTokenizer -> benchmarks/tokenizer_benchmark_results.json."""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from benchmarks.benchmark_tokenizer import CORPUS, NTOK, _reps_for
from neuratal.integration import NTokenizerAdapter
from tokenizer_optimized import MemmapTokenDataset, OptimizedNTokenizer


def _bench(fn, reps: int) -> float:
    fn()  # warmup
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def main() -> None:
    if not NTOK.is_file():
        raise SystemExit(f"Tokenizer artifact missing: {NTOK}")

    base = NTokenizerAdapter(NTOK)
    opt = OptimizedNTokenizer(NTOK)

    # 1. Exact token-for-token parity checks (including special tokens)
    special_samples = [
        "<|bos|>Hello, world!<|eos|>",
        "<|system|>You are helpful.<|user|>Merhaba!<|assistant|>",
        "No special tokens here, just <| fake tag |> and text.",
    ]
    for name, text in list(CORPUS.items()) + [(f"spec_{i}", s) for i, s in enumerate(special_samples)]:
        for mode in ("all", "none"):
            b_ids = base._tokenizer.encode(text, allowed_special=mode)
            o_ids = opt.encode(text, allowed_special=mode)
            o_np = opt.encode_numpy(text, allowed_special=mode).tolist()
            assert o_ids == b_ids, f"encode mismatch on {name} ({mode})"
            assert o_np == b_ids, f"encode_numpy mismatch on {name} ({mode})"
            assert opt.decode(o_ids) == base.decode(b_ids), f"decode mismatch on {name} ({mode})"

    # Batch parity
    b_texts = [CORPUS["medium_en"], CORPUS["medium_tr"], special_samples[0], CORPUS["code_python"]] * 8
    b_batch = base.encode_batch(b_texts)
    o_batch = opt.encode_batch(b_texts)
    assert o_batch == b_batch, "encode_batch parity failed"
    assert opt.decode_batch(o_batch) == [base.decode(x) for x in b_batch], "decode_batch parity failed"

    # Padded tensor collation check
    t_ids, t_mask = opt.encode_batch_padded(b_texts[:4], pin_memory=False)
    assert t_ids.shape[0] == 4 and t_mask.shape == t_ids.shape
    for i, seq in enumerate(b_batch[:4]):
        assert t_ids[i, : len(seq)].tolist() == seq
        assert bool(t_mask[i, : len(seq)].all())

    # Warmup persistent pool
    _ = opt.encode_batch([CORPUS["medium_en"]] * 128)
    _ = opt.decode_batch(opt.encode_batch([CORPUS["medium_en"]] * 64))

    # 2. Single-string benchmarks (before vs after)
    single_results = {}
    for name, text in CORPUS.items():
        n_bytes = len(text.encode("utf-8"))
        reps = _reps_for(n_bytes)
        ids = base.encode(text)
        ids_np = np.asarray(ids, dtype=np.uint32)
        n_tok = len(ids)

        b_enc_s = _bench(lambda: base.encode(text), reps)
        o_enc_s = _bench(lambda: opt.encode(text), reps)
        o_enc_np_s = _bench(lambda: opt.encode_numpy(text), reps)
        b_dec_s = _bench(lambda: base.decode(ids), reps)
        o_dec_list_s = _bench(lambda: opt.decode(ids), reps)
        o_dec_np_s = _bench(lambda: opt.decode(ids_np), reps)

        single_results[name] = {
            "bytes": n_bytes,
            "tokens": n_tok,
            "before_enc_tok_s": round(n_tok / b_enc_s, 1),
            "after_enc_list_tok_s": round(n_tok / o_enc_s, 1),
            "after_enc_np_tok_s": round(n_tok / o_enc_np_s, 1),
            "before_enc_mib_s": round(n_bytes / b_enc_s / 2**20, 2),
            "after_enc_np_mib_s": round(n_bytes / o_enc_np_s / 2**20, 2),
            "enc_speedup": round(b_enc_s / o_enc_np_s, 2),
            "before_dec_tok_s": round(n_tok / b_dec_s, 1),
            "after_dec_list_tok_s": round(n_tok / o_dec_list_s, 1),
            "after_dec_np_tok_s": round(n_tok / o_dec_np_s, 1),
            "dec_np_speedup": round(b_dec_s / o_dec_np_s, 2),
        }

    # 3. Special-token scan overhead comparison
    spec_text = ("This normal English sentence tests plain prose encoding overhead. " * 20)
    spec_ids_count = len(base.encode(spec_text))
    t_allow1 = _bench(lambda: base._tokenizer.encode(spec_text, allowed_special="all"), 40)
    t_opt = _bench(lambda: opt.encode_numpy(spec_text, allowed_special="all"), 40)
    special_overhead_res = {
        "before_allowed_all_tok_s": round(spec_ids_count / t_allow1, 1),
        "after_precheck_bypass_np_tok_s": round(spec_ids_count / t_opt, 1),
        "speedup": round(t_allow1 / t_opt, 2),
    }

    # 4. Batch encode & decode benchmarks (32 and 256 docs)
    batch_results = {}
    for n_docs in (32, 256):
        texts = [CORPUS["medium_en"], CORPUS["medium_tr"], CORPUS["code_python"], CORPUS["multilingual"]] * (n_docs // 4)
        tot_bytes = sum(len(t.encode("utf-8")) for t in texts)
        ids_list = base.encode_batch(texts)
        tot_toks = sum(len(x) for x in ids_list)
        ids_np_list = [np.asarray(x, dtype=np.uint32) for x in ids_list]

        reps = 15 if n_docs == 32 else 8
        b_enc_b = _bench(lambda: base.encode_batch(texts), reps)
        o_enc_b = _bench(lambda: opt.encode_batch(texts), reps)
        o_enc_np_b = _bench(lambda: opt.encode_batch_numpy(texts), reps)
        o_enc_pad_b = _bench(lambda: opt.encode_batch_padded(texts), reps)

        b_dec_b = _bench(lambda: [base.decode(x) for x in ids_list], reps)
        o_dec_b = _bench(lambda: opt.decode_batch(ids_np_list), reps)

        batch_results[f"batch_{n_docs}"] = {
            "n_docs": n_docs,
            "total_bytes": tot_bytes,
            "total_tokens": tot_toks,
            "before_encode_tok_s": round(tot_toks / b_enc_b, 1),
            "after_encode_list_tok_s": round(tot_toks / o_enc_b, 1),
            "after_encode_np_tok_s": round(tot_toks / o_enc_np_b, 1),
            "after_encode_padded_tok_s": round(tot_toks / o_enc_pad_b, 1),
            "before_encode_mib_s": round(tot_bytes / b_enc_b / 2**20, 2),
            "after_encode_np_mib_s": round(tot_bytes / o_enc_np_b / 2**20, 2),
            "encode_batch_speedup": round(b_enc_b / o_enc_np_b, 2),
            "before_decode_tok_s": round(tot_toks / b_dec_b, 1),
            "after_decode_tok_s": round(tot_toks / o_dec_b, 1),
            "decode_batch_speedup": round(b_dec_b / o_dec_b, 2),
        }

    # 5. Memmap pre-tokenization + zero-copy training batch fetch benchmark
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = Path(tmpdir) / "train_corpus.bin"
        docs = [CORPUS["medium_en"], CORPUS["medium_tr"], CORPUS["code_python"], CORPUS["multilingual"]] * 128
        t_write0 = time.perf_counter()
        meta = opt.pretokenize_to_memmap(docs, bin_path, append_eos=True)
        write_s = time.perf_counter() - t_write0

        mm_ds = MemmapTokenDataset(bin_path, sequence_length=512)
        rng = np.random.default_rng(1234)
        sample_med_s = _bench(lambda: mm_ds.sample_batch(4, rng=rng, pin_memory=False), 200)
        toks_per_fetch = 4 * 512
        mm_tok_s = round(toks_per_fetch / sample_med_s, 1)

        # Verify parity of first doc stored in memmap
        first_expected = base.encode(docs[0]) + [base.eos_token_id]
        assert mm_ds._mm[: len(first_expected)].tolist() == first_expected

    # 6. Training bottleneck % analysis against RTX 4060 training speeds
    train_throughputs = {
        "moe_1b_a100m": 12421.7,
        "moe_500m_a50m": 29371.2,
        "moe_220m_a22m": 41349.0,
    }
    online_before_tok_s = batch_results["batch_32"]["before_encode_tok_s"]
    online_after_tok_s = batch_results["batch_256"]["after_encode_np_tok_s"]
    bottleneck = {}
    for mname, train_tok_s in train_throughputs.items():
        bottleneck[mname] = {
            "train_tok_s": train_tok_s,
            "before_online_batch32_pct": round(100.0 * train_tok_s / online_before_tok_s, 3),
            "after_online_batch256_pct": round(100.0 * train_tok_s / online_after_tok_s, 3),
            "after_memmap_step_pct": round(100.0 * train_tok_s / mm_tok_s, 4),
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parity_verified": True,
        "vocab_size": opt.vocab_size,
        "single_string": single_results,
        "special_token_bypass": special_overhead_res,
        "batch": batch_results,
        "memmap_streaming": {
            "pretokenize_docs": meta["num_docs"],
            "pretokenize_tokens": meta["num_tokens"],
            "pretokenize_wall_s": round(write_s, 4),
            "pretokenize_tok_s": round(meta["num_tokens"] / write_s, 1),
            "sample_batch_4x512_ms": round(sample_med_s * 1e3, 4),
            "sample_batch_tok_s": mm_tok_s,
        },
        "training_bottleneck_pct": bottleneck,
    }

    out_path = ROOT / "benchmarks" / "tokenizer_benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved -> {out_path}")
    print(json.dumps({"batch": batch_results, "memmap": report["memmap_streaming"], "bottleneck_pct": bottleneck}, indent=2))

    base.close()
    opt.close()


if __name__ == "__main__":
    main()
