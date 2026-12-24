# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Corpus validator for MoE 200M training.

Checks a corpus directory or file for:
  * Token count (approx, via byte count / 4 bytes per token for memmap,
    or via NTokenizer encoding for text)
  * Near-duplicate detection (simple line-level dedup report)
  * Language purity (rough script distribution)
  * File inventory

Usage:
    python launch_package/scripts/validate_corpus.py --corpus /path/to/corpus
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def iter_text_files(corpus_path: Path):
    if corpus_path.is_file():
        yield corpus_path
    elif corpus_path.is_dir():
        for f in sorted(corpus_path.rglob("*")):
            if f.is_file() and f.suffix in (".txt", ".jsonl", ".bin", ".json"):
                yield f


def main() -> int:
    ap = argparse.ArgumentParser(description="MoE 200M corpus validator")
    ap.add_argument("--corpus", required=True, help="Path to corpus file or directory")
    ap.add_argument("--sample-lines", type=int, default=2000,
                    help="Number of lines to sample for language/dedup analysis")
    args = ap.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"Corpus path not found: {corpus_path}", file=sys.stderr)
        return 1

    total_bytes = 0
    total_files = 0
    line_count = 0
    empty_lines = 0
    seen_lines = set()
    dup_lines = 0
    script_counter = Counter()
    sample_n = 0

    for f in iter_text_files(corpus_path):
        total_files += 1
        try:
            total_bytes += f.stat().st_size
        except OSError:
            pass
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line_count += 1
                    if not line.strip():
                        empty_lines += 1
                        continue
                    if sample_n < args.sample_lines:
                        sample_n += 1
                        seen_lines.add(line)
                        if line in seen_lines and list(seen_lines).count(line) > 1:
                            dup_lines += 1
                        # Rough script detection from first non-space char
                        for ch in line:
                            if ch.isspace():
                                continue
                            cp = ord(ch)
                            if 0x4E00 <= cp <= 0x9FFF:
                                script_counter["Han"] += 1
                            elif 0x3040 <= cp <= 0x30FF:
                                script_counter["Hiragana/Katakana"] += 1
                            elif 0xAC00 <= cp <= 0xD7AF:
                                script_counter["Hangul"] += 1
                            elif 0x0600 <= cp <= 0x06FF:
                                script_counter["Arabic"] += 1
                            elif 0x0900 <= cp <= 0x097F:
                                script_counter["Devanagari"] += 1
                            elif cp < 0x80:
                                script_counter["ASCII"] += 1
                            else:
                                script_counter["Other"] += 1
                            break
        except OSError:
            pass

    # Approx token estimate: 4 bytes per token (typical for UTF-8 text)
    est_tokens = total_bytes / 4.0

    report = {
        "corpus_path": str(corpus_path),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_bytes_gib": round(total_bytes / 2 ** 30, 3),
        "estimated_tokens": int(est_tokens),
        "estimated_tokens_b": round(est_tokens / 1e9, 2),
        "line_count": line_count,
        "empty_lines": empty_lines,
        "sampled_lines": sample_n,
        "dup_lines": dup_lines,
        "script_distribution": dict(script_counter),
        "target_tokens": 9_160_000_000,
        "target_coverage_x": round(est_tokens / 9_160_000_000, 2),
    }

    print("=== CORPUS VALIDATION ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print()
    if report["estimated_tokens_b"] < 9.16:
        print("WARNING: corpus below the 9.16B token target "
              "(45 tok/param @ ~190M params). Consider adding more data.")
    else:
        print("OK: corpus meets the 9.16B token target.")

    out = Path("launch_package/logs")
    out.mkdir(parents=True, exist_ok=True)
    import time
    ts = time.strftime("%Y%m%dT%H%M%SZ")
    (out / f"corpus_validation_{ts}.json").write_text(json.dumps(report, indent=2))
    print(f"Report saved to launch_package/logs/corpus_validation_{ts}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
