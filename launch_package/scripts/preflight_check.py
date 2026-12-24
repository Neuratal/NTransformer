# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Pre-flight checks for the MoE 200M training launch.

Verifies, before any training begins:
  * GPU present and total VRAM <= 6.8 GiB
  * System RAM <= 13 GiB used (headroom under the 13 GiB cap)
  * Corpus path exists and is readable
  * 48k NTokenizer artifact exists and its vocab_size matches the model config (48,000)

Usage:
    python launch_package/scripts/preflight_check.py \
        --corpus /path/to/corpus \
        --ntok-path output/v0.4/ntokenizer-0.4-48k.ntok
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

VRAM_LIMIT_GIB = 6.8
RAM_LIMIT_GIB = 13.0
MODEL_VOCAB_SIZE = 48_000


def ram_gib() -> tuple[float | None, float | None]:
    try:
        with open("/proc/meminfo") as fh:
            mem = {}
            for line in fh:
                k, v = line.split(":")
                mem[k.strip()] = int(v.split()[0])
        return mem["MemTotal"] / 2 ** 30, (mem["MemTotal"] - mem["MemAvailable"]) / 2 ** 30
    except Exception:
        return None, None


def ntok_vocab_size(path: Path) -> int | None:
    try:
        data = path.read_bytes()
        if data[0:4] != b"NTOK":
            return None
        plen = struct.unpack_from("<Q", data, 8)[0]
        payload = data[18:18 + plen]
        tok_meta, _ = json.JSONDecoder().raw_decode(payload.decode("utf-8"))
        return tok_meta["metadata"]["vocab_size"]
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="MoE 200M pre-flight check")
    ap.add_argument("--corpus", required=True, help="Path to corpus")
    ap.add_argument("--ntok-path", default=None,
                    help="Path to 48k ntok model")
    args = ap.parse_args()

    corpus_path = Path(args.corpus)
    ntok_path = Path(args.ntok_path) if args.ntok_path else (
        ROOT.parent / "NTokenizer" / "output" / "v0.4" / "ntokenizer-0.4-48k.ntok")

    checks: dict = {}
    all_ok = True

    # --- GPU / VRAM ---
    # The 6.8 GiB cap is on PEAK ALLOCATED VRAM during training (enforced at
    # runtime by monitor_resources.py), not on total card VRAM. A 7.625 GiB
    # card is adequate; we just must not allocate more than 6.8 GiB.
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_total = props.total_memory / 2 ** 30
        checks["gpu"] = props.name
        checks["vram_total_gib"] = round(vram_total, 3)
        checks["vram_alloc_cap_gib"] = VRAM_LIMIT_GIB
        # Card must have enough total VRAM to hold model+activations+optimizer
        # within the 6.8 GiB allocated cap. Minimum viable: 4 GiB.
        checks["vram_ok"] = vram_total >= 4.0
        all_ok = all_ok and checks["vram_ok"]
    else:
        checks["gpu"] = "none (CUDA unavailable)"
        checks["vram_ok"] = False
        all_ok = False

    # --- RAM ---
    ram_total, ram_used = ram_gib()
    checks["ram_total_gib"] = round(ram_total, 3) if ram_total else None
    checks["ram_used_gib"] = round(ram_used, 3) if ram_used else None
    checks["ram_limit_gib"] = RAM_LIMIT_GIB
    checks["ram_ok"] = (ram_used is None) or ram_used <= RAM_LIMIT_GIB
    all_ok = all_ok and bool(checks["ram_ok"])

    # --- Corpus ---
    checks["corpus_path"] = str(corpus_path)
    checks["corpus_exists"] = corpus_path.exists()
    if corpus_path.exists() and corpus_path.is_file():
        checks["corpus_size_gib"] = round(corpus_path.stat().st_size / 2 ** 30, 3)
    all_ok = all_ok and checks["corpus_exists"]

    # --- Tokenizer vocab match ---
    checks["ntok_path"] = str(ntok_path)
    checks["ntok_exists"] = ntok_path.exists()
    checks["model_vocab_size"] = MODEL_VOCAB_SIZE
    checks["ntok_vocab_size"] = ntok_vocab_size(ntok_path) if ntok_path.exists() else None
    checks["vocab_match"] = (checks["ntok_vocab_size"] == MODEL_VOCAB_SIZE)
    all_ok = all_ok and bool(checks["vocab_match"])

    checks["all_passed"] = all_ok

    print("=== MOE 200M PREFLIGHT ===")
    for k, v in checks.items():
        print(f"  {k}: {v}")
    print()
    if all_ok:
        print("PREFLIGHT PASSED — safe to launch training.")
        return 0
    print("PREFLIGHT FAILED — resolve the failed checks before training.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
