# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""MoE 200M training launch script.

Trains the verified Phase-2 MoE 200M config (E=16, top-2, ~190M total /
~36M active with the 48k vocab NTokenizer) for the C2 English support bot.

Protocol (Phase-2 verified, RTX 4060 Laptop):
    B=8, ga=1, ckpt=False, BF16, adamw_int8, T=512, cosine scheduler + warmup
    Target: 9.16B tokens (45 tok/param), ~16.8 h wall, hard cap 16.5 h

Usage:
    python launch_package/scripts/train_moe200m.py \
        --corpus /path/to/corpus.bin \
        --out-dir checkpoints/moe200m \
        --steps 40000

The corpus can be a .bin memmap (pretokenized with OptimizedNTokenizer) or a
directory of plain-text/.jsonl files. While the Phase-3 corpus download
completes, run against available corpus chunks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "NTokenizer" / "python"))

import torch

from neuratal import NeuratalConfig, NeuratalModel
from neuratal.training.data import TokenDataset, MemmapTokenDataset
from neuratal.training.engine import TrainConfig, train
from neuratal.training.optim import build_optimizer

# MoE 200M config (authoritative NeuratalConfig)
from moe200m_config import MOE200M_CONFIG

VRAM_LIMIT_GIB = 6.8
RAM_LIMIT_GIB = 13.0


def preflight(corpus_path: Path, ntok_path: Path) -> dict:
    """Preflight checks: VRAM/RAM caps, vocab match, corpus existence."""
    checks = {}
    ok = True

    # GPU / VRAM
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_total_gib = props.total_memory / 2 ** 30
        checks["gpu"] = props.name
        checks["vram_total_gib"] = round(vram_total_gib, 3)
        checks["vram_limit_gib"] = VRAM_LIMIT_GIB
        checks["vram_ok"] = vram_total_gib <= VRAM_LIMIT_GIB
        ok = ok and checks["vram_ok"]
    else:
        checks["gpu"] = "none"
        checks["vram_ok"] = False
        ok = False

    # RAM
    try:
        with open("/proc/meminfo") as fh:
            mem = {}
            for line in fh:
                k, v = line.split(":")
                mem[k.strip()] = int(v.split()[0])
        ram_total_gib = mem["MemTotal"] / 2 ** 30
        ram_used_gib = (mem["MemTotal"] - mem["MemAvailable"]) / 2 ** 30
        checks["ram_total_gib"] = round(ram_total_gib, 3)
        checks["ram_used_gib"] = round(ram_used_gib, 3)
        checks["ram_limit_gib"] = RAM_LIMIT_GIB
        checks["ram_ok"] = ram_used_gib <= RAM_LIMIT_GIB
        ok = ok and checks["ram_ok"]
    except Exception as exc:  # noqa: BLE001
        checks["ram_error"] = str(exc)
        checks["ram_ok"] = None

    # Corpus exists
    checks["corpus_path"] = str(corpus_path)
    checks["corpus_exists"] = corpus_path.exists()
    ok = ok and checks["corpus_exists"]

    # Tokenizer vocab match
    checks["ntok_path"] = str(ntok_path)
    checks["ntok_exists"] = ntok_path.exists()
    model_vocab = MOE200M_CONFIG.vocab_size
    checks["model_vocab_size"] = model_vocab
    ntok_vocab = None
    if ntok_path.exists():
        import struct
        data = ntok_path.read_bytes()
        plen = struct.unpack_from("<Q", data, 8)[0]
        payload = data[18:18 + plen]
        tok_meta, _ = json.JSONDecoder().raw_decode(payload.decode("utf-8"))
        ntok_vocab = tok_meta["metadata"]["vocab_size"]
    checks["ntok_vocab_size"] = ntok_vocab
    checks["vocab_match"] = (ntok_vocab == model_vocab)
    ok = ok and checks["vocab_match"]

    checks["all_passed"] = ok
    return checks


def build_corpus_dataset(corpus_path: Path, seq_len: int):
    """Build a TokenDataset from a corpus path.

    Accepts:
      - a .bin memmap (pretokenized) -> MemmapTokenDataset
      - a directory of .txt/.jsonl files -> TokenDataset over concatenated text
      - a single .txt/.jsonl file -> TokenDataset
    """
    corpus_path = Path(corpus_path)
    if corpus_path.is_file() and corpus_path.suffix == ".bin":
        # Pretokenized memmap
        return MemmapTokenDataset(corpus_path, seq_len)
    # Plain text / JSONL: concatenate into a token stream via the NTokenizer
    # adapter (streaming, chunked to bound memory). This path is slower but
    # works while the pretokenized corpus is being prepared.
    from neuratal.integration.adapter import NTokenizerAdapter
    from neuratal.integration.tokenizer_optimized import OptimizedNTokenizer

    tok = OptimizedNTokenizer(Path(os.environ.get(
        "NTOKENIZER_PATH", ROOT.parent / "NTokenizer" / "output" / "v0.4" / "ntokenizer-0.4-48k.ntok")))

    texts = []
    if corpus_path.is_dir():
        for f in sorted(corpus_path.iterdir()):
            if f.suffix in (".txt", ".jsonl"):
                texts.append(f.read_text(encoding="utf-8", errors="ignore"))
    elif corpus_path.is_file():
        texts.append(corpus_path.read_text(encoding="utf-8", errors="ignore"))

    if not texts:
        raise ValueError(f"No readable text found at {corpus_path}")

    # Concatenate and tokenize in chunks
    all_ids = []
    for t in texts:
        ids = tok.encode(t)
        all_ids.extend(ids)
    ids_tensor = torch.tensor(all_ids, dtype=torch.int32)
    del tok

    return TokenDataset(ids_tensor, seq_len)


def main() -> None:
    ap = argparse.ArgumentParser(description="MoE 200M training launch")
    ap.add_argument("--corpus", required=True, help="Path to corpus (.bin memmap, .txt, .jsonl, or directory)")
    ap.add_argument("--out-dir", required=True, help="Checkpoint / history output directory")
    ap.add_argument("--steps", type=int, default=40000, help="Maximum training steps")
    ap.add_argument("--device", default="cuda", help="cuda | cpu")
    ap.add_argument("--resume-from", default=None, help="Checkpoint dir to resume from")
    ap.add_argument("--ntok-path", default=None,
                    help="Path to 48k ntok model (default: NTokenizer/output/v0.4/ntokenizer-0.4-48k.ntok)")
    args = ap.parse_args()

    corpus_path = Path(args.corpus)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ntok_path = Path(args.ntok_path) if args.ntok_path else (
        ROOT.parent / "NTokenizer" / "output" / "v0.4" / "ntokenizer-0.4-48k.ntok")

    # ------------------------------------------------------------------
    # 1. Preflight
    # ------------------------------------------------------------------
    checks = preflight(corpus_path, ntok_path)
    print("=== PREFLIGHT ===")
    for k, v in checks.items():
        print(f"  {k}: {v}")
    if not checks["all_passed"]:
        print("PREFLIGHT FAILED — aborting training.", flush=True)
        sys.exit(1)
    print("Preflight passed.", flush=True)

    # ------------------------------------------------------------------
    # 2. Model + optimizer
    # ------------------------------------------------------------------
    cfg = MOE200M_CONFIG
    torch.manual_seed(1234)
    model = NeuratalModel(cfg).to(device=args.device, dtype=torch.bfloat16)
    opt = build_optimizer(model, name="adamw_int8",
                          learning_rate=3e-4, weight_decay=0.1)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params/1e6:.1f}M total params", flush=True)

    # ------------------------------------------------------------------
    # 3. Dataset
    # ------------------------------------------------------------------
    print(f"Building dataset from {corpus_path} ...", flush=True)
    t0 = time.time()
    full_ds = build_corpus_dataset(corpus_path, seq_len=512)
    n_sequences = len(full_ds)
    print(f"Dataset: {n_sequences} sequences (built in {time.time()-t0:.1f}s)", flush=True)

    # 95/5 train/val split, capped val for speed
    from neuratal.training.data import train_validation_split
    train_ds, val_ds = train_validation_split(full_ds, val_fraction=0.05)
    val_ds = TokenDataset(val_ds.data[: 64 * 512 + 1], 512) if hasattr(val_ds, "data") else val_ds

    # ------------------------------------------------------------------
    # 4. Train config
    # ------------------------------------------------------------------
    tcfg = TrainConfig(
        batch_size=8,
        sequence_length=512,
        learning_rate=3e-4,
        min_lr_ratio=0.1,
        warmup_steps=max(4, args.steps // 10),
        weight_decay=0.1,
        grad_clip_norm=1.0,
        gradient_accumulation_steps=1,
        optimizer="adamw_int8",
        precision="bfloat16",
        allow_tf32=True,
        eval_every_steps=100,
        log_every_steps=10,
        checkpoint_every_steps=500,
        save_final_checkpoint=True,
        max_steps=args.steps,
        out_dir=str(out_dir),
        seed=1234,
        device=args.device,
    )

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    print("Starting training...", flush=True)
    t_start = time.perf_counter()
    model, history = train(model, train_ds, val_ds, tcfg,
                           max_steps=args.steps, resume_from=args.resume_from)
    wall_h = (time.perf_counter() - t_start) / 3600.0
    print(f"Training complete: {wall_h:.2f} h wall", flush=True)

    # Save training summary
    summary = {
        "experiment": "moe200m_phase4",
        "model": "moe200m",
        "total_params": int(n_params),
        "vocab_size": cfg.vocab_size,
        "steps": args.steps,
        "wall_h": round(wall_h, 2),
        "hard_cap_h": 16.5,
        "within_cap": wall_h <= 16.5,
        "out_dir": str(out_dir),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Summary written to {out_dir / 'training_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
