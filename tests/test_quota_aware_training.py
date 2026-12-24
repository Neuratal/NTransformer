# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Tests for quota-aware auto-resuming training driver and dry-run ntfy payloads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_quota_aware as tqa


def test_quota_pause_cooldown_and_auto_resume(tmp_path):
    ckpt_dir = tmp_path / "quota_smoke"
    args = tqa.parse_args([
        "--config", "tiny_smoke",
        "--checkpoint-dir", str(ckpt_dir),
        "--max-steps", "8",
        "--quota-seconds", "0.02",
        "--cooldown-seconds", "0.05",
        "--eval-every-steps", "4",
        "--log-every-steps", "1",
        "--device", "cpu",
        "--precision", "float32",
        "--dry-run-ntfy",
    ])
    state = tqa.run_quota_aware_training(args)

    assert state["status"] == "completed"
    assert state["completed_steps"] == 8
    # tiny_smoke defaults: B=2, T=32, ga=1 -> 64 tokens/step
    assert state["tokens_seen"] == 8 * 64
    assert state["cycles_completed"] >= 2

    state_file = ckpt_dir / "quota_state.json"
    assert state_file.is_file()
    persisted = json.loads(state_file.read_text())
    assert persisted["completed_steps"] == 8
    assert sum(c["steps_this_cycle"] for c in persisted["cycles"]) == 8

    ntfy_lines = [json.loads(line) for line in (ckpt_dir / "ntfy_dry_run.jsonl").read_text().splitlines() if line.strip()]
    titles = [row["title"] for row in ntfy_lines]
    messages = [row["message"] for row in ntfy_lines]
    assert any("Eval/Cycle" in t for t in titles)
    assert any("Quota Paused" in t for t in titles)
    assert any("Quota bitti" in m for m in messages)
    assert any("val_loss=" in m and "tok/s=" in m and "peak_vram_mib=" in m and "eta=" in m for m in messages)
    assert any("Training Complete" in t for t in titles)
