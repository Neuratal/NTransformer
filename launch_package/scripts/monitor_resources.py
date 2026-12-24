# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Resource monitor for MoE 200M training.

Samples GPU VRAM / utilization / power and system RAM at an interval, and
pushes alerts to ntfy when limits are approached. Runs as a background thread
alongside training (or standalone to sample an idle machine).

Usage:
    python launch_package/scripts/monitor_resources.py --interval 5 --duration 3600
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

VRAM_LIMIT_GIB = 6.8
RAM_LIMIT_GIB = 13.0
NTFY_CHANNEL = "https://ntfy.sh/neuratal-uwfijb46hchy"


class GPUSampler:
    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples = []
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            sample = {"t": time.time()}
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used,memory.total",
                     "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=1.0, text=True).strip()
                if out:
                    util, power, mem_used, mem_total = out.splitlines()[0].split(",")
                    sample["gpu_util"] = int(util.strip())
                    sample["power_w"] = float(power.strip())
                    sample["vram_used_gib"] = round(float(mem_used.strip()) / 1024.0, 3)
                    sample["vram_total_gib"] = round(float(mem_total.strip()) / 1024.0, 3)
            except Exception:
                pass
            try:
                with open("/proc/meminfo") as fh:
                    mem = {}
                    for line in fh:
                        k, v = line.split(":")
                        mem[k.strip()] = int(v.split()[0])
                sample["ram_used_gib"] = round((mem["MemTotal"] - mem["MemAvailable"]) / 2 ** 30, 3)
                sample["ram_total_gib"] = round(mem["MemTotal"] / 2 ** 30, 3)
            except Exception:
                pass
            self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def latest(self):
        return self.samples[-1] if self.samples else None


def ntfy_alert(title: str, message: str, priority: str = "high") -> None:
    try:
        import urllib.request
        data = message.encode("utf-8")
        req = urllib.request.Request(
            NTFY_CHANNEL, data=data,
            headers={"Title": title, "Priority": priority})
        with urllib.request.urlopen(req, timeout=5) as _:
            pass
    except Exception:  # noqa: BLE001
        pass  # ntfy is best-effort; never fail training over it


def main() -> int:
    ap = argparse.ArgumentParser(description="MoE 200M resource monitor")
    ap.add_argument("--interval", type=float, default=1.0, help="Sample interval seconds")
    ap.add_argument("--duration", type=float, default=None,
                    help="Stop after N seconds (default: run until interrupted)")
    ap.add_argument("--ntfy-alert/--no-ntfy-alert", default=True,
                    help="Push ntfy alerts on limit breach (default: on)")
    args = ap.parse_args()

    sampler = GPUSampler(interval_s=args.interval)
    sampler.start()
    print("=== MoE 200M Resource Monitor ===")
    print(f"Interval: {args.interval}s | VRAM cap: {VRAM_LIMIT_GIB} GiB | RAM cap: {RAM_LIMIT_GIB} GiB")
    print("Press Ctrl-C to stop.", flush=True)

    t0 = time.time()
    try:
        while True:
            time.sleep(args.interval)
            s = sampler.latest()
            if not s:
                continue
            line = (f"t={time.time()-t0:7.1f}s  "
                    f"VRAM={s.get('vram_used_gib',0):.2f}/{s.get('vram_total_gib',0):.2f} GiB  "
                    f"GPU={s.get('gpu_util','-')}%  Power={s.get('power_w','-')}W  "
                    f"RAM={s.get('ram_used_gib',0):.2f}/{s.get('ram_total_gib',0):.2f} GiB")
            print(line, flush=True)

            breaches = []
            vram = s.get("vram_used_gib")
            vram_total = s.get("vram_total_gib")
            if vram is not None and vram_total is not None and vram / vram_total > 0.90:
                breaches.append(f"VRAM near cap: {vram:.2f}/{vram_total:.2f} GiB")
            ram = s.get("ram_used_gib")
            ram_total = s.get("ram_total_gib")
            if ram is not None and ram_total is not None and ram / ram_total > 0.90:
                breaches.append(f"RAM near cap: {ram:.2f}/{ram_total:.2f} GiB")
            if breaches and args.ntfy_alert:
                ntfy_alert("MoE 200M resource alert", "; ".join(breaches), priority="high")

            if args.duration is not None and (time.time() - t0) >= args.duration:
                break
    except KeyboardInterrupt:
        print("\nMonitor stopped by user.", flush=True)
    finally:
        sampler.stop()

    # Save samples
    out = Path("launch_package/logs")
    out.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%SZ")
    (out / f"monitor_{ts}.json").write_text(json.dumps(sampler.samples, indent=2))
    print(f"Samples saved to launch_package/logs/monitor_{ts}.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
