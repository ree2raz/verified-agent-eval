#!/usr/bin/env python3
"""Scale the verified corpus: bring up the two workhorse Dedicated Endpoints, run more trials,
append to the SAME episodes file (resumable + deduped by trial index), then stop.

This is the cheapest credit->asset converter we have: ~$1 per ~3,000 graded episodes because
it is embarrassingly parallel and every row is deterministically verified.

Usage:
    python3 ~/modal-sprint/b2b_kit/scale_corpus.py --trials 200
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path.home() / "modal-sprint"
ENV_FILE = Path.home() / ".config/finval/modal.env"
OUT = BASE / "outputs/finval_frontier_episodes.jsonl"

WORKHORSES = [
    ("qwen38-flash-next", "Qwen/Qwen3.8-Flash-Next-FP8"),
    ("inkling-2-small", "thinkingmachines/inkling-2-small"),
]


def env() -> dict:
    # NOTE: must include ~/.local/bin or `modal` isn't resolvable inside subprocesses.
    # This bug silently killed a full scale-up run (FileNotFoundError: 'modal').
    e = {
        "PATH": f"{Path.home()}/.local/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(Path.home()),
    }
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            e[k.strip()] = v.strip().strip('"').strip("'")
    return e


def preflight(e: dict) -> None:
    import shutil as _sh

    if not _sh.which("modal", path=e["PATH"]):
        raise SystemExit(f"preflight failed: `modal` not found on PATH={e['PATH']}")
    p = subprocess.run(["modal", "endpoint", "list"], env=e, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"preflight failed: modal CLI unusable ({p.stderr[:200]})")
    print("[scale] preflight ok: modal CLI reachable", flush=True)


def count_episodes() -> int:
    if not OUT.exists():
        return 0
    return sum(1 for l in OUT.read_text().splitlines() if l.strip())


def wait_live(name: str, e: dict, max_s: int = 1500) -> bool:
    t0 = time.time()
    while time.time() - t0 < max_s:
        p = subprocess.run(["modal", "endpoint", "info", name, "--json"], env=e, capture_output=True, text=True)
        if p.returncode == 0:
            try:
                info = json.loads(p.stdout)
            except Exception:
                info = {}
            if info.get("status") == "live" and info.get("service_url"):
                print(f"  {name} live in {time.time()-t0:.0f}s", flush=True)
                return True
        time.sleep(15)
    print(f"  {name} did NOT go live in {max_s}s", flush=True)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--endpoints", nargs="*", default=[n for n, _ in WORKHORSES])
    args = ap.parse_args()
    e = env()
    preflight(e)

    before = count_episodes()
    print(f"[scale] starting from {before:,} episodes; target k={args.trials}", flush=True)

    created = []
    try:
        # strictly ONE endpoint at a time: each workhorse is a multi-GPU replica
        # (qwen38-flash-next is B200:4), so provisioning both at once can trip the
        # 10-GPU Starter concurrency cap.
        for name, model in WORKHORSES:
            if name not in args.endpoints:
                continue
            print(f"[scale] creating {name}", flush=True)
            subprocess.run(["modal", "endpoint", "create", "--name", name, "--model", model,
                            "--min-containers", "0", "--max-containers", "1",
                            "--scaledown-window", "120"], env=e, check=False)
            created.append(name)
            if not wait_live(name, e):
                print(f"[scale] skipping {name} (never went live)", flush=True)
                subprocess.run(["modal", "endpoint", "stop", name, "-y"], env=e, check=False)
                continue

            subprocess.run(["python3", str(BASE / "discover.py")], env=e, check=False)
            print(f"[scale] running {name} at k={args.trials}", flush=True)
            subprocess.run(
                ["python3", "-u", str(BASE / "run_finval_frontier.py"),
                 "--endpoints", name,
                 "--trials", str(args.trials),
                 "--workers", "32",
                 "--thinking", "on",
                 "--temperature", "0.6",
                 "--max-tokens", "4096",
                 "--timeout", "180",
                 "--output", str(OUT)],
                env=e, check=False,
            )
            print(f"[scale] {name} done; corpus now {count_episodes():,} episodes", flush=True)
            subprocess.run(["modal", "endpoint", "stop", name, "-y"], env=e, check=False)
    finally:
        for name in created:
            print(f"[scale] stopping {name}", flush=True)
            subprocess.run(["modal", "endpoint", "stop", name, "-y"], env=e, check=False)
        subprocess.run(["python3", str(BASE / "analyze_frontier.py")], env=e, check=False)
        after = count_episodes()
        print(f"[scale] DONE: {before:,} -> {after:,} episodes (+{after-before:,})", flush=True)


if __name__ == "__main__":
    main()
