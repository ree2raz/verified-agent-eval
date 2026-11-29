#!/usr/bin/env python3
"""Discover active Modal Dedicated Endpoints via --json and save to endpoints.json."""

import json
import os
import subprocess
from pathlib import Path

BASE_DIR = Path.home() / "modal-sprint"
MODAL_ENV = Path.home() / ".config/finval/modal.env"
ENDPOINTS = [
    "inkling-2-small",
    "qwen38-flash-next",
    "deepseek-v41-flash",
    "glm53-flash",
]


def load_env_file(path: Path) -> dict[str, str]:
    env = os.environ.copy()
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def main() -> None:
    env = load_env_file(MODAL_ENV)
    results: dict[str, dict[str, object]] = {}
    for name in ENDPOINTS:
        proc = subprocess.run(
            ["modal", "endpoint", "info", name, "--json"],
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            results[name] = {"status": "missing", "error": proc.stderr.strip()}
            continue
        info = json.loads(proc.stdout)
        results[name] = {
            "endpoint_id": info.get("endpoint_id"),
            "status": info.get("status"),
            "model_name": info.get("model_name"),
            "repo_id": info.get("repo_id"),
            "url": info.get("service_url"),
            "app_id": info.get("app_id"),
        }
        print(
            f"{name:20s} | status={str(info.get('status')):14s} | "
            f"model={str(info.get('repo_id')):42s} | url={info.get('service_url') or 'pending'}"
        )

    out_path = BASE_DIR / "endpoints.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved endpoint metadata to {out_path}")


if __name__ == "__main__":
    main()
