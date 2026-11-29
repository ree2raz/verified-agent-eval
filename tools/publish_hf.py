#!/usr/bin/env python3
"""Publish the bundle to Hugging Face Hub.

Safety: never prints the token. Auth comes from $HF_TOKEN only.

    python3 tools/publish_hf.py --check              # whoami + repo availability, no upload
    python3 tools/publish_hf.py --go                 # upload (private by default)
    python3 tools/publish_hf.py --go --public        # upload public
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PUB = Path.home() / "modal-sprint/publish"
DATASET_NAME = "finval-agent-distillation"
MODEL_NAME = "qwen3-4b-finval-lora"


def token() -> str:
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not t:
        sys.exit("HF_TOKEN not set in environment")
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--org", default=None, help="optional org/user override")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi(token=token())
    who = api.whoami()
    user = args.org or who["name"]
    print(f"authenticated as: {who['name']}  (type={who.get('type')})")
    print(f"target namespace: {user}")

    ds_repo = f"{user}/{DATASET_NAME}"
    model_repo = f"{user}/{MODEL_NAME}"
    print(f"dataset repo: {ds_repo}")
    print(f"model repo:   {model_repo}")

    if not PUB.exists():
        sys.exit(f"bundle missing: {PUB} (run tools/publish_bundle.py first)")
    files = [p for p in PUB.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    print(f"bundle: {len(files)} files, {total/1e6:.1f} MB")
    print(f"visibility requested: {'public' if args.public else 'private'}")

    if args.check or not args.go:
        print("\n--check only; nothing uploaded.")
        return

    private = not args.public
    api.create_repo(repo_id=ds_repo, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=ds_repo,
        repo_type="dataset",
        folder_path=str(PUB),
        commit_message="FinVal agent distillation: verified trajectories, adapters, measurements",
        ignore_patterns=["*.pyc", "__pycache__/*"],
    )
    print(f"dataset uploaded -> https://huggingface.co/datasets/{ds_repo}")

    adapter = PUB / "adapters" / MODEL_NAME
    if adapter.exists() and (adapter / "adapter_config.json").exists():
        api.create_repo(repo_id=model_repo, private=private, exist_ok=True)
        api.upload_folder(
            repo_id=model_repo,
            folder_path=str(adapter),
            commit_message="Qwen3-4B LoRA distilled from verified tool-calling trajectories",
        )
        print(f"adapter uploaded -> https://huggingface.co/{model_repo}")
    else:
        print("adapter not in bundle; skipped model repo")

    summary = {
        "dataset": f"https://huggingface.co/datasets/{ds_repo}",
        "model": f"https://huggingface.co/{model_repo}" if adapter.exists() else None,
        "private": private,
        "files": len(files),
        "bytes": total,
    }
    out = Path.home() / "modal-sprint/outputs/hf_publish.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n{json.dumps(summary, indent=2)}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
