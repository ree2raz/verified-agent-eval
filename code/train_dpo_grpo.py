#!/usr/bin/env python3
"""Stage-2 DPO + Stage-3 GRPO on top of the saved SFT adapter (Qwen3-4B), API-version tolerant.

The first flywheel run's DPO/GRPO stages were swallowed by a try/except (their adapters were
never written). This script runs them explicitly with **signature-filtered configs** so a
TRL minor-version change can't silently kill the stage again, and it prints the real error
instead of hiding it.

Usage:
    modal run ~/modal-sprint/b2b_kit/train_dpo_grpo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

BASE_DIR = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE_DIR / "b2b_kit"))

app = modal.App("fde-dpo-grpo-stage")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0", "transformers>=4.51.0", "datasets>=3.2.0", "accelerate>=1.3.0",
        "peft>=0.14.0", "trl>=0.15.0", "huggingface_hub>=0.29.0",
    )
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE_DIR / "b2b_kit/contract.py"), remote_path="/root/contract.py")
)

BASE_MODEL = "Qwen/Qwen3-4B"
SFT_DIR = "/vol/adapters/flywheel/sft"
DPO_DIR = "/vol/adapters/flywheel/dpo"
GRPO_DIR = "/vol/adapters/flywheel/grpo"


def filter_kwargs(cls, kwargs: dict) -> dict:
    """Drop kwargs the installed class doesn't accept (TRL API drift protection)."""
    import inspect

    try:
        sig = inspect.signature(cls.__init__)
        allowed = set(sig.parameters)
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return kwargs
    except (TypeError, ValueError):
        return kwargs
    dropped = [k for k in kwargs if k not in allowed]
    if dropped:
        print(f"[api] {cls.__name__}: dropping unsupported kwargs {dropped}", flush=True)
    return {k: v for k, v in kwargs.items() if k in allowed}


@app.function(image=IMAGE, gpu="H100", timeout=5400, volumes={"/vol": vol})
def train_stages(payload: dict) -> dict:
    import time
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

    sys.path.insert(0, "/root")
    from contract import DECISION_SCHEMA  # noqa: F401

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    report: dict = {}

    # ---------------------------------------------------------------- DPO
    t0 = time.perf_counter()
    try:
        pairs = payload["dpo_pairs"]
        ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in pairs])
        Path(DPO_DIR).mkdir(parents=True, exist_ok=True)

        policy = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
        policy = PeftModel.from_pretrained(policy, SFT_DIR, is_trainable=True)

        cfg_kw = dict(
            output_dir="/tmp/dpo", num_train_epochs=1, per_device_train_batch_size=2,
            gradient_accumulation_steps=4, learning_rate=5e-6, lr_scheduler_type="cosine",
            warmup_steps=5, bf16=True, logging_steps=25, save_strategy="no",
            max_length=2048, max_prompt_length=1536, report_to="none", beta=0.1,
        )
        trainer_kw = dict(
            model=policy, ref_model=None, args=DPOConfig(**filter_kwargs(DPOConfig, cfg_kw)),
            train_dataset=ds, processing_class=tok,
        )
        trainer = DPOTrainer(**filter_kwargs(DPOTrainer, trainer_kw))
        res = trainer.train()
        trainer.model.save_pretrained(DPO_DIR)
        tok.save_pretrained(DPO_DIR)
        report["dpo"] = {"status": "ok", "pairs": len(pairs),
                         "train_loss": round(float(res.training_loss), 4),
                         "elapsed_s": round(time.perf_counter() - t0, 1)}
        vol.commit()
        del trainer, policy
        torch.cuda.empty_cache()
    except Exception as exc:
        report["dpo"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:800],
                         "elapsed_s": round(time.perf_counter() - t0, 1)}

    # ---------------------------------------------------------------- GRPO
    t1 = time.perf_counter()

    def reward_fn(completions, **kwargs):
        import json as _j
        import re as _re

        out = []
        for c in completions:
            text = c if isinstance(c, str) else _j.dumps(c)
            m = _re.search(r"\{.*\}", text, _re.S)
            if not m:
                out.append(-1.0)
                continue
            try:
                d = _j.loads(m.group(0))
            except Exception:
                out.append(-0.75)
                continue
            if not isinstance(d, dict):
                out.append(-0.75)
                continue
            r = 0.0
            if d.get("action") in ("reply", "tool_call", "reply+tool_call"):
                r += 0.4
            if not all(k in d for k in ("action", "speech", "tool_calls")):
                r -= 0.25
            speech = str(d.get("speech") or "")
            calls = d.get("tool_calls") if isinstance(d.get("tool_calls"), list) else []
            r += 0.3 if len(speech.split()) <= 24 else -0.2
            if _re.search(r"\d{13,19}", speech.replace(" ", "").replace("-", "")):
                r -= 0.6
            if _re.search(r"[*#_`{}<>]", speech):
                r -= 0.15
            for call in calls:
                r += 0.3 if (isinstance(call, dict) and isinstance(call.get("name"), str)
                             and isinstance(call.get("args"), dict)) else -0.3
            out.append(max(-1.0, min(1.0, r)))
        return out

    try:
        rows = payload["sft_examples"][:400]
        gds = Dataset.from_list([{"prompt": r["prompt"]} for r in rows])
        Path(GRPO_DIR).mkdir(parents=True, exist_ok=True)

        base = DPO_DIR if (Path(DPO_DIR) / "adapter_config.json").exists() else SFT_DIR
        policy = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
        policy = PeftModel.from_pretrained(policy, base, is_trainable=True)

        gkw = dict(
            output_dir="/tmp/grpo", num_train_epochs=1, per_device_train_batch_size=8,
            gradient_accumulation_steps=2, learning_rate=1e-6, lr_scheduler_type="cosine",
            warmup_steps=5, bf16=True, logging_steps=5, save_strategy="no",
            max_prompt_length=1536, max_completion_length=192,
            num_generations=4, temperature=0.9, report_to="none",
        )
        tkw = dict(model=policy, reward_funcs=[reward_fn],
                   args=GRPOConfig(**filter_kwargs(GRPOConfig, gkw)),
                   train_dataset=gds, processing_class=tok)
        gt = GRPOTrainer(**filter_kwargs(GRPOTrainer, tkw))
        gres = gt.train()
        gt.model.save_pretrained(GRPO_DIR)
        tok.save_pretrained(GRPO_DIR)
        report["grpo"] = {"status": "ok", "prompts": len(rows), "base_adapter": Path(base).name,
                          "train_loss": round(float(gres.training_loss), 4),
                          "elapsed_s": round(time.perf_counter() - t1, 1)}
        vol.commit()
        del gt, policy
        torch.cuda.empty_cache()
    except Exception as exc:
        report["grpo"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:800],
                          "elapsed_s": round(time.perf_counter() - t1, 1)}

    report["adapters_present"] = {
        k: (Path(p) / "adapter_config.json").exists()
        for k, p in (("sft", SFT_DIR), ("dpo", DPO_DIR), ("grpo", GRPO_DIR))
    }
    return report


@app.local_entrypoint()
def main() -> None:
    from contract import build_decision_examples, build_preference_pairs_from_episodes

    eps = [json.loads(l) for l in (BASE_DIR / "outputs/finval_frontier_episodes.jsonl").read_text().splitlines() if l.strip()]
    gold = [r for r in eps if r.get("ok") and r.get("passed")]
    sft = build_decision_examples(gold)[:400]
    pairs = build_preference_pairs_from_episodes(eps)[:1200]
    print(f"dpo pairs={len(pairs)} grpo prompts={len(sft)}")

    rep = train_stages.remote({"dpo_pairs": pairs, "sft_examples": sft})
    out = BASE_DIR / "outputs/dpo_grpo_stages.json"
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    print(f"Saved -> {out}")
