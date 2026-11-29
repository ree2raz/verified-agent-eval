#!/usr/bin/env python3
"""Cheap, correct re-evaluation of the flywheel adapters.

The first flywheel run evaluated adapters through the harness' stock `LLMAgentAdapter`,
whose prompt shape does NOT match the prompt the adapters were trained on (no tool
whitelist line, no explicit JSON schema), so its numbers were a prompt artifact rather
than a model result. This script evaluates the SAME saved adapters with the exact
training-time prompt contract, for ~$0.40 instead of re-running training.

Usage:
    modal run ~/modal-sprint/b2b_kit/eval_adapters.py --trials 4
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import modal

LAB_DIR = Path.home() / "finval/fin_agent_eval_lab"
BASE_DIR = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE_DIR / "b2b_kit"))

app = modal.App("fde-eval-adapters")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE_DIR / "b2b_kit/contract.py"), remote_path="/root/contract.py")
    .add_local_dir(str(LAB_DIR / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB_DIR / "evals"), remote_path="/root/evals")
)

BASE_MODEL = "Qwen/Qwen3-4B"
L40S_RATE = 2.24 / 3600


@app.function(image=IMAGE, gpu="L40S", timeout=3600, volumes={"/vol": vol})
def evaluate(trials: int = 4) -> dict:
    import re
    import time

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from contract import DECISION_SCHEMA, INSTRUCTION
    from evals import voice_eval_engine as engine
    from evals.corpus import PERSONA_MATRIX
    from voice_harness.llm_agent import parse_decision
    from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
    from voice_harness.sqlite_backend import build_backend

    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=4096,
        gpu_memory_utilization=0.85, enable_prefix_caching=True,
        enable_lora=True, max_lora_rank=16, max_loras=1,
    )
    tok = llm.get_tokenizer()

    def make_params():
        schema = json.dumps(DECISION_SCHEMA)
        kw = dict(temperature=0.2, top_p=0.95, max_tokens=192)
        try:
            from vllm.sampling_params import StructuredOutputsParams
            return SamplingParams(**kw, structured_outputs=StructuredOutputsParams(json=schema))
        except Exception:
            pass
        try:
            return SamplingParams(**kw, guided_json=DECISION_SCHEMA)
        except Exception:
            return SamplingParams(**kw)

    sp = make_params()

    class ContractAdapter:
        """Builds the exact training-time prompt contract."""

        def __init__(self, lora: LoRARequest | None) -> None:
            self.lora = lora
            self.parse_failures = 0

        def decide(self, *, system: str, messages: list[dict[str, Any]],
                   tools: list[dict[str, Any]]) -> Any:
            names = sorted({str(t.get("name")) for t in tools if isinstance(t, dict)})
            convo = [
                f"{str(m.get('role', 'user')).upper()}: {m.get('content', '')}"
                for m in messages
            ]
            prompt = (
                f"{system}\n"
                f"ACTIVE TOOL WHITELIST (use only these): {json.dumps(names)}\n\n"
                f"CONVERSATION:\n" + "\n".join(convo)
                + f"\n\n{INSTRUCTION}\n\nASSISTANT JSON:"
            )
            chat = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            raw = llm.generate([chat], sp, lora_request=self.lora, use_tqdm=False)[0].outputs[0].text
            d, ok = parse_decision(raw, tool_names=set(names))
            if not ok:
                self.parse_failures += 1
            return d

    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]

    def run_one(label: str, adapter_dir: str | None, lora_id: int) -> dict:
        """A LoRA dir is only loadable when adapter_config.json exists (peft format)."""
        usable = bool(adapter_dir) and (Path(str(adapter_dir)) / "adapter_config.json").exists()
        req = LoRARequest(label, lora_id, str(adapter_dir)) if usable else None
        t0 = time.perf_counter()
        passed = total = parse_fails = 0
        by_scen: dict[tuple[str, str], list[bool]] = {}
        for v, p in scenarios:
            for tr in range(trials):
                ad = ContractAdapter(req)
                runner = VoiceAgentRunner(
                    vertical=v, adapter=ad, backend=build_backend(v),
                    installed_skills=("dob_entity_mmddyyyy", "turn_memory_ack"),
                    ground_after_tool=True,
                    episode_id=f"{label}__{v}__{p}__t{tr}", scenario=p,
                )
                g = engine.grade_episode(runner.run(CallerSimulator(PERSONAS[p])))
                total += 1
                parse_fails += ad.parse_failures
                passed += int(g.passed)
                by_scen.setdefault((v, p), []).append(g.passed)
        el = time.perf_counter() - t0
        return {
            "adapter": label,
            "adapter_found": req is not None,
            "episodes": total,
            "passed": passed,
            "pass_at_1": round(passed / max(total, 1), 4),
            "pass_at_k": round(sum(1 for x in by_scen.values() if any(x)) / max(len(by_scen), 1), 4),
            "pass_pow_k": round(sum(1 for x in by_scen.values() if all(x)) / max(len(by_scen), 1), 4),
            "parse_failures": parse_fails,
            "eval_s": round(el, 1),
            "usd_per_1k_verified": round((el * L40S_RATE / passed) * 1000, 3) if passed else None,
        }

    # only evaluate a stage if its adapter really exists; never silently substitute base
    plan: list[tuple[str, str | None, int]] = [("base", None, 1)]
    for label, path, lid in (
        ("sft", "/vol/adapters/flywheel/sft", 2),
        ("sft_dpo", "/vol/adapters/flywheel/dpo", 3),
        ("sft_dpo_grpo", "/vol/adapters/flywheel/grpo", 4),
    ):
        if (Path(path) / "adapter_config.json").exists():
            plan.append((label, path, lid))
        else:
            print(f"[skip] {label}: no adapter_config.json at {path}", flush=True)

    out = {
        "prompt_contract": "training-time (system + tool whitelist + conversation + INSTRUCTION + ASSISTANT JSON)",
        "gpu": "L40S",
        "trials": trials,
        "stages_evaluated": [p[0] for p in plan],
        "results": {label: run_one(label, path, lid) for label, path, lid in plan},
    }
    return out


@app.local_entrypoint()
def main(trials: int = 4) -> None:
    rep = evaluate.remote(trials=trials)
    out = BASE_DIR / "outputs/flywheel_eval_corrected.json"
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    print(f"Saved -> {out}")
