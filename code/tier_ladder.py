#!/usr/bin/env python3
"""THE TIER LADDER: does a 4B distilled specialist beat a 32B general model?

This is the question the whole portfolio has been dancing around, and our existing numbers
are NOT comparable: the 4B adapter was scored with a schema-hinted prompt while the frontier
teachers were scored with the harness' stock prompt. Any reviewer would (correctly) call that
out as an apples-to-oranges comparison.

This runs FIVE tiers through the IDENTICAL prompt contract, IDENTICAL harness, IDENTICAL
scenario set, at k=8 (136 episodes each, Wilson 95% CI):

    base Qwen3-4B  ->  4B + finval LoRA  ->  Qwen3-8B  ->  Qwen3-14B  ->  Qwen3-32B (FP8)

All on ONE H100, sequentially, offline vLLM batch (no endpoints, no cold-start tax).

Usage:
    modal run ~/modal-sprint/b2b_kit/tier_ladder.py --trials 8
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import modal

LAB = Path.home() / "finval/fin_agent_eval_lab"
BASE = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE / "b2b_kit"))

app = modal.App("fde-tier-ladder")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE / "b2b_kit/contract.py"), remote_path="/root/contract.py")
    .add_local_dir(str(LAB / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB / "evals"), remote_path="/root/evals")
)

LORA = "/vol/adapters/flywheel/sft"
H100_RATE = (0.001097 + 0.00008) * 3600  # GPU + CPU/mem overhead ≈ $4.24/hr

# (label, model_id, lora_path|None, quantization|None, gpu_mem_util)
TIERS = [
    ("t1_base_4b",        "Qwen/Qwen3-4B",  None, None,  0.60),
    ("t2_distilled_4b",   "Qwen/Qwen3-4B",  LORA, None,  0.60),
    ("t3_general_8b",     "Qwen/Qwen3-8B",  None, None,  0.80),
    ("t4_general_14b",    "Qwen/Qwen3-14B", None, None,  0.88),
    ("t5_general_32b_fp8", "Qwen/Qwen3-32B", None, "fp8", 0.92),
]


def wilson(k: int, n: int) -> list[float]:
    if not n:
        return [0.0, 0.0]
    z = 1.96
    ph = k / n
    den = 1 + z * z / n
    ctr = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)]


@app.function(image=IMAGE, gpu="H100", timeout=10800, volumes={"/vol": vol})
def ladder(trials: int = 8) -> dict:
    import time

    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from contract import DECISION_SCHEMA, INSTRUCTION
    from evals import voice_eval_engine as engine
    from evals.corpus import PERSONA_MATRIX
    from voice_harness.llm_agent import parse_decision
    from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
    from voice_harness.sqlite_backend import build_backend

    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]
    out: dict = {"trials": trials, "episodes_per_tier": trials * len(scenarios),
                 "harness": "deterministic voice_eval_engine, identical prompt contract for all tiers",
                 "gpu": "H100", "results": {}, "errors": {}}

    for label, model_id, lora_path, quant, util in TIERS:
        t0 = time.perf_counter()
        try:
            kw = dict(model=model_id, dtype="bfloat16", max_model_len=4096,
                      gpu_memory_utilization=util, enable_prefix_caching=True)
            if lora_path:
                kw.update(enable_lora=True, max_lora_rank=16, max_loras=1)
            if quant:
                kw["quantization"] = quant
            llm = LLM(**kw)
            load_s = round(time.perf_counter() - t0, 1)

            tok = llm.get_tokenizer()
            try:
                from vllm.sampling_params import StructuredOutputsParams
                sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=192,
                                    structured_outputs=StructuredOutputsParams(json=json.dumps(DECISION_SCHEMA)))
                guided = "structured_outputs"
            except Exception:
                sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=192)
                guided = "none"

            req = LoRARequest("finval", 1, lora_path) if lora_path else None

            class Adapter:
                def __init__(self) -> None:
                    self.parse_failures = 0

                def decide(self, *, system: str, messages: list[dict[str, Any]],
                           tools: list[dict[str, Any]]) -> Any:
                    names = sorted({str(t.get("name")) for t in tools})
                    convo = "\n".join(
                        f"{str(m.get('role','user')).upper()}: {m.get('content','')}" for m in messages
                    )
                    prompt = (f"{system}\nACTIVE TOOL WHITELIST (use only these): {json.dumps(names)}\n\n"
                              f"CONVERSATION:\n{convo}\n\n{INSTRUCTION}\n\nASSISTANT JSON:")
                    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                    raw = llm.generate([chat], sp, lora_request=req, use_tqdm=False)[0].outputs[0].text
                    d, ok = parse_decision(raw, tool_names=set(names))
                    if not ok:
                        self.parse_failures += 1
                    return d

            t_eval = time.perf_counter()
            passed = total = pf = 0
            by: dict[tuple[str, str], list[bool]] = {}
            for v, p in scenarios:
                for tr in range(trials):
                    a = Adapter()
                    runner = VoiceAgentRunner(
                        vertical=v, adapter=a, backend=build_backend(v),
                        installed_skills=("dob_entity_mmddyyyy", "turn_memory_ack"),
                        ground_after_tool=True,
                        episode_id=f"{label}__{v}__{p}__t{tr}", scenario=p)
                    g = engine.grade_episode(runner.run(CallerSimulator(PERSONAS[p])))
                    total += 1
                    passed += int(g.passed)
                    pf += a.parse_failures
                    by.setdefault((v, p), []).append(g.passed)
            eval_s = time.perf_counter() - t_eval

            cost = ((load_s + eval_s) / 3600) * H100_RATE
            out["results"][label] = {
                "model": model_id, "lora": bool(lora_path), "quantization": quant,
                "guided_decoding": guided,
                "load_s": load_s, "eval_s": round(eval_s, 1),
                "episodes": total, "passed": passed,
                "pass_at_1": round(passed / max(total, 1), 4),
                "wilson95": wilson(passed, total),
                "one_episode_pt": round(100 / max(total, 1), 2),
                "pass_at_k": round(sum(1 for x in by.values() if any(x)) / max(len(by), 1), 4),
                "pass_pow_k": round(sum(1 for x in by.values() if all(x)) / max(len(by), 1), 4),
                "parse_failures": pf,
                "usd": round(cost, 3),
                "usd_per_1k_verified": round((cost / passed) * 1000, 3) if passed else None,
            }
            del llm
            torch.cuda.empty_cache()
        except Exception as exc:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            out["errors"][label] = f"{type(exc).__name__}: {exc}"[:400]

    return out


@app.local_entrypoint()
def main(trials: int = 8) -> None:
    rep = ladder.remote(trials=trials)
    p = BASE / "outputs/tier_ladder.json"
    p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    print(f"Saved -> {p}")
