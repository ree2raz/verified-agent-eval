#!/usr/bin/env python3
"""Settle the data-scale question properly.

`retrain_big.py` ran at trials=2 (34 episodes/config), where one episode = 2.9 points, so the
41.2% vs 47.1% gap was inside the noise band. This re-evaluates the SAME saved adapters at
trials=8 (136 episodes/config, 1 episode = 0.7pt) for ~$0.75 instead of retraining (~$2.2).

Compares: base | sft-small (973 gold) | sft-big (1,178 gold)

Usage:
    modal run ~/modal-sprint/b2b_kit/eval_big_vs_small.py --trials 8
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import modal

LAB = Path.home() / "finval/fin_agent_eval_lab"
BASE = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE / "b2b_kit"))

app = modal.App("fde-eval-big-vs-small")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE / "b2b_kit/contract.py"), remote_path="/root/contract.py")
    .add_local_dir(str(LAB / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB / "evals"), remote_path="/root/evals")
)

MODEL = "Qwen/Qwen3-4B"
SMALL = "/vol/adapters/flywheel/sft"
BIG = "/vol/adapters/flywheel_big/sft"
RATE = 2.24 / 3600


@app.function(image=IMAGE, gpu="L40S", timeout=5400, volumes={"/vol": vol})
def run(trials: int = 8) -> dict:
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

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_prefix_caching=True, enable_lora=True, max_lora_rank=16, max_loras=1)
    tok = llm.get_tokenizer()
    try:
        from vllm.sampling_params import StructuredOutputsParams
        sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=192,
                            structured_outputs=StructuredOutputsParams(json=json.dumps(DECISION_SCHEMA)))
    except Exception:
        sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=192)

    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]

    class Adapter:
        def __init__(self, req: LoRARequest | None) -> None:
            self.req = req
            self.parse_failures = 0

        def decide(self, *, system: str, messages: list[dict[str, Any]],
                   tools: list[dict[str, Any]]) -> Any:
            names = sorted({str(t.get("name")) for t in tools})
            convo = "\n".join(f"{str(m.get('role','user')).upper()}: {m.get('content','')}" for m in messages)
            prompt = (f"{system}\nACTIVE TOOL WHITELIST (use only these): {json.dumps(names)}\n\n"
                      f"CONVERSATION:\n{convo}\n\n{INSTRUCTION}\n\nASSISTANT JSON:")
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            raw = llm.generate([chat], sp, lora_request=self.req, use_tqdm=False)[0].outputs[0].text
            d, ok = parse_decision(raw, tool_names=set(names))
            if not ok:
                self.parse_failures += 1
            return d

    def one(label: str, path: str | None, lid: int) -> dict:
        ready = bool(path) and (Path(str(path)) / "adapter_config.json").exists()
        req = LoRARequest(label, lid, str(path)) if ready else None
        if path and not ready:
            return {"adapter": label, "adapter_found": False, "skipped": True}
        t0 = time.perf_counter()
        passed = total = pf = 0
        by: dict[tuple[str, str], list[bool]] = {}
        for v, p in scenarios:
            for tr in range(trials):
                a = Adapter(req)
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
        el = time.perf_counter() - t0
        # Wilson 95% interval on pass@1
        import math
        if total:
            z = 1.96
            ph = passed / total
            den = 1 + z * z / total
            ctr = (ph + z * z / (2 * total)) / den
            half = z * math.sqrt(ph * (1 - ph) / total + z * z / (4 * total * total)) / den
            ci = [round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)]
        else:
            ci = [0.0, 0.0]
        return {
            "adapter": label, "adapter_found": ready, "episodes": total, "passed": passed,
            "pass_at_1": round(passed / max(total, 1), 4),
            "wilson95": ci,
            "one_episode_pt": round(100 / max(total, 1), 2),
            "pass_at_k": round(sum(1 for x in by.values() if any(x)) / max(len(by), 1), 4),
            "parse_failures": pf, "eval_s": round(el, 1),
        }

    return {
        "trials": trials,
        "episodes_per_config": trials * len(scenarios),
        "results": {
            "base": one("base", None, 1),
            "sft_small_973gold": one("sft_small", SMALL, 2),
            "sft_big_1178gold": one("sft_big", BIG, 3),
        },
    }


@app.local_entrypoint()
def main(trials: int = 8) -> None:
    rep = run.remote(trials=trials)
    p = BASE / "outputs/eval_big_vs_small.json"
    p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    print(f"Saved -> {p}")


if __name__ == "__main__":
    main()
