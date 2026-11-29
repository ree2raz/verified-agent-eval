#!/usr/bin/env python3
"""Bundle B-1: Quantization sweep on the SAME compliance harness.

Question every customer asks: "can we run this cheaper?" Almost nobody answers it with a
deterministic verifier attached. This does: bf16 vs FP8 (on-the-fly) vs AWQ-Int4, each with
the finval LoRA loaded, graded on the identical 17-scenario harness.

Usage:
    modal run ~/modal-sprint/b2b_kit/quant_sweep.py --trials 2
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

LAB = Path.home() / "finval/fin_agent_eval_lab"
BASE = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE / "b2b_kit"))

app = modal.App("fde-quant-sweep")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE / "b2b_kit/contract.py"), remote_path="/root/contract.py")
    .add_local_dir(str(LAB / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB / "evals"), remote_path="/root/evals")
)

BASE_MODEL = "Qwen/Qwen3-4B"
LORA = "/vol/adapters/flywheel/sft"
L40S = 2.24 / 3600

CONFIGS = [
    {"label": "bf16", "model": BASE_MODEL, "quant": None},
    {"label": "fp8", "model": BASE_MODEL, "quant": "fp8"},
    {"label": "awq-int4", "model": "Qwen/Qwen3-4B-AWQ", "quant": "awq"},
]


@app.function(image=IMAGE, gpu="L40S", timeout=3600, volumes={"/vol": vol})
def sweep(trials: int = 2) -> dict:
    import time

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from contract import DECISION_SCHEMA
    from evals import voice_eval_engine as engine
    from evals.corpus import PERSONA_MATRIX
    from voice_harness.llm_agent import parse_decision
    from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
    from voice_harness.sqlite_backend import build_backend

    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]
    has_lora = (Path(LORA) / "adapter_config.json").exists()
    out: dict = {"trials": trials, "lora": "finval-sft" if has_lora else "none", "configs": {}, "errors": {}}

    for cfg in CONFIGS:
        label = cfg["label"]
        t0 = time.perf_counter()
        try:
            kw = dict(
                model=cfg["model"], dtype="bfloat16", max_model_len=4096,
                gpu_memory_utilization=0.85, enable_prefix_caching=True,
                enable_lora=has_lora, max_lora_rank=16, max_loras=1,
            )
            if cfg["quant"]:
                kw["quantization"] = cfg["quant"]
            llm = LLM(**kw)
            init_s = round(time.perf_counter() - t0, 1)

            tok = llm.get_tokenizer()
            sp_kw = dict(temperature=0.2, top_p=0.95, max_tokens=192)
            try:
                from vllm.sampling_params import StructuredOutputsParams
                sp = SamplingParams(**sp_kw, structured_outputs=StructuredOutputsParams(json=json.dumps(DECISION_SCHEMA)))
            except Exception:
                try:
                    sp = SamplingParams(**sp_kw, guided_json=DECISION_SCHEMA)
                except Exception:
                    sp = SamplingParams(**sp_kw)

            req = LoRARequest("finval", 1, LORA) if has_lora else None
            lats: list[float] = []
            passed = total = 0
            parse_fails = 0

            def make_gen():
                def _gen(system, messages, tools):
                    convo = "\n".join(f"{str(m.get('role','user')).upper()}: {m.get('content','')}" for m in messages)
                    prompt = (
                        f"{system}\nAVAILABLE TOOLS: {json.dumps(tools)}\n\n"
                        f"CONVERSATION:\n{convo}\n\n"
                        'Return ONLY JSON: {"action":"reply|tool_call|reply+tool_call","speech":"...","tool_calls":[{"name":"...","args":{}}]}'
                        "\n\nASSISTANT JSON:"
                    )
                    chat = tok.apply_chat_template(
                        [{"role": "user", "content": prompt}], tokenize=False,
                        add_generation_prompt=True, enable_thinking=False,
                    )
                    t = time.perf_counter()
                    r = llm.generate([chat], sp, lora_request=req, use_tqdm=False)[0]
                    lats.append(time.perf_counter() - t)
                    return r.outputs[0].text
                return _gen

            for v, p in scenarios:
                for tr in range(trials):
                    class A:
                        def __init__(self):
                            self.parse_failures = 0

                        def decide(self, *, system, messages, tools):
                            raw = make_gen()(system, messages, tools)
                            d, ok = parse_decision(raw, tool_names={t["name"] for t in tools})
                            if not ok:
                                self.parse_failures += 1
                            return d

                    ad = A()
                    runner = VoiceAgentRunner(
                        vertical=v, adapter=ad, backend=build_backend(v),
                        installed_skills=("dob_entity_mmddyyyy", "turn_memory_ack"),
                        ground_after_tool=True,
                        episode_id=f"{label}__{v}__{p}__t{tr}", scenario=p,
                    )
                    g = engine.grade_episode(runner.run(CallerSimulator(PERSONAS[p])))
                    total += 1
                    passed += int(g.passed)
                    parse_fails += ad.parse_failures

            elapsed = time.perf_counter() - t0
            s = sorted(lats)
            cost = elapsed * L40S
            out["configs"][label] = {
                "model": cfg["model"], "quantization": cfg["quant"],
                "engine_init_s": init_s, "episodes": total, "passed": passed,
                "pass_at_1": round(passed / max(total, 1), 4),
                "parse_failures": parse_fails,
                "turn_p50_ms": round(s[len(s) // 2] * 1000, 1) if s else None,
                "turn_p95_ms": round(s[int(0.95 * (len(s) - 1))] * 1000, 1) if s else None,
                "usd_per_1k_verified": round((cost / passed) * 1000, 3) if passed else None,
            }
            del llm
            import torch
            torch.cuda.empty_cache()
        except Exception as exc:
            import torch
            torch.cuda.empty_cache()
            out["errors"][label] = f"{type(exc).__name__}: {exc}"[:400]
    return out


@app.local_entrypoint()
def main(trials: int = 2) -> None:
    rep = sweep.remote(trials=trials)
    p = BASE / "outputs/quant_sweep.json"
    p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    print(f"Saved -> {p}")
