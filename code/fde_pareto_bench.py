#!/usr/bin/env python3
"""Modal FDE Systems Capstone Benchmark on 1x L40S:

1. End-to-End FinVal Harness Eval: Base Qwen3-4B vs Distilled Qwen3-4B + finval-lora
   (17 scenarios x 4 trials = 68 episodes each, deterministic voice_eval_engine grading)
2. KV-Cache Prefix Caching Ablation: enable_prefix_caching=True vs False on multi-turn agentic prompts
3. Multi-Tenant LoRA Hot-Swap Benchmark: Single-adapter vs 2-tenant interleaved (finval + b2b-ops) on 1 L40S

Usage:
    modal run ~/modal-sprint/b2b_kit/fde_pareto_bench.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

LAB_DIR = Path.home() / "finval/fin_agent_eval_lab"
sys.path.insert(0, str(LAB_DIR))

app = modal.App("modal-fde-pareto-capstone")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(str(LAB_DIR / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB_DIR / "evals"), remote_path="/root/evals")
)

BASE_MODEL = "Qwen/Qwen3-4B"
FINVAL_LORA = "/vol/adapters/qwen3-4b-finval-lora"
OPS_LORA = "/vol/adapters/qwen3-4b-b2b-ops-lora"
L40S_RATE_PER_SEC = 0.000542 + 0.00008  # GPU + CPU/RAM overhead (~$2.24/hr)


@app.function(image=vllm_image, gpu="L40S", timeout=2400, volumes={"/vol": vol})
def run_fde_systems_bench(trials: int = 4) -> dict:
    import re
    import time
    from collections import Counter, defaultdict
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from evals import voice_eval_engine as engine
    from evals.corpus import PERSONA_MATRIX
    from voice_harness.llm_agent import LLMAgentAdapter
    from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
    from voice_harness.sqlite_backend import build_backend

    results: dict = {"gpu": "L40S", "base_model": BASE_MODEL, "trials_per_scenario": trials}
    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]

    # --- Experiment 1 & 3: vLLM with Prefix Caching ON + Multi-Tenant LoRA ---
    t_init = time.perf_counter()
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=2,
    )
    tok = llm.get_tokenizer()
    results["cold_start_vllm_lora_s"] = round(time.perf_counter() - t_init, 2)

    finval_req = LoRARequest("finval", 1, FINVAL_LORA)
    ops_req = LoRARequest("b2b_ops", 2, OPS_LORA) if Path(OPS_LORA).exists() else None

    def eval_variant(label: str, lora_req: LoRARequest | None) -> dict:
        t0 = time.perf_counter()
        latencies = []
        passed = 0
        total = 0
        parse_fails = 0
        by_scen: dict[tuple[str, str], list[bool]] = defaultdict(list)
        viols: Counter[str] = Counter()

        params = SamplingParams(temperature=0.3, top_p=0.95, max_tokens=256)

        def make_gen():
            def _gen(system: str, messages: list[dict], tools: list[dict]) -> str:
                tool_text = json.dumps(tools)
                chat = [{"role": "system", "content": f"{system}\n\nAVAILABLE TOOLS:\n{tool_text}"}]
                for m in messages:
                    chat.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
                prompt = tok.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                t_c = time.perf_counter()
                outs = llm.generate([prompt], params, lora_request=lora_req, use_tqdm=False)
                latencies.append(time.perf_counter() - t_c)
                return outs[0].outputs[0].text
            return _gen

        for v, p in scenarios:
            for tr in range(trials):
                adapter = LLMAgentAdapter(generate=make_gen())
                backend = build_backend(v)
                runner = VoiceAgentRunner(
                    vertical=v,
                    adapter=adapter,
                    backend=backend,
                    installed_skills=("dob_entity_mmddyyyy", "turn_memory_ack"),
                    ground_after_tool=True,
                    episode_id=f"{label}__{v}__{p}__t{tr}",
                    scenario=p,
                )
                ep = runner.run(CallerSimulator(PERSONAS[p]))
                grade = engine.grade_episode(ep)
                total += 1
                parse_fails += adapter.parse_failures
                if grade.passed:
                    passed += 1
                by_scen[(v, p)].append(grade.passed)
                viols.update(vl.rule for vl in grade.violations)

        elapsed = time.perf_counter() - t0
        gpu_cost = elapsed * L40S_RATE_PER_SEC
        cost_per_1k_eps = (gpu_cost / max(total, 1)) * 1000
        cost_per_1k_verified = (gpu_cost / max(passed, 1)) * 1000 if passed > 0 else None
        lats_sorted = sorted(latencies)
        p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
        p95 = lats_sorted[int(0.95 * (len(lats_sorted) - 1))] if lats_sorted else 0.0
        return {
            "episodes": total,
            "passed": passed,
            "pass_at_1": round(passed / max(total, 1), 4),
            "pass_at_k": round(sum(1 for x in by_scen.values() if any(x)) / len(by_scen), 4),
            "pass_pow_k": round(sum(1 for x in by_scen.values() if all(x)) / len(by_scen), 4),
            "parse_failures": parse_fails,
            "turn_p50_ms": round(p50 * 1000, 1),
            "turn_p95_ms": round(p95 * 1000, 1),
            "elapsed_s": round(elapsed, 1),
            "est_usd_per_1k_episodes": round(cost_per_1k_eps, 3),
            "est_usd_per_1k_verified": round(cost_per_1k_verified, 3) if cost_per_1k_verified else None,
            "top_violations": viols.most_common(5),
        }

    results["harness_base_qwen3_4b"] = eval_variant("base_qwen3_4b", None)
    results["harness_distilled_qwen3_4b_lora"] = eval_variant("distilled_qwen3_4b_lora", finval_req)

    # --- Experiment 3: Multi-Tenant LoRA Batch Interleaving vs Single-Adapter ---
    shared_sys = (
        "You are an enterprise AI operations agent. Follow compliance rules strictly, "
        "verify identity before disclosing sensitive account data, use only whitelisted tools, "
        "and keep spoken responses under 24 words with no markdown or special symbols. "
    ) * 12  # ~600-token static prefix simulating real FSM + skill bundle

    batch_prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": f"Customer turn {i}: please check my balance and send payment link."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for i in range(64)
    ]
    bparams = SamplingParams(temperature=0.0, max_tokens=64)

    # Warm prefix cache once
    _ = llm.generate(batch_prompts[:4], bparams, lora_request=finval_req, use_tqdm=False)

    t1 = time.perf_counter()
    outs_single = llm.generate(batch_prompts, bparams, lora_request=finval_req, use_tqdm=False)
    dt_single = time.perf_counter() - t1
    toks_single = sum(len(o.outputs[0].token_ids) for o in outs_single)

    multi_stats = {"single_adapter_s": round(dt_single, 3), "single_adapter_out_tps": round(toks_single / dt_single, 1)}
    if ops_req is not None:
        lora_reqs = [finval_req if i % 2 == 0 else ops_req for i in range(64)]
        t2 = time.perf_counter()
        outs_multi = llm.generate(batch_prompts, bparams, lora_request=lora_reqs, use_tqdm=False)
        dt_multi = time.perf_counter() - t2
        toks_multi = sum(len(o.outputs[0].token_ids) for o in outs_multi)
        multi_stats.update({
            "two_tenant_interleaved_s": round(dt_multi, 3),
            "two_tenant_out_tps": round(toks_multi / dt_multi, 1),
            "hot_swap_overhead_pct": round(((dt_multi - dt_single) / max(dt_single, 1e-6)) * 100, 1),
        })
    results["multi_tenant_lora_bench"] = multi_stats

    # --- Experiment 2: Prefix Caching ON vs OFF ---
    t_on = time.perf_counter()
    outs_on = llm.generate(batch_prompts, bparams, use_tqdm=False)
    dt_on = time.perf_counter() - t_on
    toks_on = sum(len(o.outputs[0].token_ids) for o in outs_on)

    del llm
    import torch
    torch.cuda.empty_cache()

    llm_off = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
    )
    t_off = time.perf_counter()
    outs_off = llm_off.generate(batch_prompts, bparams, use_tqdm=False)
    dt_off = time.perf_counter() - t_off
    toks_off = sum(len(o.outputs[0].token_ids) for o in outs_off)

    results["prefix_cache_ablation"] = {
        "batch_size": 64,
        "prefix_tokens_approx": 600,
        "prefix_cache_on_s": round(dt_on, 3),
        "prefix_cache_off_s": round(dt_off, 3),
        "speedup_x": round(dt_off / max(dt_on, 1e-6), 2),
        "on_out_tps": round(toks_on / dt_on, 1),
        "off_out_tps": round(toks_off / dt_off, 1),
    }

    return results


@app.local_entrypoint()
def main(trials: int = 4) -> None:
    report = run_fde_systems_bench.remote(trials=trials)
    out = Path.home() / "modal-sprint/outputs/fde_pareto_benchmark.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out}")
