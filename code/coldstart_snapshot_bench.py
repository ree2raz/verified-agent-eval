#!/usr/bin/env python3
"""Track A.2: Modal Serverless Cold-Start & Eager vs CUDA-Graph Benchmark on L40S.

Measures exact cold-start time, first-token latency, and 32-request burst throughput
for Qwen3-4B on Modal L40S comparing enforce_eager=True (fast boot) vs CUDA graphs.

Usage:
    modal run ~/modal-sprint/b2b_kit/coldstart_snapshot_bench.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

app = modal.App("modal-fde-coldstart-bench")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

BASE_MODEL = "Qwen/Qwen3-4B"


@app.function(image=vllm_image, gpu="L40S", timeout=900, volumes={"/vol": vol})
def bench_mode(enforce_eager: bool) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.88,
        enforce_eager=enforce_eager,
        enable_prefix_caching=True,
    )
    init_s = round(time.perf_counter() - t0, 2)
    tok = llm.get_tokenizer()

    sys_p = "You are a concise B2B operations assistant. Reply in under 20 words."
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Check order #{1000+i} status."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for i in range(32)
    ]
    params = SamplingParams(temperature=0.0, max_tokens=48)

    t1 = time.perf_counter()
    _ = llm.generate(prompts[:1], params, use_tqdm=False)
    single_s = round(time.perf_counter() - t1, 3)

    t2 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    burst_s = round(time.perf_counter() - t2, 3)
    out_toks = sum(len(o.outputs[0].token_ids) for o in outs)

    return {
        "model": BASE_MODEL,
        "gpu": "L40S",
        "enforce_eager": enforce_eager,
        "engine_init_s": init_s,
        "single_req_s": single_s,
        "burst_32_req_s": burst_s,
        "burst_32_out_tps": round(out_toks / max(burst_s, 1e-6), 1),
    }


@app.local_entrypoint()
def main() -> None:
    eager_fut = bench_mode.spawn(True)
    graph_fut = bench_mode.spawn(False)
    report = {
        "fast_boot_eager": eager_fut.get(),
        "compiled_cuda_graphs": graph_fut.get(),
    }
    out = Path.home() / "modal-sprint/outputs/coldstart_snapshot_benchmark.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out}")
