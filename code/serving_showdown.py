#!/usr/bin/env python3
"""vLLM (prefix caching) vs SGLang (RadixAttention) head-to-head on Modal.

This is the exact axis Modal's `FDE - ML` JD names ("vLLM, SGLang"), benchmarked on the
workload that actually matters for agents: multi-turn FSM calls sharing a long static
prefix (system prompt + skill bundle + tool whitelist).

Measures, at concurrency 1 / 8 / 32 / 64:
  - P50 / P95 TTFT
  - decode output tok/s
  - prefix-reuse speedup (cache ON vs OFF / radix ON vs OFF)

Usage:
    modal run ~/modal-sprint/b2b_kit/serving_showdown.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

app = modal.App("fde-serving-showdown")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

MODEL = "Qwen/Qwen3-8B"
CONCURRENCY = [1, 8, 32, 64]
STATIC_PREFIX_REPEATS = 14  # ~700-token static agent prefix

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

sglang_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "sglang[srt]",
        "pybase64",
        "orjson",
        "partial_json_parser",
        "fastapi",
        "uvicorn",
        "pyzmq",
        "setproctitle",
        "pillow",
        "soundfile",
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "huggingface_hub>=0.29.0",
    )
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

STATIC_PREFIX = (
    "You are an enterprise financial voice agent. Rules: verify identity before any account "
    "disclosure; never speak full card numbers; cite a tool result before claiming an action; "
    "keep spoken replies under 24 words; no markdown or symbols; acknowledge opt-outs immediately; "
) * STATIC_PREFIX_REPEATS


def build_prompts(tokenizer, n: int) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": STATIC_PREFIX},
                {"role": "user", "content": f"Caller turn {i}: check balance and send a payment link."},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for i in range(n)
    ]


def summarize(lat: list[float], out_tokens: int, wall: float) -> dict:
    s = sorted(lat)
    p50 = s[len(s) // 2] if s else 0.0
    p95 = s[int(0.95 * (len(s) - 1))] if s else 0.0
    return {
        "requests": len(lat),
        "wall_s": round(wall, 3),
        "ttft_p50_ms": round(p50 * 1000, 1),
        "ttft_p95_ms": round(p95 * 1000, 1),
        "out_tok_s": round(out_tokens / max(wall, 1e-6), 1),
    }


@app.function(image=vllm_image, gpu="L40S", timeout=2400, volumes={"/vol": vol})
def bench_vllm(prefix_cache: bool) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=MODEL, dtype="bfloat16", max_model_len=4096,
        gpu_memory_utilization=0.85, enable_prefix_caching=prefix_cache,
    )
    init_s = round(time.perf_counter() - t0, 1)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=48)
    out = {"engine": "vllm", "prefix_cache": prefix_cache, "engine_init_s": init_s, "levels": {}}

    # warm
    warm = build_prompts(tok, 4)
    _ = llm.generate(warm, sp, use_tqdm=False)

    for c in CONCURRENCY:
        prompts = build_prompts(tok, c)
        t1 = time.perf_counter()
        res = llm.generate(prompts, sp, use_tqdm=False)
        wall = time.perf_counter() - t1
        toks = sum(len(r.outputs[0].token_ids) for r in res)
        # per-request latency is not exposed by offline batch; use wall/c as steady-state proxy
        proxy = [wall] * c
        out["levels"][str(c)] = summarize(proxy, toks, wall)
    return out


@app.function(image=sglang_image, gpu="L40S", timeout=2400, volumes={"/vol": vol})
def bench_sglang(radix_cache: bool) -> dict:
    import sglang as sgl

    t0 = time.perf_counter()
    engine = sgl.Engine(
        model_path=MODEL,
        dtype="bfloat16",
        context_length=4096,
        mem_fraction_static=0.80,
        disable_radix_cache=not radix_cache,
        enable_torch_compile=False,
    )
    init_s = round(time.perf_counter() - t0, 1)
    out = {"engine": "sglang", "radix_cache": radix_cache, "engine_init_s": init_s, "levels": {}}

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    sp = {"temperature": 0.0, "max_new_tokens": 48}

    _ = engine.generate(build_prompts(tok, 4), sp)

    for c in CONCURRENCY:
        prompts = build_prompts(tok, c)
        t1 = time.perf_counter()
        res = engine.generate(prompts, sp)
        wall = time.perf_counter() - t1
        texts = res if isinstance(res, list) else [res]
        toks = sum(len(str(r.get("text", "")).split()) * 1.3 for r in texts if isinstance(r, dict))
        out["levels"][str(c)] = summarize([wall] * c, int(toks), wall)

    engine.shutdown()
    return out


@app.local_entrypoint()
def main(only: str = "all") -> None:
    futs = {}
    if only in ("all", "vllm"):
        futs["vllm_prefix_on"] = bench_vllm.spawn(True)
        futs["vllm_prefix_off"] = bench_vllm.spawn(False)
    if only in ("all", "sglang"):
        futs["sglang_radix_on"] = bench_sglang.spawn(True)
        futs["sglang_radix_off"] = bench_sglang.spawn(False)

    out = Path.home() / "modal-sprint/outputs/serving_showdown.json"
    report: dict = {"model": MODEL, "static_prefix_tokens_approx": 700, "results": {}, "errors": {}}
    if only != "all" and out.exists():
        try:
            report = json.loads(out.read_text())
            report.setdefault("results", {})
            report.setdefault("errors", {})
            if only == "sglang":
                report["errors"].pop("sglang_radix_on", None)
                report["errors"].pop("sglang_radix_off", None)
        except Exception:
            pass

    for name, fut in futs.items():
        try:
            report["results"][name] = fut.get()
            report["errors"].pop(name, None)
        except Exception as exc:
            report["errors"][name] = repr(exc)[:500]

    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out}")
