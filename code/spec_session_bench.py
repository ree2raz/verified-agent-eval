#!/usr/bin/env python3
"""Bundle B-2: Speculative decoding + concurrent multi-turn SESSION load test.

Two questions:
  1. Does speculative decoding buy latency at equal output quality? (n-gram / prompt-lookup,
     no draft model needed, so the comparison is clean.)
  2. What happens to p95 turn latency under N *concurrent conversations* rather than N raw
     prompts? Capacity planning lives on the session number, not the batch number.

Usage:
    modal run ~/modal-sprint/b2b_kit/spec_session_bench.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

BASE = Path.home() / "modal-sprint"
app = modal.App("fde-spec-session")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

MODEL = "Qwen/Qwen3-4B"
SESSIONS = [1, 8, 32, 64]
TURNS = 4
STATIC = (
    "You are an enterprise financial voice agent. Verify identity before disclosure; never speak "
    "card numbers; cite a tool result before claiming an action; keep replies under 24 words; "
    "no markdown; acknowledge opt-outs immediately. "
) * 12


def build(tok, i: int) -> str:
    return tok.apply_chat_template(
        [
            {"role": "system", "content": STATIC},
            {"role": "user", "content": f"Caller {i}: what is my balance and can you send a payment link?"},
        ],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


@app.function(image=IMAGE, gpu="L40S", timeout=2400, volumes={"/vol": vol})
def bench(spec: bool) -> dict:
    import time

    from vllm import LLM, SamplingParams

    kw = dict(model=MODEL, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.85, enable_prefix_caching=True)
    if spec:
        # try the modern n-gram / prompt-lookup speculative config; drop fields vLLM rejects
        cand = {"method": "ngram", "num_speculative_tokens": 4,
                "prompt_lookup_max": 4, "prompt_lookup_min": 2}
        try:
            LLM(**kw, speculative_config=cand)
        except Exception:
            for drop in ("prompt_lookup_min", "prompt_lookup_max", "num_speculative_tokens"):
                cand.pop(drop, None)
                try:
                    LLM(**kw, speculative_config=cand)
                    break
                except Exception:
                    continue
        kw["speculative_config"] = cand

    t0 = time.perf_counter()
    llm = LLM(**kw)
    init_s = round(time.perf_counter() - t0, 1)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=64)

    warm = [build(tok, i) for i in range(4)]
    _ = llm.generate(warm, sp, use_tqdm=False)

    out = {"speculative": spec, "engine_init_s": init_s, "turns_per_session": TURNS, "levels": {}}
    for n in SESSIONS:
        # interleave turns across sessions: this is what a real concurrent-agent load looks like
        per_session_lat: list[float] = []
        total_out = 0
        t_start = time.perf_counter()
        for turn in range(TURNS):
            batch = []
            for i in range(n):
                b = build(tok, i)
                if turn:
                    b += f"\nTurn {turn}: follow up."
                batch.append(b)
            t = time.perf_counter()
            res = llm.generate(batch, sp, use_tqdm=False)
            dt = time.perf_counter() - t
            total_out += sum(len(r.outputs[0].token_ids) for r in res)
            # under interleaved scheduling each session's turn waits for the whole batch
            per_session_lat.extend([dt] * n)
        wall = time.perf_counter() - t_start
        s = sorted(per_session_lat)
        out["levels"][str(n)] = {
            "sessions": n, "turns": n * TURNS, "wall_s": round(wall, 3),
            "out_tok_s": round(total_out / max(wall, 1e-6), 1),
            "turn_p50_ms": round(s[len(s) // 2] * 1000, 1) if s else None,
            "turn_p95_ms": round(s[int(0.95 * (len(s) - 1))] * 1000, 1) if s else None,
            "ms_per_session_turn": round(1000 * wall / (n * TURNS), 1),
        }
    return out


@app.local_entrypoint()
def main() -> None:
    f_no = bench.spawn(False)
    f_yes = bench.spawn(True)
    rep = {"model": MODEL, "gpu": "L40S", "results": {}, "errors": {}}
    for label, fut in (("baseline", f_no), ("speculative_ngram", f_yes)):
        try:
            rep["results"][label] = fut.get()
        except Exception as exc:
            rep["errors"][label] = f"{type(exc).__name__}: {exc}"[:400]
    p = BASE / "outputs/spec_session_bench.json"
    p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    print(f"Saved -> {p}")
