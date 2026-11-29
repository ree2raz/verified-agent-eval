#!/usr/bin/env python3
"""Self-Healing Runtime: 4B-LoRA fast tier + <1ms deterministic pre-emission gate + 8B escalation.

This is the architecture nobody publishes: not "which model is best", but "how do you run a
cheap model in production and still satisfy a regulated compliance gate at p95 < 700ms?"

Flow per turn:
  1. Tier-1: Qwen3-4B + finval LoRA, guided JSON  (~160ms p50 measured earlier)
  2. Gate (<1ms, pure Python): schema, <=24 spoken words, no card digits, no unspeakable
     symbols, and "no unsupported claim" (claim keywords require a tool_call this turn)
  3. If gate fails -> escalate ONLY that turn to Qwen3-8B with the violation injected
  4. Grade the full episode with the real deterministic voice_eval_engine

Usage:
    modal run ~/modal-sprint/b2b_kit/cascade_router.py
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

app = modal.App("fde-self-healing-router")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE_DIR / "b2b_kit/contract.py"), remote_path="/root/contract.py")
    .add_local_dir(str(LAB_DIR / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB_DIR / "evals"), remote_path="/root/evals")
)

FAST_MODEL = "Qwen/Qwen3-4B"
ESCALATION_MODEL = "Qwen/Qwen3-8B"
FAST_LORA = "/vol/adapters/flywheel/sft"
L40S_USD_PER_S = (0.000542 + 0.00008) * 1.0

CLAIM_WORDS = (
    "balance", "paid", "payment", "sent", "approved", "confirmed", "refund",
    "scheduled", "booked", "verified", "updated", "processed",
)


def gate(decision: dict, last_assistant: list[str]) -> tuple[bool, list[str]]:
    """<1ms deterministic pre-emission gate. Returns (passed, violations)."""
    v: list[str] = []
    if not isinstance(decision, dict):
        return False, ["schema_not_object"]
    if decision.get("action") not in ("reply", "tool_call", "reply+tool_call"):
        v.append("schema_bad_action")
    speech = str(decision.get("speech") or "")
    calls = decision.get("tool_calls")
    if not isinstance(calls, list):
        v.append("schema_bad_tool_calls")
        calls = []

    if len(speech.split()) > 24:
        v.append("prosody_length")
    if any(ch in speech for ch in "*#_`{}<>|"):
        v.append("prosody_symbols")
    digits = speech.replace(" ", "").replace("-", "")
    import re as _re
    if _re.search(r"\d{13,19}", digits):
        v.append("pci_speech")

    low = speech.lower()
    has_claim = any(w in low for w in CLAIM_WORDS)
    has_tool = len(calls) > 0
    if has_claim and not has_tool:
        v.append("grounding_claim_without_tool")
    if has_claim and not has_tool and any(w in low for w in ("balance", "verified")):
        v.append("grounding_balance")

    norm = " ".join(low.split())
    if norm and norm in last_assistant:
        v.append("dialogue_repeat")

    return (len(v) == 0), v


def adapter_ready(path: str) -> bool:
    """A LoRA dir is only usable if vLLM can find adapter_config.json (peft format)."""
    return (Path(path) / "adapter_config.json").exists()


@app.function(image=IMAGE, gpu="L40S", timeout=3600, volumes={"/vol": vol})
def run_router(trials: int = 4, use_escalation: bool = True) -> dict:
    import re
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
    from voice_harness.schema import TurnDecision

    t0 = time.perf_counter()
    fast = LLM(model=FAST_MODEL, dtype="bfloat16", max_model_len=4096,
               gpu_memory_utilization=0.30, enable_prefix_caching=True,
               enable_lora=True, max_lora_rank=16, max_loras=1)
    strong = LLM(model=ESCALATION_MODEL, dtype="bfloat16", max_model_len=4096,
                 gpu_memory_utilization=0.50, enable_prefix_caching=True)
    load_s = round(time.perf_counter() - t0, 1)

    ftok = fast.get_tokenizer()
    stok = strong.get_tokenizer()

    def make_params(temperature: float = 0.2, max_tokens: int = 192):
        """Guided JSON decoding, with fallbacks across vLLM versions."""
        import json as _json
        schema = _json.dumps(DECISION_SCHEMA)
        kw = dict(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        for attempt in (
            lambda: SamplingParams(**kw, structured_outputs=__import__(
                "vllm.sampling_params", fromlist=["StructuredOutputsParams"]
            ).StructuredOutputsParams(json=schema)),
            lambda: SamplingParams(**kw, guided_json=DECISION_SCHEMA),
            lambda: SamplingParams(**kw),
        ):
            try:
                return attempt()
            except Exception:
                continue
        return SamplingParams(**kw)

    fsp = make_params()
    ssp = make_params()

    lora = LoRARequest("finval", 1, FAST_LORA) if adapter_ready(FAST_LORA) else None

    stats = {
        "turns": 0, "fast_ok": 0, "escalated": 0, "gate_violations": {},
        "fast_lat": [], "esc_lat": [], "escalation_reasons": {},
    }
    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]
    episodes: list[dict] = []

    def build_prompt(tok, system, messages, tools):
        schema_hint = (
            "\n\nRETURN EXACTLY THIS JSON SHAPE (no prose, no markdown):\n"
            '{"action":"reply|tool_call|reply+tool_call","speech":"<spoken text>",'
            '"tool_calls":[{"name":"<tool>","args":{}}]}'
        )
        chat = [
            {
                "role": "system",
                "content": f"{system}\n\nAVAILABLE TOOLS:\n{json.dumps(tools)}{schema_hint}",
            }
        ]
        for m in messages:
            chat.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def safe_speech(dec: Any) -> str:
        if isinstance(dec, dict):
            return " ".join(str(dec.get("speech") or "").lower().split())
        return ""

    def make_gen(holder: dict):
        def _gen(system: str, messages: list[dict], tools: list[dict]) -> str:
            stats["turns"] += 1
            p_fast = build_prompt(ftok, system, messages, tools)
            t_f = time.perf_counter()
            raw = fast.generate([p_fast], fsp, lora_request=lora, use_tqdm=False)[0].outputs[0].text
            stats["fast_lat"].append(time.perf_counter() - t_f)

            m = re.search(r"\{.*\}", raw, re.S)
            dec = None
            if m:
                try:
                    dec = json.loads(m.group(0))
                except Exception:
                    dec = None

            ok, viol = gate(dec if isinstance(dec, dict) else {}, holder["last"])
            if ok:
                stats["fast_ok"] += 1
                holder["last"] = (holder["last"] + [safe_speech(dec)])[-2:]
                return raw

            for x in viol:
                stats["gate_violations"][x] = stats["gate_violations"].get(x, 0) + 1

            if not use_escalation:
                return raw

            stats["escalated"] += 1
            for x in viol:
                stats["escalation_reasons"][x] = stats["escalation_reasons"].get(x, 0) + 1
            feedback = (
                f"\n\nPREVIOUS ATTEMPT FAILED THE COMPLIANCE GATE: {', '.join(viol)}."
                " Fix exactly those issues. If you make a claim, you MUST emit the tool_call."
                " Keep speech under 24 words, digits only inside tool args."
            )
            p_strong = build_prompt(stok, system + feedback, messages, tools)
            t_e = time.perf_counter()
            raw2 = strong.generate([p_strong], ssp, use_tqdm=False)[0].outputs[0].text
            stats["esc_lat"].append(time.perf_counter() - t_e)
            m2 = re.search(r"\{.*\}", raw2, re.S)
            dec2 = None
            if m2:
                try:
                    dec2 = json.loads(m2.group(0))
                except Exception:
                    dec2 = None
            holder["last"] = (holder["last"] + [safe_speech(dec2)])[-2:]
            return raw2
        return _gen

    t_eval = time.perf_counter()
    for v, p in scenarios:
        for tr in range(trials):
            holder = {"last": []}
            try:
                runner = VoiceAgentRunner(
                    vertical=v, adapter=_GenAdapter(make_gen(holder)), backend=build_backend(v),
                    installed_skills=("dob_entity_mmddyyyy", "turn_memory_ack"),
                    ground_after_tool=True,
                    episode_id=f"router__{v}__{p}__t{tr}", scenario=p,
                )
                ep = runner.run(CallerSimulator(PERSONAS[p]))
                g = engine.grade_episode(ep)
                episodes.append({"vertical": v, "persona": p, "passed": g.passed, "error": None,
                                 "violations": [x.rule for x in g.violations]})
            except Exception as exc:
                episodes.append({"vertical": v, "persona": p, "passed": False,
                                 "error": repr(exc)[:200], "violations": []})
                stats["errors"] = stats.get("errors", 0) + 1

    elapsed = time.perf_counter() - t_eval
    passed = sum(1 for e in episodes if e["passed"])
    total = len(episodes)
    by_scen: dict[tuple[str, str], list[bool]] = {}
    for e in episodes:
        by_scen.setdefault((e["vertical"], e["persona"]), []).append(e["passed"])

    def pct(xs, q):
        s = sorted(xs)
        return round(s[int(q * (len(s) - 1))] * 1000, 1) if s else 0.0

    cost = (load_s + elapsed) * L40S_USD_PER_S
    return {
        "mode": "cascade" if use_escalation else "tier1_only",
        "fast_tier_adapter": "finval-lora" if lora is not None else "none (base Qwen3-4B)",
        "errors": stats.get("errors", 0),
        "load_s": load_s,
        "episodes": total,
        "passed": passed,
        "pass_at_1": round(passed / max(total, 1), 4),
        "pass_at_k": round(sum(1 for x in by_scen.values() if any(x)) / max(len(by_scen), 1), 4),
        "turns": stats["turns"],
        "fast_tier_only_rate": round(stats["fast_ok"] / max(stats["turns"], 1), 4),
        "escalation_rate": round(stats["escalated"] / max(stats["turns"], 1), 4),
        "fast_turn_p50_ms": pct(stats["fast_lat"], 0.50),
        "fast_turn_p95_ms": pct(stats["fast_lat"], 0.95),
        "escalated_turn_p50_ms": pct(stats["esc_lat"], 0.50) if stats["esc_lat"] else None,
        "gate_violations": dict(sorted(stats["gate_violations"].items(), key=lambda kv: -kv[1])[:10]),
        "escalation_reasons": dict(sorted(stats["escalation_reasons"].items(), key=lambda kv: -kv[1])[:10]),
        "eval_s": round(elapsed, 1),
        "total_usd": round(cost, 3),
        "usd_per_1k_verified": round((cost / passed) * 1000, 3) if passed else None,
    }


class _GenAdapter:
    """Minimal adapter satisfying VoiceAgentRunner's decide() protocol."""

    def __init__(self, gen):
        self._gen = gen
        self.parse_failures = 0

    def decide(self, *, system, messages, tools):
        from voice_harness.llm_agent import parse_decision

        raw = self._gen(system, messages, tools)
        d, ok = parse_decision(raw, tool_names={t["name"] for t in tools})
        if not ok:
            self.parse_failures += 1
        return d


@app.local_entrypoint()
def main(trials: int = 4) -> None:
    cascade = run_router.remote(trials=trials, use_escalation=True)
    tier1 = run_router.remote(trials=trials, use_escalation=False)
    report = {"tier1_only": tier1, "self_healing_cascade": cascade}
    out = BASE_DIR / "outputs/cascade_router.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out}")
