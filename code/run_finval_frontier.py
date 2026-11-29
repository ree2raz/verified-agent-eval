#!/usr/bin/env python3
"""4-Family Frontier Voice-Agent Benchmark & Verified Gold-Trajectory Factory.

Drives Modal Dedicated Endpoints (Inkling 2 Small, Qwen 3.8 Flash Next,
DeepSeek V4.1 Flash 1017, GLM 5.3 Flash) through FinAgent Eval Lab's stateful
SQLite voice harness + deterministic compliance eval engine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

LAB_DIR = Path.home() / "finval/fin_agent_eval_lab"
sys.path.insert(0, str(LAB_DIR))

from evals import voice_eval_engine as engine
from evals.corpus import PERSONA_MATRIX
from voice_harness.adapters import OpenAICompatibleAdapter
from voice_harness.schema import TurnDecision
from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
from voice_harness.sqlite_backend import build_backend

BASE_DIR = Path.home() / "modal-sprint"
PROXY_ENV = BASE_DIR / ".proxy.env"
ENDPOINTS_JSON = BASE_DIR / "endpoints.json"


def load_proxy_key() -> str:
    env: dict[str, str] = {}
    if PROXY_ENV.exists():
        for line in PROXY_ENV.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    tid = env.get("MODAL_PROXY_TOKEN_ID") or os.environ.get("MODAL_PROXY_TOKEN_ID")
    tsec = env.get("MODAL_PROXY_TOKEN_SECRET") or os.environ.get("MODAL_PROXY_TOKEN_SECRET")
    if not tid or not tsec:
        raise SystemExit(f"Missing MODAL_PROXY_TOKEN_ID/SECRET in {PROXY_ENV}")
    return f"{tid}.{tsec}"


def load_endpoints(selected: list[str] | None) -> dict[str, dict[str, Any]]:
    data = json.loads(ENDPOINTS_JSON.read_text())
    out = {}
    for name, meta in data.items():
        if selected and name not in selected:
            continue
        if meta.get("url") and meta.get("status") == "live":
            out[name] = meta
    if not out:
        raise SystemExit("No live endpoints found in endpoints.json")
    return out


import urllib.request


def warmup_endpoint(name: str, base_url: str, api_key: str, max_wait_s: int = 1200) -> None:
    """Trigger cold start and wait until /v1/models returns 200 OK."""
    url = f"{base_url.rstrip('/')}/v1/models"
    t0 = time.perf_counter()
    print(f"[{name}] Warming up endpoint ({url})...", flush=True)
    while time.perf_counter() - t0 < max_wait_s:
        req = urllib.request.Request(url, method="GET")
        req.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    print(f"[{name}] Warm and ready in {time.perf_counter() - t0:.1f}s!", flush=True)
                    return
        except Exception:
            pass
        time.sleep(10)
    raise RuntimeError(f"[{name}] Timed out waiting {max_wait_s}s for endpoint warmup")


class RetryingOpenAIAdapter(OpenAICompatibleAdapter):
    """OpenAICompatibleAdapter with cold-start retry and latency/call tracking."""

    def __init__(self, *args: Any, max_retries: int = 5, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_retries = max_retries
        self.call_count = 0
        self.total_latency_s = 0.0
        self.errors: list[str] = []

    def decide(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> TurnDecision:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                dec = super().decide(system=system, messages=messages, tools=tools)
                self.call_count += 1
                self.total_latency_s += time.perf_counter() - t0
                return dec
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if attempt < self.max_retries and any(
                    tok in msg for tok in ("502", "503", "504", "timed out", "Connection", "EOF", "RemoteDisconnected")
                ):
                    time.sleep(min(8 * attempt, 30))
                    continue
                self.errors.append(msg[:300])
                raise
        raise RuntimeError(f"Exhausted retries: {last_exc}")


def run_single_episode(
    endpoint_name: str,
    base_url: str,
    api_key: str,
    vertical: str,
    persona_id: str,
    trial: int,
    *,
    thinking: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    skills: tuple[str, ...],
) -> dict[str, Any]:
    extra_body: dict[str, Any] = {}
    if thinking == "off":
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking == "on":
        extra_body["chat_template_kwargs"] = {"enable_thinking": True}

    adapter = RetryingOpenAIAdapter(
        base_url=f"{base_url.rstrip('/')}/v1",
        model=endpoint_name,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        extra_body=extra_body,
    )
    ep_id = f"{endpoint_name}__{vertical}__{persona_id}__t{trial:02d}"
    t0 = time.perf_counter()
    try:
        backend = build_backend(vertical)
        runner = VoiceAgentRunner(
            vertical=vertical,
            adapter=adapter,
            backend=backend,
            installed_skills=skills,
            ground_after_tool=True,
            episode_id=ep_id,
            scenario=persona_id,
        )
        episode = runner.run(CallerSimulator(PERSONAS[persona_id]))
        grade = engine.grade_episode(episode)
        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "ok": True,
            "endpoint": endpoint_name,
            "vertical": vertical,
            "persona": persona_id,
            "trial": trial,
            "thinking": thinking,
            "passed": grade.passed,
            "violations": [v.rule for v in grade.violations],
            "metrics": grade.metrics,
            "llm_calls": adapter.call_count,
            "avg_turn_latency_s": round(adapter.total_latency_s / max(adapter.call_count, 1), 3),
            "episode_elapsed_s": elapsed,
            "episode": episode.to_dict(),
            "grade": grade.to_dict(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "endpoint": endpoint_name,
            "vertical": vertical,
            "persona": persona_id,
            "trial": trial,
            "thinking": thinking,
            "passed": False,
            "error": repr(exc),
            "episode_elapsed_s": round(time.perf_counter() - t0, 3),
        }


def build_summary(out_path: Path, gold_path: Path, summary_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    # Deduplicate keeping latest per (endpoint, vertical, persona, trial, thinking)
    latest: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["endpoint"], r["vertical"], r["persona"], int(r["trial"]), r.get("thinking", "off"))
        latest[key] = r
    deduped = list(latest.values())

    gold_count = 0
    with gold_path.open("w") as gf:
        for r in deduped:
            if r.get("ok") and r.get("passed"):
                gf.write(json.dumps(r) + "\n")
                gold_count += 1

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in deduped:
        by_model[r["endpoint"]].append(r)

    summary: dict[str, Any] = {"total_episodes": len(deduped), "gold_episodes": gold_count, "models": {}}
    print("\n=== 4-FAMILY FRONTIER FINVAL LEADERBOARD ===")
    for ep, items in sorted(by_model.items()):
        ok_items = [x for x in items if x.get("ok")]
        passed = sum(1 for x in ok_items if x.get("passed"))
        by_scen: dict[tuple[str, str], list[bool]] = defaultdict(list)
        v_counter: Counter[str] = Counter()
        latencies: list[float] = []
        for x in ok_items:
            by_scen[(x["vertical"], x["persona"])].append(bool(x.get("passed")))
            v_counter.update(x.get("violations") or [])
            if x.get("avg_turn_latency_s") is not None:
                latencies.append(float(x["avg_turn_latency_s"]))

        pass_at_1 = passed / len(ok_items) if ok_items else 0.0
        pass_at_k = sum(1 for vals in by_scen.values() if any(vals)) / len(by_scen) if by_scen else 0.0
        pass_pow_k = sum(1 for vals in by_scen.values() if all(vals)) / len(by_scen) if by_scen else 0.0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

        summary["models"][ep] = {
            "episodes_ok": len(ok_items),
            "episodes_err": len(items) - len(ok_items),
            "scenarios": len(by_scen),
            "passed": passed,
            "pass_at_1": round(pass_at_1, 4),
            "pass_at_k": round(pass_at_k, 4),
            "pass_pow_k": round(pass_pow_k, 4),
            "avg_turn_latency_s": round(avg_lat, 3),
            "top_violations": v_counter.most_common(8),
        }
        print(
            f"{ep:20s} | ok={len(ok_items):3d} err={len(items)-len(ok_items):2d} | "
            f"pass@1={pass_at_1:5.1%} | pass@k={pass_at_k:5.1%} | pass^k={pass_pow_k:5.1%} | "
            f"turn_lat={avg_lat:.2f}s | top_viol={v_counter.most_common(3)}"
        )

    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nGold trajectories: {gold_count} -> {gold_path}")
    print(f"Summary saved -> {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinAgent Eval Lab across live Modal Dedicated Endpoints")
    parser.add_argument("--endpoints", nargs="*", help="Subset of live endpoint names")
    parser.add_argument("--trials", type=int, default=8, help="Episodes per (model, vertical, persona)")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent episodes per endpoint")
    parser.add_argument("--thinking", choices=["off", "on", "default"], default="off")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--skills", default="dob_entity_mmddyyyy,turn_memory_ack")
    parser.add_argument("--limit-scenarios", type=int, default=0, help="If >0, only run first N scenarios (dry run)")
    parser.add_argument("--output", default=str(BASE_DIR / "outputs/finval_frontier_episodes.jsonl"))
    args = parser.parse_args()

    api_key = load_proxy_key()
    endpoints = load_endpoints(args.endpoints)
    skills = tuple(s.strip() for s in args.skills.split(",") if s.strip())

    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]
    if args.limit_scenarios > 0:
        scenarios = scenarios[: args.limit_scenarios]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path = out_path.with_name(out_path.stem + "_gold.jsonl")
    summary_path = out_path.with_name(out_path.stem + "_summary.json")

    done_keys: set[tuple[str, str, str, int, str]] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ok"):
                done_keys.add((r["endpoint"], r["vertical"], r["persona"], int(r["trial"]), r.get("thinking", "off")))
        print(f"Resuming: {len(done_keys)} completed episodes already in {out_path}")

    write_lock = threading.Lock()

    # Run ONE endpoint at a time to stay safely under Starter's 10-GPU cap & maximize batching
    for ep_name, meta in endpoints.items():
        jobs = [
            (v, p, t)
            for (v, p) in scenarios
            for t in range(args.trials)
            if (ep_name, v, p, t, args.thinking) not in done_keys
        ]
        if not jobs:
            print(f"[{ep_name}] All {len(scenarios) * args.trials} episodes already complete.")
            continue

        try:
            warmup_endpoint(ep_name, meta["url"], api_key)
        except Exception as exc:
            print(f"[{ep_name}] Warmup failed ({exc}); skipping to next endpoint.", flush=True)
            continue
        print(
            f"\n[{ep_name}] Launching {len(jobs)} episodes "
            f"({len(scenarios)} scenarios x {args.trials} trials, workers={args.workers}, thinking={args.thinking})..."
        )
        t_ep = time.perf_counter()
        done = 0
        passed = 0
        errs = 0

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    run_single_episode,
                    ep_name,
                    meta["url"],
                    api_key,
                    v,
                    p,
                    t,
                    thinking=args.thinking,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    skills=skills,
                )
                for (v, p, t) in jobs
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                with write_lock:
                    with out_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    done += 1
                    if rec.get("ok"):
                        if rec.get("passed"):
                            passed += 1
                    else:
                        errs += 1
                    if done % 8 == 0 or done == len(jobs):
                        elapsed = time.perf_counter() - t_ep
                        print(
                            f"[{ep_name}] {done}/{len(jobs)} | pass={passed} err={errs} | "
                            f"pass_rate={passed / max(done - errs, 1):.1%} | elapsed={elapsed:.1f}s",
                            flush=True,
                        )

    build_summary(out_path, gold_path, summary_path)


if __name__ == "__main__":
    main()
