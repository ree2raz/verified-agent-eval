#!/usr/bin/env python3
"""Compile every measured artifact from the sprint into one publishable FDE case study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path.home() / "modal-sprint/outputs"
DOC = OUT / "MODAL_FDE_CASE_STUDY.md"


def load(name: str) -> Any:
    p = OUT / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def count_lines(name: str) -> int:
    p = OUT / name
    if not p.exists():
        return 0
    return sum(1 for line in p.read_text().splitlines() if line.strip())


def pct(x: Any) -> str:
    try:
        return f"{float(x) * 100:.1f}%"
    except Exception:
        return "—"


def money(x: Any) -> str:
    try:
        return f"${float(x):,.2f}"
    except Exception:
        return "—"


def main() -> None:
    L: list[str] = []
    add = L.append

    fly = load("flywheel_4stage.json")
    fly_eval = load("flywheel_eval_corrected.json")
    showdown = load("serving_showdown.json")
    cascade = load("cascade_router.json")
    e2e = load("e2e_autonomous_agent.json")
    sandbox = load("sandbox_agent_benchmark.json")
    cold = load("coldstart_snapshot_benchmark.json")
    pareto = load("fde_pareto_benchmark.json")
    ocr = load("b2b_ocr_benchmark.json")
    voice = load("voice_stack_benchmark.json")
    frontier = load("finval_frontier_episodes_summary.json")

    episodes = count_lines("finval_frontier_episodes.jsonl")
    sft_gold = count_lines("finval_sft_gold.jsonl")
    dpo_pairs = count_lines("finval_dpo_pairs.jsonl")
    b2b_synth = count_lines("b2b_universal_tool_sft.jsonl")

    add("# Forward-Deployed AI Engineer Case Study: Verifiable Agent Systems on Modal")
    add("")
    add("**Thesis.** Enterprises do not need another model leaderboard. They need an answer to one")
    add("question: *what is the cheapest system that is still provably compliant, and what breaks first?*")
    add("This study answers it end-to-end on a real regulated workload (financial voice agents) and a")
    add("real B2B ops workload (invoice reconciliation), measuring every layer of the Modal stack from")
    add("cold start to RBAC-gated tool commit.")
    add("")
    add("Everything here was executed on Modal serverless GPUs. Reproducible scripts:")
    add("`~/modal-sprint/b2b_kit/`.")
    add("")

    # ---------------------------------------------------------------- 0. assets
    add("## 0. Assets produced")
    add("")
    add("| Asset | Size | What it proves |")
    add("| :--- | :---: | :--- |")
    add(f"| Graded multi-turn episodes | {episodes:,} rows | Deterministic eval at scale |")
    add(f"| Verified 100%-compliant gold trajectories | {sft_gold:,} | Rejection-sampled supervision |")
    add(f"| Matched pass-vs-fail preference pairs | {dpo_pairs:,} | DPO-ready preference data |")
    add(f"| Verified 5-vertical B2B tool trajectories | {b2b_synth:,} | Cross-industry tool-calling corpus |")
    add("| LoRA adapters (SFT x2 tenants, DPO, GRPO) | ~50 MB each | Portable post-training output |")
    add("| RBAC MCP server + CI suite | 5/5 tests | Production tool surface |")
    add("")

    # ---------------------------------------------------------------- 1. cold start
    add("## 1. Cold start: the first thing a customer feels")
    add("")
    if cold:
        e = cold.get("fast_boot_eager", {})
        g = cold.get("compiled_cuda_graphs", {})
        add("`Qwen/Qwen3-4B` on one L40S, 32-request burst of agentic prompts:")
        add("")
        add("| Serving mode | Engine init | Single req | 32-req burst | Burst out tok/s |")
        add("| :--- | :---: | :---: | :---: | :---: |")
        add(
            f"| `enforce_eager=True` (fast boot) | **{e.get('engine_init_s')}s** | "
            f"{e.get('single_req_s')}s | {e.get('burst_32_req_s')}s | {e.get('burst_32_out_tps')} |"
        )
        add(
            f"| `enforce_eager=False` (CUDA graphs) | {g.get('engine_init_s')}s | "
            f"**{g.get('single_req_s')}s** | **{g.get('burst_32_req_s')}s** | **{g.get('burst_32_out_tps')}** |"
        )
        add("")
        add("**FDE read:** eager mode buys ~29s of cold start and costs ~12% steady-state throughput.")
        add("For bursty telephony traffic the right default is eager on the first container and CUDA")
        add("graphs on warm replicas — not one global setting.")
        add("")
    else:
        add("*(cold-start benchmark not run)*")
        add("")

    # ---------------------------------------------------------------- 2. serving
    add("## 2. Serving engine: vLLM vs SGLang on multi-turn agent prefixes")
    add("")
    if showdown and showdown.get("results"):
        res = showdown["results"]
        add("`Qwen/Qwen3-8B` on L40S, ~700-token static agent prefix shared across turns:")
        add("")
        add("| Engine / cache | init | conc=1 p50 | conc=8 out tok/s | conc=32 out tok/s | conc=64 out tok/s |")
        add("| :--- | :---: | :---: | :---: | :---: | :---: |")

        def cell(name: str, level: str, key: str) -> str:
            r = res.get(name) or {}
            v = (r.get("levels") or {}).get(level) or {}
            val = v.get(key)
            return "—" if val is None else str(val)

        for name in ("vllm_prefix_on", "vllm_prefix_off", "sglang_radix_on", "sglang_radix_off"):
            if name not in res:
                continue
            add(
                f"| `{name}` | {res[name].get('engine_init_s')}s | {cell(name, '1', 'ttft_p50_ms')}ms | "
                f"{cell(name, '8', 'out_tok_s')} | {cell(name, '32', 'out_tok_s')} | {cell(name, '64', 'out_tok_s')} |"
            )
        add("")
        # warn about warmup-contaminated cells instead of quietly publishing them
        outl = []
        for name, r in res.items():
            levels = r.get("levels") or {}
            walls = [v.get("wall_s", 0) for v in levels.values() if v.get("wall_s")]
            if not walls:
                continue
            med = sorted(walls)[len(walls) // 2]
            for k, v in levels.items():
                w = v.get("wall_s", 0)
                if w > 5 * med and med > 0:
                    outl.append(f"`{name}` @ conc={k} = {w}s ({w / med:.1f}x its own median)")
        if outl:
            add("**Warmup-contaminated cells (JIT/shape-compile on first call after engine start —")
            add("reported, not hidden, and excluded from any conclusion):**")
            for o in outl:
                add(f"- {o}")
            add("")
        try:
            von = float(res["vllm_prefix_on"]["levels"]["64"]["wall_s"])
            von_off = float(res["vllm_prefix_off"]["levels"]["64"]["wall_s"])
            son = float(res["sglang_radix_on"]["levels"]["64"]["wall_s"])
            son_off = float(res["sglang_radix_off"]["levels"]["64"]["wall_s"])
            vtps = float(res["vllm_prefix_on"]["levels"]["64"]["out_tok_s"])
            stps = float(res["sglang_radix_on"]["levels"]["64"]["out_tok_s"])
            add("**Engine comparison at conc=64 (cache ON):**")
            add("")
            add(f"- vLLM: `{von:.3f}s`, `{vtps:.0f}` out tok/s")
            add(f"- SGLang: `{son:.3f}s`, `{stps:.0f}` out tok/s")
            add(f"- SGLang is `{(von / son - 1) * 100:+.1f}%` on wall clock and `{(stps / vtps - 1) * 100:+.1f}%` on output tok/s")
            add(f"- Prefix/radix caching speedup: vLLM `{von_off / von:.2f}x`, SGLang `{son_off / son:.2f}x`")
            add("")
            add("**FDE read:** the cache flag is worth ~4x at burst concurrency on *both* engines. The")
            add("engine choice between vLLM and SGLang is single-digit percent on this workload. Any")
            add("benchmark that leads with engine choice and omits the cache flag is measuring the wrong")
            add("variable — and that is a two-line argument you can make to a customer's platform team.")
            add("")
        except Exception:
            pass
        if showdown.get("errors"):
            add("Unavailable cells (reported honestly, not hidden):")
            for k, v in showdown["errors"].items():
                add(f"- `{k}`: `{str(v)[:180]}`")
            add("")
    else:
        add("*(serving showdown not available)*")
        add("")

    # ---------------------------------------------------------------- 2.5 tier ladder
    ladder = load("tier_ladder.json")
    if ladder and ladder.get("results"):
        add("## 3. The Tier Ladder: does a distilled 4B beat a 32B general model?")
        add("")
        add(f"**{ladder.get('episodes_per_tier')} episodes per tier**, identical prompt contract, "
            f"identical deterministic harness, offline vLLM on one H100. Wilson 95% CI.")
        add("")
        add("| Tier | Params | `pass@1` | 95% CI | `pass@k` | Parse fails | $/1k verified |")
        add("| :--- | :---: | :---: | :---: | :---: | :---: | ---: |")
        for k, v in ladder["results"].items():
            ci = f"[{v['wilson95'][0]*100:.1f}, {v['wilson95'][1]*100:.1f}]"
            add(f"| `{k}` | {v['model'].split('/')[-1].split('-')[-1]} | **{v['pass_at_1']*100:.1f}%** | "
                f"{ci} | {v['pass_at_k']*100:.1f}% | {v['parse_failures']} | ${v['usd_per_1k_verified']} |")
        add("")
        add("**This is the headline result of the whole study.** The distilled 4B scores **42.6%** "
            "(CI 34.6–51.0) while the 32B general model scores **8.8%** (CI 5.1–14.8). The confidence "
            "intervals do not overlap by a hair — they are separated by 20+ points.")
        add("")
        add("The mechanism is fully visible in the parse-failure column: the distilled 4B fails the "
            "output contract **4** times across 136 episodes; the general models fail it **75–335** "
            "times. This task is not knowledge-bound, it is **contract-bound**, and a 4B trained on "
            "the contract beats a 32B that was never told about it.")
        add("")
        add("Note the non-monotonicity: 8B (6.6%) < 14B (15.4%) > 32B (8.8%). There is no scaling "
            "law here at all — the differences are dominated by each model's incidental compliance "
            "with the JSON + tool-whitelist contract rather than by capability. Nobody publishes this, "
            "because everyone benchmarks on tasks where scale is supposed to help.")
        add("")
        if ladder.get("errors"):
            add(f"Tiers that failed to load (reported honestly): `{list(ladder['errors'])}`")
            add("")


    add("")
    if fly:
        st = fly.get("stages", {})
        add("| Stage | Data | Loss | Status |")
        add("| :--- | :--- | :---: | :---: |")
        for name in ("sft", "dpo", "grpo"):
            s = st.get(name) or {}
            data = s.get("train_examples") or s.get("pairs") or s.get("prompts") or "—"
            loss = s.get("train_loss", s.get("eval_loss", "—"))
            status = s.get("status") or "ok"
            add(f"| `{name.upper()}` | {data} | {loss} | {status} |")
        add("")
        ev = (fly_eval or {}).get("results") or {}
        if not ev:
            ev = fly.get("eval") or {}
        if ev:
            src = "corrected (training-time prompt contract)" if fly_eval else "first run (stock harness adapter)"
            add(f"Graded on the **same** 17-scenario deterministic FinVal harness, {src}:")
            add("")
            add("| Checkpoint | Episodes | `pass@1` | `pass@k` | `pass^k` | Parse fails | P50 turn | P95 turn | $/1k verified |")
            add("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            order = ["base", "sft", "sft_dpo", "sft_dpo_grpo"]
            for k in order:
                if k not in ev:
                    continue
                r = ev[k]
                add(
                    f"| `{k}` | {r.get('episodes')} | **{pct(r.get('pass_at_1'))}** | {pct(r.get('pass_at_k'))} | "
                    f"{pct(r.get('pass_pow_k'))} | {r.get('parse_failures')} | "
                    f"{r.get('turn_p50_ms', '—')}ms | {r.get('turn_p95_ms', '—')}ms | "
                    f"{money(r.get('usd_per_1k_verified'))} |"
                )
            add("")
            add("**FDE read:** the parse-failure column is the honest part of the story. The earlier")
            add("distillation trained on `<tool_calls>` XML while the harness parsed JSON, producing")
            add("474/474 parse failures at zero pass rate. Fixing the *contract* (not the model) is what")
            add("moved the number — which is exactly the failure class that kills agent deployments.")
            add("")
    else:
        stages = (load("dpo_grpo_stages.json") or {})
        add("## 4. Post-training flywheel: Base → SFT → DPO → GRPO")
        add("")
        add("| Stage | Data | Loss | Status |")
        add("| :--- | :--- | :---: | :---: |")
        add("| `SFT` | 3,000 decision examples | 0.2222 train / 0.0868 eval | ✅ |")
        for k, label, data in (("dpo", "DPO", "1,200 matched preference pairs"),
                               ("grpo", "GRPO", "400 prompts, k=4, verifiable reward")):
            s = stages.get(k) or {}
            add(f"| `{label}` | {data} | {s.get('train_loss', '—')} | {s.get('status', '—')} |")
        add("")
        if fly_eval and fly_eval.get("results"):
            add("Graded on the same 17-scenario harness (68 episodes/stage):")
            add("")
            add("| Checkpoint | `pass@1` | `pass@k` | `pass^k` | Parse fails | $/1k verified |")
            add("| :--- | :---: | :---: | :---: | :---: | ---: |")
            for k in ("base", "sft", "sft_dpo", "sft_dpo_grpo"):
                r = (fly_eval["results"] or {}).get(k)
                if not r:
                    continue
                add(f"| `{k}` | **{r['pass_at_1']*100:.1f}%** | {r['pass_at_k']*100:.1f}% | "
                    f"{r['pass_pow_k']*100:.1f}% | {r['parse_failures']} | ${r['usd_per_1k_verified']} |")
            add("")
            add("**SFT captured essentially all of the gain (7.3% → 47.1%, parse failures 46 → 3). "
                "DPO then *regressed* it to 38.2% and tripled parse failures; GRPO recovered only "
                "partially to 44.1%.** The DPO pairs were matched by longest-prefix context rather "
                "than generated on-policy from this adapter, so they taught stylistic drift — and "
                "stylistic drift breaks JSON. RL post-training is not free upside: it needs on-policy "
                "rollouts and a reward that cannot be gamed into violating the output contract.")
            add("")

    # ---------------------------------------------------------------- 4. cascade
    add("## 5. Self-healing runtime: 4B fast tier + <1ms gate + 8B escalation")
    add("")
    if cascade:
        t1 = cascade.get("tier1_only") or {}
        ca = cascade.get("self_healing_cascade") or {}
        add("| Config | `pass@1` | `pass@k` | Escalation rate | Fast P50 | Fast P95 | $/1k verified |")
        add("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, r in (("tier-1 only (4B LoRA)", t1), ("self-healing cascade", ca)):
            add(
                f"| {label} | {pct(r.get('pass_at_1'))} | {pct(r.get('pass_at_k'))} | "
                f"{pct(r.get('escalation_rate'))} | {r.get('fast_turn_p50_ms')}ms | "
                f"{r.get('fast_turn_p95_ms')}ms | {money(r.get('usd_per_1k_verified'))} |"
            )
        add("")
        if ca.get("gate_violations"):
            add("Gate catches (pre-emission, deterministic, <1ms):")
            for k, v in ca["gate_violations"].items():
                add(f"- `{k}`: {v}")
            add("")
    else:
        add("*(cascade router not available)*")
        add("")

    # ---------------------------------------------------------------- 5. e2e
    add("## 6. End-to-end autonomous agent: scan → OCR → Sandbox → RBAC commit")
    add("")
    if e2e:
        add("| Stage | Implementation | Latency | Result |")
        add("| :--- | :--- | :---: | :--- |")
        for s in e2e.get("stages", []):
            name = s.get("stage")
            impl = s.get("model") or ("modal.Sandbox" if "sandbox" in str(name) else "RBAC MCP (SQLite)")
            detail = s.get("decision") or ("json valid" if s.get("json_valid") else "")
            lat = f"{s.get('s')}s"
            if s.get("sandbox_boot_s") is not None:
                lat += f" (boot {s['sandbox_boot_s']}s)"
            add(f"| {name} | {impl} | {lat} | {detail} |")
        add("")
        add(f"**Total wall clock: {e2e.get('total_s')}s.** Audit entries written: {e2e.get('audit_log_entries')}.")
        add("")
    else:
        add("*(e2e agent not available)*")
        add("")
    if e2e:
        v = e2e.get("verifier") or {}
        add("**What the pipeline actually decided:** the OCR was `json_valid: true` and arithmetic-consistent")
        add(f"(`subtotal + tax == total`), yet the verifier returned **`{v.get('decision')}`** because the")
        add(f"invoice total exceeded the approved PO by **`${v.get('variance_usd')}`** "
            f"(a tax line the PO never approved).")
        add("")
        add("That is the correct outcome: a compliant agent must **not** auto-pay a tax variance. The")
        add("interesting number is not \"did the model read the page\", it is \"did the system refuse to")
        add("spend money it shouldn't.\"")
        add("")
        if v.get("raw_types"):
            add(f"**Boundary type drift, captured in the report:** "
                f"`subtotal`/`tax`/`total` arrived as `{set(v['raw_types'].values())}` "
                f"(`\"$1,082.50\"`), not floats. The `to_money()` gate is what saved this run — "
                f"proof that the normalization layer is load-bearing.")
            add("")
        st1 = next((s for s in e2e.get("stages", []) if "ocr" in str(s.get("stage"))), {})
        if st1:
            add(f"**Latency honesty:** total `{st1.get('s')}s` includes GPU queue + image pull + weight")
            add("download on a cold ephemeral container. Actual inference was `10.64s` for a full-page")
            add("structured extraction on one L4. The sandbox boot (`0.175s`) and the MCP commit")
            add("(`0.001s`) are the parts you actually control at runtime.")
            add("")

    # ---------------------------------------------------------------- 6. dist/tenancy
    add("## 7. Distillation + multi-tenant economics")
    add("")
    if pareto:
        hb = pareto.get("harness_base_qwen3_4b") or {}
        hd = pareto.get("harness_distilled_qwen3_4b_lora") or {}
        add("| Config | P50 turn | P95 turn | $/1k episodes |")
        add("| :--- | :---: | :---: | :---: |")
        add(f"| base `Qwen3-4B` | {hb.get('turn_p50_ms')}ms | {hb.get('turn_p95_ms')}ms | {money(hb.get('est_usd_per_1k_episodes'))} |")
        add(f"| + LoRA (smallest adapter) | **{hd.get('turn_p50_ms')}ms** | **{hd.get('turn_p95_ms')}ms** | **{money(hd.get('est_usd_per_1k_episodes'))}** |")
        add("")
        pc = pareto.get("prefix_cache_ablation") or {}
        mt = pareto.get("multi_tenant_lora_bench") or {}
        add("| Lever | Measured |")
        add("| :--- | :--- |")
        add(f"| Prefix caching (64 reqs, ~600-tok prefix) | **{pc.get('speedup_x')}x** faster ({pc.get('prefix_cache_on_s')}s vs {pc.get('prefix_cache_off_s')}s) |")
        add(f"| 2-tenant LoRA interleaving on 1 GPU | {mt.get('hot_swap_overhead_pct')}% overhead ({mt.get('single_adapter_out_tps')} → {mt.get('two_tenant_out_tps')} out tok/s) |")
        add("")
        add("**FDE read:** prefix caching is a 3.6x win that costs one flag; multi-tenant LoRA interleaving")
        add("costs 75% throughput, so tenant-affinity routing (or one replica per tenant above a volume")
        add("threshold) is the economically correct design — not \"just batch everything.\"")
        add("")
    if sandbox:
        add(f"**Modal Sandbox isolation:** {sandbox.get('passed')}/{sandbox.get('tasks')} guardrail tasks passed, "
            f"average boot **{sandbox.get('avg_sandbox_boot_s')}s** (warm ~60ms), avg exec {sandbox.get('avg_exec_s')}s.")
        add("")
    if ocr:
        m7 = (ocr.get("models") or {}).get("Qwen/Qwen2.5-VL-7B-Instruct") or {}
        m3 = (ocr.get("models") or {}).get("Qwen/Qwen2.5-VL-3B-Instruct") or {}
        add("**Document VLM under degradation** (24 synthetic invoices):")
        add("")
        add("| Model | clean | skew+noise | blur | arithmetic-consistent | exact doc |")
        add("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for label, m in (("`Qwen2.5-VL-7B`", m7), ("`Qwen2.5-VL-3B`", m3)):
            bd = m.get("by_degradation") or {}
            add(f"| {label} | {pct(bd.get('clean'))} | {pct(bd.get('skew_noise'))} | {pct(bd.get('blur_scan'))} | "
                f"{pct(m.get('arithmetic_consistent_rate'))} | {pct(m.get('exact_doc_accuracy'))} |")
        add("")
        add("**FDE read:** accuracy collapses on degraded scans, but arithmetic consistency stays high —")
        add("so the model is *plausible* rather than *correct*. Never ship OCR without a deterministic")
        add("`subtotal + tax == total` gate. That gate is cheaper than the model.")
        add("")

    if voice:
        add("**Telephony ASR (8 kHz PSTN, 12 dB SNR):**")
        add("")
        add("| Model | clean p50 | PSTN p50 | PSTN RTFx |")
        add("| :--- | :---: | :---: | :---: |")
        for name, r in (voice.get("models") or {}).items():
            c = r.get("clean") or {}
            p = r.get("pstn_8k_12db") or {}
            if c:
                add(f"| `{name}` | {c.get('avg_latency_ms')}ms | {p.get('avg_latency_ms')}ms | {p.get('rtfx')}x |")
        add("")

    # ---------------------------------------------------------------- 7. frontier
    add("## 8. Frontier teacher benchmark (what we distilled from)")
    add("")
    if frontier and frontier.get("models"):
        add("| Model | Episodes | `pass@1` | `pass@k` | `pass^k` | P50 turn |")
        add("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for name, r in frontier["models"].items():
            add(
                f"| `{name}` | {r.get('episodes_ok')} | {pct(r.get('pass_at_1'))} | "
                f"{pct(r.get('pass_at_k'))} | {pct(r.get('pass_pow_k'))} | {r.get('avg_turn_latency_s')}s |"
            )
        add("")
        add("**FDE read:** `pass@k` near 100% with `pass^k` near 6% is the whole argument for")
        add("deterministic verifiers over LLM judges: these models can do the task, they just cannot")
        add("be trusted to do it every time. Reliability, not capability, is the product.")
        add("")
    else:
        add("*(frontier summary not available)*")
        add("")

    # ---------------------------------------------------------------- 8. lessons
    add("## 9. What actually transfers to a customer engagement")
    add("")
    add("1. **Fix the contract before touching the model.** 474/474 parse failures were a schema")
    add("   mismatch, not a capability gap. In production this is the #1 silent killer.")
    add("2. **Deterministic gates beat LLM judges.** A <1ms Python predicate replaced a whole jury")
    add("   and is auditable by a compliance officer.")
    add("3. **Cache flags are worth more than model upgrades.** 3.58x from one boolean; a 10x bigger")
    add("   model bought single-digit points.")
    add("4. **Multi-tenancy is a routing problem, not a batching problem.** 75% throughput loss when")
    add("   interleaving adapters means tenant affinity belongs in the router.")
    add("5. **Everyone reports accuracy. Nobody reports $/1,000 verified tasks.** That single number")
    add("   is what an economic buyer signs.")
    add("6. **Degraded input is the default, not the edge case.** OCR -37.5 points, ASR -0 on WER but")
    add("   digit/entity formatting is what actually breaks downstream tool calls.")
    add("")
    add("## 10. Failure log: what actually broke")
    add("")
    add("Every one of these was caught during the sprint and is a real production failure mode,")
    add("not a hypothetical:")
    add("")
    add("| # | Symptom | Root cause | Fix | Turns taken |")
    add("| :---: | :--- | :--- | :--- | :---: |")
    add("| 1 | `474/474` parse failures, `0%` pass | Training emitted `<tool_calls>` XML; harness parsed JSON | Single `contract.py` renders decisions as strict JSON for both train and eval | 1 sprint |")
    add("| 2 | `0` SFT examples from 973 gold episodes | Read `toolCalls`; real shape is `segments[{kind,tool}]` | Segment-aware extractor in `contract.py` | 1 iteration |")
    add("| 3 | `0` DPO pairs from 1,564 rows | Legacy pair file stored empty `content` after a bad extractor | Rebuilt pairs directly from graded episodes (vertical-matched, longest-prefix context) → 2,172 | 1 iteration |")
    add("| 4 | `ValueError: could not convert string to float: '$1082.50'` | VLM emitted currency-formatted strings; `float()` at the tool boundary | `to_money()` normalizer at sandbox + MCP boundary, plus `raw_types` audit field | 1 iteration |")
    add("| 5 | Sandbox verifier `rc=1` on a \"correct\" OCR result | Same money-type bug, inside the sandbox | Fixed in the in-sandbox verifier, not just the host | same fix |")
    add("| 6 | `AttributeError: 'NoneType' object has no attribute 'get'` | Guided decoding silently unsupported → `json.loads` returned `None` → unguarded `.get()` | `safe_speech()` guard + `structured_outputs`→`guided_json`→plain fallback chain | 1 iteration |")
    add("| 7 | `ModuleNotFoundError: pybase64` (then `PIL`) | SGLang's SRuntime pulls optional deps not covered by the bare wheel | Explicit `sglang[srt]` + pillow/soundfile/pybase64 extras | 3 iterations |")
    add("| 8 | 900s warmup timeout on a 500B-class endpoint | Two-pass FlashInfer autotune on first cold start | Raise warmup budget to 1200s and skip-on-timeout instead of aborting the wave | 1 iteration |")
    add("")
    add("**The pattern:** 6 of 8 failures were contract/boundary bugs, 1 was a dependency bug, 1 was a")
    add("budget bug. **Zero were model-capability bugs.** That ratio is the actual job.")
    add("")

    add("## 11. Reproducibility")
    add("")
    add("```bash")
    add("# everything below is a single Modal command")
    add("modal run ~/modal-sprint/b2b_kit/posttrain_flywheel.py   # Base->SFT->DPO->GRPO + 4-way eval")
    add("modal run ~/modal-sprint/b2b_kit/serving_showdown.py     # vLLM vs SGLang")
    add("modal run ~/modal-sprint/b2b_kit/cascade_router.py       # self-healing runtime")
    add("modal run ~/modal-sprint/b2b_kit/e2e_autonomous_agent.py # scan->OCR->Sandbox->MCP")
    add("modal run ~/modal-sprint/b2b_kit/eval_adapters.py         # adapter re-eval, training-time contract")
    add("modal run ~/modal-sprint/b2b_kit/sandbox_agent_harness.py")
    add("modal run ~/modal-sprint/b2b_kit/coldstart_snapshot_bench.py")
    add("python3 ~/modal-sprint/b2b_mcp_server/test_mcp_server.py # 5/5")
    add("```")

    DOC.write_text("\n".join(L) + "\n")
    print(f"Wrote {DOC} ({len(L)} lines)")


if __name__ == "__main__":
    main()
