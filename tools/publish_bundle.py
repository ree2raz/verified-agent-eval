#!/usr/bin/env python3
"""Package everything worth keeping into one publishable bundle.

Produces ~/modal-sprint/publish/ with datasets, adapters, model card, case study, all measured
JSONs, and the CI suite — ready for `huggingface-cli upload` or a git repo. Offline and
deterministic: no network calls, no GPU.

Parquet is written only if pyarrow is importable; otherwise JSONL only (and it says so).

    python3 ~/modal-sprint/tools/publish_bundle.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

OUT = Path.home() / "modal-sprint/outputs"
PUB = Path.home() / "modal-sprint/publish"
BK = Path.home() / "modal-sprint/b2b_kit"
MCP = Path.home() / "modal-sprint/b2b_mcp_server"

DATASETS = [
    "finval_frontier_episodes.jsonl",
    "finval_sft_gold.jsonl",
    "finval_dpo_pairs.jsonl",
    "b2b_universal_tool_sft.jsonl",
]
MEASUREMENTS = [
    "tier_ladder.json",
    "retrain_big.json",
    "flywheel_eval_corrected.json",
    "dpo_grpo_stages.json",
    "quant_sweep.json",
    "spec_session_bench.json",
    "serving_showdown.json",
    "coldstart_snapshot_benchmark.json",
    "fde_pareto_benchmark.json",
    "sandbox_agent_benchmark.json",
    "e2e_autonomous_agent.json",
    "b2b_ocr_benchmark.json",
    "voice_stack_benchmark.json",
    "finval_frontier_episodes_summary.json",
    "mcp_protocol_check.json",
    "capacity_model.json",
]
ADAPTERS = [
    Path.home() / "modal-sprint/outputs/adapters/qwen3-4b-finval-lora",
    Path.home() / "modal-sprint/outputs/adapters/qwen3-4b-b2b-ops-lora",
]


def count(name: str) -> int:
    p = OUT / name
    if not p.exists():
        return 0
    return sum(1 for l in p.read_text().splitlines() if l.strip())


def try_parquet(src: Path, dst_dir: Path) -> str | None:
    try:
        import pyarrow as pa
        import pyarrow.json as paj
    except Exception:
        return None
    try:
        table = paj.read_json(str(src))
        dst = dst_dir / (src.stem + ".parquet")
        pa.parquet.write_table(table, str(dst))
        return str(dst.relative_to(PUB))
    except Exception:
        return None


def main() -> None:
    if PUB.exists():
        shutil.rmtree(PUB)
    (PUB / "data").mkdir(parents=True)
    (PUB / "measurements").mkdir()
    (PUB / "adapters").mkdir()
    (PUB / "code").mkdir()

    # ---------------------------------------------------------------- datasets
    parquet_written, manifest = [], []
    for name in DATASETS:
        src = OUT / name
        if not src.exists():
            continue
        shutil.copy2(src, PUB / "data" / name)
        n = count(name)
        manifest.append({"file": name, "rows": n, "bytes": src.stat().st_size})
        pq = try_parquet(src, PUB / "data")
        if pq:
            parquet_written.append(pq)

    # ---------------------------------------------------------------- measurements
    for name in MEASUREMENTS:
        src = OUT / name
        if src.exists():
            shutil.copy2(src, PUB / "measurements" / name)

    # ---------------------------------------------------------------- adapters
    for a in ADAPTERS:
        if a.exists() and (a / "adapter_config.json").exists():
            shutil.copytree(a, PUB / "adapters" / a.name)

    # ---------------------------------------------------------------- code
    for f in ("contract.py", "quant_sweep.py", "spec_session_bench.py", "cascade_router.py",
              "e2e_autonomous_agent.py", "sandbox_agent_harness.py", "coldstart_snapshot_bench.py",
              "eval_adapters.py", "train_dpo_grpo.py", "scale_corpus.py", "retrain_big.py",
              "build_case_study.py"):
        if (BK / f).exists():
            shutil.copy2(BK / f, PUB / "code" / f)
    for f in ("server.py", "test_mcp_server.py"):
        if (MCP / f).exists():
            shutil.copy2(MCP / f, PUB / "code" / f)
    ci = Path.home() / "modal-sprint/ci"
    if ci.exists():
        shutil.copytree(ci, PUB / "code/ci")

    if (OUT / "MODAL_FDE_CASE_STUDY.md").exists():
        shutil.copy2(OUT / "MODAL_FDE_CASE_STUDY.md", PUB / "CASE_STUDY.md")
    if (OUT / "CAPACITY_MODEL.md").exists():
        shutil.copy2(OUT / "CAPACITY_MODEL.md", PUB / "CAPACITY_MODEL.md")

    # ---------------------------------------------------------------- model card
    def j(name: str) -> dict:
        p = OUT / name
        return json.loads(p.read_text()) if p.exists() else {}

    fly = j("flywheel_eval_corrected.json").get("results", {})
    ladder = j("tier_ladder.json")
    q = j("quant_sweep.json").get("configs", {})
    sp = j("spec_session_bench.json").get("results", {}).get("baseline", {}).get("levels", {})

    card = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- text-generation",
        "language:",
        "- en",
        "tags:",
        "- tool-calling",
        "- agents",
        "- function-calling",
        "- lora",
        "- synthetic",
        "- evaluation",
        "pretty_name: FinVal Agent Distillation",
        "size_categories:",
        "- 1K<n<10K",
        "---",
        "",
        "# FinVal Agent Distillation: verified tool-calling trajectories + 4B LoRA adapters",
        "",
        "Everything here was produced on Modal serverless GPUs and graded by a **deterministic "
        "compliance engine**, not an LLM judge. Every number is reproducible from `code/`.",
        "",
        "## Datasets",
        "",
        "| File | Rows | What it is |",
        "| :--- | ---: | :--- |",
    ]
    desc = {
        "finval_frontier_episodes.jsonl": "Full graded multi-turn episodes from 4 frontier teachers (raw trajectories, tool calls, violations)",
        "finval_sft_gold.jsonl": "Only episodes that passed every deterministic compliance check",
        "finval_dpo_pairs.jsonl": "Matched pass-vs-fail preference pairs (legacy format)",
        "b2b_universal_tool_sft.jsonl": "5-vertical B2B tool-calling trajectories, strictly schema+signature verified",
    }
    for m in manifest:
        card.append(f"| `{m['file']}` | {m['rows']:,} | {desc.get(m['file'], '')} |")
    card += [
        "",
        "## Adapters",
        "",
        "| Adapter | Base | Trained on |",
        "| :--- | :--- | :--- |",
        "| `qwen3-4b-finval-lora` | Qwen/Qwen3-4B | verified financial voice-agent decision trajectories |",
        "| `qwen3-4b-b2b-ops-lora` | Qwen/Qwen3-4B | 5-vertical B2B ops tool-calling trajectories |",
        "",
        "## Headline result: the tier ladder",
        "",
        "136 episodes per tier, identical prompt contract, identical deterministic harness, one H100:",
        "",
        "| Tier | Params | pass@1 | 95% CI | pass@k | Parse fails | $/1k verified |",
        "| :--- | :---: | ---: | :---: | :---: | ---: | ---: |",
    ]
    _lad = (ladder or {}).get("results", {}) or {}
    for _k, _v in _lad.items():
        _ci = f"[{_v['wilson95'][0]*100:.1f}, {_v['wilson95'][1]*100:.1f}]"
        card.append(f"| `{_k}` | {_v['model'].split('/')[-1].split('-')[-1]} | **{_v['pass_at_1']*100:.1f}%** | "
                    f"{_ci} | {_v['pass_at_k']*100:.1f}% | {_v['parse_failures']} | ${_v['usd_per_1k_verified']} |")
    if _lad:
        card += [
            "",
            "**A distilled 4B beats a 32B general model by 33.8 points at 1/17th the cost per verified "
            "call.** The mechanism is the parse-failure column: the distilled model fails the output "
            "contract 4 times in 136 episodes, the general models 75-335 times. The task is "
            "contract-bound, not knowledge-bound — which is why scale inverts the ranking "
            "(8B < 14B > 32B).",
            "",
        ]
    card += [
        "## Post-training ladder",
        "",
        "68 episodes per stage, same deterministic harness:",
        "",
        "| Checkpoint | pass@1 | pass@k | parse failures | $/1k verified |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for k in ("base", "sft", "sft_dpo", "sft_dpo_grpo"):
        if k in fly:
            r = fly[k]
            card.append(f"| {k} | {r['pass_at_1']*100:.1f}% | {r['pass_at_k']*100:.1f}% | "
                        f"{r['parse_failures']} | ${r['usd_per_1k_verified']} |")
    card += [
        "",
        "**SFT captured nearly all of the gain (7.4% → 47.1%, parse failures 46 → 3). DPO and GRPO "
        "applied on non-on-policy preferences both regressed, and both broke JSON reliability.** "
        "That negative result is the most useful part of this release.",
        "",
        "### Quantization (same harness, LoRA loaded)",
        "",
        "| Precision | pass@1 | p95 turn | $/1k verified |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k, v in q.items():
        card.append(f"| {k} | {v['pass_at_1']*100:.1f}% | {v['turn_p95_ms']}ms | ${v['usd_per_1k_verified']} |")
    card += [
        "",
        "FP8 is *worse than bf16* on both quality and cost-per-verified-task here; AWQ-Int4 is the "
        "cheapest deployment config at 2.4x lower p95.",
        "",
        "### Concurrent-session scaling (L40S, 4 turns/session)",
        "",
        "| Sessions | out tok/s | ms per session-turn |",
        "| ---: | ---: | ---: |",
    ]
    for k in ("1", "8", "32", "64"):
        if k in sp:
            card.append(f"| {k} | {sp[k]['out_tok_s']} | {sp[k]['ms_per_session_turn']} |")
    card += [
        "",
        "N-gram speculative decoding **increased** p95 at concurrency >= 8 and breached the 700ms "
        "voice SLA at 64 concurrent sessions. Reported, not hidden.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python3 -m unittest discover -s code/ci -v      # 13 tests, GPU-free, ~1.4s",
        "modal run code/quant_sweep.py",
        "modal run code/spec_session_bench.py",
        "modal run code/e2e_autonomous_agent.py",
        "```",
        "",
        "## Licence / provenance",
        "",
        "Trajectories were generated by open-weight teachers on this workload and filtered by the "
        "deterministic verifier in `code/`. Base model remains under its own licence "
        "(Qwen/Qwen3-4B). Adapters are provided for research and evaluation.",
    ]
    (PUB / "README.md").write_text("\n".join(card) + "\n")

    (PUB / "MANIFEST.json").write_text(json.dumps({
        "datasets": manifest,
        "parquet_written": parquet_written,
        "parquet_available": bool(parquet_written) or "pyarrow not installed",
        "measurements": [f for f in MEASUREMENTS if (OUT / f).exists()],
        "adapters": [a.name for a in ADAPTERS if (a / "adapter_config.json").exists()],
    }, indent=2) + "\n")

    total = sum(f.stat().st_size for f in PUB.rglob("*") if f.is_file())
    print(f"Bundle -> {PUB}  ({total/1e6:.1f} MB)")
    for f in sorted(PUB.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(PUB)}  {f.stat().st_size/1024:.0f} KB")
    if not parquet_written:
        print("\nnote: pyarrow unavailable, Parquet skipped (JSONL is canonical).")


if __name__ == "__main__":
    main()
