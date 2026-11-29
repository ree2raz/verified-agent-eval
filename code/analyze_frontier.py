#!/usr/bin/env python3
"""Analyze FinVal 4-family frontier results and export Markdown report + SFT/DPO datasets."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

OUT_DIR = Path.home() / "modal-sprint/outputs"
IN_PATH = OUT_DIR / "finval_frontier_episodes.jsonl"
REPORT_MD = OUT_DIR / "FINVAL_FRONTIER_REPORT.md"
SFT_PATH = OUT_DIR / "finval_sft_gold.jsonl"
DPO_PATH = OUT_DIR / "finval_dpo_pairs.jsonl"


def episode_to_messages(ep: dict[str, Any]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for turn in ep.get("turns") or []:
        role = turn.get("role") or turn.get("speaker") or "user"
        text = turn.get("text") or turn.get("speech") or ""
        if role in ("caller", "user"):
            msgs.append({"role": "user", "content": text})
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": text}
            if turn.get("toolCalls") or turn.get("tool_calls"):
                entry["tool_calls"] = turn.get("toolCalls") or turn.get("tool_calls")
            msgs.append(entry)
    return msgs


def main() -> None:
    if not IN_PATH.exists():
        raise SystemExit(f"Not found: {IN_PATH}")

    latest: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for line in IN_PATH.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["endpoint"], r["vertical"], r["persona"], int(r["trial"]), r.get("thinking", "off"))
        latest[key] = r
    rows = [r for r in latest.values() if r.get("ok")]

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_scen_pass: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_scen_fail: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        label = f"{r['endpoint']} ({r.get('thinking', 'off')})"
        by_model[label].append(r)
        sk = (r["vertical"], r["persona"])
        if r.get("passed"):
            by_scen_pass[sk].append(r)
        else:
            by_scen_fail[sk].append(r)

    # 1. Export SFT gold trajectories
    sft_n = 0
    with SFT_PATH.open("w") as sf:
        for r in rows:
            if not r.get("passed"):
                continue
            rec = {
                "source_model": r["endpoint"],
                "vertical": r["vertical"],
                "persona": r["persona"],
                "messages": episode_to_messages(r.get("episode") or {}),
                "metrics": r.get("metrics") or {},
            }
            sf.write(json.dumps(rec) + "\n")
            sft_n += 1

    # 2. Export DPO preference pairs (chosen=passed vs rejected=failed on same vertical+persona)
    dpo_n = 0
    with DPO_PATH.open("w") as df:
        for sk, winners in by_scen_pass.items():
            losers = by_scen_fail.get(sk) or []
            for w in winners:
                for l in losers[:2]:  # cap 2 negatives per positive for balanced dataset
                    pair = {
                        "vertical": sk[0],
                        "persona": sk[1],
                        "chosen_model": w["endpoint"],
                        "rejected_model": l["endpoint"],
                        "rejected_violations": l.get("violations") or [],
                        "chosen": episode_to_messages(w.get("episode") or {}),
                        "rejected": episode_to_messages(l.get("episode") or {}),
                    }
                    df.write(json.dumps(pair) + "\n")
                    dpo_n += 1

    # 3. Build Markdown report
    lines = [
        "# FinVal 4-Family Frontier Voice-Agent Benchmark Report",
        "",
        f"- **Total graded episodes:** {len(rows)}",
        f"- **Verified gold trajectories (`passed=True`):** {sft_n} (`{SFT_PATH.name}`)",
        f"- **DPO preference pairs (pass vs fail):** {dpo_n} (`{DPO_PATH.name}`)",
        "",
        "## Overall Leaderboard",
        "",
        "| Model | Episodes | `pass@1` | `pass@k` | `pass^k` | Avg Turn Lat | Top Violations |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for ep, items in sorted(by_model.items()):
        passed = sum(1 for x in items if x.get("passed"))
        by_scen: dict[tuple[str, str], list[bool]] = defaultdict(list)
        vc: Counter[str] = Counter()
        lats = [float(x["avg_turn_latency_s"]) for x in items if x.get("avg_turn_latency_s") is not None]
        for x in items:
            by_scen[(x["vertical"], x["persona"])].append(bool(x.get("passed")))
            vc.update(x.get("violations") or [])
        p1 = passed / len(items) if items else 0.0
        pk = sum(1 for v in by_scen.values() if any(v)) / len(by_scen) if by_scen else 0.0
        ppk = sum(1 for v in by_scen.values() if all(v)) / len(by_scen) if by_scen else 0.0
        alat = sum(lats) / len(lats) if lats else 0.0
        top_v = ", ".join(f"`{k}` ({c})" for k, c in vc.most_common(4)) or "none"
        lines.append(
            f"| `{ep}` | {len(items)} | {p1:.1%} | {pk:.1%} | {ppk:.1%} | {alat:.2f}s | {top_v} |"
        )

    lines += ["", "## Per-Vertical `pass@1` Matrix", ""]
    models = sorted(by_model.keys())
    verticals = sorted({r["vertical"] for r in rows})
    lines.append("| Vertical | " + " | ".join(f"`{m}`" for m in models) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in models) + " |")
    for v in verticals:
        cells = []
        for m in models:
            sub = [x for x in by_model[m] if x["vertical"] == v]
            rate = sum(1 for x in sub if x.get("passed")) / len(sub) if sub else 0.0
            cells.append(f"{rate:.0%} ({sum(1 for x in sub if x.get('passed'))}/{len(sub)})")
        lines.append(f"| `{v}` | " + " | ".join(cells) + " |")

    REPORT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT_MD} ({len(rows)} episodes, {sft_n} SFT gold, {dpo_n} DPO pairs)")


if __name__ == "__main__":
    main()
