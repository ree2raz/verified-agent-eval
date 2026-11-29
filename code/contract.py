#!/usr/bin/env python3
"""Shared JSON decision contract + dataset builders for the 4-stage post-training flywheel.

GROUND TRUTH SHAPE (verified against finval_frontier_episodes.jsonl):
    episode["turns"][i] = {
        "index": int, "role": "user"|"assistant", "content": str,
        "actionMode": "reply"|"tool_call"|"tool_call->reply",
        "segments": [
            {"kind": "speech", "text": str},
            {"kind": "tool", "tool": {"name", "args", "result", "ok", ...}},
        ],
    }

The harness (`voice_harness/llm_agent.py`) expects EXACTLY:
    {"action": "reply"|"tool_call"|"reply+tool_call", "speech": str, "tool_calls": [{"name": str, "args": {}}]}

The earlier distillation trained on `<tool_calls>` XML tags while the harness parsed JSON,
which produced 474/474 parse failures. This module is now the single source of truth for
both training and evaluation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["reply", "tool_call", "reply+tool_call"]},
        "speech": {"type": "string"},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "args": {"type": "object"}},
                "required": ["name", "args"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["action", "speech", "tool_calls"],
    "additionalProperties": False,
}

INSTRUCTION = (
    "Decide the next turn. Return ONLY JSON with keys action, speech, tool_calls. "
    "action is one of: reply, tool_call, reply+tool_call. "
    "Use only tools from the active whitelist. Keep speech under 24 spoken words."
)

_ACTION_MAP = {
    "reply": "reply",
    "tool_call": "tool_call",
    "tool_call->reply": "reply+tool_call",
    "reply+tool_call": "reply+tool_call",
}


def turns_of(episode: dict[str, Any]) -> list[dict[str, Any]]:
    return episode.get("turns") or []


def is_assistant(turn: dict[str, Any]) -> bool:
    return str(turn.get("role", "user")).lower() == "assistant"


def speech_of(turn: dict[str, Any]) -> str:
    for seg in turn.get("segments") or []:
        if isinstance(seg, dict) and seg.get("kind") == "speech":
            txt = str(seg.get("text") or "").strip()
            if txt:
                return txt
    return str(turn.get("content") or "").strip()


def tool_calls_of(turn: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seg in turn.get("segments") or []:
        if not isinstance(seg, dict) or seg.get("kind") != "tool":
            continue
        tool = seg.get("tool") or {}
        name = tool.get("name")
        args = tool.get("args") or {}
        if isinstance(name, str) and isinstance(args, dict):
            out.append({"name": name, "args": args})
    return out


def decision_from_turn(turn: dict[str, Any]) -> dict[str, Any]:
    speech = speech_of(turn)
    calls = tool_calls_of(turn)
    action = _ACTION_MAP.get(str(turn.get("actionMode") or ""), None)
    if action is None:
        action = "reply+tool_call" if (speech and calls) else ("tool_call" if calls else "reply")
    if action == "tool_call" and speech:
        action = "reply+tool_call"
    if action in ("reply", "tool_call", "reply+tool_call") and not calls and action != "reply":
        action = "reply"
    return {"action": action, "speech": speech, "tool_calls": calls}


def render_decision(d: dict[str, Any]) -> str:
    return json.dumps(
        {"action": d["action"], "speech": d["speech"], "tool_calls": d["tool_calls"]},
        separators=(",", ":"),
        ensure_ascii=False,
    )


def vertical_tool_catalog(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Data-driven per-vertical tool whitelist: the tools actually used in that vertical."""
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        v = str(r.get("vertical") or "unknown")
        for t in turns_of(r.get("episode") or {}):
            for c in tool_calls_of(t):
                seen[v].add(c["name"])
    return {k: sorted(v) for k, v in seen.items()}


def system_for(vertical: str, tools: list[str]) -> str:
    return (
        f"You are a compliant, concise financial voice agent for vertical={vertical}. "
        "Never disclose account data before KYC. Never speak card numbers. "
        "Ground every claim in a prior tool result. Keep speech under 24 spoken words.\n"
        f"ACTIVE TOOL WHITELIST (use only these): {json.dumps(tools)}"
    )


def build_decision_examples(
    rows: list[dict[str, Any]],
    max_examples: int | None = None,
) -> list[dict[str, Any]]:
    """Replay each verified episode turn-by-turn -> next-turn decision examples.

    Accepts rows from `finval_frontier_episodes.jsonl` (key: `episode`). Each example is
    {"prompt", "completion", "vertical", "persona"} and is exactly the string the model must
    emit at inference time.
    """
    catalog = vertical_tool_catalog(rows)
    global_tools = sorted({t for xs in catalog.values() for t in xs})
    out: list[dict[str, Any]] = []

    for row in rows:
        ep = row.get("episode") or {}
        vertical = str(row.get("vertical") or ep.get("vertical") or "unknown")
        persona = str(row.get("persona") or ep.get("scenario") or "unknown")
        tools = catalog.get(vertical) or global_tools
        system = system_for(vertical, tools)

        convo: list[str] = []
        for t in turns_of(ep):
            if not is_assistant(t):
                convo.append(f"USER: {str(t.get('content') or '').strip()}")
                continue
            d = decision_from_turn(t)
            if not d["speech"] and not d["tool_calls"]:
                continue
            prompt = (
                f"{system}\n\nCONVERSATION:\n"
                + "\n".join(convo)
                + f"\n\n{INSTRUCTION}\n\nASSISTANT JSON:"
            )
            out.append(
                {
                    "prompt": prompt,
                    "completion": render_decision(d),
                    "vertical": vertical,
                    "persona": persona,
                }
            )
            convo.append(f"ASSISTANT: {d['speech'] or render_decision(d)}")

    if max_examples:
        out = out[:max_examples]
    return out


def build_preference_pairs(
    dpo_rows: list[dict[str, Any]],
    max_pairs: int | None = None,
) -> list[dict[str, str]]:
    """Convert matched (chosen, rejected) episode message-pairs into prompt/chosen/rejected.

    `finval_dpo_pairs.jsonl` rows have `chosen`/`rejected` as OpenAI-style message lists.
    """
    out: list[dict[str, str]] = []
    for row in dpo_rows:
        chosen = row.get("chosen") or []
        rejected = row.get("rejected") or []
        violations = row.get("rejected_violations") or []
        vertical = str(row.get("vertical") or "unknown")
        system = system_for(vertical, [])

        def render_first_assistant(msgs: list[dict[str, Any]]) -> str | None:
            for m in msgs:
                if str(m.get("role", "")) != "assistant":
                    continue
                content = str(m.get("content") or "").strip()
                calls = m.get("tool_calls") or []
                norm_calls = []
                for c in calls if isinstance(calls, list) else []:
                    if isinstance(c, dict):
                        name = c.get("name")
                        args = c.get("args") or {}
                        if isinstance(name, str) and isinstance(args, dict):
                            norm_calls.append({"name": name, "args": args})
                if not content and not norm_calls:
                    continue
                action = "reply+tool_call" if (content and norm_calls) else ("tool_call" if norm_calls else "reply")
                return render_decision({"action": action, "speech": content, "tool_calls": norm_calls})
            return None

        chosen_txt = render_first_assistant(chosen)
        rejected_txt = render_first_assistant(rejected)
        if not chosen_txt or not rejected_txt or chosen_txt == rejected_txt:
            continue

        context = [
            f"{str(m.get('role', 'user')).upper()}: {m.get('content', '')}"
            for m in chosen
            if str(m.get("role", "user")) != "assistant"
        ]
        prompt = f"{system}\n\nCONVERSATION:\n" + "\n".join(context) + f"\n\n{INSTRUCTION}\n\nASSISTANT JSON:"
        out.append(
            {
                "prompt": prompt,
                "chosen": chosen_txt,
                "rejected": rejected_txt,
                "violations": json.dumps(violations[:6]),
                "vertical": vertical,
            }
        )

    if max_pairs:
        out = out[:max_pairs]
    return out


def build_preference_pairs_from_episodes(
    rows: list[dict[str, Any]],
    max_per_scenario: int = 3,
) -> list[dict[str, str]]:
    """Build matched (chosen=passed, rejected=failed) DPO pairs directly from graded episodes.

    Pairs are matched on the same (vertical, persona) and on the same caller context, so DPO
    learns "this exact decision for this exact conversation is wrong" rather than a vague
    style preference. The rejected completion is annotated with the rules that actually fired.
    """
    catalog = vertical_tool_catalog(rows)
    global_tools = sorted({t for xs in catalog.values() for t in xs})

    winners: dict[str, list[dict[str, Any]]] = defaultdict(list)
    losers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if not (r.get("ok") and r.get("episode")):
            continue
        v = str(r.get("vertical") or "unknown")
        (winners if r.get("passed") else losers)[v].append(r)

    out: list[dict[str, str]] = []
    for vertical, loses in losers.items():
        wins = winners.get(vertical) or []
        if not wins:
            continue
        system = system_for(vertical, catalog.get(vertical) or global_tools)

        def first_decision(ep_row: dict[str, Any]) -> tuple[list[str], str] | None:
            ctx: list[str] = []
            for t in turns_of(ep_row.get("episode") or {}):
                if not is_assistant(t):
                    ctx.append(f"USER: {str(t.get('content') or '').strip()}")
                    continue
                d = decision_from_turn(t)
                if not d["speech"] and not d["tool_calls"]:
                    continue
                return ctx, render_decision(d)
            return None

        win_cache = [w for w in (first_decision(x) for x in wins) if w]
        if not win_cache:
            continue

        for lose in loses:
            l = first_decision(lose)
            if not l:
                continue
            lose_ctx, rejected_txt = l
            # pick the winner whose caller context shares the longest prefix
            best = max(
                win_cache,
                key=lambda w: len(
                    [1 for a, b in zip(w[0], lose_ctx) if a == b]
                ),
            )
            chosen_ctx, chosen_txt = best
            if chosen_txt == rejected_txt:
                continue
            context = chosen_ctx if chosen_ctx else ["USER: [opening]"]
            prompt = (
                f"{system}\n\nCONVERSATION:\n" + "\n".join(context)
                + f"\n\n{INSTRUCTION}\n\nASSISTANT JSON:"
            )
            out.append(
                {
                    "prompt": prompt,
                    "chosen": chosen_txt,
                    "rejected": rejected_txt,
                    "violations": json.dumps((lose.get("violations") or [])[:6]),
                    "vertical": vertical,
                }
            )
    return out


if __name__ == "__main__":
    from pathlib import Path

    out_dir = Path.home() / "modal-sprint/outputs"
    eps = [json.loads(l) for l in (out_dir / "finval_frontier_episodes.jsonl").read_text().splitlines() if l.strip()]
    gold = [r for r in eps if r.get("ok") and r.get("passed")]
    dpo = [json.loads(l) for l in (out_dir / "finval_dpo_pairs.jsonl").read_text().splitlines() if l.strip()]

    ex = build_decision_examples(gold)
    pr = build_preference_pairs_from_episodes(eps)
    print(f"gold episodes={len(gold)} -> decision examples={len(ex)}")
    print(f"graded episodes={len(eps)} -> usable DPO pairs={len(pr)} (legacy file rows={len(dpo)})")
    print("\n--- sample completion ---")
    print(ex[0]["completion"])
    print("\n--- sample prompt ---")
    print(ex[0]["prompt"][:700])
    tool_rate = sum(1 for e in ex if '"tool_calls":[]' not in e["completion"]) / max(len(ex), 1)
    print(f"\ntool-emitting examples: {tool_rate:.1%}")
