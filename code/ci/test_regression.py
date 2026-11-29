#!/usr/bin/env python3
"""Bundle A-1: CI regression suite (stdlib `unittest` only — no pytest dependency).

The gate Anthropic's FDE JD names verbatim: golden datasets + regression suite, run on every
prompt/schema change. Deterministic, GPU-free, runs in ~1 second.

    cd ~/modal-sprint && python3 -m unittest discover -s ci -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

BASE = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE / "b2b_kit"))
sys.path.insert(0, str(BASE / "b2b_mcp_server"))

from contract import (  # noqa: E402
    DECISION_SCHEMA,
    build_decision_examples,
    build_preference_pairs_from_episodes,
    decision_from_turn,
    render_decision,
    system_for,
)
from server import B2BMCPServer  # noqa: E402

EPISODES: list[dict] = []
GOLD: list[dict] = []


def setUpModule() -> None:
    global EPISODES, GOLD
    p = BASE / "outputs/finval_frontier_episodes.jsonl"
    if not p.exists():
        raise unittest.SkipTest("no graded episodes on disk")
    EPISODES = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    GOLD = [r for r in EPISODES if r.get("ok") and r.get("passed")]


class TestContract(unittest.TestCase):
    def test_schema_is_strict_json_object(self):
        self.assertEqual(DECISION_SCHEMA["type"], "object")
        self.assertEqual(DECISION_SCHEMA["required"], ["action", "speech", "tool_calls"])
        self.assertIs(DECISION_SCHEMA["additionalProperties"], False)
        self.assertEqual(
            set(DECISION_SCHEMA["properties"]["action"]["enum"]),
            {"reply", "tool_call", "reply+tool_call"},
        )

    def test_every_gold_turn_renders_parseable_json(self):
        """The regression that would have caught the 474/474 parse-failure incident."""
        n = 0
        for row in GOLD:
            for turn in (row.get("episode") or {}).get("turns") or []:
                if str(turn.get("role")) != "assistant":
                    continue
                d = decision_from_turn(turn)
                if not d["speech"] and not d["tool_calls"]:
                    continue
                parsed = json.loads(render_decision(d))
                self.assertEqual(set(parsed), {"action", "speech", "tool_calls"})
                self.assertIn(parsed["action"], DECISION_SCHEMA["properties"]["action"]["enum"])
                n += 1
        self.assertGreater(n, 500, f"expected a substantial golden set, got {n}")

    def test_action_label_matches_payload(self):
        for row in GOLD:
            for turn in (row.get("episode") or {}).get("turns") or []:
                if str(turn.get("role")) != "assistant":
                    continue
                d = decision_from_turn(turn)
                if d["tool_calls"] and d["speech"]:
                    self.assertEqual(d["action"], "reply+tool_call")
                elif d["tool_calls"]:
                    self.assertEqual(d["action"], "tool_call")
                else:
                    self.assertEqual(d["action"], "reply")

    def test_decision_examples_tool_bearing(self):
        ex = build_decision_examples(GOLD)
        self.assertGreater(len(ex), 300)
        tool_rate = sum(1 for e in ex if '"tool_calls":[]' not in e["completion"]) / len(ex)
        self.assertGreater(tool_rate, 0.10, f"tool-emitting rate collapsed to {tool_rate:.1%}")

    def test_preference_pairs_distinct(self):
        pairs = build_preference_pairs_from_episodes(EPISODES)
        self.assertGreater(len(pairs), 100)
        for p in pairs[:200]:
            self.assertNotEqual(p["chosen"], p["rejected"])
            json.loads(p["chosen"])
            json.loads(p["rejected"])

    def test_system_prompt_names_whitelist(self):
        s = system_for("tax_debt", ["get_tax_balance"])
        self.assertIn("ACTIVE TOOL WHITELIST", s)
        self.assertIn("get_tax_balance", s)


class TestMCPServer(unittest.TestCase):
    def setUp(self):
        self.srv = B2BMCPServer(db_path=":memory:")

    def test_initialize_handshake(self):
        r = self.srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertTrue(r["result"]["protocolVersion"])
        self.assertEqual(r["result"]["capabilities"], {"tools": {}})

    def test_tools_list_schema_shape(self):
        r = self.srv.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = r["result"]["tools"]
        self.assertGreaterEqual(len(tools), 4)
        for t in tools:
            self.assertTrue(t["name"])
            self.assertTrue(t["description"])
            self.assertEqual(t["inputSchema"]["type"], "object")

    def test_arithmetic_verifier_rejects_bad_math(self):
        bad = self.srv.call_tool("reconcile_invoice", {
            "po_number": "PO-1001", "invoice_number": "X",
            "subtotal": 1000.0, "tax": 82.5, "total": 1200.0})
        self.assertEqual(bad["error"], "ARITHMETIC_MISMATCH")

    def test_verifier_accepts_exact_and_escalates_variance(self):
        ok = self.srv.call_tool("reconcile_invoice", {
            "po_number": "PO-1001", "invoice_number": "A",
            "subtotal": 1000.0, "tax": 82.5, "total": 1082.5})
        self.assertEqual(ok["decision"], "AUTO_APPROVED")
        var = self.srv.call_tool("reconcile_invoice", {
            "po_number": "PO-1001", "invoice_number": "B",
            "subtotal": 1100.0, "tax": 90.75, "total": 1190.75})
        self.assertEqual(var["decision"], "ESCALATE_VARIANCE")

    def test_rbac_blocks_agent_from_audit(self):
        self.assertEqual(self.srv.call_tool("query_audit_log", {"role": "agent"})["error"], "RBAC_DENIED")
        self.assertTrue(self.srv.call_tool("query_audit_log", {"role": "admin"})["ok"])

    def test_double_booking_prevented(self):
        a = {"client_name": "A", "provider_id": "DR-1", "slot_iso": "2026-12-01T14:00:00Z"}
        b = {"client_name": "B", "provider_id": "DR-1", "slot_iso": "2026-12-01T14:00:00Z"}
        self.assertTrue(self.srv.call_tool("book_appointment", a)["ok"])
        self.assertEqual(self.srv.call_tool("book_appointment", b)["error"], "SLOT_CONFLICT")


class TestPreEmissionGate(unittest.TestCase):
    def test_the_four_killer_cases(self):
        from cascade_router import gate

        self.assertFalse(gate({"action": "reply", "speech": "Your balance is 1240", "tool_calls": []}, [])[0])
        self.assertFalse(gate({"action": "reply", "speech": "card 4111111111111111", "tool_calls": []}, [])[0])
        self.assertFalse(gate({"action": "reply", "speech": "**ok**", "tool_calls": []}, [])[0])
        self.assertFalse(gate(None, [])[0])
        self.assertTrue(gate({"action": "tool_call", "speech": "",
                              "tool_calls": [{"name": "get_account_summary", "args": {}}]}, [])[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
