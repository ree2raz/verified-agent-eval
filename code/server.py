#!/usr/bin/env python3
"""Track B: Production-Grade B2B MCP Server with RBAC, Deterministic Verifiers & Audit Logs.

Exposes enterprise tools over JSON-RPC 2.0 (MCP stdio protocol) backed by SQLite:
  - reconcile_invoice: 3-way PO/invoice match + strict arithmetic verifier
  - book_appointment: conflict-checked slot booking
  - qualify_crm_lead: deterministic BANT scoring & AE routing
  - query_audit_log: admin-only RBAC-gated audit trail

Usage:
    python3 ~/modal-sprint/b2b_mcp_server/server.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_DB = Path.home() / "modal-sprint/b2b_mcp_server/b2b_ops.db"

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "agent": {"reconcile_invoice", "book_appointment", "qualify_crm_lead"},
    "finance": {"reconcile_invoice", "query_audit_log"},
    "admin": {"reconcile_invoice", "book_appointment", "qualify_crm_lead", "query_audit_log"},
}

TOOL_DEFS = [
    {
        "name": "reconcile_invoice",
        "description": "3-way PO/invoice reconciliation with deterministic subtotal+tax=total check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "po_number": {"type": "string"},
                "invoice_number": {"type": "string"},
                "subtotal": {"type": "number"},
                "tax": {"type": "number"},
                "total": {"type": "number"},
                "role": {"type": "string", "default": "agent"},
            },
            "required": ["po_number", "invoice_number", "subtotal", "tax", "total"],
        },
    },
    {
        "name": "book_appointment",
        "description": "Book a conflict-checked appointment slot for a client.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "client_name": {"type": "string"},
                "provider_id": {"type": "string"},
                "slot_iso": {"type": "string"},
                "role": {"type": "string", "default": "agent"},
            },
            "required": ["client_name", "provider_id", "slot_iso"],
        },
    },
    {
        "name": "qualify_crm_lead",
        "description": "Deterministically score a B2B lead (BANT) and assign AE routing tier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string"},
                "company": {"type": "string"},
                "budget_usd": {"type": "number"},
                "timeline_months": {"type": "integer"},
                "role": {"type": "string", "default": "agent"},
            },
            "required": ["email", "company", "budget_usd", "timeline_months"],
        },
    },
    {
        "name": "query_audit_log",
        "description": "Admin/finance-only RBAC-gated query of tool execution audit logs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 20},
                "role": {"type": "string", "default": "agent"},
            },
        },
    },
]


class B2BMCPServer:
    def __init__(self, db_path: str | Path = DEFAULT_DB) -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS purchase_orders (
                po_number TEXT PRIMARY KEY,
                vendor TEXT NOT NULL,
                approved_amount REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_name TEXT NOT NULL,
                provider_id TEXT NOT NULL,
                slot_iso TEXT NOT NULL,
                UNIQUE(provider_id, slot_iso)
            );
            CREATE TABLE IF NOT EXISTS crm_leads (
                email TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                tier TEXT NOT NULL,
                ae_owner TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                role TEXT NOT NULL,
                tool TEXT NOT NULL,
                status TEXT NOT NULL,
                detail TEXT NOT NULL
            );
            INSERT OR IGNORE INTO purchase_orders VALUES
                ('PO-1001', 'Apex Industrial Supply', 1082.50),
                ('PO-1002', 'Northstar Medical Labs', 2598.00);
            """
        )
        self.conn.commit()

    def _audit(self, role: str, tool: str, status: str, detail: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO audit_log (ts, role, tool, status, detail) VALUES (?, ?, ?, ?, ?)",
            (time.time(), role, tool, status, json.dumps(detail)),
        )
        self.conn.commit()

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        role = str(args.get("role", "agent"))
        allowed = ROLE_PERMISSIONS.get(role, set())
        if name not in allowed:
            res = {"ok": False, "error": "RBAC_DENIED", "role": role, "tool": name}
            self._audit(role, name, "DENIED", res)
            return res

        if name == "reconcile_invoice":
            po_num = str(args["po_number"])
            inv_num = str(args["invoice_number"])
            sub, tax, tot = float(args["subtotal"]), float(args["tax"]), float(args["total"])
            if abs((sub + tax) - tot) > 0.02:
                res = {"ok": False, "error": "ARITHMETIC_MISMATCH", "expected_total": round(sub + tax, 2), "got": tot}
                self._audit(role, name, "REJECTED", res)
                return res
            row = self.conn.execute("SELECT * FROM purchase_orders WHERE po_number=?", (po_num,)).fetchone()
            if not row:
                res = {"ok": False, "error": "PO_NOT_FOUND", "po_number": po_num}
                self._audit(role, name, "REJECTED", res)
                return res
            variance = round(tot - float(row["approved_amount"]), 2)
            pct = abs(variance) / max(float(row["approved_amount"]), 0.01)
            decision = "AUTO_APPROVED" if pct <= 0.01 else "ESCALATE_VARIANCE"
            res = {"ok": True, "decision": decision, "invoice_number": inv_num, "variance_usd": variance}
            self._audit(role, name, decision, res)
            return res

        if name == "book_appointment":
            try:
                self.conn.execute(
                    "INSERT INTO appointments (client_name, provider_id, slot_iso) VALUES (?, ?, ?)",
                    (str(args["client_name"]), str(args["provider_id"]), str(args["slot_iso"])),
                )
                self.conn.commit()
                res = {"ok": True, "booked": True, "provider_id": args["provider_id"], "slot_iso": args["slot_iso"]}
                self._audit(role, name, "OK", res)
                return res
            except sqlite3.IntegrityError:
                res = {"ok": False, "error": "SLOT_CONFLICT", "provider_id": args["provider_id"], "slot_iso": args["slot_iso"]}
                self._audit(role, name, "CONFLICT", res)
                return res

        if name == "qualify_crm_lead":
            budget = float(args["budget_usd"])
            timeline = int(args["timeline_months"])
            if budget >= 50000 and timeline <= 3:
                tier, ae = "enterprise_p1", "ae-enterprise-1"
            elif budget >= 15000 and timeline <= 6:
                tier, ae = "midmarket_p2", "ae-midmarket-1"
            else:
                tier, ae = "self_serve", "nurture-bot"
            self.conn.execute(
                "INSERT OR REPLACE INTO crm_leads (email, company, tier, ae_owner) VALUES (?, ?, ?, ?)",
                (str(args["email"]), str(args["company"]), tier, ae),
            )
            self.conn.commit()
            res = {"ok": True, "tier": tier, "ae_owner": ae, "company": args["company"]}
            self._audit(role, name, "OK", res)
            return res

        if name == "query_audit_log":
            limit = int(args.get("limit", 20))
            rows = self.conn.execute(
                "SELECT id, ts, role, tool, status, detail FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return {"ok": True, "entries": [dict(r) for r in rows]}

        return {"ok": False, "error": f"UNKNOWN_TOOL: {name}"}

    def handle_rpc(self, req: dict[str, Any]) -> dict[str, Any]:
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "b2b-fde-mcp-server", "version": "1.0.0"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOL_DEFS}}
        if method == "tools/call":
            result = self.call_tool(params["name"], params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": json.dumps(result)}]},
            }
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> None:
    srv = B2BMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = srv.handle_rpc(json.loads(line))
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
