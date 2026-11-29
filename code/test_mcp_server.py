#!/usr/bin/env python3
"""CI regression test suite for B2B MCP Server (RBAC, arithmetic verifiers, slot conflicts, audit logs)."""

import json
import unittest

from server import B2BMCPServer


class TestB2BMCPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.srv = B2BMCPServer(db_path=":memory:")

    def test_mcp_initialize_and_list(self) -> None:
        init = self.srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init["result"]["serverInfo"]["name"], "b2b-fde-mcp-server")
        tools = self.srv.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(len(tools["result"]["tools"]), 4)

    def test_invoice_reconciliation_and_arithmetic_guard(self) -> None:
        ok = self.srv.call_tool("reconcile_invoice", {
            "po_number": "PO-1001", "invoice_number": "INV-1",
            "subtotal": 1000.0, "tax": 82.50, "total": 1082.50,
        })
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["decision"], "AUTO_APPROVED")

        bad_math = self.srv.call_tool("reconcile_invoice", {
            "po_number": "PO-1001", "invoice_number": "INV-2",
            "subtotal": 1000.0, "tax": 82.50, "total": 1200.00,
        })
        self.assertFalse(bad_math["ok"])
        self.assertEqual(bad_math["error"], "ARITHMETIC_MISMATCH")

        variance = self.srv.call_tool("reconcile_invoice", {
            "po_number": "PO-1001", "invoice_number": "INV-3",
            "subtotal": 1100.0, "tax": 90.75, "total": 1190.75,
        })
        self.assertTrue(variance["ok"])
        self.assertEqual(variance["decision"], "ESCALATE_VARIANCE")

    def test_appointment_double_booking_prevented(self) -> None:
        first = self.srv.call_tool("book_appointment", {
            "client_name": "Jane Doe", "provider_id": "DR-1", "slot_iso": "2026-12-01T14:00:00Z",
        })
        self.assertTrue(first["ok"])
        second = self.srv.call_tool("book_appointment", {
            "client_name": "John Smith", "provider_id": "DR-1", "slot_iso": "2026-12-01T14:00:00Z",
        })
        self.assertFalse(second["ok"])
        self.assertEqual(second["error"], "SLOT_CONFLICT")

    def test_rbac_blocks_agent_audit_query_allows_admin(self) -> None:
        denied = self.srv.call_tool("query_audit_log", {"role": "agent"})
        self.assertFalse(denied["ok"])
        self.assertEqual(denied["error"], "RBAC_DENIED")

        allowed = self.srv.call_tool("query_audit_log", {"role": "admin", "limit": 10})
        self.assertTrue(allowed["ok"])
        self.assertGreaterEqual(len(allowed["entries"]), 1)

    def test_crm_lead_routing(self) -> None:
        res = self.srv.call_tool("qualify_crm_lead", {
            "email": "cto@acme.io", "company": "Acme Corp", "budget_usd": 80000, "timeline_months": 2,
        })
        self.assertEqual(res["tier"], "enterprise_p1")


if __name__ == "__main__":
    unittest.main()
