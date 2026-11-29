#!/usr/bin/env python3
"""Bundle A-2: verify the MCP server over the *real* stdio protocol, as a client would.

Uses the official `mcp` SDK when installed; otherwise falls back to raw JSON-RPC over stdio,
which is literally what MCP stdio transport is. Either way this proves an external client can
complete the full initialize -> tools/list -> tools/call round trip.

    python3 ~/modal-sprint/ci/mcp_protocol_check.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SERVER = Path.home() / "modal-sprint/b2b_mcp_server/server.py"


def raw_jsonrpc_roundtrip() -> dict:
    proc = subprocess.Popen(
        [sys.executable, str(SERVER)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert proc.stdin and proc.stdout

    def call(msg: dict) -> dict:
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"server produced no response; stderr={err[:400]}")
        return json.loads(line)

    out: dict = {}
    out["initialize"] = call({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    out["tools_list"] = call({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    out["tools_call_ok"] = call({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "reconcile_invoice", "arguments": {
            "po_number": "PO-1001", "invoice_number": "INV-2087",
            "subtotal": 1082.50, "tax": 89.31, "total": 1171.81, "role": "agent"}},
    })
    out["tools_call_rbac"] = call({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "query_audit_log", "arguments": {"role": "agent", "limit": 5}},
    })
    out["unknown_method"] = call({"jsonrpc": "2.0", "id": 5, "method": "totally/bogus", "params": {}})
    proc.stdin.close()
    proc.terminate()
    proc.wait(timeout=10)
    return out


def sdk_roundtrip() -> dict | None:
    try:
        import anyio
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except Exception:
        return None

    async def _run() -> dict:
        params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                init = await s.initialize()
                tools = await s.list_tools()
                res = await s.call_tool("qualify_crm_lead", {
                    "email": "cto@acme.io", "company": "Acme", "budget_usd": 80000,
                    "timeline_months": 2, "role": "agent"})
                return {
                    "server": init.serverInfo.name,
                    "protocol": init.protocolVersion,
                    "tool_count": len(tools.tools),
                    "tool_names": [t.name for t in tools.tools],
                    "call_ok": not res.isError,
                    "call_text": (res.content[0].text[:160] if res.content else None),
                }

    try:
        return anyio.run(_run)
    except Exception as exc:
        return {"sdk_error": f"{type(exc).__name__}: {exc}"[:300]}


def main() -> None:
    report: dict = {}
    report["raw_jsonrpc"] = raw_jsonrpc_roundtrip()
    sdk = sdk_roundtrip()
    report["mcp_sdk"] = sdk if sdk is not None else {"skipped": "`mcp` package not installed"}

    raw = report["raw_jsonrpc"]
    checks = {
        "initialize_ok": raw["initialize"].get("result", {}).get("serverInfo", {}).get("name") == "b2b-fde-mcp-server",
        "tools_listed": len(raw["tools_list"].get("result", {}).get("tools", [])) >= 4,
        "tool_call_ok": json.loads(raw["tools_call_ok"]["result"]["content"][0]["text"]).get("ok") is True,
        "rbac_denied": json.loads(raw["tools_call_rbac"]["result"]["content"][0]["text"]).get("error") == "RBAC_DENIED",
        "unknown_method_error": raw["unknown_method"].get("error", {}).get("code") == -32601,
    }
    report["checks"] = checks
    report["all_passed"] = all(checks.values())

    out = Path.home() / "modal-sprint/outputs/mcp_protocol_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    print(f"all_passed={report['all_passed']}")
    print(f"Saved -> {out}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
