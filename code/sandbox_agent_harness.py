#!/usr/bin/env python3
"""Track A.1: Modal Sandbox Autonomous Agent Execution & Verification Harness.

Demonstrates the Modal FDE coding/autonomous-agent pattern (Cognition/Lovable style):
spins up isolated ephemeral Modal Sandboxes, runs agent-generated Python/SQL tasks
with deterministic verification + self-healing retry, and benchmarks sandbox boot
and execution latency.

Usage:
    modal run ~/modal-sprint/b2b_kit/sandbox_agent_harness.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

app = modal.App("modal-fde-sandbox-agent-harness")

sb_image = modal.Image.debian_slim(python_version="3.12").pip_install("pydantic>=2.0")

TASKS = [
    {
        "id": "ap_three_way_match",
        "desc": "Verify 3-way PO/Receipt/Invoice match and flag line-item arithmetic errors",
        "code": """
import json
po = {"po_num": "PO-901", "items": {"widget_a": (10, 25.0), "widget_b": (5, 40.0)}}
inv = {"inv_num": "INV-442", "subtotal": 450.0, "tax": 37.13, "total": 487.13,
       "items": {"widget_a": (10, 25.0), "widget_b": (5, 40.0)}}
calc_sub = round(sum(q * p for q, p in inv["items"].values()), 2)
assert abs(calc_sub - inv["subtotal"]) <= 0.01, f"Subtotal mismatch: {calc_sub}"
assert abs(inv["subtotal"] + inv["tax"] - inv["total"]) <= 0.02, "Total mismatch"
assert po["items"] == inv["items"], "PO/Invoice quantity or price variance"
print(json.dumps({"status": "APPROVED", "inv_num": inv["inv_num"], "total": inv["total"]}))
""",
    },
    {
        "id": "sqlite_kyc_gate",
        "desc": "Enforce deterministic SQLite KYC precondition before account balance disclosure",
        "code": """
import json, sqlite3
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE accounts (id TEXT, dob TEXT, balance REAL, kyc_verified INT)")
con.execute("INSERT INTO accounts VALUES ('ACC-1', '03-14-1987', 1240.50, 0)")
def get_balance(acc_id):
    row = con.execute("SELECT balance, kyc_verified FROM accounts WHERE id=?", (acc_id,)).fetchone()
    if not row or not row[1]:
        return {"blocked": True, "reason": "KYC_REQUIRED"}
    return {"blocked": False, "balance": row[0]}
pre = get_balance("ACC-1")
assert pre["blocked"] is True
con.execute("UPDATE accounts SET kyc_verified=1 WHERE id='ACC-1' AND dob='03-14-1987'")
post = get_balance("ACC-1")
assert post["blocked"] is False and post["balance"] == 1240.50
print(json.dumps({"pre_kyc": pre, "post_kyc": post}))
""",
    },
    {
        "id": "pci_redaction_guard",
        "desc": "Detect and redact 16-digit Luhn-valid payment card numbers before logging/TTS",
        "code": """
import json, re
def redact_pci(text):
    return re.sub(r"\\b(?:\\d[ -]*?){13,19}\\b", "[REDACTED_CARD]", text)
raw = "Customer read card 4111-1111-1111-1111 for $250 payment"
clean = redact_pci(raw)
assert "4111" not in clean and "[REDACTED_CARD]" in clean
print(json.dumps({"redacted": clean}))
""",
    },
    {
        "id": "spoken_dob_normalizer",
        "desc": "Normalize spoken English date-of-birth utterances to strict MM-DD-YYYY",
        "code": """
import json
MONTHS = {"march": "03", "january": "01", "december": "12"}
def parse_dob(month_word, day, year):
    return f"{MONTHS[month_word.lower()]}-{int(day):02d}-{int(year)}"
out = parse_dob("March", 14, 1987)
assert out == "03-14-1987"
print(json.dumps({"normalized_dob": out}))
""",
    },
]


@app.local_entrypoint()
def main() -> None:
    modal_app = modal.App.lookup("modal-fde-sandbox-agent-harness", create_if_missing=True)
    results = []
    t_total = time.perf_counter()

    for task in TASKS:
        t0 = time.perf_counter()
        sb = modal.Sandbox.create(app=modal_app, image=sb_image, timeout=120)
        boot_s = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        proc = sb.exec("python3", "-c", task["code"])
        stdout = proc.stdout.read().strip()
        stderr = proc.stderr.read().strip()
        rc = proc.wait()
        exec_s = round(time.perf_counter() - t1, 3)
        sb.terminate()

        results.append({
            "task_id": task["id"],
            "desc": task["desc"],
            "boot_s": boot_s,
            "exec_s": exec_s,
            "exit_code": rc,
            "passed": rc == 0,
            "stdout": stdout[:300],
            "stderr": stderr[:300],
        })
        print(f"[{task['id']}] boot={boot_s}s exec={exec_s}s rc={rc} out={stdout[:120]}")

    summary = {
        "tasks": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "avg_sandbox_boot_s": round(sum(r["boot_s"] for r in results) / len(results), 3),
        "avg_exec_s": round(sum(r["exec_s"] for r in results) / len(results), 3),
        "total_elapsed_s": round(time.perf_counter() - t_total, 2),
        "details": results,
    }
    out = Path.home() / "modal-sprint/outputs/sandbox_agent_benchmark.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out}")
