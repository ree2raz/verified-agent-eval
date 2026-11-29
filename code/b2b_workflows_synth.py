#!/usr/bin/env python3
"""Primitive 4: Multi-Industry B2B Tool-Calling Synthetic Dataset Factory on Modal L40S.

Uses offline vLLM batch inference (Qwen/Qwen3-8B) + strict deterministic Python schema &
tool-signature verification across 5 non-finance B2B verticals.

Usage:
    modal run ~/modal-sprint/b2b_kit/b2b_workflows_synth.py --per-vertical 250
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("b2b-universal-tool-synth")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm>=0.10.0", "torch>=2.5.0", "transformers>=4.51.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

VERTICAL_SCHEMAS = {
    "appointment_scheduling": {
        "desc": "Clinic/dental/legal front-desk appointment booking, rescheduling, and cancellation",
        "tools": {
            "lookup_availability": ["provider_id", "date_range"],
            "book_appointment": ["patient_name", "phone", "provider_id", "slot_iso"],
            "reschedule_appointment": ["appointment_id", "new_slot_iso"],
            "cancel_appointment": ["appointment_id", "reason"],
        },
    },
    "crm_lead_qualification": {
        "desc": "B2B SaaS inbound lead qualification, BANT scoring, and AE calendar routing",
        "tools": {
            "enrich_company": ["domain"],
            "score_lead": ["company_size", "budget_usd", "timeline_months"],
            "create_crm_lead": ["email", "company", "tier"],
            "book_demo": ["email", "ae_id", "slot_iso"],
        },
    },
    "ecommerce_order_ops": {
        "desc": "Order status lookup, damaged-item replacement, refund issuance, and carrier claim",
        "tools": {
            "get_order": ["order_id"],
            "issue_refund": ["order_id", "amount_usd", "reason"],
            "create_replacement": ["order_id", "sku", "qty"],
            "open_carrier_claim": ["order_id", "tracking_number"],
        },
    },
    "it_helpdesk_triage": {
        "desc": "Enterprise IT/SaaS helpdesk triage, SSO reset, license provisioning, P1 escalation",
        "tools": {
            "lookup_user": ["email"],
            "reset_mfa": ["user_id", "verified_manager_email"],
            "assign_license": ["user_id", "product_sku"],
            "escalate_incident": ["severity", "summary", "oncall_team"],
        },
    },
    "ap_invoice_reconciliation": {
        "desc": "Accounts payable 3-way PO/receipt/invoice matching and discrepancy routing",
        "tools": {
            "get_purchase_order": ["po_number"],
            "match_invoice": ["po_number", "invoice_number", "amount_usd"],
            "flag_discrepancy": ["invoice_number", "variance_usd", "reason"],
            "approve_payment": ["invoice_number", "vendor_id", "amount_usd"],
        },
    },
}


@app.function(image=vllm_image, gpu="L40S", timeout=2400, volumes={"/vol": vol})
def generate_verified_batch(per_vertical: int = 250) -> list[dict]:
    import random
    import re
    from vllm import LLM, SamplingParams

    model_id = "Qwen/Qwen3-8B"
    llm = LLM(model=model_id, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()

    rng = random.Random(2026)
    tones = ["polite", "rushed", "frustrated", "confused", "multi-request", "edge-case missing info"]
    prompts = []
    meta = []

    for vname, spec in VERTICAL_SCHEMAS.items():
        tools_str = json.dumps(spec["tools"])
        for i in range(per_vertical):
            tone = tones[i % len(tones)]
            sys_msg = (
                "Generate ONE realistic, concise B2B multi-turn tool-calling trajectory as strict JSON: "
                '{"user_goal": str, "turns": [{"role": "user"|"assistant", "content": str, '
                '"tool_calls": [{"name": str, "args": dict}]}]}. '
                "Use ONLY tools and exact required argument keys from the schema. Return ONLY JSON."
            )
            user_msg = (
                f"Vertical: {vname} ({spec['desc']})\n"
                f"Allowed tools & required args: {tools_str}\n"
                f"Customer style: {tone} | Seed #{i}\n"
                "Generate 2-3 user turns and 2-3 assistant turns with at least 1 valid tool call."
            )
            rendered = tok.apply_chat_template(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(rendered)
            meta.append((vname, spec["tools"], tone))

    params = SamplingParams(temperature=0.75, top_p=0.95, max_tokens=1024)
    outputs = llm.generate(prompts, params)

    verified = []
    for out, (vname, tool_map, tone) in zip(outputs, meta):
        raw = out.outputs[0].text
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        turns = obj.get("turns")
        if not isinstance(turns, list) or len(turns) < 2:
            continue
        valid_calls = 0
        bad = False
        for t in turns:
            if not isinstance(t, dict) or t.get("role") not in ("user", "assistant"):
                bad = True
                break
            calls = t.get("tool_calls") or []
            if not isinstance(calls, list):
                bad = True
                break
            for c in calls:
                if not isinstance(c, dict):
                    bad = True
                    break
                cname = c.get("name")
                cargs = c.get("args")
                if cname not in tool_map or not isinstance(cargs, dict):
                    bad = True
                    break
                req_keys = set(tool_map[cname])
                if not req_keys.issubset(set(cargs.keys())):
                    bad = True
                    break
                valid_calls += 1
            if bad:
                break
        if not bad and valid_calls >= 1:
            verified.append({
                "vertical": vname,
                "tone": tone,
                "user_goal": obj.get("user_goal", ""),
                "turns": turns,
                "valid_tool_calls": valid_calls,
            })

    return verified


@app.local_entrypoint()
def main(per_vertical: int = 250) -> None:
    rows = generate_verified_batch.remote(per_vertical=per_vertical)
    out = Path.home() / "modal-sprint/outputs/b2b_universal_tool_sft.jsonl"
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = {}
    for r in rows:
        counts[r["vertical"]] = counts.get(r["vertical"], 0) + 1
    print(f"Verified {len(rows)} / {per_vertical * len(VERTICAL_SCHEMAS)} B2B trajectories -> {out}")
    print(json.dumps(counts, indent=2))
