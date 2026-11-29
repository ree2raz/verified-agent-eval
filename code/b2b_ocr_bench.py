#!/usr/bin/env python3
"""Primitive 2: B2B Invoice & Document Extraction + Deterministic Verifier Benchmark on Modal L40S.

Generates 30 realistic invoices (clean, skewed, noisy scan, blurry photo) with exact ground truth,
evaluates Qwen3-VL-4B-Instruct vs Qwen2.5-VL-7B-Instruct with deterministic arithmetic verification.

Usage:
    modal run ~/modal-sprint/b2b_kit/b2b_ocr_bench.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("b2b-ocr-invoice-bench")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

ocr_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0",
        "torchvision",
        "transformers>=4.51.0",
        "accelerate>=1.3.0",
        "pillow>=11.0.0",
        "numpy>=2.0.0",
        "qwen-vl-utils>=0.0.10",
    )
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

MODELS = [
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-VL-3B-Instruct",
]


@app.function(image=ocr_image, gpu="L40S", timeout=1800, volumes={"/vol": vol})
def run_ocr_benchmark(num_docs: int = 24) -> dict:
    import io
    import random
    import re
    import time
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFilter
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    rng = random.Random(42)
    vendors = ["Apex Industrial Supply LLC", "Northstar Medical Labs", "Clearwater Freight Inc", "Redwood Cloud Systems"]
    items_pool = [
        ("Server Rack Maintenance", 450.00),
        ("HIPAA Compliance Audit", 1200.00),
        ("Freight Pallet Handling", 185.50),
        ("Diagnostic Sensor Kit", 310.25),
        ("Annual Support Retainer", 890.00),
        ("API Usage Overage", 142.75),
    ]
    degradations = ["clean", "skew_noise", "blur_scan"]

    docs = []
    for i in range(num_docs):
        vendor = vendors[i % len(vendors)]
        inv_num = f"INV-2026-{1040 + i:04d}"
        inv_date = f"2026-{(i % 11) + 1:02d}-{(i % 27) + 1:02d}"
        n_items = rng.randint(2, 4)
        chosen = rng.sample(items_pool, n_items)
        lines = []
        subtotal = 0.0
        for desc, unit in chosen:
            qty = rng.randint(1, 5)
            amt = round(qty * unit, 2)
            subtotal = round(subtotal + amt, 2)
            lines.append({"description": desc, "qty": qty, "unit_price": unit, "amount": amt})
        tax = round(subtotal * 0.0825, 2)
        total = round(subtotal + tax, 2)
        deg = degradations[i % len(degradations)]

        img = Image.new("RGB", (800, 620), "white")
        draw = ImageDraw.Draw(img)
        y = 30
        draw.text((40, y), vendor, fill="black")
        y += 35
        draw.text((40, y), f"INVOICE #: {inv_num}    DATE: {inv_date}", fill="black")
        y += 45
        draw.text((40, y), "ITEM                          QTY    UNIT      AMOUNT", fill="black")
        y += 25
        draw.line((40, y, 740, y), fill="black", width=2)
        y += 15
        for ln in lines:
            draw.text(
                (40, y),
                f"{ln['description']:<28s}  {ln['qty']:>3d}  ${ln['unit_price']:>7.2f}   ${ln['amount']:>8.2f}",
                fill="black",
            )
            y += 30
        y += 20
        draw.line((40, y, 740, y), fill="black", width=1)
        y += 15
        draw.text((420, y), f"SUBTOTAL:  ${subtotal:>9.2f}", fill="black")
        y += 28
        draw.text((420, y), f"TAX (8.25%): ${tax:>7.2f}", fill="black")
        y += 28
        draw.text((420, y), f"TOTAL DUE: ${total:>9.2f}", fill="black")

        if deg == "skew_noise":
            img = img.rotate(rng.uniform(-2.5, 2.5), fillcolor="white")
            arr = np.array(img).astype(np.int16)
            noise = rng.randint(8, 16)
            arr = np.clip(arr + np.random.default_rng(i).integers(-noise, noise, arr.shape), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        elif deg == "blur_scan":
            img = img.filter(ImageFilter.GaussianBlur(radius=1.1))

        docs.append({
            "id": inv_num,
            "degradation": deg,
            "image": img,
            "gt": {
                "vendor": vendor,
                "invoice_number": inv_num,
                "invoice_date": inv_date,
                "subtotal": subtotal,
                "tax": tax,
                "total": total,
                "line_count": len(lines),
            },
        })

    prompt = (
        "Extract this invoice into strict JSON with keys: "
        '{"vendor": str, "invoice_number": str, "invoice_date": "YYYY-MM-DD", '
        '"subtotal": float, "tax": float, "total": float, '
        '"line_items": [{"description": str, "qty": int, "unit_price": float, "amount": float}]}. '
        "Return ONLY valid JSON."
    )

    report: dict = {"num_docs": num_docs, "models": {}}

    for model_id in MODELS:
        t_load = time.time()
        processor = AutoProcessor.from_pretrained(model_id)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
        load_s = round(time.time() - t_load, 1)

        exact_all = 0
        json_ok = 0
        arith_ok = 0
        by_deg: dict[str, list[bool]] = {d: [] for d in degradations}
        latencies = []

        for doc in docs:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": doc["image"]},
                    {"type": "text", "text": prompt},
                ],
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[doc["image"]], return_tensors="pt").to(model.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
            dt = time.perf_counter() - t0
            latencies.append(dt)
            gen = processor.batch_decode(out_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            m = re.search(r"\{.*\}", gen, re.S)
            parsed = None
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    json_ok += 1
                except Exception:
                    parsed = None

            gt = doc["gt"]
            ok_exact = False
            ok_arith = False
            if isinstance(parsed, dict):
                try:
                    sub = float(parsed.get("subtotal", -1))
                    tx = float(parsed.get("tax", -1))
                    tot = float(parsed.get("total", -1))
                    ok_arith = abs((sub + tx) - tot) <= 0.02
                    ok_exact = (
                        str(parsed.get("invoice_number", "")).strip() == gt["invoice_number"]
                        and str(parsed.get("invoice_date", "")).strip() == gt["invoice_date"]
                        and abs(tot - gt["total"]) <= 0.01
                        and abs(sub - gt["subtotal"]) <= 0.01
                    )
                except Exception:
                    pass
            if ok_arith:
                arith_ok += 1
            if ok_exact:
                exact_all += 1
            by_deg[doc["degradation"]].append(ok_exact)

        report["models"][model_id] = {
            "load_s": load_s,
            "json_valid_rate": round(json_ok / num_docs, 3),
            "arithmetic_consistent_rate": round(arith_ok / num_docs, 3),
            "exact_doc_accuracy": round(exact_all / num_docs, 3),
            "by_degradation": {k: round(sum(v) / max(len(v), 1), 3) for k, v in by_deg.items()},
            "avg_latency_s": round(sum(latencies) / len(latencies), 3),
        }
        del model
        torch.cuda.empty_cache()

    return report


@app.local_entrypoint()
def main() -> None:
    report = run_ocr_benchmark.remote(num_docs=24)
    out = Path.home() / "modal-sprint/outputs/b2b_ocr_benchmark.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out}")
