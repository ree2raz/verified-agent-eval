#!/usr/bin/env python3
"""Primitive 1: Distill Qwen3-4B LoRA adapter on Modal H100 from verified FinVal gold trajectories.

Usage:
    modal run ~/modal-sprint/b2b_kit/distill_lora.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

app = modal.App("b2b-distill-qwen3-4b-lora")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "datasets>=3.2.0",
        "accelerate>=1.3.0",
        "peft>=0.14.0",
        "trl>=0.15.0",
        "huggingface_hub>=0.29.0",
    )
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

BASE_MODEL = "Qwen/Qwen3-4B"
ADAPTER_VOL_DIR = "/vol/adapters/qwen3-4b-finval-lora"


@app.function(
    image=train_image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_lora_gpu(examples: list[dict], epochs: int = 3, lora_r: int = 16) -> dict:
    import time
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_row(ex: dict) -> dict:
        msgs = ex.get("messages") or []
        clean_msgs = [
            {
                "role": "system",
                "content": (
                    f"You are a compliant, concise financial voice agent for vertical={ex.get('vertical')}. "
                    "Keep spoken replies under 24 words, avoid markdown/symbols, and ground every claim in tool results."
                ),
            }
        ]
        for m in msgs:
            role = m.get("role", "user")
            content = m.get("content") or ""
            if m.get("tool_calls"):
                content = f"{content}\n<tool_calls>{json.dumps(m['tool_calls'])}</tool_calls>".strip()
            if content:
                clean_msgs.append({"role": role, "content": content})
        text = tokenizer.apply_chat_template(clean_msgs, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    ds = Dataset.from_list([format_row(e) for e in examples if e.get("messages")])
    split = ds.train_test_split(test_size=min(0.1, max(10 / max(len(ds), 1), 0.05)), seed=42)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    out_dir = Path(ADAPTER_VOL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_cfg = SFTConfig(
        output_dir="/tmp/qwen3-4b-sft",
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        max_length=2048,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        peft_config=peft_cfg,
        args=sft_cfg,
    )
    train_res = trainer.train()
    eval_res = trainer.evaluate()

    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    metrics = {
        "base_model": BASE_MODEL,
        "lora_r": lora_r,
        "train_examples": len(split["train"]),
        "eval_examples": len(split["test"]),
        "epochs": epochs,
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_loss": round(float(eval_res.get("eval_loss", 0.0)), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "adapter_vol_dir": ADAPTER_VOL_DIR,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    vol.commit()
    return metrics


@app.local_entrypoint()
def main(
    data_path: str = str(Path.home() / "modal-sprint/outputs/finval_sft_gold.jsonl"),
    epochs: int = 3,
    lora_r: int = 16,
) -> None:
    p = Path(data_path)
    examples = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    print(f"Loaded {len(examples)} verified gold trajectories from {p}")
    metrics = train_lora_gpu.remote(examples, epochs=epochs, lora_r=lora_r)
    print(json.dumps(metrics, indent=2))
    out_meta = Path.home() / "modal-sprint/outputs/qwen3_4b_lora_metrics.json"
    out_meta.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved metrics -> {out_meta}")
