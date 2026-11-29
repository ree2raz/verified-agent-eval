#!/usr/bin/env python3
"""Train Tenant B LoRA adapter (b2b-ops-lora) on Qwen3-4B from 1,245 verified 5-vertical B2B trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("b2b-distill-qwen3-4b-ops-lora")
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
ADAPTER_VOL_DIR = "/vol/adapters/qwen3-4b-b2b-ops-lora"


@app.function(image=train_image, gpu="H100", timeout=3600, volumes={"/vol": vol})
def train_ops_lora(examples: list[dict], epochs: int = 3, lora_r: int = 16) -> dict:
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

    def fmt(ex: dict) -> dict:
        clean = [
            {
                "role": "system",
                "content": (
                    f"You are a concise B2B operations agent for vertical={ex.get('vertical')}. "
                    "Execute accurate tool calls with valid schema arguments and give crisp responses."
                ),
            }
        ]
        for t in ex.get("turns") or []:
            role = t.get("role", "user")
            content = t.get("content") or ""
            if t.get("tool_calls"):
                content = f"{content}\n<tool_calls>{json.dumps(t['tool_calls'])}</tool_calls>".strip()
            if content:
                clean.append({"role": role, "content": content})
        return {"text": tokenizer.apply_chat_template(clean, tokenize=False, add_generation_prompt=False)}

    ds = Dataset.from_list([fmt(e) for e in examples if e.get("turns")])
    split = ds.train_test_split(test_size=0.08, seed=42)

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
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

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        peft_config=peft_cfg,
        args=SFTConfig(
            output_dir="/tmp/qwen3-4b-ops-sft",
            num_train_epochs=epochs,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=10,
            bf16=True,
            logging_steps=20,
            eval_strategy="epoch",
            save_strategy="no",
            max_length=2048,
            dataset_text_field="text",
            report_to="none",
        ),
    )
    tr = trainer.train()
    ev = trainer.evaluate()
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    metrics = {
        "base_model": BASE_MODEL,
        "adapter": "qwen3-4b-b2b-ops-lora",
        "lora_r": lora_r,
        "train_examples": len(split["train"]),
        "eval_examples": len(split["test"]),
        "epochs": epochs,
        "train_loss": round(float(tr.training_loss), 4),
        "eval_loss": round(float(ev.get("eval_loss", 0.0)), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    vol.commit()
    return metrics


@app.local_entrypoint()
def main() -> None:
    p = Path.home() / "modal-sprint/outputs/b2b_universal_tool_sft.jsonl"
    examples = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    print(f"Loaded {len(examples)} verified 5-vertical B2B trajectories")
    metrics = train_ops_lora.remote(examples)
    print(json.dumps(metrics, indent=2))
    out = Path.home() / "modal-sprint/outputs/qwen3_4b_b2b_ops_lora_metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n")
