#!/usr/bin/env python3
"""Retrain the 4B LoRA on the ENLARGED corpus and prove it helps (or doesn't).

Uses the contract-aligned examples (the fix for the 474/474 parse failure), trains SFT only
(DPO/GRPO are optional extras), then grades base vs new-SFT on the same 17-scenario harness
so the delta is attributable to data size and nothing else.

Usage:
    modal run ~/modal-sprint/b2b_kit/retrain_big.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

LAB = Path.home() / "finval/fin_agent_eval_lab"
BASE = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE / "b2b_kit"))

app = modal.App("fde-retrain-big")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.5.0", "transformers>=4.51.0", "datasets>=3.2.0", "accelerate>=1.3.0",
                    "peft>=0.14.0", "trl>=0.15.0", "vllm>=0.10.0", "huggingface_hub>=0.29.0")
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE / "b2b_kit/contract.py"), remote_path="/root/contract.py")
    .add_local_dir(str(LAB / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB / "evals"), remote_path="/root/evals")
)

MODEL = "Qwen/Qwen3-4B"
NEW_DIR = "/vol/adapters/flywheel_big/sft"
OLD_DIR = "/vol/adapters/flywheel/sft"


def filter_kwargs(cls, kwargs: dict) -> dict:
    import inspect
    try:
        sig = inspect.signature(cls.__init__)
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return kwargs
        allowed = set(sig.parameters)
    except (TypeError, ValueError):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in allowed}


@app.function(image=IMAGE, gpu="H100", timeout=5400, volumes={"/vol": vol})
def train_and_eval(payload: dict) -> dict:
    import time

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    sys.path.insert(0, "/root")

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ex = payload["examples"]
    ds = Dataset.from_list([{"text": f"{r['prompt']}\n{r['completion']}{tok.eos_token}"} for r in ex])
    split = ds.train_test_split(test_size=0.05, seed=42)
    Path(NEW_DIR).mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto")
    cfg = dict(
        output_dir="/tmp/sft_big", num_train_epochs=3, per_device_train_batch_size=4,
        gradient_accumulation_steps=4, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_steps=10, bf16=True, logging_steps=40, eval_strategy="epoch", save_strategy="no",
        max_length=3072, dataset_text_field="text", report_to="none",
    )
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=split["train"], eval_dataset=split["test"],
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                               task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj"]),
        args=SFTConfig(**filter_kwargs(SFTConfig, cfg)),
    )
    tr = trainer.train()
    ev = trainer.evaluate()
    trainer.model.save_pretrained(NEW_DIR)
    tok.save_pretrained(NEW_DIR)
    vol.commit()
    del trainer, model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------- eval
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from contract import DECISION_SCHEMA, INSTRUCTION
    from evals import voice_eval_engine as engine
    from evals.corpus import PERSONA_MATRIX
    from voice_harness.llm_agent import parse_decision
    from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
    from voice_harness.sqlite_backend import build_backend

    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_prefix_caching=True, enable_lora=True, max_lora_rank=16, max_loras=1)
    vtok = llm.get_tokenizer()
    try:
        from vllm.sampling_params import StructuredOutputsParams
        sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=192,
                            structured_outputs=StructuredOutputsParams(json=json.dumps(DECISION_SCHEMA)))
    except Exception:
        try:
            sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=192, guided_json=DECISION_SCHEMA)
        except Exception:
            sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=192)

    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]
    trials = int(payload.get("trials", 2))

    class Adapter:
        def __init__(self, req):
            self.req = req
            self.parse_failures = 0

        def decide(self, *, system, messages, tools):
            names = sorted({str(t.get("name")) for t in tools})
            convo = "\n".join(f"{str(m.get('role','user')).upper()}: {m.get('content','')}" for m in messages)
            prompt = (f"{system}\nACTIVE TOOL WHITELIST (use only these): {json.dumps(names)}\n\n"
                      f"CONVERSATION:\n{convo}\n\n{INSTRUCTION}\n\nASSISTANT JSON:")
            chat = vtok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
            raw = llm.generate([chat], sp, lora_request=self.req, use_tqdm=False)[0].outputs[0].text
            d, ok = parse_decision(raw, tool_names=set(names))
            if not ok:
                self.parse_failures += 1
            return d

    def run_one(label, path, lid):
        req = LoRARequest(label, lid, path) if path and (Path(path) / "adapter_config.json").exists() else None
        if path and req is None:
            return {"adapter": label, "adapter_found": False, "skipped": True}
        passed = total = pf = 0
        for v, p in scenarios:
            for tr in range(trials):
                ad = Adapter(req)
                runner = VoiceAgentRunner(
                    vertical=v, adapter=ad, backend=build_backend(v),
                    installed_skills=("dob_entity_mmddyyyy", "turn_memory_ack"),
                    ground_after_tool=True,
                    episode_id=f"{label}__{v}__{p}__t{tr}", scenario=p)
                g = engine.grade_episode(runner.run(CallerSimulator(PERSONAS[p])))
                total += 1
                passed += int(g.passed)
                pf += ad.parse_failures
        return {"adapter": label, "adapter_found": req is not None, "episodes": total,
                "passed": passed, "pass_at_1": round(passed / max(total, 1), 4), "parse_failures": pf}

    return {
        "train": {"examples": len(ex), "train": len(split["train"]), "eval": len(split["test"]),
                  "train_loss": round(float(tr.training_loss), 4),
                  "eval_loss": round(float(ev.get("eval_loss", 0.0)), 4),
                  "elapsed_s": round(time.perf_counter() - t0, 1)},
        "eval": {
            "base": run_one("base", None, 1),
            "sft_small_corpus": run_one("sft_small", OLD_DIR, 2),
            "sft_big_corpus": run_one("sft_big", NEW_DIR, 3),
        },
    }


@app.local_entrypoint()
def main(trials: int = 2) -> None:
    from contract import build_decision_examples

    eps = [json.loads(l) for l in (BASE / "outputs/finval_frontier_episodes.jsonl").read_text().splitlines() if l.strip()]
    gold = [r for r in eps if r.get("ok") and r.get("passed")]
    examples = build_decision_examples(gold)
    print(f"gold episodes={len(gold)} -> decision examples={len(examples)}")
    if len(examples) < 400:
        raise SystemExit("not enough examples; scale the corpus first")

    rep = train_and_eval.remote({"examples": examples, "trials": trials})
    p = BASE / "outputs/retrain_big.json"
    p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    print(f"Saved -> {p}")
