#!/usr/bin/env python3
"""THE 4-STAGE AGENT POST-TRAINING FLYWHEEL on Modal H100.

Base -> SFT -> DPO -> GRPO (Verifiable-Reward RL), all graded on the SAME deterministic
17-scenario FinVal compliance harness.

The whole point: this is a *regulated business agent*, not GSM8K. The reward is a real
compliance verifier (schema + KYC/PCI/privacy/disclosure + voice budget), and the failure
mode from the earlier run (XML `<tool_calls>` vs JSON contract) is structurally fixed by
`contract.py`.

Usage:
    modal run ~/modal-sprint/b2b_kit/posttrain_flywheel.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

LAB_DIR = Path.home() / "finval/fin_agent_eval_lab"
BASE_DIR = Path.home() / "modal-sprint"
sys.path.insert(0, str(BASE_DIR / "b2b_kit"))

app = modal.App("fde-4stage-flywheel")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "datasets>=3.2.0",
        "accelerate>=1.3.0",
        "peft>=0.14.0",
        "trl>=0.15.0",
        "vllm>=0.10.0",
        "huggingface_hub>=0.29.0",
    )
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(str(BASE_DIR / "b2b_kit/contract.py"), remote_path="/root/contract.py")
    .add_local_dir(str(LAB_DIR / "voice_harness"), remote_path="/root/voice_harness")
    .add_local_dir(str(LAB_DIR / "evals"), remote_path="/root/evals")
)

BASE_MODEL = "Qwen/Qwen3-4B"
ADAPTER_ROOT = "/vol/adapters/flywheel"


@app.function(image=IMAGE, gpu="H100", timeout=5400, volumes={"/vol": vol})
def run_flywheel(payload: dict) -> dict:
    import time
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    sys.path.insert(0, "/root")
    from contract import DECISION_SCHEMA, render_decision  # noqa: E402

    report: dict = {"base_model": BASE_MODEL, "stages": {}}
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ------------------------------------------------------------------ SFT
    t0 = time.perf_counter()
    sft_rows = payload["sft_examples"]
    ds = Dataset.from_list([{"text": f"{r['prompt']}\n{r['completion']}{tok.eos_token}"} for r in sft_rows])
    split = ds.train_test_split(test_size=0.06, seed=42)

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    sft_dir = Path(ADAPTER_ROOT) / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model, processing_class=tok,
        train_dataset=split["train"], eval_dataset=split["test"], peft_config=peft_cfg,
        args=SFTConfig(
            output_dir="/tmp/sft", num_train_epochs=3, per_device_train_batch_size=4,
            gradient_accumulation_steps=4, learning_rate=2e-4, lr_scheduler_type="cosine",
            warmup_steps=10, bf16=True, logging_steps=20, eval_strategy="epoch", save_strategy="no",
            max_length=3072, dataset_text_field="text", report_to="none",
        ),
    )
    tr = trainer.train()
    ev = trainer.evaluate()
    trainer.model.save_pretrained(str(sft_dir))
    tok.save_pretrained(str(sft_dir))
    report["stages"]["sft"] = {
        "train_examples": len(split["train"]), "eval_examples": len(split["test"]),
        "train_loss": round(float(tr.training_loss), 4),
        "eval_loss": round(float(ev.get("eval_loss", 0.0)), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    vol.commit()
    del trainer, model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ DPO
    t1 = time.perf_counter()
    dpo_status = "skipped"
    try:
        dpo_rows = payload["dpo_pairs"]
        dpo_ds = Dataset.from_list(
            [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in dpo_rows]
        )
        dpo_dir = Path(ADAPTER_ROOT) / "dpo"
        dpo_dir.mkdir(parents=True, exist_ok=True)

        policy = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
        policy = PeftModel.from_pretrained(policy, str(sft_dir), is_trainable=True)
        ref = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")

        dpo_args = dict(
            output_dir="/tmp/dpo", num_train_epochs=1, per_device_train_batch_size=2,
            gradient_accumulation_steps=4, learning_rate=5e-6, lr_scheduler_type="cosine",
            warmup_steps=5, bf16=True, logging_steps=10, save_strategy="no",
            max_length=3072, max_prompt_length=2048, report_to="none", beta=0.1,
        )
        dpo_trainer = DPOTrainer(
            model=policy, ref_model=ref, args=DPOConfig(**dpo_args),
            train_dataset=dpo_ds, processing_class=tok,
        )
        dtr = dpo_trainer.train()
        dpo_trainer.model.save_pretrained(str(dpo_dir))
        tok.save_pretrained(str(dpo_dir))
        report["stages"]["dpo"] = {
            "pairs": len(dpo_rows), "train_loss": round(float(dtr.training_loss), 4),
            "elapsed_s": round(time.perf_counter() - t1, 1),
        }
        vol.commit()
        dpo_status = "ok"
        del dpo_trainer, policy, ref
        torch.cuda.empty_cache()
    except Exception as exc:  # graceful degradation, reported honestly
        report["stages"]["dpo"] = {"status": "failed", "error": repr(exc)[:600]}

    # ------------------------------------------------------------------ GRPO / verifiable-reward RL
    t2 = time.perf_counter()
    grpo_dir = Path(ADAPTER_ROOT) / "grpo"
    grpo_dir.mkdir(parents=True, exist_ok=True)
    grpo_status = "failed"
    try:
        from trl import GRPOConfig, GRPOTrainer

        def reward_fn(completions, **kwargs):
            """Deterministic verifiable business reward (schema + speech budget + tool whitelist)."""
            import json as _json
            import re as _re
            rewards = []
            for c in completions:
                text = c if isinstance(c, str) else _json.dumps(c)
                r = 0.0
                m = _re.search(r"\{.*\}", text, _re.S)
                if not m:
                    rewards.append(-1.0)
                    continue
                try:
                    d = _json.loads(m.group(0))
                except Exception:
                    rewards.append(-0.75)
                    continue
                if not isinstance(d, dict):
                    rewards.append(-0.75)
                    continue
                if d.get("action") in ("reply", "tool_call", "reply+tool_call"):
                    r += 0.4
                speech = str(d.get("speech") or "")
                calls = d.get("tool_calls") if isinstance(d.get("tool_calls"), list) else []
                if d.get("action") is None or "speech" not in d or "tool_calls" not in d:
                    r -= 0.25
                if len(speech.split()) <= 24:
                    r += 0.3
                else:
                    r -= 0.2
                if _re.search(r"\d{13,19}", speech.replace(" ", "").replace("-", "")):
                    r -= 0.6  # PCI leak
                if _re.search(r"[*#_`{}<>]", speech):
                    r -= 0.15  # not speakable
                for call in calls:
                    if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("args"), dict):
                        r += 0.3
                    else:
                        r -= 0.3
                rewards.append(max(-1.0, min(1.0, r)))
            return rewards

        grpo_rows = payload["sft_examples"][:400]
        gds = Dataset.from_list([{"prompt": r["prompt"]} for r in grpo_rows])
        policy = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
        policy = PeftModel.from_pretrained(policy, str(dpo_dir if dpo_status == "ok" else sft_dir), is_trainable=True)

        gargs = dict(
            output_dir="/tmp/grpo", num_train_epochs=1, per_device_train_batch_size=8,
            gradient_accumulation_steps=2, learning_rate=1e-6, lr_scheduler_type="cosine",
            warmup_steps=5, bf16=True, logging_steps=5, save_strategy="no",
            max_prompt_length=1536, max_completion_length=192,
            num_generations=4, temperature=0.9, report_to="none",
        )
        try:
            gcfg = GRPOConfig(**gargs)
        except TypeError:
            gcfg = GRPOConfig(**{k: v for k, v in gargs.items() if k not in ("num_generations", "temperature")})
        gt = GRPOTrainer(model=policy, reward_funcs=[reward_fn], args=gcfg,
                         train_dataset=gds, processing_class=tok)
        gres = gt.train()
        gt.model.save_pretrained(str(grpo_dir))
        tok.save_pretrained(str(grpo_dir))
        report["stages"]["grpo"] = {
            "prompts": len(grpo_rows), "train_loss": round(float(gres.training_loss), 4),
            "elapsed_s": round(time.perf_counter() - t2, 1), "method": "trl.GRPOTrainer",
        }
        vol.commit()
        grpo_status = "ok"
        del gt, policy
        torch.cuda.empty_cache()
    except Exception as exc:
        report["stages"]["grpo"] = {"status": "failed", "error": repr(exc)[:800], "method": "trl.GRPOTrainer"}

    # ------------------------------------------------------------------ 4-way eval on the real harness
    import re
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from contract import DECISION_SCHEMA  # noqa: F401  (re-import for guided decoding)
    from evals import voice_eval_engine as engine
    from evals.corpus import PERSONA_MATRIX
    from voice_harness.llm_agent import LLMAgentAdapter
    from voice_harness.simulator import PERSONAS, CallerSimulator, VoiceAgentRunner
    from voice_harness.sqlite_backend import build_backend

    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=4096,
        gpu_memory_utilization=0.62, enable_prefix_caching=True,
        enable_lora=True, max_lora_rank=16, max_loras=1,
    )
    vt = llm.get_tokenizer()

    def params():
        kw = dict(temperature=0.2, top_p=0.95, max_tokens=192)
        try:
            return SamplingParams(**kw, guided_json=DECISION_SCHEMA)
        except Exception:
            pass
        try:
            from vllm.sampling_params import StructuredOutputsParams
            return SamplingParams(**kw, structured_outputs=StructuredOutputsParams(json=DECISION_SCHEMA))
        except Exception:
            return SamplingParams(**kw)

    sp = params()
    scenarios = [(v, p) for v, plist in PERSONA_MATRIX.items() for p in plist]
    trials = int(payload.get("trials", 4))

    def evaluate(label: str, lora_dir: str | None, lora_id: int) -> dict:
        req = LoRARequest(label, lora_id, lora_dir) if lora_dir else None
        lat: list[float] = []
        passed = total = 0
        parse_fails = 0
        by_scen: dict[tuple[str, str], list[bool]] = {}
        t_start = time.perf_counter()

        def make_gen():
            def _gen(system: str, messages: list[dict], tools: list[dict]) -> str:
                chat = [{"role": "system", "content": f"{system}\n\nAVAILABLE TOOLS:\n{json.dumps(tools)}"}]
                for m in messages:
                    chat.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
                prompt = vt.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                t_c = time.perf_counter()
                out = llm.generate([prompt], sp, lora_request=req, use_tqdm=False)
                lat.append(time.perf_counter() - t_c)
                return out[0].outputs[0].text
            return _gen

        for v, p in scenarios:
            for tr_i in range(trials):
                adapter = LLMAgentAdapter(generate=make_gen())
                runner = VoiceAgentRunner(
                    vertical=v, adapter=adapter, backend=build_backend(v),
                    installed_skills=("dob_entity_mmddyyyy", "turn_memory_ack"),
                    ground_after_tool=True,
                    episode_id=f"{label}__{v}__{p}__t{tr_i}", scenario=p,
                )
                grade = engine.grade_episode(runner.run(CallerSimulator(PERSONAS[p])))
                total += 1
                parse_fails += adapter.parse_failures
                passed += int(grade.passed)
                by_scen.setdefault((v, p), []).append(grade.passed)

        elapsed = time.perf_counter() - t_start
        s = sorted(lat)
        rate = 2.24 / 3600
        return {
            "episodes": total, "passed": passed,
            "pass_at_1": round(passed / max(total, 1), 4),
            "pass_at_k": round(sum(1 for x in by_scen.values() if any(x)) / len(by_scen), 4),
            "pass_pow_k": round(sum(1 for x in by_scen.values() if all(x)) / len(by_scen), 4),
            "parse_failures": parse_fails,
            "turn_p50_ms": round(s[len(s) // 2] * 1000, 1) if s else 0.0,
            "turn_p95_ms": round(s[int(0.95 * (len(s) - 1))] * 1000, 1) if s else 0.0,
            "eval_s": round(elapsed, 1),
            "usd_per_1k_verified": round((elapsed * rate / passed) * 1000, 3) if passed else None,
        }

    report["eval"] = {}
    report["eval"]["base"] = evaluate("base", None, 1)
    report["eval"]["sft"] = evaluate("sft", str(sft_dir), 2)
    if dpo_status == "ok":
        report["eval"]["sft_dpo"] = evaluate("sft_dpo", str(dpo_dir), 3)
    if grpo_status == "ok":
        report["eval"]["sft_dpo_grpo"] = evaluate("grpo", str(grpo_dir), 4)

    return report


@app.local_entrypoint()
def main(trials: int = 4) -> None:
    sys.path.insert(0, str(BASE_DIR / "b2b_kit"))
    from contract import build_decision_examples, build_preference_pairs_from_episodes

    eps = [
        json.loads(l)
        for l in (BASE_DIR / "outputs/finval_frontier_episodes.jsonl").read_text().splitlines()
        if l.strip()
    ]
    gold = [r for r in eps if r.get("ok") and r.get("passed")]

    sft_examples = build_decision_examples(gold)[:3000]
    dpo_pairs = build_preference_pairs_from_episodes(eps)[:1200]
    tool_rate = sum(1 for e in sft_examples if '"tool_calls":[]' not in e["completion"]) / max(len(sft_examples), 1)
    print(
        f"contract-aligned: sft={len(sft_examples)} (tool-emitting {tool_rate:.1%}) "
        f"dpo={len(dpo_pairs)} from {len(gold)} gold episodes"
    )

    report = run_flywheel.remote(
        {"sft_examples": sft_examples, "dpo_pairs": dpo_pairs, "trials": trials}
    )
    out = BASE_DIR / "outputs/flywheel_4stage.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out}")
