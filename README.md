# Verified Agent Evaluation & Distillation on Modal

A ~36-hour compute sprint that turned **$39 of serverless GPU time** into a reproducible,
deterministic evaluation stack, a published dataset, and one sharp result:

> **A distilled 4B model beat a 32B general model by 33.8 points on the same task — at 1/17th the
> cost per verified call — because the task was contract-bound, not knowledge-bound.**

| | |
| :--- | :--- |
| **Dataset** | [`ree2raz/finval-agent-distillation`](https://huggingface.co/datasets/ree2raz/finval-agent-distillation) — 4,645 graded episodes, 1,178 verified gold trajectories, 2,674 off-policy DPO pairs, 1,245 B2B tool-calling trajectories |
| **Adapter** | [`ree2raz/qwen3-4b-finval-lora`](https://huggingface.co/ree2raz/qwen3-4b-finval-lora) — Qwen3-4B LoRA, distilled from verified trajectories |
| **Headline writeup** | [`CASE_STUDY.md`](CASE_STUDY.md) — 12 sections, every number measured |
| **What I learned** | [`LEARNINGS.md`](LEARNINGS.md) — 17 findings + 11 process lessons |
| **Session memory** | [`SESSION_MEMORY.md`](SESSION_MEMORY.md) — where everything lives, all 16 failures + fixes, numbers, how to resume |

---

## The Tier Ladder (the main result)

136 episodes per tier, identical prompt contract, identical deterministic harness, one H100:

| Tier | Params | pass@1 | 95% CI | pass@k | Parse fails | $/1k verified |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: |
| base Qwen3-4B | 4B | 8.1% | [4.6, 13.9] | 17.6% | 75 | $32.76 |
| **+ finval LoRA** | **4B** | **42.6%** | **[34.6, 51.0]** | **82.3%** | **4** | **$6.13** |
| Qwen3-8B | 8B | 6.6% | [3.5, 12.1] | 11.8% | 252 | $55.35 |
| Qwen3-14B | 14B | 15.4% | [10.3, 22.4] | 35.3% | 335 | $43.82 |
| Qwen3-32B (FP8) | 32B | 8.8% | [5.1, 14.8] | 29.4% | 250 | $105.58 |

The parse-failure column is the explanation: our model fails the output contract **4 times in 136
episodes**; the general models fail it **75–335 times**. Scale inverted the ranking
(8B < 14B > 32B) because the binding constraint is an interface, not knowledge.

---

## Other measured results

| Finding | Number |
| :--- | :--- |
| Contract alignment (train/serve prompt match) | **0% → 47.1% pass@1** on the same weights |
| Prefix caching at burst concurrency (conc=64) | **4.00×** vLLM / **4.09×** SGLang |
| vLLM vs SGLang at conc=64 | **+1.7%** wall clock, **+13.9%** out tok/s |
| FP8 vs bf16 | **-20.6 points** quality, **+36%** cost — worse on both axes |
| AWQ-Int4 vs bf16 | **-5.9 points** quality, **-58% p95**, **-31% cost** |
| n-gram speculative decoding @ 64 sessions | p95 **616ms → 731ms** (breaches 700ms SLA) |
| Multi-tenant LoRA interleaving on 1 GPU | **-75.3%** throughput |
| Batching 1 → 64 concurrent sessions | **23×** better cost per session-turn |
| Cold start: eager vs CUDA graphs | **46.2s vs 75.2s** init, **-12%** steady-state tput |
| DPO on off-policy pairs | **47.1% → 38.2%**, parse fails **3 → 18** |
| Document VLM on blurred scans | **100% → 62.5%** exact-doc accuracy |
| Modal Sandbox warm boot | **59–175ms** per isolated action |
| End-to-end agent | refused to auto-pay an **$89.31** tax variance |

---

## Repository layout

```
CASE_STUDY.md         12-section technical report with every measurement
LEARNINGS.md          17 findings + 11 process lessons (the interesting part)
CAPACITY_MODEL.md     unit economics + scale projection, with measured-vs-projected columns
code/                 every script, runnable with `modal run`
code/ci/              13-test regression suite (stdlib only, GPU-free, ~1.4s)
measurements/         all 21 raw measurement JSONs
adapters/             NOT in git (129 MB/file exceeds GitHub limits) — see Hugging Face
```

Datasets live on Hugging Face rather than in git — 319 MB of trajectories does not belong in a
repository. See the link at the top.

---

## Reproduce

```bash
python3 -m unittest discover -s code/ci -v      # 13 tests, GPU-free, ~1.4s

modal run code/tier_ladder.py                   # the headline 5-tier result
modal run code/quant_sweep.py                   # bf16 / FP8 / AWQ-Int4
modal run code/spec_session_bench.py            # spec decode + concurrent sessions
modal run code/serving_showdown.py              # vLLM vs SGLang, prefix cache on/off
modal run code/cascade_router.py                # self-healing 4B -> 8B escalation
modal run code/e2e_autonomous_agent.py          # scan -> OCR -> Sandbox -> RBAC MCP
modal run code/sandbox_agent_harness.py         # sandbox isolation benchmark
modal run code/posttrain_flywheel.py            # Base -> SFT -> DPO -> GRPO
```

Local, no GPU: `python3 code/../tools/capacity_model.py`, `tools/publish_bundle.py`.

---

## What this is and isn't

**Is:** a deterministic, reproducible evaluation harness for multi-turn financial voice agents;
a distillation pipeline from verified trajectories; a set of deployment measurements that answer
"cheaper / faster / does it hold under load" with numbers and confidence intervals; and an honest
failure taxonomy.

**Isn't:** a claim that these 4B adapters are production-ready. The best configuration reaches
**42.6% `pass@1`** on a hard 17-scenario compliance benchmark, and **p95 turn latency of 1,094ms
misses a 700ms voice SLA** on a single L40S. Both are reported as measured.

The value is in the method and the measurements, not in a demo that hides its failures.

---

## Licence

Code MIT. Datasets and adapters Apache-2.0. Trajectories were generated by open-weight teachers on
synthetic scenarios and filtered by the deterministic verifier in `code/`; base model weights
remain under their own licences (Qwen).
