# What I Learned Building a Verified Agent-Evaluation Stack on Modal

Everything below came out of one ~36-hour sprint: **4,645 graded multi-turn episodes**, five
model tiers, one 4B LoRA, six measurement suites, and **nine real failures**. Total spend
~$39. Every number is reproducible from `code/`; every claim has a measurement file behind it.

This document is organised as *findings* (what is true about the workload) and *process
learnings* (what is true about doing this kind of work), because the second category cost more
money than the first.

---

## Part 1 — Findings about agent workloads

### 1.1 The task was contract-bound, not knowledge-bound

The single most important result. Five tiers, **136 episodes each**, identical prompt contract,
identical deterministic harness:

| Tier | Params | pass@1 | 95% CI | Parse fails | $/1k verified |
| :--- | :---: | ---: | :---: | ---: | ---: |
| base Qwen3-4B | 4B | 8.1% | [4.6, 13.9] | 75 | $32.76 |
| **+ finval LoRA** | **4B** | **42.6%** | **[34.6, 51.0]** | **4** | **$6.13** |
| Qwen3-8B | 8B | 6.6% | [3.5, 12.1] | 252 | $55.35 |
| Qwen3-14B | 14B | 15.4% | [10.3, 22.4] | 335 | $43.82 |
| Qwen3-32B (FP8) | 32B | 8.8% | [5.1, 14.8] | 250 | $105.58 |

**A 4B specialist beat a 32B general model by 33.8 points at 1/17th the cost per verified call.**
The confidence intervals are separated by 20+ points, not marginally.

The mechanism is in the parse-failure column: our model failed the output contract **4 times in
136 episodes**; the general models failed it **75–335 times**. The 32B knew more about debt
collection than our 4B ever will, and still could not reliably emit
`{"action","speech","tool_calls"}` against a tool whitelist.

**Scale inverted the ranking:** 8B (6.6%) < 14B (15.4%) > 32B (8.8%). There is no scaling law
when the binding constraint is an interface nobody trained for.

### 1.2 Parse failures are the dominant failure mode, and they hide in aggregate metrics

Our first distillation attempt produced **474 parse failures in 474 turns** and a `pass@1` of
exactly 0%. The training data emitted `<tool_calls>` XML; the harness parsed JSON. The model was
fine. The contract was wrong.

After alignment: **4 parse failures**, `pass@1` 47.1%. A ~6.4× quality jump with **zero change to
the model or the data**.

Practical rule: **count parse failures as a first-class metric**, not an error log. It was a
better predictor of downstream success than loss or accuracy in every run.

### 1.3 Reliability, not capability, is the product

Frontier teachers reached **`pass@k` ≈ 100%** while `pass^k` sat near **6%** across 17 scenarios.
They can do the task; they cannot be trusted to do it every time. Any deployment decision made on
`pass@1` alone is wrong. `pass^k` is the number that maps to "will this fail on a customer call."

### 1.4 A <1ms deterministic gate beats an expensive model as a safety layer

The pre-emission gate (schema + ≤24 spoken words + no card digits + no unspeakable symbols +
"no claim without a tool call") caught **135 violations in 467 turns** at effectively zero cost
and is auditable by a compliance officer. It caught the *actual* dominant failure —
`grounding_claim_without_tool` (52 occurrences) — which is a state-machine violation, not a
reasoning problem.

### 1.5 LLM-jury judges are unreliable; measure how unreliable before trusting one

Cross-family judge arena (F1 vs deterministic ground truth / Cohen's κ / turn-swap flip rate):

| Judge | F1 | κ | flip rate | parse errors |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-14B | 0.833 | 0.667 | 12.5% | 0 |
| Ministral-8B | 0.615 | 0.348 | 20.8% | 9 |
| OLMo-2-13B | 0.462 | 0.201 | 12.5% | 7 |

Inter-judge Fleiss κ was **0.193**. If your eval is an LLM judge with κ ≈ 0.2, you are measuring
noise and calling it quality.

### 1.6 Post-training saturates early, and RL on bad preferences destroys reliability

| Stage | Data | pass@1 | parse fails |
| :--- | :--- | ---: | ---: |
| base | — | 7.3% | 46 |
| **SFT** | 3,000 decision examples | **47.1%** | **3** |
| + DPO | 1,200 preference pairs | 38.2% | 18 |
| + GRPO | 400 prompts, k=4 | 44.1% | 24 |

**DPO regressed quality and tripled parse failures.** Cause: pairs were matched from *other*
models' episodes by longest-prefix context, i.e. **off-policy**. Off-policy DPO taught stylistic
drift, and stylistic drift breaks JSON. GRPO partially recovered but never beat plain SFT.

Separately, **+21% more gold data did not help** (1,178 vs 973 gold: 41.2% vs 47.1%, within
noise at n=34). The win came from contract alignment + distillation, and it saturates around
~1,000 verified trajectories.

### 1.7 Quantization: FP8 is the wrong default, AWQ-Int4 is the right one

Same harness, LoRA loaded, 34 episodes each:

| Precision | pass@1 | p95 turn | $/1k verified |
| :--- | ---: | ---: | ---: |
| bf16 | 55.9% | 1,092ms | $8.82 |
| FP8 | **35.3%** | 875ms | **$11.99** |
| AWQ-Int4 | 50.0% | **453ms** | **$6.11** |

FP8 was *worse on both axes* — 21 points of quality lost and 12% higher cost per verified task,
because throughput gains didn't pay for the accuracy loss. AWQ-Int4 kept 89% of bf16 quality at
**2.4× lower p95 and 31% lower cost**. The intuitive "quantize to save money" reflex picked the
worst option.

### 1.8 Speculative decoding hurts short-output agent turns

n-gram spec decode, 4 turns/session, L40S:

| Concurrent sessions | baseline p95 | spec p95 |
| ---: | ---: | ---: |
| 1 | 138ms | **131ms** |
| 8 | 379ms | 349ms |
| 32 | **476ms** | 488ms |
| 64 | **616ms** | **731ms ← breaches 700ms SLA** |

Speculative decoding only helps at concurrency 1. Agentic outputs are ~40 tokens, so
draft-verify overhead cannot amortise — and prefix caching already captured the reuse that n-gram
lookup would exploit. "Spec decode for latency" is wrong for this workload shape.

### 1.9 Prefix caching is worth 4× — and it's one boolean

vLLM, Qwen3-8B, ~700-token static agent prefix:

| concurrency | cache ON | cache OFF | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.66s | 0.70s | 1.05× |
| 8 | 0.72s | 1.14s | 1.59× |
| 32 | 1.01s | 2.78s | 2.77× |
| 64 | 1.20s | 4.82s | **4.00×** |

vLLM vs SGLang on the same test: **4.00× vs 4.09×** — engine choice is single-digit percent,
the cache flag is the whole story. SGLang was +1.7% wall clock and +13.9% output tok/s at conc=64.

### 1.10 Multi-tenant LoRA is a routing problem, not a batching problem

Interleaving two LoRA adapters on one L40S cost **75.3% throughput**
(1,784 → 812 out tok/s). Tenant-affinity routing — or one replica per tenant above a volume
threshold — is the economically correct design. "Just batch everything" is measurably wrong.

### 1.11 Batching is where the money is, and it's large

| Concurrent sessions | out tok/s | ms per session-turn |
| ---: | ---: | ---: |
| 1 | 73 | 151 |
| 8 | 458 | 29 |
| 32 | 1,366 | 9.8 |
| 64 | 2,133 | **6.6** |

**23× better cost-per-turn going from 1 to 64 concurrent sessions**, with p95 still under SLA.
That is the argument for a warm replica over per-request serverless above ~2k calls/day.

### 1.12 Cold start is a config choice with a measurable trade

Qwen3-4B on L40S, 32-request burst:

| mode | engine init | single req | 32-req burst | out tok/s |
| :--- | ---: | ---: | ---: | ---: |
| `enforce_eager=True` | **46.2s** | 304ms | 392ms | 1,518 |
| `enforce_eager=False` | 75.2s | **227ms** | **344ms** | **1,721** |

Eager buys ~29s of cold start and costs ~12% steady-state throughput. The right default is eager
for the first container and CUDA graphs on warm replicas — not one global setting.

### 1.13 Self-healing cascade: architecture was fine, the escalation target wasn't

| Config | pass@1 | escalation rate | fast p95 | $/1k verified |
| :--- | ---: | ---: | ---: | ---: |
| tier-1 only (4B LoRA) | 44.1% | — | 1,006ms | **$7.52** |
| self-healing cascade → 8B | 45.6% | 22.5% | **1,094ms** | **$12.28** |

+1.5 points (one episode in 68) for +63% cost **and a worse p95**, because escalated turns cost
971ms and land on the tail. The gate works; escalating to an 8B that is no better at these
particular failures does not. This is a test of the *target*, not of the architecture.

### 1.14 Vision OCR is plausible, not correct — the gate is load-bearing

24 synthetic invoices, three degradation levels:

| Model | clean | skew+noise | blur | arithmetic-consistent | exact doc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-7B | 100% | 75% | 62.5% | 91.7% | 79.2% |
| Qwen2.5-VL-3B | 0% | 87.5% | 75% | 87.5% | 54.2% |

Accuracy collapses on degraded scans while arithmetic consistency stays high — the model is
**fluent**, not **correct**. Never ship document extraction without deterministic
`subtotal + tax == total` and check-digit gates. The gate is cheaper than the model.

Concretely: our end-to-end pipeline **refused to auto-pay** an `$89.31` tax variance that the OCR
had read perfectly. That refusal is the product.

### 1.15 Boundary type drift is the silent killer in document AI

The VLM returned `"$1,082.50"` (string) where the schema said number. `float()` raised, the
sandbox verifier returned `rc=1`, and the pipeline died **on a correct extraction**. The fix was a
`to_money()` normaliser at the boundary plus a `raw_types` audit field — not a bigger model.

### 1.16 Modal Sandboxes make per-action verification economical

Warm `modal.Sandbox` boot: **59–175ms**, isolated execution ~0.5s. At that price you can verify
*every* agent action in a fresh sandbox rather than trusting a prompt. That changes the
architecture: move trust from the model to the runtime.

### 1.17 Telephony ASR is good enough; entity formatting is what breaks

8 kHz PSTN at 12 dB SNR, 8 utterances:

| Model | clean p50 | PSTN p50 | PSTN RTFx |
| :--- | ---: | ---: | ---: |
| distil-whisper-large-v3 | 214ms | 211ms | 27.1× |
| whisper-large-v3-turbo | 395ms | 332ms | 17.2× |
| whisper-small.en | 414ms | 401ms | 14.3× |

PSTN degradation barely moved latency or WER. The real breakage was **digit formatting** —
"four zero nine" vs "409" — which is why spoken-entity normalisers, not better ASR, are the
high-leverage investment.

---

## Part 2 — Process learnings (these cost the money)

### 2.1 Silent zeros are worse than crashes

A scale-up run printed `[scale] DONE: 3,935 -> 3,935 episodes (+0)` and exited 0. It had failed
completely: `FileNotFoundError: 'modal'` because I built a sanitised `PATH` for subprocesses that
omitted `~/.local/bin`. A `+0` looks like "nothing to do" and sails past naive checks.

**Fix:** preflight — resolve the binary on the constructed PATH and run a real command before
starting work. Also abort chains on failure instead of `|| echo FAILED`.

### 2.2 `try/except` around a pipeline stage deletes your ability to debug it

My flywheel wrapped DPO and GRPO in `try/except` that stored the exception in a dict — which was
never written, because a later stage crashed. Result: two stages "failed" and I could not tell you
why. Hours lost.

**Fix:** print the exception. Persist stage status to disk. A swallowed error is a bug you will
pay for twice.

### 2.3 Existence checks must target the artifact, not the directory

`Path(adapter_dir).exists()` was true because the trainer creates the directory *before* writing.
vLLM then died with `LoRAAdapterNotFoundError: No adapter found`. Same class of bug appeared in
two scripts.

**Fix:** check for `adapter_config.json` — the file that actually makes it loadable.

### 2.4 Library API drift will silently kill your training stage

`SFTConfig(warmup_ratio=...)` → `TypeError`. `DPOConfig(max_prompt_length=...)` → removed.
`GRPOConfig(max_prompt_length=...)` → removed. Three separate failures from TRL minor versions.

**Fix:** a `filter_kwargs(cls, kwargs)` helper using `inspect.signature` that drops unsupported
keys and **prints what it dropped**. After adding it, both DPO and GRPO trained first try.

### 2.5 `modal volume get` needs an existing destination directory

Passing a non-existent destination path produced a **single 127 MB file named after the
directory** — its contents were a README and a metrics JSON, while `file` reported "SGML
document". The adapter upload then silently skipped the model repo because
`adapter_config.json` wasn't there.

**Fix:** download into an existing dir with a trailing slash. And let the publish script refuse
to upload rather than upload mislabeled garbage — that guard is what surfaced the problem.

### 2.6 A prompt contract that differs between train and serve is the highest-severity bug class

My evaluation prompt lacked the tool whitelist and JSON schema that training used. The same
adapter scored **5.9%** in one harness and **55.9%** in another. Almost a 10× difference from
prompt text alone.

**Fix:** one module (`contract.py`) renders the prompt for *both* paths. If train and eval can
diverge, they will.

### 2.7 No progress logging means you cannot distinguish "slow" from "hung"

A 4-way eval ran 14 minutes with zero output. I could not tell whether it was working. It was
slow — 136 episodes × ~8 turns × 192 tokens. But I had no way to know, and I nearly killed it.

**Fix:** print per-stage progress. Instrumentation is not overhead; it is the difference between
a decision and a guess.

### 2.8 Cost estimates from a single data point are dangerously wrong

I extrapolated **$1.54 per 1,000 episodes** from one billing row and projected $15 for a run that
actually costs **~$8.50 per 1,000** once cold starts and provisioning are included. A 5.5× error,
discovered only when the balance hit $14 instead of $25.

**Fix:** measure twice, and re-derive the unit cost from the *current* run before scaling it.

### 2.9 Killing a parent process does not kill the Modal app

I SIGTERM'd a chained script; the Modal container kept running and billing. Also: `pkill -f
"run_finval_frontier.py"` matched **my own shell's command line** and killed the command that was
supposed to clean up.

**Fix:** stop apps explicitly (`modal app stop -y`, `modal endpoint stop -y`), then verify
`modal container list` returns zero. Never assume process death implies container death.

### 2.10 Underpowered eval is the easiest way to publish a wrong conclusion

At 34 episodes, one episode = 2.9 points. A 5.9-point "regression" was 2 episodes. At 136
episodes, one episode = 0.7 points and the same gap becomes meaningful.

**Fix:** publish `one_episode_pt` and Wilson CIs next to every rate. If the CI is wider than the
effect, you have a direction, not a finding.

### 2.11 Report the negative results and the caveats, in the main table

The most valuable outputs were the failures: FP8 being worse, spec decode hurting, DPO
regressing, the cascade not paying for itself, more data not helping. Each has a mechanism, and
each would have been invisible if I'd only reported the best run.

Two specific honesty fixes I made after the fact:
- A capacity model claimed "p95 607ms, SLA PASS" — but that was at `max_tokens=48`. At the real
  agent budget (`max_tokens=192`) p95 is **1,094ms, SLA FAIL**. Both numbers now appear.
- Outlier cells caused by JIT warmup are **flagged and excluded** from conclusions rather than
  quietly reported as latency.

---

## Part 3 — The short version

1. **Fix the contract before you touch the model.** It was worth 6.4× and it cost nothing.
2. **A 4B specialist can beat a 32B generalist when the task is an interface**, and it's 17×
   cheaper. Measure `pass^k`, not `pass@1`.
3. **Prefix caching is a 4× lever; engine choice is 2%.** Most benchmark writing gets this
   backwards.
4. **FP8 is not the cheap option.** AWQ-Int4 was 2.4× lower p95 and 31% cheaper per verified task.
5. **Deterministic gates beat both LLM judges and bigger models** for compliance-shaped work — and
   they're auditable, which is the part enterprises actually buy.
6. **Off-policy RL hurts.** DPO on matched-but-not-on-policy pairs made a 47% model into a 38%
   model and broke its JSON.
7. **Your cost model is wrong until you measure it twice.** A 5.5× error is normal.
8. **Ship the failure taxonomy.** Six of nine failures were contract/boundary bugs, one dependency,
   one budget. **Zero were model-capability bugs.** That ratio is the job.

---

## Reproduction

```bash
python3 -m unittest discover -s ci -v      # 13 tests, GPU-free, ~1.4s
modal run code/tier_ladder.py              # the headline 5-tier result
modal run code/quant_sweep.py              # bf16 / FP8 / AWQ-Int4
modal run code/spec_session_bench.py       # spec decode + concurrent sessions
modal run code/serving_showdown.py         # vLLM vs SGLang
modal run code/cascade_router.py           # self-healing runtime
modal run code/e2e_autonomous_agent.py     # scan -> OCR -> Sandbox -> RBAC MCP
modal run code/sandbox_agent_harness.py    # sandbox isolation benchmark
```

Local-only, no GPU: `tools/capacity_model.py`, `tools/publish_bundle.py`.

Data: **4,645 graded episodes**, **1,178 verified gold trajectories**, **2,674 off-policy DPO pairs**,
**1,245 verified 5-vertical B2B tool-calling trajectories** — on Hugging Face, link in README.
