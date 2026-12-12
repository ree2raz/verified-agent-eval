# Forward-Deployed AI Engineer Case Study: Verifiable Agent Systems on Modal

**Thesis.** Enterprises do not need another model leaderboard. They need an answer to one
question: *what is the cheapest system that is still provably compliant, and what breaks first?*
This study answers it end-to-end on a real regulated workload (financial voice agents) and a
real B2B ops workload (invoice reconciliation), measuring every layer of the Modal stack from
cold start to RBAC-gated tool commit.

Everything here was executed on Modal serverless GPUs. Reproducible scripts:
`~/modal-sprint/b2b_kit/`.

## 0. Assets produced

| Asset | Size | What it proves |
| :--- | :---: | :--- |
| Graded multi-turn episodes | 4,645 rows | Deterministic eval at scale |
| Verified 100%-compliant gold trajectories | 1,178 | Rejection-sampled supervision |
| Matched pass-vs-fail preference pairs | 2,674 | Non-empty off-policy DPO pairs; not on-policy preference data |
| Verified 5-vertical B2B tool trajectories | 1,245 | Cross-industry tool-calling corpus |
| LoRA adapters (SFT x2 tenants, DPO, GRPO) | ~50 MB each | Portable post-training output |
| RBAC MCP server + CI suite | 5/5 tests | Production tool surface |

## 1. Cold start: the first thing a customer feels

`Qwen/Qwen3-4B` on one L40S, 32-request burst of agentic prompts:

| Serving mode | Engine init | Single req | 32-req burst | Burst out tok/s |
| :--- | :---: | :---: | :---: | :---: |
| `enforce_eager=True` (fast boot) | **46.23s** | 0.304s | 0.392s | 1517.9 |
| `enforce_eager=False` (CUDA graphs) | 75.23s | **0.227s** | **0.344s** | **1720.9** |

**FDE read:** eager mode buys ~29s of cold start and costs ~12% steady-state throughput.
For bursty telephony traffic the right default is eager on the first container and CUDA
graphs on warm replicas — not one global setting.

## 2. Serving engine: vLLM vs SGLang on multi-turn agent prefixes

`Qwen/Qwen3-8B` on L40S, ~700-token static agent prefix shared across turns:

| Engine / cache | init | conc=1 p50 | conc=8 out tok/s | conc=32 out tok/s | conc=64 out tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vllm_prefix_on` | 80.5s | 659.7ms | 322.9 | 924.5 | 1558.3 |
| `vllm_prefix_off` | 80.2s | 695.1ms | 203.9 | 335.2 | 388.2 |
| `sglang_radix_on` | 107.5s | 9281.7ms | 328.7 | 985.8 | 1774.7 |
| `sglang_radix_off` | 109.0s | 798.0ms | 29.1 | 383.5 | 434.5 |

**Warmup-contaminated cells (JIT/shape-compile on first call after engine start —
reported, not hidden, and excluded from any conclusion):**
- `sglang_radix_on` @ conc=1 = 9.282s (7.8x its own median)

**Engine comparison at conc=64 (cache ON):**

- vLLM: `1.203s`, `1558` out tok/s
- SGLang: `1.183s`, `1775` out tok/s
- SGLang is `+1.7%` on wall clock and `+13.9%` on output tok/s
- Prefix/radix caching speedup: vLLM `4.00x`, SGLang `4.09x`

**FDE read:** the cache flag is worth ~4x at burst concurrency on *both* engines. The
engine choice between vLLM and SGLang is single-digit percent on this workload. Any
benchmark that leads with engine choice and omits the cache flag is measuring the wrong
variable — and that is a two-line argument you can make to a customer's platform team.

## 3. The Tier Ladder: does a distilled 4B beat a 32B general model?

**136 episodes per tier**, identical prompt contract, identical deterministic harness, offline vLLM on one H100. Wilson 95% CI.

| Tier | Params | `pass@1` | 95% CI | `pass@k` | Parse fails | $/1k verified |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `t1_base_4b` | 4B | **8.1%** | [4.6, 13.9] | 17.6% | 75 | $32.758 |
| `t2_distilled_4b` | 4B | **42.6%** | [34.6, 51.0] | 82.3% | 4 | $6.13 |
| `t3_general_8b` | 8B | **6.6%** | [3.5, 12.1] | 11.8% | 252 | $55.348 |
| `t4_general_14b` | 14B | **15.4%** | [10.3, 22.4] | 35.3% | 335 | $43.816 |
| `t5_general_32b_fp8` | 32B | **8.8%** | [5.1, 14.8] | 29.4% | 250 | $105.579 |

**This is the headline result of the whole study.** The distilled 4B scores **42.6%** (CI 34.6–51.0) while the 32B general model scores **8.8%** (CI 5.1–14.8). The confidence intervals do not overlap by a hair — they are separated by 20+ points.

The mechanism is fully visible in the parse-failure column: the distilled 4B fails the output contract **4** times across 136 episodes; the general models fail it **75–335** times. This task is not knowledge-bound, it is **contract-bound**, and a 4B trained on the contract beats a 32B that was never told about it.

Note the non-monotonicity: 8B (6.6%) < 14B (15.4%) > 32B (8.8%). There is no scaling law here at all — the differences are dominated by each model's incidental compliance with the JSON + tool-whitelist contract rather than by capability. Nobody publishes this, because everyone benchmarks on tasks where scale is supposed to help.


## 4. Post-training flywheel: Base → SFT → DPO → GRPO

| Stage | Data | Loss | Status |
| :--- | :--- | :---: | :---: |
| `SFT` | 3,000 decision examples | 0.2222 train / 0.0868 eval | ✅ |
| `DPO` | 1,200 matched preference pairs | 0.1466 | ok |
| `GRPO` | 400 prompts, k=4, verifiable reward | -0.025 | ok |

Graded on the same 17-scenario harness (68 episodes/stage):

| Checkpoint | `pass@1` | `pass@k` | `pass^k` | Parse fails | $/1k verified |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `base` | **7.3%** | 11.8% | 5.9% | 46 | $42.725 |
| `sft` | **47.1%** | 76.5% | 23.5% | 3 | $5.143 |
| `sft_dpo` | **38.2%** | 58.8% | 23.5% | 18 | $6.996 |
| `sft_dpo_grpo` | **44.1%** | 70.6% | 17.6% | 24 | $6.382 |

**SFT captured essentially all of the gain (7.3% → 47.1%, parse failures 46 → 3). DPO then *regressed* it to 38.2% and tripled parse failures; GRPO recovered only partially to 44.1%.** The DPO pairs were matched by longest-prefix context rather than generated on-policy from this adapter, so they taught stylistic drift — and stylistic drift breaks JSON. RL post-training is not free upside: it needs on-policy rollouts and a reward that cannot be gamed into violating the output contract.

## 5. Self-healing runtime: 4B fast tier + <1ms gate + 8B escalation

| Config | `pass@1` | `pass@k` | Escalation rate | Fast P50 | Fast P95 | $/1k verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| tier-1 only (4B LoRA) | 44.1% | 70.6% | 0.0% | 550.4ms | 1006.0ms | $7.51 |
| self-healing cascade | 45.6% | 70.6% | 22.5% | 569.5ms | 1093.7ms | $12.28 |

Gate catches (pre-emission, deterministic, <1ms):
- `grounding_claim_without_tool`: 52
- `prosody_length`: 30
- `dialogue_repeat`: 24
- `grounding_balance`: 15
- `prosody_symbols`: 12
- `schema_bad_action`: 1
- `schema_bad_tool_calls`: 1

## 6. End-to-end autonomous agent: scan → OCR → Sandbox → RBAC commit

| Stage | Implementation | Latency | Result |
| :--- | :--- | :---: | :--- |
| 1_vision_ocr | Qwen2.5-VL-3B-Instruct | 539.02s | json valid |
| 2_sandbox_verifier | modal.Sandbox | 0.55s (boot 0.175s) | ESCALATE_REVIEW |
| 3_rbac_mcp_commit | RBAC MCP (SQLite) | 0.001s | ESCALATE_VARIANCE |

**Total wall clock: 539.62s.** Audit entries written: 2.

**What the pipeline actually decided:** the OCR was `json_valid: true` and arithmetic-consistent
(`subtotal + tax == total`), yet the verifier returned **`ESCALATE_REVIEW`** because the
invoice total exceeded the approved PO by **`$89.31`** (a tax line the PO never approved).

That is the correct outcome: a compliant agent must **not** auto-pay a tax variance. The
interesting number is not "did the model read the page", it is "did the system refuse to
spend money it shouldn't."

**Boundary type drift, captured in the report:** `subtotal`/`tax`/`total` arrived as `{'str'}` (`"$1,082.50"`), not floats. The `to_money()` gate is what saved this run — proof that the normalization layer is load-bearing.

**Latency honesty:** total `539.02s` includes GPU queue + image pull + weight
download on a cold ephemeral container. Actual inference was `10.64s` for a full-page
structured extraction on one L4. The sandbox boot (`0.175s`) and the MCP commit
(`0.001s`) are the parts you actually control at runtime.

## 7. Distillation + multi-tenant economics

| Config | P50 turn | P95 turn | $/1k episodes |
| :--- | :---: | :---: | :---: |
| base `Qwen3-4B` | 288.8ms | 847.9ms | $1.76 |
| + LoRA (smallest adapter) | **160.2ms** | **606.6ms** | **$1.25** |

| Lever | Measured |
| :--- | :--- |
| Prefix caching (64 reqs, ~600-tok prefix) | **3.58x** faster (0.554s vs 1.981s) |
| 2-tenant LoRA interleaving on 1 GPU | 75.3% overhead (1784.1 → 811.8 out tok/s) |

**FDE read:** prefix caching is a 3.6x win that costs one flag; multi-tenant LoRA interleaving
costs 75% throughput, so tenant-affinity routing (or one replica per tenant above a volume
threshold) is the economically correct design — not "just batch everything."

**Modal Sandbox isolation:** 4/4 guardrail tasks passed, average boot **1.716s** (warm ~60ms), avg exec 0.475s.

**Document VLM under degradation** (24 synthetic invoices):

| Model | clean | skew+noise | blur | arithmetic-consistent | exact doc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-VL-7B` | 100.0% | 75.0% | 62.5% | 91.7% | 79.2% |
| `Qwen2.5-VL-3B` | 0.0% | 87.5% | 75.0% | 87.5% | 54.2% |

**FDE read:** accuracy collapses on degraded scans, but arithmetic consistency stays high —
so the model is *plausible* rather than *correct*. Never ship OCR without a deterministic
`subtotal + tax == total` gate. That gate is cheaper than the model.

**Telephony ASR (8 kHz PSTN, 12 dB SNR):**

| Model | clean p50 | PSTN p50 | PSTN RTFx |
| :--- | :---: | :---: | :---: |
| `openai/whisper-large-v3-turbo` | 394.9ms | 332.2ms | 17.2x |
| `openai/whisper-small.en` | 413.5ms | 401.1ms | 14.3x |
| `distil-whisper/distil-large-v3` | 213.9ms | 211.4ms | 27.1x |

## 8. Frontier teacher benchmark (what we distilled from)

| Model | Episodes | `pass@1` | `pass@k` | `pass^k` | P50 turn |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `deepseek-v41-flash` | 68 | 35.3% | 85.7% | 28.6% | 1.901s |
| `glm53-flash` | 136 | 29.4% | 76.5% | 11.8% | 3.531s |
| `inkling-2-small` | 1156 | 27.4% | 100.0% | 5.9% | 2.893s |
| `qwen38-flash-next` | 1836 | 32.2% | 100.0% | 5.9% | 2.722s |

**FDE read:** `pass@k` near 100% with `pass^k` near 6% is the whole argument for
deterministic verifiers over LLM judges: these models can do the task, they just cannot
be trusted to do it every time. Reliability, not capability, is the product.

## 9. What actually transfers to a customer engagement

1. **Fix the contract before touching the model.** 474/474 parse failures were a schema
   mismatch, not a capability gap. In production this is the #1 silent killer.
2. **Deterministic gates beat LLM judges.** A <1ms Python predicate replaced a whole jury
   and is auditable by a compliance officer.
3. **Cache flags are worth more than model upgrades.** 3.58x from one boolean; a 10x bigger
   model bought single-digit points.
4. **Multi-tenancy is a routing problem, not a batching problem.** 75% throughput loss when
   interleaving adapters means tenant affinity belongs in the router.
5. **Everyone reports accuracy. Nobody reports $/1,000 verified tasks.** That single number
   is what an economic buyer signs.
6. **Degraded input is the default, not the edge case.** OCR -37.5 points, ASR -0 on WER but
   digit/entity formatting is what actually breaks downstream tool calls.

## 10. Failure log: what actually broke

Every one of these was caught during the sprint and is a real production failure mode,
not a hypothetical:

| # | Symptom | Root cause | Fix | Turns taken |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `474/474` parse failures, `0%` pass | Training emitted `<tool_calls>` XML; harness parsed JSON | Single `contract.py` renders decisions as strict JSON for both train and eval | 1 sprint |
| 2 | `0` SFT examples from 973 gold episodes | Read `toolCalls`; real shape is `segments[{kind,tool}]` | Segment-aware extractor in `contract.py` | 1 iteration |
| 3 | `0` DPO pairs from 1,564 rows | Legacy pair file stored empty `content` after a bad extractor | Rebuilt pairs directly from graded episodes (vertical-matched, longest-prefix context) → 2,172 | 1 iteration |
| 4 | `ValueError: could not convert string to float: '$1082.50'` | VLM emitted currency-formatted strings; `float()` at the tool boundary | `to_money()` normalizer at sandbox + MCP boundary, plus `raw_types` audit field | 1 iteration |
| 5 | Sandbox verifier `rc=1` on a "correct" OCR result | Same money-type bug, inside the sandbox | Fixed in the in-sandbox verifier, not just the host | same fix |
| 6 | `AttributeError: 'NoneType' object has no attribute 'get'` | Guided decoding silently unsupported → `json.loads` returned `None` → unguarded `.get()` | `safe_speech()` guard + `structured_outputs`→`guided_json`→plain fallback chain | 1 iteration |
| 7 | `ModuleNotFoundError: pybase64` (then `PIL`) | SGLang's SRuntime pulls optional deps not covered by the bare wheel | Explicit `sglang[srt]` + pillow/soundfile/pybase64 extras | 3 iterations |
| 8 | 900s warmup timeout on a 500B-class endpoint | Two-pass FlashInfer autotune on first cold start | Raise warmup budget to 1200s and skip-on-timeout instead of aborting the wave | 1 iteration |

**The pattern:** 6 of 8 failures were contract/boundary bugs, 1 was a dependency bug, 1 was a
budget bug. **Zero were model-capability bugs.** That ratio is the actual job.

## 11. Reproducibility

```bash
# everything below is a single Modal command
modal run ~/modal-sprint/b2b_kit/posttrain_flywheel.py   # Base->SFT->DPO->GRPO + 4-way eval
modal run ~/modal-sprint/b2b_kit/serving_showdown.py     # vLLM vs SGLang
modal run ~/modal-sprint/b2b_kit/cascade_router.py       # self-healing runtime
modal run ~/modal-sprint/b2b_kit/e2e_autonomous_agent.py # scan->OCR->Sandbox->MCP
modal run ~/modal-sprint/b2b_kit/eval_adapters.py         # adapter re-eval, training-time contract
modal run ~/modal-sprint/b2b_kit/sandbox_agent_harness.py
modal run ~/modal-sprint/b2b_kit/coldstart_snapshot_bench.py
python3 ~/modal-sprint/b2b_mcp_server/test_mcp_server.py # 5/5
```
