# Session Memory

Operational memory from the 2026-11-29 sprint. Not a narrative — this is the file to read first
if you (or a future agent) pick this work up cold. It records **where things live, what the
numbers are, and which mistakes must not be repeated.**

---

## 1. Where everything lives

### Modal (workspace `bytebyte1001`, environment `main`)

| Kind | Name | Notes |
| :--- | :--- | :--- |
| Volume | `fin-lab-vol` | 1 TiB free tier. Holds model cache + all adapters |
| Volume path | `/vol/adapters/flywheel/sft` | SFT adapter, 973-gold corpus — **the one used in the tier ladder** |
| Volume path | `/vol/adapters/flywheel/dpo` | DPO adapter (regressed; kept for evidence) |
| Volume path | `/vol/adapters/flywheel/grpo` | GRPO adapter (regressed; kept for evidence) |
| Volume path | `/vol/adapters/flywheel_big/sft` | SFT adapter, 1,178-gold corpus |
| Volume path | `/vol/adapters/qwen3-4b-finval-lora` | First distillation run (XML-tagged, broken contract) |
| Volume path | `/vol/adapters/qwen3-4b-b2b-ops-lora` | Tenant B, 5-vertical B2B ops |
| Endpoints | **none active** | All created endpoints were explicitly stopped |

**Endpoints created and stopped this session** (names are reusable, IDs are not):
`inkling-2-small`, `qwen38-flash-next`, `deepseek-v41-flash`, `glm53-flash`.

### Hugging Face (`ree2raz`) — both **public**, verified with unauthenticated HTTP 200

- `https://huggingface.co/datasets/ree2raz/finval-agent-distillation` (53 files, 319 MB)
- `https://huggingface.co/ree2raz/qwen3-4b-finval-lora`

### GitHub

- `https://github.com/ree2raz/verified-agent-eval` — public, 56 files, small (no weights)

### Local

| Path | Contents |
| :--- | :--- |
| `~/modal-sprint/b2b_kit/` | All `modal run` scripts |
| `~/modal-sprint/tools/` | `capacity_model.py`, `publish_bundle.py`, `publish_hf.py` |
| `~/modal-sprint/ci/` | 13-test GPU-free regression suite |
| `~/modal-sprint/b2b_mcp_server/` | RBAC MCP server + tests |
| `~/modal-sprint/outputs/` | 23 measurement JSONs + derived data |
| `~/modal-sprint/publish/` | Built upload bundle (319 MB) |
| `~/fde-portfolio/` | The git repo that was pushed |
| `~/finval/fin_agent_eval_lab/` | The pre-existing eval harness this all runs on |

### Credentials — paths only, values never recorded here

- `~/.config/finval/modal.env` — Modal token ID/secret, `HF_TOKEN`, `GITHUB_TOKEN`
- `~/modal-sprint/.proxy.env` — Modal proxy token for endpoint auth (mode 600)

Load with `set -a; source ~/.config/finval/modal.env; set +a`.

---

## 2. The numbers (quick reference)

### Tier ladder — the headline (136 episodes/tier, one H100, identical contract)

| Tier | Params | pass@1 | 95% CI | pass@k | parse fails | $/1k verified |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: |
| base Qwen3-4B | 4B | 8.1% | [4.6, 13.9] | 17.6% | 75 | $32.76 |
| **+ finval LoRA** | **4B** | **42.6%** | **[34.6, 51.0]** | **82.3%** | **4** | **$6.13** |
| Qwen3-8B | 8B | 6.6% | [3.5, 12.1] | 11.8% | 252 | $55.35 |
| Qwen3-14B | 14B | 15.4% | [10.3, 22.4] | 35.3% | 335 | $43.82 |
| Qwen3-32B FP8 | 32B | 8.8% | [5.1, 14.8] | 29.4% | 250 | $105.58 |

**Contract-bound, not knowledge-bound.** Parse failures 4 vs 250 explain a 33.8-point win at
1/17th cost. Scale inverts the ranking: 8B < 14B > 32B.

### Post-training ladder (68 episodes/stage)

base 7.3% (46 parse fails) → **SFT 47.1% (3)** → +DPO 38.2% (18) → +GRPO 44.1% (24).
DPO and GRPO both regressed. Off-policy preference pairs caused stylistic drift, which broke JSON.

### Other measured facts

| Lever | Result |
| :--- | :--- |
| Prefix caching, conc=64 | **4.00×** vLLM, **4.09×** SGLang |
| vLLM vs SGLang, conc=64 | +1.7% wall clock, +13.9% out tok/s (engine choice ≈ noise) |
| Quantization | bf16 55.9%/$8.82 · **AWQ-Int4 50.0%/$6.11/453ms p95** · FP8 35.3%/$11.99 (worst) |
| n-gram spec decode @64 | p95 616ms → **731ms (SLA breach)** — hurts beyond conc=1 |
| Multi-tenant LoRA on 1 GPU | **−75.3%** throughput → needs tenant affinity routing |
| 1 → 64 concurrent sessions | **23×** better ms/session-turn (151ms → 6.6ms) |
| Cold start eager vs cuda-graph | 46.2s vs 75.2s init, −12% steady tput |
| Cascade 4B→8B | +1.5pt for **+63%** cost and worse p95 → not worth it |
| Document VLM, blurred scans | 100% → 62.5% exact-doc accuracy |
| Sandbox warm boot | **59–175 ms** per isolated action |
| E2E agent | refused to auto-pay an **$89.31** tax variance (correct) |

### Latency honesty (both budgets — do not quote one without the other)

| Output budget | p50 | p95 | 700ms SLA |
| :--- | ---: | ---: | :---: |
| `max_tokens=48` | 160ms | 607ms | PASS |
| `max_tokens=192` (real agent turn) | 570ms | **1,094ms** | **FAIL** |

---

## 3. Failures hit and how they were fixed — do not repeat these

| # | Symptom | Root cause | Fix now in code |
| :---: | :--- | :--- | :--- |
| 1 | 474/474 parse failures, pass@1 = 0% | trained on `<tool_calls>` XML, harness parses JSON | `contract.py` renders decisions as strict JSON for **train and eval** |
| 2 | 0 SFT examples from 973 gold episodes | read `toolCalls`; real shape is `segments[{kind,tool}]` | segment-aware extractor in `contract.py` |
| 3 | 0 usable DPO pairs | legacy pair file stored empty `content` | rebuilt from graded episodes (`build_preference_pairs_from_episodes`) |
| 4 | `ValueError: could not convert string to float: '$1082.50'` | VLM emits currency strings | `to_money()` at sandbox + MCP boundary; `raw_types` audit field |
| 5 | `AttributeError: 'NoneType' object has no attribute 'get'` | guided decoding returned None, unguarded `.get()` | `safe_speech()` + `structured_outputs → guided_json → plain` fallback chain |
| 6 | `ModuleNotFoundError: pybase64` then `PIL` | bare `sglang` wheel can't boot its own `srt.Engine` | install `sglang[srt]` + pillow, soundfile, pybase64, orjson, partial_json_parser, pyzmq, setproctitle |
| 7 | `AttributeError: 'Episode' object has no attribute 'passed'` | called `runner.run()` and treated it as a Grade | must wrap: `engine.grade_episode(runner.run(...))` |
| 8 | `FileNotFoundError: 'modal'` | hardened `PATH` omitted `~/.local/bin` | `env()` includes it **and** `preflight()` resolves the binary |
| 9 | `LoRAAdapterNotFoundError` | `Path(dir).exists()` true because trainer pre-creates the dir | check `adapter_config.json` |
| 10 | `TypeError: SFTConfig() got unexpected kw 'warmup_ratio'` | TRL API drift (`warmup_ratio`, `max_prompt_length` removed) | `filter_kwargs(cls, kwargs)` via `inspect.signature`, prints dropped keys |
| 11 | adapter "downloaded" but was a 127MB file of README text | `modal volume get` needs an **existing dest dir** | download into a dir with trailing slash |
| 12 | HF repos reported `private: false` but returned 401 | `create_repo(private=False)` is a no-op on existing repos | `api.update_repo_settings(private=False)`; verify unauthenticated |
| 13 | GitHub push rejected | 129 MB safetensors > 100 MB limit | weights stay on HF; `adapters/` gitignored |
| 14 | `[scale] DONE: 3,935 -> 3,935 (+0)` looked fine, was total failure | exit 0 with silent zero | preflight + abort chain on failure |
| 15 | DPO/GRPO "failed" with unknown cause | `try/except` stored exception in a dict never written | print the exception; persist stage status |
| 16 | `pkill -f "run_finval_frontier.py"` killed my own shell | pattern matched the shell's own cmdline | stop Modal apps explicitly; never pkill by script name |

**Pattern:** most failures were contract/boundary bugs or tooling misuse. Only one was a
model-capability issue. That ratio is the actual job.

---

## 4. Things that are true but not obvious

- **`finval_dpo_pairs.jsonl` was repaired on 2026-12-12.** The legacy export contained empty
  `content` fields. It was regenerated with `contract.build_preference_pairs_from_episodes()` into
  2,674 non-empty **off-policy** pairs. Do not describe or use them as on-policy preferences.
- **`flywheel_4stage.json` does not exist** — that run crashed before writing it. The 4-way eval
  lives in `flywheel_eval_corrected.json`; DPO/GRPO stage metrics in `dpo_grpo_stages.json`.
- **Data saturates around ~1,000 gold trajectories.** 973 → 1,178 gold did not improve
  `pass@1` (47.1% → 41.2%, within noise at n=34). Don't buy more episodes expecting gains.
- **Episode generation costs ~$8.50/1,000** on B200 endpoints, not the ~$1.54/1,000 that a single
  warm-run billing row suggests. Cold starts dominate. Re-measure before scaling.
- **`analyze_frontier.py` regenerates derived files** (`finval_sft_gold.jsonl`,
  `finval_dpo_pairs.jsonl`, report). If a run is SIGTERM'd, its `finally:` block never fires and
  the derived files go stale — rerun it manually.
- **Endpoint names are reusable but create a new ID each time** — always `stop -y` explicitly and
  verify `modal container list` is empty.
- **Repo 401 vs "private: false"** — always verify HF visibility with an unauthenticated request.

---

## 5. How to resume

```bash
set -a; source ~/.config/finval/modal.env; set +a

# sanity: nothing should be running
modal endpoint list; modal container list

# GPU-free regression gate (must stay green)
cd ~/modal-sprint && python3 -m unittest discover -s ci -v

# re-derive aggregates if a run was interrupted
python3 ~/modal-sprint/analyze_frontier.py
python3 ~/modal-sprint/b2b_kit/build_case_study.py

# the headline experiment
modal run ~/modal-sprint/b2b_kit/tier_ladder.py --trials 8

# republish
python3 ~/modal-sprint/tools/publish_bundle.py
python3 ~/modal-sprint/tools/publish_hf.py --go --public
cd ~/fde-portfolio && git add -A && git commit -m "..." && git push
```

## 6. Spend

~**$39** for the whole sprint (about 5 hours of H100 + ~4h of L40S + endpoint cold starts).
Nothing is running; `$0/sec`. The remaining balance (~$6.5) was left unspent deliberately — every
remaining experiment was either already answered or too underpowered to matter.

## 7. Known limitations — state these plainly if asked

- Best config is **42.6% `pass@1`** on a hard 17-scenario benchmark. Not production-ready.
- **p95 1,094ms misses a 700ms voice SLA** on a single L40S at a real 192-token budget.
- The 17 scenarios are **synthetic**; no real customer data, no live traffic, no measured ROI.
- The MCP server is **stdio-only** and has never been driven by a real agent loop in production.
- `pass^k` remains **5.9%** even for the best model — reliability is unsolved.
