# Capacity & Unit Economics

Latency on L40S with Qwen3-4B + LoRA, **two output budgets**:

| Output budget | p50 | p95 | 700ms SLA |
| :--- | ---: | ---: | :---: |
| `max_tokens=48` (short turn) | 160ms | 607ms | **PASS** |
| `max_tokens=192` (real agent turn) | 570ms | 1094ms | **FAIL** |

> The SLA verdict is budget-dependent. Quoting the 607ms figure without saying it came from 48-token outputs would be misleading, so both are shown. Plans below use the *192-token* number, i.e. they assume a replica can serve fewer turns/hour than the short-turn measurement implies.

## Cost per 1,000 verified turns (single replica, p95-bound)

> **Caveat:** only the L40S row is measured end-to-end. Other GPUs assume the same 1.094s p95, so their $/1k is a cost-scaled projection, not a benchmark.

| GPU | $/hr all-in | Turns/hr (p95-bound) | $/1k turns | Measured? |
| :--- | ---: | ---: | ---: | :---: |
| L4 | 1.05 | 3,290 | $0.3191 | projected |
| L40S | 2.2 | 3,290 | $0.6686 | yes |
| A100-80 | 2.75 | 3,290 | $0.8357 | projected |
| H100 | 4.2 | 3,290 | $1.2763 | projected |
| B200 | 6.5 | 3,290 | $1.9753 | projected |

## Scale projection (L40S, always-on)

| Calls/day | Peak turns/hr | Replicas | $/month | $/1k calls |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3,000 | 1 | $1,606.0 | $53.53 |
| 10,000 | 30,000 | 10 | $16,060.0 | $53.53 |
| 100,000 | 300,000 | 92 | $147,752.0 | $49.25 |

At 10k calls/day the always-on L40S cost is dominated by replica count, not tokens. Below ~2k calls/day a serverless endpoint with scale-to-zero is strictly cheaper than a warm replica; above ~50k/day the math flips to reserved capacity.
