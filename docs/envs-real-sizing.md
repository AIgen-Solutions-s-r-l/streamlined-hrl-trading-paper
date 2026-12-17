# Replay environment (`experiments/envs_real`): CPU throughput

Measured on 2026-12-17 with `experiments/envs_real/bench.py`; raw output in
`experiments/envs_real/bench_cpu.json`. **CPU only. No GPU was used and no GPU number is given
or implied.**

## What is measured

- The environment alone: random long-only target weights, TWAP execution in the twelve 5-minute
  bars, auto-reset to random starts in the training block of fold 8, and the full strategic
  observation (24 hours x N assets x 16 features, gathered by index) reduced to a scalar so that
  XLA cannot skip it. No policy network, no gradient, no learning.
- One **hourly step** = 1 strategic decision + 12 five-minute execution steps (sales first, then
  buys within the gross cap) + next observation.
  `vmap` over `batch` independent environments, 64 hourly steps inside one jitted `lax.scan`;
  median of 3 timed calls after a first call that includes compilation.
- Columns: the first N of the period top 60 (BTC, ETH, XRP, ...), eligibility "listed", over
  the whole panel 2018-01..2026-11 on the device. This column choice is for throughput only; it
  is selected with hindsight and is not the research default (`docs/decisions/DATA.md`).
- Machine: AMD EPYC 9455 (48 cores, 96 threads), Python 3.12.16, JAX 0.12.1 CPU backend, default
  XLA flags. **Shared host**: 1-minute load average 5.3 before and 17.9 after the run (other jobs
  were running). An immediate repeat (load about 16) differed by at most 18% per cell (median
  absolute difference 4%).

## Results

Hourly steps per second (five-minute steps = 12x; asset-hours = N x hourly steps):

| Assets N | Batch 1 | Batch 64 | Batch 1,024 | Batch 4,096 |
|---:|---:|---:|---:|---:|
| 1 | 346,368 | 945,559 | 2,705,891 | 3,059,630 |
| 20 | 23,229 | 87,544 | 141,705 | 227,937 |
| 60 | 15,571 | 39,647 | 74,371 | 100,330 |

| Assets N | Data on device | Compile + first call (batch 1 / 4,096) |
|---:|---:|---:|
| 1 | 18 MB | 0.79 s / 0.72 s |
| 20 | 361 MB | 0.70 s / 1.82 s |
| 60 | 1.08 GB | 0.73 s / 3.61 s |

At 20 assets and batch 4,096: 2.7 M five-minute steps/s, 4.6 M asset-hours/s. At 60 assets:
1.2 M five-minute steps/s, 6.0 M asset-hours/s. Throughput per asset-hour rises with N and with
the batch; per hourly step, at batch 4,096, it falls 13x from 1 to 20 assets and 2.3x from 20 to 60.

## How to read it

- These are upper bounds for a training loop on this CPU: a policy forward pass, rollout
  storage and updates come on top. They do not predict GPU throughput.
- The M1 GPU sizing review (`docs/m1-gpu-sizing-review-codex.md`) plans with 0.25 M joint ticks/s
  per GPU *including* policy and update; the CPU numbers above are not comparable to it and do not
  confirm or refute it. The one-card pilot it proposes remains the test.
- Data for 60 assets over the whole period take about 1.1 GB; about two thirds of it is the
  5-minute arrays (937,728 bars x N x 3 float32 plus a flag). Restricting the arrays to one fold's span would cut
  this proportionally.

Reproduce:

```sh
cd experiments/data && uv run python ../envs_real/bench.py
```
