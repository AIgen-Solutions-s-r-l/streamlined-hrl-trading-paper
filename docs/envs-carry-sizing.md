# Carry environment (`experiments/envs_carry`): CPU throughput

Measured on 2026-12-17 (23:38 UTC, after the review fix of the margin transfer) with `experiments/envs_carry/bench.py`; raw output in
`experiments/envs_carry/bench_cpu.json`. **CPU only. No GPU was used and no GPU number is given
or implied.**

## What is measured

- The environment alone: per environment a random spot weight `u1` and perp weight `-u1 u2`
  (spot long, partial short hedge), both legs filled at the hourly VWAP with costs, liquidation
  checks, mark to market, funding, and the next observation (24 hours x 32 features of the asset,
  gathered by index) reduced to a scalar so that XLA cannot skip it. No policy network, no
  gradient, no learning, no strategy.
- One **step = one asset-hour** (one environment = one asset). `vmap` over `batch` environments,
  each an (asset, start hour) pair from fold 8's training block (3,791,858 admissible pairs over
  158 assets), with autoreset to a random pair; 256 steps inside one jitted `lax.scan`; median of
  3 timed calls after a first call that includes compilation.
- Data: all 158 matched assets over 2018-01..2026-11 on the device (2.23 GB, mostly the
  [T, N, 32] feature array).
- Machine: AMD EPYC 7502P (32 cores, 64 threads), Python 3.12.13, JAX 0.12.1 CPU backend, default
  XLA flags. **Shared host**: 1-minute load average 6.9 before and 5.9 after the run (other jobs
  may have run). A run before the review fix, under load 9.5-16.2, differed by at most 9% per
  cell.

## Results

| Batch | Asset-hours per second | Compile + first call |
|---:|---:|---:|
| 1 | 218,551 | 1.7 s |
| 64 | 117,429 | 1.5 s |
| 1,024 | 600,957 | 1.7 s |
| 16,384 | 924,351 | 5.8 s |
| 65,536 | 1,112,737 | 16.3 s |

Batch 64 measured slower than batch 1 in both runs; this was not investigated. At 1.1 M
asset-hours per second, one pass over all 5.8 M joined asset-hours of the panel takes about
5 seconds of environment time.

## How to read it

- Upper bounds for a rollout on this CPU: a policy, rollout storage and updates come on top.
  They do not predict GPU throughput and are not comparable to `docs/envs-real-sizing.md`, which
  measures a different machine and an N-asset step with twelve 5-minute execution sub-steps.
- Restricting the arrays to one fold's span would cut device memory proportionally.

Reproduce:

```sh
cd experiments/data && uv run python ../envs_carry/bench.py
```
