# XL environments: CPU throughput, memory, GPU scaling

Measured on CPU only. No GPU was used, and no GPU number below is a measurement or an estimate.
Source: `experiments/envs_xl/bench/throughput.py`, raw output `experiments/envs_xl/bench/results/cpu.json`
(and `cpu_autoreset.json`).

**Host.** AMD EPYC 9455 48-Core Processor (96 logical CPUs, 4 NUMA nodes), shared machine: load average 13.8 (1 min) and 40.8 (5 min) at the
start of the run, from other jobs. One Python process, JAX 0.12.1 CPU backend, default XLA flags, no thread pinning.
Expect run-to-run variation on a shared host. The table is the final run (five timed repeats, median). Run on 2026-12-17.

**What is timed.** `jit(vmap(scan(step)))` over B environments for 128 steps (exec-hour: 10 hours).
A random action is drawn inside each step, and nothing is stored per step: no policy network, no
trajectory buffer, no learning update. These are **environment-only** rates.
Compile time is excluded and reported separately in `cpu.json` (0.8–4.5 s per program).

## Throughput

`env-steps/s` counts calls to the step function. `sim-hours/s` converts to simulated market hours
(one hourly step = 1 h; one exec-step = 5 min; one exec-hour call = 1 h with 12 slices).
`asset-hours/s` = sim-hours/s × N.

| Preset | N | Mode | B | env-steps/s | sim-hours/s | asset-hours/s |
|---|---:|---|---:|---:|---:|---:|
| s | 4 | hourly | 1 | 338,379 | 338,379 | 1,353,517 |
| s | 4 | hourly | 256 | 3,203,240 | 3,203,240 | 12,812,959 |
| s | 4 | hourly | 4096 | 1,373,727 | 1,373,727 | 5,494,907 |
| s | 4 | exec-step | 1 | 540,374 | 45,031 | 180,125 |
| s | 4 | exec-step | 256 | 3,168,145 | 264,012 | 1,056,048 |
| s | 4 | exec-step | 4096 | 2,018,307 | 168,192 | 672,769 |
| s | 4 | exec-hour | 1 | 76,945 | 76,945 | 307,779 |
| s | 4 | exec-hour | 256 | 313,832 | 313,832 | 1,255,329 |
| s | 4 | exec-hour | 4096 | 290,813 | 290,813 | 1,163,254 |
| m | 20 | hourly | 1 | 344,138 | 344,138 | 6,882,754 |
| m | 20 | hourly | 256 | 652,453 | 652,453 | 13,049,068 |
| m | 20 | hourly | 4096 | 806,156 | 806,156 | 16,123,115 |
| m | 20 | exec-step | 1 | 410,658 | 34,221 | 684,430 |
| m | 20 | exec-step | 256 | 903,945 | 75,329 | 1,506,575 |
| m | 20 | exec-step | 4096 | 1,047,180 | 87,265 | 1,745,300 |
| m | 20 | exec-hour | 1 | 48,486 | 48,486 | 969,711 |
| m | 20 | exec-hour | 256 | 117,312 | 117,312 | 2,346,245 |
| m | 20 | exec-hour | 4096 | 130,427 | 130,427 | 2,608,547 |
| l | 100 | hourly | 1 | 165,687 | 165,687 | 16,568,692 |
| l | 100 | hourly | 256 | 217,913 | 217,913 | 21,791,280 |
| l | 100 | hourly | 4096 | 295,676 | 295,676 | 29,567,629 |
| l | 100 | exec-step | 1 | 107,768 | 8,981 | 898,064 |
| l | 100 | exec-step | 256 | 338,738 | 28,228 | 2,822,820 |
| l | 100 | exec-step | 4096 | 316,659 | 26,388 | 2,638,829 |
| l | 100 | exec-hour | 1 | 17,948 | 17,948 | 1,794,817 |
| l | 100 | exec-hour | 256 | 39,442 | 39,442 | 3,944,228 |
| l | 100 | exec-hour | 4096 | 36,631 | 36,631 | 3,663,056 |

Auto-reset (`step_auto`, preset m, hourly): 529,674 env-steps/s at B = 256 and 668,251 at B = 4096,
19 % and 17 % below plain `step` (the reset branch runs at every step under `vmap`).

Observations from this run (CPU, one process):

- Execution on costs 6–10× per simulated hour against hourly mode at the best batch
  (s 3.20M → 314k, m 806k → 130k, l 296k → 39k sim-hours/s).
- The 5-minute API (`exec-step`) is 1.2–1.5× slower per simulated hour than `step_hour` (nested
  scan) at its best batch (s 264k vs 314k, m 87k vs 130k, l 28k vs 39k).
- Larger batches do not always help on CPU: s-hourly drops from 3.20M to 1.37M steps/s between
  B = 256 and 4096, and l-exec-hour from 39k to 37k. Throughput is not monotone in B here.
- Going from 4 to 100 assets lowers hourly sim-hours/s by 11× at the best batch, but asset-hours/s rise
  (12.81M → 29.57M).

## Memory per environment

Exact sizes of the per-environment pytrees (float32/int32), and XLA's compiled memory analysis
(arguments + outputs + temporaries) of the whole timed program divided by B, at B = 4096.
`EnvParams` is shared by all environments unless it is vmapped: 848 B (s), 2,416 B (m), 14,576 B (l).

| Preset | Mode | EnvState B/env | Obs B/env (W = 1) | XLA program B/env |
|---|---|---:|---:|---:|
| s | hourly | 413 | 108 | 2,205 |
| s | exec-step | 941 | 108 | 3,729 |
| s | exec-hour | 941 | 108 | 1,985 |
| m | hourly | 1,901 | 492 | 3,202 |
| m | exec-step | 4,541 | 492 | 12,726 |
| m | exec-hour | 4,541 | 492 | 7,914 |
| l | hourly | 9,341 | 2,412 | 11,917 |
| l | exec-step | 22,541 | 2,412 | 57,417 |
| l | exec-hour | 22,541 | 2,412 | 37,247 |

With execution on, the state holds the hour's plan: three (12 × N) arrays for path, volume and flow.
This is 36 N floats per environment and dominates the state for N = 100. The observation window
`obs_window = W` adds 4·W·N bytes: W = 168 at N = 100 is 67 KB per environment, 275 MB at 4,096
environments. Keep W = 1 and build ELTRA windows from the trajectory buffer or a streaming LSTM state.

## XLA cost per environment step

From `compiled.cost_analysis()` of one vmapped step at B = 1024, divided by B (**CPU compilation**;
a GPU compilation fuses differently and must be measured again in the pilot):

| Preset | Mode | FLOPs / env-step | bytes accessed / env-step | FLOP / byte |
|---|---|---:|---:|---:|
| s | hourly | 4,842 | 8,808 | 0.55 |
| s | exec-step | 21,390 | 21,320 | 1.00 |
| s | exec-hour (per hour) | 19,708 | 25,211 | 0.78 |
| m | hourly | 18,724 | 30,418 | 0.62 |
| m | exec-step | 91,260 | 83,546 | 1.09 |
| m | exec-hour (per hour) | 85,100 | 98,814 | 0.86 |
| l | hourly | 88,143 | 139,919 | 0.63 |
| l | exec-step | 440,825 | 394,343 | 1.12 |
| l | exec-hour (per hour) | 410,185 | 464,411 | 0.88 |

The arithmetic intensity is about 0.55–1.12 FLOP per byte. On a GPU whose ridge point (peak FLOP/s ÷
memory bandwidth) is higher than that, the environment step is memory-bound.

## Scaling to a GPU (formula; no GPU number is given)

For B environments stepped together, with f FLOPs and b bytes per environment step (table above,
re-measured with the GPU compilation), k kernel launches per step (from the profiler), peak FLOP/s
F, memory bandwidth W, achieved fractions u_c, u_m ∈ (0, 1], launch latency t_ℓ and per-step host
overhead t_h:

```
t_step(B) ≈ max( B·f / (u_c·F),  B·b / (u_m·W),  k·t_ℓ + t_h )
env-steps/s(B) = B / t_step(B)
               → min( u_c·F / f,  u_m·W / b )             for large B (throughput-bound)
               → B / (k·t_ℓ + t_h)                       for small B (latency-bound)
B_max ≈ (memory available − model, optimizer, buffers) / (XLA program B/env + trajectory B/env)
```

A trajectory buffer of S steps stores S × (Obs + action + reward + done + needed Info) bytes per
environment. For m, hourly, W = 1, an action of 3N floats and only scalar info, that is S × (492 +
240 + 12) bytes.

For training, the environment is only one term:
`ticks/s ≈ 1 / (1/env-steps/s + 1/policy-forward/s + update time per tick)`. The rates that size the
budget are measured by the one-card pilot (`docs/protocol-xl.md`, XL-0). `bench/throughput.py` runs
unchanged on a GPU backend (`pip install jax[cuda12]`), and its `step_cost` reports f and b for the
GPU compilation.

## What will not vectorize well

Checked against the usual suspects in `docs/m1-gpu-sizing-review-codex.md`:

| Item | Status in envs_xl | Consequence |
|---|---|---|
| Variable-length event lists, book queues, sorting | none: one-level book, queue position as one number per asset, fixed (12 × N) plan arrays | compiles to fixed shapes |
| Host callbacks, Python control flow on traced values | none | — |
| `lax.cond` inside `vmap` | 5-minute `step` (hour start at slice 0, hour end at slice 11) | becomes a select, so the hour-start work runs at every slice. Measured 1.2–1.5× slower per simulated hour than `step_hour`. Train with `step_hour` (nested scan) when the hour boundary is aligned across environments |
| Auto-reset under `vmap` | `step_auto` | the reset runs at every step: 17–19 % on m-hourly (CPU) |
| Masked slow agents | the env does not mask agents. A policy that acts hourly while the env steps every 5 minutes would run its network on all 12 slices if it is masked with `where` | group aligned decisions in nested scans (`step_hour`) |
| Dense covariance across assets | avoided: factor model O(N·K), not O(N²) | 100 assets cost 11× 4 assets per hour (s → l hourly, CPU) |
| Random-number generation | per hour about 7N + K draws (hourly) or 30N + 13K (execution on), plus a few scalars; threefry is compute-heavy on GPU | try `jax_default_prng_impl=rbg` in the pilot. It changes the random streams, so fix the setting before any frozen run |
| Scenario switches | all scenario arithmetic is evaluated with `where` even when off | cheap elementwise work; keeps one program for all scenarios |
| Nested scan of 12 slices per hour | 12 sequential iterations of small kernels | latency-bound at small B on GPU. Measure `scan(..., unroll=12)` in the pilot |
| ELTRA windows in the observation | `obs_window` (W × N per env) | memory grows as W·N (see above). Recomputing ELTRA on full windows every tick is the dominant cost (Codex: 20 windows per tick at 250k ticks/s ≈ 19.5 TFLOP/s). Use cached features on shared market paths or a streaming LSTM state |
| float64 | not used; compensated float32 sums for cash and positions | float64 is slow on consumer GPUs. No x64 needed |
