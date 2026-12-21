# XL campaign sizing (CPU measured; GPU estimated, then measured by XL-0 in Section 6)

Status: sizing of `experiments/xl/run_xl.py --scale full` for the exploratory plan
`docs/protocol-xl.md` (DRAFT), on 2026-12-17. **No GPU number below is a measurement of this
code.** The GPU column scales M1's RTX 4090 measurements; the XL-0 pilot must measure the rates
before any other experiment runs (the campaign script enforces this gate, see Section 5).
Exploratory: nothing here goes into the paper.

Sources (all in the repository):

- CPU benchmark: `run_xl.py --experiment xl0 --scale full --bench-envs 128 --bench-horizon 168
  --bench-updates 2 --bench-eltra-steps 10 --bench-infer-windows 16384`, output
  `experiments/xl/runs/bench-cpu-2026-12-17/` (`raw/xl0_shard0.json`, `uptime.txt`). Code: the
  files of commit `d6c756d` plus the EOA batch-budget change of the final commit (`config.json`
  says dirty for that reason).
- Sizing: `experiments/xl/tools/xl_sizing.py`, output `experiments/xl/tools/xl_sizing.txt` and
  `.json`; `xl_sizing_budget.json` is the per-experiment estimate file that `run_xl.py --budget`
  takes.
- M1's 4090 rates: `results/m1/pilot-val-eoa-gru-2026-12-17/` (recurrent EOA, the reference) and
  `results/m1/pilot-val-2026-12-17/` (feed-forward EOA, comparison); ELTRA inference from
  `bench-4090.json` / `sizing-4090.txt` (`docs/m1-sizing.md`, Sec. 4).
- M1's CPU rates on the same host as this benchmark: `docs/m1-sizing.md` Sec. 2 (all threads, 256
  environments, both EOAs).

**Host.** AMD EPYC 9455 (48 cores, 96 threads), shared with other jobs; load average 3-6 during
the benchmark. JAX 0.12.1 CPU backend, float32, one process, all threads. Rates exclude
compilation (1-4 s per program). A training tick is one simulated hour of one environment: the
PPO update of every level (rollout + update) plus the market pass that builds its episodes
(paths, M1's features, observables, filter), timed separately and added. ELTRA outputs come from
the cache, so their inference is counted once per path set (Section 1), not per tick.

## 1. Work at `--scale full`

5 seeds per learned arm, 128 environments x 720-hour episodes per PPO iteration, 54 iterations per
fit (4,976,640 ticks: the plan's 5M), validation at 11/27/54 iterations, evaluation on 3 path sets x
200 episodes per condition. ELTRA training counts the upper bound of 15 epochs (early stopping
can only lower it). ELTRA inference counts each cache block once over the whole campaign (shared
cache, `--experiment all`).

| Experiment | Training ticks | Evaluation ticks (incl. validation, baselines, replay) | ELTRA training samples | ELTRA inference windows |
|---|---:|---:|---:|---:|
| XL-1 ELTRA scaling -> classification | - | - | 3.99e8 | 1.09e7 |
| XL-2 ELTRA scale -> policy (m, hourly) | 1.24e8 | 1.43e7 | - | 3.27e8 |
| XL-3 robustness, stress training, sim-to-real | 4.98e7 | 1.14e8 | - | 2.45e8 |
| XL-4lr learning-rate check (reserve) | 3.65e7 | 1.66e6 | - | 1.10e8 |
| XL-4 assets (4/20/100) x cadence (1 h / 5 min) | 2.99e8 | 5.50e7 | - | 4.57e8 |
| XL-5 hierarchy depth (l, 5 min) | 4.98e7 | 5.70e6 | - | - |
| XL-5ext 10M more hours, 3 seeds | 6.03e7 | 2.87e6 | - | 1.00e9 |

Disk for the cache (float16, 8 outputs per window): about 34 GB over the campaign (XL-5ext's
pool 16 GB, XL-4's 7.3 GB, XL-2's 5.2 GB).

## 2. Measured CPU rates

Training ticks/s per arm and cell (128 environments, 168-hour episodes; the EOA's PPO subset is
the campaign's: 1 asset per environment at 5 minutes, 21 of 100 for preset l hourly, all others).
"Total" combines the update and the market pass.

| Arm | Cell | Update ticks/s | Market pass ticks/s | Total ticks/s | Program memory (MB, CPU, 168 h) | Policy parameters |
|---|---|---:|---:|---:|---:|---:|
| hrl2 | s/hourly | 29,707 | 210,902 | 26,039 | 90 | 62,992 |
| hrl2 | s/5min | 7,742 | 207,348 | 7,463 | 265 | 63,314 |
| hrl2 | m/hourly | 8,963 | 129,018 | 8,381 | 444 | 74,288 |
| hrl2 | m/5min | 6,226 | 131,450 | 5,945 | 285 | 74,610 |
| hrl2 | l/hourly | 7,541 | 50,511 | 6,561 | 559 | 130,768 |
| hrl2 | l/5min | 3,138 | 51,279 | 2,957 | 381 | 131,090 |
| hrl2_no_eltra | m/hourly | 8,623 | 59,129 | 7,525 | 625 | 130,736 |
| hrl2_filter | m/hourly | 8,917 | 120,493 | 8,303 | 445 | 74,288 |
| hrl3 | l/5min | 3,134 | 51,277 | 2,954 | 380 | 237,981 |
| hrl2_cap | l/5min | 2,323 | 51,353 | 2,223 | 494 | 239,538 |
| flat | s/hourly | 51,191 | 104,200 | 34,327 | 69 | 43,211 |
| flat | s/5min | 8,552 | 105,349 | 7,910 | 352 | 44,043 |
| flat | m/hourly | 32,016 | 58,752 | 20,723 | 339 | 97,515 |
| flat | m/5min | 7,010 | 59,999 | 6,277 | 620 | 101,419 |
| flat | l/hourly | 13,854 | 21,117 | 8,366 | 1,691 | 369,035 |
| flat | l/5min | 4,484 | 21,078 | 3,697 | 2,364 | 388,299 |


ELTRA (batch 512, real window gathering from an XL bank), samples/s for training and windows/s for
inference (what the cache computes):

| h \ T | 24 | 72 | 168 |
|---|---|---|---|
| 64 | 15,630 / 98,508 | 5,440 / 35,773 | 2,246 / 15,427 |
| 128 | 7,773 / 55,169 | 2,575 / 17,798 | 1,156 / 7,911 |
| 256 | 3,838 / 31,146 | 1,285 / 10,654 | 568 / 4,304 |

ELTRA 64/24 trains at 15,630 samples/s here and at 15,234 in M1's benchmark on the same host
(`docs/m1-sizing.md`): the window gathering and the encoder are M1's.

Environment only (backend hour toward a fixed target, TWAP with execution on; `raw/xl0_shard0.json`,
`env`): simulated hours/s s 3.23M / 0.33M (hourly / 5 min), m 0.70M / 0.10M, l 0.18M / 0.037M.
Unrolling the 12-slice scan is slower on CPU (5 min: s 0.13M, m 0.034M, l 0.031M); the `rbg`
PRNG is faster for l at 5 minutes (0.060M) and slower for s hourly (1.97M). XLA's cost analysis
of one compiled hour: 5.0e3 (s), 2.0e4 (m), 9.1e4 (l) FLOPs per environment-hour hourly; with
execution on the 12-slice body is counted once (2.0e4, 8.6e4, 4.1e5), so it understates the hour.
All of these are CPU numbers; XL-0 repeats them on the GPU.

**Smoke runs** (`--experiment all --scale smoke`, CPU, `experiments/xl/runs/smoke-2026-12-17/`,
NOT A RESULT): xl0 202 s, xl1 154 s, xl2 65 s, xl3 115 s (with 2 replay episodes), xl4lr 209 s,
xl4 234 s, xl5 25 s, xl5ext 20 s; 17 minutes in total, compilation included.

**CPU time of the full campaign** at these rates (one process, all threads): XL-1 71 h, XL-2 14 h,
XL-3 10 h, XL-4lr 2 h, XL-4 15 h, XL-5 6 h, XL-5ext 9 h; about 127 hours. The campaign needs GPUs.

## 3. GPU estimate (scaled, not measured)

**Reference.** M1's RTX 4090 pilot **with the recurrent EOA**, the code XL mirrors (code `c7a3a2b`,
`results/m1/pilot-val-eoa-gru-2026-12-17/raw/throughput_a_shard*.json`, medians of five GPUs, 384
environments per program): hrl2 0.347M, hrl3 0.283M, flat 0.398M, hrl2_no_eltra 0.383M
env-steps/s; ELTRA training 0.220M samples/s (batch 512); ELTRA inference 3.14M windows/s
(`bench-4090.json`, unchanged by the EOA). The task named the earlier rates (hrl2 ~1.7M, hrl3
~0.8M, flat ~0.4M, ELTRA 0.22M): those were measured with M1's feed-forward EOA, before M1 made
it recurrent (`docs/m1-sizing.md` Sec. 4a/4b; the recurrent EOA made hrl2 4-9 times slower on the
GPU because its sequential GRU steps set the pace). They are kept as a comparison below.

**Three ceilings per arm and cell** (`xl_sizing.py`); each bounds the rate by one bottleneck and the
lowest is used for planning:

- **compute**: XL's analytic FLOPs per tick (M1's convention: 2 per dense weight, one rollout
  forward plus three per PPO epoch; e.g. hrl2 1.6e7 at m hourly, 2.3e7 at m 5 min, 8.1e7 at l 5 min)
  at the highest FLOP/s an M1 arm reached in the same pilot (hrl2: 0.347M x 4.20e6 = 1.46e12), plus
  the market pass at M1's hrl2 GPU/CPU speed-up (0.347M / 45,591 = 7.6x);
- **CPU ratio**: the matching M1 arm's GPU rate x XL's CPU rate / that arm's CPU rate on this host
  (recurrent EOA, all threads: hrl2 45,591, hrl3 40,457, flat 57,469, hrl2_no_eltra 76,851;
  ELTRA training 15,234);
- **latency**: M1's recurrent levels are latency-bound at its batch, so at the same time per
  sequential step an XL program of 128 environments (one seed per GPU) runs at 128/384 of M1's
  rate per hourly sequential step, and a 5-minute cell has 12 times as many sequential steps per
  episode (8,640): ceiling = R_M1 x 128/384 x 720/(sequential steps per episode).

| Arm, cell | compute | CPU ratio | latency | **used** |
|---|---:|---:|---:|---:|
| hrl2 s/hourly, s/5min | 361k, 116k | 198k, 57k | 116k, 9.7k | **116k, 9.7k** |
| hrl2 m/hourly, m/5min | 86k, 59k | 64k, 45k | 116k, 9.7k | **64k, 9.7k** |
| hrl2 l/hourly, l/5min | 59k, 17k | 50k, 23k | 116k, 9.7k | **50k, 9.7k** |
| hrl2_no_eltra m/hourly | 72k | 38k | 128k | **38k** |
| hrl2_filter m/hourly | 85k | 63k | 116k | **63k** |
| hrl3 l/5min | 17k | 21k | 7.9k | **7.9k** |
| hrl2_cap l/5min | 8.0k | 17k | 9.7k | **8.0k** |
| flat s/m/l hourly | 495k / 252k / 78k | 238k / 144k / 58k | 133k | **133k / 133k / 58k** |
| flat s/m/l 5 min | 121k / 82k / 32k | 55k / 43k / 26k | 11k | **11k** |

ELTRA training (samples/s), compute vs CPU ratio: 64/24 220k / 226k, 128/72 20.3k / 37.2k, 256/168
2.29k / 8.2k. The compute ceiling binds for large encoders and is pessimistic there: on this CPU
256/168 is 27 times slower than 64/24 while its FLOPs are 96 times larger.

| Experiment | GPU-h, planning | GPU-h, CPU ratio only | GPU-h, feed-forward reference |
|---|---:|---:|---:|
| XL-0 pilot | 2.00 | 2.00 | 2.00 |
| XL-1 ELTRA scaling | 15.77 | 5.92 | 15.54 |
| XL-2 ELTRA scale -> policy | 2.15 | 1.40 | 1.63 |
| XL-3 robustness and sim-to-real | 2.08 | 1.76 | 1.42 |
| XL-4lr learning-rate check | 1.09 | 0.72 | 0.84 |
| XL-4 assets x cadence | 6.96 | 3.46 | 4.48 |
| XL-5 depth at scale | 2.11 | 0.99 | 0.72 |
| XL-5ext extension | 2.28 | 1.07 | 0.82 |
| **Total** | **34.4 GPU-h ($30.65)** | **17.3 GPU-h ($15.41)** | **27.5 GPU-h ($24.43)** |

All include 300 s of overhead per job group (compilation, start-up, I/O; the plan's placeholder).
At $0.89 per RTX 4090-hour the planning total is 2 % above the plan's target of 33.7 GPU-h (half
of the $60 ceiling of 67.4 GPU-h), inside the protocol's +20 % tolerance; cut rule 1 (XL-5's
10M-hour extension) alone brings it to 32.2. The protocol's own table estimated 24.9.

Where the hours go: XL-1 is 46 % of the planning total, and its four 256/168 fits (three seeds
with the 50 features, one without volume) are 10.8 of its 15.8 GPU-h. Cut rule 3 (XL-1's extra
diagonal seeds) removes about 6.1 GPU-h. The 5-minute cells (XL-4's three, XL-5, XL-5ext) are
latency-bound in this model: 9.7k ticks/s against 50-116k hourly.

**Levers XL-0 should measure.** (1) Seeds per GPU: `run_xl.py` vmaps the seeds of a shard into one
program, so `NSHARDS=1` puts five seeds (640 environments) in one program. If the 5-minute cells
are latency-bound as modelled, that multiplies their rate by up to five and divides their GPU-hours
by up to five, at five times the wall-clock of a single seed. (2) `scan` unrolling and the `rbg`
PRNG (Section 2 has the CPU numbers). (3) Larger encoders on the GPU, where the compute ceiling is
probably far too pessimistic.

**Caveats (why XL-0 must measure).** No ceiling sees everything: the multi-asset environment is
memory-bound (XLA's CPU cost analysis: 0.6-1.1 FLOP per byte); M1's GPU rates rose 1.7-5x from 384
to 3,840 environments with the feed-forward EOA, so latency at small batch is real but its size
for XL is assumed, not measured; the recurrent EOA's update back-propagates through 8,640
sequential steps at 5 minutes; GPU compilation fuses differently from the CPU's. GPU memory: the
CPU program memory at 168-hour episodes (largest: flat l, 5 min, 2.4 GB; flat l hourly 1.7 GB)
grows about linearly with the episode length and stays inside 24 GB at 720 hours on that
extrapolation, which XL-0 must confirm.

## 4. Information per GPU-hour and suggested order

A planning heuristic: the protocol's questions an experiment answers (primary and secondary
contrasts: XL-1 1, XL-2 4, XL-3 3, XL-4 3, XL-5 1, XL-5ext 1) per planning GPU-hour.

| Rank | Experiment | Questions | GPU-h | Questions per GPU-h |
|---:|---|---:|---:|---:|
| 1 | XL-2 ELTRA scale -> policy | 4 | 2.15 | 1.86 |
| 2 | XL-3 robustness, sim-to-real | 3 | 2.08 | 1.44 |
| 3 | XL-5 depth at scale | 1 | 2.11 | 0.47 |
| 4 | XL-5ext extension | 1 | 2.28 | 0.44 |
| 5 | XL-4 assets x cadence | 3 | 6.96 | 0.43 |
| 6 | XL-1 ELTRA scaling | 1 | 15.77 | 0.06 |

(XL-0 is the gate; XL-4lr is part of the reserve.) The order is the same with the CPU-ratio
ceiling alone (XL-2 2.86, XL-3 1.70, XL-5 1.01, XL-5ext 0.93, XL-4 0.87, XL-1 0.17).

Suggested order, within the dependencies (XL-2 needs XL-1's three diagonal encoders of seed 0;
XL-3 needs XL-2's policies; XL-5 reuses XL-4's preset-l 5-minute cell):

1. **XL-0** (2 GPU-h): measure the rates, including seeds per GPU; rerun `tools/xl_sizing.py` (or
   `plan_budget.py`) with them; apply the cut rules; record an amendment; pass the approved
   estimates to `run_xl.py --budget`.
2. **XL-1's diagonal seed 0** only (64/24, 128/72, 256/168: about 3.3 GPU-h planning, 1.2 with the
   CPU ratio, overhead included): the encoders the policy experiments need. The rest of XL-1
   (off-diagonal grid, two more diagonal seeds, no-volume set) is the least informative per
   GPU-hour and goes last. This split is a suggestion for the amendment: `run_xl.py` runs XL-1 as
   one job today, and splitting it needs a fit filter and a merge over two runs.
3. **XL-2**, then **XL-3** (highest information per GPU-hour).
4. **XL-4lr**, then **XL-4** (its 5-minute s cell is cut rule 2).
5. **XL-5**, then **XL-5ext** (cut rule 1).
6. The rest of **XL-1** (cut rule 3 drops its extra seeds).

## 5. What the campaign script enforces

- At full scale, `run_xl.py --experiment all` stops after XL-0 unless `--budget <json>` gives the
  approved per-experiment estimates; shard 0 admits each experiment only if the device-hours spent
  so far (persisted in `<out>/spend.json`, across restarts) plus its estimate stay within
  `--max-gpu-hours` (default 33.7 x 1.2), and every shard follows that decision.
- One seed per GPU (`SHARD`/`NSHARDS`); the ELTRA-output cache is computed once per path set and
  shared by every seed and arm.
- No full-scale run has been made; no number in this document is a result.

## 6. XL-0 on the GPU (2026-12-21): measured rates and the estimate that replaces Section 3

Run: `results/xl/xl0-2026-12-21/` (one RTX 4090, commit `679b3fe`, `--scale full`, 128 environments
per program, one seed, one PPO update timed per cell, compilation excluded). Sizing:
`uv run python tools/xl_sizing.py --cpu runs/bench-cpu-2026-12-17 --gpu
../../results/xl/xl0-2026-12-21 --pilot-gpu-h 0.99 --out tools/xl_sizing_gpu.txt` (output committed,
with `tools/xl_sizing_gpu.json` and the budget file `tools/xl_sizing_gpu_budget.json`).

| Arm, cell | Planning (Section 3) | Measured, update + market pass |
|---|---:|---:|
| hrl2 s / m / l hourly | 116k / 64k / 50k | 109k / 79k / 77k |
| flat s / m / l hourly | 133k / 133k / 58k | 124k / 110k / 85k |
| hrl2 s / m / l 5 min | 9.7k | 12.3k / 12.2k / 11.7k |
| flat s / m / l 5 min | 11k | 12.5k / 12.3k / 11.1k |
| hrl3, hrl2_cap l 5 min | 7.9k, 8.0k | 11.7k, 11.3k |
| hrl2_no_eltra, hrl2_filter m hourly | 38k, 63k | 75k, 78k |
| ELTRA training 64/24, 128/72, 256/168 (samples/s) | 220k, 20.3k, 2.29k | 212k, 56.8k, 15.0k |

| Experiment | GPU-h, planning | GPU-h, from measured rates |
|---|---:|---:|
| XL-1 | 15.77 | 4.00 |
| XL-2 | 2.15 | 1.18 |
| XL-3 | 2.08 | 1.46 |
| XL-4lr | 1.09 | 1.00 |
| XL-4 | 6.96 | 6.14 |
| XL-5 | 2.11 | 1.51 |
| XL-5ext | 2.28 | 1.73 |
| **Total, with the pilot** | **34.4** (pilot 2.00) | **18.0** (pilot 0.99, billed) |

- The latency model was right for the 5-minute cells; the compute ceiling was far too pessimistic
  for large encoders, as Section 3 expected.
- The environment alone runs 0.44M to 0.58M simulated hours/s at 5 minutes and 2.6M to 3.7M hourly,
  so the policy, not the environment, sets the pace. Unrolling the 12-slice scan doubled the
  environment-only rate for preset s with the `rbg` PRNG (1.08M against 0.53M); it is not adopted,
  because the training rate is bound elsewhere.
- Peak GPU memory 10.5 GB (`flat` l, 5 minutes).
- These are rates of one timed update: no evaluation, cache I/O or barrier waits. Billed hours of
  the campaign will be higher; the amendment of 2026-12-21 in `docs/protocol-xl.md` records the
  launch and its timeout.
