# XL campaign sizing (CPU measured; GPU estimated, not measured)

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
- M1's 4090 rates: `results/m1/pilot-val-2026-12-17/` (phase A of the full scale, 384
  environments per program; `raw/throughput_a_shard0.json`) and `bench-4090.json` /
  `sizing-4090.txt` for ELTRA inference. They were measured with M1's **feed-forward** EOA (code
  `8468893`); M1's EOA is now recurrent and has not been re-measured on a GPU
  (`docs/m1-sizing.md`, Sec. 4a). XL uses the recurrent EOA.
- M1's CPU rates of that same feed-forward code on the same host as this benchmark:
  `docs/m1-sizing.md` Sec. 2 (all threads, 256 environments).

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

Two scalings of M1's 4090 rates, per arm and cell (`xl_sizing.py`):

- **FLOPs**: rate = R_M1 x F_M1 / F_XL, with F the analytic FLOPs per tick (M1's convention: 2 per
  dense weight, one rollout forward plus three per PPO epoch; M1 per env-step: hrl2 3.69e6,
  hrl3 3.89e6, flat 8.4e5, ELTRA inference included; XL per tick, e.g. hrl2 1.6e7 (m hourly),
  2.3e7 (m, 5 min), 8.1e7 (l, 5 min)), plus the market pass at M1's hrl2 GPU/CPU speed-up
  (1.65M / 61,742 = 27x);
- **CPU ratio**: rate = R_M1 x C_XL / C_M1, with C the CPU rates on this host (M1: hrl2 61,742,
  hrl3 51,462, flat 57,580 env-steps/s, ELTRA training 15,234, inference 101,587).

M1's 4090 rates: hrl2 1.65M, hrl3 0.80M, flat 0.40M env-steps/s (384 environments), ELTRA training
0.226M samples/s, inference 3.14M windows/s. The **slower** of the two scalings is used for
planning in every cell.

| Arm, cell | GPU ticks/s, FLOPs | GPU ticks/s, CPU ratio | Used |
|---|---:|---:|---:|
| hrl2 s/hourly, s/5min | 1.44M, 0.48M | 0.70M, 0.20M | 0.70M, 0.20M |
| hrl2 m/hourly, m/5min | 0.35M, 0.24M | 0.22M, 0.16M | 0.22M, 0.16M |
| hrl2 l/hourly, l/5min | 0.24M, 0.071M | 0.18M, 0.079M | 0.18M, 0.071M |
| hrl3 l/5min | 0.037M | 0.046M | 0.037M |
| hrl2_cap l/5min | 0.033M | 0.059M | 0.033M |
| flat s/m/l hourly | 0.28M / 0.12M / 0.033M | 0.24M / 0.14M / 0.058M | 0.24M / 0.12M / 0.033M |
| flat s/m/l 5 min | 0.033M / 0.023M / 0.009M | 0.055M / 0.044M / 0.026M | 0.033M / 0.023M / 0.009M |

ELTRA training (samples/s), FLOPs scaling vs CPU ratio: 64/24 0.226M / 0.232M, 128/72 20.8k /
38.2k, 256/168 2.35k / 8.4k. The FLOPs scaling is the slower one for large encoders, and it is very
pessimistic there: on this CPU 256/168 is 27 times slower than 64/24, while its FLOPs are 96 times
larger (larger matrices use the hardware better, and a GPU more so).

| Experiment | GPU-h, planning (slower scaling) | GPU-h, CPU ratio only |
|---|---:|---:|
| XL-0 pilot | 2.00 | 2.00 |
| XL-1 ELTRA scaling | 15.38 | 5.80 |
| XL-2 ELTRA scale -> policy | 1.64 | 0.89 |
| XL-3 robustness and sim-to-real | 1.42 | 1.10 |
| XL-4lr learning-rate check | 0.74 | 0.64 |
| XL-4 assets x cadence | 3.60 | 2.68 |
| XL-5 depth at scale | 0.61 | 0.46 |
| XL-5ext extension | 0.62 | 0.56 |
| **Total** | **26.0 GPU-h ($23.14)** | **14.1 GPU-h ($12.57)** |

Both include 300 s of overhead per job group (compilation, start-up, I/O; the plan's placeholder).
At $0.89 per RTX 4090-hour, the planning total is within the plan's target of 33.7 GPU-h (half of
the $60 ceiling of 67.4 GPU-h), with 7.7 GPU-h to spare; the protocol's table estimated 24.9.

Where the hours go: XL-1 is 59 % of the planning total, and its four 256/168 fits (three seeds
with the 50 features, one without volume) are 10.5 of its 15.4 GPU-h. Cut rule 3 of the protocol
(XL-1's extra diagonal seeds) removes about 5.9 GPU-h.

**Caveats (why XL-0 must measure).** Neither scaling sees what XL adds on a GPU: the multi-asset
environment (memory-bound: XLA's CPU cost analysis gives 0.6-1.1 FLOP per byte), the 12-slice
sequential scan of the 5-minute cells, the recurrent EOA's per-asset sequential update (8,640 steps
per sequence at 5 minutes), and kernel-launch latency at 128 environments per program (M1's 4090
rates rose 1.7-5x from 384 to 3,840 environments). M1's 4090 rates are of the feed-forward EOA;
the recurrent EOA cost M1 21-26 % of its CPU throughput. The CPU-ratio scaling assumes XL gains
from a GPU what M1 gained, which a memory-bound environment may not. GPU memory: the CPU program
memory at 168-hour episodes grows about linearly with the episode length; at 720 hours the largest
cells (flat l, 5 min: 2.4 GB at 168 h; flat l hourly 1.7 GB) stay well inside 24 GB, but GPU
compilation fuses differently and must be measured.

## 4. Information per GPU-hour and suggested order

A planning heuristic: the protocol's questions an experiment answers (primary and secondary
contrasts: XL-1 1, XL-2 4, XL-3 3, XL-4 3, XL-5 1, XL-5ext 1) per planning GPU-hour.

| Rank | Experiment | Questions | GPU-h | Questions per GPU-h |
|---:|---|---:|---:|---:|
| 1 | XL-2 ELTRA scale -> policy | 4 | 1.64 | 2.44 |
| 2 | XL-3 robustness, sim-to-real | 3 | 1.42 | 2.11 |
| 3 | XL-5 depth at scale | 1 | 0.61 | 1.65 |
| 4 | XL-5ext extension | 1 | 0.62 | 1.62 |
| 5 | XL-4 assets x cadence | 3 | 3.60 | 0.83 |
| 6 | XL-1 ELTRA scaling | 1 | 15.38 | 0.07 |

(XL-0 is the gate; XL-4lr is part of the reserve.) With the CPU-ratio scaling the ranking is the
same; XL-1 rises to 0.17.

Suggested order, within the dependencies (XL-2 needs XL-1's three diagonal encoders of seed 0;
XL-3 needs XL-2's policies; XL-5 reuses XL-4's preset-l 5-minute cell):

1. **XL-0** (2 GPU-h): measure the rates; rerun `tools/xl_sizing.py` (or `plan_budget.py`) with
   them; apply the cut rules; record an amendment; pass the approved estimates to
   `run_xl.py --budget`.
2. **XL-1's diagonal seed 0** only (64/24, 128/72, 256/168: about 3.2 GPU-h planning, 1.2 with the
   CPU ratio, overhead included): the encoders the policy experiments need. The rest of XL-1 (off-diagonal grid, two
   more diagonal seeds, no-volume set) is the least informative per GPU-hour and goes last. This
   split is a suggestion for the amendment: `run_xl.py` runs XL-1 as one job today, and splitting
   it needs a fit filter and a merge over two runs.
3. **XL-2**, then **XL-3** (highest information per GPU-hour).
4. **XL-4lr**, then **XL-4** (its 5-minute s cell is cut rule 2).
5. **XL-5**, then **XL-5ext** (cut rule 1).
6. The rest of **XL-1** (cut rule 3 drops its extra seeds).

Following the protocol's order unchanged (XL-1 complete first) also fits the planning total.

## 5. What the campaign script enforces

- At full scale, `run_xl.py --experiment all` stops after XL-0 unless `--budget <json>` gives the
  approved per-experiment estimates; shard 0 admits each experiment only if the device-hours spent
  so far (persisted in `<out>/spend.json`, across restarts) plus its estimate stay within
  `--max-gpu-hours` (default 33.7 x 1.2), and every shard follows that decision.
- One seed per GPU (`SHARD`/`NSHARDS`); the ELTRA-output cache is computed once per path set and
  shared by every seed and arm.
- No full-scale run has been made; no number in this document is a result.
