# M1 campaign sizing (CPU and RTX 4090 measured)

Status: sizing of `run_campaign.py --scale full` as defined on 2026-12-17 (commit `69b1a97`).
All numbers below come from `experiments/m1/tools/sizing.py`, whose output is
`experiments/m1/tools/sizing_cpu.txt`, and from the benchmark files
`results/m1/bench-cpu-1thread.json` and `results/m1/bench-cpu-multithread.json` (`bench.py`).
No GPU throughput is assumed anywhere: Section 4 gives the formula and the rates a GPU must reach;
Section 4a gives the rates measured on an RTX 4090 on 2026-12-17
(`results/m1/pilot-val-2026-12-17/`). Both benchmark files record commit `69b1a97`; the single-threaded one is
flagged dirty because, while it ran, the working tree held an uncommitted change to the summary
text of `run_campaign.py` and the then-untracked `tools/sizing.py`, neither of which the benchmark
executes.

## 1. Total work of `--scale full`

Scale (DRAFT protocol, `docs/protocol-m1.md`): 5 learned arms x 10 seeds x 3 tuning configurations
= 150 training runs; each run has 128 environments x 720-hour episodes per PPO iteration and 217
iterations = 19,998,720 hourly env-steps.

| Item | Work | Analytic FLOPs |
|---|---|---|
| RL training, per arm | 599,961,600 env-steps | hrl2 2.2e15, hrl3 2.3e15, flat 5.1e14, hrl2_no_eltra 2.7e14, hrl2_no_skb 2.2e15 |
| RL training, total | 2,999,808,000 env-steps | 7.5e15 |
| ELTRA training (10 seeds x 25,000 steps x 512) | 128,000,000 samples | 1.3e15 |
| Evaluation, learned arms (validation of every config + test of the selected one) | 64,512,000 env-steps per arm; 193,536,000 ELTRA windows | |
| Evaluation, rule baselines (test only) | 258,048,000 env-steps | |

FLOPs per env-step (analytic: dense layers and ELTRA, 1 rollout + 4 PPO epochs x 3; simulator and
element-wise work excluded): hrl2 3.69e6, hrl3 3.89e6, flat 8.4e5, hrl2_no_eltra 4.4e5,
hrl2_no_skb 3.67e6. ELTRA inference is 3.39e6 of them: every env-step of an ELTRA arm evaluates
one 24-step window (3,390,464 FLOPs with the five-regime head), 87-92% of the FLOPs of the three
ELTRA arms.

## 2. Measured CPU rates

Host: AMD EPYC 7502P (32 cores, 64 threads), JAX 0.12.1 CPU backend, float32, 720-hour episodes,
untrained parameters (throughput does not depend on their values). Rates exclude compilation
(5-25 s per program). A training env-step includes episode generation (simulator, features, ELTRA
inference), the rollout of every level and the PPO update.

| Arm (256 envs) | 1 thread (`taskset -c 0`, XLA single-threaded) | all threads |
|---|---|---|
| hrl2 | 12,129 env-steps/s | 21,332 |
| hrl3 | 11,051 | 18,072 |
| flat | 23,129 | 23,476 |
| hrl2_no_eltra | 42,217 | 48,056 |
| hrl2_no_skb | 11,909 | 21,792 |
| ELTRA training (best batch) | 4,761 samples/s (batch 256) | 4,429 (batch 512) |
| ELTRA inference | 16,561 windows/s | 31,893 |

Rates at 64 environments are up to about 30% lower than at 256 (both files). The XLA CPU backend gains
little from 64 threads on these small matrices; the single-threaded rates are the relevant ones
for packing one process per core.

For orientation only: the task brief reports 2,300 ELTRA samples/s and 530 RecurrentPPO env-steps/s
for the PyTorch/stable-baselines3 stack on one thread of the same CPU model. Those numbers were not
re-measured here and are not the same workload (different environment and policies; here an
env-step of an ELTRA arm includes ELTRA inference), so the ratios (about 2x for ELTRA training,
20-80x for RL env-steps) are indicative, not a benchmark.

### Smoke run

`run_campaign.py --scale smoke` (2 seeds, 1 configuration, 16 environments, 168-hour episodes, 3
PPO iterations per run, evaluation on 40 test episodes per seed) ran end to end in 105 s on this
CPU with all threads (`results/m1/smoke-2026-12-17/`, commit `5f558b9`, clean tree). Its training
rates are lower than the benchmark's because the batch is tiny: ELTRA 3,156 samples/s (batch 64);
RL 16,109 (hrl2), 13,158 (hrl3), 11,888 (flat), 30,078 (hrl2_no_eltra), 17,418 (hrl2_no_skb)
env-steps/s for 2 vmapped runs of 16 environments. Single-decision latency on CPU at batch 1 is
44-63 microseconds per level, dominated by dispatch overhead. These are throughput figures of a
pipeline test, not results.

## 3. Campaign time at CPU rates

| | 1 thread | all threads, one process |
|---|---|---|
| RL training (5 arms) | 53.9 h | 35.2 h |
| ELTRA training | 7.5 h | 8.0 h |
| ELTRA inference in evaluation | 3.2 h | 1.7 h |
| **Total** (policy forward passes of the evaluation and compilation excluded) | **64.7 h** | **45.0 h** |

So the full campaign is about 65 core-hours of the single-threaded program. Spread over 32
single-threaded processes (one per core, seeds and arms split), that is about 2-3 hours of wall
clock on this machine, if memory bandwidth does not limit it (not measured). The 30-minute target
needs accelerators or more machines.

## 4. GPU: formula and what must be measured

With $G$ devices each running a disjoint subset of seeds (`run_campaign.py` starts one worker per
GPU), and per-device rates $R_a$ (env-steps/s of arm $a$ at the vmapped batch the campaign uses),
$R_E$ (ELTRA training samples/s) and $R_I$ (ELTRA inference windows/s):

$$
T \approx \frac{1}{G}\Big(\sum_a \frac{W_a}{R_a} + \frac{N_E}{R_E} + \frac{N_I}{R_I}
+ T_{\text{eval policies}}\Big) + T_{\text{compile}},
$$

with $W_a = 599{,}961{,}600$ per arm, $N_E = 1.28\times10^8$, $N_I = 1.94\times10^8$ (Section 1),
$T_{\text{compile}}$ the compilation time of one worker (each worker compiles all programs; 1-3
minutes on CPU, to be measured on GPU), and $T_{\text{eval policies}}$ the forward passes of the
evaluation (not measured; bounded by the training rates).

Rates needed per device for $T = 30$ minutes, giving 80% of the time to RL training and 10% each
to ELTRA training and to ELTRA inference in evaluation (compilation not included), where the RL
rate is the effective rate $\sum_a W_a / \sum_a (W_a/R_a)$:

| G | RL training (env-steps/s per device) | ELTRA training (samples/s) | ELTRA inference (windows/s) |
|---|---|---|---|
| 1 | 2,083,200 | 711,111 | 1,075,200 |
| 2 | 1,041,600 | 355,556 | 537,600 |
| 4 | 520,800 | 177,778 | 268,800 |
| 8 | 260,400 | 88,889 | 134,400 |

For scale (not a claim about any GPU): at $G=4$ these rates mean about 1.3 TFLOP/s sustained per
device for RL (2.5e6 FLOPs per env-step on average over the arms) and 1.8 TFLOP/s for ELTRA
training. Whether a given GPU sustains this on an LSTM with $h=64$ and 24 sequential steps is
exactly what has to be measured: such models use a small fraction of a GPU's peak.

**To measure on the campaign GPUs before the full run:**

1. `uv run python bench.py --envs 1152,3840 --out ../../results/m1/bench-<gpu>.json` on one GPU:
   $R_a$ for every arm at the batch one worker will see (seeds per worker x 3 configs x 128
   environments; 3,840 = 10 x 3 x 128 if one GPU holds all seeds), $R_E$, $R_I$, compile times.
2. `uv run python tools/sizing.py ../../results/m1/bench-<gpu>.json`: time at those rates.
3. A timed partial run, e.g. `run_campaign.py --scale full --seeds 1 --arms hrl2,flat`, for the
   per-worker overhead (compilation, evaluation, I/O) and peak memory.

## 4a. Measured on RTX 4090 (2026-12-17)

Sources, all in `results/m1/pilot-val-2026-12-17/`: `bench-4090.json` (`bench.py --envs
1152,3840`, one RTX 4090 24 GB, JAX 0.10.2; the file has no commit hash because the benchmark
ran outside a git checkout) with `sizing-4090.txt` (`tools/sizing.py` on it); the validation
pilot (phase A of `--scale full`, seeds 0-4, one RTX 4090 per seed, code `8468893`):
`raw/throughput_a_shard*.json`, `logs/`; and `mem-4090.log` (GPU memory used, sampled every 5 s).
The test outputs of the timing run in `partial-timing-only/` were deleted unread
(`docs/protocol-m1.md`, amendment A1); its training throughput (hrl2 1,627,996, flat 403,746 env-steps/s) is within 2% of the
pilot's.

| Rate (excluding compilation) | bench, 1,152 envs | bench, 3,840 envs | pilot, 384 envs (1 seed x 3 configs x 128) |
|---|---|---|---|
| hrl2 (env-steps/s) | 2,194,396 | 2,864,111 | 1.65-1.80 M |
| hrl3 | 1,375,091 | 2,204,594 | 0.80-0.84 M |
| flat | 761,819 | 2,110,389 | 0.40-0.41 M |
| hrl2_no_eltra | 5,168,887 | 10,021,090 | 2.99-3.52 M |
| hrl2_no_skb | 2,276,473 | 2,994,443 | 1.66-1.81 M |
| ELTRA training (samples/s) | 98,994 (batch 256) | 161,648 (batch 512) | 219,656-226,265 (batch 512, 1 seed) |
| ELTRA inference (windows/s) | 1,457,686 (1,024) | 3,136,558 (4,096) | - |

Compilation: 17-36 s per program in the bench, 5-29 s per arm in the pilot. Rates grow with the
batch: at the pilot's 384 environments per program the GPU is far from saturated, and `flat` (a
GRU run hourly over 720 sequential steps) is the slowest arm there (about 150 s of the 5 minutes
of RL training per seed), while it is close to the ELTRA arms at 3,840.

**Wall-clock per seed.** Phase A (ELTRA, the five arms x three learning rates, validation of all
15 runs, compilation, process start) took 9.6, 7.3, 7.6, 8.4 and 7.2 minutes on the five GPUs
(mean 8.0; `time` in `logs/stdout_shard*.log`): RL training 5.0-5.3 min, ELTRA training about
1 min, the rest compilation, bank generation and validation. Phase B (test evaluation of five
arms and the rules) was estimated at about 1 minute per seed by the person who ran the pilot and
is taken as 1-2 minutes below; it has not been timed on its own in a run whose outputs are kept.

**Memory.** Peak GPU memory in `mem-4090.log` is 7,652 MiB of 24,564 (31%), sampled during the
bench/sizing session described in the run's README. Two seeds per GPU (768 environments per
program) were not run; the bench's 3,840-environment programs completed on the same card,
which suggests they fit, but their memory was not measured separately.

**Campaign cost** (`checks/m1_power.py`, Section 5; $0.89 per RTX 4090 GPU-hour; setup, data
transfer and idle time not included):

| Seeds | GPU-hours | Cost | Wall-clock, one GPU per seed | Wall-clock, two seeds per GPU |
|---|---|---|---|---|
| 10 | 1.50-1.93 | $1.34-$1.72 | about 12 min (10 GPUs) | at most about 23 min (5 GPUs), not measured |
| 20 | 3.00-3.85 | $2.67-$3.43 | about 12 min (20 GPUs) | at most about 23 min (10 GPUs), not measured |
| 30 | 4.51-5.78 | $4.01-$5.15 | about 12 min (30 GPUs) | at most about 23 min (15 GPUs), not measured |

GPU-hours = seeds x (8.0-9.6 min phase A + 1-2 min phase B). Two seeds per GPU should not cost
more GPU-hours than one, since throughput rises with the batch (table above); the upper bound
assumes it doubles the time. `run_campaign.py` starts one worker per visible GPU on one machine
and runs phase B only after all phase-A workers finish (selection needs every seed), so the
wall-clock is set by the slowest worker. The 30-minute target of Section 4 is met with one GPU
per one or two seeds. The levers of Section 5 are not needed.

## 5. Levers if the measured rates are too low

In order of how little they change the experiment:

- **Share ELTRA inference.** Within a seed, the three tuning configurations of an arm and the
  three ELTRA arms see the same training episodes (common random numbers) and the same frozen
  ELTRA, so their ELTRA outputs are identical. They are computed separately today (9 times per
  seed and episode). Computing them once per seed and episode would remove most of the ELTRA
  inference cost without changing any number. Not implemented.
- More devices (the formula is linear in $1/G$ apart from compilation).
- Fewer evaluation episodes (validation 1,280, test 5,120 per seed): a protocol change.
- Fewer env-steps per run, or fewer tuning configurations: a protocol change that must be made
  before the freeze, identically for every arm.
- A stateful (streaming) ELTRA would cost one LSTM step per hour instead of 24, but it is a
  different model from the paper's windowed T = 24 encoder: a protocol and paper decision.

## 6. Relation to `docs/m1-gpu-sizing-review-codex.md`

That review (merged on `v2` while this work was in progress) sizes a different, hypothetical
design: 20 assets, 90-day training episodes, 5M ticks per fit, 40 fits per arm, and GPU timings
supplied to it, which were not measured in this repository. The implementation here follows v1's
single instrument, 30-day episodes, 20M env-steps per run and 30 fits per arm (10 seeds x 3
configurations), so its totals do not transfer. Points where the two agree: one persistent process
per GPU with independent fits vmapped inside it; 128-256 environments per independent policy
rather than one huge batch (here 128 per run, 217 PPO iterations, full 720-hour episodes per
rollout, so the SPA sees 30 consecutive daily decisions per path and update); one frozen ELTRA per
seed shared across matched arms; ELTRA inference and compilation as the main risks; and a timed
one-card pilot before any deadline is committed (Section 4, steps 1-3). Its remark that a Flax
LSTM has 79,689 parameters, 512 fewer than 80,201, is the second bias vector per gate: this
implementation keeps PyTorch's two bias vectors so that the paper's count is reproduced
(`tests/test_eltra.py`).
