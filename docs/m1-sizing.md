# M1 campaign sizing (CPU and RTX 4090 measured)

Status: sizing of `run_campaign.py --scale full` with the recurrent EOA (2026-12-17, commit
`8eb92c8`). All numbers below come from `experiments/m1/tools/sizing.py`, whose output is
`experiments/m1/tools/sizing_cpu.txt`, and from the benchmark files
`results/m1/bench-cpu-recurrent-eoa-{1thread,multithread}.json` (`bench.py`). The same benchmark of
the previous code (feed-forward EOA, commit `8468893`) on the same host, alternated run by run with
the new one, is in `results/m1/bench-cpu-ff-eoa-paired-{1thread,multithread}.json`. Each RL rate is
the median of 3 runs; the ELTRA rates come from one run (ELTRA code unchanged). The earlier files
`bench-cpu-{1thread,multithread}.json` (commit `69b1a97`) were measured on another host (AMD EPYC
7502P) and are kept as a record; do not compare their rates with these. No GPU throughput is assumed
anywhere: Section 4 gives the formula and the rates a GPU must reach. Section 4a gives the rates
measured on an RTX 4090 on 2026-12-17 (`results/m1/pilot-val-2026-12-17/`) **with the previous,
feed-forward EOA**; Section 4b those **with the recurrent EOA** (the code to be frozen;
`results/m1/pilot-val-eoa-gru-2026-12-17/`), and the campaign cost for the protocol's 10 seeds with
the cost-sensitivity campaigns. Section 4c gives the exact commands to run the campaign with
`tools/runpod_run.py`.

The benchmark and smoke files record commits from before the branch was rebased: `8eb92c8` has the
same experiment code as `688fd60`, and `e4f3069` the same as `e521fb9`.

## 1. Total work of `--scale full`

Scale (protocol `docs/protocol-m1.md`, ready to freeze): 5 learned arms x 10 seeds x 3 tuning
configurations = 150 training runs per campaign; each run has 128 environments x 720-hour episodes
per PPO iteration and 217 iterations = 19,998,720 hourly env-steps. The protocol has three
campaigns of this size: the primary one (costs x 1) and the cost-sensitivity ones (x 0.5, x 2);
the totals below are for one campaign.

| Item | Work | Analytic FLOPs |
|---|---|---|
| RL training, per arm | 599,961,600 env-steps | hrl2 2.5e15, hrl3 2.6e15, flat 5.1e14, hrl2_no_eltra 5.3e14, hrl2_no_skb 2.5e15 |
| RL training, total | 2,999,808,000 env-steps | 8.7e15 |
| ELTRA training (10 seeds x 25,000 steps x 512) | 128,000,000 samples | 1.3e15 |
| Evaluation, learned arms (validation of every config + test of the selected one) | 64,512,000 env-steps per arm; 193,536,000 ELTRA windows | |
| Evaluation, rule baselines (test only) | 258,048,000 env-steps | |

FLOPs per env-step (analytic: dense layers and ELTRA, 1 rollout + 4 PPO epochs x 3; simulator and
element-wise work excluded): hrl2 4.20e6, hrl3 4.39e6, flat 8.4e5, hrl2_no_eltra 8.8e5,
hrl2_no_skb 4.18e6. ELTRA inference is 3.39e6 of them: every env-step of an ELTRA arm evaluates
one 24-step window (3,390,464 FLOPs with the five-regime head), 77-81% of the FLOPs of the three
ELTRA arms.

Policy parameters (actor and critic of every level; ELTRA's 80,136 not included), with the
feed-forward EOA and with the recurrent one:

| Arm | EOA before | EOA after | all policies before | all policies after |
|---|---|---|---|---|
| hrl2 | 10,627 | 30,339 | 41,032 | 60,744 |
| hrl3 | 10,627 | 30,339 | 71,629 | 91,341 |
| flat | - | - | 32,899 | 32,899 |
| hrl2_no_eltra | 16,003 | 33,027 | 49,096 | 66,120 |
| hrl2_no_skb | 9,603 | 29,827 | 40,008 | 60,232 |

## 2. Measured CPU rates

Host: AMD EPYC 9455 (48 cores, 96 threads), JAX 0.12.1 CPU backend, float32, 720-hour episodes,
untrained parameters. The host was shared and loaded by other jobs (1-minute load average between
1.5 and 100 during the runs), hence the alternation and the medians. Rates exclude compilation. A
training env-step includes episode generation, the rollout of every level and the PPO update.

| Arm (256 envs, env-steps/s) | 1 thread, MLP EOA | 1 thread, GRU EOA | all threads, MLP EOA | all threads, GRU EOA |
|---|---|---|---|---|
| hrl2 | 30,609 | 27,298 | 61,742 | 45,591 |
| hrl3 | 27,991 | 25,023 | 51,462 | 40,457 |
| flat (unchanged, control) | 48,534 | 48,178 | 57,580 | 57,469 |
| hrl2_no_eltra | 96,302 | 68,485 | 135,305 | 76,851 |
| hrl2_no_skb | 30,834 | 27,422 | 62,111 | 46,226 |
| ELTRA training (best batch) | | 10,996 samples/s (batch 256) | | 15,234 (batch 512) |
| ELTRA inference | | 47,880 windows/s | | 101,587 |

The recurrent EOA costs 11% of the single-threaded throughput of `hrl2`, `hrl3` and
`hrl2_no_skb` and 29% of `hrl2_no_eltra` (no ELTRA inference to dilute the policy work); with all
threads, 21-26% and 43%. At 64 environments the loss is 15-17% and 41% single-threaded, 24-28% and
45% with all threads. The control `flat` is within 1% at 256 environments.

### Smoke run

`run_campaign.py --scale smoke` ran end to end in 70 s on this CPU with all threads
(`results/m1/smoke-2026-12-17-recurrent-eoa/`, commit `e4f3069`, clean tree). It is a pipeline
test, not a result; its rates (tiny batch) are not used here. The smoke run of the previous code
(`results/m1/smoke-2026-12-17/`) was on another host.

## 3. Campaign time at CPU rates

| GRU EOA (before: MLP EOA, same host) | 1 thread | all threads, one process |
|---|---|---|
| RL training (5 arms) | 24.8 h (21.9) | 16.5 h (12.7) |
| ELTRA training | 3.2 h | 2.3 h |
| ELTRA inference in evaluation | 1.1 h | 0.5 h |
| **Total** (policy forward passes of the evaluation and compilation excluded) | **29.1 h** (26.3) | **19.3 h** (15.6) |

So on this host the full campaign is about 29 core-hours of the single-threaded program (one core,
measured while other jobs ran). Running many single-threaded processes in parallel would divide the
wall clock, if memory bandwidth and the other jobs do not limit it (not measured). The 30-minute
target needs accelerators or more machines.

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

For scale (not a claim about any GPU): at $G=4$ these rates mean about 1.5 TFLOP/s sustained per
device for RL (2.9e6 FLOPs per env-step on average over the arms) and 1.8 TFLOP/s for ELTRA
training. Whether a given GPU sustains this on an LSTM with $h=64$ and 24 sequential steps is
exactly what has to be measured: such models use a small fraction of a GPU's peak.

**To measure on the campaign GPUs before the full run:**

1. `uv run python bench.py --envs 1152,3840 --out ../../results/m1/bench-<gpu>.json` on one GPU:
   $R_a$ for every arm at the batch one worker will see (seeds per worker x 3 configs x 128
   environments; 3,840 = 10 x 3 x 128 if one GPU holds all seeds), $R_E$, $R_I$, compile times.
2. `uv run python tools/sizing.py ../../results/m1/bench-<gpu>.json`: time at those rates.
3. A timed partial run, e.g. `run_campaign.py --scale full --seeds 1 --arms hrl2,flat`, for the
   per-worker overhead (compilation, evaluation, I/O) and peak memory.

## 4a. Measured on RTX 4090 (2026-12-17), feed-forward EOA (superseded by 4b)

**These measurements predate the recurrent EOA** (code `8468893`, feed-forward EOA). The rates,
wall-clock and cost of this section are kept as a record; Section 4b replaces them for the code
to be frozen. `flat` and
ELTRA are unchanged. For `hrl2`, `hrl3`, `hrl2_no_eltra` and `hrl2_no_skb` the rates, wall-clock,
memory and cost below no longer describe the code, and they have not been re-measured on a GPU;
the statement that the 30-minute target is met is unverified for the current code.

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

## 4b. Measured on RTX 4090 (2026-12-17), recurrent EOA (the code to be frozen)

Source: the repeated validation pilot (`docs/protocol-m1.md`, amendment A3), phase A of
`--scale full` for seeds 0-4, one RunPod RTX 4090 24 GB per seed, code `c7a3a2b`:
`results/m1/pilot-val-eoa-gru-2026-12-17/raw/throughput_a_shard*.json` (rates) and
`logs/stdout_shard*.log` (`time` of the whole worker). Batch: 384 environments per program
(1 seed x 3 configurations x 128), as in the campaign with one GPU per seed. Range over the five
GPUs, excluding compilation:

| Arm | env-steps/s, recurrent EOA | feed-forward EOA (4a) | training time per seed (3 configs) | compile |
|---|---|---|---|---|
| hrl2 | 0.336-0.355 M | 1.65-1.80 M | 169-179 s | 20-31 s |
| hrl3 | 0.274-0.291 M | 0.80-0.84 M | 206-219 s | 16-23 s |
| flat (unchanged) | 0.383-0.412 M | 0.40-0.41 M | 146-157 s | 8-12 s |
| hrl2_no_eltra | 0.369-0.396 M | 2.99-3.52 M | 151-163 s | 12-17 s |
| hrl2_no_skb | 0.338-0.361 M | 1.66-1.81 M | 166-177 s | 12-18 s |
| ELTRA training (samples/s, batch 512) | 215,048-230,133 | 219,656-226,265 | 56-60 s | 15-25 s |

At this batch the hourly GRU step of the EOA (720 sequential steps per episode, as `flat`'s) sets
the pace: every arm now runs at roughly `flat`'s rate, 4-9 times slower than with the MLP EOA for
`hrl2`, `hrl2_no_skb` and `hrl2_no_eltra`. RL training takes 14.0-14.9 minutes per seed (839-894
s) instead of about 5.

**Wall-clock per seed (phase A):** 18.2, 18.7, 18.8, 18.7 and 18.1 minutes (mean 18.5, max 18.8)
for ELTRA, the five arms x three learning rates, validation of all 15 runs, compilation and
process start. Seed 1's first pod produced nothing in 35 minutes (no arm finished; ended by the
`timeout`, exit 124) and was rerun on a fresh pod (18.7 min, the figure above); the failed
attempt's GPU time was paid and is not in the figures below. **Phase B** (test evaluation of
the selected configurations and the rules) has not been timed with the recurrent EOA; it is taken
as 1-2 minutes per seed, as in 4a. In the pilot, validating the three configurations of an arm
(3,840 episodes) took about 7 s between log lines, so the 25,600 learned-arm episodes and the
rules of phase B should fit in that allowance plus compilation, but this is an estimate.
**Memory** was not sampled in this pilot.

**Campaign cost** (`checks/m1_power.py`, section 5, `checks/m1_power_eoa_gru.out`; $0.89 per RTX
4090 GPU-hour; one GPU per seed; GPU-hours = seeds x (18.5-18.8 min phase A + 1-2 min phase B);
pod start-up, package installation, data transfer, the merge pod and idle time are not included
and were not measured):

| Seeds | Campaigns | GPU-hours | Cost | Wall-clock, one GPU per seed |
|---|---|---|---|---|
| 10 | primary only | 3.26-3.47 | $2.90-$3.09 | about 21 min of GPU work + start-up, per campaign |
| **10** | **primary + 0.5x + 2x costs (the protocol)** | **9.77-10.42** | **$8.69-$9.28** | the same, if the three campaigns run side by side (30 pods for phase A) |
| 20 | primary only | 6.51-6.95 | $5.79-$6.19 | about 21 min + start-up |
| 20 | primary + 0.5x + 2x | 19.53-20.85 | $17.38-$18.56 | about 21 min + start-up |

The running time does not depend on the cost scale in the code (the same programs run with a
different constant); that the sensitivity campaigns take as long as the primary one is assumed,
not measured. With the start-up of the pilots (pod deployment, `uv sync` with CUDA wheels) an
allowance of about 10 minutes per pod and step would add about 5 GPU-hours (about $4.50) to the
protocol's 10 + 10 + 10 seeds over the three pod steps of Section 4c; this allowance is a guess,
not a measurement.

## 4c. Running the campaign with `tools/runpod_run.py` (one GPU per seed)

`tools/runpod_run.py` (the launcher used for both pilots) starts N one-GPU pods, sends each a
`git archive` of a commit (no credentials), sets `SHARD=i NSHARDS=N SOURCE_COMMIT=<sha>`, runs a
command, fetches one directory back and always terminates the pods. It needs `RUNPOD_API_KEY` in
`~/.config/runpod/env` and an SSH key in `~/.ssh/id_ed25519.pub`. Phase B needs the selection
over all seeds, so the campaign is three pod steps with a local selection in between. With
`FROZEN` the commit of the Freeze record, `RUN=m1-campaign-<date>` and `CS=1.0` (primary; then
`0.5` and `2.0` with `RUN=m1-campaign-<date>-cost0.5`, `...-cost2`), from the repository root:

```bash
FROZEN=<commit of the Freeze record>; RUN=m1-campaign-<date>; CS=1.0
OUT=results/m1/$RUN; W="cd experiments/m1 && uv sync -q --extra cuda && uv run python run_campaign.py --scale full --cost-scale $CS --out ../../$OUT"

# 1. phase A: ELTRA, training, validation; one pod per seed (seed = SHARD)
python tools/runpod_run.py --gpus 10 --ref $FROZEN --max-minutes 45 --fetch $OUT --out runs/$RUN-a --cmd "$W --phase a --shard-seeds \$SHARD --shard-tag _shard\$SHARD"
mkdir -p $OUT && for i in $(seq 0 9); do cp -r runs/$RUN-a/shard$i/$RUN/. $OUT/; cp runs/$RUN-a/shard$i/stdout.log $OUT/logs/stdout_a_shard$i.log; done
ls $OUT/raw/train_hrl2_shard*.pkl | wc -l   # must be 10 before going on

# 2. selection on validation only (CPU, local)
(cd experiments/m1 && uv run python run_campaign.py --scale full --cost-scale $CS --out ../../$OUT --phase select)

# 3. phase B: test evaluation of the selected configurations and the rules; one pod per seed
python tools/runpod_run.py --gpus 10 --ref $FROZEN --max-minutes 30 --upload $OUT --fetch $OUT --out runs/$RUN-b --cmd "$W --phase b --shard-seeds \$SHARD --shard-tag _shard\$SHARD"
for i in $(seq 0 9); do cp runs/$RUN-b/shard$i/$RUN/raw/test_shard$i.pkl $OUT/raw/; cp runs/$RUN-b/shard$i/$RUN/logs/campaign_shard$i.log $OUT/logs/; cp runs/$RUN-b/shard$i/stdout.log $OUT/logs/stdout_b_shard$i.log; done

# 4. phase C on one GPU (latency on the campaign hardware): merge, analysis, summary
python tools/runpod_run.py --gpus 1 --ref $FROZEN --max-minutes 30 --upload $OUT --fetch $OUT --out runs/$RUN-c --cmd "$W --phase merge"
cp runs/$RUN-c/shard0/$RUN/{config.json,per_seed.json,analysis.json,accounting.json,throughput.json,summary.md} $OUT/
cp runs/$RUN-c/shard0/$RUN/logs/campaign.log $OUT/logs/
```

Each fetched directory sits at `runs/<step>/shard<i>/<basename of --fetch>/`; the `cp` lines
above gather them into one run directory, which then holds what `--phase all` would have written
(`config.json` comes from step 4 and records the commit through `SOURCE_COMMIT`). A pod that
fails or times out (as seed 1's did in the pilot) is rerun alone with the same command and
`--gpus 1`, after setting `SHARD` to its seed: the launcher numbers pods from 0, so for one pod
replace `\$SHARD` in `--cmd` by the seed. Rerun only failed jobs (protocol §12). Phase A of the
three campaigns can run side by side (30 pods) as long as the RunPod account has that many 4090s
available. The same steps at `--scale smoke` on CPU, with two shards in separate directories,
were used to check the sequence (`docs/decisions/M1.md`, 2026-12-18); the pods themselves were
not exercised with `--upload` or `--phase merge`.

On one machine with G GPUs, `run_campaign.py --scale full --cost-scale $CS --out ...` alone does
all of this (one worker per GPU, seeds `i::G` on GPU i).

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
LSTM has 79,689 parameters, 512 fewer than 80,201 (the count with v1's six regime classes), is
the second bias vector per gate: this implementation keeps PyTorch's two bias vectors, so the
paper's count, now 80,136 with five classes, is reproduced (`tests/test_eltra.py`).
