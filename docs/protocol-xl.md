# Exploratory experiment plan beyond M1 (XL)

**Status: DRAFT. EXPLORATORY.** Part of issue #1. This plan is separate from M1's confirmatory
protocol and does not amend it. **No claim in the paper may rest on any result of this plan.** An
effect found here can become a hypothesis for a later confirmatory test, with its own protocol
registered before its data exist. It never becomes a result of v2 on its own. Nothing here has been
run, and every number below is a design choice or a planning estimate.

Environments: `experiments/envs_xl/` (README there; decisions in `docs/decisions/XL.md`; CPU sizing in
`docs/envs-xl-sizing.md`). Agents, features, metrics and analysis code: `experiments/m1/` (M1).
Compute arithmetic: `experiments/envs_xl/bench/plan_budget.py`, output
`experiments/envs_xl/bench/results/plan_budget.txt`.

## Common design

**Agents.** M1's arms and baselines (`experiments/m1/`, `m1/arms.py`): `hrl2` (SPA every 24 h, EOA
every hour), `hrl3` (adds the tactical level every 4 h), `flat` (hourly), `hrl2_no_eltra`,
`hrl2_no_skb`, and the v1 rules. XL changes only what N assets require: policy heads output N
weights, and ELTRA is shared across assets, applied per asset. With 5-minute execution the EOA acts
every slice. Hyper-parameters are M1's configuration (`m1/config.py`). XL adds no new architecture,
and tuning is limited to the learning-rate check named in XL-4/XL-5.

**ELTRA input.** Per asset, a window of T bars of M1's 50 causal features (`m1.features.compute_features`).
They are computed on XL's market paths through M1's interface (`envs_xl.m1_interface.simulate_batch`
and `asset_major`). M1's per-environment functions (`compute_features`, `realized_vol`,
`eltra_outputs`, `make_bank`) apply unchanged. M1's `make_episodes` calls M1's own simulator, so the
multi-asset extension needs an `Episodes` builder that mirrors it on XL paths. **Warm-up:**
`warmup ≥ FEATURE_LOOKBACK + T − 1` bars (217 for T = 168), because M1's `eltra_outputs` slices
windows with `lax.dynamic_slice`, which maps a negative start index to the end of the array. With M1's
warm-up of 96 bars and T > 47, early windows would read bars from the end of the episode (future
prices). This is a latent issue in M1's code for longer windows; it is not reached at M1's T = 24,
and it is not changed here. The paths are exogenous: the agent's own permanent impact is not in them. The agent knows its own trades, so it
can net that impact out. Volume (and, in the step API's observation, the spread) is informative about the regime by design
(`docs/decisions/XL.md`). Every regime-classification result is therefore reported for two input
sets: M1's 50 features, and the same without the volume-based features.

**Reference filter.** For regime classification, a model-based forward filter: the true `P`, Gaussian
emissions with the true per-regime mean and factor covariance, jumps ignored, plus lognormal
liquidity emissions in the second input set. It is exact for hours without jumps and approximate
otherwise, so it is a strong reference, **not a proven upper bound**. ELTRA is reported against it as
well as in absolute terms.

**Market paths and pairing.** Training, validation and evaluation paths come from disjoint key
streams (`fold_in(key, split)`). All arms of an experiment use the same paths, so comparisons are
paired. Evaluation: 3 independent path sets × 200 episodes × 720 h per condition. The unit of
analysis is (seed, path set). Hours and episodes are never treated as independent observations
(item M4).

**Training budget per fit.** 5M hourly portfolio ticks (5M simulated hours with execution on), with
checkpoints evaluated on validation paths at 1M, 2.5M and 5M ticks to show the learning curve.
This is the pilot budget proposed in `docs/m1-gpu-sizing-review-codex.md`. It is a cost choice and
does not show convergence.

**Seeds.** 5 per learned arm. 3 per ELTRA configuration on the diagonal of XL-1 and 1 elsewhere. No
power is claimed: these are exploratory effect-size estimates.

**Metrics (same as M1).** M1's definitions (`m1/metrics.py`), computed with
`envs_xl.m1_interface.episode_metrics`:

- net return after costs;
- maximum drawdown;
- CVaR_0.95 of hourly losses within an episode (`hourly_cvar95`) and of episode losses across
  episodes (`episode_cvar95`), using the loss convention and the Rockafellar–Uryasev estimator of item C;
- turnover;
- implementation shortfall against the decision-time price (`is_bps`), with spread, impact and fee
  components;
- coordination measures: orders per day, decisions per day, and tracking gap (L1 over assets).

XL adds the opportunity cost of parent orders left unfilled at the hour end, plus M1's cost
accounting: decision latency (p50/p99 ms at batch 1, device stated), and training and inference
cost (GPU-seconds, env-steps, ELTRA samples).

Regime classification also gets:

- balanced accuracy, macro-F1, log-loss, Brier score and expected calibration error;
- switch-detection delay: hours from a true regime change to the change of the arg-max.

Each is reported in absolute terms and as a fraction of the reference filter's value.

**Analysis.** For each experiment, one pre-declared primary contrast (below) and the per-seed and
per-path-set values of every metric. Paired differences between arms are reported with
95 % intervals over the (seed, path set) units. The intervals are descriptive: unadjusted for
multiplicity and not used for significance claims. Every run is reported, including failed,
diverged and excluded runs, together with the exclusion reason, and so are results against the hypothesis.
Absence of a difference is reported as such, never as equivalence (item M4).

## Experiments

### XL-0 Pilot (gate)

One RTX 4090, about 2 GPU-hours. It measures the two planning rates that size this plan: ELTRA
training examples/s for the nine (h, T) configurations of XL-1 (with real window gathering), and
joint policy + env + update ticks/s for presets s/m/l × hourly/5-minute. It also measures memory
high-water marks, compile times, the GPU `cost_analysis` of the env step, `scan` unrolling and the
`rbg` PRNG option (`docs/envs-xl-sizing.md`). Then `plan_budget.py --e-base E --r-base R` is
rerun with the measured central rates, and its output replaces the table below before anything else
runs. A pilot cannot certify convergence or statistical adequacy.

### XL-1 ELTRA scaling → regime classification

- **Question.** Does a larger ELTRA (h 64 → 128 → 256) or a longer window (T 24 → 72 → 168) classify the
  latent regime better?
- **Expectation, stated before running.** Little gain from T beyond 24: mean regime durations are 2.5–6.7 h
  (M2), so information older than a day says little about the current regime. Possibly a gain from h
  up to the reference filter's level. Classification is bounded by how identifiable the regime is from
  one asset's window, so the gap to the reference filter matters more than the absolute accuracy.
- **Design.** Preset m (20 assets), hourly, 8 simulated years × 20 assets = 1.40M windows for
  training, and 2 years each for validation and test, on disjoint paths. Up to 15 epochs with early
  stopping on validation log-loss. With M1's 50 features: full 3 × 3 grid with 1 seed, and 3 seeds on the
  diagonal (64/24, 128/72, 256/168). Without the volume features: the diagonal, seed 0.
- **Primary contrast.** Test log-loss: 256/168 vs 64/24, on the diagonal seeds.
- **Compute.** 3.78e8 ELTRA training samples; planning estimate 7.1 GPU-h including overhead.

### XL-2 ELTRA scale → downstream policy

- **Question.** Does a better regime classifier (XL-1) improve the strategic policy?
- **Arms (preset m, hourly, execution off).** `hrl2` with ELTRA 64/24, 128/72 and 256/168 (frozen,
  from XL-1 seed 0); `hrl2_no_eltra`; and `hrl2` with the reference-filter posterior in place of ELTRA's
  regime output (a model-based reference, not a deployable arm). 5 seeds each.
- **Primary contrast.** Net return and CVaR: ELTRA 256/168 vs ELTRA 64/24. Secondary: each ELTRA
  arm vs `hrl2_no_eltra`.
- **Compute.** 1.25e8 policy ticks. ELTRA features are cached once per configuration on a shared
  5M-hour training pool (3e8 inference windows in total). Planning estimate 2.8 GPU-h.

### XL-3 Robustness: stress, shift and sim-to-real

- **Questions.** (a) How do policies trained on the base simulator degrade under crash episodes,
  out-of-distribution volatility shifts, liquidity droughts and correlation breakdown? (b) Does
  training with randomised stress (scenario drawn per episode) reduce the degradation, and at what cost
  in the base condition? (c) Sim-to-real: how do simulator-trained policies perform on the real-data
  replay environment (`experiments/envs_real/`, being built)?
- **Design.** (a) Evaluation only: the 25 XL-2 policies on base + 4 scenarios + all scenarios together,
  each 3 × 200 episodes × 720 h. (b) `hrl2` + ELTRA 64/24 and `hrl2_no_eltra`, trained with stress
  randomisation, 5 seeds each, evaluated as in (a). (c) Policies from (a) and (b), and the non-RL
  baselines, on the replay with item B's cost model. Real data are used **only** in item B's development
  walk-forward out-of-sample blocks, never in B's frozen final test period. On real data, regime
  classification has no labels, so only policy metrics are reported. The transfer gap is real minus
  simulated, per arm, and is descriptive.
- **Primary contrast.** (a) Drawdown and CVaR under the crash scenario vs base, per arm. (b) Randomised vs
  base training under the crash scenario.
- **Compute.** 1.41e8 policy ticks; planning estimate 4.0 GPU-h. (c) is blocked until `envs_real` exposes
  an interface. Its compute is negligible (≤ 0.1 GPU-h allowed).

### XL-4 Number of assets and execution frequency

- **Question.** How do HRL and flat RL scale from 4 to 20 to 100 assets, and from hourly execution to a
  learned 5-minute execution layer?
- **Arms.** `hrl2` (daily SPA; EOA hourly, or every 5 minutes with execution on) and `flat` acting at
  the finest cadence. Non-RL baselines (equal-weight rebalanced + TWAP; buy-and-hold; M1's v1 rules
  per asset) need no GPU. ELTRA 64/24 throughout. Presets s, m, l × {hourly, 5-minute}. 5 seeds;
  each fit gets 5M simulated hours, so calendar exposure is the same at both frequencies. For each new (preset,
  cadence) cell, a 3-value learning-rate check at 1M ticks on 1 seed, selected on validation paths, is
  charged to the reserve.
- **Primary contrast.** Implementation shortfall and net return: learned 5-minute EOA vs one hourly
  slice, per preset.
- **Compute.** 1.95e9 policy decisions (5-minute cells count slices). Planning estimate 4.8 GPU-h.

### XL-5 Hierarchy depth at scale (2 vs 3 levels)

- **Question.** At 100 assets with 5-minute execution, where coordination and credit assignment should
  matter most, does a tactical level help?
- **Arms (preset l, execution on).** `hrl3`: daily SPA → tactical every 4 h → 5-minute EOA. `hrl2`:
  daily SPA → 5-minute EOA, so each strategic decision spans 288 slices. `hrl2` with parameters
  matched to `hrl3` (capacity control). `hrl2` and `flat` are XL-4's preset-l 5-minute cell,
  reused without new compute. New fits: `hrl3` and the capacity control, 5 seeds, 5M simulated hours each. `hrl3` and `hrl2` are extended by 10M more hours on 3 seeds, to see whether a
  difference at 5M persists.
- **Primary contrast.** Net return and coordination overhead: `hrl3` vs `hrl2`.
- **Compute.** 1.32e9 slices; planning estimate 4.3 GPU-h.

## Compute and priority

Planning estimate (`plan_budget.py` with the Codex review's central rates; **not measured**; replaced
by XL-0's measurement). It includes 300 s overhead per job group:

| Priority | Experiment | Policy ticks | ELTRA samples | GPU-h | Cumulative GPU-h | Cumulative $ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | XL-0 pilot | — | — | 2.00 | 2.00 | 1.78 |
| 1 | XL-1 ELTRA scaling → classification | — | 3.78e8 | 7.05 | 9.05 | 8.06 |
| 2 | XL-2 ELTRA scale → policy | 1.25e8 | 3.0e8 | 2.78 | 11.83 | 10.53 |
| 3 | XL-3 robustness and sim-to-real | 1.41e8 | 4.56e8 | 4.00 | 15.83 | 14.09 |
| 4 | XL-4 assets × frequency | 1.95e9 | 6.2e8 | 4.78 | 20.61 | 18.34 |
| 5 | XL-5 depth at scale | 1.32e9 | — | 4.33 | 24.94 | 22.20 |

ELTRA samples are training examples in XL-1 and cached inference windows elsewhere (at one third of
the cost of a training example).

Budget: $60 at $0.89 per RTX 4090-hour is a ceiling of 67.4 GPU-h. **This plan targets half, 33.7 GPU-h.**
The estimate above, 24.9 GPU-h ($22.20), leaves 8.8 GPU-h of the target for reruns, the
learning-rate checks and estimation error. The planning rates are low-confidence, and the
5-minute rates are a pessimistic extrapolation from CPU env ratios, so the reserve is not slack.

**Order and cut rules.** Run in priority order: XL-2 needs XL-1's encoders, and XL-3 needs XL-2's
policies. After XL-0, if the rerun estimate exceeds 33.7 GPU-h, cut in this order until it fits, and
record each cut as an amendment with date and reason:

1. XL-5's 10M-hour extension;
2. XL-4's 5-minute cell for preset s;
3. XL-1's extra seeds on the diagonal;
4. XL-5 entirely (reported as not run);
5. XL-4's preset-l cells.

No experiment starts if the spend so far plus its estimate exceeds 33.7 GPU-h by more than 20 %,
unless an amendment records why. Spending beyond 33.7 GPU-h is for reruns of failed jobs only. Stop at
the ceiling.

## What this plan cannot do

- Support any claim in the paper (see the status line). In particular, no superiority, equivalence or
  significance follows from these runs.
- Calibrate the simulator: every non-M2 parameter is illustrative (`docs/decisions/XL.md`), so absolute
  performance levels on the simulator say nothing about any market. Comparisons between arms on
  the same paths are the informative part.
- Replace M1: M1's confirmatory comparison runs under its own frozen protocol and budget.

## Amendments

Each amendment: date, what changed, why, and whether any outcome had been seen.

**2026-12-21: XL becomes the exploration phase of the HRL search (`docs/hrl-search.md`).**

- *What changed.* On the author's decisions of 2026-12-21, this plan is now the first part of the
  exploration phase of the HRL search, a programme that iterates on development data and counts
  only a candidate that passes a confirmation rule fixed before, on data no exploration run has
  touched.
- *What did not change.* Experiments, arms, metrics, analysis, budget ($60 ceiling, 33.7 GPU-h
  target), order and cut rules are as written above. The status line stays true: **no claim in the
  paper may rest on any result of this plan.** An XL result can only motivate a candidate. That
  candidate is then retrained and tested on the reserved `confirm` stream and seeds
  (`experiments/xl/xl/confirm.py`) or on 2026-H2, under `docs/hrl-search.md`.
- *New obligations.* XL's runs are entered in the programme's ledger
  (`results/hrl-search/ledger.jsonl`, failed and abandoned runs included). Their GPU spend counts
  against the programme's 1,000 USD. XL never uses the `confirm` key stream or training seeds of
  1,000,000 and above: `split_key`, `campaign.fit` and the evaluation functions refuse them.
- *Outcomes seen.* None. No XL outcome had been seen by the author of this amendment. An XL-0
  throughput pilot may be running; its output was not looked at.

**2026-12-21: XL-0 measured; budget from the measured rates; XL-3 (c) deferred; launch.**

- *XL-0.* Run on one RTX 4090 on 2026-12-21, commit `679b3fe`: `results/xl/xl0-2026-12-21/`
  (17.7 minutes of job). Billed for the pilot: 0.99 GPU-h. A first pod was still installing packages
  at 0.3 MB/s after 40 minutes and was terminated before the job started (0.67 GPU-h); the second
  ran the pilot (0.33 GPU-h).
- *Measured rates* (one program of 128 environments, one seed, one PPO update timed, compilation
  excluded; update plus market pass):
  - hourly cells: 75k to 124k ticks/s (`hrl2` m 79k, `flat` m 110k);
  - 5-minute cells: 11.1k to 12.5k ticks/s for every arm and preset. They are latency-bound, as
    the sizing assumed (planning: 9.7k);
  - ELTRA training: 212k samples/s (64/24), 56.8k (128/72), 15.0k (256/168). The planning ceiling
    for 256/168 (2.29k) was 6.6 times too low;
  - peak GPU memory: 10.5 GB (`flat`, preset l, 5-minute), so one seed per 24 GB GPU fits.
- *Estimate from the measured rates* (`experiments/xl/tools/xl_sizing.py --gpu`, output
  `tools/xl_sizing_gpu.txt`): XL-1 4.00, XL-2 1.18, XL-3 1.46, XL-4lr 1.00, XL-4 6.14, XL-5 1.51,
  XL-5ext 1.73 GPU-h. Total 17.0 GPU-h, 18.0 with the pilot ($16.0), against the target of 33.7.
  **No cut rule is applied.** The approved per-experiment estimates are
  `experiments/xl/tools/xl_sizing_gpu_budget.json`, passed with `--budget`. The table of "Compute
  and priority" above is superseded by these numbers.
- *Limits of the measurement.* One update per cell was timed (under a second to a few seconds),
  without evaluation, cache I/O or the waits between shards, so billed GPU-hours will be higher
  than the estimate. Seeds per GPU was not measured (XL-0 has no such option): the campaign runs
  one seed per GPU, as the script was written. While compiling the `flat` s/5-minute benchmark XLA
  logged `INTERNAL: RET_CHECK failure (thunk_emitter.cc:2063)` several times; the run continued and
  produced a rate. The cause was not investigated.
- *XL-3 (c) deferred.* The replay still reads the whole panel, 2026-H2 included, into host memory
  before it cuts (`docs/autoresearch-review-1.md`, finding 2; `docs/hrl-search.md` §8.3 item 9).
  The campaign runs with `--no-real`. XL-3 (c) runs after the date cut at the disk read exists, on
  the development-only copy of the panel.
- *Launch.* One pod with five RTX 4090, one process per GPU (`experiments/xl/tools/run_shards.sh`),
  started with `tools/runpod_job.py`, pod timeout 8 hours (at most 40 GPU-h, $35.6; the script's own
  gate is 40.4 GPU-h):

      python tools/runpod_job.py --name xl --ref <commit on v2> --gpu-count 5 --disk-gb 150 \
          --max-minutes 480 --fetch results/xl/xl-2026-12-21 --exclude cache --out <local dir> \
          --cmd 'bash experiments/xl/tools/run_shards.sh 5 results/xl/xl-2026-12-21 run_xl.py \
                 --experiment all --scale full --no-real --budget tools/xl_sizing_gpu_budget.json'

  `--experiment all` repeats XL-0 across the five shards before XL-1. On a pod the code is a
  tarball without `.git`, so `run_xl.py` now records the commit the launcher passes
  (`SOURCE_COMMIT`); no other experiment code changed.
- *Outcomes seen.* XL-0's rates only. No outcome of XL-1 to XL-5 exists.

**2026-12-21, later the same day: the campaign runs on three GPUs, not five.**

- *What changed.* RunPod offered no pod with more than three RTX 4090 (the launcher waited four
  minutes for five and was stopped). The campaign was started at 11:57 UTC on one pod with three,
  from commit `889dd88`, with the same command and `run_shards.sh 3`: seeds are assigned by
  `seed mod 3`, so two shards train two seeds each and one trains one. The pod timeout is 12 hours
  instead of 8 (at most 36 GPU-h, $32.0, still inside the script's gate of 40.4 GPU-h).
- *Why.* Several one-GPU pods cannot share the output directory and the cache that the shards
  coordinate through.
- *Billed before the campaign started:* 0.12 GPU-h on a first three-GPU pod, where the start script
  failed without a message (the launcher now retries the installation of `uv` and reports why a
  start failed).
- *Outcomes seen.* None of XL-1 to XL-5. The repeated XL-0 inside the campaign gave rates within a
  few percent of the pilot's.

**2026-12-21, evening: the campaign as run.**

- *Run.* One pod with three RTX 4090, commit `889dd88`, from 11:57 to 15:47 UTC: XL-0 (repeated
  across the shards), XL-1, XL-2, XL-3 (a) and (b), XL-4lr, XL-4, XL-5 and XL-5ext, every unit
  completed, exit status 0. No cut rule was applied. Outputs: `results/xl/xl-2026-12-21/` (one
  directory per experiment: summary, configuration, manifest, logs); the raw files (fits,
  per-episode evaluations) are in the GitHub release `xl-2026-12-21`, with checksums in
  `results/xl/xl-2026-12-21/raw-SHA256SUMS`.
- *Billed.* 11.58 GPU-h for the campaign's pod (10.31 USD), against 17.0 GPU-h estimated from
  XL-0's rates; with the pilot, the rejected pod and the failed start, 12.7 GPU-h and 11.30 USD in
  all, against the target of 33.7 GPU-h. The script's own counter gives 11.49 device-hours.
- *Not run with the campaign.* XL-3 (c), the simulator-trained policies on the real-data replay
  (amendment of 2026-12-21 above).
- *XL-3 (c), run afterwards on CPU (added the same evening).* After the campaign, on one CPU
  host, nothing billed: `run_xl.py --experiment xl3c` (a standalone entry that reads the
  campaign's XL-1, XL-2 and XL-3 directories, rebuilt from the release, and trains nothing),
  from the development-only copy of the panel with `HRL_DEV_ONLY=1`, as this plan defines (c):
  XL-2's policies (less `hrl2_filter`, whose input needs the simulator's model) and XL-3 (b)'s,
  the non-RL baselines, item B's cost model, 54 episodes of 720 hours inside the nine folds'
  test blocks. Plan in `docs/hrl-search-cycles.md`, ledger run `xl3c-cpu-2026-12-21` (0 GPU-h),
  outputs `results/xl/xl3c-2026-12-21/`.
- *Status of the outcomes.* Exploratory, as this plan says. Written up in `docs/xl-results.md`
  (numbers from `checks/xl_results.py`, output `checks/xl_results.out`).
