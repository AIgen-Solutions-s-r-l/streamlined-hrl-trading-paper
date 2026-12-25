# Protocol: comparison of hierarchical and flat RL architectures (review item M1)

**Status: FROZEN on 2026-12-18 (Section 16).** Signed off by the author, Alessio Rocchi, with 20
seeds (amendment A5). Every change from here on is an amendment appended in Section 14, with date,
reason and the outcomes seen before it.

The constants below are the defaults in `experiments/m1/m1/config.py` and
`experiments/m1/run_campaign.py`. Changing one there without changing it here (or vice versa) is a
protocol deviation. Design rationale: `docs/decisions/M1.md`.

## 1. Question and hypotheses

v1 proposes ELTRA + a two-level hierarchy (SPA, EOA) and attributes benefits to removing a tactical
level, but trained no agent. This experiment trains and compares the architectures on the
simulator v1 used.

Confirmatory hypotheses (one family, Section 8), all on the primary endpoint:

| # | Comparison | Kind | Claim if supported |
|---|---|---|---|
| H1 | `hrl2` vs `flat` | superiority (two-sided) | the two-level hierarchy differs from (is better than) one flat policy with the same budget |
| H2 | `hrl2` vs `hrl3` | non-inferiority, margin $\delta$ | removing the tactical level does not cost more than $\delta$ |
| H3 | `hrl2` vs `hrl2_no_eltra` | superiority (two-sided) | ELTRA's outputs help the hierarchy relative to raw features |
| H4 | `hrl2` vs `hrl2_no_skb` | superiority (two-sided) | the EOA's access to the knowledge base matters |
| H5 | `hrl2` vs `buy_and_hold` | superiority (two-sided) | the hierarchy differs from holding the asset |

Everything else is exploratory or secondary and labelled so: per-scenario results, secondary
endpoints, the other baselines, ELTRA diagnostics, and the cost-sensitivity campaigns (Section 8,
secondary analyses outside the Holm family). Mean exposure and turnover are reported next to every
hypothesis (Section 7); they are reporting, not endpoints. The v1 finding that Mean Reversion did
best is not a hypothesis here: it came from three dependent paths and is exploratory.

## 2. Data and scenarios

- **Synthetic only.** The JAX port of AlphaPulse `MarketDataSimulator` @ `7e29554d`
  (`experiments/m1/m1/simulator.py`), five latent regimes, hourly one-step transition matrix,
  uncompensated jumps, mean reversion (M2). Distributional equivalence with the original:
  `tests/test_simulator_equivalence.py`. Results say nothing about real markets (item B); a real-data
  study follows `docs/b-evaluation-plan.md` and is not part of this protocol.
- **v1's dynamics are kept on purpose** (author's decision 2): the jumps stay uncompensated and the
  mean-reversion term stays, so that the comparison is made in the setting v1 used. The
  mean-reversion term pulls the log price back towards its starting level, which **favours the
  mean-reversion rules** (`mean_reversion_z2`) and any learned policy that exploits the same pull;
  results, including any ranking of the rules, are read with this in mind and do not transfer to a
  simulator without it.
- **Scenarios** (equal weight): `base` (untransformed), and v1's `bull`, `bear`, `sideways`,
  `high_vol` (trend and target volatility of v1, scaled by the model's stationary volatility, not
  by each path's realized volatility).
- **Episode:** 720 hourly decisions (30 days), 96 bars of warm-up, start in cash with capital
  1,000,000 (author's decision 4; v1: 100,000). The simulator's unitless volume is read as currency
  notional per bar, so a full rebalance is about 0.6 of an hour's volume. No capital-sensitivity
  campaigns are run. Long-only, $L_{\max}=1$.
- **Costs:** half spread 5 bps, fee 10 bps, impact $1\cdot\sigma_t\sqrt{\text{participation}}$;
  decide at close $t$, fill at $\text{close}_t$ plus costs, mark at $\text{close}_{t+1}$.

## 3. Splits

Separate PRNG streams from campaign key 20261217 (`market.split_key`): ELTRA training, ELTRA
calibration, RL training, validation, test. Synthetic paths are i.i.d. across streams, so there is
no walk-forward. The **test split is frozen**: 1,024 episodes per scenario (5,120), generated from
the `test` stream in chunks of 512 episodes (`TEST_CHUNK`; changing it changes the test set),
identical for every method and seed. It is used once, after configuration
selection, for the selected configuration of each arm. Validation: 256 episodes per scenario
(1,280).

## 4. Methods

| Arm | Levels | Decision intervals | Inputs | Policies |
|---|---|---|---|---|
| `hrl2` (proposal) | ELTRA, SPA, EOA | 24 h, 1 h | SKB = ELTRA outputs, for both agents | SPA GRU, EOA GRU |
| `hrl3` | ELTRA, SPA, TAA, EOA | 24 h, 4 h, 1 h | SKB for all | SPA, TAA, EOA GRU |
| `flat` | one policy | 1 h | 50 raw features | GRU |
| `hrl2_no_eltra` | SPA, EOA | 24 h, 1 h | SKB = 50 raw features | as `hrl2` |
| `hrl2_no_skb` | ELTRA, SPA, EOA | 24 h, 1 h | SKB for the SPA only; the EOA sees its directive and the market | as `hrl2` |
| v1 rules | - | 1 h | closes | `buy_and_hold`, `ma_5_20`, `ma_10_50`, `mean_reversion_z2`, `momentum_12h`, `random` |
| `cash` | - | - | - | never trades |

- **Policies.** Every learned policy is a recurrent actor-critic with a GRU of 64 units (author's
  decision 6, PR #30): SPA, TAA, EOA and the flat agent. The EOA's hidden state is reset to zero
  at the start of each 720-hour episode and carried across parent orders; PPO's task boundary is
  still the parent order.
- **Decision intervals** (author's decision 5): SPA every 24 h; in `hrl3` the tactical agent (TAA)
  every 4 h chooses a target position inside the band set by the SPA (band centre and
  half-width) and issues the parent order; EOA every hour.
- **SKB ablation** (author's decision 3): `hrl2_no_skb` removes only the EOA's direct access to the
  shared knowledge base. The SPA still reads it, so ELTRA still reaches the system through the SPA.
- **ELTRA** has a five-class regime head (author's decision 1; the simulator's five states, as in
  M2): 80,136 parameters.
- Every other choice the paper leaves unspecified (reward weights $\lambda_{risk}=0.1$,
  $\lambda_{dd}=0.01$, $\lambda_{speed}=10^{-4}$, $\lambda_{fees}=1$, $\lambda_{impact}=0$; feature
  set; cost model; PPO hyper-parameters; network sizes) is accepted as implemented (author's
  decision 6).

Specification of each level, rewards and deviations from the paper: `docs/decisions/M1.md`.
Parameter counts and compute per method are reported (Section 9).

## 5. Training and tuning budget

- Every learned arm: the same number of hourly env-steps per run (20,000,000), 128 parallel
  environments (217 PPO iterations of one 720-hour episode per environment), PPO with identical fixed hyper-parameters (`PPOConfig`), and the same tuning grid:
  learning rate in {1e-4, 3e-4, 1e-3} (3 configurations). No other tuning, no early stopping on
  any split.
- ELTRA: one per seed, fixed architecture and budget (20,000 + 5,000 steps, batch 512), not
  tuned; shared by the ELTRA-using arms of the same seed.
- **Selection:** for each arm, the configuration with the highest mean validation primary endpoint
  over seeds (a non-finite outcome counts as -100%, as in Section 12). Ties: the smaller learning
  rate. Only the selected configuration is evaluated on test.
  Rule baselines are not tuned (v1 parameters).

## 6. Seeds and pairing

- **20 seeds** (0-19) per learned arm: set by the author at sign-off (amendment A5), above the
  protocol's minimum of 10, which already binds after the repeated pilot (Section 10, A3).
- Seed $s$ gives every arm the same ELTRA, the same RL-training market stream and the same
  initialization key; every method and seed is evaluated on the same test episodes. The random
  baseline draws its trades from a per-seed key.

## 7. Endpoints

- **Primary:** net return over the 30-day episode after all costs, $V_{720}/V_0-1$, averaged over
  the 5,120 test episodes (equal weight per scenario) for each seed. Higher is better.
- **Secondary** (reported for every method, no confirmatory test): episode CVaR$_{0.95}$ of the loss
  $-$net return across test episodes and hourly CVaR$_{0.95}$ of hourly losses within an episode
  (both Rockafellar-Uryasev, loss convention, level 0.95, item C); maximum drawdown; turnover
  (traded notional / mean value); implementation shortfall in bps of $V_0$ against the price at
  the decision of the order-issuing level, and its spread, impact and fee components; decision
  latency per level (p50/p95/p99, batch 1, on the campaign hardware); training and inference
  cost (wall-clock, device-seconds, analytic FLOPs); coordination overhead (parent orders per day,
  policy decisions per day, mean $|w-w^{target}|$, latency added by non-execution levels).
  Definitions: `experiments/m1/m1/metrics.py`.
- **Reported next to every hypothesis** (reporting only; no test, no change to hypotheses,
  endpoints, margins or the Holm family): the mean exposure (mean portfolio weight over hours and
  test episodes) and the turnover of both arms, mean over seeds with the range over seeds. Reason:
  near-cash policies can be non-inferior (H2) or indistinguishable without the result meaning
  much; the reader must see how much either arm traded. `run_campaign.py` writes them next to each
  comparison in `analysis.json` (`exposure`) and `summary.md`.

## 8. Statistical analysis

- **Unit:** the seed. For each method and seed the endpoint is the mean over test episodes; methods
  are compared by per-seed differences (paired). Hours are never observations; episodes within a
  seed are not independent replicates of training.
- **Tests:** H1, H3-H5: two-sided paired $t$-test on the 10 per-seed differences. H2: one-sided
  paired $t$-test of $H_0:\mu_{hrl2}-\mu_{hrl3}\le-\delta$. Family H1-H5, **Holm** at familywise
  $\alpha=0.05$ (the H2 p-value is one-sided).
- **Intervals:** 95% $t$-interval over seeds; as a sensitivity analysis, a percentile bootstrap that
  resamples seeds and test episodes (within scenarios, keeping equal scenario weights)
  independently (crossed design: both are random), 2,000 replicates. No block bootstrap is needed: the unit is a whole episode or seed, never an hour.
- **Minimum relevant effect:** 0.5 percentage points of 30-day net return (about 6% a year,
  simple). Motivation: under the cost model, one full round trip of the portfolio costs 0.35-0.48
  pp (mean 0.41) when each leg is split over 24 hours and 0.54-1.19 pp (mean 0.81) when each leg is
  executed at once, depending on the scenario (`experiments/m1/tools/round_trip_cost.py`, output
  in `round_trip_cost.txt`). A difference smaller than about one carefully executed rebalance per
  month is not considered relevant.
- **Non-inferiority margin (H2):** $\delta=0.25$ percentage points of 30-day net return, half the
  minimum relevant effect and less than what splitting a single round trip saves over executing it
  at once (mean 0.41 pp), fixed now, before any outcome. It is a judgement: a two-level system that
  loses less than this relative to three levels is considered not worse. It may be changed only
  before the freeze.
- Per-scenario results, per-seed tables and effect sizes are published for every method.
- **Cost sensitivity (secondary, outside the Holm family; author's decision 8).** Two further
  complete campaigns, identical to the primary one except that every cost component (half
  spread, impact, fee) is multiplied by 0.5 and by 2:
  `run_campaign.py --scale full --seeds 20 --cost-scale 0.5` and `--cost-scale 2.0`. Same seeds (0-19), keys,
  splits, scenarios, budget and tuning grid; each campaign trains its own agents (the policies
  learn under the scaled costs), selects its configuration on its own validation results by the
  rule of Section 5, and evaluates the selected configurations and the rules once on the same
  frozen test split. For each, the same five comparisons are reported with the same statistics
  (mean paired difference, 95% $t$-interval over seeds, the crossed bootstrap, exposure and
  turnover) next to the primary results; their p-values are unadjusted, labelled descriptive and
  never enter the Holm family of H1-H5 or any claim of Section 11. Where a cost-sensitivity result
  differs in sign or in practical relevance from the primary one, the paper says so. The primary
  analysis is the campaign at cost scale 1.

## 9. Compute and capacity reporting

For each method: policy parameters per level, ELTRA parameters (80,136) if used, env-steps,
updates, analytic training FLOPs, wall-clock and device-seconds per run, decision latency per level
on the campaign hardware, and the tuning budget. Budgets are equal across learned arms in
env-steps and configurations, not in FLOPs or parameters; differences in parameters and FLOPs are
reported, not equalized.

## 10. Power (done before the freeze)

The between-seed standard deviation of the paired differences is unknown. Before the freeze, a
**pilot on the validation split only** (full-scale training, 3-5 seeds, no test evaluation)
estimates it; a simulation of the paired $t$-test with Holm then gives the number of seeds needed
for 80% power at the minimum relevant effect (and at $\delta$ for H2). If the budget does not allow
that many seeds, the protocol says so and every non-significant result is reported as inconclusive.
The smoke run is not a pilot.

Done twice: with the feed-forward EOA (amendment A2, `checks/m1_power.out`) and, after the EOA was
made recurrent, with the code to be frozen (amendment A3, `checks/m1_power_eoa_gru.out`). Both
give power above 0.99 from 5 seeds, so the minimum of 10 seeds binds. The pilot SDs describe
near-cash policies; with 10 seeds, 80% power holds for between-seed SDs up to 0.375 pp
(superiority) and 0.211 pp (H2) at Bonferroni $\alpha/5$, about 4 and 3.5 times the largest upper
80% bounds seen (0.097 pp for H1, 0.060 pp for H2).

## 11. Decision rules

- **Superiority** (H1, H3-H5): claimed only if the Holm-adjusted p-value is < 0.05. A difference is
  called practically relevant only if, in addition, the point estimate is at least the minimum
  relevant effect. Direction is read from the sign; a significant negative difference is reported
  as such.
- **Non-inferiority** (H2): claimed only if the Holm-adjusted one-sided test rejects
  $\mu_{hrl2}-\mu_{hrl3}\le-\delta$. A non-significant difference is **never** read as
  equivalence or non-inferiority.
- **Outcome for the paper** (M1 acceptance criteria): if H1 is not supported, the paper does not
  claim that the hierarchy improves on a flat agent; if H2 is not supported, it does not claim that
  the tactical level can be removed without loss. If the HRL agents fail to learn (validation
  primary endpoint not above `cash`), title, abstract and conclusions present the work as an
  architectural proposal and a preliminary study, as the review requires. All outcomes, including
  negative ones, are published.

## 12. Runs, failures and exclusions

- No run is excluded. A run whose training produces non-finite parameters is kept and evaluated
  as it is; if evaluation is impossible, its primary endpoint is set to -100% (total loss) for the
  confirmatory analysis, and a sensitivity analysis without it is reported.
- Failed campaign jobs (infrastructure) are rerun with the same seeds and code; the log keeps
  both attempts. GPU training is not bitwise reproducible (amendment A3): a rerun is a fresh
  draw of the same seed's training, not a copy, so a job is rerun only when it produced no
  output or did not finish, never because of its outcome.
- Raw per-episode outputs, logs, configuration, commit and device information are kept
  (`run_campaign.py` output directory).

## 13. Questions resolved before the freeze

All eight were decided by the author on 2026-12-17 and are applied in the sections named
(amendment A4).

1. **ELTRA's regime head: five classes** (as M2 and the simulator), 80,136 parameters (Sections 4
   and 9). The paper's Sec. 6.2.1 now gives five classes and 80,136 (`docs/errata.md`).
2. **Simulator dynamics: v1's** (uncompensated jumps, mean reversion), so that the comparison is
   with v1's setting; mean reversion favours the mean-reversion rules, stated in Section 2.
3. **SKB ablation: `hrl2_no_skb` removes only the EOA's direct access to the SKB** (Section 4).
4. **Capital 1,000,000, simulator volume read as notional** (Section 2). No capital-sensitivity
   campaigns.
5. **Decision intervals 24 h (SPA) / 4 h (tactical, a position inside the SPA's band) / 1 h (EOA)**
   (Section 4).
6. **The choices the paper leaves unspecified are accepted as implemented, except that the EOA is
   recurrent** (GRU like the other agents, state reset at episode start; PR #30) (Section 4).
7. **Number of seeds from the repeated pilot: 10** (Sections 6 and 10, amendment A3).
8. **Cost sensitivity: runs at 0.5x and 2x costs**, secondary analyses reported next to the
   primary, outside the Holm family (Section 8; `run_campaign.py --cost-scale`).

## 14. Amendments

The protocol is not yet frozen; these entries are dated so that what was seen before the freeze
is on record.

**A1, 2026-12-17: test split evaluated by a timing run; outputs deleted unread.** A timing run of
`run_campaign.py --scale full --seeds 1 --arms hrl2,flat` on one RTX 4090 (code `8468893`,
`results/m1/pilot-val-2026-12-17/partial-timing-only/`) ran all phases and so evaluated seed 0's
selected `hrl2` and `flat` and the rule baselines on the frozen test split, by mistake. Its test
outputs (summary, per-seed, analysis, raw test file, selection, accounting) were deleted unread;
only its configuration, log (no outcomes) and throughput are kept. Nothing from it informs any
decision; its timings (which contain no outcome) are used only for compute sizing. Outcomes seen:
none. The test split is otherwise untouched and stays frozen as defined in Section 3.

**A2, 2026-12-17: validation pilot (Section 10) and seed count.** Phase A of `--scale full`
(training and validation only, no test evaluation) for seeds 0-4, all five learned arms, on RTX
4090 GPUs (code `8468893`; outputs `results/m1/pilot-val-2026-12-17/`; analysis
`checks/m1_power.py`, output `checks/m1_power.out`; details `docs/decisions/M1.md`). Outcomes
seen (validation only): no run failed; the learned arms converged to near-cash policies (selected
configurations: hrl2 +0.004, hrl3 +0.008, hrl2_no_skb +0.007, flat -0.023, hrl2_no_eltra -0.025 pp
of 30-day net return; `cash` 0; buy-and-hold -0.105); between-seed SDs of the paired differences
H1-H5 of 0.010-0.052 pp (upper 80% bounds 0.019-0.101). Simulated power of the Section 8 analysis
at the minimum relevant effect (and at $\delta$ for H2) exceeds 0.99 from 5 seeds on, so the
minimum of Section 6 binds: **10 seeds** (0-9). With 10 seeds, 80% power holds for between-seed
SDs up to 0.375 pp (superiority) and 0.211 pp (H2) at Bonferroni $\alpha/5$. Endpoints, margins,
hypotheses and the selection rule are unchanged. If the reward, scenarios or training budget
change before the freeze, the pilot is repeated, because its SDs describe these near-cash
policies.

**A3, 2026-12-17: recurrent EOA and repeated validation pilot.** By the author's decision 6 the
EOA is a GRU actor-critic like the other agents, its state reset at the start of each episode
(PR #30, merged as `c7a3a2b`; `docs/decisions/M1.md`, "Recurrent execution agent"). Because the
EOA is part of four of the five learned arms and of every hypothesis, the pilot of A2 no longer
described the code, and it was repeated: phase A of `--scale full` (training and validation only,
**no test evaluation**) for seeds 0-4, all five learned arms, one RTX 4090 per seed, code
`c7a3a2b` (the training, environment and evaluation code in `experiments/m1/m1/` is identical
in the freeze candidate; `run_campaign.py` differs only by the additions of A4: `--cost-scale`
with default 1.0, separately runnable phases, exposure and turnover in the reports); outputs
`results/m1/pilot-val-eoa-gru-2026-12-17/`, analysis `checks/m1_power.py`, output
`checks/m1_power_eoa_gru.out`. Seeds 0, 2, 3 and 4 ran as one batch of pods (18.1-18.8 minutes
each). **Seed 1's first pod timed out with no output**: no arm had finished after 35 minutes, the
command's `timeout` ended it (exit 124) and nothing was written; seed 1 was rerun alone on a fresh
pod with the same commit (18.7 minutes), and only that attempt exists. The rules and `cash` were
evaluated on the same validation episodes on CPU (`baselines_val.json`, identical to A2's). Outcomes
seen (validation only, pp of 30-day net return, selected configurations): hrl2 +0.007, hrl3
+0.012, hrl2_no_skb +0.004, flat -0.023, hrl2_no_eltra -0.024; `cash` 0; buy-and-hold -0.105.
No learned arm is distinguishable from `cash` (every 95% $t$-interval over seeds contains 0), so
by the reading of Section 11 the hierarchies again did not learn to beat cash; mean exposure of
the selected configurations 0.014-0.105 (flat 0.200: one seed near fully invested, the others
near cash), turnover 0.17-0.29 per episode. No run failed (75 of 75 finite). Between-seed SDs of
the paired differences H1-H5: 0.007-0.050 pp (upper 80% bounds 0.013-0.097); simulated power at
the minimum relevant effect (and at $\delta$ for H2) exceeds 0.99 from 5 seeds on, so the minimum
of 10 seeds binds (author's decision 7). Also seen: the GPU runs are not bitwise reproducible.
`flat` and ELTRA have the same code and keys in A2 and A3, yet their parameters and training
curves differ from the first PPO updates on; their summary statistics agree (e.g. `flat`
selected configuration -0.023 pp in both). Section 12 states the consequence for reruns.
Endpoints, margins, hypotheses and the selection rule are unchanged.

**A4, 2026-12-17: the author's decisions on Section 13, and a reporting addition.** The eight
questions of Section 13 were decided as listed there and are applied in Sections 2, 4, 6, 8 and
13: five-class ELTRA head (80,136 parameters; the paper sentence is corrected); v1's simulator
dynamics, with the statement that mean reversion favours the mean-reversion rules; `hrl2_no_skb`
removes only the EOA's SKB access; capital 1,000,000 with volume as notional; intervals 24/4/1 h
with the tactical level choosing a position inside the SPA's band; the implemented choices
accepted, with a recurrent EOA (A3); 10 seeds (A3); cost sensitivity at 0.5x and 2x costs as two
further campaigns, secondary and outside the Holm family (Section 8), run with the new option
`run_campaign.py --cost-scale` (default 1.0; it scales every cost component; tested in
`experiments/m1/tests/test_cost_scale.py`). Reporting addition (pilot PR #27, suggestion 2): mean
exposure and turnover of both arms are reported next to every hypothesis, H2 in particular
(Section 7); this changes no hypothesis, endpoint, margin or the Holm family. Outcomes seen
before this amendment: the validation outcomes of A2 and A3 only; the test split is untouched
apart from A1, whose outputs were deleted unread.

**A5, 2026-12-18: 20 seeds, set at sign-off.** When signing the freeze, the author chose 20 seeds
(0-19) instead of 10 for the primary and both cost-sensitivity campaigns, to tolerate a
between-seed SD larger than the pilot's if the campaign policies trade more (with 20 seeds, 80%
power holds at α/5 for SDs up to 0.596 pp for superiority and 0.327 pp for H2, `checks/m1_power.out`).
Every campaign step passes `--seeds 20`; the code under `experiments/m1/m1/` is unchanged. Outcomes
seen before this amendment: the validation outcomes of A2 and A3 only; the test split is untouched
apart from A1, whose outputs were deleted unread.

**A6, 2026-12-18: infrastructure incidents of the three campaigns; no change to any frozen
element.** The primary campaign and the 0.5x and 2x cost campaigns ran on 2026-12-18 from tag
`m1-protocol-frozen`, 20 seeds each, with one retained test output per seed. This amendment records how they
ran, after the fact. It changes none of the code under `experiments/m1/`, the constants, seeds,
splits, scenarios, hypotheses, endpoints, margins, the Holm family, the selection rule or the
analysis. Results: `docs/m1-results.md`.

1. *GPU cap.* The RunPod account allows at most 16 concurrent GPUs. A deployment beyond the cap
   fails with `GPU_CONCURRENCY_EXCEEDED`. The campaign scripts run at most 15 pods at a time
   (`P=15`), not the 20 per phase planned in Section 16. The launcher was changed to wait for a
   free slot (item 4).
2. *Reruns of jobs with no output.*
   - Phase B: under Section 12, a seed whose test job produced no `test_shard<s>.pkl` was
     relaunched with the same seed, code and selection, up to three attempts.
   - Phase A: the scripts (`runA`) also relaunch a seed whose training outputs are missing, up to
     three attempts. Such a rerun is a fresh training draw (A3), allowed by Section 12 only
     because the earlier attempt left no output.
   - Exactly one set of training outputs and one test output per seed exist in the release. The
     number of reruns in either phase and their causes are **not known**, because the launch logs
     were not kept (item 6).
3. *Packed seeds in the cost campaigns.* Phase A of the 0.5x and 2x campaigns ran three seeds
   concurrently on one GPU (`tools/campaign_packed.sh`, `K=3`), with seeds 18 and 19 on the last
   pod. Each seed was a separate process with the frozen command and its own outputs, and
   `XLA_PYTHON_CLIENT_PREALLOCATE=false` was set so that three processes fit in GPU memory. The
   primary campaign ran one seed per pod (`tools/campaign.sh`). The throughput files confirm both:
   per-seed training wall-clock is about 3 times the primary's in the cost campaigns, and about 2
   times for seeds 18-19. Code and keys are unchanged, but GPU training is not bitwise
   reproducible (A3). Training wall-clock and device-seconds of the cost campaigns therefore do
   not measure per-run cost and are not reported as such. Phases B and merge were not packed.
4. *Launcher change outside the frozen code.* `tools/runpod_run.py` (not part of
   `experiments/m1/`) was changed during the campaign to wait up to 90 minutes for a free GPU
   slot. It still deploys a `git archive` of the frozen tag. The change and both campaign scripts
   are committed with the results.
5. *Tag object id in `config.json`.* The launcher resolves `--ref m1-protocol-frozen` with
   `git rev-parse`. For an annotated tag this gives the tag object (`325a846`), not the commit
   (`a171847`). In a `git archive` `git_info()` finds no repository, so it recorded `SOURCE_COMMIT`,
   and `config.json` gave the tag object id as `commit`. Both ids name the same tree.
6. *Records not preserved.* The campaign's merge outputs (`selection.json`, `per_seed.json`,
   `analysis.json`, `accounting.json`, `summary.md`, `config.json`), the launch logs and the
   campaign record `results/m1/CAMPAIGN-2026-12-18.md` were never committed. Only the launcher
   and the scripts are on branch `data/m1-campaign`, and only `raw/` is in the release
   `m1-campaign-2026-12-18`. Section 12's requirement that the log keep every attempt is
   therefore not met.
   - A likely reason is that `results/.gitignore` ignored everything under `results/m1/` except
     the smoke runs and benchmarks. It now admits the campaigns' small result files.
   - The selection and merge outputs were recomputed from the release's raw files with the frozen
     `select_configs` and `merge_and_summarize` (`checks/m1_results.py`). Neither trains or
     evaluates anything, and both are deterministic.
   - The exception is the batch-1 latency per level (Sections 7, 9). It needs the campaign GPU,
     so it is reported as not available.

Outcomes seen before this amendment: all test outcomes of the three campaigns. That is why the
amendment is limited to records and changes nothing that could depend on an outcome.

**A7, 2026-12-18: correction of A6 items 2 and 6 (records and reruns); no change to any frozen
element.** A6 is left as written. Two of its statements were wrong, and this amendment replaces them.

1. *The records exist.* A6 item 6 said the merge outputs, `config.json`, the launch logs and the
   campaign record were never committed and that the selection and merge outputs were recomputed.
   The campaigns had written them; `results/.gitignore` kept them out of the first commit. They are
   on branch `data/m1-campaign` (commit `90d88e8`) and in `results/m1/` of v2:
   `m1-campaign-2026-12-18{,-cost0.5,-cost2}/` (without `raw/`, which is in the release),
   `results/m1/campaign-launch-logs/` and `results/m1/CAMPAIGN-2026-12-18.md`. Compared with the
   recomputation of A6, `analysis.json`, `per_seed.json`, `selection.json` and `throughput.json` are
   byte-identical; `accounting.json` differs only in the latency fields, and `summary.md` only in
   the `commit` and `devices` lines and the latency column (`docs/m1-results.md`, Provenance).
   `checks/m1_results.py` is kept as an independent recomputation and no longer writes over them.
2. *The exact reruns* (A6 item 2 said the numbers were not known). The launcher logs show them.
   - Phase A: **7 pods, 9 seeds**. Primary seeds 4, 6, 7, 8, 10, 11 (6 pods) and cost 0.5x seeds
     15, 16, 17 (one pod, three seeds packed). Each first attempt wrote no result and the second
     did. The record gives `timeout` (exit 124) as the end of each, after 50 minutes (primary) and
     100 minutes (0.5x). The cost 2x campaign had no phase-A rerun.
   - Phase B: **7 pods**. Primary seeds 1, 3, 5, 6; cost 2x seeds 0, 2; cost 0.5x seed 3. None of
     the first attempts wrote a test result (`timeout` after 30 minutes for primary seeds 1, 3, 5
     and cost 2x seeds 0, 2; for primary seed 6 no SSH after 600 s, so the command never ran; for
     cost 0.5x seed 3 `scp` failed and no file came back). The record says the test may have been
     partly evaluated in memory on the timed-out pods; nothing was written or seen.
   - The first primary attempt (20 pods requested, 16 allowed) completed phase A for seed 0 only;
     that is the phase-A result of seed 0 in the campaign. It had no test evaluation.
   - The counts are confirmed by the launcher logs; the causes (exit 124, ssh, scp) are in the record
     and not in any log kept.
3. *Cause: CUDA fell back to the CPU.* Where a record exists (cost 0.5x seeds 15-17), `cuInit(0)`
   failed with `CUDA_ERROR_UNKNOWN` and JAX ran on the CPU, so the job could not finish within its
   timeout. For the other timeouts no program output was kept, so the same cause is likely but not
   shown. `tools/runpod_run.py` now checks on each pod, before the command, that `cuInit(0)` returns
   0, and terminates and replaces a pod where it does not (at most 3 pods per shard,
   `--cuda-attempts`). This is a launcher change, outside the frozen code, and does not affect the
   results already obtained.
4. *Section 12, stated plainly.* It is met in part.
   - Met: every rerun was of a job that wrote no result (or, for phase A of 0.5x seeds 15-17, did
     not finish); none was rerun because of its outcome. No outcome of a failed attempt was seen;
     no failed attempt wrote a test result, and in phase A the test split is not evaluated. The
     launcher logs keep every attempt and its outcome (`no-output`, then `ok`). Exactly one set of
     training outputs and one test output per seed exist.
   - Not met to the letter: (a) the failed attempts' own logs and outputs were not kept, so "the log
     keeps both attempts" holds for the launcher's record of them only; (b) in 0.5x seeds 15-17 the
     first attempt was **not without output**: the ELTRA encoders had been written before the
     timeout, and only the policies were missing. They were discarded and the seeds rerun from the
     start, ELTRA included. This is a rerun of a job that "did not finish", which Section 12
     allows, but not of one that "produced no output". The record says the encoders were discarded;
     whether anyone looked at them is not recorded, and the discarded files are not kept, so the
     claim that the rerun did not depend on an outcome rests on the record alone.
   - Each phase-A rerun is a fresh training draw (A3). Nine of 60 phase-A seed-campaigns (20
     seeds x 3 campaigns) are such draws.

Outcomes seen before this amendment: all test outcomes of the three campaigns. This amendment
changes records and a launcher only.

**A8, 2026-12-18: the failed attempts' logs exist; correction of A7 items 2-4 (causes and
records); no change to any frozen element.** A6 and A7 are left as written. A7 said that the failed
attempts' own logs were not kept and that the causes of their failures were in the incident record
and in no log. The logs of the 14 failed rerun pods (7 in phase A, 7 in phase B) had been kept on
the launching machine. They are on branch `data/m1-campaign` (commits `5ac07f5`, `660c9cd`) and in
`results/m1/campaign-launch-logs/failed-attempts/` of v2: for each pod the launcher output
(`*.launcher.log`); what came back from the pod (`*.stdout.log`, 12 pods; none for primary phase-B
seed 6 and cost 0.5x phase-B seed 3); and, for the packed 0.5x pod of seeds 15-17, the per-seed
program logs (`*.seed15.log`, `*.seed16.log`, `*.seed17.log`). This amendment states what they
show and replaces the corresponding statements of A7 items 2, 3 and 4.

1. *How each attempt ended* (A7 item 2). Twelve pods print `command exit 124`, the exit status of
   `timeout` (limits set by `--max-minutes`: 50 for primary phase A in `tools/campaign.sh`, 100 for
   packed phase A in `tools/campaign_packed.sh`, 30 for phase B). Their launcher logs give the pod
   times: 50.3 min for each of the six primary phase-A pods, 100.9 min for 0.5x seeds 15-17, and
   35.3-36.6 min for the five phase-B timeouts (setup included). Primary phase-B seed 6:
   `FAILED TimeoutError: pod e8qx93tsx1sqjx has no ssh after 600s`. Cost 0.5x phase-B seed 3:
   `FAILED CalledProcessError` on the `scp` of `upload.tar` to the pod, which the launcher does
   before the command, so the command never ran on that pod. The record's "no file came back" is
   therefore imprecise: the transfer that failed was the upload, and no test was evaluated.
2. *Cause of the timeouts* (A7 item 3). In 9 of the 12 timed-out pods the logs show
   `operation cuInit(0) failed: CUDA_ERROR_UNKNOWN` followed by "Falling back to cpu.": in the
   stderr of the six primary phase-A pods (seeds 4, 6, 7, 8, 10, 11) and of cost 2x phase-B seeds 0
   and 2, and in the three per-seed logs of 0.5x seeds 15-17 (that pod's own stderr is empty). In
   every pod that returned output, `nvidia-smi` listed the RTX 4090 (first line of `stdout.log`).
   Where the logs give a rate, the jobs ran far slower than their successful reruns: ELTRA of 0.5x
   seeds 15-17 at 2,910-2,919 samples/s, against 69,508-70,535 in the second attempt
   (`results/m1/m1-campaign-2026-12-18-cost0.5/logs/stdout_a_shard1{5,6,7}.log`); in cost 2x phase
   B, single test arms took minutes (seed 0: `hrl3` 04:07:08 to 04:14:25), against 5-8 s per arm in
   the reruns. The six primary phase-A pods print no line before the timeout, so for them the
   fallback is shown but the speed is not. For primary phase-B seeds 1, 3 and 5 stderr is empty and
   no test arm finished within 30 minutes: the logs do not show the cause, and it is unknown.
3. *No outcome in the logs* (A7 items 2 and 4). On the timed-out cost 2x phase-B pods the test had
   been partly evaluated in memory: seed 0 logs `test hrl2: done`, `test hrl3: done`,
   `test flat: done`, and seed 2 the same plus `hrl2_no_eltra` and `hrl2_no_skb`. These lines carry
   no value. No test value appears in any failed-attempt log, and primary phase-B seeds 1, 3 and 5
   log no finished arm. This is consistent with A7's statement that no outcome of a failed attempt
   was seen.
4. *Section 12* (A7 item 4). Point (a) of A7 item 4 no longer holds for the logs: the failed
   attempts' logs are kept. Their outputs are not. Point (b) stands. The per-seed logs of 0.5x seeds
   15-17 show ELTRA training finished at 04:26 and no RL arm. They do not show that the encoder files
   were written: `run_campaign.py` saves them after the ELTRA validation diagnostics, so that part
   rests on the record. `failed-attempts/README.md` states that the encoders were not inspected and
   that the script reran the seeds automatically. `runA` in `tools/campaign_packed.sh` reruns a seed
   when its training files are missing, which is not an outcome. No log shows whether anyone looked
   at the discarded files.

Outcomes seen before this amendment: all test outcomes of the three campaigns (all M1 results were
already published in `docs/m1-results.md` and the paper). This amendment changes records only.

**A9, 2026-12-24: replication of the three campaigns on consistent price bars, a sensitivity
analysis decided after the outcomes; how it is read is fixed here, before any replication run.**
The frozen sections and A1 to A8 are left as written.

1. *What happened.* The external review of 2026-12-24 (point R1) found, after the three campaigns
   had been analysed and written up, that the bars of the four transformed scenarios (`bull`,
   `bear`, `sideways`, `high_vol`) are not valid price bars. The transform sets
   `open_t = close_{t-1}` but `high = close (1 + |r|/2)` and `low = close (1 - |r|/2)`, so the open
   lies outside `[low, high]` in every bar with a non-zero return, apart from float32 rounding:
   2,949,012 of the 2,949,120 decision bars of the frozen test paths in these scenarios
   (`checks/m1_bars.py`). The defect was inherited from v1's scenario transform and ported
   faithfully; no test checked the invariants of a bar.
   - *What it touches.* `high` and `low` enter 7 of the 50 features (indices 1, 2, 3 and 39 to 42),
     in four scenarios of five, in the three campaigns. These features are inputs of ELTRA, and
     so reach `hrl2`, `hrl3` and `hrl2_no_skb` through its outputs; `flat` and `hrl2_no_eltra` read
     them directly. Every learned arm is affected.
   - *What it does not touch.* Closes, volumes, regimes, costs, the base scenario, the rule
     baselines, `buy_and_hold` and `cash`, which use closes only (the open is not a feature).
2. *What is decided* (the author, 2026-12-24). The three campaigns (cost scale 1, 0.5 and 2) are
   replicated with `run_campaign.py --bars consistent`, which sets, in the transformed scenarios,
   `high = max(high, open, close)` and `low = min(low, open, close)` and changes nothing else.
   Everything else is as frozen: campaign seed 20261217, seeds 0-19, the same random streams and
   test paths (identical closes), arms, budgets, tuning grid and analysis. The selection rule of
   Section 5 is applied again, to the replica's own validation results. The code is the frozen code
   plus the option, the additive diagnostics of item 6 and the tests. It is commit
   `49dc92734c7d67ced2e1498c95d931338bb277cd` (git tree of `experiments/m1/`:
   `8b2ef8ae0654638ac9bf2fd0b89489a1d4c55ec0`); a replication run must use this tree.
   `git diff --stat m1-protocol-frozen 49dc927 -- experiments/m1`:

   ```
    experiments/m1/README.md                       |  43 ++++-
    experiments/m1/m1/config.py                    |  13 +-
    experiments/m1/m1/eltra.py                     |  45 ++++-
    experiments/m1/m1/market.py                    |  18 +-
    experiments/m1/m1/simulator.py                 |  16 +-
    experiments/m1/run_campaign.py                 |  98 +++++++++--
    experiments/m1/tests/test_bars.py              | 223 +++++++++++++++++++++++++
    experiments/m1/tests/test_cost_scale.py        |   2 +-
    experiments/m1/tests/test_eltra_by_scenario.py |  90 ++++++++++
    9 files changed, 515 insertions(+), 33 deletions(-)
   ```

   With the default `--bars v1`, a smoke-scale run of this code gives `per_seed.json`,
   `analysis.json` and `selection.json` byte-identical to those of the frozen code.
3. *Status of the two sets of results.* The original campaigns stay the preregistered confirmatory
   results. The replication is a sensitivity analysis decided after the original outcomes were
   known. It is reported next to the original whatever it shows, and it neither replaces nor
   rescues any original result: no claim of Section 11 is made, changed or withdrawn on the
   strength of a replica's p-value. **The test split, which Section 3 says is used once, is
   evaluated a second time**, by the replica's models, in each of the three campaigns.
4. *Integrity check of the replica, before anything is read.* The rule baselines and `cash` use
   closes only, so their per-episode test results must be identical to the original's: for each
   campaign, each of the seven methods (`buy_and_hold`, `ma_5_20`, `ma_10_50`,
   `mean_reversion_z2`, `momentum_12h`, `random`, `cash`), each seed and each metric, the arrays in
   `raw/test_shard*.pkl` are equal value by value, with no tolerance. (In the original primary
   campaign the five non-random rules and `cash` have identical per-episode results on all 20 pods,
   so this evaluation is repeatable on the campaign's hardware; `random` draws from a per-seed
   key.) The check reads only these methods. A replica in which any value differs is invalid: it is
   investigated, and the cause and the remedy are recorded in a further amendment, before any
   result of a learned arm is read. The check runs on the complete set of 20 seeds; a campaign with
   fewer is not read.
5. *How the replica is read.* Every quantity in (a) to (d) is computed on the **test split**, from
   `raw/test_shard*.pkl`, unrounded, for the selected configuration of each arm in each run (the
   selected learning rates of both are reported; if they differ, the comparison is still between
   the selected configurations). The endpoint of a seed is the mean net return of its 5,120 test
   episodes; the endpoint of an arm is the mean over the 20 seeds. Section 12's imputation is the
   one `run_campaign.py` applies, in both runs and in all of (a) to (d): an episode with a
   non-finite net return counts as -100% before the mean is taken, and a seed whose evaluation is
   impossible counts as -100% in every episode. The numbers without the imputed episodes are also
   reported, and they decide nothing.

   For each campaign and each of H1 to H5 the record gives the original and the replica estimate,
   both intervals of each ($t$ and bootstrap) and the Holm-adjusted p.

   The replica is called **materially different** from the original if at least one of these holds
   in the primary campaign (cost scale 1):
   - (a) the Holm decision at 0.05 (adjusted p < 0.05) changes, in either direction, for any of
     H1 to H5; for H2 it is the non-inferiority decision at the margin of 0.25 pp;
   - (b) the sign of the estimate changes for H2 or H5, the two hypotheses supported in the
     original;
   - (c) any learned arm has a positive mean net return on test over the 20 seeds, that is, beats
     `cash` (this is not the validation check of Section 11 on whether the agents learn);
   - (d) for any of the five learned arms, the per-seed paired difference (replica minus original)
     in 30-day net return on test is not shown to be inside ±0.25 pp by two one-sided tests at
     0.05 each, that is, the 90% $t$-interval of its mean over the 20 seeds (19 degrees of
     freedom) is not strictly inside (-0.25, +0.25) pp.

   Otherwise the paper says that the replica agrees with the original on (a) to (d), and nothing
   stronger. Under (d) an interval too wide to be inside the margin counts as materially different:
   the label then says that agreement was not shown, not that a difference was. The paper states
   which of (a) to (d) hold, with their numbers, in either case.

   The 0.5x and 2x campaigns are read with the same (a) to (d), each against its own original, and
   reported as sensitivity analyses; they do not enter the verdict above. For them the "Holm
   decision" is the one computed within the campaign (`p_holm` in its `analysis.json`). As in
   Section 8, it is descriptive and supports no claim.

   For every arm the per-seed paired differences in net return, mean exposure and turnover are
   tabulated, with the ELTRA diagnostics by scenario of both runs. The original's are computed from
   its released encoders on the same validation windows. These tables are descriptive and have no
   threshold; exposure and turnover are averaged over the finite episodes, with the number of the
   others.

   GPU training is not bitwise reproducible (A3), so the replica is also a fresh draw of every
   training run. A difference between the two runs therefore mixes the effect of the bars with that
   of retraining, and is not attributed to the bars alone.
6. *Additive diagnostics.* The campaign's ELTRA validation diagnostics pool the five scenarios. The
   same diagnostics are now also written within each scenario, on the same windows
   (`diag_by_scenario` in `raw/eltra*.pkl`, a table in `summary.md`). No existing key, value or
   random draw changes. On the original primary campaign's 20 encoders this code gives the numbers
   of `docs/review/2026-12-24-hrl-v2-oracle/risultati/r4_check.txt`.
7. *One change only.* The time scale of the advantage estimator, the parameter counts and every
   other matter raised by the review are not changed in this replica.
8. *Runs.* One replica per campaign, each in a new, empty output directory, with one GPU of the
   originals' kind (RTX 4090) per job and the phases run separately (`docs/m1-sizing.md`
   Section 4c). With `RUN=replica-a9-primary CS=1.0`, `RUN=replica-a9-cost0.5 CS=0.5` and
   `RUN=replica-a9-cost2 CS=2.0`, from `experiments/m1/`:

   ```bash
   R="uv run python run_campaign.py --scale full --seeds 20 --cost-scale $CS --bars consistent --out ../../results/m1/$RUN"
   $R --phase a --shard-seeds $s --shard-tag _shard$s   # one job per seed s = 0..19
   $R --phase select                                    # once, when phase A is complete for all 20 seeds
   $R --phase b --shard-seeds $s --shard-tag _shard$s   # one job per seed s = 0..19
   $R --phase merge                                     # once, after the integrity check of item 4
   ```

   Section 12's rule for reruns applies: only attempts that wrote no result are rerun, never
   because of an outcome. The unit is one seed in one phase.
   - *Result.* The complete set of the phase's files for that seed, retrieved from the machine that
     wrote it: in phase A `eltra`, the five `train_<arm>` and `throughput_a`, in phase B `test`.
     The first attempt with a complete set is final.
   - *No result.* An attempt that ends, for any cause, without a complete retrieved set, including
     a set lost in transfer, which nobody can have read. Whatever did come back is set aside unread,
     never resumed or mixed with another attempt's, and that seed's phase is rerun from the start
     with the same arguments. The logs and partial files of every attempt are kept, and the reruns
     are listed with their causes.
   - *Impossible run* (Section 12, -100%). Only if three attempts of the same seed and phase end
     with the same error raised by the program for the same arm, and not with a timeout, a lost
     machine, a failed transfer or a device error. The other arms of the seed are run without it
     (`--arms`). That arm and seed count as -100%, in the selection if the error is in phase A
     and in every test episode. `run_campaign.py` does not impute a missing arm, so a script
     committed with the outputs writes these values before selection and merge. Non-finite
     parameters do not raise an error: they are evaluated as they are.

   Estimated cost: 25 to 30 USD for the three campaigns. The basis is `docs/m1-sizing.md`
   Section 4b (17.38-18.56 USD of GPU time for 20 seeds and three campaigns, without start-up,
   transfer and merge) and the originals' bills of December 2026, about 20 USD
   according to the counter-review; the bills are not in this repository.

Outcomes seen before this amendment: all test outcomes of the three original campaigns, and the
review's and counter-review's analyses of them. No replication run has been made: the option has
been run at smoke scale on CPU only (not a result), and `checks/m1_bars.py` generates the test
paths without evaluating any policy on them.

**A10, 2026-12-25: the three replications of A9 as they ran, and their reading; no change to any
frozen element.** The frozen sections and A1 to A9 are left as written. This amendment is a record.
Sources: `results/m1/replica-a9-launch-logs/` (launch record), `results/m1/replica-a9-*/`,
`checks/m1_replica_a9.out` and `checks/m1_replica_a9_raw.out`.

1. *When and on what code.* A9 was merged into `v2` on 2026-12-24 at 23:00:43 UTC (merge commit `5ea9da0`). The three replications ran one
   after the other, each from phase A to the merge (`replica_all.log`, UTC):

   | Campaign | Run | Start | End |
   |---|---|---|---|
   | primary | `replica-a9-primary` | 2026-12-24 23:05:45 | 2026-12-25 00:58:27 |
   | cost 0.5x | `replica-a9-cost0.5` | 2026-12-25 00:58:27 | 2026-12-25 02:26:51 |
   | cost 2x | `replica-a9-cost2` | 2026-12-25 02:26:51 | 2026-12-25 04:14:31 |

   The code is the one A9 item 2 pins: commit `49dc92734c7d67ced2e1498c95d931338bb277cd`, git tree of `experiments/m1/`
   `8b2ef8ae0654638ac9bf2fd0b89489a1d4c55ec0`. The driver passed this commit to the launcher for every GPU job (`replica.sh`),
   and `config.json` of each run, written by its merge job, records it with source `git archive`. One RTX 4090 per job, at most 15 pods at a time, one seed per job in the three campaigns
   (the originals of the cost campaigns had packed three seeds per GPU in phase A: A6 item 3).
   Selection and the integrity check ran on the operator's CPU, from a local checkout whose commit the record does not
   state; both were recomputed from the released raw files at the pinned tree, with the same result
   (`checks/m1_replica_a9_raw.out`).
2. *Integrity check of A9 item 4.* Passed in each campaign, on the complete set of 20 seeds and before the
   merge: 1,680 arrays compared (7 methods x 20 seeds x 12 metrics), 0 different, in each of the three. Recomputed from the
   released raw files with the same result (`checks/m1_replica_a9_raw.out`).
3. *Attempts that wrote no result: 28*, all rerun with the same arguments. In every case the program had not
   started or no pod existed, so there was no outcome to see. No seed and phase needed more than three attempts.

   | Campaign, phase | Seeds | Attempt | Cause |
   |---|---|---|---|
   | primary, A | 4, 16 | 1 | time limit of 50 minutes (`exit 124`); the pod's output stops before the line that the GPU check prints, so the program had not started; why the pod hung is not known |
   | primary, B | 0-5, 7-14 | 1 | launcher: `git fetch` failed on the operator's machine (`cannot lock ref` in the 14 launcher logs, several launchers at once); no pod was created |
   | primary, B | 14 | 2 | the pod did not answer on ssh for 600 s; removed |
   | cost 0.5x, A | 5, 8 | 1 | CUDA did not initialise (`cuInit(0)` failed); stopped by the check of item 5 |
   | cost 0.5x, B | 12 | 1 | the same |
   | cost 0.5x, B | 1 | 1 | time limit of 30 minutes, as for primary A |
   | cost 2x, A | 2, 10, 12, 14 | 1 | CUDA did not initialise; stopped by the check of item 5 |
   | cost 2x, A | 4, 8, 19 | 1 | time limit of 50 minutes, as for primary A |

   No run was impossible in the sense of A9 item 8, and no value was imputed. The launcher's log of
   every attempt is kept, with the pod's output for the 13 attempts without a result that reached a command. The
   pods' output of the successful attempts is not in the repository; the program's own logs are.
4. *A launch stopped by the operator.* A first launch of the primary replica, at 23:01 UTC on 2026-12-24, was stopped after
   about three minutes because the command that launched it carried a ten-minute limit, which would
   have killed the driver. By the operator's record no pod had finished its set-up and no file was
   read. The pods were removed and the replica was launched again at 23:05 (`aborted-launch/`). It is
   not counted in the 28.
5. *One addition to the commands of A9 item 8.* In each job of phases A and B and of the merge, between the installation of the
   environment and `run_campaign.py`, the pod runs `jax.default_backend()` and the job ends there
   if the answer is not `gpu`. Without it, a pod whose CUDA does not initialise would run the program
   on its CPU until the time limit, as in the originals (A8 item 2). The check reads the name of
   the backend and nothing else, and it ends before `run_campaign.py` starts or writes anything in that job. It cannot depend on an outcome. It changes no argument, key or line of the code.
6. *Verdict, in the words of A9 item 5.* The replica is **materially different** from the original:
   at least one of (a) to (d) holds in the primary campaign.
   - (a) **holds**: the Holm decision at 0.05 changes for H1 (adjusted p 0.0528 in the original,
     0.0095 in the replica; estimate +0.0409 and +0.0436 pp). It does not change for H2 to H5.
   - (b) does not hold: H2 +0.0370 and +0.0401 pp, H5 +0.1725 and +0.1746 pp.
   - (c) does not hold: the means of the five learned arms of the replica are between -0.0746 and -0.0285 pp.
   - (d) does not hold: the five 90% intervals are inside (-0.25, +0.25) pp; the widest is that of `hrl3`,
     [-0.0099, +0.0081] pp.

   The cost campaigns, descriptive and outside the verdict: at 0.5x none of the four holds; at 2x
   (a) holds, for H4 (adjusted p 0.0429 and 0.143), and (b), (c) and (d) do not.

   As A9 item 3 fixes, the original campaigns stay the preregistered confirmatory results: H1 stays not
   supported, and no claim of Section 11 is made, changed or withdrawn on the strength of a replica's
   p-value. The replica is also a fresh draw of every training run, so its difference from the
   original is not attributed to the bars alone.

Outcomes seen before this amendment: all test outcomes of the three original campaigns and of the three
replications. The operator had read the replications by A9 item 5 (`a9_*_read.txt`), and the
committed checks had recomputed that reading.

## 15. Reproduction

```bash
cd experiments/m1 && uv sync --extra cuda
uv run pytest tests
uv run python run_campaign.py --scale full --out ../../results/m1/<run-id>/                    # primary
uv run python run_campaign.py --scale full --cost-scale 0.5 --out ../../results/m1/<run-id>-cost0.5/
uv run python run_campaign.py --scale full --cost-scale 2.0 --out ../../results/m1/<run-id>-cost2/
```

On one machine with several GPUs, each command starts one worker per GPU. With one GPU per seed
on separate machines (`tools/runpod_run.py`, as in the pilots), the phases are run separately;
the exact commands are in `docs/m1-sizing.md`, "Running the campaign". The output directory holds
`config.json` (commit, devices, constants, cost multiplier), logs, raw per-episode outputs,
`selection.json`, `per_seed.json`, `analysis.json`, `accounting.json` and `summary.md`.

## 16. Freeze record

To be filled by the author. The campaign must not start before every field is filled and this
file, with its status set to FROZEN, is committed.

- Date: 2026-12-18
- Commit (of `experiments/m1/` and this file): the commit that sets this status, tagged
  `m1-protocol-frozen`; the campaign runs from that tag (`FROZEN=m1-protocol-frozen` in
  `docs/m1-sizing.md` Section 4c, with `--seeds 20` and 20 pods in phases A and B).
- Signed off by: Alessio Rocchi (author), 2026-12-18, choosing 20 seeds (A5).
