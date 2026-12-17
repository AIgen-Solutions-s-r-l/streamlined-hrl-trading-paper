# Protocol: comparison of hierarchical and flat RL architectures (review item M1)

**Status: DRAFT.** Not frozen. The campaign (`run_campaign.py --scale full`) may run only after a
person has reviewed this file, resolved the open questions in Section 13, set the status to
FROZEN with the date, the commit hash of `experiments/m1/` and their name, and committed it. After
the freeze, every change is an amendment appended in Section 14 with date and reason; outcomes
seen before an amendment are stated in it.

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

Everything else is exploratory and labelled so: per-scenario results, secondary endpoints, the
other baselines, ELTRA diagnostics, cost sensitivity. The v1 finding that Mean Reversion did best
is not a hypothesis here: it came from three dependent paths and is exploratory.

## 2. Data and scenarios

- **Synthetic only.** The JAX port of AlphaPulse `MarketDataSimulator` @ `7e29554d`
  (`experiments/m1/m1/simulator.py`), five latent regimes, hourly one-step transition matrix,
  uncompensated jumps, mean reversion (M2). Distributional equivalence with the original:
  `tests/test_simulator_equivalence.py`. Results say nothing about real markets (item B); a real-data
  study follows `docs/b-evaluation-plan.md` and is not part of this protocol.
- **Scenarios** (equal weight): `base` (untransformed), and v1's `bull`, `bear`, `sideways`,
  `high_vol` (trend and target volatility of v1, scaled by the model's stationary volatility, not
  by each path's realized volatility).
- **Episode:** 720 hourly decisions (30 days), 96 bars of warm-up, start in cash with capital
  1,000,000. Long-only, $L_{\max}=1$.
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
| `hrl2` (proposal) | ELTRA, SPA, EOA | 24 h, 1 h | SKB = ELTRA outputs, for both agents | SPA GRU, EOA MLP |
| `hrl3` | ELTRA, SPA, TAA, EOA | 24 h, 4 h, 1 h | SKB for all | SPA, TAA GRU; EOA MLP |
| `flat` | one policy | 1 h | 50 raw features | GRU |
| `hrl2_no_eltra` | SPA, EOA | 24 h, 1 h | SKB = 50 raw features | as `hrl2` |
| `hrl2_no_skb` | ELTRA, SPA, EOA | 24 h, 1 h | SKB for SPA only | as `hrl2` |
| v1 rules | - | 1 h | closes | `buy_and_hold`, `ma_5_20`, `ma_10_50`, `mean_reversion_z2`, `momentum_12h`, `random` |
| `cash` | - | - | - | never trades |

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

- **10 seeds** (0-9) per learned arm, as a minimum; Section 10 may raise it before the freeze.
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

## 9. Compute and capacity reporting

For each method: policy parameters per level, ELTRA parameters (80,136) if used, env-steps,
updates, analytic training FLOPs, wall-clock and device-seconds per run, decision latency per level
on the campaign hardware, and the tuning budget. Budgets are equal across learned arms in
env-steps and configurations, not in FLOPs or parameters; differences in parameters and FLOPs are
reported, not equalized.

## 10. Power (to be done before the freeze)

The between-seed standard deviation of the paired differences is unknown. Before the freeze, a
**pilot on the validation split only** (full-scale training, 3-5 seeds, no test evaluation)
estimates it; a simulation of the paired $t$-test with Holm then gives the number of seeds needed
for 80% power at the minimum relevant effect (and at $\delta$ for H2). If the budget does not allow
that many seeds, the protocol says so and every non-significant result is reported as inconclusive.
The smoke run is not a pilot.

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
  both attempts.
- Raw per-episode outputs, logs, configuration, commit and device information are kept
  (`run_campaign.py` output directory).

## 13. Open questions to resolve before the freeze

1. ELTRA's regime head: five classes (M2; 80,136 parameters, used) or the six of Sec. 6.2.1
   (80,201). The paper sentence needs to follow the decision.
2. Simulator SDE: keep uncompensated jumps and the mean-reversion term (code of v1; used), or
   change them (M2 left this to the protocol). Mean reversion favours mean-reversion rules.
3. Definition of the SKB ablation (EOA without SKB access; used) or another reading.
4. Capital and volume units: 1,000,000 with volume read as notional (used); add 100,000 (v1) and
   10,000,000 as sensitivity scenarios?
5. Decision intervals (24/4/1 h) and the tactical level's role (band within SPA's directive).
6. Reward weights ($\lambda_{risk}=0.1$, $\lambda_{dd}=0.01$, $\lambda_{speed}=10^{-4}$) and the
   EOA's feed-forward policy (the paper wants recurrent policies).
7. Number of seeds after the pilot (Section 10). Pilot done: 10 derived (amendment A2); 20 is
   an option for margin at negligible cost.
8. Cost sensitivity (0.5x/2x) as exploratory runs: yes/no.

## 14. Amendments

The protocol is still a draft; these entries are dated so that what was seen before the freeze is
on record.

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

## 15. Reproduction

```bash
cd experiments/m1 && uv sync --extra cuda
uv run pytest tests
uv run python run_campaign.py --scale full --out ../../results/m1/<run-id>/
```

The output directory holds `config.json` (commit, devices, constants), logs, raw per-episode
outputs, `selection.json`, `per_seed.json`, `analysis.json`, `accounting.json` and `summary.md`.
