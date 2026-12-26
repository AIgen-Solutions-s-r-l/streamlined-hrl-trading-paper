# M1 results: the three campaigns of the frozen protocol (2026-12-18)

Review item M1 (issue #1). Protocol: `docs/protocol-m1.md`, frozen on 2026-12-18 (tag
`m1-protocol-frozen`, commit `a171847`), 20 seeds (amendment A5). Incidents: amendments A6, A7 and A8.
Replication on consistent bars: amendments A9 and A10, and its own section below.
Every number below is in `checks/m1_results.out` (an independent recomputation) or in the original
files under `results/m1/<run>/` (Provenance, below). pp = percentage points of 30-day net return.

## Summary

- **Decision under protocol §11: the HRL agents did not learn to beat `cash`.**
  - In the primary campaign, no learned arm's selected configuration is significantly above
    `cash` on validation. Every 95% interval over seeds contains 0 or lies below it, which is the
    reading of §11 used in amendment A3. The point estimates of `hrl2`, `hrl3` and `hrl2_no_skb`
    are slightly positive (+0.001 to +0.007 pp).
  - Exploratory: on test, every learned arm is below `cash` on every one of the 20 seeds.
  - The paper therefore presents the work as an architectural proposal with a preliminary,
    negative empirical study in v1's synthetic setting.
- **Confirmatory family (Holm, α = 0.05):** H2 (non-inferiority of `hrl2` to `hrl3`, δ = 0.25 pp)
  and H5 (`hrl2` vs `buy_and_hold`, +0.172 pp; the crossed bootstrap interval, which also resamples the
  test episodes, contains 0) are supported. H1 (`hrl2` vs `flat`; p = 0.018,
  Holm-adjusted 0.053), H3 and H4 are not. No difference reaches the minimum relevant effect of
  0.5 pp, so none is practically relevant.
- **Of the two supported hypotheses, H2 compares two near-cash policies:** mean exposure is 0.065 for `hrl2`
  and 0.140 for `hrl3`. In H5, a near-cash `hrl2` (exposure 0.065) is compared with a fully invested
  rule that pays 0.41 pp of entry costs. Neither result is evidence that the hierarchy has skill.
- **Cost sensitivity (secondary, descriptive):**
  - At 0.5x costs the signs of H1, H3 and H5 reverse. So does that of H4, by a negligible amount (-0.0055 to +0.0002 pp).
  - At 2x costs `hrl2` is near cash (exposure 0.001, turnover 0.005 per episode). Its +0.61 pp
    over `buy_and_hold` is driven by the rule's doubled cost.
- **Replication on consistent bars (sensitivity analysis, amendments A9 and A10):** "materially different" under
  criterion (a) only. H1's adjusted p goes from 0.053 to 0.0095 with nearly the same estimate (+0.041 and +0.044 pp). The results above
  stay the confirmatory ones; H1 stays not supported.

## Provenance (read this first)

**The files under `results/m1/<run>/` are the campaigns' own originals.** They are `selection.json`,
`per_seed.json`, `analysis.json`, `accounting.json`, `throughput.json`, `summary.md`, `config.json`
and `logs/`, plus the launcher logs `results/m1/campaign-launch-logs/` and the campaign record
`results/m1/CAMPAIGN-2026-12-18.md` (the full incident list). A first version of this write-up said
they had been lost and recomputed them. That was wrong. The campaigns had written them, and
`results/.gitignore` kept them out of the first commit; they are on branch `data/m1-campaign`
(commit `90d88e8`) and are restored here. The raw per-episode outputs (`raw/`) are in the GitHub
release `m1-campaign-2026-12-18` and are not committed (checksums: `results/m1/m1-campaign-raw-SHA256SUMS`).

**What the recomputation was, and how it compares.** `checks/m1_results.py` recomputes the
selection with the frozen `run_campaign.select_configs` (validation rows only) and the merge with
`run_campaign.merge_and_summarize` on the test outputs already stored in `test_shard*.pkl`. It trains
and evaluates nothing, and its statistics are deterministic (fixed bootstrap seed 0). It is kept as
an independent check and now writes to a separate directory, never over the originals. Compared
with the originals, for each of the three campaigns:

| file | recomputation vs original |
|---|---|
| `analysis.json`, `per_seed.json`, `selection.json`, `throughput.json` | byte-identical |
| `accounting.json` | the same except the decision-latency fields (`p50_us`, `p95_us`, `p99_us`, `reps`, `batch`): the recomputation has NaN and `not_measured`, because the latency microbenchmark needs the campaign GPU |
| `summary.md` | the same except the `commit` and `devices` lines (the original records the tag object `325a846`, which resolves to commit `a171847`, and one RTX 4090; the recomputation says "recomputed" and CPU) and the latency column of the compute table (NaN) |

Every number in this document and in the paper (statistics, selection, throughput, exposure,
turnover, training cost) comes from the files that are byte-identical, so none of them changes.
Only the latency per level depends on the part that differs, and it is now taken from the original
(Compute, below). `config.json` and the logs exist only in the originals.

**Verification of the incident record.** The launcher logs agree with `CAMPAIGN-2026-12-18.md` on
the counts of reruns (Infrastructure incidents, below). The logs of the 14 failed attempts are in
`results/m1/campaign-launch-logs/failed-attempts/` (amendment A8). They show how each attempt
ended (exit 124, ssh, scp), its pod time, and the `cuInit` failure in 9 of the 12 timeouts. A
previous version of this write-up said these logs were not kept and the causes rested on the record
alone; that was wrong.

| run | cost scale | role | seeds | test episodes per seed | raw (release asset) |
|---|---|---|---|---|---|
| `m1-campaign-2026-12-18` | 1.0 | primary, confirmatory | 0-19 | 5,120 | `m1-campaign-2026-12-18-raw.tar.gz` |
| `m1-campaign-2026-12-18-cost0.5` | 0.5 | secondary (§8), descriptive | 0-19 | 5,120 | `m1-campaign-2026-12-18-cost0.5-raw.tar.gz` |
| `m1-campaign-2026-12-18-cost2` | 2.0 | secondary (§8), descriptive | 0-19 | 5,120 | `m1-campaign-2026-12-18-cost2-raw.tar.gz` |

None of the 3 x 12 methods x 20 seeds x 5,120 test episodes is non-finite, so nothing was imputed
under §12 and the §12 sensitivity analysis without failed runs does not arise.

## Configuration selection (validation only, §5)

Mean validation primary endpoint over seeds, per learning rate, in pp. The selected configuration
is the one with the highest value.

| arm | 1x: 1e-4 / 3e-4 / 1e-3 → selected | 0.5x | 2x |
|---|---|---|---|
| hrl2 | -0.017 / +0.001 / +0.007 → 1e-3 | -0.010 / +0.001 / +0.021 → 1e-3 | -0.012 / -0.000 / -0.024 → 3e-4 |
| hrl3 | -0.006 / +0.001 / +0.001 → 1e-3 | -0.010 / +0.001 / +0.021 → 1e-3 | -0.026 / -0.025 / -0.126 → 3e-4 |
| flat | -0.040 / -0.053 / -0.177 → 1e-4 | +0.048 / +0.027 / -0.121 → 1e-4 | -0.174 / -0.385 / -0.374 → 1e-4 |
| hrl2_no_eltra | -0.093 / -0.014 / -0.074 → 3e-4 | +0.004 / -0.021 / -0.020 → 1e-4 | -0.038 / -0.008 / -0.195 → 3e-4 |
| hrl2_no_skb | -0.017 / +0.001 / +0.004 → 1e-3 | -0.010 / +0.001 / +0.025 → 1e-3 | -0.013 / -0.000 / -0.027 → 3e-4 |

## Confirmatory result (primary campaign, cost scale 1)

Paired by seed (n = 20). The difference is A minus B in pp. For H1 and H3-H5, p is a two-sided
paired t-test. For H2, p is the one-sided test of $H_0: \mu_{hrl2}-\mu_{hrl3} \le -0.25$ pp.
Holm adjustment is over H1-H5. Exposure is the mean portfolio weight and turnover is per 30-day
episode, both as the mean over seeds [range over seeds].

| # | comparison | mean diff | 95% t-CI (seeds) | 95% crossed bootstrap | p | p (Holm) | exposure A / B | turnover A / B |
|---|---|---|---|---|---|---|---|---|
| H1 | hrl2 vs flat | +0.041 | [+0.008, +0.074] | [-0.034, +0.132] | 0.018 | **0.053** | 0.065 [0.005, 0.402] / 0.349 [0.000, 0.997] | 0.21 [0.02, 0.82] / 0.43 [0.09, 1.04] |
| H2 | hrl2 vs hrl3 (NI, δ = 0.25) | +0.037 | [+0.006, +0.068]; one-sided lower 95% +0.011 | [+0.005, +0.080] | 2.9e-14 | **1.2e-13** | 0.065 / 0.140 [0.025, 0.411] | 0.21 / 0.42 [0.06, 1.14] |
| H3 | hrl2 vs hrl2_no_eltra | +0.007 | [-0.018, +0.031] | [-0.023, +0.032] | 0.565 | 0.565 | 0.065 / 0.020 [0.005, 0.138] | 0.21 / 0.21 [0.07, 0.78] |
| H4 | hrl2 vs hrl2_no_skb | -0.006 | [-0.011, -0.0003] | [-0.013, -0.0003] | 0.041 | 0.081 | 0.065 / 0.060 [0.009, 0.369] | 0.21 / 0.18 [0.03, 0.75] |
| H5 | hrl2 vs buy_and_hold | +0.172 | [+0.156, +0.189] | [-0.082, +0.410] | 1.0e-14 | **5.0e-14** | 0.065 / 1.004 [1.004, 1.004] | 0.21 / 1.01 [1.01, 1.01] |

The §11 decision rules give the following.

- **H1, not supported** (Holm-adjusted 0.053 ≥ 0.05). The paper does not claim that the hierarchy
  improves on a flat agent. The unadjusted p of 0.018 is not a finding.
- **H2, supported.** `hrl2` is non-inferior to `hrl3` at δ = 0.25 pp. Both arms are near cash, and
  both are below `cash` on test (see "Learning sanity"). The result means that removing the
  tactical level did not cost more than 0.25 pp *among policies that barely trade*. It does not
  show that the two-level design keeps decision quality in any setting where trading pays.
- **H3, not supported:** no evidence that ELTRA's outputs help the hierarchy.
- **H4, not supported** (Holm-adjusted 0.081). The point estimate is negative: the arm without the
  EOA's SKB access lost slightly less (-0.028 against -0.033 pp).
- **H5, supported (superiority), not practically relevant.** The estimate is +0.172 pp, below the
  minimum relevant effect of 0.5 pp. The crossed bootstrap interval, [-0.082, +0.410], contains 0. See
  below for what it measures.

## All methods (primary campaign, test)

Mean over seeds (sd over seeds) of the per-seed mean over 5,120 test episodes. Episode CVaR95 is
the CVaR of the loss across episodes, as the mean over seeds. Parameters include ELTRA (80,136)
for the arms that use it. Train s/run is the wall-clock per training run, excluding compile.

| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | turnover x | IS bps | orders/day | decisions/day | params | train s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cash | 0.00 (0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | - |
| hrl2_no_skb | -0.03 (0.03) | 0.73 | 1.95 | 0.05 | 0.06 | 0.18 | 3.48 | 0.93 | 25 | 140,368 | 61.6 |
| hrl2 | -0.03 (0.04) | 0.81 | 2.33 | 0.06 | 0.07 | 0.21 | 4.09 | 0.93 | 25 | 140,880 | 61.8 |
| hrl2_no_eltra | -0.04 (0.04) | 0.38 | 1.68 | 0.03 | 0.02 | 0.21 | 4.77 | 0.74 | 25 | 66,120 | 56.6 |
| hrl3 | -0.07 (0.06) | 1.67 | 3.97 | 0.12 | 0.14 | 0.42 | 8.03 | 5.00 | 31 | 171,477 | 76.1 |
| flat | -0.07 (0.07) | 3.55 | 7.43 | 0.26 | 0.35 | 0.43 | 14.41 | 2.29 | 24 | 32,899 | 54.4 |
| buy_and_hold | -0.21 (0.00) | 10.17 | 21.27 | 0.75 | 1.00 | 1.01 | 40.70 | 0.03 | 0 | 0 | - |
| random | -0.67 (0.01) | 3.99 | 8.57 | 0.28 | 0.33 | 3.15 | 73.41 | 1.17 | 0 | 0 | - |
| momentum_12h | -3.42 (0.00) | 4.92 | 15.22 | 0.25 | 0.16 | 9.09 | 352.40 | 1.39 | 0 | 0 | - |
| mean_reversion_z2 | -3.78 (0.00) | 4.98 | 10.72 | 0.27 | 0.19 | 12.47 | 377.47 | 1.54 | 0 | 0 | - |
| ma_10_50 | -12.12 (0.00) | 12.90 | 24.43 | 0.35 | 0.23 | 42.12 | 1219.36 | 11.12 | 0 | 0 | - |
| ma_5_20 | -23.37 (0.00) | 23.64 | 37.27 | 0.42 | 0.23 | 86.70 | 2346.77 | 12.37 | 0 | 0 | - |

The full table, with the sd of every column, is in `results/m1/m1-campaign-2026-12-18/summary.md`.
Per-seed and per-scenario values for every method are in `per_seed.json`. The tracking gap is 0.00
for every method.

**Rules (exploratory).** The v1 finding that mean reversion did best is not a hypothesis here
(§1). With costs, every rule except the `cash` reference,
which never trades and returns zero, loses: `mean_reversion_z2` -3.78 pp per 30 days, behind
`momentum_12h` (-3.42), `random` (-0.67) and `buy_and_hold` (-0.21). This holds even though
the simulator's mean-reversion term favours the rule (§2).

**Compute (§9).** Every learned arm used 19,998,720 env-steps per run (128 environments x 217
updates x 720 h) and 3 tuning configurations.

| arm | policy params | + ELTRA | analytic train FLOPs/run | env-steps/s (primary, excl. compile) | wall s/run (primary) |
|---|---|---|---|---|---|
| hrl2 | 60,744 | 80,136 | 8.40e13 | 323,506 | 61.8 |
| hrl3 | 91,341 | 80,136 | 8.79e13 | 262,923 | 76.1 |
| flat | 32,899 | 0 | 1.68e13 | 367,318 | 54.4 |
| hrl2_no_eltra | 66,120 | 0 | 1.76e13 | 353,540 | 56.6 |
| hrl2_no_skb | 60,232 | 80,136 | 8.37e13 | 324,704 | 61.6 |

ELTRA training took a median of 57 s per seed in the primary campaign. Training device-seconds per
arm (sum over the 20 workers) were 3,267-4,564 s in the primary campaign. In the two cost campaigns,
three seeds shared one GPU (A6, incident 3), so their wall-clock and device-second figures (about 3
times the primary's) do not measure per-run cost and are not comparable. **Decision latency per
level** is in `accounting.json` of each campaign (p50, p95, p99; batch 1, 200 repetitions, one RTX
4090). In the primary campaign the median is 128-189 us per decision of one level's policy network
(hrl2: spa 186, eoa 189; hrl3: spa 167, taa 169, eoa 177; flat 144; hrl2_no_eltra: spa 161, eoa 147;
hrl2_no_skb: spa 128, eoa 186). It is a forward pass of the policy only, not ELTRA, the environment or
an end-to-end decision. The same benchmark gives 82-127 us in the 0.5x campaign and 153-205 us in the
2x campaign, so differences of tens of microseconds between arms are within what varies between
runs of this benchmark and are not interpreted.

## Cost sensitivity (secondary, outside the Holm family, §8)

Each campaign trained, selected and tested its own agents under scaled costs. The p-values are
unadjusted and descriptive. None enters the Holm family or the §11 decision.

| # | comparison | 0.5x: diff [t-CI] [bootstrap], p | exposure / turnover A, B | 2x: diff [t-CI] [bootstrap], p | exposure / turnover A, B |
|---|---|---|---|---|---|
| H1 | hrl2 vs flat | -0.012 [-0.026, +0.003] [-0.132, +0.103], 0.106 | 0.062 / 0.20, 0.497 / 0.62 | +0.208 [+0.085, +0.330] [+0.078, +0.369], 0.002 | 0.001 / 0.00, 0.349 / 0.39 |
| H2 | hrl2 vs hrl3 (NI) | +0.007 [-0.007, +0.022] [-0.008, +0.027], 1.3e-19 | 0.062 / 0.20, 0.066 / 0.26 | +0.050 [-0.008, +0.108] [+0.000, +0.123], 7.1e-10 | 0.001 / 0.00, 0.103 / 0.15 |
| H3 | hrl2 vs hrl2_no_eltra | -0.006 [-0.015, +0.004] [-0.080, +0.068], 0.213 | 0.062 / 0.20, 0.367 / 0.78 | +0.012 [+0.003, +0.020] [+0.005, +0.021], 0.009 | 0.001 / 0.00, 0.004 / 0.04 |
| H4 | hrl2 vs hrl2_no_skb | +0.000 [-0.004, +0.004] [-0.005, +0.005], 0.930 | 0.062 / 0.20, 0.063 / 0.21 | -0.000 [-0.000, -0.000] [-0.001, -0.000], 0.043 | 0.001 / 0.00, 0.001 / 0.00 |
| H5 | hrl2 vs buy_and_hold | -0.011 [-0.019, -0.004] [-0.266, +0.224], 0.005 | 0.062 / 0.20, 1.002 / 1.00 | +0.612 [+0.611, +0.613] [+0.339, +0.869], 4e-47 | 0.001 / 0.00, 1.008 / 1.01 |

Net return on test (pp, mean over seeds) and exposure at the two scales:

| method | 0.5x net | 0.5x weight | 2x net | 2x weight |
|---|---|---|---|---|
| hrl2 | -0.013 | 0.062 | -0.001 | 0.001 |
| hrl3 | -0.021 | 0.066 | -0.051 | 0.103 |
| flat | -0.001 | 0.497 | -0.209 | 0.349 |
| hrl2_no_eltra | -0.008 | 0.367 | -0.013 | 0.004 |
| hrl2_no_skb | -0.013 | 0.063 | -0.001 | 0.001 |
| buy_and_hold | -0.002 | 1.002 | -0.613 | 1.008 |
| mean_reversion_z2 | -1.913 | 0.195 | -7.380 | 0.195 |

Protocol §8 asks the paper to state where a secondary result differs from the primary in sign or
in practical relevance:

- **Sign.** At 0.5x costs, H1 (-0.012), H3 (-0.006) and H5 (-0.011) are negative.
  - With halved costs, buy-and-hold almost breaks even (-0.002 pp) and has the higher point
    estimate against the near-cash `hrl2`. The bootstrap interval of this difference, [-0.266,
    +0.224], contains 0.
  - H4 changes sign too, from -0.0055 to +0.0002 pp, a negligible change (`checks/m1_replica_a9.out`).
- **Practical relevance.** At 2x costs, H5 is +0.612 pp, above the 0.5 pp threshold. It is driven
  by buy-and-hold's doubled entry cost: 81.5 bps of implementation shortfall against about +0.20 pp
  of gross gain, giving a net -0.613 pp. The comparison is with an `hrl2` that holds almost
  nothing; it is not a gain by `hrl2`.
- H2's non-inferiority holds descriptively at both scales, again between near-cash arms.

## Learning sanity (§11)

§11 asks whether the HRL agents learned, read as "validation primary endpoint above `cash`".
`cash` is exactly 0 by construction. The table gives the selected configuration's per-seed mean
over the validation episodes, as the mean over seeds with the 95% t-interval.

| arm | 1x validation [95% t-CI], seeds > 0 | 1x validation exposure / turnover | 0.5x validation [95% t-CI], seeds > 0 | 2x validation [95% t-CI], seeds > 0 | 2x validation exposure / turnover |
|---|---|---|---|---|---|
| hrl2 | +0.007 [-0.003, +0.016], 13/20 | 0.065 / 0.21 | +0.021 [+0.007, +0.036], 20/20 | -0.000 [-0.001, +0.000], 6/20 | 0.001 / 0.005 |
| hrl3 | +0.001 [-0.007, +0.009], 11/20 | 0.140 / 0.42 | +0.021 [+0.008, +0.034], 20/20 | -0.025 [-0.054, +0.004], 5/20 | 0.103 / 0.154 |
| flat | -0.040 [-0.050, -0.029], 0/20 | 0.349 / 0.43 | +0.048 [+0.014, +0.082], 10/20 | -0.174 [-0.274, -0.075], 0/20 | 0.349 / 0.390 |
| hrl2_no_eltra | -0.014 [-0.028, +0.001], 1/20 | 0.020 / 0.21 | +0.004 [-0.011, +0.019], 10/20 | -0.008 [-0.012, -0.003], 0/20 | 0.004 / 0.038 |
| hrl2_no_skb | +0.004 [-0.003, +0.011], 12/20 | 0.060 / 0.18 | +0.025 [+0.012, +0.038], 18/20 | -0.000 [-0.001, +0.000], 6/20 | 0.001 / 0.004 |

- **Primary campaign:** no learned arm is significantly above `cash` on validation. Every interval
  contains 0 or lies below it, although three point estimates are slightly positive. By §11 the hierarchies did not learn to beat `cash`, as in both pilots (A2, A3).
- **Exploratory: test against `cash`.** Same statistics, no adjustment, outside the family
  (`checks/m1_results.out`). Every learned arm is below `cash` on every seed: `hrl2` -0.033
  [-0.050, -0.016], `hrl3` -0.070, `flat` -0.074, `hrl2_no_eltra` -0.040, `hrl2_no_skb` -0.028 pp
  (0/20 seeds > 0 for each).
- **0.5x costs (secondary).** The validation means of `hrl2`, `hrl3`, `hrl2_no_skb` and `flat` are
  above 0, but on test every arm is at or below `cash`. For example, `hrl2` is -0.013 [-0.021,
  -0.006] with 0/20 seeds > 0, and `flat` is -0.001 with 10/20. One likely cause is that every seed
  is evaluated on the *same* 1,280 validation episodes, which the seed-level interval does not
  resample; selection on those episodes also favours whatever they happen to reward. This
  explanation was not tested. Secondary results do not enter §11.
- **2x costs:** `hrl2` and `hrl2_no_skb` are near cash (exposure 0.001, turnover 0.005
  and 0.004 per episode, on validation and on test alike). `hrl2_no_eltra` is close (0.004, 0.038).
- Exposures of the primary hierarchies are 0.02-0.14 on average.
  - `hrl2` and `hrl2_no_skb` each have one seed near 0.4 (0.402 and 0.369); their other seeds are
    at most about 0.14.
  - `hrl3` has several seeds at 0.28-0.41.
  - `hrl2_no_eltra` reaches at most 0.138. `flat` is bimodal: some seeds are near cash and others near fully invested (range
  0.000-0.997).

## What the results mean and do not mean

Only H2 and H5 are supported. H1 is not, and is discussed here only to describe the data.

- **The differences track exposure, not skill (exploratory).** Within each comparison, regress the
  per-seed difference on the per-seed difference in mean weight (`checks/m1_results.out`). No
  intervals are computed for these regressions.
  - H2 (supported): Pearson r = -0.95, OLS intercept +0.005 pp.
  - H1 (not supported): r = -0.93, intercept +0.000 pp.
  - At cost scale 1, averaged over scenarios on these test episodes, exposure lost money after
    costs, so the arm that holds less loses less. This does not hold in every scenario: `flat`
    gains in `bull` (+0.032) and `high_vol` (+0.017). At 0.5x costs it does not hold either (H1
    slope +0.050 pp, r = +0.78).
  - H5 needs no regression. `buy_and_hold` earns about +0.20 pp gross and pays 0.41 pp of
    implementation shortfall to enter (40.70 bps). `hrl2` pays 0.04 pp.
- **The seed-level t-test and the crossed bootstrap answer different questions.** `buy_and_hold` is
  deterministic given the test episodes, so it has zero between-seed variance (`random` draws its orders from a key per
  seed and has some, sd 0.012 pp). The
  t-interval of H5, [+0.156, +0.189], treats the 5,120 test episodes as fixed. The crossed
  bootstrap also resamples the episodes, and gives [-0.082, +0.410]: on a new draw of market paths
  the sign of H5 is not determined. H1's bootstrap interval also contains 0. The protocol's
  confirmatory statistic is the t-test, and the bootstrap is its sensitivity analysis (§8). Both
  are reported, and the claims are limited accordingly.
- **Tests and intervals describe the selected configurations.** Each arm's learning rate was selected on validation results of the
  same 20 seeds, and neither the t-test nor the bootstrap repeats the selection, so its variability is not in them. Seeds are
  paired by the same initialization key; networks of different shapes do not start from equal weights.
- **H2 is non-inferiority between two near-cash policies.** It is a statement about this
  synthetic setting, where trading does not pay. It does not show that a tactical level is
  unnecessary where it could add value.
- **Why "beats cash" may be out of reach in this simulator (context, not a result of M1; since
  2026-12-21 no longer cited in the paper, see `docs/decisions/M1.md`).** The
  external review in `docs/edge-review-agy.md` §1.1 (Gemini) solves the 720-hour Bellman equation for
  an oracle that sees the scenario and the latent regime. Its optimum nets at most +0.078 pp per
  30 days at 24-hour-split costs, and 0 at one-shot costs. If the bound holds, no policy could beat
  `cash` by the 0.5 pp minimum relevant effect.
  - The bound is the review's derivation. No check script in this repository reproduces it, so it
    is **unverified** here.
  - The Codex review (`docs/edge-review-codex.md` §1) gives a policy with a strictly positive
    expected return at one-shot costs: 1% of NAV in `base`, with a guaranteed edge that is a
    negligible fraction of a basis point.
  - This contradicts the "0 at one-shot costs" part of the bound. The Gemini oracle probably allows
    only all-or-nothing positions, so it is not an upper bound over continuous weights. "Cash is
    the unique optimum" is therefore too strong. "No practically relevant edge" is consistent with
    both reviews, but rests on the unverified bound.
  - The reward's CVaR and drawdown penalties push further towards cash (`docs/edge-review-agy.md`
    §1.2).

## Post hoc diagnostics added on 2026-12-24 (external review, R2 to R5)

Descriptive, computed after the outcomes. They change no result above. The numbers are in the outputs named here and in §10 of the paper.

- **What M1 ran against the formulation of the paper**, parameters, training cost per step and the time scale of the advantage
  estimator per level: `checks/m1_systems.out`.
- **The flat agent's two modes** (13 seeds below 0.1% exposure, 7 above 99%), H1 inside each, H1 with one seed left out, and the
  accounting of gross return and costs: `checks/m1_exposure_modes.out`.
- **ELTRA by scenario**: the R² of volatility is +0.691 on the pooled windows and negative inside every scenario: `checks/m1_eltra_by_scenario.out`.
- **What the regime leaves to predict**: `checks/m1_regimes.out`. Little signal in the regime for the return and the volatility of the next 24 hours. It is not a limit on every
  forecaster: the joint distribution of the whole state is not covered. ELTRA's own forecasts were poor inside a scenario, so H3 and H4 are a weak test of what good
  ones would be worth.
- **Inconsistent bars** in the four rescaled scenarios: `checks/m1_bars.out`. The campaigns were replicated without the defect (next section).

**Execution price (second review, N5).** An order is decided on the data up to the close of bar t. That close is its reference price: a buy fills above
it and a sale below it, by half spread and impact, and the fee is charged separately. The volume of bar t+1 enters the impact only, after the decision. The position is
marked at the close of bar t+1 (`docs/protocol-m1.md` §2). The reference price is guaranteed to equal the open of bar t+1 only in the four rescaled scenarios. In `base` the simulator draws each open around the close of its own bar, and 99.98 % of the next opens
differ from the current close by more than one part per million (`checks/m1_bars.out`). The header of `experiments/m1/m1/execution.py` (lines 3-6: "the simulator has no gaps") is
therefore wrong for `base`, and `experiments/m1/m1/baselines.py` and `experiments/m1/README.md` repeat its "next open". They are **left as they are**: amendment A9
pins the git tree of `experiments/m1/` (`8b2ef8a`), the `config.json` files of the replicas name its commit, and the code digest of the execution study covers
`experiments/m1/m1`. A changed comment would make that code look different from what ran. No result depends on the comment.

## Replication on consistent bars (amendments A9 and A10)

**The primary replica is "materially different" from the original by the criteria of A9, under (a) only. The
original campaigns stay the confirmatory results, H1 stays not supported, and no claim is made, changed or
withdrawn.** Sources: `checks/m1_replica_a9.out` (committed files: full tables, per-seed differences for the three campaigns)
and `checks/m1_replica_a9_raw.out` (raw episodes of the two releases: criteria, bootstrap, integrity, ELTRA). Runs:
`results/m1/replica-a9-{primary,cost0.5,cost2}/`; attempts and incidents: A10.

**What it is.** The three campaigns run again with `--bars consistent`: the high and the low of the four
rescaled scenarios are extended to contain the open and the close, and nothing else changes. It is a sensitivity analysis decided after the original
outcomes, with its reading fixed before it ran. It evaluates the test split a second time. It is also a fresh draw of every
training run, so a difference between the runs is not attributed to the bars alone.

### Primary campaign

Selected learning rates are the same in both runs for all five arms. No episode was imputed in either run. pp of 30-day net return.

| # | run | estimate | 95% t-CI | 95% crossed bootstrap | p (Holm) |
|---|---|---|---|---|---|
| H1 hrl2 vs flat | original | +0.0409 | [+0.0080, +0.0738] | [-0.0339, +0.1321] | 0.0528 |
| | replica | +0.0436 | [+0.0166, +0.0707] | [-0.0306, +0.1316] | 0.0095 |
| H2 hrl2 vs hrl3 (NI) | original | +0.0370 | [+0.0060, +0.0681] | [+0.0054, +0.0799] | 1.17e-13 |
| | replica | +0.0401 | [+0.0144, +0.0658] | [+0.0094, +0.0789] | 3.72e-15 |
| H3 hrl2 vs hrl2_no_eltra | original | +0.0069 | [-0.0177, +0.0314] | [-0.0233, +0.0316] | 0.565 |
| | replica | +0.0074 | [-0.0161, +0.0308] | [-0.0202, +0.0338] | 0.871 |
| H4 hrl2 vs hrl2_no_skb | original | -0.0055 | [-0.0108, -0.0003] | [-0.0127, -0.0003] | 0.0811 |
| | replica | -0.0025 | [-0.0089, +0.0040] | [-0.0122, +0.0035] | 0.871 |
| H5 hrl2 vs buy_and_hold | original | +0.1725 | [+0.1555, +0.1894] | [-0.0821, +0.4098] | 5.04e-14 |
| | replica | +0.1746 | [+0.1596, +0.1897] | [-0.0803, +0.4100] | 3.77e-15 |

| arm | net return, original / replica | replica minus original [90% t-CI] | exposure | turnover |
|---|---|---|---|---|
| hrl2 | -0.0331 / -0.0309 | +0.0022 [-0.0045, +0.0089] | 0.065 / 0.061 | 0.21 / 0.19 |
| hrl3 | -0.0701 / -0.0710 | -0.0009 [-0.0099, +0.0081] | 0.140 / 0.147 | 0.42 / 0.44 |
| flat | -0.0740 / -0.0746 | -0.0005 [-0.0015, +0.0004] | 0.349 / 0.349 | 0.43 / 0.43 |
| hrl2_no_eltra | -0.0400 / -0.0383 | +0.0017 [-0.0039, +0.0073] | 0.020 / 0.017 | 0.21 / 0.19 |
| hrl2_no_skb | -0.0276 / -0.0285 | -0.0009 [-0.0071, +0.0053] | 0.060 / 0.055 | 0.18 / 0.18 |

| criterion of A9 item 5 | holds | numbers |
|---|---|---|
| (a) a Holm decision at 0.05 changes | **yes**, H1 only | adjusted p 0.0528 → 0.0095 |
| (b) the sign of H2 or H5 changes | no | +0.0370 → +0.0401; +0.1725 → +0.1746 pp |
| (c) a learned arm has a positive mean on test | no | -0.0746 to -0.0285 pp |
| (d) an arm is not shown to be within ±0.25 pp of the original | no | the five 90% intervals lie inside ±0.010 pp |

- **H1.** The estimate hardly moves; the sd of its per-seed differences goes from 0.070 to 0.058 pp, and the p with it. The replica
  gives no confirmatory evidence for H1, and no claim is drawn from its p. It shows the size of the difference: +0.044 pp, 0.456 pp below the 0.5 pp minimum relevant effect, with a crossed
  bootstrap interval that contains 0.
- **The flat agent's modes** (descriptive). Below 0.1% exposure: 13 seeds in the original, 12 in the replica. Above 99%: 7 and 7. One seed of the
  replica (seed 11) is in between, at 0.150%; it was at 0.075%. The mean H1 difference of the replica is +0.008 pp over
  the 12 and +0.112 pp over the 7 (original: -0.003 and +0.122). The correlation over seeds between the H1 difference and the difference in
  exposure is -0.94 (original -0.93).
- **(d) does not hold:** for every learned arm the 90% interval of the mean difference in net return lies inside ±0.25 pp. That is agreement in mean net
  return within the margin, nothing more. The margin is wider than every arm's distance from `cash` and than H1, so
  (d) does not show that the bars had no effect.
- **ELTRA by scenario** (validation windows, mean over 20 encoders, original → replica). R² of volatility: pooled +0.691 → +0.691;
  base -0.033 → -0.027, bull -0.302 → -0.308, bear -0.237 → -0.248, sideways -0.105 → -0.109, high_vol -0.145 → -0.148. R² of the
  return: pooled -0.148 → -0.131, negative in every scenario in both runs.

### Cost campaigns (descriptive, outside the verdict)

| # | 0.5x: estimate, original → replica | p (Holm) | 2x: estimate, original → replica | p (Holm) |
|---|---|---|---|---|
| H1 | -0.0118 → -0.0140 | 0.318 → 0.187 | +0.2076 → +0.2352 | 0.00653 → 0.00306 |
| H2 | +0.0074 → +0.0057 | 6.66e-19 → 5.99e-20 | +0.0499 → +0.0502 | 2.82e-09 → 3e-09 |
| H3 | -0.0057 → -0.0083 | 0.425 → 0.187 | +0.0118 → +0.0125 | 0.0189 → 0.0103 |
| H4 | +0.0002 → -0.0006 | 0.93 → 0.617 | -0.0002 → +0.0002 | 0.0429 → 0.143 |
| H5 | -0.0112 → -0.0136 | 0.0217 → 0.00591 | +0.6118 → +0.6119 | 1.84e-46 → 1.8e-49 |

- **0.5x:** none of (a) to (d) holds. **2x:** (a) holds, for H4 only; (b), (c) and (d) do not.
- The widest interval of (d) is that of `flat` at 2x, -0.0274 [-0.0746, +0.0198] pp: seed 6 went from 0.04% to 99.7% exposure. At 0.5x three
  seeds of `flat` changed group: seed 0 from 99.243% to 0.218%, seed 8 from 0.117% to 0.080%, seed 11 from 0.195% to 99.110%. Bars and retraining cannot be told apart here.
- Intervals of every comparison, per-seed differences and ELTRA's diagnostics of these campaigns are in the two outputs.

## Infrastructure incidents

The record is `results/m1/CAMPAIGN-2026-12-18.md`; protocol amendments A6 (first version) and A7
(correction), A8 (the failed attempts' logs). None changes a frozen element (code, constants,
seeds, splits, hypotheses, margins, selection rule, analysis). Counts below are confirmed by the
launcher logs (`results/m1/campaign-launch-logs/`), causes by the failed attempts' logs
(`results/m1/campaign-launch-logs/failed-attempts/`, "logs" below) where they show one.

1. **RunPod's 16-GPU account cap.** Pod deployment fails with `GPU_CONCURRENCY_EXCEEDED` when the
   cap is reached. In the first primary attempt 20 pods were requested; the launcher terminated all of
   them (log: `terminated 16 pods`). Seed 0's phase A completed alone (log: 20.2 min), seed 1's was
   stopped by hand, and the script was restarted for seeds 1-19 with at most 15 pods; seed 0's
   phase A from the first attempt is the one kept. No test evaluation happened in the first attempt.
   The launcher was changed to wait for a free slot.
2. **Reruns, exactly** (log: `no-output` followed by an `ok` attempt):
   - Phase A: 7 pods, 9 seeds. Primary seeds 4, 6, 7, 8, 10, 11 (one pod each) and cost 0.5x seeds
     15, 16, 17 (one pod). All ended by `timeout` (logs: `command exit 124`; limits 50 minutes for
     primary and 100 for 0.5x; pod times 50.3 and 100.9 min) without writing a result, except that
     for 0.5x seeds 15-17 ELTRA training had finished (logs: `ELTRA: 12800000 samples in
     4391.5s` for seed 15, 4384.5 s and 4399.4 s for seeds 16 and 17) and no policy had; the record says the encoders were written, which the logs
     do not show. They were discarded and the seeds rerun from the start. A phase-A rerun is a fresh
     training draw (A3).
   - Phase B (test): 7 pods, none of which wrote a test result. Primary seeds 1, 3, 5 and cost 2x
     seeds 0, 2: `timeout` after 30 minutes (logs: `command exit 124`). On cost 2x seeds 0 and 2
     some arms had been evaluated in memory (logs: `test hrl2: done` etc., 3 and 5 arms, no value
     printed); on primary seeds 1, 3, 5 no arm finished. Nothing was written or seen. Primary
     seed 6: no SSH after 600 s, the command never ran. Cost 0.5x seed 3: the `scp` of the upload to
     the pod failed before the command (logs: `FAILED CalledProcessError`), so no test ran.
   - The cost 2x campaign had no phase-A rerun.
3. **Cause of the timeouts: CUDA fell back to the CPU in 9 of 12; unknown in 3.** The logs show
   `operation cuInit(0) failed: CUDA_ERROR_UNKNOWN` and "Falling back to cpu." for all 7 phase-A
   pods (primary seeds 4, 6, 7, 8, 10, 11; 0.5x seeds 15-17, in the per-seed logs) and for cost 2x
   phase-B seeds 0 and 2, although `nvidia-smi` listed the GPU. Where a rate is logged the jobs were
   far slower than their reruns: ELTRA of 0.5x seeds 15-17 at about 2,900 samples/s against about
   70,000; cost 2x test arms in minutes against 5-8 s. For primary phase-B seeds 1, 3 and 5 stderr
   is empty and no arm finished in 30 minutes: the cause is not in the logs and is unknown. The
   launcher now checks `cuInit` on each pod before the command and replaces pods that fail
   (`tools/runpod_run.py`, A7).
4. **Packed seeds in the cost campaigns.** Phase A ran three seeds per GPU, with the last pod
   running seeds 18 and 19. The throughput files confirm this: the per-seed training wall-clock is
   about 3 times the primary's, and about 2 times for seeds 18-19 (hrl2 about 115k against 323k
   env-steps/s), so packing added parallelism under the cap, not throughput.
5. **Launcher change outside the frozen code.** `tools/runpod_run.py` was changed to wait for a free
   slot. It is not part of the frozen `experiments/m1/` and only launches pods from the frozen tag.
6. **Tag object id recorded as the commit in `config.json`.** The launcher resolved the annotated
   tag `m1-protocol-frozen` to the tag object `325a846`, not to commit `a171847` (it does resolve to
   it: `git rev-parse 325a846^{commit}`). The code is the same, but the field did not hold a commit id.
7. **Records.** Nothing is lost except the discarded outputs of the failed attempts (the 0.5x
   seeds 15-17 encoders, if written). The failed attempts' logs are kept (`failed-attempts/`), so
   Section 12's "the log keeps both attempts" is met for the logs, not for those outputs. Section 12
   is assessed in amendments A7 and A8.

## Not done or not available

- The partial outputs of the failed attempts (their logs are kept, amendment A8).
- The cause of the timeouts of primary phase-B seeds 1, 3 and 5 (no error in their logs).
- Start and end times of the failed jobs: the launcher logs give pod durations, and only some
  program lines carry a timestamp.
- The effect of the inconsistent bars alone: the replication also redraws every training run.
- Real-data evaluation: outside this protocol (item B, issue #8).
