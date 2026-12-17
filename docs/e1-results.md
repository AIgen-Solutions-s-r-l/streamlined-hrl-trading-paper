# Edge E1: results (development folds only)

Batch E1 of the edge search (issues #1, #8), run exactly as preregistered in
[`docs/protocol-real-e1.md`](protocol-real-e1.md) and
[`experiments/edge/grid_e1.json`](../experiments/edge/grid_e1.json).

- Preregistration commit: **`1133bb2`** on this branch. It precedes every computation on
  market returns for these strategies. The runner commit for all ledger rows is **`77ebc3b`**,
  from a clean tree.
- **Commit mapping after rebase.** The work was done on top of `82c273b`. The branch was then
  rebased onto `v2` at `c7a3a2b` (PR #30, M1 files only), which rewrote the hashes. The ledger,
  `run.json` and `e1_stats.out` record the hashes from before the rebase:

  | Recorded in the ledger | On this branch | Content |
  |---|---|---|
  | `d686c814946a62c5e5872cbcabc5764543ed6464` | `1133bb2` | preregistration: `grid_e1.json` blob `7678cbf`, `protocol-real-e1.md` blob `9f54097` in both |
  | `cbed2c045c7156fdf55cea4f00e34ca018a8fa3d` | `284d8f1` | runner, attempt 1: `experiments/edge` tree `3e477b0` in both |
  | `a86cef21c623c242965cc1c6fc999c3c6b582ad9` | `77ebc3b` | runner, attempt 2, which wrote the ledger: trees of `experiments/edge` (`370fe42`), `experiments/envs_real` (`ef7468d`), `experiments/data` (`6d85fdd`) and `checks/e1_stats.py` (`5efcac7`) identical in both |

  The rebase changed no file that E1 reads or runs.
- Data id `a45b74863d337557`. It hashes the universe, manifest and splits checksums and the SHA-256
  of every dense array read (in [`results/edge/e1/run.json`](../results/edge/e1/run.json)). The
  panel was rebuilt from the checksummed archives. Its Parquet SHA-256 values equal those in the
  committed `experiments/data/build_report.json`.
- Ledger: [`results/edge/e1/ledger.jsonl.gz`](../results/edge/e1/ledger.jsonl.gz), 1,134 rows:
  1,125 runs (25 strategies × 9 folds × 5 stress cells) and 9 fold context rows. It is 6.0 MB
  gzip and 31.9 MB raw.
- Statistics: [`checks/e1_stats.py`](../checks/e1_stats.py), output
  [`checks/e1_stats.out`](../checks/e1_stats.out). Every number below comes from that file.
- Compute: CPU only (AMD EPYC, JAX CPU). 896 s wall for the whole grid, about 20 s per
  (fold, stress cell) for 25 strategies batched.

**These are development data.** 2022-01 to 2026-06 is market history the researchers already
know. Every result is **conditional on the modelled costs**: fee, spread and impact are the
uncalibrated `envs_real` assumptions.

## Verdict

**The batch is negative.** No trial meets any of the four conditions of the fixed rule, let
alone all four. The best net Sharpe ratios on the concatenated nine test blocks are **0.56**
(T06, low volatility with the BTC gate; T09, volatility-managed BTC/ETH trend). The 95% HAC
intervals reach about 1.5 at their upper end, against the required SR* = 2.716. The best DSR is
0.55 (required ≥ 0.95). PBO is 0.448 (required < 0.2), and the best net Sharpe at doubled costs
is 0.46 (required ≥ 1.0). Gross Sharpe ratios are no better than 0.68, so costs are not what
separates these rules from 1.5: the gross returns are not there.

## 1. Main table (base cell: 1M USDT, cost ×1, one-bar delay, full delisting haircut)

Net and gross annualized daily Sharpe ratios are computed over 1,642 days. The CI is Lo's delta
method with Newey-West weights and 21 lags. "Cost ×2" is the net Sharpe at `cost_scale = 2`.

| Id | Rule | SR net [95% HAC CI] | SR gross | Return/yr | Vol/yr | Max DD | CVaR95 (daily) | DSR K=10 | SR net, cost ×2 | Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| T01 | `ret_168h`, ungated | −0.23 [−1.08, 0.63] | −0.01 | −9.1% | 40.2% | 58.5% | 5.18% | 0.060 | −0.45 | not promising |
| T02 | `ret_168h`, BTC gate | 0.11 [−0.83, 1.04] | 0.27 | 3.1% | 29.6% | 42.3% | 4.01% | 0.198 | −0.06 | not promising |
| T03 | `-ret_24h`, ungated | −0.47 [−1.39, 0.45] | −0.28 | −14.4% | 30.5% | 67.7% | 4.12% | 0.019 | −0.68 | not promising |
| T04 | `-ret_24h`, BTC gate | 0.27 [−0.78, 1.32] | 0.42 | 5.0% | 18.5% | 30.5% | 2.22% | 0.303 | 0.11 | not promising |
| T05 | `-sigma_1d_30d`, ungated | 0.09 [−0.83, 1.00] | 0.24 | 3.2% | 36.3% | 54.5% | 4.73% | 0.187 | −0.06 | not promising |
| T06 | `-sigma_1d_30d`, BTC gate | 0.56 [−0.39, 1.52] | 0.68 | 14.5% | 25.8% | 37.9% | 3.27% | 0.548 | 0.45 | not promising |
| T07 | ridge, ungated | −0.09 [−0.93, 0.75] | 0.12 | −3.3% | 37.3% | 52.1% | 4.88% | 0.104 | −0.30 | not promising |
| T08 | ridge, BTC gate | 0.15 [−0.75, 1.05] | 0.30 | 3.9% | 26.8% | 42.7% | 3.65% | 0.223 | −0.01 | not promising |
| T09 | vol-managed BTC/ETH trend | 0.56 [−0.40, 1.51] | 0.65 | 15.1% | 27.2% | 29.5% | 3.42% | 0.542 | 0.46 | not promising |
| T10 | ridge + convex optimizer, no-trade band | 0.00 [−0.89, 0.90] | 0.17 | 0.2% | 32.7% | 48.2% | 4.35% | 0.144 | −0.14 | not promising |
| C_cash | control | n/a (zero variance) | n/a | 0 | 0 | 0 | 0 | – | n/a | not selectable |
| C_ew | control | −0.41 [−1.28, 0.46] | −0.26 | −23.3% | 56.5% | 85.9% | 7.28% | – | −0.56 | not selectable |
| C_ew_btc90 | control | −0.13 [−1.08, 0.82] | −0.01 | −5.0% | 38.1% | 59.6% | 5.28% | – | −0.25 | not selectable |
| C_btc | control | 0.39 [−0.49, 1.26] | 0.40 | 12.1% | 31.3% | 49.9% | 3.82% | – | 0.38 | not selectable |
| C_eth | control | 0.16 [−0.68, 0.99] | 0.16 | 5.1% | 32.4% | 44.1% | 3.72% | – | 0.15 | not selectable |

Batch-level quantities:

- PBO, CSCV over the nine blocks: 113/252 = **0.448**. The in-sample best has a mean in-sample
  SR of 0.75 and a mean out-of-sample SR of 0.06. Its out-of-sample SR is negative in 39.7% of
  splits. Sensitivity over 18 quarters: 21,800/48,620 = 0.448. That the two agree to three
  decimals is a coincidence. Both values are printed with their counts.
- Variance of the trial daily Sharpe ratios is 2.83e-4 (annualized SD 0.32). The mean pairwise
  correlation is 0.69, so N_eff ≈ 3.8. SR0 at K = 10 is 0.51 annualized. DSR at K = 20, 50 and
  100 is lower still (max 0.46, 0.36, 0.29).
- No run failed, none was retried, none went bankrupt and no series is missing. The largest
  hourly accounting residual over all 1,125 runs, from the float32 replay on a 1M book, is
  1.25 USDT.

## 2. Costs, fills, exposure, matched benchmarks (base)

| Id | Fee/yr | Spread/yr | Impact/yr | Turnover/yr | Fill rate at rebalance | Mean exposure | Matched exposure | Active return/yr | Active SR [95% HAC CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T01 | 3.26% | 2.51% | 2.95% | 32.6 | 40.6% | 0.43 | 0.67 | 14.2% | 0.50 [−0.39, 1.40] |
| T02 | 1.76% | 1.36% | 1.62% | 17.6 | 43.4% | 0.23 | 0.34 | 8.2% | 0.46 [−0.44, 1.37] |
| T03 | 2.16% | 1.77% | 1.89% | 21.6 | 27.5% | 0.26 | 0.67 | 8.9% | 0.26 [−0.62, 1.14] |
| T04 | 1.07% | 0.89% | 0.93% | 10.7 | 27.7% | 0.13 | 0.34 | 10.0% | 0.40 [−0.50, 1.30] |
| T05 | 2.65% | 1.58% | 1.26% | 26.5 | 40.5% | 0.56 | 0.67 | 26.4% | 0.91 [0.08, 1.74] |
| T06 | 1.47% | 0.85% | 0.66% | 14.7 | 45.7% | 0.29 | 0.34 | 19.5% | 0.96 [0.11, 1.82] |
| T07 | 3.36% | 2.23% | 2.25% | 33.6 | 44.6% | 0.50 | 0.67 | 20.0% | 0.69 [−0.18, 1.56] |
| T08 | 1.82% | 1.21% | 1.20% | 18.2 | 47.6% | 0.27 | 0.34 | 9.0% | 0.47 [−0.44, 1.38] |
| T09 | 1.69% | 0.34% | 0.63% | 16.9 | 73.3% | 0.35 | 0.31 | 21.2% | 1.29 [0.26, 2.33] |
| T10 | 2.58% | 1.52% | 1.23% | 25.8 | 53.0% | 0.50 | 0.54 | 19.2% | 0.90 [0.01, 1.80] |

The costs are an annual drag as a fraction of NAV. The fill rate is filled over intended notional
in the one working hour after each of the 230 rebalance decisions per strategy. Write-off losses
occur only in the reversal trials and the equal-weight controls (T03 2.18%, T04 2.14%, C_ew 2.89%,
C_ew_btc90 2.93% of NAV summed over the blocks, mostly LUNA in May 2022). The terminal residual
valued at zero is 0 for every trial, and 0.1% of the initial value summed over the nine blocks for
the equal-weight controls.

How to read this:

- **Fills limit everything.** At 1M USDT, 1% of 5-minute volume over eleven bars of one hour
  fills only 27–73% of the intended rebalance notional. One example is BTC on 2022-01-01: 1% of
  the hour's eleven active bars is 0.613M, and the run filled 0.6128M. The protocol cancels the
  rest and holds, so realized exposure stays far below target gross. The same holds for the
  controls: "BTC hold" averages 0.53 exposure. Halving the book (`size_half`) raises fill rates
  to 42–91% but leaves the Sharpe ratios essentially unchanged (T06 0.54, T09 0.50). Under-filling
  therefore does not hide an edge here.
- **Active returns are not a selection edge.** Several trials beat their matched equal-weight
  benchmark, and four of the intervals exclude zero (T05, T06, T09, T10). These intervals are
  unadjusted for the ten trials. The benchmarks are equal-weight alt baskets that lost 83%
  (C_ew) over the period, and they realized different exposure. T09 holds only BTC and ETH, so
  its "active" return is mostly majors against alts. The rule does not use active returns, and
  no superiority is claimed from them.

## 3. Per fold and per regime

Net Sharpe per test block (base):

| Id | 22H1 | 22H2 | 23H1 | 23H2 | 24H1 | 24H2 | 25H1 | 25H2 | 26H1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T01 | −1.71 | −0.20 | 0.16 | 1.43 | −0.42 | 1.36 | −0.98 | 0.26 | −1.91 |
| T02 | −1.27 | −0.96 | −0.29 | 1.16 | 0.20 | 0.93 | −1.35 | 0.71 | −0.38 |
| T03 | −2.69 | −1.52 | 0.26 | 1.63 | −0.16 | 3.51 | −1.65 | −0.96 | −1.13 |
| T04 | −2.33 | −0.03 | −0.55 | 1.54 | 0.13 | 2.59 | −2.05 | −0.04 | −0.66 |
| T05 | −1.86 | −0.44 | 2.06 | 1.62 | 0.86 | 1.37 | 0.06 | −0.18 | −2.55 |
| T06 | −1.21 | 0.10 | 0.83 | 1.42 | 1.23 | 0.15 | 0.25 | 1.33 | −2.71 |
| T07 | −1.76 | 0.39 | 1.30 | 2.22 | −0.23 | 0.75 | −0.36 | −0.28 | −1.87 |
| T08 | −1.04 | 0.12 | 0.45 | 2.03 | 0.21 | −0.39 | −0.38 | 0.74 | −1.76 |
| T09 | −1.59 | −1.21 | 1.59 | 0.78 | 1.94 | 0.19 | −0.56 | 1.51 | −2.85 |
| T10 | −1.51 | 0.16 | 1.68 | 1.00 | 0.10 | 1.38 | −0.32 | 0.41 | −2.35 |
| C_btc | −2.09 | −0.43 | 2.61 | 1.84 | 1.38 | 1.69 | 0.78 | −0.97 | −1.56 |

Every trial loses in 2022H1 and 2026H1. No trial is positive in more than seven of nine blocks:
T06 is positive in seven. Per-block returns, regime tables (BTC `regime_trend` bull, flat and
bear at each day's start) and the 2022-23 versus 2024-26H1 split are in `e1_stats.out`,
sections 4-5. In brief, the trials earn in BTC bull days (T09 SR 1.44, T06 1.36 on 602 days) and
lose in flat days. Across the two sub-periods, the best trial SR is 0.58 (T06) in 2022-23 and
0.66 (T09) in 2024-26H1.

## 4. Stress grid (net SR, concatenated)

| Id | base | cost ×2 | 0.5M | 2M | delay +1 bar |
|---|---:|---:|---:|---:|---:|
| T01 | −0.23 | −0.45 | −0.28 | −0.13 | −0.22 |
| T02 | 0.11 | −0.06 | 0.02 | 0.14 | 0.12 |
| T03 | −0.47 | −0.68 | −0.60 | −0.33 | −0.46 |
| T04 | 0.27 | 0.11 | 0.05 | 0.36 | 0.28 |
| T05 | 0.09 | −0.06 | 0.08 | 0.07 | 0.09 |
| T06 | 0.56 | 0.45 | 0.54 | 0.50 | 0.56 |
| T07 | −0.09 | −0.30 | −0.12 | 0.10 | −0.07 |
| T08 | 0.15 | −0.01 | 0.16 | 0.30 | 0.16 |
| T09 | 0.56 | 0.46 | 0.50 | 0.47 | 0.56 |
| T10 | 0.00 | −0.14 | 0.02 | 0.05 | 0.01 |

At 2M some Sharpe ratios rise slightly because less is filled (fill rates 17–52%), so
less is held. This is not capacity.

## 5. Diagnostics (not part of the rule)

These are Spearman rank correlations of each score with the next 7-day label at the 230 common
rebalance decisions. They are unadjusted, with iid t statistics. `-sigma_1d_30d` +0.17 (t 6.95),
ridge +0.12 (t 5.9), `ret_168h` +0.04 (t 1.9), `-ret_24h` +0.00 (t 0.1). The low-volatility
ranking ordered next-week relative returns in this period. With only five names held, partial
fills and full market exposure, that ranking did not turn into a Sharpe ratio anywhere near the
threshold. The ridge coefficients are stable across folds: they load on `ret_168h` (+),
`sigma_1d_30d` (−) and `taker_imb_24h` (+); see `e1_stats.out`, section 10.

## 6. What this implies for the 1.5 target

- Under the preregistered rule and K = 10, **no long-only Binance spot rule in E1 is a candidate**
  for a 1.5 net out-of-sample claim. The best development net SR, 0.56, falls 2.16 short of SR*.
  Even the upper ends of its HAC interval (about 1.5) only reach the target itself, not SR*.
- Both reviews' stop rules are triggered. Gemini's E1 rule (best net SR < 0.80) says to stop
  searching spot-only OHLCV for a high Sharpe. Codex's says not to promote a runner-up.
  Under the protocol, a further spot idea would be a new batch at K ≥ 11 with a higher SR*
  (2.83 at K = 20). These development blocks cannot become fresh evidence.
- The paper and the M1 comparison are unaffected. E1 tests an absolute-performance question, not
  the HRL-versus-flat endpoint of item B.

## 7. Limitations and deviations, stated in full

- **Infrastructure failure, attempt 1.** The first full run (runner `cbed2c0`) computed all 45
  (fold, cell) batches and then crashed while writing the ledger: `gzip.open` got an unsupported
  `mtime` argument. Nothing was written and no return was displayed. The log printed only the
  training-segment ridge coefficients and timings. The writer was fixed (`a86cef2`, no other
  change) and the grid was rerun identically. The ledger is from that rerun.
- **After the results, `checks/e1_stats.py` changed only in output format:** PBO is now printed
  with its counts (113/252, 21,800/48,620) and five decimals. No statistic changed.
- Not run, though the reviews proposed them: the paired stationary block bootstrap and
  simultaneous lower bounds (Codex 2), the 81-cell veto grid (Codex 6), and the cross-hour
  metaorder repricing (Gemini 4.4.3). The trials trade within one hour, except on exit days,
  where residual sales are re-decided hourly and their impact is slightly understated. None of
  these could rescue a trial: they only tighten the analysis.
- Costs are uncalibrated assumptions (`docs/decisions/DATA.md`). Results are conditional on them.
  At double costs, every trial is lower.
- The controls follow the same one-hour working rule. "BTC hold" and "ETH hold" are therefore
  partly invested (0.53 and 0.31 mean exposure). They are context, not benchmarks of a fully
  invested hold.
- K = 10 is a lower bound on search exposure. Prior informal searches on this market history
  cannot be reconstructed.
- The preregistration commit was made locally before the first strategy computation and is
  pushed with the branch. Its precedence is shown by the git history: `1133bb2`, formerly
  `d686c81`, comes before the runner commits and the results commit. The ledger records the
  hashes from before the rebase (mapping above).
