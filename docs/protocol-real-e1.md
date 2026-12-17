# Protocol E1: predeclared spot strategies on development folds (issues #1, #8)

Status: **preregistered**. This file and `experiments/edge/grid_e1.json` are committed before any
strategy in the grid is computed on market returns. The hash of that commit is written into every
ledger row. Every parameter is fixed in `grid_e1.json`; where this text and the JSON differ, the
JSON wins. Changes after the commit are dated amendments at the end of this file. Each amendment
says which outcomes had already been seen.

Sources: `docs/edge-review-codex.md` (section 4, "One batch of eight candidates", "Scoring and
uncertainty") and `docs/edge-review-agy.md` (sections 4 and 5, E1). Decisions are in
`docs/decisions/EDGE.md`.

## 1. Question and status of the evidence

Can a simple, predeclared long-only spot rule on Binance replay, with modelled costs and fills,
show a development net Sharpe that would make a later out-of-sample claim of 1.5 credible? The
2022-01 to 2026-06 test blocks are **development data**. The researchers already know this market
history, and both reviews chose candidates from published crypto studies. E1 therefore cannot
confirm anything. A positive answer only qualifies a rule for one frozen prospective evaluation
(2027, outside this batch). Every result is **conditional on the modelled costs**. Fees, spreads
and impact are the `envs_real` assumptions (`docs/decisions/DATA.md`) and were not calibrated
against quote data.

## 2. Data

- Panel: `experiments/data` build (Binance spot klines, `manifest.json`), outside git. Universe
  `pit20_union` (165 columns), eligibility `pit20`. A pair is tradable only in the months it is in
  the point-in-time top 20. Mandatory exits and listing-episode masks come from `envs_real`.
- Splits: the nine walk-forward folds of `experiments/data/splits.json`, used exactly as written.
  Fitting (the ridge, T07, T08, T10) uses each fold's `train` segment only, and labels must end
  inside it. `validation` is not used, because no trial has anything to tune. Each trial is
  evaluated on each fold's `test` block.
- Forbidden: 2026-07-01 to 2026-12-31 (`unused`) is never sampled, and 2027 (`final_test`) is never
  touched. The runner truncates every host array at 2026-07-01 00:00 UTC before anything else, so
  later rows are never in memory.

## 3. Grid: exactly ten selectable trials (K = 10)

Common clock for all trials. Each test block starts in cash at 1M USDT. It runs as consecutive
21-day cycles from the block start. Decisions are taken at 00:00 UTC on cycle days 0, 7 and 14,
which is the close of the previous hourly bar. Each target is worked for one hour by TWAP over the
twelve 5-minute bars of 00:00-01:00, with a one-bar delay, so eleven bars are active. After that
hour any unfilled parent is cancelled. Filled units are then held until the next decision. The
exception is a compulsory sale: once an asset leaves the monthly top 20, it is sold at TWAP pace
every hour until the position is gone. On cycle day 20 every hourly decision targets zero.

The last cycle of a block has R < 21 days. Its exit day is R−1, and a rebalance on cycle day k is
made only if R − k ≥ 7. If R < 7, no position is entered. Any position left at the block end is
valued at zero recovery. That loss is recorded separately as `terminal_residual_loss`. Wealth
carries forward within a block. Every block restarts at 1M.

**Codex's eight** (`codex_rank`): four scores × two gates.

| Id | Score (descending) | Gate |
|---|---|---|
| T01 / T02 | `ret_168h` (weekly momentum) | none / BTC 90d |
| T03 / T04 | `-ret_24h` (daily reversal) | none / BTC 90d |
| T05 / T06 | `-sigma_1d_30d` (low volatility) | none / BTC 90d |
| T07 / T08 | ridge forecast | none / BTC 90d |

- Candidates at a decision: eligible, with a present hourly bar, known, and every feature the score
  needs finite.
- Top 5 at 20% each. Unused slots stay in cash. Ties are broken by the remaining scores in the
  order above, then by symbol.
- BTC 90d gate: invest only if BTCUSDT's `ret_90d` is finite and > 0 at the decision row.
  Otherwise, including when BTC is missing, everything goes to cash.
- Ridge: the inputs are `ret_168h`, `ret_24h`, `sigma_1d_30d`, `taker_imb_24h` and `log adv_30d`.
  Each is converted to a within-date percentile rank centred at zero. The model is fitted on daily
  00:00 snapshots of the fold's training segment. The label is the next 7-day simple return less
  the sample mean. A forced exit stops the label at that exit's mark (then cash), and a
  listing-episode end gives −1 (full write-off). The objective is the date-averaged
  cross-sectional MSE plus 0.01‖b‖², with no intercept. Dates whose label crosses the training end
  are dropped. There is no penalty sweep.

**Gemini's two**:

| Id | Rule (all constants fixed in `grid_e1.json`) |
|---|---|
| T09 | Volatility-managed BTC/ETH trend-to-cash. Each of BTC and ETH gets the weight 0.5 × 1[`ret_90d` > 0] × min(1, 0.5 / (`sigma_1d_30d`·√365)). The rest stays in cash. |
| T10 | Ridge forecast (as T07) plus a convex optimizer that accounts for transaction costs. It maximizes μᵀw − (λ/2)Σ s²w² − Σ c\|w − w₀\| with λ = 2, diagonal weekly variance s² = 7σ_d², a linear cost c (fee + half spread + σ_d·√(0.2 V/ADV), capped), 0 ≤ w ≤ 0.2 and Σw ≤ 1. A no-trade band of 0.02 sits around current weights. There is no hyperparameter sweep. |

**Controls**, reported but never selectable: cash; equal weight over candidates, ungated and
BTC-gated; BTC hold and ETH hold, each with one entry on block day 0 and an exit on the block's last
day. **Matched benchmarks** `M_Txx` hold an equal weight over candidates, scaled to trial Txx's
target gross at each of its decisions (zero when it is in cash). They use the same schedule, costs
and exits. Active return = trial − matched benchmark.

## 4. Execution model (base)

`envs_real` is used unchanged with actual 5-minute fills. The fill price is the bar VWAP. A bar
without trades gives no fill, and each fill is capped at 1% of the bar's quote volume. The fee is
10 bps. Half spreads are 2 bps for BTC and ETH and 10 bps for the others. Impact is
σ_d·√(Q/ADV) on the hourly parent, capped at 0.10. The cost scale is 1, the delay one 5-minute bar,
the delisting haircut 1 (full), the maximum gross 1 and the initial value 1M USDT. Hours between
decisions "hold": no new parent order is placed, but compulsory sales and write-offs still apply.
The runner implements this as a decision that sets the parent to −q for assets that must be sold
and to 0 elsewhere. It is the same as the environment's `decide` with target = current units, but
avoids float rounding trades.

## 5. Stress grid

Each change is made alone, on all ten trials, all controls and all matched benchmarks, in all nine
folds: `cost_x2` (cost scale 2), `size_half` (0.5M), `size_double` (2M) and `delay_plus1`
(two-bar delay). None of these cells can select a trial. The only use of `cost_x2` is the veto in
section 8.

## 6. Ledger

`results/edge/e1/ledger.jsonl` has one row per (fold, strategy, stress cell). It is gzip-compressed
if it exceeds 5 MB. Each row holds the preregistration commit, the runner commit, the data
checksums (SHA-256 of `universe.json`, `manifest.json`, `splits.json` and the dense arrays read),
fold, strategy, stress cell and all parameters. It also holds the status and any failure text, the
ridge coefficients and sample counts, and the decisions with their targets, intended, filled and
unfilled notional and missed orders. Finally it holds hourly cost components summed per day (fee,
spread, impact, write-off loss), traded notional, daily gross exposure, end-of-day NAV and the daily
net and gross returns, all as recorded, nulls included. Infrastructure failures are rerun
identically and recorded as attempts. A missing series blocks the decision for that trial.

## 7. Statistics (`checks/e1_stats.py` → `checks/e1_stats.out`)

On the concatenated nine test blocks (1642 daily returns), and per fold and per regime:

- Net and gross annualized Sharpe √365·mean/SD. The 95% interval uses Lo's (2002) delta method with
  a Newey-West (Bartlett, 21 daily lags) long-run covariance of the mean and variance moments.
- Annualized return and volatility, total compounded return, maximum drawdown, and CVaR at 0.95 of
  daily losses L = −r (Rockafellar-Uryasev empirical, item C convention). Also turnover (traded
  notional / NAV, annualized), the cost breakdown, fill rate (filled / intended notional) and
  missed orders, write-off and terminal residual losses, mean gross exposure against the matched
  benchmark, active mean return and active Sharpe against the matched benchmark, and beta to BTC
  hold.
- Regimes: BTCUSDT `regime_trend` at the start of each day (bull, flat, bear), plus 2022-2023
  against 2024-2026H1.
- Deflated Sharpe ratio (Bailey and López de Prado 2014) with K = 10. It uses the variance of the
  ten trials' daily net Sharpe ratios, their skewness and raw kurtosis, and T = 1642. The
  cross-trial correlation matrix and variance are reported. DSR at K = 20, 50 and 100 is shown as
  sensitivity.
- PBO by CSCV over the **nine test blocks**: each 4/5 split of the blocks is used in both
  directions (252 splits). The in-sample best of the ten trials by net Sharpe is ranked out of
  sample with midranks, and PBO is the share of splits with logit ≤ 0. Sensitivity: the 18
  calendar quarters, C(18,9) = 48,620 splits.
- **Threshold for a credible 1.5.** It is fixed before results, so it does not depend on outcomes:
  SR* = 1.5 + Φ⁻¹(1 − 0.05/K)·√((1 + 1.5²/730)/Y), with Y = 1642/365 and K = 10. This gives
  **SR* = 2.716**, a one-sided 5% Bonferroni test across ten trials of SR ≤ 1.5 under the iid
  Gaussian planning standard error 0.472. For reference, at the same standard error the debiased
  point version 1.5 + E[max of 10]·SE gives 2.24, and Codex's 8-trial value is 2.68. Both reviews'
  range of about 2.1-2.7 is reproduced in `e1_stats.out`. Serial dependence would raise SR*. The
  HAC interval is reported to show by how much.

## 8. Decision rule (fixed now)

A trial is **promising** only if all of the following hold:

1. its base net Sharpe on the concatenated development blocks is ≥ SR* = 2.716;
2. its DSR with K = 10 is ≥ 0.95;
3. the batch PBO (nine-block CSCV) is < 0.2;
4. its net Sharpe at `cost_x2` is ≥ 1.0.

A trial with an undefined Sharpe, a failed run or a missing fold is not promising. If no trial is
promising, **the batch is reported as negative**. No change to the grid, the rule, the costs or the
data is allowed after results are seen. Any further idea is a new batch with its own
preregistration. K accumulates across batches, so a second batch of k trials is judged at
K = 10 + k. K = 10 is a lower bound on the search, because prior informal searches on this market
history cannot be reconstructed.

## 9. Tests required before the run (`experiments/edge/tests`)

No look-ahead: a decision is unchanged if the arrays are truncated after its hour, and unchanged if
future rows are perturbed. Ridge coefficients are unchanged if data after the training end are
perturbed. A reused ticker gets no inherited history or position. Delisting causes a full
write-off at haircut 1. Accounting reconciliation holds per hour and per day: the change in NAV
equals the mark-to-market P&L of held units plus fill P&L against the closing marks, minus fee,
spread, impact, write-off loss and terminal residual. Missed orders are reported as opportunity
cost, which is not a cash flow.

## Amendments

None.
