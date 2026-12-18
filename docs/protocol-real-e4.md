# Protocol E4: predeclared delta-neutral funding/basis carry on development folds (issues #1, #8)

Status: **preregistered**. This file and `experiments/edge/grid_e4.json` are committed before any
strategy in the grid is computed on market returns. The hash of that commit is written into every
ledger row. Every parameter is fixed in `grid_e4.json`. Where this text and the JSON differ, the
JSON wins. Changes after the commit are dated amendments at the end of this file. Each amendment
says which outcomes had already been seen.

Sources: `docs/edge-review-agy.md` (E4, sections 2 and 5) and `docs/edge-review-codex.md` (carry
caveats, "Carry requires new data"). E1's protocol (`docs/protocol-real-e1.md`) supplies the
folds, statistics, ledger and decision-rule structure. The data and environment are
`experiments/data/build_perp.py` and `experiments/envs_carry/` (`docs/decisions/DATA.md`,
2026-12-17). Decisions are in `docs/decisions/EDGE.md`.

## 1. Question and status of the evidence

Batch E1 was negative: no long-only spot rule came near a credible 1.5 (best net SR 0.56). Gemini's
review named delta-neutral funding/basis carry as the only candidate it saw for a net Sharpe above
1.5. E4 asks: does a simple, predeclared spot-long / perp-short carry rule on Binance, with modelled
costs, fills, margin and liquidation, show a development net Sharpe that would make a later
out-of-sample claim of 1.5 credible?

As in E1, 2022-01 to 2026-06 is **development data**. The researchers know this market history,
including the broad level of funding rates, and the carry idea comes from published work. E4
therefore cannot confirm anything. A positive answer only qualifies a rule for one frozen
prospective evaluation (2027, outside this batch). Every result is **conditional on the modelled
costs and margin rules**: fees, spreads, impact and maintenance margin are the `envs_carry`
assumptions, not calibrated against quotes or Binance's tiered margin schedule.

Codex's review warns that carry carries crash and crowding risk that public archives may not show
(no exchange default, no auto-deleveraging, no outages, no predicted funding rate). Those risks are
**not modelled**. A positive development result would not remove them.

## 2. Data

- Panels: the spot build (as E1) and the USDⓈ-M perpetual build (`build_perp.py`,
  `manifest_perp.json`), outside git, loaded with
  `envs_carry.data.load_host(assets="pit20_union", eligibility="pit20", pit_k=20)`: 158 spot
  pairs that have a joined perpetual segment. The spot leg may be held only in months the pair is
  in the point-in-time top 20 (as E1). The perp leg may be held only on hours of a joined segment
  with a known mark and perp ADV.
- Splits: the nine walk-forward folds of `experiments/data/splits.json`, as in E1. No trial fits
  or tunes anything, so neither `train` nor `validation` is used. Each trial is evaluated on each
  fold's `test` block (2022-01-01 to 2026-07-01, 1642 days).
- Forbidden: 2026-07-01 to 2026-12-31 (`unused`) and 2027 (`final_test`). The runner cuts every
  host array at 2026-07-01 00:00 UTC before anything else. The T09 sleeve of C6 uses E1's loader,
  which cuts at the same instant.
- 2021 is not in any test block. Its funding regime can enter the results only through the
  trailing 7-day windows of the first days of 2022.

## 3. Grid: exactly six selectable trials (K = 16 cumulative)

**Accounts.** Each strategy is a book with one spot USDT pool. Each asset has an `envs_carry`
sub-account: spot units plus an isolated futures wallet. Before each hour the wrapper moves pool
cash into the sub-accounts that need it. After the hour all sub-account spot cash is swept back to
the pool. Transfers are free, as on Binance.

**Sizing.** A hedged name with weight w gets spot notional n = 0.95 · NAV · w / (1 + 1/L) and a
perp short of the same number of units. L is the perp leverage (1 in the base cell), so the wallet
holds n/L. The other 5% of NAV stays in the pool as a reserve for margin top-ups. An unhedged name
gets n = 0.95 · NAV · w. NAV is the pool plus every sub-account's spot value and wallet.

**Clock.** Decisions are taken at 00:00 UTC, the close of the previous hourly bar, as in E1. Fills
happen in the next hour at each market's VWAP, capped at 1% of the hour's quote volume, as in
`envs_carry`. A decision's targets are re-issued for four hourly decisions (the working window).
Cash freed by a reduction is available from the next hour, so the window lets it fund increases.
After that the book holds. Holding keeps units and closes ineligible legs. It uses a `hold` flag
added to `envs_carry.step` before any backtest; the flag is off by default and changes nothing
else.

- A name held before and after a decision is re-targeted only if its notional is more than 10%
  away from target, or its wallet is below 0.8 × perp notional / L.
- Every hour, a held name whose wallet is below its margin (|units| × mark / L) gets the deficit
  from the pool (pro rata if the pool is short).
- Every hour, a held name whose spot or perp leg is not eligible is exited on both legs.
- On the block's last day every hourly decision targets 0. Anything left after the last hour is
  valued at mark less 10% of each leg's notional. The charge is `terminal_residual_loss`.
- Each test block starts in cash at 1M USDT. Wealth carries within a block. Every block restarts.

**Signals** (feature row h of the decision hour, `FEATURES.md` perp section). A funding rate
settled at the close of hour k enters row k + 1.

- `f7_ann` = `funding_sum_7d` × 365/7, the trailing 7-day funding, annualized;
- `f24` = `funding_sum_24h`;
- `basis` = `basis_mean_24h`;
- `perp_adv` = `perp_adv_30d`.

A candidate is spot- and perp-eligible and known at h, with every signal its rule needs finite.
Ranking is by `f7_ann` descending, then by `perp_adv` descending, then by symbol.

| Id | Rule | Reason for the constants |
|---|---|---|
| C1 | BTC and ETH hedged, 50% of deployable capital each, always on. Decisions on block days 0, 7, 14, … with the band. | Simplest carry: majors only, no selection. |
| C2 | Candidates with `f7_ann` > 0.10. Top 10 at 10% each, unused slots in cash. Weekly decisions (block days 0, 7, 14, …). Names not selected are exited. | 0.10 is just below Binance's default funding of 0.01% per 8 h (10.95%/yr), so the filter drops compressed or negative funding. N = 10 is half the top 20. |
| C3 | Daily decisions with hysteresis. A held name stays while `f7_ann` ≥ 0.05. A new name needs `f7_ann` > 0.15. Held names keep their slots, and free slots go to new names by rank. N = 10 at 10%. | 0.15 and 0.05 bracket C2's 0.10. The band cuts turnover against the ~0.7% round trip of a hedged alt position (fees, spreads, both legs, in and out). |
| C4 | C3, but a new name also needs 0 ≤ `basis` ≤ 0.01. | A perp at a discount is shorted cheap and loses as the basis converges. A 24 h mean premium above 1% marks a crowded squeeze. |
| C5 | C3 with liquidity limits and a funding exit. Candidates also need `perp_adv` ≥ 25M USDT/day and `f24` ≥ 0. Each name's notional is capped at 0.5% of `perp_adv`. At every hour, a held name with `f24` < 0 is exited on both legs. It may re-enter only at a later daily decision. | Exit when shorts paid over the last 24 h. Keep each leg small against perp liquidity. |
| C6 | 50% C3 (on `envs_carry`) + 50% E1's T09 (volatility-managed BTC/ETH trend-to-cash, E1's grid and execution on `envs_real`). The split is set at each block start and is not rebalanced within a block. Daily NAV is the sum of the two sleeves. | Carry and trend should pay in different regimes. One predeclared mix, no weight search. |

**Controls**, reported but never selectable:

- `X_cash`: cash.
- `X_spot_ew`: unhedged equal-weight spot over all candidates, weekly, with the band.
- `X_btc`: BTC spot, entered on block day 0 and held.
- `X_hedged_ew`: always-on hedged equal weight over all candidates, with no funding filter,
  weekly, with the band.

## 4. Execution model (base)

`envs_carry` defaults, except the delisting haircut, which is 1 as in E1. The costs are:

- spot fee 10 bps;
- perp fee 5 bps (**taker, primary**);
- half spreads 2 bps for BTC and ETH and 10 bps for others, on both legs;
- square-root impact per leg and hour on that leg's ADV, capped at 0.10;
- participation 1%, with legs coupled.

Margin and listing:

- perp leverage 1, maintenance margin 1%;
- liquidation on the hour's mark high, for the position before and after the fills and again
  after funding (`envs_carry`);
- funding accrues to the position held at the funding time, at the published interval (8, 4, 2 or
  1 h; interval changes as published);
- a spot listing-episode end writes off the spot holding;
- a joined-segment end (dead contract, delisting, contract change) settles the perp at its last
  mark;
- a name that loses either leg's eligibility is exited on both legs.

## 5. Stress grid

Each change is made alone, on all trials and controls, in all nine folds. None of these cells can
select a trial. The only use of `cost_x2` is condition 4 of the rule.

| Cell | Carry books | T09 sleeve of C6 |
|---|---|---|
| `cost_x2` | cost scale 2 | cost scale 2 |
| `maker` | perp fee 2 bps | unchanged |
| `funding_delay` | each settled rate is paid at the next funding time of its segment, on the position held then. A segment's last rate is never paid. Signals are unchanged. | unchanged |
| `margin_half` | perp leverage 2 (wallet = notional / 2, sized with L = 2) | unchanged |
| `size_half` | 0.5M | 0.25M |
| `size_double` | 2M | 1M |

## 6. Ledger

`results/edge/e4/ledger.jsonl` has one row per (fold, strategy, stress cell), gzip-compressed if
it exceeds 5 MB. It also has one context row per fold, holding dates, the BTC regime and aggregate
funding per day. Each run row holds:

- the preregistration commit, the runner commit and whether the runner tree was dirty;
- the data id (SHA-256 of the spot and perp meta and of every dense array read);
- fold, strategy, cell and parameters;
- status, attempt and failure text;
- the decisions, with day, hour, target names and notionals;
- daily series: net and gross return, NAV, funding, spot / perp / basis P&L, spot and perp costs,
  liquidation loss, insurance, write-off loss, traded notional, turnover, spot and perp exposure,
  max |delta| / NAV, margin top-ups, hours under margin and liquidations;
- the maximum hourly accounting residual, the terminal residual and the liquidation count.

Infrastructure failures are rerun identically and recorded as attempts.

## 7. Statistics (`checks/e4_stats.py` → `checks/e4_stats.out`)

The same definitions as E1 apply (E1's functions are imported), on 1642 concatenated daily returns.

- Net and gross Sharpe, with HAC (Lo, Newey-West, 21 lags) 95% intervals.
- Return, volatility, max drawdown and CVaR 0.95.
- Turnover.
- Funding / basis / cost breakdown.
- Margin events and liquidations.
- Per fold and per regime. Regimes are BTC trend bull, sideways and bear, and positive or
  non-positive aggregate funding at each day's start. Periods are 2022 against 2023-2026H1.
- **DSR with K = 16.** V is the variance of the daily net Sharpe ratios of all sixteen trials: E1's
  ten from its ledger plus these six. Each trial uses its own skewness and kurtosis, with
  T = 1642. K = 20, 50 and 100 are sensitivities.
- **PBO** by CSCV over the nine test blocks with the six E4 trials (252 splits). Sensitivity: 18
  quarters.
- **Threshold:** SR* = 1.5 + Φ⁻¹(1 − 0.05/16) · √((1 + 1.5²/730) / (1642/365)) = **2.7912**.

## 8. Decision rule (fixed now)

A trial is **promising** only if all of the following hold:

1. its base net Sharpe on the concatenated development blocks is ≥ SR* = 2.7912;
2. its DSR with K = 16 is ≥ 0.95;
3. the batch PBO (nine-block CSCV, six trials) is < 0.2;
4. its net Sharpe at `cost_x2` is ≥ 1.0;
5. no liquidation occurs in any of its base-cell runs.

A trial with an undefined Sharpe, a failed run or a missing fold is not promising. If no trial is
promising, **the batch is reported as negative**. No change to the grid, the rule, the costs or the
data is allowed after results are seen. K becomes 16 + k for a later batch of k trials.

## 9. Tests required before the run (`experiments/edge/tests/test_e4.py`)

- **Look-ahead:** targets at a decision are unchanged if host arrays are truncated after the
  decision hour or future rows are perturbed. A funding rate settled at the close of the decision
  hour does not affect that decision (publication lag).
- **Accounting:** per hour and per book, the change in NAV (pool + sub-accounts) equals spot P&L
  plus perp P&L plus funding, minus spot and perp costs, minus liquidation loss, plus insurance,
  minus write-off.
- **Hedge neutrality:** a hedged book's net delta stays near zero under large price paths.
- **Liquidation:** a short liquidated at leverage 5 under a squeeze, with the wallet lost and the
  spot leg kept. No liquidation at leverage 1 under the same path with top-ups.
- **Delisting:** a dead contract (segment end) forces an exit of both legs. A spot listing end is
  a full write-off.
- **Funding:** the `funding_delay` transform moves each rate to the next event of its segment.
- The `hold` flag keeps units exactly and closes ineligible legs.

## Amendments

**A1 (2026-12-18, after all preregistered outcomes had been seen; the decision is unchanged).**
The preregistered run is the result, and the decision rule is applied to it alone. After the
results were read, the largest daily moves of the hedged books came in offsetting pairs on
consecutive days (C1: −1.41% on 2023-02-24, +1.44% on 2023-02-25). The cause is four whole days
with no mark-price kline in the archive for BTCUSDT (2022-07-31, 2022-10-02, 2023-02-24,
2026-06-29) and three for ETHUSDT. The perp kept trading on those days. `envs_carry` forward-fills
the mark within the segment, so the perp leg was valued at a stale mark for up to 24 hours. Over
all joined columns, 0.27% of the hours with perp trades in 2022-2026H1 have no mark. One
**post-hoc diagnostic** is added, and it is not part of the rule: the base and `cost_x2` cells
are rerun with a missing mark replaced by the perp trade close of that hour (trade high and low for
the liquidation path), `run_e4.py --diag-mark-fill`, written to `results/edge/e4/diag_markfill/`.
It cannot promote or demote a trial.
