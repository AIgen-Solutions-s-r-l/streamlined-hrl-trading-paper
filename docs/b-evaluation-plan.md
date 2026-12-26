# Review item B: evaluation plan (proposal for the protocol freeze)

Status: **proposal** for step 3 of the review plan. Nothing here has been run. Numbers below are
design choices to be approved or changed before the freeze, not results or measurements.

## Preconditions

Before any outcome is produced:

- Fix the LSTM target alignment and fit scalers on training data only (`b-leakage-audit.md`, finding 4).
- Remove the true-regime input from the HRL arm (finding 2) and the full-sample rescaling.
- Fill orders after the signal bar, never at its close.
- Implement ELTRA, SPA and EOA (M1).
- Add a truncation test for every pipeline stage: cutting the data at *t* must not change any
  output up to *t*.

## Assets and data

- **Primary:** spot crypto, hourly, in USD(T). At each monthly rebalance, the 20 most traded pairs by
  median dollar volume over the previous 30 days, chosen from **all** pairs listed at that date,
  delisted ones included. BTC and ETH are also reported alone.
- A hand-picked list such as `CANDIDATE_POOL` is not acceptable. A source with delisted pairs must be
  identified first; its coverage is **unverified**. Without it, restrict claims to BTC and ETH.
- **Robustness (secondary):** a small set of liquid ETFs (SPY, QQQ, TLT, GLD), daily, reported
  separately.
- Each dataset gets a manifest: vendor, query, download date, row counts, SHA-256. Bars carry event
  time and availability time; joins are as-of on availability time.

## Split and walk-forward

| Segment | Period | Use |
|---|---|---|
| Development | 2019-01-01 to 2026-06-30 | Walk-forward, all tuning |
| Not used | 2026-07-01 to 2026-12-31 | May already have been seen; gap before the test |
| **Frozen final test** | 2027-01-01 to 2027-12-31 | Evaluated once |

- AlphaPulse's later walk-forward scripts already use crypto data up to mid-2026, so no past period
  can be certified as unseen. The final test is therefore prospective.
- Walk-forward: expanding training window from 2019; 6-month out-of-sample blocks from 2022-01 to
  2026-06 (9 folds). The last 6 months of each training window are validation, for early stopping
  and selection.
- Purge between segments: at least the label horizon plus the longest holding period. Feature windows
  may look back across a boundary; fitted statistics may not.
- Tuning budget: the same number of configurations for every learned method, each one logged.
  All configurations count in the deflated Sharpe ratio.
- Freeze: commit with code hash, configurations, seeds, universe rule and analysis script, tagged
  before 2027-01-01. Later changes are dated amendments. Data for the test year are not loaded into
  research code before the final run.
- A one-year wait is the cost of this design. An earlier release can report walk-forward results
  only, labelled as development evidence.

## Regimes on real data

- Labels are computed from data before the bar they label: trend = sign of the trailing 90-day
  return; volatility = above or below the expanding median of 30-day realized volatility. With a
  neutral trend band of ±10% this gives the six classes of ELTRA (the band is to be approved; the
  mapping to the simulator's states is M2).
- Named stress windows (March 2020, May 2022, November 2022), all in development data, are
  descriptive only.
- Report each regime with its number of independent episodes. No claim for a regime with fewer
  than three.

## Costs and slippage

Decision at the close of bar *t*, execution at the open of bar *t+1*. (This was the plan. M1's reference price is the close of bar *t*, which
is guaranteed to equal the next open only in the four rescaled scenarios: `docs/m1-results.md`, "Execution price".) Per order:

cost = fee + half spread + c · σ_daily · sqrt(order size / daily volume), as a fraction of notional.

| Input | Proposal | To do before the freeze |
|---|---|---|
| Fee | 10 bps taker (assumed) | Replace with the venue's schedule, dated |
| Half spread | 2 bps BTC/ETH, 10 bps others (assumed) | Calibrate on quote data from development |
| Impact coefficient c | 1 (assumed) | Calibrate or justify from literature |
| Participation cap | 1% of the bar's volume | Unfilled quantity carries over |
| Shorting | Funding or borrow actually charged at the time | Long-only if no history exists |

Sensitivity: all costs at 0.5×, 1×, 2×; delay of one and two bars. Gross results are never reported
without net results.

## Comparators, endpoint, inference

- Arms (M1): two-level HRL, three-level HRL, flat RL, the six v1 rules, buy and hold, flat.
- Primary endpoint (proposed): difference in net daily Sharpe ratio, two-level HRL against flat RL,
  on the frozen test.
- Uncertainty: paired stationary block bootstrap on daily returns; seeds (at least 10) summarized
  within method, not treated as extra market observations; Holm correction over the declared
  comparisons. Minimum effect size, non-inferiority margin and power simulation are set under M4.
- One year of daily data may be too little to detect a realistic difference. The power simulation
  must say so before the freeze, and a non-significant result is reported as inconclusive.
