# Protocol E5: E4's C1 on corrected marks, in excess of T-bills (issues #1, #8)

Status: **preregistered.** This file and `experiments/edge/grid_e5.json` are frozen when the pull
request that adds them is merged on `v2`. That merge commit is the preregistration commit. A
separate task runs the batch after the merge and writes the hash into every ledger row. The pull
request computes no strategy return, not even as a check. Every parameter is fixed in
`grid_e5.json`. Where this text and the JSON differ, the JSON wins. Changes after the merge are
dated amendments at the end of this file. Each amendment says which outcomes had already been seen.

Programme: [`docs/autoresearch.md`](autoresearch.md). Sources:

- [`docs/e4-results.md`](e4-results.md), §7 point 4: fix the marks, preregister at K ≥ 17, and
  report against a safe yield;
- [`docs/protocol-real-e4.md`](protocol-real-e4.md): rule, execution and statistics, all
  unchanged except where stated;
- `docs/edge-review-codex.md` and `docs/edge-review-agy.md`: carry risks that are not modelled.

Numbers fixed here come from [`checks/e5_prereg.out`](../checks/e5_prereg.out) and
[`experiments/data/gap_audit.json`](../experiments/data/gap_audit.json).

## 1. Question, and why this is not independent evidence

Does E4's C1 meet a preregistered rule at K = 17 when it is measured properly? C1 holds BTC and
ETH, spot long and perp short, always on. "Properly" means three things:

- on marks without the archive's gaps;
- with the Sharpe ratio in excess of a risk-free rate, on all committed capital;
- under stated risk stresses.

**This is not independent evidence.** The same rule, with the same parameters, on the same nine
folds and with the same corrected marks, was already computed after E4's results were seen: E4
amendment A1, net SR 6.27 [4.11, 8.43] against zero (`docs/e4-results.md` §8). The researchers
know that series. E5 can add only three kinds of new information:

1. the return **in excess of the 3-month T-bill**, which E4 did not measure;
2. the decision at K = 17 under a rule that is fixed before the excess series is computed;
3. the **risk stresses** (section 6), which E4 did not have.

A pass would therefore qualify C1 only for a frozen prospective test (2027, the author's decision;
`docs/autoresearch.md` §4). It would not confirm an edge.

**Expected outcome, stated before the run.** E4 published C1's base return as 2.42% a year
against zero, and 11.43% over the nine blocks with or without the mark fix. Over the same 1,642
days, the 3-month T-bill rate as known on each day averages **4.08% a year** (2.03% in 2022, then
5.21%, 5.11%, 4.17% and 3.69%; `checks/e5_prereg.out` §2). The difference of these published
means is −1.66 points a year. This is arithmetic on published numbers, not a computed excess
series, but it makes a **negative mean excess return likely**. If so, D1 fails conditions 1, 2,
4 and 6 of the rule. The batch is preregistered anyway, for two reasons:

- the programme requires every hypothesis to be decided by its own rule, not by expectation;
- a decided negative closes the C1 question that E4's defect left open.

The cost is one trial (K = 16 → 17).

## 2. Data

- **Panels:** as E4: the spot build and the USDⓈ-M perpetual build, outside git. The loader is
  `envs_carry.data.load_host(assets="pit20_union", eligibility="pit20", pit_k=20,
  mark_rule="trade_fill", end_hour=hour_index("2026-07-01"))`. With `end_hour`, rows at or after
  2026-07-01 00:00 UTC are never read from disk.
- **Folds:** the nine test blocks of `experiments/data/splits.json` (2022-01-01 to 2026-07-01, 1,642
  days), as E4. No train or validation segment is used, because nothing is fitted.
- **Forbidden:** 2026-H2 and 2027 are never loaded.

### 2.1 The mark fix (shared data layer, `experiments/envs_carry/data.py`)

**Rule `trade_fill` (the new default).** Some hours of a joined segment have no mark-price kline in
the archive. In such an hour, if the perp traded, its trade close is used as the mark close, and
its trade high and low are used as the mark high and low (the liquidation path). If the perp did
not trade, the last mark of the segment is carried. The rule is causal, because a trade kline of
hour h is published at the close of h, just as the mark kline it replaces.

Each row carries a flag `p_mark_src`:

| Value | Meaning |
|---|---|
| 0 | published |
| 1 | trade close |
| 2 | carried |
| 3 | unknown |
| −1 | outside a segment |

The legacy rule `ffill` (carry for every missing hour) stays selectable. E4's loader requests it
explicitly. The arrays of E4's preregistered run are byte-identical before and after the change:
the host-array fingerprint is `1c8d48d72fc4c0a4` in both (`docs/decisions/DATA.md`).

For BTCUSDT and ETHUSDT, the arrays under `trade_fill` equal those of E4's post-hoc
`--diag-mark-fill` run. This is tested in `experiments/edge/tests/test_e5_prereg.py`. Over the
whole universe, they differ in a single contract (币安人生USDT), and only in `p_ok`: 744 hours at
the start of its segment, where a mark is now known from trades.

### 2.2 Audit of every other gap of the same kind

`experiments/data/audit_gaps.py` writes `experiments/data/gap_audit.json`. The script counts gaps
only: it reads no strategy and computes no return, and it reads only rows before 2026-07-01. Counts
are hours (column × hour). "Held" means the hours of a joined segment in a month where the pair is
in the point-in-time top 20, i.e. where a book may hold both legs.

| Gap | Dev panel (to 2026-06) | Test blocks | Test blocks, held | BTCUSDT | ETHUSDT | Rule |
|---|---:|---:|---:|---:|---:|---|
| Mark missing, perp traded | 17,458 | 12,082 | 2,328 | 96 | 72 | **filled** from the trade close, high and low of the hour (`trade_fill`); flag 1 |
| Mark missing, perp not traded | 24 | 24 | 24 | 0 | 0 | last mark of the segment carried; flag 2. No price information exists for that hour. |
| Mark high or low missing, close present | 0 | 0 | 0 | 0 | 0 | — |
| Spot bar missing (in a spot episode) | 10,303 | 4,477 | 260 | 2 | 2 | spot leg valued at its last close in the episode, no spot fill that hour (as published, `envs_real`); flag `s_mark_src` = 2 |
| … of which the perp traded | 2,485 | 862 | 40 | 2 | 2 | as above. For BTC and ETH these are 2023-03-24 12:00-13:59 UTC, a Binance spot outage. |
| Perp bar missing (no trades) | 8,502 | 8,333 | 1,483 | 1 | 1 | no perp fill that hour; the mark is used for valuation |
| Premium index missing | 19,684 | 10,769 | 2,050 | 72 | 72 | not filled; feature windows skip NaN (`perp_features.py`). D1 uses no premium. |
| Funding event missing (implied by the published interval) | 70 events | 68 | 3 | 0 | 0 | not filled: a missing event pays nothing; count flagged per hour (`p_funding_missing`) |

The whole UTC days without a mark kline in the test blocks are:

- BTCUSDT: 2022-07-31, 2022-10-02, 2023-02-24 and 2026-06-29;
- ETHUSDT: 2022-10-02, 2023-02-24 and 2026-06-29.

These are the days of E4's amendment A1, and all of them are now filled from trades. One contract,
币安人生USDT, has 4,186 test-block hours without a mark (its mark archive is mostly absent). It is
not a D1 name.

Spot and perp gaps are not filled with an invented price. The only fill uses the same market's own
trade price in the same hour. A spot gap while the perp traded (2 hours for BTC and ETH) still
values the spot leg at a close up to 2 hours old. This is stated, not corrected.

## 3. The trial (K = 17)

Exactly **one** selectable trial:

| Id | Rule |
|---|---|
| D1 | E4's C1, unchanged: BTCUSDT and ETHUSDT hedged, 50% of deployable capital each if a candidate (else that half in cash), always on. Decisions on block days 0, 7, 14, … with the 10% no-trade band. |

`grid_e5.json` copies E4's `execution` and `portfolio` sections verbatim, and a test checks that
they are equal. The copied parameters are:

- 1M USDT per block;
- 95% deployable;
- perp leverage 1 with a 5% reserve for hourly top-ups;
- four-hour working window;
- spot fee 10 bps, perp taker 5 bps, half spreads 2 bps, square-root impact capped at 10%;
- 1% participation;
- 1% maintenance margin;
- full delisting haircut;
- terminal residual charge of 10%.

The only change from E4 is the data rule of §2.1. Controls are reported but cannot be selected:
`X_cash` (its excess return is −rf) and `X_btc`.

## 4. Execution

E4 §4 applies unchanged. The model has no exchange default, ADL, outage, depeg or interest on idle
USDT, except where a stress cell (section 6) adds one.

## 5. Primary metric: Sharpe in excess of the T-bill, on all committed capital

- **Capital:** NAV, i.e. the pool's USDT (including the 5% reserve and any idle half), plus spot
  units at the spot mark, plus every futures wallet. The daily return is r_D = NAV_D / NAV_{D−1} −
  1 over UTC days, nine blocks concatenated, with the terminal residual charge on each block's last
  day (as E4).
- **Risk-free rate:** the U.S. Treasury's official *Daily Treasury Bill Rates*, column "13 WEEKS
  COUPON EQUIVALENT" (the investment yield of the 3-month bill, actual/365). The source is
  `home.treasury.gov`, one CSV per month from 2021-12 to 2026-06. The files are committed under
  `experiments/data/riskfree/`, with SHA-256 and URLs in `manifest.json` (accessed 2026-12-18).
  The source publishes no checksum, so the checksum is of our download. Only months before 2026-07
  were requested.
- **As known on each day:** the rate used for UTC day D is the last rate dated D − 2 or earlier.
  Treasury publishes the US-afternoon closing bid in the evening, Eastern Time, which can fall
  after 00:00 UTC of the next day. A rate dated D − 1 could therefore be unknown when D starts,
  while one dated D − 2 cannot. rf_D = rate / 100 / 365, every calendar day.
  `experiments/data/riskfree.py`, tested in `experiments/data/tests/test_riskfree.py`.
- **Cash in the strategy earns nothing.** Idle pool USDT, the reserve and the futures wallets
  receive no interest. Binance pays none on futures wallets or on spot USDT unless it is moved to a
  separate earn product, which the rule does not do. So the excess return charges the strategy the
  T-bill rate on all its capital, including the half that sits as margin.
- **USDT = USD at par** in every cell except the depeg stresses.
- **Primary:** excess net Sharpe = √365 · mean(e) / SD(e), with e_D = r_D − rf_D (ddof 1).
- **Also reported:** the net Sharpe **against zero**, computed exactly as in E4, and every E4
  secondary statistic (gross Sharpe, return, volatility, max drawdown, CVaR 0.95, funding / basis /
  cost breakdown, margin events, per block and per regime) for both series.

## 6. Stresses (fixed now)

Each stress is applied alone, to D1 and the controls, in all nine folds. No stress cell can promote
D1. Each cell states its own **fragile** condition, and D1 must not be fragile in any of them to
pass the full rule (§8, condition 7). The event dates are chosen by rules on BTC prices, not on any
D1 return. Choosing them adversarially is the purpose of a stress.

The cells:

- `cost_x2`: cost scale 2 on every leg. Used by condition 4 only.
- `usdt_depeg_recover`, USDT/USD = **0.90 for 7 days** (D0 to D0 + 6), then 1.00. D0 is the UTC day
  of the largest one-day fall of the BTCUSDT spot close, 2022-01-01 to 2026-06-30. The excess
  return is computed on USD NAV = USDT NAV × USDT/USD. The book holds through.
  - Size: about twice the largest USDT discount reported since 2019 (about −5%, May 2022; reported
    in the press, **unverified** here).
  - Fragile if the excess net SR is below 1.0 or the cumulative excess return is ≤ 0.
- `usdt_depeg_loss`: USDT/USD = **0.95 from D0 to the end of D0's block**. Half of the 0.90 depeg
  is never recovered, as in a redemption at a discount.
  - Fragile: as above.
- `outage`: in every block, the exchange is down **for 24 hours**, starting at the close of hour
  H* − 1. H* is the hour of the block's largest absolute hourly change of the BTCUSDT perp mark
  close, excluding the first and last day of the block. During the outage:
  - there are no fills, decisions, top-ups, transfers or sweeps;
  - funding accrues and liquidation is checked;
  - each hour's mark range is widened to at least ±25% of each name's last pre-outage mark close
    (a wick in each direction).
  - Fragile if any liquidation occurs, or the excess net SR is below 1.0, or the cumulative excess
    return is ≤ 0.
- `adl`: in every block, the perp shorts are closed by auto-deleveraging at H_adl. H_adl is the hour
  of the largest 24-hour fall of the BTCUSDT perp mark close, excluding the first and last two days
  of the block.
  - The shorts close at that hour's mark close, with no fee, spread or impact. ADL hits profitable
    positions opposite bankrupt ones, so in a crash it hits shorts.
  - The spot legs are kept unhedged. **No short may be reopened for 24 hours** (the re-hedging
    delay), and spot is not traded either.
  - The hedge is then restored by the normal rule, with its costs.
  - Fragile if the excess net SR is below 1.0 or the cumulative excess return is ≤ 0.
- `exchange_loss`: **20% of every balance at the exchange is lost** at 00:00 UTC of D0. Pool, spot
  units and wallets are each multiplied by 0.8, and the book continues by its rule.
  - Also reported: L*, the loss fraction at D0 that makes the base cell's cumulative excess return
    zero.
  - Fragile if the cumulative excess return is ≤ 0 (equivalently L* < 0.20) or the excess net SR
    is below 1.0.
  - 20% is a stated choice, not an estimate. Customers of failed exchanges (Mt. Gox 2014, FTX 2022)
    lost most or all of their balances for years. One partial loss in 4.5 years is a mild version.
- `funding_2022`: every BTCUSDT and ETHUSDT funding event in the test blocks pays **the 2022 rate
  of the same contract at the same UTC hour and day of year**. 29 February uses 28 February 2022.
  An event with no 2022 counterpart pays 0. Prices, fills and eligibility are unchanged.
  - Fragile if the excess net SR is below 1.0 or the cumulative excess return is ≤ 0. E4 reported
    C1's funding at 1.26% a year on NAV in 2022.

These stresses are hypothetical paths, not estimates of probability. They answer one question:
does the result survive events of this kind?

## 7. Statistics (same code as E4)

The functions of `checks/e1_stats.py` are imported unchanged, on 1,642 daily returns.

- Excess and zero-based net Sharpe with **HAC 95% intervals** (Lo's delta method, Newey-West, 21
  lags).
- **SR\* at K = 17** = 1.5 + Φ⁻¹(1 − 0.05/17) · √((1 + 1.5²/730) / (1642/365)) = **2.8006**
  (`checks/e5_prereg.out` §1).
- **DSR with K = 17.** V is the variance (ddof 1) of 17 daily Sharpe ratios. Sixteen of them are
  the published trials against zero, from their ledgers, base cell. The seventeenth is D1's excess
  Sharpe. D1 uses its own skewness and kurtosis, with T = 1642.
  - Earlier trials are not re-scored against the T-bill, because their published rule used zero.
  - Sensitivities: V with D1 against zero; K = 20, 24, 50, 100.
- **PBO is undefined for one trial.** CSCV ranks trials inside a batch, and a batch of one has no
  ranking. PBO is **replaced, not dropped**, by condition 3 below (block consistency).
  - The reason: with no selection inside the batch, what remains of PBO's risk is that the result
    rests on a few periods. Condition 3 tests exactly that.
  - It does not make the rule easier. Dropping PBO would leave four conditions; the replacement
    keeps five. Under independent coin flips per block, condition 3a alone passes with probability
    0.090 (`checks/e5_prereg.out` §3), and 3b adds a leave-one-block-out bound.

## 8. Decision rule (fixed now)

D1 passes **statistically** only if all of the following hold:

1. its base **excess** net Sharpe on the concatenated blocks is ≥ **SR\* = 2.8006**;
2. its DSR (K = 17) on the excess series is ≥ 0.95;
3. **block consistency** holds:
   - (a) its mean daily excess return is > 0 in at least 7 of the 9 test blocks; and
   - (b) each of the nine leave-one-block-out excess net Sharpe ratios is ≥ 1.5;
4. its excess net Sharpe at `cost_x2` is ≥ 1.0;
5. no liquidation occurs in any base-cell run.

Two further conditions make the **full rule**:

6. **economic relevance:** the mean excess return is **≥ 2.0% a year** on committed capital. Below
   that, a statistical pass is reported as **"passes, not useful"**.
   - The reason: the capital sits at one exchange, and the backtest does not model that
     counterparty risk.
   - Stated assumption (not an estimate): a 2% annual probability of an exchange failure with total
     loss is an expected loss of 2% a year. An excess return below it does not pay for the risk
     that the T-bill alternative does not carry.
   - The threshold does not depend on any E5 output.
7. **robustness:** no stress cell of §6 is fragile by its own condition. Otherwise a statistical
   pass is reported as **"passes, fragile under ⟨cells⟩"**.

D1 is frozen for a prospective evaluation only if it passes the full rule (1-7). Two outcomes fail
D1 and the batch is reported as negative:

- an undefined Sharpe, a failed run or a missing fold;
- a failure of any of conditions 1-5.

No change to the trial, the costs, the data rule, the rate, the stresses or any threshold is
allowed after the excess series is computed. K becomes 17 + k for a later batch of k trials, never
above 24.

## 9. Ledger and outputs (for the run task)

`results/edge/e5/ledger.jsonl(.gz)` holds one row per (fold, book, stress cell), plus a context row
per fold. The fields are E4's, plus the following:

- the daily risk-free return and the rate date used for each day;
- USDT/USD for each day (the depeg cells);
- the stress parameters, with D0, H* and H_adl;
- the counts of `p_mark_src` 1 and 2 hours used.

`run.json` records:

- the preregistration (merge) commit, the runner commit and whether the tree was dirty;
- the data id (SHA-256 of every array read), the risk-free manifest SHA-256 and `mark_rule`;
- `end_hour`.

The statistics go to `checks/e5_stats.py` → `checks/e5_stats.out`, and the results to
`docs/e5-results.md`. After the run, `results/edge/trials.json` gains D1 with K = 17.

## 10. Tests required before the run (`experiments/edge/tests/test_e5.py`, run task)

- E4's look-ahead, accounting, hedge, liquidation, delisting and `hold` tests pass with
  `mark_rule="trade_fill"`.
- Every stress transform is tested on synthetic paths:
  - the depeg multiplies USD NAV on exactly the stated days;
  - the outage freezes fills, top-ups and transfers for exactly 24 hours, and widens the mark range;
  - ADL closes the short at the stated hour without costs and blocks re-entry for 24 hours;
  - the exchange loss scales every balance by 0.8 at D0;
  - the funding replay maps day of year and hour, including 29 February.
- The event-date rules (D0, H*, H_adl) use only BTC prices of their own block and cannot depend on
  any book.
- The risk-free series used equals `riskfree.daily_returns` on the block days.

Already in this pull request: `experiments/envs_carry/tests/test_mark_rule.py` (rule, causality,
flags, the four BTC days, `end_hour`), `experiments/edge/tests/test_e5_prereg.py` (grid equals E4's
C1, SR*, stresses each state fragility, loader equals the E4 diagnostic for BTC and ETH),
`experiments/data/tests/test_riskfree.py`, and `experiments/edge/tests/test_trials_index.py`.

## Amendments

**A1, 2026-12-18: readings fixed with the runner, before any E5 return was computed.** No
outcome had been seen: no E5 return, no excess series, no stress result, and none of the event
dates D0, H\* or H_adl had been computed on market data. This amendment is committed together with
the runner (`experiments/edge/e5.py`, `run_e5.py`) and its tests (`tests/test_e5.py`). It changes
no trial, rule, cost, data rule, rate, stress size or threshold. It fixes how the text is read
where the text leaves a choice; where there was a choice, the reading harder for D1 is taken.

1. *Preregistration commit:* the merge commit `b89bc9f` of pull request #39 on `v2` (the commit
   that adds `grid_e5.json` in first-parent history). Every ledger row records it.
2. *Cumulative excess return* (the stress cells' fragility, L\*): the compounded return over the
   nine blocks concatenated minus the compounded T-bill return over the same days,
   ∏(1 + r_D) − ∏(1 + rf_D). E4's "total" compounds the nine blocks the same way.
   *L\** = 1 − ∏(1 + rf_D) / ∏(1 + r_D) on the base cell: the loss at D0 that scales the
   book's wealth by (1 − L) and leaves the cumulative excess at zero. It is exact if the book's
   later returns do not depend on its size; the `exchange_loss` cell (L = 0.20) is simulated
   and reported next to it, so the approximation is visible.
3. *USDT/USD at a block start* (depeg cells). Each block starts with 1M USDT. Its USD value is
   taken at the rate of the day before the block's first day, as the cell defines that rate for
   this block. In `usdt_depeg_recover` the 7-day episode is one calendar event and may span a
   block boundary. In `usdt_depeg_loss` the rate is 1.00 in every block other than D0's, so the
   next block starts at par: the loss is booked once and never recovered.
4. *"Largest absolute hourly change"* (H\*) is the relative change |M_h / M_{h−1} − 1| of the
   BTCUSDT perp mark close of bar h. The largest 24-hour fall (H_adl) is the most negative
   M_h / M_{h−24} − 1. Ties go to the earliest hour. A bar's day is the UTC day it opens in.
5. *Outage.* The decisions whose fills fall in bars H\* … H\* + 23 are frozen: decision hours
   H\* − 1 … H\* + 22. In those bars neither leg has a fill price, so nothing trades. No pool
   cash is given to a sub-account, the wallets' excess is not released, and nothing is swept.
   A decision due in the outage, including a last-day exit decision, is skipped. A working
   window keeps counting its hours. The widened mark range applies to bars H\* … H\* + 23, from
   the mark close of bar H\* − 1.
6. *ADL.* At the close of bar H_adl every perp short of every book is set to zero at that bar's
   mark close, at which the wallet is already marked, so the close moves no NAV and costs
   nothing. Decisions at H_adl … H_adl + 23 trade nothing: no short is opened and no spot is
   traded. At H_adl + 24, a hedged book whose short was closed re-targets every name to the
   rule's target. The 10% band is not applied there, because the band would leave the spot
   unhedged and the protocol requires the hedge to be restored. This is the costlier reading.
   The working window and costs are as usual.
7. *Exchange loss.* At 00:00 UTC of D0 (before the decision of that hour), the pool, spot units,
   wallets and perp positions of every book are multiplied by 0.8. Scaling the perp positions
   too is what the grid states ("positions stay hedged, scaled").
8. *Funding replay.* "Same day of year" maps by calendar month and day: that is what the rule
   for 29 February implies. An event is a finite published rate in a joined segment. Its 2022
   counterpart must be an event of the same contract at the mapped hour, otherwise it pays 0.
9. *Conditions.* Condition 5 counts D1's nine base-cell runs. Condition 7 covers the six cells
   that state a fragile condition. `cost_x2` enters condition 4 only. A stress cell's
   "excess net SR" is computed like the primary metric, on that cell's 1,642 daily returns in
   USD minus rf.
10. *Ledger field "p_mark_src 1 and 2 hours used".* Per run: the name-hours in which the book
    held a perp position valued at a mark of that source. Per block, in the context row: the
    rows of BTCUSDT and ETHUSDT with each source.
11. *Checked against the adversarial review* (`docs/autoresearch-review-1.md` §5, merged on `v2`
    before the run; no outcome seen):
    - The review's wealth ratio ∏(1 + r_D) / ∏(1 + rf_D) − 1 has the same sign as item 2's
      difference, so it gives the same fragility verdicts. Both are reported.
    - The exchange-loss veto uses the simulated `exchange_loss` cell (cumulative excess ≤ 0, or
      excess SR < 1.0), not L\*, so a loss exactly at break-even counts as fragile.
    - The loss is charged on the balances held at 00:00 UTC of D0, and the shorts are scaled
      too (item 7).
    - No depeg recovery is booked at a block reset (item 3).
    - The ADL re-hedge overrides the band (item 6).
    - Funding is mapped by calendar date (item 8).
    - D0 is one date for all blocks, as the grid states; H\* and H_adl are per block.
    - In `funding_2022`, fill prices, the fill rules and eligibility are unchanged. The books
      follow their rule on their own NAV, so the funding cash changes later targets and top-ups,
      as it would in a replay.
    - rf_D = rate / 100 / 365 on every calendar day, as preregistered. The review notes that
      Treasury quotes on a 365- or 366-day basis. A 366-day year (2024) would lower rf by
      0.3%, which favours no one materially; it is not changed.

**A2, 2026-12-18: deviations of the run. Written after the results had been seen.** The outcomes
were seen before this amendment: D1 fails (`docs/e5-results.md`). A2 changes no trial, rule,
cost, data rule, rate, stress or threshold, and it changes no number. It records four points
where the run did not follow this text literally.

1. *Rerun after a code failure.* §9 and the programme ask for infrastructure failures to be
   rerun identically. Attempt 1 (runner `4e38615`, clean tree) failed on a bug in the ledger code
   (D0 passed twice in the `exchange_loss` record). It wrote no ledger and printed no return; its
   log shows timings, the data id and D0. The fix is commit `d9f1183`: the record is built by
   `run_e5.stress_params()`, with a test. Attempt 2 ran that runner from a clean tree. Both logs are
   in `results/edge/e5/`.
2. *Panels "as E4".* The run machine had no perp panel. It was rebuilt from the committed manifest
   (period 2019-09 to 2026-11, as E4's build).
   - Every file matches `manifest_perp.json`, except the daily open-interest files of 2026-08
     and 2026-09, which the source republished after E4's download.
   - Every array E4 hashed is byte-identical to E4's, except `p_features.npy`, whose 2026-H2
     open-interest rows changed.
   - Its earlier rows are causal; they were not compared by hash. D1 uses no open-interest
     feature.
   - The build and the hash comparison read bytes of 2026-H2 (data layer only). No E5 code read
     them.
3. *§10, "E4's tests pass with `trade_fill`".* E4's real-panel tests read the panel past
   2026-06 (`e4.load_panel` reads every row, then cuts), so they were not run; §2's forbidden
   period takes precedence. The same applies to the loader-equality test of `test_e5_prereg.py`
   and to `envs_carry/tests/test_carry_real_panel.py`. E4's look-ahead, accounting, hedge,
   liquidation, delisting and band tests were run on the E5 path on synthetic panels with marks
   built by `fill_mark("trade_fill")`, and data-only tests were run on the real E5 loader
   (`tests/test_e5.py`). This was done before the runner commit.
4. *One slip, disclosed.* The first full run of the test suite came before the perp panel was
   built and before the runner commit. In it, E1's two existing real-panel tests ran
   (`test_e1.py::test_real_*`), because the spot panel was present.
   - `e1.load_panel` reads every row of the spot panel and only then cuts at 2026-07-01, so spot
     rows of 2026-H2 were read into memory and discarded.
   - The tests assert the cut and LUNA's write-off. They print nothing, and they compute no E5
     return.
   - All later test runs excluded every test that reads past 2026-06.
