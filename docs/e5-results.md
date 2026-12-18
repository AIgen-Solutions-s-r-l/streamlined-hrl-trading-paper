# Edge E5: results (development folds only)

Batch E5 of the edge search (issues #1, #8). It is run as preregistered in
[`docs/protocol-real-e5.md`](protocol-real-e5.md) and
[`experiments/edge/grid_e5.json`](../experiments/edge/grid_e5.json). The readings of the text were
fixed in amendment A1 before any E5 return was computed; amendment A2 records the deviations of the
run.

- **Preregistration commit: `b89bc9f`.** This is the merge commit of pull request #39 on `v2`, and
  every ledger row records it.
- The runner, its tests and A1 were committed before any return was computed (`ec7833b`,
  `4e38615`).
- Run attempt 1 (runner `4e38615`) stopped on a bug in the ledger code. It wrote no ledger and
  printed no return (§7).
- The ledger comes from attempt 2: runner **`d9f1183`**, clean tree.
- Data id `fe25e70f640c9470`. It covers the SHA-256 of the rows read (before 2026-07-01 00:00 UTC)
  of every dense array the loader reads, both `meta.json` files and the risk-free manifest
  ([`results/edge/e5/run.json`](../results/edge/e5/run.json)). The loader is the preregistered one:
  `mark_rule="trade_fill"`, `end_hour` = 2026-07-01.
- Ledger: [`results/edge/e5/ledger.jsonl.gz`](../results/edge/e5/ledger.jsonl.gz), 225 rows:
  - 216 runs: D1 and the controls X_cash and X_btc × 9 folds × 8 cells;
  - 9 context rows.
  No run failed. The largest hourly accounting residual is 0.26 USDT on 1M books (float32).
- Statistics: [`checks/e5_stats.py`](../checks/e5_stats.py), output
  [`checks/e5_stats.out`](../checks/e5_stats.out). Every number below comes from that file. E1's
  statistics functions are imported unchanged.
- Compute: CPU only (AMD EPYC 9455, JAX 0.12.1 on CPU), 128 s wall for the whole grid.

**These are development data, and this is not independent evidence.** The same rule on the same
folds with the same corrected marks had already been computed after E4's results (E4 amendment
A1). Every result is **conditional on the modelled costs and margin rules** of `envs_carry`. The
stresses are hypothetical paths, not estimates of probability.

## Verdict

**D1 fails its rule. The batch is negative.** D1 fails five of the six conditions of the
statistical rule and both conditions of the full rule. The only condition it meets is condition 5
(no liquidation).

| # | Condition (fixed before results) | Value | Threshold | Result |
|---|---|---:|---:|---|
| 1 | Excess net SR, base, nine blocks | **−4.42** [HAC 95% CI −6.71, −2.13] | ≥ 2.8006 | **FAIL** |
| 2 | DSR (K = 17) of the excess series | 0.0000 | ≥ 0.95 | **FAIL** |
| 3a | Blocks with mean daily excess > 0 | 2 of 9 (2022H1, 2024H1) | ≥ 7 | **FAIL** |
| 3b | Leave-one-block-out excess net SR, minimum of nine | −6.03 (range −6.03 to −3.59) | each ≥ 1.5 | **FAIL** |
| 4 | Excess net SR at `cost_x2` | −4.25 | ≥ 1.0 | **FAIL** |
| 5 | Liquidations in D1's nine base runs | 0 | 0 | pass |
| 6 | Mean excess return (economic relevance) | **−1.67% a year** | ≥ 2.0% | **FAIL** |
| 7 | No stress cell fragile | fragile in all six cells | none | **FAIL** |

- **D1 earned less than the 3-month T-bill on the capital it committed.**
  - D1's base return was 2.41% a year against zero; the bill averaged 4.08%.
  - Compounded over the nine blocks: D1 11.43% against 20.15% for bills.
  - Cumulative excess ∏(1 + r) − ∏(1 + rf) = **−8.71%**; wealth ratio −7.25%.
- The difference of means is −1.67 points a year. The preregistration had expected −1.66 points
  from E4's published numbers (protocol §1).
- **The Sharpe ratio against zero is 6.27 [4.11, 8.43].** This equals E4's post-hoc diagnostic to
  two decimals, as it should: same rule, same marks, same blocks. It measures how smooth a yield of
  2.4% a year is. It does not measure a return above a safe asset.
- **Costs are not the cause.** Gross of fee, spread and impact, the excess Sharpe is still −3.43:
  the mean gross return was about 3.05% a year, below the bill. Funding alone was 3.08% a year on
  NAV, also below the bill.

## 1. Base cell (1M USDT, perp taker 5 bps, cost ×1, perp leverage 1, `trade_fill` marks)

Concatenated over 1,642 days. The excess return is e_D = r_D − rf_D, where rf_D is the 3-month
T-bill rate as known on day D, divided by 365.

| Book | Series | SR [95% HAC CI] | SR gross | Mean/yr | Vol/yr | Cumulative | Max DD | CVaR95 | Skew | Kurt |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | excess | **−4.42** [−6.71, −2.13] | −3.43 | −1.67% | 0.38% | −8.71% | 7.66% | 0.055% | −1.96 | 21.5 |
| D1 | against zero | 6.27 [4.11, 8.43] | 9.98 | 2.41% | 0.38% | 11.43% | 0.45% | 0.046% | −1.95 | 21.3 |
| X_cash | excess (= −rf) | −54.68 | – | −4.08% | 0.07% | −20.15% | 16.77% | 0.015% | 1.41 | 4.3 |
| X_btc | excess | 0.29 [−0.64, 1.22] | 0.31 | 14.06% | 47.78% | 15.24% | 65.78% | 5.79% | 0.11 | 7.3 |
| X_btc | against zero | 0.38 [−0.55, 1.31] | 0.39 | 18.14% | 47.79% | 35.38% | 65.24% | 5.78% | 0.10 | 7.3 |

- **Cumulative.** For an excess series, the cumulative figure is ∏(1 + r) − ∏(1 + rf)
  (A1 item 2). Against zero it is ∏(1 + r) − 1. The excess max drawdown is the drawdown of
  ∏(1 + e).
- **X_cash** has an excess return equal to −rf exactly (max |e + rf| = 0). This checks the
  excess-return code.
- **Margin.** D1's mean spot and perp exposures are each 0.470 of NAV. Turnover is 5.6 a year,
  and fee + spread + impact cost 0.64% a year.
- **P&L per year on NAV:** funding +3.08%, basis −0.02%, costs −0.65%.
- **Margin and hedge diagnostics.** No liquidation. Top-ups in 50,417 name-hours; the largest
  daily |net delta| is 1.0% of NAV.
- **Filled marks.** D1 held a perp valued at a filled mark (`p_mark_src` 1, trade close) in 168
  name-hours: the four BTCUSDT and three ETHUSDT days of E4's A1. It never held one valued at a
  carried mark (flag 2).
- **Uncertainty.** The HAC standard error of the excess SR is 1.17. The i.i.d. one is 0.48: the
  daily excess returns are autocorrelated, so the HAC interval is the one to read.

## 2. Per test block and per regime (D1, base)

| | 22H1 | 22H2 | 23H1 | 23H2 | 24H1 | 24H2 | 25H1 | 25H2 | 26H1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Excess SR | 0.70 | −7.08 | −6.81 | −5.60 | 4.33 | −3.62 | −10.22 | −7.17 | −15.20 |
| SR against zero | 2.27 | −0.16 | 9.97 | 9.74 | 15.43 | 10.82 | 5.28 | 7.07 | −0.86 |
| Mean excess / yr | 0.31% | −3.44% | −2.02% | −1.99% | 2.10% | −1.23% | −2.85% | −2.02% | −3.91% |
| D1 net return (block) | 0.49% | −0.04% | 1.47% | 1.76% | 3.80% | 1.83% | 0.73% | 1.01% | −0.11% |
| T-bill return (block) | 0.34% | 1.71% | 2.49% | 2.78% | 2.72% | 2.46% | 2.17% | 2.04% | 1.84% |
| Funding (% of initial value) | 0.92 | 0.35 | 1.77 | 2.11 | 4.09 | 2.16 | 1.08 | 1.31 | 0.18 |

Two blocks beat the bill:

- **2022H1**, when the bill rate was still near zero;
- **2024H1**, the one half-year with high funding (E4 §4).

Leaving out any single block, the excess SR stays between −6.03 and −3.59.

| Regime (state at the day's start) | Days | Excess SR, mean/yr | SR against zero, mean/yr | rf/yr |
|---|---:|---|---|---:|
| BTC bull | 602 | 0.16, 0.06% | 12.27, 4.91% | 4.84% |
| BTC sideways | 446 | −8.51, −2.38% | 6.96, 1.92% | 4.30% |
| BTC bear | 594 | −7.10, −2.91% | 0.60, 0.24% | 3.15% |
| Aggregate funding > 0 | 1,033 | −1.87, −0.72% | 9.25, 3.60% | 4.31% |
| Aggregate funding ≤ 0 | 609 | −9.29, −3.29% | 1.11, 0.39% | 3.68% |
| 2022 | 365 | −3.34, −1.58% | 0.98, 0.45% | 2.03% |
| 2023-2026H1 | 1,277 | −4.90, −1.70% | 8.40, 2.97% | 4.66% |

Even in BTC-bull days, D1 only matched the bill: mean excess 0.06% a year, SR 0.16.

## 3. Deflated Sharpe ratio (K = 17)

V is the variance (ddof 1) of 17 daily Sharpe ratios: the 16 published trials against zero, from
their ledgers (E1 T01-T10, E4 C1-C6, base cell), and D1's daily excess SR of −0.2313.

- V = 0.00426, so SR0 = 2.28 annualized.
- D1's skewness is −1.96 and its raw kurtosis 21.5.
- **DSR = 0.0000.** It is also 0.0000 at K = 20, 24, 50 and 100, and with V computed using D1
  against zero.
- For reference only (not the rule): the zero-based series would have DSR 1.0000.

The adversarial review (`docs/autoresearch-review-1.md` §1) notes that this V mixes 16 zero-based
ratios with one excess ratio. The mix does not matter here: D1's excess SR is below zero, so every
variant of V gives a DSR of 0.

## 4. Stresses

Each stress is applied alone, to every book, in all nine folds. The columns give the excess net SR
and the SR against zero, both in USD, the mean excess return, the cumulative excess
∏(1 + r) − ∏(1 + rf), the wealth ratio ∏(1 + r) / ∏(1 + rf) − 1 and the liquidations. A cell
is fragile if its excess SR < 1.0 or its cumulative excess ≤ 0, and the outage cell also if any
liquidation occurs.

| Cell | D1 excess SR | D1 SR vs 0 | D1 excess/yr | D1 cumulative excess | Ratio | Liq. | Fragile | X_btc excess SR |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| base | −4.42 | 6.27 | −1.67% | −8.71% | −7.25% | 0 | (condition 1) | 0.29 |
| cost_x2 | −4.25 | 3.25 | −2.31% | −11.84% | −9.86% | 0 | (condition 4) | 0.28 |
| usdt_depeg_recover | −0.20 | 0.38 | −1.43% | −8.71% | −7.25% | 0 | **yes** | 0.30 |
| usdt_depeg_loss | −1.17 | 0.54 | −2.78% | −14.28% | −11.89% | 0 | **yes** | 0.27 |
| outage | −4.41 | 6.26 | −1.67% | −8.71% | −7.25% | 0 | **yes** | 0.29 |
| adl | 0.56 | 1.50 | +2.39% | +13.11% | +10.91% | 0 | **yes** (SR < 1.0) | 0.29 |
| exchange_loss | −0.65 | −0.22 | −6.12% | −30.99% | −25.80% | 0 | **yes** | 0.21 |
| funding_2022 | −8.86 | 1.48 | −3.50% | −17.53% | −14.59% | 0 | **yes** | 0.29 |

Event dates (BTC prices only; `e5_stats.out` §7):

- **D0 = 2022-06-13.** The BTCUSDT spot close fell 15.38% that day, in fold 0.
- **H\* by block:**
  - 2022-05-11 12:00;
  - 2022-11-10 13:00;
  - 2023-04-26 19:00;
  - 2023-08-29 14:00;
  - 2024-04-13 20:00;
  - 2024-08-05 13:00;
  - 2025-04-09 17:00;
  - 2025-12-01 00:00;
  - 2026-06-25 13:00.
- **H_adl by block:**
  - 2022-06-14 01:00 (24-hour fall of −19.1%);
  - 2022-11-09 16:00 (−16.2%);
  - 2023-03-10 10:00;
  - 2023-08-17 21:00;
  - 2024-05-01 07:00;
  - 2024-08-05 12:00 (−18.4%);
  - 2025-03-04 13:00;
  - 2025-11-21 09:00;
  - 2026-02-05 23:00.

What each cell shows:

- **`usdt_depeg_recover`.** The 0.90 episode (2022-06-13 to 06-19) lies inside fold 0 and is
  fully recovered there, so the cumulative excess equals the base. The −10% and +11.1% days dominate
  the variance, so the SR moves towards zero (−0.20). The cell is fragile because the cumulative
  excess is negative and the SR is below 1.0.
- **`usdt_depeg_loss`.** The unrecovered 5% adds −5.57 points of cumulative excess.
- **`outage`.** Each outage froze 24 hours, and one D1 decision fell inside an outage and was
  skipped. At perp leverage 1, a ±25% wick does not reach maintenance, so there was no
  liquidation. The result is almost unchanged from the base. The cell is fragile only because the
  base already is.
- **`exchange_loss` and L\*.** The simulated 20% loss gives a cumulative excess of −30.99%,
  against −31.00% from scaling the base wealth by 0.8 (A1 item 2): the two agree.
  **L\* = −0.078.** No loss fraction ≥ 0 brings the cumulative excess to zero: D1 would need a
  7.8% *gain* at D0 to match the bill.
- **`funding_2022`.** Replaying 2022's funding (4,927 events per name, all with a 2022
  counterpart) cuts D1's funding from 3.08% to 1.25% a year on NAV, and the excess to −3.50% a
  year.
- **`adl`: the stress as specified favoured D1.**
  - All nine events *added* to D1's NAV, by +0.35% to +5.1% of NAV on the day after, +18.3% summed
    over the blocks.
  - The re-hedge took place in every block: perp exposure back to about 0.47 of NAV.
  - H_adl is the end of BTC's largest 24-hour fall, so it is chosen in hindsight at or near a local
    trough. Closing the shorts there leaves the spot unhedged for the next 24 hours, and in all
    nine blocks prices rebounded.
  - So this cell did not test the adverse case: ADL followed by a further fall. It is still
    fragile, because the unhedged days raise the variance (excess SR 0.56 < 1.0).
  - An adverse ADL stress is a design point for a later batch, not a re-scoring of this one.

## 5. What this means for the target of 1.5

1. **Always-on BTC/ETH carry at perp leverage 1 is not a candidate for a 1.5 Sharpe.**
   - Measured as the protocol requires, in excess of the T-bill on all committed capital, its
     Sharpe is −4.42.
   - The rule fails on five of its six statistical conditions and on both full-rule conditions.
   - The high Sharpe against zero (6.27) came from low volatility around a yield below the
     risk-free rate.
2. **The shortfall is structural in this design.** Half of the capital sits as perp margin, so the
   book is sized to 0.475 × NAV of carry notional per leg at each rebalance (corrected 2026-12-18,
   see the note at the end of this section). It received 3.08% a year of funding on NAV,
   below the bill's 4.08% even before costs. Block by block, funding alone beat the bill only in
   2022H1 (bill near zero) and 2024H1.
3. **The C1 question that E4's mark defect left open is closed.** With correct marks the rule is
   smooth (volatility 0.38% a year), but it does not pay the safe rate.
4. **The cumulative trial count is now K = 17** (`results/edge/trials.json`). Seven trials remain
   under the cap of 24.
   - The adversarial review recommends stopping after E5 (`docs/autoresearch-review-1.md`).
   - Whether to continue is the author's decision. This batch adds no candidate.
   - The queue's other carry items (`docs/autoresearch.md` §6) would have to clear the bill on all
     capital, which D1 did not do in seven of nine blocks.

> **Correction, 2026-12-18.** This document said that the book holds "at most" 0.475 × NAV of
> notional per leg. 0.475 × NAV is the target set at a rebalance, not a maximum: between the weekly
> decisions, and inside the no-trade band, the weights drift. In the ledger
> (`results/edge/e5/ledger.jsonl.gz`, D1, base cell, 1,642 days) the daily mean exposure per leg
> averages 0.470 × NAV and reaches 0.606 (spot 0.6062, perpetual 0.6060, both on 2025-05-13). The
> spot leg is above 0.4751 on 733 days. The wording is corrected in section 5, point 2. No return, Sharpe
> ratio or decision depends on it.

## 6. What this does not show

- **It does not show that no carry edge exists.** It shows that one rule did not beat T-bills on
  all its capital: always-on, two names, leverage 1, weekly band, these costs. Several things were
  not tested:
  - higher capital efficiency (portfolio margin, spot as collateral);
  - other leverage;
  - interest on idle USDT;
  - dated futures.
  E4's "margin halved" cell gave C1 a return of 3.19% a year against zero (`docs/e4-results.md`
  §5, legacy marks). That is published, not recomputed here, and it is also below the bill.
- **It does not show what an investor could have earned.**
  - The bill rate is a USD rate. A USDT holder at an exchange cannot hold T-bills directly.
  - Treasury's quotes are not an executable rolling bill portfolio, and the review notes that
    their day-count basis is not 365 every year.
  - The comparison is the preregistered benchmark, not an achievable alternative.
- **It says nothing about 2026-H2 or 2027.** Those periods were not loaded, and no prospective
  test is triggered.
- **It does not measure the probability of the stresses.** The stress cells are hypothetical
  paths with dates chosen in hindsight. As §4 shows for ADL, a hindsight date can favour the book
  instead of harming it.
- **It is not independent evidence.** The zero-based series had been seen (E4 A1), and the
  negative excess return was expected from published numbers before the run (protocol §1). The
  run decides the rule; it does not add a surprise.
- **Costs and margin are assumed, not calibrated** (`docs/decisions/DATA.md`). Nothing here holds
  outside them.

## 7. Deviations and limitations, stated in full

1. **Run attempt 1 failed and attempt 2 was not an identical rerun.**
   - Attempt 1 (runner `4e38615`, clean tree) stopped with a `TypeError` while building the ledger
     record of the `exchange_loss` cell: D0 was given twice. It had simulated the base, cost ×2,
     depeg, outage and ADL cells.
   - It wrote no ledger and printed no return. Its log
     ([`run_attempt1.log`](../results/edge/e5/run_attempt1.log)) shows only timings, the data id
     and D0, an event date from BTC prices.
   - The fix (`d9f1183`) changes only how the record is built, plus a test. Before attempt 2, the
     runner and the statistics script were run end to end on a synthetic panel.
   - The protocol asks for identical reruns of infrastructure failures. This was a code bug, so the
     rerun used the fixed runner. Amendment A2 records it.
2. **The perp panel was rebuilt on the run machine.**
   - It was rebuilt from the committed manifest (`fetch_perp.py`, `build_perp.py`, period
     2019-09 to 2026-11, as E4's build).
   - Every downloaded file matches the SHA-256 in `manifest_perp.json`, except the daily
     open-interest files of 2026-08 and 2026-09 (278 symbol-months). The source republished those
     after E4's download.
   - Every spot dense array, and every perp array that E4's run hashed, is byte-identical to E4's
     (`results/edge/e4/run.json`), except `p_features.npy`.
   - `p_features.npy` differs from E4's because its open-interest features for 2026-H2 changed.
     Its rows before 2026-07-01 are causal functions of earlier data (`tests/test_perp.py`), but
     they were not compared by hash, because E4 recorded only whole-file hashes.
   - D1 uses no open-interest feature.
3. **2026-H2 bytes were touched outside the E5 code; no E5 code read them.**
   - Rebuilding the panel and checking it against E4's whole-file hashes read the raw files and
     dense arrays through 2026-11. This was a data-layer step only: no strategy was run and no
     value was inspected.
   - The E5 loader and the data id read only rows before 2026-07-01.
   - The review's point (`docs/autoresearch-review-1.md` §2) applies: the contract join of the
     perp universe was built on the full archive, so "never loaded" holds for the E5 arrays, not
     for the panel build.
4. **Tests that load the panel past 2026-06 were not run.** The forbidden-period rule takes
   precedence over these tests. The skipped tests are:
   - E4's real-panel tests: the cutoff test and the LUNA reconciliation, which also runs E4's books
     on market data;
   - the loader-equality test of `test_e5_prereg.py`, which calls `e4.load_panel`, a full-column
     read;
   - `envs_carry/tests/test_carry_real_panel.py`.

   Protocol §10 asks for E4's tests with `trade_fill`. They were run on synthetic panels whose
   marks are built by `fill_mark("trade_fill")` (`tests/test_e5.py`). The real-panel checks that
   were run read only rows before 2026-07-01:
   - the loader;
   - the four BTC gap days filled from trades;
   - the funding publication lag;
   - `test_mark_rule.py`.

   **One slip.** In the first full run of the test suite, before the perp panel was built and
   before the runner commit, E1's two existing real-panel tests did run. `e1.load_panel` reads
   every spot row and then cuts, so spot rows of 2026-H2 were read into memory and discarded. The
   tests print nothing and compute no E5 return. Later runs excluded them (A2 item 4).
5. **Readings of the protocol (A1)** were fixed before any return was computed. Item 11 was added
   after reading the adversarial review, still before the run. They cover:
   - the cumulative excess, as a difference and as a ratio (the two have the same sign);
   - L\*;
   - the depeg at a block start;
   - the outage, ADL and exchange-loss mechanics, where the ADL re-hedge overrides the band, the
     costlier reading;
   - the funding mapping;
   - the scope of conditions 5 and 7.
6. **Ledger rows of the ADL hour** report the close before the ADL. The shorts are zero from the
   next row.
7. **Not modelled** (as E4): exchange default except as the `exchange_loss` cell; interest on
   USDT; maintenance tiers; a settlement price for a delisted perp other than its last mark.
8. **Branch history.** Before the runner commit, the branch was rebased on `origin/v2` at
   `e18a4fd`, a documentation-only merge (review 1). The recorded runner hash `d9f1183` is the one
   on this branch.
