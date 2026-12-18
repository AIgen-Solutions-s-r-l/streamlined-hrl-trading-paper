# Protocol: data audit of hypothesis 1, BTC inverse quarterly basis (no trial; issue #8)

Status: **fixed 2026-12-18, committed before any price was downloaded.** Nothing in this file may be
loosened afterwards. A change after the commit that adds this file is a dated amendment at the end,
states which outcomes had been seen, and may only tighten a condition.

Programme: [`docs/autoresearch.md`](autoresearch.md). Source of the hypothesis, its screen and its
falsifier: [`docs/autoresearch-review-1.md`](autoresearch-review-1.md), "Ranked hypotheses", item 1.
Context: [`docs/e5-results.md`](e5-results.md) (D1 fails; K = 17).

## 1. What this audit is, and what it is not

The review ranks one lead as worth a data audit: buy BTC with 90% of NAV, keep 10% in reserve, post
the BTC as collateral and short the nearest Binance BTCUSD COIN-M (inverse) quarterly against it.
The rule enters at the start of each test block and after each expiry, settles and converts back,
and flattens before the block ends. The economic reason is the review's: leveraged longs pay to
defer funding spot, and scarce collateral and margin constraints can sustain the premium.

This audit answers one question: **do the quoted basis levels, contract facts and liquidity of the
development period leave this rule worth one trial, or do they reject it before any trial?**

- **No strategy return, P&L, equity curve or Sharpe ratio is computed.** No rule is simulated,
  nothing is marked to market along a path, no fill is modelled. The audit reads quotes at the
  entry points of the rule and does arithmetic on them. Every such number is labelled
  "arithmetic on quotes".
- **K stays 17.** No variant's return is computed, so no trial is spent (programme §2). The audit
  is nonetheless **a look at development data** (2022-01-01 to 2026-07-01) and is disclosed as such
  in the programme. If a trial follows, it is not independent of this look, and its
  preregistration must say so.
- **CPU only.** Data from the public Binance archive (`data.binance.vision`), every file checked
  against its published `.CHECKSUM` (SHA-256). **No file of 2026-07 or later is requested.** The
  3-month T-bill comes from the committed files of `experiments/data/riskfree.py` (2021-12 to
  2026-06), read with its causal rule.

## 2. Entry points: where the basis is sampled

The basis is sampled only where the proposed rule would trade. Test blocks are the nine development
test blocks of `experiments/data/splits.json` (2022H1 … 2026H1, half-open, UTC).

- **Expiry.** Binance BTCUSD quarterlies expire on the last Friday of March, June, September and
  December and deliver at 08:00 UTC. The expiry time used is the one the archive shows (the end of
  the contract's last hourly bar); if it differs from 08:00 UTC on the last Friday, the archive wins
  and the difference is reported.
- **Entry points of a block `[s, e)`:**
  1. the block start `s` (00:00 UTC on 1 January or 1 July);
  2. 08:00 UTC on each quarterly expiry day that lies inside `[s, e)`.
  This gives three entry points per block (block start, the mid-block expiry, the end-of-block
  expiry) and **27 entry points** in total.
- **Contract at each entry point:** the nearest quarterly, i.e. the BTCUSD quarterly with the
  earliest expiry strictly after the entry time. The perpetual is never used.
- **Entry window:** the four hourly bars starting at the entry time, `[t, t + 4 h)` (the four-hour
  working window of E4's grid). Block-start window: 00:00-04:00 UTC; post-expiry window:
  08:00-12:00 UTC on the expiry day.
- **Holding period** `h` (days): from the entry time to the earlier of the contract's expiry and the
  block end `e`. Days to expiry: `τ`. An entry whose contract expires after `e` (the end-of-block
  expiry entries) is a **stub**: the rule must close it at `e`, so its basis is not locked and does
  not converge. Stubs are kept in every statistic, because the rule as written would trade them,
  and they are flagged in every table.
- **Block-end exit window** (for liquidity only): `[e − 4 h, e)`, on the contract held at `e`.

## 3. How the basis is measured and annualized

For each hour `k` of an entry window, with `F_k` the close of the contract's **trade** kline (1 h),
`I_k` the close of the BTCUSD **index** price kline (1 h) at the same open time, and `τ_k` the days
from the end of hour `k` to expiry:

    b_k = (F_k / I_k − 1) × 365 / τ_k          (simple annualization, actual/365)

The **entry basis** `b` is the mean of `b_k` over the hours of the window in which the contract
traded (trade count > 0). An entry with fewer than three traded hours, or any missing index hour, is
**missing**. Missing entries are never filled or interpolated.

- **Matched notional.** `b` is the annualized basis per unit of notional: the short face matched to
  the spot quantity (review: short about `qF` dollars of face against `q` BTC). An inverse contract
  posted against its own coin pays, before fees and rounding, `q F / I_T` coins at settlement index
  `I_T`, worth `qF` dollars; the locked yield on notional to expiry is `F / I − 1 = b τ / 365`.
- **Index, not spot, is the denominator** of the primary measure, because settlement is against the
  index. Two secondary measures are reported and do not enter the verdict: the **mark** basis
  (mark-price kline close over the index close) and the **spot** basis (trade close over the
  BTCUSDT spot close; the book's NAV is in USDT).
- The **annualized** basis is the quantity compared with the falsifier. For a stub, the quote
  arithmetic below accrues `b h / 365` (linear convergence over the days held): an assumption,
  labelled as such; the rule would in fact close the stub at the market at `e`.

## 4. Costs, the bill and the excess (arithmetic on quotes)

Costs are the review's, unchanged: per paired round trip, `2 × (10 + 2 + 5 + 2) = 38 bp` on notional
(spot fee 10 bp, perp/futures taker fee 5 bp, half spread 2 bp on each leg, E4's major proxies;
`experiments/edge/grid_e4.json`). Each entry point is one paired round trip. Impact, extra stub
trades, conversion, funding of the reserve and rounding to whole contracts are **not** charged,
as in the review; they can only lower the figures.

The bill is the 3-month T-bill rate **known on the entry date** `r` (`riskfree.rate_known`, the
last rate dated two days or more before the entry's UTC day), held for the entry's holding period.
Idle money (the 10% reserve) earns zero; the bill is charged on all NAV.

Per entry, annualized on NAV:

    e = 0.90 × (b − 0.0038 × 365 / h) − r

Over a set of entries (a year, a block, a period), every average is **holding-weighted**
(weights `h`), which equals the total accrual of the set divided by its total days held:

    B = Σ b h / Σ h           E = Σ e h / Σ h

For comparison only (not in the verdict), the review's flat version is also reported:
`0.90 b − 1.37% − r`, i.e. its four round trips a year in place of the rule's actual six.

**The review's falsifier, fixed:** an annualized basis on matched notional below
`6.08 / 0.90 + 1.52 = 8.2756… ≈ 8.28%` fails the screen. The comparison uses the threshold
**8.28%** against the unrounded `b` or `B`.

## 5. Liquidity

At the programme's common size of 1M USDT, the rule shorts a face of `0.90 × 1,000,000 × F / I` USD
of futures (contract size 100 USD) and buys 900,000 USDT of BTC spot. At the 1% participation limit
(`grid_e4.json`), a window must hold **100 times** the order in traded volume:

- futures: the window's traded face (`volume` in contracts × 100 USD) of the contract;
- spot: the window's BTCUSDT quote volume (USDT).

Liquidity is checked in every window where the rule trades: the 27 entry windows and the 9
block-end exit windows (futures on the contract held at `e`, spot on BTCUSDT). This is necessary,
not sufficient: traded volume says nothing about depth, queue position or a paired fill.

## 6. What "sustained" means, and the recent-period test

The falsifier rejects a **sustained** quoted basis below 8.28%. Sustained is read strictly, so that
a few rich periods cannot carry the average. The basis counts as sustained at or above 8.28% only
if **all** of the following hold:

- **S1, full period:** the holding-weighted basis `B` over all 27 entries is ≥ 8.28%;
- **S2, typical entry:** the median of the 27 entry bases `b` is ≥ 8.28%;
- **S3, across blocks:** the block's `B` is ≥ 8.28% in at least 7 of the 9 test blocks;
- **S4, recent period:** over the last three test blocks (2025H1, 2025H2, 2026H1, i.e.
  2025-01-01 to 2026-07-01), `B` is ≥ 8.28%, **and** at least 2 of these 3 blocks have `B` ≥ 8.28%.

S4 is there because an average carried by 2022-2024 does not support a prospective claim: a trial
would be judged, and any frozen prospective evaluation run, after June 2026.

## 7. Verdict

The verdict is **WORTH ONE TRIAL** only if every condition below holds. Otherwise it is **REJECT**.
There is no third outcome: missing evidence is not evidence of a premium.

| # | Condition |
|---|---|
| D | Data: all 27 entry points measured (section 3), every contract's listing and expiry established from the archive |
| S1-S4 | Basis sustained at or above 8.28% (section 6) |
| X1 | Excess `E` over the bill known on each entry date, after costs (section 4), ≥ 2.0% a year on NAV over the full period |
| X2 | The same `E` ≥ 2.0% a year over the recent period (2025H1-2026H1) |
| L1 | Futures and spot volume ≥ 100 × the order in every window of the recent period |
| L2 | Futures and spot volume ≥ 100 × the order in at least 90% of all 36 windows |

- The 2.0% floor is the programme's economic relevance (E5 condition 6), here on quote
  arithmetic.
- **REJECT** closes the loop: the programme records the final status, K = 17 of 24 used, and why
  the remaining seven trials stay unused.
- **WORTH ONE TRIAL** does not preregister anything. It lists what a preregistration must fix first
  (at least: the stub entries, settlement and conversion, marks and margin of the inverse contract,
  fees and collateral tiers of each date, the exchange-loss stress, and the fact that this audit
  has seen the development basis). A pass of this screen says only that the quotes do not already
  rule the trial out. It does not estimate a Sharpe ratio, a risk, or a prospective return.

## 8. Records

- Script: `checks/basis_audit.py` (`fetch` and `report`), output `checks/basis_audit.out`.
- Manifest of every archive file used, with URL, published SHA-256 and our SHA-256:
  `checks/basis_audit_manifest.json`. Raw files stay outside git (`$HRL_DATA_DIR/raw/basis_audit`).
- What the archive does not hold (settlement prices, historical fees, collateral and margin tiers,
  order-book depth, liquidation and ADL history) is listed in the report and is not substituted by
  assumptions beyond those stated here.
- Results and verdict: `docs/basis-audit.md`. Decisions: `docs/decisions.md` and
  `docs/decisions/EDGE.md`.

## Amendments

**A1, 2026-12-18, made after the first report run had been seen** (every quantity of sections 3-7
and its verdict: REJECT, all nine conditions failed). It concerns the reading of "the expiry time
the archive shows" in section 2. It changes no threshold, cost, window, statistic or condition.

- *What was found.* The archive pads most expired contracts' hourly trade klines with zero-trade
  bars after delivery (up to 261 of them). For six contracts it holds a few isolated prints
  (1 to 10 trades) in the 08:00-09:00 bar. The first run read the expiry as the end of the last
  bar. 16 of 18 completed contracts were therefore read as expiring at 09:00 or 10:00 UTC, the
  post-expiry entries were placed there, and condition D failed on that reading. (Two contracts
  with long padding fell back to the date in their symbol name, at 08:00.)
- *Reading adopted.* The expiry is **08:00 UTC on the contract's last trading day in the
  archive**. It counts as established from the archive when that day's tick data (daily
  `aggTrades`, checksummed like every other file) show regular trading up to 08:00; the prints
  at or after 08:00 are listed in the report. Post-expiry entry windows start at 08:00 as
  section 2 already states.
- *Why this cannot loosen the verdict.* The first run's script and output are kept as committed
  (`2109916`, `checks/basis_audit.py` and `checks/basis_audit.out` at that commit). The report
  computes every condition under both readings, and the verdict is **WORTH ONE TRIAL only if
  both readings give it**. Otherwise it is REJECT.

**A2, 2026-12-18, record only (no rule changed), after an independent review of the report.** Two
places where the script did not follow this text were brought back to it. Neither changes the
verdict.

- *Condition D.* It requires every contract's expiry to be established from the archive. BTCUSD_260925's
  last day lies after 2026-06 and was not requested, so its expiry comes from its symbol name.
  The script had counted only completed contracts; D now fails on this one.
- *Exit windows.* They are now sized as section 5 states, at `0.90 × 1M × F/I`, rather than with
  `F/I = 1`. The need rises by at most 5%.

Also disclosed:

- Under A1, D under the first run's reading fails whenever A1 moves an expiry. So the
  both-readings rule made WORTH ONE TRIAL unreachable.
- A1's evidence thresholds in the code (last trade less than 600 s before 08:00, at least 50
  aggregated trades in the last hour) were set after the data were seen. They do not bind.
