# Basis audit: hypothesis 1, BTC inverse quarterly basis (no trial; issue #8)

Zero-trial data audit of hypothesis 1 of [`docs/autoresearch-review-1.md`](autoresearch-review-1.md):
buy BTC with 90% of NAV, post it as collateral, short the nearest Binance BTCUSD COIN-M quarterly,
enter at each block start and after each expiry. The audit is run as fixed in
[`docs/basis-audit-protocol.md`](basis-audit-protocol.md).

- **Protocol commit: `f5ac560`**, author date 2026-12-18 13:36:56 UTC. The rebase onto `v2` reset
  the committer dates. It was committed before any price was downloaded.
  - The first fetch started at 13:39:22 UTC (`accessed_utc` of the manifest at `35cc7a3`).
  - The second fetch (A1's tick files) started at 13:50:04 UTC.
- **Amendment A1** (after the first report run had been seen) changes how the expiry time is read
  from the archive. Both readings are reported; the verdict could pass only if both passed (§6).
- Script [`checks/basis_audit.py`](../checks/basis_audit.py), output
  [`checks/basis_audit.out`](../checks/basis_audit.out). Every number below comes from that file.
- Manifest [`checks/basis_audit_manifest.json`](../checks/basis_audit_manifest.json): 259 archive
  files. Each has its URL, the published SHA-256 and the SHA-256 of our download, and the two are
  equal. **No file of 2026-07 or later was requested** (the script refuses one). The S3 listing
  calls return key names of every date. The script filters them to keys dated before 2026-07
  before using them, except the list of contract names, which ends with BTCUSD_261225 (first
  listed on 2026-06-26).
- **No book was simulated.** There is no path, mark, fill, margin or P&L, and no Sharpe ratio.
  The excess `E` (§3-4) is the review's own screen arithmetic, as the task asked: the quoted basis
  locked at entry, minus fixed costs, minus the bill known at entry. The protocol fixed it before
  any price was downloaded.
  - It is close to what the rule would earn if it held every contract to the quoted convergence
    and paid exactly those costs.
  - A reader who counts that as computing a return on the development folds would count one
    further look (K = 18). The programme counts it as not a trial; this note discloses the point.
- **K stays 17.** This is a look at development data (2022-01-01 to 2026-07-01). It is disclosed in
  the programme ([`docs/autoresearch.md`](autoresearch.md), amendment of 2026-12-18) and in
  [`results/edge/trials.json`](../results/edge/trials.json) under `diagnostics_not_counted`.
- Compute: CPU only, a few seconds for the report.

## Verdict: REJECT

The quoted basis does not reach the review's falsifier, and it fails it most clearly in the recent
period. All nine conditions fail under both readings of the expiry (§6). Under the A1 reading, D
fails only because BTCUSD_260925's expiry comes from its symbol name: its last day lies after
2026-06 and was not requested.

| # | Condition (protocol §7) | Value | Threshold | Result |
|---|---|---:|---:|---|
| D | 27 entries measured; listing and expiry from the archive | 27 of 27 measured; 18 of 19 expiries from archive data (BTCUSD_260925 from its symbol name) | all | **FAIL** |
| S1 | Holding-weighted basis B, full period | **7.52%** | ≥ 8.28% | **FAIL** |
| S2 | Median entry basis | 5.14% | ≥ 8.28% | **FAIL** |
| S3 | Blocks with B ≥ 8.28% | 3 of 9 (2024H1, 2024H2, 2025H1) | ≥ 7 | **FAIL** |
| S4 | Recent period (2025H1-2026H1): B, and blocks ≥ 8.28% | **6.29%**, 1 of 3 | ≥ 8.28%, ≥ 2 | **FAIL** |
| X1 | Excess over the bill after costs, full period [quote arithmetic] | 0.79% a year on NAV | ≥ 2.0% | **FAIL** |
| X2 | The same, recent period [quote arithmetic] | **−0.43%** a year on NAV | ≥ 2.0% | **FAIL** |
| L1 | Recent windows with 100 × the 1M order traded, both legs | 0 of 12 | all | **FAIL** |
| L2 | All windows with 100 × the 1M order traded, both legs | 1 of 36 | ≥ 90% | **FAIL** |

- **The basis was rich in one year only.**
  - 2024: B = 16.67%.
  - 2022: 3.39%. 2023: 4.33%. 2025: 7.71%. 2026H1: 3.43%.
  - Even 2022-2024 together give 8.14%, below the falsifier.
  - The last block, 2026H1, had entry quotes of 4.66%, 2.33% and 2.50%. **Two of the three were
    below the bill** (3.71% and 3.79%) before any cost.
- **The review's screen used a different period.** It took BIS's 13.39% mean three-month Binance
  BTC basis (constant maturity, March 2019 to January 2022). On the development period, the
  Binance BTCUSD quarterlies averaged 7.52% at the rule's entry points.
- **The result does not depend on the stub entries or on the cost convention.**
  - S1-S4 use the basis alone. Without the stubs, B is 7.55%.
  - With the review's flat cost (four round trips a year, `0.90 b − 1.37% − rf`), the excess is
    still 1.47% over the full period and 0.26% over the recent period. Both are below the 2.0%
    floor.
- **Capacity fails on its own.** At 1M USDT and 1% participation, the futures leg needs about 90M
  USD of traded face in a four-hour window. The median window traded 14% of that. The recent
  windows traded between 1% and 27% of it. Only one window of 36 (2022-07-01) had enough.

## 1. What the archive holds

Binance's public archive (`data.binance.vision`, `futures/cm`) lists 26 dated BTCUSD quarterlies,
from BTCUSD_200925 to BTCUSD_261225. The rule's 27 entry points use 19 of them, from BTCUSD_220325
to BTCUSD_260925.

| Dataset | Coverage for the 19 contracts (keys before 2026-07) | Used |
|---|---|---|
| `klines` 1h (trades) | every contract, from listing to expiry, monthly and daily | yes: basis, volume, listing, expiry |
| `indexPriceKlines` 1h, BTCUSD | 2020-06 to 2026-06, monthly | yes: basis denominator |
| `markPriceKlines` 1h | every contract; padded long after expiry | yes: secondary basis |
| `aggTrades`, `trades` | every contract, monthly and daily | `aggTrades` of each last trading day (A1) |
| BTCUSDT spot `klines` 1h | all months | yes: secondary basis, spot volume |
| `metrics` (open interest, daily) | most contracts, with gaps (BTCUSD_240628: 85 of 180 days) | no |
| `bookDepth` (daily) | from 2023-01-01 (BTCUSD_230331 onwards) | no |
| `bookTicker` | 2023-05-18 to 2024-10-14 only | no |
| `liquidationSnapshot` | 2023-06-25 to 2024-10-14 only | no |
| `premiumIndexKlines` | none for the quarterlies | — |

**Missing from the archive.** None of these was substituted by an assumption:

- **settlement**: no delivery or settlement price, and no record of the delivery rule;
- **historical fees**: no fee schedule for any date. The costs are the review's E4 proxies;
- **collateral and margin**: no history of collateral rules, leverage brackets, maintenance tiers,
  or the BTC haircut for COIN-M margin;
- **depth**: no order book before 2023. After that, `bookDepth` gives percentage-depth snapshots
  only, and top of book covers only 2023-05 to 2024-10;
- **liquidation and ADL history** outside 2023-06 to 2024-10;
- **contract specifications**: the archive does not state the contract size. The 100 USD face
  comes from Binance's documentation. The ratio of (contracts × 100 USD / BTC volume) to the close
  is between 0.9999 and 1.0000 for every contract, which confirms it.

## 2. Contract facts

- **Listing.** Each quarterly first traded at 08:00 UTC on the expiry day of the contract two
  quarters earlier: two quarterlies are live at a time. The one exception is BTCUSD_240329, which
  first traded at 11:00.
- **Expiry.** For every one of the 18 completed contracts, regular trading ended at 08:00 UTC on
  the last Friday of its quarter month. That is Binance's documented delivery time; the archive
  holds no delivery record.
  - The day's `aggTrades` show regular trading up to between 0.8 s and 138 s before 08:00, with
    414 to 4,218 aggregated trades in the last hour.
  - The script's evidence thresholds (last trade less than 600 s before 08:00, at least 50
    aggregated trades in the last hour) were set after the data were seen. They do not bind.
- **Isolated prints after delivery.** Six contracts have 1 to 4 aggregated prints at or after
  08:00, totalling 2 to 743 contracts. The latest is at 08:32:41 (BTCUSD_230929).
- **Padding.** The hourly klines continue after delivery with zero-trade bars, up to 261 of them
  (BTCUSD_231229). For the contracts from BTCUSD_231229 on, the mark klines run on to 2026-06.
- **BTCUSD_260925** trades past 2026-06, and its last day was not requested. Its expiry is the date
  in its symbol name at 08:00 UTC. So it is not established from archive data, and condition D
  fails. It sets τ for one stub only (2026-06-26).

## 3. Basis at each entry point [quote arithmetic]

`b` is the mean over the four-hour entry window of the annualized trade/index basis
`(F/I − 1) × 365/τ`. A stub is an entry whose contract expires after the block end, so the rule
would close it at the block end. `e = 0.90 (b − 0.38% × 365/h) − rf` is on NAV, a year. The bill
`rf` is the rate known on the entry date (dated two days or more before it).

| Block | Entry (UTC) | Contract | Days held | Stub | b (index) | b (mark) | b (spot) | Bill | e |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| 2022H1 | 2022-01-01 00:00 | 220325 | 83.3 |  | 7.70% | 7.76% | 7.70% | 0.05% | 5.38% |
| 2022H1 | 2022-03-25 08:00 | 220624 | 91.0 |  | 4.37% | 4.30% | 4.62% | 0.51% | 2.05% |
| 2022H1 | 2022-06-24 08:00 | 220930 | 6.7 | stub | 0.67% | 0.73% | 0.39% | 1.60% | −19.72% |
| 2022H2 | 2022-07-01 00:00 | 220930 | 91.3 |  | 1.51% | 1.49% | 0.89% | 1.76% | −1.76% |
| 2022H2 | 2022-09-30 08:00 | 221230 | 91.0 |  | 0.60% | 0.56% | 0.64% | 3.36% | −4.19% |
| 2022H2 | 2022-12-30 08:00 | 230331 | 1.7 | stub | −0.52% | −0.54% | −0.66% | 4.46% | −79.83% |
| 2023H1 | 2023-01-01 00:00 | 230331 | 89.3 |  | 0.74% | 0.73% | 0.60% | 4.40% | −5.13% |
| 2023H1 | 2023-03-31 08:00 | 230630 | 91.0 |  | 5.14% | 5.14% | 5.32% | 4.77% | −1.52% |
| 2023H1 | 2023-06-30 08:00 | 230929 | 0.7 | stub | 6.54% | 6.54% | 6.51% | 5.34% | −186.70% |
| 2023H2 | 2023-07-01 00:00 | 230929 | 90.3 |  | 6.58% | 6.59% | 6.54% | 5.36% | −0.82% |
| 2023H2 | 2023-09-29 08:00 | 231229 | 91.0 |  | 4.48% | 4.54% | 4.48% | 5.50% | −2.84% |
| 2023H2 | 2023-12-29 08:00 | 240329 | 2.7 | stub | 16.02% | 16.11% | 16.32% | 5.40% | −37.79% |
| 2024H1 | 2024-01-01 00:00 | 240329 | 88.3 |  | 20.73% | 20.72% | 20.64% | 5.35% | 11.89% |
| 2024H1 | 2024-03-29 08:00 | 240628 | 91.0 |  | 25.97% | 25.92% | 26.08% | 5.36% | 16.64% |
| 2024H1 | 2024-06-28 08:00 | 240927 | 2.7 | stub | 10.70% | 10.73% | 10.15% | 5.38% | −42.56% |
| 2024H2 | 2024-07-01 00:00 | 240927 | 88.3 |  | 14.36% | 14.26% | 13.73% | 5.36% | 6.15% |
| 2024H2 | 2024-09-27 08:00 | 241227 | 91.0 |  | 5.95% | 5.93% | 6.03% | 4.63% | −0.65% |
| 2024H2 | 2024-12-27 08:00 | 250328 | 4.7 | stub | 14.43% | 14.48% | 13.95% | 4.39% | −18.15% |
| 2025H1 | 2025-01-01 00:00 | 250328 | 86.3 |  | 15.26% | 15.29% | 14.31% | 4.34% | 7.94% |
| 2025H1 | 2025-03-28 08:00 | 250627 | 91.0 |  | 4.97% | 5.05% | 4.84% | 4.30% | −1.19% |
| 2025H1 | 2025-06-27 08:00 | 250926 | 3.7 | stub | 5.22% | 5.22% | 5.41% | 4.29% | −33.63% |
| 2025H2 | 2025-07-01 00:00 | 250926 | 87.3 |  | 4.36% | 4.37% | 4.48% | 4.30% | −1.81% |
| 2025H2 | 2025-09-26 08:00 | 251226 | 91.0 |  | 6.79% | 6.82% | 7.09% | 3.96% | 0.78% |
| 2025H2 | 2025-12-26 08:00 | 260327 | 5.7 | stub | 4.70% | 4.70% | 4.45% | 3.68% | −21.48% |
| 2026H1 | 2026-01-01 00:00 | 260327 | 85.3 |  | 4.66% | 4.63% | 3.96% | 3.63% | −0.90% |
| 2026H1 | 2026-03-27 08:00 | 260626 | 91.0 |  | 2.33% | 2.28% | 2.10% | 3.71% | −2.99% |
| 2026H1 | 2026-06-26 08:00 | 260925 | 4.7 | stub | 2.50% | 2.60% | 1.88% | 3.79% | −28.29% |

- **The three measures agree.** Trade/index, mark/index and trade/spot differ by less than one
  point at every entry. The choice of denominator does not drive the result.
- **The stubs' `e` is large and negative by construction**: a full round trip (0.38%) is charged
  over a few days held. The rule as the review wrote it would trade those stubs. They carry 33
  of the 1,642 days of weight, so they hardly move B.

## 4. Distribution by year, block and period [quote arithmetic]

All averages are holding-weighted (weights = days held). "Flat E" is the review's version
(`0.90 b − 1.37% − rf`).

| Set | Entries | Days | B | Median b | Min b | Max b | Bill | E | Flat E |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 27 | 1642 | **7.52%** | 5.14% | −0.52% | 25.97% | 3.93% | **0.79%** | 1.47% |
| 2022 | 6 | 365 | 3.39% | 1.09% | −0.52% | 7.70% | 1.47% | −0.47% | 0.21% |
| 2023 | 6 | 365 | 4.33% | 5.84% | 0.74% | 16.02% | 5.01% | −3.16% | −2.48% |
| 2024 | 6 | 366 | 16.67% | 14.40% | 5.95% | 25.97% | 5.16% | 7.79% | 8.47% |
| 2025 | 6 | 365 | 7.71% | 5.10% | 4.36% | 15.26% | 4.21% | 0.67% | 1.35% |
| 2026 (H1) | 3 | 181 | 3.43% | 2.50% | 2.33% | 4.66% | 3.67% | −2.65% | −1.95% |
| 2022H1 | 3 | 181 | 5.77% | 4.37% | 0.67% | 7.70% | 0.34% | 2.78% | 3.48% |
| 2022H2 | 3 | 184 | 1.04% | 0.60% | −0.52% | 1.51% | 2.58% | −3.67% | −3.01% |
| 2023H1 | 3 | 181 | 2.97% | 5.14% | 0.74% | 6.54% | 4.59% | −3.98% | −3.29% |
| 2023H2 | 3 | 184 | 5.68% | 6.58% | 4.48% | 16.02% | 5.43% | −2.36% | −1.69% |
| 2024H1 | 3 | 182 | 23.20% | 20.73% | 10.70% | 25.97% | 5.36% | 13.47% | 14.16% |
| 2024H2 | 3 | 184 | 10.20% | 14.36% | 5.95% | 14.43% | 4.97% | 2.17% | 2.84% |
| 2025H1 | 3 | 181 | 9.88% | 5.22% | 4.97% | 15.26% | 4.32% | 2.51% | 3.21% |
| 2025H2 | 3 | 184 | 5.57% | 4.70% | 4.36% | 6.79% | 4.11% | −1.13% | −0.47% |
| 2026H1 | 3 | 181 | 3.43% | 2.50% | 2.33% | 4.66% | 3.67% | −2.65% | −1.95% |
| 2022-2024 | 18 | 1096 | 8.14% | 6.24% | −0.52% | 25.97% | 3.88% | 1.39% | 2.07% |
| **Recent, 2025H1-2026H1** | 9 | 546 | **6.29%** | 4.70% | 2.33% | 15.26% | 4.04% | **−0.43%** | 0.26% |

Only 2024 cleared the falsifier, with the bill at 5.2%. In 2023 the bill paid more than the
holding-weighted basis. The recent period is carried by one entry, 2025-01-01 at 15.26%. Of the
other eight recent entries, none reached 7.1%.

## 5. Liquidity at 1M USDT (protocol §5)

The short face is `0.90 × 1M × F/I`, about 0.90M to 0.96M USD. At 1% participation, a four-hour
window must trade about 90M to 96M USD of the contract, and 90M USDT of BTCUSDT spot.

- **Futures.** The window volume was at least 100 × the order in **1 of 36 windows**, at the
  2022-07-01 block start (1.29 ×).
  - Median ratio over the 36 windows: 0.14.
  - Block-start windows from 2023 on: 0.03 to 0.30.
  - Block-end exits from 2024H2 on: 0.01 to 0.05. On 2026-06-30, 20:00-24:00 UTC, BTCUSD_260925
    traded 664,100 USD, against a short of about 907,000 USD.
- **Spot.** BTCUSDT cleared 100 × in 35 of 36 windows. It failed at 2026-01-01 00:00 (0.8 ×).
- Traded volume is necessary, not sufficient: it says nothing about depth or a paired fill. Depth
  before 2023 is not in the archive.

## 6. Amendment A1 and the first run

The first report run (`35cc7a3`, script and output kept at that commit) read each expiry as the
end of the contract's last hourly bar. The archive pads expired contracts with zero-trade bars,
and for six contracts it has isolated prints in the 08:00 bar. So 16 of 18 expiries were read as
09:00 or 10:00 UTC, and the post-expiry entries were placed there.

A1 reads the expiry as 08:00 UTC on the last trading day, checked against that day's tick data
(§2). It was made after the first run's outcomes had been seen. To keep it from loosening anything,
the report computes every condition under both readings, and the verdict could only be WORTH ONE
TRIAL if both gave it.

Two consequences need stating:

- **The safeguard closed the door entirely.** D under the first run's reading fails whenever A1
  moves any expiry. So after A1, WORTH ONE TRIAL was out of reach whatever S, X and L showed. This
  is stricter than the protocol, not looser.
- **The first run's reading had a fallback the protocol does not state.** If the last bar ended
  more than a day after the symbol date, it used the symbol date at 08:00. This applied to
  BTCUSD_230929 and BTCUSD_231229.

| Reading | B | Median | Blocks ≥ 8.28% | Recent B | E | Recent E | L2 | D | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| A1 (08:00 delivery) | 7.52% | 5.14% | 3 | 6.29% | 0.79% | −0.43% | 1 of 36 | FAIL (BTCUSD_260925) | REJECT |
| First run (end of last bar) | 7.60% | 5.36% | 3 | 6.31% | 0.85% | −0.41% | 1 of 36 | FAIL | REJECT |

## 7. Limits of this audit

- **Entry quotes, not executable prices.** `b` uses hourly closes. A short of about 0.9M USD into
  windows that mostly traded under 30% of 90M (median 14%) would move the price against the rule. The audit charges no
  impact.
- **Index, not settlement.** The basis is measured against the index. Settlement used Binance's
  delivery price, which the archive does not hold.
- **Stub accrual is an assumption.** For a stub, `b × h / 365` assumes linear convergence. The rule
  would actually close the stub at the market at the block end.
- **Only the rule's own dates are sampled** (27 entries, four hours each). The basis between
  entries is not part of the verdict and was not computed.
- **Development data.** These quotes are the same days the edge search has used. A trial on them
  would not be independent of this look. The audit's REJECT makes that moot.

## 8. What this closes

The review left one hypothesis open for a data audit, and this audit rejects it on its own falsifier,
in the recent period and on capacity. The other two shortlisted ideas were rejected by the review
itself (C1 with spot pledged as margin: at most 0.76% excess; stETH: −0.95%). The programme's stop
rule 3 therefore applies: no remaining hypothesis has a stated economic reason that survives
review and data. **The loop closes with K = 17 of 24**
([`docs/autoresearch.md`](autoresearch.md), amendment of 2026-12-18).
