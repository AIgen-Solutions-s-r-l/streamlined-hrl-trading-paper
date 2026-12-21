# Decisions and errata, real-data pipeline and replay environment (issues #1, #8)

Scope: `experiments/data/` (Binance download, universe, panel, features, splits) and
`experiments/envs_real/` (JAX replay environment). Review items: B (real data, leakage controls,
walk-forward, frozen test) and M1 (environment for the HRL comparison). No experiment, model fit
or result is produced here, so nothing in the paper changes and there is no erratum yet.

## Errata

None. This pipeline produces no number that the paper reports. Parameters marked *assumed* below
are inputs, not results, and must be calibrated or justified before the protocol freeze.

## Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-17 | Source: public Binance spot monthly klines from `data.binance.vision`, 1d / 1h / 5m, 2018-01 to 2026-11 (latest complete month on 2026-12-17). Every zip is checked against its published `.CHECKSUM` (SHA-256); `manifest.json` lists every file with checksum, size, rows, first/last bar, missing bars and duplicates. | Public, no account, keeps delisted pairs (the source item B asked for). |
| 2026-12-17 | Candidates: every USDT spot pair with a monthly file from 2018-01 on, delisted ones included, except (1) fiat currencies and fiat-pegged tokens (list in `common.py`; U, KGST and BKRW were found by a near-constant daily price), (2) leveraged tokens (`<BASE>UP/DOWN/BULL/BEAR` with a listed base, and BTC's BULL/BEAR), (3) tokens tracking non-crypto assets: gold (PAXG, XAUT) and pairs named `<ticker>B` first listed from 2026-06-01 (AAPLB, NVDAB, SPYB, ...; 118 pairs). | The study is about crypto assets. Rule (3b) is a naming rule checked by eye against prices, not an official list; it is recorded in `universe.json`. |
| 2026-12-17 | Universe = union of two sets. (a) Item B's point-in-time rule: at each month start m, the pairs listed then (a daily bar on the day before m, in a listing episode that started at least 30 days before m) ranked by median daily quote volume of the 30 days before m; every pair that is ever in a monthly top 20 is kept (165 pairs). (b) The task's "top 60 over the period": highest mean monthly share of candidates' quote volume, 2018-01 to 2026-11. All 60 are in (a), so the panel is the 165 pairs of (a). | (a) makes the monthly top-N (N <= 20) exact and survivorship-free: the ranking is over all listed pairs, uses data before m only, and a reused ticker starts a new episode. (b) is selected with hindsight (test folds and the unused 2026-H2 included); it is used only for diagnostics and the throughput benchmark. The research default of the environment is (a) with monthly eligibility. Mean of monthly shares weights 2018 like 2025 despite volume growth. |
| 2026-12-17 | Listing and delisting dates come from the data (first and last bar). A gap of more than 7 days splits a pair into listing episodes (e.g. LUNAUSDT: Terra until 2022-05-13, the new token from 2022-05-31; FTTUSDT relisted 2023-09). Episode membership is causal: an hour belongs to the episode while the last bar is at most 7 days old. No window, fill or price is carried across an episode boundary. | A ticker can be reused for a different token. Membership decided by whether the pair later comes back would leak the delisting into features and eligibility during the gap (found in review, see below). |
| 2026-12-17 | No price adjustment. Renamed or swapped tokens (BCC to BCHABC to BCH, MATIC to POL, FTM to S, LEND to AAVE, ERD to EGLD, RNDR to RENDER, AGIX to FET) are separate pairs: a delisting followed by a new listing, not one chained series (the first/last dates in `universe.json` match these swaps within 1-4 days). | Spot pairs have no splits or dividends. Swap ratios and dates are not in the source; chaining would need them. The environment sells at the last bar, with costs, which is conservative. |
| 2026-12-17 | Event time: UTC grid from 2018-01-01 00:00. A bar sits at its open time and is available at its close. Missing bars stay NaN with `missing=True`; nothing is forward-filled in the panel. Duplicate open times keep the first row; misaligned rows are dropped; counts are in `build_report.json`. | Missing bars flagged, not invented. |
| 2026-12-17 | Publication lag 0 s for kline features; latency is modelled in the environment (`exec_delay_5m`, default 0, sensitivity 1-2 bars as item B proposes). | The archive holds the bars the exchange publishes at each close. Delaying the fill is equivalent and keeps feature timestamps exact. |
| 2026-12-17 | Features: returns (1h, 24h, 168h, 90d), realised and Parkinson volatility, volume, taker imbalance, missing-bar count, ELTRA's six trend x volatility classes with item B's +-10% band (to be approved; mapping to simulator states is M2), monthly point-in-time rank. Lineage in `FEATURES.md`, generated from the code. | Item B: causal features with explicit lag and lineage. |
| 2026-12-17 | Splits as item B proposes: development 2019-01-01 to 2026-06-30, nine walk-forward test blocks of 6 months from 2022-01, expanding training from 2019, 6-month validation, embargo 30 days between train, validation and test; 2026-07 to 2026-12 unused; calendar 2027 frozen final test. 2018 is feature warm-up only. Status: proposal for the freeze. | Item B plan. The 30-day embargo is a choice (label horizons up to 7 days plus holding periods up to 23 days); episodes are confined to their segment, so none crosses the embargo. |
| 2026-12-17 | The final test is enforced in code: `fetch.py` and `build.py` refuse months from 2027-01; the environment refuses to sample `warmup`, `unused` and `final_test`. | Freeze the final test and never use it for tuning (item B). |
| 2026-12-17 | Environment costs use item B's proposal as defaults, all *assumed*: fee 10 bps, half spread 2 bps BTC/ETH and 10 bps others, impact `c * sigma_d * sqrt(Q/ADV)` with c = 1, participation cap 1% of each 5-minute bar's quote volume, unfilled quantity re-decided at the next hour. The paper's alternative (lambda = 0.1, gamma = 0.6) is a configuration. `cost_scale` gives the 0.5/1/2 sensitivity. | Items B, C, E. No quote data were downloaded, so spreads are not calibrated (unverified). |
| 2026-12-17 | Impact is charged on each hour's parent order as one metaorder (marginal cost per child), not per 5-minute child. | Charging each child separately would make splitting within the hour free alpha under a square-root law. Limitation: splitting a trade across hours still lowers the modelled impact; the replay cannot move prices. |
| 2026-12-17 | Fills at the 5-minute bar VWAP (quote volume / volume); no fill in a bar without trades. | Best available price per bar without trade data; partial fills bounded by the bar's volume. |
| 2026-12-17 | Long-only with signed cash, `max_gross` = 1 (item C's `L_max`). | Spot margin interest history is not in the source; leverage would need a financing cost (item B: long-only if no history). |
| 2026-12-17 | When a pair stops trading, positions cannot be sold and are marked at the last price; when the listing episode ends (7 days without bars) they are written off at the last price x (1 - `delist_haircut`), no trading costs. Default haircut 0, sensitivity 0.5 and 1 (*assumed*, unverified). | Causal: the simulator does not know at the last bar that it is the last. Delisting announcements, which would allow an earlier sale, are not in the source. A first version sold at the last bar, which used future absence and let a buy in that bar escape the sale (review). |
| 2026-12-17 | The interface of `envs_real` is defined in its README. | `experiments/m1/README.md` did not exist on `v2` when this was built. |
| 2026-12-17 | uv project in `experiments/data/` (Python 3.12, lockfile) covers both directories. | JAX wheels; one environment for pipeline, environment and tests. |
| 2026-12-17 | The gross cap `max_gross` is enforced on every 5-minute bar's fills: sales execute first at the bar's VWAP with their costs; buys are then scaled so that gross exposure after the bar is at most `max_gross` x value after the bar, at the bar's prices, with the marginal cost bounded by fee + half spread + (1 + gamma) x `impact_cap` (the impact function's Lipschitz constant). The episode ends if value falls below 1% of the initial value. | Item C's constraint must hold on positions, not only on targets. Budgeting at the previous bar's marks, without sale costs, or with `impact_cap` as the marginal bound still allowed gross 1.6 on a LUNA rotation and a negative cash balance (second review). |
| 2026-12-17 | A held asset that becomes ineligible must be sold: target 0 and execution fraction at least the TWAP pace until the holding is gone, even if it becomes eligible again. | Otherwise an execution policy could keep positions that the monthly universe excludes (both reviews). |
| 2026-12-17 | At a listing-episode transition every parent order in the asset is cancelled, with or without holdings; its opportunity cost against the recovery price is reported. | A flat account kept its buy order across a direct transition and bought the replacement token (second review). |
| 2026-12-17 | The research column set (every pair that is ever a monthly member) is chosen with hindsight; observations zero the features of columns not yet known at the decision (never a member so far). | 31 never-yet-member columns were visible in June 2021 (second review). The width of the action space still reflects the full period; only zeros enter for future members. |
| 2026-12-17 | A monthly rank is valid only in the listing episode that held it at the month start; episode gaps mean "more than 7 days without a bar" in both the daily and the hourly rule. | The relisted LUNA inherited rank 4 for 17 hours; the rules differed at exactly 7 missing days (second review). |
| 2026-12-17 | Impact cap applied to the parent order's cumulative impact, not to each child. | A per-child cap made two fills cheaper than one (review). |
| 2026-12-17 | Implementation shortfall is reported as execution (fills and costs against the decision price) plus opportunity (unfilled parent x price move over the hour). | Execution-only shortfall hides the cost of not filling (review). |
| 2026-12-17 | Off-grid kline rows are dropped and become flagged missing bars: 258 hourly and 1,446 five-minute rows, all 2018-02-09 to 2018-02-11 in the six pairs then listed (exchange restart). 5-minute and hourly archives disagree for 0.01% of closes, 0.16% of highs and 0.10% of quote volumes of complete hours; both are kept as published. | No realignment or reconciliation is justified by the source; the warm-up year is not sampled. |

## Review record

2026-12-17, before the pull request: adversarial review of the code and data by Codex
(high reasoning) and an independent Claude agent, briefed without the author's conclusions.
Confirmed and fixed: purchase in a delisting's last bar kept units that were later valued at the
price of the new token reusing the ticker (1e6 to 2.3e9 USDT on LUNA); gross cap only on targets;
sale at the last bar used future absence; non-causal episode membership in gaps (also found by
the author); default columns selected with hindsight; a just-delisted pair could still rank in
the monthly top 20 and a reused ticker inherited its predecessor's age; per-child impact cap;
optional exits; missing opportunity shortfall; unchecked start hours, schedule lengths and
duplicate columns; no insolvency stop. Each has a regression test (`experiments/envs_real/tests`,
`experiments/data/tests`).

Second cycle (Codex, high reasoning, verdict FIX): the gross cap could still be breached through
sale proceeds valued at stale marks, ignored sale costs and incremental impact above
`impact_cap`; a direct episode transition left a buy parent; future-selected columns were
visible in observations; a relisted ticker inherited a monthly rank; compulsory exits lapsed on
re-eligibility; `reset_at` accepted traced or forbidden starts; `finish_hour` could skip bars;
write-offs dropped the opportunity cost; weights were wrong below 1 USDT of equity; x64 mode
failed. All fixed, each with a regression test. By the review protocol this was the last
cycle; no third external review was run.

## M1 interface

`experiments/m1/README.md` appeared on `v2` (PR #24) while this work was in progress. Its
environment interface is single-asset hourly `Episodes` from `m1.market.make_episodes`; a
drop-in real-data version is `experiments/envs_real/m1_episodes.py` (decisions below). The
native multi-asset, 5-minute environment is kept for the portfolio and execution levels.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-17 | Real windows are admitted by information at the first decision only (eligible, warm-up in the same listing episode, inside the split block); windows that run into a delisting are kept, with the price held in gaps and a write-off when the episode ends. | No survivorship filter on future outcomes. |
| 2026-12-17 | In gaps the adapter lets M1's `hour_step` trade at the held price with the last positive volume in the impact model. | M1's execution has no "no trade" state; a zero volume makes its impact term unbounded. Optimistic; affects outages (under 0.1% of hourly bars) and delisting tails. |
| 2026-12-17 | `scenario_ids` select strata of the causal trend x volatility class at the first decision (6 classes + undefined); `Episodes.regime` holds the causal class per bar. | Real data have no latent regime or synthetic market condition; item B's real-regime labels are the closest analogue. |
| 2026-12-17 | `optax` added to the uv project of `experiments/data`. | Imported by `m1.eltra`, which the adapter uses; `experiments/m1` is not modified. |

## Perpetual futures and the carry environment (batch E4 preparation, 2026-12-17)

Scope: `experiments/data/{perp,fetch_perp,build_perp,perp_features}.py`, `manifest_perp.json`,
`perp_universe.json`, `build_report_perp.json`, `experiments/envs_carry/`. Data and environment
only: no strategy is defined, backtested or evaluated, and no strategy return is computed.
Nothing in the paper changes, so there is no erratum.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-17 | Source: Binance USDⓈ-M monthly archives on `data.binance.vision` (`klines` 1h and 5m, `markPriceKlines` 1h, `premiumIndexKlines` 1h, `fundingRate`) and the daily `metrics` files (open interest), requested from 2019-09 to 2026-11. Same download rules as spot: published `.CHECKSUM` verified before a file is kept, resumable, data outside git, 2027 refused. `manifest_perp.json` lists every monthly file with SHA-256 and statistics; daily metrics files are listed per (symbol, month) with the SHA-256 of their `<day> <sha256>` lines, to keep the committed file small. | Public, no key; keeps delisted contracts. |
| 2026-12-17 | The archive starts in 2020-01 for every dataset (BTCUSDT's perpetual began trading on 2019-09-08; its first daily file is 2019-12-31). 2019-09..2019-12 are therefore absent, recorded, not filled. Open interest exists only in the daily `metrics` files, from 2020-09 at the earliest (later for most contracts). | No other public source without a key. |
| 2026-12-17 | Contracts fetched: every USDT perpetual whose name matches a spot pair of the panel: same base, a 1000 / 10000 / 1000000 / 1M multiple, or an alias (`LUNA2USDT` for the LUNA spot ticker after May 2022; `BCHUSDT` for `BCHABCUSDT`). 159 contracts for 159 of the 165 spot pairs; 6 have none (BCC, BCHSV, ERD, TFUEL, WIN, WRX). | Name rules find candidates; prices decide (next row). |
| 2026-12-17 | Point-in-time join: a spot pair and a perpetual are joined only on the hours where the spot pair's causal listing episode and the perpetual's causal listing episode overlap, and only if the median absolute log ratio of perp close to multiplier x spot close over their common hours is at most 2% (at least 24 common hours). The check is on price levels, not returns, and uses the whole overlap. Result: 158 spot pairs, 162 joined segments, 30 of them with a perpetual that was delisted (LUNA/Terra, FTT, SRM, MATIC, EOS, FTM, ...). | Identity of a contract is static metadata Binance announces at listing; the price check guards against ticker reuse (LUNA, and any future case) and wrong multipliers. Using the whole overlap for an identity check does not select on outcomes. BCHABCUSDT has no overlap with the BCHUSDT perpetual (renamed before 2020) and stays unjoined. |
| 2026-12-17 | A perpetual's listing episodes use the spot rule (more than 168 hours without a bar ends an episode) on bars **with trades**. The archive keeps publishing flat, zero-trade hourly bars for months or years after 28 contracts stopped trading (FTTUSDT at 1.59 from 2022-11-14 to 2026-11, many from 2024-10-28): 269,731 such hourly bars. They stay in `bars_perp_1h.parquet` as published, flagged `zero_trade`; in dense arrays and features a zero-trade perp bar has no price. | Found while checking the one rejected match (FTT's 2023 spot relisting against the dead perpetual). Counting those bars as presence would keep dead contracts listed and pay funding on them. |
| 2026-12-17 | Funding times as published, snapped to the hour (largest offset in the archive: 47 ms; more than 60 s would raise). Every event in the archive carries its interval (`funding_interval_hours`), none had to be inferred. Intervals in joined segments: 8 h (584,078 events), 4 h (276,913), 1 h (7,197), 2 h (263); 41 contracts changed interval at least once (history with dates per contract in `perp_universe.json`). | Task: record intervals as published; carry depends on them. |
| 2026-12-17 | Publication lags: trade, mark and premium klines 0 s (bar close, as spot). A settled funding rate is used from 60 s after its funding time, so the rate settled at the close of hour k enters feature row k + 1. Open interest snapshots from 15 minutes after `create_time` and only while at most 2 hours old (assumed: the archive does not say when a snapshot becomes public). | Conservative explicit lags (item B); the environment still accrues funding at the funding time itself. |
| 2026-12-17 | Features (`FEATURES.md`, perp section): basis of trade and mark price to spot at the same open time (no as-of fill), 24 h / 168 h basis means, premium index and its 24 h mean, last funding rate, its interval and annualised value, funding sums over 24 h / 7 d / 30 d (NaN until the window lies inside the segment), perp 24 h dollar volume and 30-day ADV, log open interest and its 24 h change. Perp prices are per spot unit (contract price / multiplier). No window crosses a segment start. | Task list; open interest only because the archive has it. |
| 2026-12-17 | Splits: the spot `splits.json` unchanged; `envs_carry` samples starts with `envs_real`'s `episode_starts` (forbidden segments raise) and admits an (asset, start) pair by eligibility at the first decision only. | Same walk-forward folds and embargo; no survivorship filter. |
| 2026-12-17 | Environment: one asset per environment, hourly decisions, both legs filled at the hour's VWAP of their own market (not 5-minute execution); spot costs as `envs_real` (10 bps fee, 2/10 bps half spread, square-root impact capped, 1% participation); perp taker fee 5 bps (Binance USDⓈ-M VIP 0, maker 2 bps as sensitivity; source: Binance FAQ "Binance Futures Fee Structure & Fee Calculations", dated 2026-05-01, accessed 2026-12-17, where the rates appear as a worked example; the 2020-2026 fee history is unverified); same half spread and impact law on the perp leg with the perp's ADV. | Carry positions are held for days to months; the 5-minute bars are kept in the panel for a later execution model. Fees are inputs, *assumed*. |
| 2026-12-17 | Funding accrues to the position held at the funding time: the position after the fills of the hour that closes at that time, valued at that hour's mark close; cash flow `-qp x mark x rate`. | Binance's rule (holders at the funding timestamp pay or receive); the tests pin the opening and closing timing. |
| 2026-12-17 | Margin: isolated wallet per asset; at each decision spot cash is deposited so that it covers max(current, target) perp notional / `perp_leverage` (default 1), and after the fills the excess over the held position's margin returns to spot cash; maintenance margin 1% of notional for every contract (*assumed*: Binance's tiered rates are not in the archive); liquidation checked against the hour's mark high/low for the position before and after the fills, and after funding; the remaining wallet equity is lost on liquidation (conservative stand-in for the clearance fee), negative equity is absorbed. | A margin buffer and liquidation were requested; the hourly mark high/low is the finest public mark path in the archive downloaded here. |
| 2026-12-17 | A spot episode end writes off the spot holding as in `envs_real`; a joined-segment end settles the perpetual at its last mark, without haircut. | Binance settles delisted perpetuals at a settlement price; the archive does not publish it (unverified), the last mark is the closest available value. |

Review record (perpetuals and carry environment), 2026-12-17, before the pull request: an
independent Claude agent, briefed with the code and the claims but not the author's
conclusions, reviewed look-ahead, accounting, funding timing, liquidation and the point-in-time
join. Confirmed and fixed: (1) the wallet was withdrawn to the target margin *before* the fills,
so closing the short was booked as a free liquidation at the mark (no fee, even in an hour
without perp trades) and a near-close lost the whole margin; now deposits happen before the
fills and the excess is released after them (regression tests
`test_closing_the_short_pays_costs_and_is_not_a_liquidation`, `test_near_close_keeps_the_margin`,
`test_partial_reduction_keeps_margin_for_the_unfilled_position`); (2) the observation showed the
funding rate settled at the close of the decision hour, before its 60 s lag; it now shows the
previous one. Noted, not changed: a stale perp mark is used for up to 168 hours after a contract
stops trading (the causal listing rule, as spot); zero-trade perp bars are missing, not zero
volume, in the ADV rolling means (as spot's missing bars); a full close at a VWAP far above the
reference mark with a thin wallet could leave a slightly negative wallet (not observed; the
identity still holds); no funding interval had to be inferred, so the spacing rule is unused.

## Data gaps, the mark rule and the risk-free series (autoresearch step 1, 2026-12-18)

Scope: `experiments/envs_carry/data.py` (`fill_mark`, `missing_funding_events`, `load_host(mark_rule,
end_hour)`), `experiments/data/audit_gaps.py` → `gap_audit.json`, and `experiments/data/riskfree.py`
with `riskfree/`. Data only: no strategy return is computed.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-18 | **Missing mark prices: rule `trade_fill`, the new default of `envs_carry.data.load_host`.** In an hour of a joined segment without a mark-price kline: if the perp traded, the mark close, high and low are that hour's trade close, high and low; otherwise the last mark of the segment is carried. The flag `p_mark_src` gives each row's source (0 published, 1 trade close, 2 carried, 3 unknown, −1 outside). | E4 amendment A1: forward-filling the mark for whole days (four for BTCUSDT) left the hedged leg at a stale price. The trade kline of hour h is published at the close of h, as the mark kline is, so the fill uses nothing that was unknown at that hour. The mark is an index-based fair price and the trade close is not, but over the four BTC days the filled mark stays within 0.5% of the spot close (tested). |
| 2026-12-18 | The legacy rule `ffill` stays selectable, and `experiments/edge/e4.py` requests it explicitly. The host arrays of E4's preregistered run have the same SHA-256 fingerprint before and after the change (`1c8d48d72fc4c0a4`, over every key E4 used). E1 uses `envs_real` and is untouched. | The task requires E1/E4 to stay reproducible as published. |
| 2026-12-18 | `load_host(end_hour=...)` reads only rows < `end_hour` from disk. Every array is causal, so the result equals the first `end_hour` rows of a longer load (tested). | 2026-H2 and 2027 must never be loaded by the loop (`docs/autoresearch.md` §4). E4's runner loaded the full panel and then truncated it. |
| 2026-12-18 | **Gap audit** (`gap_audit.json`, rows before 2026-07-01 only): every kind of gap is counted, and each has a stated rule. Spot bar missing: spot valued at its last close, no fill (as published), flag `s_mark_src`. Perp bar missing: no perp fill. Premium missing: not filled (features only). Funding event missing (implied by the published interval): pays nothing, counted per hour in `p_funding_missing` (70 events in the development panel, none for BTCUSDT or ETHUSDT in the test blocks). Mark high/low missing with the close present: never occurs. | The task asks for every gap of the same kind to be audited, with a rule for each. Only the mark gap has a same-hour, same-market price to fill from. Filling the others would mean inventing a price or a rate. |
| 2026-12-18 | The spot gaps of BTCUSDT and ETHUSDT in the test blocks are 2023-03-24 12:00-13:59 UTC (a Binance spot outage, while the perp traded). They are kept as published. | Two hours with a stale spot leg. Valuing spot from the perp would replace one market's price with another's. |
| 2026-12-18 | **Risk-free rate:** the U.S. Treasury's official Daily Treasury Bill Rates, column "13 WEEKS COUPON EQUIVALENT", one CSV per month from 2021-12 to 2026-06, committed with SHA-256 in `riskfree/manifest.json` (accessed 2026-12-18; the source publishes no checksum, so the checksum is of our download). The rate for UTC day D is the last one dated D − 2 or earlier; rf_D = rate / 100 / 365. | An official public primary source. The coupon-equivalent yield is the bill's holding return. The lag covers the Eastern-Time publication hour. Months from 2026-07 on are never requested. |

## The development cut at the disk read (HRL search, 2026-12-21)

Scope: `experiments/envs_real/data.py` (`dev_end_hour`, `read_rows`, `open_panel`, `load_host`),
`experiments/envs_real/dev_copy.py`, `experiments/envs_real/m1_episodes.py` (`make_source`), and the
replay loader of `experiments/xl` (`xl/real.py`). `docs/hrl-search.md`, section 8.3, item 9. No
strategy return is computed. The adversarial review of this change and the answers to its
findings are in `docs/decisions/XL.md` (same date).

| Date | Decision | Reason |
|---|---|---|
| 2026-12-21 | **Rows at or after 2026-07-01 00:00 UTC are never read from disk.** The cut is `dev_end_hour()` = the first hour of `unused` (or of `final_test`, if earlier), read from `splits.json`: hour 74,472. Every read of the panel's arrays goes through `read_rows`, which needs a panel opened (and checked) by `open_panel`, takes pairs rather than disk columns, and slices the memory-mapped file, copying only the slice. Row counts are whole numbers in [1, cut], converted to Python integers (no negative slice, no narrow-integer overflow); column and feature indices are checked. `end_hour` can stop a load earlier, never later (`PermissionError`). `m1_episodes.make_source` and `xl.real.build_source` read through it; `xl.real` no longer loads the whole panel and cuts afterwards. | Section 1 of `docs/hrl-search.md`: ordinary development runs read 2026-H2 into host memory. A cut after the load cannot prevent that. |
| 2026-12-21 | **The panel's schema is checked before any array is read** (`_disk_meta`): origin 2018-01-01 00:00 UTC, publication lag 0, `n_5m` = 12 `n_hours`, and every array's rows and columns as the metadata say, from the `.npy` headers only. | The cut is an hour index from that origin; a panel with another origin or misaligned arrays would move it. |
| 2026-12-21 | **Metadata come from the rows read** (`open_panel`). `symbols` = `pit_top20_union` = the pairs with a monthly top-20 rank before the end (159 before the cut). `n_hours`, `n_5m` and `last_month` are those of the rows read. Of the file's other fields only those that do not depend on later rows pass (`DEV_META_KEYS`: origin, feature names, field lists, lag, `splits_sha256`): not `top60`, not the file's union, not the fingerprints of the universe and of the raw manifest. | The panel's column set was chosen with data through 2026-11: every pair that is ever a monthly member. Its `meta.json` names six pairs that are members only from 2026-07 (one of them listed only after the cut). A pair that is listed before the cut but never a member before it is in the panel only because of a later membership, so keeping all pairs listed before the cut would still reveal five of them (review finding L04). The pairs are not named here for the same reason. |
| 2026-12-21 | **New research default `assets="pit20_dev"`** (`"all"` is the same list). `assets="pit20_union"` keeps its meaning, the union as built, with the file's two fingerprints (165 columns on the full panel, rows still cut at the disk read). Only `load_host`'s `"pit20_union"` branch (`_as_built`) reads them; no HRL code path does. | E1's preregistered grid asks for `pit20_union`, and its data id hashes those fingerprints. With 159 columns, E1's daily series changed in the 7th significant digit (summation order over columns). With the union as built, E1 reproduces (next row). |
| 2026-12-21 | **E1, E4 and E5 reproduce.** E1 was rerun in full with the cut loader (`run_e1.py`, output redirected to a temporary directory): its 1,134 ledger rows equal, field for field, those of the unmodified loader at the same commit. Against the published ledger, both runs differ in the same two fields only, in the last bits: the ridge coefficients of 9 context rows (about 1e-16 relative) and `target_gross` in the decision records of 90 rows (`0.2559397216170719` against `0.255939721617072`); every daily series is identical. That difference predates this change. E4 and E5 load through `envs_carry.data.load_host`, which is not changed and imports only unchanged helpers from `envs_real.data`. | The task requires the published E1, E4 and E5 results to stay reproducible as published. |
| 2026-12-21 | **Development-only copy** (`dev_copy.py`): the nine arrays the replay's loaders read (`h_features`, `h_episode`, `h_close`, `h_high`, `h_low`, `h_quote_volume`, `m5_close`, `m5_volume`, `m5_quote_volume`), rows before the cut, the 159 monthly members before it, the development `meta.json` (marked `dev_cut`), and `MANIFEST.json` with the shape, dtype, size and SHA-256 of every file. The SHA-256 of the source `meta.json` goes to `<copy>.source.json`, beside the copy. Size 2,676,083,277 bytes (2.49 GiB). `--verify` refuses, before reading any payload: anything in the tree but the nine arrays, `meta.json` and the manifest (a fixed inventory, whatever the manifest lists); symbolic links; a size, header shape or dtype that differs from the manifest; another row count than the end; and any byte beyond an array's header and payload. Then it re-hashes every file. | This copy is what GPU pods receive: there, 2026-H2 is physically absent. The source fingerprint depends on later rows, so it stays off the pod. |
| 2026-12-21 | **Upload to a pod**: `tools/runpod_job.py ... --upload ~/.cache/hrl-paper/dev-2026-07-01:/root/hrl-dev-data --cmd 'export HRL_DATA_DIR=/root/hrl-dev-data HRL_DEV_ONLY=1; ...'`. A fresh directory on a fresh pod, so nothing else is there. With `HRL_DEV_ONLY=1`, `open_panel` refuses a panel without a well-formed `dev_cut` mark (an integer end equal to the rows, at or before the cut); a malformed mark is refused with or without the switch. | One switch makes a pod fail closed if the full panel is ever put there. |
| 2026-12-21 | **Tests** (`envs_real/tests/test_dev_cut.py`, and on the xl side `tests/test_real_training.py`, `tests/test_real_synthetic.py`). On synthetic panels: no row or pair after the cut is returned; reads beyond the cut, negative or zero counts and invalid indices raise; NaN, inf, shuffled ranks and other episodes after the cut change no byte of any load; the copy is byte-identical to the cut loader; the manifest check catches tampering, extra files anywhere in the tree and oversized arrays before hashing; forged marks and schema changes are refused. An instrumented test requires every load of the panel to be memory-mapped and wraps the map so that any access other than a prefix slice ending at the cut, or a whole-array copy, raises: the loaders, the M1 adapter, the copy tool and (on the xl side) the replay's source builder pass, and two negative controls (a loader that copies the whole file before slicing, and an eager one) are caught. On the real panel: `load_host`, `m1_episodes.make_source` and `xl.real.build_source` (unbounded and bounded) give byte-identical arrays from the full panel and from the copy. A static test checks that in `envs_real` and `xl/xl/real*.py` the panel's arrays are opened only in `read_rows`, its `meta.json` only in `_disk_meta`, files only by three named hashing or header helpers, and nothing reads `universe.json` or Parquet. | "Nothing at or after the cut is readable through any path the training and evaluation code uses" (task). |

**Limits, stated.**

- On the full panel, `open_panel` parses `meta.json`, whose lists name the later members, and
  discards them before it returns. Only the development-only copy removes 2026-H2 from the disk.
  The kernel may read file pages past the cut into its page cache; no array of the process holds
  them.
- The last development row (hour 74,471, which closes at 2026-07-01 00:00) carries the July 2026
  monthly ranks, because a month's ranks take effect at the close of the previous month's last
  hour (build.py). They are kept (review finding L08): they are computed from June volumes only;
  no development decision uses them (an episode's last executed hour is at most that row, so its
  last decision is at most the row before); and they add no pair to the development union
  (checked: none is a member only at that row).
- `experiments/data/universe.json` and `perp_universe.json` are committed and list monthly members
  through 2026-11. They are in every clone, pods included. The training and evaluation code does
  not read them (static test).
- Not changed, and not paths of the HRL search (review findings L22, L23): `envs_carry` (E4, E5)
  reads the whole panel unless its caller passes `end_hour` (E5 does) and keeps the full-period
  perpetual segment metadata; `run_e1.py` and `run_e4.py` hash every panel file for their data
  ids; the data builders and the data test suite read the full raw archive and panel. They are
  maintenance and published runs; changing them would change published records.
- The dense panel was built from raw data through 2026-11. Its features are causal by the build's
  own tests (`experiments/data/tests`), and perturbing the panel after a fold's training end leaves
  that fold's inputs unchanged (`docs/decisions/XL.md`, 2026-12-21). The build itself was not rerun
  from raw data truncated at the cut, so prefix equality from raw inputs (autoresearch review 1,
  finding 2) remains unverified for the spot panel.
- Development runs made before this change did read 2026-H2 rows into memory. The paper must
  still say so (`docs/hrl-search.md`, section 1).
