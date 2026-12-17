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
