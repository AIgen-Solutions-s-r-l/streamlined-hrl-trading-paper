# Real-data pipeline: Binance spot, hourly and 5-minute (items B, M1; issues #1, #8)

Public Binance spot klines from `https://data.binance.vision` (no account, no key), 2018-01 to
the latest complete month, for a survivorship-aware universe of USDT pairs. Market data live
outside git (default `~/.cache/hrl-paper/data`, override with `HRL_DATA_DIR`); only metadata is
committed. Decisions and their reasons: `docs/decisions/DATA.md`.

## Commands

```sh
cd experiments/data
uv sync                                  # Python 3.12, uv.lock
uv run python fetch.py all               # ~15 min, ~3.8 GB; resumable, every zip SHA-256 checked
uv run python splits.py                  # splits.json (deterministic, no data needed)
uv run python build.py                   # ~1 min on 48 workers; panel + dense arrays + report
uv run pytest tests ../envs_real/tests   # 85 tests; data-dependent ones skip without the data
uv run python ../envs_real/bench.py      # CPU throughput -> envs_real/bench_cpu.json
```

Perpetual futures (batch E4 preparation; section "Perpetual futures" below):

```sh
uv run python fetch_perp.py all          # USDⓈ-M klines, mark, premium, funding, open interest
uv run python build_perp.py              # needs build.py's panel; ~2 min
uv run pytest tests/test_perp.py ../envs_carry/tests
uv run python ../envs_carry/bench.py     # CPU throughput -> envs_carry/bench_cpu.json
```

`fetch.py all` runs `symbols` (list every symbol on the source), `ranking` (daily klines of all
candidates), `select` (`universe.json`), `bars` (1h and 5m klines of the universe) and
`manifest` (`manifest.json`). It refuses any month from 2027-01 (frozen final test).

## Committed files

| File | Content |
|---|---|
| `manifest.json` | every downloaded zip: symbol, month, SHA-256 (equal to the published `.CHECKSUM`), bytes, rows, first/last bar, missing bars inside the month, duplicates, off-grid rows, zero-trade bars, largest gaps; the exclusion list; totals |
| `universe.json` | selection rule and parameters, the 60 period-top pairs, every monthly point-in-time top 20 (2018-02..2026-11), per panel pair its listing episodes, first/last bar and status, and first/last date and status of every candidate |
| `splits.json` | segments (warm-up, development, unused, frozen final test) and nine walk-forward folds with a 30-day embargo |
| `build_report.json` | counts and checks of the build (no market data) |
| `FEATURES.md` | feature lineage table, generated from `features.py` |

## Universe (rule in `universe.py`, numbers from `universe.json`)

- **Candidates:** 794 USDT pairs ever listed on the source; 714 after excluding fiat-pegged
  tokens, leveraged tokens and gold tokens; 592 after also excluding 118 tokenized equities
  (2026) and pairs without daily data in the period. **196 of the 592 are delisted.**
- **Point-in-time top 20 (item B):** at each month start, the pairs listed then (a daily bar on
  the previous day, current listing episode at least 30 days old) ranked by the median daily
  quote volume of the previous 30 days, using data before the month only. 165 distinct pairs
  enter it at least once. In 2018 and January-February 2019 fewer than 20 pairs qualified
  (6 in February 2018: few USDT pairs existed and each must be 30 days old).
- **Period top 60 (task):** highest mean monthly share of quote volume, 2018-01..2026-11. All 60
  are also in the point-in-time union, so the panel has **165 pairs, 30 of them delisted**
  (6 delisted pairs are in the top 60: BCC, BCHABC, BTT, EOS, FTM, MATIC). This set is chosen
  with hindsight; the environment uses it only for diagnostics and throughput.
- Listing and delisting dates are the first and last bar; a gap over 7 days starts a new
  listing episode (LUNA: Terra until 2022-05-13, new token from 2022-05-31; FTT relisted 2023-09).
  In the panel, episode membership is causal: an hour belongs to the episode while at most 168
  hourly bars are missing; a monthly rank holds only in the episode that earned it.

## Data volume

| | Files | Rows | Size |
|---|---|---|---|
| 1d klines (ranking, all candidates) | 27,560 | 824,983 | 48 MB |
| 1h klines (panel) | 9,816 | 7,095,562 | 327 MB |
| 5m klines (panel) | 9,816 | 85,138,735 | 3.29 GB |
| Panel Parquet (`bars_1h`, `bars_5m`, `features_1h`) | 3 | 7.11 M / 85.3 M / 7.11 M | 0.4 / 3.3 / 0.5 GB |
| Dense arrays for the environment | 13 | 78,144 h x 165, 937,728 x 165 | 2.9 GB |

Quality, from the manifest and `build_report.json`: 4,375 hourly bars are missing between the
first and last bar of listing episodes, plus 168 per episode that ends (the 7 days in which a
delisting cannot yet be told from an outage): 9,751 flagged missing hourly rows and 123,347
five-minute rows in all, none filled; 2 duplicate hourly rows (first kept);
258 hourly and 1,446 five-minute rows off the time grid, all from the exchange restart of
2018-02-09..11 in the six pairs listed then (dropped, hence missing). Aggregating complete hours
of 5-minute bars reproduces the hourly archive except for 778 closes (0.011%, almost all 2021),
11,464 highs (0.16%) and 7,338 quote volumes (0.10%, almost all 2021) out of 7.09 M hours. Both
archives are kept as published: decisions read hourly features, fills read 5-minute bars.

## Panel (`$HRL_DATA_DIR/panel`)

- `bars_1h.parquet`, `bars_5m.parquet`: one row per (symbol, bar) inside a listing episode;
  `ts` = bar open (UTC), `ts_avail` = bar close + publication lag (0 s), `episode`, `missing`
  (row present only as a flagged gap), `zero_trade`, raw OHLCV, quote volume, trades, taker buy
  volumes. No forward fill, no price adjustment.
- `features_1h.parquet`: the features of `FEATURES.md`, keyed like `bars_1h`.
- `dense/`: float32 `[time, asset]` arrays on the fixed grid from 2018-01-01 and `meta.json`
  (symbols, feature names, SHA-256 of `universe.json`, `manifest.json`, `splits.json`); read by
  `experiments/envs_real`.

## Tests (`tests/`)

| Test | What it checks |
|---|---|
| `test_features.py` | shuffling all rows after *t* leaves features at <= *t* unchanged, including inside outages and delisting gaps (synthetic and real BTC, LUNA); truncation; episode membership is causal; hourly and daily gap rules agree; no window crosses a listing episode; missing bars stay missing; stored panel features equal a recomputation |
| `test_checksums.py` | checksum parsing; download verifies, resumes and replaces a corrupted file; a bad body is rejected; microsecond timestamps; every file in `manifest.json` matches its SHA-256 and published checksum on disk |
| `test_asof.py` | as-of index at boundaries and against brute force; monthly rank switches exactly at the month start and is not inherited by a relisted ticker |
| `test_splits.py` | `splits.json` equals `splits.py`; segments contiguous; train < validation < test, 30-day embargoes, test blocks tile 2022-01..2026-06; the final test is refused; the panel ends before it |
| `test_survivorship.py` | point-in-time ranking on synthetic listings/delistings; a reused ticker starts afresh; ranking ignores the future; members traded the day before the rebalance (BCHABC not in December 2019); delisted pairs in the universe and in monthly top 20s; membership only within a listing episode 30+ days old; delisted pairs have bars in their period and none after |
| `test_build.py` | kline columns land in the right fields; grid placement, duplicates, off-grid rows; final-test bars refused; 5m/1h agreement above 99.5% |

## Perpetual futures (USDⓈ-M; `perp.py`, `fetch_perp.py`, `build_perp.py`, `perp_features.py`)

Data and environment preparation for batch E4 (funding and basis carry). No strategy here.
Decisions: `docs/decisions/DATA.md`, section "Perpetual futures and the carry environment".

- **Source:** `data.binance.vision/data/futures/um`: monthly `klines` (1h, 5m),
  `markPriceKlines` (1h), `premiumIndexKlines` (1h), `fundingRate`, and daily `metrics` (open
  interest), requested 2019-09..2026-11. The archive starts in 2020-01; open interest in 2020-09
  at the earliest. Every zip SHA-256-checked against its published `.CHECKSUM`.
- **Universe (`perp_universe.json`):** contracts named like a panel pair (same base, 1000 /
  10000 / 1000000 / 1M multiples, aliases LUNA2 and BCH); joined to the spot pair on the hours
  where both causal listing episodes overlap and prices agree (median |log(perp / (mult x
  spot))| <= 2%). 158 of 165 spot pairs, 162 joined segments, 30 with a perpetual that was later
  delisted. Listing episodes count only bars with trades: the archive keeps flat zero-trade bars
  for 28 dead contracts (269,731 hours). Funding intervals as published (8/4/2/1 h; 41
  contracts changed, dated history per contract).
- **Panel (`$HRL_DATA_DIR/panel/perp`):** `bars_perp_1h.parquet` (trade OHLCV + mark + premium,
  per contract, as published, `zero_trade` flag), `bars_perp_5m.parquet`, `funding.parquet`,
  `oi_5m.parquet`, `features_perp_1h.parquet`; `dense/`: float32 [time, spot column] arrays per
  spot unit (`p_*`, `m5p_*`, `p_features`, `p_segment`) + `meta.json`, read by
  `experiments/envs_carry`.
- **Committed:** `manifest_perp.json`, `perp_universe.json`, `build_report_perp.json`; the perp
  part of `FEATURES.md`.
- **Tests (`tests/test_perp.py`):** readers and paths; funding times on the hour; funding placed at
  the hour it closes and visible one bar later; funding sums against brute force for three lags;
  basis joins bars of the same open time and never fills; open-interest as-of against brute force;
  shuffling future rows and truncation leave past features unchanged (synthetic and real BTC);
  no window crosses a segment start; matching under ticker reuse and multipliers; perp episodes
  follow the spot rule; 2027 refused. With data: manifest checksums on disk (sampled), LUNA ->
  LUNA2 and delisted contracts, dense segments and the one-hour-shift check of the spot/perp
  join, funding times, intervals and visibility in the stored features.

### Data volume (perpetuals)

| | Files | Rows | Size |
|---|---|---|---|
| 1h trade klines | 8,505 | 6,144,829 | 266 MB |
| 5m trade klines | 8,505 | 73,737,523 | 2.74 GB |
| 1h mark-price klines | 8,575 | 6,189,900 | 140 MB |
| 1h premium-index klines | 8,278 | 5,957,784 | 122 MB |
| fundingRate | 8,281 | 901,088 events | 8 MB |
| metrics (open interest, daily files) | 211,489 | 60,311,644 snapshots | 2.4 GB on disk |
| Panel Parquet (`bars_perp_1h`, `bars_perp_5m`, `features_perp_1h`, `funding`, `oi_5m`) | 5 | | 0.7 / 2.8 / 0.4 / 0.005 / 0.8 GB |
| Dense arrays for `envs_carry` | 25 | 78,144 h x 165, 937,728 x 165 | 3.3 GB |

159 contracts, 2020-01..2026-11. Open interest starts 2020-09 (BTCUSDT; median contract
2022-01) and covers 85% of joined hours. From `build_report_perp.json`: 5,808,486 joined
asset-hours; inside them 8,670 hourly perp bars and 3,396 spot bars are missing (none filled),
19,690 mark and 22,228 premium bars missing; 868,451 funding events, 77.7% positive, 0.5% zero,
21.8% negative (a description of the data, not a strategy result); 269,731 zero-trade hourly perp
bars, almost all from 28 contracts after they stopped trading (no price in dense arrays); funding times at most 47 ms off the hour; no
duplicate or misaligned rows.

### Gap audit and risk-free rate (autoresearch, 2026-12-18)

```sh
uv run python audit_gaps.py        # -> gap_audit.json (counts only; rows before 2026-07-01)
uv run python riskfree.py verify   # 3-month T-bill CSVs against riskfree/manifest.json
```

- `audit_gaps.py` counts every gap kind (mark, premium, spot and perp bars, funding events) over
  the development panel, the test blocks, the hours a book may hold, and BTCUSDT and ETHUSDT. The
  rule for each gap kind is in `docs/protocol-real-e5.md` §2 and `docs/decisions/DATA.md`. The
  counts in the paragraph above come from `build_report_perp.json` and include 2026-H2; those in
  `gap_audit.json` stop at 2026-06.
- `riskfree.py` holds the U.S. Treasury's Daily Treasury Bill Rates (13-week coupon equivalent),
  2021-12 to 2026-06, one committed CSV per month with its SHA-256. The rate for UTC day D is the
  last one dated D − 2 or earlier.
