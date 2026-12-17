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
