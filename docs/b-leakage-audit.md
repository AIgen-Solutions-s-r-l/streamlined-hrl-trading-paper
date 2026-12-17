# Review item B: leakage audit (2026-12-17)

## What was audited

- AlphaPulse (`AIgen-Solutions-s-r-l/AlphaPulse`), read-only.
- **v1 pipeline:** commit `7e29554d` (2025-09-06), which added both `comprehensive_validation.py`
  and the result file it wrote (`checks/data/alphapulse_results_20250906_133138.json`). Paths below
  starting with `ev/` are under `src/alpha_pulse/research/empirical_validation/`. Line numbers for
  the v1 pipeline refer to this commit.
- **Later code:** `main` at `68939611`. Other paths are under `src/alpha_pulse/` at this commit.
  None of it produced a v1 result.

The regenerated price series reproduce the market return of all 12 runs in the result file
(`checks/leakage_audit.py`, part 1), which ties that file to this simulator and price transformation.

## Controls

Status is for the v1 pipeline. "Elsewhere" lists related code that exists in `main`.

| Control (paper §5.1 and review B) | v1 pipeline | Evidence | Elsewhere in AlphaPulse |
|---|---|---|---|
| Event-time alignment | **Partial** | Signals read `data.iloc[:i+1]` (`ev/experiments/baselines.py`, `BaseStrategy.run_backtest`, l. 108-115). No ingestion timestamps. Full-sample standard deviation rescales the whole series (`comprehensive_validation.py`, `modify_data_for_market_condition`, l. 177-181). | Causal rolling normalization in `rl/env.py`, `_setup_causal_normalization` (`ed4da17b`, 2026-07-16). `data_lake/lake_manager.py:445` stamps `_ingestion_timestamp`; no reader that filters on it was found. |
| As-of joins | **Not found** | One synthetic table, no join. No handling of revisions. | No `merge_asof` outside tests. |
| Survivorship bias | **Not found** (one synthetic instrument) | `ev/simulation/market_simulator.py` | **Partial:** `cross_sectional/universe.py`, `select_universe` (point-in-time membership, `ed4da17b`); its `CANDIDATE_POOL` was hand-picked in July 2026 and the module says it is survivor-biased. Delisting write-off in `cross_sectional/book.py`. Splits, not dividends, in `utils/split_adjustment.py` (`fb33e540`, 2026-07-03). |
| Feature lineage | **Not found** | No versioned features or snapshots. | **Placeholder:** `data/lineage/lineage_tracker.py`, `LineageTracker` (`db43e410`) stores nothing. `data_lake/data_catalog.py:489` calls `track_transformation` with arguments the stub does not accept. |
| Data lag | **Not found** | Signal from close of bar *t*, fill at the close of bar *t* (`baselines.py` l. 112-115). | `shift(1)` in `select_universe` and `rl/env.py`. `models/market_regime_hmm.py:60` declares `feature_lag = 1`; no code reads it. No publication or vendor lag anywhere found. |
| Train/validation/test separation | **Not found** | All bars after warm-up are evaluated; nothing is trained. | **Partial, unused for v1:** `ev/experiments/run_validation.py` l. 245-247 (70/30) with `ev/agents/lstm_agent.py` l. 220-222 (80/20). `scripts/cross_sectional/walkforward.py` and `scripts/rl/walkforward_eval.py` (`ed4da17b`): walk-forward folds with purge. |
| Test set used for tuning | **No test set exists.** Whether rule parameters were chosen after seeing results cannot be determined | The script has no tuning loop; parameters are fixed in `BaselineComparison`. Script and results arrive in one commit. | No untouched final holdout found. |

## Other findings

1. **The four market conditions are one path.** Each scenario builds a new simulator with seed 42,
   then rescales returns linearly. For a given horizon the four return series have correlation
   1.000000 (`checks/leakage_audit.py`, part 2). The 12 runs rest on three price paths.
2. **HRL arm received the true regime.** `generate_mock_lstm_signals`
   (`comprehensive_validation.py` l. 194-200) reads the simulator's `regime` column of the current
   bar. The 36 HRL values in the result file are all exactly zero return. The paper reports none.
3. **ELTRA was not run.** The v1 script imports `LSTMForecastingAgent` and never creates it.
4. **The LSTM target is inside its input** (`ev/agents/lstm_agent.py`, unused for v1).
   Features and targets are concatenated (l. 226), and the target is read from the last input row
   (l. 259), which already holds the same log return (features l. 151, targets l. 190). Scalers are
   fitted before the validation split (l. 216-222). The confidence head has no loss term.
   This must be fixed before any forecasting result is produced.
5. **No costs.** `execute_trade` charges no fee, spread, slippage or impact. The simulator's
   `bid`/`ask` columns are not read.
6. **Statistical tests are placeholders** in the result file (M4).
7. **Ranking claim contradicted.** Mean Reversion has the highest return in 8 of 12 runs, not 11
   (`checks/leakage_audit.py`, part 3).

## Data used by v1

**Synthetic only** for every result that can be traced to an artifact.

| Property | Value |
|---|---|
| Instruments | One simulated series, initial price 50,000; no ticker |
| Frequency | Hourly |
| Period | None. Timestamps start at 2024-01-01 and are labels |
| Horizons | 7, 30, 90 days, four rescalings each |
| Rows | 11,904 (errata, item E) |
| Seed | 42 |

The paper also states figures that read as measurements on real data, for which no artifact was
found: regime classification accuracy (p. 16), adverse selection (p. 17), the LUNA/FTX/COVID table
and VaR validation (p. 18). They are now marked unverified. AlphaPulse holds an S&P 500 backtest
(`results/sp500_backtest/`, April 2025); v1 does not report it and it was not audited.

## Existing tests

No test covering the v1 pipeline (`empirical_validation`) was found.

The tests for the later code were run at `68939611` in a temporary copy, Python 3.12, with
pandas 2.3.3 and numpy 2.4.6 as in `poetry.lock`, other dependencies unpinned, and without the
repository's `conftest.py` and pytest configuration. **260 passed, 0 failed.**

| Tests (under `src/alpha_pulse/tests/`) | Passed |
|---|---|
| `cross_sectional/` | 215 |
| `utils/test_split_adjustment.py` | 25 |
| `rl/test_env_hygiene.py` | 11 |
| `rl/test_baselines.py` | 9 |

With pandas 3.1.2, which the lock file does not use, part of `cross_sectional/` failed.
These results say nothing about v1. No experiment was run.
