# Edge search: predeclared non-RL batches on the Binance replay (issues #1, #8)

Batch E1: protocol `docs/protocol-real-e1.md`, grid `grid_e1.json` (frozen at commit `d686c81`),
results `docs/e1-results.md`, decisions `docs/decisions/EDGE.md`.

```sh
cd experiments/data
uv run python fetch.py bars && uv run python build.py      # panel, outside git
uv run --with scipy pytest ../edge/tests -q                 # 16 tests (2 need the panel)
uv run --with scipy python ../edge/run_e1.py                # ~15 min CPU -> results/edge/e1/
cd ../.. && uv run --with numpy --with scipy python checks/e1_stats.py   # -> checks/e1_stats.out
```

- `e1.py`: schedule (21-day cycles), signals at rows <= the decision hour, ridge fitted on the
  fold's training segment, batched replay on `envs_real` (actual 5-minute fills, one-hour TWAP,
  hold with compulsory exits), and an hourly accounting reconciliation.
- `run_e1.py`: all strategies × nine test blocks × five stress cells -> `ledger.jsonl.gz` and
  `run.json` (commits, data checksums, timing). Host arrays are truncated at 2026-07-01.
- `tests/test_e1.py`: truncation and perturbation of the future, ridge training boundary, reused
  ticker and full write-off (synthetic and LUNA), compulsory exit, accounting identity, matched
  gross, convex constraints, cycle schedule.

## Batch E4: funding/basis carry

Protocol `docs/protocol-real-e4.md`, grid `grid_e4.json` (preregistration commit `823c2dd`),
results `docs/e4-results.md`, decisions `docs/decisions/EDGE.md` (E4 section).

```sh
cd experiments/data
uv run python fetch_perp.py && uv run python build_perp.py   # perpetual panel, outside git
uv run --with scipy pytest ../edge/tests/test_e4.py -q       # 23 tests (2 need the panels)
uv run --with scipy python ../edge/run_e4.py                 # ~6 min CPU -> results/edge/e4/
cd ../.. && uv run --with numpy --with scipy python checks/e4_stats.py   # -> checks/e4_stats.out
```

- `e4.py`: multi-asset books over per-asset `envs_carry` sub-accounts with one shared spot
  USDT pool. It implements the four-hour working window, the 10% no-trade band, hourly margin
  top-ups from a 5% cash reserve, compulsory two-leg exits, the C1-C5 rules and controls, the
  `funding_delay` transform, and an hourly NAV reconciliation (pool + sub-accounts =
  spot + perp + funding − costs − liquidation + insurance − write-off).
- `run_e4.py`: all books × nine test blocks × seven stress cells. C6's T09 sleeve is E1's T09
  via `e1.run_block`. Writes `ledger.jsonl.gz` and `run.json` (commits, data checksums, timing,
  and a descriptive funding table by half-year). Host arrays are cut at 2026-07-01.
- `tests/test_e4.py`: look-ahead (truncation, perturbation, funding publication lag on the real
  panel), accounting identity with costs, funding, liquidations and exits, hedge neutrality,
  liquidation at leverage 5 but not 1, dead contracts and write-offs, the funding-delay transform,
  rules, and grid constants.

## Programme and batch E5 (preregistered, not run)

Programme `docs/autoresearch.md`; protocol `docs/protocol-real-e5.md`; grid `grid_e5.json` (frozen
at the merge of its pull request on `v2`). Trial index `results/edge/trials.json` (K = 16).

```sh
cd experiments/data
uv run --with scipy pytest ../edge/tests/test_trials_index.py ../edge/tests/test_e5_prereg.py -q
uv run --with scipy python ../../checks/e5_prereg.py         # -> checks/e5_prereg.out
```

- `tests/test_trials_index.py`: the index against the E1 and E4 ledgers (trial sets, commits,
  Sharpe ratios, decisions).
- `tests/test_e5_prereg.py`: D1 is E4's C1 unchanged; SR* at K = 17; every stress states when it
  is fragile; for BTC and ETH, the `trade_fill` loader equals E4's `--diag-mark-fill` arrays.
- The runner (`e5.py`, `run_e5.py`, `tests/test_e5.py`) is written by the run task, after the
  merge.
