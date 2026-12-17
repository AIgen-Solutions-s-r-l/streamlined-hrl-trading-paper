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
