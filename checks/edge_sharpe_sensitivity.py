#!/usr/bin/env python
"""Sensitivity of the Sharpe ratios of the real-data search to the time scale and to the benchmark
(external review of 2026-12-24, R6). Post hoc, on the committed ledgers: no new rule, no backtest, no
network. No decision of the search depends on these numbers.

1. Daily returns scaled by sqrt(365) against monthly returns scaled by sqrt(12), same series.
   Months: compound the portfolio's and the benchmark's daily returns inside the month, then
   subtract. The preregistered thresholds were set for the daily figure and are not applied to the
   monthly one.
2. Share of the squared deviations of the daily returns that falls in 8 days: the four whole days
   with no BTC mark price in the archive (docs/protocol-real-e5.md, section 2) and the day after each.
3. Share of the costs that falls on the last and the first day of the half-year blocks, where the
   simulation closes every position and starts again. It is an attribution by date, not
   the saving of a run without restarts.
4. SR0, the threshold of the deflated Sharpe ratio (Bailey and Lopez de Prado, 2014), with K = 17, for
   the preregistered mix (16 ratios against zero, D1's over bills) and for one benchmark (all 17 over
   bills).
5. The best daily-scaled Sharpe ratio over bills among the 16 distinct rules.

Results computed from Binance data: the output is under CC BY-NC-SA 4.0 (checks/BINANCE-NOTICE.md).
Ported from verifica/serie.py of the external review (branch codex/hrl-v2-review-2026-12-24).

usage: python checks/edge_sharpe_sensitivity.py     (standard library; writes the .out file)
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import statistics as st
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
lines: list[str] = []


def say(s: str = "") -> None:
    lines.append(s)


def load(run: str) -> list[dict]:
    with gzip.open(ROOT / "results/edge" / run / "ledger.jsonl.gz", "rt", encoding="utf-8") as f:
        return sorted((r for r in map(json.loads, f) if r.get("cell") == "base" or r["type"] == "context"),
                      key=lambda r: r["fold"])


def series(rows, name: str, key: str = "net") -> list[float]:
    rs = [r for r in rows if r.get("strategy") == name]
    assert [r["fold"] for r in rs] == list(range(9)), name
    return [v for r in rs for v in r["daily"][key]]


def context(rows, key: str) -> list:
    return [v for r in rows if r["type"] == "context" for v in r[key]]


minus = lambda x, y: [a - b for a, b in zip(x, y, strict=True)]  # noqa: E731
sr = lambda x, n=365: st.mean(x) / st.stdev(x) * math.sqrt(n)  # noqa: E731

e1, e4, fill, e5 = (load(x) for x in ("e1", "e4", "e4/diag_markfill", "e5"))
dates = [(dt.date(2022, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(1642)]
assert all(context(d, "days") == dates for d in (e1, e4, fill, e5))
rf, zero = context(e5, "rf_daily"), [0.0] * len(dates)


def monthly(x) -> list[float]:
    out = [math.prod(1 + v for _, v in g) - 1 for _, g in groupby(zip(dates, x, strict=True), key=lambda t: t[0][:7])]
    assert len(out) == 54
    return out


def pair(x, bench) -> tuple[float, float]:
    return sr(minus(x, bench)), sr(minus(monthly(x), monthly(bench)), 12)


stale, fixed = series(e4, "C1"), series(e5, "D1")
assert fixed == series(fill, "C1")
say("Real-data search, base costs, nine blocks, 1,642 days, 54 months. Post hoc; development data.")
say("C1 with corrected marks (E4's rerun) and D1 (E5) have the same 1,642 daily net returns")
say()
say("1. SHARPE RATIO BY TIME SCALE          daily x sqrt(365)   monthly x sqrt(12)")
for name, x, b in (("T06, against zero", series(e1, "T06"), zero), ("T09, against zero", series(e1, "T09"), zero),
                   ("C1, stale marks, against zero", stale, zero), ("C1, corrected marks, against zero", fixed, zero),
                   ("D1, over T-bills", fixed, rf),
                   ("best E1 rule before costs, against zero", max((series(e1, f"T{i:02d}", "gross") for i in range(1, 11)), key=sr), zero),
                   ("D1 before costs, over T-bills", series(e5, "D1", "gross"), rf)):
    d, m = pair(x, b)
    say(f"   {name:<41}{d:>+11.2f}{m:>+21.2f}")
others = {f"C{i}": pair(series(e4, f"C{i}"), zero) for i in range(2, 7)}
say("   C2 to C6, against zero: daily " + ", ".join(f"{v[0]:+.2f}" for v in others.values()) + "; monthly "
    + ", ".join(f"{v[1]:+.2f}" for v in others.values()))
allm = {**{f"T{i:02d}": pair(series(e1, f"T{i:02d}"), zero)[1] for i in range(1, 11)},
        **{k: v[1] for k, v in others.items()}, "C1": pair(stale, zero)[1]}
say(f"   monthly ratios above 1.5 against zero among the 16 rules: {', '.join(k for k, v in allm.items() if v > 1.5)}")
say()
gaps = ("2022-07-31", "2022-10-02", "2023-02-24", "2026-06-29")
idx = {dates.index(d) + j for d in gaps for j in (0, 1)}
say("2. SHARE OF THE SQUARED DEVIATIONS IN 8 DAYS (days without a mark price and the day after)")
for name, x in (("C1, stale marks", stale), ("C1, corrected marks", fixed)):
    mu = st.mean(x)
    say(f"   {name:<22}{100 * sum((x[i] - mu) ** 2 for i in idx) / sum((v - mu) ** 2 for v in x):6.1f}%")
err = [a - b for a, b in zip(stale, fixed)]
say("   error of the stale marks (stale minus corrected return), that day and the next, bp: "
    + "; ".join(f"{d} {1e4 * err[dates.index(d)]:+.0f} {1e4 * err[dates.index(d) + 1]:+.0f}" for d in gaps))
say()
edge = {i - j for i in range(1, len(dates)) if dates[i][5:] in ("01-01", "07-01") for j in (0, 1)}
assert len(edge) == 16
cost = minus(series(e5, "D1", "gross"), fixed)
at_edge = sum(cost[i] for i in edge)
say("3. COSTS OF D1 AT THE HALF-YEAR RESTARTS (last and first day at the 8 inner boundaries, 16 days)")
say(f"   {100 * at_edge / sum(cost):.1f}% of the costs: {100 * at_edge * 365 / len(cost):.2f} of "
    f"{100 * st.mean(cost) * 365:.2f} percentage points a year")
say(f"   mean return a year: net {100 * st.mean(fixed) * 365:.2f}%, before all costs {100 * st.mean(series(e5, 'D1', 'gross')) * 365:.2f}%, "
    f"T-bills {100 * st.mean(rf) * 365:.2f}%")
say()
trials = {**{f"T{i:02d}": series(e1, f"T{i:02d}") for i in range(1, 11)}, **{f"C{i}": series(e4, f"C{i}") for i in range(1, 7)}}
over = {k: sr(minus(x, rf)) for k, x in trials.items()}
K, euler, inv = 17, 0.5772156649015329, st.NormalDist().inv_cdf
emax = (1 - euler) * inv(1 - 1 / K) + euler * inv(1 - 1 / (K * math.e))
d1 = sr(minus(fixed, rf))
say("4. THRESHOLD SR0 OF THE DEFLATED SHARPE RATIO, K = 17, annualized")
say(f"   mixed benchmark (as preregistered)  {st.stdev([sr(x) for x in trials.values()] + [d1]) * emax:.2f}")
say(f"   T-bills for all                     {st.stdev(list(over.values()) + [d1]) * emax:.2f}")
say(f"   D1 over T-bills {d1:+.2f}: below both")
say()
best = max(over, key=over.get)
say("5. DAILY-SCALED SHARPE RATIO OVER T-BILLS, 16 rules as run (E4 with its stale marks)")
say(f"   best: {best} {over[best]:+.2f}; positive: {', '.join(k for k, v in over.items() if v > 0)}")

(ROOT / "checks" / "edge_sharpe_sensitivity.out").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
