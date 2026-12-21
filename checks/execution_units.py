"""Numerical check for review item E: data points, Sharpe figures, execution and cost units.

Run:  uv run --with numpy --with scipy python checks/execution_units.py
Writes its printed results to checks/execution_units.out (next to this file).

The experiment figures are read from a verbatim copy of the AlphaPulse result file
  repository  https://github.com/AIgen-Solutions-s-r-l/AlphaPulse
  commit      7e29554d
  file        comprehensive_validation_results_20250906_133138.json
kept in checks/data/. The run settings (warm-up, annualization) are transcribed from
experiments/baselines.py and simulation/market_simulator.py of the same commit.
No experiment is rerun here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "alphapulse_results_20250906_133138.json"
HOURS_PER_YEAR = 8760  # baselines.py: annualization of hourly returns
DROPPED_ROWS = 24      # market_simulator.py: dropna() after a 24-bar rolling volatility
WARMUP_BARS = 20       # baselines.py: run_backtest starts at bar 20
HORIZON_DAYS = (7, 30, 90)
CONDITIONS = 4
MR = "Mean Reversion (z>2.0)"

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


raw = DATA.read_bytes()
res = json.loads(raw)
say(f"result file sha256: {hashlib.sha256(raw).hexdigest()}")

# --- Data points ---------------------------------------------------------------------------
say("\n[data points]")
nominal = CONDITIONS * sum(HORIZON_DAYS) * 24
assert nominal == 12_192
rows = [round(v["data_period_days"] * 24) for v in res["detailed_metrics"].values()]
assert len(rows) == 12
assert sorted(rows) == sorted([d * 24 - DROPPED_ROWS for d in HORIZON_DAYS] * CONDITIONS)
total = sum(rows)
assert total == 11_904 == nominal - 12 * DROPPED_ROWS
values = [r - WARMUP_BARS for r in rows]
say(f"nominal rows, one run per scenario: {nominal}")
say(f"rows per run (7/30/90 days): {sorted(set(rows))}")
say(f"rows in result file, 12 runs: {total}")
say(f"portfolio values per run after {WARMUP_BARS}-bar warm-up: {sorted(set(values))}")
say(f"portfolio values, 12 runs, per strategy: {sum(values)}")
say(f"hourly returns per run: {sorted(set(v - 1 for v in values))}")
say(f"v1 figure 17424 minus nominal: {17_424 - nominal}; minus result file: {17_424 - total}")
for claimed in (nominal, total, sum(values), 10 * nominal, 10 * total):
    assert claimed != 17_424

say(f"runs per scenario in the result file: 1 (seed 42 in comprehensive_validation.py)")

# --- Sharpe --------------------------------------------------------------------------------
say("\n[Sharpe]")
returns: dict[str, list[float]] = {}
for ranking in res["performance_rankings"]["by_scenario"].values():
    for name, value in ranking:
        returns.setdefault(name, []).append(value)
x = np.array(returns[MR])
assert x.size == 12
ratio = x.mean() / x.std()  # population std (ddof=0), as in comprehensive_validation.py
overall = res["performance_rankings"]["overall_rankings"][MR]
assert math.isclose(ratio, overall["sharpe_ratio"], rel_tol=1e-12)
assert f"{100 * x.mean():.2f}" == "2.03" and f"{100 * x.std():.2f}" == "2.46"
assert f"{ratio:.2f}" == "0.82"
say(f"{MR}: 12 total returns, mean {100 * x.mean():.2f}%, std(ddof=0) {100 * x.std():.2f}%, "
    f"mean/std {ratio:.2f} (not annualized, no risk-free rate, mixed horizons)")
adj = res["risk_metrics"]["risk_adjusted_returns"][MR]
assert f"{adj['mean_sharpe']:.2f}" == "1.67" and f"{adj['sharpe_consistency']:.2f}" == "0.77"
say(f"{MR}: mean of 12 per-run Sharpe ratios {adj['mean_sharpe']:.2f}, "
    f"std(ddof=0) {adj['sharpe_consistency']:.2f}")
say(f"per-run Sharpe: mean(r)/std(r, ddof=1) * sqrt({HOURS_PER_YEAR}) = "
    f"mean/std * {math.sqrt(HOURS_PER_YEAR):.2f}, hourly r, risk-free rate 0")

say("\nstrategy | ratio: v1 / file | mean per-run Sharpe: v1 / file")
V1 = {  # v1 p. 28: (Sharpe column of the ranking table, Mean Sharpe column)
    MR: ("0.82", "1.67"),
    "Random": ("0.14", "0.75"),
    "Momentum (12h, 2.0%)": ("-0.05", "0.44"),
    "Buy and Hold": ("-0.18", "-0.18"),
    "MA Crossover (10,50)": ("-0.66", "-0.66"),
    "MA Crossover (5,20)": ("-1.40", "-1.40"),
}
bad_ratio, bad_mean = [], []
for name, (v1_ratio, v1_mean) in V1.items():
    f_ratio = f"{res['performance_rankings']['overall_rankings'][name]['sharpe_ratio']:.2f}"
    f_mean = f"{res['risk_metrics']['risk_adjusted_returns'][name]['mean_sharpe']:.2f}"
    say(f"{name} | {v1_ratio} / {f_ratio} | {v1_mean} / {f_mean}")
    if f_ratio != v1_ratio:
        bad_ratio.append(name)
    if f_mean != v1_mean:
        bad_mean.append(name)
assert bad_ratio == ["Random", "Buy and Hold", "MA Crossover (10,50)", "MA Crossover (5,20)"]
assert bad_mean == ["Buy and Hold", "MA Crossover (10,50)", "MA Crossover (5,20)"]
# The unmatched v1 ratios still equal mean/std of their own v1 table row.
for mean, std, v1_ratio in ((0.31, 2.18, "0.14"), (-0.34, 1.87, "-0.18"),
                            (-1.20, 1.82, "-0.66"), (-1.97, 1.41, "-1.40")):
    assert f"{mean / std:.2f}" == v1_ratio
say(f"ratio not matching the file: {', '.join(bad_ratio)}")
say(f"mean Sharpe not matching the file: {', '.join(bad_mean)}")

# Sharpe consistency and drawdowns, same v1 table (p. 28): (consistency, mean max DD, worst DD).
say("\nstrategy | Sharpe consistency: v1 / file | mean max drawdown: v1 / file | "
    "worst drawdown: v1 / file field 'worst_drawdown'")
V1_RISK = {
    MR: ("0.77", "4.2", "8.9"),
    "Random": ("1.88", "3.1", "7.8"),
    "Momentum (12h, 2.0%)": ("2.61", "5.3", "12.1"),
    "Buy and Hold": ("1.45", "4.7", "17.8"),
    "MA Crossover (10,50)": ("2.12", "6.8", "15.4"),
    "MA Crossover (5,20)": ("1.63", "8.2", "18.9"),
}
bad_consistency = []
for name, (v1_cons, v1_dd, v1_worst) in V1_RISK.items():
    f_cons = f"{res['risk_metrics']['risk_adjusted_returns'][name]['sharpe_consistency']:.2f}"
    dd = res["risk_metrics"]["drawdown_analysis"][name]
    f_dd, f_worst = (f"{100 * dd[k]:.1f}" for k in ("mean_max_drawdown", "worst_drawdown"))
    say(f"{name} | {v1_cons} / {f_cons} | {v1_dd}% / {f_dd}% | {v1_worst}% / {f_worst}%")
    if f_cons != v1_cons:
        bad_consistency.append(name)
    assert f_dd != v1_dd and f_worst != v1_worst  # no drawdown of v1 is in the file
    assert dd["worst_drawdown"] < dd["mean_max_drawdown"]  # so the field is not a maximum
assert bad_consistency == ["Buy and Hold", "MA Crossover (10,50)", "MA Crossover (5,20)"]
say(f"Sharpe consistency not matching the file: {', '.join(bad_consistency)}")
say("no v1 drawdown matches the file; its field 'worst_drawdown' is below the mean for every "
    "strategy, so it is not a worst case and no worst drawdown can be read from the file")

# v2 table of risk-adjusted figures (manuscript, label tab:baseline-risk): every cell from the file.
say("\n[v2 table of risk-adjusted figures, rebuilt from the file and found in manuscript/paper.tex]")
TEX = (HERE.parent / "manuscript" / "paper.tex").read_text()
SHORT = {MR: "Mean Reversion", "Random": "Random", "Momentum (12h, 2.0%)": "Momentum",
         "Buy and Hold": "Buy and Hold", "MA Crossover (10,50)": "MA (10,50)",
         "MA Crossover (5,20)": "MA (5,20)"}


def num(x: float) -> str:
    return f"${x:.2f}$" if f"{x:.2f}".startswith("-") else f"{x:.2f}"


for name, short in SHORT.items():
    adj = res["risk_metrics"]["risk_adjusted_returns"][name]
    dd = res["risk_metrics"]["drawdown_analysis"][name]["mean_max_drawdown"]
    cells = [num(adj["mean_sharpe"]), num(adj["sharpe_consistency"]), f"{100 * dd:.1f}\\%"]
    if name == MR:
        row = f"\\textbf{{{short}}} & \\textbf{{{cells[0]}}} & \\textbf{{{cells[1]}}} & {cells[2]} \\\\"
    else:
        row = f"{short} & " + " & ".join(cells) + " \\\\"
    assert row in TEX, row
    say(row.replace("\\textbf", "").replace("\\%", "%").replace("\\\\", "").replace("$", "")
        .replace("{", "").replace("}", "").strip())
assert "Worst drawdown" not in TEX and "worst drawdown &" not in TEX.lower()
say("all 18 cells present; no worst-drawdown column is printed")

# --- Appendix B.1: VWAP, implementation shortfall, slippage --------------------------------
say("\n[Appendix B.1]")
Q, P_ARR, VWAP_MKT = 10_000, 100.0, 100.09
fills = [(100.10, 3_000), (100.20, 4_000), (100.05, 3_000)]
assert sum(q for _, q in fills) == Q
vwap = sum(p * q for p, q in fills) / Q
assert math.isclose(vwap, 100.125, rel_tol=1e-12)
say(f"VWAP_exec = {vwap:.3f}")
shortfall = (vwap - P_ARR) / P_ARR  # buy order, sgn(Q) = +1
assert math.isclose(shortfall, 0.00125, rel_tol=1e-9)
assert not math.isclose(shortfall, 0.125, rel_tol=1e-3)
assert math.isclose(1e4 * shortfall, 12.5, rel_tol=1e-9)
say(f"IS = {shortfall:.5f} = {100 * shortfall:.3f}% = {1e4 * shortfall:.1f} bps "
    f"= {Q * (vwap - P_ARR):.0f} currency units")
slip = vwap - VWAP_MKT  # price units per share
assert math.isclose(slip, 0.035, rel_tol=1e-9)
assert math.isclose(1e4 * slip / P_ARR, 3.5, rel_tol=1e-9)
assert f"{1e4 * slip / VWAP_MKT:.3f}" == "3.497"
say(f"slippage = {slip:.3f} per share = {1e4 * slip / P_ARR:.1f} bps of P_arr "
    f"= {1e4 * slip / VWAP_MKT:.3f} bps of VWAP_mkt = {Q * slip:.0f} currency units")

# --- Section 6: transaction cost examples --------------------------------------------------
say("\n[v1 annual transaction cost example: arithmetic only; its cost rates have no source and v2 removes it]")
portfolio, turnover = 10e6, 2
spread_cost = portfolio * turnover * 0.025 / 100
impact_cost = portfolio * turnover * 0.05 / 100
assert math.isclose(spread_cost, 5_000) and math.isclose(impact_cost, 10_000)
assert math.isclose((spread_cost + impact_cost) / portfolio, 0.0015)
say(f"spread {spread_cost:.0f} USD, impact {impact_cost:.0f} USD, total "
    f"{100 * (spread_cost + impact_cost) / portfolio:.2f}% of the portfolio per year")

say("\n[corrected return calculations]")
gross, cost = 2.03, 2 * 0.025  # percent over 30 days
assert math.isclose(cost, 0.05)
net = gross - cost
assert math.isclose(net, 1.98)
assert f"{gross * 365 / 30:.1f}" == "24.7" and f"{net * 365 / 30:.1f}" == "24.1"
assert f"{cost * 365 / 30:.1f}" == "0.6"
say(f"net 30-day {net:.2f}%; simple annualization gross {gross * 365 / 30:.1f}%, "
    f"net {net * 365 / 30:.1f}%, cost drag {cost * 365 / 30:.1f}%")

say("\n[capacity table, net alpha = expected alpha - market impact, percent]")
for alpha, impact, v1_net in ((28.47, 0.15, "28.32"), (24.20, 0.75, "23.45"),
                              (19.93, 1.50, "18.43"), (11.38, 7.50, "3.88")):
    assert f"{alpha - impact:.2f}" == v1_net
    say(f"{alpha:.2f} - {impact:.2f} = {v1_net} (arithmetic only; inputs are unverified, item M5)")

out = "\n".join(lines) + "\n"
(HERE / "execution_units.out").write_text(out)
print(out, end="")
