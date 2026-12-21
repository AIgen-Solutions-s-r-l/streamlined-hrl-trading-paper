"""Numerical check for review item M5: the 28.47% figure, the 2.03% return, capacity and break-even.

Run:  uv run --with numpy --with scipy --with pyyaml python checks/economics.py
Writes its printed results to checks/economics.out (next to this file).

Inputs
  - checks/data/alphapulse_results_20250906_133138.json: verbatim copy of the AlphaPulse result file
    (commit 7e29554d, comprehensive_validation_results_20250906_133138.json), see docs/decisions.md.
  - Run settings transcribed from comprehensive_validation.py and
    src/alpha_pulse/research/empirical_validation/experiments/baselines.py at commit 7e29554d:
    horizons 7/30/90 days, 4 market conditions, one run per scenario (seed 42), 24 rows dropped by the
    simulator, backtest from bar 20, total_return = V_last / V_first - 1 of the portfolio value,
    no transaction costs in execute_trade, Buy and Hold fully invested from bar 20.
  - v1 numbers (manuscript p. 15-20), transcribed below as V1_*.
No experiment is rerun. The script also audits manuscript/paper.tex and metrics/metrics.yaml.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data" / "alphapulse_results_20250906_133138.json"
SHA256 = "18ffb079b52b40df455863c7b5669e93177e8f0ef79ea96168e7f458d99b2bbd"
PAPER = ROOT / "manuscript" / "paper.tex"
REGISTER = ROOT / "metrics" / "metrics.yaml"

HOURS_PER_YEAR = 8760          # 365 * 24, the annualization used in baselines.py
DROPPED_ROWS = 24              # market_simulator.py
WARMUP_BARS = 20               # baselines.py: run_backtest starts at bar 20
HORIZONS = {"Short-term (7 days)": 7, "Medium-term (30 days)": 30, "Long-term (90 days)": 90}
CONDITIONS = ("Bull Market", "Bear Market", "Sideways Market", "High Volatility")
MR, BH = "Mean Reversion (z>2.0)", "Buy and Hold"
BASELINES = (MR, BH, "MA Crossover (5,20)", "MA Crossover (10,50)", "Momentum (12h, 2.0%)", "Random")

lines: list[str] = []
computed: dict[str, float] = {}  # register id -> value, audited against metrics/metrics.yaml


def say(text: str = "") -> None:
    lines.append(text)


def pct(x: float, nd: int = 2) -> str:
    return f"{100 * x:.{nd}f}%"


raw = DATA.read_bytes()
assert hashlib.sha256(raw).hexdigest() == SHA256
res = json.loads(raw)
say(f"result file sha256: {SHA256}")

# ---------------------------------------------------------------------------------------------
# 1. What 2.03% is
# ---------------------------------------------------------------------------------------------
say("\n[1. the 2.03% figure]")
R: dict[str, dict[tuple[str, str], float]] = {}
for key, ranking in res["performance_rankings"]["by_scenario"].items():
    horizon, condition = key.split("_")
    for name, value in ranking:
        R.setdefault(name, {})[(horizon, condition)] = value
assert len(R[MR]) == 12

mr_all = np.array(list(R[MR].values()))
overall = res["performance_rankings"]["overall_rankings"][MR]
assert math.isclose(mr_all.mean(), overall["mean_return"], rel_tol=1e-12)
assert f"{100 * mr_all.mean():.2f}" == "2.03"
computed["mr_mean_total_return_12_runs"] = 100 * mr_all.mean()
say(f"{MR}: unweighted mean of 12 single-run total returns = {pct(mr_all.mean(), 4)} "
    f"(-> 2.03%; = overall_rankings.mean_return in the file)")
say("12 runs = 3 horizons (7/30/90 days) x 4 market conditions, one run each, seed 42; "
    "each run has equal weight")

rows = {h: d * 24 - DROPPED_ROWS for h, d in HORIZONS.items()}
for h, d in HORIZONS.items():
    for c in CONDITIONS:
        assert round(res["detailed_metrics"][f"{h}_{c}"]["data_period_days"] * 24) == rows[h]
steps = {h: rows[h] - WARMUP_BARS - 1 for h in HORIZONS}  # hourly steps between first and last value
assert list(steps.values()) == [123, 675, 2115]
say("return window per run (hourly steps from the first to the last portfolio value): "
    + ", ".join(f"{d}-day scenario {steps[h]} h = {steps[h] / 24:.3f} days" for h, d in HORIZONS.items()))

say("\nper horizon, mean over the 4 market conditions (gross total return, not annualized):")
say("horizon | MR | Buy and Hold | MR - B&H | MR simple annualized | MR compounded annualized")
per_h_mr = {}
for h, d in HORIZONS.items():
    mr = np.mean([R[MR][(h, c)] for c in CONDITIONS])
    bh = np.mean([R[BH][(h, c)] for c in CONDITIONS])
    k = HOURS_PER_YEAR / steps[h]
    simple, comp = mr * k, (1 + mr) ** k - 1
    per_h_mr[d] = mr
    computed[f"mr_mean_total_return_{d}d"] = 100 * mr
    computed[f"bh_mean_total_return_{d}d"] = 100 * bh
    computed[f"mr_minus_bh_{d}d"] = 100 * (mr - bh)
    computed[f"mr_{d}d_annualized_simple"] = 100 * simple
    computed[f"mr_{d}d_annualized_compounded"] = 100 * comp
    say(f"{d} days ({steps[h]} h) | {pct(mr, 3)} | {pct(bh, 3)} | {pct(mr - bh, 3)} | "
        f"x{k:.3f} = {pct(simple, 1)} | {pct(comp, 1)}")
assert math.isclose(np.mean(list(per_h_mr.values())), mr_all.mean(), rel_tol=1e-12)
say("the 2.03% is the mean of the three horizon means above, so it is not a 30-day return; "
    "the 30-day scenarios alone give "
    f"{pct(per_h_mr[30], 2)}")
say(f"share of the 12-run sum contributed by the 90-day runs: "
    f"{100 * per_h_mr[90] / sum(per_h_mr.values()):.1f}%")

say("\nper scenario (rows: horizon; columns: Bull, Bear, Sideways, High Vol), MR | B&H:")
for h, d in HORIZONS.items():
    say(f"{d} days: " + "; ".join(f"{pct(R[MR][(h, c)], 3)} | {pct(R[BH][(h, c)], 3)}" for c in CONDITIONS))

say("\nrank of MR among the 6 baselines, per scenario (1 = highest total return):")
ranks = {}
for h, d in HORIZONS.items():
    for c in CONDITIONS:
        order = sorted(BASELINES, key=lambda n: R[n][(h, c)], reverse=True)
        ranks[(d, c)] = order.index(MR) + 1
    say(f"{d} days: " + ", ".join(f"{c} {ranks[(d, c)]}" for c in CONDITIONS))
first = sum(r == 1 for r in ranks.values())
assert first == 8 and all(ranks[(d, c)] == 1 for d in (30, 90) for c in CONDITIONS)
assert sorted(ranks[(7, c)] for c in CONDITIONS) == [4, 5, 5, 5]
say(f"MR first in {first} of 12 scenarios (all 30- and 90-day), 4th-5th of 6 in the 7-day ones")
for c in CONDITIONS:
    cond_mean = {n: np.mean([R[n][(h, c)] for h in HORIZONS]) for n in BASELINES}
    assert max(cond_mean, key=cond_mean.get) == MR
say("averaged over the three horizons, MR has the highest mean return in each of the 4 conditions")

say("\nwhat the return is:")
say("- gross: execute_trade() in baselines.py charges no spread, fee or impact")
say("- no benchmark subtracted; Buy and Hold (fully invested from bar 20) is the simulated asset's "
    "return over the same window; MR is long-only with a time-varying exposure (target position "
    "60% of current cash on a buy signal), so MR - B&H is an excess return, not a beta-adjusted alpha")
say("- trade counts are not in the result file, so a net return cannot be computed without a rerun")

# ---------------------------------------------------------------------------------------------
# 2. v1's annualization and net return
# ---------------------------------------------------------------------------------------------
say("\n[2. v1 section 6.3, 'corrected return calculations']")
v1_gross, v1_cost = 2.03, 0.05  # percent; 0.05 = 0.025% x 'approximately 2 round-trips'
say(f"v1: 2.03 x 365/30 = {v1_gross * 365 / 30:.1f}%, net (2.03 - 0.05) x 365/30 = "
    f"{(v1_gross - v1_cost) * 365 / 30:.1f}%: invalid, 2.03% is not a 30-day return; "
    "the round-trip count (2) has no artifact")

# ---------------------------------------------------------------------------------------------
# 3. 28.47%
# ---------------------------------------------------------------------------------------------
say("\n[3. the 28.47% figure]")
g = mr_all.mean()
candidates = {
    "2.03% x 365/30": g * 365 / 30,
    "(1+2.03%)^(365/30)-1": (1 + g) ** (365 / 30) - 1,
    "2.03% x 12": g * 12,
    "(1+2.03%)^12-1": (1 + g) ** 12 - 1,
    "2.03% x 8760/675": g * HOURS_PER_YEAR / 675,
    "(1+2.03%)^(8760/675)-1": (1 + g) ** (HOURS_PER_YEAR / 675) - 1,
}
for d in (7, 30, 90):
    h = [k for k, v in HORIZONS.items() if v == d][0]
    candidates[f"{d}-day mean, simple annualized"] = computed[f"mr_{d}d_annualized_simple"] / 100
    candidates[f"{d}-day mean, compounded annualized"] = computed[f"mr_{d}d_annualized_compounded"] / 100
for name, value in candidates.items():
    assert f"{100 * value:.2f}" != "28.47"
    say(f"{name} = {pct(value)}")
say("none reproduces 28.47%; the figure first appears in AlphaPulse commit 548d622c (paper.md) "
    "with no code, log or result file that computes it")

say("\nv1 numbers derived from 28.47%:")
V1_ALPHA = 28.47
V1_TABLE = ((10, 28.47, 0.15, 28.32), (50, 24.20, 0.75, 23.45),
            (100, 19.93, 1.50, 18.43), (500, 11.38, 7.50, 3.88))
for aum, alpha, impact, net in V1_TABLE:
    assert f"{alpha - impact:.2f}" == f"{net:.2f}"
    say(f"${aum}M: expected alpha {alpha:.2f}% = 28.47% x {alpha / V1_ALPHA:.4f}; "
        f"impact {impact:.2f}% = {impact / aum:.3f}% per $1M; net {net:.2f}% = {alpha:.2f} - {impact:.2f}")
assert all(math.isclose(i / a, 0.015) for a, _, i, _ in V1_TABLE)
say("impact column is linear in AUM; under eq. (26) with fixed turnover, impact as a fraction of AUM "
    "scales as AUM^gamma, linear only for gamma = 1; with v1's unsourced gamma = 0.6 (removed in v2): "
    f"x{50 ** 0.6:.2f} from $10M to $500M, not x50")
say("the $10M impact entry (0.15%) equals the total of v1's section 6.3 cost example "
    "(spread + impact; removed in v2)")
say("break-even eq. (34) uses a = 0.28 = 28.47% rounded")

# ---------------------------------------------------------------------------------------------
# 4. Break-even
# ---------------------------------------------------------------------------------------------
say("\n[4. break-even]")
colo_low, colo_high = 15_000 + 10_000 + 2_000, 25_000 + 15_000 + 5_000
assert (colo_low, colo_high) == (27_000, 45_000)
opex_v1 = 12 * 45_000
f_m, f_p, a_v1 = 0.02, 0.20, 0.28
v1_eq34 = opex_v1 / (f_m + f_p * a_v1)
v1_eq33 = opex_v1 / (f_m * a_v1)
assert f"{v1_eq34 / 1e6:.1f}" == "7.1"
say(f"v1 OpEx 12 x $45,000 = ${opex_v1:,}: upper end of the co-location range "
    f"${colo_low:,}-{colo_high:,}/month only (no electricity, staff, data, compliance)")
say(f"v1 eq. (34): {opex_v1:,} / (0.02 + 0.20 x 0.28) = ${v1_eq34 / 1e6:.3f}M "
    f"(withdrawn: a from 28.47%, OpEx incomplete)")
say(f"v1 eq. (33) as printed, OpEx / (f_m x a): ${v1_eq33 / 1e6:.1f}M, inconsistent with its own eq. (34)")


def aum_min(opex: float, fm: float, fp: float, a: float, hurdle: float = 0.0) -> float:
    """Annual fee revenue fm*AUM + fp*max(a - hurdle, 0)*AUM equals opex."""
    return opex / (fm + fp * max(a - hurdle, 0.0))


mult0 = aum_min(1.0, f_m, f_p, 0.0)
assert math.isclose(mult0, 50.0)
for a in np.linspace(0, 0.5, 51):
    assert aum_min(1.0, f_m, f_p, a) <= mult0 + 1e-12        # decreasing in a
    assert aum_min(1.0, f_m, f_p, a, hurdle=a) == mult0       # alpha at or below the hurdle
computed["breakeven_multiple_at_zero_alpha"] = mult0
say("v2 break-even equation (section 6.7): AUM_min = OpEx_annual / (f_m + f_p * max(a - h, 0)), h = hurdle")
say(f"illustrative, f_m = 2%, f_p = 20% (conventional, assumed): AUM_min / OpEx_annual = "
    f"1/(0.02 + 0.2 a); at a <= h, or below the high-water mark: {mult0:.0f}; "
    "this is the maximum over a >= 0")
say("no dollar break-even is computed: a is not estimated (2.03% is neither annual nor alpha) "
    "and v1's OpEx is incomplete and unsourced")

# ---------------------------------------------------------------------------------------------
# 5. Section 9.4 tables and claims, from the result file
# ---------------------------------------------------------------------------------------------
say("\n[5. section 9.4 tables, from the result file]")
HRL = [n for n in R if n.startswith("HRL-")]
assert len(HRL) == 3 and all(v == 0.0 for n in HRL for v in R[n].values())
say("HRL-Conservative/Moderate/Aggressive: total return 0 in all 12 runs (omitted from the tables)")
orank = res["performance_rankings"]["overall_rankings"]
ranked = sorted(BASELINES, key=lambda n: orank[n]["mean_return"], reverse=True)
say("rank | strategy | mean return | std (ddof=0) | mean/std | positive runs (file: win_rate)")
TABLE_ROWS = []
for i, n in enumerate(ranked, 1):
    o = orank[n]
    x = np.array(list(R[n].values()))
    assert math.isclose(x.mean(), o["mean_return"]) and math.isclose(x.std(), o["std_return"])
    assert math.isclose(o["win_rate"], np.mean(x > 0))
    cells = [f"{100 * o['mean_return']:.2f}\\%", f"{100 * o['std_return']:.2f}\\%",
             f"{o['sharpe_ratio']:.2f}", f"{100 * o['win_rate']:.1f}\\%"]
    say(f"{i} | {n} | " + " | ".join(c.replace("\\", "") for c in cells))
    cells = [re.sub(r"^(-[\d.]+)", r"$\1$", c) for c in cells]  # LaTeX minus sign
    name = n.replace("%", "\\%")
    if n == MR:
        TABLE_ROWS.append(f"{i} & \\textbf{{{name}}} & " + " & ".join(f"\\textbf{{{c}}}" for c in cells) + " \\\\")
    else:
        TABLE_ROWS.append(f"{i} & {name} & " + " & ".join(cells) + " \\\\")
assert ranked.index("Random") == 2
mr_runs_positive = int(np.sum(np.array(list(R[MR].values())) > 0))
assert mr_runs_positive == 12
computed["mr_first_among_baselines_scenarios"] = float(first)
computed["mr_90d_share_of_mean"] = 100 * per_h_mr[90] / sum(per_h_mr.values())

say("\nv1 'Performance by Market Condition' values, located in the result file:")
V1_COND = [("Bull Market", MR, 0.87), ("Bull Market", "MA Crossover (5,20)", -2.15),
           ("Bear Market", MR, 1.32), ("Bear Market", "MA Crossover (5,20)", -3.54),
           ("Sideways Market", MR, 0.66), ("Sideways Market", "MA Crossover (5,20)", -1.77),
           ("High Volatility", MR, 8.56), ("High Volatility", BH, -17.82)]
for c, n, v in V1_COND:
    where = [HORIZONS[h] for h in HORIZONS if f"{100 * R[n][(h, c)]:.2f}" == f"{v:.2f}"]
    expected = 90 if c == "High Volatility" else 30
    assert where == [expected], (c, n, v, where)
    say(f"{c}, {n}: {v:+.2f}% = the {expected}-day run")
COND_SENTENCE = []
for c in CONDITIONS:
    m = {n: np.mean([R[n][(h, c)] for h in HORIZONS]) for n in BASELINES}
    best, worst = max(m, key=m.get), min(m, key=m.get)
    say(f"{c}, mean over horizons: best {best} {pct(m[best])}, worst {worst} {pct(m[worst])}")
    short = c.replace(" Market", "")
    COND_SENTENCE.append(f"{short}, {best.split(' (z')[0]} +{100 * m[best]:.2f}\\% and "
                         f"{worst} $-{-100 * m[worst]:.2f}\\%$")
bh_bear_30 = R[BH][("Medium-term (30 days)", "Bear Market")]
assert f"{100 * bh_bear_30:.2f}" == "0.12"
bh_losses = sorted(HORIZONS[h] for (h, c), v in R[BH].items() if v < 0)
assert bh_losses == [90, 90, 90, 90]
say(f"Buy and Hold, 30-day bear run: {pct(bh_bear_30)}; Buy and Hold negative only in the 90-day runs")
ma_pos = {n: orank[n]["win_rate"] for n in ("MA Crossover (5,20)", "MA Crossover (10,50)")}
say("positive runs: " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in ma_pos.items())
    + f", Random {100 * orank['Random']['win_rate']:.1f}% (rank 3, mean {pct(orank['Random']['mean_return'])})")

# ---------------------------------------------------------------------------------------------
# 6. Audit of the manuscript
# ---------------------------------------------------------------------------------------------
say("\n[6. audit of manuscript/paper.tex]")
tex = PAPER.read_text()
paras = re.split(r"\n\s*\n", tex)
hits = [p for p in paras if "28.47" in p]
for p in hits:
    assert "withdrawn" in p, p[:200]
say(f"paragraphs mentioning 28.47: {len(hits)}, each states it is withdrawn")
FORBIDDEN = ["28.32", "24.20", "19.93", "11.38", "23.45", "18.43", "3.88\\%", "0.20 \\times 0.28",
             "\\$7.1M", "7-10M", "7--10M", "24.7\\%", "24.1\\%", "1.98\\%", "2.03\\% over 30 days",
             "gross alpha (28", "Expected Alpha &", "11 out of 12", "11/12", "91.7",
             "2nd place, 0.31", "75\\% win rate", "systematic alpha generation"]
for s in FORBIDDEN:
    assert s not in tex, s
say(f"absent from the manuscript: {', '.join(FORBIDDEN)}")
for m in re.finditer(r"2\.03(?!\\%)", tex):
    raise AssertionError(f"unescaped 2.03 percent at offset {m.start()}")
say("every '2.03' is followed by an escaped percent sign")

REQUIRED_TEXT = list(TABLE_ROWS)
for h, d in HORIZONS.items():
    win = f"{steps[h]:,}".replace(",", "{,}")
    diff = computed[f"mr_minus_bh_{d}d"]
    bh = computed[f"bh_mean_total_return_{d}d"]
    REQUIRED_TEXT.append(
        f"{d} days ({win} h) & {computed[f'mr_mean_total_return_{d}d']:.2f}\\% & "
        + (f"${bh:.2f}\\%$" if bh < 0 else f"{bh:.2f}\\%") + " & "
        + (f"${diff:.2f}$" if diff < 0 else f"{diff:.2f}") + " & "
        f"{computed[f'mr_{d}d_annualized_simple']:.1f}\\% & {computed[f'mr_{d}d_annualized_compounded']:.1f}\\% \\\\")
REQUIRED_TEXT += [
    f"the 90-day runs contribute {computed['mr_90d_share_of_mean']:.1f}\\%",
    f"When no performance fee is earned it equals {mult0:.0f}",
    f"in {first} of 12 scenarios (all 30- and 90-day ones)",
    "; ".join(COND_SENTENCE),
    f"Buy-and-Hold gained {100 * bh_bear_30:.2f}\\%",
    f"positive total return in {100 * ma_pos['MA Crossover (5,20)']:.1f}\\% (5,20) and "
    f"{100 * ma_pos['MA Crossover (10,50)']:.1f}\\% (10,50) of runs",
]
for t in REQUIRED_TEXT:
    assert t in tex, t
say(f"{len(REQUIRED_TEXT)} table rows and sentences rebuilt from this output are present verbatim, "
    "including the 6 rows of the ranking table and the 3 rows of the per-horizon table")

# ---------------------------------------------------------------------------------------------
# 7. Audit of the metrics register
# ---------------------------------------------------------------------------------------------
say("\n[7. audit of metrics/metrics.yaml]")
reg = yaml.safe_load(REGISTER.read_text())
ALLOWED_STATUS = {"measured", "illustrative", "unverified"}
REQUIRED = {"id", "value", "unit", "horizon", "source", "status", "description"}


def bounded(value: object, text: str) -> bool:
    """value printed as a standalone number (not part of a longer number)."""
    v = re.escape(str(value))
    return re.search(rf"(?<![\d.]){v}(?![\d]|\.\d)", text) is not None


ids = set()
for e in reg["metrics"]:
    assert REQUIRED <= set(e), e
    assert e["status"] in ALLOWED_STATUS, e
    assert e["id"] not in ids, e["id"]
    ids.add(e["id"])
    src = e["source"].split()[0]
    if src == "checks/economics.out":  # written by this script
        nd = len(str(e["value"]).split(".")[1]) if "." in str(e["value"]) else 0
        assert f"{computed[e['id']]:.{nd}f}" == f"{e['value']:.{nd}f}", (e["id"], computed[e["id"]])
        assert e["status"] != "unverified"
    else:
        assert bounded(e["value"], (ROOT / src).read_text()), (e["id"], src)
    forms = [e["value"]] + ([f"{e['value']:,}", f"{e['value']:,}".replace(",", "{,}")]
                            if isinstance(e["value"], int) else [])
    assert any(bounded(f, tex) for f in forms), (e["id"], "not printed in the manuscript")
missing = set(computed) - ids
assert not missing, missing
say(f"{len(reg['metrics'])} entries; values sourced to checks/economics.out match this run at the printed "
    "precision, values sourced to other outputs appear in them, every value appears in the manuscript "
    "as a standalone number; every computed headline is registered")

out = "\n".join(lines) + "\n"
(HERE / "economics.out").write_text(out)
print(out, end="")
