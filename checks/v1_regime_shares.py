"""Review item M2: regime shares of the v1 baseline runs, recounted from the committed simulator.

Inputs (both verbatim copies from AlphaPulse commit 7e29554d):
  checks/data/alphapulse_market_simulator_7e29554d.py
  checks/data/alphapulse_results_20250906_133138.json
The runs are regenerated as in checks/leakage_audit.py: one MarketDataSimulator(initial_price=50000,
random_seed=42) per scenario, generate_dataset(n_days) with the defaults of that commit. The market
condition only rescales returns (modify_data_for_market_condition), so it does not change the regime
column, and the four conditions of a horizon share one regime path. The regenerated prices are checked
against the result file before anything is counted.

v1 printed, for "all scenarios": Bear 34.2%, Bull 31.8%, Sideways 19.4%, High-vol 8.9%, Low-vol 5.7%.
The result file holds no regime counts. This script counts the regime label of every row of the 12
regenerated runs (the rows the strategies saw, after the simulator's dropna), and, for comparison,
of the full generated paths and of the rows after the strategies' 20-bar warm-up.

It runs no strategy and trains nothing.

Run: uv run --with numpy --with scipy --with 'pandas<3' python checks/v1_regime_shares.py
Writes its printed results to checks/v1_regime_shares.out (next to this file).
"""

import importlib.util
import json
import logging
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)  # freq="H" in the v1 code
logging.disable(logging.CRITICAL)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.dont_write_bytecode = True  # keep checks/data free of __pycache__
spec = importlib.util.spec_from_file_location(
    "sim", DATA / "alphapulse_market_simulator_7e29554d.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
result = json.loads((DATA / "alphapulse_results_20250906_133138.json").read_text())

HORIZONS = {"Short-term (7 days)": 7, "Medium-term (30 days)": 30, "Long-term (90 days)": 90}
CONDITIONS = {"Bull Market": (0.02, 0.15), "Bear Market": (-0.015, 0.25),
              "Sideways Market": (0.001, 0.12), "High Volatility": (0.005, 0.35)}
ORDER = ["bear", "bull", "sideways", "high_vol", "low_vol"]  # the order v1 printed
NAMES = {"bear": "Bear", "bull": "Bull", "sideways": "Sideways", "high_vol": "High-vol",
         "low_vol": "Low-vol"}
V1 = {"bear": 34.2, "bull": 31.8, "sideways": 19.4, "high_vol": 8.9, "low_vol": 5.7}
STATIONARY = {"bull": 30.12, "bear": 32.59, "sideways": 19.66, "high_vol": 10.70,
              "low_vol": 6.93}  # checks/regime_generator.out
WARMUP_BARS = 20  # baselines.py: run_backtest starts at bar 20

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def modify(data, trend, volatility):  # as in checks/leakage_audit.py, price columns only
    data = data.copy()
    current_vol = data["returns"].std() * np.sqrt(252 * 24)
    data["returns"] = data["returns"] * (volatility / current_vol) + trend / (252 * 24)
    data["close"] = data["close"].iloc[0] * (1 + data["returns"]).cumprod()
    return data


def shares(counter: Counter) -> dict[str, float]:
    n = sum(counter.values())
    return {k: 100 * counter.get(k, 0) / n for k in ORDER}


def fmt(s: dict[str, float]) -> str:
    return ", ".join(f"{NAMES[k]} {s[k]:.1f}%" for k in ORDER)


rows_all, rows_warm, full_paths = Counter(), Counter(), Counter()
per_horizon: dict[int, Counter] = {}
paths: dict[int, list[str]] = {}
worst_gap = 0.0
for horizon, days in HORIZONS.items():
    for condition, (trend, vol) in CONDITIONS.items():
        base = sim.MarketDataSimulator(initial_price=50000.0, random_seed=42)
        raw = base.generate_dataset(n_days=days)
        data = modify(raw, trend, vol)
        key = f"{horizon}_{condition}"
        market = data["close"].iloc[-1] / data["close"].iloc[0] - 1
        worst_gap = max(worst_gap, abs(market - result["detailed_metrics"][key]["market_return"]))
        assert len(data) == days * 24 - 24
        assert round(result["detailed_metrics"][key]["data_period_days"] * 24) == len(data)
        labels = [r.value for r in data["regime"]]
        if days in paths:
            assert labels == paths[days]  # the condition does not change the regime path
        paths[days] = labels
        rows_all.update(labels)
        rows_warm.update(labels[WARMUP_BARS:])
        per_horizon.setdefault(days, Counter()).update(labels)
        # The full generated path (before dropna) of the same seed, for comparison.
        regen = sim.MarketDataSimulator(initial_price=50000.0, random_seed=42)
        full_paths.update(r.value for r in regen.simulate_regime_path(days * 24))
assert worst_gap < 1e-9
assert sum(rows_all.values()) == 11_904

say("regenerated runs: 12 (3 horizons x 4 market conditions), seed 42, one per scenario")
say(f"provenance: market return of every run matches the result file within 1e-9 "
    f"(worst gap {worst_gap:.1e})")
say("the 4 market conditions of a horizon have the same regime path (checked); "
    "so do the 3 horizons up to their length: the 7-day path is the start of the 30-day path, "
    "and that of the 90-day path")
# Each run drops its own first 24 rows, so the nesting is checked on the full generated paths.
f ={d: [r.value for r in sim.MarketDataSimulator(initial_price=50000.0, random_seed=42)
         .simulate_regime_path(d * 24)] for d in (7, 30, 90)}
assert f[7] == f[30][:168] and f[30] == f[90][:720]
assert f[7][0] == "sideways"
say("every path starts in the sideways state (the code's default)")

s_all = shares(rows_all)
say("")
say(f"[rows the strategies received, 12 runs, {sum(rows_all.values())} rows]")
say(fmt(s_all))
for d in (7, 30, 90):
    c = per_horizon[d]
    say(f"  {d}-day runs ({sum(c.values())} rows, 4 x {sum(c.values()) // 4}): {fmt(shares(c))}")
say(f"[rows after the 20-bar warm-up, {sum(rows_warm.values())} rows]")
say(fmt(shares(rows_warm)))
say(f"[full generated paths before dropna, {sum(full_paths.values())} steps]")
say(fmt(shares(full_paths)))
say("")
say("v1 printed:            " + ", ".join(f"{NAMES[k]} {V1[k]:.1f}%" for k in ORDER))
say("stationary law of P:   " + ", ".join(f"{NAMES[k]} {STATIONARY[k]:.2f}%" for k in ORDER))
say("recount minus v1 (pp): " + ", ".join(f"{NAMES[k]} {s_all[k] - V1[k]:+.1f}" for k in ORDER))
match = [k for k in ORDER if f"{s_all[k]:.1f}" == f"{V1[k]:.1f}"]
say(f"v1 shares reproduced at the printed precision: {len(match)} of 5"
    + (f" ({', '.join(NAMES[k] for k in match)})" if match else ""))
for counter in (rows_all, rows_warm, full_paths):
    assert [f"{v:.1f}" for v in shares(counter).values()] != [f"{V1[k]:.1f}" for k in ORDER]
say("no counting tried here (rows seen, rows after warm-up, full paths) gives v1's shares")

out = "\n".join(lines) + "\n"
(HERE / "v1_regime_shares.out").write_text(out)
print(out, end="")
