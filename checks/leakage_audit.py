"""Review item B: what data the v1 experiments used, and what the result file supports.

Inputs (both verbatim copies from AlphaPulse commit 7e29554d):
  checks/data/alphapulse_results_20250906_133138.json
  checks/data/alphapulse_market_simulator_7e29554d.py
The function `modify` repeats `modify_data_for_market_condition` of that commit's
`comprehensive_validation.py` (lines 172-189), price columns only.

This regenerates the synthetic price series. It runs no strategy and trains nothing.

Run: uv run --with numpy --with scipy --with 'pandas<3' python checks/leakage_audit.py
"""

import importlib.util
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)  # freq="H" in the v1 code
logging.disable(logging.CRITICAL)

DATA = Path(__file__).parent / "data"
sys.dont_write_bytecode = True  # keep checks/data free of __pycache__
spec = importlib.util.spec_from_file_location(
    "sim", DATA / "alphapulse_market_simulator_7e29554d.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
result = json.loads((DATA / "alphapulse_results_20250906_133138.json").read_text())

HORIZONS = {"Short-term (7 days)": 7, "Medium-term (30 days)": 30, "Long-term (90 days)": 90}
CONDITIONS = {"Bull Market": (0.02, 0.15), "Bear Market": (-0.015, 0.25),
              "Sideways Market": (0.001, 0.12), "High Volatility": (0.005, 0.35)}


def modify(data, trend, volatility):
    data = data.copy()
    current_vol = data["returns"].std() * np.sqrt(252 * 24)  # full-sample statistic
    data["returns"] = data["returns"] * (volatility / current_vol) + trend / (252 * 24)
    data["close"] = data["close"].iloc[0] * (1 + data["returns"]).cumprod()
    return data


print("1. Provenance: regenerated market return vs result file")
worst_gap = 0.0
returns = {}
for horizon, days in HORIZONS.items():
    for condition, (trend, vol) in CONDITIONS.items():
        base = sim.MarketDataSimulator(initial_price=50000.0, random_seed=42)
        data = modify(base.generate_dataset(n_days=days), trend, vol)
        key = f"{horizon}_{condition}"
        returns[key] = data["returns"].to_numpy()
        market = data["close"].iloc[-1] / data["close"].iloc[0] - 1
        worst_gap = max(worst_gap, abs(market - result["detailed_metrics"][key]["market_return"]))
assert worst_gap < 1e-9
print("   12 of 12 runs match within 1e-9")

print("2. Correlation of hourly returns between market conditions, same horizon")
for horizon in HORIZONS:
    m = np.corrcoef([returns[f"{horizon}_{c}"] for c in CONDITIONS])
    print(f"   {horizon}: minimum over the 6 pairs = {m.min():.6f}")

print("3. Highest total return per run (HRL variants excluded)")
wins = {}
for key, ranking in result["performance_rankings"]["by_scenario"].items():
    name, value = max((r for r in ranking if not r[0].startswith("HRL")), key=lambda r: r[1])
    wins[name] = wins.get(name, 0) + 1
    print(f"   {key}: {name} {100 * value:.3f}%")
for name, n in sorted(wins.items(), key=lambda kv: -kv[1]):
    print(f"   {name}: {n} of 12")

print("4. HRL variants")
hrl = [r[1] for ranking in result["performance_rankings"]["by_scenario"].values()
       for r in ranking if r[0].startswith("HRL")]
print(f"   {len(hrl)} values, {sum(v == 0 for v in hrl)} equal to zero total return")

print("5. Statistical tests stored in the result file")
for k, v in result["statistical_tests"].items():
    print(f"   {k}: {v}")
