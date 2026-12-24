#!/usr/bin/env python
"""How much the simulator of the controlled comparison leaves to predict from the current regime
(external review of 2026-12-24, R4). Computed from the simulator's parameters: no path is simulated.
Written after the outcomes; descriptive.

1. Regime chain: stationary distribution, expected number of changes in 24 hours, accuracy of the
   best forecast of the regime h hours ahead for an observer who knows the current regime.
2. Expected 24-hour log return and its standard deviation given the true current regime, base
   scenario, price at its reference level: exact moments of the discrete recursion.
3. The same in simple returns for the five scenarios, which rescale the hourly simple return
   (r' = scale r + trend, m1/simulator.py apply_condition): expected sum of the 24 hourly simple
   returns given the regime, and the largest difference between two current regimes in the
   expected gross return accumulated over any number of hours.
   A first-order calculation: compounding is neglected, and so is the pull towards the reference price
   (it is zero at that price). In the rescaled scenarios the pull acts on the price before rescaling.
4. That pull: expected log return over 30 days and 24 hours per 10 % of distance from the reference price.
   Given the scenario, the regime and this distance are the simulator's whole state (simulator.py,
   simulate_path: every other draw is independent of the past), so no function of the past predicts better.
5. Buy-and-hold by scenario on the test set (results/m1, 20 seeds, the same for every seed).

These numbers describe what the current regime is worth at the reference price. They are not a bound on what
a policy could earn over an episode.

Parts 1 and 2 are ported from verifica/regimi.py of the external review (branch
codex/hrl-v2-review-2026-12-24), with the parameters read from experiments/m1/m1/config.py.

usage: uv run --with numpy python checks/m1_regimes.py          (writes checks/m1_regimes.out)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("m1_config", ROOT / "experiments/m1/m1/config.py")
C = importlib.util.module_from_spec(spec)
sys.modules["m1_config"] = C
sys.dont_write_bytecode = True
spec.loader.exec_module(C)
lines: list[str] = []


def say(s: str = "") -> None:
    lines.append(s)


p = C.v1_sim_params()
P, dt, names = p.P, p.dt, C.REGIMES
assert np.allclose(P.sum(1), 1) and (P >= 0).all()
pi = np.linalg.matrix_power(P, 1000)[0]
assert np.allclose(pi @ P, pi)

say("Simulator parameters of experiments/m1/m1/config.py (v1). Descriptive, computed after the outcomes.")
say()
say("1. THE REGIME CHAIN")
say("   stationary distribution: " + ", ".join(f"{n} {x:.4f}" for n, x in zip(names, pi)))
say(f"   expected number of regime changes in 24 hours, stationary: {24 * (1 - pi @ np.diag(P)):.2f}")
for h in (1, 4, 12, 24):
    Q = np.linalg.matrix_power(P, h)
    say(f"   {h:>2} hours ahead, current regime known: best forecast right {100 * (pi @ Q.max(1)):.2f}% "
        f"(constant forecast {100 * pi.max():.2f}%); largest distance from the stationary law "
        f"{np.abs(Q - pi).sum(1).max() / 2:.4f}")
say()

say("2. 24-HOUR LOG RETURN GIVEN THE TRUE CURRENT REGIME, base scenario, price at the reference level")
s = 1 - p.kappa * dt
pj = -np.expm1(-p.jump_lambda * dt)
a = p.drift * dt + s * pj * p.jump_mean
v = p.vol ** 2 * dt + s ** 2 * (pj * p.jump_std ** 2 + pj * (1 - pj) * p.jump_mean ** 2)
q, m, u = np.eye(5), np.zeros((5, 5)), np.zeros((5, 5))  # E[X^k 1{R = j} | R_0 = i, X_0 = 0], k = 0, 1, 2
for _ in range(24):
    q = q @ P
    u = (u @ P) * s ** 2 + 2 * s * a * (m @ P) + q * (a ** 2 + v)
    m = (m @ P) * s + q * a
mean = m.sum(1)
sd = np.sqrt(u.sum(1) - mean ** 2)
for n, x, y in zip(names, mean, sd):
    say(f"   {n:<9} mean {1e4 * x:+7.2f} bp   standard deviation {1e4 * y:7.1f} bp")
say(f"   range of the mean {1e4 * mean.min():+.1f} to {1e4 * mean.max():+.1f} bp, standard deviation {1e4 * sd.min():.0f} to "
    f"{1e4 * sd.max():.0f} bp; share of the variance of the return due to the regime at most "
    f"{100 * (np.ptp(mean) / 2) ** 2 / sd.min() ** 2:.3f}%")
say()

say("3. EXPECTED GROSS SIMPLE RETURN GIVEN THE TRUE CURRENT REGIME, by scenario, bp")
hour = np.exp(p.drift * dt + p.vol ** 2 * dt / 2) * (
    1 - pj + pj * np.exp(s * p.jump_mean + (s * p.jump_std) ** 2 / 2)) - 1  # E[r | regime of the bar]
scen = C.scenario_arrays(p)
H = 24 * 30
cum = np.zeros((H + 1, 5))
Q = np.eye(5)
for h in range(1, H + 1):
    Q = Q @ P
    cum[h] = cum[h - 1] + Q @ hour
spread = np.ptp(cum, axis=1).max()
say(f"   {'scenario':<9}{'24 h, worst':>13}{'24 h, best':>12}{'best - worst, any horizon':>27}{'30 days, stationary':>21}")
best24, spreads = [], []
for i, sc in enumerate(C.SCENARIOS):
    k, c = float(scen["scale"][i]), float(scen["trend"][i])
    x = 1e4 * (k * cum[24] + 24 * c)
    best24.append(x.max())
    spreads.append(1e4 * k * spread)
    say(f"   {sc.name:<9}{x.min():>+13.2f}{x.max():>+12.2f}{spreads[-1]:>27.2f}{1e4 * H * (k * (pi @ hour) + c):>+21.1f}")
table = [x.split() for x in (ROOT / "experiments/m1/tools/round_trip_cost.txt").read_text().splitlines()]
split = [float(x[-1]) for x in table if x and x[0] in {c.name for c in C.SCENARIOS}]
assert len(split) == 5
cc = C.CostConfig()
say(f"   best over regimes and scenarios {max(best24):+.1f} bp in 24 hours; largest difference between two current regimes "
    f"{max(spreads):.1f} bp at any horizon up to 30 days")
say(f"   a full round trip costs {min(split):.1f} to {max(split):.1f} bp when each leg is split over 24 hours "
    f"(experiments/m1/tools/round_trip_cost.txt); fee and half spread alone {1e4 * (cc.fee + cc.half_spread):.0f} bp per leg")
say()

say("4. THE PULL TOWARDS THE REFERENCE PRICE")
kbar = float(pi @ p.kappa)
say(f"   stationary mean of kappa {kbar:.4f} a year: per 10% of log distance below the reference price, "
    f"{1e4 * 0.1 * (1 - np.exp(-kbar * 30 / 365)):.1f} bp of expected log return over 30 days and "
    f"{1e4 * 0.1 * (1 - np.exp(-kbar / 365)):.1f} bp over 24 hours, base scenario")
say()

say("5. BUY-AND-HOLD BY SCENARIO, test set, primary campaign, net of the entry cost, pp per 30 days")
rows = json.loads((ROOT / "results/m1/m1-campaign-2026-12-18/per_seed.json").read_text())
bh = {r["scenario"]: 100 * r["net_return"] for r in rows if r["method"] == "buy_and_hold"}
assert all(100 * r["net_return"] == bh[r["scenario"]] for r in rows if r["method"] == "buy_and_hold")
say("   " + ", ".join(f"{x.name} {bh[x.name]:+.3f}" for x in C.SCENARIOS))
say(f"   holding only in the scenarios where it is positive, cash elsewhere (chosen on the same test episodes): "
    f"{sum(max(bh[x.name], 0) for x in C.SCENARIOS) / 5:+.3f} on average")

(ROOT / "checks" / "m1_regimes.out").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
