"""Real-data search, end of the search: the two carry variants rejected without a backtest.

The adversarial review docs/autoresearch-review-1.md (section "Ideas", items 2 and 3), written
before E5 was run, rejected two variants of the hedged BTC/ETH carry by arithmetic on the measured
components of E4's C1 (docs/e4-results.md, section 2: funding 3.08%, basis P&L -0.02%, costs 0.64% a
year) and a bill rate of 4.08%. E5's D1, the corrected C1, has the same components at the printed
precision. This script repeats the arithmetic from the committed output of checks/e5_stats.py (base
cell of D1, same 1,642 development days as the T-bill mean), so that the two printed figures have
an artifact. It verifies arithmetic, not the assumptions, which are the review's and are optimistic:

  2. Spot pledged as margin: BTC and ETH spot support their own shorts, so the matched notional per
     leg doubles (0.475 -> 0.95 of NAV) with no borrowing, no haircut and costs linear in size.
     Excess = 2 x (funding + basis P&L) - 2 x cost - T-bill.
  3. Staked ETH: the ETH spot sleeve (half of 0.475 = 0.2375 of NAV) earns a staking yield of
     2.98% a year, the figure the review took from a public report (Grayscale, CESR, 180 days to
     28 September 2025; not checked here), with no extra cost, discount or slashing.
     Excess = funding + basis P&L + 0.2375 x 2.98% - cost - T-bill.

Inputs are the rounded values printed in checks/e5_stats.out, equal to those the review used; the bound on
the rounding error of each result is printed too. Nothing is backtested.

Run (after checks/e5_stats.py): python checks/carry_variants.py
Writes its printed results to checks/carry_variants.out (next to this file).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
E5 = (HERE / "e5_stats.out").read_text()

LEG_NOTIONAL = 0.475  # of NAV per leg at leverage 1 (docs/e4-results.md, section 2)
STAKING_YIELD = 2.98  # percent a year, external figure quoted by the review; not checked here

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def down(x: float) -> float:  # round outward, to two decimals
    return math.floor(100 * x + 1e-9) / 100


def up(x: float) -> float:
    return math.ceil(100 * x - 1e-9) / 100


def grab(pattern: str) -> str:
    m = re.search(pattern, E5, flags=re.M)
    assert m, pattern
    return m.group(1)


rf = float(grab(r"risk-free \(3-month T-bill as known\): mean (-?[\d.]+)% a year"))
base = grab(r"^base\s+(.*)$").split()
funding, basis = float(base[0].rstrip("%")), float(base[3].rstrip("%"))
cost = float(grab(r"D1: turnover [\d.]+/yr, cost \(fee\+spread\+impact\) ([\d.]+)% a year"))
spot_exp = float(grab(r"mean spot / perp exposure ([\d.]+) / [\d.]+ of NAV"))
d1_zero = float(grab(r"^D1\s+zero\s+\S+\s+\[.*?\]\s+\S+\s+(-?[\d.]+)%"))
assert (rf, funding, basis, cost) == (4.08, 3.08, -0.02, 0.64)

say("inputs, checks/e5_stats.out, D1 base cell (1,642 days, 2022-01-01 .. 2026-06-30), percent a year of NAV:")
say(f"  funding {funding:.2f}, basis P&L {basis:.2f}, cost (fee+spread+impact) {cost:.2f}, "
    f"3-month T-bill {rf:.2f}")
say(f"  D1 itself: mean net return {d1_zero:.2f} against zero (funding + basis - cost = "
    f"{funding + basis - cost:.2f}; the rest is rounding and residual terms)")
say(f"  mean spot exposure {spot_exp:.3f} of NAV (target {LEG_NOTIONAL} per leg)")
ROUND = 0.005  # half a unit of the last printed digit of each input

say("\n[2. spot pledged as margin: notional per leg 0.475 -> 0.95 of NAV, costs linear]")
gross2 = 2 * (funding + basis)
cost2 = 2 * cost
excess2 = gross2 - cost2 - rf
err2 = 2 * ROUND + 2 * ROUND + 2 * ROUND + ROUND
say(f"  gross 2 x ({funding:.2f} {basis:+.2f}) = {gross2:.2f}; costs 2 x {cost:.2f} = {cost2:.2f}; "
    f"excess over the bill {gross2:.2f} - {cost2:.2f} - {rf:.2f} = {excess2:.2f}")
say(f"  rounding of the inputs moves it by at most {err2:.3f}: {down(excess2 - err2):.2f} .. {up(excess2 + err2):.2f}")
assert f"{gross2:.2f}" == "6.12" and f"{cost2:.2f}" == "1.28" and f"{excess2:.2f}" == "0.76"
say("  the programme's floor for E5 is 2% a year above the bill: not met even under these assumptions")
assert excess2 + err2 < 2.0

say("\n[3. staked ETH sleeve: 0.2375 of NAV earning 2.98% a year (external, unchecked)]")
sleeve = LEG_NOTIONAL / 2
increment = sleeve * STAKING_YIELD
gross3 = funding + basis + increment
excess3 = gross3 - cost - rf
err3 = 4 * ROUND
say(f"  increment {sleeve} x {STAKING_YIELD:.2f} = {increment:.4f} (-> {increment:.2f}); "
    f"gross {funding:.2f} {basis:+.2f} + {increment:.4f} = {gross3:.4f} (-> {gross3:.2f})")
say(f"  excess over the bill {gross3:.4f} - {cost:.2f} - {rf:.2f} = {excess3:.4f} (-> {excess3:.2f})")
say(f"  rounding of the measured inputs moves it by at most {err3:.3f}: "
    f"{down(excess3 - err3):.2f} .. {up(excess3 + err3):.2f}")
assert f"{increment:.2f}" == "0.71" and f"{gross3:.2f}" == "3.77" and f"{excess3:.2f}" == "-0.95"
assert excess3 + err3 < 0
breakeven = (2.0 + rf + cost - funding - basis) / sleeve
say(f"  staking yield on the sleeve needed to reach the 2% floor: "
    f"(2.00 + {rf:.2f} + {cost:.2f} - {funding:.2f} {-basis:+.2f}) / {sleeve} = {breakeven:.1f}% a year")

out = "\n".join(lines) + "\n"
(HERE / "carry_variants.out").write_text(out)
print(out, end="")
