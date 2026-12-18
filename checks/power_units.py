"""Numerical check for review item M4: what v1's power analysis computes, and in which unit.

v1 (p. 15, eq. 21-23) puts an annual mean (2%) and an annual volatility (20%) into
n = 2 ((z_{a/2} + z_b) / (alpha/sigma))^2 and reads the result, 1,568, as hourly observations.
With i.i.d. returns, mean m and volatility s per year, the sample mean over T years, annualized,
has standard error s/sqrt(T) whatever the sampling frequency. The "observation" of the formula is
therefore one year. No experiment is run; standard library only.

usage: python3 checks/power_units.py   (writes checks/power_units.out)
"""
from itertools import combinations
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

N = NormalDist()
ALPHA, BETA = 0.05, 0.20
MEAN, VOL = 0.02, 0.20          # per year, v1's inputs
HOURS_PER_YEAR = 8760
V1_HOURS = 720                  # v1's "current sample": 30 days x 24 hours
lines = []


def say(s=""):
    lines.append(s)


def power(shift):
    """Two-sided z-test of level ALPHA when the statistic has mean `shift` and unit variance."""
    z = N.inv_cdf(1 - ALPHA / 2)
    return N.cdf(shift - z) + N.cdf(-shift - z)


say("[1. v1's formula, v1's rounded quantiles]")
n_v1 = 2 * ((1.96 + 0.84) / (MEAN / VOL)) ** 2
say(f"n = 2 ((1.96 + 0.84) / (0.02/0.20))^2 = {n_v1:.0f}")
assert round(n_v1) == 1568

say("\n[2. unit: the same test at any sampling frequency needs the same number of years]")
z = N.inv_cdf(1 - ALPHA / 2) + N.inv_cdf(1 - BETA)
for name, per_year in (("annual", 1), ("daily", 365), ("hourly", HOURS_PER_YEAR)):
    d = (MEAN / per_year) / (VOL / sqrt(per_year))     # standardized effect per observation
    n2 = 2 * (z / d) ** 2
    say(f"{name:7s} observations: two-sample n per arm = {n2:,.0f} = {n2 / per_year:,.0f} years; "
        f"one-sample n = {n2 / 2:,.0f} = {n2 / 2 / per_year:,.0f} years")
    assert ceil(n2 / per_year) == 1570                 # exact quantiles; 1,568 with v1's rounding

say("\n[3. power of v1's 720 hourly observations for 2% a year at 20% volatility, i.i.d., two-sided 5%]")
years = V1_HOURS / HOURS_PER_YEAR
one, two = MEAN / VOL * sqrt(years), MEAN / VOL * sqrt(years / 2)
say(f"one sample: shift {one:.4f}, power {100 * power(one):.2f}%; "
    f"two samples: shift {two:.4f}, power {100 * power(two):.2f}%")
say(f"v1 reported 720/1568 = {100 * V1_HOURS / 1568:.0f}% as 'required statistical power': a ratio of counts")
assert power(one) < 0.051

say("\n[4. v1's families of comparisons]")
pairs = len(list(combinations(range(6), 2)))
say(f"6 x 4 x 5 = {6 * 4 * 5} (baselines x 'portfolio methods' x metrics); "
    f"6 x 12 = {6 * 12} strategy-scenario cells, not pairs")
say(f"pairs among 6 strategies: {pairs}; over 12 scenarios: {pairs * 12}")

out = "\n".join(lines) + "\n"
Path(__file__).with_suffix(".out").write_text(out)
print(out, end="")
