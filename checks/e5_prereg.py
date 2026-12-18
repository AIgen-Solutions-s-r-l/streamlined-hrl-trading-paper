"""Numbers fixed by the E5 preregistration (docs/protocol-real-e5.md). No strategy return.

    cd experiments/data && uv run --with scipy python ../../checks/e5_prereg.py
    -> checks/e5_prereg.out

1. SR* (E1's formula, imported unchanged) at K = 16 .. 24 and E[max_K].
2. The 3-month T-bill as known on each test day (experiments/data/riskfree.py): mean per year,
   first and last rate used, the comparison with the C1 return E4 already published.
3. The block-consistency condition that replaces PBO: binomial tail of 7 of 9 positive blocks.
"""
from __future__ import annotations

import datetime as dt
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "checks"), str(ROOT / "experiments" / "data")]

import e1_stats as S  # noqa: E402
import riskfree as R  # noqa: E402

OUT = Path(__file__).with_suffix(".out")
LINES: list[str] = []
T = 1642
TEST0 = dt.date(2022, 1, 1)


def emit(s: str = "") -> None:
    print(s)
    LINES.append(s)


def main() -> None:
    emit("E5 preregistration numbers (no strategy return is computed here)")
    emit()
    emit("1. SR* = 1.5 + Phi^-1(1 - 0.05/K) sqrt((1 + 1.5^2/730) / (T/365)), T = 1642 (E1/E4)")
    emit("   K    SR*      E[max_K]")
    for k in range(16, 25):
        emit(f"  {k:3d}  {S.threshold(k, T)[0]:.4f}   {S.emax(k):.4f}")
    emit(f"   E5 rule: K = 17, SR* = {S.threshold(17, T)[0]:.4f}")
    emit()
    rates = R.load()
    days = [TEST0 + dt.timedelta(days=i) for i in range(T)]
    rf = R.daily_returns(days, rates)
    emit("2. 3-month T-bill, 13-week coupon equivalent, as known on each day (rate dated D-2 or "
         "earlier)")
    emit(f"   files verified: {len(R.verify()['files'])}, published rates: {len(rates)} "
         f"({min(rates)} .. {max(rates)})")
    r0, d0 = R.rate_known(days[0], rates)
    r1, d1 = R.rate_known(days[-1], rates)
    emit(f"   first test day {days[0]}: rate {r0:.2f}% dated {d0}; last {days[-1]}: "
         f"{r1:.2f}% dated {d1}")
    emit(f"   mean over the {T} test days: {100 * 365 * sum(rf) / T:.2f}% a year; "
         f"compounded over the nine blocks: "
         f"{100 * (math.prod(1 + x for x in rf) - 1):.2f}%")
    for y in range(2022, 2027):
        v = [x for d, x in zip(days, rf) if d.year == y]
        emit(f"   {y}: mean {100 * 365 * sum(v) / len(v):.2f}% a year over {len(v)} days")
    emit("   Published, not recomputed: E4 C1 base return 2.42% a year against zero "
         "(docs/e4-results.md section 1); 11.43% total over the nine blocks in both the "
         "preregistered run and the mark diagnostic (section 8).")
    emit(f"   Difference of means, published C1 minus T-bill: {2.42 - 100 * 365 * sum(rf) / T:+.2f}"
         " points a year (arithmetic on published numbers, not a computed excess return).")
    emit()
    p7 = sum(math.comb(9, k) for k in (7, 8, 9)) / 2 ** 9
    emit("3. Block consistency (replaces PBO for one trial): P(>= 7 of 9 blocks positive | each "
         f"block positive with probability 1/2, independent) = {p7:.4f}")
    OUT.write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
