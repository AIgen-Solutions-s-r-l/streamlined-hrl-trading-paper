"""Numerical check for review item C: the ten-observation VaR/CVaR example of Appendix A.4.

Run:  uv run --with numpy --with scipy python checks/var_cvar_example.py
Writes its printed results to checks/var_cvar_example.out (next to this file).

Convention (v2, stated in Sec. 5 and App. A.1):
  losses L = -r_P (fraction of portfolio value, positive = loss), confidence level beta in (0,1),
  written as 0.95 (tail probability 1 - beta = 0.05).
  VaR_beta  = inf{ l : (1/N) #{i : L_i <= l} >= beta }            (App. A.1, lower empirical quantile)
  CVaR_beta = min_alpha  alpha + 1/((1-beta) N) sum_i (L_i - alpha)_+   (Rockafellar-Uryasev)

The example is computed in exact rational arithmetic (losses in percent, beta = 95/100), so no
float rounding can move the quantile across an order statistic. Cross-checks:
  (a) RU objective minimised by evaluating it at every kink (it is convex piecewise linear in alpha);
  (b) closed form at alpha = VaR:  CVaR = [ (k - beta N) L_(k) + sum_{j>k} L_(j) ] / ((1-beta) N),
      k = ceil(beta N);
  (c) the RU linear programme solved with scipy.optimize.linprog;
  (d) random samples with ties and non-integer beta*N, (a) vs (b) vs (c).
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT = Path(__file__).with_suffix(".out")
LINES: list[str] = []


def emit(s: str = "") -> None:
    print(s)
    LINES.append(s)


# ----------------------------------------------------------------------------------------------
# Exact definitions
# ----------------------------------------------------------------------------------------------
def var_a1(losses: list[Fraction], beta: Fraction) -> Fraction:
    """VaR exactly as App. A.1 defines it: smallest l with empirical CDF F_N(l) >= beta.

    F_N is a right-continuous step function that jumps only at sample points, so the infimum is
    attained at a sample point; scan them in increasing order.
    """
    n = len(losses)
    for cand in sorted(set(losses)):
        if Fraction(sum(1 for x in losses if x <= cand), n) >= beta:
            return cand
    raise AssertionError("unreachable: F_N(max) = 1 >= beta")


def ru_objective(losses: list[Fraction], beta: Fraction, alpha: Fraction) -> Fraction:
    n = len(losses)
    return alpha + sum((max(x - alpha, Fraction(0)) for x in losses), Fraction(0)) / ((1 - beta) * n)


def cvar_ru_kinks(losses: list[Fraction], beta: Fraction) -> tuple[Fraction, list[Fraction]]:
    """Minimum of the RU objective and the set of sample points attaining it (exact)."""
    vals = {a: ru_objective(losses, beta, a) for a in sorted(set(losses))}
    m = min(vals.values())
    return m, [a for a, v in vals.items() if v == m]


def cvar_closed_form(losses: list[Fraction], beta: Fraction) -> Fraction:
    n = len(losses)
    s = sorted(losses)
    k = math.ceil(beta * n)  # exact for Fraction
    tail = sum(s[k:], Fraction(0))  # order statistics L_(k+1), ..., L_(N)
    return ((k - beta * n) * s[k - 1] + tail) / ((1 - beta) * n)


def cvar_lp(losses: np.ndarray, beta: float) -> float:
    """RU as an LP: min alpha + sum u_i / ((1-beta) N), u_i >= L_i - alpha, u_i >= 0."""
    n = len(losses)
    c = np.concatenate(([1.0], np.full(n, 1.0 / ((1.0 - beta) * n))))
    a_ub = np.hstack((-np.ones((n, 1)), -np.eye(n)))  # -alpha - u_i <= -L_i
    bounds = [(None, None)] + [(0, None)] * n
    res = linprog(c, A_ub=a_ub, b_ub=-losses, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return float(res.fun)


def fmt(x: Fraction) -> str:
    return f"{float(x):.4f}" + ("" if x.denominator == 1 else f" (= {x})")


# ----------------------------------------------------------------------------------------------
# The v1 example (App. A.4, v1 p. 38): daily losses in percent, beta = 0.95
# ----------------------------------------------------------------------------------------------
L_PCT = [Fraction(s) for s in ("0.1", "0.3", "0.2", "1.5", "0.4", "3.0", "0.6", "0.9", "0.7", "2.5")]
BETA = Fraction(95, 100)
N = len(L_PCT)

emit("== App. A.4 example: N = 10 daily losses (percent), beta = 0.95 ==")
emit("sorted losses (%): " + ", ".join(f"{float(x):.1f}" for x in sorted(L_PCT)))
emit(f"beta * N = {float(BETA * N)}; k = ceil(beta N) = {math.ceil(BETA * N)}")
emit("empirical CDF at the sample points, F_N(l) = #{L_i <= l}/N:")
for x in sorted(L_PCT):
    emit(f"  F_N({float(x):.1f}) = {float(Fraction(sum(1 for y in L_PCT if y <= x), N)):.1f}")

var = var_a1(L_PCT, BETA)
emit(f"VaR_0.95 (App. A.1 definition)        = {fmt(var)} %")
emit(f"  F_N(2.5) = 0.9 < 0.95, so 2.5 % is not the A.1 VaR (v1 printed VaR ~ 2.5 %)")

emit(f"VaR_0.90 (App. A.1 definition)        = {fmt(var_a1(L_PCT, Fraction(90, 100)))} %  (where 2.5 % belongs)")
strict_tail = [x for x in L_PCT if x > var]
emit(f"v1 strict tail set {{i : L_i > VaR}}     = {[float(x) for x in strict_tail]} (size {len(strict_tail)})")
emit("  -> E[L | L > VaR] is 0/0, undefined: the v1 tail-mean formula fails on this example")

cvar_k, argmins = cvar_ru_kinks(L_PCT, BETA)
cvar_c = cvar_closed_form(L_PCT, BETA)
cvar_l = cvar_lp(np.array([float(x) for x in L_PCT]), float(BETA))
emit(f"CVaR_0.95 RU, min over kinks          = {fmt(cvar_k)} %  (minimisers among sample points: "
     f"{[float(a) for a in argmins]})")
emit(f"CVaR_0.95 closed form at alpha = VaR  = {fmt(cvar_c)} %")
emit(f"CVaR_0.95 RU linear programme (HiGHS) = {cvar_l:.10f} %")
emit(f"RU objective at alpha = 2.5 (v1 VaR)  = {fmt(ru_objective(L_PCT, BETA, Fraction('2.5')))} %")
emit(f"weight of the VaR atom: (k - beta N)/((1-beta) N) = {float((math.ceil(BETA * N) - BETA * N) / ((1 - BETA) * N))}")
emit(f"tail probability mass (1-beta) N = {float((1 - BETA) * N)} observations")
assert var == Fraction(3) and cvar_k == cvar_c == Fraction(3) and abs(cvar_l - 3.0) < 1e-9
assert ru_objective(L_PCT, BETA, var) == cvar_k  # alpha = VaR attains the RU minimum
emit("asserts passed: VaR = 3.0 %, CVaR = 3.0 %, v1 strict tail set empty")

# ----------------------------------------------------------------------------------------------
# Robustness of the RU formulation: ties and non-integer beta*N (not used in the paper)
# ----------------------------------------------------------------------------------------------
emit()
emit("== RU vs closed form vs LP on random samples with ties ==")
rng = np.random.default_rng(20261217)
max_err = 0.0
n_cases = 0
for n in (7, 10, 20, 37, 100):
    for beta in (Fraction(90, 100), Fraction(95, 100), Fraction(975, 1000), Fraction(99, 100)):
        for _ in range(20):
            ints = rng.integers(-5, 6, size=n)  # few distinct values -> many ties, atoms at VaR
            sample = [Fraction(int(v), 2) for v in ints]
            v = var_a1(sample, beta)
            ck, _ = cvar_ru_kinks(sample, beta)
            cc = cvar_closed_form(sample, beta)
            cl = cvar_lp(np.array([float(x) for x in sample]), float(beta))
            assert ck == cc, (sample, beta, ck, cc)
            assert ru_objective(sample, beta, v) == ck
            assert ck >= v
            max_err = max(max_err, abs(cl - float(ck)))
            n_cases += 1
emit(f"cases: {n_cases}; exact RU minimum == closed form at alpha = VaR in all cases")
emit(f"max |LP - exact| = {max_err:.3e}")
assert max_err < 1e-9
emit("asserts passed")

# ----------------------------------------------------------------------------------------------
# v1 p. 18, "VaR Model Validation": arithmetic of "underestimates tail risk by 89%"
# (inputs 15.2 % and 28.7 % are v1 numbers with no artifact; only the arithmetic is checked)
# ----------------------------------------------------------------------------------------------
emit()
emit("== v1 p. 18 VaR model validation: arithmetic only ==")
model_var, emp_q99 = Fraction("15.2"), Fraction("28.7")
emit(f"empirical q99 / model VaR - 1     = {float(emp_q99 / model_var - 1):.4f}")
emit(f"(empirical q99 - model VaR) / q99 = {float((emp_q99 - model_var) / emp_q99):.4f}")

OUT.write_text("\n".join(LINES) + "\n")
sys.exit(0)
