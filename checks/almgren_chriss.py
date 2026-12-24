"""Numerical check for review item M3: the discrete Almgren-Chriss schedule of Appendix C.

Run:  uv run --with numpy --with scipy python checks/almgren_chriss.py
Writes its printed results to checks/almgren_chriss.out (next to this file).

Model (paper eq. (79)-(80), v1 and v2 alike):
  residual holdings x_0 = X0, x_1, ..., x_T = 0;  child orders v_t = x_t - x_{t+1}, t = 0..T-1;
  E[C]   = sum_{t=0}^{T-1} ( eta v_t^2 + kappa_p x_t v_t )
  Var[C] = sigma^2 sum_{t=0}^{T-1} x_t^2
  J      = E[C] + phi Var[C].
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.optimize import LinearConstraint, minimize

REL_TOL = 1e-8  # declared tolerance: closed form vs. numerical QP (relative, max-norm)

# v1 parameters (Appendix C.1, case A/B): X0 = 100,000, T = 5, sigma = 0.5, eta = 1e-6, kappa_p = 0.5e-6.
X0, T, SIGMA, ETA, KAPPA_P = 100_000.0, 5, 0.5, 1e-6, 0.5e-6
PHI_EXAMPLE = 1e-6  # illustrative risk aversion for the phi > 0 case (a v2 choice, not from v1)

# v1 case B trajectory as printed in v1 (p. 41), claimed optimal for kappa_p = 0.5e-6, phi = 0.
V1_CASE_B_X = np.array([100_000.0, 49_853.2, 24_632.0, 11_744.8, 4_690.6, 0.0])

_lines: list[str] = []


def out(s: str = "") -> None:
    print(s)
    _lines.append(s)


# ---------------------------------------------------------------- objective, by direct summation (eq. (80))
def cost_terms(x, eta, kappa_p, sigma):
    """Return (temporary, permanent, variance) for holdings x_0..x_T, summing eq. (80) term by term."""
    x = np.asarray(x, dtype=float)
    T = len(x) - 1
    temp = perm = var = 0.0
    for t in range(T):
        v = x[t] - x[t + 1]
        temp += eta * v * v
        perm += kappa_p * x[t] * v
        var += sigma**2 * x[t] ** 2
    return temp, perm, var


def objective(x, eta, kappa_p, sigma, phi):
    temp, perm, var = cost_terms(x, eta, kappa_p, sigma)
    return temp + perm + phi * var


# ---------------------------------------------------------------- closed form (v2 eq. (81)-(82))
def almgren_chriss_schedule(X0, T, sigma, eta, kappa_p=0.0, phi=0.0):
    """Optimal holdings x_0..x_T and orders v_0..v_{T-1} for J = E[C] + phi Var[C] (paper convention).

    J = kappa_p X0^2/2 + a sum v_t^2 + phi sigma^2 sum x_t^2 with a = eta + kappa_p/2 > 0.
    phi = 0: uniform schedule.  phi > 0: x_t = X0 sinh(k (T - t)) / sinh(k T), cosh k = 1 + phi sigma^2 / (2 a).
    """
    a = eta + kappa_p / 2.0
    if a <= 0:
        raise ValueError("need eta + kappa_p/2 > 0 (strictly convex objective)")
    if phi == 0.0:
        x = [X0 * (T - t) / T for t in range(T + 1)]
    else:
        k = math.acosh(1.0 + phi * sigma**2 / (2.0 * a))
        x = [X0 * math.sinh(k * (T - t)) / math.sinh(k * T) for t in range(T + 1)]
    v = [x[t] - x[t + 1] for t in range(T)]
    return x, v


def recurrence_solve(X0, T, sigma, eta, kappa_p, phi):
    """Interior first-order conditions x_{t+1} - 2 theta x_t + x_{t-1} = 0 as a tridiagonal linear system."""
    a = eta + kappa_p / 2.0
    theta = 1.0 + phi * sigma**2 / (2.0 * a)
    n = T - 1
    A = np.zeros((n, n))
    rhs = np.zeros(n)
    for i in range(n):
        A[i, i] = -2.0 * theta
        if i > 0:
            A[i, i - 1] = 1.0
        if i < n - 1:
            A[i, i + 1] = 1.0
    rhs[0] = -X0  # x_0 = X0 moved to the right-hand side; x_T = 0 contributes nothing
    interior = solve(A, rhs)
    return np.concatenate([[X0], interior, [0.0]])


# ---------------------------------------------------------------- numerical QP, independent of the closed form
def numerical_qp(X0, T, sigma, eta, kappa_p, phi):
    """Minimise the direct-summation objective over x_0..x_T with equality constraints x_0 = X0, x_T = 0.

    Variables are scaled, y = x / X0. The quadratic form (Hessian H, linear term g, constant c) is
    read off the direct-summation objective by evaluating it at unit vectors (polarisation), so no
    derivation enters the solver. Solved twice: scipy trust-constr, and the KKT system.
    """
    n = T + 1
    f = lambda y: objective(X0 * np.asarray(y), eta, kappa_p, sigma, phi)
    c = f(np.zeros(n))
    E = np.eye(n)
    fe = np.array([f(E[i]) for i in range(n)])
    fme = np.array([f(-E[i]) for i in range(n)])
    H = np.zeros((n, n))
    for i in range(n):
        H[i, i] = fe[i] + fme[i] - 2 * c
    for i in range(n):
        for j in range(i + 1, n):
            H[i, j] = H[j, i] = f(E[i] + E[j]) - fe[i] - fe[j] + c
    g = (fe - fme) / 2.0
    # sanity: the quadratic model reproduces the objective at a random point
    y_rand = np.random.default_rng(0).normal(size=n)
    assert abs(0.5 * y_rand @ H @ y_rand + g @ y_rand + c - f(y_rand)) <= 1e-9 * max(1.0, abs(f(y_rand)))

    Aeq = np.zeros((2, n))
    Aeq[0, 0] = 1.0
    Aeq[1, -1] = 1.0
    beq = np.array([1.0, 0.0])
    s = np.abs(H).max()  # objective scaling for the solver
    res = minimize(
        lambda y: (0.5 * y @ H @ y + g @ y) / s,
        x0=np.linspace(1.0, 0.0, n) * 0.5 + 0.25,
        jac=lambda y: (H @ y + g) / s,
        hess=lambda y: H / s,
        method="trust-constr",
        constraints=[LinearConstraint(Aeq, beq, beq)],
        options={"gtol": 1e-14, "xtol": 1e-16, "maxiter": 10_000},
    )
    kkt = np.block([[H, Aeq.T], [Aeq, np.zeros((2, 2))]])
    y_kkt = solve(kkt, np.concatenate([-g, beq]))[:n]
    return X0 * res.x, X0 * y_kkt, res


# ---------------------------------------------------------------- helpers
def rel_err(a, b, scale):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / scale)


def check(cond: bool, msg: str) -> None:
    out(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        raise AssertionError(msg)


def report(label, x, eta, kappa_p, sigma, phi):
    x = np.asarray(x, dtype=float)
    v = x[:-1] - x[1:]
    temp, perm, var = cost_terms(x, eta, kappa_p, sigma)
    out(f"{label}")
    out("  x (holdings, t=0..T) = " + ", ".join(f"{xi:,.6f}" for xi in x))
    out("  v (orders,  t=0..T-1) = " + ", ".join(f"{vi:,.6f}" for vi in v))
    out(f"  temporary cost  eta*sum v^2        = {temp:,.6f}")
    out(f"  permanent cost  kappa_p*sum x v    = {perm:,.6f}")
    out(f"  expected cost   E[C]               = {temp + perm:,.6f}")
    out(f"  variance        sigma^2*sum x^2    = {var:.6e}")
    out(f"  objective J = E[C] + phi*Var[C]    = {temp + perm + phi * var:,.6f}   (phi = {phi:g})")
    return temp, perm, var


# ---------------------------------------------------------------- main
def compare(X0, T, sigma, eta, kappa_p, phi):
    x_cf, v_cf = almgren_chriss_schedule(X0, T, sigma, eta, kappa_p, phi)
    x_cf = np.array(x_cf)
    x_rec = recurrence_solve(X0, T, sigma, eta, kappa_p, phi)
    x_qp, x_kkt, res = numerical_qp(X0, T, sigma, eta, kappa_p, phi)
    J_cf = objective(x_cf, eta, kappa_p, sigma, phi)
    J_qp = objective(x_qp, eta, kappa_p, sigma, phi)
    e_rec, e_qp, e_kkt = (rel_err(x_cf, y, X0) for y in (x_rec, x_qp, x_kkt))
    out(f"  closed form vs recurrence (tridiagonal) : max|dx|/X0 = {e_rec:.2e}")
    # where the iterative solver stops depends on the CPU: print the distance only if it exceeds the tolerance
    out("  closed form vs scipy trust-constr QP    : max|dx|/X0 "
        + (f"<= {REL_TOL:g}" if e_qp <= REL_TOL else f"= {e_qp:.2e}") + f"  (status {res.status})")
    out(f"  closed form vs scipy KKT solve          : max|dx|/X0 = {e_kkt:.2e}")
    out(f"  J(closed form) = {J_cf:.10f}, J(QP) = {J_qp:.10f}, rel diff = {abs(J_cf - J_qp) / J_cf:.2e}")
    check(e_rec <= REL_TOL, f"recurrence agrees with closed form within {REL_TOL:g}")
    check(e_qp <= REL_TOL, f"trust-constr QP agrees with closed form within {REL_TOL:g}")
    check(e_kkt <= REL_TOL, f"KKT solve agrees with closed form within {REL_TOL:g}")
    check(abs(J_cf - J_qp) <= REL_TOL * J_cf, f"objective values agree within {REL_TOL:g}")
    # gradient of the direct-summation objective vanishes at the interior points (central differences)
    h = 1e-3 * X0
    grad = []
    for t in range(1, T):
        e = np.zeros(T + 1)
        e[t] = h
        grad.append((objective(x_cf + e, eta, kappa_p, sigma, phi) - objective(x_cf - e, eta, kappa_p, sigma, phi)) / (2 * h))
    gscale = J_cf / X0
    out(f"  max interior |dJ/dx_t| * X0 / J = {max(abs(g_) for g_ in grad) / gscale:.2e}")
    check(max(abs(g_) for g_ in grad) <= 1e-8 * gscale, "interior gradient of J is zero at the closed form")
    check(x_cf[0] == X0 and x_cf[-1] == 0.0, "boundary conditions x_0 = X0, x_T = 0")
    check(abs(sum(v_cf) - X0) <= 1e-9 * X0, "quantity conservation sum v_t = X0")
    check(all(x_cf[t + 1] <= x_cf[t] for t in range(T)) and all(v > 0 for v in v_cf),
          "holdings monotonically decreasing, all orders positive (no buy-backs)")
    return x_cf


def main() -> int:
    out("Almgren-Chriss check for review item M3 (Appendix C)")
    out(f"v1 parameters: X0 = {X0:,.0f}, T = {T}, sigma = {SIGMA}, eta = {ETA:g}, kappa_p = {KAPPA_P:g}")
    out(f"declared tolerance: {REL_TOL:g} (relative, max-norm over the schedule)")
    out()

    out("1. Identity sum x_t v_t = (X0^2 + sum v_t^2)/2 on random schedules")
    rng = np.random.default_rng(12345)
    worst = 0.0
    for _ in range(1000):
        x = np.concatenate([[X0], rng.uniform(-2 * X0, 2 * X0, size=T - 1), [0.0]])
        v = x[:-1] - x[1:]
        lhs = float(np.sum(x[:-1] * v))
        rhs = (X0**2 + float(np.sum(v**2))) / 2.0
        worst = max(worst, abs(lhs - rhs) / rhs)
    out(f"  worst relative error over 1000 schedules: {worst:.2e}")
    check(worst <= 1e-12, "identity holds")
    # hence J = kappa_p X0^2/2 + (eta + kappa_p/2) sum v^2 + phi sigma^2 sum x^2
    worst = 0.0
    for _ in range(1000):
        x = np.concatenate([[X0], rng.uniform(-2 * X0, 2 * X0, size=T - 1), [0.0]])
        v = x[:-1] - x[1:]
        simplified = KAPPA_P * X0**2 / 2 + (ETA + KAPPA_P / 2) * np.sum(v**2) + PHI_EXAMPLE * SIGMA**2 * np.sum(x[:-1] ** 2)
        worst = max(worst, abs(objective(x, ETA, KAPPA_P, SIGMA, PHI_EXAMPLE) - simplified) / simplified)
    out(f"  eq. (80) vs simplified form, worst relative error: {worst:.2e}")
    check(worst <= 1e-12, "eq. (80) equals kappa_p X0^2/2 + (eta + kappa_p/2) sum v^2 + phi sigma^2 sum x^2")
    out()

    out("2. Case A (v1): kappa_p = 0, phi = 0")
    xA = compare(X0, T, SIGMA, ETA, 0.0, 0.0)
    report("  optimal schedule (case A)", xA, ETA, 0.0, SIGMA, 0.0)
    out()

    out("3. Case B corrected: kappa_p = 0.5e-6, phi = 0")
    out(f"  a = eta + kappa_p/2 = {ETA + KAPPA_P / 2:g}; theta = 1 + 0/(2a) = 1")
    xB = compare(X0, T, SIGMA, ETA, KAPPA_P, 0.0)
    check(np.allclose(xB[:-1] - xB[1:], X0 / T, rtol=0, atol=1e-9 * X0), "optimal case B orders are uniform, v_t = X0/T")
    tB, pB, varB = report("  optimal schedule (case B, corrected)", xB, ETA, KAPPA_P, SIGMA, 0.0)
    review = {"order": 20_000.0, "temporary": 2_000.0, "permanent": 3_000.0, "total": 5_000.0, "variance": 5.5e9}
    ours = {"order": float(np.max(xB[:-1] - xB[1:])), "temporary": tB, "permanent": pB, "total": tB + pB, "variance": varB}
    for key in review:
        d = abs(ours[key] - review[key]) / review[key]
        out(f"  review value {key:9s} = {review[key]:,.1f}; computed = {ours[key]:,.6f}; rel diff = {d:.1e}")
        check(d <= 1e-9, f"review's case B {key} confirmed")
    out()

    out("4. v1 case B (front-loaded trajectory printed in v1, p. 41) under the same objective")
    tV, pV, varV = report("  v1 case B schedule (NOT optimal)", V1_CASE_B_X, ETA, KAPPA_P, SIGMA, 0.0)
    check(tV + pV > tB + pB, "v1 case B has strictly higher expected cost than the corrected optimum (phi = 0)")
    out(f"  excess expected cost of v1 case B over the optimum: {tV + pV - tB - pB:,.6f} "
          f"({(tV + pV) / (tB + pB) - 1:.4%})")
    # v1's own recurrence with theta = 1.25 and roots (2, 0.5): what it actually gives
    r1, r2 = 2.0, 0.5
    A_ = -X0 * r2**T / (r1**T - r2**T)
    B_ = X0 * r1**T / (r1**T - r2**T)
    x_v1rec = np.array([A_ * r1**t + B_ * r2**t for t in range(T + 1)])
    out("  v1 recurrence (theta = 1.25) solved exactly with x_0 = X0, x_5 = 0 gives x = "
        + ", ".join(f"{xi:,.6f}" for xi in x_v1rec))
    out(f"  v1 coefficients as printed: A = -97.66, B = 100,097.66; exact: A = {A_:.6f}, B = {B_:.6f}")
    out(f"  max |printed v1 x - exact solution of v1 recurrence| = {np.max(np.abs(x_v1rec - V1_CASE_B_X)):,.6f}")
    tR, pR, varR = cost_terms(x_v1rec, ETA, KAPPA_P, SIGMA)
    out(f"  that trajectory: E[C] = {tR + pR:,.6f}, Var = {varR:.6e}")
    check(tR + pR > tB + pB, "exact solution of the v1 recurrence also costs more than the optimum")
    out()

    out(f"5. Risk-averse example: kappa_p = 0.5e-6, phi = {PHI_EXAMPLE:g}")
    a = ETA + KAPPA_P / 2
    theta = 1 + PHI_EXAMPLE * SIGMA**2 / (2 * a)
    out(f"  a = eta + kappa_p/2 = {a:g}; theta = 1 + phi sigma^2/(2a) = {theta:.10f}; "
        f"k = arccosh(theta) = {math.acosh(theta):.10f}")
    xC = compare(X0, T, SIGMA, ETA, KAPPA_P, PHI_EXAMPLE)
    vC = xC[:-1] - xC[1:]
    check(all(vC[t + 1] < vC[t] for t in range(T - 1)), "phi > 0: orders strictly decreasing (front-loaded)")
    tC, pC, varC = report("  optimal schedule (phi > 0)", xC, ETA, KAPPA_P, SIGMA, PHI_EXAMPLE)
    JB = objective(xB, ETA, KAPPA_P, SIGMA, PHI_EXAMPLE)
    JC = tC + pC + PHI_EXAMPLE * varC
    out(f"  same phi, uniform schedule: J = {JB:,.6f}; optimum: J = {JC:,.6f}")
    out(f"  optimum minus uniform: dE[C] = {tC + pC - tB - pB:+,.6f}, dVar = {varC - varB:+.6e}")
    check(JC < JB, "phi > 0 optimum beats the uniform schedule on J")
    JV = objective(V1_CASE_B_X, ETA, KAPPA_P, SIGMA, PHI_EXAMPLE)
    out(f"  same phi, v1 case B schedule: J = {JV:,.6f}")
    check(JC < JV, "phi > 0 optimum beats the v1 case B schedule on J")
    out()

    out("6. Risk-neutral limit phi -> 0 recovers the uniform schedule")
    uniform = np.array([X0 * (T - t) / T for t in range(T + 1)])
    prev = None
    for phi in [1e-6, 1e-8, 1e-10, 1e-12, 1e-14]:
        x_phi = np.array(almgren_chriss_schedule(X0, T, SIGMA, ETA, KAPPA_P, phi)[0])
        e = rel_err(x_phi, uniform, X0)
        out(f"  phi = {phi:.0e}: max|x - uniform|/X0 = {e:.3e}")
        if prev is not None:
            check(e < prev, "distance to uniform decreases as phi decreases")
        prev = e
    check(prev <= 1e-7, "phi = 1e-14 schedule within 1e-7 of uniform")
    out()

    out("7. Convention remark: Almgren-Chriss (2001) charge permanent impact on post-trade holdings")
    worst = 0.0
    for _ in range(1000):
        x = np.concatenate([[X0], rng.uniform(-2 * X0, 2 * X0, size=T - 1), [0.0]])
        v = x[:-1] - x[1:]
        lhs = KAPPA_P * float(np.sum(x[1:] * v))
        rhs = KAPPA_P * X0**2 / 2 - KAPPA_P / 2 * float(np.sum(v**2))
        worst = max(worst, abs(lhs - rhs) / abs(rhs) if rhs != 0 else abs(lhs))
    out(f"  kappa_p sum x_(t+1) v_t = kappa_p X0^2/2 - (kappa_p/2) sum v^2, worst rel. error {worst:.2e}")
    check(worst <= 1e-9, "post-trade convention gives a = eta - kappa_p/2 instead of eta + kappa_p/2")
    out()
    out("All checks passed.")
    return 0


if __name__ == "__main__":
    rc = main()
    Path(__file__).with_suffix(".out").write_text("\n".join(_lines) + "\n")
    sys.exit(rc)
