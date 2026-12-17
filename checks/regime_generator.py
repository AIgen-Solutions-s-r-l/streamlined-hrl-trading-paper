"""Numerical check for review item M2: the regime process (states, generator, time unit).

Run:  uv run --with numpy --with scipy python checks/regime_generator.py
Writes its printed results to checks/regime_generator.out (next to this file).

Two objects are checked:

  Q_paper  the 6x6 matrix of v1 eq. (64), p. 33, "continuous-time rates, per year".
           It appears only in the paper (AlphaPulse commit 548d622c, paper.md); no code uses it.
  P_code   the 5x5 one-step transition matrix of MarketDataSimulator, transcribed from
           src/alpha_pulse/research/empirical_validation/simulation/market_simulator.py
           at AlphaPulse commit 7e29554d (the commit that produced the v1 result file).
           The simulator draws the next regime from row i of P_code once per time step,
           dt = 1/365/24 year (one hour). States, in code order:
           BULL, BEAR, SIDEWAYS, HIGH_VOLATILITY, LOW_VOLATILITY.

No experiment is rerun and no random path is drawn: all numbers below are exact functions of the
two matrices and of the simulator parameters.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.linalg import expm, logm

HERE = Path(__file__).resolve().parent
OUT = HERE / "regime_generator.out"
TOL = 1e-12
DT_HOUR = 1 / 365 / 24  # market_simulator.py default dt, in years
HOURS_PER_YEAR = 365 * 24

Q_PAPER = np.array([
    [-1.2, 0.6, 0.3, 0.2, 0.1, 0.0],
    [0.4, -1.1, 0.2, 0.3, 0.1, 0.1],
    [0.3, 0.2, -0.9, 0.1, 0.2, 0.1],
    [0.2, 0.3, 0.1, -1.0, 0.3, 0.1],
    [0.1, 0.1, 0.2, 0.4, -1.1, 0.3],
    [0.0, 0.1, 0.1, 0.2, 0.4, -0.8],
])

CODE_STATES = ["bull", "bear", "sideways", "high-vol", "low-vol"]
P_CODE = np.array([
    [0.85, 0.05, 0.05, 0.03, 0.02],  # BULL
    [0.03, 0.85, 0.07, 0.03, 0.02],  # BEAR
    [0.10, 0.10, 0.70, 0.05, 0.05],  # SIDEWAYS
    [0.05, 0.10, 0.10, 0.70, 0.05],  # HIGH_VOL
    [0.15, 0.05, 0.15, 0.05, 0.60],  # LOW_VOL
])
# RegimeParameters by regime, same file and commit (code order):
# drift mu, volatility sigma, mean_reversion kappa, jump_intensity lambda (per year),
# jump_size_mean mu_J, jump_size_std sigma_J (log-price units).
REGIME_PARAMS = {
    "bull": (0.15, 0.4, 0.1, 10, 0.02, 0.01),
    "bear": (-0.20, 0.6, 0.15, 15, -0.03, 0.015),
    "sideways": (0.0, 0.3, 0.3, 5, 0.0, 0.008),
    "high-vol": (0.05, 0.8, 0.05, 25, 0.0, 0.025),
    "low-vol": (0.08, 0.2, 0.2, 2, 0.01, 0.005),
}
JUMP_INTENSITY = np.array([float(REGIME_PARAMS[s][3]) for s in CODE_STATES])
# v1 p. 24, "Market Regime Distribution" (no artifact found; item E marked it unverified).
V1_DISTRIBUTION = {"bear": 34.2, "bull": 31.8, "sideways": 19.4, "high-vol": 8.9, "low-vol": 5.7}

lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


def fmt(v: np.ndarray, digits: int = 6) -> str:
    return "[" + ", ".join(f"{x:.{digits}f}" for x in v) + "]"


def stationary_from_generator(q: np.ndarray) -> np.ndarray:
    n = q.shape[0]
    a = np.vstack([q.T, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(a, b, rcond=None)
    return pi


def stationary_from_stochastic(p: np.ndarray) -> np.ndarray:
    return stationary_from_generator(p - np.eye(p.shape[0]))


def is_stochastic(p: np.ndarray, tol: float = TOL) -> tuple[bool, float, float]:
    min_entry = float(p.min())
    max_row_err = float(np.abs(p.sum(axis=1) - 1).max())
    return (min_entry >= -tol and max_row_err <= tol), min_entry, max_row_err


def generator_properties(q: np.ndarray, name: str) -> bool:
    n, m = q.shape
    off = q[~np.eye(n, dtype=bool)]
    diag_ok = bool(np.all(np.diag(q) <= 0))
    off_ok = bool(np.all(off >= 0))
    rows = q.sum(axis=1)
    rows_ok = bool(np.all(np.abs(rows) <= TOL))
    say(f"{name}: shape {n}x{m}, square {n == m}")
    say(f"{name}: diagonal {fmt(np.diag(q), 2)}, all <= 0: {diag_ok}")
    say(f"{name}: min off-diagonal {off.min():.2f}, all >= 0: {off_ok}")
    say(f"{name}: row sums max |.| = {np.abs(rows).max():.2e}, all zero: {rows_ok}")
    return n == m and diag_ok and off_ok and rows_ok


# --- Q of the paper (eq. 64) ----------------------------------------------------------------
say("[Q_paper: v1 eq. (64), 6x6, rates per year]")
q_ok = generator_properties(Q_PAPER, "Q_paper")
assert q_ok
say(f"Q_paper: dimension 6 vs regime state space of eq. (19)/§9.2/S_regime: 5 -> consistent: {Q_PAPER.shape[0] == 5}")
for label, dt in (("1 hour", DT_HOUR), ("1 day", 1 / 365), ("1 year", 1.0)):
    p = expm(Q_PAPER * dt)
    ok, mn, err = is_stochastic(p)
    euler = np.eye(6) + Q_PAPER * dt
    e_ok, e_mn, _ = is_stochastic(euler)
    say(f"Q_paper, dt = {label}: expm(Q dt) stochastic {ok} (min entry {mn:.3e}, row err {err:.1e}); "
        f"I + Q dt stochastic {e_ok} (min entry {e_mn:.3e}); max |expm - (I+Q dt)| = {np.abs(p - euler).max():.3e}")
    assert ok
pi_q = stationary_from_generator(Q_PAPER)
say(f"Q_paper: stationary distribution {fmt(pi_q)} (pi Q max |.| = {np.abs(pi_q @ Q_PAPER).max():.1e})")
say(f"Q_paper: mean holding times 1/|q_ii| (years) {fmt(1 / -np.diag(Q_PAPER), 4)}")
say(f"Q_paper: mean holding times (hours) {fmt(HOURS_PER_YEAR / -np.diag(Q_PAPER), 1)}")
switches_q = float(pi_q @ -np.diag(Q_PAPER))
say(f"Q_paper: expected regime changes per year, stationary: {switches_q:.4f}")

# --- P of the code ----------------------------------------------------------------------------
say("\n[P_code: MarketDataSimulator.transition_matrix, AlphaPulse 7e29554d, 5x5, one step = 1 hour]")
say(f"P_code states: {CODE_STATES}")
ok, mn, err = is_stochastic(P_CODE)
say(f"P_code: shape {P_CODE.shape}, stochastic {ok} (min entry {mn:.2f}, max row err {err:.1e})")
assert ok and P_CODE.shape == (5, 5)
pi_p = stationary_from_stochastic(P_CODE)
say(f"P_code: stationary distribution {fmt(pi_p)}")
say("P_code: stationary distribution (%): "
    + ", ".join(f"{s} {100 * x:.2f}" for s, x in zip(CODE_STATES, pi_p)))
hold_steps = 1 / (1 - np.diag(P_CODE))
say(f"P_code: mean holding times 1/(1-p_ii) (steps = hours) {fmt(hold_steps, 4)}")
switches_p = float(pi_p @ (1 - np.diag(P_CODE))) * HOURS_PER_YEAR
say(f"P_code: expected regime changes per hour, stationary: {switches_p / HOURS_PER_YEAR:.6f}; per year: {switches_p:.1f}")

# Generator view of the code: first-order rates and the matrix logarithm.
q_euler = (P_CODE - np.eye(5)) / DT_HOUR
say(f"P_code: first-order rates (P - I)/dt, per year, diagonal {fmt(np.diag(q_euler), 1)}")
assert generator_properties(q_euler, "(P_code - I)/dt")
l = logm(P_CODE)
l_real = bool(np.abs(l.imag).max() < 1e-12)
l = l.real
off_l = l[~np.eye(5, dtype=bool)]
say(f"logm(P_code): real {l_real}, row sums max |.| {np.abs(l.sum(axis=1)).max():.1e}, "
    f"min off-diagonal {off_l.min():.6f}, valid generator {bool(off_l.min() >= -TOL)}")
say(f"logm(P_code)/dt diagonal, per year {fmt(np.diag(l) / DT_HOUR, 1)}")
if off_l.min() >= -TOL:
    say("P_code is embeddable: expm(logm(P_code)) = P_code with a valid generator.")
else:
    say("P_code has no generator through the principal logarithm (negative off-diagonal rates):"
        " the code's process is a discrete-time chain on the hourly grid, not the skeleton of a"
        " continuous-time chain with that principal generator.")

# --- comparison ------------------------------------------------------------------------------
say("\n[comparison]")
p_hour_q = expm(Q_PAPER * DT_HOUR)
say(f"Q_paper after 1 hour: diagonal of expm(Q dt) {fmt(np.diag(p_hour_q), 6)}")
say(f"P_code one step (1 hour): diagonal {fmt(np.diag(P_CODE), 2)}")
say(f"ratio of mean holding times, Q_paper / P_code, first five states (labels do not match): "
    f"{fmt((HOURS_PER_YEAR / -np.diag(Q_PAPER))[:5] / hold_steps, 1)}")
say(f"v1 p. 16 'regime persistence Bull 85%, Bear 85%, Sideways 70%' equals diag(P_code)[:3] = {fmt(np.diag(P_CODE)[:3], 2)}: "
    f"{bool(np.allclose(np.diag(P_CODE)[:3], [0.85, 0.85, 0.70]))}")
v1 = np.array([V1_DISTRIBUTION[s] for s in CODE_STATES])
say("v1 p. 24 distribution (%) in code order: " + ", ".join(f"{s} {x}" for s, x in zip(CODE_STATES, v1)))
say(f"v1 p. 24 distribution minus stationary P_code (percentage points): {fmt(v1 - 100 * pi_p, 2)}")
say("(The v1 distribution could also come from finite paths started in SIDEWAYS; it is not "
    "recomputed here: no path is simulated.)")

# --- regime parameters ---------------------------------------------------------------------
say("\n[regime parameters, code (mu, sigma, kappa, lambda, mu_J, sigma_J)]")
for s in CODE_STATES:
    say(f"{s}: {REGIME_PARAMS[s]}")
mu_j = np.array([REGIME_PARAMS[s][4] for s in CODE_STATES])
sd_j = np.array([REGIME_PARAMS[s][5] for s in CODE_STATES])
say(f"ranges: lambda [{JUMP_INTENSITY.min():g}, {JUMP_INTENSITY.max():g}], mu_J [{mu_j.min():g}, {mu_j.max():g}], "
    f"sigma_J [{sd_j.min():g}, {sd_j.max():g}]")
say(f"uncompensated jump contribution to log-drift lambda*mu_J (per year): {fmt(JUMP_INTENSITY * mu_j, 3)}")

# --- jumps per step ---------------------------------------------------------------------------
say("\n[jumps per hourly step, code]")
lam_dt = JUMP_INTENSITY * DT_HOUR
p_any = 1 - np.exp(-lam_dt)
p_two = 1 - np.exp(-lam_dt) * (1 + lam_dt)
say(f"lambda (per year) {fmt(JUMP_INTENSITY, 0)}")
say(f"P(at least one jump in a step) = 1 - exp(-lambda dt) {fmt(p_any, 6)}")
say(f"P(two or more jumps in a step), dropped by the code (one jump drawn) {fmt(p_two, 9)}")

OUT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
