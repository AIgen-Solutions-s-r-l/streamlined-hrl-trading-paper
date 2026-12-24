"""Numerical checks for review item M6: theoretical guarantees.

Run:  uv run --with numpy --with scipy python checks/m6_theory.py
Writes its printed results to checks/m6_theory.out (next to this file).

No experiment of the paper is rerun. The checks illustrate statements made in v2:

A. Parameter count of the encoder stated in v1 section 9.3 (2-layer LSTM, d = 50, h = 64),
   to compare with "P approx 35,000" in the text after v1 eq. (46).
B. Discounting bounds the return but does not make an optimizer converge (v1 eq. (9)):
   gradient ascent on a discounted objective whose value is bounded, with a constant step
   that is too large, diverges.
C. Bellman equations of v1 Appendix (eq. (51), (54)-(55)) on a small random finite MDP:
   C1 the semi-MDP recursion for an option of fixed duration tau holds with the reward sum
      over t = 0..tau-1, not t = 0..tau (v1 eq. (51));
   C2 V^pi (fixed policy) does not satisfy the equation with a max over actions; V* does
      (v1 eq. (54)-(55) write V^pi with a max);
   C3 the MAXQ form V_parent = V_child + C (Dietterich 2000) fails when the child's value is
      computed with a different reward than the parent's, as with r_EOA != r_SPA in v1;
   C4 (external review of 2026-12-24, R2) the objective over one directive, eq. (12), with random
      duration D = min(tau_eps, T), tau_eps >= 1, is the reward part of the recursion (44): the
      sum has D terms, t = 0..D-1, also for D = 1, for D = T, and from a state that already
      meets the target. The sum to t = D, printed until then, has one term too many. Each value is
      computed from the definition, by enumerating every path of T steps.
D. Plain Adam does not converge in general: the online convex counterexample of
   Reddi, Kale, Kumar (ICLR 2018, Theorem 1), compared with AMSGrad on the same sequence.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)


# ---------------------------------------------------------------------------------------
# A. LSTM parameter count
# ---------------------------------------------------------------------------------------
def lstm_layer_params(d_in: int, h: int, biases: int) -> int:
    """Four gates, each with input weights h*d_in, recurrent weights h*h, and `biases`
    bias vectors of length h (1 in Keras, 2 in PyTorch: b_ih and b_hh)."""
    return 4 * (h * d_in + h * h + biases * h)


D_IN, H, LAYERS = 50, 64, 2
say("A. Parameter count of the ELTRA encoder as specified in v1 section 9.3")
say(f"   d = {D_IN}, h = {H}, layers = {LAYERS}; output heads not specified in v1, not counted")
for name, nb in (("one bias vector per gate (Keras)", 1), ("two bias vectors per gate (PyTorch)", 2)):
    l1 = lstm_layer_params(D_IN, H, nb)
    l2 = lstm_layer_params(H, H, nb)
    say(f"   {name}: layer 1 = {l1}, layer 2 = {l2}, encoder total = {l1 + l2}")
say("   v1 text after eq. (46): P approx 35,000 (less than the encoder alone under either convention)")
say()

# ---------------------------------------------------------------------------------------
# B. Discounting vs optimizer convergence
# ---------------------------------------------------------------------------------------
say("B. Discounting bounds the objective, not the optimizer")
gamma, M = 0.99, 1.0
say(f"   gamma = {gamma}, |r_t| <= M = {M}: |sum_t gamma^t r_t| <= M/(1-gamma) = {M / (1 - gamma):.6g}")
# J(theta) = sum_t gamma^t * r(theta), with r(theta) = -theta^2 (bounded by M on |theta|<=1).
# J(theta) = -theta^2/(1-gamma); grad J = -2 theta/(1-gamma). Gradient ascent with constant
# step alpha: theta <- theta (1 - 2 alpha/(1-gamma)), divergent iff |1 - 2 alpha/(1-gamma)| > 1,
# i.e. alpha > 1 - gamma.
for alpha in (0.5 * (1 - gamma), 1.5 * (1 - gamma)):
    theta = 0.5
    for _ in range(50):
        theta = theta + alpha * (-2.0 * theta / (1 - gamma))
    factor = 1 - 2 * alpha / (1 - gamma)
    say(f"   gradient ascent on J(theta) = -theta^2/(1-gamma), step alpha = {alpha:.4g}: "
        f"contraction factor {factor:+.3f}, |theta_50| = {abs(theta):.3e} (theta_0 = 0.5)")
say("   Same discounted, bounded objective; with the larger step the iterates diverge.")
say()

# ---------------------------------------------------------------------------------------
# C. Bellman equations on a small finite MDP
# ---------------------------------------------------------------------------------------
rng = np.random.default_rng(20261217)
nS, nA, g = 5, 3, 0.9
P = rng.random((nA, nS, nS))
P /= P.sum(axis=2, keepdims=True)              # P[a, s, s']
r_parent = rng.normal(size=(nS, nA))           # reward used by the parent (SPA-like)
r_child = rng.normal(size=(nS, nA))            # a different reward (EOA-like)
pi = rng.random((nS, nA))
pi /= pi.sum(axis=1, keepdims=True)            # fixed stochastic policy


def evaluate(policy: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    P_pi = np.einsum("sa,ast->st", policy, P)
    r_pi = (policy * r).sum(axis=1)
    V = np.linalg.solve(np.eye(nS) - g * P_pi, r_pi)
    return V, P_pi, r_pi


V_pi, P_pi, r_pi = evaluate(pi, r_parent)
say("C. Bellman equations on a random finite MDP "
    f"(|S| = {nS}, |A| = {nA}, gamma = {g}, seed 20261217)")

# C1: option of fixed duration tau following pi; recursion with sum over t < tau vs t <= tau.
tau = 3
Pk = np.eye(nS)
sum_lt, sum_le = np.zeros(nS), np.zeros(nS)
for t in range(tau + 1):
    term = (g ** t) * (Pk @ r_pi)
    if t < tau:
        sum_lt += term
    sum_le += term
    if t < tau:
        Pk = Pk @ P_pi
cont = (g ** tau) * (Pk @ V_pi)
err_lt = np.max(np.abs(sum_lt + cont - V_pi))
err_le = np.max(np.abs(sum_le + cont - V_pi))
say(f"   C1 tau = {tau}: max |RHS - V^pi| with sum t=0..tau-1: {err_lt:.2e}; "
    f"with sum t=0..tau (v1 eq. 51): {err_le:.4f}")

# C2: V^pi vs the max equation; V* by value iteration.
Q_pi = r_parent + g * np.einsum("ast,t->sa", P, V_pi)
err_max_pi = np.max(np.abs(Q_pi.max(axis=1) - V_pi))
err_exp_pi = np.max(np.abs((pi * Q_pi).sum(axis=1) - V_pi))
V_star = np.zeros(nS)
for _ in range(2000):
    V_star = (r_parent + g * np.einsum("ast,t->sa", P, V_star)).max(axis=1)
Q_star = r_parent + g * np.einsum("ast,t->sa", P, V_star)
err_max_star = np.max(np.abs(Q_star.max(axis=1) - V_star))
say(f"   C2 V^pi with expectation over pi: residual {err_exp_pi:.2e}; "
    f"V^pi with max over a (v1 eq. 54-55): residual {err_max_pi:.4f}; "
    f"V* with max: residual {err_max_star:.2e}")
say(f"      V^pi = {np.array2string(V_pi, precision=4)}")
say(f"      V*   = {np.array2string(V_star, precision=4)}")

# C3: MAXQ decomposition with an option = follow pi for tau steps.
# Parent value Q(s, option) = E[sum_{t<tau} g^t r_parent] + C(s), C(s) = E[g^tau V(s_tau)].
# Using the child's own value E[sum_{t<tau} g^t r_child] in place of the first term is wrong
# unless r_child = r_parent.
_, _, r_pi_child = evaluate(pi, r_child)
Pk = np.eye(nS)
R_par, R_chi = np.zeros(nS), np.zeros(nS)
for t in range(tau):
    R_par += (g ** t) * (Pk @ r_pi)
    R_chi += (g ** t) * (Pk @ r_pi_child)
    Pk = Pk @ P_pi
C = (g ** tau) * (Pk @ V_pi)
say(f"   C3 max |R_parent + C - V^pi| = {np.max(np.abs(R_par + C - V_pi)):.2e}; "
    f"max |V_child + C - V^pi| with r_child != r_parent = {np.max(np.abs(R_chi + C - V_pi)):.4f}")

# C4: eq. (12) against eq. (44). A directive runs pi and ends at D = min(tau_eps, T), where
# tau_eps = min{t >= 1 : s_t in goal}. r_pi(s_t) is the expected reward R_{t+1} of the step from t.


def directive(goal: set[int], T: int, extra: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per start state: E[sum_{t=0}^{D-1+extra} g^t R_{t+1}], E[g^D V(s_D)] and E[D]."""
    ret, cont, dur = np.zeros(nS), np.zeros(nS), np.zeros(nS)
    for s0 in range(nS):
        for tail in itertools.product(range(nS), repeat=T):
            path = (s0, *tail)
            prob = float(np.prod([P_pi[path[t], path[t + 1]] for t in range(T)]))
            D = next((t for t in range(1, T + 1) if path[t] in goal), T)
            ret[s0] += prob * sum(g ** t * r_pi[path[t]] for t in range(D + extra))
            cont[s0] += prob * g ** D * V_pi[path[D]]
            dur[s0] += prob * D
    return ret, cont, dur


say("   C4 one directive, eq. (12) as the reward part of the recursion (44): max |RHS - V^pi| over start states")
for label, goal, T_dir in (("D random, target set {0, 3}", {0, 3}, 4), ("D = 1 (deadline T = 1)", {0, 3}, 1),
                           ("D = 1 (target met at the first step)", set(range(nS)), 4),
                           ("D = T (target never met)", set(), 4)):
    ret, cont, dur = directive(goal, T_dir, 0)
    ret_old, _, _ = directive(goal, T_dir, 1)
    say(f"      {label}, T = {T_dir}: E[D] {dur.min():.3f} to {dur.max():.3f}; sum t=0..D-1: "
        f"{np.max(np.abs(ret + cont - V_pi)):.2e}; sum t=0..D (earlier v2 text): "
        f"{np.max(np.abs(ret_old + cont - V_pi)):.4f}")
    assert np.max(np.abs(ret + cont - V_pi)) < 1e-12 < 1e-3 < np.max(np.abs(ret_old + cont - V_pi))
say("      the start states 0 and 3 already meet the target in the first two rows: their directive still lasts one step or more")
say()

# ---------------------------------------------------------------------------------------
# D. Adam vs AMSGrad on the Reddi-Kale-Kumar (2018) Theorem 1 sequence
# ---------------------------------------------------------------------------------------
# Online problem on F = [-1, 1]: f_t(x) = C x if t mod 3 == 1, else -x, with C > 2.
# Over each period of 3 steps the sum is (C - 2) x, minimized at x = -1.
# Theorem 1 setting: beta1 = 0, beta2 = 1/(1 + C^2), step alpha_t = alpha/sqrt(t).
Cc = 3.0
beta1, beta2 = 0.0, 1.0 / (1.0 + Cc ** 2)
alpha = 0.1
T = 300_000


def run(amsgrad: bool) -> tuple[float, float]:
    x, m, v, vhat = 1.0, 0.0, 0.0, 0.0
    loss_sum, opt_sum = 0.0, 0.0
    for t in range(1, T + 1):
        grad = Cc if t % 3 == 1 else -1.0
        loss_sum += grad * x
        opt_sum += grad * (-1.0)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad ** 2
        vhat = max(vhat, v) if amsgrad else v
        x = x - (alpha / np.sqrt(t)) * m / np.sqrt(vhat)
        x = min(1.0, max(-1.0, x))  # projection onto F (one dimension)
    return x, (loss_sum - opt_sum) / T


say("D. Reddi, Kale, Kumar (2018), Theorem 1 sequence: f_t(x) = C x (t mod 3 = 1), -x otherwise,"
    " on [-1, 1]")
say(f"   C = {Cc}, beta1 = {beta1}, beta2 = 1/(1+C^2) = {beta2:.4f}, alpha_t = {alpha}/sqrt(t), "
    f"T = {T}, x_1 = 1; optimum x* = -1")
for name, flag in (("Adam   ", False), ("AMSGrad", True)):
    xT, avg_regret = run(flag)
    say(f"   {name}: x_T = {xT:+.4f}, average regret R_T/T = {avg_regret:.4f}")
say("   Adam stays at the worst point x = +1 (average regret does not vanish);"
    " AMSGrad moves towards x* = -1.")

text = "\n".join(lines) + "\n"
print(text, end="")
(HERE / "m6_theory.out").write_text(text)
