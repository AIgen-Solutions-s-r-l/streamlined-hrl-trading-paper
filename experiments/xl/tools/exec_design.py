#!/usr/bin/env python
"""Execution study (docs/exec-study-protocol.md): capacities, the memoryless bound, power and budget.

    cd experiments/xl && uv run python tools/exec_design.py      # CPU, writes tools/exec_design.txt

Reads committed records only: tools/exec_sizing.json (fixed rules, design stream), and from the closed
search results/hrl-search/ledger.jsonl (billed cost) and checks/hrl_search_results.out (the per-seed D
that docs/hrl-search-results.md reports as SDs; used for variances, never for a mean). Nothing is trained.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from xl import marms as MA  # noqa: E402

MRE, ALPHA, N_SEEDS = 3.73, 0.05, 20
NEG_MARGIN = MRE / 2
PERIOD, SIGMA, KAPPA = 16, 2.0, 80.0
CAP, USD_H = 150.0, 0.89
FACTOR, MAX_RES = 1.25, 25.0
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


# ------------------------------------------------------------------ 1. capacities
def capacities():
    cfg, n = MA.ArmsCfg(), 20
    d = MA.obs_dims(cfg, n)
    P = lambda din, dout, h: MA.count(lambda k: MA.net_init(k, "gru", din, dout, h))  # noqa: E731
    LO = d["lo"] + n + 1  # the study gives H's slice level the asset's one-hot and the signal, as F has
    up, lo = P(d["up0"] + 1, n, 64), P(LO, 2, 64)
    H = up + lo
    f = lambda extra: min(((h, P(d["f_step"] + d["f_hourly"] + extra, 2, h)) for h in range(40, 120)),  # noqa: E731
                          key=lambda x: abs(x[1] - H))
    rows = [("H", up + lo, "1 hourly evaluation (64 units) + 12 x 20 slice evaluations (64 units)"),
            ("F", f(1)[1], f"12 x 20 slice evaluations ({f(1)[0]} units)"),
            ("H-fixed", up, "1 hourly evaluation (64 units); slices follow passive-first's rule"),
            ("H-free", up + lo, "as H (no pace offsets)"),
            ("F-belief", f(2)[1], f"12 x 20 slice evaluations ({f(2)[0]} units)")]
    say("1. PARAMETERS with the study's signal added to the hourly inputs (one number; F-belief two)")
    say(f"   inputs: upper level {d['up0'] + 1}, slice level {LO}, F {d['f_step'] + d['f_hourly'] + 1}")
    # GRU actor-critic: the multiply-accumulates of one evaluation are about its parameters. F's embedding of
    # the hourly inputs is computed once per hour (marms.policy_f), the rest at each of the 240 slice evaluations
    lo_n, up_n = lo, up

    def flat(p, h, extra):
        g = (d["f_hourly"] + extra) * h
        return 240 * (p - g) + g
    for name, p, what in rows:
        mac = {"H": up_n + 240 * lo_n, "F": flat(p, f(1)[0], 1), "H-fixed": up_n, "H-free": up_n + 240 * lo_n, "F-belief": flat(p, f(2)[0], 2)}[name]
        say(f"   {name:9s} {p:7d} parameters ({p / H - 1:+.1%} of H)   {what}; about {mac / 1e6:.2f}M "
            "multiply-accumulates per simulated hour (forward)")


# ------------------------------------------------------------------ 2. what memory is worth, without impact
def Phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def memoryless(D, sigma):
    """Least expected share of an order executed in expensive hours by ANY rule 'send all when the current
    signal is below a threshold that may depend on the deadline and on the hours left': exact over the
    PERIOD phases, thresholds by coordinate descent from several starts. No impact, no cap: waiting is free."""
    z = np.array([[((t + p) % PERIOD) < PERIOD // 2 for t in range(D)] for p in range(PERIOD)], float)
    grid = np.linspace(-6, 6, 121) * sigma

    def cost(th):
        go = Phi((th[None] - (z - 0.5)) / sigma)
        go[:, -1] = 1.0
        alive = np.cumprod(np.concatenate([np.ones((PERIOD, 1)), 1 - go[:, :-1]], 1), 1)
        return float((alive * go * z).sum(1).mean())
    best = 1.0
    for start in (-2.0, -1.0, 0.0):
        th = np.full(D, start * sigma)
        for _ in range(8):
            old = cost(th)
            for i in range(D - 1):
                c = []
                for g in grid:
                    t2 = th.copy()
                    t2[i] = g
                    c.append(cost(t2))
                th[i] = grid[int(np.argmin(c))]
            if old - cost(th) < 1e-6:
                break
        best = min(best, cost(th))
    return best


def filtered(D, sigma, n=4000, seed=0):
    """The same share for the threshold rule on the exact belief (Monte Carlo over whole weeks; the best
    single threshold), and for the rule that knows the state."""
    rng = np.random.default_rng(seed)
    H = 168
    zs = np.array([[((t + p) % PERIOD) < PERIOD // 2 for t in range(H)] for p in range(PERIOD)], float)
    z = zs[rng.integers(PERIOD, size=n)]
    y = z - 0.5 + sigma * rng.standard_normal(z.shape)
    b = np.zeros_like(y)
    ll = np.zeros((n, PERIOD))
    for t in range(H):
        ll += y[:, t:t + 1] * (zs[:, t] - 0.5) / sigma ** 2
        w = np.exp(ll - ll.max(1, keepdims=True))
        b[:, t] = (w * zs[:, t]).sum(1) / w.sum(1)

    def cost(s, th):
        tot = 0.0
        for k in range(7):
            rem = np.ones(n)
            for i in range(D):
                go = rem * ((s[:, 24 * k + i] <= th) | (i == D - 1))
                tot += (go * z[:, 24 * k + i]).mean() / 7
                rem = rem - go
        return tot
    return min(cost(b, th) for th in np.arange(0.1, 0.9, 0.05)), cost(z, 0.5)


def memory():
    say()
    say("2. WHAT MEMORY IS WORTH (no impact, no cap): share of an order executed in expensive hours; 0.5 for a rule")
    say("   that ignores the signal. Memoryless: the best thresholds found, free in the deadline and the hours left")
    g = np.zeros(3)
    for D in (2, 6, 12, 24):
        m = memoryless(D, SIGMA)
        b, s = filtered(D, SIGMA)
        g += (np.array([m, b, s]) - 0.5) / -4
        say(f"   D = {D:2d} h   memoryless {m:.3f}   belief {b:.3f}   true state {s:.3f}")
    say(f"   gain over 0.5, mean of the deadlines: memoryless {g[0]:.3f}, belief {g[1]:.3f}, state {g[2]:.3f}; "
        f"memoryless / belief = {g[0] / g[1]:.2f}")
    say(f"   at kappa {KAPPA:.0f}: memoryless {KAPPA * g[0]:.1f} bp, belief {KAPPA * g[1]:.1f} bp")


# ------------------------------------------------------------------ 3. power
def search_sds():
    """{cycle: (n, SD of D)}, final checkpoints (01: selected, the only ones it has), as reported."""
    txt = (REPO / "checks/hrl_search_results.out").read_text()
    out = {}
    for m in re.finditer(r"^\| `mandate-sim-(\d\d)`(.*?)\|.*\|$", txt, re.M):
        cells = [c.strip() for c in m.group(0).strip("|").split("|")]
        sd = [re.search(r"\(([\d.]+)\)", c) for c in cells[-2:]]
        if len(cells) == 9 and any(sd):
            out[m.group(1)] = (4 if "n = 4" in cells[0] else 5, float((sd[0] or sd[1]).group(1)))
    assert sorted(out) == [f"{i:02d}" for i in range(1, 11)], sorted(out)
    return out


def sim(sd, mu, n, test, rng, reps=40000):
    """Power by simulation of normal seed-level differences. `test(mean, se, n)` -> bool array."""
    x = rng.normal(mu, sd, (reps, n))
    return float(test(x.mean(1), x.std(1, ddof=1) / math.sqrt(n)).mean())


def tq(p, df):
    from scipy import stats  # a dependency of optax/jax's environment
    return float(stats.t.ppf(p, df))


def power(sz):
    say()
    say("3. POWER (normal seed-level differences, simulated; n = seeds)")
    D = search_sds()
    say("   SD of D over training seeds in the closed search, on ONE common evaluation set (final checkpoints; 01")
    say("   selected), and its one-sided 80 % upper bound:")
    from scipy import stats
    ub = {}
    for c, (m, s) in D.items():
        ub[c] = s * math.sqrt((m - 1) / stats.chi2.ppf(0.2, m - 1))
        say(f"     cycle {c}: n {m}  SD {s:.2f}  upper {ub[c]:.2f}")
    two = ("01", "02", "03", "04", "05", "06", "07")  # default two-level arms, default inputs, passive on
    seed_sd = max(ub[k] for k in two)
    path = max(sz["path_sd_mean4_minus_belief"]["sd_per_set"], sz["path_sd_last_minus_belief"]["sd_per_set"])
    tot = math.hypot(seed_sd, path)
    say(f"   largest upper bound among the two-level cycles 01-07: {seed_sd:.2f} bp; path part (two different competent")
    say(f"   rules, one fresh set of 256 episodes per seed, exec_sizing): {path:.2f}; planning SD {tot:.2f} bp")
    say("   The search never trained an arm on the positive control. Nothing above bounds the SD there, where a seed")
    say("   may find the signal or miss it. So the table gives power against the SD, and the largest SD that keeps 0.80.")
    rng = np.random.default_rng(20261224)

    def sup(a):
        return lambda n: (lambda m, se: np.abs(m) / se > tq(1 - a / 2, n - 1))

    def tost(margin, a):
        return lambda n: (lambda m, se: (np.abs(m) + tq(1 - a, n - 1) * se) < margin)
    G = sz["chosen"]["belief"]["gain_pos"]
    rows = [("primary: D = MRE, two-sided, alpha/4", MRE, sup(ALPHA / 4)),
            ("primary: D = MRE, two-sided, alpha", MRE, sup(ALPHA)),
            (f"no relevant difference: TOST +-{MRE:.2f}, D = 0, alpha/4", 0.0, tost(MRE, ALPHA / 4)),
            (f"negative control: TOST +-{NEG_MARGIN:.3f}, D = 0, alpha/4", 0.0, tost(NEG_MARGIN, ALPHA / 4)),
            (f"negative control: TOST +-{NEG_MARGIN:.3f}, D = 0.5, alpha/4", 0.5, tost(NEG_MARGIN, ALPHA / 4)),
            (f"assay: true gain 75 % of the rule's {G:.1f}, bar 50 %, alpha/2 one-sided", 0.25 * G,
             lambda n: (lambda m, se: m / se > tq(1 - ALPHA / 2, n - 1)))]
    say(f"   alpha/4 is the first step of the family of six (protocol, Section 7)")
    sds = (1.0, 1.5, 2.0, round(tot, 2), 4.0, 5.0, 6.0)
    say("   " + " " * 68 + "".join(f"SD {s:4.2f}  " for s in sds) + "largest SD for 0.80")
    for n in (12, 16, 20, 30):
        for lab, mu, t in rows:
            p = [sim(s, mu, n, t(n), rng) for s in sds]
            lo, hi = 0.05, 20.0
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if sim(mid, mu, n, t(n), rng, 10000) >= 0.8 else (lo, mid)
            say(f"   n {n:2d}  {lab:62s}" + "".join(f"{x:7.2f}  " for x in p) + f"{lo:6.2f}")


def size():
    """Size of the two-sided t-test, n = 20, when a share p of the seeds differs by a jump of 10 bp from the
    rest (one arm misses the signal there) and the mean is exactly 0; the rest has SD 1."""
    rng, n = np.random.default_rng(1), N_SEEDS
    say()
    say("   Size of the two-sided t-test at a true mean of 0 when seeds are a mixture (share p shifted by 10 bp, SD 1):")
    for p in (0.05, 0.1, 0.2, 0.5):
        x = 10.0 * (rng.random((40000, n)) < p) - 10.0 * p + rng.standard_normal((40000, n))
        t = np.abs(x.mean(1)) / (x.std(1, ddof=1) / math.sqrt(n))
        say(f"     p {p:.2f}: SD {math.sqrt(1 + 100 * p * (1 - p)):.1f}, rejects {np.mean(t > tq(1 - ALPHA / 8, n - 1)):.3f} at "
            f"level 0.0125, {np.mean(t > tq(1 - ALPHA / 2, n - 1)):.3f} at 0.05")


# ------------------------------------------------------------------ 4. budget
def budget():
    rows = [json.loads(x) for x in (REPO / "results/hrl-search/ledger.jsonl").read_text().splitlines()]
    like = [r for r in rows if r.get("cycle") in {f"mandate-sim-{k}" for k in ("02", "03", "05", "06")}
            and r["status"] != "running"]  # every closed run of these cycles
    txt = (REPO / "checks/hrl_search_results.out").read_text()
    assert len(like) == 4 and all(re.search(rf"^cycle {k}: .*fits 16,", txt, re.M) for k in ("02", "03", "05", "06"))
    fits = 16 * len(like)
    gph, usd = sum(r["gpu_hours"] for r in like) / fits, sum(r["usd"] for r in like) / fits
    say()
    say("4. BUDGET. Rate: the search's cycles 02, 03, 05, 06 (16 fits of 10M simulated hours each, validation,")
    say(f"   evaluation, controls, setup and rejected pods included): {gph:.3f} GPU-h and {usd:.3f} USD per fit")
    pts, ts, n = 9, 2, N_SEEDS
    plan = [("E1 tuning, positive control", "H, F, H-fixed, F-belief", 4 * pts * ts),
            ("E2 tuning, default market", "H, F", 2 * pts * ts),
            ("C1 confirmation, positive control", "H, F", 2 * n),
            ("C2 confirmation, negative control", "H, F", 2 * n),
            ("C3 confirmation, default market", "H, F", 2 * n),
            ("C4 attribution, positive control", "H-fixed, F-belief, H-free (10 seeds)", 3 * 10)]
    tot = 0
    say("   | Cycle | Arms | Fits | GPU-h | USD |")
    say("   |---|---|---:|---:|---:|")
    for a, b, k in plan:
        tot += k
        say(f"   | {a} | {b} | {k} | {k * gph:.1f} | {k * usd:.1f} |")
    say(f"   | E0 GPU smoke, rates, one resumed pod | all | - | {4 / USD_H:.1f} | 4.0 |")
    say(f"   | subtotal | | {tot} | {tot * gph + 4 / USD_H:.1f} | {tot * usd + 4:.1f} |")
    s = tot * usd + 4
    say(f"   | reserve for failed pods and rate error | | - | {(CAP - s) / USD_H:.1f} | {CAP - s:.1f} |")
    say(f"   | cap | | | {CAP / USD_H:.1f} | {CAP:.1f} |")
    say(f"   the reserve is {(CAP - s) / s:.0%} of the subtotal: the cap holds if a fit costs up to "
        f"{(CAP - 4) / tot:.3f} USD, {(CAP - 4) / tot / usd - 1:+.0%} of the measured rate")
    say(f"   cuts, in this order: C4 with the tuning of H-fixed and F-belief (-{(30 + 36) * usd:.1f}); C3 with E2 "
        f"(-{(40 + 36) * usd:.1f})")
    say()
    say(f"   Jobs in order; a reservation is {FACTOR} x its estimate, at most {MAX_RES:.0f} USD. Peak = billed + reservation,")
    say("   with every job billed at its estimate, and with every job billed at its whole reservation")
    say("   | Job | Fits | Estimate | Reservation | Peak, as planned | Peak, all at the reservation |")
    say("   |---|---:|---:|---:|---:|---:|")
    b1 = b2 = 0.0
    for j, k in (("E0", None), ("E1a H, F positive", 36), ("E2 H, F default", 36), ("E1b H-fixed, F-belief", 36),
                 ("C1", 40), ("C2", 40), ("C3", 40), ("C4", 30)):
        e = 4.0 if k is None else k * usd
        res = FACTOR * e
        assert res <= MAX_RES, (j, res)
        say(f"   | {j} | {k or '-'} | {e:.1f} | {res:.1f} | {b1 + res:.1f} | {b2 + res:.1f} |")
        b1, b2 = b1 + e, b2 + res


def main():
    sz = json.loads((HERE / "exec_sizing.json").read_text())
    if (sz["sigma"], sz["kappa"], sz["period_h"]) != (SIGMA, KAPPA, PERIOD):
        raise SystemExit("exec_sizing.json was made for another environment")
    say("EXECUTION STUDY: design numbers. Nothing trained; no outcome of a learned arm of this study exists.")
    say()
    capacities()
    memory()
    power(sz)
    size()
    budget()
    (HERE / "exec_design.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    main()
