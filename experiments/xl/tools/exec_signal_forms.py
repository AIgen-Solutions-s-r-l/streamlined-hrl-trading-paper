#!/usr/bin/env python
"""Execution study: which form of slow signal needs memory? Two forms that were tried and not adopted.

    cd experiments/xl && uv run python tools/exec_signal_forms.py    # CPU, about 2 minutes, writes the .txt

A small model without market, impact or caps: an order with a deadline of 2, 6, 12 or 24 hours pays 1 for the
share executed in an expensive hour. The state is a two-state Markov chain, observed at the start of each hour
    level:   y = z + sigma e                      (z = 1: expensive)
    switch:  y = (change of the state) + sigma e  (+1 to expensive, -1 to cheap, 0 otherwise; at hour 0 the state)
Rules: send 1 / min(hours left, g) of the remainder when the score is below a threshold, nothing otherwise; the
deadline hour sends all. Best threshold and g on the same draws. Scores: the current y only (memoryless), the
exact filter, the state. Gain: the mean state minus the share executed in expensive hours. The form adopted
(a cycle of unknown phase) is in exec_sizing.py and exec_design.py, part 2.
"""
from pathlib import Path

import numpy as np

H, N = 168, 4000


def cost(z, score, th, g):
    tot = 0.0
    for D in (2, 6, 12, 24):
        for d in range(7):
            rem = np.ones(len(z))
            for i in range(D):
                t, left = 24 * d + i, D - i
                x = rem * (np.where(score[:, t] > th, 0.0, 1 / min(left, g)) if left > 1 else 1.0)
                tot += (x * z[:, t]).mean() / 28
                rem = rem - x
    return tot


def one(form, bad, good, sigma, rng):
    """Mean holding times `bad` and `good` hours. Returns the gains (memoryless, filter, state)."""
    eb, eg = 1 / bad, 1 / good
    pi = eg / (eg + eb)
    z = np.zeros((N, H), int)
    z[:, 0] = rng.random(N) < pi
    for t in range(1, H):
        z[:, t] = np.where(rng.random(N) < np.where(z[:, t - 1] == 1, eb, eg), 1 - z[:, t - 1], z[:, t - 1])
    mean = z.astype(float) if form == "level" else np.concatenate([2.0 * z[:, :1] - 1, np.diff(z, axis=1)], 1)
    y = mean + sigma * rng.standard_normal(z.shape)

    def lik(x, m):
        return np.exp(-0.5 * ((x - m) / sigma) ** 2)
    b, p = np.zeros((N, H)), np.full(N, pi)
    for t in range(H):
        Y = y[:, t]
        if form == "level":
            q = p if t == 0 else p * (1 - eb) + (1 - p) * eg
            u, v = q * lik(Y, 1), (1 - q) * lik(Y, 0)
        elif t == 0:
            u, v = pi * lik(Y, 1), (1 - pi) * lik(Y, -1)
        else:
            u = p * (1 - eb) * lik(Y, 0) + (1 - p) * eg * lik(Y, 1)
            v = (1 - p) * (1 - eg) * lik(Y, 0) + p * eb * lik(Y, -1)
        p = u / (u + v)
        b[:, t] = p
    ys = np.quantile(y, (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
    out = [min(cost(z, s, th, g) for th in ths for g in (1, 2, 4))
           for s, ths in ((y, ys), (b, np.arange(0.1, 0.95, 0.05)), (z, (0.5,)))]
    return [z.mean() - c for c in out]


def main():
    rng = np.random.default_rng(20261224)
    lines = ["form    bad h  good h  sigma   memoryless  filter  state   memoryless / filter"]
    for form, grid, sig in (("level", ((8, 8), (12, 12), (8, 16), (24, 24)), (1.0, 2.0, 3.0)),
                            ("switch", ((8, 8), (16, 16), (24, 24), (48, 48)), (0.25, 0.5))):
        for bad, good in grid:
            for s in sig:
                m, f, st = one(form, bad, good, s, rng)
                lines.append(f"{form:7s} {bad:4d} {good:6d}   {s:5.2f}   {m:9.3f} {f:8.3f} {st:6.3f}   {m / f:9.2f}")
                print(lines[-1], flush=True)
    Path(__file__).with_suffix(".txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
