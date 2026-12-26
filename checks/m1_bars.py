"""Bars of the M1 simulator on the frozen test paths under both conventions (protocol A9).

Usage (CPU, locked environment of experiments/m1, from that directory):
    uv run python ../../checks/m1_bars.py          # writes checks/m1_bars.out

The external review of 2026-12-24 (R1) found that in the four transformed scenarios the open lies
outside [low, high]. This script regenerates the frozen test split's paths (5,120 paths, campaign
key, chunks of TEST_CHUNK) with bars = "v1" (the three campaigns) and "consistent" (the replication
of A9) and measures, on the 720 decision bars of each path:
  - the share of bars whose open or close lies outside [low, high], and the mean of log(high/low);
  - which of the 50 features differ between the conventions (exact comparison);
  - the largest error of "high and low are a function of the bar's return alone". With r the
    simple return of the bar and a = |r|:
        v1          log(H/C) = log(1 + a/2)                      log(C/L) = -log(1 - a/2)
        consistent  log(H/C) = -log(1 + r) if r < 0, else v1's   log(C/L) = log(1 + r) if r > 0,
                                                                 else v1's
It also gives the share of bars whose next open differs from their close, the reference price of an order, by more than one part
per million (second review of 2026-12-26, N5). The rescaled scenarios set the two equal by construction.
It generates market paths only: no policy, learned or not, is run and no return is evaluated.
Shares and errors are printed to the digits that do not depend on the CPU's float32 rounding; the
raw count of bars outside the range, which can move by a few bars, goes to stderr only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "m1"))

import jax  # noqa: E402
import numpy as np  # noqa: E402

import run_campaign as RC  # noqa: E402
from m1.features import compute_features  # noqa: E402

M = RC.M
CONVENTIONS = ("v1", "consistent")


def main() -> None:
    sc, _ = RC.build("full", {})
    n_bars, env = M.n_bars(sc.env), sc.env
    ids = RC.layout(sc.test_paths_per_scenario)
    test_key = M.split_key(jax.random.PRNGKey(RC.CAMPAIGN_SEED), "test")
    dec = slice(env.warmup, env.warmup + env.horizon)
    gen = {}
    for bars in CONVENTIONS:
        s = RC.build("full", {"bars": bars})[1]
        gen[bars] = jax.jit(lambda k, i, s=s: M.simulate_scenarios(k, s.sim, s.scen, i, n_bars))
    feats = jax.jit(jax.vmap(compute_features))

    names = [s.name for s in RC.SCENARIOS]
    acc = {(n, b): dict(open=0, close=0, bars=0, gap=0, hl=0.0, err=0.0) for n in names
           for b in CONVENTIONS}
    differ = {n: np.zeros(50, bool) for n in names}
    same = True
    for a, b in RC._chunks(len(ids), RC.TEST_CHUNK):  # a chunk holds one scenario
        chunk = np.asarray(ids[a:b])
        assert (chunk == chunk[0]).all()
        name, f, p = names[chunk[0]], {}, {}
        for bars in CONVENTIONS:
            p[bars] = q = gen[bars](jax.random.fold_in(test_key, a), ids[a:b])
            f[bars] = np.asarray(feats(q.close, q.high, q.low, q.volume))[:, dec]
            O, H, L, C = (np.asarray(x)[:, dec] for x in (q.open, q.high, q.low, q.close))
            d = acc[name, bars]
            d["open"] += int(((O < L) | (O > H)).sum())
            d["close"] += int(((C < L) | (C > H)).sum())
            d["bars"] += O.size
            after = np.asarray(q.open, np.float64)[:, env.warmup + 1: env.warmup + env.horizon + 1]
            d["gap"] += int((np.abs(after / C.astype(np.float64) - 1.0) > 1e-6).sum())
            H, L, C = (x.astype(np.float64) for x in (H, L, C))
            d["hl"] += float(np.log(H / L).sum())
            prev = np.asarray(q.close, np.float64)[:, env.warmup - 1: env.warmup + env.horizon - 1]
            r = C / prev - 1.0
            up, dn = np.log1p(np.abs(r) / 2), -np.log1p(-np.abs(r) / 2)
            if bars == "consistent":
                up, dn = np.where(r < 0, -np.log1p(r), up), np.where(r > 0, np.log1p(r), dn)
            d["err"] = max(d["err"], np.abs(np.log(H / C) - up).max(),
                           np.abs(np.log(C / L) - dn).max())
        same &= all(np.array_equal(getattr(p["v1"], k), getattr(p["consistent"], k))
                    for k in ("open", "close", "volume", "regime"))
        differ[name] |= (f["v1"] != f["consistent"]).any((0, 1))

    out = ["M1 bars on the frozen test paths (checks/m1_bars.py; protocol amendment A9)",
           f"paths {len(ids)}, decision bars per path {env.horizon}, bars per scenario "
           f"{acc['base', 'v1']['bars']}", "",
           "scenario   bars        open outside  close outside  mean log(H/L)  max error of "
           "'H, L are a function of r'"]
    for n in names:
        for b in CONVENTIONS:
            d = acc[n, b]
            err = "not a function of r" if n == "base" else f"{d['err']:.0e}"
            out.append(f"{n:9s}  {b:10s}  {100 * d['open'] / d['bars']:11.3f}%  "
                       f"{100 * d['close'] / d['bars']:12.3f}%  {d['hl'] / d['bars']:13.6f}  {err}")
    out += ["", "features (index, 0-49) that differ between the conventions"]
    out += [f"{n:9s}  {np.flatnonzero(differ[n]).tolist()}" for n in names]
    out += ["", "bars whose next open differs from their close by more than 1e-6 (both conventions)"]
    for n in names:
        assert acc[n, "v1"]["gap"] == acc[n, "consistent"]["gap"]
        out.append(f"{n:9s}  {100 * acc[n, 'v1']['gap'] / acc[n, 'v1']['bars']:7.2f}%")
    out += ["", f"open, close, volume and regime identical between the conventions: {same}"]
    text = "\n".join(out) + "\n"
    print(text, end="")
    (ROOT / "checks" / "m1_bars.out").write_text(text)
    for b in CONVENTIONS:
        t = [acc[n, b] for n in names[1:]]
        print(f"transformed scenarios, {b}: open outside in {sum(d['open'] for d in t):,} of "
              f"{sum(d['bars'] for d in t):,} decision bars", file=sys.stderr)


if __name__ == "__main__":
    main()
