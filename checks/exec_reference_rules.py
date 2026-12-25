#!/usr/bin/env python
"""The execution study's reference rules through its own episode path (docs/exec-study-plan.md, step 2; the
freeze needs it, docs/exec-study-protocol.md, section 12, item 4). NOT A RESULT: fixed rules only, on the
design stream, no learned policy.

    cd experiments/xl && uv run python ../../checks/exec_reference_rules.py > ../../checks/exec_reference_rules.out
    ... --quick        # 64 episodes; skips the comparison with the committed numbers

`tools/exec_sizing.py` ran the rules in the default market at a gross cap of 2 and added the surcharge
afterwards. Here `xl.exec_env` books it during the episode. On the same 2,048 episodes of `design_b`:

1. pooled IS of every rule, at caps 2 and 100, against the committed exec_sizing.json;
2. buys and sells apart: the IS booked in the episode against the same episode without a surcharge plus
   kappa x (share of arrival notional executed in expensive hours), computed here from the fills;
3. caps 2 and 100: every per-parent number equal bit for bit, no episode bound by either.

Tolerance 1e-3 bp, float64 sums and denominators. Exits with 1 if a check fails. The episodes are split over
processes; the split does not enter the numbers.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
XL = REPO / "experiments" / "xl"
sys.path.insert(0, str(XL))

TOL = 1e-3  # bp
FIRST, N_EPS, CHUNK = 256, 2048, 64  # design_b as the sizing measured on it
CAPS = (2.0, 100.0)
RULES = ("passive_first", "twap", "two_level", "memoryless", "state")
# the negative control differs from the positive one in the signal only, so only for rules that read it
CELLS = [(r, e) for r in RULES for e in ("positive", "negative", "default")
         if e != "negative" or r in ("two_level", "memoryless")]
KEEP = ("q", "B", "S", "cost", "timing", "settled", "mkt_filled", "pas_filled")


def work(blocks: list[int]) -> list[dict]:
    """Per block: {"rule/env": per-parent arrays [cap, episode, ...]}; in the control environments also the
    run without a surcharge."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from xl import campaign as C, exec_env as X, mtask as T  # noqa: PLC0415
    from xl.backend import SimBackend  # noqa: PLC0415
    from xl.exec_streams import ExecDataSet  # noqa: PLC0415
    from xl.market import Need, env_params  # noqa: PLC0415

    rc = T.task_rc(n_envs=CHUNK)
    pe, be, H = env_params(rc), SimBackend(rc), rc.horizon
    ds = ExecDataSet("design_b", "design_b", None, "design", N_EPS, CHUNK, first=FIRST)

    def shares(st, z, D):
        """Units executed in expensive hours [K, N], from the fills, by leg."""
        K = D.shape[0]
        return ((jnp.abs(st.mkt) + jnp.abs(st.pas)).sum(1) * z[:, None]).reshape(K, H // K, -1).sum(1)

    def one(e, cap):
        p = T.task_params(pe, cap)
        res = {}
        for r, name in CELLS:
            env = X.ENVS[name]
            o = X.observe(env, e.key, H)
            out = X.run_reference(r, env, e, be, p)
            d = {f: getattr(out.parents, f) for f in KEEP}
            d.update(flag=out.bad | out.px_bad | out.gross_bound, max_gross=out.max_gross)
            if env.control:
                off = T.run_episode(X.reference(r), e, jax.random.PRNGKey(0), be, p,
                                    signal=X.rule_signal(r, o))[0]
                K = off.parents.deadline.shape[0]
                zz = o.z.reshape(K, H // K)[jnp.arange(K), off.parents.deadline.astype(jnp.int32) - 1]
                x = shares(off.steps, o.z, off.parents.deadline) + jnp.abs(off.parents.settled) * zz[:, None]
                d.update(state=out.parents.state, S_off=off.parents.S, x=x)
            res[f"{r}/{name}"] = d
        return res

    f = jax.jit(jax.vmap(jax.vmap(one, (0, None)), (None, 0)))
    return [jax.tree_util.tree_map(np.asarray, f(C.market(rc, pe, *ds.block(b), Need()),
                                                 jnp.asarray(CAPS, jnp.float32))) for b in blocks]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=min(32, max(1, (os.cpu_count() or 1) // 3)))
    a = ap.parse_args()
    import numpy as np  # noqa: PLC0415
    from xl.exec_env import KAPPA, SIZING  # noqa: PLC0415

    blocks = list(range(1 if a.quick else N_EPS // CHUNK))
    w = min(a.workers, len(blocks))
    with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(work, [blocks[i::w] for i in range(w)]))
    by_block = {b: r for i in range(w) for b, r in zip(blocks[i::w], parts[i])}
    R = {c: {f: np.concatenate([by_block[b][c][f] for b in blocks], 1) for f in by_block[0][c]}
         for c in by_block[0]}  # [cap, episode, ...]

    fails = []

    def check(ok, what):
        if not ok:
            fails.append(what)

    def bp(c, f, i, m=None):
        r = R[c]
        q, B = r["q"][i].astype(np.float64), r["B"][i].astype(np.float64)
        m = (q != 0) if m is None else m(q)
        v = r[f][i].astype(np.float64) * (B if f == "x" else 1.0)
        return 1e4 * v[m].sum() / (np.abs(q) * B)[m].sum()

    d = json.loads(SIZING.read_text())
    pf = d["table"]["passive_first"]
    pf_ctl = pf["is_bp"] + KAPPA * pf["expensive_share"]
    want = {}
    for r in ("passive_first", "twap"):
        t = d["table"][r]
        want[f"{r}/default"] = t["is_bp"]
        want[f"{r}/positive"] = t["is_bp"] + KAPPA * t["expensive_share"]
    for r, name in (("two_level", "belief"), ("memoryless", "last"), ("state", "state")):
        want[f"{r}/positive"] = d["chosen"][name]["is_pos"]
        want[f"{r}/negative"] = pf_ctl - d["chosen"][name]["gain_neg"]

    n = len(blocks) * CHUNK
    print("EXECUTION STUDY, reference rules through xl.exec_env. NOT A RESULT: fixed rules, no learned policy")
    print(f"design_b, {n} episodes from {FIRST}; surcharge {KAPPA:.0f} bp; tolerance {TOL} bp"
          + ("; QUICK, not compared with the committed numbers" if a.quick else ""))
    print("\n1. Pooled IS, bp, at caps 2 and 100, against tools/exec_sizing.json")
    for r, e in CELLS:
        c = f"{r}/{e}"
        v = [bp(c, "S", i) for i in range(2)]
        ref = None if a.quick else want.get(c)
        s = "not in the committed file" if ref is None else \
            f"committed {ref:8.4f}  largest difference {max(abs(x - ref) for x in v):.1e}"
        print(f"  {r:14s}{e:9s} {v[0]:8.4f} {v[1]:8.4f}  {s}")
        check(ref is None or max(abs(x - ref) for x in v) <= TOL, f"{c}: IS differs from the committed one")

    print("\n2. Buys and sells apart, bp (cap 100): booked in the episode, and added afterwards from the fills")
    for r, e in CELLS:
        if e == "default":
            continue
        c, s = f"{r}/{e}", []
        for side, m in (("buys", lambda q: q > 0), ("sells", lambda q: q < 0)):
            for i in range(2):
                on = bp(c, "S", i, m)
                after = bp(c, "S_off", i, m) + 1e-4 * KAPPA * bp(c, "x", i, m)
                check(abs(on - after) <= TOL, f"{c}: {side}, cap {CAPS[i]:.0f}, booked and added differ")
            s.append(f"{side} {on:8.4f} {after:8.4f} (surcharge {bp(c, 'state', 1, m):7.4f})")
        print(f"  {r:14s}{e:9s} " + "   ".join(s))

    print("\n3. The cap")
    diff = [f"{c}.{f}" for c in R for f in R[c] if not np.array_equal(R[c][f][0], R[c][f][1])]
    flags = sum(int(R[c]["flag"].sum()) for c in R)
    print(f"  per-parent numbers that differ between caps 2 and 100: {len(diff)}; episodes flagged (non-finite, "
          f"price, cap): {flags}; largest gross / value {max(float(R[c]['max_gross'].max()) for c in R):.2f}")
    check(not diff, f"caps 2 and 100 differ: {diff[:5]}")
    check(flags == 0, "flagged episodes")
    print("\n" + ("ALL CHECKS PASS" if not fails else "FAILED:\n  " + "\n  ".join(fails)))
    return int(bool(fails))


if __name__ == "__main__":
    sys.exit(main())
