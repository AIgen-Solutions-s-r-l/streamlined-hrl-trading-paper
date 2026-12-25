#!/usr/bin/env python
"""Execution study (docs/exec-study-protocol.md): sizing of the three environments with FIXED RULES.

    cd experiments/xl && uv run python tools/exec_sizing.py          # CPU, writes tools/exec_sizing.{json,txt}
    uv run python tools/exec_sizing.py --quick                       # a smoke run, writes nothing

No learned policy is built, trained or evaluated here. The rules run through the search's own episode
(`xl.mtask.run_episode`: same tape, account, settlement and shortfall) on two design streams of the study's
own key root: rule parameters are chosen on `design_a`, every reported number is measured on `design_b`.

The control environments add ONE thing to the default market: a hidden cost cycle. In an episode the hour
h is expensive (z = 1) when (h + phase) mod PERIOD < PERIOD / 2, with one phase per episode, uniform and
never shown. An expensive hour adds KAPPA bp of arrival notional to every unit traded in it, by market
order, passive order or settlement. The surcharge is booked in the shortfall only, never in the account,
so cash, weights and prices do not reveal it, and it does not change any fill of a fixed rule. Hence
    IS(control) = IS(default) + KAPPA x (share of arrival notional executed in expensive hours),
exactly, and one simulation gives every KAPPA. At the start of hour h every arm sees one number,
    positive control:  y_h = z_h  - 1/2 + SIGMA e_h      negative control:  y_h = z'_h - 1/2 + SIGMA e_h
with z' the cycle of an independent phase: the same law of the input, no information.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xl import mtask as T  # noqa: E402
from xl.backend import SimBackend  # noqa: E402
from xl.market import Need, env_params, make_market  # noqa: E402

EXEC_ROOT = 20261224  # the study's key root (the search: 20261218; M1: 20261217)
STREAMS = {"design_a": 201, "design_b": 202}  # the protocol's table lists the other streams
TAG_PHASE, TAG_DECOY, TAG_NOISE = 0x50484153, 0x4445434F, 0x4E4F4953
PERIOD = 16
MRE = 3.73  # bp, the search's (docs/hrl-search-results.md)
KAPPAS = (60.0, 80.0, 100.0, 120.0)
WINDOWS = (2, 4, 8)
B_FIRST = 256  # design_b's first episodes served the choice of SIGMA and KAPPA (exec_sizing_scan.txt)
SET_EPISODES = 256  # one confirmation set (search, section 5.1)
PARTICIPATION = 0.1  # envs_xl default: the most an order may take of a slice's volume
F32 = jnp.float32


# ---------------------------------------------------------------- the hidden cycle and its signal
def cycle(phase, H):
    return (((jnp.arange(H) + phase) % PERIOD) < PERIOD // 2).astype(F32)


def signal(ep_key, H, sigma, informative: bool):
    """(z [H] the true state, y [H] what every arm sees at the start of each hour)."""
    ph = jax.random.randint(jax.random.fold_in(ep_key, TAG_PHASE), (), 0, PERIOD)
    de = jax.random.randint(jax.random.fold_in(ep_key, TAG_DECOY), (), 0, PERIOD)
    z = cycle(ph, H)
    e = jax.random.normal(jax.random.fold_in(ep_key, TAG_NOISE), (H,))
    return z, (z if informative else cycle(de, H)) - 0.5 + sigma * e


def belief(y, sigma):
    """P(expensive now | y_0..y_h): exact Bayes over the PERIOD phases (uniform prior)."""
    H = y.shape[0]
    zs = jax.vmap(lambda p: cycle(p, H))(jnp.arange(PERIOD))  # [P, H]
    ll = jnp.cumsum(y[None] * (zs - 0.5) / sigma ** 2, 1)
    return jnp.sum(jax.nn.softmax(ll, 0) * zs, 0)


def channels(z, y, sigma):
    """Scores a rule may wait on, high = expensive. Names in CHANNELS, same order."""
    H = y.shape[0]
    b = belief(y, sigma)
    c = jnp.concatenate([jnp.zeros(1), jnp.cumsum(y)])
    h = jnp.arange(H)
    win = [(c[h + 1] - c[jnp.maximum(h + 1 - w, 0)]) / jnp.minimum(h + 1, w) for w in WINDOWS]
    held = [b[(h // k) * k] for k in (4, 24)]
    return jnp.stack([jnp.zeros(H), y, *win, b, *held, z], -1)


CHANNELS = ("none", "last", *(f"mean{w}" for w in WINDOWS), "belief", "belief_4h", "belief_24h", "state")


# ---------------------------------------------------------------- rules
def two_level(ch, th0, th1, pace, slack, th_low, part, stop) -> T.Policy:
    """Upper level, hourly, per asset: hand down nothing while score > th0 + th1 (hours left / 24) AND
    the order can still afford to wait, i.e. the hours after this one are at least `slack` times those
    the participation cap needs for the remainder at the last hour's volume (and at least one);
    otherwise 1 / min(hours left, pace) of the remainder (pace 24 = passive-first's own R / h). The
    deadline hour works everything (the task's rule). Lower level: passive-first's slices, unchanged.
    `th_low, part, stop` make a rule without memory use the order's own remainder as one: while waiting,
    a score at or below th_low sends the fraction `part`; once less than `stop` of the order is left, it is
    sent. So the remainder counts the low readings seen so far. Off with part = 0, stop = 0."""
    low = T.control("passive_first")

    def hour(pc, mh, key):
        left = jnp.maximum(mh.hours_left, 1).astype(F32)
        need = jnp.abs(mh.rem) * mh.close / (PARTICIPATION * jnp.maximum(mh.volume, 1.0))
        wait = (mh.mkt[0, ch] > th0 + th1 * left / 24.0) & (left - 1.0 >= jnp.maximum(slack * need, 1.0))
        wait &= jnp.abs(mh.rem) >= stop * jnp.abs(mh.q)
        slow = jnp.where(mh.mkt[0, ch] <= th_low, part, 0.0)
        return jnp.where(wait, slow, 1.0 / jnp.minimum(left, pace)), pc, None
    return T.Policy(lambda n: (), hour, low.slice)


def reduce_ep(out, z):
    """Per directive [K]: notional, shortfall, cost part, notional executed in expensive hours."""
    p, st = out.parents, out.steps
    K = p.q.shape[0]
    fill = (jnp.abs(st.mkt) + jnp.abs(st.pas)).sum(1)  # [H, N]
    H = fill.shape[0]
    fill = fill.reshape(K, H // K, -1)
    dl = p.deadline.astype(jnp.int32) - 1
    fill = fill.at[jnp.arange(K), dl].add(jnp.abs(p.settled))
    zz = z.reshape(K, H // K)
    exp = (fill * zz[..., None]).sum(1)
    done = fill.sum(1)
    n = jnp.abs(p.q) * p.B
    err = jnp.max(jnp.abs(done - jnp.abs(p.q)) / jnp.maximum(jnp.abs(p.q), 1e-9))
    return dict(n=n.sum(1), S=p.S.sum(1), cost=p.cost.sum(1), x=(exp * p.B).sum(1), D=p.deadline,
                err=err, bad=out.bad | out.px_bad, gross=out.gross_bound, max_gross=out.max_gross)


def build(n_eps, chunk):
    rc = T.task_rc(n_envs=chunk)
    pe = env_params(rc)
    be = SimBackend(rc)
    tp = T.task_params(pe)
    H = rc.horizon
    mk = jax.jit(lambda k: make_market(k, jnp.zeros((k.shape[0], 4)), rc, pe, Need()))

    if n_eps % chunk:
        raise ValueError(f"{n_eps} episodes are not a whole number of chunks of {chunk}")

    def blocks(stream):
        first = B_FIRST if stream == "design_b" else 0
        root = jax.random.fold_in(jax.random.PRNGKey(EXEC_ROOT), STREAMS[stream])
        for s in range(0, n_eps, chunk):
            yield mk(jax.vmap(lambda e: jax.random.fold_in(root, e))(first + s + jnp.arange(chunk)))

    def runner(make_pol):
        def one(par, e, sigma, inf):
            z, y1 = signal(e.key, H, sigma, True)
            _, y0 = signal(e.key, H, sigma, False)
            c = channels(z, jnp.where(inf, y1, y0), sigma)
            m = jnp.broadcast_to(c[:, None], (H, be.n, c.shape[-1]))
            out = T.run_episode(make_pol(par), e, jax.random.PRNGKey(0), be, tp, m)[0]
            return reduce_ep(out, z)
        f = jax.vmap(jax.vmap(one, (None, 0, None, None)), (0, None, None, None))
        return jax.jit(f)

    return blocks, runner(lambda p: two_level(p[0].astype(jnp.int32), *p[1:])), \
        {c: runner(lambda p, c=c: T.control(c)) for c in T.CONTROLS}, \
        runner(lambda p: T.fixed_pace(p[0], p[1]))


def run(fn, params, blocks, stream, sigma, inf, batch=16):
    """{field: [rules, episodes, K]} over a stream."""
    out = []
    for ep in blocks(stream):
        rs = [jax.tree_util.tree_map(np.asarray, fn(jnp.asarray(params[i:i + batch], F32), ep, sigma, inf))
              for i in range(0, len(params), batch)]
        out.append({k: np.concatenate([r[k] for r in rs]) for k in rs[0]})
    r = {k: np.concatenate([o[k] for o in out], 1).astype(np.float64) for k in out[0]}
    assert r["err"].max() < 1e-3 and not r["bad"].any(), "disposition or finiteness"
    return r


def isb(r, i, kappa, m=None):
    """Pooled IS in bp of rule i (all directives, or those of mask m)."""
    m = np.ones_like(r["n"][i], bool) if m is None else m
    n = r["n"][i][m].sum()
    return 1e4 * r["S"][i][m].sum() / n + kappa * r["x"][i][m].sum() / n


def ep_ratio_se(r, i, q, j, kappa):
    """Pooled IS difference (rule i of r minus rule j of q) and the SD of that difference between sets
    of SET_EPISODES fresh episodes (delta method on the ratio; both rules share the tape)."""
    n = r["n"][i].sum(1)
    a = 1e4 * r["S"][i].sum(1) + kappa * r["x"][i].sum(1)
    b = 1e4 * q["S"][j].sum(1) + kappa * q["x"][j].sum(1)
    d = (a - b).sum() / n.sum()
    res = ((a - b) - d * n) / n.mean()
    return d, res.std(ddof=1) / np.sqrt(SET_EPISODES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--kappa", type=float, default=80.0)
    ap.add_argument("--n-a", type=int, default=256)
    ap.add_argument("--n-b", type=int, default=2048)
    ap.add_argument("--out", type=Path, default=HERE / "exec_sizing")
    a = ap.parse_args()
    if a.quick:
        a.n_a, a.n_b = 16, 16
    sigma, t0 = a.sigma, time.time()
    chunk = min(64, a.n_a)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    # ---- grids, fixed here. Memoryless rules get the widest one: threshold and its slope in the hours left
    paces, slacks = (1.0, 2.0, 4.0), (1.0, 2.0, 4.0)
    rest = [(p, w) for p in paces for w in slacks]
    grid = {"none": [(0, 9.0, 0.0, p, 1.0) for p in (*paces, 24.0)]
            # wait, whatever the signal, until m hours are left, then go
            + [(0, m / 24.0, -1.0, p, w) for m in (2.5, 4.5, 6.5, 12.5) for p, w in rest]}
    y_ths = [s * sigma for s in (-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5)]
    grid["last"] = [(1, t, s * sigma, *r) for t in y_ths for s in (-1.0, 0.0) for r in rest]
    for j, w in enumerate(WINDOWS):
        grid[f"mean{w}"] = [(2 + j, t / np.sqrt(w), 0.0, *r) for t in y_ths for r in rest]
    b0 = 2 + len(WINDOWS)
    for j, c in enumerate(("belief", "belief_4h", "belief_24h")):
        grid[c] = [(b0 + j, t, 0.0, *r) for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8) for r in rest]
    grid["state"] = [(b0 + 3, 0.5, 0.0, *r) for r in rest]

    grid = {c: [(*g, 0.0, 0.0, 0.0) for g in v] for c, v in grid.items()}
    # memoryless, with the remainder as memory: k low readings send the rest
    grid["last_rem"] = [(1, t0 * sigma, 0.0, 1.0, 2.0, t1 * sigma, a_, (1 - a_) ** k + 0.5 * a_ * (1 - a_) ** k)
                        for t0 in (-9.0, -1.5, -1.0, -0.75) for t1 in (-0.5, -0.25, 0.0, 0.25)
                        for a_ in (0.05, 0.1, 0.2) for k in (1, 2, 3)]

    blocks_a, tl, ctl, fixed = build(a.n_a, chunk)
    blocks_b = build(a.n_b, chunk)[0]
    names = list(grid)
    flat = [g for c in names for g in grid[c]]
    owner = np.array([i for i, c in enumerate(names) for _ in grid[c]])
    one = [(0.0,)]
    A = run(tl, flat, blocks_a, "design_a", sigma, True)
    print(f"design_a done, {time.time() - t0:.0f} s, {len(flat)} rules", flush=True)

    res = dict(status="fixed rules only; no learned policy; design streams of root 20261224",
               period_h=PERIOD, sigma=sigma, kappa=a.kappa, mre_bp=MRE, n_a=a.n_a, n_b=a.n_b,
               grid_sizes={c: len(grid[c]) for c in names}, table={}, kappas={})
    base_names = list(T.CONTROLS) + list(T.FIXED_PACE)
    base = {c: run(ctl[c], one, blocks_b, "design_b", sigma, True) for c in T.CONTROLS}
    fx = run(fixed, list(T.FIXED_PACE.values()), blocks_b, "design_b", sigma, True)
    base.update({c: {k: v[i:i + 1] for k, v in fx.items()} for i, c in enumerate(T.FIXED_PACE)})

    # choose per kappa on design_a; measure all chosen rules once on design_b, positive and negative
    pick = {k: {c: int(min(np.flatnonzero(owner == i), key=lambda r: isb(A, r, k)))
                for i, c in enumerate(names)} for k in KAPPAS}
    need = sorted({r for d in pick.values() for r in d.values()})
    pos = {r: i for i, r in enumerate(need)}
    B1 = run(tl, [flat[r] for r in need], blocks_b, "design_b", sigma, True)
    B0 = run(tl, [flat[r] for r in need], blocks_b, "design_b", sigma, False)
    PF = base["passive_first"]
    D = PF["D"][0]

    say(f"EXECUTION STUDY, sizing with fixed rules. period {PERIOD} h, sigma {sigma}, MRE {MRE} bp")
    say(f"rules chosen on design_a ({a.n_a} episodes), measured on design_b ({a.n_b} episodes, from its episode {B_FIRST})")
    say()
    say("1. DEFAULT MARKET (no surcharge): pooled IS, bp of arrival notional")
    for c in base_names:
        d, sd = ep_ratio_se(base[c], 0, PF, 0, 0.0)
        res["table"][c] = dict(is_bp=isb(base[c], 0, 0.0), minus_passive_first=d, sd_per_set=sd,
                               expensive_share=float(base[c]["x"][0].sum() / base[c]["n"][0].sum()))
        say(f"  {c:14s} {isb(base[c], 0, 0.0):7.2f}   minus passive-first {d:+7.2f}   share in expensive "
            f"hours {res['table'][c]['expensive_share']:.3f}")
    say(f"  TWAP / 10 = {isb(base['twap'], 0, 0.0) / 10:.2f} bp (the search's rule for the minimum relevant effect)")
    g = {c: float(base[c]["gross"].mean()) for c in base_names}
    say(f"  episodes in which the account's gross cap of 2 binds: passive-first {g['passive_first']:.4%}, "
        f"largest over the rules {max(g.values()):.4%}")
    res["gross_bound_rate"] = g

    say()
    say("2. POSITIVE CONTROL: gain over passive-first, bp (positive = cheaper), by surcharge kappa")
    say("   " + " " * 12 + "".join(f"  kappa {k:4.0f}" for k in KAPPAS))
    label = {"none": "no signal", "last": "memoryless", "last_rem": "  + remainder", "belief": "BELIEF", "state": "true state"}
    G = {}
    for c in names:
        G[c] = [-ep_ratio_se(B1, pos[pick[k][c]], PF, 0, k)[0] for k in KAPPAS]
        say(f"   {label.get(c, c):13s}" + "".join(f"  {x:10.2f}" for x in G[c]))
    fp = [min((isb(base[c], 0, k), c) for c in T.FIXED_PACE) for k in KAPPAS]
    say("   best fixed-p" + "".join(f"  {isb(PF, 0, k) - f[0]:10.2f}" for k, f in zip(KAPPAS, fp)))
    say("   memoryless / belief" + "".join(f"  {m / b:8.2f} " for m, b in zip(G["last"], G["belief"])))
    say("   belief / MRE       " + "".join(f"  {b / MRE:8.2f} " for b in G["belief"]))
    res["kappas"] = {str(k): dict(gain={c: G[c][i] for c in names},
                                  rule={c: [float(v) for v in flat[pick[k][c]]] for c in names})
                     for i, k in enumerate(KAPPAS)}

    g_all = max(float(x["gross"].mean()) for x in (A, B1, B0))
    say(f"   gross cap of 2 over all signal rules, both controls and streams: {g_all:.4%} of the episodes; largest "
        f"gross / value {max(float(x['max_gross'].max()) for x in (A, B1, B0, *base.values())):.2f}")
    res["gross_bound_rate_signal_rules"] = g_all

    k = a.kappa
    say()
    say(f"3. AT kappa = {k:.0f}: rules (channel, th0, th1, pace, slack), IS, gain in both controls, SD per set of "
        f"{SET_EPISODES} episodes")
    res["chosen"] = {}
    for c in names:
        r = pick[k][c]
        i = pos[r]
        d1, s1 = ep_ratio_se(B1, i, PF, 0, k)
        d0, s0 = ep_ratio_se(B0, i, PF, 0, k)
        res["chosen"][c] = dict(rule=[float(v) for v in flat[r]], is_pos=isb(B1, i, k), gain_pos=-d1, sd_pos=s1,
                                gain_neg=-d0, sd_neg=s0, extra_default_cost=ep_ratio_se(B1, i, PF, 0, 0.0)[0],
                                expensive_share=float(B1["x"][i].sum() / B1["n"][i].sum()),
                                by_deadline={int(h): float(isb(PF, 0, k, D == h) - isb(B1, i, k, B1["D"][i] == h))
                                             for h in (2, 6, 12, 24)})
        q = res["chosen"][c]
        q["se_pos"], q["se_neg"] = (v * np.sqrt(SET_EPISODES / a.n_b) for v in (s1, s0))
        say(f"  {label.get(c, c):13s} ({flat[r][0]}, {flat[r][1]:+.2f}, {flat[r][2]:+.2f}, {flat[r][3]:2.0f}, {flat[r][4]:.0f})  IS "
            f"{q['is_pos']:6.2f}  gain {q['gain_pos']:+6.2f} (SD {s1:.2f})  negative control {q['gain_neg']:+6.2f} "
            f"(SD {s0:.2f})  expensive share {q['expensive_share']:.3f}  by deadline 2/6/12/24 h "
            + " ".join(f"{v:+.1f}" for v in q["by_deadline"].values()))
    say(f"  passive-first IS {isb(PF, 0, k):.2f}; TWAP {isb(base['twap'], 0, k):.2f}")
    # the paired difference of two DIFFERENT competent rules: a proxy for the path part of SD(D)
    for x, y in (("belief", "mean4"), ("belief", "last")):
        d, s = ep_ratio_se(B1, pos[pick[k][y]], B1, pos[pick[k][x]], k)
        res[f"path_sd_{y}_minus_{x}"] = dict(diff=d, sd_per_set=s)
        say(f"  {y} minus {x}: {d:+.2f} bp, SD per set {s:.2f}")
    res["wall_s"] = round(time.time() - t0)
    if not a.quick:
        a.out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
        a.out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
