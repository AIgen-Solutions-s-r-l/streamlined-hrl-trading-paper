#!/usr/bin/env python
"""XL exploratory campaign (docs/protocol-xl.md, DRAFT). EXPLORATORY: no output goes into the paper.

    uv run python run_xl.py --experiment <name> --scale {smoke,full} --out results/xl/<run-id>/ \
        [--deps <dir of a prerequisite experiment> ...] [--stage {all,cache,fit,merge}]

Experiments (one per section of the protocol):
    xl0      pilot: planning rates (ELTRA training samples/s for the nine (h, T); training ticks/s
             per preset x cadence), compile times, memory, env-step cost analysis, scan unroll,
             PRNG implementation
    xl1      ELTRA scaling (h x T) -> regime classification, vs the reference filter
    xl2      ELTRA scale -> downstream policy (preset m, hourly); needs --deps <xl1>
    xl3      robustness: stress/shift evaluation, stress-randomised training, sim-to-real on the
             replay's walk-forward test blocks; needs --deps <xl1> <xl2>
    xl4lr    learning-rate check per (preset, cadence) cell (reserve); needs --deps <xl1>
    xl4      assets (s/m/l) x execution (hourly/5-minute), hrl2 vs flat, non-RL baselines;
             needs --deps <xl1> [<xl4lr>]
    xl5      hierarchy depth at scale (preset l, 5-minute): hrl3, capacity-matched hrl2;
             needs --deps <xl1> <xl4>
    xl5ext   10M more hours for hrl3 and hrl2 on 3 seeds; needs --deps <xl1> <xl4> <xl5>
    all      every experiment above in dependency order, in <out>/<name>/ (shared cache)
    xl3c     XL-3 (c) alone, from a finished campaign: XL-2's and XL-3 (b)'s fitted policies and
             the non-RL baselines on the replay, in a new directory; trains nothing; needs
             --deps <xl1> <xl2> <xl3> and HRL_DEV_ONLY=1 (not part of `all`)

Sharding: env vars SHARD (k) and NSHARDS (n), one process per GPU (CUDA_VISIBLE_DEVICES=k). Each
process computes its share of the ELTRA-output cache, waits for the others, fits and evaluates only
its seeds (seed mod n == k), and writes raw/*_shard<k>.pkl. Then `--stage merge` (one process)
writes summary.md / summary.json. With NSHARDS = 1 (default) `--stage all` also merges.

Never used: M1's frozen test split (XL has its own key streams) and the real-data final test
period (envs_real refuses it; only the folds' development test blocks are replayed).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xl import paths  # noqa: E402,F401
from xl import analysis as AN  # noqa: E402
from xl import arms as A  # noqa: E402
from xl import baselines as BL  # noqa: E402
from xl import campaign as C  # noqa: E402
from xl import eltra_xl as X  # noqa: E402
from xl.backend import SimBackend  # noqa: E402
from xl.config import (CONDITIONS, SCALES, VOLUME_FEATURES, WARMUP, XL_SEED, eltra_cfg,  # noqa: E402
                       run_cfg)
from xl.market import Need, env_params  # noqa: E402
from m1.eltra import EltraState, count_params  # noqa: E402
from m1.profiling import device_info, eltra_forward_flops, latency, policy_forward_flops  # noqa: E402

EXPERIMENTS = ("xl0", "xl1", "xl2", "xl3", "xl4lr", "xl4", "xl5", "xl5ext")
# Run alone, never by `all`: xl3c is XL-3 (c) from a finished campaign's xl1, xl2 and xl3
STANDALONE = ("xl3c",)
LR_DEFAULT = 3e-4  # the middle of M1's grid; XL tunes only in xl4lr
LR_GRID = (1e-4, 3e-4, 1e-3)
GRID = [(h, T) for h in (64, 128, 256) for T in (24, 72, 168)]
DIAG = [(64, 24), (128, 72), (256, 168)]
STATUS = ("EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest "
          "on it. Intervals are descriptive (unadjusted, no significance, no equivalence).")


# ------------------------------------------------------------------------------------------------
# Dependencies
# ------------------------------------------------------------------------------------------------
def dep(ctx: C.Ctx, name: str) -> Path:
    if not ctx.deps or name not in ctx.deps:
        raise SystemExit(f"this experiment needs --deps <dir of a finished {name} run>")
    return ctx.deps[name]


def raw_files(d: Path, prefix: str) -> list[Path]:
    return sorted((d / "raw").glob(f"{prefix}_shard*.pkl"))


def load_eltra(ctx: C.Ctx, h: int, T: int, seed: int = 0, inputs: str = "vol") -> C.EltraRef:
    name = C.eltra_name(h, T, seed, inputs)
    fs = raw_files(dep(ctx, "xl1"), f"xl1_{name}")
    if not fs:
        raise SystemExit(f"ELTRA {name} not found in {dep(ctx, 'xl1')}")
    r = C.load(fs[0])
    st = jax.tree_util.tree_map(jnp.asarray, r["state"])
    return C.EltraRef(name, EltraState(*st), eltra_cfg(h, T))


def load_norm(ctx: C.Ctx):
    from m1.market import Normalizer  # noqa: PLC0415
    r = C.load(dep(ctx, "xl1") / "raw" / "norm.pkl")
    return Normalizer(jnp.asarray(r["mu"]), jnp.asarray(r["sd"]))


def lr_for(ctx: C.Ctx, arm: str, preset: str, mode: str) -> float:
    if ctx.deps and "xl4lr" in ctx.deps:
        sel = json.loads((ctx.deps["xl4lr"] / "selection.json").read_text())
        key = f"{arm}|{preset}|{mode}"
        if key in sel:
            return float(sel[key]["lr"])
    return LR_DEFAULT


# ------------------------------------------------------------------------------------------------
# XL-0 pilot
# ------------------------------------------------------------------------------------------------
def run_xl0(ctx: C.Ctx, args) -> None:
    """Planning rates on the device of this process. Rates exclude compilation."""
    sc = ctx.scale
    res: dict = dict(device=device_info())
    n_envs = args.bench_envs or sc.n_envs
    H = args.bench_horizon or sc.horizon
    # ELTRA training samples/s for the nine (h, T), with real window gathering from a bank
    rc = run_cfg(sc, "m", False)
    pe = env_params(rc)
    feats, close, reg, _ = jax.jit(lambda k: X.bank_paths(k, 2, rc, pe, X.bank_bars(96, 24)))(
        jax.random.PRNGKey(0))
    bank = X.make_bank(feats, close, reg, 24)
    steps = args.bench_eltra_steps or (5 if sc.name == "smoke" else 50)
    res["eltra"] = []
    for i, (h, T) in enumerate(GRID):
        if not ctx.mine(i):
            continue
        ecfg = eltra_cfg(h, T, batch=sc.eltra_batch)
        r = _bench_eltra(bank, ecfg, steps)
        r.update(_bench_eltra_infer(bank, ecfg, n_windows=args.bench_infer_windows
                                    or (2048 if sc.name == "smoke" else 65536)))
        res["eltra"].append(dict(h=h, T=T, batch=ecfg.batch, **r))
        ctx.log(f"xl0 ELTRA h={h} T={T}: {r['samples_per_s']:,.0f} samples/s "
                f"(compile {r['compile_s']:.1f}s)")
    # training ticks/s per (arm, preset, cadence) with synthetic ELTRA outputs of the right shape
    cells = [(p, ex) for p in ("s", "m", "l") for ex in (False, True)]
    res["train"] = []
    i = 0
    for p, ex in cells:
        extra = {("l", True): ("hrl3", "hrl2_cap"), ("m", False): ("hrl2_no_eltra", "hrl2_filter")}
        for arm in ("hrl2", "flat") + extra.get((p, ex), ()):
            i += 1
            if not ctx.mine(i) or (args.bench_arms and arm not in args.bench_arms):
                continue
            if args.bench_presets and p not in args.bench_presets:
                continue
            rcb = run_cfg(sc, p, ex, n_envs=n_envs, horizon=H, eoa_assets=0)
            # the EOA's PPO subset of the campaign (its episode length), not of the shorter bench
            rcb = dataclasses.replace(rcb, eoa_assets=C_eoa(rcb, sc.horizon))
            r = _bench_train(rcb, A.ARMS[arm], args.bench_updates or 1)
            res["train"].append(dict(arm=arm, preset=p, mode=rcb.mode, n_envs=n_envs, horizon=H, **r))
            ctx.log(f"xl0 train {arm} {p}/{rcb.mode}: {r['ticks_per_s']:,.0f} ticks/s, market "
                    f"{r['market_ticks_per_s']:,.0f}/s (compile {r['compile_s']:.1f}s, "
                    f"mem {r.get('memory_mb', float('nan')):.0f} MB)")
    # env-step cost analysis, scan unroll, PRNG implementation (environment only)
    if ctx.shard == 0:
        res["env"] = _bench_env(sc, n_envs)
        ctx.log(f"xl0 env: {json.dumps(res['env'])[:300]}")
        if jax.config.jax_default_prng_impl != "rbg" and not args.no_rbg:
            res["env_rbg"] = _bench_env_subprocess(n_envs)
    C.write_json(ctx.out / "raw" / f"xl0{ctx.tag}.json", res)


def C_eoa(rc, horizon: int | None = None) -> int:
    from xl.config import eoa_assets_for  # noqa: PLC0415
    return eoa_assets_for(rc.preset, rc.execution, rc.n_envs, horizon or rc.horizon)


def _mem(compiled) -> float:
    try:
        m = compiled.memory_analysis()
        return (m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes) / 2**20
    except Exception:  # noqa: BLE001
        return float("nan")


def _bench_eltra(bank, ecfg, steps: int) -> dict:
    import optax  # noqa: PLC0415
    from m1 import eltra as E  # noqa: PLC0415
    params = E.init_params(jax.random.PRNGKey(0), ecfg)
    opt = optax.adam(ecfg.lr)
    st = opt.init(params)

    def loss(p, w, y, reg, k):
        keys = jax.random.split(k, w.shape[0])
        out = jax.vmap(lambda xi, ki: E.forward(p, xi, ki, ecfg.dropout))(w, keys)
        return ((out[:, :2] - y) ** 2).sum(-1).mean() + optax.softmax_cross_entropy_with_integer_labels(
            out[:, 2:7], reg).mean()

    def run(params, st, k):
        def step(c, kk):
            p, s = c
            ks, kd = jax.random.split(kk)
            w, y, reg = E._sample(bank, ks, ecfg.batch, ecfg.window)
            g = jax.grad(loss)(p, w, y, reg, kd)
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), None
        (p, s), _ = jax.lax.scan(step, (params, st), jax.random.split(k, steps))
        return p
    f = jax.jit(run)
    t0 = time.perf_counter()
    comp = f.lower(params, st, jax.random.PRNGKey(1)).compile()
    tc = time.perf_counter() - t0
    jax.block_until_ready(comp(params, st, jax.random.PRNGKey(1)))
    _, wall = C.timed(comp, params, st, jax.random.PRNGKey(2))
    n = steps * ecfg.batch
    return dict(samples=n, wall_s=wall, samples_per_s=n / wall, compile_s=tc, memory_mb=_mem(comp),
                flops_fwd=eltra_forward_flops(ecfg.window, 50, ecfg.hidden, 2, 8))


def _bench_eltra_infer(bank, ecfg, n_windows: int) -> dict:
    """ELTRA inference (what the cache computes): windows/s with window gathering."""
    from m1 import eltra as E  # noqa: PLC0415
    st = EltraState(E.init_params(jax.random.PRNGKey(0), ecfg), jnp.zeros(50), jnp.ones(50),
                    jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    k1, k2 = jax.random.split(jax.random.PRNGKey(3))
    pi = jax.random.randint(k1, (n_windows,), 0, bank.feats.shape[0])
    ti = jax.random.randint(k2, (n_windows,), bank.lo, bank.hi + 1)
    f = jax.jit(lambda s: X.predict(s, bank, ecfg, pi, ti, batch=8192))
    jax.block_until_ready(f(st))
    _, wall = C.timed(f, st)
    return dict(infer_windows=n_windows, infer_windows_per_s=n_windows / wall)


def _bench_train(rc, spec: A.ArmSpec, updates: int) -> dict:
    pe = env_params(rc)
    be = SimBackend(rc)
    from m1 import eltra as E  # noqa: PLC0415
    from m1.market import Normalizer  # noqa: PLC0415
    ecfg = eltra_cfg(64, 24)
    est = EltraState(E.init_params(jax.random.PRNGKey(0), ecfg), jnp.zeros(50), jnp.ones(50),
                     jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    eref = C.EltraRef("bench", est, ecfg)
    norm = Normalizer(jnp.zeros(50), jnp.ones(50))
    ds = C.DataSet("bench", "rl_train", None, "base", rc.n_envs * (updates + 1), rc.n_envs)
    need = C.need_of(spec)
    e_ = eref if need.skb else None
    ep = jax.block_until_ready(C.market(rc, pe, *ds.block(0), need, e_, norm))  # compiles
    # market pass as the campaign runs it: ELTRA outputs come from the cache, so time the pass
    # without ELTRA (paths, features, observables, filter); ELTRA inference is timed by the cache
    need_m = need._replace(skb=False)
    jax.block_until_ready(C.market(rc, pe, *ds.block(1), need_m, None, norm))
    _, t_mk = C.timed(lambda: C.market(rc, pe, *ds.block(1), need_m, None, norm))
    init = jax.jit(A.make_init(spec, rc, be.n))
    params, opt = init(jax.random.PRNGKey(1), jnp.float32(3e-4))
    upd = jax.jit(A.make_update(spec, be, pe))
    t0 = time.perf_counter()
    comp = upd.lower(params, opt, ep, jax.random.PRNGKey(2), jnp.int32(0), jnp.float32(3e-4)).compile()
    tc = time.perf_counter() - t0
    wall = 0.0
    for u in range(updates):
        (params, opt, _), dt_ = C.timed(comp, params, opt, ep, jax.random.PRNGKey(2), jnp.int32(u),
                                        jnp.float32(3e-4))
        wall += dt_
    ticks = updates * rc.n_envs * rc.horizon
    p1 = jax.tree_util.tree_map(lambda a: a, params)
    out = dict(ticks=ticks, wall_s=wall, ticks_per_s=ticks / wall, compile_s=tc,
               market_ticks_per_s=rc.n_envs * rc.horizon / t_mk, market_s=t_mk,
               memory_mb=_mem(comp), eoa_assets=rc.eoa_assets,
               params={lv: A.n_params(p1[lv]) for lv in p1},
               flops_fwd={lv: policy_forward_flops(p1[lv]) for lv in p1})
    try:
        stats = jax.devices()[0].memory_stats()
        if stats:
            out["peak_bytes_in_use"] = stats.get("peak_bytes_in_use")
    except Exception:  # noqa: BLE001
        pass
    return out


def _bench_env(sc, n_envs: int) -> dict:
    """Environment only (backend hour toward a fixed target, TWAP executor with execution on):
    throughput with the 12-slice scan rolled and unrolled, and XLA's cost analysis of one hour
    (a single compiled hour, so the scan body is counted once per hour as it runs)."""
    from envs_xl import XLEnv  # noqa: PLC0415
    from xl.baselines import twap  # noqa: PLC0415
    out = {}
    for p in ("s", "m", "l"):
        for ex in (False, True):
            row = {}
            for unroll in ((1, 12) if ex else (1,)):
                rc = run_cfg(sc, p, ex, unroll=unroll)
                pe = env_params(rc)
                be = SimBackend(rc)
                env = XLEnv(be.cfg)
                keys = jax.random.split(jax.random.PRNGKey(0), n_envs)
                st = jax.vmap(lambda k: env.reset(k, pe)[0])(keys)
                tgt = jnp.full((be.n,), 0.5 / be.n)

                def hour(s, k):
                    v = be.marks(s, pe)[2]
                    s2, o, _, _ = be.hour(s, tgt * v / be.marks(s, pe)[0], k, pe,
                                          twap if ex else None, None)
                    return s2, o.logret

                one = jax.jit(jax.vmap(hour))
                hk = jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys)
                comp1 = one.lower(st, hk).compile()
                if unroll == 1:
                    try:
                        ca = comp1.cost_analysis()
                        ca = ca[0] if isinstance(ca, list) else ca
                        row["xla_flops_per_env_hour"] = float(ca.get("flops", float("nan"))) / n_envs
                        row["xla_bytes_per_env_hour"] = float(ca.get("bytes accessed", float("nan"))) / n_envs
                        if ex:
                            row["note"] = "the 12-slice scan body is counted once by cost_analysis"
                    except Exception:  # noqa: BLE001
                        pass

                def roll(s, k):
                    def body(s, kk):
                        return hour(s, kk)
                    return jax.lax.scan(body, s, jax.random.split(k, 24))[1].sum()
                f = jax.jit(jax.vmap(roll))
                comp = f.lower(st, keys).compile()
                jax.block_until_ready(comp(st, keys))
                _, wall = C.timed(comp, st, keys)
                row[f"hours_per_s_unroll{unroll}"] = n_envs * 24 / wall
            out[f"{p}/{'5min' if ex else 'hourly'}"] = row
    return out


def _bench_env_subprocess(n_envs: int) -> dict | None:
    code = ("import sys,json; sys.path.insert(0, %r); import run_xl as R; from xl.config import SCALES;"
            "print('JSON'+json.dumps(R._bench_env(SCALES['smoke'], %d)))" % (str(HERE), n_envs))
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3600,
                           env=dict(os.environ, JAX_DEFAULT_PRNG_IMPL="rbg"))
        line = [x for x in r.stdout.splitlines() if x.startswith("JSON")]
        return json.loads(line[-1][4:]) if line else {"error": r.stderr[-2000:]}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


# ------------------------------------------------------------------------------------------------
# XL-1 ELTRA scaling
# ------------------------------------------------------------------------------------------------
def xl1_fits(sc) -> list[tuple]:
    fits = []
    for h, T in GRID:
        for s in range(sc.eltra_seeds_diag if (h, T) in DIAG else 1):
            fits.append((h, T, "vol", s))
    fits += [(h, T, "novol", 0) for h, T in DIAG]
    return fits


def _cost(h, T):
    c = lambda x: x * (50 + x) + 2 * x * x  # noqa: E731
    return T / 24 * c(h) / c(64)


def assign(items, costs, n: int) -> list[int]:
    """Longest-processing-time assignment of items to n shards."""
    load = [0.0] * n
    out = [0] * len(items)
    for i in sorted(range(len(items)), key=lambda i: -costs[i]):
        k = int(np.argmin(load))
        out[i] = k
        load[k] += costs[i]
    return out


def run_xl1(ctx: C.Ctx, args) -> None:
    sc = ctx.scale
    rc = run_cfg(sc, "m", False)
    pe = env_params(rc)
    valid = 720 if sc.name == "full" else sc.horizon
    nb = X.bank_bars(valid, 24)
    n_tr = max(1, math.ceil(sc.eltra_years_train * 8760 / valid))
    n_ev = max(1, math.ceil(sc.eltra_years_eval * 8760 / valid))
    keep_nv = jnp.ones(50).at[jnp.asarray(VOLUME_FEATURES)].set(0.0)
    t0 = time.perf_counter()
    banks = {}
    for name, split, n in (("train", "eltra_train", n_tr), ("val", "eltra_val", n_ev),
                           ("test", "eltra_test", n_ev), ("calib", "eltra_calib", sc.eltra_calib_paths)):
        banks[name] = jax.jit(lambda k, n=n: X.bank_paths(k, n, rc, pe, nb))(C.split_key(split))
    ctx.log(f"xl1 banks: train {n_tr} paths, val/test {n_ev}, calib {sc.eltra_calib_paths} "
            f"(x {rc.preset} {20} assets, {nb} bars) in {time.perf_counter() - t0:.1f}s")

    def bank(name, inputs):
        f, c, r, _ = banks[name]
        return X.make_bank(f, c, r, 24, None if inputs == "vol" else keep_nv)

    if ctx.shard == 0:
        nm = X.fit_normalizer(bank("train", "vol"))
        C.save(dict(mu=nm.mu, sd=nm.sd), ctx.out / "raw" / "norm.pkl")
        # reference filters on the test paths (same keys as the test bank)
        ref = {}
        for uv, tag in ((True, "vol"), (False, "novol")):
            post, reg = jax.jit(lambda k, uv=uv: X.filter_paths(k, n_ev, rc, pe, nb, uv))(
                C.split_key("eltra_test"))
            post, reg = np.asarray(post), np.asarray(reg)
            lo, hi = WARMUP, nb - 24 - 1
            pp, rr = post[:, lo:hi + 1], reg[:, lo:hi + 1]
            ref[tag] = dict(**X.classification_metrics(pp.reshape(-1, 5), rr.reshape(-1)),
                            **X.switch_delay(pp.argmax(-1), rr))
        C.save(ref, ctx.out / "raw" / "xl1_filter.pkl")
        ctx.log(f"xl1 reference filter: {json.dumps({k: round(v['log_loss'], 4) for k, v in ref.items()})}")

    fits = xl1_fits(sc)
    owner = assign(fits, [_cost(h, T) for h, T, _, _ in fits], ctx.nshards)
    for (h, T, inputs, seed), k in zip(fits, owner):
        if k != ctx.shard:
            continue
        name = C.eltra_name(h, T, seed, inputs)
        ecfg = eltra_cfg(h, T, batch=sc.eltra_batch)
        key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(
            jax.random.fold_in(jax.random.PRNGKey(XL_SEED), 7), h), T), seed + (1000 if inputs == "novol" else 0))
        t0 = time.perf_counter()
        st, hist = X.train(key, bank("train", inputs), bank("calib", inputs), bank("val", inputs), ecfg,
                           epochs=sc.eltra_epochs, patience=sc.eltra_patience,
                           val_windows=sc.eltra_val_windows, conf_steps=sc.eltra_conf_steps,
                           log=ctx.log)
        wall = time.perf_counter() - t0
        tb = bank("test", inputs)
        P = tb.feats.shape[0]
        V = tb.hi - tb.lo + 1
        pi = jnp.repeat(jnp.arange(P), V)
        ti = jnp.tile(jnp.arange(tb.lo, tb.hi + 1), P)
        out = np.asarray(jax.jit(lambda s: X.predict(s, tb, ecfg, pi, ti))(st))
        probs = out[:, 2:7].reshape(P, V, 5)
        lab = np.asarray(tb.regime)[:, tb.lo:tb.hi + 1]
        met = dict(**X.classification_metrics(probs.reshape(-1, 5), lab.reshape(-1)),
                   **X.switch_delay(probs.argmax(-1), lab))
        ys = (np.asarray(tb.y)[:, tb.lo:tb.hi + 1].reshape(-1, 2) - np.asarray(st.y_mu)) / np.asarray(st.y_sd)
        r2 = 1 - ((out[:, :2] - ys) ** 2).mean(0) / ys.var(0)
        met.update(r2_return=float(r2[0]), r2_vol=float(r2[1]))
        sps = hist["samples_phase1"] / max(sum(hist["epoch_s"]), 1e-9)
        ctx.add_stat("eltra_train", name=name, h=h, T=T, inputs=inputs, seed=seed, wall_s=wall,
                     samples=hist["samples_phase1"] + hist["samples_phase2"],
                     samples_per_s_phase1_incl_val=sps, epochs=hist["epochs_run"],
                     params=count_params(st.params))
        ctx.log(f"xl1 {name}: test log-loss {met['log_loss']:.4f}, balanced acc "
                f"{met['balanced_accuracy']:.3f}, {hist['epochs_run']} epochs, {wall:.0f}s")
        C.save(dict(name=name, h=h, T=T, inputs=inputs, seed=seed, state=tuple(st), hist=hist,
                    test=met, params=count_params(st.params)),
               ctx.out / "raw" / f"xl1_{name}{ctx.tag}.pkl")


def merge_xl1(out: Path, sc) -> dict:
    ref = C.load(out / "raw" / "xl1_filter.pkl")
    rows = [C.load(f) for f in sorted((out / "raw").glob("xl1_h*_shard*.pkl"))]
    table = []
    for r in rows:
        rel = X.relative({k: v for k, v in r["test"].items() if isinstance(v, float)}, ref[r["inputs"]])
        table.append(dict(name=r["name"], h=r["h"], T=r["T"], inputs=r["inputs"], seed=r["seed"],
                          params=r["params"], epochs=r["hist"]["epochs_run"],
                          best_epoch=r["hist"]["best_epoch"], test=r["test"], relative_to_filter=rel))
    by = {(r["h"], r["T"], r["inputs"], r["seed"]): r for r in table}
    seeds = sorted({r["seed"] for r in table if (r["h"], r["T"]) == (256, 168) and r["inputs"] == "vol"}
                   & {r["seed"] for r in table if (r["h"], r["T"]) == (64, 24) and r["inputs"] == "vol"})
    d = np.array([by[(256, 168, "vol", s)]["test"]["log_loss"] - by[(64, 24, "vol", s)]["test"]["log_loss"]
                  for s in seeds])
    primary = dict(contrast="test log-loss, ELTRA 256/168 - 64/24 (diagonal seeds, paired by seed)",
                   seeds=seeds, **AN.t_interval(d))
    return dict(filter=ref, fits=table, primary=primary)


# ------------------------------------------------------------------------------------------------
# RL experiments
# ------------------------------------------------------------------------------------------------
def sim_cell(sc, preset: str, execution: bool):
    rc = run_cfg(sc, preset, execution)
    return rc, env_params(rc), SimBackend(rc)


def fit_and_eval(ctx, label, spec, rc, pe, be, pool, val, seeds, eref, norm, eval_sets_, lr,
                 n_updates, start=0, init=None, prefix="xl"):
    ckpts = C.checkpoint_updates(ctx.scale, n_updates) if start == 0 else [start + n_updates]
    r = C.fit(ctx, label, spec, rc, pe, be, pool, val, seeds, [lr] * len(seeds), eref, norm,
              n_updates, start, init, ckpts)
    params = jax.tree_util.tree_map(jnp.asarray, r["params"])
    r["eval"] = C.evaluate_arm(ctx, spec, rc, pe, be, params, seeds, eval_sets_, eref, norm)
    C.save(r, ctx.out / "raw" / f"{prefix}_{label}_{rc.preset}_{rc.mode}{ctx.tag}.pkl")
    return r


def caches(ctx, rc, pe, erefs, sets) -> None:
    for e in erefs:
        if e is None:
            continue
        for ds in sets:
            C.ensure_cache(ctx, rc, pe, ds, e)


def run_xl2(ctx, args) -> None:
    sc = ctx.scale
    rc, pe, be = sim_cell(sc, "m", False)
    nu = C.n_updates_for(sc.fit_ticks, rc)
    pool, val, evs = C.train_pool(sc, nu), C.val_set(sc), C.eval_sets(sc)
    E = {hT: load_eltra(ctx, *hT) for hT in DIAG}
    norm = load_norm(ctx)
    caches(ctx, rc, pe, E.values(), [pool, val] + evs)
    arms = [(f"hrl2@h{h}T{T}", A.ARMS["hrl2"], E[(h, T)]) for h, T in DIAG]
    arms += [("hrl2_no_eltra", A.ARMS["hrl2_no_eltra"], None),
             ("hrl2_filter@h64T24", A.ARMS["hrl2_filter"], E[(64, 24)])]
    seeds = ctx.my_seeds(range(sc.seeds))
    if not seeds:
        return
    for label, spec, e in arms:
        fit_and_eval(ctx, label, spec, rc, pe, be, pool, val, seeds, e, norm, evs,
                     lr_for(ctx, label.split("@")[0], "m", rc.mode), nu, prefix="xl2")


def load_policies(d: Path, prefix: str) -> list[dict]:
    return [C.load(f) for f in sorted((d / "raw").glob(f"{prefix}_*_shard*.pkl"))]


def stacked_policies(d: Path, prefix: str, seeds, E_by: dict) -> list[tuple]:
    """The fitted policies in `d`'s raw files `<prefix>_*_shard*.pkl`, consolidated by label over
    the shard files and restricted to `seeds`: [(record, spec, ELTRA ref or None, params stacked
    over seeds, seeds)], labels sorted, seeds ascending."""
    by_label: dict = {}
    for r in load_policies(d, prefix):
        for i, s in enumerate(r["seeds"]):
            if s in seeds:
                by_label.setdefault(r["label"], (r, []))[1].append(
                    (s, jax.tree_util.tree_map(lambda a, i=i: np.asarray(a)[i], r["params"])))
    out = []
    for label in sorted(by_label):
        r, items = by_label[label]
        items.sort(key=lambda x: x[0])
        if len({s for s, _ in items}) != len(items):
            raise SystemExit(f"seed listed twice for {label} in {d}")
        e = E_by.get(r["eltra"]) if r["eltra"] else None
        if r["eltra"] and e is None:
            raise SystemExit(f"{label}: ELTRA {r['eltra']} not loaded")
        params = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *[p for _, p in items])
        out.append((r, A.ARMS[r["arm"]], e, params, [s for s, _ in items]))
    return out


def run_xl3(ctx, args) -> None:
    sc = ctx.scale
    rc, pe, be = sim_cell(sc, "m", False)
    nu = C.n_updates_for(sc.fit_ticks, rc)
    E = {hT: load_eltra(ctx, *hT) for hT in DIAG}
    E_by = {e.name: e for e in E.values()}
    norm = load_norm(ctx)
    conds = [evs for c in CONDITIONS for evs in C.eval_sets(sc, c)]
    pool = C.train_pool(sc, nu, stress=True)
    val = C.val_set(sc)
    caches(ctx, rc, pe, E.values(), conds)
    caches(ctx, rc, pe, [E[(64, 24)]], [pool, val])
    seeds = ctx.my_seeds(range(sc.seeds))
    # (a) XL-2's policies under every condition: consolidated by label over XL-2's shard files, so
    # the shard counts of XL-2 and XL-3 need not match
    pols = []
    for r, spec, e, params, ss in stacked_policies(dep(ctx, "xl2"), "xl2", seeds, E_by):
        res = C.evaluate_arm(ctx, spec, rc, pe, be, params, ss, conds, e, norm)
        C.save(dict(label=r["label"], arm=r["arm"], eltra=r["eltra"], seeds=ss, eval=res),
               ctx.out / "raw" / f"xl3a_{r['label']}{ctx.tag}.pkl")
        pols.append((r["label"], spec, e, params, ss))
    # (b) stress-randomised training
    for label, arm, e in (("hrl2_stress@h64T24", "hrl2", E[(64, 24)]),
                          ("hrl2_no_eltra_stress", "hrl2_no_eltra", None)):
        if not seeds:
            break
        r = fit_and_eval(ctx, label, A.ARMS[arm], rc, pe, be, pool, val, seeds, e, norm, conds,
                         lr_for(ctx, arm, "m", rc.mode), nu, prefix="xl3b")
        pols.append((label, A.ARMS[arm], e, jax.tree_util.tree_map(jnp.asarray, r["params"]), seeds))
    # baselines in the simulator (shard 0)
    if ctx.shard == 0:
        for rule in BL.BASELINES:
            res = C.evaluate_baseline(ctx, rule, rc, pe, be, conds)
            C.save(dict(label=rule, eval=res), ctx.out / "raw" / f"xl3base_{rule}{ctx.tag}.pkl")
    # (c) sim-to-real
    if args.no_real:
        ctx.log("xl3c skipped (--no-real)")
        return
    sim_to_real(ctx, rc, norm, pols)


def sim_to_real(ctx, rc, norm, pols, required: bool = False) -> None:
    """XL-3 (c): the simulator-trained policies `pols` [(label, spec, ELTRA ref, params stacked
    over seeds, seeds)] and the non-RL baselines (shard 0) on the replay, episodes tiling the
    folds' development test blocks; writes raw/xl3c<tag>.pkl. Without the panel: skipped, or an
    error if `required`."""
    sc = ctx.scale
    try:
        from xl import real as R  # noqa: PLC0415
        src, info = R.build_source(log=ctx.log)
    except FileNotFoundError as e:
        if required:
            raise SystemExit(f"xl3c: real panel not found ({e})") from e
        ctx.log(f"xl3c skipped: real panel not found ({e})")
        return
    starts = R.eval_starts(rc.horizon, max_per_fold=None if sc.name == "full" else 1)
    if sc.name != "full":
        starts = starts[:2]
    ctx.log(f"xl3c: {len(starts)} real episodes on the folds' test blocks: {starts}")
    rb = R.RealBackend(rc, src)
    h0 = jnp.asarray([h for _, h in starts], jnp.int32)
    folds = [f for f, _ in starts]
    v0 = float(rb.cfg.initial_value)
    real_res = {}
    for label, spec, e, params, ss in pols:
        if spec.skb == "filter":  # a model-based reference of the simulator, undefined on real data
            ctx.log(f"xl3c {label}: not replayed (the filter needs the simulator's model)")
            continue
        ep = R.make_market(h0, src, rc.horizon, C.need_of(spec), e.state if e else None,
                           e.ecfg if e else None, norm)
        ev = jax.jit(jax.vmap(A.make_eval(spec, rb, None), in_axes=(0, None, None)))
        hi = ev(params, ep, jax.random.PRNGKey(4))
        real_res[label] = {}
        for i, s in enumerate(ss):
            m = AN.episode_metrics(jax.tree_util.tree_map(lambda a: a[i], hi), v0)
            for f in sorted(set(folds)):
                idx = np.array([j for j, ff in enumerate(folds) if ff == f])
                real_res[label][(s, f"fold{f}", "real")] = {k: v[idx] for k, v in m.items()}
        ctx.log(f"xl3c {label}: mean real net return {float(np.mean(m['net_return'])):+.4f}")
    if ctx.shard == 0:
        for rule in BL.BASELINES:
            ep = R.make_market(h0, src, rc.horizon, Need(rules=rule in BL.V1_RULES))
            hi = jax.jit(BL.make_eval(rule, rb, None))(ep, jax.random.PRNGKey(98))
            m = AN.episode_metrics(hi, v0)
            real_res[rule] = {(0, f"fold{f}", "real"): {k: v[np.array([j for j, ff in enumerate(folds)
                                                                      if ff == f])] for k, v in m.items()}
                              for f in sorted(set(folds))}
    C.save(dict(starts=starts, eval=real_res, source=info | {"symbols": None}),
           ctx.out / "raw" / f"xl3c{ctx.tag}.pkl")


def run_xl3c(ctx, args) -> None:
    """XL-3 (c) alone, from a finished campaign (`--deps <xl1> <xl2> <xl3>`, each run with or
    without --no-real): XL-2's policies (those XL-3 (a) evaluates) and XL-3 (b)'s stress-trained
    policies, read from their raw files, and the non-RL baselines, on the replay. Nothing is
    trained and nothing is evaluated in the simulator; the dependencies' directories are only
    read. Needs HRL_DEV_ONLY=1 (the panel must be a development-only copy)."""
    from envs_real import data as D  # noqa: PLC0415
    if os.environ.get(D.DEV_ONLY_ENV) != "1":
        raise SystemExit(f"xl3c: set {D.DEV_ONLY_ENV}=1 and HRL_DATA_DIR to the development-only "
                         "copy of the panel (envs_real/dev_copy.py)")
    sc = ctx.scale
    rc = run_cfg(sc, "m", False)
    E_by = {e.name: e for e in (load_eltra(ctx, *hT) for hT in DIAG)}
    norm = load_norm(ctx)
    seeds = ctx.my_seeds(range(sc.seeds))
    pols = [(r["label"], spec, e, params, ss)
            for pre, name in (("xl2", "xl2"), ("xl3b", "xl3"))
            for r, spec, e, params, ss in stacked_policies(dep(ctx, name), pre, seeds, E_by)]
    ctx.log(f"xl3c: {len(pols)} policies: {[(p[0], p[4]) for p in pols]}")
    sim_to_real(ctx, rc, norm, pols, required=True)


CELLS = [(p, ex) for p in ("s", "m", "l") for ex in (False, True)]


def run_xl4lr(ctx, args) -> None:
    sc = ctx.scale
    e64 = load_eltra(ctx, 64, 24)
    norm = load_norm(ctx)
    i = 0
    for p, ex in CELLS:
        rc, pe, be = sim_cell(sc, p, ex)
        rc_n = C.n_updates_for(sc.lr_check_ticks, rc)
        pool, val = C.train_pool(sc, rc_n), C.val_set(sc)
        caches(ctx, rc, pe, [e64], [pool, val])
        for arm in ("hrl2", "flat"):
            for lr in LR_GRID:
                i += 1
                if not ctx.mine(i):
                    continue
                spec = A.ARMS[arm]
                e = e64 if spec.uses_eltra else None
                label = f"{arm}@lr{lr:g}"
                r = C.fit(ctx, label, spec, rc, pe, be, pool, val, [0], [lr], e, norm, rc_n,
                          ckpts=[rc_n])
                r["val_final"] = r["curve"][-1]["val"] if r["curve"] else {}
                r.pop("checkpoints", None)
                C.save(r, ctx.out / "raw" / f"xl4lr_{arm}_{p}_{rc.mode}_lr{lr:g}{ctx.tag}.pkl")


def merge_xl4lr(out: Path) -> dict:
    sel = {}
    rows = [C.load(f) for f in sorted((out / "raw").glob("xl4lr_*_shard*.pkl"))]
    for r in rows:
        key = f"{r['arm']}|{r['preset']}|{r['mode']}"
        nr = np.mean([v["net_return"] for v in r["val_final"].values()])
        if not r.get("params_finite", True):
            nr = -1.0  # a diverged fit counts as a total loss (as non-finite outcomes)
        sel.setdefault(key, []).append((float(r["lr"][0]), float(nr)))
    out_sel = {}
    for key, v in sel.items():
        v = sorted(v)  # ties: smallest learning rate first
        best = max(v, key=lambda x: (x[1] if np.isfinite(x[1]) else -1.0))
        out_sel[key] = dict(lr=best[0], validation_net_return={f"{a:g}": b for a, b in v})
    (out / "selection.json").write_text(json.dumps(out_sel, indent=1))
    return out_sel


def run_xl4(ctx, args) -> None:
    sc = ctx.scale
    e64 = load_eltra(ctx, 64, 24)
    norm = load_norm(ctx)
    seeds = ctx.my_seeds(range(sc.seeds))
    for p, ex in CELLS:
        if args.cells and f"{p}/{'5min' if ex else 'hourly'}" not in args.cells:
            continue
        rc, pe, be = sim_cell(sc, p, ex)
        nu = C.n_updates_for(sc.fit_ticks, rc)
        pool, val, evs = C.train_pool(sc, nu), C.val_set(sc), C.eval_sets(sc)
        caches(ctx, rc, pe, [e64], [pool, val] + evs)
        for arm in ("hrl2", "flat"):
            if not seeds:
                break
            spec = A.ARMS[arm]
            e = e64 if spec.uses_eltra else None
            label = f"{arm}@h64T24" if spec.uses_eltra else arm
            fit_and_eval(ctx, label, spec, rc, pe, be, pool, val, seeds, e, norm, evs,
                         lr_for(ctx, arm, p, rc.mode), nu, prefix="xl4")
        if ctx.shard == 0:
            for rule in BL.BASELINES:
                res = C.evaluate_baseline(ctx, rule, rc, pe, be, evs)
                C.save(dict(label=rule, preset=p, mode=rc.mode, eval=res),
                       ctx.out / "raw" / f"xl4base_{rule}_{p}_{rc.mode}{ctx.tag}.pkl")


def run_xl5(ctx, args) -> None:
    sc = ctx.scale
    e64 = load_eltra(ctx, 64, 24)
    norm = load_norm(ctx)
    rc, pe, be = sim_cell(sc, "l", True)
    nu = C.n_updates_for(sc.fit_ticks, rc)
    pool, val, evs = C.train_pool(sc, nu), C.val_set(sc), C.eval_sets(sc)
    caches(ctx, rc, pe, [e64], [pool, val] + evs)
    seeds = ctx.my_seeds(range(sc.seeds))
    for arm in ("hrl3", "hrl2_cap"):
        if seeds:
            fit_and_eval(ctx, f"{arm}@h64T24", A.ARMS[arm], rc, pe, be, pool, val, seeds, e64, norm,
                         evs, lr_for(ctx, "hrl2" if arm == "hrl2_cap" else arm, "l", rc.mode), nu,
                         prefix="xl5")


def run_xl5ext(ctx, args) -> None:
    sc = ctx.scale
    e64 = load_eltra(ctx, 64, 24)
    norm = load_norm(ctx)
    rc, pe, be = sim_cell(sc, "l", True)
    nu = C.n_updates_for(sc.fit_ticks, rc)
    ne = C.n_updates_for(sc.ext_ticks, rc)
    pool, val, evs = C.train_pool(sc, nu + ne), C.val_set(sc), C.eval_sets(sc)
    caches(ctx, rc, pe, [e64], [pool, val] + evs)
    seeds = ctx.my_seeds(range(sc.ext_seeds))
    if not seeds:
        return
    src = {"hrl3": (dep(ctx, "xl5"), "xl5_hrl3@h64T24_l_5min"),
           "hrl2": (dep(ctx, "xl4"), "xl4_hrl2@h64T24_l_5min")}
    for arm, (d, prefix) in src.items():
        rs = [C.load(f) for f in sorted((d / "raw").glob(f"{prefix}_shard*.pkl"))]
        by = {s: (r, i) for r in rs for i, s in enumerate(r["seeds"])}
        if not all(s in by for s in seeds):
            raise SystemExit(f"xl5ext: seeds {seeds} of {arm} not all in {d}")
        for s in seeds:
            if tuple(by[s][0]["updates"]) != (0, nu):
                raise SystemExit(f"xl5ext: {arm} seed {s} in {d} was trained for updates "
                                 f"{by[s][0]['updates']}, expected (0, {nu}) at this scale")
        pick = lambda key: jax.tree_util.tree_map(  # noqa: E731
            lambda *a: jnp.stack(a), *[jax.tree_util.tree_map(lambda x: x[by[s][1]], by[s][0][key])
                                       for s in seeds])
        init = (pick("params"), pick("opt"))
        fit_and_eval(ctx, f"{arm}_ext@h64T24", A.ARMS[arm], rc, pe, be, pool, val, seeds, e64, norm,
                     evs, float(by[seeds[0]][0]["lr"][by[seeds[0]][1]]), ne, start=nu, init=init,
                     prefix="xl5ext")


# ------------------------------------------------------------------------------------------------
# Merge and summary
# ------------------------------------------------------------------------------------------------
METRICS = ("net_return", "max_drawdown", "episode_cvar95", "hourly_cvar95", "turnover", "is_bps",
           "opp_bps", "orders_per_day", "decisions_per_day", "tracking_gap", "gross", "ruined")
PRIMARY = {
    "xl2": [("hrl2@h256T168", "hrl2@h64T24", "base", m) for m in ("net_return", "episode_cvar95")]
    + [(f"hrl2@h{h}T{T}", "hrl2_no_eltra", "base", "net_return") for h, T in DIAG],
    "xl3": [(a, b, "crash", m) for a, b in (("hrl2_stress@h64T24", "hrl2@h64T24"),
                                             ("hrl2_no_eltra_stress", "hrl2_no_eltra"))
            for m in ("max_drawdown", "episode_cvar95")]
    + [(a, b, "base", "net_return") for a, b in (("hrl2_stress@h64T24", "hrl2@h64T24"),
                                                  ("hrl2_no_eltra_stress", "hrl2_no_eltra"))],
    "xl5": [("hrl3@h64T24", "hrl2@h64T24", "base", m) for m in ("net_return", "decisions_per_day",
                                                                  "tracking_gap")],
    "xl5ext": [("hrl3_ext@h64T24", "hrl2_ext@h64T24", "base", m)
               for m in ("net_return", "decisions_per_day", "tracking_gap")]
    + [("hrl3_ext@h64T24", "hrl3@h64T24", "base", "net_return"),
       ("hrl2_ext@h64T24", "hrl2@h64T24", "base", "net_return")],
}


def collect(out: Path, prefixes) -> dict:
    """{(label, preset, mode): {(seed, set, cond): episodes}} from raw files."""
    res: dict = {}
    for pre in prefixes:
        for f in sorted((out / "raw").glob(f"{pre}_*_shard*.pkl")):
            r = C.load(f)
            key = (r["label"], r.get("preset", "m"), r.get("mode", "hourly"))
            res.setdefault(key, {}).update(r["eval"])
    return res


def table(summ: dict, conds=None) -> list[str]:
    L = ["| arm | preset | cadence | condition | units | " + " | ".join(METRICS) + " |",
         "|" + "---|" * (5 + len(METRICS))]
    for (label, p, mode), by_c in sorted(summ.items()):
        for c, units in by_c.items():
            if conds and c not in conds:
                continue
            vals = [np.nanmean([u[m] for u in units.values()]) for m in METRICS]
            L.append(f"| {label} | {p} | {mode} | {c} | {len(units)} | "
                     + " | ".join(f"{v:.4g}" for v in vals) + " |")
    return L


def contrasts(summ: dict, specs, preset="m", mode="hourly") -> list[dict]:
    out = []
    for a, b, cond, metric in specs:
        ua = summ.get((a, preset, mode), {}).get(cond)
        ub = summ.get((b, preset, mode), {}).get(cond)
        if ua is None or ub is None:
            out.append(dict(a=a, b=b, cond=cond, metric=metric, note="missing"))
            continue
        out.append(dict(a=a, b=b, cond=cond, metric=metric, preset=preset, mode=mode,
                        **AN.paired(ua, ub, metric)))
    return out


def real_report(out: Path, summ: dict, S: dict) -> list[str]:
    """XL-3 (c)'s raw files in `out` -> S["real"] (per-unit summaries), S["real_source"] and the
    markdown table against the simulator's base condition in `summ`; [] if there are none."""
    real = [C.load(f) for f in sorted((out / "raw").glob("xl3c_shard*.pkl"))]
    if not real:
        return []
    acc: dict = {}
    for r in real:  # accumulate over shard files (each holds its own seeds)
        for lab, res in r["eval"].items():
            for k in res:
                if k in acc.get(lab, {}):
                    raise ValueError(f"xl3c: unit {k} of {lab} in two shard files")
            acc.setdefault(lab, {}).update(res)
    rs = C.summarize(acc)
    S["real"] = {lab: {f"{u[0]}|{u[1]}": s for u, s in v["real"].items()}
                 for lab, v in rs.items()}
    S["real_source"] = dict(real[0]["source"], starts=[list(map(int, x)) for x in real[0]["starts"]])
    L = ["", "## Sim-to-real (replay, folds' development test blocks)", "",
         "| arm | units | real net return | sim base net return | gap (real - sim) |",
         "|---|---|---|---|---|"]
    for lab, v in sorted(rs.items()):
        rn = np.mean([u["net_return"] for u in v["real"].values()])
        sim = summ.get((lab, "m", "hourly"), {}).get("base")
        sn = np.mean([u["net_return"] for u in sim.values()]) if sim else float("nan")
        L.append(f"| {lab} | {len(v['real'])} | {rn:+.4f} | {sn:+.4f} | {rn - sn:+.4f} |")
    return L


def merge(exp: str, out: Path, sc, ctx_deps) -> None:
    S: dict = dict(experiment=exp, scale=sc.name, status=STATUS)
    L = []
    if sc.name == "smoke":
        L += ["# SMOKE RUN: NOT A RESULT", "",
              "Tiny budget on CPU: this only shows that the pipeline runs end to end. No number "
              "here is evidence about any method.", ""]
    L += [f"# XL {exp} summary ({sc.name})", "", f"**{STATUS}**", ""]
    if exp == "xl0":
        rows = [json.loads(f.read_text()) for f in sorted((out / "raw").glob("xl0_shard*.json"))]
        S["xl0"] = rows
        for r in rows:
            for e in r.get("eltra", []):
                L.append(f"- ELTRA h={e['h']} T={e['T']}: {e['samples_per_s']:,.0f} samples/s")
            for t in r.get("train", []):
                L.append(f"- {t['arm']} {t['preset']}/{t['mode']}: {t['ticks_per_s']:,.0f} ticks/s "
                         f"(market pass {t['market_ticks_per_s']:,.0f}/s)")
    elif exp == "xl1":
        S["xl1"] = merge_xl1(out, sc)
        L += ["| ELTRA | inputs | seed | params | epochs | log-loss | bal. acc | macro-F1 | Brier | "
              "ECE | delay h | log-loss / filter |", "|" + "---|" * 12]
        for r in sorted(S["xl1"]["fits"], key=lambda r: (r["inputs"], r["h"], r["T"], r["seed"])):
            t = r["test"]
            L.append(f"| {r['h']}/{r['T']} | {r['inputs']} | {r['seed']} | {r['params']:,} | "
                     f"{r['epochs']} | {t['log_loss']:.4f} | {t['balanced_accuracy']:.3f} | "
                     f"{t['macro_f1']:.3f} | {t['brier']:.4f} | {t['ece']:.4f} | "
                     f"{t['mean_delay_h']:.2f} | {r['relative_to_filter']['log_loss']:.2f} |")
        for k, v in S["xl1"]["filter"].items():
            L.append(f"| filter | {k} | - | - | - | {v['log_loss']:.4f} | {v['balanced_accuracy']:.3f} "
                     f"| {v['macro_f1']:.3f} | {v['brier']:.4f} | {v['ece']:.4f} | "
                     f"{v['mean_delay_h']:.2f} | 1.00 |")
        p = S["xl1"]["primary"]
        L += ["", f"Primary contrast: {p['contrast']}: mean {p['mean']:+.4f}, 95 % t-interval "
              f"[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] over {p['n']} seeds (descriptive)."]
    elif exp == "xl4lr":
        S["selection"] = merge_xl4lr(out)
        L += [f"- {k}: lr {v['lr']:g} (validation net return {v['validation_net_return']})"
              for k, v in S["selection"].items()]
    elif exp == "xl3c":  # the simulator's base condition comes from the campaign's XL-3
        summ = C.summarize(collect(ctx_deps["xl3"], ["xl3a", "xl3b", "xl3base"]))
        L += real_report(out, summ, S)
        if "real" not in S:
            raise SystemExit(f"{out}: no xl3c raw file to merge")
    else:
        pre = {"xl2": ["xl2"], "xl3": ["xl3a", "xl3b", "xl3base"], "xl4": ["xl4", "xl4base"],
               "xl5": ["xl5"], "xl5ext": ["xl5ext"]}[exp]
        summ = C.summarize(collect(out, pre))
        if exp in ("xl5", "xl5ext") and ctx_deps and "xl4" in ctx_deps:
            summ.update({k: v for k, v in C.summarize(collect(ctx_deps["xl4"], ["xl4"])).items()
                         if k[1:] == ("l", "5min")})
        if exp == "xl5ext" and ctx_deps and "xl5" in ctx_deps:  # the original fits, same seeds
            summ.update(C.summarize(collect(ctx_deps["xl5"], ["xl5"])))
        S["units"] = {f"{k[0]}|{k[1]}|{k[2]}": {c: {f"{u[0]}|{u[1]}": s for u, s in us.items()}
                                                 for c, us in v.items()} for k, v in summ.items()}
        L += ["Mean over units (seed x path set) of the per-unit mean over episodes "
              "(episode_cvar95: CVaR over the unit's episodes).", ""]
        L += table(summ)
        specs = list(PRIMARY.get(exp, []))
        cs = []
        if exp == "xl3":
            for lab in sorted({k[0] for k in summ}):
                for m in ("max_drawdown", "episode_cvar95"):
                    u = summ[(lab, "m", "hourly")]
                    if "crash" in u and "base" in u:
                        d = AN.paired({k: v for k, v in u["crash"].items()},
                                      {k: v for k, v in u["base"].items()}, m)
                        cs.append(dict(a=lab, b=lab, cond="crash - base", metric=m, **d))
            cs += contrasts(summ, specs)
            L += real_report(out, summ, S)
        elif exp == "xl4":
            for p in ("s", "m", "l"):
                for m in ("is_bps", "net_return"):
                    ua = summ.get(("hrl2@h64T24", p, "5min"), {}).get("base")
                    ub = summ.get(("hrl2@h64T24", p, "hourly"), {}).get("base")
                    if ua and ub:
                        cs.append(dict(a="hrl2 5min", b="hrl2 hourly", cond="base", preset=p,
                                       metric=m, **AN.paired(ua, ub, m)))
        elif exp in ("xl5", "xl5ext"):
            cs += contrasts(summ, specs, "l", "5min")
        else:
            cs += contrasts(summ, specs)
        S["contrasts"] = cs
        L += ["", "## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)", "",
              "| a | b | condition | preset | metric | units | mean diff | 95 % interval |",
              "|---|---|---|---|---|---|---|---|"]
        for c in cs:
            if "note" in c:
                L.append(f"| {c['a']} | {c['b']} | {c['cond']} | | {c['metric']} | - | {c['note']} | |")
            else:
                L.append(f"| {c['a']} | {c['b']} | {c['cond']} | {c.get('preset', 'm')} | {c['metric']} "
                         f"| {c['n']} | {c['mean']:+.5g} | [{c['ci_low']:+.5g}, {c['ci_high']:+.5g}] |")
    if exp in ("xl2", "xl3", "xl4", "xl5", "xl5ext"):
        S["latency"] = latency_report(out, exp, sc)
        if S["latency"]:
            L += ["", f"## Decision latency (batch 1, {device_info()['device_kinds']}, microseconds)", ""]
            for lab, lv in S["latency"].items():
                L.append(f"- {lab}: " + ", ".join(f"{k} p50 {v['p50_us']:.0f} / p99 {v['p99_us']:.0f} "
                                                    f"({v['params']:,} params)" for k, v in lv.items()))
    thr = {}
    for f in sorted((out / "raw").glob("stats_shard*.json")):
        for k, v in json.loads(f.read_text()).items():
            thr.setdefault(k, []).extend(v)
    S["throughput"] = thr
    if thr:
        L += ["", "## Throughput (this run's device; rates exclude compilation)", ""]
        for f in thr.get("fit", []):
            L.append(f"- fit {f['label']} {f['preset']}/{f['mode']}: {f['ticks']:,} ticks, "
                     f"{f['ticks_per_s']:,.0f} ticks/s, compile {f['compile_s']:.1f}s")
        for f in thr.get("eltra_cache", []):
            L.append(f"- ELTRA cache {f['set']}/{f['cond']}/{f['preset']}/{f['eltra']}: "
                     f"{f['windows']:,} windows, {f['windows_per_s']:,.0f}/s (incl. compile)")
        for f in thr.get("eltra_train", []):
            L.append(f"- ELTRA {f['name']}: {f['samples']:,} samples, phase-1 "
                     f"{f['samples_per_s_phase1_incl_val']:,.0f}/s")
    C.write_json(out / "summary.json", S)
    (out / "summary.md").write_text("\n".join(L) + "\n")


def latency_report(out: Path, exp: str, sc) -> dict:
    """p50/p99 wall-clock of one decision per level at batch 1 (M1's profiling.latency), first
    fitted seed of every arm in this run; ELTRA (one window) separately."""
    from m1.nets import gru_hidden, gru_step  # noqa: PLC0415
    from xl.config import n_assets  # noqa: PLC0415
    pre = {"xl2": ["xl2"], "xl3": ["xl3b"], "xl4": ["xl4"], "xl5": ["xl5"], "xl5ext": ["xl5ext"]}[exp]
    rep = {}
    for pfx in pre:
        for f in sorted((out / "raw").glob(f"{pfx}_*_shard0.pkl")):
            r = C.load(f)
            if "params" not in r:
                continue
            spec = A.ARMS[r["arm"]]
            n = n_assets(r["preset"])
            dims = A.obs_dims(spec, n, r["mode"] == "5min")
            key = f"{r['label']} {r['preset']}/{r['mode']}"
            rep[key] = {}
            for lv, p in r["params"].items():
                p0 = jax.tree_util.tree_map(lambda a: jnp.asarray(a[0]), p)
                d = dims[lv]
                o = jnp.zeros((sum(d) if isinstance(d, tuple) else d,))
                if lv != "eoa":
                    h = jnp.zeros((gru_hidden(p0),))
                    stat = latency(lambda h, o, q=p0: gru_step(q, h, o), (h, o), sc.latency_reps)
                else:  # the EOA steps every asset at once (shared weights, per-asset state)
                    h = jnp.zeros((n, gru_hidden(p0)))
                    o = jnp.zeros((n, o.shape[0]))
                    stat = latency(lambda h, o, q=p0: jax.vmap(gru_step, (None, 0, 0))(q, h, o),
                                   (h, o), sc.latency_reps)
                rep[key][lv] = dict(stat, params=A.n_params(p0), flops=policy_forward_flops(p0))
    return rep


# ------------------------------------------------------------------------------------------------
def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=HERE, text=True).strip()
        except Exception:  # noqa: BLE001
            return None
    # On a pod the code arrives as a `git archive` tarball (no .git): the launcher passes the commit.
    return dict(commit=run("rev-parse", "HEAD") or os.environ.get("SOURCE_COMMIT"),
                dirty=bool(run("status", "--porcelain", ".")))


RUNNERS = dict(xl0=run_xl0, xl1=run_xl1, xl2=run_xl2, xl3=run_xl3, xl4lr=run_xl4lr, xl4=run_xl4,
               xl5=run_xl5, xl5ext=run_xl5ext, xl3c=run_xl3c)
DEPS = dict(xl0=(), xl1=(), xl2=("xl1",), xl3=("xl1", "xl2"), xl4lr=("xl1",), xl4=("xl1", "xl4lr"),
            xl5=("xl1", "xl4"), xl5ext=("xl1", "xl4", "xl5"), xl3c=("xl1", "xl2", "xl3"))


def _wait(files, timeout_s: float, what: str) -> None:
    t0 = time.perf_counter()
    while not all(f.exists() for f in files):
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"waiting for {what}: {[str(f) for f in files if not f.exists()][:3]}")
        time.sleep(10)


def manifest_of(exp: str, sc, nshards: int, args, deps: dict) -> dict:
    """What fixes a run's outputs: experiment, scale, shard count, dependencies, and only the
    options that matter to this experiment (so a cut applied later to xl4 does not invalidate the
    pilot's directory)."""
    m = dict(experiment=exp, scale=sc.name, nshards=nshards,
             deps={k: str(v) for k, v in sorted(deps.items())})
    if exp == "xl4":
        m["cells"] = args.cells
    if exp == "xl3":
        m["no_real"] = bool(args.no_real)
    if exp == "xl3c":  # the panel it replays
        from envs_real import data as D  # noqa: PLC0415
        m["data_dir"] = str(D.data_dir().resolve())
        m["dev_only"] = os.environ.get(D.DEV_ONLY_ENV)
    if exp == "xl0":
        m["bench"] = {k: getattr(args, k, None) for k in (
            "bench_envs", "bench_horizon", "bench_updates", "bench_eltra_steps", "bench_arms",
            "bench_presets", "bench_infer_windows", "no_rbg")}
    return m


def check_manifest(out: Path, exp: str, sc, nshards: int, args, deps: dict) -> None:
    """A run directory belongs to one configuration. The first process claims it atomically
    (O_EXCL); every other process, now or on a resume, must present the same manifest. A
    directory with run artifacts but no manifest is refused."""
    m = json.loads(json.dumps(manifest_of(exp, sc, nshards, args, deps)))
    f = out / "manifest.json"
    if not f.exists() and any((out / "raw").glob("*")):
        raise SystemExit(f"{out} holds run artifacts but no manifest; use a new --out")
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(m, indent=1))
        return
    except FileExistsError:
        pass
    for _ in range(50):  # the winner may still be writing
        try:
            old = json.loads(f.read_text())
            break
        except json.JSONDecodeError:
            time.sleep(0.1)
    else:
        raise SystemExit(f"{f}: unreadable manifest")
    if old != m:
        raise SystemExit(f"{out} was started with {old}; refusing to run with {m}. Use a new --out.")


def check_deps(exp: str, sc, deps: dict) -> None:
    """Each dependency is a finished run of the named experiment at the same scale: manifest,
    every shard's completion marker and the merge marker present."""
    for name in DEPS[exp]:
        if name not in deps:
            continue  # missing deps are reported by the experiment when it needs them
        d = deps[name]
        mf = d / "manifest.json"
        if not mf.exists() or not (d / "raw" / "merged").exists():
            raise SystemExit(f"--deps {d}: not a finished run (no manifest or merge marker)")
        m = json.loads(mf.read_text())
        if m["experiment"] != name or m["scale"] != sc.name:
            raise SystemExit(f"--deps {d}: is {m['experiment']} at scale {m['scale']}, "
                             f"needed {name} at scale {sc.name}")
        missing = [k for k in range(int(m.get("nshards", 1)))
                   if not (d / "raw" / f"done_shard{k}").exists()]
        if missing:
            raise SystemExit(f"--deps {d}: shards {missing} did not finish")


def admission(out: Path, exp: str, shard: int, args, budget: dict | None, sub: Path) -> Path:
    """One admission decision per experiment and invocation settings, written by shard 0 and read
    by every shard. The file is keyed by the settings (scale, budget, limit), so a decision taken
    without a budget never blocks the approved restart; an experiment already started in this
    directory is admitted again (a resume) without charging its estimate twice."""
    import hashlib  # noqa: PLC0415
    key = json.dumps([args.scale, budget, args.max_gpu_hours], sort_keys=True)
    adm_f = out / f"admission_{exp}_{hashlib.sha256(key.encode()).hexdigest()[:12]}.json"
    spend_f = out / "spend.json"
    if shard == 0 and not adm_f.exists():
        spent = json.loads(spend_f.read_text())["device_hours"] if spend_f.exists() else 0.0
        if (sub / "manifest.json").exists():
            adm = dict(admit=True, reason="already started in this directory (resume)",
                       spent_device_hours=spent)
        elif args.scale == "full" and exp != "xl0" and budget is None:
            adm = dict(admit=False, reason="the protocol's budget gate: rerun the sizing with "
                       "XL-0's measured rates, apply the cut rules, record an amendment, then "
                       "pass the approved per-experiment estimates with --budget")
        else:
            est = 0.0 if (args.scale != "full" or exp == "xl0") else float(budget.get(exp, float("inf")))
            adm = dict(admit=spent + est <= args.max_gpu_hours, spent_device_hours=spent,
                       estimate_gpu_hours=est, limit=args.max_gpu_hours)
        tmp = out / f"{adm_f.name}.tmp"
        tmp.write_text(json.dumps(adm, indent=1))
        os.replace(tmp, adm_f)
    _wait([adm_f], 24 * 3600, f"admission of {exp}")
    return adm_f


def run_one(exp: str, args, out: Path, deps: dict, cache: Path | None) -> None:
    """Run this shard; shard 0 then waits for every shard's marker and merges. The other shards
    wait for the merge marker, so `--experiment all` can chain experiments across shards."""
    sc = SCALES[args.scale]
    shard, nshards = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
    ctx = C.Ctx(out=out, scale=sc, shard=shard, nshards=nshards, cache=cache, deps=deps)
    check_manifest(out, exp, sc, nshards, args, deps)
    check_deps(exp, sc, deps)
    done = [out / "raw" / f"done_shard{k}" for k in range(nshards)]
    merged = out / "raw" / "merged"
    if args.stage == "all":
        if not done[shard].exists():
            meta = dict(experiment=exp, scale=dataclasses.asdict(sc), git=git_info(),
                        devices=device_info(), python=platform.python_version(), shard=shard,
                        nshards=nshards, deps={k: str(v) for k, v in deps.items()}, xl_seed=XL_SEED,
                        warmup=WARMUP, status=STATUS,
                        started=dt.datetime.now().isoformat(timespec="seconds"))
            (out / f"config{ctx.tag}.json").write_text(json.dumps(meta, indent=1, default=str))
            ctx.log(f"{exp} scale={sc.name} shard {shard}/{nshards} devices={meta['devices']['devices']}")
            t0 = time.perf_counter()
            RUNNERS[exp](ctx, args)
            ctx.log(f"{exp} shard {shard} done in {time.perf_counter() - t0:.0f}s")
            C.write_json(out / "raw" / f"stats{ctx.tag}.json", ctx.stats)
            done[shard].write_text(dt.datetime.now().isoformat())
        if shard != 0:
            _wait([merged], ctx.barrier_timeout_s, f"merge of {exp}")
            return
        _wait(done, ctx.barrier_timeout_s, f"all shards of {exp}")
    missing = [k for k in range(nshards) if not done[k].exists()]
    if missing:
        raise SystemExit(f"{out}: shards {missing} have not finished; nothing merged")
    merge(exp, out, sc, deps)
    merged.write_text(dt.datetime.now().isoformat())
    print(f"-> {out / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, choices=EXPERIMENTS + STANDALONE + ("all",))
    ap.add_argument("--scale", required=True, choices=sorted(SCALES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--deps", type=Path, nargs="*", default=[],
                    help="run directories of prerequisite experiments (their config_shard0.json names them)")
    ap.add_argument("--cache", type=Path, default=None, help="ELTRA-output cache (default <out>/cache)")
    ap.add_argument("--stage", choices=["all", "merge"], default="all",
                    help="all: run this shard (shard 0 then waits for the others and merges); "
                         "merge: only merge finished shards")
    ap.add_argument("--no-real", action="store_true", help="xl3: skip the sim-to-real part")
    ap.add_argument("--cells", nargs="*", default=None, help="xl4: subset, e.g. s/hourly m/5min")
    ap.add_argument("--bench-envs", type=int, default=None)
    ap.add_argument("--bench-horizon", type=int, default=None)
    ap.add_argument("--bench-updates", type=int, default=None)
    ap.add_argument("--bench-eltra-steps", type=int, default=None)
    ap.add_argument("--bench-infer-windows", type=int, default=None)
    ap.add_argument("--bench-arms", nargs="*", default=None)
    ap.add_argument("--bench-presets", nargs="*", default=None)
    ap.add_argument("--no-rbg", action="store_true")
    ap.add_argument("--budget", type=Path, default=None,
                    help="all at full scale: JSON {experiment: approved GPU-h estimate} (after the "
                         "budget amendment); without it the campaign stops after xl0")
    ap.add_argument("--max-gpu-hours", type=float, default=33.7 * 1.2,
                    help="all: stop before an experiment once this many device-hours are spent "
                         "(protocol: target 33.7 GPU-h, +20 %%)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def deps_of(paths_):
        d = {}
        for p in paths_:
            p = p.resolve()
            if not (p / "manifest.json").exists():
                raise SystemExit(f"--deps {p}: no manifest.json (not a run directory)")
            d[json.loads((p / "manifest.json").read_text())["experiment"]] = p
        return d

    if args.experiment != "all":
        run_one(args.experiment, args, out, deps_of(args.deps), args.cache)
        return
    cache = args.cache or out / "cache"
    deps: dict = {}
    shard, nshards = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
    budget = json.loads(args.budget.read_text()) if args.budget else None
    spend_f = out / "spend.json"
    for exp in EXPERIMENTS:
        sub = out / exp
        sub.mkdir(parents=True, exist_ok=True)
        adm_f = admission(out, exp, shard, args, budget, sub)
        adm = json.loads(adm_f.read_text())
        if not adm["admit"]:
            print(f"Not starting {exp}: {adm}")
            return
        t0 = time.perf_counter()
        run_one(exp, args, sub, {k: deps[k] for k in DEPS[exp] if k in deps}, cache)
        if shard == 0:  # shard 0 returns after every shard finished and the merge: whole duration
            spent = json.loads(spend_f.read_text())["device_hours"] if spend_f.exists() else 0.0
            spend_f.write_text(json.dumps(dict(device_hours=spent + nshards * (time.perf_counter() - t0)
                                               / 3600, last=exp), indent=1))
        deps[exp] = sub


if __name__ == "__main__":
    main()
