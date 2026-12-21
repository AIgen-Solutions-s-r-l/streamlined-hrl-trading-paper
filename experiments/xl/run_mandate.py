#!/usr/bin/env python
"""HRL search, mandate task in the XL simulator: one exploration cycle (docs/hrl-search.md,
sections 4.3-4.6, 5.5, 6 and 8.2 row 3). EXPLORATORY: no output of this script is a finding, and
nothing it computes may be reported as an effect size (section 2.1).

    uv run python run_mandate.py --scale {smoke,full,learn} --out <dir> [--stage STAGE]
        [--arms-config cfg.json] [--seeds 0 1 2 3 4] [--no-lr-check]
        [--ledger {production,<path>} --run-id <id> --cycle <cycle>]   # local CPU runs only

Stages:
    all       controls (shard 0), the three-rate learning-rate check on seed 0 (fits spread over
              shards), the fits of every seed and arm (seed mod NSHARDS), evaluation, merge
    controls  only the non-RL controls on the development evaluation set (CPU)
    merge     summary.json / summary.md from raw/ (shard 0 does it at the end of `all`)
    bench     CPU throughput of H and F (one PPO iteration at the full scale's shapes)

Sharding as in XL: one process per GPU, `SHARD` = k, `NSHARDS` = n (`CUDA_VISIBLE_DEVICES=k`), one
shared `--out`. Learning-rate fits are assigned i mod n, seeds s mod n; shards wait for each other
through files. Every fit saves its state at each checkpoint and resumes from it.

Data: pool of seed s = `rl_train` sub-stream 2s; validation = `validation`; development evaluation
set = `eval` sub-stream 0 (one common set for every arm, control and seed). The script refuses the
confirmation stream and seeds >= 1,000,000 (`xl.confirm.check_exploration`); a confirmation attempt
goes through `xl.confirm.open_confirmation` and its own runner, not through this command line.

Selection (identical for H and F): each fit's best checkpoint by pooled validation IS; the learning
rate of each arm by the best checkpoint's validation IS of seed 0's three fits; seed 0's main fit is
its learning-rate fit at the selected rate (same seed, pool and budget).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xl import paths  # noqa: E402,F401
from xl import campaign as C  # noqa: E402
from xl import confirm as CF  # noqa: E402
from xl import ledger as LG  # noqa: E402
from xl import marms as MA  # noqa: E402
from xl import mtask as T  # noqa: E402
from xl.backend import SimBackend  # noqa: E402
from xl.config import EOA_PPO_BUDGET, PPOConfig  # noqa: E402
from xl.market import Need, env_config, env_params, market_path, raw_features  # noqa: E402
from m1.market import Normalizer  # noqa: E402

STATUS = ("EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. "
          "Simulator parameters are illustrative and uncalibrated.")
VARIANTS = {"base": "the programme's task: envs_xl preset m, base condition, default parameters",
            "easy": "learning check only: volatility x 0.1, no jumps, temporary impact x 10, "
                    "participation cap 1 (immediate execution is expensive, waiting is nearly free)"}
EVALS = ("base", "cost2x", "ew")  # the task; doubled costs; the equal-weight (secondary) tape


@dataclass(frozen=True)
class MScale:
    name: str
    preset: str
    n_envs: int
    horizon: int
    fit_hours: int
    checkpoints: tuple[float, ...]
    val_episodes: int
    eval_episodes: int
    seeds: tuple[int, ...]
    lrs: tuple[float, ...] | None = None  # None: the arms configuration's grid
    variant: str = "base"
    epochs: int = 4
    minibatches: int = 4
    norm_episodes: int = 64
    cache_dtype: str = "float16"  # campaign.Ctx compatibility


SCALES = {
    "smoke": MScale("smoke", "m", 4, 168, 2 * 4 * 168, (0.5, 1.0), 4, 4, (0, 1), epochs=1,
                    minibatches=2, norm_episodes=4),
    "full": MScale("full", "m", 128, 168, 10_000_000, (0.2, 0.5, 1.0), 64, 256, (0, 1, 2, 3, 4)),
    "learn": MScale("learn", "s", 16, 48, 400 * 16 * 48, (0.25, 0.5, 0.75, 1.0), 32, 64, (0,),
                    lrs=(1e-3,), variant="easy", norm_episodes=16),
}


# ------------------------------------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------------------------------------
def slice_assets_for(sc: MScale, n: int) -> int:
    """Asset sequences per environment in the slice level's PPO batch (XL's rule: at most
    EOA_PPO_BUDGET decisions per update); the same for H and F."""
    return int(min(n, max(1, EOA_PPO_BUDGET // (sc.n_envs * sc.horizon * 12))))


def arms_cfg(sc: MScale, n: int, path: Path | None) -> MA.ArmsCfg:
    d = json.loads(path.read_text()) if path else {}
    sh = d.setdefault("shared", {})
    sh.setdefault("n_envs", sc.n_envs)
    sh.setdefault("fit_hours", sc.fit_hours)
    sh.setdefault("slice_assets", slice_assets_for(sc, n))
    if sc.lrs is not None:
        sh.setdefault("lrs", list(sc.lrs))
    sh.setdefault("ppo", dataclasses.asdict(PPOConfig(epochs=sc.epochs, minibatches=sc.minibatches)))
    return MA.cfg_from_dict(d)


def variant_params(pe, variant: str):
    if variant == "base":
        return pe
    if variant == "easy":
        return pe._replace(sigma=pe.sigma * 0.1, lam=pe.lam * 0.0, eta=pe.eta * 10.0,
                           participation=jnp.asarray(1.0, jnp.float32))
    raise ValueError(variant)


def setup(sc: MScale):
    rc = T.task_rc(sc.preset, n_envs=sc.n_envs, horizon=sc.horizon)
    pe = variant_params(T.task_params(env_params(rc)), sc.variant)
    return rc, pe, SimBackend(rc)


def data_sets(sc: MScale, seeds, n_updates: int) -> dict:
    ch = lambda n: C._chunk(n, sc)  # noqa: E731
    sets = {"val": C.DataSet("val", "validation", None, "base", sc.val_episodes, ch(sc.val_episodes)),
            "dev": C.DataSet("dev", "eval", 0, "base", sc.eval_episodes, ch(sc.eval_episodes))}
    for s in seeds:
        sets[f"pool{s}"] = C.DataSet(f"train_s{s}", "rl_train", 2 * int(s), "base",
                                     n_updates * sc.n_envs, sc.n_envs)
    return sets


def fit_normalizer(sc: MScale, rc, pe) -> Normalizer:
    """M1's feature standardisation for the mandate task, fitted on XL's `norm` stream (bars
    after the features' look-back; one statistic per feature over every asset). Deterministic, so
    every shard computes the same numbers."""
    from m1.features import FEATURE_LOOKBACK  # noqa: PLC0415
    cfg = env_config(rc)
    keys = jax.vmap(lambda e: jax.random.fold_in(C.split_key("norm"), e))(jnp.arange(sc.norm_episodes))

    def one(k):
        path, _ = market_path(k, cfg, pe, rc.n_bars())
        return raw_features(path)[:, FEATURE_LOOKBACK:]  # [N, n, 50]
    f = np.asarray(jax.jit(jax.vmap(one))(keys), np.float64).reshape(-1, 50)
    mu, sd = f.mean(0), f.std(0)
    return Normalizer(jnp.asarray(mu, jnp.float32), jnp.asarray(np.where(sd > 1e-8, sd, 1.0), jnp.float32))


def need_of(cfg: MA.ArmsCfg | None) -> Need:
    if cfg is None:
        return Need()
    return Need(feats=cfg.shared.inputs == "feats", skb=cfg.shared.inputs == "eltra")


def load_eltra_dep(path: Path | None):
    if path is None:
        return None
    from xl.config import eltra_cfg  # noqa: PLC0415
    from m1.eltra import EltraState  # noqa: PLC0415
    fs = sorted((path / "raw").glob("xl1_h64T24_s0_vol_shard*.pkl"))
    if not fs:
        raise SystemExit(f"ELTRA h64T24_s0_vol not found in {path}")
    r = C.load(fs[0])
    return C.EltraRef("h64T24_s0_vol", EltraState(*jax.tree_util.tree_map(jnp.asarray, r["state"])),
                      eltra_cfg(64, 24))


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
def pe_for(pe, ev: str):
    return T.cost_scale(pe, 2.0) if ev == "cost2x" else pe


def tape_for(ev: str) -> str:
    return "equal_weight" if ev == "ew" else "mandate"


def _parents_np(out, i=None) -> dict:
    p = out.parents if i is None else jax.tree_util.tree_map(lambda a: a[i], out.parents)
    return {f: np.asarray(getattr(p, f)) for f in T.Parents._fields}


def _concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def evaluate(ctx, rc, pe, be, ds, need, norm, eref, evs=EVALS, arm=None, params=None, seeds=(0,),
             control=None, key=None) -> dict:
    """{(seed, ev): {'parents': {...}, 'gross_bound', 'bad', 'decisions', 'episodes'}}."""
    if control is None:
        CF.check_eval(seeds, [ds])
    else:
        CF.check_eval_baseline([ds])
    key = jax.random.PRNGKey(5) if key is None else key
    res = {}
    for ev in evs:
        fn = MA.make_eval(arm, be, pe_for(pe, ev), tape_for(ev), control)
        f = jax.jit(fn) if control is not None else jax.jit(jax.vmap(fn, in_axes=(0, None, None)))
        parts = {s: [] for s in seeds}
        flags = {s: dict(gross_bound=0, bad=0, decisions=0.0, episodes=0) for s in seeds}
        for b in range(ds.n_blocks):
            ep = C.load_block(ctx, rc, pe, ds, b, need, eref, norm)
            out = f(params, ep, jax.random.fold_in(key, b)) if control is None else \
                f(None, ep, jax.random.fold_in(key, b))
            for i, s in enumerate(seeds):
                o = out if control is not None else jax.tree_util.tree_map(lambda a: a[i], out)
                parts[s].append(_parents_np(o))
                flags[s]["gross_bound"] += int(np.asarray(o.gross_bound).sum())
                flags[s]["bad"] += int(np.asarray(o.bad).sum())
                flags[s]["decisions"] += float(np.asarray(o.decisions).sum())
                flags[s]["episodes"] += int(np.asarray(o.bad).shape[0])
        for s in seeds:
            res[(s, ev)] = dict(parents=_concat(parts[s]), **flags[s])
    return res


def run_controls(ctx, sc, rc, pe, be, sets) -> None:
    f = ctx.out / "raw" / "controls.pkl"
    if f.exists():
        return
    t0 = time.perf_counter()
    out = {}
    for c in T.CONTROLS:
        t1 = time.perf_counter()
        out[c] = evaluate(ctx, rc, pe, be, sets["dev"], Need(), None, None, control=c)
        ctx.log(f"control {c}: dev IS {T.pooled_is(T.parents_np(_wrap(out[c][(0, 'base')]))):.3f} bp "
                f"({time.perf_counter() - t1:.1f}s)")
    C.save(dict(results=out, wall_s=time.perf_counter() - t0), f)


def _wrap(r: dict) -> dict:
    """The stored per-parent arrays of a result (what `mtask.parents_np` reads)."""
    return r["parents"]


# ------------------------------------------------------------------------------------------------
# Fit (checkpoints, resume, validation selection)
# ------------------------------------------------------------------------------------------------
def n_updates_for(sh: MA.Shared, rc) -> int:
    return max(1, int(round(sh.fit_hours / (sh.n_envs * rc.horizon))))


def ckpt_updates(sc: MScale, n_updates: int) -> list[int]:
    return sorted({max(1, int(round(f * n_updates))) for f in sc.checkpoints})


def val_is(ctx, rc, pe, be, arm, params, seeds, ds, need, norm, eref) -> dict:
    r = evaluate(ctx, rc, pe, be, ds, need, norm, eref, evs=("base",), arm=arm, params=params,
                 seeds=seeds)
    out = {}
    for s in seeds:
        x = r[(s, "base")]
        v = T.pooled_is(T.parents_np(_wrap(x)))
        out[s] = float("inf") if (x["bad"] or not math.isfinite(v)) else v
    return out


def fit(ctx, label, arm, rc, pe, be, pool, val, seeds, lr, n_updates, ckpts, need, norm, eref,
        auth=None) -> dict:
    """PPO on pool blocks 0 .. n_updates - 1 for `seeds` (vmapped). Validation at each checkpoint;
    each seed keeps its best checkpoint (pooled validation IS). Resumes from `ckpt_<label>.pkl`."""
    CF.check_fit(seeds, pool, val, auth)
    S = len(seeds)
    cf = ctx.out / "raw" / f"ckpt_{label}.pkl"
    pkeys = jnp.stack([jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 4242), s)
                       for s in seeds])
    lrs = jnp.full((S,), lr, jnp.float32)
    if cf.exists():
        st = C.load(cf)
        params = jax.tree_util.tree_map(jnp.asarray, st["params"])
        opt = jax.tree_util.tree_map(jnp.asarray, st["opt"])
        start, curve, best, logs = st["update"], st["curve"], st["best"], st["logs"]
        ctx.log(f"  {label}: resuming at update {start}")
    else:
        params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pkeys, lrs)
        start, curve, logs = 0, [], []
        best = {s: dict(val_is=float("inf"), update=0, params=None) for s in seeds}
    if start == 0 and not curve:  # the initial policies, for reference (never selected)
        v = val_is(ctx, rc, pe, be, arm, params, seeds, val, need, norm, eref)
        curve.append(dict(update=0, hours=0, val_is=v, initial=True))
    upd = jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))
    wall, t_comp, comp = 0.0, 0.0, None
    for u in range(start, n_updates):
        ep = C.load_block(ctx, rc, pe, pool, u, need, eref, norm)
        if comp is None:
            t0 = time.perf_counter()
            comp = upd.lower(params, opt, ep, pkeys, jnp.int32(u), lrs).compile()
            t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        params, opt, lg = comp(params, opt, ep, pkeys, jnp.int32(u), lrs)
        jax.block_until_ready(params)
        wall += time.perf_counter() - t0
        logs.append(dict(update=u, train_is_bp=np.asarray(lg["train_is_bp"]).tolist(),
                         bad=np.asarray(lg["bad"]).tolist()))
        if u + 1 in ckpts:
            v = val_is(ctx, rc, pe, be, arm, params, seeds, val, need, norm, eref)
            curve.append(dict(update=u + 1, hours=(u + 1) * rc.n_envs * rc.horizon, val_is=v))
            for i, s in enumerate(seeds):
                if v[s] < best[s]["val_is"]:
                    best[s] = dict(val_is=v[s], update=u + 1,
                                   params=C.to_np(jax.tree_util.tree_map(lambda a: a[i], params)))
            C.save(dict(params=params, opt=opt, update=u + 1, curve=curve, best=best, logs=logs), cf)
            ctx.log(f"  {label} checkpoint {u + 1}/{n_updates}: validation IS "
                    + ", ".join(f"s{s} {v[s]:.3f}" for s in seeds) + " bp")
    finite = {s: best[s]["params"] is not None for s in seeds}
    ticks = (n_updates - start) * rc.n_envs * rc.horizon * S
    ctx.add_stat("fit", label=label, arm=arm.name, seeds=list(seeds), lr=lr, updates=n_updates,
                 wall_s=wall, compile_s=t_comp, ticks=ticks, ticks_per_s=ticks / max(wall, 1e-9))
    ctx.log(f"fit {label}: {ticks:,} simulated hours in {wall:.1f}s, compile {t_comp:.1f}s")
    return dict(label=label, arm=arm.name, seeds=list(seeds), lr=lr, curve=curve,
                best={s: dict(val_is=best[s]["val_is"], update=best[s]["update"]) for s in seeds},
                params={s: best[s]["params"] for s in seeds}, selected_finite=finite, logs=logs,
                n_updates=n_updates, wall_s=wall, compile_s=t_comp)


# ------------------------------------------------------------------------------------------------
# Campaign
# ------------------------------------------------------------------------------------------------
def _wait(files, timeout_s: float, what: str) -> None:
    t0 = time.perf_counter()
    while not all(Path(f).exists() for f in files):
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"{what}: missing {[str(f) for f in files if not Path(f).exists()][:3]}")
        time.sleep(5)


def lr_label(arm: str, lr: float, seed: int) -> str:
    return f"{arm}_lr{lr:g}_s{seed}"


def run_all(ctx, sc, args, cfg, rc, pe, be, norm, eref) -> None:
    seeds = list(args.seeds if args.seeds is not None else sc.seeds)
    h_arm, f_arm, _ = MA.make_arms(cfg, be.n)
    arms = {"H": h_arm, "F": f_arm}
    n_up = n_updates_for(cfg.shared, rc)
    ck = ckpt_updates(sc, n_up)
    sets = data_sets(sc, seeds, n_up)
    CF.check_exploration(seeds, list(sets.values()))
    need = need_of(cfg)
    raw = ctx.out / "raw"
    if ctx.shard == 0:
        run_controls(ctx, sc, rc, pe, be, sets)
    lrs = list(cfg.shared.lrs)
    s0 = seeds[0]
    # learning-rate check: every (arm, rate) on the first seed, spread over shards
    items = [(a, lr) for a in ("H", "F") for lr in lrs] if args.lr_check and len(lrs) > 1 else []
    for i, (a, lr) in enumerate(items):
        lab = lr_label(a, lr, s0)
        if ctx.mine(i) and not (raw / f"fit_{lab}.pkl").exists():
            r = fit(ctx, lab, arms[a], rc, pe, be, sets[f"pool{s0}"], sets["val"], [s0], lr, n_up,
                    ck, need, norm, eref)
            C.save(r, raw / f"fit_{lab}.pkl")
    _wait([raw / f"fit_{lr_label(a, lr, s0)}.pkl" for a, lr in items], ctx.barrier_timeout_s,
          "learning-rate check")
    sel = {}
    for a in ("H", "F"):
        if items:
            v = {lr: C.load(raw / f"fit_{lr_label(a, lr, s0)}.pkl")["best"][s0]["val_is"] for lr in lrs}
            sel[a] = dict(lr=min(lrs, key=lambda x: (v[x], x)), val_is=v)
        else:
            sel[a] = dict(lr=lrs[len(lrs) // 2], val_is=None)
    if ctx.shard == 0:
        C.write_json(ctx.out / "lr_selection.json", sel)
    # fits and evaluation of this shard's seeds
    for s in ctx.my_seeds(seeds):
        for a in ("H", "F"):
            lr = sel[a]["lr"]
            lab = lr_label(a, lr, s)
            ff = raw / f"fit_{lab}.pkl"
            if not ff.exists():
                r = fit(ctx, lab, arms[a], rc, pe, be, sets[f"pool{s}"], sets["val"], [s], lr, n_up,
                        ck, need, norm, eref)
                C.save(r, ff)
            ef = raw / f"eval_{a}_s{s}.pkl"
            if ef.exists():
                continue
            r = C.load(ff)
            p = r["params"][s]
            if p is None:  # no finite checkpoint: the fit diverged; recorded as such
                C.save(dict(arm=a, seed=s, lr=lr, diverged=True), ef)
                continue
            params = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], p)
            t0 = time.perf_counter()
            res = evaluate(ctx, rc, pe, be, sets["dev"], need, norm, eref, arm=arms[a],
                           params=params, seeds=[s])
            C.save(dict(arm=a, seed=s, lr=lr, diverged=False, results=res,
                        wall_s=time.perf_counter() - t0, best=r["best"][s]), ef)
            ctx.log(f"eval {a} seed {s}: dev IS {T.pooled_is(T.parents_np(_wrap(res[(s, 'base')]))):.3f} bp")
    (raw / f"done_shard{ctx.shard}").write_text(dt.datetime.now().isoformat())
    if ctx.shard == 0:
        _wait([raw / f"done_shard{k}" for k in range(ctx.nshards)], ctx.barrier_timeout_s, "shards")
        merge(ctx.out, sc, cfg, seeds, be.n)


# ------------------------------------------------------------------------------------------------
# Merge: the summary (descriptive)
# ------------------------------------------------------------------------------------------------
def _d(r) -> dict:
    return T.parents_np(_wrap(r))


def merge(out: Path, sc: MScale, cfg: MA.ArmsCfg, seeds, n: int) -> dict:
    raw = out / "raw"
    ctrl = C.load(raw / "controls.pkl")["results"]
    cd = {c: {ev: _d(ctrl[c][(0, ev)]) for ev in EVALS} for c in T.CONTROLS}
    is_c = {c: {ev: T.pooled_is(cd[c][ev]) for ev in EVALS} for c in T.CONTROLS}
    twap_ex = T.pooled_is(cd["twap"]["base"], ex_fee=True)
    mre = T.mre(twap_ex)
    arm_res = {a: {} for a in ("H", "F")}
    diverged = []
    for a in ("H", "F"):
        for s in seeds:
            r = C.load(raw / f"eval_{a}_s{s}.pkl")
            if r.get("diverged"):
                diverged.append((a, s))
                continue
            arm_res[a][s] = r
    ok = [s for s in seeds if s in arm_res["H"] and s in arm_res["F"]]
    # one tape for everyone (checked, not assumed)
    ref = cd["twap"]
    tape_ok = True
    for ev in EVALS:
        for x in [cd[c][ev] for c in T.CONTROLS] + [_d(arm_res[a][s]["results"][(s, ev)])
                                                   for a in ("H", "F") for s in ok]:
            tape_ok &= bool(np.array_equal(x["q"], ref[ev]["q"]) and np.array_equal(x["B"], ref[ev]["B"]))
    unit = {}
    for s in ok:
        u = {}
        for ev in EVALS:
            h = _d(arm_res["H"][s]["results"][(s, ev)])
            f = _d(arm_res["F"][s]["results"][(s, ev)])
            u[ev] = dict(is_h=T.pooled_is(h), is_f=T.pooled_is(f),
                         d=T.pooled_is(f) - T.pooled_is(h),
                         d_cost=T.pooled_is(f, part="cost") - T.pooled_is(h, part="cost"),
                         d_timing=T.pooled_is(f, part="timing") - T.pooled_is(h, part="timing"),
                         h=T.summary(h), f=T.summary(f))
        unit[s] = u
    mean = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")  # noqa: E731
    sd = lambda xs: float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan")  # noqa: E731
    D = [unit[s]["base"]["d"] for s in ok]
    agg = dict(n_units=len(ok), mean_d=mean(D), sd_d=sd(D), d_by_seed={s: unit[s]["base"]["d"] for s in ok},
               mean_d_cost=mean([unit[s]["base"]["d_cost"] for s in ok]),
               mean_d_timing=mean([unit[s]["base"]["d_timing"] for s in ok]),
               mean_d_cost2x=mean([unit[s]["cost2x"]["d"] for s in ok]),
               mean_d_ew=mean([unit[s]["ew"]["d"] for s in ok]),
               mean_is_h=mean([unit[s]["base"]["is_h"] for s in ok]),
               mean_is_f=mean([unit[s]["base"]["is_f"] for s in ok]))
    # N1-N5 (section 5.5), descriptively
    n_conds = {}
    if ok:
        hb = _concat([_d(arm_res["H"][s]["results"][(s, "base")]) for s in ok])
        fb = _concat([_d(arm_res["F"][s]["results"][(s, "base")]) for s in ok])
        tw = cd["twap"]["base"]
        hb["directive"] = np.concatenate([_d(arm_res["H"][s]["results"][(s, "base")])["directive"]
                                          + i * (tw["directive"].max() + 1) for i, s in enumerate(ok)])
        fb["directive"] = hb["directive"].copy()
        terc = T.adv_terciles(tw)
        n1 = dict(all=T.unfilled_frac(hb) <= T.unfilled_frac(tw) + 0.01)
        for t in range(3):
            n1[f"tercile{t}"] = (T.unfilled_frac(hb, np.tile(terc == t, len(ok)))
                                 <= T.unfilled_frac(tw, terc == t) + 0.01)
        cv_h, cv_f = T.cvar95(T.directive_is(hb)), T.cvar95(T.directive_is(fb))
        n_conds = dict(
            n1_completion=dict(holds=all(n1.values()), parts=n1,
                               h_unfilled=T.unfilled_frac(hb), twap_unfilled=T.unfilled_frac(tw)),
            n2_beats_controls=dict(holds=all(agg["mean_is_h"] < is_c[c]["base"] for c in T.CONTROLS),
                                   h=agg["mean_is_h"], controls={c: is_c[c]["base"] for c in T.CONTROLS}),
            n3_flat_competent=dict(holds=agg["mean_is_f"] <= is_c["twap"]["base"] + mre,
                                   f=agg["mean_is_f"], bound=is_c["twap"]["base"] + mre),
            n4_tail=dict(holds=cv_h <= cv_f + mre, cvar95_h=cv_h, cvar95_f=cv_f),
            n5_cost_not_timing=dict(holds=agg["mean_d_cost"] >= 0.5 * agg["mean_d"],
                                    mean_d_cost=agg["mean_d_cost"], mean_d=agg["mean_d"]),
            doubled_costs=dict(holds=agg["mean_d_cost2x"] > 0, mean_d_cost2x=agg["mean_d_cost2x"]),
            mre_reached=dict(holds=agg["mean_d"] >= mre, mean_d=agg["mean_d"], mre=mre))
    flags = {f"{a}_s{s}": dict(gross_bound=arm_res[a][s]["results"][(s, "base")]["gross_bound"],
                                bad=arm_res[a][s]["results"][(s, "base")]["bad"])
             for a in ("H", "F") for s in ok}
    flags.update({c: dict(gross_bound=ctrl[c][(0, "base")]["gross_bound"],
                          bad=ctrl[c][(0, "base")]["bad"]) for c in T.CONTROLS})
    dec = {a: mean([arm_res[a][s]["results"][(s, "base")]["decisions"]
                    / (arm_res[a][s]["results"][(s, "base")]["episodes"] * sc.horizon / 24) for s in ok])
           for a in ("H", "F")}
    _, _, pinfo = MA.make_arms(cfg, n)
    summ = dict(status=STATUS + (" SMOKE RUN: NOT A RESULT." if sc.name == "smoke" else ""),
                scale=sc.name, variant=sc.variant, seeds=list(seeds), units_ok=ok, diverged=diverged,
                tape_identical=tape_ok, mre_dev=mre, twap_is_ex_fee=twap_ex,
                controls={c: dict(is_bp=is_c[c], summary=T.summary(cd[c]["base"])) for c in T.CONTROLS},
                aggregate=agg, units=unit, conditions=n_conds, flags=flags, decisions_per_day=dec,
                params=pinfo, parity=MA.parity_list(cfg, n),
                lr_selection=json.loads((out / "lr_selection.json").read_text())
                if (out / "lr_selection.json").exists() else None,
                fits=_fits(raw))
    C.write_json(out / "summary.json", summ)
    (out / "summary.md").write_text("\n".join(summary_md(summ)) + "\n")
    return summ


def _fits(raw: Path) -> dict:
    out = {}
    for p in sorted(raw.glob("fit_*.pkl")):
        r = C.load(p)
        out[p.stem] = dict(arm=r["arm"], lr=r["lr"], best=r["best"], curve=r["curve"],
                           wall_s=r["wall_s"], n_updates=r["n_updates"])
    return out


def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def summary_md(s: dict) -> list[str]:
    a = s["aggregate"]
    L = [f"# Mandate task, simulator: exploration summary ({s['scale']}, variant {s['variant']})", "",
         f"**{s['status']}**", "",
         f"Tape identical for every arm and control: {s['tape_identical']}. "
         f"Units (seeds) complete: {s['units_ok']}; diverged fits: {s['diverged']}.", "",
         "## Controls on the development evaluation set (bp of arrival notional)", "",
         "| control | IS | IS ex-fee | cost | timing | unfilled before settlement | IS, costs x 2 | IS, equal-weight tape |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, v in s["controls"].items():
        m = v["summary"]
        L.append(f"| {c} | {_f(m['is_bp'])} | {_f(m['is_ex_fee_bp'])} | {_f(m['is_cost_bp'])} | "
                 f"{_f(m['is_timing_bp'])} | {_f(100 * m['unfilled_frac'], 2)} % | "
                 f"{_f(v['is_bp']['cost2x'])} | {_f(v['is_bp']['ew'])} |")
    L += ["", f"`MRE_dev` = max(1 bp, 0.10 x {_f(s['twap_is_ex_fee'])}) = **{_f(s['mre_dev'])} bp**", "",
          "## H against F (exploratory, descriptive: no test, no effect size)", "",
          f"D = IS(F) - IS(H), per seed pooled over its parents: mean {_f(a['mean_d'])} bp, "
          f"SD {_f(a['sd_d'])}, n = {a['n_units']}; cost part {_f(a['mean_d_cost'])}, timing part "
          f"{_f(a['mean_d_timing'])}; doubled costs {_f(a['mean_d_cost2x'])}; equal-weight tape "
          f"{_f(a['mean_d_ew'])}. Mean IS: H {_f(a['mean_is_h'])}, F {_f(a['mean_is_f'])}.", "",
          "| seed | IS H | IS F | D | D cost | D timing | D costs x 2 | D equal-weight |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sd_, u in s["units"].items():
        L.append(f"| {sd_} | {_f(u['base']['is_h'])} | {_f(u['base']['is_f'])} | {_f(u['base']['d'])} | "
                 f"{_f(u['base']['d_cost'])} | {_f(u['base']['d_timing'])} | {_f(u['cost2x']['d'])} | "
                 f"{_f(u['ew']['d'])} |")
    L += ["", "Conditions of section 5.5 (point values on development data; they decide nothing here):", ""]
    for k, v in s["conditions"].items():
        L.append(f"- {k}: {v['holds']} " + json.dumps({x: y for x, y in v.items() if x != 'holds'},
                                                        default=str))
    L += ["", f"Decisions per day: {json.dumps(s['decisions_per_day'])}. Parameters: "
              f"{json.dumps(s['params'])}. Flags (gross cap bound / non-finite episodes): "
              f"{json.dumps(s['flags'])}.", "",
          "## Change parity (section 4.4)", ""]
    L += MA.parity_lines_rows(s["parity"])
    return L


# ------------------------------------------------------------------------------------------------
# Throughput
# ------------------------------------------------------------------------------------------------
def bench(ctx, sc, cfg, args) -> dict:
    """One PPO iteration of H and F at the full scale's shapes except the number of environments
    (`--bench-envs`), after compilation; median of `--bench-reps`."""
    full = SCALES["full"]
    b_sc = dataclasses.replace(full, n_envs=args.bench_envs)
    rc, pe, be = setup(b_sc)
    cfgb = arms_cfg(full, be.n, args.arms_config)
    cfgb = dataclasses.replace(cfgb, shared=dataclasses.replace(cfgb.shared, n_envs=args.bench_envs))
    norm = Normalizer(jnp.zeros(50), jnp.ones(50))
    pool = C.DataSet("bench", "rl_train", 999, "base", args.bench_envs * (args.bench_reps + 1),
                     args.bench_envs)
    CF.check_exploration([0], [pool])
    h_arm, f_arm, pinfo = MA.make_arms(cfgb, be.n)
    out = dict(host=platform.node(), cpu_count=os.cpu_count(), backend=jax.default_backend(),
               n_envs=args.bench_envs, horizon=rc.horizon, slice_assets=cfgb.shared.slice_assets,
               params=pinfo, arms={})
    for arm in (h_arm, f_arm):
        pk = jax.random.PRNGKey(0)[None]
        lr = jnp.full((1,), 3e-4)
        params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pk, lr)
        upd = jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))
        ep = C.load_block(ctx, rc, pe, pool, 0, need_of(cfgb), None, norm)
        t0 = time.perf_counter()
        comp = upd.lower(params, opt, ep, pk, jnp.int32(0), lr).compile()
        t_c = time.perf_counter() - t0
        ts, tm = [], []
        for u in range(args.bench_reps):
            t0 = time.perf_counter()
            ep = C.load_block(ctx, rc, pe, pool, u + 1, need_of(cfgb), None, norm)
            jax.block_until_ready(ep)
            tm.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            params, opt, _ = comp(params, opt, ep, pk, jnp.int32(u), lr)
            jax.block_until_ready(params)
            ts.append(time.perf_counter() - t0)
        ticks = args.bench_envs * rc.horizon
        out["arms"][arm.name] = dict(compile_s=t_c, update_s=float(np.median(ts)),
                                     market_s=float(np.median(tm)),
                                     ticks_per_s=ticks / float(np.median(ts)),
                                     ticks_per_s_total=ticks / float(np.median(ts) + np.median(tm)))
        ctx.log(f"bench {arm.name}: {out['arms'][arm.name]}")
    out["gpu_estimate"] = gpu_estimate(out)
    C.write_json(ctx.out / "bench.json", out)
    return out


# GPU planning model of docs/xl-sizing.md, section 3 (not measured): M1's recurrent-EOA hrl2 on an
# RTX 4090 at 384 environments ran 0.347M env-steps/s and 45,591 on the sizing host's CPU.
M1_GPU_HRL2, M1_CPU_HRL2 = 347_000.0, 45_591.0


def gpu_estimate(b: dict, fit_hours: int = 10_000_000, seeds: int = 5, n_rates: int = 3,
                 gpus: int = 5, usd_per_gpu_h: float = LG.PLANNING_USD_PER_GPU_H,
                 eval_overhead: float = 0.15) -> dict:
    """One simulator cycle (section 8.2, row 3): H and F x `seeds` fits of `fit_hours`, the
    three-rate check on one seed (its selected fit is seed 0's main fit), evaluation and overhead
    as a fraction of fit time. Ceilings per arm: CPU ratio (M1's GPU rate x this CPU rate / M1's
    CPU rate) and latency (M1's GPU rate x 128 / 384 environments / 12 sequential slice steps per
    simulated hour); the lower is used."""
    rates = {}
    for a, r in b["arms"].items():
        cpu = M1_GPU_HRL2 * r["ticks_per_s_total"] / M1_CPU_HRL2
        lat = M1_GPU_HRL2 * (128 / 384) / 12
        rates[a] = dict(cpu_ratio=cpu, latency=lat, used=min(cpu, lat))
    fits = {a: (seeds - 1) + n_rates for a in rates}  # seed 0's main fit is its rate-check fit
    gpu_h = sum(fits[a] * fit_hours / rates[a]["used"] / 3600 for a in rates) * (1 + eval_overhead)
    # wall time on one pod: every GPU runs its share in parallel (rate fits i mod G, seeds s mod G)
    per_gpu = [0.0] * gpus
    items = [(a, i) for a in rates for i in range(n_rates)]
    for i, (a, _) in enumerate(items):
        per_gpu[i % gpus] += fit_hours / rates[a]["used"] / 3600
    for s in range(1, seeds):
        for a in rates:
            per_gpu[s % gpus] += fit_hours / rates[a]["used"] / 3600
    wall = max(per_gpu) * (1 + eval_overhead)
    return dict(rates=rates, fits=fits, gpu_hours_work=gpu_h, pod_wall_h=wall,
                pod_billed_gpu_h=wall * gpus, usd=wall * gpus * usd_per_gpu_h,
                assumptions=f"fit {fit_hours:,} h, {seeds} seeds, {n_rates} rates on seed 0, "
                            f"{gpus} GPUs, eval and overhead +{eval_overhead:.0%}, "
                            f"{usd_per_gpu_h} USD/GPU-h; NOT MEASURED ON A GPU")


# ------------------------------------------------------------------------------------------------
# Ledger (local CPU runs)
# ------------------------------------------------------------------------------------------------
def ledger_path(arg):
    if arg is None:
        return None
    return LG.DEFAULT_LEDGER if arg == "production" else Path(arg)


def outcome_of(out: Path, stage: str) -> dict:
    if stage == "controls":
        r = C.load(out / "raw" / "controls.pkl")["results"]
        d = {c: _d(r[c][(0, "base")]) for c in T.CONTROLS}
        twap_ex = T.pooled_is(d["twap"], ex_fee=True)
        return dict(controls_is_bp={c: T.pooled_is(d[c]) for c in T.CONTROLS},
                    twap_is_ex_fee_bp=twap_ex, mre_dev_bp=T.mre(twap_ex),
                    summary=str(out / "controls.json"))
    s = json.loads((out / "summary.json").read_text())
    return dict(mean_d=s["aggregate"]["mean_d"], mre_dev=s["mre_dev"], units=s["units_ok"],
                summary=str(out / "summary.json"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", required=True, choices=sorted(SCALES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["all", "controls", "merge", "bench"], default="all")
    ap.add_argument("--arms-config", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--no-lr-check", dest="lr_check", action="store_false")
    ap.add_argument("--xl1", type=Path, default=None, help="XL-1 run (ELTRA inputs)")
    ap.add_argument("--bench-envs", type=int, default=16)
    ap.add_argument("--bench-reps", type=int, default=3)
    ap.add_argument("--ledger", default=None, help="'production' or a path (local CPU runs only)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--cycle", default=None)
    ap.add_argument("--note", default=None)
    args = ap.parse_args(argv)
    sc = SCALES[args.scale]
    shard, nshards = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = C.Ctx(out=args.out, scale=sc, shard=shard, nshards=nshards)
    rc, pe, be = setup(sc)
    cfg = arms_cfg(sc, be.n, args.arms_config)
    seeds = list(args.seeds if args.seeds is not None else sc.seeds)
    CF.check_exploration(seeds, [])
    lg = ledger_path(args.ledger)
    row = None
    if lg is not None:
        if jax.default_backend() != "cpu" or nshards != 1:
            raise SystemExit("--ledger is for local CPU runs; GPU pods are reserved and closed by "
                             "tools/hrl_ledger.py with the launcher's billed hours")
        if not args.run_id or not args.cycle:
            raise SystemExit("--ledger needs --run-id and --cycle")
        row = LG.reserve(args.run_id, args.cycle, 0.0, path=lg, commit=LG.git_commit(False),
                         config=dict(script="experiments/xl/run_mandate.py", stage=args.stage,
                                     scale=sc.name, variant=sc.variant, arms=MA.cfg_to_dict(cfg)),
                         seeds=seeds if args.stage != "controls" else [],
                         data=dict(streams=dict(pools="rl_train sub-streams 2s", val="validation",
                                                dev="eval sub-stream 0"),
                                   dev_episodes=sc.eval_episodes, horizon=sc.horizon),
                         note=args.note or "local CPU run; nothing billed")
    if shard == 0:
        C.write_json(args.out / "config.json", dict(
            argv=sys.argv, scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg), status=STATUS,
            commit=LG.git_commit(False), nshards=nshards, jax=jax.__version__,
            backend=jax.default_backend(), variant=VARIANTS[sc.variant]))
        print("\n".join(MA.parity_lines(cfg, be.n)), flush=True)
    t0 = time.perf_counter()
    try:
        norm = fit_normalizer(sc, rc, pe) if cfg.shared.inputs == "feats" and args.stage != "controls" else None
        eref = load_eltra_dep(args.xl1) if cfg.shared.inputs == "eltra" else None
        if cfg.shared.inputs == "eltra" and eref is None:
            raise SystemExit("inputs 'eltra' need --xl1 <XL-1 run>")
        if args.stage == "controls":
            sets = data_sets(sc, [], 1)
            CF.check_exploration([], list(sets.values()))
            run_controls(ctx, sc, rc, pe, be, sets)
            r = C.load(args.out / "raw" / "controls.pkl")["results"]
            js = {c: dict(is_bp={ev: T.pooled_is(_d(r[c][(0, ev)])) for ev in EVALS},
                          summary=T.summary(_d(r[c][(0, "base")])),
                          gross_bound=r[c][(0, "base")]["gross_bound"], bad=r[c][(0, "base")]["bad"])
                  for c in T.CONTROLS}
            twap_ex = T.pooled_is(_d(r["twap"][(0, "base")]), ex_fee=True)
            C.write_json(args.out / "controls.json", dict(status=STATUS, controls=js,
                                                          twap_is_ex_fee_bp=twap_ex,
                                                          mre_dev_bp=T.mre(twap_ex),
                                                          episodes=sc.eval_episodes))
        elif args.stage == "merge":
            merge(args.out, sc, cfg, seeds, be.n)
        elif args.stage == "bench":
            bench(ctx, sc, cfg, args)
        else:
            run_all(ctx, sc, args, cfg, rc, pe, be, norm, eref)
        C.write_json(args.out / f"stats_shard{shard}.json", dict(ctx.stats, wall_s=time.perf_counter() - t0))
    except KeyboardInterrupt:
        if row:
            LG.close(row["row_id"], "abandoned", gpu_hours=0.0, usd=0.0, outcome=None, path=lg,
                     reason="interrupted by the operator")
        raise
    except BaseException as e:
        if row:
            LG.close(row["row_id"], "failed", gpu_hours=0.0, usd=0.0, outcome=None, path=lg,
                     reason=f"{type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc()
        return 1
    if row:
        LG.close(row["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=lg,
                 outcome=outcome_of(args.out, args.stage) if args.stage in ("controls", "all", "merge") else
                 dict(bench=str(args.out / "bench.json")),
                 compute=f"local {jax.default_backend()} ({platform.node()}), not billed",
                 wall_s=time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
