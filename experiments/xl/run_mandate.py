#!/usr/bin/env python
"""HRL search, mandate task in the XL simulator: one exploration cycle (docs/hrl-search.md,
sections 4.3-4.6, 5.5, 6 and 8.2 row 3). EXPLORATORY: no output of this script is a finding, and
nothing it computes may be reported as an effect size (section 2.1).

    uv run python run_mandate.py --scale {smoke,full,learn} --out <dir> [--stage STAGE]
        [--arms-config cfg.json] [--seeds 0 1 2 3 4] [--no-lr-check]
        [--ledger {production,<path>} --run-id <id> --cycle <cycle>]   # local CPU runs only
        [--reservation <row id>]          # required on a GPU: an open reservation merged on v2

Stages:
    all       controls (shard 0), the three-rate learning-rate check on seed 0 (fits spread over
              shards), the fits of every seed and arm (seed mod NSHARDS), evaluation, merge
    controls  only the non-RL controls on the development evaluation set (CPU)
    merge     summary.json / summary.md from raw/ (shard 0 does it at the end of `all`)
    bench     CPU throughput of H and F (one PPO iteration at the full scale's shapes)

Sharding as in XL: one process per GPU, `SHARD` = k, `NSHARDS` = n (`CUDA_VISIBLE_DEVICES=k`), one
shared `--out`, and one `LAUNCH_ID` for every shard of a launch (the barriers' namespace). Learning-rate fits are assigned i mod n, seeds s mod n; shards wait for each other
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
import hashlib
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
from xl.config import PPOConfig, n_assets  # noqa: E402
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
def arms_cfg(sc: MScale, path: Path | None) -> MA.ArmsCfg:
    """The arms' configuration of a run: the programme's defaults (`xl/marms.py`), the scale's
    shapes, and a JSON file of changes. Every asset's sequence enters the slice level's PPO batch
    (`slice_assets` = 0): a subset would let H's upper level learn from every asset while F learns
    from a subset (review finding 20)."""
    d = json.loads(path.read_text()) if path else {}
    sh = d.setdefault("shared", {})
    sh.setdefault("n_envs", sc.n_envs)
    sh.setdefault("fit_hours", sc.fit_hours)
    if sc.lrs is not None:
        sh.setdefault("lrs", list(sc.lrs))
    sh.setdefault("ppo", dataclasses.asdict(PPOConfig(epochs=sc.epochs, minibatches=sc.minibatches)))
    cfg = MA.cfg_from_dict(d)
    lrs = [float(np.float32(x)) for x in cfg.shared.lrs]  # the optimiser's dtype
    if not lrs or len(set(lrs)) != len(lrs) or not all(math.isfinite(x) and x > 0 for x in lrs):
        raise ValueError(f"the tuning grid must be distinct, finite, positive float32 rates: "
                         f"{cfg.shared.lrs}")
    return cfg


def variant_params(pe, variant: str):
    if variant == "base":
        return pe
    if variant == "easy":
        return pe._replace(sigma=pe.sigma * 0.1, lam=pe.lam * 0.0, eta=pe.eta * 10.0,
                           participation=jnp.asarray(1.0, jnp.float32))
    raise ValueError(variant)


def setup(sc: MScale, n_envs: int | None = None):
    """Run shape, task parameters and backend; the number of environments is the arms
    configuration's, so the backend, the pools and the update schedule agree on it."""
    rc = T.task_rc(sc.preset, n_envs=n_envs or sc.n_envs, horizon=sc.horizon)
    pe = variant_params(T.task_params(env_params(rc)), sc.variant)
    return rc, pe, SimBackend(rc)


def data_sets(sc: MScale, seeds, n_updates: int, n_envs: int | None = None) -> dict:
    n_envs = n_envs or sc.n_envs
    ch = lambda n: C._chunk(n, sc)  # noqa: E731
    sets = {"val": C.DataSet("val", "validation", None, "base", sc.val_episodes, ch(sc.val_episodes)),
            "dev": C.DataSet("dev", "eval", 0, "base", sc.eval_episodes, ch(sc.eval_episodes))}
    for s in seeds:
        sets[f"pool{s}"] = C.DataSet(f"train_s{s}", "rl_train", 2 * int(s), "base",
                                     n_updates * n_envs, n_envs)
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
        bad = x["bad"] or x["gross_bound"] or x["episodes"] != ds.n_eps or not math.isfinite(v)
        out[s] = float("inf") if bad else v  # an invalid checkpoint is never selected
    return out


def _finite_tree(tree) -> bool:
    return bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(tree)))


def digest(tree) -> str:
    h = hashlib.sha256()
    for x in jax.tree_util.tree_leaves(tree):
        a = np.ascontiguousarray(np.asarray(x))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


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
        wall0, comp0 = st.get("wall_s", 0.0), st.get("compile_s", 0.0)
        ctx.log(f"  {label}: resuming at update {start}")
    else:
        params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pkeys, lrs)
        start, curve, logs, wall0, comp0 = 0, [], [], 0.0, 0.0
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
                         bad=np.asarray(lg["bad"]).tolist(),
                         gross_bound=np.asarray(lg["gross_bound"]).tolist()))
        if u + 1 in ckpts:
            v = val_is(ctx, rc, pe, be, arm, params, seeds, val, need, norm, eref)
            curve.append(dict(update=u + 1, hours=(u + 1) * rc.n_envs * rc.horizon, val_is=v))
            for i, s in enumerate(seeds):
                p_i = C.to_np(jax.tree_util.tree_map(lambda a: a[i], params))
                if v[s] < best[s]["val_is"] and _finite_tree(p_i):  # every leaf, critic included
                    best[s] = dict(val_is=v[s], update=u + 1, params=p_i)
            C.save(dict(params=params, opt=opt, update=u + 1, curve=curve, best=best, logs=logs,
                        wall_s=wall0 + wall, compile_s=comp0 + t_comp), cf)
            ctx.log(f"  {label} checkpoint {u + 1}/{n_updates}: validation IS "
                    + ", ".join(f"s{s} {v[s]:.3f}" for s in seeds) + " bp")
    finite = {s: best[s]["params"] is not None for s in seeds}
    final_ok = {s: bool(all(np.isfinite(np.asarray(x)[i]).all()
                            for x in jax.tree_util.tree_leaves(params))) for i, s in enumerate(seeds)}
    bad_train = {s: float(np.sum([lg["bad"][i] + lg.get("gross_bound", [0] * S)[i] for lg in logs]))
                 for i, s in enumerate(seeds)}
    wall, t_comp = wall0 + wall, comp0 + t_comp
    ticks = n_updates * rc.n_envs * rc.horizon * S
    ctx.add_stat("fit", label=label, arm=arm.name, seeds=list(seeds), lr=lr, updates=n_updates,
                 wall_s=wall, compile_s=t_comp, ticks=ticks, ticks_per_s=ticks / max(wall, 1e-9))
    ctx.log(f"fit {label}: {ticks:,} simulated hours in {wall:.1f}s, compile {t_comp:.1f}s")
    return dict(label=label, arm=arm.name, seeds=list(seeds), lr=lr, curve=curve,
                best={s: dict(val_is=best[s]["val_is"], update=best[s]["update"]) for s in seeds},
                params={s: best[s]["params"] for s in seeds}, selected_finite=finite,
                final_finite=final_ok, bad_train_episodes=bad_train, logs=logs,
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


def lr_label(arm: str, i: int, seed: int) -> str:
    """Fit label: the arm, the index of its rate in the tuning grid, the seed."""
    return f"{arm}_r{i}_s{seed}"


def run_all(ctx, sc, args, cfg, rc, pe, be, norm, eref, seeds) -> None:
    h_arm, f_arm, _ = MA.make_arms(cfg, be.n)
    arms = {"H": h_arm, "F": f_arm}
    n_up = n_updates_for(cfg.shared, rc)
    ck = ckpt_updates(sc, n_up)
    sets = data_sets(sc, seeds, n_up, cfg.shared.n_envs)
    CF.check_exploration(seeds, list(sets.values()))
    need = need_of(cfg)
    raw = ctx.out / "raw"
    if ctx.shard == 0:
        run_controls(ctx, sc, rc, pe, be, sets)
    lrs = list(cfg.shared.lrs)
    s0 = seeds[0]
    # learning-rate check: every (arm, rate) on the first seed, spread over shards
    items = [(a, i) for a in ("H", "F") for i in range(len(lrs))] \
        if args.lr_check and len(lrs) > 1 else []
    for j, (a, i) in enumerate(items):
        lab = lr_label(a, i, s0)
        if ctx.mine(j) and not (raw / f"fit_{lab}.pkl").exists():
            r = fit(ctx, lab, arms[a], rc, pe, be, sets[f"pool{s0}"], sets["val"], [s0], lrs[i],
                    n_up, ck, need, norm, eref)
            C.save(r, raw / f"fit_{lab}.pkl")
    _wait([raw / f"fit_{lr_label(a, i, s0)}.pkl" for a, i in items], ctx.barrier_timeout_s,
          "learning-rate check")
    sel = {}
    for a in ("H", "F"):
        if items:
            fits = [C.load(raw / f"fit_{lr_label(a, i, s0)}.pkl") for i in range(len(lrs))]
            v = [f["best"][s0]["val_is"] for f in fits]
            # eligible: finite to the end, no non-finite or gross-capped training episode, a valid
            # checkpoint; the same rule for both arms
            ok = [bool(f["final_finite"][s0]) and f["bad_train_episodes"][s0] == 0
                  and math.isfinite(v[i]) for i, f in enumerate(fits)]
            pool = [i for i in range(len(lrs)) if ok[i]] or list(range(len(lrs)))
            i_best = min(pool, key=lambda i: (v[i], lrs[i]))  # ties: the smaller rate
            sel[a] = dict(index=i_best, lr=lrs[i_best], val_is=dict(zip(map(str, lrs), v)),
                          eligible=dict(zip(map(str, lrs), ok)), any_eligible=any(ok))
        else:
            i_best = len(lrs) // 2
            sel[a] = dict(index=i_best, lr=lrs[i_best], val_is=None, any_eligible=True)
    if ctx.shard == 0:
        C.write_json(ctx.out / "lr_selection.json", sel)
    # fits and evaluation of this shard's seeds
    for s in ctx.my_seeds(seeds):
        for a in ("H", "F"):
            lr, i = sel[a]["lr"], sel[a]["index"]
            lab = lr_label(a, i, s)
            ff = raw / f"fit_{lab}.pkl"
            if not ff.exists():
                r = fit(ctx, lab, arms[a], rc, pe, be, sets[f"pool{s}"], sets["val"], [s], lr, n_up,
                        ck, need, norm, eref)
                C.save(r, ff)
            ef = raw / f"eval_{a}_s{s}.pkl"
            r = C.load(ff)
            p = r["params"][s]
            ident = dict(fit=lab, lr_index=i, update=r["best"][s]["update"],
                         params=digest(p) if p is not None else None)
            if ef.exists() and C.load(ef).get("ident") == ident:
                continue  # this exact selected checkpoint was evaluated already
            fit_ok = dict(selected_finite=bool(r["selected_finite"][s]),
                          final_finite=bool(r["final_finite"][s]),
                          bad_train_episodes=float(r["bad_train_episodes"][s]),
                          lr_eligible=bool(sel[a]["any_eligible"]))
            if p is None:  # no finite checkpoint: the fit diverged; recorded as such
                C.save(dict(arm=a, seed=s, lr=lr, diverged=True, fit=fit_ok, ident=ident), ef)
                continue
            params = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], p)
            t0 = time.perf_counter()
            res = evaluate(ctx, rc, pe, be, sets["dev"], need, norm, eref, arm=arms[a],
                           params=params, seeds=[s])
            C.save(dict(arm=a, seed=s, lr=lr, diverged=False, results=res, fit=fit_ok, ident=ident,
                        wall_s=time.perf_counter() - t0, best=r["best"][s]), ef)
            ctx.log(f"eval {a} seed {s}: dev IS {T.pooled_is(T.parents_np(_wrap(res[(s, 'base')]))):.3f} bp")
    (raw / f"done_shard{ctx.shard}_{launch_id()}").write_text(dt.datetime.now().isoformat())
    if ctx.shard == 0:
        _wait([raw / f"done_shard{k}_{launch_id()}" for k in range(ctx.nshards)],
              ctx.barrier_timeout_s, "shards")
        merge(ctx.out, sc, cfg, seeds, be.n)


def launch_id() -> str:
    """Barrier namespace of one launch (every shard of a launch gets the same LAUNCH_ID), so a
    marker left by an earlier launch never releases the merge."""
    return os.environ.get("LAUNCH_ID", "local")


# ------------------------------------------------------------------------------------------------
# Merge: the summary (descriptive)
# ------------------------------------------------------------------------------------------------
def _d(r) -> dict:
    return T.parents_np(_wrap(r))


TAPE_FIELDS = ("q", "B", "v_ref", "deadline", "issue", "slices", "adv")


def _tape(r: dict) -> dict:
    return {f: r["parents"][f] for f in TAPE_FIELDS}


def _same_tape(a: dict, b: dict) -> bool:
    return all(np.shape(a[f]) == np.shape(b[f]) and np.array_equal(a[f], b[f]) for f in TAPE_FIELDS)


def merge(out: Path, sc: MScale, cfg: MA.ArmsCfg, seeds, n: int) -> dict:
    """The descriptive summary. Every planned unit (seed) is accounted for: a unit is complete
    only if both arms' fits kept finite parameters and every evaluation condition (base, doubled
    costs, equal-weight tape) of both arms has all planned episodes, no non-finite episode and no
    gross-cap binding. Aggregates use the complete units and say so (`complete`)."""
    raw = out / "raw"
    ctrl = C.load(raw / "controls.pkl")["results"]
    cd = {c: {ev: _d(ctrl[c][(0, ev)]) for ev in EVALS} for c in T.CONTROLS}
    is_c = {c: {ev: T.pooled_is(cd[c][ev]) for ev in EVALS} for c in T.CONTROLS}
    twap_ex = T.pooled_is(cd["twap"]["base"], ex_fee=True)
    mre = T.mre(twap_ex)
    reasons: list[str] = []
    for c in T.CONTROLS:
        for ev in EVALS:
            x = ctrl[c][(0, ev)]
            if x["episodes"] != sc.eval_episodes or x["bad"] or x["gross_bound"]:
                reasons.append(f"control {c}/{ev}: episodes {x['episodes']}, non-finite {x['bad']}, "
                               f"gross cap {x['gross_bound']}")
    arm_res = {a: {} for a in ("H", "F")}
    unit_ok = {}
    for s in seeds:
        good = True
        for a in ("H", "F"):
            r = C.load(raw / f"eval_{a}_s{s}.pkl")
            if r.get("diverged"):
                reasons.append(f"{a} seed {s}: no finite checkpoint")
                good = False
                continue
            if not r["fit"]["final_finite"]:
                reasons.append(f"{a} seed {s}: parameters non-finite at the end of the fit")
                good = False
            if r["fit"]["bad_train_episodes"]:
                reasons.append(f"{a} seed {s}: {r['fit']['bad_train_episodes']:.0f} training "
                               "episodes non-finite or gross-capped")
                good = False
            if not r["fit"].get("lr_eligible", True):
                reasons.append(f"{a}: no eligible learning rate in the rate check")
                good = False
            for ev in EVALS:
                x = r["results"][(s, ev)]
                if x["episodes"] != sc.eval_episodes or x["bad"] or x["gross_bound"]:
                    reasons.append(f"{a} seed {s} {ev}: episodes {x['episodes']}, non-finite "
                                   f"{x['bad']}, gross cap {x['gross_bound']}")
                    good = False
                if not _same_tape(_tape(x), _tape(ctrl["twap"][(0, ev)])):
                    reasons.append(f"{a} seed {s} {ev}: its tape differs from the controls'")
                    good = False
                    r["tape_bad"] = True
            arm_res[a][s] = r
        unit_ok[s] = good and s in arm_res["H"] and s in arm_res["F"]
    ok = [s for s in seeds if unit_ok[s]]
    # one tape for everyone and every cost condition (checked, not assumed)
    tape_ok = _same_tape(_tape(ctrl["twap"][(0, "cost2x")]), _tape(ctrl["twap"][(0, "base")]))
    for ev in EVALS:
        tapes = [_tape(ctrl[c][(0, ev)]) for c in T.CONTROLS]
        tapes += [_tape(arm_res[a][s]["results"][(s, ev)]) for a in ("H", "F") for s in seeds
                  if s in arm_res[a]]
        want = _tape(ctrl["twap"][(0, ev)])
        for t in tapes:
            tape_ok &= _same_tape(t, want)
    if not tape_ok:
        reasons.append("the tape differs between executors or cost conditions")
    unit = {}
    for s in seeds:
        if s not in arm_res["H"] or s not in arm_res["F"]:
            continue
        u = {}
        for ev in EVALS:
            h = _d(arm_res["H"][s]["results"][(s, ev)])
            f = _d(arm_res["F"][s]["results"][(s, ev)])
            u[ev] = dict(is_h=T.pooled_is(h), is_f=T.pooled_is(f),
                         d=T.pooled_is(f) - T.pooled_is(h),
                         d_cost=T.pooled_is(f, part="cost") - T.pooled_is(h, part="cost"),
                         d_timing=T.pooled_is(f, part="timing") - T.pooled_is(h, part="timing"),
                         h=T.summary(h), f=T.summary(f))
        unit[s] = dict(u, complete=unit_ok[s])
    mean = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")  # noqa: E731
    sd = lambda xs: float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan")  # noqa: E731
    D = [unit[s]["base"]["d"] for s in ok]
    complete = (len(ok) == len(seeds)) and tape_ok and not reasons
    agg = dict(complete=complete, n_planned=len(seeds), n_units=len(ok), mean_d=mean(D), sd_d=sd(D),
               d_by_seed={s: unit[s]["base"]["d"] for s in ok},
               mean_d_cost=mean([unit[s]["base"]["d_cost"] for s in ok]),
               mean_d_timing=mean([unit[s]["base"]["d_timing"] for s in ok]),
               mean_d_cost2x=mean([unit[s]["cost2x"]["d"] for s in ok]),
               mean_d_ew=mean([unit[s]["ew"]["d"] for s in ok]),
               mean_is_h=mean([unit[s]["base"]["is_h"] for s in ok]),
               mean_is_f=mean([unit[s]["base"]["is_f"] for s in ok]))
    # the flat variant's own record (flat champion, section 4.4): every seed with a valid F
    f_valid = [s for s in seeds if s in arm_res["F"] and all(
        not (x["bad"] or x["gross_bound"]) and x["episodes"] == sc.eval_episodes
        for x in arm_res["F"][s]["results"].values()) and arm_res["F"][s]["fit"]["final_finite"]
        and not arm_res["F"][s]["fit"]["bad_train_episodes"] and not arm_res["F"][s].get("tape_bad")]
    flat_record = dict(seeds=f_valid, is_by_seed={s: T.pooled_is(_d(arm_res["F"][s]["results"][(s, "base")]))
                                                  for s in f_valid})
    flat_record["mean_is"] = mean(list(flat_record["is_by_seed"].values()))
    # N1-N5 (section 5.5), descriptively, over the complete units
    n_conds = {}
    if ok:
        hb = _concat([_d(arm_res["H"][s]["results"][(s, "base")]) for s in ok])
        fb = _concat([_d(arm_res["F"][s]["results"][(s, "base")]) for s in ok])
        tw1 = cd["twap"]["base"]
        tw = _concat([tw1] * len(ok))  # the controls' parents, aligned with the units' copies
        nd = int(tw1["directive"].max()) + 1
        off = np.concatenate([np.full(tw1["directive"].shape, i * nd) for i in range(len(ok))])
        for x in (hb, fb, tw):
            x["directive"] = x["directive"] + off
        terc = T.adv_terciles(tw)  # once, over every scored parent of the units (ties: asset index)
        n1 = dict(all=T.unfilled_frac(hb) <= T.unfilled_frac(tw) + 0.01)
        for t in range(3):
            n1[f"tercile{t}"] = T.unfilled_frac(hb, terc == t) <= T.unfilled_frac(tw, terc == t) + 0.01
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
    flags = {f"{a}_s{s}_{ev}": dict(gross_bound=arm_res[a][s]["results"][(s, ev)]["gross_bound"],
                                     bad=arm_res[a][s]["results"][(s, ev)]["bad"],
                                     episodes=arm_res[a][s]["results"][(s, ev)]["episodes"])
             for a in ("H", "F") for s in seeds if s in arm_res[a] for ev in EVALS}
    flags.update({f"{c}_{ev}": dict(gross_bound=ctrl[c][(0, ev)]["gross_bound"],
                                    bad=ctrl[c][(0, ev)]["bad"], episodes=ctrl[c][(0, ev)]["episodes"])
                  for c in T.CONTROLS for ev in EVALS})
    dec = {a: mean([arm_res[a][s]["results"][(s, "base")]["decisions"]
                    / (arm_res[a][s]["results"][(s, "base")]["episodes"] * sc.horizon / 24)
                    for s in seeds if s in arm_res[a]]) for a in ("H", "F")}
    _, _, pinfo = MA.make_arms(cfg, n)
    summ = dict(status=STATUS + (" SMOKE RUN: NOT A RESULT." if sc.name == "smoke" else ""),
                scale=sc.name, variant=sc.variant, seeds=list(seeds), units_ok=ok,
                complete=complete, invalid_reasons=reasons, tape_identical=tape_ok, mre_dev=mre,
                twap_is_ex_fee=twap_ex, dev_set=dev_identity(sc, cfg),
                controls={c: dict(is_bp=is_c[c], summary=T.summary(cd[c]["base"])) for c in T.CONTROLS},
                aggregate=agg, units=unit, conditions=n_conds, flat_record=flat_record, flags=flags,
                decisions_per_day=dec, params=pinfo, parity=MA.parity_list(cfg, n),
                arms_config_sha=cfg_sha(cfg),
                lr_selection=json.loads((out / "lr_selection.json").read_text())
                if (out / "lr_selection.json").exists() else None,
                fits=_fits(raw))
    C.write_json(out / "summary.json", summ)
    (out / "summary.md").write_text("\n".join(summary_md(summ)) + "\n")
    return summ


def cfg_sha(cfg: MA.ArmsCfg) -> str:
    return hashlib.sha256(json.dumps(MA.cfg_to_dict(cfg), sort_keys=True).encode()).hexdigest()[:16]


def dev_identity(sc: MScale, cfg: MA.ArmsCfg | None = None) -> dict:
    """What fixes the development evaluation set (the flat champion's common set)."""
    from xl.config import SPLITS, XL_SEED  # noqa: PLC0415
    return dict(split="eval", index=SPLITS["eval"], sub=0, root=XL_SEED, episodes=sc.eval_episodes,
                horizon=sc.horizon, preset=sc.preset, variant=sc.variant, condition="base")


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
         f"Tape identical for every arm, control and cost condition: {s['tape_identical']}. "
         f"Complete: {s['complete']}; units (seeds) complete: {s['units_ok']} of {s['seeds']}.", ""]
    L += [f"- invalid: {r}" for r in s["invalid_reasons"]] + ([""] if s["invalid_reasons"] else [])
    L += [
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
    init = {k: v["curve"][0]["val_is"] for k, v in s.get("fits", {}).items()
            if v["curve"] and v["curve"][0].get("update") == 0}
    fin = {k: {str(sd): b["val_is"] for sd, b in v["best"].items()} for k, v in s.get("fits", {}).items()}
    L += ["", "Validation IS of every fit: initial policies (update 0; H and F start from different "
              "execution paces, review cycle 2, finding 29) and the selected checkpoint: "
              + json.dumps(dict(initial=init, selected=fin), default=str)]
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
    rc, pe, be = setup(b_sc, args.bench_envs)
    cfgb = arms_cfg(full, args.arms_config)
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
        mem, flops = None, None
        try:
            ma = comp.memory_analysis()
            mem = float(ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes) / 2**20
        except Exception:  # noqa: BLE001  (not every backend reports it)
            pass
        try:
            ca = comp.cost_analysis()
            ca = ca[0] if isinstance(ca, (list, tuple)) else ca
            flops = float(ca.get("flops")) if ca and ca.get("flops") is not None else None
        except Exception:  # noqa: BLE001
            pass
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
                                     program_mb=mem, flops_per_update=flops,
                                     market_s=float(np.median(tm)),
                                     ticks_per_s=ticks / float(np.median(ts)),
                                     ticks_per_s_total=ticks / float(np.median(ts) + np.median(tm)))
        ctx.log(f"bench {arm.name}: {out['arms'][arm.name]}")
    out["gpu_estimate"] = gpu_estimate(out, fit_hours=cfgb.shared.fit_hours, seeds=len(full.seeds),
                                       n_rates=len(cfgb.shared.lrs))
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
    one = {a: fit_hours / rates[a]["used"] / 3600 for a in rates}  # hours per fit on one GPU
    gpu_h = sum(fits[a] * one[a] for a in rates) * (1 + eval_overhead)
    # wall time on one pod, phase by phase (the rate check is a barrier): rate fits i mod G, then
    # seeds 1.. on GPU s mod G; each phase lasts as long as its busiest GPU
    lr_gpu = [0.0] * gpus
    for i, a in enumerate([a for a in rates for _ in range(n_rates)]):
        lr_gpu[i % gpus] += one[a]
    seed_gpu = [0.0] * gpus
    for s_ in range(1, seeds):
        seed_gpu[s_ % gpus] += sum(one.values())
    wall = (max(lr_gpu) + max(seed_gpu)) * (1 + eval_overhead)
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


def clean(x):
    """Non-finite numbers as null (strict JSON in the ledger)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def outcome_of(out: Path, stage: str, sc: MScale) -> dict:
    if stage == "controls":
        c = json.loads((out / "controls.json").read_text())
        return dict(controls_is_bp={k: v["is_bp"] for k, v in c["controls"].items()},
                    twap_is_ex_fee_bp=c["twap_is_ex_fee_bp"], mre_dev_bp=c["mre_dev_bp"],
                    complete=c["complete"], flags={k: v["flags"] for k, v in c["controls"].items()},
                    dev_set=c["dev_set"], summary=str(out / "controls.json"))
    if stage == "bench":
        b = json.loads((out / "bench.json").read_text())
        return dict(ticks_per_s={a: v["ticks_per_s_total"] for a, v in b["arms"].items()},
                    gpu_estimate=b["gpu_estimate"], summary=str(out / "bench.json"))
    s = json.loads((out / "summary.json").read_text())
    a = s["aggregate"]
    return dict(complete=s["complete"], invalid_reasons=s["invalid_reasons"],
                mean_d=a["mean_d"], d_by_seed=a["d_by_seed"], mean_is_h=a["mean_is_h"],
                mean_is_f=a["mean_is_f"], mre_dev=s["mre_dev"], units=s["units_ok"],
                flat_record=s["flat_record"], dev_set=s["dev_set"],
                arms_config_sha=s["arms_config_sha"], controls_is_bp={k: v["is_bp"]["base"] for k, v
                                                                      in s["controls"].items()},
                label="SMOKE RUN: NOT A RESULT" if sc.name == "smoke" else "exploratory",
                summary=str(out / "summary.json"))


def commit_id() -> str:
    """The code's commit: SOURCE_COMMIT on a pod (tools/runpod_job.py ships `git archive`, no
    .git), else HEAD."""
    return os.environ.get("SOURCE_COMMIT") or LG.git_commit(require_clean=False)


def source_identity() -> dict:
    """The code that runs: the commit, and (outside a pod's clean archive) a hash of the working
    tree's changes and untracked files under experiments/, so an uncommitted edit is a different
    experiment."""
    sc = os.environ.get("SOURCE_COMMIT")
    if sc:
        return dict(commit=sc, tree="archive of the commit")
    head = LG.git_commit(require_clean=False)
    diff = LG._git("diff", "HEAD", "--", "experiments")
    untracked = LG._git("ls-files", "--others", "--exclude-standard", "--", "experiments")
    return dict(commit=head, tree=hashlib.sha256((diff + untracked).encode()).hexdigest()[:16],
                clean=not (diff.strip() or untracked.strip()))


def _file_sha(p: Path | None) -> str | None:
    if p is None:
        return None
    fs = sorted((p / "raw").glob("xl1_h64T24_s0_vol_shard*.pkl"))
    return hashlib.sha256(fs[0].read_bytes()).hexdigest()[:16] if fs else None


def manifest_of(sc: MScale, cfg: MA.ArmsCfg, seeds, args, nshards: int) -> dict:
    return dict(scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg), seeds=list(seeds),
                lr_check=bool(args.lr_check), xl1=str(args.xl1) if args.xl1 else None,
                xl1_sha=_file_sha(args.xl1), nshards=nshards, source=source_identity(),
                jax=jax.__version__, dev_set=dev_identity(sc, cfg))


def controls_manifest_of(sc: MScale) -> dict:
    """What the controls depend on: the task (scale's shapes, variant), the code, the dev set."""
    return dict(preset=sc.preset, horizon=sc.horizon, variant=sc.variant,
                eval_episodes=sc.eval_episodes, source=source_identity(), jax=jax.__version__,
                dev_set=dev_identity(sc))


def claim_manifest(out: Path, man: dict, shard: int, timeout_s: float = 3600,
                   name: str = "manifest.json", artifacts: str = "*.pkl") -> None:
    """Every artifact of a directory belongs to one experiment: shard 0 publishes the manifest
    once (written to a temporary file, then hard-linked into place, which fails if it exists);
    any later invocation, and every other shard, must match it exactly (code, scale, arms
    configuration, seeds, options), so a resume never reuses another experiment's controls,
    fits or evaluations."""
    f = out / name
    if shard == 0 and not f.exists():
        if any((out / "raw").glob(artifacts)):
            raise SystemExit(f"{out} has artifacts but no {name}: use a new --out")
        tmp = out / f".{name}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(man, indent=1, sort_keys=True, default=str))
        try:
            os.link(tmp, f)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    t0 = time.perf_counter()
    while not f.exists():
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError("no manifest from shard 0")
        time.sleep(2)
    old = json.loads(f.read_text())
    new = json.loads(json.dumps(man, sort_keys=True, default=str))
    if old != new:
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        raise SystemExit(f"{out} belongs to another experiment (differs in {diff}): use a new --out")


def check_reservation(rid: str | None, sc: MScale) -> dict | None:
    """A run on an accelerator needs its reservation (tools/hrl_ledger.py reserve, merged on v2
    before the pod starts): open in the ledger this code ships with, for this scale."""
    if jax.default_backend() == "cpu":
        return None
    if not rid:
        raise SystemExit("a GPU run needs --reservation <row id> (tools/hrl_ledger.py reserve, "
                         "merged on v2 before the pod starts)")
    run = [r for r in LG.open_reservations(LG.read()) if r["row_id"] == rid]
    if not run:
        raise SystemExit(f"{rid} is not an open reservation in {LG.DEFAULT_LEDGER}")
    if run[0].get("config", {}).get("scale") not in (None, sc.name):
        raise SystemExit(f"reservation {rid} is for scale {run[0]['config'].get('scale')}")
    return run[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", required=True, choices=sorted(SCALES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["all", "controls", "merge", "bench"], default="all")
    ap.add_argument("--arms-config", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--no-lr-check", dest="lr_check", action="store_false")
    ap.add_argument("--allow-asset-subsampling", action="store_true",
                    help="permit shared.slice_assets < N (not a parity configuration)")
    ap.add_argument("--xl1", type=Path, default=None, help="XL-1 run (ELTRA inputs)")
    ap.add_argument("--bench-envs", type=int, default=16)
    ap.add_argument("--bench-reps", type=int, default=3)
    ap.add_argument("--reservation", default=None, help="ledger row id of a GPU run's reservation")
    ap.add_argument("--ledger", default=None, help="'production' or a path (local CPU runs only)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--cycle", default=None)
    ap.add_argument("--note", default=None)
    args = ap.parse_args(argv)
    sc = SCALES[args.scale]
    shard, nshards = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
    seeds = list(args.seeds if args.seeds is not None else sc.seeds)
    CF.check_exploration(seeds, [])
    if args.stage in ("all", "merge") and (not seeds or len(set(seeds)) != len(seeds)):
        raise SystemExit(f"seeds must be a non-empty list of distinct exploration seeds: {seeds}")
    if args.stage != "all" and shard != 0:
        raise SystemExit(f"--stage {args.stage} runs on shard 0 only (one writer)")
    if nshards > 1 and "LAUNCH_ID" not in os.environ:
        raise SystemExit("NSHARDS > 1 needs LAUNCH_ID (one value for every shard of a launch)")
    check_reservation(args.reservation, sc)
    lg = ledger_path(args.ledger)
    if lg is not None:
        if jax.default_backend() != "cpu" or nshards != 1:
            raise SystemExit("--ledger is for local CPU runs; GPU pods are reserved and closed by "
                             "tools/hrl_ledger.py with the launcher's billed hours")
        if not args.run_id or not args.cycle:
            raise SystemExit("--ledger needs --run-id and --cycle")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = arms_cfg(sc, args.arms_config)
    if MA.asymmetric(cfg, n_assets(sc.preset)) and not args.allow_asset_subsampling:
        raise SystemExit("shared.slice_assets < N is not a parity configuration (H's upper levels "
                         "learn from every asset); pass --allow-asset-subsampling to run it anyway")
    row = None
    if lg is not None:
        row = LG.reserve(args.run_id, args.cycle, 0.0, path=lg, commit=commit_id(),
                         config=dict(script="experiments/xl/run_mandate.py", stage=args.stage,
                                     scale=sc.name, variant=sc.variant, arms=MA.cfg_to_dict(cfg),
                                     arms_config_sha=cfg_sha(cfg), out=str(args.out)),
                         seeds=seeds if args.stage not in ("controls", "bench") else [],
                         data=dict(pools="rl_train sub-streams 2s", val="validation",
                                   dev=dev_identity(sc, cfg)),
                         note=args.note or "local CPU run; nothing billed")
    t0 = time.perf_counter()
    try:
        ctx = C.Ctx(out=args.out, scale=sc, shard=shard, nshards=nshards)
        rc, pe, be = setup(sc, cfg.shared.n_envs)
        if args.stage in ("all", "controls"):
            claim_manifest(args.out, controls_manifest_of(sc), shard, name="manifest_controls.json",
                           artifacts="controls.pkl")
        if args.stage == "all":
            claim_manifest(args.out, manifest_of(sc, cfg, seeds, args, nshards), shard,
                           artifacts="[fe][iv][ta]*_*.pkl")
        if shard == 0:
            C.write_json(args.out / f"config_{args.stage}.json" if args.stage != "all" else
                         args.out / "config.json", dict(
                argv=sys.argv, scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg),
                status=STATUS, commit=commit_id(), nshards=nshards, jax=jax.__version__,
                backend=jax.default_backend(), variant=VARIANTS[sc.variant],
                reservation=args.reservation, launch_id=launch_id()))
            print("\n".join(MA.parity_lines(cfg, be.n)), flush=True)
        need_norm = cfg.shared.inputs == "feats" and args.stage == "all"
        norm = fit_normalizer(sc, rc, pe) if need_norm else None
        eref = load_eltra_dep(args.xl1) if cfg.shared.inputs == "eltra" else None
        if cfg.shared.inputs == "eltra" and eref is None and args.stage == "all":
            raise SystemExit("inputs 'eltra' need --xl1 <XL-1 run>")
        if args.stage == "controls":
            sets = data_sets(sc, [], 1)
            CF.check_exploration([], list(sets.values()))
            run_controls(ctx, sc, rc, pe, be, sets)
            r = C.load(args.out / "raw" / "controls.pkl")["results"]
            js = {c: dict(is_bp={ev: T.pooled_is(_d(r[c][(0, ev)])) for ev in EVALS},
                          summary=T.summary(_d(r[c][(0, "base")])),
                          flags={ev: dict(gross_bound=r[c][(0, ev)]["gross_bound"],
                                          bad=r[c][(0, ev)]["bad"], episodes=r[c][(0, ev)]["episodes"])
                                 for ev in EVALS})
                  for c in T.CONTROLS}
            twap_ex = T.pooled_is(_d(r["twap"][(0, "base")]), ex_fee=True)
            complete = all(f["episodes"] == sc.eval_episodes and not f["bad"] and not f["gross_bound"]
                           for v in js.values() for f in v["flags"].values())
            C.write_json(args.out / "controls.json", dict(status=STATUS, controls=js, complete=complete,
                                                          twap_is_ex_fee_bp=twap_ex,
                                                          mre_dev_bp=T.mre(twap_ex),
                                                          dev_set=dev_identity(sc, cfg)))
        elif args.stage == "merge":
            claim_manifest(args.out, manifest_of(sc, cfg, seeds, args, nshards), shard)
            merge(args.out, sc, cfg, seeds, be.n)
        elif args.stage == "bench":
            bench(ctx, sc, cfg, args)
        else:
            run_all(ctx, sc, args, cfg, rc, pe, be, norm, eref, seeds)
        C.write_json(args.out / f"stats_shard{shard}.json", dict(ctx.stats, wall_s=time.perf_counter() - t0))
        if row:
            out = clean(outcome_of(args.out, args.stage, sc))
            LG.close(row["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=lg, outcome=out,
                     compute=f"local {jax.default_backend()} ({platform.node()}), not billed",
                     wall_s=time.perf_counter() - t0)
    except KeyboardInterrupt:
        if row:
            LG.close(row["row_id"], "abandoned", gpu_hours=0.0, usd=0.0, outcome=None, path=lg,
                     reason="interrupted by the operator")
        raise
    except BaseException as e:
        if row:
            LG.close(row["row_id"], "failed", gpu_hours=0.0, usd=0.0, outcome=None, path=lg,
                     reason=f"{type(e).__name__}: {str(e)[:300]}")
        if isinstance(e, SystemExit):
            raise
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
