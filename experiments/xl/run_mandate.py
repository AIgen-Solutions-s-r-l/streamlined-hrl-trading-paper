#!/usr/bin/env python
"""HRL search, mandate task in the XL simulator: one exploration cycle (docs/hrl-search.md,
sections 4.3-4.6, 5.5, 6 and 8.2 row 3; amendment A3). EXPLORATORY: no output of this script is a
finding, and nothing it computes may be reported as an effect size (section 2.1).

    uv run python run_mandate.py --scale {smoke,full,learn} --out <dir> [--stage STAGE]
        [--arms-config cfg.json] [--seeds 0 1 2 3 4] [--no-lr-check]
        [--ledger {production,<path>} --run-id <id> --cycle <cycle>]   # local CPU runs only
        [--reservation <row id>]          # required on a GPU: an open reservation merged on v2

Stages:
    all       controls (shard 0), the three-rate learning-rate check on the tuning seed (fits spread
              over shards), the fits of every assessment seed and arm at the chosen rate (seed mod
              NSHARDS), evaluation, merge
    controls  only the non-RL controls (mandatory and fixed-pace family) on the development and
              validation sets (CPU)
    merge     summary.json / summary.md from raw/ (shard 0 does it at the end of `all`)
    bench     CPU throughput of H and F (one PPO iteration at the full scale's shapes)

Sharding as in XL: one process per GPU, `SHARD` = k, `NSHARDS` = n (`CUDA_VISIBLE_DEVICES=k`), one
shared `--out`, and one fresh `LAUNCH_ID` for every shard of a launch (the barriers' namespace;
each shard leases its index once per launch). Learning-rate fits are assigned i mod n, seeds
s mod n; shards wait for each other through files whose identity they check. Every fit saves its
state at each checkpoint and resumes from it only if the checkpoint's identity is its own.

Data: pool of seed s = `rl_train` sub-stream 2s; validation = `validation`; development evaluation
set = `eval` sub-stream 0 (one common set for every arm, control and seed). The script refuses the
confirmation stream and seeds >= 1,000,000 (`xl.confirm.check_exploration`); a confirmation attempt
goes through `xl.confirm.open_confirmation` and its own runner, not through this command line.

Selection (identical for H and F): each fit's best checkpoint by pooled validation IS among its
valid checkpoints; the learning rate of each arm by the best checkpoint's validation IS of the
tuning seed's fits, among fits without any recorded failure (no eligible rate: the run stops). The
tuning seed (`shared.tuning_seed`) is not an assessment seed: assessment seeds are trained once, at
the chosen rate (A3). Evidence is fail-closed: the merge withholds every primary aggregate and gate
unless every planned artifact exists, belongs to this experiment and passes its checks.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import datetime as dt
import importlib.metadata as imd
import json
import math
import os
import pickle
import platform
import socket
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
SURVIVOR = ("SURVIVOR DIAGNOSTICS: computed on the units that passed every check, a selected "
            "subset of the planned comparison; not the cycle's result and not usable for a "
            "decision or for power")
VARIANTS = {"base": "the programme's task: envs_xl preset m, base condition, default parameters",
            "easy": "learning check only: volatility x 0.1, no jumps, temporary impact x 10, "
                    "participation cap 1 (immediate execution is expensive, waiting is nearly free)"}
EVALS = ("base", "cost2x", "ew")  # the task; doubled costs; the equal-weight (secondary) tape
CKPTS = ("selected", "final")  # the validation-selected and the last checkpoint of a fit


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
    init_pace: str | None = None  # None: the arms configuration's (A3: matched; A5 not adopted)


SCALES = {
    "smoke": MScale("smoke", "m", 4, 168, 2 * 4 * 168, (0.5, 1.0), 4, 4, (0, 1), epochs=1,
                    minibatches=2, norm_episodes=4),
    "full": MScale("full", "m", 128, 168, 10_000_000, (0.2, 0.5, 1.0), 64, 256, (0, 1, 2, 3, 4)),
    # an engineering check of the training loop on preset s, where no pace calibration exists:
    # uncalibrated initial pace, a labelled departure (never a cycle's design)
    "learn": MScale("learn", "s", 16, 48, 400 * 16 * 48, (0.25, 0.5, 0.75, 1.0), 32, 64, (0,),
                    lrs=(1e-3,), variant="easy", norm_episodes=16, init_pace="default"),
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
    if sc.init_pace is not None:
        sh.setdefault("init_pace", sc.init_pace)
    sh.setdefault("ppo", dataclasses.asdict(PPOConfig(epochs=sc.epochs, minibatches=sc.minibatches)))
    cfg = MA.cfg_from_dict(d)
    lrs = [float(np.float32(x)) for x in cfg.shared.lrs]  # the optimiser's dtype
    if not lrs or len(set(lrs)) != len(lrs) or not all(math.isfinite(x) and x > 0 for x in lrs):
        raise ValueError(f"the tuning grid must be distinct, finite, positive float32 rates: "
                         f"{cfg.shared.lrs}")
    return cfg


def plan_of(sc: MScale, cfg: MA.ArmsCfg, seeds, lr_check: bool) -> dict:
    """The run's plan: assessment seeds, the tuning seed, the grid, whether the rate check runs.
    `tuning_seed` -1 keeps the procedure reviewed in review 3 (the first assessment seed is tuned
    and assessed); any other value is an exploration seed that is never assessed (A3)."""
    seeds = [int(s) for s in seeds]
    ts = cfg.shared.tuning_seed
    rate_check = bool(lr_check) and len(cfg.shared.lrs) > 1
    if ts == -1:
        tuning = seeds[0]
        legacy = True
    else:
        tuning = int(ts)
        legacy = False
        if rate_check and tuning in seeds:
            raise SystemExit(f"the tuning seed {tuning} is an assessment seed: tuning apart from "
                             f"assessment (amendment A3) needs another shared.tuning_seed")
    return dict(seeds=seeds, tuning_seed=tuning if rate_check else None, legacy_tuning=legacy,
                rate_check=rate_check, lrs=[float(x) for x in cfg.shared.lrs], scale=sc.name,
                arms_config_sha=cfg_sha(cfg))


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


def ds_ident(ds: C.DataSet) -> dict:
    return dict(name=ds.name, split=ds.split, sub=ds.sub, cond=ds.cond, n_eps=ds.n_eps,
                chunk=ds.chunk)


def planned_keys(ds: C.DataSet) -> np.ndarray:
    """The episode keys of a set, in order (what every result over it must carry)."""
    return np.concatenate([np.asarray(ds.block(b)[0]) for b in range(ds.n_blocks)])


def fit_normalizer(sc: MScale, rc, pe) -> Normalizer:
    """M1's feature standardisation for the mandate task, fitted on XL's `norm` stream (bars
    after the features' look-back; one statistic per feature over every asset). Deterministic, so
    every shard computes the same numbers (their digest is in the manifest)."""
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


def _eltra_file(path: Path | None) -> Path | None:
    if path is None:
        return None
    fs = sorted((path / "raw").glob("xl1_h64T24_s0_vol_shard*.pkl"))
    if len(fs) > 1:
        raise SystemExit(f"{len(fs)} files for ELTRA h64T24_s0_vol in {path}: one expected")
    return fs[0] if fs else None


def load_eltra_dep(path: Path | None):
    """The ELTRA encoder, read once: the bytes that are hashed are the bytes that are loaded."""
    if path is None:
        return None, None
    from xl.config import eltra_cfg  # noqa: PLC0415
    from m1.eltra import EltraState  # noqa: PLC0415
    f = _eltra_file(path)
    if f is None:
        raise SystemExit(f"ELTRA h64T24_s0_vol not found in {path}")
    raw = f.read_bytes()
    r = pickle.loads(raw)
    meta = dict(name="h64T24_s0_vol", h=64, T=24, seed=0, inputs="vol")
    if {k: r.get(k) for k in meta} != meta:
        raise SystemExit(f"{f} is not XL-1's encoder {meta}: {({k: r.get(k) for k in meta})}")
    ref = C.EltraRef("h64T24_s0_vol", EltraState(*jax.tree_util.tree_map(jnp.asarray, r["state"])),
                     eltra_cfg(64, 24))
    return ref, hashlib.sha256(raw).hexdigest()[:16]


def load_block(ctx, rc, pe, ds, b, need, eref, norm):
    """campaign.load_block, refusing an ELTRA cache hit: blocks are always computed in place
    (float32), so a run cannot mix cached float16 inputs with computed float32 ones (review 3,
    finding 10)."""
    if need.skb and C.cache_file(ctx, rc, pe, ds, eref, b).exists():
        raise SystemExit(f"an ELTRA cache block exists for {ds.name} block {b}: the mandate runner "
                         "computes its inputs in place (float32); use a new --out")
    return C.load_block(ctx, rc, pe, ds, b, need, eref, norm)


# ------------------------------------------------------------------------------------------------
# Artifacts: identity, strict JSON, atomic writes
# ------------------------------------------------------------------------------------------------
def jdigest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save(obj, path: Path) -> None:
    """campaign.save with a temporary name unique to this writer (host, process), so two
    writers of one destination never share a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(C.to_np(obj), f)
    os.replace(tmp, path)


def clean(x):
    """Non-finite numbers as null (strict JSON)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_json(path: Path, obj) -> None:
    """Strict JSON: non-finite numbers are written as null (a reason says why, where it matters)."""
    path.write_text(json.dumps(clean(obj), indent=1, allow_nan=False, default=str))


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
def pe_for(pe, ev: str):
    return T.cost_scale(pe, 2.0) if ev == "cost2x" else pe


def tape_for(ev: str) -> str:
    return "equal_weight" if ev == "ew" else "mandate"


def _parents_np(out, i=None) -> dict:
    p = out.parents if i is None else jax.tree_util.tree_map(lambda a: a[i], out.parents)
    return {f: np.asarray(getattr(p, f)) for f in T.Parents._fields if getattr(p, f) is not None}


def _concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


EP_FIELDS = ("bad", "gross_bound", "px_bad", "gross_legs", "near_cap", "settle_cap", "decisions",
             "decisions_active", "max_gross", "cash_end", "value_end", "pos_end", "u_ref_end")
EP_BOOL = ("bad", "gross_bound", "px_bad", "near_cap", "settle_cap")
_EVAL_FNS: dict = {}


def _eval_fn(arm, be, pe, ev, control):
    """One compiled evaluation per (arm, condition, control) and process."""
    control = "fixed_pace" if control in T.FIXED_PACE else control  # one program for the family
    k = (id(be), id(pe), None if arm is None else (arm.name, cfg_sha(arm.cfg)), ev, control)
    if k not in _EVAL_FNS:
        fn = MA.make_eval(arm, be, pe_for(pe, ev), tape_for(ev), control)
        _EVAL_FNS[k] = jax.jit(fn) if control is not None else \
            jax.jit(jax.vmap(fn, in_axes=(0, None, None)))
    return _EVAL_FNS[k]


def result_ident(tag: dict, ev: str, ds: C.DataSet) -> dict:
    """What one result is: its executor (and checkpoint and parameter digest), its condition, its
    tape and its path set. Stored in the result and checked at merge, so a result moved to another
    slot (another condition, checkpoint or executor) is caught (review of A3, B03)."""
    return dict(tag, ev=ev, tape=tape_for(ev), cost=2.0 if ev == "cost2x" else 1.0, set=ds_ident(ds))


def evaluate(ctx, rc, pe, be, ds, need, norm, eref, evs=EVALS, arm=None, params=None, seeds=(0,),
             control=None, key=None, tag: dict | None = None) -> dict:
    """{(seed, ev): {'parents': {...}, 'keys', 'episodes', per-episode fields, failure counts,
    'ident'}}."""
    if control is None:
        CF.check_eval(seeds, [ds])
    else:
        CF.check_eval_baseline([ds])
    key = jax.random.PRNGKey(5) if key is None else key
    res = {}
    for ev in evs:
        f = _eval_fn(arm, be, pe, ev, control)
        parts = {s: [] for s in seeds}
        eps = {s: {k: [] for k in EP_FIELDS} for s in seeds}
        keys = []
        for b in range(ds.n_blocks):
            ep = load_block(ctx, rc, pe, ds, b, need, eref, norm)
            keys.append(np.asarray(ep.key))
            if control is None:
                out = f(params, ep, jax.random.fold_in(key, b))
            else:
                shares = jnp.asarray(T.FIXED_PACE[control], jnp.float32) if control in T.FIXED_PACE \
                    else None
                out = f(shares, ep, jax.random.fold_in(key, b))
            for i, s in enumerate(seeds):
                o = out if control is not None else jax.tree_util.tree_map(lambda a: a[i], out)
                parts[s].append(_parents_np(o))
                for k in EP_FIELDS:
                    eps[s][k].append(np.asarray(getattr(o, k)))
        for s in seeds:
            e = {k: np.concatenate(v) for k, v in eps[s].items()}
            tg = tag if tag is not None else dict(executor=control or (arm.name if arm else None))
            res[(s, ev)] = dict(ident=result_ident(tg, ev, ds),
                                parents=_concat(parts[s]), keys=np.concatenate(keys),
                                episodes=int(e["bad"].shape[0]), v0=float(pe.v0),
                                bad=int(e["bad"].sum()), gross_bound=int(e["gross_bound"].sum()),
                                px_bad=int(e["px_bad"].sum()), near_cap=int(e["near_cap"].sum()),
                                gross_legs=float(e["gross_legs"].sum()),
                                decisions=float(e["decisions"].sum()),
                                decisions_active=float(e["decisions_active"].sum()),
                                episode=e)
    return res


def control_names(fixed: bool = True) -> tuple[str, ...]:
    return T.CONTROLS + (tuple(T.FIXED_PACE) if fixed else ())


def run_controls(ctx, sc, rc, pe, be, sets, mdc: str) -> None:
    """The mandatory controls on the development set (`controls.pkl`, every condition), and
    (`controls_ext.pkl`) the mandatory controls on the validation set and the fixed-pace family on
    both sets (amendment A3). Both carry the controls manifest's digest."""
    f, fx = ctx.out / "raw" / "controls.pkl", ctx.out / "raw" / "controls_ext.pkl"
    if not f.exists():
        t0 = time.perf_counter()
        out = {}
        for c in T.CONTROLS:
            t1 = time.perf_counter()
            out[c] = evaluate(ctx, rc, pe, be, sets["dev"], Need(), None, None, control=c,
                              tag=dict(executor=c))
            ctx.log(f"control {c}: dev IS {T.pooled_is(T.parents_np(_wrap(out[c][(0, 'base')]))):.3f} bp "
                    f"({time.perf_counter() - t1:.1f}s)")
        save(dict(results=out, wall_s=time.perf_counter() - t0, manifest=mdc, kind="controls"), f)
    if not fx.exists():
        t0 = time.perf_counter()
        val, dev = {}, {}
        for c in control_names():
            val[c] = evaluate(ctx, rc, pe, be, sets["val"], Need(), None, None, evs=("base",),
                              control=c, tag=dict(executor=c))
            if c in T.FIXED_PACE:
                dev[c] = evaluate(ctx, rc, pe, be, sets["dev"], Need(), None, None, control=c,
                                  tag=dict(executor=c))
            ctx.log(f"control {c}: validation IS "
                    f"{T.pooled_is(T.parents_np(_wrap(val[c][(0, 'base')]))):.3f} bp")
        save(dict(val=val, dev=dev, wall_s=time.perf_counter() - t0, manifest=mdc,
                  kind="controls_ext"), fx)


def _wrap(r: dict) -> dict:
    """The stored per-parent arrays of a result (what `mtask.parents_np` reads)."""
    return r["parents"]


# ------------------------------------------------------------------------------------------------
# Fit (checkpoints, resume, validation selection, failure history)
# ------------------------------------------------------------------------------------------------
def n_updates_for(sh: MA.Shared, rc) -> int:
    return max(1, int(round(sh.fit_hours / (sh.n_envs * rc.horizon))))


def ckpt_updates(sc: MScale, n_updates: int) -> list[int]:
    return sorted({max(1, int(round(f * n_updates))) for f in sc.checkpoints})


def val_check(x: dict, n_eps: int) -> tuple[float | None, dict]:
    """(pooled validation IS, or None; {reason: count}) of one validation result."""
    v = T.pooled_is(T.parents_np(_wrap(x)))
    why = {k: int(n) for k, n in (("val_nonfinite_episode", x["bad"]),
                                  ("val_gross_scaled_episode", x["gross_bound"]),
                                  ("val_price_violation_episode", x["px_bad"]),
                                  ("val_missing_episodes", n_eps - x["episodes"]),
                                  ("val_nonfinite_is", 0 if math.isfinite(v) else 1)) if n}
    return (None if why else float(v)), why


def val_is(ctx, rc, pe, be, arm, params, seeds, ds, need, norm, eref) -> dict:
    """{seed: (validation IS or None, {reason: count})}: an invalid checkpoint is never
    selected, and its reasons are counted in the fit's failure history."""
    r = evaluate(ctx, rc, pe, be, ds, need, norm, eref, evs=("base",), arm=arm, params=params,
                 seeds=seeds)
    return {s: val_check(r[(s, "base")], ds.n_eps) for s in seeds}


def _finite_tree(tree) -> bool:
    return bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(tree)))


def digest(tree) -> str:
    h = hashlib.sha256()
    for x in jax.tree_util.tree_leaves(tree):
        a = np.ascontiguousarray(np.asarray(x))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def fit_ident(md: str, arm: str, seed: int, lr: float, lr_index: int, n_updates: int, ckpts,
              sh: MA.Shared, pool: C.DataSet, val: C.DataSet, role: str) -> dict:
    """Everything a fit's artifacts (checkpoint, fit file) must match to be reused."""
    return dict(manifest=md, arm=arm, seed=int(seed), lr=float(lr), lr_index=int(lr_index),
                n_updates=int(n_updates), ckpts=[int(c) for c in ckpts], fit_hours=int(sh.fit_hours),
                n_envs=int(sh.n_envs), pool=ds_ident(pool), val=ds_ident(val), role=role)


def _add(fails: dict, s, reason: str, n=1) -> None:
    if n:
        fails[s][reason] = fails[s].get(reason, 0) + int(n)


def fit(ctx, label, arm, rc, pe, be, pool, val, seeds, lr, n_updates, ckpts, need, norm, eref,
        auth=None, ident: dict | None = None) -> dict:
    """PPO on pool blocks 0 .. n_updates - 1 for `seeds` (vmapped). Validation at each checkpoint;
    each seed keeps its best valid checkpoint (pooled validation IS). Resumes from
    `ckpt_<label>.pkl` only if that checkpoint's identity is `ident`. Failure history: sticky
    counts by reason, at the initial validation, every update (rollout episodes, losses,
    parameters, optimizer state) and every checkpoint (validation, parameters, optimizer state),
    kept in the checkpoint across resumes. A fit with any count is failed: never eligible at rate
    selection and never a complete unit at merge."""
    CF.check_fit(seeds, pool, val, auth)
    S = len(seeds)
    cf = ctx.out / "raw" / f"ckpt_{label}.pkl"
    pkeys = jnp.stack([jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 4242), s)
                       for s in seeds])
    lrs = jnp.full((S,), lr, jnp.float32)
    t_start = time.perf_counter()
    if cf.exists():
        st = C.load(cf)
        if st.get("ident") != ident:
            raise SystemExit(f"{cf} belongs to another fit (identity {st.get('ident')} != {ident}): "
                             "use a new --out")
        params = jax.tree_util.tree_map(jnp.asarray, st["params"])
        opt = jax.tree_util.tree_map(jnp.asarray, st["opt"])
        start, curve, best, logs = st["update"], st["curve"], st["best"], st["logs"]
        fails = st["failures"]
        want_curve = [0] + [c for c in ckpts if c <= start]
        if not (start in ckpts and [lg_["update"] for lg_ in logs] == list(range(start))
                and [c["update"] for c in curve] == want_curve):
            raise SystemExit(f"{cf}: its update ({start}), logs and curve disagree; use a new --out")
        wall0, comp0, e2e0 = st["wall_s"], st["compile_s"], st["e2e_s"]
        ctx.log(f"  {label}: resuming at update {start}")
    else:
        params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pkeys, lrs)
        start, curve, logs, wall0, comp0, e2e0 = 0, [], [], 0.0, 0.0, 0.0
        best = {s: dict(val_is=None, update=0, params=None) for s in seeds}
        fails = {s: {} for s in seeds}
    if start == 0 and not curve:  # the initial policies, for reference (never selected)
        v = val_is(ctx, rc, pe, be, arm, params, seeds, val, need, norm, eref)
        for s in seeds:
            for k, n in v[s][1].items():
                _add(fails, s, f"init_{k}", n)
        curve.append(dict(update=0, hours=0, val_is={s: v[s][0] for s in seeds},
                          val_reasons={s: v[s][1] for s in seeds}, initial=True))
    upd = jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))
    wall, t_comp, comp = 0.0, 0.0, None
    for u in range(start, n_updates):
        ep = load_block(ctx, rc, pe, pool, u, need, eref, norm)
        if comp is None:
            t0 = time.perf_counter()
            comp = upd.lower(params, opt, ep, pkeys, jnp.int32(u), lrs).compile()
            t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        params, opt, lg = comp(params, opt, ep, pkeys, jnp.int32(u), lrs)
        jax.block_until_ready(params)
        wall += time.perf_counter() - t0
        rec = dict(update=u)
        for k in ("train_is_bp", "bad", "gross_bound", "px_bad", "nonfinite_update"):
            rec[k] = np.asarray(lg[k]).tolist()
        # per level: (policy loss, value loss, entropy, KL) and (policy, value) mask mass
        rec["levels"] = {k: np.asarray(v).tolist() for k, v in lg.items()
                         if k.endswith("_stats") or k.endswith("_mask")}
        logs.append(rec)
        for i, s in enumerate(seeds):
            _add(fails, s, "train_nonfinite_episode", rec["bad"][i])
            _add(fails, s, "train_gross_scaled_episode", rec["gross_bound"][i])
            _add(fails, s, "train_price_violation_episode", rec["px_bad"][i])
            _add(fails, s, "train_nonfinite_update_level", rec["nonfinite_update"][i])
            _add(fails, s, "train_nonfinite_is", 0 if math.isfinite(rec["train_is_bp"][i]) else 1)
        if u + 1 in ckpts:
            v = val_is(ctx, rc, pe, be, arm, params, seeds, val, need, norm, eref)
            curve.append(dict(update=u + 1, hours=(u + 1) * rc.n_envs * rc.horizon,
                              val_is={s: v[s][0] for s in seeds},
                              val_reasons={s: v[s][1] for s in seeds}))
            for i, s in enumerate(seeds):
                p_i = C.to_np(jax.tree_util.tree_map(lambda a: a[i], params))
                o_i = C.to_np(jax.tree_util.tree_map(lambda a: a[i], opt))
                for k, n in v[s][1].items():
                    _add(fails, s, k, n)
                fin = _finite_tree(p_i) and _finite_tree(o_i)  # every leaf, critic included
                _add(fails, s, "ckpt_nonfinite_params_or_optimizer", 0 if fin else 1)
                b = best[s]["val_is"]
                if v[s][0] is not None and fin and (b is None or v[s][0] < b):
                    best[s] = dict(val_is=v[s][0], update=u + 1, params=p_i)
            e2e = e2e0 + time.perf_counter() - t_start
            save(dict(ident=ident, params=params, opt=opt, update=u + 1, curve=curve, best=best,
                      logs=logs, failures=fails, wall_s=wall0 + wall, compile_s=comp0 + t_comp,
                      e2e_s=e2e), cf)
            ctx.log(f"  {label} checkpoint {u + 1}/{n_updates}: validation IS "
                    + ", ".join(f"s{s} {v[s][0] if v[s][0] is None else round(v[s][0], 3)}"
                                for s in seeds) + " bp")
    final = {s: C.to_np(jax.tree_util.tree_map(lambda a: a[i], params)) for i, s in enumerate(seeds)}
    for i, s in enumerate(seeds):
        if not (_finite_tree(final[s]) and _finite_tree(jax.tree_util.tree_map(lambda a: a[i], opt))):
            _add(fails, s, "final_nonfinite_params_or_optimizer")
        if best[s]["params"] is None:
            _add(fails, s, "no_valid_checkpoint")
    wall, t_comp = wall0 + wall, comp0 + t_comp
    e2e = e2e0 + time.perf_counter() - t_start
    ticks = n_updates * rc.n_envs * rc.horizon * S
    ctx.add_stat("fit", label=label, arm=arm.name, seeds=list(seeds), lr=lr, updates=n_updates,
                 wall_s=wall, compile_s=t_comp, e2e_s=e2e, ticks=ticks,
                 ticks_per_s=ticks / max(wall, 1e-9))
    ctx.log(f"fit {label}: {ticks:,} simulated hours in {wall:.1f}s (end to end {e2e:.1f}s), "
            f"compile {t_comp:.1f}s, failures {fails}")
    return dict(ident=ident, label=label, arm=arm.name, seeds=list(seeds), lr=lr, curve=curve,
                best={s: dict(val_is=best[s]["val_is"], update=best[s]["update"]) for s in seeds},
                params={s: best[s]["params"] for s in seeds}, final_params=final,
                final_update=n_updates, failures=fails,
                failed={s: bool(fails[s]) for s in seeds}, logs=logs,
                n_updates=n_updates, wall_s=wall, compile_s=t_comp, e2e_s=e2e)


def select_rate(fits: list[dict], seed: int, lrs: list[float]) -> dict:
    """The rate of one arm: the best selected checkpoint's validation IS of the tuning seed's
    fits, among fits without any recorded failure; ties go to the smaller rate. No eligible fit:
    `index` is None (the run stops: there is no fallback)."""
    v = [f["best"][seed]["val_is"] for f in fits]
    ok = [not f["failed"][seed] and v[i] is not None and math.isfinite(v[i])
          for i, f in enumerate(fits)]
    pool = [i for i in range(len(lrs)) if ok[i]]
    i_best = min(pool, key=lambda i: (v[i], lrs[i])) if pool else None
    return dict(index=i_best, lr=None if i_best is None else lrs[i_best],
                val_is={str(lr): v[i] for i, lr in enumerate(lrs)},
                eligible={str(lr): ok[i] for i, lr in enumerate(lrs)},
                failures={str(lr): f["failures"][seed] for lr, f in zip(lrs, fits)},
                any_eligible=bool(pool))


# ------------------------------------------------------------------------------------------------
# Campaign
# ------------------------------------------------------------------------------------------------
def _wait(files, timeout_s: float, what: str, check=None) -> None:
    """Wait for files; with `check(path) -> bool`, a file counts only once it passes it (its
    identity is this experiment's), so a stray or foreign file never releases a barrier."""
    t0 = time.perf_counter()
    ok = lambda f: Path(f).exists() and (check is None or check(Path(f)))  # noqa: E731
    while not all(ok(f) for f in files):
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"{what}: missing {[str(f) for f in files if not ok(f)][:3]}")
        time.sleep(5)


def lr_label(arm: str, i: int, seed: int) -> str:
    """Fit label: the arm, the index of its rate in the tuning grid, the seed."""
    return f"{arm}_r{i}_s{seed}"


def planned_fits(plan: dict, sel: dict | None) -> dict:
    """{label: (arm, seed, rate index, role)} of every fit the plan needs; `sel` = {arm: index}
    once the rates are chosen (None: only the rate check's fits)."""
    out = {}
    lrs = plan["lrs"]
    if plan["rate_check"]:
        for a in ("H", "F"):
            for i in range(len(lrs)):
                out[lr_label(a, i, plan["tuning_seed"])] = (a, plan["tuning_seed"], i, "tuning")
    if sel is not None:
        for s in plan["seeds"]:
            for a in ("H", "F"):
                lab = lr_label(a, sel[a], s)
                if lab not in out:
                    out[lab] = (a, s, sel[a], "assessment")
    return out


def acquire_lease(raw: Path, shard: int, nshards: int, lid: str) -> Path:
    """One writer per shard index and launch (review 3, finding 10): the shard index is checked,
    the launch id must be fresh (no barrier of it exists), and `lease_shard<k>.json` is created
    exclusively. A lease of another launch is taken over only if that launch's shard finished
    (its barrier exists); otherwise the run stops, naming the lease to remove if that launch is
    known to be dead."""
    if not (isinstance(shard, int) and isinstance(nshards, int) and 0 <= shard < nshards):
        raise SystemExit(f"SHARD must lie in [0, NSHARDS): {shard}, {nshards}")
    raw.mkdir(parents=True, exist_ok=True)
    import fcntl  # noqa: PLC0415
    with open(raw / ".lease.lock", "a") as lk:  # every lease transition under one lock
        fcntl.flock(lk, fcntl.LOCK_EX)
        if (raw / f"done_shard{shard}_{lid}").exists():
            raise SystemExit(f"shard {shard} of LAUNCH_ID {lid!r} finished already in {raw.parent}: "
                             "use a fresh LAUNCH_ID")
        f = raw / f"lease_shard{shard}.json"
        if f.exists():
            old = json.loads(f.read_text())
            if old.get("launch_id") == lid:
                raise SystemExit(f"shard {shard} of launch {lid!r} already has a writer ({old})")
            if not (raw / f"done_shard{shard}_{old.get('launch_id')}").exists():
                raise SystemExit(f"shard {shard} is leased by launch {old.get('launch_id')!r}, which "
                                 f"has not finished ({f}); if that launch is dead, remove the file")
            f.rename(raw / f"lease_shard{shard}_{old.get('launch_id')}.released.json")
        me = dict(launch_id=lid, shard=shard, nshards=nshards, host=socket.gethostname(),
                  pid=os.getpid(), started=dt.datetime.now().isoformat())
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "w") as h:
            h.write(json.dumps(me))
    return f


def barrier_record(md: str, lid: str, shard: int, nshards: int) -> dict:
    return dict(manifest=md, launch_id=lid, shard=shard, nshards=nshards)


def barrier_ok(path: Path, md: str, lid: str, nshards: int) -> bool:
    """A shard's completion marker releases the merge only if it is this experiment's, this
    launch's and of this shard count (review of A3, B26)."""
    try:
        r = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (r.get("manifest"), r.get("launch_id"), r.get("nshards")) == (md, lid, nshards) \
        and path.name == f"done_shard{r.get('shard')}_{lid}"


def run_all(ctx, sc, args, cfg, rc, pe, be, norm, eref, plan, md: str, mdc: str) -> None:
    h_arm, f_arm, _ = MA.make_arms(cfg, be.n)
    arms = {"H": h_arm, "F": f_arm}
    n_up = n_updates_for(cfg.shared, rc)
    ck = ckpt_updates(sc, n_up)
    seeds = plan["seeds"]
    fit_seeds = sorted(set(seeds) | ({plan["tuning_seed"]} if plan["rate_check"] else set()))
    sets = data_sets(sc, fit_seeds, n_up, cfg.shared.n_envs)
    CF.check_exploration(fit_seeds, list(sets.values()))
    need = need_of(cfg)
    raw = ctx.out / "raw"
    lid = launch_id()
    acquire_lease(raw, ctx.shard, ctx.nshards, lid)
    if ctx.shard == 0:
        run_controls(ctx, sc, rc, pe, be, sets, mdc)
    lrs = plan["lrs"]

    def ident_of(lab):
        a, s, i, role = planned_fits(plan, sel_idx)[lab]
        return fit_ident(md, a, s, lrs[i], i, n_up, ck, cfg.shared, sets[f"pool{s}"], sets["val"], role)

    def fit_ok(lab):
        def check(p: Path) -> bool:
            try:
                return C.load(p).get("ident") == ident_of(lab)
            except Exception:  # noqa: BLE001  (a file being written)
                return False
        return check

    def run_fit(lab):
        a, s, i, _ = planned_fits(plan, sel_idx)[lab]
        ff = raw / f"fit_{lab}.pkl"
        if ff.exists():
            if C.load(ff).get("ident") != ident_of(lab):
                raise SystemExit(f"{ff} belongs to another fit: use a new --out")
            return
        r = fit(ctx, lab, arms[a], rc, pe, be, sets[f"pool{s}"], sets["val"], [s], lrs[i], n_up, ck,
                need, norm, eref, ident=ident_of(lab))
        save(r, ff)

    # learning-rate check: every (arm, rate) on the tuning seed, spread over shards
    sel_idx = None
    items = list(planned_fits(plan, None))
    for j, lab in enumerate(items):
        if ctx.mine(j):
            run_fit(lab)
    _wait([raw / f"fit_{lab}.pkl" for lab in items], ctx.barrier_timeout_s, "learning-rate check",
          check=None)
    for lab in items:  # every rate fit is this experiment's
        if not fit_ok(lab)(raw / f"fit_{lab}.pkl"):
            raise SystemExit(f"fit_{lab}.pkl belongs to another fit: use a new --out")
    sel = {}
    for a in ("H", "F"):
        if plan["rate_check"]:
            fits = [C.load(raw / f"fit_{lr_label(a, i, plan['tuning_seed'])}.pkl")
                    for i in range(len(lrs))]
            sel[a] = select_rate(fits, plan["tuning_seed"], lrs)
        else:
            i_best = len(lrs) // 2
            sel[a] = dict(index=i_best, lr=lrs[i_best], val_is=None, any_eligible=True,
                          eligible=None, failures=None)
    if ctx.shard == 0:
        write_json(ctx.out / "lr_selection.json", dict(manifest=md, plan=plan, arms=sel))
    dead = [a for a in ("H", "F") if not sel[a]["any_eligible"]]
    if dead:
        raise SystemExit(f"no eligible learning rate for {dead} on the tuning seed: selection "
                         "aborted (no fallback; lr_selection.json records every rate's failures)")
    sel_idx = {a: sel[a]["index"] for a in ("H", "F")}
    # fits and evaluation of this shard's assessment seeds
    for s in ctx.my_seeds(seeds):
        for a in ("H", "F"):
            lab = lr_label(a, sel_idx[a], s)
            run_fit(lab)
            r = C.load(raw / f"fit_{lab}.pkl")
            ef = raw / f"eval_{a}_s{s}.pkl"
            ident = eval_ident(md, r, s, cfg)
            if ef.exists() and C.load(ef).get("ident") == ident:
                continue  # these exact checkpoints were evaluated already
            res, t0 = {}, time.perf_counter()
            for which, p in (("selected", r["params"][s]), ("final", r["final_params"][s])):
                if which == "final" and not cfg.shared.validation_controls:
                    continue
                if p is None or not _finite_tree(p):
                    res[which] = None  # nothing valid to evaluate; the fit is failed anyway
                    continue
                params = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], p)
                res[which] = evaluate(ctx, rc, pe, be, sets["dev"], need, norm, eref, arm=arms[a],
                                      params=params, seeds=[s],
                                      tag=dict(executor=a, seed=int(s), checkpoint=which,
                                               params=digest(p)))
            save(dict(ident=ident, arm=a, seed=s, lr=r["lr"], results=res,
                      wall_s=time.perf_counter() - t0, best=r["best"][s]), ef)
            if res.get("selected") is not None:
                ctx.log(f"eval {a} seed {s}: dev IS "
                        f"{T.pooled_is(T.parents_np(_wrap(res['selected'][(s, 'base')]))):.3f} bp")
    (raw / f"done_shard{ctx.shard}_{lid}").write_text(json.dumps(dict(
        barrier_record(md, lid, ctx.shard, ctx.nshards), finished=dt.datetime.now().isoformat())))
    if ctx.shard == 0:
        _wait([raw / f"done_shard{k}_{lid}" for k in range(ctx.nshards)],
              ctx.barrier_timeout_s, "shards", check=lambda f: barrier_ok(f, md, lid, ctx.nshards))
        merge(ctx.out, sc, cfg, seeds, be.n, plan=plan)


def eval_ident(md: str, r: dict, s: int, cfg: MA.ArmsCfg) -> dict:
    """An evaluation belongs to one fit (its identity) and to its exact checkpoints."""
    p, fp = r["params"][s], r["final_params"][s]
    return dict(manifest=md, fit=jdigest(r["ident"]), arm=r["arm"], seed=int(s),
                selected_update=r["best"][s]["update"],
                selected=digest(p) if p is not None else None,
                final=digest(fp) if (fp is not None and cfg.shared.validation_controls) else None)


_LOCAL_LAUNCH = f"local-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"


def launch_id() -> str:
    """Barrier namespace of one launch (every shard of a launch gets the same LAUNCH_ID), so a
    marker left by an earlier launch never releases the merge. A single local process without
    LAUNCH_ID gets a fresh one."""
    return os.environ.get("LAUNCH_ID", _LOCAL_LAUNCH)


# ------------------------------------------------------------------------------------------------
# Merge: verification of every planned artifact, then the summary (descriptive)
# ------------------------------------------------------------------------------------------------
def _d(r) -> dict:
    return T.parents_np(_wrap(r))


TAPE_FIELDS = ("q", "B", "v_ref", "deadline", "issue", "slices", "adv")
DEADLINES = (2, 6, 12, 24)
PER_DIRECTIVE = ("slices", "v_ref", "issue", "deadline")


def _tape(r: dict) -> dict:
    return {f: r["parents"][f] for f in TAPE_FIELDS}


def _same_tape(a: dict, b: dict) -> bool:
    return all(np.shape(a[f]) == np.shape(b[f]) and np.array_equal(a[f], b[f]) for f in TAPE_FIELDS)


def check_result(x, keys: np.ndarray, K: int, N: int, L: int, what: str, v0: float | None = None,
                 ident: dict | None = None, surcharge: bool = False) -> list[str]:
    """Every check one evaluation result must pass before it enters a measure (review 3,
    findings 2 and 8, and the review of A3): its identity (executor, checkpoint, parameters,
    condition, tape, set); fields, shapes and dtypes; finiteness of every number; the planned
    episode keys, in order (coverage, order, no duplicate block); the planned initial value; no
    failed episode (non-finite, gross-scaled, non-positive price, settlement at the cap), with the
    per-episode gross flags consistent with the scaled-leg counts; the tape's schedule (issue
    hours, deadlines, settlement slices); per parent, filled + settled = q, sides of every leg,
    unfilled = |r| B, S = cost + timing, the stored denominator = |q| B, market + passive = filled,
    positive execution prices; per episode, the account (cash out = sum of q B + sum of S;
    holdings = the reference's), every comparison failing closed on a non-finite operand; and a
    positive scored denominator with finite derived measures. Tolerances are float32 accounting
    (stated at each). `surcharge`: the result is of a control environment of the execution study, so it
    must hold the surcharge's fields (refused otherwise): S = cost + timing + state, state = market +
    passive + settlement >= 0, and none of it in cash."""
    out = []
    fields = [f for f in T.Parents._fields if surcharge or f not in T.STATE_FIELDS]
    E = keys.shape[0]
    if not isinstance(x, dict) or not isinstance(x.get("parents"), dict):
        return [f"{what}: no per-parent arrays"]
    if ident is not None and clean(x.get("ident")) != clean(ident):
        return [f"{what}: its identity {x.get('ident')} is not the planned {ident}"]
    p = x["parents"]
    if set(p) != set(fields):
        return [f"{what}: fields {sorted(set(p) ^ set(fields))} differ from the planned ones"]
    for f in fields:
        want = (E, K) if f in PER_DIRECTIVE else (E, K, N)
        if np.shape(p[f]) != want or np.asarray(p[f]).dtype != np.float32:
            return [f"{what}: {f} has shape {np.shape(p[f])} and dtype {np.asarray(p[f]).dtype}, "
                    f"planned {want} float32"]
    ep = x.get("episode")
    if not isinstance(ep, dict) or set(ep) != set(EP_FIELDS):
        return [f"{what}: no per-episode record"]
    for f in EP_FIELDS:
        want = (E, N) if f in ("pos_end", "u_ref_end") else (E,)
        if np.shape(ep[f]) != want or (f in EP_BOOL) != (np.asarray(ep[f]).dtype == np.bool_):
            return [f"{what}: episode field {f} has shape {np.shape(ep[f])} and dtype "
                    f"{np.asarray(ep[f]).dtype}, planned {want}"]
    bad = [f for f in fields if not np.isfinite(np.asarray(p[f], np.float64)).all()]
    bad += [f"episode.{f}" for f in EP_FIELDS if not np.isfinite(np.asarray(ep[f], np.float64)).all()]
    if bad:
        out.append(f"{what}: non-finite values in {bad}")
    if np.shape(x.get("keys")) != np.shape(keys) or not np.array_equal(x["keys"], keys):
        out.append(f"{what}: its episode keys are not the planned keys in order")
    if x.get("episodes") != E:
        out.append(f"{what}: {x.get('episodes')} episodes, planned {E}")
    if v0 is not None and not (isinstance(x.get("v0"), float) and x["v0"] == v0):
        out.append(f"{what}: initial value {x.get('v0')}, planned {v0}")
    for k in ("bad", "gross_bound", "px_bad", "settle_cap"):
        n = int(np.asarray(ep[k]).sum())
        if n or x.get(k, 0) != n:
            out.append(f"{what}: {n} episodes flagged {k} (record says {x.get(k)})")
    gl = np.asarray(ep["gross_legs"], np.float64)
    if not np.array_equal(np.asarray(ep["gross_bound"]), (gl > 0) | np.asarray(ep["settle_cap"])) \
            or (gl < 0).any() or (gl != np.round(gl)).any() or x.get("gross_legs") != float(gl.sum()):
        out.append(f"{what}: its gross flags and scaled-leg counts disagree")
    if out:
        return out
    g = {f: np.asarray(p[f], np.float64) for f in fields}
    state = g["state"] if surcharge else 0.0
    issue_ok = np.array_equal(g["issue"], np.broadcast_to(24.0 * np.arange(K), (E, K)))
    dl_ok = np.isin(g["deadline"], DEADLINES).all() and np.array_equal(g["slices"], g["deadline"] * L)
    if not (issue_ok and dl_ok):
        out.append(f"{what}: issue hours, deadlines or settlement slices are not the tape's schedule")
    q, B = g["q"], g["B"]
    aq, sg = np.abs(q), np.sign(q)
    tol_u = 1e-4 * aq + 1e-2  # units: float32 accumulation over a parent's slices
    ok = lambda m: np.asarray(m, bool)  # noqa: E731  (comparisons below are True when they pass)
    checks = dict(
        disposition=~ok(np.abs(g["filled"] + g["settled"] - q) <= tol_u),
        side=~ok((sg * g["filled"] >= -tol_u) & (sg * g["settled"] >= -1e-3)
                 & (sg * g["mkt_filled"] >= -tol_u) & (sg * g["pas_filled"] >= -tol_u)),
        unfilled=~ok(np.abs(g["unfilled"] - np.abs(g["settled"]) * B) <= 1e-5 * aq * B + 1e-3),
        parts=~ok(np.abs(g["S"] - g["cost"] - g["timing"] - state)
                  <= 1e-5 * (np.abs(g["cost"]) + np.abs(g["timing"]) + state) + 1e-2),
        denominator=~ok(np.abs(g["notional"] - aq * B) <= 1e-6 * aq * B + 1e-6),
        legs=~ok(np.abs(g["mkt_filled"] + g["pas_filled"] - g["filled"]) <= tol_u),
        price=(q != 0) & ~ok(g["min_px"] > 0),
        counts=~ok((g["requeues"] >= 0) & (g["requeues"] == np.round(g["requeues"]))
                   & (g["rv_settle"] >= 0)))
    if surcharge:
        legs = [g[f] for f in T.STATE_FIELDS[1:]]
        checks["state"] = ~ok((np.abs(state - sum(legs)) <= 1e-5 * state + 1e-2)
                              & (np.minimum.reduce([state, *legs]) >= 0))
    for k, m in checks.items():
        if m.any():
            out.append(f"{what}: {int(m.sum())} parents fail the {k} check")
    qb = (q * B).reshape(E, -1)
    cash_out = float(x["v0"]) - np.asarray(ep["cash_end"], np.float64)
    want = qb.sum(1) + (g["S"] - state).reshape(E, -1).sum(1)  # the surcharge is never paid in cash
    tol = 4.0 + 2e-6 * np.abs(qb).sum(1)  # largest on the development set: 2.9e-7 of sum |q B|
    if not (np.abs(cash_out - want) <= tol).all():
        out.append(f"{what}: {int((~(np.abs(cash_out - want) <= tol)).sum())} episodes whose cash "
                   "does not reconcile with the tape and the shortfalls")
    # float32 accounts: positions drift by about 1e-7 of the units traded per operation; on the
    # full development set the largest drift of a control was 1.8e-6 of the asset's sum of |q|
    pe_, ur = np.asarray(ep["pos_end"], np.float64), np.asarray(ep["u_ref_end"], np.float64)
    if not (np.abs(pe_ - ur) <= 1e-5 * aq.sum(1) + 1e-2).all():
        out.append(f"{what}: holdings at the end differ from the reference portfolio's")
    d = T.parents_np(p)
    if not d["notional"][d["scored"]].sum() > 0:
        out.append(f"{what}: no scored notional")
    else:
        sm = T.summary(d)
        nf = [k for k, v in sm.items() if not math.isfinite(v)]
        if nf:
            out.append(f"{what}: derived measures {nf} are not finite")
    return out


def _load(path: Path, reasons: list, what: str, keys: tuple = ()):
    """A pickled artifact, or None with a reason: missing, unreadable, not a dict, or without the
    planned top-level keys (a pickled None is not evidence; review of A3, B07)."""
    if not path.exists():
        reasons.append(f"{what}: missing ({path.name})")
        return None
    try:
        x = C.load(path)
    except Exception as e:  # noqa: BLE001
        reasons.append(f"{what}: unreadable ({type(e).__name__})")
        return None
    if not isinstance(x, dict) or not all(k in x for k in keys):
        reasons.append(f"{what}: not the planned record (a {type(x).__name__}; keys {keys})")
        return None
    return x


def derived_history(r: dict, s: int) -> tuple[dict, dict]:
    """The failure counts that a fit's logs and validation curve imply, and the earliest best
    valid checkpoint they imply (review of A3, B02): what the stored `failures`, `failed` and
    `best` must agree with."""
    f: dict = {}
    for lg in r["logs"]:
        i = r["seeds"].index(s)
        for k, name in (("bad", "train_nonfinite_episode"), ("gross_bound", "train_gross_scaled_episode"),
                        ("px_bad", "train_price_violation_episode"),
                        ("nonfinite_update", "train_nonfinite_update_level")):
            if lg[k][i]:
                f[name] = f.get(name, 0) + int(lg[k][i])
        if not math.isfinite(lg["train_is_bp"][i]):
            f["train_nonfinite_is"] = f.get("train_nonfinite_is", 0) + 1
    best = dict(val_is=None, update=0)
    for c in r["curve"]:
        for k, n in (c["val_reasons"].get(s) or {}).items():
            name = f"init_{k}" if c.get("initial") else k
            f[name] = f.get(name, 0) + int(n)
        v = c["val_is"].get(s)
        if not c.get("initial") and v is not None and (best["val_is"] is None or v < best["val_is"]):
            best = dict(val_is=v, update=c["update"])
    return f, best


def verify_fit(r: dict, ck: dict | None, want: dict, s: int, n_up: int, ckpts: list, lab: str) -> list[str]:
    """A fit file and its checkpoint (review of A3, B01 and B02): identity, a complete and ordered
    history (every update logged, every planned validation), failure counts and the selected
    checkpoint consistent with that history, finite selected and final parameters, and a
    checkpoint at the last update whose parameters, history and failures are the fit's."""
    out = []
    if r.get("ident") != want:
        return [f"fit {lab}: its identity differs from the planned fit's"]
    try:
        if [lg["update"] for lg in r["logs"]] != list(range(n_up)) or r["n_updates"] != n_up:
            out.append(f"fit {lab}: its logs do not cover updates 0 .. {n_up - 1}")
        if [c["update"] for c in r["curve"]] != [0] + list(ckpts) or not r["curve"][0].get("initial"):
            out.append(f"fit {lab}: its validation curve is not the planned schedule")
        f, best = derived_history(r, s)
        stored = r["failures"][s]
        if any(stored.get(k, 0) != n for k, n in f.items()) or r["failed"][s] != bool(stored):
            out.append(f"fit {lab}: its failure record contradicts its logs and curve")
        if (r["best"][s]["update"], r["best"][s]["val_is"]) != (best["update"], best["val_is"]):
            out.append(f"fit {lab}: its selected checkpoint is not the earliest best of its curve")
        sel, fin = r["params"][s], r["final_params"][s]
        if sel is None or fin is None or not (_finite_tree(sel) and _finite_tree(fin)):
            if not stored:
                out.append(f"fit {lab}: missing or non-finite parameters without a recorded failure")
        if ck is None:
            out.append(f"fit {lab}: its checkpoint is missing")
        else:
            i = r["seeds"].index(s)
            cp = jax.tree_util.tree_map(lambda a: np.asarray(a)[i], ck["params"])
            if (ck.get("ident") != want or ck.get("update") != n_up or fin is None
                    or digest(cp) != digest(fin) or ck.get("logs") != r["logs"]
                    or ck.get("failures") != r["failures"]):
                out.append(f"fit {lab}: its checkpoint is not the fit's last state")
    except (KeyError, TypeError, ValueError, IndexError) as e:
        out.append(f"fit {lab}: malformed record ({type(e).__name__}: {e})")
    return out


def size_terciles(d: dict) -> np.ndarray:
    """Tercile (0, 1, 2) of each scored parent by its size |q| B / V_ref, formed once over the
    scored parents (ties by position); -1 for unscored parents."""
    m = d["scored"]
    idx = np.flatnonzero(m)
    size = d["notional"][idx] / np.maximum(d["_v_ref"][idx], 1e-12)
    order = np.lexsort((idx, size))
    t = np.full(d["q"].shape, -1, np.int64)
    t[idx[order]] = np.minimum((np.arange(idx.size) * 3) // max(idx.size, 1), 2)
    return t


def breakdown(d: dict, groups: dict) -> dict:
    """Disclosures by group (A3): IS, its cost and timing parts, the unfilled fraction, the
    settlement's cost and timing (bp of arrival notional), the passive share of the notional, the
    lowest execution price / B and the largest settled residual / expected slice volume."""
    out = {}
    for g, m in groups.items():
        m = d["scored"] & m
        den = d["notional"][m].sum()
        if den <= 0:
            continue
        bp = lambda f: float(1e4 * d[f][m].sum() / den)  # noqa: E731
        out[g] = dict(n=int(m.sum()), is_bp=bp("S"), cost_bp=bp("cost"), timing_bp=bp("timing"),
                      unfilled=float(d["unfilled"][m].sum() / den),
                      settle_cost_bp=bp("c_settle"), settle_timing_bp=bp("t_settle"),
                      passive_share=float((np.abs(d["pas_filled"]) * d["B"])[m].sum() / den),
                      min_px=float(d["min_px"][m].min()), max_rv_settle=float(d["rv_settle"][m].max()),
                      requeues=float(d["requeues"][m].sum()))
    return out


def groups_of(d: dict) -> dict:
    dl = d["_deadline"]
    st = size_terciles(d)
    g = {"all": np.ones(d["q"].shape, bool)}
    g.update({f"deadline_{D}h": dl == D for D in DEADLINES})
    g.update({f"size_t{t}": st == t for t in range(3)})
    g.update({f"deadline_{D}h_size_t{t}": (dl == D) & (st == t) for D in DEADLINES for t in range(3)})
    return g


def with_tape(r: dict) -> dict:
    """mtask.parents_np plus per-parent deadline and V_ref (for the disclosures)."""
    d = _d(r)
    E, K, N = np.shape(r["parents"]["q"])
    d["_deadline"] = np.repeat(np.asarray(r["parents"]["deadline"], np.float64).reshape(E, K, 1), N, 2).reshape(-1)
    d["_v_ref"] = np.repeat(np.asarray(r["parents"]["v_ref"], np.float64).reshape(E, K, 1), N, 2).reshape(-1)
    return d


# The defaults of every cycle and of any frozen candidate (amendment A3): a record that departs
# from any is a labelled sensitivity. Not among them since amendment A6: `lambda_clock`, a tuning
# choice of each arm (item 1); the flat champion ranks flat variants run under either clock (item 2). Amendment A5 would have replaced A3's matched pace by the
# common reference pace; its predeclared acceptance failed in every configuration, so A3's
# default stands in the code until the author decides (docs/hrl-search.md, A5, "Result").
CYCLE_DEFAULTS = (("init_pace", "matched"), ("validation_controls", True), ("fixed_pace", True),
                  ("passive", True), ("queue_reset", False), ("discount", "gamma"))


def a3_departures(cfg: MA.ArmsCfg, plan: dict, n: int) -> list[str]:
    """Departures from the defaults of every cycle (`CYCLE_DEFAULTS`, amendment A3; A5 not
    adopted; the advantage clock is no departure, A6) and from the programme's fixed rules: a
    record with any is a labelled sensitivity, never eligible for the flat champion or a freeze
    (review of A3, B11 and B12). The summary keeps the key `a3_departures`."""
    sh = cfg.shared
    d = [f"shared.{k} = {getattr(sh, k)!r}" for k, v in CYCLE_DEFAULTS if getattr(sh, k) != v]
    # A6 frees the clock on which lambda decays, not lambda's value (A3 item 2: 0.95; lambda = 1 is
    # a reported sensitivity) nor gamma, whose other way to 1 is `discount`
    d += [f"shared.ppo.{k} = {getattr(sh.ppo, k)!r}" for k in ("gae_lambda", "gamma")
          if getattr(sh.ppo, k) != getattr(PPOConfig(), k)]
    if plan["legacy_tuning"]:
        d.append("tuning seed = an assessment seed")
    if not plan["rate_check"]:
        d.append("no learning-rate check")
    if MA.asymmetric(cfg, n):
        d.append("asset subsampling in the slice level's batch")
    if plan["scale"] != "full":
        d.append(f"scale {plan['scale']}: not the programme's cycle size or development set")
    return d


def merge(out: Path, sc: MScale, cfg: MA.ArmsCfg, seeds, n: int, plan: dict | None = None) -> dict:
    """The descriptive summary, fail-closed. Every planned artifact must exist, carry this
    experiment's manifest digest and its own identity, and pass its checks (`check_result` for
    every result, `verify_fit` for every fit and checkpoint); the controls manifest is recomputed;
    the rate selection is recomputed from the verified tuning fits; any unplanned artifact is a
    defect. Unless every check passes, the primary aggregates and every gate are withheld (null,
    with the reasons); what the passing units show is reported apart, labelled as survivor
    diagnostics. An earlier summary is removed first, so a merge that stops leaves none."""
    for f in ("summary.json", "summary.md"):
        (out / f).unlink(missing_ok=True)
    raw = out / "raw"
    plan = plan or plan_of(sc, cfg, seeds, True)
    seeds = plan["seeds"]
    reasons: list[str] = []
    man, manc = out / "manifest.json", out / "manifest_controls.json"
    md = jdigest(json.loads(man.read_text())) if man.exists() else None
    mdc = jdigest(json.loads(manc.read_text())) if manc.exists() else None
    if md is None or mdc is None:
        reasons.append("a manifest is missing")
    if md is not None and json.loads(man.read_text()).get("plan") != json.loads(json.dumps(clean(plan))):
        reasons.append("the manifest's plan differs from this merge's plan")
    if mdc is not None and json.loads(manc.read_text()) != json.loads(
            json.dumps(clean(controls_manifest_of(sc)), sort_keys=True, default=str)):
        reasons.append("the controls manifest is not this code's and task's")
    rc, pe, be = setup(sc, cfg.shared.n_envs)
    v0 = float(pe.v0)
    L, K = be.L, T.n_directives(sc.horizon)
    n_up = n_updates_for(cfg.shared, rc)
    ck = ckpt_updates(sc, n_up)
    fit_seeds = sorted(set(seeds) | ({plan["tuning_seed"]} if plan["rate_check"] else set()))
    sets = data_sets(sc, fit_seeds, n_up, cfg.shared.n_envs)
    keys = {k: planned_keys(sets[k]) for k in ("dev", "val")}
    lrs = plan["lrs"]
    expected = {"controls.pkl", "controls_ext.pkl"}

    # ---- controls (mandatory on dev; validation and fixed-pace family): exact inventory
    ctrl = _load(raw / "controls.pkl", reasons, "controls", ("results", "manifest"))
    ext = _load(raw / "controls_ext.pkl", reasons, "controls on validation / fixed pace",
                ("val", "dev", "manifest"))
    for what, x in (("controls", ctrl), ("controls_ext", ext)):
        if x is not None and x.get("manifest") != mdc:
            reasons.append(f"{what}: not this experiment's (manifest digest)")
    cres = {}

    def take(where, c, st, ev):
        x = where.get(c) if isinstance(where, dict) else None
        x = x.get((0, ev)) if isinstance(x, dict) else None
        rr = check_result(x, keys[st], K, n, L, f"control {c}/{st}/{ev}", v0,
                          result_ident(dict(executor=c), ev, sets[st]))
        reasons.extend(rr)
        cres[(c, st, ev)] = None if rr else x
    if ctrl is not None:
        if set(ctrl["results"]) != set(T.CONTROLS):
            reasons.append(f"controls: {sorted(ctrl['results'])} are not the mandatory controls")
        for c in T.CONTROLS:
            for ev in EVALS:
                take(ctrl["results"], c, "dev", ev)
    if ext is not None:
        if set(ext["val"]) != set(control_names()) or set(ext["dev"]) != set(T.FIXED_PACE):
            reasons.append("controls_ext: not the planned controls")
        for c in control_names():
            take(ext["val"], c, "val", "base")
            if c in T.FIXED_PACE:
                for ev in EVALS:
                    take(ext["dev"], c, "dev", ev)
    tw = {(st, ev): cres.get(("twap", st, ev)) for st, ev in [("dev", e) for e in EVALS] + [("val", "base")]}
    for (c, st, ev), x in cres.items():  # one tape for every control, set and condition
        if x is not None and tw[(st, ev)] is not None and not _same_tape(_tape(x), _tape(tw[(st, ev)])):
            reasons.append(f"control {c}/{st}/{ev}: its tape differs from TWAP's")
    if tw[("dev", "cost2x")] is not None and tw[("dev", "base")] is not None \
            and not _same_tape(_tape(tw[("dev", "cost2x")]), _tape(tw[("dev", "base")])):
        reasons.append("the tape differs between cost conditions")
    ctrl_ok = not reasons and all(x is not None for x in cres.values()) and len(cres) == \
        len(T.CONTROLS) * len(EVALS) + len(control_names()) + len(T.FIXED_PACE) * len(EVALS)

    # ---- fits: every planned fit and checkpoint verified; the rate check recomputed from them
    fits, fit_bad = {}, set()

    def load_fit(lab, a, s, i, role):
        r = _load(raw / f"fit_{lab}.pkl", reasons, f"fit {lab}",
                  ("ident", "logs", "curve", "failures", "failed", "best", "params", "final_params"))
        c = _load(raw / f"ckpt_{lab}.pkl", reasons, f"checkpoint {lab}", ("ident", "params", "update"))
        want = fit_ident(md, a, s, lrs[i], i, n_up, ck, cfg.shared, sets[f"pool{s}"], sets["val"], role)
        if r is not None:
            rr = verify_fit(r, c, want, s, n_up, ck, lab)
            reasons.extend(rr)
            if rr:
                fit_bad.add(lab)
        fits[lab] = r
    sel = None
    if plan["rate_check"]:
        for lab, (a, s, i, role) in planned_fits(plan, None).items():
            load_fit(lab, a, s, i, role)
        js = out / "lr_selection.json"
        rec = json.loads(js.read_text()) if js.exists() else None
        tl = [lr_label(a, i, plan["tuning_seed"]) for a in ("H", "F") for i in range(len(lrs))]
        if all(fits[x] is not None and x not in fit_bad for x in tl):
            sel = {a: select_rate([fits[lr_label(a, i, plan["tuning_seed"])] for i in range(len(lrs))],
                                  plan["tuning_seed"], lrs) for a in ("H", "F")}
            if rec is None or rec.get("manifest") != md or clean(rec.get("arms")) != clean(sel):
                reasons.append("lr_selection.json is missing, foreign, or differs from the selection "
                               "recomputed from the tuning fits")
            for a in ("H", "F"):
                if not sel[a]["any_eligible"]:
                    reasons.append(f"{a}: no eligible learning rate on the tuning seed")
        else:
            reasons.append("the rate check is incomplete or one of its fits failed verification")
    else:
        sel = {a: dict(index=len(lrs) // 2, lr=lrs[len(lrs) // 2], any_eligible=True) for a in ("H", "F")}
    sel_idx = {a: sel[a]["index"] for a in ("H", "F")} if sel and all(
        sel[a]["index"] is not None for a in ("H", "F")) else None
    pf = planned_fits(plan, sel_idx)
    for lab, (a, s, i, role) in pf.items():
        if lab not in fits:
            load_fit(lab, a, s, i, role)
        r = fits[lab]
        if r is not None and lab not in fit_bad and r["failed"][s] and role == "assessment":
            reasons.append(f"fit {lab}: failed ({r['failures'][s]})")
        expected |= {f"fit_{lab}.pkl", f"ckpt_{lab}.pkl"}

    # ---- evaluations of the assessment seeds: every result of every checkpoint checked
    whiches = CKPTS if cfg.shared.validation_controls else ("selected",)
    arm_res = {a: {} for a in ("H", "F")}
    unit_ok = {}
    for s in seeds:
        good = sel_idx is not None
        for a in ("H", "F"):
            expected.add(f"eval_{a}_s{s}.pkl")
            if sel_idx is None:
                continue
            lab = lr_label(a, sel_idx[a], s)
            r = fits.get(lab)
            e = _load(raw / f"eval_{a}_s{s}.pkl", reasons, f"evaluation {a} seed {s}", ("ident", "results"))
            if r is None or e is None or lab in fit_bad or r["failed"][s]:
                good = False
                continue
            if e.get("ident") != eval_ident(md, r, s, cfg) or not isinstance(e["results"], dict):
                reasons.append(f"evaluation {a} seed {s}: not the evaluation of its fit's checkpoints")
                good = False
                continue
            ok_all = True
            for which in whiches:
                res = e["results"].get(which)
                p = r["params"][s] if which == "selected" else r["final_params"][s]
                for ev in EVALS:
                    x = res.get((s, ev)) if isinstance(res, dict) else None
                    want = result_ident(dict(executor=a, seed=int(s), checkpoint=which,
                                             params=digest(p) if p is not None else None), ev, sets["dev"])
                    rr = check_result(x, keys["dev"], K, n, L, f"{a} seed {s} {which} {ev}", v0, want)
                    if not rr and tw[("dev", ev)] is not None and not _same_tape(_tape(x), _tape(tw[("dev", ev)])):
                        rr = [f"{a} seed {s} {which} {ev}: its tape differs from the controls'"]
                    reasons += rr
                    ok_all &= not rr
            good &= ok_all
            if ok_all:
                arm_res[a][s] = dict(eval=e, fit=r)
        unit_ok[s] = good and s in arm_res["H"] and s in arm_res["F"] and ctrl_ok
    extra = sorted(p.name for p in raw.glob("*.pkl") if p.name not in expected)
    if extra:
        reasons.append(f"unplanned artifacts in raw/: {extra[:5]}")
    complete = not reasons and all(unit_ok.values())
    return _summarise(out, sc, cfg, n, plan, reasons, complete, unit_ok, arm_res, cres, ctrl_ok,
                      sel, fits, pf)


def _pair(h: dict, f: dict) -> dict:
    return dict(is_h=T.pooled_is(h), is_f=T.pooled_is(f), d=T.pooled_is(f) - T.pooled_is(h),
                d_cost=T.pooled_is(f, part="cost") - T.pooled_is(h, part="cost"),
                d_timing=T.pooled_is(f, part="timing") - T.pooled_is(h, part="timing"),
                h=T.summary(h), f=T.summary(f))


def _units(seeds, arm_res, which: str) -> dict:
    unit = {}
    for s in seeds:
        if s not in arm_res["H"] or s not in arm_res["F"]:
            continue
        rh, rf = (arm_res[a][s]["eval"]["results"].get(which) for a in ("H", "F"))
        if rh is None or rf is None:
            continue
        unit[s] = {ev: _pair(_d(rh[(s, ev)]), _d(rf[(s, ev)])) for ev in EVALS}
    return unit


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def _sd(xs):
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else None


def _agg(unit: dict, ok) -> dict:
    D = [unit[s]["base"]["d"] for s in ok]
    return dict(n_units=len(ok), mean_d=_mean(D), sd_d=_sd(D), d_by_seed={s: unit[s]["base"]["d"] for s in ok},
                mean_d_cost=_mean([unit[s]["base"]["d_cost"] for s in ok]),
                mean_d_timing=_mean([unit[s]["base"]["d_timing"] for s in ok]),
                mean_d_cost2x=_mean([unit[s]["cost2x"]["d"] for s in ok]),
                mean_d_ew=_mean([unit[s]["ew"]["d"] for s in ok]),
                mean_is_h=_mean([unit[s]["base"]["is_h"] for s in ok]),
                mean_is_f=_mean([unit[s]["base"]["is_f"] for s in ok]))


def _conditions(arm_res, ok, agg, is_c, mre, tw1, best_fixed, which="selected") -> dict:
    """N1-N5, the doubled costs, the MRE and (A3) H against the best fixed-pace member chosen on
    validation, descriptively, over the complete units; tercile margins reported."""
    hb = _concat([_d(arm_res["H"][s]["eval"]["results"][which][(s, "base")]) for s in ok])
    fb = _concat([_d(arm_res["F"][s]["eval"]["results"][which][(s, "base")]) for s in ok])
    tw = _concat([tw1] * len(ok))  # the controls' parents, aligned with the units' copies
    nd = int(tw1["directive"].max()) + 1
    off = np.concatenate([np.full(tw1["directive"].shape, i * nd) for i in range(len(ok))])
    for x in (hb, fb, tw):
        x["directive"] = x["directive"] + off
    terc = T.adv_terciles(tw)  # once, over every scored parent of the units (ties: asset index)
    parts = {"all": (T.unfilled_frac(hb), T.unfilled_frac(tw))}
    for t in range(3):
        parts[f"tercile{t}"] = (T.unfilled_frac(hb, terc == t), T.unfilled_frac(tw, terc == t))
    n1 = {k: dict(holds=h <= w + 0.01, h_unfilled=h, twap_unfilled=w, margin=w + 0.01 - h)
          for k, (h, w) in parts.items()}
    cv_h, cv_f = T.cvar95(T.directive_is(hb)), T.cvar95(T.directive_is(fb))
    out = dict(
        n1_completion=dict(holds=all(v["holds"] for v in n1.values()), parts=n1),
        n2_beats_controls=dict(holds=all(agg["mean_is_h"] < is_c[c]["base"] for c in T.CONTROLS),
                               h=agg["mean_is_h"], controls={c: is_c[c]["base"] for c in T.CONTROLS}),
        n3_flat_competent=dict(holds=agg["mean_is_f"] <= is_c["twap"]["base"] + mre,
                               f=agg["mean_is_f"], bound=is_c["twap"]["base"] + mre),
        n4_tail=dict(holds=cv_h <= cv_f + mre, cvar95_h=cv_h, cvar95_f=cv_f),
        n5_cost_not_timing=dict(holds=agg["mean_d_cost"] >= 0.5 * agg["mean_d"],
                                mean_d_cost=agg["mean_d_cost"], mean_d=agg["mean_d"]),
        doubled_costs=dict(holds=agg["mean_d_cost2x"] > 0, mean_d_cost2x=agg["mean_d_cost2x"]),
        mre_reached=dict(holds=agg["mean_d"] >= mre, mean_d=agg["mean_d"], mre=mre))
    if best_fixed is not None:
        out["beats_fixed_pace"] = dict(holds=agg["mean_is_h"] < best_fixed["dev_is_bp"],
                                       h=agg["mean_is_h"], best_fixed=best_fixed["name"],
                                       best_fixed_dev_is=best_fixed["dev_is_bp"])
    return out


def _fit_row(r: dict, vt) -> dict:
    """What the summary reports of one fit: its curve with reasons, against validation TWAP."""
    s = r["seeds"][0]
    fin = r["curve"][-1]["val_is"][s]
    sel = r["best"][s]["val_is"]
    return dict(arm=r["arm"], lr=r["lr"], role=r["ident"]["role"], seed=s, best=r["best"][s],
                curve=[dict(update=c["update"], hours=c["hours"], val_is=c["val_is"][s],
                            val_reasons=c["val_reasons"][s]) for c in r["curve"]],
                final_val_is=fin,
                final_minus_val_twap=None if (vt is None or fin is None) else fin - vt,
                selected_minus_val_twap=None if (vt is None or sel is None) else sel - vt,
                failures=r["failures"][s], failed=r["failed"][s], wall_s=r["wall_s"],
                compile_s=r["compile_s"], e2e_s=r["e2e_s"], n_updates=r["n_updates"],
                levels_last=r["logs"][-1].get("levels") if r["logs"] else None)


def _summarise(out, sc, cfg, n, plan, reasons, complete, unit_ok, arm_res, cres, ctrl_ok, sel,
               fits, pf) -> dict:
    seeds = plan["seeds"]
    ok = [s for s in seeds if unit_ok.get(s)]
    have = lambda k: cres.get(k) is not None  # noqa: E731
    is_c = {c: {ev: T.pooled_is(_d(cres[(c, "dev", ev)])) for ev in EVALS if have((c, "dev", ev))}
            for c in control_names()}
    val_c = {c: T.pooled_is(_d(cres[(c, "val", "base")])) for c in control_names()
             if have((c, "val", "base"))}
    twap_ex = T.pooled_is(_d(cres[("twap", "dev", "base")]), ex_fee=True) if have(("twap", "dev", "base")) else None
    mre = T.mre(twap_ex) if twap_ex is not None and math.isfinite(twap_ex) else None
    best_fixed = None
    fx = {c: v for c, v in val_c.items() if c in T.FIXED_PACE}
    if cfg.shared.fixed_pace and len(fx) == len(T.FIXED_PACE) and ctrl_ok:
        name = min(T.FIXED_PACE, key=lambda c: (fx[c], list(T.FIXED_PACE).index(c)))  # on validation
        best_fixed = dict(name=name, shares=T.FIXED_PACE[name], val_is_bp=fx[name],
                          dev_is_bp=is_c[name]["base"], rule="lowest pooled validation IS; ties: "
                                                             "first in the grid; never chosen on dev")
    sel_units, fin_units = _units(seeds, arm_res, "selected"), _units(seeds, arm_res, "final")
    withheld = None if complete else ("withheld: not every planned artifact passed its checks "
                                      "(invalid_reasons)")
    agg = _agg(sel_units, ok) if complete else None
    agg_final = _agg(fin_units, ok) if complete and cfg.shared.validation_controls else None
    conditions = conditions_final = None
    disclosures = disclosures_final = None
    departures = a3_departures(cfg, plan, n)
    if complete and cfg.shared.fixed_pace and best_fixed is None:
        complete = False  # A3's fixed-pace gate cannot be computed (review of A3, B07)
        reasons = reasons + ["the fixed-pace family's best member is missing"]
        withheld = "withheld: the fixed-pace gate cannot be computed"
        agg = agg_final = None

    def discl(which):
        d_tw = with_tape(cres[("twap", "dev", "base")])
        grp = groups_of(d_tw)
        out = dict(twap=breakdown(d_tw, grp), by_seed={})
        for s in ok:
            dh = with_tape(arm_res["H"][s]["eval"]["results"][which][(s, "base")])
            df = with_tape(arm_res["F"][s]["eval"]["results"][which][(s, "base")])
            bh, bf = breakdown(dh, grp), breakdown(df, grp)
            out["by_seed"][s] = dict(H=bh, F=bf, d={g: bf[g]["is_bp"] - bh[g]["is_bp"]
                                                    for g in bh if g in bf})
        out["mean_d_by_group"] = {g: _mean([out["by_seed"][s]["d"][g] for s in ok])
                                  for g in out["by_seed"][ok[0]]["d"]}
        return out
    if complete:
        tw1 = _d(cres[("twap", "dev", "base")])
        conditions = _conditions(arm_res, ok, agg, is_c, mre, tw1, best_fixed)
        disclosures = discl("selected")
        if agg_final is not None:
            conditions_final = _conditions(arm_res, ok, agg_final, is_c, mre, tw1, best_fixed, "final")
            disclosures_final = discl("final")
    survivors = None
    if not complete and ok:
        survivors = dict(label=SURVIVOR, units=ok, aggregate=_agg(sel_units, ok),
                         units_detail={s: sel_units[s] for s in ok if s in sel_units})
    # the flat variant's own record (A3: the frozen F is the complete, eligible flat variant with
    # the lowest mean development IS of its final checkpoints): every planned F seed's fit and
    # every result valid, an eligible rate, valid controls, no departure from A3's defaults
    f_valid = [s for s in seeds if s in arm_res["F"]]
    rate_ok = (not plan["rate_check"]) or (sel is not None and sel["F"]["any_eligible"])
    f_complete = len(f_valid) == len(seeds) and rate_ok and ctrl_ok and not any(
        r.startswith(("fit F", "checkpoint F", "evaluation F", "F seed", "lr_selection", "unplanned",
                      "a manifest", "the manifest", "the controls manifest", "the rate check"))
        for r in reasons)
    has_final = cfg.shared.validation_controls
    flat_record = dict(complete=f_complete, eligible=bool(f_complete and not departures and has_final),
                       departures=departures, seeds=f_valid, checkpoint="final",
                       mean_is=None, is_by_seed=None, mean_is_selected=None,
                       reason=None if f_complete else "not every planned F seed, rate and control is valid")
    if f_complete and has_final:
        isf = lambda w: {s: T.pooled_is(_d(arm_res["F"][s]["eval"]["results"][w][(s, "base")]))  # noqa: E731
                         for s in seeds}
        flat_record["is_by_seed"] = isf("final")
        flat_record["mean_is"] = _mean(list(flat_record["is_by_seed"].values()))
        flat_record["mean_is_selected"] = _mean(list(isf("selected").values()))
        flat_record["config"] = dict(arms_config_sha=cfg_sha(cfg), f=dataclasses.asdict(cfg.f),
                                     lambda_clock=cfg.shared.lambda_clock)
    elif f_complete:
        flat_record["reason"] = "no final-checkpoint evaluation (shared.validation_controls is off)"
    flags = {}
    for a in ("H", "F"):
        for s, rr in arm_res[a].items():
            for which, res in rr["eval"]["results"].items():
                for ev, x in ((ev, (res or {}).get((s, ev))) for ev in EVALS):
                    if x is not None:
                        flags[f"{a}_s{s}_{which}_{ev}"] = {k: x.get(k) for k in (
                            "episodes", "bad", "gross_bound", "px_bad", "near_cap", "gross_legs")}
    for (c, st, ev), x in cres.items():
        if x is not None:
            flags[f"{c}_{st}_{ev}"] = {k: x.get(k) for k in ("episodes", "bad", "gross_bound",
                                                             "px_bad", "near_cap", "gross_legs")}
    days = sc.eval_episodes * sc.horizon / 24

    def per_day(a, k):
        xs = [arm_res[a][s]["eval"]["results"]["selected"][(s, "base")][k] / days
              for s in arm_res[a] if arm_res[a][s]["eval"]["results"].get("selected")]
        return _mean(xs)
    dec = {a: dict(scheduled=per_day(a, "decisions"), active=per_day(a, "decisions_active"))
           for a in ("H", "F")}
    _, _, pinfo = MA.make_arms(cfg, n)
    h_arm, f_arm, _ = MA.make_arms(cfg, n)
    fit_rows = {}
    for lab, r in fits.items():
        if r is None:
            continue
        try:
            fit_rows[lab] = _fit_row(r, val_c.get("twap"))
        except (KeyError, TypeError, IndexError) as e:
            fit_rows[lab] = dict(error=f"malformed fit record ({type(e).__name__})")
    summ = dict(status=STATUS + (" SMOKE RUN: NOT A RESULT." if sc.name == "smoke" else ""),
                scale=sc.name, variant=sc.variant, plan=plan, seeds=list(seeds), units_ok=ok,
                complete=complete, withheld=withheld, invalid_reasons=reasons,
                mre_dev=mre, twap_is_ex_fee=twap_ex, dev_set=dev_identity(sc, cfg),
                controls={c: dict(is_bp=is_c.get(c), val_is_bp=val_c.get(c),
                                  summary=T.summary(_d(cres[(c, "dev", "base")]))
                                  if have((c, "dev", "base")) else None)
                          for c in control_names()},
                fixed_pace=dict(grid={c: list(v) for c, v in T.FIXED_PACE.items()}, best=best_fixed),
                aggregate=agg, aggregate_final_checkpoint=agg_final,
                units={s: v for s, v in sel_units.items()} if complete else None,
                units_final_checkpoint={s: v for s, v in fin_units.items()} if complete else None,
                conditions=conditions, disclosures=disclosures, survivor_diagnostics=survivors,
                conditions_final_checkpoint=conditions_final,
                disclosures_final_checkpoint=disclosures_final, a3_departures=departures,
                flat_record=flat_record, flags=flags, decisions_per_day=dec, params=pinfo,
                optimizer_steps_per_batch={a.name: MA.steps_per_batch(a, be_L(sc)) for a in (h_arm, f_arm)},
                parity=MA.parity_list(cfg, n), arms_config_sha=cfg_sha(cfg),
                lr_selection=sel, fits=fit_rows,
                compute=dict(note="wall_s: PPO updates only; e2e_s: the whole fit (validation, "
                                  "market generation, checkpoints); FLOPs not measured (XLA's "
                                  "estimates count a loop body once and are not used)"))
    write_json(out / "summary.json", summ)
    (out / "summary.md").write_text("\n".join(summary_md(clean(summ))) + "\n")
    return summ


def be_L(sc: MScale) -> int:
    return 12


def cfg_sha(cfg: MA.ArmsCfg) -> str:
    return hashlib.sha256(json.dumps(MA.cfg_to_dict(cfg), sort_keys=True).encode()).hexdigest()[:16]


def dev_identity(sc: MScale, cfg: MA.ArmsCfg | None = None) -> dict:
    """What fixes the development evaluation set (the flat champion's common set)."""
    from xl.config import SPLITS, XL_SEED  # noqa: PLC0415
    return dict(split="eval", index=SPLITS["eval"], sub=0, root=XL_SEED, episodes=sc.eval_episodes,
                horizon=sc.horizon, preset=sc.preset, variant=sc.variant, condition="base")


def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def summary_md(s: dict) -> list[str]:
    L = [f"# Mandate task, simulator: exploration summary ({s['scale']}, variant {s['variant']})", "",
         f"**{s['status']}**", "",
         f"Complete: **{s['complete']}**; units (seeds) passing every check: {s['units_ok']} of "
         f"{s['seeds']}; tuning seed {s['plan']['tuning_seed']} (not assessed: "
         f"{not s['plan']['legacy_tuning']}).", ""]
    if s["withheld"]:
        L += [f"**Primary aggregates and gates {s['withheld']}.**", ""]
    L += [f"- invalid: {r}" for r in s["invalid_reasons"]] + ([""] if s["invalid_reasons"] else [])
    L += ["## Controls (bp of arrival notional)", "",
          "| control | dev IS | dev cost | dev timing | dev unfilled | dev IS, costs x 2 | dev IS, equal-weight | validation IS |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, v in s["controls"].items():
        m = v["summary"] or {}
        ib = v["is_bp"] or {}
        L.append(f"| {c} | {_f(m.get('is_bp'))} | {_f(m.get('is_cost_bp'))} | {_f(m.get('is_timing_bp'))} | "
                 f"{_f(100 * m['unfilled_frac'] if m.get('unfilled_frac') is not None else None, 2)} % | "
                 f"{_f(ib.get('cost2x'))} | {_f(ib.get('ew'))} | {_f(v['val_is_bp'])} |")
    b = s["fixed_pace"]["best"]
    L += ["", f"Fixed-pace family: best member on validation {b['name'] if b else 'n/a'} "
              f"(validation {_f(b['val_is_bp']) if b else 'n/a'}, dev {_f(b['dev_is_bp']) if b else 'n/a'} bp); "
              "reported, never selected on the development set.", "",
          f"`MRE_dev` = **{_f(s['mre_dev'])} bp** (TWAP ex-fee {_f(s['twap_is_ex_fee'])})", "",
          "## H against F (exploratory, descriptive: no test, no effect size)", ""]
    for key, title in (("aggregate", "validation-selected checkpoint"),
                       ("aggregate_final_checkpoint", "final checkpoint")):
        a = s.get(key)
        if a:
            L.append(f"- {title}: D = IS(F) - IS(H) mean {_f(a['mean_d'])} bp, SD {_f(a['sd_d'])}, "
                     f"n = {a['n_units']}; cost {_f(a['mean_d_cost'])}, timing {_f(a['mean_d_timing'])}; "
                     f"doubled costs {_f(a['mean_d_cost2x'])}; equal-weight {_f(a['mean_d_ew'])}; "
                     f"mean IS H {_f(a['mean_is_h'])}, F {_f(a['mean_is_f'])}")
    if s.get("survivor_diagnostics"):
        sv = s["survivor_diagnostics"]
        L += ["", f"**{sv['label']}**: units {sv['units']}, mean D {_f(sv['aggregate']['mean_d'])} bp."]
    if s.get("conditions"):
        L += ["", "Conditions of section 5.5 and A3 (point values on development data; they decide nothing here):", ""]
        for k, v in s["conditions"].items():
            L.append(f"- {k}: {v['holds']} " + json.dumps({x: y for x, y in v.items() if x != 'holds'}))
    L += ["", "Fits (validation IS: initial, selected, final; against validation TWAP): "
          + json.dumps({k: dict(initial=v["curve"][0]["val_is"], selected=v["best"]["val_is"],
                                final=v["final_val_is"], failed=v["failed"])
                        for k, v in s["fits"].items()})]
    L += ["", f"Decisions per day: {json.dumps(s['decisions_per_day'])}. Parameters: "
              f"{json.dumps(s['params'])}. Optimizer steps per batch: "
              f"{json.dumps(s['optimizer_steps_per_batch'])}.", "",
          "## Change parity (section 4.4)", ""]
    L += MA.parity_lines_rows(s["parity"])
    return L


# ------------------------------------------------------------------------------------------------
# Throughput
# ------------------------------------------------------------------------------------------------
def bench(ctx, sc, cfg, args, eref=None, eltra_sha: str | None = None) -> dict:
    """One PPO iteration of H and F at the full scale's shapes except the number of environments
    (`--bench-envs`), after compilation; median of `--bench-reps`. With ELTRA inputs the market
    time includes the encoder, as in a fit (inputs computed in place)."""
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
               arms_config_sha=cfg_sha(arms_cfg(full, args.arms_config)), xl1_sha=eltra_sha,
               params=pinfo, optimizer_steps_per_batch={a.name: MA.steps_per_batch(a, be.L)
                                                        for a in (h_arm, f_arm)}, arms={})
    for arm in (h_arm, f_arm):
        pk = jax.random.PRNGKey(0)[None]
        lr = jnp.full((1,), 3e-4)
        params, opt = jax.jit(jax.vmap(MA.make_init(arm)))(pk, lr)
        upd = jax.jit(jax.vmap(MA.make_update(arm, be, pe), in_axes=(0, 0, None, 0, None, 0)))
        ep = load_block(ctx, rc, pe, pool, 0, need_of(cfgb), eref, norm)
        t0 = time.perf_counter()
        comp = upd.lower(params, opt, ep, pk, jnp.int32(0), lr).compile()
        t_c = time.perf_counter() - t0
        mem = None
        try:
            ma = comp.memory_analysis()
            mem = float(ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes) / 2**20
        except Exception:  # noqa: BLE001  (not every backend reports it)
            pass
        ts, tm = [], []
        for u in range(args.bench_reps):
            t0 = time.perf_counter()
            ep = load_block(ctx, rc, pe, pool, u + 1, need_of(cfgb), eref, norm)
            jax.block_until_ready(ep)
            tm.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            params, opt, _ = comp(params, opt, ep, pk, jnp.int32(u), lr)
            jax.block_until_ready(params)
            ts.append(time.perf_counter() - t0)
        ticks = args.bench_envs * rc.horizon
        out["arms"][arm.name] = dict(compile_s=t_c, update_s=float(np.median(ts)),
                                     program_mb=mem, flops_per_update=None,
                                     market_s=float(np.median(tm)),
                                     ticks_per_s=ticks / float(np.median(ts)),
                                     ticks_per_s_total=ticks / float(np.median(ts) + np.median(tm)))
        ctx.log(f"bench {arm.name}: {out['arms'][arm.name]}")
    out["flops"] = "not measured: XLA's cost analysis counts a loop body once"
    out["gpu_estimate"] = gpu_estimate(out, fit_hours=cfgb.shared.fit_hours, seeds=len(full.seeds),
                                       n_rates=len(cfgb.shared.lrs),
                                       separate_tuning=cfgb.shared.tuning_seed != -1)
    write_json(ctx.out / "bench.json", out)
    return out


# GPU planning model of docs/xl-sizing.md, section 3 (not measured): M1's recurrent-EOA hrl2 on an
# RTX 4090 at 384 environments ran 0.347M env-steps/s and 45,591 on the sizing host's CPU.
M1_GPU_HRL2, M1_CPU_HRL2 = 347_000.0, 45_591.0


def gpu_estimate(b: dict, fit_hours: int = 10_000_000, seeds: int = 5, n_rates: int = 3,
                 gpus: int = 5, usd_per_gpu_h: float = LG.PLANNING_USD_PER_GPU_H,
                 eval_overhead: float = 0.15, separate_tuning: bool = True) -> dict:
    """One simulator cycle (section 8.2, row 3): H and F x `seeds` fits of `fit_hours`, the
    three-rate check on the tuning seed (A3: a seed of its own, so `seeds + n_rates` fits per arm;
    before A3 its selected fit was seed 0's main fit, `seeds - 1 + n_rates`), evaluation and
    overhead as a fraction of fit time. Ceilings per arm: CPU ratio (M1's GPU rate x this CPU rate
    / M1's CPU rate) and latency (M1's GPU rate x 128 / 384 environments / 12 sequential slice
    steps per simulated hour); the lower is used."""
    rates = {}
    for a, r in b["arms"].items():
        cpu = M1_GPU_HRL2 * r["ticks_per_s_total"] / M1_CPU_HRL2
        lat = M1_GPU_HRL2 * (128 / 384) / 12
        rates[a] = dict(cpu_ratio=cpu, latency=lat, used=min(cpu, lat))
    main = seeds if separate_tuning else seeds - 1
    fits = {a: main + n_rates for a in rates}
    one = {a: fit_hours / rates[a]["used"] / 3600 for a in rates}  # hours per fit on one GPU
    gpu_h = sum(fits[a] * one[a] for a in rates) * (1 + eval_overhead)
    # wall time on one pod, phase by phase (the rate check is a barrier): rate fits i mod G, then
    # the assessment seeds' fits on GPU s mod G; each phase lasts as long as its busiest GPU
    lr_gpu = [0.0] * gpus
    for i, a in enumerate([a for a in rates for _ in range(n_rates)]):
        lr_gpu[i % gpus] += one[a]
    seed_gpu = [0.0] * gpus
    for s_ in range(0 if separate_tuning else 1, seeds):
        seed_gpu[s_ % gpus] += sum(one.values())
    wall = (max(lr_gpu) + max(seed_gpu)) * (1 + eval_overhead)
    return dict(rates=rates, fits=fits, gpu_hours_work=gpu_h, pod_wall_h=wall,
                pod_billed_gpu_h=wall * gpus, usd=wall * gpus * usd_per_gpu_h,
                assumptions=f"fit {fit_hours:,} h, {seeds} assessment seeds, {n_rates} rates on "
                            f"{'a separate tuning seed' if separate_tuning else 'seed 0'}, "
                            f"{gpus} GPUs, eval and overhead +{eval_overhead:.0%}, "
                            f"{usd_per_gpu_h} USD/GPU-h; NOT MEASURED ON A GPU")


# ------------------------------------------------------------------------------------------------
# Ledger (local CPU runs), identity, manifests, reservation
# ------------------------------------------------------------------------------------------------
def ledger_path(arg):
    if arg is None:
        return None
    return LG.DEFAULT_LEDGER if arg == "production" else Path(arg)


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
    return outcome_from_summary(json.loads((out / "summary.json").read_text()), out / "summary.json",
                                sc.name == "smoke")


def outcome_from_summary(s: dict, path, smoke: bool = False) -> dict:
    """The ledger outcome of a cycle: its plan (checked against the reservation at close), its
    completeness, and the primary numbers only when complete (null, with the reasons, otherwise)."""
    a = s["aggregate"] or {}
    af = s.get("aggregate_final_checkpoint") or {}
    return dict(plan=s["plan"], complete=s["complete"], withheld=s["withheld"],
                invalid_reasons=s["invalid_reasons"], mean_d=a.get("mean_d"),
                mean_d_final_checkpoint=af.get("mean_d"), a3_departures=s.get("a3_departures"),
                d_by_seed=a.get("d_by_seed"), mean_is_h=a.get("mean_is_h"),
                mean_is_f=a.get("mean_is_f"), mre_dev=s["mre_dev"], units=s["units_ok"],
                flat_record=s["flat_record"], dev_set=s["dev_set"],
                arms_config_sha=s["arms_config_sha"],
                controls_is_bp={k: (v["is_bp"] or {}).get("base") for k, v in s["controls"].items()},
                best_fixed_pace=s["fixed_pace"]["best"],
                label="SMOKE RUN: NOT A RESULT" if smoke else "exploratory", summary=str(path))


def commit_id() -> str:
    """The code's commit: SOURCE_COMMIT on a pod (tools/runpod_job.py ships `git archive`, no
    .git), else HEAD."""
    return os.environ.get("SOURCE_COMMIT") or LG.git_commit(require_clean=False)


def source_identity() -> dict:
    """The code that runs: the commit, and (outside a pod's clean archive) a hash of the working
    tree's changes and of the untracked files under experiments/ by name and content, so an
    uncommitted edit is a different experiment (review 3, finding 10)."""
    sc = os.environ.get("SOURCE_COMMIT")
    if sc:
        return dict(commit=sc, tree="archive of the commit")
    head = LG.git_commit(require_clean=False)
    diff = LG._git("diff", "HEAD", "--", "experiments")
    untracked = LG._git("ls-files", "--others", "--exclude-standard", "--", "experiments")
    h = hashlib.sha256(diff.encode())
    for name in sorted(x for x in untracked.splitlines() if x.strip()):
        f = LG.REPO / name
        h.update(name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest() if f.is_file() else b"<not a file>")
    return dict(commit=head, tree=h.hexdigest()[:16], clean=not (diff.strip() or untracked.strip()))


CODE_DIRS = ("experiments/xl/xl", "experiments/envs_xl/src", "experiments/m1/m1")


def code_digest() -> str:
    """A content hash of the code a run imports (the runner, the XL package, envs_xl and M1),
    computed on every host: a pod's `SOURCE_COMMIT` is not taken on trust (review of A3, B27)."""
    h = hashlib.sha256()
    files = [HERE / "run_mandate.py"] + sorted(f for d in CODE_DIRS for f in (LG.REPO / d).rglob("*")
                                               if f.suffix in (".py", ".json") and f.is_file()
                                               and "__pycache__" not in f.parts)
    for f in files:
        h.update(str(f.relative_to(LG.REPO)).encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def environment_identity() -> dict:
    """Backend, numerical settings and installed dependencies (review 3, finding 10)."""
    deps = {}
    for d in ("jax", "jaxlib", "numpy", "optax", "envs-xl", "jax-cuda12-plugin"):
        try:
            deps[d] = imd.version(d)
        except imd.PackageNotFoundError:
            deps[d] = None
    lock = HERE / "uv.lock"
    return dict(backend=jax.default_backend(), x64=bool(jax.config.jax_enable_x64),
                prng=str(jax.config.jax_default_prng_impl),
                matmul_precision=str(jax.config.jax_default_matmul_precision), deps=deps,
                uv_lock=hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else None)


def norm_digest(norm) -> str | None:
    return None if norm is None else digest(norm)


def manifest_of(sc: MScale, cfg: MA.ArmsCfg, seeds, args, nshards: int, norm=None,
                eltra_sha: str | None = None) -> dict:
    plan = plan_of(sc, cfg, seeds, args.lr_check)
    return dict(scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg), seeds=list(seeds),
                plan=plan, lr_check=bool(args.lr_check), xl1=str(args.xl1) if args.xl1 else None,
                xl1_sha=eltra_sha, nshards=nshards, source=source_identity(), code=code_digest(),
                reservation=getattr(args, "reservation", None),
                jax=jax.__version__, env=environment_identity(), normalizer=norm_digest(norm),
                dev_set=dev_identity(sc, cfg), pace=pace_identity(cfg, n_assets(sc.preset)))


def pace_identity(cfg: MA.ArmsCfg, n: int) -> dict | None:
    """The initial pace a run's arms start from (A3, A5): the mode and both arms' offsets."""
    mode = cfg.shared.init_pace
    if mode == "default":
        return None
    if mode == "matched":
        return dict(mode=mode, H=MA.pace_offsets(cfg, n), F=None)
    c = MA.common_offsets(cfg, n)
    return dict(mode=mode, H=c["H"], F=c["F"], rung=c["rung"], reference=list(MA.REFERENCE))


def controls_manifest_of(sc: MScale) -> dict:
    """What the controls depend on: the task (scale's shapes, variant), the code, the sets, the
    fixed-pace grid."""
    return dict(preset=sc.preset, horizon=sc.horizon, variant=sc.variant,
                eval_episodes=sc.eval_episodes, val_episodes=sc.val_episodes,
                source=source_identity(), code=code_digest(), jax=jax.__version__,
                env=environment_identity(),
                dev_set=dev_identity(sc), fixed_pace={k: list(v) for k, v in T.FIXED_PACE.items()})


def _is_artifact(name: str) -> bool:
    return name.endswith(".pkl")


def claim_manifest(out: Path, man: dict, shard: int, timeout_s: float = 3600,
                   name: str = "manifest.json", artifacts=None) -> None:
    """Every artifact of a directory belongs to one experiment: shard 0 publishes the manifest
    once (written to a temporary file, then hard-linked into place, which fails if it exists);
    any later invocation, and every other shard, must match it exactly (code, scale, arms
    configuration, plan, inputs, environment), so a resume never reuses another experiment's
    controls, fits, checkpoints or evaluations. `artifacts(name) -> bool` (or a glob) says which
    files of raw/ the manifest covers (default: every pickle, checkpoints included)."""
    f = out / name
    if isinstance(artifacts, str):  # a glob (the replay's runner)
        import fnmatch  # noqa: PLC0415
        pattern = artifacts
        artifacts = lambda nm: fnmatch.fnmatch(nm, pattern)  # noqa: E731
    pick = artifacts or _is_artifact
    if shard == 0 and not f.exists():
        if any(pick(p.name) for p in (out / "raw").glob("*")):
            raise SystemExit(f"{out} has artifacts but no {name}: use a new --out")
        tmp = out / f".{name}.{socket.gethostname()}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(clean(man), indent=1, sort_keys=True, default=str))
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
    new = json.loads(json.dumps(clean(man), sort_keys=True, default=str))
    if old != new:
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        raise SystemExit(f"{out} belongs to another experiment (differs in {diff}): use a new --out")


PLAN_KEYS = LG.PLAN_KEYS


def check_plan_against(row: dict, plan: dict) -> None:
    """A run's plan must be its reservation's (review 3, finding 10; `ledger.check_plan`)."""
    try:
        LG.check_plan(row, dict(plan=clean(plan)))
    except PermissionError as e:
        raise SystemExit(str(e)) from None


def check_reservation(rid: str | None, sc: MScale, plan: dict | None = None) -> dict | None:
    """A run on an accelerator needs its reservation (tools/hrl_ledger.py reserve, merged on v2
    before the pod starts): open in the ledger this code ships with, for this scale and plan."""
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
    if plan is not None:
        check_plan_against(run[0], plan)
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
    try:
        shard, nshards = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
    except ValueError:
        raise SystemExit("SHARD and NSHARDS must be integers") from None
    if not (nshards >= 1 and 0 <= shard < nshards):
        raise SystemExit(f"SHARD must lie in [0, NSHARDS): {shard}, {nshards}")
    seeds = list(args.seeds if args.seeds is not None else sc.seeds)
    CF.check_exploration(seeds, [])
    if args.stage in ("all", "merge") and (not seeds or len(set(seeds)) != len(seeds)):
        raise SystemExit(f"seeds must be a non-empty list of distinct exploration seeds: {seeds}")
    if args.stage != "all" and shard != 0:
        raise SystemExit(f"--stage {args.stage} runs on shard 0 only (one writer)")
    if nshards > 1 and "LAUNCH_ID" not in os.environ:
        raise SystemExit("NSHARDS > 1 needs LAUNCH_ID (one fresh value for every shard of a launch)")
    cfg = arms_cfg(sc, args.arms_config)
    if MA.asymmetric(cfg, n_assets(sc.preset)) and not args.allow_asset_subsampling:
        raise SystemExit("shared.slice_assets other than 0 or N is not a parity configuration (H's "
                         "upper levels learn from every asset); pass --allow-asset-subsampling to "
                         "run it anyway")
    plan = plan_of(sc, cfg, seeds, args.lr_check) if args.stage in ("all", "merge") else None
    check_reservation(args.reservation, sc, plan)
    lg = ledger_path(args.ledger)
    if lg is not None:
        if jax.default_backend() != "cpu" or nshards != 1:
            raise SystemExit("--ledger is for local CPU runs; GPU pods are reserved and closed by "
                             "tools/hrl_ledger.py with the launcher's billed hours")
        if not args.run_id or not args.cycle:
            raise SystemExit("--ledger needs --run-id and --cycle")
    args.out.mkdir(parents=True, exist_ok=True)
    row = None
    if lg is not None:
        rcfg = dict(script="experiments/xl/run_mandate.py", stage=args.stage, scale=sc.name,
                    variant=sc.variant, arms=MA.cfg_to_dict(cfg), arms_config_sha=cfg_sha(cfg),
                    out=str(args.out))
        rcfg.update(clean({k: plan[k] for k in PLAN_KEYS}) if plan else {})
        row = LG.reserve(args.run_id, args.cycle, 0.0, path=lg, commit=commit_id(),
                         config=rcfg,
                         seeds=seeds if args.stage not in ("controls", "bench") else [],
                         data=dict(pools="rl_train sub-streams 2s", val="validation",
                                   dev=dev_identity(sc, cfg)),
                         note=args.note or "local CPU run; nothing billed")
    t0 = time.perf_counter()
    try:
        ctx = C.Ctx(out=args.out, scale=sc, shard=shard, nshards=nshards)
        rc, pe, be = setup(sc, cfg.shared.n_envs)
        need_norm = cfg.shared.inputs == "feats" and args.stage in ("all", "merge")
        norm = fit_normalizer(sc, rc, pe) if need_norm else None
        eref, eltra_sha = load_eltra_dep(args.xl1) if cfg.shared.inputs == "eltra" else (None, None)
        if cfg.shared.inputs == "eltra" and args.stage != "controls":
            if eref is None:
                raise SystemExit("inputs 'eltra' need --xl1 <XL-1 run>")
            try:
                MA.check_pace_encoder(cfg, n_assets(sc.preset), eltra_sha)
            except ValueError as e:
                raise SystemExit(str(e)) from None
        mdc = None
        if args.stage in ("all", "controls"):
            cm = controls_manifest_of(sc)
            claim_manifest(args.out, cm, shard, name="manifest_controls.json",
                           artifacts=lambda nm: nm in ("controls.pkl", "controls_ext.pkl"))
            mdc = jdigest(json.loads((args.out / "manifest_controls.json").read_text()))
        man = manifest_of(sc, cfg, seeds, args, nshards, norm, eltra_sha) if plan else None
        if args.stage in ("all", "merge"):
            claim_manifest(args.out, man, shard,
                           artifacts=lambda nm: nm.endswith(".pkl") and nm not in (
                               "controls.pkl", "controls_ext.pkl"))
        md = jdigest(json.loads((args.out / "manifest.json").read_text())) if plan else None
        if shard == 0:
            write_json(args.out / f"config_{args.stage}.json" if args.stage != "all" else
                       args.out / "config.json", dict(
                argv=sys.argv, scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg), plan=plan,
                status=STATUS, commit=commit_id(), nshards=nshards, jax=jax.__version__,
                backend=jax.default_backend(), variant=VARIANTS[sc.variant],
                reservation=args.reservation, launch_id=launch_id()))
            print("\n".join(MA.parity_lines(cfg, be.n)), flush=True)
        if args.stage == "controls":
            sets = data_sets(sc, [], 1)
            CF.check_exploration([], list(sets.values()))
            run_controls(ctx, sc, rc, pe, be, sets, mdc)
            r = C.load(args.out / "raw" / "controls.pkl")["results"]
            x = C.load(args.out / "raw" / "controls_ext.pkl")
            K = T.n_directives(sc.horizon)
            keys = {k: planned_keys(sets[k]) for k in ("dev", "val")}
            reasons = []
            for c in T.CONTROLS:
                for ev in EVALS:
                    reasons += check_result(r[c][(0, ev)], keys["dev"], K, be.n, be.L, f"{c}/{ev}")
            for c in control_names():
                reasons += check_result(x["val"][c][(0, "base")], keys["val"], K, be.n, be.L,
                                        f"{c}/validation")
                for ev in (EVALS if c in T.FIXED_PACE else ()):
                    reasons += check_result(x["dev"][c][(0, ev)], keys["dev"], K, be.n, be.L, f"{c}/{ev}")
            dev = {c: r[c] for c in T.CONTROLS} | x["dev"]
            js = {c: dict(is_bp={ev: T.pooled_is(_d(dev[c][(0, ev)])) for ev in EVALS},
                          val_is_bp=T.pooled_is(_d(x["val"][c][(0, "base")])),
                          summary=T.summary(_d(dev[c][(0, "base")])),
                          flags={ev: {k: dev[c][(0, ev)][k] for k in ("episodes", "bad", "gross_bound",
                                                                       "px_bad", "near_cap", "gross_legs")}
                                 for ev in EVALS})
                  for c in control_names()}
            twap_ex = T.pooled_is(_d(r["twap"][(0, "base")]), ex_fee=True)
            fx = {c: js[c]["val_is_bp"] for c in T.FIXED_PACE}
            best = min(T.FIXED_PACE, key=lambda c: (fx[c], list(T.FIXED_PACE).index(c)))
            write_json(args.out / "controls.json", dict(
                status=STATUS, controls=js, complete=not reasons, invalid_reasons=reasons,
                twap_is_ex_fee_bp=twap_ex, mre_dev_bp=T.mre(twap_ex), dev_set=dev_identity(sc, cfg),
                fixed_pace_best_on_validation=dict(name=best, val_is_bp=fx[best],
                                                   dev_is_bp=js[best]["is_bp"]["base"])))
        elif args.stage == "merge":
            merge(args.out, sc, cfg, seeds, be.n, plan=plan)
        elif args.stage == "bench":
            bench(ctx, sc, cfg, args, eref, eltra_sha)
        else:
            run_all(ctx, sc, args, cfg, rc, pe, be, norm, eref, plan, md, mdc)
        write_json(args.out / f"stats_shard{shard}.json", dict(ctx.stats, wall_s=time.perf_counter() - t0))
        if row:
            out = clean(outcome_of(args.out, args.stage, sc))
            if plan:
                check_plan_against(row, out["plan"])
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
