#!/usr/bin/env python
"""HRL search, mandate task on the real-data replay: the walk-forward campaign (docs/hrl-search.md,
sections 4.3-4.6, 5.3, 5.5, 6 and 8.3 items 5-6). EXPLORATORY: no output of this script is a
finding, and nothing it computes may be reported as an effect size (section 2.1). Development data
only: the nine walk-forward folds of experiments/data/splits.json.

    uv run python run_mandate_real.py --scale {smoke,full} --out <dir> [--stage STAGE]
        [--folds 0 .. 8] [--seeds 0 1 2 3 4] [--arms-config cfg.json] [--no-lr-check]
        [--rate-fold 8] [--ledger {production,<path>} --run-id <id> --cycle <cycle>]  # CPU only
        [--reservation <row id>]          # required on a GPU: an open reservation merged on v2

Stages:
    all       per fold: inputs fitted on `train`; the controls on `test`; the three-rate check on
              the rate fold (fold 8, seed 0; fits spread over shards); the fits of every (fold,
              seed, arm) on `train`, each fit's checkpoint selected on `validation`; evaluation on
              `test`; the merge of the nine folds (shard 0)
    controls  only the non-RL controls on the folds' test blocks (CPU)
    merge     summary.json / summary.md from raw/
    bench     CPU throughput of H and F on the replay (one PPO iteration, the full scale's shapes)

Sharding as in run_mandate.py: one process per GPU (`SHARD` = k, `NSHARDS` = n,
`CUDA_VISIBLE_DEVICES=k`), one shared `--out`, one `LAUNCH_ID` for every shard of a launch.
Controls are assigned by fold (fold mod n), rate fits i mod n, (fold, seed) units j mod n.

Data (per fold k). Training episodes: 168-hour midnight starts inside fold k's `train` block with
no slot changing asset (`xl.real_sampler`), drawn uniformly with replacement, key (seed,
iteration), the same for H and F of a seed. Selection: the midnight starts of the `validation`
block, without overlap. Evaluation: the consecutive weekly episodes tiling the `test` block
(`mtask_real.test_starts`), one common set for every arm, control and seed (the flat champion's
development set). Each block is read from a source that ends at the block's end. The normaliser
(and ELTRA, for ELTRA inputs) is fitted on `train`.

Refusals (`check_*` below and the modules they call): any block but `train` for training; any
episode, fold or block outside the development period (2026-H2 and 2027 are never read: the
loaders stop at 2026-07-01 at the disk read, and starts are checked); the confirmation fit's range
and seeds >= 1,000,000; with HRL_DEV_ONLY=1, a panel that is not a development-only copy (and on
a GPU, HRL_DEV_ONLY must be 1).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import gc
import hashlib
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
from scipy import stats as sps  # noqa: E402

import run_mandate as RM  # noqa: E402  (shared helpers: manifests, ledger, reservations)
from xl import paths  # noqa: E402,F401
from xl import campaign as C  # noqa: E402
from xl import confirm as CF  # noqa: E402
from xl import ledger as LG  # noqa: E402
from xl import marms as MA  # noqa: E402
from xl import mtask as T  # noqa: E402
from xl import mtask_real as MR  # noqa: E402
from xl import real as R  # noqa: E402
from xl import real_inputs as RI  # noqa: E402
from xl import real_sampler as S  # noqa: E402
from xl.config import PPOConfig  # noqa: E402
from xl.market import Need  # noqa: E402
from envs_real import data as D  # noqa: E402

STATUS = ("EXPLORATORY (docs/hrl-search.md, section 2.1): not a finding, not an effect size. "
          "Binance spot replay of the development period under item B's assumed costs; no price "
          "reaction, no passive orders.")
EVALS = ("base", "cost2x", "ew")  # the task; doubled costs; the equal-weight (secondary) tape
FOLDS = tuple(range(9))
N_SLOTS = 20
TAPE_FIELDS = ("q", "B", "v_ref", "deadline", "issue", "slices", "adv", "excluded", "compulsory")


@dataclass(frozen=True)
class RScale:
    name: str
    n_envs: int
    fit_hours: int
    checkpoints: tuple[float, ...]
    seeds: tuple[int, ...]
    folds: tuple[int, ...]
    val_max: int | None  # validation episodes per fold (None: every non-overlapping start)
    test_max: int | None  # test episodes per fold (None: the whole block)
    lrs: tuple[float, ...] | None = None  # None: the arms configuration's grid
    epochs: int = 4
    minibatches: int = 4
    eval_chunk: int = 16
    horizon: int = MR.EPISODE_HOURS
    variant: str = "base"
    cache_dtype: str = "float32"  # campaign.Ctx compatibility


SCALES = {
    "smoke": RScale("smoke", 2, 2 * 2 * 168, (0.5, 1.0), (0, 1), (8,), 2, 2, epochs=1,
                    minibatches=2, eval_chunk=2),
    "full": RScale("full", 128, 10_000_000, (0.2, 0.5, 1.0), (0, 1, 2, 3, 4), FOLDS, None, None),
}


# ------------------------------------------------------------------------------------------------
# Refusals
# ------------------------------------------------------------------------------------------------
def check_folds(folds) -> list[int]:
    folds = [int(f) for f in folds]
    n = len(json.loads(D.SPLITS.read_text())["folds"])
    if not folds or len(set(folds)) != len(folds) or any(not 0 <= f < n for f in folds):
        raise SystemExit(f"folds must be distinct walk-forward folds in [0, {n}): {folds}")
    return folds


def check_blocks(folds) -> None:
    """Every block this campaign reads ends at or before the development cut (2026-07-01): no
    2026-H2 or 2027 row, in any form, even if splits.json were edited."""
    cut = D.T0_MS + D.dev_end_hour() * D.HOUR_MS
    for f in folds:
        for b in ("train", "validation", "test"):
            lo, hi = D.segment_bounds(b, f)
            if hi > cut or lo >= cut:
                raise PermissionError(f"fold {f} {b} [{lo}, {hi}) reaches past the development cut")


def check_dev_only() -> dict:
    """With HRL_DEV_ONLY=1 the panel must be a development-only copy (envs_real/dev_copy.py); on
    an accelerator HRL_DEV_ONLY must be 1."""
    if jax.default_backend() != "cpu" and os.environ.get(D.DEV_ONLY_ENV) != "1":
        raise SystemExit(f"a GPU run needs {D.DEV_ONLY_ENV}=1 and a development-only copy "
                         "(HRL_DATA_DIR)")
    meta = D.open_panel().meta  # raises under HRL_DEV_ONLY=1 for a panel that is not a copy
    if os.environ.get(D.DEV_ONLY_ENV) == "1" and meta.get("dev_source") != "dev_copy":
        raise PermissionError(f"{D.DEV_ONLY_ENV}=1: the panel is not a development-only copy")
    return dict(dev_source=meta.get("dev_source"), n_hours=meta["n_hours"],
                dev_only=os.environ.get(D.DEV_ONLY_ENV) == "1")


def check_train_block(block: str) -> None:
    if block != "train":
        raise PermissionError(f"block {block!r}: the walk-forward campaign trains on a fold's "
                              "`train` block only")


# ------------------------------------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------------------------------------
def arms_cfg(sc: RScale, path: Path | None) -> MA.ArmsCfg:
    """The programme's defaults (`xl/marms.py`), the scale's shapes, a JSON file of changes (the
    same reading as run_mandate.arms_cfg)."""
    d = json.loads(path.read_text()) if path else {}
    sh = d.setdefault("shared", {})
    sh.setdefault("n_envs", sc.n_envs)
    sh.setdefault("fit_hours", sc.fit_hours)
    if sc.lrs is not None:
        sh.setdefault("lrs", list(sc.lrs))
    sh.setdefault("ppo", dataclasses.asdict(PPOConfig(epochs=sc.epochs, minibatches=sc.minibatches)))
    cfg = MA.cfg_from_dict(d)
    lrs = [float(np.float32(x)) for x in cfg.shared.lrs]
    if not lrs or len(set(lrs)) != len(lrs) or not all(math.isfinite(x) and x > 0 for x in lrs):
        raise ValueError(f"the tuning grid must be distinct, finite, positive float32 rates: "
                         f"{cfg.shared.lrs}")
    return cfg


def skb_dim_of(cfg: MA.ArmsCfg) -> int:
    return RI.skb_dim(eltra_cfg()) if cfg.shared.inputs == "eltra" else MA.SKB_DIM


def eltra_cfg():
    return RI.real_eltra_cfg(64, 24)


def need_of(cfg: MA.ArmsCfg | None) -> Need:
    if cfg is None:
        return Need()
    return Need(feats=cfg.shared.inputs == "feats", skb=cfg.shared.inputs == "eltra")


def cfg_for(ev: str):
    base = MR.task_cfg()
    return MR.cost_scale(base, 2.0) if ev == "cost2x" else base


def tape_for(ev: str) -> str:
    return "equal_weight" if ev == "ew" else "mandate"


def end_row(block: str, fold: int) -> int:
    if block == "test":
        return (D.segment_bounds("test", fold)[1] - D.T0_MS) // D.HOUR_MS
    return S.block_rows(block, fold)[1]


class Sources:
    """Replay sources bounded at a block's end, built on demand; `keep` frees the others (a
    source of a late fold holds about 5 GiB)."""

    def __init__(self, log):
        self.log, self.cache = log, {}

    def get(self, fold: int, block: str):
        k = (int(fold), block)
        if k not in self.cache:
            t0 = time.perf_counter()
            src, info = R.build_source(N_SLOTS, end_hour=end_row(block, fold), log=lambda *_: None)
            self.cache[k] = (src, info)
            self.log(f"source fold {fold} {block}: {info['hours']} hours x {info['columns']} "
                     f"columns ({time.perf_counter() - t0:.0f}s)")
        return self.cache[k][0]

    def keep(self, *keys) -> None:
        for k in list(self.cache):
            if k not in keys:
                del self.cache[k]
        live = {id(v[0]) for v in self.cache.values()}
        for k in [k for k in _EVAL_FNS if k[0] not in live]:
            del _EVAL_FNS[k]
        gc.collect()


@contextlib.contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Inputs:
    """Per fold: the normaliser (and ELTRA, with its cached outputs per source) fitted on the
    fold's `train` block. Deterministic; ELTRA is trained once per fold under a file lock and
    stored in the run's cache."""

    def __init__(self, ctx, cfg: MA.ArmsCfg, srcs: Sources):
        self.ctx, self.cfg, self.srcs = ctx, cfg, srcs
        self.norm, self.eltra = {}, {}
        self.cache = ctx.out / "cache"

    def normalizer(self, fold: int):
        if self.cfg.shared.inputs != "feats":
            return None
        if fold not in self.norm:
            self.norm[fold] = RI.fit_normalizer(self.srcs.get(fold, "train"), fold)
        return self.norm[fold]

    def feltra(self, fold: int):
        if self.cfg.shared.inputs != "eltra":
            return None
        if fold not in self.eltra:
            f = self.cache / f"eltra_f{fold}.pkl"
            with file_lock(self.cache / f"eltra_f{fold}.lock"):
                if f.exists():
                    r = C.load(f)
                    from m1.eltra import EltraState  # noqa: PLC0415
                    st = EltraState(*jax.tree_util.tree_map(jnp.asarray, r["state"]))
                    fe = RI.FoldEltra(st, eltra_cfg(), "train", fold, r["info"])
                else:
                    key = jax.random.fold_in(jax.random.PRNGKey(20261221), 1000 + fold)
                    fe = RI.train_eltra_fold(fold, eltra_cfg(), key, log=self.ctx.log)
                    C.save(dict(state=tuple(fe.state), info=fe.info), f)
            self.eltra[fold] = fe
        return self.eltra[fold]

    def table(self, fold: int, block: str):
        fe = self.feltra(fold)
        if fe is None:
            return None
        return RI.skb_table(self.srcs.get(fold, block), fe, self.cache / "skb", log=self.ctx.log)

    def digest(self, fold: int) -> str | None:
        x = self.normalizer(fold) if self.cfg.shared.inputs == "feats" else (
            self.feltra(fold).state if self.cfg.shared.inputs == "eltra" else None)
        return None if x is None else RM.digest(tuple(x)[:2] if self.cfg.shared.inputs == "feats" else x)


def market(srcs: Sources, inputs: Inputs, need: Need, fold: int, block: str, starts):
    src = srcs.get(fold, block)
    norm = inputs.normalizer(fold) if need.feats else None
    tab = inputs.table(fold, block) if need.skb else None
    return R.make_market(np.asarray(starts, np.int32), src, MR.EPISODE_HOURS, need, norm=norm,
                         block=block, fold=fold, skb_table=tab)


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
def _parents(out) -> dict:
    return {f: np.asarray(getattr(out.parents, f)) for f in MR.Parents._fields}


def _concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def evaluate(srcs, inputs, sc, fold: int, block: str, starts, evs=EVALS, arm=None, params=None,
             control=None, key=None) -> dict:
    """{ev: {'parents', 'gross_bound', 'bad', 'decisions', 'episodes', 'starts'}} of one executor
    (deterministic policies) on the given episodes of a fold's block, in chunks."""
    if block == "test":
        R.validate_starts(np.asarray(starts, np.int32), srcs.get(fold, block), sc.horizon, fold)
    key = jax.random.PRNGKey(5) if key is None else key
    cfg = arms_cfg_of(arm)
    need = Need() if control is not None else need_of(cfg)
    src = srcs.get(fold, block)
    rc = MR.task_rc(n_envs=sc.eval_chunk, horizon=sc.horizon)
    be = R.RealBackend(rc, src)
    res = {}
    for ev in evs:
        f = _eval_fn(arm, be, ev, control)
        parts, fl = [], dict(gross_bound=0, bad=0, decisions=0.0, episodes=0)
        for b in range(0, len(starts), sc.eval_chunk):
            st = starts[b: b + sc.eval_chunk]
            ep = market(srcs, inputs, need, fold, block, st)
            out = f(params, ep, jax.random.fold_in(key, b))
            parts.append(_parents(out))
            fl["gross_bound"] += int(np.asarray(out.gross_bound).sum())
            fl["bad"] += int(np.asarray(out.bad).sum())
            fl["decisions"] += float(np.asarray(out.decisions).sum())
            fl["episodes"] += int(np.asarray(out.bad).shape[0])
        res[ev] = dict(parents=_concat(parts), starts=np.asarray(starts, np.int64), **fl)
    return res


_EVAL_FNS: dict = {}


def _eval_fn(arm, be, ev: str, control):
    """The compiled evaluation of an executor on a source (parameters are an argument, so one
    program serves every checkpoint of an arm)."""
    k = (id(be.src), None if arm is None else (arm.name, RM.cfg_sha(arm.cfg), arm.f_hidden,
                                               arm.skb_dim), ev, control)
    hit = _EVAL_FNS.get(k)
    if hit is None or hit[0] is not be.src:
        if len(_EVAL_FNS) > 32:
            _EVAL_FNS.clear()
        fn = MA.make_eval(arm, be, cfg_for(ev), tape_for(ev), control, runner=MR.run_episode)
        hit = _EVAL_FNS[k] = (be.src, jax.jit(fn))
    return hit[1]


def arms_cfg_of(arm):
    return None if arm is None else arm.cfg


def run_controls(ctx, srcs, inputs, sc, fold: int, starts) -> None:
    f = ctx.out / "raw" / f"controls_f{fold}.pkl"
    if f.exists():
        return
    t0 = time.perf_counter()
    out = {}
    for c in MR.CONTROLS:
        t1 = time.perf_counter()
        out[c] = evaluate(srcs, inputs, sc, fold, "test", starts, control=c)
        ctx.log(f"control {c} fold {fold}: {len(starts)} episodes, IS "
                f"{T.pooled_is(MR.parents_np(out[c]['base']['parents'])):.3f} bp "
                f"({time.perf_counter() - t1:.1f}s)")
    C.save(dict(results=out, fold=fold, wall_s=time.perf_counter() - t0), f)


# ------------------------------------------------------------------------------------------------
# Fit: PPO on a fold's train block, checkpoints selected on its validation block
# ------------------------------------------------------------------------------------------------
def n_updates_for(sh: MA.Shared, horizon: int) -> int:
    return max(1, int(round(sh.fit_hours / (sh.n_envs * horizon))))


def ckpt_updates(sc: RScale, n_updates: int) -> list[int]:
    return sorted({max(1, int(round(f * n_updates))) for f in sc.checkpoints})


def val_is(srcs, inputs, sc, arm, params, fold, vstarts) -> float:
    r = evaluate(srcs, inputs, sc, fold, "validation", vstarts, evs=("base",), arm=arm,
                 params=params)["base"]
    v = T.pooled_is(MR.parents_np(r["parents"]))
    bad = r["bad"] or r["gross_bound"] or r["episodes"] != len(vstarts) or not math.isfinite(v)
    return float("inf") if bad else v  # an invalid checkpoint is never selected


def data_key(seed: int):
    """Training episodes of seed s: the same draws for H and F (common random numbers)."""
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(20261221), 77), int(seed))


def policy_key(seed: int):
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 4242), int(seed))


def check_batch(ep, src, block: str, fold: int, horizon: int) -> None:
    """Before every compiled update (as `real_train.make_update`): the batch's starts admissible
    for the train block, its slots the source's at those hours."""
    check_train_block(block)
    st = np.asarray(ep.key[:, 0]).astype(np.int64)
    S.validate_train_starts(st, src, horizon, block, fold)
    slots = np.asarray(src.slots)
    if not np.array_equal(np.asarray(ep.slot), slots[st[:, None] + np.arange(horizon)[None]]):
        raise PermissionError("the batch's slots are not the source's at its starts")


def fit(ctx, srcs, inputs, sc, label, arm, fold, seed, lr, n_updates, ckpts, block="train") -> dict:
    """PPO of one arm and seed on fold `fold`'s train block (iteration u: `n_envs` starts drawn
    with key (seed, u)); validation IS at each checkpoint, the best checkpoint kept. Resumes from
    `ckpt_<label>.pkl`."""
    check_train_block(block)
    CF.check_exploration([seed], [])
    raw = ctx.out / "raw"
    cf = raw / f"ckpt_{label}.pkl"
    src = srcs.get(fold, "train")
    starts = MR.block_starts(src, "train", fold, sc.horizon)
    vstarts = val_starts(srcs, sc, fold)
    need = need_of(arm.cfg)
    rc = MR.task_rc(n_envs=arm.cfg.shared.n_envs, horizon=sc.horizon)
    be = R.RealBackend(rc, src)
    pk = policy_key(seed)
    lr_ = jnp.float32(lr)
    if cf.exists():
        st = C.load(cf)
        params = jax.tree_util.tree_map(jnp.asarray, st["params"])
        opt = jax.tree_util.tree_map(jnp.asarray, st["opt"])
        start, curve, best, logs = st["update"], st["curve"], st["best"], st["logs"]
        wall0, comp0 = st.get("wall_s", 0.0), st.get("compile_s", 0.0)
        ctx.log(f"  {label}: resuming at update {start}")
    else:
        params, opt = jax.jit(MA.make_init(arm))(pk, lr_)
        start, curve, logs, wall0, comp0 = 0, [], [], 0.0, 0.0
        best = dict(val_is=float("inf"), update=0, params=None)
    if start == 0 and not curve:  # the initial policy, for reference (never selected)
        curve.append(dict(update=0, hours=0, val_is=val_is(srcs, inputs, sc, arm, params, fold, vstarts),
                          initial=True))
    upd = jax.jit(MA.make_update(arm, be, MR.task_cfg(), runner=MR.run_episode))
    wall, t_comp, comp = 0.0, 0.0, None
    dk = data_key(seed)
    for u in range(start, n_updates):
        h0 = S.draw_starts(jax.random.fold_in(dk, u), starts, rc.n_envs)
        ep = market(srcs, inputs, need, fold, "train", h0)
        check_batch(ep, src, "train", fold, sc.horizon)
        if comp is None:
            t0 = time.perf_counter()
            comp = upd.lower(params, opt, ep, pk, jnp.int32(u), lr_).compile()
            t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        params, opt, lg = comp(params, opt, ep, pk, jnp.int32(u), lr_)
        jax.block_until_ready(params)
        wall += time.perf_counter() - t0
        logs.append(dict(update=u, train_is_bp=float(lg["train_is_bp"]), bad=float(lg["bad"]),
                         gross_bound=float(lg["gross_bound"])))
        if u + 1 in ckpts:
            v = val_is(srcs, inputs, sc, arm, params, fold, vstarts)
            curve.append(dict(update=u + 1, hours=(u + 1) * rc.n_envs * sc.horizon, val_is=v))
            p_np = C.to_np(params)
            if v < best["val_is"] and RM._finite_tree(p_np):
                best = dict(val_is=v, update=u + 1, params=p_np)
            C.save(dict(params=params, opt=opt, update=u + 1, curve=curve, best=best, logs=logs,
                        wall_s=wall0 + wall, compile_s=comp0 + t_comp), cf)
            ctx.log(f"  {label} checkpoint {u + 1}/{n_updates}: validation IS {v:.3f} bp")
    final_ok = RM._finite_tree(C.to_np(params))
    bad_train = float(sum(lg["bad"] + lg["gross_bound"] for lg in logs))
    wall, t_comp = wall0 + wall, comp0 + t_comp
    ticks = n_updates * rc.n_envs * sc.horizon
    ctx.add_stat("fit", label=label, arm=arm.name, fold=fold, seed=seed, lr=lr, updates=n_updates,
                 wall_s=wall, compile_s=t_comp, ticks=ticks, ticks_per_s=ticks / max(wall, 1e-9))
    ctx.log(f"fit {label}: {ticks:,} simulated hours in {wall:.1f}s, compile {t_comp:.1f}s")
    return dict(label=label, arm=arm.name, fold=fold, seed=seed, lr=lr, curve=curve,
                best=dict(val_is=best["val_is"], update=best["update"]), params=best["params"],
                selected_finite=best["params"] is not None, final_finite=final_ok,
                bad_train_episodes=bad_train, logs=logs, n_updates=n_updates, wall_s=wall,
                compile_s=t_comp, n_train_starts=int(len(starts)), n_val=int(len(vstarts)),
                inputs=inputs.digest(fold))


def val_starts(srcs, sc, fold):
    st = MR.block_starts(srcs.get(fold, "validation"), "validation", fold, sc.horizon)
    return st if sc.val_max is None else st[: sc.val_max]


def eval_starts(srcs, sc, fold):
    st = MR.test_starts(srcs.get(fold, "test"), fold, sc.horizon)
    return st if sc.test_max is None else st[: sc.test_max]


# ------------------------------------------------------------------------------------------------
# Campaign
# ------------------------------------------------------------------------------------------------
def lr_label(arm: str, fold: int, i: int, seed: int) -> str:
    return f"{arm}_f{fold}_r{i}_s{seed}"


def select_rates(raw: Path, lrs, items, s0: int, rate_fold: int) -> dict:
    """Each arm's rate: the best selected checkpoint's validation IS among its eligible rate fits
    (finite to the end, no non-finite or gross-capped training episode, a valid checkpoint); ties
    to the smaller rate. The same rule for both arms (run_mandate.run_all's)."""
    sel = {}
    for a in ("H", "F"):
        if items:
            fits = [C.load(raw / f"fit_{lr_label(a, rate_fold, i, s0)}.pkl") for i in range(len(lrs))]
            v = [f["best"]["val_is"] for f in fits]
            ok = [bool(f["final_finite"]) and f["bad_train_episodes"] == 0 and math.isfinite(v[i])
                  for i, f in enumerate(fits)]
            pool = [i for i in range(len(lrs)) if ok[i]] or list(range(len(lrs)))
            i_best = min(pool, key=lambda i: (v[i], lrs[i]))
            sel[a] = dict(index=i_best, lr=lrs[i_best], val_is=dict(zip(map(str, lrs), v)),
                          eligible=dict(zip(map(str, lrs), ok)), any_eligible=any(ok),
                          rate_fold=rate_fold, seed=s0)
        else:
            i_best = len(lrs) // 2
            sel[a] = dict(index=i_best, lr=lrs[i_best], val_is=None, any_eligible=True,
                          rate_fold=None, seed=None)
    return sel


def run_all(ctx, sc, args, cfg, folds, seeds) -> None:
    sk = skb_dim_of(cfg)
    h_arm, f_arm, _ = MA.make_arms(cfg, N_SLOTS, sk)
    arms = {"H": h_arm, "F": f_arm}
    n_up = n_updates_for(cfg.shared, sc.horizon)
    ck = ckpt_updates(sc, n_up)
    raw = ctx.out / "raw"
    srcs = Sources(ctx.log)
    inputs = Inputs(ctx, cfg, srcs)
    lrs = list(cfg.shared.lrs)
    s0, rf = seeds[0], args.rate_fold
    items = [(a, i) for a in ("H", "F") for i in range(len(lrs))] \
        if args.lr_check and len(lrs) > 1 else []
    # 1. the controls of this shard's folds (fold mod NSHARDS)
    for fold in folds:
        if ctx.mine(fold):
            srcs.keep((fold, "test"))
            run_controls(ctx, srcs, inputs, sc, fold, eval_starts(srcs, sc, fold))
    # 2. the three-rate check (rate fold, first seed), spread over shards
    for j, (a, i) in enumerate(items):
        lab = lr_label(a, rf, i, s0)
        if ctx.mine(j) and not (raw / f"fit_{lab}.pkl").exists():
            srcs.keep((rf, "train"), (rf, "validation"))
            C.save(fit(ctx, srcs, inputs, sc, lab, arms[a], rf, s0, lrs[i], n_up, ck),
                   raw / f"fit_{lab}.pkl")
    RM._wait([raw / f"fit_{lr_label(a, rf, i, s0)}.pkl" for a, i in items], ctx.barrier_timeout_s,
             "learning-rate check")
    sel = select_rates(raw, lrs, items, s0, rf)
    if ctx.shard == 0:
        C.write_json(ctx.out / "lr_selection.json", sel)
    # 3. fits and evaluations of this shard's (fold, seed) units, fold by fold (the rate fold
    #    first: its sources may still be in memory)
    units = [(fold, s) for fold in folds for s in seeds]
    for fold in sorted(folds, key=lambda f: f != rf):
        mine = [(j, s) for j, (f_, s) in enumerate(units) if f_ == fold and ctx.mine(j)]
        if not mine:
            continue
        srcs.keep((fold, "train"), (fold, "validation"))
        fits = {}
        for _, s in mine:
            for a in ("H", "F"):
                lab = lr_label(a, fold, sel[a]["index"], s)
                ff = raw / f"fit_{lab}.pkl"
                if not ff.exists():
                    C.save(fit(ctx, srcs, inputs, sc, lab, arms[a], fold, s, sel[a]["lr"], n_up, ck),
                           ff)
                fits[(a, s)] = (lab, ff)
        srcs.keep((fold, "test"))
        starts = eval_starts(srcs, sc, fold)
        for _, s in mine:
            for a in ("H", "F"):
                lab, ff = fits[(a, s)]
                ef = raw / f"eval_{a}_f{fold}_s{s}.pkl"
                r = C.load(ff)
                p = r["params"]
                ident = dict(fit=lab, lr_index=sel[a]["index"], update=r["best"]["update"],
                             params=RM.digest(p) if p is not None else None)
                if ef.exists() and C.load(ef).get("ident") == ident:
                    continue
                fit_ok = dict(selected_finite=bool(r["selected_finite"]),
                              final_finite=bool(r["final_finite"]),
                              bad_train_episodes=float(r["bad_train_episodes"]),
                              lr_eligible=bool(sel[a]["any_eligible"]))
                if p is None:
                    C.save(dict(arm=a, fold=fold, seed=s, lr=sel[a]["lr"], diverged=True, fit=fit_ok,
                                ident=ident), ef)
                    continue
                t0 = time.perf_counter()
                res = evaluate(srcs, inputs, sc, fold, "test", starts, arm=arms[a],
                               params=jax.tree_util.tree_map(jnp.asarray, p))
                C.save(dict(arm=a, fold=fold, seed=s, lr=sel[a]["lr"], diverged=False, results=res,
                            fit=fit_ok, ident=ident, best=r["best"], inputs=r.get("inputs"),
                            wall_s=time.perf_counter() - t0), ef)
                ctx.log(f"eval {a} fold {fold} seed {s}: test IS "
                        f"{T.pooled_is(MR.parents_np(res['base']['parents'])):.3f} bp")
    srcs.keep()
    (raw / f"done_shard{ctx.shard}_{RM.launch_id()}").write_text(dt.datetime.now().isoformat())
    if ctx.shard == 0:
        RM._wait([raw / f"done_shard{k}_{RM.launch_id()}" for k in range(ctx.nshards)],
                 ctx.barrier_timeout_s, "shards")
        merge(ctx.out, sc, cfg, folds, seeds)


# ------------------------------------------------------------------------------------------------
# Merge: the summary (descriptive)
# ------------------------------------------------------------------------------------------------
def _d(parents: dict) -> dict:
    return MR.parents_np(parents)


def _tape(x: dict) -> dict:
    return {f: x["parents"][f] for f in TAPE_FIELDS}


def _same_tape(a: dict, b: dict) -> bool:
    return all(np.shape(a[f]) == np.shape(b[f]) and np.array_equal(a[f], b[f]) for f in TAPE_FIELDS)


def _with_units(d: dict, starts: np.ndarray, fold: int) -> dict:
    """Fold, week (episode) and fortnight (weekly episodes 2u - 1 and 2u of the fold's test block,
    section 5.3's unit) of every parent; an odd last week forms no fortnight (u = -1)."""
    d = dict(d)
    E = len(starts)
    d["fold"] = np.full(d["q"].shape, fold)
    d["week"] = d["episode"]
    n_fn = E // 2
    d["fortnight"] = np.where(d["episode"] < 2 * n_fn, d["episode"] // 2, -1)
    return d


def _cat(ds: list[dict]) -> dict:
    """Parents of several folds; directives and weeks renumbered to stay distinct."""
    out = {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}
    offs_dir = offs_wk = 0
    dirs, wks, fns = [], [], []
    offs_fn = 0
    for d in ds:
        dirs.append(d["directive"] + offs_dir)
        wks.append(d["week"] + offs_wk)
        fns.append(np.where(d["fortnight"] >= 0, d["fortnight"] + offs_fn, -1))
        offs_dir += int(d["directive"].max()) + 1
        offs_wk += int(d["week"].max()) + 1
        offs_fn += int(max(d["fortnight"].max(), -1)) + 1
    out["directive"], out["week"], out["fortnight"] = (np.concatenate(dirs), np.concatenate(wks),
                                                       np.concatenate(fns))
    return out


def unit_is(d: dict, unit: str, part: str = "S") -> dict:
    """{unit id: pooled IS over the unit's scored parents}."""
    m = d["scored"] & (d[unit] >= 0)
    ids = np.unique(d[unit][m])
    num = np.bincount(d[unit][m], d[part][m], ids.max() + 1 if ids.size else 0)
    den = np.bincount(d[unit][m], d["notional"][m], ids.max() + 1 if ids.size else 0)
    return {int(i): float(1e4 * num[i] / den[i]) for i in ids if den[i] > 0}


def seed_avg_units(ds_by_seed: list[dict], unit: str, part: str = "S") -> dict:
    per = [unit_is(d, unit, part) for d in ds_by_seed]
    keys = sorted(set().union(*[p.keys() for p in per])) if per else []
    return {k: float(np.mean([p[k] for p in per])) for k in keys if all(k in p for p in per)}


def interval(x: list[float], alpha_one_sided: float = 0.01) -> dict:
    """Descriptive: mean, SD, n, the one-sided lower bound at 1 - alpha and the two-sided 95 %
    t-interval, assuming independent units (section 5.3's stated assumption)."""
    x = np.asarray(x, np.float64)
    n = int(x.size)
    if n < 2:
        return dict(n=n, mean=float(x.mean()) if n else float("nan"), sd=float("nan"),
                    lower_one_sided=float("nan"), ci95=[float("nan"), float("nan")])
    m, s = float(x.mean()), float(x.std(ddof=1))
    se = s / math.sqrt(n)
    return dict(n=n, mean=m, sd=s, se=se, df=n - 1,
                lower_one_sided=m - float(sps.t.ppf(1 - alpha_one_sided, n - 1)) * se,
                alpha_one_sided=alpha_one_sided,
                ci95=[m - float(sps.t.ppf(0.975, n - 1)) * se, m + float(sps.t.ppf(0.975, n - 1)) * se])


def directive_is_avg(ds_by_seed: list[dict]) -> np.ndarray:
    """Directive-level IS (section 5.5, N4), averaged over seeds per directive (real data: the
    directives seed-averaged); directives without a scored parent are left out."""
    per = []
    for d in ds_by_seed:
        m = d["scored"]
        n = int(d["directive"].max()) + 1
        num = np.bincount(d["directive"][m], d["S"][m], n)
        den = np.bincount(d["directive"][m], d["notional"][m], n)
        per.append(np.where(den > 0, 1e4 * num / np.where(den > 0, den, 1.0), np.nan))
    a = np.nanmean(np.stack(per), 0) if per else np.zeros(0)
    return a[np.isfinite(a)]


def _umean(u: dict) -> float:
    return float(np.mean(list(u.values()))) if u else float("nan")


def conditions(hs: list[dict], fs: list[dict], ctl: dict, mre: float, hs2: list[dict],
               fs2: list[dict]) -> dict:
    """N1-N5, doubled costs and the MRE, descriptively (point values; they decide nothing), with
    the real-data rule's unit (section 5.3): the fortnight, each arm averaged over its seeds;
    means over units. N1 over every parent (and ADV tercile), N4 over the directives
    (seed-averaged). `hs`, `fs`: the arms' parents per seed (base; `hs2`, `fs2`: doubled costs),
    `ctl`: {control: {ev: parents}} on the same parents."""
    mean = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")  # noqa: E731
    uh, uf = seed_avg_units(hs, "fortnight"), seed_avg_units(fs, "fortnight")
    keys = sorted(set(uh) & set(uf))
    du = lambda a, b: [b[k] - a[k] for k in keys if k in a and k in b]  # noqa: E731
    D = mean(du(uh, uf))
    D_cost = mean(du(seed_avg_units(hs, "fortnight", "cost"), seed_avg_units(fs, "fortnight", "cost")))
    D2 = mean(du(seed_avg_units(hs2, "fortnight"), seed_avg_units(fs2, "fortnight")))
    is_h, is_f = _umean(uh), _umean(uf)
    tw = ctl["twap"]["base"]
    terc = T.adv_terciles(tw)
    ufr = lambda ds, m=None: mean([T.unfilled_frac(d, m) for d in ds])  # noqa: E731
    n1 = dict(all=ufr(hs) <= T.unfilled_frac(tw) + 0.01)
    for t in range(3):
        n1[f"tercile{t}"] = ufr(hs, terc == t) <= T.unfilled_frac(tw, terc == t) + 0.01
    is_c = {c: _umean(unit_is(v["base"], "fortnight")) for c, v in ctl.items()}
    cv_h, cv_f = T.cvar95(directive_is_avg(hs)), T.cvar95(directive_is_avg(fs))
    return dict(
        unit="fortnight (weekly episodes 2u-1, 2u of a fold's test block), seed-averaged",
        n_units=len(keys),
        n1_completion=dict(holds=all(n1.values()), parts=n1, h_unfilled=ufr(hs),
                           twap_unfilled=T.unfilled_frac(tw)),
        n2_beats_controls=dict(holds=all(is_h < v for v in is_c.values()), h=is_h, controls=is_c),
        n3_flat_competent=dict(holds=is_f <= is_c["twap"] + mre, f=is_f, bound=is_c["twap"] + mre),
        n4_tail=dict(holds=cv_h <= cv_f + mre, cvar95_h=cv_h, cvar95_f=cv_f),
        n5_cost_not_timing=dict(holds=D_cost >= 0.5 * D, mean_d_cost=D_cost, mean_d=D),
        doubled_costs=dict(holds=D2 > 0, mean_d_cost2x=D2),
        mre_reached=dict(holds=D >= mre, mean_d=D, mre=mre))


def merge(out: Path, sc: RScale, cfg: MA.ArmsCfg, folds, seeds) -> dict:
    """The descriptive summary over the folds. A (fold, seed) unit is complete only if both arms'
    fits kept finite parameters and every evaluation condition of both arms has all planned
    episodes, no non-finite episode and no gross-cap binding, on the controls' tape."""
    raw = out / "raw"
    reasons: list[str] = []
    ctl, starts = {}, {}
    for fold in folds:
        r = C.load(raw / f"controls_f{fold}.pkl")["results"]
        ctl[fold] = r
        starts[fold] = r["twap"]["base"]["starts"]
        for c in MR.CONTROLS:
            for ev in EVALS:
                x = r[c][ev]
                if x["episodes"] != len(starts[fold]) or x["bad"] or x["gross_bound"]:
                    reasons.append(f"control {c} fold {fold} {ev}: episodes {x['episodes']}, "
                                   f"non-finite {x['bad']}, gross cap {x['gross_bound']}")
                if not _same_tape(_tape(x), _tape(r["twap"][ev])):
                    reasons.append(f"control {c} fold {fold} {ev}: another tape")
        if not _same_tape(_tape(r["twap"]["cost2x"]), _tape(r["twap"]["base"])):
            reasons.append(f"fold {fold}: the doubled-cost tape differs")
    cd = {fold: {c: {ev: _with_units(_d(ctl[fold][c][ev]["parents"]), starts[fold], fold)
                     for ev in EVALS} for c in MR.CONTROLS} for fold in folds}
    pooled_c = {c: {ev: _cat([cd[f][c][ev] for f in folds]) for ev in EVALS} for c in MR.CONTROLS}
    twap_ex = T.pooled_is(pooled_c["twap"]["base"], ex_fee=True)
    mre = T.mre(twap_ex)
    controls = {c: dict(is_bp={ev: T.pooled_is(pooled_c[c][ev]) for ev in EVALS},
                        summary=MR.summary(pooled_c[c]["base"]),
                        by_fold={f: dict(is_bp={ev: T.pooled_is(cd[f][c][ev]) for ev in EVALS},
                                         summary=MR.summary(cd[f][c]["base"])) for f in folds})
                for c in MR.CONTROLS}
    summ = dict(status=STATUS + (" SMOKE RUN: NOT A RESULT." if sc.name == "smoke" else ""),
                scale=sc.name, folds=list(folds), seeds=list(seeds), mre_dev=mre,
                twap_is_ex_fee=twap_ex, dev_set=dev_identity(sc, starts), controls=controls)
    if cfg is None:  # the controls stage
        summ.update(complete=not reasons, invalid_reasons=reasons)
        return summ
    arm_res = {a: {} for a in ("H", "F")}
    unit_ok = {}
    for fold in folds:
        for s in seeds:
            good = True
            for a in ("H", "F"):
                f = raw / f"eval_{a}_f{fold}_s{s}.pkl"
                if not f.exists():
                    reasons.append(f"{a} fold {fold} seed {s}: no evaluation")
                    good = False
                    continue
                r = C.load(f)
                if r.get("diverged"):
                    reasons.append(f"{a} fold {fold} seed {s}: no finite checkpoint")
                    good = False
                    continue
                for k, msg in (("final_finite", "parameters non-finite at the end of the fit"),
                               ("lr_eligible", "no eligible learning rate in the rate check")):
                    if not r["fit"].get(k, True):
                        reasons.append(f"{a} fold {fold} seed {s}: {msg}")
                        good = False
                if r["fit"]["bad_train_episodes"]:
                    reasons.append(f"{a} fold {fold} seed {s}: {r['fit']['bad_train_episodes']:.0f} "
                                   "training episodes non-finite or gross-capped")
                    good = False
                for ev in EVALS:
                    x = r["results"][ev]
                    if x["episodes"] != len(starts[fold]) or x["bad"] or x["gross_bound"]:
                        reasons.append(f"{a} fold {fold} seed {s} {ev}: episodes {x['episodes']}, "
                                       f"non-finite {x['bad']}, gross cap {x['gross_bound']}")
                        good = False
                    if not _same_tape(_tape(x), _tape(ctl[fold]["twap"][ev])) \
                            or not np.array_equal(x["starts"], starts[fold]):
                        reasons.append(f"{a} fold {fold} seed {s} {ev}: its tape differs from the "
                                       "controls'")
                        good = False
                arm_res[a][(fold, s)] = r
            unit_ok[(fold, s)] = good and (fold, s) in arm_res["H"] and (fold, s) in arm_res["F"]
    complete = all(unit_ok.values()) and not reasons
    ok_seeds = [s for s in seeds if all(unit_ok[(f, s)] for f in folds)]
    dd = {(a, f, s, ev): _with_units(_d(arm_res[a][(f, s)]["results"][ev]["parents"]), starts[f], f)
          for a in ("H", "F") for (f, s) in arm_res[a] for ev in EVALS}

    def per_seed(a, ev, fl):
        return [_cat([dd[(a, f, s, ev)] for f in fl]) for s in ok_seeds]

    def block(fl):
        """Everything of a set of folds over the complete seeds."""
        if not ok_seeds:
            return None
        hs, fs = per_seed("H", "base", fl), per_seed("F", "base", fl)
        mean = lambda xs: float(np.mean(xs))  # noqa: E731
        is_ = lambda ds, part="S": mean([T.pooled_is(d, part=part) for d in ds])  # noqa: E731
        res = dict(is_h=is_(hs), is_f=is_(fs))
        res["d"] = res["is_f"] - res["is_h"]
        res["d_cost"] = is_(fs, "cost") - is_(hs, "cost")
        res["d_timing"] = is_(fs, "timing") - is_(hs, "timing")
        for ev in ("cost2x", "ew"):
            res[f"d_{ev}"] = is_(per_seed("F", ev, fl)) - is_(per_seed("H", ev, fl))
        res["d_by_seed"] = {s: T.pooled_is(f) - T.pooled_is(h) for s, h, f in zip(ok_seeds, hs, fs)}
        res["h"], res["f"] = MR.summary(hs[0]) | dict(is_bp_seeds=[T.pooled_is(d) for d in hs]), \
            MR.summary(fs[0]) | dict(is_bp_seeds=[T.pooled_is(d) for d in fs])
        uh, uf_ = seed_avg_units(hs, "fortnight"), seed_avg_units(fs, "fortnight")
        du = [uf_[k] - uh[k] for k in sorted(uh) if k in uf_]
        wh, wf = seed_avg_units(hs, "week"), seed_avg_units(fs, "week")
        dw = [wf[k] - wh[k] for k in sorted(wh) if k in wf]
        res["fortnights"] = dict(interval(du), d_by_unit=du)
        res["weeks_sensitivity"] = interval(dw)
        ctl_fl = {c: {ev: _cat([cd[f][c][ev] for f in fl]) for ev in EVALS} for c in MR.CONTROLS}
        res["conditions"] = conditions(hs, fs, ctl_fl, mre, per_seed("H", "cost2x", fl),
                                       per_seed("F", "cost2x", fl))
        return res

    pooled = block(list(folds))
    by_fold = {f: block([f]) for f in folds}
    f_valid = [s for s in seeds if all((f, s) in arm_res["F"] and unit_ok.get((f, s), False)
                                       for f in folds)]
    flat_record = dict(seeds=f_valid, is_by_seed={s: T.pooled_is(_cat([dd[("F", f, s, "base")] for f in folds]))
                                                  for s in f_valid})
    flat_record["mean_is"] = float(np.mean(list(flat_record["is_by_seed"].values()))) \
        if f_valid else float("nan")
    dec = {a: float(np.mean([arm_res[a][k]["results"]["base"]["decisions"]
                             / (arm_res[a][k]["results"]["base"]["episodes"] * sc.horizon / 24)
                             for k in arm_res[a]])) if arm_res[a] else float("nan")
           for a in ("H", "F")}
    _, _, pinfo = MA.make_arms(cfg, N_SLOTS, skb_dim_of(cfg))
    summ.update(complete=complete, invalid_reasons=reasons, units_ok=[list(k) for k, v in unit_ok.items() if v],
                seeds_complete=ok_seeds, pooled=pooled, by_fold=by_fold, flat_record=flat_record,
                decisions_per_day=dec, params=pinfo, parity=MA.parity_list(cfg, N_SLOTS, skb_dim_of(cfg)),
                arms_config_sha=RM.cfg_sha(cfg), fits=_fits(raw),
                lr_selection=json.loads((out / "lr_selection.json").read_text())
                if (out / "lr_selection.json").exists() else None)
    C.write_json(out / "summary.json", RM.clean(summ))
    (out / "summary.md").write_text("\n".join(summary_md(summ)) + "\n")
    return summ


def dev_identity(sc: RScale, starts: dict) -> dict:
    """The development evaluation set (the flat champion's common set on the replay)."""
    h = hashlib.sha256(json.dumps({str(f): np.asarray(v).tolist() for f, v in starts.items()},
                                  sort_keys=True).encode()).hexdigest()[:16]
    return dict(venue="replay", block="test", folds=sorted(int(f) for f in starts),
                episodes={str(f): int(len(v)) for f, v in starts.items()}, starts_sha=h,
                horizon=sc.horizon, costs=dataclasses.asdict(MR.task_cfg()), condition="base",
                directive_root=20261221)


def _fits(raw: Path) -> dict:
    out = {}
    for p in sorted(raw.glob("fit_*.pkl")):
        r = C.load(p)
        out[p.stem] = dict(arm=r["arm"], fold=r["fold"], seed=r["seed"], lr=r["lr"], best=r["best"],
                           curve=r["curve"], wall_s=r["wall_s"], n_updates=r["n_updates"])
    return out


_f = RM._f


def controls_md(s: dict) -> list[str]:
    L = ["## Controls on the folds' test blocks (bp of arrival notional, pooled over the folds)", "",
         "| control | IS | IS ex-fee | cost | timing | fee | unfilled before settlement | IS, costs x 2 "
         "| IS, equal-weight tape | parents scored | excluded |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c, v in s["controls"].items():
        m = v["summary"]
        L.append(f"| {c} | {_f(m['is_bp'])} | {_f(m['is_ex_fee_bp'])} | {_f(m['is_cost_bp'])} | "
                 f"{_f(m['is_timing_bp'])} | {_f(m['fee_bp'])} | {_f(100 * m['unfilled_frac'], 2)} % | "
                 f"{_f(v['is_bp']['cost2x'])} | {_f(v['is_bp']['ew'])} | {m['scored']} | "
                 f"{m['excluded']} ({_f(100 * m['excluded_share'], 2)} %) |")
    L += ["", f"`MRE_dev` (replay) = max(1 bp, 0.10 x {_f(s['twap_is_ex_fee'])}) = **{_f(s['mre_dev'])} bp**",
          "", "Per fold (IS, bp):", "", "| fold | episodes | " + " | ".join(s["controls"]) + " |",
          "|---:|---:|" + "---:|" * len(s["controls"])]
    for f in s["folds"]:
        L.append(f"| {f} | {s['dev_set']['episodes'][str(f)]} | " + " | ".join(
            _f(v["by_fold"][f]["is_bp"]["base"]) for v in s["controls"].values()) + " |")
    return L


def summary_md(s: dict) -> list[str]:
    L = [f"# Mandate task, replay: walk-forward summary ({s['scale']})", "", f"**{s['status']}**", "",
         f"Complete: {s['complete']}; seeds complete over every fold: {s.get('seeds_complete')}.", ""]
    L += [f"- invalid: {r}" for r in s["invalid_reasons"]] + ([""] if s["invalid_reasons"] else [])
    L += controls_md(s)
    p = s.get("pooled")
    if p:
        L += ["", "## H against F (exploratory, descriptive: no test, no effect size)", "",
              f"Pooled over the folds: D = IS(F) - IS(H) = {_f(p['d'])} bp (cost part {_f(p['d_cost'])}, "
              f"timing part {_f(p['d_timing'])}; doubled costs {_f(p['d_cost2x'])}; equal-weight tape "
              f"{_f(p['d_ew'])}). IS: H {_f(p['is_h'])}, F {_f(p['is_f'])}.", "",
              f"Fortnightly units (section 5.3's unit; independence assumed, not proven): "
              f"{json.dumps({k: v for k, v in p['fortnights'].items() if k != 'd_by_unit'}, default=str)}", "",
              "| fold | IS H | IS F | D | D cost | D timing | D costs x 2 | D equal-weight |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for f, u in s["by_fold"].items():
            if u:
                L.append(f"| {f} | {_f(u['is_h'])} | {_f(u['is_f'])} | {_f(u['d'])} | {_f(u['d_cost'])} | "
                         f"{_f(u['d_timing'])} | {_f(u['d_cost2x'])} | {_f(u['d_ew'])} |")
        L += ["", "Conditions of section 5.5 over every fold, with the real-data rule's unit (seed-averaged "
                  "fortnights; point values on development data; they decide nothing):", ""]
        for k, v in p["conditions"].items():
            if not isinstance(v, dict):
                continue
            L.append(f"- {k}: {v['holds']} " + json.dumps({x: y for x, y in v.items() if x != 'holds'},
                                                            default=str))
    if s.get("parity"):
        L += ["", f"Decisions per day: {json.dumps(s['decisions_per_day'])}. Parameters: "
                  f"{json.dumps(s['params'])}.", "", "## Change parity (section 4.4)", ""]
        L += MA.parity_lines_rows(s["parity"])
    return L


# ------------------------------------------------------------------------------------------------
# Throughput on the replay
# ------------------------------------------------------------------------------------------------
def bench(ctx, sc, cfg, args) -> dict:
    """One PPO iteration of H and F on fold 8's train block at the full scale's shapes except the
    number of environments (`--bench-envs`), after compilation; median of `--bench-reps`."""
    full = SCALES["full"]
    cfgb = arms_cfg(full, args.arms_config)
    cfgb = dataclasses.replace(cfgb, shared=dataclasses.replace(cfgb.shared, n_envs=args.bench_envs))
    srcs = Sources(ctx.log)
    inputs = Inputs(ctx, cfgb, srcs)
    fold = args.rate_fold
    src = srcs.get(fold, "train")
    starts = MR.block_starts(src, "train", fold)
    rc = MR.task_rc(n_envs=args.bench_envs)
    be = R.RealBackend(rc, src)
    h_arm, f_arm, pinfo = MA.make_arms(cfgb, N_SLOTS, skb_dim_of(cfgb))
    need = need_of(cfgb)
    out = dict(host=platform.node(), cpu_count=os.cpu_count(), backend=jax.default_backend(),
               n_envs=args.bench_envs, horizon=rc.horizon, fold=fold, n_train_starts=int(len(starts)),
               params=pinfo, arms={})
    for arm in (h_arm, f_arm):
        pk = policy_key(0)
        lr = jnp.float32(3e-4)
        params, opt = jax.jit(MA.make_init(arm))(pk, lr)
        upd = jax.jit(MA.make_update(arm, be, MR.task_cfg(), runner=MR.run_episode))
        ep = market(srcs, inputs, need, fold, "train", S.draw_starts(jax.random.PRNGKey(0), starts,
                                                                       args.bench_envs))
        t0 = time.perf_counter()
        comp = upd.lower(params, opt, ep, pk, jnp.int32(0), lr).compile()
        t_c = time.perf_counter() - t0
        mem = None
        with contextlib.suppress(Exception):
            ma = comp.memory_analysis()
            mem = float(ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes) / 2**20
        ts, tm = [], []
        for u in range(args.bench_reps):
            t0 = time.perf_counter()
            ep = market(srcs, inputs, need, fold, "train",
                        S.draw_starts(jax.random.PRNGKey(u + 1), starts, args.bench_envs))
            jax.block_until_ready(ep)
            tm.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            params, opt, _ = comp(params, opt, ep, pk, jnp.int32(u), lr)
            jax.block_until_ready(params)
            ts.append(time.perf_counter() - t0)
        ticks = args.bench_envs * rc.horizon
        out["arms"][arm.name] = dict(compile_s=t_c, update_s=float(np.median(ts)), program_mb=mem,
                                     market_s=float(np.median(tm)),
                                     ticks_per_s=ticks / float(np.median(ts)),
                                     ticks_per_s_total=ticks / float(np.median(ts) + np.median(tm)))
        ctx.log(f"bench {arm.name}: {out['arms'][arm.name]}")
    out["gpu_estimate"] = gpu_estimate(out, fit_hours=cfgb.shared.fit_hours, seeds=len(full.seeds),
                                       folds=len(full.folds), n_rates=len(cfgb.shared.lrs))
    C.write_json(ctx.out / "bench.json", out)
    return out


def gpu_estimate(b: dict, fit_hours: int = 10_000_000, seeds: int = 5, folds: int = 9,
                 n_rates: int = 3, gpus: int = 5, usd_per_gpu_h: float = LG.PLANNING_USD_PER_GPU_H,
                 eval_overhead: float = 0.15) -> dict:
    """One real-data cycle (section 8.2, row 4): H and F x folds x seeds fits of `fit_hours`, the
    three-rate check on one fold and seed (its selected fit is that unit's main fit), evaluation
    and overhead as a fraction of fit time. NOT MEASURED ON A GPU: two scalings of this CPU's rate
    bracket it (run_mandate.gpu_estimate's CPU-ratio model, and XL-0's measured GPU/CPU ratio for
    a latency-bound cell); it is replaced by the GPU rate pilot (cycle `mandate-rates`)."""
    scal = {"m1_cpu_ratio": RM.M1_GPU_HRL2 / RM.M1_CPU_HRL2, "xl0_hrl2_m5": 12_174 / 5_945}
    fits = {a: folds * seeds - 1 + n_rates for a in b["arms"]}
    out = dict(fits=fits, assumptions=f"fit {fit_hours:,} h, {folds} folds x {seeds} seeds, {n_rates} "
                                      f"rates on one unit, {gpus} GPUs, eval and overhead "
                                      f"+{eval_overhead:.0%}, {usd_per_gpu_h} USD/GPU-h; NOT MEASURED "
                                      "ON A GPU", scalings={})
    for name, ratio in scal.items():
        rates = {a: r["ticks_per_s_total"] * ratio for a, r in b["arms"].items()}
        work = sum(fits[a] * fit_hours / rates[a] / 3600 for a in rates) * (1 + eval_overhead)
        out["scalings"][name] = dict(ratio=ratio, rates=rates, gpu_hours_work=work,
                                     pod_wall_h=work / gpus, usd=work * usd_per_gpu_h)
    return out


# ------------------------------------------------------------------------------------------------
# Manifests and main
# ------------------------------------------------------------------------------------------------
def manifest_of(sc, cfg, folds, seeds, args, nshards) -> dict:
    return dict(scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg), folds=list(folds),
                seeds=list(seeds), lr_check=bool(args.lr_check), rate_fold=args.rate_fold,
                nshards=nshards, source=RM.source_identity(), jax=jax.__version__,
                costs=dataclasses.asdict(MR.task_cfg()), panel=check_dev_only())


def controls_manifest_of(sc, folds) -> dict:
    return dict(folds=list(folds), horizon=sc.horizon, test_max=sc.test_max, eval_chunk=sc.eval_chunk,
                source=RM.source_identity(), jax=jax.__version__,
                costs=dataclasses.asdict(MR.task_cfg()), panel=check_dev_only())


def outcome_of(out: Path, stage: str, sc: RScale) -> dict:
    if stage == "controls":
        c = json.loads((out / "controls.json").read_text())
        return dict(controls_is_bp={k: v["is_bp"] for k, v in c["controls"].items()},
                    twap_is_ex_fee_bp=c["twap_is_ex_fee"], mre_dev_bp=c["mre_dev"],
                    complete=c["complete"], dev_set=c["dev_set"], summary=str(out / "controls.json"),
                    label="SMOKE RUN: NOT A RESULT" if sc.name == "smoke" else "exploratory")
    if stage == "bench":
        b = json.loads((out / "bench.json").read_text())
        return dict(ticks_per_s={a: v["ticks_per_s_total"] for a, v in b["arms"].items()},
                    gpu_estimate=b["gpu_estimate"], summary=str(out / "bench.json"))
    s = json.loads((out / "summary.json").read_text())
    p = s.get("pooled") or {}
    return dict(complete=s["complete"], invalid_reasons=s["invalid_reasons"][:20], mean_d=p.get("d"),
                mean_is_h=p.get("is_h"), mean_is_f=p.get("is_f"), mre_dev=s["mre_dev"],
                flat_record=s["flat_record"], dev_set=s["dev_set"],
                arms_config_sha=s["arms_config_sha"],
                controls_is_bp={k: v["is_bp"]["base"] for k, v in s["controls"].items()},
                label="SMOKE RUN: NOT A RESULT" if sc.name == "smoke" else "exploratory",
                summary=str(out / "summary.json"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", required=True, choices=sorted(SCALES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["all", "controls", "merge", "bench"], default="all")
    ap.add_argument("--arms-config", type=Path, default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--no-lr-check", dest="lr_check", action="store_false")
    ap.add_argument("--rate-fold", type=int, default=8,
                    help="fold of the three-rate check (section 8.2, row 4: fold 8)")
    ap.add_argument("--allow-asset-subsampling", action="store_true")
    ap.add_argument("--bench-envs", type=int, default=16)
    ap.add_argument("--bench-reps", type=int, default=3)
    ap.add_argument("--reservation", default=None)
    ap.add_argument("--ledger", default=None, help="'production' or a path (local CPU runs only)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--cycle", default=None)
    ap.add_argument("--note", default=None)
    args = ap.parse_args(argv)
    sc = SCALES[args.scale]
    shard, nshards = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
    folds = check_folds(args.folds if args.folds is not None else sc.folds)
    check_folds([args.rate_fold])
    check_blocks(folds + [args.rate_fold])
    seeds = list(args.seeds if args.seeds is not None else sc.seeds)
    CF.check_exploration(seeds, [])
    if args.stage in ("all", "merge") and (not seeds or len(set(seeds)) != len(seeds)):
        raise SystemExit(f"seeds must be a non-empty list of distinct exploration seeds: {seeds}")
    if args.stage == "all" and args.lr_check and args.rate_fold not in folds:
        raise SystemExit(f"the rate fold {args.rate_fold} must be one of the folds run")
    if args.stage != "all" and shard != 0:
        raise SystemExit(f"--stage {args.stage} runs on shard 0 only (one writer)")
    if nshards > 1 and "LAUNCH_ID" not in os.environ:
        raise SystemExit("NSHARDS > 1 needs LAUNCH_ID (one value for every shard of a launch)")
    panel = check_dev_only()
    RM.check_reservation(args.reservation, sc)
    lg = RM.ledger_path(args.ledger)
    if lg is not None:
        if jax.default_backend() != "cpu" or nshards != 1:
            raise SystemExit("--ledger is for local CPU runs; GPU pods are reserved and closed by "
                             "tools/hrl_ledger.py with the launcher's billed hours")
        if not args.run_id or not args.cycle:
            raise SystemExit("--ledger needs --run-id and --cycle")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = arms_cfg(sc, args.arms_config)
    if MA.asymmetric(cfg, N_SLOTS) and not args.allow_asset_subsampling:
        raise SystemExit("shared.slice_assets < N is not a parity configuration")
    row = None
    if lg is not None:
        row = LG.reserve(args.run_id, args.cycle, 0.0, path=lg, commit=RM.commit_id(),
                         config=dict(script="experiments/xl/run_mandate_real.py", stage=args.stage,
                                     scale=sc.name, folds=folds, arms=MA.cfg_to_dict(cfg),
                                     arms_config_sha=RM.cfg_sha(cfg), out=str(args.out),
                                     rate_fold=args.rate_fold),
                         seeds=seeds if args.stage not in ("controls", "bench") else [],
                         data=dict(venue="replay (development-only copy)" if panel["dev_only"]
                                   else "replay", folds=folds, train="fold train blocks",
                                   val="fold validation blocks", test="fold test blocks",
                                   panel=panel),
                         note=args.note or "local CPU run; nothing billed")
    t0 = time.perf_counter()
    try:
        ctx = C.Ctx(out=args.out, scale=sc, shard=shard, nshards=nshards)
        if args.stage in ("all", "controls"):
            RM.claim_manifest(args.out, controls_manifest_of(sc, folds), shard,
                              name="manifest_controls.json", artifacts="controls_f*.pkl")
        if args.stage == "all":
            RM.claim_manifest(args.out, manifest_of(sc, cfg, folds, seeds, args, nshards), shard,
                              artifacts="[fe][iv][ta]*_*.pkl")
        if shard == 0:
            C.write_json(args.out / (f"config_{args.stage}.json" if args.stage != "all" else "config.json"),
                         dict(argv=sys.argv, scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg),
                              status=STATUS, commit=RM.commit_id(), nshards=nshards,
                              jax=jax.__version__, backend=jax.default_backend(),
                              reservation=args.reservation, launch_id=RM.launch_id(), panel=panel,
                              costs=dataclasses.asdict(MR.task_cfg())))
            print("\n".join(MA.parity_lines(cfg, N_SLOTS, skb_dim_of(cfg))), flush=True)
        if args.stage == "controls":
            srcs = Sources(ctx.log)
            inputs = None  # controls need no market inputs
            for fold in folds:
                srcs.keep((fold, "test"))
                run_controls(ctx, srcs, inputs, sc, fold, eval_starts(srcs, sc, fold))
            srcs.keep()
            s = merge(args.out, sc, None, folds, seeds)
            C.write_json(args.out / "controls.json", RM.clean(s))
            (args.out / "controls.md").write_text("\n".join(
                [f"# Mandate task, replay: controls ({sc.name})", "", f"**{s['status']}**", "",
                 f"Complete: {s['complete']}."] + [f"- invalid: {r}" for r in s["invalid_reasons"]]
                + [""] + controls_md(s)) + "\n")
        elif args.stage == "merge":
            RM.claim_manifest(args.out, manifest_of(sc, cfg, folds, seeds, args, nshards), shard)
            merge(args.out, sc, cfg, folds, seeds)
        elif args.stage == "bench":
            bench(ctx, sc, cfg, args)
        else:
            run_all(ctx, sc, args, cfg, folds, seeds)
        C.write_json(args.out / f"stats_shard{shard}.json", dict(ctx.stats, wall_s=time.perf_counter() - t0))
        if row:
            LG.close(row["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=lg,
                     outcome=RM.clean(outcome_of(args.out, args.stage, sc)),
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
