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
from xl import mandate as MD  # noqa: E402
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
TAPE_FIELDS = ("q", "B", "notional", "v_ref", "deadline", "issue", "slices", "adv", "sigma",
               "excluded", "compulsory")
PARENT_FIELDS = MR.Parents._fields
DEV_CUT_DATE = "2026-07-01"  # the development cut, fixed here independently of splits.json
# SHA-256 of splits.json's segments, folds and embargo (canonical JSON) as committed: the campaign
# refuses any other split, so no edit of the file can move a block into 2026-H2, 2027, another
# fold's test block or the confirmation fit's range
SPLITS_SHA256 = "61555768c4e24cd6d0e105f705dafb103627ac1d60ea48c418376201f8730514"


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


def splits_digest(sp: dict) -> str:
    x = {k: sp[k] for k in ("segments", "folds", "embargo_days")}
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def check_blocks(folds) -> None:
    """The split is the committed one (SPLITS_SHA256), the development cut is 2026-07-01 (fixed
    here, not read from the split), and every block this campaign reads lies inside the
    development period, in the order train < validation < test with the embargo between them:
    no 2026-H2 or 2027 row, in any form."""
    sp = json.loads(D.SPLITS.read_text())
    if splits_digest(sp) != SPLITS_SHA256:
        raise PermissionError("experiments/data/splits.json differs from the committed split")
    cut = D._ms(DEV_CUT_DATE)
    if D.T0_MS + D.dev_end_hour(sp) * D.HOUR_MS != cut:
        raise PermissionError(f"the development cut is not {DEV_CUT_DATE}")
    dev_lo = D._ms(sp["segments"]["development"][0])
    emb = int(sp["embargo_days"]) * 24 * D.HOUR_MS
    for f in folds:
        b = [D.segment_bounds(x, f, sp) for x in ("train", "validation", "test")]
        for (lo, hi), x in zip(b, ("train", "validation", "test")):
            if not dev_lo <= lo < hi <= cut:
                raise PermissionError(f"fold {f} {x} [{lo}, {hi}) is not inside the development period")
        if not (b[0][1] + emb <= b[1][0] and b[1][1] + emb <= b[2][0]):
            raise PermissionError(f"fold {f}: blocks out of order or without the embargo")


def check_dev_only() -> dict:
    """With HRL_DEV_ONLY=1 the panel must be a development-only copy (envs_real/dev_copy.py); on
    an accelerator HRL_DEV_ONLY must be 1."""
    if jax.default_backend() != "cpu" and os.environ.get(D.DEV_ONLY_ENV) != "1":
        raise SystemExit(f"a GPU run needs {D.DEV_ONLY_ENV}=1 and a development-only copy "
                         "(HRL_DATA_DIR)")
    meta = D.open_panel().meta  # raises under HRL_DEV_ONLY=1 for a panel that is not a copy
    if os.environ.get(D.DEV_ONLY_ENV) == "1" and meta.get("dev_source") != "dev_copy":
        raise PermissionError(f"{D.DEV_ONLY_ENV}=1: the panel is not a development-only copy")
    man = D.data_dir() / "MANIFEST.json"  # a copy's manifest: SHA-256 of every file (dev_copy.py)
    return dict(dev_source=meta.get("dev_source"), n_hours=meta["n_hours"],
                dev_only=os.environ.get(D.DEV_ONLY_ENV) == "1",
                copy_manifest_sha256=hashlib.sha256(man.read_bytes()).hexdigest()
                if meta.get("dev_source") == "dev_copy" and man.exists() else None)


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
    # matched initial pace is calibrated for the simulator only; the replay venue is withdrawn
    # (docs/hrl-search.md, A4), so its runner keeps the uncalibrated start, a labelled departure
    sh.setdefault("init_pace", "default")
    cfg = MA.cfg_from_dict(d)
    if not 0 <= cfg.shared.slice_assets <= N_SLOTS:
        raise ValueError(f"shared.slice_assets must be in [0, {N_SLOTS}] (0: every asset)")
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

    def __init__(self, log, registry: Path | None = None):
        self.log, self.cache, self.digests, self.listeners = log, {}, {}, []
        self.registry = registry

    def get(self, fold: int, block: str):
        k = (int(fold), block)
        if k not in self.cache:
            t0 = time.perf_counter()
            src, info = R.build_source(N_SLOTS, end_hour=end_row(block, fold), log=lambda *_: None)
            self.cache[k] = (src, info)
            self.digests[k] = source_digest(src)
            if self.registry is not None:
                register_source(self.registry, fold, block, self.digests[k], info["symbols"])
            self.log(f"source fold {fold} {block}: {info['hours']} hours x {info['columns']} "
                     f"columns, digest {self.digests[k]} ({time.perf_counter() - t0:.0f}s)")
        return self.cache[k][0]

    def digest(self, fold: int, block: str) -> str:
        self.get(fold, block)
        return self.digests[(int(fold), block)]

    def keep(self, *keys) -> None:
        for k in list(self.cache):
            if k not in keys:
                del self.cache[k]
        live = {id(v[0]) for v in self.cache.values()}
        for k in [k for k in _EVAL_FNS if k[0] not in live]:
            del _EVAL_FNS[k]
        RI._ROWS_SHA.clear()  # its entries hold references to sources' raw features
        for f in self.listeners:
            f(live)
        gc.collect()


def register_source(path: Path, fold: int, block: str, digest: str, symbols) -> None:
    """The run's record of the data of every (fold, block) it read (raw/sources.json): the first
    build writes it; every later build (another shard, a resume) must find the same digest and
    columns, so artifacts computed on other data are never mixed in."""
    with file_lock(path.with_suffix(".lock")):
        reg = json.loads(path.read_text()) if path.exists() else {}
        key = f"{int(fold)}/{block}"
        ent = dict(digest=digest, symbols=list(symbols), panel=check_dev_only())
        if key in reg and reg[key] != ent:
            raise SystemExit(f"fold {fold} {block}: the data differ from those this run read before "
                             f"({path}): use a new --out")
        if key not in reg:
            reg[key] = ent
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(reg, indent=1, sort_keys=True))
            os.replace(tmp, path)


def source_digest(src) -> str:
    """SHA-256 of every array of a replay source (the data a fold's block reads), so a resumed run
    can never mix artifacts computed on different data."""
    h = hashlib.sha256(b"real-source-v1")
    for x in jax.tree_util.tree_leaves(src):
        a = np.ascontiguousarray(np.asarray(x))
        h.update(f"{a.shape}{a.dtype}".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:24]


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
        self.norm, self.eltra, self.tables = {}, {}, {}
        self.cache = ctx.out / "cache"
        srcs.listeners.append(self._drop)

    def _drop(self, live_ids) -> None:
        for k in [k for k, v in self.tables.items() if id(v[0]) not in live_ids]:
            del self.tables[k]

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
            ident = dict(block="train", fold=int(fold), ecfg=repr(eltra_cfg()),
                         key=f"fold_in(PRNGKey(20261221), {1000 + fold})",
                         panel=check_dev_only(), train_source=self.srcs.digest(fold, "train"))
            with file_lock(self.cache / f"eltra_f{fold}.lock"):
                if f.exists():
                    r = C.load(f)
                    if r.get("ident") != ident or RM.digest(r["state"]) != r.get("digest"):
                        raise ValueError(f"{f}: not fold {fold}'s ELTRA of this configuration")
                    from m1.eltra import EltraState  # noqa: PLC0415
                    st = EltraState(*jax.tree_util.tree_map(jnp.asarray, r["state"]))
                    fe = RI.FoldEltra(st, eltra_cfg(), "train", fold, r["info"])
                else:
                    key = jax.random.fold_in(jax.random.PRNGKey(20261221), 1000 + fold)
                    fe = RI.train_eltra_fold(fold, eltra_cfg(), key, log=self.ctx.log)
                    if (fe.block, fe.fold) != ("train", fold):
                        raise ValueError("train_eltra_fold returned another block or fold")
                    st = C.to_np(tuple(fe.state))
                    C.save(dict(state=st, info=fe.info, ident=ident, digest=RM.digest(st)), f)
            self.eltra[fold] = fe
        return self.eltra[fold]

    def table(self, fold: int, block: str):
        fe = self.feltra(fold)
        if fe is None:
            return None
        src = self.srcs.get(fold, block)
        hit = self.tables.get((fold, block))
        if hit is None or hit[0] is not src:
            with file_lock(self.cache / "skb.lock"):  # one writer of the cache at a time
                tab = RI.skb_table(src, fe, self.cache / "skb", log=self.ctx.log)
            hit = self.tables[(fold, block)] = (src, tab)
        return hit[1]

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
        res[ev] = dict(parents=_concat(parts), starts=np.asarray(starts, np.int64),
                       source=srcs.digest(fold, block), cond=cond_of(ev),
                       inputs=None if control is not None else inputs.digest(fold),
                       executor=control if control is not None else arm.name, **fl)
    return res


def cond_of(ev: str) -> dict:
    return dict(ev=ev, tape=tape_for(ev), cost_scale=float(cfg_for(ev).cost_scale))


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


def val_is(srcs, inputs, sc, arm, params, fold, vstarts) -> tuple[float, bool]:
    """(pooled validation IS, invalid): an invalid checkpoint (a non-finite or gross-capped
    episode, missing episodes, a non-finite IS) is never selected, and is counted against the
    fit (`bad_val`), as the simulator's campaign does."""
    r = evaluate(srcs, inputs, sc, fold, "validation", vstarts, evs=("base",), arm=arm,
                 params=params)["base"]
    v = T.pooled_is(MR.parents_np(r["parents"]))
    bad = bool(r["bad"] or r["gross_bound"] or r["episodes"] != len(vstarts) or not math.isfinite(v))
    return (float("inf") if bad else v), bad


def data_key(seed: int):
    """Training episodes of seed s: the same draws for H and F (common random numbers)."""
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(20261221), 77), int(seed))


def policy_key(seed: int):
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 4242), int(seed))


def check_batch(ep, src, block: str, fold: int, horizon: int) -> None:
    """Before every compiled update: the campaign trains on `train` only, and the batch must pass
    `mtask_real.check_batch` (starts admissible for the block, slots the source's)."""
    check_train_block(block)
    MR.check_batch(ep, src, block, fold, horizon)


def fit_identity(srcs, inputs, sc, label, arm, fold, seed, lr, n_updates, ckpts, vstarts) -> dict:
    """What a fit is: a checkpoint restores only into the same fit (code and panel are bound by
    the run's manifest)."""
    return dict(label=label, arm=arm.name, arms_sha=RM.cfg_sha(arm.cfg), f_hidden=arm.f_hidden,
                skb_dim=arm.skb_dim, fold=int(fold), seed=int(seed), lr=float(np.float32(lr)),
                n_updates=int(n_updates), ckpts=[int(c) for c in ckpts], horizon=sc.horizon,
                train_source=srcs.digest(fold, "train"), val_source=srcs.digest(fold, "validation"),
                val_starts=hashlib.sha256(np.asarray(vstarts, np.int64).tobytes()).hexdigest()[:16],
                inputs=inputs.digest(fold))


def fit(ctx, srcs, inputs, sc, label, arm, fold, seed, lr, n_updates, ckpts, block="train") -> dict:
    """PPO of one arm and seed on fold `fold`'s train block (iteration u: `n_envs` starts drawn
    with key (seed, u)); validation IS at each checkpoint, the best valid checkpoint kept. Resumes
    from `ckpt_<label>.pkl` only if it is the same fit (`fit_identity`)."""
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
    ident = fit_identity(srcs, inputs, sc, label, arm, fold, seed, lr, n_updates, ckpts, vstarts)
    if cf.exists():
        st = C.load(cf)
        if st.get("ident") != ident:
            raise SystemExit(f"{cf} belongs to another fit: use a new --out")
        why = history_problems(st["curve"], st["logs"], st["update"], ckpts, st["bad_val"],
                               st["best"])
        if why:
            raise SystemExit(f"{cf}: {why[0]}: use a new --out")
        params = jax.tree_util.tree_map(jnp.asarray, st["params"])
        opt = jax.tree_util.tree_map(jnp.asarray, st["opt"])
        start, curve, best, logs = st["update"], st["curve"], st["best"], st["logs"]
        bad_val = st["bad_val"]
        wall0, comp0 = st.get("wall_s", 0.0), st.get("compile_s", 0.0)
        ctx.log(f"  {label}: resuming at update {start}")
    else:
        params, opt = jax.jit(MA.make_init(arm))(pk, lr_)
        start, curve, logs, wall0, comp0, bad_val = 0, [], [], 0.0, 0.0, 0
        best = dict(val_is=float("inf"), update=0, params=None)
    if start == 0 and not curve:  # the initial policy, for reference (never selected)
        v, b = val_is(srcs, inputs, sc, arm, params, fold, vstarts)
        bad_val += int(b)
        curve.append(dict(update=0, hours=0, val_is=v, invalid=b, initial=True))
    upd = MR.make_update(arm, be, MR.task_cfg(), "train", fold)  # checks every batch
    wall, t_comp, comp = 0.0, 0.0, None
    dk = data_key(seed)
    for u in range(start, n_updates):
        h0 = S.draw_starts(jax.random.fold_in(dk, u), starts, rc.n_envs)
        ep = market(srcs, inputs, need, fold, "train", h0)
        check_batch(ep, src, "train", fold, sc.horizon)
        if comp is None:
            t0 = time.perf_counter()
            comp = upd.inner.lower(params, opt, ep, pk, jnp.int32(u), lr_).compile()
            t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        params, opt, lg = comp(params, opt, ep, pk, jnp.int32(u), lr_)
        jax.block_until_ready(params)
        wall += time.perf_counter() - t0
        logs.append(dict(update=u, train_is_bp=float(lg["train_is_bp"]), bad=float(lg["bad"]),
                         gross_bound=float(lg["gross_bound"])))
        if u + 1 in ckpts:
            v, b = val_is(srcs, inputs, sc, arm, params, fold, vstarts)
            bad_val += int(b)
            curve.append(dict(update=u + 1, hours=(u + 1) * rc.n_envs * sc.horizon, val_is=v,
                              invalid=b))
            p_np = C.to_np(params)
            if v < best["val_is"] and RM._finite_tree(p_np):
                best = dict(val_is=v, update=u + 1, params=p_np)
            C.save(dict(params=params, opt=opt, update=u + 1, curve=curve, best=best, logs=logs,
                        bad_val=bad_val, wall_s=wall0 + wall, compile_s=comp0 + t_comp, ident=ident), cf)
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
                params_digest=RM.digest(best["params"]) if best["params"] is not None else None,
                selected_finite=best["params"] is not None, final_finite=final_ok,
                bad_train_episodes=bad_train, bad_val=int(bad_val), logs=logs, n_updates=n_updates,
                wall_s=wall, compile_s=t_comp, n_train_starts=int(len(starts)), n_val=int(len(vstarts)),
                inputs=inputs.digest(fold), ident=ident)


def history_problems(curve, logs, update, ckpts, bad_val, best) -> list[str]:
    """A fit's record must be its whole history: one log per update 0 .. update - 1, the initial
    validation and one per checkpoint passed, the invalid ones counted, and the best checkpoint the
    first lowest valid validation IS among them."""
    why = []
    if [lg.get("update") for lg in logs] != list(range(update)):
        why.append("its training log is not one entry per update")
    want = [0] + [c for c in ckpts if c <= update]
    if [c.get("update") for c in curve] != want or (update and update not in ckpts):
        why.append("its validation history does not match the checkpoints")
    if sum(bool(c.get("invalid")) for c in curve) != bad_val:
        why.append("its count of invalid validation checkpoints does not match its history")
    valid = [c for c in curve[1:] if not c.get("invalid") and math.isfinite(c.get("val_is", float("inf")))]
    if valid:
        b = min(valid, key=lambda c: (c["val_is"], c["update"]))
        if best.get("update") != b["update"] or best.get("val_is") != b["val_is"]:
            why.append("its selected checkpoint is not the best valid one")
    return why


def fit_valid(f: dict) -> tuple[bool, list[str]]:
    """A fit is usable only if every one of these holds (no field defaults to success)."""
    why = []
    ident = f.get("ident") or {}
    try:
        CF.check_exploration([ident.get("seed", -1)], [])
    except PermissionError:
        why.append("not an exploration seed")
    if f.get("params") is None:
        why.append("no selected parameters")
    elif not RM._finite_tree(f["params"]):
        why.append("selected parameters not finite")
    if f.get("n_updates") != ident.get("n_updates"):
        why.append("its number of updates differs from its identity")
    why += history_problems(f.get("curve", []), f.get("logs", []), f.get("n_updates", -1),
                            ident.get("ckpts", []), f.get("bad_val"), f.get("best", {}))
    if f.get("selected_finite") is not True:
        why.append("no finite selected checkpoint")
    if f.get("final_finite") is not True:
        why.append("parameters non-finite at the end of the fit")
    if f.get("bad_train_episodes") != 0:
        why.append(f"{f.get('bad_train_episodes')} training episodes non-finite or gross-capped")
    if f.get("bad_val") != 0:
        why.append(f"{f.get('bad_val')} invalid validation checkpoints")
    if f.get("params") is not None and RM.digest(f["params"]) != f.get("params_digest"):
        why.append("selected parameters differ from their digest")
    return not why, why


def expected_fit_identity(f: dict, cfg: MA.ArmsCfg, sc: RScale, arm: str, fold: int, seed: int,
                          lr: float, reg: dict) -> list[str]:
    """What the fit of (arm, fold, seed) must be, from the campaign's configuration and the run's
    data registry (not from the fit itself)."""
    ident = f.get("ident") or {}
    n_up = n_updates_for(cfg.shared, sc.horizon)
    h, fa, _ = MA.make_arms(cfg, N_SLOTS, skb_dim_of(cfg))
    a = dict(H=h, F=fa)[arm]
    want = dict(arm=arm, arms_sha=RM.cfg_sha(cfg), f_hidden=a.f_hidden, skb_dim=a.skb_dim,
                fold=int(fold), seed=int(seed), lr=float(np.float32(lr)), n_updates=n_up,
                ckpts=ckpt_updates(sc, n_up), horizon=sc.horizon,
                train_source=(reg.get(f"{fold}/train") or {}).get("digest"),
                val_source=(reg.get(f"{fold}/validation") or {}).get("digest"))
    return [f"its {k} is {ident.get(k)!r}, not {v!r}" for k, v in want.items() if ident.get(k) != v
            or v is None]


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
    (`fit_valid`: finite to the end, no non-finite or gross-capped training episode, no invalid
    validation checkpoint, a valid selected checkpoint); ties to the smaller rate. The same rule
    for both arms (run_mandate.run_all's, plus the validation failures)."""
    sel = {}
    for a in ("H", "F"):
        if items and not all((raw / f"fit_{lr_label(a, rate_fold, i, s0)}.pkl").exists()
                             for i in range(len(lrs))):
            sel[a] = None  # this arm's rate fits are missing: the other arm is unaffected
            continue
        if items:
            fits = [C.load(raw / f"fit_{lr_label(a, rate_fold, i, s0)}.pkl") for i in range(len(lrs))]
            v = [f["best"]["val_is"] for f in fits]
            ok = [fit_valid(f)[0] and math.isfinite(v[i]) for i, f in enumerate(fits)]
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


def rate_items(lrs, lr_check: bool) -> list[tuple[str, int]]:
    return [(a, i) for a in ("H", "F") for i in range(len(lrs))] if lr_check and len(lrs) > 1 else []


def run_all(ctx, sc, args, cfg, folds, seeds) -> None:
    sk = skb_dim_of(cfg)
    h_arm, f_arm, _ = MA.make_arms(cfg, N_SLOTS, sk)
    arms = {"H": h_arm, "F": f_arm}
    n_up = n_updates_for(cfg.shared, sc.horizon)
    ck = ckpt_updates(sc, n_up)
    raw = ctx.out / "raw"
    srcs = Sources(ctx.log, raw / "sources.json")
    inputs = Inputs(ctx, cfg, srcs)
    lrs = list(cfg.shared.lrs)
    s0, rf = seeds[0], args.rate_fold
    items = rate_items(lrs, args.lr_check)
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
    if any(v is None for v in sel.values()):
        raise SystemExit("rate-check fits missing after the barrier")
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
                ident = eval_identity(r, lab, sel[a]["index"])
                if ef.exists() and C.load(ef).get("ident") == ident:
                    continue
                ok_, why = fit_valid(r)
                fit_ok = dict(valid=ok_, why=why, lr_eligible=bool(sel[a]["any_eligible"]))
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
        merge(ctx.out, sc, cfg, folds, seeds, rf, args.lr_check)


def eval_identity(fit_rec: dict, label: str, lr_index: int) -> dict:
    """An evaluation belongs to exactly one selected checkpoint of one fit."""
    return dict(fit=label, lr_index=int(lr_index), update=int(fit_rec["best"]["update"]),
                params=fit_rec.get("params_digest"), inputs=fit_rec.get("inputs"),
                fit_ident=fit_rec.get("ident"))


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
    directives seed-averaged). A directive without a scored parent is left out; the scoring mask
    is the same for every seed (market data only), so no seed's directive is dropped alone."""
    per, keep = [], None
    for d in ds_by_seed:
        m = d["scored"]
        n = int(d["directive"].max()) + 1
        num = np.bincount(d["directive"][m], d["S"][m], n)
        den = np.bincount(d["directive"][m], d["notional"][m], n)
        k = den > 0
        if keep is not None and not np.array_equal(k, keep):
            raise ValueError("the directives with scored parents differ between seeds")
        keep = k
        per.append(1e4 * num[k] / den[k])
    if not per:
        return np.zeros(0)
    a = np.mean(np.stack(per), 0)
    if not np.isfinite(a).all():
        raise ValueError("a directive's IS is not finite")
    return a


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


def rate_leak(folds, rate_fold: int, active: bool) -> dict:
    """Which evaluated test blocks the rate fold's train and validation blocks overlap, or follow
    (docs/decisions/XL.md, 2026-12-21, point A)."""
    tr, va = D.segment_bounds("train", rate_fold), D.segment_bounds("validation", rate_fold)
    day = lambda ms: dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date().isoformat()  # noqa: E731
    hits = []
    for f in folds:
        if f == rate_fold:
            continue  # a fold's own train and validation blocks precede its test block
        lo, hi = D.segment_bounds("test", f)
        for name, (a, b) in (("train", tr), ("validation", va)):
            if a < hi and lo < b:
                hits.append(dict(fold=f, block=name, overlap=[day(max(a, lo)), day(min(b, hi))]))
        if va[1] > lo and not (va[0] < hi and lo < va[1]):
            hits.append(dict(fold=f, block="validation after the test block", overlap=None))
    leaks = active and bool(hits)
    return dict(rate_fold=rate_fold, active=active, leaks_across_folds=leaks, overlaps=hits if active else [],
                note=(f"the rates were selected on fold {rate_fold}, whose train or validation block "
                      f"overlaps or follows the test blocks of folds "
                      f"{sorted({h['fold'] for h in hits})}: their evaluation depends on later data "
                      "through the rate (H and F alike). Proposed amendment: the check on fold 0."
                      if leaks else None))


def planned_starts(sc: RScale, fold: int) -> np.ndarray:
    st = MR.tile_test_block(fold, sc.horizon)
    return st if sc.test_max is None else st[: sc.test_max]


def planned_deadlines(planned: np.ndarray) -> np.ndarray:
    """[E, K] the deadline draws of the planned episodes (they do not depend on eligibility)."""
    K = T.n_directives(MR.EPISODE_HOURS)
    return np.asarray([[int(MD.draw_directive(MD.directive_key_real(int(h0)), k, jnp.ones(1, bool))[2])
                        for k in range(K)] for h0 in planned])


def check_record(x: dict, planned: np.ndarray, n_cols: int | None, what: str, reasons: list,
                 ev: str | None = None, deadlines: np.ndarray | None = None) -> bool:
    """One executor's result under one condition, checked from its own arrays: the planned starts
    in order, every parent array of shape [episodes, directives, columns], N_j = |q_j| B_j, finite
    scored measures with a positive notional, cost + timing = S, and no failed episode."""
    bad = []
    p = x.get("parents")
    E = len(planned)
    if p is None or set(p) != set(PARENT_FIELDS):
        reasons.append(f"{what}: parent arrays missing")
        return False
    if not np.array_equal(np.asarray(x.get("starts")), planned):
        bad.append("its episodes are not the planned starts")
    shp = np.shape(p["q"])
    K = T.n_directives(MR.EPISODE_HOURS)
    if len(shp) != 3 or shp[0] != E or shp[1] != K or (n_cols is not None and shp[2] != n_cols):
        bad.append(f"parent arrays of shape {shp}")
    if ev is not None and x.get("cond") != cond_of(ev):
        bad.append(f"its condition is {x.get('cond')}, not {cond_of(ev)}")
    else:
        for f in PARENT_FIELDS:
            want = shp[:2] if f in ("slices", "v_ref", "issue", "deadline") else shp
            if np.shape(p[f]) != want:
                bad.append(f"{f} of shape {np.shape(p[f])}")
    if x.get("episodes") != E or x.get("bad") != 0 or x.get("gross_bound") != 0:
        bad.append(f"episodes {x.get('episodes')}, non-finite {x.get('bad')}, gross cap "
                   f"{x.get('gross_bound')}")
    if not bad:
        q, B = np.asarray(p["q"], np.float32), np.asarray(p["B"], np.float32)
        if not np.array_equal(np.abs(q) * B, np.asarray(p["notional"], np.float32)):
            bad.append("its notionals are not |q| B")
        if not np.array_equal(np.asarray(p["issue"]), np.broadcast_to(24.0 * np.arange(K), (E, K))):
            bad.append("its directives are not issued at hours 0, 24, ...")
        if deadlines is not None and not np.array_equal(np.asarray(p["deadline"]), deadlines):
            bad.append("its deadlines are not the directive draws")
        f64 = lambda f: np.asarray(p[f], np.float64)  # noqa: E731
        qq, fl, se = f64("q"), f64("filled"), f64("settled")
        if not (np.isfinite(fl).all() and np.isfinite(se).all() and np.isfinite(f64("dev")).all()
                and np.isfinite(f64("unfilled")).all()):
            bad.append("a completion measure is not finite")
        elif (np.abs(fl + se - qq) > 1e-5 * np.abs(qq) + 1e-3).any() or (np.sign(fl) * np.sign(qq) < 0).any() \
                or (np.abs(fl) > np.abs(qq) * (1 + 1e-5) + 1e-3).any():
            bad.append("filled + settled is not the parent, or a fill exceeds or reverses it")
        elif not np.array_equal(np.asarray(p["unfilled"], np.float32),
                                np.abs(np.asarray(p["settled"], np.float32)) * B) or (f64("dev") < 0).any():
            bad.append("its unfilled notional is not |settled| B, or a negative deviation")
        d = MR.parents_np(p)
        m = d["scored"]
        if not all(np.isfinite(d[f][m]).all() for f in ("S", "cost", "timing", "notional", "fee")):
            bad.append("a scored measure is not finite")
        elif (d["notional"][m] <= 0).any():
            bad.append("a scored parent without notional")
        elif (np.abs(d["cost"][m] + d["timing"][m] - d["S"][m]) > 1e-4 * np.abs(d["S"][m]) + 1e-2).any():
            bad.append("cost + timing differs from the shortfall")
        elif ev is not None and (np.abs(d["fee"][m] - cfg_for(ev).fee_bps * 1e-4 * cfg_for(ev).cost_scale
                                        * d["traded"][m]) > 1e-4 * d["fee"][m] + 1e-3).any():
            bad.append("its fees are not the condition's fee on its traded notional")
        if not m.any():
            bad.append("no scored parent")
    reasons += [f"{what}: {b}" for b in bad]
    return not bad


def merge(out: Path, sc: RScale, cfg: MA.ArmsCfg | None, folds, seeds, rate_fold: int = 8,
          lr_check: bool = True) -> dict:
    """The descriptive summary over the folds, from raw/ alone, with every record checked
    independently of the others: the planned episodes come from the split
    (`mtask_real.tile_test_block`), the tape of every executor and condition must equal the
    controls' bit for bit, the learning rates are re-selected from the rate fits, and each
    evaluation must belong to the selected checkpoint of its fit. An arm's (fold, seed) record is
    valid only if all of that holds and its fit is valid (`fit_valid`); a unit is complete if both
    arms' records are. F's own record (the flat champion's evidence) depends on F alone."""
    raw = out / "raw"
    reasons: list[str] = []
    reg = json.loads((raw / "sources.json").read_text()) if (raw / "sources.json").exists() else {}
    ctl, test_src, n_cols = {}, {}, {}
    planned = {f: planned_starts(sc, f) for f in folds}
    dls = {f: planned_deadlines(planned[f]) for f in folds}
    for fold in folds:
        r = C.load(raw / f"controls_f{fold}.pkl")["results"]
        ctl[fold] = r
        ent = reg.get(f"{fold}/test")
        if ent is None:
            reasons.append(f"fold {fold}: its test data are not in the run's registry")
            ent = dict(digest=None, symbols=[])
        n_cols[fold] = len(ent["symbols"])
        test_src[fold] = ent["digest"]
        for c in MR.CONTROLS:
            for ev in EVALS:
                x = r[c][ev]
                check_record(x, planned[fold], n_cols[fold], f"control {c} fold {fold} {ev}", reasons,
                             ev, dls[fold])
                if x.get("source") is None or x.get("source") != test_src[fold] or x.get("executor") != c:
                    reasons.append(f"control {c} fold {fold} {ev}: another source or executor")
                if not _same_tape(_tape(x), _tape(r["twap"][ev])):
                    reasons.append(f"control {c} fold {fold} {ev}: another tape")
        if not _same_tape(_tape(r["twap"]["cost2x"]), _tape(r["twap"]["base"])):
            reasons.append(f"fold {fold}: the doubled-cost tape differs")
    starts = planned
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
    # the learning rates, re-selected from the rate fits
    lrs = [float(x) for x in cfg.shared.lrs]
    items = rate_items(lrs, lr_check)
    s0 = seeds[0]
    sel = select_rates(raw, lrs, items, s0, rate_fold)  # per arm (None: its rate fits missing)
    saved = json.loads((out / "lr_selection.json").read_text()) if (out / "lr_selection.json").exists() else {}
    for a in ("H", "F"):
        if sel[a] is None:
            reasons.append(f"{a}: rate-check fits missing")
        elif (saved.get(a) or {}).get("index") != sel[a]["index"]:
            reasons.append(f"{a}: lr_selection.json differs from the rate its rate fits select")
        if sel[a] is not None:
            for i in range(len(lrs)) if items else []:
                fr = C.load(raw / f"fit_{lr_label(a, rate_fold, i, s0)}.pkl")
                reasons += [f"{a} rate fit {i}: {w}" for w in
                            expected_fit_identity(fr, cfg, sc, a, rate_fold, s0, lrs[i], reg)]
    arm_ok, arm_res = {}, {}
    for fold in folds:
        for s in seeds:
            for a in ("H", "F"):
                what = f"{a} fold {fold} seed {s}"
                ok = sel[a] is not None
                if not ok:
                    arm_ok[(a, fold, s)] = False
                    continue
                lab = lr_label(a, fold, sel[a]["index"], s)
                ff, ef = raw / f"fit_{lab}.pkl", raw / f"eval_{a}_f{fold}_s{s}.pkl"
                if not ff.exists() or not ef.exists():
                    reasons.append(f"{what}: fit {lab} or its evaluation missing")
                    arm_ok[(a, fold, s)] = False
                    continue
                fr, r = C.load(ff), C.load(ef)
                v_ok, why = fit_valid(fr)
                why += expected_fit_identity(fr, cfg, sc, a, fold, s, sel[a]["lr"], reg)
                reasons += [f"{what}: {w}" for w in why]
                ok &= v_ok and not why
                if not sel[a]["any_eligible"]:
                    reasons.append(f"{what}: no eligible learning rate in the rate check")
                    ok = False
                if r.get("ident") != eval_identity(fr, lab, sel[a]["index"]):
                    reasons.append(f"{what}: the evaluation is not of the selected checkpoint of {lab}")
                    ok = False
                if r.get("diverged") is not False:
                    reasons.append(f"{what}: no finite checkpoint")
                    arm_ok[(a, fold, s)] = False
                    continue
                for ev in EVALS:
                    x = r["results"][ev]
                    ok &= check_record(x, planned[fold], n_cols[fold], f"{what} {ev}", reasons, ev,
                                       dls[fold])
                    if x.get("source") is None or x.get("source") != test_src[fold] \
                            or x.get("executor") != a or x.get("inputs") != fr.get("inputs"):
                        reasons.append(f"{what} {ev}: another source, executor or fitted inputs")
                        ok = False
                    if not _same_tape(_tape(x), _tape(ctl[fold]["twap"][ev])):
                        reasons.append(f"{what} {ev}: its tape differs from the controls'")
                        ok = False
                arm_ok[(a, fold, s)] = bool(ok)
                arm_res[(a, fold, s)] = r
    unit_ok = {(f, s): arm_ok[("H", f, s)] and arm_ok[("F", f, s)] for f in folds for s in seeds}
    complete = all(unit_ok.values()) and not reasons
    ok_seeds = [s for s in seeds if all(unit_ok[(f, s)] for f in folds)]
    dd = {(a, f, s, ev): _with_units(_d(arm_res[(a, f, s)]["results"][ev]["parents"]), starts[f], f)
          for (a, f, s) in arm_res if arm_ok[(a, f, s)] for ev in EVALS}

    def per_seed(a, ev, fl, seeds_=None):
        return [_cat([dd[(a, f, s, ev)] for f in fl]) for s in (ok_seeds if seeds_ is None else seeds_)]

    def arm_summary(ds: list[dict]) -> dict:
        per = [MR.summary(d) for d in ds]
        keys = [k for k in per[0] if isinstance(per[0][k], (int, float))]
        avg = {k: float(np.mean([p[k] for p in per])) for k in keys}
        avg["cvar95_directive_bp"] = T.cvar95(directive_is_avg(ds))  # directive-wise seed average
        return dict(seed_average=avg, by_seed={str(s): p for s, p in zip(ok_seeds, per)})

    def block(fl):
        """Everything of a set of folds over the complete seeds."""
        if not ok_seeds:
            return None
        hs, fs = per_seed("H", "base", fl), per_seed("F", "base", fl)
        mean = lambda xs: float(np.mean(xs))  # noqa: E731
        is_ = lambda ds, part="S": mean([T.pooled_is(d, part=part) for d in ds])  # noqa: E731
        res = dict(is_h=is_(hs), is_f=is_(fs))
        res["d"] = res["is_f"] - res["is_h"]  # pooled over the parents, each arm seed-averaged
        res["d_cost"] = is_(fs, "cost") - is_(hs, "cost")
        res["d_timing"] = is_(fs, "timing") - is_(hs, "timing")
        for ev in ("cost2x", "ew"):
            res[f"d_{ev}"] = is_(per_seed("F", ev, fl)) - is_(per_seed("H", ev, fl))
        res["d_by_seed"] = {s: T.pooled_is(f) - T.pooled_is(h) for s, h, f in zip(ok_seeds, hs, fs)}
        res["h"], res["f"] = arm_summary(hs), arm_summary(fs)
        uh, uf_ = seed_avg_units(hs, "fortnight"), seed_avg_units(fs, "fortnight")
        du = [uf_[k] - uh[k] for k in sorted(uh) if k in uf_]
        wh, wf = seed_avg_units(hs, "week"), seed_avg_units(fs, "week")
        dw = [wf[k] - wh[k] for k in sorted(wh) if k in wf]
        res["fortnights"] = dict(interval(du), d_by_unit=du)  # mean D over units: section 5.3's
        res["weeks_sensitivity"] = interval(dw)
        ctl_fl = {c: {ev: _cat([cd[f][c][ev] for f in fl]) for ev in EVALS} for c in MR.CONTROLS}
        res["conditions"] = conditions(hs, fs, ctl_fl, mre, per_seed("H", "cost2x", fl),
                                       per_seed("F", "cost2x", fl))
        return res

    try:
        pooled = block(list(folds))
        by_fold = {f: block([f]) for f in folds}
    except ValueError as e:  # a measure that cannot be formed is an invalid campaign
        reasons.append(f"aggregation: {e}")
        complete, pooled, by_fold = False, None, {}
    f_valid = [s for s in seeds if all(arm_ok[("F", f, s)] for f in folds)]
    flat_record = dict(seeds=f_valid, is_by_seed={s: T.pooled_is(_cat([dd[("F", f, s, "base")] for f in folds]))
                                                  for s in f_valid})
    flat_record["mean_is"] = float(np.mean(list(flat_record["is_by_seed"].values()))) \
        if f_valid else float("nan")
    dec = {a: float(np.mean([arm_res[k]["results"]["base"]["decisions"]
                             / (arm_res[k]["results"]["base"]["episodes"] * sc.horizon / 24)
                             for k in arm_res if k[0] == a and arm_ok[k]] or [float("nan")]))
           for a in ("H", "F")}
    _, _, pinfo = MA.make_arms(cfg, N_SLOTS, skb_dim_of(cfg))
    rate_note = rate_leak(folds, rate_fold, bool(lr_check and items))
    summ.update(complete=complete, invalid_reasons=reasons,
                units_ok=[list(k) for k, v in unit_ok.items() if v], seeds_complete=ok_seeds,
                pooled=pooled, by_fold=by_fold, flat_record=flat_record, decisions_per_day=dec,
                params=pinfo, parity=MA.parity_list(cfg, N_SLOTS, skb_dim_of(cfg)),
                arms_config_sha=RM.cfg_sha(cfg), fits=_fits(raw), rate_check=rate_note,
                lr_selection=sel)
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
    if (s.get("rate_check") or {}).get("leaks_across_folds"):
        L += [f"**Rate check: {s['rate_check']['note']}**", ""]
    L += controls_md(s)
    p = s.get("pooled")
    if p:
        L += ["", "## H against F (exploratory, descriptive: no test, no effect size)", "",
              f"Mean D over the seed-averaged fortnights (section 5.3's unit): {_f(p['fortnights']['mean'])} bp. "
              f"Pooled over the parents: D = IS(F) - IS(H) = {_f(p['d'])} bp (cost part {_f(p['d_cost'])}, "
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
        upd = MR.make_update(arm, be, MR.task_cfg(), "train", fold).inner
        ep = market(srcs, inputs, need, fold, "train", S.draw_starts(jax.random.PRNGKey(0), starts,
                                                                       args.bench_envs))
        t0 = time.perf_counter()
        comp = upd.lower(params, opt, ep, pk, jnp.int32(0), lr).compile()
        t_c = time.perf_counter() - t0
        mem, flops = None, None
        with contextlib.suppress(Exception):
            ma = comp.memory_analysis()
            mem = float(ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes) / 2**20
        with contextlib.suppress(Exception):  # XLA counts a loop body once: reported, not used
            ca = comp.cost_analysis()
            ca = ca[0] if isinstance(ca, (list, tuple)) else ca
            flops = float(ca.get("flops")) if ca and ca.get("flops") is not None else None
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
                                     flops_per_update=flops,
                                     market_s=float(np.median(tm)),
                                     ticks_per_s=ticks / float(np.median(ts)),
                                     ticks_per_s_total=ticks / float(np.median(ts) + np.median(tm)))
        ctx.log(f"bench {arm.name}: {out['arms'][arm.name]}")
    out["gpu_estimate"] = gpu_estimate(out, fit_hours=cfgb.shared.fit_hours, seeds=len(full.seeds),
                                       folds=len(full.folds), n_rates=len(cfgb.shared.lrs))
    C.write_json(ctx.out / "bench.json", out)
    return out


# The simulator's mandate arms on one RTX 4090 at 128 environments, update plus market pass
# (docs/hrl-search.md, amendment A2, cycle `mandate-rates`)
A2_GPU_RATES = {"H": 6987.0, "F": 6501.0}


def gpu_estimate(b: dict, fit_hours: int = 10_000_000, seeds: int = 5, folds: int = 9,
                 n_rates: int = 3, gpus: int = 3, usd_per_gpu_h: float = LG.PLANNING_USD_PER_GPU_H,
                 eval_overhead: float = 0.15) -> dict:
    """One real-data cycle (section 8.2, row 4) on one pod of `gpus` GPUs, as `run_all` assigns
    it: phase 1, the rate fits (i mod G); phase 2, the (fold, seed) units j mod G, each one H and
    one F fit (the rate unit's fits exist already). Each phase lasts as long as its busiest GPU
    and every GPU is billed for it. Evaluation and overhead are a fraction of fit time. NOT
    MEASURED ON A GPU for the replay. `a2_simulator_rates`: the simulator arms' measured GPU rates
    (amendment A2), used for the replay because the replay is not slower than the simulator per
    simulated hour on this CPU (the ratio capped at 1, as amendment A1 did); the two CPU scalings
    (run_mandate.gpu_estimate's CPU-ratio model, XL-0's measured GPU/CPU ratio) are kept for
    reference. A pod has at most three RTX 4090 (A2)."""
    scal = {"m1_cpu_ratio": RM.M1_GPU_HRL2 / RM.M1_CPU_HRL2, "xl0_hrl2_m5": 12_174 / 5_945,
            "a2_simulator_rates": None}
    fits = {a: folds * seeds - 1 + n_rates for a in b["arms"]}
    out = dict(fits=fits, assumptions=f"fit {fit_hours:,} h, {folds} folds x {seeds} seeds, {n_rates} "
                                      f"rates on one unit, {gpus} GPUs billed per phase, eval and "
                                      f"overhead +{eval_overhead:.0%}, {usd_per_gpu_h} USD/GPU-h; "
                                      "NOT MEASURED ON A GPU", scalings={})
    for name, ratio in scal.items():
        rates = dict(A2_GPU_RATES) if ratio is None else \
            {a: r["ticks_per_s_total"] * ratio for a, r in b["arms"].items()}
        one = {a: fit_hours / rates[a] / 3600 for a in rates}  # hours per fit on one GPU
        work = sum(fits[a] * one[a] for a in rates) * (1 + eval_overhead)
        g1 = [0.0] * gpus
        for i, a in enumerate([a for a in ("H", "F") for _ in range(n_rates)]):
            g1[i % gpus] += one[a]
        g2 = [0.0] * gpus
        units = [(f, s) for f in range(folds) for s in range(seeds)]
        for j, (f, s) in enumerate(units):
            if (f, s) != (folds - 1, 0):  # the rate unit (fold 8, seed 0) is done in phase 1
                g2[j % gpus] += one["H"] + one["F"]
        wall = (max(g1) + max(g2)) * (1 + eval_overhead)
        out["scalings"][name] = dict(ratio=ratio, rates=rates, gpu_hours_work=work, pod_wall_h=wall,
                                     pod_billed_gpu_h=wall * gpus, usd=wall * gpus * usd_per_gpu_h)
    return out


# ------------------------------------------------------------------------------------------------
# Manifests and main
# ------------------------------------------------------------------------------------------------
def check_reservation(rid: str | None, sc: RScale) -> dict | None:
    """run_mandate.check_reservation, and the reservation must pay for pod time of this script
    (GPUs, a positive amount, the launcher's minutes)."""
    r = RM.check_reservation(rid, sc)
    if r is None:
        return None
    if not (r.get("gpus") and float(r.get("reserve_usd") or 0) > 0 and r.get("max_minutes")):
        raise SystemExit(f"reservation {rid} reserves no pod time")
    if (r.get("config") or {}).get("script") != "experiments/xl/run_mandate_real.py":
        raise SystemExit(f"reservation {rid} is not for run_mandate_real.py")
    return r


def manifest_of(sc, cfg, folds, seeds, args, nshards) -> dict:
    return dict(scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg), folds=list(folds),
                seeds=list(seeds), lr_check=bool(args.lr_check), rate_fold=args.rate_fold,
                cross_fold_rate_check=bool(args.allow_cross_fold_rate_check), nshards=nshards, source=RM.source_identity(), jax=jax.__version__,
                costs=dataclasses.asdict(MR.task_cfg()), panel=check_dev_only(),
                splits_sha256=SPLITS_SHA256)


def controls_manifest_of(sc, folds) -> dict:
    return dict(folds=list(folds), horizon=sc.horizon, test_max=sc.test_max, eval_chunk=sc.eval_chunk,
                source=RM.source_identity(), jax=jax.__version__,
                costs=dataclasses.asdict(MR.task_cfg()), panel=check_dev_only(),
                splits_sha256=SPLITS_SHA256)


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
    return dict(complete=s["complete"], invalid_reasons=s["invalid_reasons"][:20],
                mean_d_fortnights=(p.get("fortnights") or {}).get("mean"), pooled_d=p.get("d"),
                n_fortnights=(p.get("fortnights") or {}).get("n"), rate_check=s.get("rate_check"),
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
    ap.add_argument("--allow-cross-fold-rate-check", action="store_true",
                    help="run the rate check on a fold whose blocks overlap or follow earlier "
                         "folds' test blocks (section 8.2 row 4 as written; leaks across folds)")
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
    if args.stage in ("all", "merge") and args.lr_check:
        leak = rate_leak(folds, args.rate_fold, True)
        if leak["leaks_across_folds"] and not args.allow_cross_fold_rate_check:
            raise SystemExit(f"stopped: {leak['note']} The programme's text (section 8.2, row 4) "
                             "asks for this; until its author amends it, pass "
                             "--allow-cross-fold-rate-check to run it as written, or --rate-fold 0")
    if args.stage != "all" and shard != 0:
        raise SystemExit(f"--stage {args.stage} runs on shard 0 only (one writer)")
    if nshards > 1 and "LAUNCH_ID" not in os.environ:
        raise SystemExit("NSHARDS > 1 needs LAUNCH_ID (one value for every shard of a launch)")
    panel = check_dev_only()
    check_reservation(args.reservation, sc)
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
                              artifacts="[fec][ivk][tap]*_*.pkl")  # fit_, eval_, ckpt_
        if shard == 0:
            C.write_json(args.out / (f"config_{args.stage}.json" if args.stage != "all" else "config.json"),
                         dict(argv=sys.argv, scale=dataclasses.asdict(sc), arms=MA.cfg_to_dict(cfg),
                              status=STATUS, commit=RM.commit_id(), nshards=nshards,
                              jax=jax.__version__, backend=jax.default_backend(),
                              reservation=args.reservation, launch_id=RM.launch_id(), panel=panel,
                              costs=dataclasses.asdict(MR.task_cfg())))
            print("\n".join(MA.parity_lines(cfg, N_SLOTS, skb_dim_of(cfg))), flush=True)
        if args.stage == "controls":
            srcs = Sources(ctx.log, args.out / "raw" / "sources.json")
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
            merge(args.out, sc, cfg, folds, seeds, args.rate_fold, args.lr_check)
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
