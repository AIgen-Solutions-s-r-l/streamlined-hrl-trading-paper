"""Campaign machinery: path sets, the ELTRA-output cache, sharding, fitting and evaluation loops.

Path sets (`DataSet`): every episode is fixed by (key stream, set index, episode index), so all
arms, seeds and experiments see the same paths for the same set (common random numbers; pairing).
A condition only changes the scenario switches, so an episode of the crash condition and of the
base condition share their random keys.

ELTRA cache: ELTRA is frozen during RL, so its outputs on a path set depend only on (set,
preset, condition, ELTRA). They are computed once (sharded over blocks of episodes, float16 on
disk) and read by every fit and evaluation (protocol: "cached once per configuration on a shared
training pool"). A block of a training pool is one PPO iteration's episodes.

Sharding: `SHARD` / `NSHARDS` (env vars). Shard k computes cache blocks b = k mod NSHARDS, waits
for the others (file barrier), then fits and evaluates only its seeds (seed mod NSHARDS == k) and
writes raw/*_shard<k>.pkl. `--stage merge` combines them.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import functools
import json
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import paths  # noqa: F401
from m1.config import EltraConfig  # noqa: E402
from m1.eltra import EltraState  # noqa: E402
from m1.market import Normalizer  # noqa: E402

from . import analysis as AN  # noqa: E402
from . import arms as A  # noqa: E402
from . import baselines as BL  # noqa: E402
from . import confirm as CF  # noqa: E402
from .config import CONDITIONS, CONFIRM_SPLIT, SWITCHES, RunCfg, Scale, split_key  # noqa: E402
from .market import MarketEp, Need, make_market  # noqa: E402

SW_TABLE = jnp.asarray([SWITCHES[c] for c in CONDITIONS], jnp.float32)


# ------------------------------------------------------------------------------------------------
# Context, I/O
# ------------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    out: Path
    scale: Scale
    shard: int = 0
    nshards: int = 1
    cache: Path | None = None
    deps: dict | None = None
    barrier_timeout_s: float = 12 * 3600
    stats: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        self.cache = self.cache or self.out / "cache"
        for d in ("raw", "logs"):
            (self.out / d).mkdir(parents=True, exist_ok=True)

    @property
    def tag(self) -> str:
        return f"_shard{self.shard}"

    def log(self, msg: str) -> None:
        line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] [shard {self.shard}] {msg}"
        print(line, flush=True)
        with open(self.out / "logs" / f"xl{self.tag}.log", "a") as f:
            f.write(line + "\n")

    def my_seeds(self, seeds) -> list[int]:
        return [s for s in seeds if s % self.nshards == self.shard]

    def mine(self, i: int) -> bool:
        return i % self.nshards == self.shard

    def add_stat(self, key: str, **kw) -> None:
        self.stats.setdefault(key, []).append(kw)


def to_np(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, tree)


def save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(to_np(obj), f)
    os.replace(tmp, path)


def load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    return out, time.perf_counter() - t


# ------------------------------------------------------------------------------------------------
# Path sets
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DataSet:
    name: str  # "train", "train_stress", "val", "eval<k>"
    split: str  # key stream (config.SPLITS)
    sub: int | None  # path-set index (eval)
    cond: str  # condition, or "random": one drawn per episode
    n_eps: int
    chunk: int  # episodes per block (a training block = one PPO iteration)
    # confirmation attempts only (docs/hrl-search.md): the ConfirmAuth that unlocks the stream
    auth: CF.ConfirmAuth | None = dataclasses.field(default=None, repr=False)

    @property
    def n_blocks(self) -> int:
        return self.n_eps // self.chunk

    def key(self):
        if self.split == CONFIRM_SPLIT:
            return CF.confirm_key(self.auth, self.sub)
        k = split_key(self.split)
        return k if self.sub is None else jax.random.fold_in(k, self.sub)

    def block(self, b: int):
        k = self.key()
        keys = jax.vmap(lambda e: jax.random.fold_in(k, e))(b * self.chunk + jnp.arange(self.chunk))
        if self.cond == "random":
            idx = jax.vmap(lambda kk: jax.random.randint(jax.random.fold_in(kk, 7), (), 0,
                                                         len(CONDITIONS)))(keys)
            sw = SW_TABLE[idx]
        else:
            sw = jnp.broadcast_to(jnp.asarray(SWITCHES[self.cond], jnp.float32), (self.chunk, 4))
        return keys, sw

    def with_cond(self, cond: str) -> "DataSet":
        return dataclasses.replace(self, cond=cond)


def train_pool(sc: Scale, n_updates: int, stress: bool = False) -> DataSet:
    return DataSet("train_stress" if stress else "train", "rl_train_stress" if stress else "rl_train",
                   None, "random" if stress else "base", n_updates * sc.n_envs, sc.n_envs)


def val_set(sc: Scale) -> DataSet:
    return DataSet("val", "validation", None, "base", sc.val_episodes, _chunk(sc.val_episodes, sc))


def eval_sets(sc: Scale, cond: str = "base") -> list[DataSet]:
    return [DataSet(f"eval{s}", "eval", s, cond, sc.eval_episodes, _chunk(sc.eval_episodes, sc))
            for s in range(sc.eval_sets)]


def confirm_sets(auth: CF.ConfirmAuth, seed: int, n_train: int, chunk_train: int, n_eval: int,
                 chunk_eval: int, cond: str = "base") -> tuple[DataSet, DataSet]:
    """The HRL search's confirmation data of one seed s (docs/hrl-search.md, section 5.1): its
    training pool (sub-stream 2s) and its evaluation set (2s + 1), named by seed so that results
    of different seeds never share a key."""
    seed = int(seed)
    for n, c in ((n_train, chunk_train), (n_eval, chunk_eval)):
        if c <= 0 or n % c:
            raise ValueError(f"{n} episodes are not a whole number of blocks of {c}")
    if seed not in auth.seeds:
        raise PermissionError(f"seed {seed} is not a seed of confirmation {auth.row_id}")
    tr = DataSet(f"confirm_train_s{seed}", CONFIRM_SPLIT, 2 * seed, "base", n_train, chunk_train,
                 auth=auth)
    ev = DataSet(f"confirm_eval_s{seed}", CONFIRM_SPLIT, 2 * seed + 1, cond, n_eval, chunk_eval,
                 auth=auth)
    return tr, ev


def _chunk(n: int, sc: Scale) -> int:
    for c in (50, 40, 32, 25, 20, 16, 10, 8, 5, 4, 2, 1):
        if c <= max(n, 1) and n % c == 0 and c <= sc.n_envs:
            return c
    return 1


# ------------------------------------------------------------------------------------------------
# ELTRA references and the cache
# ------------------------------------------------------------------------------------------------
class EltraRef(NamedTuple):
    name: str  # e.g. "h64T24_s0_vol"
    state: EltraState
    ecfg: EltraConfig


def eltra_name(h: int, T: int, seed: int = 0, inputs: str = "vol") -> str:
    return f"h{h}T{T}_s{seed}_{inputs}"


@functools.lru_cache(maxsize=None)
def _market_fn():
    return jax.jit(make_market, static_argnames=("rc", "need", "ecfg"))


def market(rc: RunCfg, pe, keys, sw, need: Need, eref: EltraRef | None = None,
           norm: Normalizer | None = None, skb=None) -> MarketEp:
    f = _market_fn()
    return f(keys, sw, rc=rc, params=pe, need=need, eltra=eref.state if eref else None,
             ecfg=eref.ecfg if eref else None, norm=norm, skb_override=skb)


def fingerprint(rc: RunCfg, pe, ds: DataSet, eref: EltraRef) -> str:
    """Hash of everything that determines a cache block: the encoder's weights and configuration,
    the environment parameters and run shape (preset, horizon, warm-up), the path set's key stream,
    condition and block size, and the campaign seed. A different input never reads a stale block."""
    import hashlib  # noqa: PLC0415
    from .config import XL_SEED  # noqa: PLC0415
    h = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves((eref.state, pe)):
        a = np.asarray(leaf)
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    from .config import SPLITS  # noqa: PLC0415
    h.update(repr((eref.ecfg, rc.preset, rc.horizon, rc.warmup, ds.split, SPLITS[ds.split], ds.sub,
                   ds.cond, ds.chunk, XL_SEED, str(jax.config.jax_default_prng_impl))).encode())
    if ds.split == CONFIRM_SPLIT:  # each attempt has its own paths (other sets: hash unchanged)
        h.update(repr(("confirm_attempt", ds.auth.attempt if ds.auth else None,
                       ds.auth.row_id if ds.auth else None,
                       CF.key_root(ds.auth.ledger) if ds.auth else None)).encode())
    return h.hexdigest()[:16]


def cache_dir(ctx: Ctx, rc: RunCfg, pe, ds: DataSet, eref: EltraRef) -> Path:
    """Computed at every use (no memo keyed on object identity, which can be reused)."""
    return ctx.cache / f"{ds.name}_{ds.cond}_{rc.preset}" / f"{eref.name}_{fingerprint(rc, pe, ds, eref)}"


def cache_file(ctx: Ctx, rc: RunCfg, pe, ds: DataSet, eref: EltraRef, b: int) -> Path:
    return cache_dir(ctx, rc, pe, ds, eref) / f"b{b:05d}.npy"


def ensure_cache(ctx: Ctx, rc: RunCfg, pe, ds: DataSet, eref: EltraRef, blocks=None) -> None:
    """Compute this shard's missing blocks of ELTRA outputs for (ds, preset, eref)."""
    blocks = range(ds.n_blocks) if blocks is None else blocks
    rc_b = dataclasses.replace(rc, n_envs=ds.chunk)
    d = cache_dir(ctx, rc, pe, ds, eref)
    todo = [b for b in blocks if ctx.mine(b) and not (d / f"b{b:05d}.npy").exists()]
    if not todo:
        return
    t0, n_win, t_first = time.perf_counter(), 0, 0.0
    for i, b in enumerate(todo):
        if i == 1:
            t_first = time.perf_counter() - t0
        keys, sw = ds.block(b)
        ep = market(rc_b, pe, keys, sw, Need(skb=True), eref)
        arr = np.asarray(ep.skb).astype(ctx.scale.cache_dtype)
        f = d / f"b{b:05d}.npy"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.parent / (f.stem + f".tmp{ctx.shard}.npy")
        np.save(tmp, arr)
        os.replace(tmp, f)
        n_win += arr.shape[0] * arr.shape[1] * arr.shape[2]
    wall = time.perf_counter() - t0
    per_block = n_win / len(todo)
    steady = (n_win - per_block) / max(wall - t_first, 1e-9) if len(todo) > 1 else float("nan")
    ctx.add_stat("eltra_cache", set=ds.name, cond=ds.cond, preset=rc.preset, eltra=eref.name,
                 blocks=len(todo), windows=n_win, wall_s=wall, windows_per_s=n_win / max(wall, 1e-9),
                 windows_per_s_after_first_block=steady)
    ctx.log(f"cache {ds.name}/{ds.cond}/{rc.preset}/{eref.name}: {len(todo)} blocks, "
            f"{n_win:,} windows in {wall:.1f}s (incl. compile)")


def wait_cache(ctx: Ctx, rc: RunCfg, pe, ds: DataSet, eref: EltraRef) -> None:
    d = cache_dir(ctx, rc, pe, ds, eref)
    files = [d / f"b{b:05d}.npy" for b in range(ds.n_blocks)]
    t0 = time.perf_counter()
    while not all(f.exists() for f in files):
        if time.perf_counter() - t0 > ctx.barrier_timeout_s:
            missing = [str(f) for f in files if not f.exists()][:3]
            raise TimeoutError(f"cache blocks missing after {ctx.barrier_timeout_s}s: {missing}")
        time.sleep(5)


def load_block(ctx: Ctx, rc: RunCfg, pe, ds: DataSet, b: int, need: Need, eref: EltraRef | None,
               norm: Normalizer | None) -> MarketEp:
    keys, sw = ds.block(b)
    rc_b = dataclasses.replace(rc, n_envs=ds.chunk)
    skb = None
    if need.skb:
        f = cache_file(ctx, rc, pe, ds, eref, b)
        if f.exists():
            arr = np.load(f)
            want = (ds.chunk, rc.horizon, len(np.asarray(pe.p0)), 8)
            if arr.shape != want:
                raise ValueError(f"cache block {f} has shape {arr.shape}, expected {want}")
            skb = jnp.asarray(arr)
        else:  # not cached: computed here (same numbers up to the cache's float16 rounding)
            ctx.log(f"  cache miss {f}: computing ELTRA outputs in place")
    return market(rc_b, pe, keys, sw, need, eref, norm, skb)


def need_of(spec: A.ArmSpec, rules: bool = False) -> Need:
    return Need(skb=spec.uses_eltra, feats=spec.needs_feats, rules=rules, filt=spec.skb == "filter")


# ------------------------------------------------------------------------------------------------
# Fit
# ------------------------------------------------------------------------------------------------
def checkpoint_updates(sc: Scale, n_updates: int) -> list[int]:
    return sorted({max(1, int(round(f * n_updates))) for f in sc.checkpoints})


def n_updates_for(ticks: int, rc: RunCfg) -> int:
    """PPO iterations closest to the tick budget (the actual budget is reported with each fit)."""
    return max(1, int(round(ticks / (rc.n_envs * rc.horizon))))


def fit(ctx: Ctx, label: str, spec: A.ArmSpec, rc: RunCfg, pe, backend, pool: DataSet,
        val: DataSet | None, seeds: list[int], lrs, eref: EltraRef | None, norm, n_updates: int,
        start_update: int = 0, init=None, ckpts=(), auth: CF.ConfirmAuth | None = None) -> dict:
    """Train `spec` for seeds (vmapped) on PPO iterations start_update .. start_update + n_updates
    - 1 of `pool` (block u = iteration u). init: (params, opt_states) stacked over seeds to
    continue a fit. Validation of every checkpoint (deterministic policies). Seeds of the HRL
    search's confirmation range are refused unless `auth` covers them, and a confirmation seed s
    trains alone on its own pool (xl.confirm.check_fit; build the sets with `confirm_sets`)."""
    CF.check_fit(seeds, pool, val, auth)
    S = len(seeds)
    n = backend.n
    pkeys = jnp.stack([jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 99), s)
                       for s in seeds])
    lr = jnp.asarray(lrs, jnp.float32).reshape(S)
    if init is None:
        params, opt = jax.jit(jax.vmap(A.make_init(spec, rc, n)))(pkeys, lr)
    else:
        params, opt = jax.tree_util.tree_map(jnp.asarray, init)
    need = need_of(spec)
    upd = jax.jit(jax.vmap(A.make_update(spec, backend, pe), in_axes=(0, 0, None, 0, None, 0)))
    ev = jax.jit(jax.vmap(A.make_eval(spec, backend, pe), in_axes=(0, None, None)))
    logs, curve, ckpt_params = [], [], {}
    wall, t_comp, ticks, t_mkt = 0.0, 0.0, 0, 0.0
    comp = None
    if eref is not None and need.skb:
        wait_cache(ctx, rc, pe, pool, eref)
    for i in range(n_updates):
        u = start_update + i
        ep, dtm = timed(load_block, ctx, rc, pe, pool, u, need, eref, norm)
        if i > 0 or n_updates == 1:
            t_mkt += dtm  # the first call compiles the market pass
        if comp is None:
            t0 = time.perf_counter()
            comp = upd.lower(params, opt, ep, pkeys, jnp.int32(u), lr).compile()
            t_comp = time.perf_counter() - t0
        (params, opt, lg), dtu = timed(comp, params, opt, ep, pkeys, jnp.int32(u), lr)
        wall += dtu
        ticks += rc.n_envs * rc.horizon * S
        logs.append(to_np(lg))
        done = i + 1 + start_update
        if done in ckpts and val is not None:
            res = evaluate_params(ctx, ev, params, seeds, rc, pe, [val], need, eref, norm)
            curve.append(dict(update=done, ticks=done * rc.n_envs * rc.horizon,
                              val={k: AN.unit_summary(v) for k, v in res.items()}))
            ckpt_params[done] = to_np(params)
            nr = [AN.unit_summary(v)["net_return"] for v in res.values()]
            ctx.log(f"  {label} {rc.preset}/{rc.mode} checkpoint {done}/{start_update + n_updates}: "
                    f"validation net return {np.mean(nr):+.4f}")
    rate = ticks / max(wall, 1e-9)
    mk_blocks = max(n_updates - 1, 1)
    finite = bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params)))
    if not finite:
        ctx.log(f"  {label} {rc.preset}/{rc.mode}: NON-FINITE PARAMETERS (diverged run, reported)")
    ctx.add_stat("fit", label=label, preset=rc.preset, mode=rc.mode, seeds=S, updates=n_updates,
                 n_envs=rc.n_envs, horizon=rc.horizon, ticks=ticks, wall_s=wall, compile_s=t_comp,
                 ticks_per_s=rate, market_s_per_block=t_mkt / mk_blocks,
                 eoa_assets=rc.eoa_assets, params={lv: A.n_params(jax.tree_util.tree_map(lambda a: a[0], params[lv]))
                                           for lv in params})
    ctx.log(f"fit {label} {rc.preset}/{rc.mode} seeds {seeds}: {ticks:,} ticks in {wall:.1f}s "
            f"({rate:,.0f}/s), compile {t_comp:.1f}s")
    return dict(label=label, arm=spec.name, preset=rc.preset, mode=rc.mode, seeds=seeds,
                params_finite=finite, ticks_per_seed=ticks // max(S, 1),
                lr=np.asarray(lr), eltra=eref.name if eref else None, params=to_np(params),
                opt=to_np(opt), logs=logs, curve=curve, checkpoints=ckpt_params,
                updates=(start_update, start_update + n_updates))


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
def evaluate_params(ctx: Ctx, ev, params, seeds, rc: RunCfg, pe, sets: list[DataSet], need: Need,
                    eref, norm, key=None) -> dict:
    """{(seed, set, cond): per-episode metrics} for stacked params [S] (deterministic policies)."""
    CF.check_eval(seeds, sets)
    key = jax.random.PRNGKey(4) if key is None else key
    out: dict = {}
    names = [(ds.name, ds.cond) for ds in sets]
    if len(set(names)) != len(names):
        raise ValueError(f"evaluation sets with the same (name, condition) would overwrite each "
                         f"other's results: {names}")
    for ds in sets:
        if eref is not None and need.skb:
            wait_cache(ctx, rc, pe, ds, eref)
        parts = {s: [] for s in seeds}
        for b in range(ds.n_blocks):
            ep = load_block(ctx, rc, pe, ds, b, need, eref, norm)
            hi = ev(params, ep, jax.random.fold_in(key, b))
            for i, s in enumerate(seeds):
                parts[s].append(AN.episode_metrics(jax.tree_util.tree_map(lambda a: a[i], hi),
                                                   float(pe.v0)))
        for s in seeds:
            out[(s, ds.name, ds.cond)] = {k: np.concatenate([p[k] for p in parts[s]])
                                          for k in parts[s][0]}
    return out


def evaluate_arm(ctx: Ctx, spec: A.ArmSpec, rc, pe, backend, params, seeds, sets, eref, norm) -> dict:
    ev = jax.jit(jax.vmap(A.make_eval(spec, backend, pe), in_axes=(0, None, None)))
    t0 = time.perf_counter()
    res = evaluate_params(ctx, ev, params, seeds, rc, pe, sets, need_of(spec), eref, norm)
    ctx.add_stat("eval", arm=spec.name, preset=rc.preset, mode=rc.mode, seeds=len(seeds),
                 sets=[f"{d.name}/{d.cond}" for d in sets], wall_s=time.perf_counter() - t0,
                 ticks=len(seeds) * sum(d.n_eps for d in sets) * rc.horizon)
    return res


def evaluate_baseline(ctx: Ctx, rule: str, rc, pe, backend, sets) -> dict:
    CF.check_eval_baseline(sets)
    names = [(ds.name, ds.cond) for ds in sets]
    if len(set(names)) != len(names):
        raise ValueError(f"evaluation sets with the same (name, condition): {names}")
    ev = jax.jit(BL.make_eval(rule, backend, pe))
    need = Need(rules=rule in BL.V1_RULES)
    out = {}
    for ds in sets:
        parts = []
        for b in range(ds.n_blocks):
            ep = load_block(ctx, rc, pe, ds, b, need, None, None)
            hi = ev(ep, jax.random.fold_in(jax.random.PRNGKey(98), b))
            parts.append(AN.episode_metrics(hi, float(pe.v0)))
        out[(0, ds.name, ds.cond)] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


def summarize(results: dict) -> dict:
    """{label: {(seed, set, cond): episodes}} -> {label: {cond: {(seed, set): summary}}}."""
    out: dict = {}
    for label, res in results.items():
        for (s, st, c), ep in res.items():
            out.setdefault(label, {}).setdefault(c, {})[(s, st)] = AN.unit_summary(ep)
    return out


def write_json(path: Path, obj) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        return str(o)
    path.write_text(json.dumps(obj, indent=1, default=conv))
