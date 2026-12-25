"""Starting pace of the execution study: its two calibrations and the rule that chooses between them
(docs/exec-study-protocol.md, section 4.3; plan, step 4). Untrained policies and fixed rules only.

    common  both arms carry offsets: untrained H and untrained F fill the same quantities in a directive's
            first hour, at a moderate pace, and no action head starts degenerate (first choice)
    match   the search's match (A3): H carries offsets, F none (fallback)

`checks/exec_pace_calibration.py` runs both and writes a record of each (`RECORDS`). The target and the
search were fixed before any run (docs/decisions/XL.md, 2026-12-25, step 4). The acceptance, the
non-degeneracy measure and the sizes are the search's (`xl/pace.py`, A3 and A5).

* `Lab` runs an arm in an environment on blocks of the pace streams and returns the first hours.
* `fit_common`, `scan_and_refine`: the searches, generators that yield the candidates to evaluate and are sent
  their fills (`drive`), so that several run at once and tests can use a toy arm.
* `verdict` judges a check from its fills. `check_record` refuses a record that is not a calibration of the
  study, or whose numbers do not agree with each other, and says why a sound one does not pass.
* `start_that_applies(records)`: item 3 of section 4.3. The only source of the study's start.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import campaign as C
from . import exec_arms as EA
from . import exec_env as X
from . import exec_streams as XS
from . import ledger as LG
from . import marms as MA
from . import mtask as T
from . import pace as PC
from .backend import SimBackend
from .market import Need, env_config, env_params, market_path, raw_features

PROTOCOL = "exec-pace-v1"
RECORDS = {"common": "experiments/xl/xl/exec_pace_common.json", "match": "experiments/xl/xl/exec_pace.json"}
CALIB, CHECK = "pace_calib", "pace_check"
INIT_SEEDS = {CALIB: tuple(range(2_800_000, 2_800_004)), CHECK: tuple(range(2_800_100, 2_800_104))}
CALIBRATED_IN = "positive"
ARMS = ("H", "F", "H-fixed")  # those that get offsets of their own
RULES = ("twap", "passive_first")  # the target is their midpoint
LEGS = ("mkt", "pas")
N_NORM = 64

# the common start's search
UPPER = tuple(0.5 * i for i in range(7))  # u: A5's range
START_THETA = (-4.0, -4.0, -5.0, -5.0)  # H's slices (market, passive), F (market, passive)
TARGET_TOL = 0.01  # the scale of the level's residual
FD, STEP_MIN, STEP_MAX, MAX_STEPS = 0.125, 1 / 64, 1.5, 20
DAMPING = (0.0, 0.01, 0.1, 1.0, 10.0)
ROOM = 0.5  # the largest load at which the smallest u is taken
# the fallback's and H-fixed's (checks/hrl_pace_calibration.py)
PS_STEP, PS_MIN = 0.25, 1 / 32
COARSE_H, COARSE_FIXED = tuple(range(0, 9)), tuple(range(-8, 9))


@dataclass(frozen=True)
class Sizes:
    preset: str = "m"
    horizon: int = T.EPISODE_HOURS
    episodes: int = PC.PRODUCTION["episodes"]
    nd_draws: int = PC.PRODUCTION["nd_replicates"]
    nd_episodes: int = PC.PRODUCTION["nd_episodes"]

    def __post_init__(self):
        if self.episodes % self.nd_episodes or self.nd_episodes % len(INIT_SEEDS[CALIB]):
            raise ValueError(f"{self}: whole blocks per initialisation")

    @property
    def block(self) -> int:  # episodes of a block, one initialisation each
        return self.nd_episodes // len(INIT_SEEDS[CALIB])

    @property
    def n_blocks(self) -> int:
        return self.episodes // self.block

    def nd_blocks(self) -> list[int]:
        """The first block of every initialisation."""
        return list(range(0, self.n_blocks, self.n_blocks // len(INIT_SEEDS[CALIB])))


PRODUCTION = Sizes()


# ------------------------------------------------------------------------------------------------
# Rollouts of untrained arms
# ------------------------------------------------------------------------------------------------
def heads(arm: MA.Arm) -> list[tuple[str, int | None]]:
    """The arm's action heads, as `pace.heads` names them, for the levels it learns."""
    return [h for lv in arm.levels() for h in ([(lv, None)] if lv.startswith("up") else [(lv, 0), (lv, 1)])]


def head_names(name: str) -> tuple[str, ...]:
    up, lo = "up0.share", ("market", "passive")
    return {"H": (f"H:{up}", *(f"H:lo.{x}" for x in lo)), "F": tuple(f"F:f.{x}" for x in lo),
            "H-fixed": (f"H-fixed:{up}",)}[name]


def as_offsets(name: str, theta) -> dict:
    """A search's vector as an arm's offsets."""
    t = [float(x) for x in theta]
    return {"H": lambda: {"up0": t[:1], "lo": t[1:]}, "F": lambda: {"f": t}, "H-fixed": lambda: {"up0": t}}[name]()


def normaliser(rc, pe, test: bool = False, n: int = N_NORM):
    """M1's feature standardisation on the first episodes of the study's `norm` stream (run_mandate's formula)."""
    from m1.features import FEATURE_LOOKBACK  # noqa: PLC0415
    from m1.market import Normalizer  # noqa: PLC0415
    keys = XS.ExecDataSet("norm", "norm", None, "norm", n, n, test=test).block(0)[0]
    f = jax.jit(jax.vmap(lambda k: raw_features(market_path(k, env_config(rc), pe, rc.n_bars())[0])[:, FEATURE_LOOKBACK:]))
    x = np.asarray(f(keys), np.float64)
    x = x.reshape(-1, x.shape[-1])
    mu, sd = x.mean(0), x.std(0)
    return Normalizer(jnp.asarray(mu, jnp.float32), jnp.asarray(np.where(sd > 1e-8, sd, 1.0), jnp.float32))


class Lab:
    """Untrained arms on the pace streams, block by block. One per process."""

    def __init__(self, sizes: Sizes = PRODUCTION, test: bool = False):
        self.sizes, self.test = sizes, test
        self.rc = T.task_rc(sizes.preset, n_envs=sizes.block, horizon=sizes.horizon)
        self.pe, self.be = T.task_params(env_params(self.rc), X.MAX_GROSS), SimBackend(self.rc)
        self.adv = np.asarray(self.pe.adv)
        self.norm = normaliser(self.rc, self.pe, test)
        self.episodes = functools.lru_cache(maxsize=None)(self._episodes)
        self.arm = functools.lru_cache(maxsize=None)(
            lambda name: EA.make_arm(name, self.be.n, EA.HORIZONS_H[1], EA.NO_OFFSETS))
        self.program = functools.lru_cache(maxsize=None)(self._program)

    def _episodes(self, stream: str, b: int):
        s = self.sizes
        ds = XS.ExecDataSet(stream, stream, None, "pace", s.episodes, s.block, test=self.test)
        return C.market(self.rc, self.pe, *ds.block(b), Need(feats=True), None, self.norm)

    def _program(self, name: str, env: str):
        """jit(policy key, offsets, {level: heads that keep their noise}, episodes, noise keys) -> first hours."""
        if name in RULES:
            return jax.jit(jax.vmap(lambda e: self._first(X.run_reference(name, X.ENVS[env], e, self.be, self.pe))))
        arm, H, L = self.arm(name), self.rc.horizon, self.be.L
        run = EA.runner(X.ENVS[env], arm)

        def one(params, e, k):
            out, ah, _ = run(arm.policy(params, H, L, False), e, k, self.be, self.pe, MA.market_inputs(e, arm.cfg))
            d = self._first(out)
            if name != "F":  # the share H's upper level hands down in the first hour, per asset
                d["share"] = jax.nn.sigmoid(ah[0][1])[::24]
            return d

        def f(key, off, keep, ep, noise):
            p = arm._replace(offsets=off).init(jax.random.fold_in(key, 0))  # as marms.make_init
            p = {lv: dict(q, log_std=jnp.where(keep[lv], q["log_std"], PC.LOG_STD_OFF)) for lv, q in p.items()}
            return jax.vmap(one, (None, 0, 0))(p, ep, noise)
        return jax.jit(f)

    @staticmethod
    def _first(out) -> dict:
        return dict(PC.first_hour(out), failed=out.bad | out.px_bad | out.gross_bound)

    def run(self, name: str, env: str, stream: str, b: int, offsets: dict | None = None, head=None,
            draw: int = 0) -> dict:
        """First hours [E, K, N] of block b. `head`: the only one that keeps its exploration noise (None: all
        keep it). `draw`: the replicate of the noise."""
        ep = self.episodes(stream, b)
        if name in RULES:
            return jax.tree_util.tree_map(np.asarray, self.program(name, env)(ep))
        s, arm, seeds = self.sizes, self.arm(name), INIT_SEEDS[stream]
        seed, i = seeds[b * len(seeds) // s.n_blocks], b % (s.n_blocks // len(seeds))
        key = XS.stream_key("policy", (seed, name), "pace", test=self.test)
        k = jax.random.fold_in(jax.random.fold_in(key, 1), draw)  # apart from the initialisation's fold 0
        noise = jax.vmap(lambda e: jax.random.fold_in(k, e))(i * s.block + jnp.arange(s.block))
        keep = {lv: np.array([head is None or head == (lv, None if lv.startswith("up") else a)
                              for a in range(self.be.n if lv.startswith("up") else 2)]) for lv in arm.levels()}
        off = {lv: jnp.asarray(o, jnp.float32) for lv, o in (offsets or EA.NO_OFFSETS[name]).items()}
        return jax.tree_util.tree_map(np.asarray, self.program(name, env)(key, off, keep, ep, noise))


# ------------------------------------------------------------------------------------------------
# Measures
# ------------------------------------------------------------------------------------------------
def join(blocks: list[dict]) -> dict:
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def total(cells: dict) -> dict:
    """Cells with the two legs added up (as `mkt`; `pas` 0): H-fixed's acceptance."""
    return {c: dict(w=v["w"], mkt=v["mkt"] + v["pas"], pas=0.0) for c, v in cells.items()}


def ratio(g: dict) -> float:
    """The largest gap of `pace.gap` over its tolerance: `pace.accepted(g)` is ratio(g) <= 1."""
    return max(abs(g["all_mkt"]) / PC.ACCEPT_POOLED, abs(g["all_pas"]) / PC.ACCEPT_POOLED,
               g["max_abs_mkt"] / PC.ACCEPT_CELL, g["max_abs_pas"] / PC.ACCEPT_CELL)


def load(gap_ratio: float, spreads: dict) -> float:
    """At most 1 exactly when the acceptance and the non-degeneracy condition hold."""
    return max(gap_ratio, max(PC.ND_THRESHOLD / max(x, 1e-9) for x in spreads.values()))


def midpoint(rules: dict) -> dict:
    """The moderate pace: leg by leg, half-way between TWAP's and passive-first's pooled first-hour fills."""
    return {k: 0.5 * (rules["twap"][k] + rules["passive_first"][k]) for k in LEGS}


# ------------------------------------------------------------------------------------------------
# Searches: generators that yield [(arm, theta)] and are sent their cells
# ------------------------------------------------------------------------------------------------
def drive(searches: list, evaluate) -> list:
    """Run searches side by side; evaluate([(arm, theta)]) -> [cells]. Their return values, in order."""
    out: list = [None] * len(searches)
    want = {i: next(g) for i, g in enumerate(searches)}
    while want:
        res = iter(evaluate([r for w in want.values() for r in w]))
        nxt = {}
        for i, w in want.items():
            try:
                nxt[i] = searches[i].send([next(res) for _ in w])
            except StopIteration as e:
                out[i] = e.value
        want = nxt
    return out


def residuals(ch: dict, cf: dict, target: dict) -> np.ndarray:
    """Every gap in units of its tolerance, and the level against the target."""
    names = [c for c in cf if c != "all"]
    r = [(ch[c][k] - cf[c][k]) / PC.ACCEPT_CELL for c in names for k in LEGS]
    r += [(ch["all"][k] - cf["all"][k]) / PC.ACCEPT_POOLED for k in LEGS]
    return np.array(r + [(0.5 * (ch["all"][k] + cf["all"][k]) - target[k]) / TARGET_TOL for k in LEGS])


def fit_common(u: float, target: dict):
    """The four other offsets at an upper offset u, jointly for both arms. Returns (theta of H, theta of F,
    H's cells, F's cells, steps taken)."""
    def ask(t):
        return [("H", (u, t[0], t[1])), ("F", (t[2], t[3]))]
    th = np.array(START_THETA)
    ch, cf = yield ask(th)
    r = residuals(ch, cf, target)
    n = 0
    while n < MAX_STEPS:
        d = np.where(th + FD > MA.PACE_BOUND, -FD, FD)
        moved = th + np.diag(d)
        res = yield [ask(moved[i])[i // 2] for i in range(4)]
        J = np.stack([(residuals(*((c, cf) if i < 2 else (ch, c)), target) - r) / d[i]
                      for i, c in enumerate(res)], 1)
        A, g = J.T @ J, J.T @ r
        D = np.diag(np.maximum(np.diag(A), 1e-9))
        cand = [np.clip(th + np.clip(-np.linalg.lstsq(A + m * D, g, rcond=None)[0], -STEP_MAX, STEP_MAX),
                        -MA.PACE_BOUND, MA.PACE_BOUND) for m in DAMPING]
        res = yield [q for t in cand for q in ask(t)]
        new = [residuals(res[2 * i], res[2 * i + 1], target) for i in range(len(cand))]
        j = int(np.argmin([x @ x for x in new]))
        if not new[j] @ new[j] < r @ r:
            break
        size = np.abs(cand[j] - th).max()
        th, r, ch, cf, n = cand[j], new[j], res[2 * j], res[2 * j + 1], n + 1
        if size < STEP_MIN:
            break
    return (u, *map(float, th[:2])), tuple(map(float, th[2:])), ch, cf, n


def choose(loads: dict[float, float]) -> float:
    """The smallest u whose load leaves ROOM; if none does, the one with the smallest load."""
    ok = [u for u, x in loads.items() if x <= ROOM]
    return min(ok) if ok else min(loads, key=lambda u: (loads[u], u))


def scan_and_refine(name: str, coarse, dims: int, objective):
    """A3's search: a scan of the upper offset with the others at 0, then a pattern search on all.
    Returns (theta, objective, candidates evaluated)."""
    cand = [np.array([float(b)] + [0.0] * (dims - 1)) for b in coarse]
    objs = [objective(c) for c in (yield [(name, tuple(t)) for t in cand])]
    i = int(np.argmin(objs))
    th, best, n, step = cand[i], objs[i], len(cand), PS_STEP
    while step >= PS_MIN:
        cand = [t for d in range(dims) for s in (1, -1) if abs((t := th + s * step * np.eye(dims)[d])[d]) <= MA.PACE_BOUND]
        objs = [objective(c) for c in (yield [(name, tuple(t)) for t in cand])]
        n += len(cand)
        j = int(np.argmin(objs))
        if objs[j] < best:
            th, best = cand[j], objs[j]
        else:
            step /= 2
    return tuple(map(float, th)), float(best), n


# ------------------------------------------------------------------------------------------------
# Records
# ------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _key() -> str:
    return json.dumps(MA.pace_key(EA.study_cfg("H", EA.HORIZONS_H[1]), 20))


def setup() -> dict:
    """What a calibration of the study was made with. A record made with anything else is refused."""
    return json.loads(json.dumps(dict(
        protocol=PROTOCOL, arms=json.loads(_key()), preset=PRODUCTION.preset,
        root=XS.ExecDataSet(CALIB, CALIB, None, "pace", 1, 1).ident()["root"],
        episode_h=PRODUCTION.horizon, max_gross=X.MAX_GROSS, normaliser_episodes=N_NORM, policies="stochastic",
        calibration=dict(stream=CALIB, environment=CALIBRATED_IN, episodes=PRODUCTION.episodes, init_seeds=INIT_SEEDS[CALIB]),
        check=dict(stream=CHECK, environments=list(X.ENVS), episodes=PRODUCTION.episodes, init_seeds=INIT_SEEDS[CHECK]),
        acceptance=dict(pooled=PC.ACCEPT_POOLED, cell=PC.ACCEPT_CELL),
        nondegeneracy=dict(threshold=PC.ND_THRESHOLD, draws=PRODUCTION.nd_draws, episodes=PRODUCTION.nd_episodes,
                           quantiles=PC.ND_QUANTILES))))


def digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verdict(check: dict) -> dict:
    """Per environment, from a check's fills and spreads: H against F (every leg), H-fixed against F (sum of
    the legs), the non-degeneracy of every head, failed episodes."""
    out = {}
    for env, c in check.items():
        cf, nd = c["cells"]["F"], c["spread"]
        g, gx = PC.gap(c["cells"]["H"], cf), PC.gap(total(c["cells"]["H-fixed"]), total(cf))
        clean = {a: c["failed_episodes"][a] == 0 for a in ARMS}
        low = {a: min(nd[h] for h in head_names(a)) for a in ARMS}
        out[env] = dict(
            pooled={k: g[f"all_{k}"] for k in LEGS}, largest_cell={k: g[f"max_abs_{k}"] for k in LEGS},
            accepted=PC.accepted(g) and clean["H"] and clean["F"],
            nondegenerate=min(low["H"], low["F"]) >= PC.ND_THRESHOLD,
            h_fixed=dict(pooled=gx["all_mkt"], largest_cell=gx["max_abs_mkt"],
                         accepted=PC.accepted(gx) and clean["H-fixed"] and clean["F"],
                         nondegenerate=low["H-fixed"] >= PC.ND_THRESHOLD))
    return out


def outcome(kind: str, v: dict) -> tuple[bool, bool]:
    """(the start passes, H-fixed's offset passes), in every environment. The match's non-degeneracy is no
    condition for the match."""
    ok = all(e["accepted"] and (kind == "match" or e["nondegenerate"]) for e in v.values())
    return ok, all(e["h_fixed"]["accepted"] and e["h_fixed"]["nondegenerate"] for e in v.values())


def seal(kind: str, offsets: dict, check: dict, search: dict, target: dict | None) -> dict:
    """The record of a calibration (`offsets`: the calibrated ones of ARMS) and its check."""
    v = verdict(check)
    ok, ok_fixed = outcome(kind, v)
    start = dict(offsets) if ok_fixed else dict(offsets, **{"H-fixed": EA.NO_OFFSETS["H-fixed"]})
    r = json.loads(json.dumps(dict(
        kind=kind, setup=setup(), target=target, search=search, offsets=offsets, check=check, verdict=v, passed=ok,
        h_fixed_passed=ok_fixed, start=start), allow_nan=False))
    return dict(r, sha256=digest(r))


def _numbers(x) -> bool:
    if isinstance(x, dict):
        return all(_numbers(v) for v in x.values())
    return PC._num(x)


def _refuse(kind: str, r: dict) -> str | None:
    """Why r is not a sound record of this kind; None if it is one."""
    keys = {"kind", "setup", "target", "search", "offsets", "check", "verdict", "passed", "h_fixed_passed", "start", "sha256"}
    if not isinstance(r, dict) or set(r) != keys:
        return "missing or unknown fields"
    if r["sha256"] != digest(r):
        return "its content is not the one it was written with"
    if r["kind"] != kind:
        return f"it is a record of {r['kind']!r}"
    want = setup()
    if r["setup"] != want:
        return f"made with another setup: {[k for k in want if r['setup'].get(k) != want[k]] or 'extra fields'}"
    if set(r["check"]) != set(X.ENVS):
        return f"checked in {sorted(r['check'])}, not in the three environments"
    for env, c in r["check"].items():
        if set(c["cells"]) != set(ARMS) or set(c["failed_episodes"]) != set(ARMS) or not _numbers(c["failed_episodes"]) \
                or set(c["spread"]) != {h for a in ARMS for h in head_names(a)} or not _numbers(c["spread"]):
            return f"{env}: an arm or a head is missing"
        for a, cells in c["cells"].items():
            if set(cells) != {*PC.CELL_NAMES, "all"} or not _numbers(cells):
                return f"{env}, {a}: a cell is missing or not finite"
            w = [cells[x]["w"] for x in PC.CELL_NAMES]
            if min(w) <= 0 or abs(sum(w) - 1) > 1e-9 or cells["all"]["w"] != 1:
                return f"{env}, {a}: the cells' weights are not shares of the orders"
            if any(cells[x]["w"] != c["cells"]["F"][x]["w"] for x in cells):
                return f"{env}: {a} and F were not checked on the same orders"
            if any(abs(sum(cells[x]["w"] * cells[x][k] for x in PC.CELL_NAMES) - cells["all"][k]) > 1e-9 for k in LEGS):
                return f"{env}, {a}: the cells do not add up to the pooled fills"
    off = r["offsets"]
    try:
        EA.offsets("H", off)
    except (ValueError, TypeError, AttributeError, KeyError):
        return "malformed offsets"
    if kind == "match" and off["F"] != EA.NO_OFFSETS["F"]:
        return "F carries offsets in the search's match"
    if kind == "common":
        t, tried = r["target"], r["search"]["tried"]
        if {k: t[k] for k in LEGS} != midpoint(t["rules"]):
            return "the target is not the midpoint of the two rules"
        for x in tried:
            EA.offsets("H", dict(x["offsets"], **{"H-fixed": off["H-fixed"]}))  # malformed: ValueError
            if x["offsets"]["H"]["up0"] != [x["u"]] or set(x["spread"]) != {*head_names("H"), *head_names("F")} \
                    or not _numbers(x["spread"]) or not PC._num(x["gap_ratio"]) or x["gap_ratio"] < 0:
                return f"the search's candidate {x['u']} is incomplete or not at its upper offset"
        if [x["u"] for x in tried] != list(UPPER) or any(x["load"] != load(x["gap_ratio"], x["spread"]) for x in tried):
            return "the search's candidates or their loads are not the procedure's"
        best = tried[UPPER.index(choose({x["u"]: x["load"] for x in tried}))]
        if best["offsets"] != {a: off[a] for a in ("H", "F")}:
            return "the offsets are not the search's choice"
    again = seal(kind, off, r["check"], r["search"], r["target"])
    bad = [k for k in ("verdict", "passed", "h_fixed_passed", "start") if r[k] != again[k]]
    return f"{bad} do not follow from its numbers" if bad else None


def check_record(kind: str, r: dict) -> list[str]:
    """Why this calibration does not pass (empty: it passes). ValueError if it is not a sound record: one that
    fails honestly leads to the fallback, one that was changed leads nowhere."""
    try:
        why = _refuse(kind, r)
    except (KeyError, TypeError, AttributeError, ValueError, IndexError) as e:
        why = f"malformed: {e!r}"
    if why:
        raise ValueError(f"the record {kind!r} is refused: {why}")
    out = []
    for env, v in r["verdict"].items():
        if not v["accepted"]:
            out.append(f"{env}: H and F do not start at the same pace")
        if kind == "common" and not v["nondegenerate"]:
            out.append(f"{env}: an action head starts degenerate")
    return out


def start_that_applies(records: dict) -> dict:
    """Section 4.3, item 3, from the two records {"common": ..., "match": ...} and nothing else:
    {applies: "common", "match" or None, start: the offsets for `exec_arms.make_arm` or None, why: {kind: the
    reasons a calibration does not pass}}. None: no fit may start, and the author decides."""
    if set(records) != set(RECORDS):
        raise ValueError(f"both records are needed, {tuple(RECORDS)}: {sorted(records)}")
    why = {k: check_record(k, records[k]) for k in RECORDS}
    applies = next((k for k in RECORDS if not why[k]), None)
    return dict(applies=applies, start=records[applies]["start"] if applies else None, why=why)


def read_records() -> tuple[dict, dict]:
    """(the committed records, {repository path: sha256 of the file})."""
    raw = {k: (LG.REPO / p).read_bytes() for k, p in RECORDS.items()}
    return {k: json.loads(b) for k, b in raw.items()}, {RECORDS[k]: hashlib.sha256(b).hexdigest() for k, b in raw.items()}


def freeze_start() -> dict:
    """The field `start` of freeze.json (`exec_freeze.build`)."""
    records, files = read_records()
    s = start_that_applies(records)
    if s["applies"] is None:
        raise ValueError(f"neither calibration passes, no fit may start: {s['why']}")
    return dict(applies=s["applies"], records=files)


def start_of(freeze_field: dict) -> dict:
    """The offsets that a freeze's field `start` stands for; refused unless the committed records are those it
    names and the rule gives what it says."""
    if freeze_field != freeze_start():
        raise ValueError("the freeze's start is not the one the committed calibrations give")
    return start_that_applies(read_records()[0])["start"]


__all__ = ["RECORDS", "INIT_SEEDS", "Sizes", "PRODUCTION", "Lab", "heads", "head_names", "as_offsets", "normaliser",
           "join", "total", "ratio", "load", "midpoint", "drive", "residuals", "fit_common", "choose", "scan_and_refine",
           "setup", "digest", "verdict", "outcome", "seal", "check_record", "start_that_applies", "read_records",
           "freeze_start", "start_of"]
