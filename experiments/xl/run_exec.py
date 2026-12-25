#!/usr/bin/env python
"""Execution study: rates, tuning and selection (docs/exec-study-protocol.md, sections 3 to 6; plan, step 6).

    run_exec.py --stage draft  --plan <plan.json> --out <freeze-draft.json>
        # a draft freeze, for bench and smoke runs only
    run_exec.py --stage bench  --freeze <draft> --usd-per-gpu-hour P --reservation <E0's row> --out <dir>
        # rates.json for tools/exec_budget.py, bench.json. Untrained arms on the smoke stream, test root
    run_exec.py --stage tune   --job {E1a,E2,E1b} --plan <plan.json> --reservation <row> --out <dir>
        # the job's fits, 18 per arm, each evaluated once, on the validation set, at its final checkpoint
    run_exec.py --stage status --reservation <row> --out <dir>
        # the outcome to close a run with, also after a kill: {"job": ..., "fits_done": n}
    run_exec.py --stage select --runs <dir> [<dir> ...] [--out selection.json]
        # section 4.2 on the runs' records; after E1a alone it also makes the futility check

Every constant is the freeze's (`--freeze`, by default results/exec-study/freeze.json). A draft is accepted with
`--smoke` and by bench, whose keys come from the test root. `--smoke` cuts the freeze to `smoke_freeze`'s size.

On a pod: one process per GPU with SHARD, NSHARDS, one fresh LAUNCH_ID for all of them and one --out
(tools/run_shards.sh). Shard 0 splits the fits that are left. A killed run is resumed in the same --out,
under a new LAUNCH_ID, with `--dead-launch <the old one>`: finished fits are kept, a fit under way goes on from its
checkpoint, with the same numbers. The same --out needs the same code, freeze and kind of GPU (the manifest).

What a run may say: `tune` prints labels, progress and speed. No shortfall, no failure flag and no comparison is
printed or written to a small file; they are in raw/. `select` writes them to selection.json and prints none.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime as dt
import functools
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import run_mandate as R  # noqa: E402
from xl import campaign as C  # noqa: E402
from xl import exec_analysis as EA  # noqa: E402
from xl import exec_arms as AR  # noqa: E402
from xl import exec_env as X  # noqa: E402
from xl import exec_freeze as XF  # noqa: E402
from xl import exec_ledger as EL  # noqa: E402
from xl import exec_pace as XP  # noqa: E402
from xl import exec_streams as XS  # noqa: E402
from xl import ledger as LG  # noqa: E402
from xl import mandate as M  # noqa: E402
from xl import marms as MA  # noqa: E402
from xl import mtask as T  # noqa: E402
from xl.backend import SimBackend  # noqa: E402
from xl.config import PPOConfig  # noqa: E402
from xl.market import Need, env_params  # noqa: E402

SCHEMA = 1
NOTE = "SMOKE RUN: NOT A RESULT"
CKPT_PARTS = 10  # a fit saves its state about this many times
RULES = {**{short: rule for rule, (short, *_) in X.SIGNAL_RULES.items()},  # the freeze's names -> exec_env's
         "passive_first": "passive_first", "twap": "twap", "immediate": "immediate"}


# ------------------------------------------------------------------------------------------------
# The freeze and the jobs
# ------------------------------------------------------------------------------------------------
def draft_freeze(plan: dict) -> dict:
    """A draft for the protocol and the code as they are, with the calibrated start and this budget plan."""
    return XF.build(XP.freeze_start(), {k: plan[k] for k in ("sha256", "usd_per_fit", "cuts_made")})


def smoke_freeze(fr: dict) -> dict:
    """A checked freeze cut to smoke scale: two grid points, one smoke seed, two updates of four episodes."""
    fr = copy.deepcopy(fr)
    fr["fit"].update(updates=2, episodes_per_update=4, simulated_h=2 * 4 * fr["fit"]["episode_h"], epochs=1,
                     minibatches=2, normaliser_episodes=4)
    fr["evaluation"].update(validation_episodes=4)
    fr["tuning"].update(learning_rates=fr["tuning"]["learning_rates"][:2],
                        horizons_h=dict(list(fr["tuning"]["horizons_h"].items())[:1]))
    fr["seeds"].update(tune=[XS.SMOKE_SEED_LO])
    return fr


def load_freeze(path: Path | str, smoke: bool = False) -> dict:
    """Every constant of the study, checked against the protocol, the code and `exec_freeze`. A draft is accepted
    for a smoke run only, and then what is returned has smoke scale."""
    fr = XF.load(path, test=smoke)
    return smoke_freeze(fr) if smoke else fr


def tuning_jobs(fr: dict) -> list[str]:
    """The tuning jobs, in the protocol's order."""
    b = fr["budget"]
    return [j for j in b["order"][:b["order"].index("opening")] if "env" in b["jobs"].get(j, {})]


def futility_job(fr: dict) -> str:
    """The job right after which the futility check is made (E1a)."""
    o = fr["budget"]["order"]
    return o[o.index("futility_check") - 1]


def job_fits(fr: dict, job: str) -> list[dict]:
    """The fits of a tuning job, as `exec_ledger.Job.fits` lists them."""
    if job not in tuning_jobs(fr):
        raise SystemExit(f"--job must be one of {tuning_jobs(fr)}: {job!r}")
    j, tu = fr["budget"]["jobs"][job], fr["tuning"]
    return [dict(env=j["env"], arm=a, seed=s, learning_rate=lr, horizon=h) for s in fr["seeds"]["tune"]
            for a in j["arms"] for lr in tu["learning_rates"] for h in tu["horizons_h"]]


def label_of(f: dict) -> str:
    return f"{f['env']}_{f['arm']}_lr{f['learning_rate']:g}_T{f['horizon']}_s{f['seed']}"


# ------------------------------------------------------------------------------------------------
# One environment of the study: paths, arms, programs
# ------------------------------------------------------------------------------------------------
class World:
    """The market, the study's arms and the path sets of one environment. A fit's pool, policy key and evaluation
    set are looked up here by its own seed and nowhere else."""

    def __init__(self, fr: dict, env: str, smoke: bool):
        self.fr, self.env, self.smoke = fr, X.ENVS[env], smoke
        self.purpose = "smoke" if smoke else "tune"
        f, e = fr["fit"], fr["environments"]
        if (self.env.kappa, self.env.sigma, X.PERIOD, X.MAX_GROSS) != (
                e[env]["kappa_bp"], e["signal_noise_sd"], e["period_h"], e["max_gross"]) \
                or MA.UPPER_HORIZON_H != fr["tuning"]["upper_horizon_h"]:
            raise SystemExit("the freeze's environment or upper horizon is not the code's")
        self.ppo = PPOConfig(gamma=f["gamma_per_hour"], epochs=f["epochs"], minibatches=f["minibatches"])
        self.n_updates, self.n_envs = f["updates"], f["episodes_per_update"]
        self.rc = T.task_rc(n_envs=self.n_envs, horizon=f["episode_h"], ppo=self.ppo)
        self.pe, self.be = T.task_params(env_params(self.rc), e["max_gross"]), SimBackend(self.rc)
        self.start = XP.start_of(fr["start"])
        self.norm = XP.normaliser(self.rc, self.pe, smoke, f["normaliser_episodes"])
        self.arm = functools.lru_cache(maxsize=None)(self._arm)
        self.update = functools.lru_cache(maxsize=None)(
            lambda name, h: jax.jit(AR.make_update(self.arm(name, h), self.env, self.be, self.pe)))
        self.eval_fn = functools.lru_cache(maxsize=None)(self._eval_fn)
        self._tape = jax.jit(jax.vmap(self._tape_of))

    # paths and keys
    def pool(self, seed: int) -> XS.ExecDataSet:
        n = self.n_updates * self.n_envs
        return XS.ExecDataSet(f"pool_s{seed}", "smoke" if self.smoke else "tune_train", seed, self.purpose, n,
                              self.n_envs, test=self.smoke)

    def evaluation_set(self) -> XS.ExecDataSet:
        n = self.fr["evaluation"]["validation_episodes"]
        stream, sub = ("smoke", 0) if self.smoke else ("validation", None)
        return XS.ExecDataSet("validation", stream, sub, self.purpose, n, min(n, self.n_envs), test=self.smoke)

    def policy_key(self, seed: int, arm: str):
        return XS.stream_key("policy", (seed, arm), self.purpose, test=self.smoke)

    def block(self, ds: XS.ExecDataSet, b: int):
        return C.load_block(None, self.rc, self.pe, ds, b, Need(feats=True), None, self.norm)

    # arms
    def _arm(self, name: str, horizon: str) -> MA.Arm:
        arm = AR.make_arm(name, self.be.n, self.fr["tuning"]["horizons_h"][horizon], self.start, n_envs=self.n_envs,
                          fit_hours=self.fr["fit"]["simulated_h"], ppo=self.ppo)
        n = MA.count(arm.init)
        if n != self.fr["arms"]["parameters"][name]:
            raise SystemExit(f"{name} has {n} parameters, the freeze {self.fr['arms']['parameters'][name]}")
        return arm

    def _eval_fn(self, name: str):
        """One program per arm: the horizon is not in the policy. evaluate(params, episodes)."""
        fn = jax.jit(AR.make_eval(self.arm(name, next(iter(self.fr["tuning"]["horizons_h"]))), self.env, self.be, self.pe))
        return lambda params, ep: fn(params, ep, jax.random.PRNGKey(0))  # deterministic: the key is not used

    def reference_fn(self, rule: str):
        return jax.jit(jax.vmap(lambda ep: X.run_reference(RULES[rule], self.env, ep, self.be, self.pe)))

    # the tape
    def _tape_of(self, ep):
        """(q [K, N], B [K, N], y [H]) of an episode: what `mtask.run_episode` issues, without an executor."""
        key = M.directive_key_sim(ep.key)

        def issue(ref, k):
            u, hi, lo = ref
            px = ep.close[k * M.DIRECTIVE_EVERY_H]
            w = M.draw_directive(key, k, ep.elig[k * M.DIRECTIVE_EVERY_H] > 0)[0]
            q = M.parent_units(w, hi + (jnp.sum(u * px) + lo), px, u)
            hi, lo = T._two_sum(hi, lo, -jnp.sum(q * px))
            return (u + q, hi, lo), (q, px)
        n = self.be.n
        ref0 = (jnp.zeros(n, jnp.float32), jnp.asarray(self.pe.v0, jnp.float32), jnp.float32(0.0))
        q, B = jax.lax.scan(issue, ref0, jnp.arange(T.n_directives(self.rc.horizon)))[1]
        return q, B, X.observe(self.env, ep.key, self.rc.horizon).y

    def tape(self, ep, chain: dict | None = None) -> dict:
        """{blocks, q, B, y}: digests of the blocks so far, each chained to the one before (so a resumed fit goes
        on from its checkpoint's)."""
        chain = chain or dict(blocks=0, q="", B="", y="")
        new = dict(blocks=chain["blocks"] + 1)
        for k, x in zip("qBy", self._tape(ep)):
            new[k] = hashlib.sha256(chain[k].encode() + np.asarray(x).tobytes()).hexdigest()
        return new


# ------------------------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------------------------
def put_json(path: Path, obj) -> None:
    """Strict JSON, all or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def claim_tape(raw: Path, name: str, digest: dict) -> None:
    """The first process to know a set's tape digest records it; any other must have the same one."""
    f, tmp = raw / f"tape_{name}.json", raw / f".tape_{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(digest))
    try:
        os.link(tmp, f)
    except FileExistsError:
        if (old := json.loads(f.read_text())) != digest:
            raise SystemExit(f"{f}: orders, prices or signals differ from those recorded for this set "
                             f"({sorted(k for k in digest if old.get(k) != digest[k])}): the arms are not on one "
                             "tape") from None
    finally:
        tmp.unlink()


# ------------------------------------------------------------------------------------------------
# Evaluation and its checks
# ------------------------------------------------------------------------------------------------
def evaluate(w: World, fn, ds: XS.ExecDataSet) -> dict:
    """`run_mandate.evaluate`'s record of one executor `fn(episodes) -> EpOut [E]` on a set of the study."""
    parts, eps, keys = [], {k: [] for k in R.EP_FIELDS}, []
    for b in range(ds.n_blocks):
        ep = w.block(ds, b)
        out = fn(ep)
        keys.append(np.asarray(ep.key))
        parts.append(R._parents_np(out))
        for k in R.EP_FIELDS:
            eps[k].append(np.asarray(getattr(out, k)))
    e = {k: np.concatenate(v) for k, v in eps.items()}
    return dict(parents=R._concat(parts), keys=np.concatenate(keys), episodes=int(e["bad"].shape[0]),
                v0=float(w.pe.v0), bad=int(e["bad"].sum()), gross_bound=int(e["gross_bound"].sum()),
                px_bad=int(e["px_bad"].sum()), gross_legs=float(e["gross_legs"].sum()), episode=e)


def is_bp(x: dict) -> float:
    return T.pooled_is(T.parents_np(x["parents"]))


def finite(x: dict) -> bool:
    """No non-finite action, value or shortfall in an evaluation."""
    return x["bad"] == 0 and math.isfinite(is_bp(x))


def check_eval(w: World, x: dict, keys: np.ndarray, what: str) -> list[str]:
    """`run_mandate.check_result` for the study: every accounting check stays, but an episode with a non-positive
    price or a binding gross cap is counted and kept (protocol, section 6), where the search refuses it."""
    e = x["episode"]
    out = [f"{what}: {k} is {x[k]}, its episodes say {int(e[k].sum())}" for k in ("gross_bound", "px_bad")
           if x[k] != int(e[k].sum())]
    if not np.array_equal(e["gross_bound"], (e["gross_legs"] > 0) | e["settle_cap"]) \
            or x["gross_legs"] != float(e["gross_legs"].sum()):
        out.append(f"{what}: its gross flags and scaled-leg counts disagree")
    flags = {k: np.zeros_like(e[k]) for k in ("gross_bound", "px_bad", "settle_cap", "gross_legs")}
    px = x["parents"]["min_px"]
    px = np.where(e["px_bad"][:, None, None] & (px <= 0), np.ones_like(px), px)
    y = dict(x, gross_bound=0, px_bad=0, gross_legs=0.0, episode=dict(e, **flags), parents=dict(x["parents"], min_px=px))
    return out + R.check_result(y, keys, T.n_directives(w.rc.horizon), w.be.n, w.be.L, what, v0=float(w.pe.v0),
                                surcharge=w.env.control)


# ------------------------------------------------------------------------------------------------
# A fit
# ------------------------------------------------------------------------------------------------
def fit_ident(w: World, f: dict, manifest: str) -> dict:
    """What a fit's files must match to be used."""
    return dict(f, manifest=manifest, horizon_h=w.fr["tuning"]["horizons_h"][f["horizon"]], updates=w.n_updates,
                pool=w.pool(f["seed"]).ident(), evaluation=w.evaluation_set().ident())


def fit(w: World, ctx: C.Ctx, f: dict, manifest: str, launch: dict) -> None:
    """One fit: PPO on the seed's own pool, each episode once, then the final checkpoint on the evaluation set.
    Writes raw/fit_<label>.pkl; all of it but `meta` is the same whether or not the fit was interrupted.

    A divergence (a non-finite loss, parameter, optimizer state or action, or an episode without a finite
    shortfall) ends the fit: what follows could not change its outcome. Its causes, the simulator's flags
    (episodes counted and kept) and the restarts (`meta`) are three separate fields."""
    raw, label, ident = ctx.out / "raw", label_of(f), fit_ident(w, f, manifest)
    path, ck = raw / f"fit_{label}.pkl", raw / f"ckpt_{label}.pkl"
    with open(raw / f"attempts_{label}.jsonl", "a") as h:
        h.write(json.dumps(launch) + "\n")
    pool, val, key = w.pool(f["seed"]), w.evaluation_set(), w.policy_key(f["seed"], f["arm"])
    lr, upd = jnp.float32(f["learning_rate"]), w.update(f["arm"], f["horizon"])
    if ck.exists():
        st = C.load(ck)
        if st["ident"] != ident or st["update"] != len(st["logs"]) or st["update"] != st["tape"]["blocks"]:
            raise SystemExit(f"{ck} is another fit's, or is not consistent: use a new --out")
        params, opt = jax.tree_util.tree_map(jnp.asarray, (st["params"], st["opt"]))
        start, logs, tape = st["update"], st["logs"], st["tape"]
        ctx.log(f"fit {label}: resumed at update {start}")
    else:
        params, opt = jax.jit(MA.make_init(w.arm(f["arm"], f["horizon"])))(key, lr)
        start, logs, tape = 0, [], None
    every = max(1, w.n_updates // CKPT_PARTS)
    diverged, times = {}, []
    for u in range(start, w.n_updates):
        t0 = time.perf_counter()
        ep = w.block(pool, u)
        tape = w.tape(ep, tape)
        if u == 0:
            claim_tape(raw, f"s{f['seed']}_first", tape)
        params, opt, lg = upd(params, opt, ep, key, jnp.int32(u), lr)
        lg = {k: np.asarray(v) for k, v in lg.items()}  # waits for the update
        times.append(time.perf_counter() - t0)
        logs.append(lg)
        diverged = {k: v for k, v in dict(
            nonfinite_levels=int(lg["nonfinite_update"]), nonfinite_episodes=int(lg["bad"]),
            nonfinite_shortfall=int(not np.isfinite(lg["train_is_bp"]))).items() if v}
        if diverged:
            diverged["update"] = u
            break
        if (u + 1) % every == 0 and u + 1 < w.n_updates:
            R.save(dict(ident=ident, params=params, opt=opt, update=u + 1, logs=logs, tape=tape), ck)
            ctx.log(f"fit {label}: update {u + 1}/{w.n_updates}")
    x, problems, t0 = None, [], time.perf_counter()
    if not diverged:
        claim_tape(raw, f"s{f['seed']}", tape)
        x = evaluate(w, functools.partial(w.eval_fn(f["arm"]), params), val)
        if not finite(x):
            diverged = dict(evaluation_nonfinite=max(1, x["bad"]), update=w.n_updates)
        else:
            problems = check_eval(w, x, R.planned_keys(val), label)
    rec = dict(ident=ident, params=params, logs=logs, tape=tape, evaluation=x, diverged=bool(diverged),
               divergence=diverged, problems=problems,
               simulator=dict(train_gross_cap_episodes=int(sum(lg["gross_bound"] for lg in logs)),
                              train_bad_price_episodes=int(sum(lg["px_bad"] for lg in logs)),
                              gross_cap_episodes=x["gross_bound"] if x else 0, bad_price_episodes=x["px_bad"] if x else 0))
    attempts = len((raw / f"attempts_{label}.jsonl").read_text().splitlines())
    ticks = w.n_envs * w.rc.horizon
    rate = ticks / float(np.median(times)) if times else None
    R.save(dict(rec, meta=dict(launch, infrastructure_retries=attempts - 1, train_s=float(sum(times)),
                               sim_hours_per_s=rate, evaluation_s=time.perf_counter() - t0)), path)
    ck.unlink(missing_ok=True)
    ctx.add_stat("fits", label=label, sim_hours_per_s=rate)
    ctx.log(f"fit {label}: finished" + (f", {rate:,.0f} simulated hours per second" if rate else ""))


def references(w: World, ctx: C.Ctx, manifest: str) -> None:
    """The two fixed rules of the futility check, on the same validation set."""
    f, a, val = ctx.out / "raw" / "references.pkl", w.fr["analysis"]["assay"], w.evaluation_set()
    if f.exists():
        return
    res = {r: evaluate(w, w.reference_fn(r), val) for r in (a["against"], a["rule"])}
    R.save(dict(ident=dict(manifest=manifest, env=w.env.name, evaluation=val.ident()), results=res), f)
    ctx.log("reference rules evaluated on the validation set")


# ------------------------------------------------------------------------------------------------
# Parity (protocol, section 3)
# ------------------------------------------------------------------------------------------------
def parity(w: World, job: str) -> list[dict]:
    """What the arms of a job share, and what they do not. `matched`: None where the protocol only reports it."""
    fr, arms = w.fr, w.fr["budget"]["jobs"][job]["arms"]
    hs = list(fr["tuning"]["horizons_h"])
    cfg = {(a, h): w.arm(a, h) for a in arms for h in hs}
    fits = job_fits(fr, job)
    rows = []

    def row(what, values, matched=True):
        same = len({json.dumps(v, sort_keys=True) for v in values.values()}) == 1
        rows.append(dict(what=what, values=values, matched=same if matched else None))
    for h in hs:
        shared = {a: dataclasses.asdict(cfg[a, h].cfg.shared) for a in arms}
        row(f"reward, discount, optimiser, networks, passive orders, signal (Shared), T = {h} h",
            {a: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:16] for a, v in shared.items()})
        row(f"lambda per 5-minute decision or per hour, T = {h} h",
            {a: {lv: round(MA.level_lambda(cfg[a, h], lv, w.be.L), 6) for lv in cfg[a, h].levels()} for a in arms}, False)
    n = {a: fr["arms"]["parameters"][a] for a in arms}  # `World.arm` refuses another count
    row("parameters", n, False)
    if set(fr["arms"]["primary"]) <= set(arms):
        h, f = (n[a] for a in fr["arms"]["primary"])
        rows[-1]["matched"] = abs(f / h - 1) <= fr["arms"]["parameter_tolerance"]
    row("simulated hours per fit", {a: w.n_updates * w.n_envs * w.rc.horizon for a in arms})
    if w.n_updates * w.n_envs * w.rc.horizon != fr["fit"]["simulated_h"]:
        rows[-1]["matched"] = False
    row("environments", {a: cfg[a, hs[0]].cfg.shared.n_envs for a in arms})
    row("optimiser steps per update", {a: MA.steps_per_batch(cfg[a, hs[0]], w.be.L) for a in arms}, False)
    row("tuning points and seeds", {a: [[f["learning_rate"], f["horizon"], f["seed"]] for f in fits if f["arm"] == a]
                                    for a in arms})
    row("training pool of each seed", {a: {str(s): w.pool(s).ident() for s in fr["seeds"]["tune"]} for a in arms})
    row("validation set", {a: w.evaluation_set().ident() for a in arms})
    return rows


def parity_lines(rows: list[dict], arms) -> list[str]:
    def cell(v):
        s = json.dumps(v)
        return s if len(s) <= 60 else "sha256 " + hashlib.sha256(s.encode()).hexdigest()[:12]
    out = ["| " + " | ".join(["what", *arms, "matched"]) + " |", "|" + "---|" * (len(arms) + 2)]
    return out + ["| " + " | ".join([r["what"], *(cell(r["values"][a]) for a in arms),
                                     {True: "yes", False: "NO", None: "reported only"}[r["matched"]]]) + " |" for r in rows]


def check_parity(rows: list[dict]) -> None:
    if bad := [r["what"] for r in rows if r["matched"] is False]:
        raise SystemExit(f"the arms are not matched: {bad}")


# ------------------------------------------------------------------------------------------------
# A tuning run
# ------------------------------------------------------------------------------------------------
def check_reservation(rid: str | None, job: str, plan: dict | None, nshards: int, path: Path | None = None) -> dict:
    """The run's reservation: open in the ledger this code ships with (the launcher has checked that it is
    merged), for this job, this plan and this number of GPUs."""
    rows = LG.read(path or LG.REPO / XS.LEDGER)
    row = next((r for r in LG.open_reservations(rows) if r["row_id"] == rid), None)
    if row is None:
        raise SystemExit(f"--reservation: {rid} is not an open reservation of the study's ledger")
    cfg = row.get("config") or {}
    if cfg.get("job") != job or row.get("gpus") != nshards:
        raise SystemExit(f"the reservation {rid} is for the job {cfg.get('job')} on {row.get('gpus')} GPUs, not for "
                         f"{job} on {nshards}")
    if plan is not None and (cfg.get("plan_sha256") != plan["sha256"] or plan["jobs"][job]["status"] != "to run"):
        raise SystemExit(f"--plan is not the plan of the reservation {rid}, or does not have {job} to run")
    return row


def check_order(fr: dict, job: str, selection: dict | None, freeze_sha: str) -> None:
    """The protocol's order: H and F on the positive control, the futility check, then the rest."""
    if any(job in group for group in fr["budget"]["cuts"] if group[0] in fr["plan"]["cuts_made"]):
        raise SystemExit(f"{job} was cut by the freeze")
    if job == futility_job(fr):
        return
    if selection is None:
        raise SystemExit(f"{job} starts after {futility_job(fr)} was selected and the futility check made: no "
                         "selection record")
    if selection["freeze_sha256"] != freeze_sha or selection["kind"] != "study":
        raise SystemExit("the selection record is not of this freeze")
    if selection["stop"]:
        raise SystemExit(f"the study has stopped: {selection['stop']}")


def take_over(raw: Path, lid: str, dead: str | None) -> None:
    """Leases of other launches in this directory: refused while one may be alive, set aside if the operator
    declares its launch dead."""
    import fcntl  # noqa: PLC0415
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / ".lease.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for f in sorted(raw.glob("lease_shard*.json")):
            if f.name.endswith(".released.json") or f.name.endswith(".dead.json"):
                continue
            old = json.loads(f.read_text())
            if old["launch_id"] == lid or (raw / f"done_shard{old['shard']}_{old['launch_id']}").exists():
                continue
            if old["launch_id"] != dead:
                raise SystemExit(f"{f.name}: launch {old['launch_id']!r} has not finished here. If it is dead, pass "
                                 f"--dead-launch {old['launch_id']}")
            f.rename(raw / f"lease_shard{old['shard']}_{old['launch_id']}.dead.json")


def manifest_of(w: World, job: str, freeze_sha: str) -> dict:
    """What every file of a run directory depends on. Not the commit, the plan, the reservation or the shards: a
    resumed job has others (config_<launch>.json holds them)."""
    return dict(schema=SCHEMA, kind="smoke" if w.smoke else "study", job=job, freeze_sha256=freeze_sha,
                code_sha256=XS.code_digest(), fits=[label_of(f) for f in job_fits(w.fr, job)],
                fit=w.fr["fit"], evaluation=w.fr["evaluation"], start=w.start, normaliser=R.digest(w.norm),
                environment=dict(R.environment_identity(), device=jax.devices()[0].device_kind))


def tune(args, fr: dict, freeze_sha: str, launch: dict, shard: int, nshards: int) -> None:
    job, out = args.job, args.out
    fits = job_fits(fr, job)
    if not args.smoke and fits != EL.BY_NAME[job].fits():
        raise SystemExit("the freeze's fits are not the ledger's")
    XS.check_seeds("smoke" if args.smoke else "tune", fr["seeds"]["tune"])
    ctx = C.Ctx(out=out, scale=None, shard=shard, nshards=nshards)
    raw, lid = out / "raw", launch["launch_id"]
    take_over(raw, lid, args.dead_launch)
    R.acquire_lease(raw, shard, nshards, lid)
    w = World(fr, fr["budget"]["jobs"][job]["env"], args.smoke)
    man = manifest_of(w, job, freeze_sha)
    R.claim_manifest(out, man, shard)
    md = R.jdigest(json.loads((out / "manifest.json").read_text()))
    rows, val = parity(w, job), w.evaluation_set()
    check_parity(rows)
    tape = None
    for b in range(val.n_blocks):
        tape = w.tape(w.block(val, b), tape)
    claim_tape(raw, "validation", tape)  # a resume on hardware with other bits stops here, before it costs
    split = raw / f"split_{lid}.json"
    if shard == 0:
        put_json(out / f"config_{lid}.json", dict(launch, argv=sys.argv, commit=R.commit_id(), nshards=nshards, job=job,
                                                  note=NOTE if args.smoke else None, parity=rows))
        print("\n".join(parity_lines(rows, fr["budget"]["jobs"][job]["arms"])), flush=True)
        left = [f for f in fits if not (raw / f"fit_{label_of(f)}.pkl").exists()]
        put_json(split, [left[k::nshards] for k in range(nshards)])
        ctx.log(f"{job}: {len(fits) - len(left)} of {len(fits)} fits are done, {len(left)} to run on {nshards} shards")
        if job == futility_job(fr):
            references(w, ctx, md)
    R._wait([split], ctx.barrier_timeout_s, "the split of the fits")
    for f in json.loads(split.read_text())[shard]:
        fit(w, ctx, f, md, launch)
    put_json(out / f"stats_shard{shard}_{lid}.json", dict(launch, job=job, **ctx.stats))
    put_json(raw / f"done_shard{shard}_{lid}", R.barrier_record(md, lid, shard, nshards))
    if shard == 0:
        R._wait([raw / f"done_shard{k}_{lid}" for k in range(nshards)], ctx.barrier_timeout_s, "shards",
                check=lambda p: R.barrier_ok(p, md, lid, nshards))
        ctx.log(f"{job}: all fits are done; close the run with --outcome '{json.dumps(status(out, launch['reservation']))}'")


def status(out: Path, reservation: str | None) -> dict:
    """The closing outcome of a reservation's run: the fits it completed, whatever ended it."""
    job = json.loads((out / "manifest.json").read_text())["job"]
    return dict(job=job, fits_done=sum(C.load(f)["meta"]["reservation"] == reservation
                                       for f in (out / "raw").glob("fit_*.pkl")))


# ------------------------------------------------------------------------------------------------
# Selection (protocol, section 4.2): pure functions of the records
# ------------------------------------------------------------------------------------------------
POINT = ("env", "arm", "learning_rate", "horizon", "seed", "is_bp", "diverged")


def select_point(records: list[dict], fr: dict) -> dict | None:
    """The point of one tuned arm from its fits' records (`POINT`): the lowest mean validation IS over the tuning
    seeds, ties to the smaller rate, then the shorter horizon; a point with a diverged fit is not eligible.
    None: no eligible point. Refused: a grid that is not exactly the freeze's."""
    tu, seeds = fr["tuning"], fr["seeds"]["tune"]
    who = {(r["env"], r["arm"]) for r in records}
    if len(who) != 1:
        raise ValueError(f"the records of one arm in one environment are needed: {sorted(who)}")
    (env, arm), = who
    if arm not in tu["tuned"].get(env, ()):
        raise ValueError(f"{arm} is not tuned on {env}")
    grid = {(lr, h, s) for lr in tu["learning_rates"] for h in tu["horizons_h"] for s in seeds}
    cell = {}
    for r in records:
        if set(r) != set(POINT):
            raise ValueError(f"a record holds {POINT}: {sorted(r)}")
        k, v = (r["learning_rate"], r["horizon"], r["seed"]), r["is_bp"]
        if k not in grid or k in cell:
            raise ValueError(f"{env}/{arm}: {k} is not a point of the grid, or is there twice")
        if type(r["diverged"]) is not bool or (v is None) != r["diverged"] \
                or not (v is None or (type(v) is float and math.isfinite(v))):
            raise ValueError(f"{env}/{arm} {k}: a finite IS, or null for a diverged fit: {v!r}, {r['diverged']!r}")
        cell[k] = v
    if set(cell) != grid:
        raise ValueError(f"{env}/{arm}: the grid is incomplete, missing {sorted(grid - set(cell))[:3]}")
    best = EA.best_point(cell, fr)
    if best is None:
        return None
    mean, lr, h = best
    rates, hs = sorted(tu["learning_rates"]), EA.horizons(fr)
    return dict(env=env, arm=arm, learning_rate=lr, horizon=h, mean_is_bp=mean,
                at_edge=[k for k, v, grid_ in (("learning_rate", lr, rates), ("horizon", h, hs))
                         if v in (grid_[0], grid_[-1])])


def futility(points: dict, validation: dict, fr: dict) -> dict:
    """The futility check on the selected points {arm: select_point(...)} of H and F: futile if neither gains at
    least `futility_share` of the rule's gain over passive-first."""
    a = fr["analysis"]["assay"]
    pf, share = validation[a["against"]], fr["tuning"]["futility_share"]
    bar = share * (pf - validation[a["rule"]])
    gains = {arm: pf - points[arm]["mean_is_bp"] for arm in fr["arms"]["primary"]}
    return dict(share=share, bar_bp=bar, gain_bp=gains, futile=all(g < bar for g in gains.values()))


def make_selection(jobs: dict[str, list[dict]], validation: dict | None, fr: dict, previous: dict | None = None) -> dict:
    """The selection record's content from the records of whole jobs {job: records}. The first call takes the
    futility check's job alone, with the two rules' validation IS; later calls add jobs to `previous`, whose
    points and check stay as they are."""
    first = futility_job(fr)
    done = list(previous["jobs"]) if previous else []
    if previous is None and set(jobs) != {first}:
        raise ValueError(f"{first} is selected first and alone: the futility check comes right after it ({sorted(jobs)})")
    if set(jobs) & set(done) or not jobs or not set(jobs) <= set(tuning_jobs(fr)):
        raise ValueError(f"jobs {sorted(jobs)}: unknown, or selected already ({done})")
    if previous and previous["stop"]:
        raise ValueError(f"the study has stopped: {previous['stop']}")
    out = copy.deepcopy(previous) if previous else dict(jobs=[], tuning=dict(points=[], selected=[], validation=validation),
                                                        details=[], futility=None, stop=None)
    sel = {}
    for job in (j for j in tuning_jobs(fr) if j in jobs):
        j, recs = fr["budget"]["jobs"][job], jobs[job]
        if {(r["env"], r["arm"]) for r in recs} != {(j["env"], a) for a in j["arms"]}:
            raise ValueError(f"{job} is {j['arms']} on {j['env']}: the records are of other arms")
        out["jobs"].append(job)
        for a in j["arms"]:
            mine = [r for r in recs if r["arm"] == a]
            p = sel[job, a] = select_point(mine, fr)
            out["tuning"]["points"] += mine
            out["details"].append(dict(job=job, env=j["env"], arm=a, point=p, diverged_fits=sum(r["diverged"] for r in mine)))
            if p:
                out["tuning"]["selected"].append({k: p[k] for k in ("env", "arm", "learning_rate", "horizon")})
    if previous is None:
        points = {a: sel[first, a] for a in fr["arms"]["primary"]}
        if None in points.values():
            out["stop"] = "no_eligible_point"
        else:
            out["futility"] = futility(points, validation, fr)
            out["stop"] = "futility" if out["futility"]["futile"] else None
    return out


def point_of(selection: dict, fr: dict, env: str, arm: str) -> dict | None:
    """{learning_rate, horizon} with which an arm is confirmed in an environment: H-free takes H's point, the
    negative control the positive one's. None: that arm has no eligible point."""
    env = fr["tuning"]["negative_takes_points_of"] if env == "negative" else env
    arm = fr["tuning"]["takes_point_of"].get(arm, arm)
    if not any((d["env"], d["arm"]) == (env, arm) for d in selection["details"]):
        raise ValueError(f"{arm} on {env} has not been selected")
    return next(({k: s[k] for k in ("learning_rate", "horizon")} for s in selection["tuning"]["selected"]
                 if (s["env"], s["arm"]) == (env, arm)), None)


# ------------------------------------------------------------------------------------------------
# From a run's files to records
# ------------------------------------------------------------------------------------------------
def _same_tape(a: dict, b: dict) -> bool:
    """One tape in two evaluations, up to the rounding of two programs: 1e-5 of the value, and for q, a difference
    of holdings that can be near 0, of the asset's largest order in the episode."""
    a, b = a["parents"], b["parents"]
    if any(np.shape(a[k]) != np.shape(b[k]) for k in R.TAPE_FIELDS):
        return False
    tol = {k: np.abs(a[k]) for k in R.TAPE_FIELDS}
    tol["q"] = tol["q"].max(1, keepdims=True)
    return all((np.abs(a[k] - b[k]) <= 1e-5 * tol[k]).all() for k in R.TAPE_FIELDS)


def read_run(out: Path, fr: dict, freeze_sha: str, smoke: bool) -> tuple[str, list[dict], dict | None, dict]:
    """(job, records, the reference rules' IS or None, digests of the files read) of a finished tuning run.
    Every planned file must be there, be this experiment's and pass its checks."""
    man = json.loads((out / "manifest.json").read_text())
    job, md = man["job"], R.jdigest(man)
    want = dict(schema=SCHEMA, kind="smoke" if smoke else "study", freeze_sha256=freeze_sha,
                code_sha256=XS.code_digest())
    if bad := [k for k, v in want.items() if man.get(k) != v]:
        raise SystemExit(f"{out} is of another experiment: {bad}")
    fits, w = job_fits(fr, job), World(fr, fr["budget"]["jobs"][job]["env"], smoke)
    raw, keys, reasons = out / "raw", R.planned_keys(w.evaluation_set()), []
    digests = {"manifest.json": XF.sha256(out / "manifest.json")}
    if extra := {p.name for p in raw.glob("fit_*.pkl")} - {f"fit_{label_of(f)}.pkl" for f in fits}:
        raise SystemExit(f"{out}: fits that were not planned: {sorted(extra)[:3]}")

    def read(name):
        if not (raw / name).is_file():
            raise SystemExit(f"{out}: {name} is missing: the job is not finished")
        digests[name] = XF.sha256(raw / name)
        return C.load(raw / name)
    records, tapes, evals = [], {}, []
    for f in fits:
        lab = label_of(f)
        r = read(f"fit_{lab}.pkl")
        x, n = r["evaluation"], len(r["logs"])
        if r["ident"] != fit_ident(w, f, md) or r["tape"]["blocks"] != n or r["diverged"] != bool(r["divergence"]):
            reasons.append(f"{lab}: another fit's record, or not consistent")
            continue
        flat = [np.asarray(v) for lg in r["logs"] for v in lg.values()]
        sound = n == w.n_updates and R._finite_tree(r["params"]) and all(np.isfinite(v).all() for v in flat) \
            and not any(int(lg["bad"]) or int(lg["nonfinite_update"]) for lg in r["logs"]) and x is not None and finite(x)
        if sound == r["diverged"]:
            reasons.append(f"{lab}: its record says diverged = {r['diverged']}, its numbers do not")
            continue
        if n == w.n_updates:  # H and F of a seed saw the same orders, prices and signals
            tapes.setdefault(f["seed"], {})[lab] = r["tape"]
        if sound:
            reasons += check_eval(w, x, keys, lab)
            evals.append(x)
        records.append(dict(f, is_bp=is_bp(x) if sound else None, diverged=r["diverged"]))
    for s, t in tapes.items():
        if len({json.dumps(v, sort_keys=True) for v in t.values()}) > 1:
            reasons.append(f"seed {s}: its fits did not see one tape")
    validation = None
    if job == futility_job(fr):
        r, a = read("references.pkl"), fr["analysis"]["assay"]
        if r["ident"] != dict(manifest=md, env=w.env.name, evaluation=w.evaluation_set().ident()) \
                or set(r["results"]) != {a["against"], a["rule"]}:
            raise SystemExit(f"{out}: references.pkl is another run's")
        for name, x in r["results"].items():
            reasons += check_eval(w, x, keys, name)
            evals.append(x)
        validation = {k: is_bp(x) for k, x in r["results"].items()}
    if not all(_same_tape(evals[0], x) for x in evals[1:]):
        reasons.append("the evaluations are not on one tape")
    if reasons:
        raise SystemExit("\n".join([f"{out}: no selection:", *reasons[:10]]))
    return job, records, validation, digests


def select(args, fr: dict, freeze_sha: str) -> None:
    f = args.out
    previous = json.loads(f.read_text()) if f.exists() else None
    kind = "smoke" if args.smoke else "study"
    if previous and (previous["kind"], previous["freeze_sha256"]) != (kind, freeze_sha):
        raise SystemExit(f"{f} is of another freeze or kind")
    jobs, validation, inputs = {}, None, {}
    for d in args.runs:
        job, records, v, digests = read_run(d, fr, freeze_sha, args.smoke)
        if job in jobs:
            raise SystemExit(f"{job} is in two of the runs")
        jobs[job], inputs[job], validation = records, digests, v or validation
    try:
        body = make_selection(jobs, validation, fr, previous)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    body.update(schema=SCHEMA, kind=kind, note=NOTE if args.smoke else None, freeze_sha256=freeze_sha,
                inputs=dict(previous["inputs"] if previous else {}, **inputs),
                previous_sha256=XF.sha256(f) if previous else None)
    put_json(f, body)
    print(f"{'NOT A RESULT: ' if args.smoke else ''}selected {sorted(jobs)}: {f} (sha256 {XF.sha256(f)}). Its field "
          "`stop` says whether the study goes on")


# ------------------------------------------------------------------------------------------------
# Rates
# ------------------------------------------------------------------------------------------------
def bench(args, fr: dict, launch: dict) -> None:
    """Training throughput of every tuned arm on one device, market pass included (as the search's A2 measured
    it), at the freeze's shapes: the median of `--bench-reps` updates after compilation. Updates of untrained
    arms on the smoke stream, test root; the outcomes are dropped unread."""
    fr = copy.deepcopy(fr)
    fr["fit"].update(updates=args.bench_reps + 1)
    if args.bench_envs:
        fr["fit"].update(episodes_per_update=args.bench_envs)
    fr["evaluation"].update(validation_episodes=fr["fit"]["episodes_per_update"])
    w = World(fr, "positive", smoke=True)
    seed, h, res = XS.SMOKE_SEED_LO, EA.horizons(fr)[1], {}
    pool, ticks = w.pool(seed), w.n_envs * w.rc.horizon
    for name in fr["tuning"]["tuned"]["positive"]:
        key, lr = w.policy_key(seed, name), jnp.float32(3e-4)
        params, opt = jax.jit(MA.make_init(w.arm(name, h)))(key, lr)
        ep = w.block(pool, 0)
        t0 = time.perf_counter()
        comp = w.update(name, h).lower(params, opt, ep, key, jnp.int32(0), lr).compile()
        compile_s = time.perf_counter() - t0
        mem = comp.memory_analysis()
        ts = []
        for u in range(args.bench_reps + 1):  # the first is not timed
            t0 = time.perf_counter()
            ep = w.block(pool, u)
            w.tape(ep)
            params, opt, lg = comp(params, opt, ep, key, jnp.int32(u), lr)
            jax.block_until_ready((params, lg))
            ts.append(time.perf_counter() - t0)
        ev = w.eval_fn(name)
        jax.block_until_ready(ev(params, ep))
        t0 = time.perf_counter()
        jax.block_until_ready(ev(params, ep))
        res[name] = dict(compile_s=compile_s, update_s=float(np.median(ts[1:])),
                         evaluation_block_s=time.perf_counter() - t0,
                         program_gib=(mem.temp_size_in_bytes + mem.argument_size_in_bytes + mem.output_size_in_bytes) / 2**30
                         if mem else None, sim_hours_per_s=ticks / float(np.median(ts[1:])))
        print(f"bench {name}: {res[name]['sim_hours_per_s']:,.0f} simulated hours per second", flush=True)
    note = None if w.n_envs == XF.constants()["fit"]["episodes_per_update"] and jax.default_backend() != "cpu" \
        else "not the study's shapes or not a GPU: not a rate for the budget"
    stats = jax.devices()[0].memory_stats() or {}
    put_json(args.out / "bench.json", dict(launch, arms=res, n_envs=w.n_envs, horizon=h, reps=args.bench_reps, note=note,
                                           device=jax.devices()[0].device_kind, commit=R.commit_id(),
                                           peak_gib=stats.get("peak_bytes_in_use", 0) / 2**30 or None))
    if note:
        print(f"{note}: no rates.json")
        return
    put_json(args.out / "rates.json", dict(usd_per_gpu_hour=args.usd_per_gpu_hour,
                                           sim_hours_per_s={a: r["sim_hours_per_s"] for a, r in res.items()}))


# ------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("draft", "bench", "tune", "status", "select"))
    ap.add_argument("--out", type=Path, default=None, help="the run's directory; draft, select: the file to write")
    ap.add_argument("--freeze", type=Path, default=LG.REPO / XS.FREEZE)
    ap.add_argument("--smoke", action="store_true", help="smoke scale, test root; the only runs a draft allows")
    ap.add_argument("--job", default=None, help="tune: E1a, E2 or E1b (it fixes environment, arms and fits)")
    ap.add_argument("--plan", type=Path, default=None, help="the budget plan the reservation was made from")
    ap.add_argument("--reservation", default=None, help="ledger row of the run's reservation")
    ap.add_argument("--selection", type=Path, default=LG.REPO / XS.SELECTION, help="tune: the record that lets E2, E1b start")
    ap.add_argument("--dead-launch", default=None, help="tune: the LAUNCH_ID of a killed launch to take over from")
    ap.add_argument("--runs", type=Path, nargs="+", default=[], help="select: finished tuning runs")
    ap.add_argument("--usd-per-gpu-hour", type=float, default=None, help="bench: the pod's price per GPU")
    ap.add_argument("--bench-envs", type=int, default=None, help="bench: fewer environments (a CPU check)")
    ap.add_argument("--bench-reps", type=int, default=3)
    args = ap.parse_args(argv)
    try:
        shard, nshards = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
    except ValueError:
        raise SystemExit("SHARD and NSHARDS must be integers") from None
    if not 0 <= shard < nshards:
        raise SystemExit(f"SHARD must lie in [0, NSHARDS): {shard}, {nshards}")
    if args.stage != "tune" and nshards != 1:
        raise SystemExit(f"--stage {args.stage} is one process")
    if nshards > 1 and "LAUNCH_ID" not in os.environ:
        raise SystemExit("NSHARDS > 1 needs LAUNCH_ID, one fresh value for every shard of a launch")
    if args.out is None:
        if args.stage != "select" or args.smoke:
            raise SystemExit(f"--stage {args.stage} needs --out")
        args.out = LG.REPO / XS.SELECTION
    plan = EL.load_plan(args.plan) if args.plan else None
    if args.stage == "draft":
        if plan is None:
            raise SystemExit("--stage draft needs --plan")
        put_json(args.out, draft_freeze(plan))
        return 0
    if args.stage == "status":
        print(json.dumps(status(args.out, args.reservation)))
        return 0
    gpu = jax.default_backend() != "cpu"
    launch = dict(launch_id=R.launch_id(), reservation=args.reservation, plan_sha256=plan["sha256"] if plan else None,
                  started=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    if args.stage == "bench":
        if args.usd_per_gpu_hour is None or not 0 < args.usd_per_gpu_hour < math.inf or args.bench_reps < 1:
            raise SystemExit("--stage bench needs a positive --usd-per-gpu-hour and --bench-reps")
        if gpu:
            check_reservation(args.reservation, "E0", plan, nshards)
        bench(args, XF.load(args.freeze, test=True), launch)
        return 0
    fr, freeze_sha = load_freeze(args.freeze, args.smoke), XF.sha256(args.freeze)
    if args.stage == "select":
        if not args.runs:
            raise SystemExit("--stage select needs --runs")
        select(args, fr, freeze_sha)
        return 0
    job_fits(fr, args.job)  # an unknown job, before anything else
    if not args.smoke:
        if plan is None:
            raise SystemExit("--stage tune needs --plan and --reservation")
        check_reservation(args.reservation, args.job, plan, nshards)
        check_order(fr, args.job, json.loads(args.selection.read_text()) if args.selection.exists() else None, freeze_sha)
    elif gpu:
        check_reservation(args.reservation, "E0", plan, nshards)
    tune(args, fr, freeze_sha, launch, shard, nshards)
    return 0


if __name__ == "__main__":
    sys.exit(main())
