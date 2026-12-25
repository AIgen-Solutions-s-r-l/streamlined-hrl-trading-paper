#!/usr/bin/env python
"""Execution study: rates, tuning and selection, sealed confirmation (docs/exec-study-protocol.md, sections 3 to 7
and 10; plan, steps 6 and 7).

    run_exec.py --stage draft  --plan <plan.json> --out <freeze-draft.json>
        # a draft freeze, for bench and smoke runs only
    run_exec.py --stage freeze --plan <after-E0 plan.json>
        # freeze.json itself, once the protocol's status line says FROZEN (section 12)
    run_exec.py --stage bench  --freeze <draft> --usd-per-gpu-hour P --reservation <E0's row> --out <dir>
        # rates.json for tools/exec_budget.py, bench.json. Untrained arms on the smoke stream, test root
    run_exec.py --stage tune   --job {E1a,E2,E1b} --plan <plan.json> --reservation <row> --out <dir>
        # the job's fits, 18 per arm, each evaluated once, on the validation set, at its final checkpoint
    run_exec.py --stage status --reservation <row> --out <dir>
        # the outcome to close a run with, also after a kill: {"job": ..., "fits_done": n}
    run_exec.py --stage select --runs <dir> [<dir> ...] [--out selection.json]
        # section 4.2 on the runs' records; after E1a alone it also makes the futility check
    run_exec.py --stage open    --plan <before-opening plan> --open-the-confirmation
        # the one opening row, with the jobs it opens. Merge it on v2: until then no key of the confirmation exists
    run_exec.py --stage confirm --job {C1,C2,C3,C4} --plan <plan.json> --reservation <row> --out <dir>
        # the job's fits and reference rules, one pool and one evaluation set per seed. Sealed: see below
    run_exec.py --stage abandon --job <job> --plan <after-opening plan>
        # after the opening: the ledger row of a job whose reservation the cap refuses. Merge it on v2
    run_exec.py --stage repair  --runs <dir> [<dir> ...] --reason "..."
        # after the opening, for a defect of the merge or of the report only (protocol, section 11): the ledger row that
        # lets `merge` and the analysis, and nothing else, run with the repaired code. Part of the amendment
    run_exec.py --stage merge   --runs <dir> [<dir> ...] [--out <dir>]
        # once, after the last fit: per_seed.json, disclosures.json, and the ledger row that closes the attempt.
        # Without an opening (futility, no eligible point, or --plan that cannot pay): the record of that stop

Every constant is the freeze's (`--freeze`, by default results/exec-study/freeze.json). A draft is accepted with
`--smoke` and by bench, whose keys come from the test root. `--smoke` cuts the freeze to `smoke_freeze`'s size.

On a pod: one process per GPU with SHARD, NSHARDS, one fresh LAUNCH_ID for all of them and one --out
(tools/run_shards.sh). Shard 0 splits the fits that are left. A killed run is resumed in the same --out,
under a new LAUNCH_ID, with `--dead-launch <the old one>`: finished fits are kept, a fit under way goes on from its
checkpoint, with the same numbers. The same --out needs the same code, freeze and kind of GPU (the manifest).

What a run may say: `tune` prints labels, progress and speed. No shortfall, no failure flag and no comparison is
printed or written to a small file; they are in raw/. `select` writes them to selection.json and prints none.
`confirm` is sealed: `merge` is the first to read its results. A diverged fit goes on to the planned length with updates
and evaluations whose results are not used, so that lines, duration and speed do not tell. This guards against accidents:
whoever holds raw/ can open it.

A rehearsal of the confirmation: `--smoke --ledger <a test ledger>` with open, confirm and merge. Its keys come from
the test root, whatever is passed (`exec_streams.RehearsalAuth`).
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
from concurrent.futures import ThreadPoolExecutor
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


def frozen_freeze(plan: dict) -> dict:
    """The study's freeze: the protocol says FROZEN, the plan is the one made with E0's rates."""
    if b"**Status: FROZEN" not in (LG.REPO / XS.PROTOCOL).read_bytes():
        raise SystemExit(f"{XS.PROTOCOL} has no line '**Status: FROZEN': the author's sign-off comes first")
    if plan["check"] != "after-E0" or not plan["confirmation_payable"]:
        raise SystemExit("the freeze takes the after-E0 plan, and one that can pay C1 and C2")
    return XF.build(XP.freeze_start(), {k: plan[k] for k in ("sha256", "usd_per_fit", "cuts_made")}, status="frozen")


def smoke_freeze(fr: dict) -> dict:
    """A checked freeze cut to smoke scale: two grid points, one smoke seed, two updates of four episodes, two
    confirmation seeds (which need a rehearsal's authorisation, and so take the test root's keys)."""
    fr = copy.deepcopy(fr)
    fr["fit"].update(updates=2, episodes_per_update=4, simulated_h=2 * 4 * fr["fit"]["episode_h"], epochs=1,
                     minibatches=2, normaliser_episodes=4)
    fr["evaluation"].update(validation_episodes=4, confirm_episodes=4)
    fr["tuning"].update(learning_rates=fr["tuning"]["learning_rates"][:2],
                        horizons_h=dict(list(fr["tuning"]["horizons_h"].items())[:1]))
    fr["seeds"].update(tune=[XS.SMOKE_SEED_LO], confirmation=fr["seeds"]["confirmation"][:2],
                       attribution=fr["seeds"]["attribution"][:2])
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


def confirmation_jobs(fr: dict) -> list[str]:
    """The jobs after the opening, in the protocol's order."""
    o = fr["budget"]["order"]
    return o[o.index("opening") + 1:]


def points_of(selection: dict, fr: dict, job: str) -> dict:
    """{arm: its selected point, or None} of a confirmation job. Refused: an arm that was not selected at all."""
    if job not in confirmation_jobs(fr):
        raise SystemExit(f"--job must be one of {confirmation_jobs(fr)}: {job!r}")
    j = fr["budget"]["jobs"][job]
    try:
        return {a: point_of(selection, fr, j["env"], a) for a in j["arms"]}
    except ValueError as e:
        raise SystemExit(f"{job}: {e}") from None


def confirm_fits(fr: dict, job: str, points: dict) -> list[dict]:
    """The fits of a confirmation job: `exec_ledger.Job.fits` with each arm's selected point, without the arms that
    have none (attribution only)."""
    j = fr["budget"]["jobs"][job]
    if lost := [a for a in fr["arms"]["primary"] if a in points and points[a] is None]:
        raise SystemExit(f"{job}: {lost} has no eligible point: the job is not run")
    seeds = fr["seeds"]["attribution" if j["arms"] == fr["arms"]["attribution"] else "confirmation"]
    return [dict(env=j["env"], arm=a, seed=s, **points[a]) for s in seeds for a in j["arms"] if points[a]]


def label_of(f: dict) -> str:
    return f"{f['env']}_{f['arm']}_lr{f['learning_rate']:g}_T{f['horizon']}_s{f['seed']}"


# ------------------------------------------------------------------------------------------------
# One environment of the study: paths, arms, programs
# ------------------------------------------------------------------------------------------------
class World:
    """The market, the study's arms and the path sets of one environment. A fit's pool, policy key and evaluation
    set are looked up here by its own seed and nowhere else. With `auth` it is the confirmation's: its streams, and
    `sealed`. A smoke run takes a rehearsal's authorisation, whose keys are the test root's, and only that."""

    def __init__(self, fr: dict, env: str, smoke: bool, auth=None):
        self.fr, self.env, self.smoke, self.auth = fr, X.ENVS[env], smoke, auth
        if auth is not None and (type(auth) is XS.RehearsalAuth) != smoke:
            raise PermissionError("a smoke run takes a rehearsal's authorisation, a run of the study the study's")
        self.purpose = "confirm" if self.sealed else "smoke" if smoke else "tune"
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
        self.rules = None  # the reference rules' programs, made once

    @property
    def sealed(self) -> bool:
        return self.auth is not None

    # paths and keys
    def pool(self, seed: int) -> XS.ExecDataSet:
        n = self.n_updates * self.n_envs
        if self.sealed:
            return XS.ExecDataSet(f"pool_s{seed}", "confirm_train", seed, self.purpose, n, self.n_envs, self.auth)
        return XS.ExecDataSet(f"pool_s{seed}", "smoke" if self.smoke else "tune_train", seed, self.purpose, n,
                              self.n_envs, test=self.smoke)

    def evaluation_set(self, seed: int | None = None) -> XS.ExecDataSet:
        """Tuning: the validation set, whatever the seed. Confirmation: the seed's own set."""
        if self.sealed:
            n = self.fr["evaluation"]["confirm_episodes"]
            return XS.ExecDataSet(f"eval_s{seed}", "confirm_eval", seed, self.purpose, n, min(n, self.n_envs), self.auth)
        n = self.fr["evaluation"]["validation_episodes"]
        stream, sub = ("smoke", 0) if self.smoke else ("validation", None)
        return XS.ExecDataSet("validation", stream, sub, self.purpose, n, min(n, self.n_envs), test=self.smoke)

    def policy_key(self, seed: int, arm: str):
        return XS.stream_key("policy", (seed, arm), self.purpose, self.auth, test=self.smoke)

    def signals(self, arm: str) -> tuple[str, ...]:
        """The environments whose signal a fit's policy is evaluated with. In the confirmation H and F of the positive
        control also see the negative control's (protocol, section 7, descriptive)."""
        both = self.sealed and self.env.name == "positive" and arm in self.fr["arms"]["primary"]
        return (self.env.name, "negative") if both else (self.env.name,)

    def block(self, ds: XS.ExecDataSet, b: int):
        if self.sealed and self.auth.repair:
            raise PermissionError("under a repair of the merge nothing is fitted or evaluated")
        return C.load_block(None, self.rc, self.pe, ds, b, Need(feats=True), None, self.norm)

    # arms
    def _arm(self, name: str, horizon: str) -> MA.Arm:
        arm = AR.make_arm(name, self.be.n, self.fr["tuning"]["horizons_h"][horizon], self.start, n_envs=self.n_envs,
                          fit_hours=self.fr["fit"]["simulated_h"], ppo=self.ppo)
        n = MA.count(arm.init)
        if n != self.fr["arms"]["parameters"][name]:
            raise SystemExit(f"{name} has {n} parameters, the freeze {self.fr['arms']['parameters'][name]}")
        return arm

    def _eval_fn(self, name: str, signal_of: str | None = None):
        """One program per arm and signal: the horizon is not in the policy. evaluate(params, episodes)."""
        args = self.arm(name, next(iter(self.fr["tuning"]["horizons_h"]))), self.env, self.be, self.pe
        fn = jax.jit(AR.make_measured_eval(*args, X.ENVS[signal_of or self.env.name]) if self.sealed else AR.make_eval(*args))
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
    """`run_mandate.evaluate`'s record of one executor `fn(episodes) -> EpOut [E]` on a set of the study. If `fn` also
    returns {measure: [E]}, those are in `measures`."""
    parts, eps, keys, more = [], {k: [] for k in R.EP_FIELDS}, [], []
    for b in range(ds.n_blocks):
        ep = w.block(ds, b)
        out = fn(ep)
        if type(out) is tuple:  # EpOut is a named tuple
            out, m = out
            more.append({k: np.asarray(v) for k, v in m.items()})
        keys.append(np.asarray(ep.key))
        parts.append(R._parents_np(out))
        for k in R.EP_FIELDS:
            eps[k].append(np.asarray(getattr(out, k)))
    e = {k: np.concatenate(v) for k, v in eps.items()}
    return dict(parents=R._concat(parts), keys=np.concatenate(keys), episodes=int(e["bad"].shape[0]),
                v0=float(w.pe.v0), bad=int(e["bad"].sum()), gross_bound=int(e["gross_bound"].sum()),
                px_bad=int(e["px_bad"].sum()), gross_legs=float(e["gross_legs"].sum()), episode=e,
                **(dict(measures=R._concat(more)) if more else {}))


def is_bp(x: dict) -> float:
    return T.pooled_is(T.parents_np(x["parents"]))


def finite(x: dict) -> bool:
    """No non-finite action, value or shortfall in an evaluation."""
    with np.errstate(all="ignore"):  # a warning would tell the log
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
def update_divergence(lg: dict, u: int) -> dict:
    """Why update u diverged, by its log; empty if it did not."""
    d = {k: v for k, v in dict(
        nonfinite_levels=int(lg["nonfinite_update"]), nonfinite_episodes=int(lg["bad"]),
        nonfinite_shortfall=int(not np.isfinite(lg["train_is_bp"]))).items() if v}
    return dict(d, update=u) if d else {}


def evaluation_divergence(evals: list[dict], n_updates: int) -> dict:
    bad = [x for x in evals if not finite(x)]
    return dict(evaluation_nonfinite=max(1, sum(x["bad"] for x in bad)), update=n_updates) if bad else {}


def fit_ident(w: World, f: dict, manifest: str) -> dict:
    """What a fit's files must match to be used."""
    return dict(f, manifest=manifest, horizon_h=w.fr["tuning"]["horizons_h"][f["horizon"]], updates=w.n_updates,
                pool=w.pool(f["seed"]).ident(), evaluation=w.evaluation_set(f["seed"]).ident())


def fit(w: World, ctx: C.Ctx, f: dict, manifest: str, launch: dict) -> None:
    """One fit: PPO on the seed's own pool, each episode once, then the final checkpoint on the evaluation set.
    Writes raw/fit_<label>.pkl; all of it but `meta` is the same whether or not the fit was interrupted.

    A divergence (a non-finite loss, parameter, optimizer state or action, or an episode without a finite
    shortfall) ends the fit: what follows could not change its outcome. Its causes, the simulator's flags
    (episodes counted and kept) and the restarts (`meta`) are three separate fields.

    In a sealed world nobody may see that a fit diverged. It goes on to the planned length with the *stand-in*, the
    seed's initial policy: the same programs, lines, checkpoints and fields. `params` stay those of the divergence; the
    logs after it and the evaluations are the stand-in's, and `verify_sealed` and `measures_of` do not use them."""
    raw, label, ident = ctx.out / "raw", label_of(f), fit_ident(w, f, manifest)
    path, ck = raw / f"fit_{label}.pkl", raw / f"ckpt_{label}.pkl"
    with open(raw / f"attempts_{label}.jsonl", "a") as h:
        h.write(json.dumps(launch) + "\n")
    pool, val, key = w.pool(f["seed"]), w.evaluation_set(f["seed"]), w.policy_key(f["seed"], f["arm"])
    lr, upd = jnp.float32(f["learning_rate"]), w.update(f["arm"], f["horizon"])
    init = jax.jit(MA.make_init(w.arm(f["arm"], f["horizon"])))
    stand_in = init(key, lr) if w.sealed else None
    diverged, times = {}, []
    if ck.exists():
        st = C.load(ck)
        if st["ident"] != ident or st["update"] != len(st["logs"]) or st["update"] != st["tape"]["blocks"]:
            raise SystemExit(f"{ck} is another fit's, or is not consistent: use a new --out")
        params, opt = jax.tree_util.tree_map(jnp.asarray, (st["params"], st["opt"]))
        start, logs, tape, diverged = st["update"], st["logs"], st["tape"], st["divergence"]
        ctx.log(f"fit {label}: resumed at update {start}")
    else:
        params, opt = init(key, lr)
        start, logs, tape = 0, [], None
    every = max(1, w.n_updates // CKPT_PARTS)
    for u in range(start, w.n_updates):
        t0 = time.perf_counter()
        ep = w.block(pool, u)
        tape = w.tape(ep, tape)
        if u == 0:
            claim_tape(raw, f"s{f['seed']}_first", tape)
        *new, lg = upd(*(stand_in if diverged else (params, opt)), ep, key, jnp.int32(u), lr)
        lg = {k: np.asarray(v) for k, v in lg.items()}  # waits for the update
        times.append(time.perf_counter() - t0)
        logs.append(lg)
        if not diverged:
            (params, opt), diverged = new, update_divergence(lg, u)
        if diverged and not w.sealed:
            break
        if (u + 1) % every == 0 and u + 1 < w.n_updates:
            R.save(dict(ident=ident, params=params, opt=opt, update=u + 1, logs=logs, tape=tape,
                        divergence=diverged), ck)
            ctx.log(f"fit {label}: update {u + 1}/{w.n_updates}")
    evals, problems, trained, t0 = {}, [], not diverged, time.perf_counter()
    if trained or w.sealed:
        claim_tape(raw, f"s{f['seed']}", tape)
        policy = params if trained else stand_in[0]
        evals = {e: evaluate(w, functools.partial(w.eval_fn(f["arm"], e), policy), val) for e in w.signals(f["arm"])}
        diverged = diverged or evaluation_divergence(list(evals.values()), w.n_updates)
        for e, x in evals.items():
            problems += check_eval(w, x, R.planned_keys(val), f"{label} ({e} signal)") if finite(x) else []
    x, real = evals.get(w.env.name), logs[:diverged["update"] + 1] if diverged else logs
    seen = x if trained else None  # not the stand-in's
    rec = dict(ident=ident, params=params, logs=logs, tape=tape, evaluation=x, diverged=bool(diverged),
               divergence=diverged, problems=problems,
               simulator=dict(train_gross_cap_episodes=int(sum(lg["gross_bound"] for lg in real)),
                              train_bad_price_episodes=int(sum(lg["px_bad"] for lg in real)),
                              gross_cap_episodes=seen["gross_bound"] if seen else 0,
                              bad_price_episodes=seen["px_bad"] if seen else 0))
    if w.sealed:
        rec.update(other_signal=evals.get("negative") if w.env.name != "negative" else None)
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


def sealed_references(w: World, ctx: C.Ctx, manifest: str, seed: int) -> None:
    """Every reference rule of the environment on a seed's confirmation set."""
    raw, ds, tape = ctx.out / "raw", w.evaluation_set(seed), None
    for b in range(ds.n_blocks):
        tape = w.tape(w.block(ds, b), tape)
    claim_tape(raw, f"eval_s{seed}", tape)
    if w.rules is None:  # compiled at the same time: one after the other they would take a minute of the pod
        names, ep = w.fr["references"][w.env.name], w.block(ds, 0)
        with ThreadPoolExecutor(len(names)) as ex:
            w.rules = dict(zip(names, ex.map(lambda r: w.reference_fn(r).lower(ep).compile(), names)))
    R.save(dict(ident=references_ident(w, manifest, seed), results={r: evaluate(w, fn, ds) for r, fn in w.rules.items()}),
           raw / f"references_s{seed}.pkl")
    ctx.log(f"reference rules of seed {seed}: finished")


def references_ident(w: World, manifest: str, seed: int) -> dict:
    return dict(manifest=manifest, env=w.env.name, seed=seed, evaluation=w.evaluation_set(seed).ident())


# ------------------------------------------------------------------------------------------------
# Parity (protocol, section 3)
# ------------------------------------------------------------------------------------------------
def parity(w: World, fits: list[dict]) -> list[dict]:
    """What the arms of a job share, and what they do not. `matched`: None where the protocol only reports it. In the
    confirmation each arm has its selected rate and horizon, and the attribution arms are matched to nothing."""
    fr, arms = w.fr, list(dict.fromkeys(f["arm"] for f in fits))
    seeds = list(dict.fromkeys(f["seed"] for f in fits))
    at = {f["arm"]: f["horizon"] for f in fits}
    hs = ["selected"] if w.sealed else list(fr["tuning"]["horizons_h"])
    cfg = {(a, h): w.arm(a, at[a] if w.sealed else h) for a in arms for h in hs}
    main = set(fr["arms"]["primary"]) <= set(arms) or not w.sealed
    rows = []

    def row(what, values, matched=True):
        same = len({json.dumps(v, sort_keys=True) for v in values.values()}) == 1
        rows.append(dict(what=what, values=values, matched=same if matched else None))
    for h in hs:
        shared = {a: dataclasses.asdict(cfg[a, h].cfg.shared) for a in arms}
        if w.sealed:  # selected for each arm; in a row of its own
            shared = {a: {k: x for k, x in v.items() if k != "horizon_h"} for a, v in shared.items()}
        row(f"reward, discount, optimiser, networks, passive orders, signal (Shared), T = {h} h",
            {a: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:16] for a, v in shared.items()}, main)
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
    if w.sealed:
        row("selected rate and horizon", {a: next([f["learning_rate"], f["horizon"]] for f in fits if f["arm"] == a)
                                          for a in arms}, False)
        row("seeds", {a: [f["seed"] for f in fits if f["arm"] == a] for a in arms})
    else:
        row("tuning points and seeds", {a: [[f["learning_rate"], f["horizon"], f["seed"]] for f in fits if f["arm"] == a]
                                        for a in arms})
    row("training pool of each seed", {a: {str(s): w.pool(s).ident() for s in seeds} for a in arms})
    if w.sealed:
        row("evaluation set of each seed", {a: {str(s): w.evaluation_set(s).ident() for s in seeds} for a in arms})
    else:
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


def manifest_of(w: World, job: str, freeze_sha: str, fits: list[dict], code_sha: str | None = None, **more) -> dict:
    """What every file of a run directory depends on. Not the commit, the plan, the reservation or the shards: a
    resumed job has others (config_<launch>.json holds them). `code_sha`: the opening's code, for a repaired merge."""
    return dict(schema=SCHEMA, kind="smoke" if w.smoke else "study", job=job, freeze_sha256=freeze_sha,
                code_sha256=code_sha or XS.code_digest(), fits=[label_of(f) for f in fits],
                fit=w.fr["fit"], evaluation=w.fr["evaluation"], start=w.start, normaliser=R.digest(w.norm),
                environment=dict(R.environment_identity(), device=jax.devices()[0].device_kind), **more)


def tune(args, fr: dict, freeze_sha: str, launch: dict, shard: int, nshards: int) -> None:
    job = args.job
    fits = job_fits(fr, job)
    if not args.smoke and fits != EL.BY_NAME[job].fits():
        raise SystemExit("the freeze's fits are not the ledger's")
    XS.check_seeds("smoke" if args.smoke else "tune", fr["seeds"]["tune"])
    run_job(args, fr, freeze_sha, launch, shard, nshards, fits, lambda: World(fr, fr["budget"]["jobs"][job]["env"], args.smoke))


def run_job(args, fr: dict, freeze_sha: str, launch: dict, shard: int, nshards: int, fits: list[dict], make_world, **more) -> None:
    """This shard's part of a job: the lease, the manifest (`more`: its extra fields), the split of what is left, the
    fits, the barrier. In a sealed world the reference rules of every seed come first."""
    job, out = args.job, args.out
    ctx = C.Ctx(out=out, scale=None, shard=shard, nshards=nshards)
    raw, lid = out / "raw", launch["launch_id"]
    take_over(raw, lid, args.dead_launch)
    R.acquire_lease(raw, shard, nshards, lid)
    w = make_world()
    man = manifest_of(w, job, freeze_sha, fits, **more)
    R.claim_manifest(out, man, shard)
    md = R.jdigest(json.loads((out / "manifest.json").read_text()))
    rows = parity(w, fits)
    check_parity(rows)
    if not w.sealed:
        tape, val = None, w.evaluation_set()
        for b in range(val.n_blocks):
            tape = w.tape(w.block(val, b), tape)
        claim_tape(raw, "validation", tape)  # a resume on hardware with other bits stops here, before it costs
    split = raw / f"split_{lid}.json"
    if shard == 0:
        put_json(out / f"config_{lid}.json", dict(launch, argv=sys.argv, commit=R.commit_id(), nshards=nshards, job=job,
                                                  note=NOTE if args.smoke else None, parity=rows))
        print("\n".join(parity_lines(rows, list(rows[0]["values"]))), flush=True)
        left = [f for f in fits if not (raw / f"fit_{label_of(f)}.pkl").exists()]
        refs = [s for s in (reference_seeds(fr, fits) if w.sealed else []) if not (raw / f"references_s{s}.pkl").exists()]
        put_json(split, [dict(fits=left[k::nshards], references=refs[k::nshards]) for k in range(nshards)])
        ctx.log(f"{job}: {len(fits) - len(left)} of {len(fits)} fits are done, {len(left)} to run on {nshards} shards")
        if job == futility_job(fr):
            references(w, ctx, md)
    R._wait([split], ctx.barrier_timeout_s, "the split of the fits")
    mine = json.loads(split.read_text())[shard]
    for s in mine["references"]:
        sealed_references(w, ctx, md, s)
    for f in mine["fits"]:
        fit(w, ctx, f, md, launch)
    put_json(out / f"stats_shard{shard}_{lid}.json", dict(launch, job=job, **ctx.stats))
    put_json(raw / f"done_shard{shard}_{lid}", R.barrier_record(md, lid, shard, nshards))
    if shard == 0:
        R._wait([raw / f"done_shard{k}_{lid}" for k in range(nshards)], ctx.barrier_timeout_s, "shards",
                check=lambda p: R.barrier_ok(p, md, lid, nshards))
        if not (raw / "finished.json").exists():
            put_json(raw / "finished.json", launch)
        ctx.log(f"{job}: all fits are done; close the run with --outcome '{json.dumps(status(out, launch['reservation']))}'")


def reference_seeds(fr: dict, fits: list[dict]) -> list[int]:
    """The seeds on whose sets a sealed job evaluates the reference rules: all of C1 to C3's. C4's sets are C1's."""
    if not set(fr["arms"]["primary"]) <= {f["arm"] for f in fits}:
        return []
    return list(dict.fromkeys(f["seed"] for f in fits))


def status(out: Path, reservation: str | None) -> dict:
    """The closing outcome of a reservation's run: the fits it completed, whatever ended it. The run that finished a
    job also accounts for the planned fits of an arm without an eligible point, which nobody will run. `files_sha256`
    binds the files of the directory as they are at the close (protocol, section 11)."""
    man, end = json.loads((out / "manifest.json").read_text()), out / "raw" / "finished.json"
    n = sum(C.load(f)["meta"]["reservation"] == reservation for f in (out / "raw").glob("fit_*.pkl"))
    if end.exists() and json.loads(end.read_text())["reservation"] == reservation:
        n += man.get("fits_dropped", 0)
    return dict(job=man["job"], fits_done=n, files_sha256=XS.files_digest(XS.result_files(out)))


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
# The opening (protocol, sections 5 and 10)
# ------------------------------------------------------------------------------------------------
def ledger_path(args) -> Path:
    """The study's ledger, or with --smoke the rehearsal's own."""
    if args.smoke != (args.ledger is not None):
        raise SystemExit("--ledger names a rehearsal's own ledger: it goes with --smoke, and only with it")
    return args.ledger if args.smoke else LG.REPO / XS.LEDGER


def merged_rows(args) -> list[dict]:
    """The ledger's rows that count: those on origin/v2; a rehearsal's file as it is."""
    path = ledger_path(args)
    return LG.read(path) if args.smoke else XS._rows()


def read_selection(args, freeze_sha: str) -> dict:
    """The selection record of this freeze."""
    if not args.selection.is_file():
        raise SystemExit(f"no selection record: {args.selection}")
    s = json.loads(args.selection.read_text())
    if (s["kind"], s["freeze_sha256"]) != ("smoke" if args.smoke else "study", freeze_sha):
        raise SystemExit(f"{args.selection} is of another freeze or kind")
    return s


def opening_config(fr: dict, selection: dict, plan: dict | None) -> dict:
    """What the opening row records: the jobs it opens, in order; why the others are not opened (`cut`,
    `no_eligible_point`); the attribution arms without a point. Checks the selection as the analysis will."""
    if selection["stop"]:
        raise SystemExit(f"the study has stopped: {selection['stop']}. The confirmation is not opened")
    b, primary = fr["budget"], fr["arms"]["primary"]
    cut = {j for g in b["cuts"] if g[0] in fr["plan"]["cuts_made"] for j in g}
    cut |= {j for j, e in (plan["jobs"] if plan else {}).items() if e["status"] == "cut"}
    if cut & set(b["never_cut"]):
        raise SystemExit(f"{sorted(cut & set(b['never_cut']))} are never cut")
    if late := [j for j in tuning_jobs(fr) if j not in cut and j not in selection["jobs"]]:
        raise SystemExit(f"{late} are neither cut nor selected: the opening comes after the last selection")
    closed = {}
    for j in confirmation_jobs(fr):
        if j in cut:
            closed[j] = "cut"
        elif any(a in primary and p is None for a, p in points_of(selection, fr, j).items()):
            closed[j] = "no_eligible_point"
    jobs = [j for j in confirmation_jobs(fr) if j not in closed]
    lost = [d["arm"] for d in selection["details"] if d["point"] is None and d["arm"] in fr["arms"]["attribution"]]
    try:
        EA._tuning(selection["tuning"], fr, dict(stop=None, jobs=dict(dict.fromkeys(jobs, "complete"), **closed), dropped_arms=lost))
    except EA.PerSeedError as e:
        raise SystemExit(f"the selection record would not pass the analysis: {e}") from None
    if not set(b["never_cut"]) <= set(jobs):
        raise SystemExit(f"{b['never_cut']} cannot be opened: {closed}")
    return dict(jobs=jobs, not_opened=closed, dropped_arms=lost, plan_sha256=plan["sha256"] if plan else None)


def check_plan_current(plan: dict, rows: list[dict]) -> None:
    """The plan was made from the ledger as it is now."""
    b = LG.budget(rows, plan["cap_usd"])
    if (plan["billed_usd"], plan["reserved_usd"]) != (round(b["billed_usd"], 6), round(b["reserved_usd"], 6)) \
            or any((e["status"] == "done") != EL.is_done(rows, j) for j, e in plan["jobs"].items()):
        raise SystemExit("--plan is older than the ledger: write it again with tools/exec_budget.py")


def open_confirmation(args, fr: dict, freeze_sha: str, plan: dict | None) -> None:
    path = ledger_path(args)
    config = opening_config(fr, read_selection(args, freeze_sha), plan)
    if args.smoke:
        auth = XS.open_rehearsal(path, fr["seeds"]["confirmation"], [args.freeze, args.selection], config)
    else:
        if plan is None or plan["check"] != "before-opening" or not plan["confirmation_payable"]:
            raise SystemExit("the opening needs --plan, a before-opening plan that can pay C1 and C2")
        check_plan_current(plan, LG.budget_rows(path))
        check_paths(args)
        auth = XS.open_attempt(open_the_confirmation=args.open_the_confirmation, config=config)
    print(f"opened {config['jobs']} (row {auth.row_id})" + ("" if args.smoke else f". Merge {XS.LEDGER} on v2 before any job"))


def check_paths(args) -> None:
    """The authorisation binds the study's own files, so a run of the study reads those and no copy."""
    for f, rel in ((args.freeze, XS.FREEZE), (args.selection, XS.SELECTION)):
        if f.resolve() != (LG.REPO / rel).resolve():
            raise SystemExit(f"the confirmation reads {rel}, not {f}")


def authorisation(args, reading: bool = False):
    """(authorisation, opening row), verified: the study's from origin/v2, a rehearsal's from its own ledger, bound to
    the freeze and the selection of the command line. `reading`: for the merge, which a repair row lets run again."""
    path = ledger_path(args)
    if args.smoke:
        auth = XS.rehearsal_auth(path, reading=reading)
        if not {str(f.resolve()) for f in (args.freeze, args.selection)} <= {f for f, _ in auth.files}:
            raise SystemExit("the rehearsal was opened on another freeze or selection record")
    else:
        check_paths(args)
        auth = XS.study_auth(reading=reading)
    return auth, XS.verify(auth)


# ------------------------------------------------------------------------------------------------
# A confirmation run
# ------------------------------------------------------------------------------------------------
def sealed_fields(fr: dict, job: str, points: dict, selection_sha: str, auth) -> dict:
    """What a confirmation run's manifest names besides a tuning run's."""
    arms, seeds = [a for a, p in points.items() if p is None], fr["budget"]["jobs"][job]["fits"] // len(points)
    return dict(points=points, selection_sha256=selection_sha, opening=auth.row_id, fits_dropped=len(arms) * seeds)


def given_up(rows: list[dict], job: str, opening: str) -> bool:
    """Does a ledger row after the opening record that the job is not run (any further) for lack of budget? It is a
    row by hand, `abandoned`, of 0 USD (`abandon`), and the last one of the job: a later reservation takes it back.
    The cancelled reservation of a pod that did not start is another thing: it closes a row."""
    after = rows[next(i for i, r in enumerate(rows) if r["row_id"] == opening) + 1:]
    mine = [r for r in after if r.get("kind") == "exploration" and (r.get("config") or {}).get("job") == job]
    return bool(mine) and mine[-1]["status"] == "abandoned" and "closes" not in mine[-1] and mine[-1].get("usd") == 0 \
        and not any((r.get("config") or {}).get("job") == job for r in LG.open_reservations(rows))


def confirm(args, fr: dict, freeze_sha: str, launch: dict, shard: int, nshards: int) -> None:
    job, (auth, row) = args.job, authorisation(args)
    points = points_of(read_selection(args, freeze_sha), fr, job)
    fits = confirm_fits(fr, job, points)
    who = [{k: f[k] for k in ("env", "arm", "seed")} for f in fits]
    if not args.smoke and who != [f for f in EL.BY_NAME[job].fits() if points[f["arm"]]]:
        raise SystemExit("the freeze's fits are not the ledger's")
    if job not in row["config"]["jobs"]:
        raise SystemExit(f"{job} was not opened: {row['config'].get('not_opened')}")
    if given_up(merged_rows(args), job, auth.row_id):
        raise SystemExit(f"{job} was given up for lack of budget")
    if EL.fits_left(merged_rows(args), job) == 0:
        raise SystemExit(f"{job} is closed with all its fits: none is made again, a merge may have read them")
    XS.check_seeds("confirm", list(dict.fromkeys(f["seed"] for f in fits)), auth)
    run_job(args, fr, freeze_sha, launch, shard, nshards, fits,
            lambda: World(fr, fr["budget"]["jobs"][job]["env"], args.smoke, auth),
            **sealed_fields(fr, job, points, XF.sha256(args.selection), auth))


def abandon(args, fr: dict, plan: dict | None) -> None:
    """After the opening nothing is cut: a job is given up only when the cap refuses its reservation, with no other
    reservation open that could still free money. Writes the ledger row that `merge` reads."""
    path, job, g = ledger_path(args), args.job, EL.programme()
    if job not in confirmation_jobs(fr) or plan is None:
        raise SystemExit(f"--stage abandon needs --plan and a --job of {confirmation_jobs(fr)}")
    with LG.locked(path):
        rows = LG.budget_rows(path)
        opened = XS._openings(rows)
        if len(opened) != 1 or job not in opened[0]["config"]["jobs"]:
            raise SystemExit(f"{job} was not opened")
        check_plan_current(plan, rows)
        if XS.repairs(rows):
            raise SystemExit("a repair of the merge was recorded: no job changes its state any more")
        if LG.open_reservations(rows):
            raise SystemExit("a reservation is open: close its run first, it may leave enough")
        if given_up(rows, job, opened[0]["row_id"]) or plan["jobs"][job]["status"] != "to run":
            raise SystemExit(f"{job} is given up already, or {plan['jobs'][job]['status']!r} in the plan")
        try:
            LG.admit(rows, plan["jobs"][job]["estimate_usd"], g.cap, g.reserve_factor, g.max_reservation)
        except LG.BudgetExceeded as e:
            why = str(e)
        else:
            raise SystemExit(f"{job} still fits under the cap: it is not given up")
        j = EL.BY_NAME[job]
        row = LG.enter_billed(j.run_id, job, "abandoned", gpu_hours=0.0, usd=0.0, outcome=None, commit=R.commit_id(),
                              config=dict(job=job, plan_sha256=plan["sha256"]), seeds=list(j.seeds),
                              data=dict(streams=j.streams()), reason=f"lack of budget after the opening: {why}", path=path)
    print(f"{job}: given up for lack of budget (row {row['row_id']}). Merge the ledger on v2 before the merge")


# ------------------------------------------------------------------------------------------------
# The merge: the first reader of the results
# ------------------------------------------------------------------------------------------------
def verify_sealed(w: World, f: dict, r: dict, manifest: str, keys: np.ndarray) -> list[str]:
    """Why the record of a sealed fit cannot be used. The divergence is worked out again from its logs and evaluations.
    A reason names a check, never an outcome."""
    lab, n = label_of(f), w.n_updates
    evals = {e: x for e, x in zip((w.env.name, "negative"), (r["evaluation"], r["other_signal"])) if x is not None}
    if r["ident"] != fit_ident(w, f, manifest) or not len(r["logs"]) == r["tape"]["blocks"] == n \
            or set(evals) != set(w.signals(f["arm"])):
        return [f"{lab}: another fit's record, or not whole"]
    d = next((d for u, lg in enumerate(r["logs"]) if (d := update_divergence(lg, u))), None) \
        or evaluation_divergence(list(evals.values()), n)
    if (r["diverged"], r["divergence"]) != (bool(d), d):
        return [f"{lab}: its outcome flags do not follow from its numbers"]
    if d:
        return []
    out = []
    if not R._finite_tree(r["params"]) or not all(np.isfinite(np.asarray(v)).all() for lg in r["logs"] for v in lg.values()):
        out.append(f"{lab}: numbers that no flag explains")
    for e, x in evals.items():
        out += check_eval(w, x, keys, f"{lab} ({e} signal)")
    return out


def measures_of(w: World, f: dict, r: dict, immediate: float | None) -> dict:
    """One seed's values of an arm's record in `per_seed.json` (plan, 8.2). A diverged seed has the immediate rule's IS
    on the same set, and no policy to measure."""
    sim, fields = r["simulator"], EA.arm_fields(f["arm"], w.env.name)
    out = dict(diverged=r["diverged"], infrastructure_retries=r["meta"]["infrastructure_retries"],
               **{k: sim[k] + sim[f"train_{k}"] for k in ("bad_price_episodes", "gross_cap_episodes")})
    if r["diverged"]:
        return dict(out, is_bp=immediate, by_deadline_bp=dict.fromkeys(EA.DEADLINES), **dict.fromkeys(fields))
    x = r["evaluation"]
    d = T.parents_np(x["parents"])
    m = {k: float(np.sum(v, dtype=np.float64)) for k, v in x.get("measures", {}).items()}
    more = {f"{p}_bp": T.pooled_is(d, part=k) for p, k in (("cost", "cost"), ("timing", "timing"), ("surcharge", "state"))}
    if "expensive_share" in fields:
        more["expensive_share"] = m["expensive"] / float(d["notional"][d["scored"]].sum())
    if "other_signal_is_bp" in fields:
        more["other_signal_is_bp"] = is_bp(r["other_signal"])
    for k in ("above", "below"):
        if f"upper_share_b_{k}" in fields:
            more[f"upper_share_b_{k}"] = m[f"upper_{k}"] / m[f"upper_{k}_n"] if m[f"upper_{k}_n"] else math.nan
    return dict(out, is_bp=T.pooled_is(d), **more, by_deadline_bp={
        h: T.pooled_is(d, d["slices"] == int(h) * w.be.L) for h in EA.DEADLINES})


def columns(rows: list[dict]) -> dict:
    """Seeds' values as an arm's record: one list per field, in the order of the seeds."""
    return {k: {h: [r[k][h] for r in rows] for h in v} if isinstance(v, dict) else [r[k] for r in rows]
            for k, v in rows[0].items()}


def find_runs(args, fr: dict, freeze_sha: str, selection: dict, auth, jobs: list[str], world) -> dict:
    """{job: (directory, its manifest, its planned fits)} of --runs. Refused: a run of another experiment."""
    out = {}
    for d in args.runs:
        man = json.loads((d / "manifest.json").read_text())
        job = man["job"]
        if job not in jobs or job in out:
            raise SystemExit(f"{d}: {job} was not opened, or is there twice")
        points = points_of(selection, fr, job)
        fits, w = confirm_fits(fr, job, points), world(fr["budget"]["jobs"][job]["env"])
        want = manifest_of(w, job, freeze_sha, fits, auth.code_sha256, **sealed_fields(fr, job, points, XF.sha256(args.selection), auth))
        want = json.loads(json.dumps(R.clean(want), default=str))
        # the normaliser's last bits depend on the hardware, which need not be this machine's
        if bad := [k for k in {*want, *man} - {"environment", "normaliser"} if man.get(k) != want.get(k)]:
            raise SystemExit(f"{d} is of another experiment: {sorted(bad)}")
        out[job] = d, man, fits
    return out


def missing_files(fr: dict, rows: list[dict], opened: dict, fits_of, runs: dict[str, Path]) -> list[str]:
    """The planned files that are not there, by name, before any is read. `opened`: the opening row; `fits_of(job)`: its
    planned fits; `runs`: {job: directory}. A job that was given up lacks nothing but its finished fits' directory.
    Refused: a fit that was not planned."""
    out = []
    for j in opened["config"]["jobs"]:
        stopped, fits = given_up(rows, j, opened["row_id"]), fits_of(j)
        if j not in runs:
            if not stopped:
                out.append(f"{j}: no run")
            elif EL.fits_left(rows, j) < len(EL.BY_NAME[j].fits()):
                out.append(f"{j}: the ledger has finished fits of it, which are disclosed: pass its run")
            continue
        raw, names = runs[j] / "raw", {f"fit_{label_of(f)}.pkl" for f in fits}
        if extra := {p.name for p in raw.glob("fit_*.pkl")} - names:
            raise SystemExit(f"{runs[j]}: fits that were not planned: {sorted(extra)[:3]}")
        if not stopped:
            names |= {f"references_s{s}.pkl" for s in reference_seeds(fr, fits)}
            out += [f"{j}: {n}" for n in sorted(names) if not (raw / n).is_file()]
    return out


def repair(args, fr: dict) -> None:
    """The ledger row of a repaired merge or report (protocol, section 11), with the digests of every result file. After it
    no fit runs any more, so every planned file must be there."""
    rows, opened = merged_rows(args), XS._openings(merged_rows(args))
    if len(opened) != 1 or not args.reason:
        raise SystemExit("--stage repair needs the one opening, and --reason: what was wrong, and which numbers it changes")
    if not args.smoke:
        check_paths(args)
    runs, selection = {}, json.loads(args.selection.read_text())
    for d in args.runs:
        job = json.loads((d / "manifest.json").read_text())["job"]
        if job in runs or job not in opened[0]["config"]["jobs"]:
            raise SystemExit(f"{d}: {job} was not opened, or is there twice")
        runs[job] = d
    if missing := missing_files(fr, rows, opened[0], lambda j: confirm_fits(fr, j, points_of(selection, fr, j)), runs):
        raise SystemExit("\n".join([f"no repair: {len(missing)} planned files are missing, and nothing is fitted after it:", *missing[:10]]))
    files = {j: XS.result_files(d) for j, d in runs.items()}
    row = XS.write_repair(files, args.reason, *([ledger_path(args), args.freeze] if args.smoke else []))
    print(f"repair {row['row_id']}: code {row['replaced']['code_sha256'][:12]} -> {row['repaired']['code_sha256'][:12]}, "
          f"{sum(map(len, files.values()))} files unchanged" + ("" if args.smoke else ". It works once it is on v2, with the code"))


def merge(args, fr: dict, freeze_sha: str, plan: dict | None) -> None:
    """One merge, after the last planned fit. First that every planned file is there, by name; only then is a result
    read. Writes per_seed.json and disclosures.json, and the ledger row that closes the attempt. Under a repair row it
    runs again, on the same files; every record then names the freeze and the code of the opening."""
    rows, out = merged_rows(args), args.out
    if not XS._openings(rows):
        write_stop(args, fr, freeze_sha, plan)
        return
    auth, row = authorisation(args, reading=True)
    freeze_sha = XS.opened_freeze(row, args.freeze)
    selection, opened = read_selection(args, freeze_sha), row["config"]
    jobs, primary = opened["jobs"], fr["arms"]["primary"]
    world = functools.lru_cache(maxsize=None)(lambda env: World(fr, env, args.smoke, auth))
    runs = find_runs(args, fr, freeze_sha, selection, auth, jobs, world)
    stopped = [j for j in jobs if given_up(rows, j, auth.row_id)]
    if missing := missing_files(fr, rows, row, lambda j: confirm_fits(fr, j, points_of(selection, fr, j)), {j: r[0] for j, r in runs.items()}):
        raise SystemExit("\n".join([f"no merge: {len(missing)} planned files are missing:", *missing[:10]]))
    have = {j: XS.result_files(d) for j, (d, *_) in runs.items()}
    if auth.repair and have != XS.repairs(rows)[-1]["files"]:
        raise SystemExit("no merge: the files of the fits and evaluations are not those the repair names")
    XS.check_files(rows, have, every=bool(auth.repair) or not args.smoke)

    reasons, tapes, pools, refs, values, fits_said, files = [], {}, {}, {}, {}, [], {}

    def same_set(seed, x, what):  # q, B and the schedule of a seed's set: every arm, rule, environment and job
        x = dict(parents={k: x["parents"][k] for k in R.TAPE_FIELDS})
        if not _same_tape(tapes.setdefault(seed, x), x):
            reasons.append(f"{what}: not on the orders and prices of the seed's other evaluations")

    def same_pool(key, digest, what):
        if pools.setdefault(key, digest) != digest:
            reasons.append(f"{what}: its training pool is not the one of the seed's other fits")

    for j in (j for j in jobs if j in runs):
        d, man, fits = runs[j]
        w, md, host = world(fr["budget"]["jobs"][j]["env"]), R.jdigest(man), json.dumps(man["environment"], sort_keys=True)
        files[j] = {"manifest.json": XF.sha256(d / "manifest.json")}
        refs[j] = {}

        def read(name, d=d, j=j):
            files[j][name] = XF.sha256(d / "raw" / name)
            return C.load(d / "raw" / name)
        for s in reference_seeds(fr, fits):
            if not (d / "raw" / f"references_s{s}.pkl").is_file():
                continue  # of a job that was given up
            r, keys = read(f"references_s{s}.pkl"), R.planned_keys(w.evaluation_set(s))
            if r["ident"] != references_ident(w, md, s) or set(r["results"]) != set(fr["references"][w.env.name]):
                reasons.append(f"{j}: the reference rules of seed {s} are another run's")
                continue
            for rule, x in r["results"].items():
                if bad := check_eval(w, x, keys, f"{j} {rule} s{s}"):
                    reasons += bad
                    continue
                same_set(s, x, f"{j} {rule} s{s}")
                refs[j][s] = dict(refs[j].get(s, {}), **{rule: is_bp(x)})
        for f in fits:
            lab, s = label_of(f), f["seed"]
            if not (d / "raw" / f"fit_{lab}.pkl").is_file():
                continue
            r = read(f"fit_{lab}.pkl")
            if bad := verify_sealed(w, f, r, md, R.planned_keys(w.evaluation_set(s))):
                reasons += bad
                continue
            same_pool((s, host), [r["tape"][k] for k in "qB"], lab)  # digests: comparable on one kind of hardware
            same_pool((s, host, w.env.name), r["tape"]["y"], lab)
            if not r["diverged"]:
                for x in (r["evaluation"], r["other_signal"]):
                    if x is not None:
                        same_set(s, x, lab)
            rule = refs[j].get(s) or (refs.get("C1", {}).get(s) if w.env.name == "positive" else None) or {}
            values[j, f["arm"], s] = measures_of(w, f, r, rule.get("immediate"))
            x = r["other_signal"] if not r["diverged"] else None
            fits_said.append(dict(f, job=j, diverged=r["diverged"], divergence=r["divergence"], simulator=dict(
                r["simulator"], **({f"other_signal_{k}_episodes": x[v] for k, v in (("gross_cap", "gross_bound"), ("bad_price", "px_bad"))}
                                   if x else {})), **{k: r["meta"][k] for k in (
                    "infrastructure_retries", "train_s", "evaluation_s", "sim_hours_per_s", "reservation")}))
    if reasons:
        raise SystemExit("\n".join(["no merge:", *reasons[:10]]))

    states = {j: opened["not_opened"].get(j) or ("incomplete" if j in stopped else "complete") for j in confirmation_jobs(fr)}
    if states["C1"] != "complete" and states["C4"] == "complete":  # nothing to compare it with
        states["C4"] = "incomplete"
    envs, attribution = {}, None
    for j in (j for j in jobs if states[j] == "complete"):
        fits, env = runs[j][2], fr["budget"]["jobs"][j]["env"]
        seeds, arms = (list(dict.fromkeys(f[k] for f in fits)) for k in ("seed", "arm"))
        rec = dict(seeds=seeds, arms={a: columns([values[j, a, s] for s in seeds]) for a in arms})
        if set(arms) == set(primary):
            envs[env] = dict(rec, references={k: [refs[j][s][k] for s in seeds] for k in fr["references"][env]})
        else:
            attribution = rec
    ps = per_seed_record(args, freeze_sha, None, states, opened["dropped_arms"], envs, attribution, selection["tuning"],
                         dict(row_id=auth.row_id, jobs=jobs))
    for x in fits_said:
        if states[x["job"]] != "complete":
            x["values"] = values[x["job"], x["arm"], x["seed"]]
    said = disclosures(args, ps, files=files, fits=fits_said, repairs=[{k: r[k] for k in (
        "row_id", "reason", "replaced", "repaired")} for r in XS.repairs(rows)], unused_references={
        j: {str(s): v for s, v in refs[j].items()} for j in refs if refs[j] and states[j] != "complete"})
    write_merge(args, fr, ps, said, auth.repair)
    LG.append(dict(kind="confirmation_result", run_id=row["run_id"], commit="test" if args.smoke else R.commit_id(), config={},
                   seeds=row["seeds"], data={}, gpu_hours=0.0, usd=0.0, status="merged", opens=auth.row_id, repair=auth.repair, outcome=dict(
                       {f"{n}_sha256": XF.sha256(out / f"{n}.json") for n in ("per_seed", "disclosures")}, jobs=states)), ledger_path(args))
    print(f"{'NOT A RESULT: ' if args.smoke else ''}merged into {out}: " + ", ".join(f"{j} {v}" for j, v in states.items()))


def per_seed_record(args, freeze_sha, stop, jobs, dropped, envs, attribution, tuning, opening) -> dict:
    return dict(schema=EA.SCHEMA, kind="smoke" if args.smoke else "confirmation", freeze_sha256=freeze_sha,
                selection_sha256=XF.sha256(args.selection) if args.selection.is_file() else None, stop=stop, jobs=jobs,
                dropped_arms=dropped, environments=envs, attribution=attribution, tuning=tuning, opening=opening)


def disclosures(args, ps: dict, **more) -> dict:
    """What the paper has to say besides: every fit with its divergence, simulator flags and restarts apart, its times,
    the digests of the files read, and the values of the finished fits of a job that is not complete."""
    return dict(schema=SCHEMA, note=NOTE if args.smoke else None, **{k: ps[k] for k in (
        "kind", "freeze_sha256", "selection_sha256", "stop", "jobs", "dropped_arms", "opening")}, **more)


def write_merge(args, fr: dict, ps: dict, said: dict, repair: str | None = None) -> None:
    """Both files, once: a merge that was cut short may write the same again, nothing else; a repaired merge keeps the
    files before it beside the new ones. The analysis must accept the first (a smoke file it always refuses)."""
    if not args.smoke:
        EA.validate(ps, fr)
    new = {args.out / "per_seed.json": ps, args.out / "disclosures.json": said}
    for f, x in new.items():
        if f.exists() and json.loads(f.read_text()) != json.loads(json.dumps(x)):
            if not repair:
                raise SystemExit(f"{f} exists and differs: there is one merge")
            XS.keep(f, repair)
    for f, x in new.items():
        put_json(f, x)


def write_stop(args, fr: dict, freeze_sha: str, plan: dict | None) -> None:
    """The record of a study that ended before the opening: the selection's stop, or a plan that cannot pay C1 and C2."""
    selection = read_selection(args, freeze_sha) if args.selection.is_file() else None
    stop = selection and selection["stop"]
    if not stop and plan is not None and not plan["confirmation_payable"]:
        if not args.smoke:
            check_plan_current(plan, LG.budget_rows(ledger_path(args)))
        stop = "not_paid"
    if not stop:
        raise SystemExit("the confirmation was not opened, and nothing says that the study has stopped")
    if args.runs:
        raise SystemExit(f"the study stopped before the opening ({stop}): it has no confirmation runs")
    tuning = selection["tuning"] if selection else dict(points=[], selected=[], validation=None)
    ps = per_seed_record(args, freeze_sha, stop, dict.fromkeys(confirmation_jobs(fr), "not_opened"), [], {}, None, tuning, None)
    write_merge(args, fr, ps, disclosures(args, ps))
    print(f"{'NOT A RESULT: ' if args.smoke else ''}the study stopped before the opening ({stop}): {args.out / 'per_seed.json'}")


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
    ap.add_argument("--stage", required=True, choices=("draft", "freeze", "bench", "tune", "status", "select", "open", "confirm", "abandon", "repair", "merge"))
    ap.add_argument("--out", type=Path, default=None, help="the run's directory; draft, select: the file to write")
    ap.add_argument("--freeze", type=Path, default=LG.REPO / XS.FREEZE)
    ap.add_argument("--smoke", action="store_true", help="smoke scale, test root; the only runs a draft allows")
    ap.add_argument("--job", default=None, help="tune: E1a, E2 or E1b; confirm, abandon: C1 to C4 (it fixes environment, arms and fits)")
    ap.add_argument("--plan", type=Path, default=None, help="the budget plan the reservation was made from")
    ap.add_argument("--reservation", default=None, help="ledger row of the run's reservation")
    ap.add_argument("--selection", type=Path, default=LG.REPO / XS.SELECTION, help="the selection record: lets E2, E1b start, and gives the confirmation its points")
    ap.add_argument("--dead-launch", default=None, help="tune, confirm: the LAUNCH_ID of a killed launch to take over from")
    ap.add_argument("--runs", type=Path, nargs="+", default=[], help="select: finished tuning runs; merge: the confirmation's")
    ap.add_argument("--ledger", type=Path, default=None, help="with --smoke: the ledger of a rehearsal of the confirmation")
    ap.add_argument("--reason", default=None, help="repair: what was wrong, and which numbers it changes")
    ap.add_argument("--open-the-confirmation", action="store_true", help="open: there is one attempt, published whatever it gives")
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
    if args.stage not in ("tune", "confirm") and nshards != 1:
        raise SystemExit(f"--stage {args.stage} is one process")
    if nshards > 1 and "LAUNCH_ID" not in os.environ:
        raise SystemExit("NSHARDS > 1 needs LAUNCH_ID, one fresh value for every shard of a launch")
    if args.out is None:
        own = dict(select=XS.SELECTION, merge=XS.STUDY, freeze=XS.FREEZE)
        if args.stage not in ("open", "abandon", "repair"):
            if args.stage not in own or args.smoke:
                raise SystemExit(f"--stage {args.stage} needs --out")
            args.out = LG.REPO / own[args.stage]
    plan = EL.load_plan(args.plan) if args.plan else None
    if args.stage == "draft":
        if plan is None:
            raise SystemExit("--stage draft needs --plan")
        put_json(args.out, draft_freeze(plan))
        return 0
    if args.stage == "freeze":
        if plan is None:
            raise SystemExit("--stage freeze needs --plan")
        put_json(args.out, frozen_freeze(plan))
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
    if args.stage == "open":
        open_confirmation(args, fr, freeze_sha, plan)
        return 0
    if args.stage == "abandon":
        abandon(args, fr, plan)
        return 0
    if args.stage == "repair":
        repair(args, fr)
        return 0
    if args.stage == "merge":
        merge(args, fr, freeze_sha, plan)
        return 0
    if args.stage == "tune":
        job_fits(fr, args.job)  # an unknown job, before anything else
    if not args.smoke:
        if plan is None:
            raise SystemExit(f"--stage {args.stage} needs --plan and --reservation")
        check_reservation(args.reservation, args.job, plan, nshards)
    elif gpu:
        check_reservation(args.reservation, "E0", plan, nshards)
    if args.stage == "confirm":
        confirm(args, fr, freeze_sha, launch, shard, nshards)
        return 0
    if not args.smoke:
        check_order(fr, args.job, json.loads(args.selection.read_text()) if args.selection.exists() else None, freeze_sha)
    tune(args, fr, freeze_sha, launch, shard, nshards)
    return 0


if __name__ == "__main__":
    sys.exit(main())
