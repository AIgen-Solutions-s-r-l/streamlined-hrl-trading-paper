#!/usr/bin/env python
"""M1 campaign: ELTRA, two-level and three-level HRL, flat RL, ablations and the v1 baselines on
the JAX port of the v1 simulator, with paired seeds and a frozen test split.

    uv run python run_campaign.py --scale smoke --out ../../results/m1/<run-id>/
    uv run python run_campaign.py --scale full  --out ../../results/m1/<run-id>/
    uv run python run_campaign.py --scale full  --cost-scale 2.0 --out ../../results/m1/<run-id>/
    uv run python run_campaign.py --scale smoke --bars consistent --out ../../results/m1/<run-id>/

--cost-scale multiplies every cost component (half spread, impact, fee) for the whole campaign:
training, validation, selection and test. The protocol's cost-sensitivity analyses (0.5x, 2x)
are separate campaigns with the same seeds and splits (docs/protocol-m1.md Sec. 8).

--bars sets the bar convention of the transformed scenarios for the whole campaign (every path
generator): "v1" (default, the frozen protocol) or "consistent" (the replication of amendment A9,
whose commands are in docs/protocol-m1.md, A9 item 8).
Phases run separately must all receive the same value; select, b and merge check it against raw/.

Phases
  A  (sharded by seed)  ELTRA per seed; every learned arm x tuning config x seed trained in one
                        vmapped, jitted program per arm; validation evaluation of every config.
  -  (main process)     config selection per arm on validation only (mean primary endpoint over
                        seeds); the test split has not been touched.
  B  (sharded by seed)  test evaluation of the selected config of each arm and of the baselines.
  C  (main process)     merge, compute accounting, latency, summary table, paired analysis.

With more than one visible GPU, phases A and B run one worker process per GPU
(CUDA_VISIBLE_DEVICES=i), each with a disjoint subset of seeds. On CPU everything runs in-process.
On machines that each hold one GPU (tools/runpod_run.py), the phases can be run separately:
--phase a / b with --shard-seeds and --shard-tag on each machine, --phase select and --phase merge
once, on the union of the shards' outputs (docs/m1-sizing.md, "Running the campaign").

The smoke scale only checks that the pipeline runs end to end: its output is not a result.
The full scale is a proposal; the campaign may run only after docs/protocol-m1.md is frozen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from m1 import analysis, arms as A, baselines as BL, eltra as E, market as M  # noqa: E402
from m1.config import (BARS, SCALES, SCENARIOS, CostConfig, N_REGIMES, check_bars,  # noqa: E402
                       scenario_arrays, to_dict, v1_sim_params)
from m1.metrics import episode_metrics, run_summary  # noqa: E402
from m1.nets import count as count_params  # noqa: E402
from m1.profiling import (device_info, eltra_forward_flops, latency,  # noqa: E402
                          policy_forward_flops)

CAMPAIGN_SEED = 20261217
# Protocol constants (docs/protocol-m1.md): stated before any outcome is seen.
PRIMARY = "net_return"
MIN_RELEVANT_EFFECT = 0.005  # 0.5 percentage points of 30-day net return
NI_MARGIN = 0.0025  # 0.25 percentage points: hrl2 non-inferior to hrl3
TEST_CHUNK = 512  # episodes per test-generation key; part of the definition of the test split
FAMILY = [("hrl2", "flat", "superiority"), ("hrl2", "hrl3", "noninferiority"),
          ("hrl2", "hrl2_no_eltra", "superiority"), ("hrl2", "hrl2_no_skb", "superiority"),
          ("hrl2", "buy_and_hold", "superiority")]


# ----------------------------------------------------------------------------------------------
def log(msg: str, out: Path | None = None) -> None:
    line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    if out is not None:
        with open(out / "logs" / f"campaign{os.environ.get('M1_SHARD_TAG', '')}.log", "a") as f:
            f.write(line + "\n")


def to_np(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, tree)


def save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(to_np(obj), f)


def load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=HERE, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:  # noqa: BLE001
            return None
    commit = run("rev-parse", "HEAD")
    if commit is None and os.environ.get("SOURCE_COMMIT"):
        # a `git archive` of the commit (tools/runpod_run.py): no .git, clean by construction
        return dict(commit=os.environ["SOURCE_COMMIT"], dirty=False, branch=None,
                    source="git archive")
    return dict(commit=commit, dirty=bool(run("status", "--porcelain", ".")),
                branch=run("rev-parse", "--abbrev-ref", "HEAD"))


def build(scale_name: str, overrides: dict):
    sc = SCALES[scale_name]
    if overrides.get("seeds"):
        sc = replace(sc, seeds=overrides["seeds"])
    sim = v1_sim_params()
    scen = {k: jnp.asarray(v) for k, v in scenario_arrays(sim).items()}
    # read by market.simulate_scenarios, through which every path of the campaign is generated
    scen["bars"] = check_bars(overrides.get("bars", "v1"))
    cost_scale = float(overrides.get("cost_scale") or 1.0)
    if not (np.isfinite(cost_scale) and cost_scale >= 0.0):
        raise ValueError(f"cost scale must be finite and >= 0, got {cost_scale}")
    # every cost component (half spread, impact, fee) is multiplied by cost_multiplier
    # (m1/execution.py, hour_step); the default 1.0 is the primary analysis
    setup = A.Setup(sim, scen, sc.env, CostConfig(cost_multiplier=cost_scale), sc.ppo, sc.eltra)
    return sc, setup


def layout(n_per: int) -> jnp.ndarray:
    return jnp.repeat(jnp.arange(len(SCENARIOS)), n_per)


def stack(trees):
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *trees)


def take(tree, idx):
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def seed_keys(root, s: int) -> dict:
    return dict(
        eltra_train=jax.random.fold_in(M.split_key(root, "eltra_train"), s),
        eltra_calib=jax.random.fold_in(M.split_key(root, "eltra_calib"), s),
        eltra_model=jax.random.fold_in(jax.random.fold_in(root, 7), s),
        rl_data=jax.random.fold_in(M.split_key(root, "rl_train"), s),
        policy=jax.random.fold_in(jax.random.fold_in(root, 99), s),
        baseline_policy=jax.random.fold_in(jax.random.fold_in(root, 98), s),
    )


def eltra_fwd_flops(ecfg) -> int:
    return eltra_forward_flops(ecfg.window, ecfg.n_features, ecfg.hidden, ecfg.layers,
                               E.n_outputs(ecfg))


def analytic_train_flops(spec, params_one, sc, nu: int) -> dict:
    """Analytic FLOPs of one training run: rollout forward passes of every level, PPO epochs
    (forward + backward ~ 3 forward per sample and epoch) and ELTRA inference (one window per
    env-step) for arms that use ELTRA. Element-wise work and the simulator are not counted."""
    steps = nu * sc.n_envs * sc.env.horizon
    pol = 0
    for lv in A.level_names(spec):
        dec = steps // A.level_interval(lv, sc.env)
        pol += dec * policy_forward_flops(params_one[lv]) * (1 + 3 * sc.ppo.epochs)
    el = steps * eltra_fwd_flops(sc.eltra) if spec.uses_eltra else 0
    return dict(policy=pol, eltra_inference=el, total=pol + el)


def require_bars(want: str, recorded: dict, path: Path) -> None:
    """Stop if an output of an earlier phase was made with another bar convention (files written
    before the option existed carry no record: they are "v1")."""
    got = recorded.get("bars", "v1")
    if got != want:
        raise SystemExit(f"{path} was produced with --bars {got}, this phase runs --bars {want}")


def n_updates(sc) -> int:
    per = sc.n_envs * sc.env.horizon
    return max(1, sc.env_steps // per)


# ----------------------------------------------------------------------------------------------
# Phase A: ELTRA + RL training + validation
# ----------------------------------------------------------------------------------------------
def phase_a(sc, setup, seeds: list[int], arms: list[str], out: Path, tag: str) -> None:
    root = jax.random.PRNGKey(CAMPAIGN_SEED)
    ks = [seed_keys(root, s) for s in seeds]
    ecfg, env = sc.eltra, sc.env
    thr: dict = {}

    # --- ELTRA, vmapped over seeds -------------------------------------------------------------
    def banks(k_train, k_calib):
        tb = M.make_eltra_bank(k_train, ecfg.train_paths, setup.sim, setup.scen, env, ecfg)
        cb = M.make_eltra_bank(k_calib, ecfg.calib_paths, setup.sim, setup.scen, env, ecfg)
        return tb.feats, tb.y, tb.regime, cb.feats, cb.y, cb.regime

    lo = E.FEATURE_LOOKBACK + ecfg.window - 1
    hi_idx = M.n_bars(env) - 1  # = make_bank's hi for paths of n_bars + target_horizon bars

    def train_eltra(k_model, tf, ty, tr, cf, cy, cr):
        tb = E.Bank(tf, ty, tr, lo, hi_idx)
        cb = E.Bank(cf, cy, cr, lo, hi_idx)
        st, lg = E.train(k_model, tb, cb, ecfg)
        return st, M.fit_normalizer(tb), lg

    kt = jnp.stack([k["eltra_train"] for k in ks])
    kc = jnp.stack([k["eltra_calib"] for k in ks])
    km = jnp.stack([k["eltra_model"] for k in ks])
    gen = jax.jit(jax.vmap(banks))
    t0 = time.perf_counter()
    bank_arrays = jax.block_until_ready(gen(kt, kc))
    t_gen = time.perf_counter() - t0
    tr_fn = jax.jit(jax.vmap(train_eltra))
    t0 = time.perf_counter()
    tr_c = tr_fn.lower(km, *bank_arrays).compile()
    t_comp = time.perf_counter() - t0
    t0 = time.perf_counter()
    eltra_states, norms, elog = jax.block_until_ready(tr_c(km, *bank_arrays))
    t_train = time.perf_counter() - t0
    samples = len(seeds) * (ecfg.steps + ecfg.conf_steps) * ecfg.batch
    thr["eltra"] = dict(seeds=len(seeds), steps=ecfg.steps, conf_steps=ecfg.conf_steps,
                        batch=ecfg.batch, samples=samples, wall_s=t_train, compile_s=t_comp,
                        bank_generation_s=t_gen, samples_per_s=samples / t_train,
                        flops_forward_per_window=eltra_fwd_flops(ecfg),
                        flops_total_analytic=len(seeds) * (ecfg.steps + ecfg.conf_steps)
                        * ecfg.batch * 3 * eltra_fwd_flops(ecfg))
    log(f"ELTRA: {samples} samples in {t_train:.1f}s ({samples / t_train:,.0f}/s), "
        f"compile {t_comp:.1f}s, banks {t_gen:.1f}s", out)
    del bank_arrays

    # ELTRA out-of-sample diagnostics on a validation bank (not the test split)
    vb_key = jax.random.fold_in(M.split_key(root, "validation"), 1000)
    vb = M.make_eltra_bank(vb_key, max(8, ecfg.calib_paths), setup.sim, setup.scen, env, ecfg)
    ediag = [to_np(E.evaluate(take(eltra_states, i), vb, ecfg, jax.random.PRNGKey(5)))
             for i in range(len(seeds))]
    # the same diagnostics, on the same windows, within each scenario (additive: A9)
    vb_scen = M.eltra_bank_scenarios(vb_key, max(8, ecfg.calib_paths), setup.scen)
    ediag_scen = [E.evaluate_by_scenario(take(eltra_states, i), vb, vb_scen,
                                         [s.name for s in SCENARIOS], ecfg, jax.random.PRNGKey(5))
                  for i in range(len(seeds))]
    save(dict(seeds=seeds, states=eltra_states, norms=norms, log=elog, diag=ediag,
              diag_by_scenario=ediag_scen, bars=setup.scen["bars"]),
         out / "raw" / f"eltra{tag}.pkl")

    # --- RL arms ---------------------------------------------------------------------------------
    nu = n_updates(sc)
    lrs = list(sc.lrs)
    runs = [(si, ci) for si in range(len(seeds)) for ci in range(len(lrs))]
    data_keys = jnp.stack([ks[si]["rl_data"] for si, _ in runs])
    pol_keys = jnp.stack([ks[si]["policy"] for si, _ in runs])
    lr_arr = jnp.array([lrs[ci] for _, ci in runs], jnp.float32)
    ent_arr = jnp.full((len(runs),), sc.ppo.ent_coef, jnp.float32)
    e_runs = take(eltra_states, jnp.array([si for si, _ in runs]))
    n_runs = take(norms, jnp.array([si for si, _ in runs]))
    val_ids = layout(sc.val_paths_per_scenario)
    val_key = M.split_key(root, "validation")

    for arm in arms:
        spec = A.ARMS[arm]
        # bound the memory of ELTRA inference inside the vmapped program (results unchanged)
        setup_r = replace(setup, eltra_chunk=max(256, 32768 // len(runs)))
        train = A.make_train(spec, setup_r, sc.n_envs, nu)
        vt = jax.jit(jax.vmap(train))
        args = (data_keys, pol_keys, lr_arr, ent_arr, e_runs, n_runs)
        t0 = time.perf_counter()
        comp = vt.lower(*args).compile()
        t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        params, logs = jax.block_until_ready(comp(*args))
        wall = time.perf_counter() - t0
        steps = len(runs) * nu * sc.n_envs * env.horizon
        flops_run = analytic_train_flops(spec, take(params, 0), sc, nu)
        thr[arm] = dict(runs=len(runs), updates=nu, n_envs=sc.n_envs, horizon=env.horizon,
                        env_steps=steps, wall_s=wall, compile_s=t_comp,
                        env_steps_per_s=steps / wall, flops_per_run=flops_run,
                        params={lv: count_params(take(params[lv], 0)) for lv in params},
                        uses_eltra=spec.uses_eltra)
        log(f"{arm}: {steps:,} env-steps in {wall:.1f}s ({steps / wall:,.0f}/s), "
            f"compile {t_comp:.1f}s", out)
        # validation (every config, deterministic policies)
        ev = jax.jit(A.make_eval(spec, setup))
        val = []
        for r, (si, ci) in enumerate(runs):
            hi, _ = ev(take(params, r), take(e_runs, r), take(n_runs, r), val_key, val_ids)
            em = episode_metrics(hi, env.initial_capital)
            val.append(dict(seed=seeds[si], config=ci, lr=lrs[ci], **run_summary(em)))
        save(dict(arm=arm, runs=[(seeds[si], ci) for si, ci in runs], params=params, logs=logs,
                  validation=val, bars=setup.scen["bars"]), out / "raw" / f"train_{arm}{tag}.pkl")
    with open(out / "raw" / f"throughput_a{tag}.json", "w") as f:
        json.dump(thr, f, indent=2)


# ----------------------------------------------------------------------------------------------
# Selection (validation only)
# ----------------------------------------------------------------------------------------------
def select_configs(out: Path, arms: list[str], bars: str = "v1") -> dict:
    sel = {}
    for arm in arms:
        rows = []
        for p in sorted((out / "raw").glob(f"train_{arm}_shard*.pkl")) + sorted(
                (out / "raw").glob(f"train_{arm}.pkl")):
            tr = load(p)
            require_bars(bars, tr, p)
            rows += tr["validation"]
        cfgs = sorted({r["config"] for r in rows})
        # protocol Sec. 12: a non-finite outcome counts as a total loss (-100%), also here
        score = {c: float(np.mean([r[PRIMARY] if np.isfinite(r[PRIMARY]) else -1.0
                                   for r in rows if r["config"] == c])) for c in cfgs}
        best = max(cfgs, key=lambda c: score[c])  # ties: first = smallest learning rate
        sel[arm] = dict(config=best, lr=[r["lr"] for r in rows if r["config"] == best][0],
                        validation_mean_primary=score)
        if bars != "v1":  # the v1 file keeps the format of the original campaigns
            sel[arm]["bars"] = bars
    with open(out / "selection.json", "w") as f:
        json.dump(sel, f, indent=2)
    return sel


# ----------------------------------------------------------------------------------------------
# Phase B: test evaluation
# ----------------------------------------------------------------------------------------------
def _chunks(n: int, size: int):
    return [(i, min(n, i + size)) for i in range(0, n, size)]


def phase_b(sc, setup, seeds: list[int], arms: list[str], out: Path, tag: str, sel: dict) -> None:
    root = jax.random.PRNGKey(CAMPAIGN_SEED)
    env = sc.env
    test_ids = layout(sc.test_paths_per_scenario)
    test_key = M.split_key(root, "test")
    el = load(out / "raw" / f"eltra{tag}.pkl")
    require_bars(setup.scen["bars"], el, out / "raw" / f"eltra{tag}.pkl")
    chunk = TEST_CHUNK
    res: dict = {}
    for arm in arms:
        tr = load(out / "raw" / f"train_{arm}{tag}.pkl")
        require_bars(setup.scen["bars"], tr, out / "raw" / f"train_{arm}{tag}.pkl")
        require_bars(setup.scen["bars"], sel[arm], out / "selection.json")
        ev = jax.jit(A.make_eval(A.ARMS[arm], setup))
        per_seed = {}
        for si, s in enumerate(seeds):
            r = tr["runs"].index((s, sel[arm]["config"]))
            p = take(tr["params"], r)
            st, nm = take(el["states"], si), take(el["norms"], si)
            parts = []
            for a, b in _chunks(test_ids.shape[0], chunk):
                # the episodes of chunk [a, b) are generated from fold_in(test_key, a): the test
                # set is fixed by (CAMPAIGN_SEED, TEST_CHUNK, test_paths_per_scenario)
                hi, _ = ev(p, st, nm, jax.random.fold_in(test_key, a), test_ids[a:b])
                parts.append(episode_metrics(hi, env.initial_capital))
            per_seed[s] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        res[arm] = per_seed
        log(f"test {arm}: done", out)
    for rule in BL.BASELINES:
        ev = jax.jit(BL.make_eval(rule, setup))
        per_seed = {}
        for si, s in enumerate(seeds):
            nm = take(el["norms"], si)
            pk = seed_keys(root, s)["baseline_policy"]
            parts = []
            for a, b in _chunks(test_ids.shape[0], chunk):
                hi, _ = ev(jax.random.fold_in(test_key, a), test_ids[a:b], nm,
                           jax.random.fold_in(pk, a))
                parts.append(episode_metrics(hi, env.initial_capital))
            per_seed[s] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        res[rule] = per_seed
    log("test baselines: done", out)
    save(dict(seeds=seeds, scenario_ids=np.asarray(test_ids), results=res,
              bars=setup.scen["bars"]),
         out / "raw" / f"test{tag}.pkl")


# ----------------------------------------------------------------------------------------------
# Phase C: latency, merge, summary
# ----------------------------------------------------------------------------------------------
def latency_report(sc, setup, out: Path, arms: list[str], tag0: str) -> dict:
    el = load(out / "raw" / f"eltra{tag0}.pkl")
    st = take(el["states"], 0)
    ecfg = sc.eltra
    rep = {}
    w = jnp.zeros((ecfg.window, ecfg.n_features))
    rep["eltra"] = dict(**latency(lambda x: E.skb_outputs(st, x, ecfg.n_regimes), (w,),
                                  sc.latency_reps),
                        flops=eltra_fwd_flops(ecfg),
                        params=E.count_params(st.params))
    from m1.nets import gru_hidden, gru_step  # noqa: PLC0415
    for arm in arms:
        tr = load(out / "raw" / f"train_{arm}{tag0}.pkl")
        p = take(tr["params"], 0)
        dims = A.obs_dims(A.ARMS[arm], ecfg)
        rep[arm] = {}
        for lv in A.level_names(A.ARMS[arm]):
            o = jnp.zeros((dims[lv],))
            h = jnp.zeros((gru_hidden(p[lv]),))
            fn = lambda h, o, q=p[lv]: gru_step(q, h, o)  # noqa: E731
            args = (h, o)
            rep[arm][lv] = dict(**latency(fn, args, sc.latency_reps), flops=policy_forward_flops(p[lv]),
                                params=count_params(p[lv]),
                                interval_hours=A.level_interval(lv, sc.env))
    return rep


def merge_and_summarize(sc, setup, out: Path, arms: list[str], tags: list[str], meta: dict):
    tests = [load(out / "raw" / f"test{t}.pkl") for t in tags]
    for t, r in zip(tags, tests):
        require_bars(setup.scen["bars"], r, out / "raw" / f"test{t}.pkl")
    seeds = sorted(s for t in tests for s in t["seeds"])
    methods = list(tests[0]["results"].keys())
    per = {m: {} for m in methods}
    for t in tests:
        for m in methods:
            per[m].update(t["results"][m])
    scen_ids = tests[0]["scenario_ids"]
    thr: dict = {}
    for t in tags:
        with open(out / "raw" / f"throughput_a{t}.json") as f:
            for k, v in json.load(f).items():
                thr.setdefault(k, []).append(v)
    lat = latency_report(sc, setup, out, arms, tags[0])

    # per-seed, per-scenario summaries
    rows = []
    for m in methods:
        for s in seeds:
            em = per[m][s]
            rows.append(dict(method=m, seed=s, scenario="all", **run_summary(em)))
            for k, scn in enumerate(SCENARIOS):
                mask = scen_ids == k
                rows.append(dict(method=m, seed=s, scenario=scn.name,
                                 **run_summary({q: v[mask] for q, v in em.items()})))
    with open(out / "per_seed.json", "w") as f:
        json.dump(rows, f, indent=1)

    # paired analysis over the declared family (seed = unit). Protocol Sec. 12: a non-finite
    # outcome (failed run) is imputed as a total loss (-100%) and counted.
    n_imputed = {m: int(sum((~np.isfinite(per[m][s][PRIMARY])).sum() for s in seeds))
                 for m in methods}

    def episodes(m):
        return np.nan_to_num(np.stack([per[m][s][PRIMARY] for s in seeds]), nan=-1.0,
                             posinf=-1.0, neginf=-1.0)

    def endpoint(m):
        return episodes(m).mean(1)

    def exposure(m):
        out = {}
        for k in ("mean_weight", "turnover"):
            v = np.array([np.mean(per[m][s][k]) for s in seeds])
            out[k] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
        return out

    comps, raw_p = [], {}
    for a, b, kind in FAMILY:
        if a not in per or b not in per:
            continue
        d = endpoint(a) - endpoint(b)
        key = f"{a} vs {b}"
        c = dict(comparison=key, kind=kind, **analysis.paired_t(d),
                 bootstrap=analysis.crossed_bootstrap(episodes(a), episodes(b), scen_ids),
                 # reporting only (protocol Sec. 7, amendment A4): near-cash policies can be
                 # non-inferior without meaning much, so exposure and turnover sit next to each test
                 exposure={m: exposure(m) for m in (a, b)})
        if kind == "noninferiority":
            c["noninferiority"] = analysis.noninferiority(d, NI_MARGIN)
            raw_p[key] = c["noninferiority"]["p"]
        else:
            raw_p[key] = c["p"]
        comps.append(c)
    adj = analysis.holm(raw_p)
    for c in comps:
        c["p_holm"] = adj[c["comparison"]]
    with open(out / "analysis.json", "w") as f:
        json.dump(dict(primary=PRIMARY, min_relevant_effect=MIN_RELEVANT_EFFECT,
                       ni_margin=NI_MARGIN, family=FAMILY, imputed_episodes=n_imputed,
                       cost_multiplier=setup.cost.cost_multiplier,
                       comparisons=comps), f, indent=2)

    # compute and parameter accounting per method
    eltra_params = lat["eltra"]["params"]
    acct = {}
    for arm in arms:
        t = thr[arm]
        p = sum(t[0]["params"].values())
        acct[arm] = dict(
            policy_params=p, eltra_params=eltra_params if t[0]["uses_eltra"] else 0,
            env_steps_per_run=t[0]["env_steps"] // t[0]["runs"],
            train_wall_s_per_run=sum(x["wall_s"] for x in t) / sum(x["runs"] for x in t),
            # one device per worker: device-seconds = sum of worker wall-clock (training only)
            train_device_s_total=sum(x["wall_s"] for x in t),
            train_flops_per_run=t[0]["flops_per_run"]["total"],
            train_flops_per_run_detail=t[0]["flops_per_run"],
            env_steps_per_s=sum(x["env_steps"] for x in t) / sum(x["wall_s"] for x in t),
            latency=lat[arm], tuning_configs=len(sc.lrs))
    with open(out / "accounting.json", "w") as f:
        json.dump(dict(methods=acct, eltra=dict(latency=lat["eltra"], training=thr["eltra"])), f,
                  indent=2)
    with open(out / "throughput.json", "w") as f:
        json.dump(thr, f, indent=2)
    ediag = []  # one entry per seed; empty for files written before the key existed
    for t in tags:
        el = load(out / "raw" / f"eltra{t}.pkl")
        require_bars(setup.scen["bars"], el, out / "raw" / f"eltra{t}.pkl")
        ediag += el.get("diag_by_scenario", [])
    write_summary(sc, out, methods, seeds, per, acct, comps, meta, ediag)


def _fmt(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def eltra_scenario_table(ediag: list[dict]) -> list[str]:
    """ELTRA validation diagnostics by scenario: mean over the encoders (one per seed)."""
    cols = ["r2_return", "corr_return", "r2_recalibrated_return", "r2_vol", "corr_vol",
            "r2_recalibrated_vol", "regime_accuracy", "regime_majority_rate"]
    L = ["", "## ELTRA diagnostics by scenario (validation windows)", "",
         f"Mean over {len(ediag)} encoders, one per seed; the windows are the same for all. "
         "R2 cal.: after the best affine recalibration within the row's windows (squared "
         "correlation).", "",
         "| scenario | windows | return R2 | return corr | return R2 cal. | vol R2 | vol corr | "
         "vol R2 cal. | regime accuracy | majority class |", "|" + "---|" * 10]
    # explicit order: saving through a pytree sorts dictionary keys. n/a: not defined for every
    # encoder (no window of the scenario, possible at smoke scale, or a constant forecast)
    for g in [s.name for s in SCENARIOS] + ["all"]:
        v = [_fmt(float(np.mean([d[g][c] for d in ediag])), 3) for c in cols]
        L.append(f"| {g} | {ediag[0][g]['n_windows']} | " + " | ".join(v) + " |")
    return L


def write_summary(sc, out, methods, seeds, per, acct, comps, meta, ediag=()):
    smoke = sc.name == "smoke"
    L = []
    if smoke:
        L += ["# SMOKE RUN: NOT A RESULT", "",
              "This output only shows that the pipeline runs end to end on a tiny budget. "
              "Its numbers are not evidence about any method and must not be cited.", ""]
    else:
        L += [f"# M1 campaign summary ({sc.name})", ""]
    cm = meta["cost"]["cost_multiplier"]
    if cm != 1.0:
        L += [f"**Cost sensitivity: every cost component x {cm:g}. Secondary analysis, outside the "
              "Holm family of the primary campaign (docs/protocol-m1.md Sec. 8); its p-values are "
              "descriptive.**", ""]
    if meta.get("bars", "v1") != "v1":
        L += [f"**Bar convention `{meta['bars']}`: replication under amendment A9 of "
              "docs/protocol-m1.md, a sensitivity analysis decided after the original outcomes "
              "were known. It does not replace the preregistered campaigns.**", ""]
    L += [f"- run: `{out.name}`, commit `{meta['git']['commit']}` (dirty: {meta['git']['dirty']})",
          f"- devices: {meta['devices']['device_kinds']} x {meta['devices']['n_devices']}",
          f"- seeds: {seeds}; test episodes per seed: {len(next(iter(per[methods[0]].values()))[PRIMARY])}",
          f"- horizon {sc.env.horizon} h; env-steps per run {sc.env_steps:,}; tuning configs per "
          f"learned arm: {len(sc.lrs)}", "",
          "Mean over seeds (sd over seeds) of the per-seed mean over test episodes.", "",
          "| method | net return % | max DD % | episode CVaR95 % | hourly CVaR95 % | mean weight | "
          "turnover x | IS bps | orders/day | decisions/day | tracking gap | params | train s/run |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in methods:
        def ms(k, scale=1.0):
            v = np.array([np.mean(per[m][s][k]) for s in seeds]) * scale
            return f"{v.mean():.2f} ({v.std(ddof=1) if len(v) > 1 else float('nan'):.2f})"
        ec = np.array([float(analysis_cvar(per[m][s][PRIMARY])) for s in seeds]) * 100
        a = acct.get(m)
        params = f"{a['policy_params'] + a['eltra_params']:,}" if a else "0"
        tw = _fmt(a["train_wall_s_per_run"], 1) if a else "0"
        L.append(f"| {m} | {ms('net_return', 100)} | {ms('max_drawdown', 100)} | "
                 f"{ec.mean():.2f} | {ms('hourly_cvar95', 100)} | {ms('mean_weight')} | "
                 f"{ms('turnover')} | "
                 f"{ms('is_bps')} | {ms('orders_per_day')} | {ms('decisions_per_day')} | "
                 f"{ms('tracking_gap')} | {params} | {tw} |")
    L += ["", "## Declared comparisons (primary endpoint, paired by seed)", ""]
    if smoke:
        L += ["Smoke run: the p-values and intervals below only exercise the analysis code (2 "
              "seeds, a few PPO iterations); they are not tests of the hypotheses.", ""]
    L += [
          "| comparison | kind | mean diff (pp) | 95% CI (t, seeds) | 95% CI (bootstrap, seeds x "
          "episodes) | p | p (Holm) | mean weight A / B | turnover A / B |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in comps:
        p = c["noninferiority"]["p"] if c["kind"] == "noninferiority" else c["p"]
        p = float("nan") if p is None else p
        b = c["bootstrap"]
        L.append(f"| {c['comparison']} | {c['kind']} | {100 * c['mean']:.3f} | "
                 f"[{_fmt(100 * c['ci_low'], 3)}, {_fmt(100 * c['ci_high'], 3)}] | "
                 f"[{100 * b['ci_low']:.3f}, {100 * b['ci_high']:.3f}] | {_fmt(p, 3)} | "
                 f"{_fmt(c['p_holm'], 3)} | "
                 + " / ".join(f"{e['mean_weight']['mean']:.3f}" for e in c["exposure"].values())
                 + " | "
                 + " / ".join(f"{e['turnover']['mean']:.2f}" for e in c["exposure"].values())
                 + " |")
    L += ["", "Mean weight and turnover (mean over seeds) are reported next to every comparison: a "
          "near-cash policy can be non-inferior or indistinguishable without meaning much.", ""]
    L += ["", "## Compute", "", "| method | env-steps/s (training, excl. compile) | train FLOPs/run "
          "(analytic) | latency p50 per level (us, batch 1) |", "|---|---|---|---|"]
    for m, a in acct.items():
        lat = ", ".join(f"{lv} {v['p50_us']:.0f}" for lv, v in a["latency"].items())
        fl = a["train_flops_per_run"]
        L.append(f"| {m} | {a['env_steps_per_s']:,.0f} | {fl:.3g} | {lat} |" if fl else
                 f"| {m} | {a['env_steps_per_s']:,.0f} | n/a | {lat} |")
    if ediag:
        L += eltra_scenario_table(ediag)
    (out / "summary.md").write_text("\n".join(L) + "\n")


def analysis_cvar(x):
    from m1.metrics import cvar_ru  # noqa: PLC0415
    return cvar_ru(-np.asarray(x), 0.95)


# ----------------------------------------------------------------------------------------------
def gpu_count() -> int:
    try:
        return len([d for d in jax.devices() if d.platform == "gpu"])
    except RuntimeError:
        return 0


def spawn(phase: str, args, shards: list[list[int]]) -> None:
    procs = []
    for i, sd in enumerate(shards):
        envv = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), M1_SHARD_TAG=f"_shard{i}")
        cmd = [sys.executable, str(HERE / "run_campaign.py"), "--scale", args.scale, "--out",
               str(args.out), "--phase", phase, "--shard-seeds", ",".join(map(str, sd)),
               "--shard-tag", f"_shard{i}", "--arms", ",".join(args.arms)]
        if args.seeds:
            cmd += ["--seeds", str(args.seeds)]
        cmd += ["--cost-scale", repr(args.cost_scale), "--bars", args.bars]
        procs.append(subprocess.Popen(cmd, env=envv))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"worker failure in phase {phase}: exit codes {codes}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=sorted(SCALES), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=None, help="override the number of seeds")
    ap.add_argument("--arms", type=lambda s: s.split(","), default=list(A.ARMS))
    ap.add_argument("--cost-scale", type=float, default=1.0,
                    help="multiply every cost component (half spread, impact, fee); default 1.0 "
                         "(primary). 0.5 and 2.0 are the protocol's cost-sensitivity campaigns")
    ap.add_argument("--bars", choices=BARS, default="v1",
                    help="bar convention of the transformed scenarios, for every path of the "
                         "campaign; default v1 (the frozen protocol). consistent: high and low "
                         "contain the open (amendment A9)")
    ap.add_argument("--phase", choices=["all", "a", "b", "select", "merge"], default="all",
                    help="all (default): the whole campaign. a/b: one worker's phase A/B for "
                         "--shard-seeds, outputs tagged --shard-tag. select: configuration "
                         "selection from every train_<arm>*.pkl in --out (validation only). "
                         "merge: phase C on every test_shard*.pkl in --out")
    ap.add_argument("--shard-seeds", default=None, help="comma-separated seeds (phases a, b)")
    ap.add_argument("--shard-tag", default="", help="suffix of the outputs, e.g. _shard3")
    args = ap.parse_args()
    args.out = args.out.resolve()
    sc, setup = build(args.scale, dict(seeds=args.seeds, cost_scale=args.cost_scale,
                                       bars=args.bars))

    if args.phase in ("a", "b"):  # worker
        seeds = [int(x) for x in args.shard_seeds.split(",")]
        # log to logs/campaign<tag>.log also when started directly (one machine per shard)
        os.environ.setdefault("M1_SHARD_TAG", args.shard_tag)
        (args.out / "logs").mkdir(parents=True, exist_ok=True)
        (args.out / "raw").mkdir(parents=True, exist_ok=True)
        if args.phase == "a":
            phase_a(sc, setup, seeds, args.arms, args.out, args.shard_tag)
        else:
            sel = json.loads((args.out / "selection.json").read_text())
            phase_b(sc, setup, seeds, args.arms, args.out, args.shard_tag, sel)
        return
    if args.phase == "select":  # validation only: reads train_<arm>*.pkl, never the test split
        sel = select_configs(args.out, args.arms, args.bars)
        log(f"selection: {json.dumps({a: v['lr'] for a, v in sel.items()})}", args.out)
        return

    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    meta = dict(scale=to_dict(sc), git=git_info(), devices=device_info(),
                python=platform.python_version(), host=platform.machine(),
                started=dt.datetime.now().isoformat(timespec="seconds"),
                campaign_seed=CAMPAIGN_SEED, arms=args.arms, baselines=list(BL.BASELINES),
                scenarios=[to_dict(s) for s in SCENARIOS], cost=to_dict(setup.cost),
                bars=setup.scen["bars"],
                n_updates=n_updates(sc), n_regimes=N_REGIMES, phase=args.phase,
                protocol=dict(primary=PRIMARY, min_relevant_effect=MIN_RELEVANT_EFFECT,
                              ni_margin=NI_MARGIN, family=FAMILY,
                              confirmatory=(setup.cost.cost_multiplier == 1.0
                                            and setup.scen["bars"] == "v1"),
                              status="see docs/protocol-m1.md (status and Freeze record)"))
    if args.phase == "merge":  # phase C over shards run on separate machines
        tags = sorted((p.name[len("test"):-len(".pkl")] for p in (args.out / "raw").glob("test_shard*.pkl")),
                      key=lambda t: int(t[len("_shard"):]))
        if not tags:
            raise SystemExit(f"no raw/test_shard*.pkl in {args.out}")
        merge_and_summarize(sc, setup, args.out, args.arms, tags, meta)
        meta["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        (args.out / "config.json").write_text(json.dumps(meta, indent=2, default=str))
        log(f"merged {len(tags)} shards -> {args.out / 'summary.md'}", args.out)
        return
    (args.out / "config.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"scale={sc.name} devices={meta['devices']['devices']} seeds={sc.seeds}", args.out)

    seeds = list(range(sc.seeds))
    g = gpu_count()
    if g > 1:
        shards = [seeds[i::g] for i in range(g) if seeds[i::g]]
        tags = [f"_shard{i}" for i in range(len(shards))]
        spawn("a", args, shards)
        select_configs(args.out, args.arms, args.bars)
        spawn("b", args, shards)
    else:
        tags = [""]
        phase_a(sc, setup, seeds, args.arms, args.out, "")
        sel = select_configs(args.out, args.arms, args.bars)
        phase_b(sc, setup, seeds, args.arms, args.out, "", sel)
    merge_and_summarize(sc, setup, args.out, args.arms, tags, meta)
    meta["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    meta["wall_s"] = time.perf_counter() - t_start
    (args.out / "config.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"done in {meta['wall_s']:.0f}s -> {args.out / 'summary.md'}", args.out)


if __name__ == "__main__":
    main()
