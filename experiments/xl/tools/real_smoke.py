"""Smoke run of real-data training through the replay, one fold, end to end. NOT A RESULT.

    cd experiments/xl && HRL_DEV_ONLY=1 uv run python tools/real_smoke.py \
        --data-dir ~/.cache/hrl-paper/dev-2026-07-01 --fold 8 --out runs/real-smoke-2026-12-21

docs/hrl-search.md, section 8.3, items 1-3 and 9. Steps, each timed: the replay source from the
development-only copy; the training starts of the fold's `train` and `validation` blocks; the
fold's normaliser; the fold's ELTRA (six classes, a few steps: its rate is extrapolated to M1's
2,000); the cache of its outputs over the fold's hours; PPO fits through the replay (hrl2 at 5
minutes with the cached ELTRA outputs, flat and hrl2_no_eltra hourly), a few updates each; and the
same arms' PPO updates in the simulator (preset m, same batch and horizon) on this CPU, for the
ratio that corrects the GPU planning rate of docs/hrl-search.md section 8.2, row 4.

What it reports: wall times, ticks per second, finiteness. It computes no return of any policy and
compares no arms: the policies are trained for a few updates only and never evaluated.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import xl.paths  # noqa: E402,F401
from envs_real import data as D  # noqa: E402
from m1 import eltra as E  # noqa: E402
from xl import arms as A  # noqa: E402
from xl import real as R  # noqa: E402
from xl import real_inputs as I  # noqa: E402
from xl import real_sampler as S  # noqa: E402
from xl import real_train as RT  # noqa: E402
from xl.backend import SimBackend  # noqa: E402
from xl.config import SCALES, eltra_cfg, run_cfg  # noqa: E402
from xl.market import env_params, episode_keys, make_market  # noqa: E402

LABEL = "NOT A RESULT: throughput and wiring of real-data training; no return, no comparison"
# docs/hrl-search.md section 8.2 row 4 (planning) and XL-0 on an RTX 4090 (measured,
# results/xl/xl0-2026-12-21: hrl2 m/5min 12,259 update ticks/s with a market pass of 1,751,770/s;
# ELTRA 64/24 212,139 samples/s)
GPU_PLAN = dict(
    rate_5min_planning=9_700.0, rate_5min_xl0=1.0 / (1.0 / 12_259 + 1.0 / 1_751_770),
    eltra_samples_per_s_xl0=212_139.0, eltra_samples=2_500 * 256, fit_ticks=10_000_000,
    fits=90, check_fits=6, eltra_fits=9, eltra_s_each_planning=57.0, sources_per_cycle=27,
    eval_overhead_h=2.0, price_usd_per_h=0.89)


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def timed(f, *a, **k):
    t = time.perf_counter()
    out = f(*a, **k)
    jax.block_until_ready(jax.tree_util.tree_leaves(out))
    return out, time.perf_counter() - t


def sim_rate(spec: A.ArmSpec, execution: bool, n_envs: int, horizon: int, updates: int) -> dict:
    """PPO update ticks/s of `spec` in the simulator (preset m), market pass excluded."""
    rc = run_cfg(SCALES["full"], "m", execution, n_envs=n_envs, horizon=horizon)
    pe = env_params(rc)
    be = SimBackend(rc)
    need = RT.need_of(spec)
    ecfg = eltra_cfg(64, 24)
    est = E.EltraState(E.init_params(jax.random.PRNGKey(0), ecfg), jnp.zeros(50), jnp.ones(50),
                       jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    from m1.market import Normalizer  # noqa: PLC0415
    norm = Normalizer(jnp.zeros(50), jnp.ones(50))
    mk = jax.jit(make_market, static_argnames=("rc", "need", "ecfg"))
    params, opt = jax.jit(A.make_init(spec, rc, be.n))(jax.random.PRNGKey(1), jnp.float32(3e-4))
    upd = jax.jit(A.make_update(spec, be, pe))
    t_upd, comp = 0.0, None
    for u in range(updates):
        keys = episode_keys(jax.random.PRNGKey(7), u * n_envs, n_envs)
        ep = mk(keys, jnp.zeros((n_envs, 4)), rc=rc, params=pe, need=need,
                eltra=est if need.skb else None, ecfg=ecfg if need.skb else None, norm=norm)
        if comp is None:
            comp = upd.lower(params, opt, ep, jax.random.PRNGKey(1), jnp.int32(u),
                             jnp.float32(3e-4)).compile()
        (params, opt, _), dt = timed(comp, params, opt, ep, jax.random.PRNGKey(1), jnp.int32(u),
                                     jnp.float32(3e-4))
        if u > 0:
            t_upd += dt
    ticks = (updates - 1) * n_envs * horizon
    return dict(arm=spec.name, mode=rc.mode, ticks_per_s=ticks / max(t_upd, 1e-9),
                eoa_assets=rc.eoa_assets)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True, help="development-only copy")
    ap.add_argument("--fold", type=int, default=8)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=168)
    ap.add_argument("--updates", type=int, default=3)
    ap.add_argument("--eltra-steps", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/hrl-real-skb-cache"),
                    help="ELTRA-output cache (about 54 MB per fold; not for the repository)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    log_f = open(a.out / "log.txt", "w")

    def log(*m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    log(LABEL)
    rep: dict = dict(label=LABEL, commit=commit(), fold=a.fold, envs=a.envs, horizon=a.horizon,
                     updates=a.updates, host=platform.node(), cpus=os.cpu_count(),
                     jax=jax.__version__, device=str(jax.devices()[0]),
                     dev_only=os.environ.get(D.DEV_ONLY_ENV) == "1", steps={})
    st = rep["steps"]
    from envs_real import dev_copy as DC  # noqa: PLC0415
    man, dt = timed(DC.verify_copy, a.data_dir)
    st["verify_copy_s"] = dt
    rep["copy"] = dict(end=man["end"], total_bytes=man["total_bytes"], columns=man["columns"])
    (full, info), dt = timed(R.build_source, ddir=a.data_dir, log=log)
    st["build_source_full_s"] = dt
    rep["source_full"] = {k: v for k, v in info.items() if k != "symbols"}
    rep["device_bytes_full"] = int(sum(np.asarray(x).nbytes for x in jax.tree_util.tree_leaves(full)))
    log(f"full development source {dt:.1f}s, {rep['device_bytes_full'] / 2**30:.2f} GiB of arrays")
    del full
    end = S.block_rows("train", a.fold)[1]  # training on the fold's train block: bounded source
    (src, info), dt = timed(R.build_source, ddir=a.data_dir, end_hour=end, log=log)
    st["build_source_train_s"] = dt
    rep["source"] = {k: v for k, v in info.items() if k != "symbols"}
    rep["device_bytes"] = int(sum(np.asarray(x).nbytes for x in jax.tree_util.tree_leaves(src)))
    log(f"fold {a.fold} train source {dt:.1f}s, {rep['device_bytes'] / 2**30:.2f} GiB of arrays")
    rep["starts"] = S.summary(src, a.horizon, "train", a.fold)
    log(f"starts: {rep['starts']}")
    norm, dt = timed(I.fit_normalizer, src, a.fold)
    st["normalizer_s"] = dt
    ecfg = I.real_eltra_cfg(64, 24, steps=a.eltra_steps, conf_steps=max(1, a.eltra_steps // 4))
    fe, dt = timed(I.train_eltra_fold, a.fold, ecfg, jax.random.PRNGKey(a.fold), 256, 64, 720,
                   a.data_dir, log)
    st["eltra_fit_s"] = dt
    rep["eltra"] = fe.info
    # ELTRA training rate, banks apart: M1's phases on the fold's banks, timed after compilation
    banks, dt = timed(I.eltra_banks, a.fold, ecfg, jax.random.PRNGKey(a.fold), 256, 64, 720,
                      a.data_dir)
    st["eltra_banks_s"] = dt
    b0, b1 = banks[0], banks[1]
    tr = jax.jit(lambda k, f0, y0, r0, f1, y1, r1: E.train(
        k, E.Bank(f0, y0, r0, b0.lo, b0.hi), E.Bank(f1, y1, r1, b1.lo, b1.hi), ecfg)[0])
    run = lambda: tr(jax.random.PRNGKey(0), b0.feats, b0.y, b0.regime,  # noqa: E731
                     b1.feats, b1.y, b1.regime)
    _, dt_c = timed(run)
    _, dt_r = timed(run)
    steps = ecfg.steps + ecfg.conf_steps
    rep["eltra_rate"] = dict(
        steps=steps, compile_and_run_s=dt_c, run_s=dt_r, s_per_step=dt_r / steps,
        m1_config_s=dt_r / steps * 2500,
        note="M1's configuration: 2,000 + 500 steps of batch 256 (EltraConfig defaults)")
    tab, dt = timed(I.skb_table, src, fe, a.cache_dir, None, log)
    n_win = int((np.asarray(src.slots[tab.hours[0]:tab.hours[1]]) >= 0).sum())
    st["skb_cache_s"] = dt
    rep["skb_cache"] = dict(key=tab.key, windows=n_win, windows_per_s=n_win / dt,
                            hours=list(tab.hours), bytes=int(np.asarray(tab.values).nbytes))
    tab2, dt = timed(I.skb_table, src, fe, a.cache_dir, None, log)
    st["skb_cache_hit_s"] = dt
    assert tab2.key == tab.key
    fits = []
    starts = S.train_starts(src, a.horizon, "train", a.fold)
    for arm, ex in (("hrl2", True), ("flat", False), ("hrl2_no_eltra", False), ("hrl2", False)):
        rc = run_cfg(SCALES["full"], "m", ex, n_envs=a.envs, horizon=a.horizon)
        be = R.RealBackend(rc, src)
        out = RT.fit(A.ARMS[arm], be, starts, "train", a.fold, 0, 3e-4, a.updates, norm=norm,
                     skb_table=tab if A.ARMS[arm].uses_eltra else None,
                     skb_dim=I.skb_dim(ecfg), log=log)
        out.pop("params")
        out["stats"] = None
        out["eoa_assets"] = rc.eoa_assets
        sim = sim_rate(A.ARMS[arm], ex, a.envs, a.horizon, a.updates)
        out["sim_ticks_per_s"] = sim["ticks_per_s"]
        out["real_over_sim"] = out["ticks_per_s"] / sim["ticks_per_s"]
        log(f"  sim {arm} {rc.mode}: {sim['ticks_per_s']:,.0f} ticks/s; replay/sim "
            f"{out['real_over_sim']:.2f}")
        fits.append(out)
    rep["fits"] = fits
    # GPU estimate for one real-data cycle (section 8.2 row 4): XL-0's measured GPU rate of the
    # cell that sets the pace (hrl2, preset m, 5 minutes) times the replay/simulator ratio measured
    # here on the CPU for the same arm (capped at 1: the replay is not assumed faster on the GPU),
    # ELTRA at XL-0's training rate plus its banks at this CPU's time, the bounded sources and
    # their ELTRA caches at this CPU's times, and the plan's evaluation and overhead
    g = GPU_PLAN
    r = next(f["real_over_sim"] for f in fits if f["arm"] == "hrl2" and f["mode"] == "5min")

    def cycle(rate, eltra_s):
        fit_h = g["fit_ticks"] / (rate * min(1.0, r)) / 3600
        return dict(rate=rate * min(1.0, r), gpu_h_per_fit=fit_h,
                    fits_h=(g["fits"] + g["check_fits"]) * fit_h,
                    eltra_h=g["eltra_fits"] * eltra_s / 3600,
                    sources_and_caches_h=g["sources_per_cycle"] * (
                        st["build_source_train_s"] + st["skb_cache_s"]) / 3600,
                    eval_overhead_h=g["eval_overhead_h"])

    est = {}
    for name, rate, eltra_s in (
            ("planning", g["rate_5min_planning"], g["eltra_s_each_planning"]),
            ("xl0_measured", g["rate_5min_xl0"],
             g["eltra_samples"] / g["eltra_samples_per_s_xl0"] + st["eltra_banks_s"])):
        c = cycle(rate, eltra_s)
        c["gpu_h_cycle"] = sum(v for k, v in c.items() if k.endswith("_h") and k != "gpu_h_per_fit")
        c["usd_cycle"] = c["gpu_h_cycle"] * g["price_usd_per_h"]
        est[name] = c
    rep["gpu_estimate"] = dict(
        inputs=g, real_over_sim_hrl2_5min=r, **est, gpu_h_cycle_in_plan=30.0,
        note="estimate: GPU rates of the simulator (XL-0 measured; planning for comparison) "
             "times the replay/simulator ratio measured on this CPU, capped at 1; the GPU rate of "
             "training on the replay has not been measured")
    log(json.dumps(rep["gpu_estimate"], indent=1))
    (a.out / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    log(f"wrote {a.out / 'report.json'}")


if __name__ == "__main__":
    main()
