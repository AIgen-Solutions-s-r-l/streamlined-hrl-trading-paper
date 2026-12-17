#!/usr/bin/env python
"""Throughput benchmark for the sizing (docs/m1-sizing.md). Measures, on the visible device:

  * training throughput of every learned arm: hourly env-steps per second of complete PPO
    iterations (episode generation incl. features and ELTRA inference, rollout, PPO update),
    720-hour episodes, at the given numbers of parallel environments;
  * ELTRA supervised training: samples per second at the given batch sizes;
  * ELTRA inference: windows per second (what episode generation costs per env-step).

Compile time is excluded and reported separately. Untrained parameters are used: throughput does
not depend on their values.

    uv run python bench.py --out ../../results/m1/bench-cpu.json
    taskset -c 0 env XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
        uv run python bench.py --out ../../results/m1/bench-cpu-1thread.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from m1 import arms as A, eltra as E, market as M  # noqa: E402
from m1.config import (CostConfig, EltraConfig, EnvConfig, PPOConfig, scenario_arrays,  # noqa: E402
                       v1_sim_params)
from m1.profiling import device_info  # noqa: E402


def timed(f, *a):
    t = time.perf_counter()
    jax.block_until_ready(f(*a))
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--envs", type=lambda s: [int(x) for x in s.split(",")], default=[64, 256])
    ap.add_argument("--updates", type=int, default=2)
    ap.add_argument("--eltra-batches", type=lambda s: [int(x) for x in s.split(",")],
                    default=[256, 512])
    ap.add_argument("--eltra-steps", type=int, default=50)
    ap.add_argument("--arms", type=lambda s: s.split(","), default=list(A.ARMS))
    args = ap.parse_args()

    sim = v1_sim_params()
    scen = {k: jnp.asarray(v) for k, v in scenario_arrays(sim).items()}
    env = EnvConfig()  # 720-hour episodes, as in the full scale
    ecfg = EltraConfig()
    s = A.Setup(sim, scen, env, CostConfig(), PPOConfig(), ecfg)
    st = E.EltraState(E.init_params(jax.random.PRNGKey(0), ecfg), jnp.zeros(50), jnp.ones(50),
                      jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    norm = M.Normalizer(jnp.zeros(50), jnp.ones(50))
    import subprocess  # noqa: PLC0415
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], cwd=HERE,
                                capture_output=True, text=True).stdout.strip())
    res = dict(git=dict(commit=commit, dirty=dirty), device=device_info(), host=platform.processor() or platform.machine(),
               cpu_count=os.cpu_count(), xla_flags=os.environ.get("XLA_FLAGS", ""),
               affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
               horizon=env.horizon, rl={}, eltra_train={}, eltra_inference={})

    for arm in args.arms:
        spec = A.ARMS[arm]
        for n in args.envs:
            train = jax.jit(A.make_train(spec, s, n, args.updates))
            a = (jax.random.PRNGKey(1), jax.random.PRNGKey(2), 3e-4, 0.0, st, norm)
            t0 = time.perf_counter()
            c = train.lower(*a).compile()
            comp = time.perf_counter() - t0
            wall = timed(c, *a)
            steps = args.updates * n * env.horizon
            res["rl"][f"{arm}/{n}"] = dict(arm=arm, n_envs=n, env_steps=steps, wall_s=wall,
                                           compile_s=comp, env_steps_per_s=steps / wall)
            print(f"{arm:14s} n_envs={n:5d}: {steps / wall:10,.0f} env-steps/s "
                  f"(compile {comp:.1f}s)", flush=True)

    tb = M.make_eltra_bank(jax.random.PRNGKey(3), 64, sim, scen, env, ecfg)
    cb = M.make_eltra_bank(jax.random.PRNGKey(4), 16, sim, scen, env, ecfg)
    for b in args.eltra_batches:
        cfg = EltraConfig(batch=b, steps=args.eltra_steps, conf_steps=0)
        f = jax.jit(lambda k, cfg=cfg: E.train(k, tb, cb, cfg)[0])
        t0 = time.perf_counter()
        c = f.lower(jax.random.PRNGKey(0)).compile()
        comp = time.perf_counter() - t0
        wall = timed(c, jax.random.PRNGKey(0))
        n = b * args.eltra_steps
        res["eltra_train"][str(b)] = dict(batch=b, samples=n, wall_s=wall, compile_s=comp,
                                          samples_per_s=n / wall)
        print(f"ELTRA train batch={b}: {n / wall:,.0f} samples/s (compile {comp:.1f}s)", flush=True)

    feats = tb.feats[:16, : M.n_bars(env)]
    t_idx = env.warmup + jnp.arange(env.horizon)
    for chunk in (1024, 4096):
        f = jax.jit(lambda x, chunk=chunk: M.eltra_outputs(st, x, t_idx, ecfg, chunk))
        jax.block_until_ready(f(feats))
        wall = timed(f, feats)
        n = feats.shape[0] * env.horizon
        res["eltra_inference"][str(chunk)] = dict(windows=n, wall_s=wall, windows_per_s=n / wall)
        print(f"ELTRA inference chunk={chunk}: {n / wall:,.0f} windows/s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
