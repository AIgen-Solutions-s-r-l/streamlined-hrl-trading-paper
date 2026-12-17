"""CPU throughput and memory of the XL environments (presets s/m/l, execution off/on).

Run:  uv run python bench/throughput.py [--batches 1,256,4096] [--steps 128] [--out bench/results/cpu.json]

What is timed: a jitted ``vmap`` over B environments of a ``lax.scan`` of S steps. Each step draws
a random action (uniform target weights, aggr, passive) inside the scan and calls ``env.step``;
nothing is returned per step except the reward sum (no trajectory buffer, no policy network). The
first call (compile) is timed separately; the steady rate is the median of ``--repeats`` calls,
each synchronised with ``block_until_ready``.

Modes:
  hourly      cfg.execution = False, one step = one hour.
  exec-step   cfg.execution = True, 5-minute API: one step = one slice; hour-start work runs under
              lax.cond, which vmap turns into a select, so it is computed at every slice.
  exec-hour   cfg.execution = True, env.step_hour with the TWAP executor: one hour per call, the 12
              slices in a nested scan (hour-start work once per hour).
  hourly-auto as hourly, with step_auto (reset evaluated every step under vmap).

Memory per environment: bytes of the EnvState and Obs pytrees (exact, from shapes), and XLA's
compiled memory analysis of the rollout (argument + output + temp bytes) divided by B.
XLA cost analysis (flops, bytes accessed) of one vmapped step is reported per env-step.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from envs_xl import XLEnv, default_params, make_config, twap_executor


def tree_bytes(tree) -> int:
    return int(sum(np.prod(x.shape) * x.dtype.itemsize for x in jax.tree.leaves(tree)))


def make_rollout(env: XLEnv, params, mode: str, n_steps: int, batch: int):
    def one(k):
        k0, k1 = jax.random.split(k)
        s, _ = env.reset(k0, params)

        def body(carry, kk):
            s, acc = carry
            ka, ks = jax.random.split(kk)
            a = env.sample_action(ka)
            if mode == "exec-hour":
                s, _, r, _, _ = env.step_hour(s, a.target_w, ks, params, twap_executor)
            elif mode == "hourly-auto":
                s, _, r, _, _ = env.step_auto(s, a, ks, params)
            else:
                s, _, r, _, _ = env.step(s, a, ks, params)
            return (s, acc + r), None

        (s, acc), _ = jax.lax.scan(body, (s, jnp.float32(0.0)), jax.random.split(k1, n_steps))
        return acc

    return jax.jit(lambda key: jax.vmap(one)(jax.random.split(key, batch)))


def step_cost(env: XLEnv, params, mode: str, batch: int = 1024):
    """XLA cost analysis of one vmapped step (per env-step)."""
    keys = jax.random.split(jax.random.key(0), batch)
    states, _ = jax.vmap(env.reset, (0, None))(keys, params)
    acts = jax.vmap(env.sample_action)(keys)
    if mode == "exec-hour":
        fn = jax.vmap(lambda s, a, k: env.step_hour(s, a.target_w, k, params, twap_executor))
    elif mode == "hourly-auto":
        fn = jax.vmap(lambda s, a, k: env.step_auto(s, a, k, params))
    else:
        fn = jax.vmap(lambda s, a, k: env.step(s, a, k, params))
    compiled = jax.jit(fn).lower(states, acts, keys).compile()
    ca = compiled.cost_analysis()
    if isinstance(ca, list):
        ca = ca[0]
    ca = ca or {}
    return {
        "flops_per_env_step": float(ca.get("flops", float("nan"))) / batch,
        "bytes_accessed_per_env_step": float(ca.get("bytes accessed", float("nan"))) / batch,
    }


def bench_one(preset: str, mode: str, batch: int, n_steps: int, repeats: int):
    execution = mode.startswith("exec")
    episode_hours = 10**6  # no episode end inside the timed window
    cfg = make_config(preset, execution=execution, episode_hours=episode_hours)
    env = XLEnv(cfg)
    params = default_params(cfg)
    fn = make_rollout(env, params, mode, n_steps, batch)
    key = jax.random.key(0)
    t0 = time.perf_counter()
    lowered = fn.lower(key)
    compiled = lowered.compile()
    compile_s = time.perf_counter() - t0
    compiled(key).block_until_ready()  # warm-up
    times = []
    for i in range(repeats):
        t0 = time.perf_counter()
        compiled(jax.random.key(i + 1)).block_until_ready()
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    steps_per_s = batch * n_steps / med
    hours_per_step = {"hourly": 1.0, "hourly-auto": 1.0, "exec-step": 1.0 / cfg.n_sub, "exec-hour": 1.0}[mode]
    slices_per_step = {"hourly": 1, "hourly-auto": 1, "exec-step": 1, "exec-hour": cfg.n_sub}[mode]
    mem = compiled.memory_analysis()
    xla_bytes = None
    if mem is not None:
        xla_bytes = int(mem.argument_size_in_bytes + mem.output_size_in_bytes + mem.temp_size_in_bytes)
    s, o = env.reset(key, params)
    return {
        "preset": preset,
        "n_assets": cfg.n_assets,
        "mode": mode,
        "batch": batch,
        "steps": n_steps,
        "compile_s": round(compile_s, 2),
        "median_s": med,
        "env_steps_per_s": steps_per_s,
        "sim_hours_per_s": steps_per_s * hours_per_step,
        "slices_per_s": steps_per_s * slices_per_step if execution else None,
        "asset_hours_per_s": steps_per_s * hours_per_step * cfg.n_assets,
        "state_bytes_per_env": tree_bytes(s),
        "obs_bytes_per_env": tree_bytes(o),
        "params_bytes_shared": tree_bytes(params),
        "xla_bytes_per_env": (xla_bytes / batch) if xla_bytes is not None else None,
    }


def host_info():
    cpu = platform.processor()
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                cpu = line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "loadavg_at_start": load,
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", default="s,m,l")
    ap.add_argument("--modes", default="hourly,exec-step,exec-hour")
    ap.add_argument("--batches", default="1,256,4096")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--cost-batch", type=int, default=1024)
    ap.add_argument("--out", default="bench/results/cpu.json")
    args = ap.parse_args()
    rows, costs = [], []
    for preset in args.presets.split(","):
        for mode in args.modes.split(","):
            cfg = make_config(preset, execution=mode.startswith("exec"))
            c = step_cost(XLEnv(cfg), default_params(cfg), mode, args.cost_batch)
            c.update(preset=preset, mode=mode)
            costs.append(c)
            for b in [int(x) for x in args.batches.split(",")]:
                n_steps = args.steps if mode != "exec-hour" else max(args.steps // 12, 8)
                row = bench_one(preset, mode, b, n_steps, args.repeats)
                rows.append(row)
                print(f"{preset} {mode:11s} B={b:5d} {row['env_steps_per_s']:12.0f} steps/s "
                      f"{row['sim_hours_per_s']:12.0f} env-hours/s  compile {row['compile_s']:.1f}s  "
                      f"state {row['state_bytes_per_env']} B  xla/env {row['xla_bytes_per_env']:.0f} B",
                      flush=True)
    out = {"host": host_info(), "args": vars(args), "rows": rows, "xla_cost_per_env_step": costs}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(costs, indent=1))


if __name__ == "__main__":
    main()
