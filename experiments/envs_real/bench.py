"""CPU throughput of the replay environment (env only, random actions, no policy, no learning).

    cd experiments/data && uv run python -m envs_real.bench   # or: python ../envs_real/bench.py

One "hourly step" = 1 strategic decision + 12 five-minute execution steps (TWAP) + the next
strategic observation (feature window gather). Compile time is reported separately and
excluded from the rate. Results go to envs_real/bench_cpu.json.
"""
from __future__ import annotations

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

from envs_real import data as D  # noqa: E402
from envs_real import env as E  # noqa: E402

ASSETS = (1, 20, 60)
BATCHES = (1, 64, 1024, 4096)
STEPS = 64          # hourly steps per timed call (inside one jitted scan)
REPEATS = 3


def cpu_name() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run(n_assets: int, batches=BATCHES, steps=STEPS) -> list[dict]:
    t = time.time()
    # Throughput only. "top60" (ranked over the whole panel, 2026-H2 included) is not available
    # after the development cut: the first n_assets monthly top-20 members are used instead.
    host, meta = D.load_host(assets="pit20_dev", n_assets=n_assets, eligibility="listed")
    load_s = time.time() - t
    t = time.time()
    data = D.to_device(host)
    jax.block_until_ready(data)
    put_s = time.time() - t
    nbytes = sum(int(np.asarray(x).nbytes) for x in host.values())
    cfg = E.Config()
    starts = jnp.asarray(D.episode_starts(meta["n_hours"], cfg.episode_hours, cfg.lookback,
                                          "train", fold=8))
    rows = []
    for B in batches:
        def rollout(key, s):
            def body(carry, _):
                k, st = carry
                k, k1, k2 = jax.random.split(k, 3)
                w = jax.random.uniform(k1, (B, n_assets)) / n_assets
                keys = jax.random.split(k2, B)
                st, obs, r, d, info = jax.vmap(
                    lambda kk, ss, ww: E.step_hour_autoreset(cfg, data, kk, starts, ss, ww))(
                    keys, st, w)
                # Reduce the whole observation so that XLA cannot skip the window gather.
                return (k, st), (r, jnp.sum(obs.features) + jnp.sum(obs.weights))
            (key, s), out = jax.lax.scan(body, (key, s), None, length=steps)
            return s, out

        f = jax.jit(rollout)
        s0, _ = jax.vmap(lambda k: E.reset(cfg, data, k, starts))(
            jax.random.split(jax.random.PRNGKey(0), B))
        t = time.time()
        s, out = f(jax.random.PRNGKey(1), s0)
        jax.block_until_ready(out)
        compile_s = time.time() - t
        times = []
        for rep in range(REPEATS):
            t = time.time()
            s, out = f(jax.random.PRNGKey(2 + rep), s)
            jax.block_until_ready(out)
            times.append(time.time() - t)
        best, med = min(times), float(np.median(times))
        assert np.all(np.isfinite(np.asarray(out[0])))
        row = {
            "assets": n_assets, "batch": B, "hourly_steps_per_call": steps,
            "compile_and_first_call_s": round(compile_s, 2),
            "median_call_s": round(med, 4),
            "hourly_steps_per_s": round(B * steps / med),
            "five_min_steps_per_s": round(12 * B * steps / med),
            "asset_hours_per_s": round(B * steps * n_assets / med),
            "best_hourly_steps_per_s": round(B * steps / best),
            "host_load_s": round(load_s, 1), "device_put_s": round(put_s, 2),
            "data_bytes": nbytes,
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def main() -> None:
    rows = []
    load_before = os.getloadavg()
    for n in ASSETS:
        rows += run(n)
    load_after = os.getloadavg()
    out = {
        "what": "env only: random long-only weights, TWAP execution, autoreset, feature window "
                "gather; no policy network, no learning",
        "config": {k: getattr(E.Config(), k) for k in E.Config.__dataclass_fields__},
        "machine": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(),
                    "platform": platform.platform(), "python": platform.python_version(),
                    "jax": jax.__version__, "backend": jax.default_backend(),
                    "devices": [str(d) for d in jax.devices()],
                    "xla_flags": os.environ.get("XLA_FLAGS", ""),
                    "load_avg_1_5_15_before": [round(x, 1) for x in load_before],
                    "load_avg_1_5_15_after": [round(x, 1) for x in load_after],
                    "note": "shared host; other jobs may have run during the measurement"},
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": rows,
    }
    (HERE / "bench_cpu.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {HERE / 'bench_cpu.json'}")


if __name__ == "__main__":
    main()
