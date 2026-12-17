"""CPU throughput of the carry environment (env only, random actions, no policy, no learning).

    cd experiments/data && uv run python ../envs_carry/bench.py

One step = one asset-hour: decision, fills of both legs, liquidation checks, mark to market,
funding, and the next observation (24 x F feature window gather). Environments are
(asset, start hour) pairs, vmapped; finished ones restart at a random pair (autoreset). Compile
time is reported separately and excluded from the rate. Results go to envs_carry/bench_cpu.json.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "data")]

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from envs_carry import data as D  # noqa: E402
from envs_carry import env as E  # noqa: E402
from envs_real.bench import cpu_name  # noqa: E402

BATCHES = (1, 64, 1024, 16384, 65536)
STEPS = 256
REPEATS = 3


def main() -> None:
    load_before = os.getloadavg()
    t = time.time()
    host, meta = D.load_host(assets="matched")
    load_s = time.time() - t
    t = time.time()
    data = D.to_device(host)
    jax.block_until_ready(data)
    put_s = time.time() - t
    nbytes = sum(int(np.asarray(x).nbytes) for x in host.values())
    cfg = E.Config()
    pairs_np = D.pair_starts(host, meta["n_hours"], cfg.episode_hours, cfg.lookback, "train",
                             fold=8)
    pairs = jnp.asarray(pairs_np)
    rows = []
    for B in BATCHES:
        def rollout(key, s):
            def body(carry, _):
                k, st = carry
                k, k1, k2 = jax.random.split(k, 3)
                u = jax.random.uniform(k1, (B, 2))
                act = jnp.stack([u[:, 0], -u[:, 0] * u[:, 1]], 1)  # spot long, partial hedge
                keys = jax.random.split(k2, B)
                st, obs, r, d, info = jax.vmap(
                    lambda ss, aa, kk: E.step_autoreset(cfg, data, ss, aa, kk, pairs))(
                    st, act, keys)
                return (k, st), (r, jnp.sum(obs.features) + jnp.sum(obs.account))
            (key, s), out = jax.lax.scan(body, (key, s), None, length=STEPS)
            return s, out

        f = jax.jit(rollout)
        idx = np.random.default_rng(0).integers(0, pairs_np.shape[0], B)
        s0, _ = jax.vmap(lambda a, h: E.reset(cfg, data, a, h))(
            jnp.asarray(pairs_np[idx, 0]), jnp.asarray(pairs_np[idx, 1]))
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
        med, best = float(np.median(times)), min(times)
        assert np.all(np.isfinite(np.asarray(out[0])))
        row = {"batch": B, "steps_per_call": STEPS,
               "compile_and_first_call_s": round(compile_s, 2), "median_call_s": round(med, 4),
               "asset_hours_per_s": round(B * STEPS / med),
               "best_asset_hours_per_s": round(B * STEPS / best)}
        print(json.dumps(row), flush=True)
        rows.append(row)
    out = {
        "what": "env only: random spot weight and partial perp hedge per (asset, start), "
                "autoreset to random (asset, start) pairs of fold 8's training block, "
                "observation gather; no policy network, no learning",
        "assets": len(meta["columns"]), "pairs": int(pairs_np.shape[0]),
        "features": len(meta["features"]), "data_bytes": nbytes,
        "host_load_s": round(load_s, 1), "device_put_s": round(put_s, 2),
        "config": {k: getattr(cfg, k) for k in E.Config.__dataclass_fields__},
        "machine": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(),
                    "platform": platform.platform(), "python": platform.python_version(),
                    "jax": jax.__version__, "backend": jax.default_backend(),
                    "devices": [str(d) for d in jax.devices()],
                    "xla_flags": os.environ.get("XLA_FLAGS", ""),
                    "load_avg_1_5_15_before": [round(x, 1) for x in load_before],
                    "load_avg_1_5_15_after": [round(x, 1) for x in os.getloadavg()],
                    "note": "shared host; other jobs may have run during the measurement"},
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": rows,
    }
    (HERE / "bench_cpu.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {HERE / 'bench_cpu.json'}")


if __name__ == "__main__":
    main()
