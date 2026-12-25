#!/usr/bin/env python
"""Two updates of every arm of the execution study on CPU, with a save and a restore (docs/exec-study-plan.md,
step 3). NOT A RESULT: four episodes per update of the smoke stream, no evaluation, no shortfall printed.

    cd experiments/xl && uv run python ../../checks/exec_arms_smoke.py > ../../checks/exec_arms_smoke.out

Preset m, 168 hours, every (arm, environment) the study trains, one process each. A run of two updates is
compared, bit for bit, with one that is saved after the first update, read back and continued. Starting
offsets: ILLUSTRATIVE, only to use the path; step 4 calibrates them. Exits with 1 if a check fails.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "xl"))

START = {"H": {"up0": [0.5], "lo": [-1.0, -0.5]}, "F": {"f": [-1.5, -1.0]}, "H-fixed": {"up0": [0.5]}}
JOBS = [(a, e) for e in ("positive", "negative", "default") for a in ("H", "F")]
JOBS += [(a, "positive") for a in ("H-fixed", "F-belief", "H-free")]
SEED, N_ENVS, HORIZON_H, LR = 2_900_000, 4, 5.628, 3e-4


def work(job: tuple[str, str]) -> dict:
    name, env = job
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from xl import campaign as C, exec_arms as EA, exec_env as X, marms as MA, mtask as T  # noqa: PLC0415
    from m1.features import FEATURE_LOOKBACK  # noqa: PLC0415 (xl puts m1 on the path)
    from m1.market import Normalizer  # noqa: PLC0415
    from xl.backend import SimBackend  # noqa: PLC0415
    from xl.exec_streams import ExecDataSet, stream_key  # noqa: PLC0415
    from xl.market import Need, env_config, env_params, market_path, raw_features  # noqa: PLC0415

    rc = T.task_rc(n_envs=N_ENVS)
    pe, be = T.task_params(env_params(rc), X.MAX_GROSS), SimBackend(rc)
    k_norm = ExecDataSet("smoke_norm", "smoke", 1, "smoke", 4, 4).block(0)[0]
    raw = jax.jit(jax.vmap(lambda k: raw_features(market_path(k, env_config(rc), pe, rc.n_bars())[0])))(k_norm)
    f = np.asarray(raw, np.float64)[:, :, FEATURE_LOOKBACK:].reshape(-1, raw.shape[-1])
    norm = Normalizer(jnp.asarray(f.mean(0), jnp.float32), jnp.asarray(np.maximum(f.std(0), 1e-8), jnp.float32))
    pool = ExecDataSet("smoke_train", "smoke", 0, "smoke", 2 * N_ENVS, N_ENVS)

    arm = EA.make_arm(name, be.n, HORIZON_H, START, n_envs=N_ENVS)
    key, lr = stream_key("policy", (SEED, name), "smoke"), jnp.float32(LR)
    state = first = jax.jit(MA.make_init(arm))(key, lr)
    upd = jax.jit(EA.make_update(arm, X.ENVS[env], be, pe))
    eps = [C.market(rc, pe, *pool.block(b), Need(feats=True), None, norm) for b in range(2)]
    logs = []

    def step(state, u):
        p, o, log = upd(*state, eps[u], key, jnp.int32(u), lr)
        logs.append(log)
        return p, o
    with tempfile.TemporaryDirectory() as d:
        state = step(state, 0)
        C.save(state, Path(d) / "ckpt.pkl")
        end = step(state, 1)
        again = step(jax.tree_util.tree_map(jnp.asarray, C.load(Path(d) / "ckpt.pkl")), 1)
    leaves = jax.tree_util.tree_leaves
    same = all(np.array_equal(a, b) for a, b in zip(leaves(end), leaves(again), strict=True))
    moved = all(any(not np.array_equal(a, b) for a, b in zip(leaves(first[0][lv]), leaves(end[0][lv])))
                for lv in arm.levels())
    flags = {k: float(sum(np.asarray(x[k]) for x in logs)) for k in ("bad", "gross_bound", "px_bad", "nonfinite_update")}
    finite = all(np.isfinite(np.asarray(x)).all() for x in leaves((end, logs)))
    return dict(params=MA.n_params(end[0]), levels="+".join(arm.levels()), finite=finite, moved=moved, same=same,
                flags=int(sum(flags.values())))


def main() -> int:
    os.environ["JAX_PLATFORMS"] = "cpu"
    n = min(len(JOBS), max(1, (os.cpu_count() or 1) // 4))
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(work, JOBS))
    print("NOT A RESULT: smoke run of the execution study's arms (two updates of four episodes, smoke stream)")
    print(f"{'arm':9} {'environment':12} {'levels':7} {'parameters':>10} {'finite':>7} {'all levels moved':>17} "
          f"{'restore = straight run':>23} {'episode flags':>14}")
    ok = True
    for (a, e), r in zip(JOBS, res):
        ok &= r["finite"] and r["moved"] and r["same"] and not r["flags"]
        print(f"{a:9} {e:12} {r['levels']:7} {r['params']:10,} {r['finite']!s:>7} {r['moved']!s:>17} "
              f"{r['same']!s:>23} {r['flags']:14}")
    print("all checks pass" if ok else "A CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
