"""Negative controls for the statistical tests (run once; results in bench/results/reduction_power.txt).

Run:  uv run python bench/reduction_power.py

1. Reduction to M2 (tests/test_reduction_m2.py, same seeds and sizes): the env with deliberately wrong
   parameters must fail the test's criteria (min KS p <= 1e-3, or |jump-tail z| >= 4).
2. Mutations of env.py (applied to a copy of the source in memory, never written to disk):
   gross check removed -> the review's rebalance case exceeds the cap;
   passive fills at the pre-impact touch -> the frozen-market round trip gains.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tests"))

import m2_reference  # noqa: E402
from helpers import rollout  # noqa: E402
from test_reduction_m2 import CHECK_HOURS, N_HOURS, N_PATHS, P_MIN, _jump_counts  # noqa: E402

import envs_xl  # noqa: E402
from envs_xl import Action, XLEnv, default_params, make_config  # noqa: E402

lines: list[str] = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def collect(s0, a, s1, r, d, info):
    return s1.x, info.regime


def reduction_controls():
    say("[1] reduction to M2: preset s, execution off, 4000 paths x 168 h, keys as in the test")
    cfg = make_config("s", execution=False, episode_hours=N_HOURS)
    env = XLEnv(cfg)
    x_ref, r_ref = m2_reference.simulate(N_PATHS, N_HOURS, seed=2026)
    base = default_params(cfg)
    variants = {
        "default (must pass)": base,
        "sigma x 1.1": base._replace(vol_mult=jnp.full(4, 1.1, jnp.float32)),
        "no jumps": base._replace(lam=jnp.zeros(5, jnp.float32)),
        "kappa = 0": base._replace(kappa=jnp.zeros(5, jnp.float32)),
    }
    for name, p in variants.items():
        _, (x, rg) = rollout(env, p, jax.random.key(2026), N_HOURS, N_PATHS, collect=collect)
        x, rg = np.asarray(x, np.float64), np.asarray(rg)
        p_lev = min(stats.ks_2samp(x[:, h - 1, a], x_ref[:, h - 1]).pvalue for h in CHECK_HOURS for a in range(4))
        p_inc = min(stats.ks_2samp(x[:, h - 1, a] - x[:, h - 2, a], x_ref[:, h - 1] - x_ref[:, h - 2]).pvalue
                    for h in (24, 168) for a in range(4))
        ce, cr = _jump_counts(x, rg), _jump_counts(x_ref, r_ref)
        z = [(ce[:, a].mean() - cr.mean()) / np.sqrt(ce[:, a].var() / N_PATHS + cr.var() / N_PATHS) for a in range(4)]
        fails = (p_lev <= P_MIN) or (p_inc <= P_MIN) or max(abs(v) for v in z) >= 4
        say(f"  {name:20s} min KS p levels {p_lev:.2e}  increments {p_inc:.2e}  jump-tail z "
            f"{', '.join(f'{v:.2f}' for v in z)}  -> {'FAILS the test' if fails else 'passes the test'}")


def mutated_env_module(old: str, new: str):
    src = (Path(envs_xl.__file__).parent / "env.py").read_text()
    assert src.count(old) == 1, old
    mod = types.ModuleType("envs_xl.env_mutant")
    mod.__package__ = "envs_xl"
    exec(compile(src.replace(old, new), "env_mutant.py", "exec"), mod.__dict__)
    return mod


def gross_case(env_cls):
    cfg = make_config("s", execution=False)
    env = env_cls(cfg)
    params = default_params(cfg)
    s, _ = env.reset(jax.random.key(0), params)
    z = jnp.zeros(4, jnp.float32)
    for k in (1, 2):
        s, *_ = env.step(s, Action(jnp.array([1.0, 0, 0, 0], jnp.float32), z, z), jax.random.key(k), params)
    s, _, _, _, info = env.step(s, Action(jnp.array([0, 1 / 3, 1 / 3, 1 / 3], jnp.float32), z, z), jax.random.key(5), params)
    return float(info.gross)


def passive_case(env_cls):
    import test_execution as te

    cfg = make_config("s", execution=True)
    env = env_cls(cfg)
    params = te._frozen_market(cfg, participation=0.1, depth_ratio=0.0, flow_adverse=0.0, kappa_perm=np.full(4, 5.0))
    s, _ = env.reset(jax.random.key(0), params)
    v0 = te._value64(s, params)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    worst = -np.inf
    for t in range(12 * 20):
        sign = 1.0 if (t // 12) % 2 == 0 else -1.0
        a = Action(jnp.asarray(sign * rng.uniform(0.1, 0.25, 4), jnp.float32), jnp.zeros(4, jnp.float32), jnp.ones(4, jnp.float32))
        s, *_ = step(s, a, jax.random.key(t), params)
        worst = max(worst, te._value64(s, params) - v0)
    return worst


def mutations():
    say("[2] mutations of env.py (in memory)")
    g_ok = gross_case(XLEnv)
    m = mutated_env_module("    return jnp.where(inc, alpha, 1.0)\n", "    return jnp.ones_like(pos)\n")
    g_mut = gross_case(m.XLEnv)
    say(f"  gross after the review's rebalance: with the check {g_ok:.4f}, without {g_mut:.4f} (cap 1.0)")
    p_ok = passive_case(XLEnv)
    m = mutated_env_module("pp = pf * (1.0 + d1 - jnp.sign(pas) * hs + khat * pas)", "pp = pf * (1.0 + d1 - jnp.sign(pas) * hs)")
    p_mut = passive_case(m.XLEnv)
    say(f"  largest value gain over the start, frozen-market passive round trips: correct {p_ok:.6f}, "
        f"pre-impact passive fills {p_mut:.2f} (currency)")


if __name__ == "__main__":
    reduction_controls()
    mutations()
    out = HERE / "results" / "reduction_power.txt"
    out.write_text("\n".join(lines) + "\n")
