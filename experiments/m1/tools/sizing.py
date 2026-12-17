"""Sizing of the full campaign from the scale definition and measured throughput.

    uv run python tools/sizing.py ../../results/m1/bench-cpu-1thread.json \
        ../../results/m1/bench-cpu-multithread.json > tools/sizing_cpu.txt

Prints (1) the total work of `--scale full` (env-steps, ELTRA samples, evaluation work, analytic
FLOPs), counted from experiments/m1/m1/config.py; (2) for each benchmark file, the time that work
takes at the measured rates; (3) the per-device rates a G-device campaign needs to finish in a
target wall-clock. No GPU rate is assumed: the GPU numbers must be measured (bench.py on the GPU).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jax  # noqa: E402

from m1 import arms as A, eltra as E  # noqa: E402
from m1.baselines import BASELINES  # noqa: E402
from m1.config import SCALES, SCENARIOS, CostConfig, scenario_arrays, v1_sim_params  # noqa: E402
from m1.nets import count  # noqa: E402
from m1.profiling import eltra_forward_flops, policy_forward_flops  # noqa: E402

ELTRA_ARMS = [a for a, s in A.ARMS.items() if s.uses_eltra]


def work(sc) -> dict:
    env, ecfg, ppo = sc.env, sc.eltra, sc.ppo
    per_update = sc.n_envs * env.horizon
    updates = max(1, sc.env_steps // per_update)
    steps_run = updates * per_update
    runs = sc.seeds * len(sc.lrs)
    n_scen = len(SCENARIOS)
    val_eps = sc.val_paths_per_scenario * n_scen
    test_eps = sc.test_paths_per_scenario * n_scen
    sim = v1_sim_params()
    import jax.numpy as jnp  # noqa: PLC0415
    setup = A.Setup(sim, {k: jnp.asarray(v) for k, v in scenario_arrays(sim).items()}, env,
                    CostConfig(), ppo, ecfg)
    e_fwd = eltra_forward_flops(ecfg.window, ecfg.n_features, ecfg.hidden, ecfg.layers,
                                E.n_outputs(ecfg))
    arms = {}
    for name, spec in A.ARMS.items():
        p = A.init_params(jax.random.PRNGKey(0), spec, setup)
        pol = sum(policy_forward_flops(p[lv]) / A.level_interval(lv, env) * (1 + 3 * ppo.epochs)
                  for lv in A.level_names(spec))
        arms[name] = dict(env_steps=runs * steps_run,
                          params={lv: count(p[lv]) for lv in A.level_names(spec)},
                          flops_per_env_step=pol + (e_fwd if spec.uses_eltra else 0),
                          eval_env_steps=runs * val_eps * env.horizon
                          + sc.seeds * test_eps * env.horizon)
    eltra_samples = sc.seeds * (ecfg.steps + ecfg.conf_steps) * ecfg.batch
    eval_windows = len(ELTRA_ARMS) * (runs * val_eps + sc.seeds * test_eps) * env.horizon
    rules_steps = len(BASELINES) * sc.seeds * test_eps * env.horizon
    return dict(updates=updates, steps_per_run=steps_run, runs_per_arm=runs, arms=arms,
                eltra_samples=eltra_samples, eltra_flops_per_sample=3 * e_fwd,
                eltra_eval_windows=eval_windows, rule_eval_steps=rules_steps,
                eltra_fwd_flops=e_fwd)


def main(paths):
    sc = SCALES["full"]
    w = work(sc)
    L = [f"Full scale: {sc.seeds} seeds x {len(sc.lrs)} configs x {len(A.ARMS)} learned arms; "
         f"{sc.n_envs} envs x {sc.env.horizon} h per PPO iteration; {w['updates']} iterations; "
         f"{w['steps_per_run']:,} env-steps per run", ""]
    tot_rl = sum(a["env_steps"] for a in w["arms"].values())
    tot_fl = sum(a["env_steps"] * a["flops_per_env_step"] for a in w["arms"].values())
    L.append("1. Work")
    for n, a in w["arms"].items():
        L.append(f"   {n:14s} training env-steps {a['env_steps']:>14,}  analytic FLOPs/env-step "
                 f"{a['flops_per_env_step']:>12,.0f}  total {a['env_steps'] * a['flops_per_env_step']:.3e}"
                 f"  eval env-steps {a['eval_env_steps']:,}")
    L.append(f"   policy parameters per level (GRU {sc.ppo.hidden}, actor and critic; ELTRA "
             f"{E.count_params(E.init_params(jax.random.PRNGKey(0), sc.eltra)):,} not included)")
    for n, a in w["arms"].items():
        per = ", ".join(f"{lv} {c:,}" for lv, c in a["params"].items())
        L.append(f"   {n:14s} {sum(a['params'].values()):>9,}  ({per})")
    L += [f"   RL training total: {tot_rl:,} env-steps, {tot_fl:.3e} FLOPs (analytic; simulator and "
          f"element-wise work not counted)",
          f"   ELTRA training: {w['eltra_samples']:,} samples, "
          f"{w['eltra_samples'] * w['eltra_flops_per_sample']:.3e} FLOPs",
          f"   ELTRA inference during evaluation: {w['eltra_eval_windows']:,} windows",
          f"   rule baselines (test only): {w['rule_eval_steps']:,} env-steps", ""]
    for path in paths:
        b = json.loads(Path(path).read_text())
        L.append(f"2. Time at the rates of {Path(path).name} (commit {b.get('git', {}).get('commit', '?')[:8]}, "
                 f"cpu affinity {b.get('affinity')}, XLA_FLAGS '{b.get('xla_flags', '')}')")
        t_rl = 0.0
        for n, a in w["arms"].items():
            rates = [v for v in b["rl"].values() if v["arm"] == n]
            r = max(rates, key=lambda v: v["n_envs"])
            t = a["env_steps"] / r["env_steps_per_s"]
            t_rl += t
            L.append(f"   {n:14s} {r['env_steps_per_s']:>10,.0f} env-steps/s (n_envs {r['n_envs']}) "
                     f"-> {t / 3600:8.1f} h")
        er = max(v["samples_per_s"] for v in b["eltra_train"].values())
        ir = max(v["windows_per_s"] for v in b["eltra_inference"].values())
        t_e = w["eltra_samples"] / er
        t_i = w["eltra_eval_windows"] / ir
        L += [f"   ELTRA training {er:,.0f} samples/s -> {t_e / 3600:.1f} h",
              f"   ELTRA inference in evaluation {ir:,.0f} windows/s -> {t_i / 3600:.1f} h "
              f"(policy forward passes of the evaluation not included)",
              f"   total (RL training + ELTRA training + ELTRA in evaluation): "
              f"{(t_rl + t_e + t_i) / 3600:.1f} h on this process", ""]
    L.append("3. Per-device rates needed to finish within T_target on G devices "
             "(work split evenly; compile and evaluation policy passes excluded)")
    L.append("   T_rl_budget = 0.8 * T_target for RL, 0.1 for ELTRA training, 0.1 for ELTRA in "
             "evaluation; rates are per device")
    for g in (1, 2, 4, 8):
        for T in (1800,):
            rl = tot_rl / (0.8 * T * g)
            el = w["eltra_samples"] / (0.1 * T * g)
            ei = w["eltra_eval_windows"] / (0.1 * T * g)
            L.append(f"   G={g}: mean RL training rate >= {rl:,.0f} env-steps/s per device, ELTRA "
                     f">= {el:,.0f} samples/s, ELTRA inference >= {ei:,.0f} windows/s (T = 30 min)")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
