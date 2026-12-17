"""Compute estimate of the exploratory plan (docs/protocol-xl.md), in env-steps, ELTRA samples and
planning GPU-hours.

Run:  uv run python bench/plan_budget.py [--cpu bench/results/cpu.json]
Writes bench/results/plan_budget.txt.

Everything here is a PLANNING ESTIMATE, not a measurement. Work counts (ticks, ELTRA samples) follow
from the design in docs/protocol-xl.md. They become GPU-hours only through two planning rates taken
from docs/m1-gpu-sizing-review-codex.md. That review calls them low-confidence central values for a
cached fixed-shape simulator on one RTX 4090, never measured on this code:

  E_BASE = 0.5e6   ELTRA training examples/s (h=64, T=24, d=50, 2-layer LSTM, batch 4096)
  R_BASE = 0.25e6  joint policy+env+update ticks/s, 20 assets, hourly

The pilot (XL-0) measures both and this script is rerun with the measured values (--e-base, --r-base).

Scaling rules (assumptions, stated in the protocol):
  * ELTRA cost per example  f(h, T) = (T / 24) * C(h) / C(64),  C(h) = h (d + h) + 2 h^2
    (two LSTM layers, inputs d and h; per-step cost O(h (input + h)), item D).
    Inference-only = 1/3 of a training example.
  * Ticks/s of a preset and mode: R_BASE x min(1, env rate / env rate of m-hourly), using the CPU env
    rates measured in bench/results/cpu.json (best batch); with execution on, also at most
    R_hourly(preset) / 12 because the execution policy acts every slice. Pessimistic.
  * 300 s fixed overhead per job group (compile, start-up, evaluation, checkpoints; Codex placeholder).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

D_FEAT = 50
PRICE_PER_GPU_HOUR = 0.89
CEILING_USD = 60.0
OVERHEAD_S = 300.0
N_SUB = 12


def c(h: int) -> float:
    return h * (D_FEAT + h) + 2 * h * h


def f(h: int, T: int) -> float:
    return (T / 24) * c(h) / c(64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="bench/results/cpu.json")
    ap.add_argument("--e-base", type=float, default=0.5e6)
    ap.add_argument("--r-base", type=float, default=0.25e6)
    ap.add_argument("--out", default="bench/results/plan_budget.txt")
    a = ap.parse_args()
    rows = json.loads(Path(a.cpu).read_text())["rows"]

    def env_rate(preset, mode):
        return max(r["sim_hours_per_s"] for r in rows if r["preset"] == preset and r["mode"] == mode)

    ref = env_rate("m", "hourly")
    R = {}
    for p in "sml":
        R[(p, "hourly")] = a.r_base * min(1.0, env_rate(p, "hourly") / ref)
        R[(p, "exec")] = min(a.r_base * min(1.0, env_rate(p, "exec-hour") / ref), R[(p, "hourly")] / N_SUB)
    E = a.e_base
    n_assets = {"s": 4, "m": 20, "l": 100}
    out: list[str] = []
    say = out.append

    say("PLANNING ESTIMATE (not a measurement). Rates: E_BASE = %.3g ex/s, R_BASE = %.3g ticks/s" % (a.e_base, a.r_base))
    say("CPU env rates (sim-hours/s, best batch) from %s; m-hourly reference %.0f" % (a.cpu, ref))
    for k, v in sorted(R.items()):
        say(f"  planning ticks/s {k[0]}-{k[1]:6s}: {v:12.0f} simulated hours/s")
    say("ELTRA cost factors f(h, T):")
    for h in (64, 128, 256):
        say("  h=%3d: " % h + "  ".join(f"T={T}: {f(h, T):6.2f}" for T in (24, 72, 168)))

    exps = []

    # XL-0 pilot: fixed allowance
    exps.append(("XL-0 pilot", {"gpu_s": 2.0 * 3600, "groups": 0, "ticks": 0, "eltra": 0}))

    # XL-1 ELTRA scaling (supervised). 8 simulated years x 20 assets of windows, <= 15 epochs.
    windows = 8 * 8760 * 20
    epochs = 15
    eltra = 0.0
    gpu = 0.0
    grid = [(h, T) for h in (64, 128, 256) for T in (24, 72, 168)]
    diag = [(64, 24), (128, 72), (256, 168)]
    for h, T in grid:
        seeds = 3 if (h, T) in diag else 1
        seeds += 1 if (h, T) in diag else 0  # second input set (no volume features): diagonal, seed 0
        n = windows * epochs * seeds
        eltra += n
        gpu += n * f(h, T) / E
    exps.append(("XL-1 ELTRA scaling -> regime classification", {"gpu_s": gpu, "groups": len(grid) + len(diag),
                                                                  "ticks": 0, "eltra": eltra}))

    # XL-2 ELTRA scale -> policy, preset m hourly. 5 arms x 5 seeds x 5M ticks; ELTRA features cached
    # on a shared 5M-hour training pool (20 assets) and on the evaluation pools of XL-3a.
    ticks = 5 * 5 * 5e6
    pool = 5e6 * 20
    infer = sum(pool * f(h, T) / 3 for h, T in diag)
    gpu = ticks / R[("m", "hourly")] + infer / E
    exps.append(("XL-2 ELTRA scale -> policy (m, hourly)", {"gpu_s": gpu, "groups": 5 + 3, "ticks": ticks, "eltra": 3 * pool}))

    # XL-3 robustness. (a) evaluate 25 XL-2 policies on 6 conditions x 3 path sets x 200 episodes x 720 h;
    # (b) stress-randomised training: 2 arms x 5 seeds x 5M; evaluated as (a); (c) sim-to-real (replay).
    eval_ticks = (25 + 10) * 6 * 3 * 200 * 720
    train_ticks = 2 * 5 * 5e6
    eval_pool = 6 * 3 * 200 * 720 * 20 + 5e6 * 20  # eval paths + the randomised training pool
    infer = sum(eval_pool * f(h, T) / 3 for h, T in diag)
    gpu = (eval_ticks + train_ticks) / R[("m", "hourly")] + infer / E + 0.1 * 3600
    exps.append(("XL-3 robustness: stress, shift, sim-to-real", {"gpu_s": gpu, "groups": 6 + 2 + 1,
                                                                 "ticks": eval_ticks + train_ticks, "eltra": 3 * eval_pool}))

    # XL-4 assets x frequency: 2 learned arms x 3 presets x 2 frequencies x 5 seeds x 5M simulated hours.
    gpu, ticks, eltra = 0.0, 0.0, 0.0
    for p in "sml":
        for mode in ("hourly", "exec"):
            t = 2 * 5 * 5e6
            ticks += t * (N_SUB if mode == "exec" else 1)
            gpu += t / R[(p, mode)]
        pool = 5e6 * n_assets[p]
        eltra += pool
        gpu += pool * f(64, 24) / 3 / E
    exps.append(("XL-4 assets (4/20/100) x frequency (1h/5min)", {"gpu_s": gpu, "groups": 12 + 3, "ticks": ticks, "eltra": eltra}))

    # XL-5 depth at scale, preset l, execution on: 2 new arms (hrl3, capacity control; hrl2 and flat
    # are XL-4's l/5-min cell) x 5 seeds x 5M h; hrl3 and hrl2 extended on 3 seeds x +10M h.
    hours = 2 * 5 * 5e6 + 2 * 3 * 10e6
    gpu = hours / R[("l", "exec")]
    exps.append(("XL-5 hierarchy depth 2 vs 3 (l, 5 min)", {"gpu_s": gpu, "groups": 4, "ticks": hours * N_SUB, "eltra": 0}))

    say("")
    say(f"{'experiment':48s} {'policy ticks':>14s} {'ELTRA samples':>14s} {'compute h':>10s} {'overhead h':>10s} {'total h':>8s} {'cum h':>7s} {'cum $':>7s}")
    cum = 0.0
    for name, e in exps:
        oh = e["groups"] * OVERHEAD_S / 3600
        tot = e["gpu_s"] / 3600 + oh
        cum += tot
        say(f"{name:48s} {e['ticks']:14.3g} {e['eltra']:14.3g} {e['gpu_s'] / 3600:10.2f} {oh:10.2f} {tot:8.2f} {cum:7.2f} {cum * PRICE_PER_GPU_HOUR:7.2f}")
    ceiling_h = CEILING_USD / PRICE_PER_GPU_HOUR
    say("")
    say(f"ceiling {ceiling_h:.1f} GPU-h (${CEILING_USD:.0f} at ${PRICE_PER_GPU_HOUR}/h); planning target {ceiling_h / 2:.1f} GPU-h")
    say(f"planned total {cum:.2f} GPU-h = ${cum * PRICE_PER_GPU_HOUR:.2f}; reserve to the planning target "
        f"{ceiling_h / 2 - cum:.2f} GPU-h; to the ceiling {ceiling_h - cum:.2f} GPU-h")
    text = "\n".join(out) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
