#!/usr/bin/env python
"""Sizing of `run_xl.py --scale full` (docs/xl-sizing.md): work per experiment, CPU rates measured
by `run_xl.py --experiment xl0` on this host, and a GPU estimate from M1's measured RTX 4090 rates.

    uv run python tools/xl_sizing.py --cpu <xl0 run dir on CPU> [--out tools/xl_sizing.txt]

PLANNING ESTIMATE. The GPU numbers are NOT measurements of this code. Two scalings of M1's 4090
rates are computed per (arm, preset, cadence) and the slower one is used:

  flops  rate = R_M1(arm) x F_M1(arm) / F_XL(arm, preset, cadence) for the policy part (F: analytic
         FLOPs per tick, M1's convention: 2 x dense weights per forward, 1 rollout pass + 3 per PPO
         epoch), plus the market pass scaled by M1's hrl2 GPU/CPU speed-up;
  cpu    rate = R_M1(arm) x C_XL / C_M1(arm), with C the CPU rates on the same host (M1: the
         feed-forward-EOA code of the 4090 measurements, docs/m1-sizing.md Sec. 2, all threads, 256
         envs; XL: this script's input, all threads, including the market pass).

M1's 4090 rates predate M1's recurrent EOA (docs/m1-sizing.md, Sec. 4a); XL uses the recurrent
EOA, whose extra cost is in XL's FLOPs and CPU rates but not in M1's GPU rates.

Both ignore what does not show in FLOPs or CPU ratios (memory traffic, kernel launches, the
sequential 12-slice scan), so the XL-0 pilot must measure them before any other experiment runs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jax  # noqa: E402

from xl import paths  # noqa: E402,F401
from xl import arms as A  # noqa: E402
from xl.config import SCALES, eoa_assets_for, n_assets, run_cfg  # noqa: E402
from m1.profiling import eltra_forward_flops, policy_forward_flops  # noqa: E402

# ---- M1 references. Two sets of RTX 4090 measurements exist (docs/m1-sizing.md, Sec. 4):
#  "recurrent": M1 with the recurrent EOA, the code XL mirrors (code c7a3a2b; medians over the five
#               GPUs of results/m1/pilot-val-eoa-gru-2026-12-17/raw/throughput_a_shard*.json, 384
#               environments per program); used for planning;
#  "ff":        M1 with the earlier feed-forward EOA (code 8468893, results/m1/pilot-val-2026-12-17/),
#               the rates named in the task (hrl2 ~1.7M, hrl3 ~0.8M, flat ~0.4M, ELTRA 0.22M);
#               reported for comparison only.
# FLOPs per env-step are the analytic counts of the same files; CPU rates are M1's on the same host
# as this script's input (AMD EPYC 9455, all threads, 256 envs: docs/m1-sizing.md Sec. 2).
REFS = {
    "recurrent": dict(
        gpu={"hrl2": 347_394.0, "hrl3": 283_473.0, "flat": 398_116.0, "hrl2_no_eltra": 383_453.0},
        flops={"hrl2": 4_198_267.0, "hrl3": 4_393_787.0, "flat": 841_984.0, "hrl2_no_eltra": 880_603.0},
        cpu={"hrl2": 45_591.0, "hrl3": 40_457.0, "flat": 57_469.0, "hrl2_no_eltra": 76_851.0},
        eltra_train=219_965.0),
    "ff": dict(
        gpu={"hrl2": 1_767_437.0, "hrl3": 820_493.0, "flat": 402_629.0, "hrl2_no_eltra": 3_410_255.0},
        flops={"hrl2": 3_692_411.0, "hrl3": 3_887_931.0, "flat": 841_984.0, "hrl2_no_eltra": 444_635.0},
        cpu={"hrl2": 61_742.0, "hrl3": 51_462.0, "flat": 57_580.0, "hrl2_no_eltra": 135_305.0},
        eltra_train=223_333.0),
}
M1_ENVS_PER_PROGRAM = 384  # 1 seed x 3 configurations x 128 environments
M1_SEQ_STEPS = 720  # sequential recurrent steps per episode (hourly GRU levels)
M1_GPU_ELTRA_INFER = 3_136_558.0  # windows/s, h 64, T 24 (bench-4090.json; ELTRA unchanged)
M1_CPU_ELTRA_TRAIN = 15_234.0  # batch 512, same host
M1_CPU_ELTRA_INFER = 101_587.0
M1_ARM = {"hrl2": "hrl2", "hrl2_no_eltra": "hrl2_no_eltra", "hrl2_filter": "hrl2",
          "hrl2_no_skb": "hrl2", "hrl2_cap": "hrl2", "hrl3": "hrl3", "flat": "flat"}
REF = REFS["recurrent"]
PRICE = 0.89
CEILING = 60.0
OVERHEAD_S = 300.0  # per job group (compile, start-up, evaluation I/O), as plan_budget.py


def eltra_flops(h: int, T: int) -> float:
    return float(eltra_forward_flops(T, 50, h, 2, 8))


def policy_flops_per_tick(arm: str, preset: str, execution: bool, sc) -> dict:
    rc = run_cfg(sc, preset, execution)
    spec = A.ARMS[arm]
    n = n_assets(preset)
    h = A.hidden_for(spec, rc, n)
    shapes = jax.eval_shape(lambda k: A.init_params(k, spec, rc, n, h), jax.random.PRNGKey(0))
    f = {lv: float(policy_forward_flops(p)) for lv, p in shapes.items()}
    e = rc.ppo.epochs
    L = rc.n_sub
    K = eoa_assets_for(preset, execution, sc.n_envs, sc.horizon)
    out = {}
    if "spa" in f:
        out["spa"] = f["spa"] / rc.m1env.k_spa * (1 + 3 * e)
    if "taa" in f:
        out["taa"] = f["taa"] / rc.m1env.k_taa * (1 + 3 * e)
    if "eoa" in f:
        out["eoa"] = f["eoa"] * L * (n + 3 * e * K)
    if "flat" in f:
        if execution:  # PPO embeds the hourly part (50 N features) once per hour (SplitObs)
            o_h = A.obs_dims(spec, n, True)["flat"][1]
            f_h = 2.0 * o_h * h
            out["flat"] = f["flat"] * L + 3 * e * ((f["flat"] - f_h) * L + f_h)
        else:
            out["flat"] = f["flat"] * L * (1 + 3 * e)
    out["total"] = sum(out.values())
    # one rollout forward per decision, no PPO (reported; evaluation is charged at the training rate)
    out["eval_total"] = (f.get("spa", 0.0) / rc.m1env.k_spa + f.get("taa", 0.0) / rc.m1env.k_taa
                         + f.get("eoa", 0.0) * L * n + f.get("flat", 0.0) * L)
    return out


def load_cpu(d: Path | None) -> dict:
    if d is None:
        return {}
    rows = [json.loads(p.read_text()) for p in sorted((d / "raw").glob("xl0_shard*.json"))]
    out = {"train": {}, "eltra": {}, "device": rows[0]["device"] if rows else None, "env": {}}
    for r in rows:
        for t in r.get("train", []):
            out["train"][(t["arm"], t["preset"], t["mode"])] = t
        for e in r.get("eltra", []):
            out["eltra"][(e["h"], e["T"])] = e
        out["env"].update(r.get("env", {}))
    return out


def gpu_rate(arm, preset, execution, cpu, sc, ref=None) -> dict:
    """Three ceilings on the GPU rate, each from one bottleneck; the planning rate is the lowest:
    flops (compute: the highest FLOP/s any M1 arm reached in the same pilot; an arm's own FLOP/s
    would count its latency twice), cpu ratio (XL's CPU cost relative to the matching M1 arm's),
    latency (M1's recurrent levels are latency-bound at its batch: the same time per sequential
    step, with XL's environments per program and sequential steps per episode)."""
    ref = ref or REF
    mode = "5min" if execution else "hourly"
    m1 = M1_ARM[arm]
    R, Cm = ref["gpu"][m1], ref["cpu"][m1]
    peak = max(ref["gpu"][a] * ref["flops"][a] for a in ref["gpu"])  # demonstrated FLOP/s
    fl = policy_flops_per_tick(arm, preset, execution, sc)
    t_pol = fl["total"] / peak  # seconds per tick at M1's best demonstrated FLOP/s
    c = cpu.get("train", {}).get((arm, preset, mode))
    speedup = ref["gpu"]["hrl2"] / ref["cpu"]["hrl2"]
    seq = M1_SEQ_STEPS * (12 if execution else 1)
    out = dict(flops_per_tick=fl["total"], flops_detail=fl,
               gpu_latency_ticks_per_s=R * sc.n_envs / M1_ENVS_PER_PROGRAM * M1_SEQ_STEPS / seq)
    if c:
        t_cpu = 1.0 / c["ticks_per_s"] + 1.0 / c["market_ticks_per_s"]
        out["cpu_ticks_per_s"] = 1.0 / t_cpu
        out["cpu_update_ticks_per_s"] = c["ticks_per_s"]
        out["cpu_market_ticks_per_s"] = c["market_ticks_per_s"]
        t_flops = t_pol + 1.0 / (c["market_ticks_per_s"] * speedup)
        out["gpu_flops_ticks_per_s"] = 1.0 / t_flops
        out["gpu_cpuratio_ticks_per_s"] = R * (1.0 / t_cpu) / Cm
        out["memory_mb_cpu_program"] = c.get("memory_mb")
    else:
        out["gpu_flops_ticks_per_s"] = 1.0 / t_pol
    out["gpu_ticks_per_s"] = min(v for k, v in out.items()
                                 if k.startswith("gpu_") and k.endswith("_ticks_per_s"))
    # evaluation ticks are charged at the training rate (conservative: no PPO update in evaluation)
    return out


def eltra_rates(h, T, cpu, ref=None) -> dict:
    ref = ref or REF
    ratio = eltra_flops(64, 24) / eltra_flops(h, T)
    tr = ref["eltra_train"] * ratio
    inf = M1_GPU_ELTRA_INFER * ratio
    out = dict(gpu_train_flops=tr, gpu_infer_flops=inf)
    c = cpu.get("eltra", {}).get((h, T))
    if c:
        out["cpu_train"] = c["samples_per_s"]
        out["cpu_infer"] = c.get("infer_windows_per_s")
        out["gpu_train_cpuratio"] = ref["eltra_train"] * c["samples_per_s"] / M1_CPU_ELTRA_TRAIN
        if c.get("infer_windows_per_s"):
            out["gpu_infer_cpuratio"] = M1_GPU_ELTRA_INFER * c["infer_windows_per_s"] / M1_CPU_ELTRA_INFER
    out["gpu_train"] = min(tr, out.get("gpu_train_cpuratio", tr))
    out["gpu_infer"] = min(inf, out.get("gpu_infer_cpuratio", inf))
    return out


def work(sc) -> list[dict]:
    """Full-scale work per experiment (counts follow run_xl.py). Cache items are
    (set, preset, condition, (h, T), episodes): a set's episodes are a prefix, and blocks already
    computed by an earlier experiment (shared cache) are not counted again."""
    H, E = sc.horizon, sc.n_envs
    nu = max(1, round(sc.fit_ticks / (E * H)))
    ticks_fit = nu * E * H
    ev_eps = sc.eval_sets * sc.eval_episodes
    val_eps = sc.val_episodes
    pool_eps = nu * E
    n_ck = len(sc.checkpoints)
    val_ticks = n_ck * val_eps * H  # validation of every checkpoint, per fit and seed
    diag = [(64, 24), (128, 72), (256, 168)]
    grid = [(h, T) for h in (64, 128, 256) for T in (24, 72, 168)]
    N = {p: n_assets(p) for p in "sml"}
    n_base = 8  # non-RL baselines (equal weight, buy-and-hold, cash, five v1 rules)
    S = sc.seeds

    def fit(arm, p, ex, seeds=S, ticks=ticks_fit):
        return [(arm, p, ex, seeds * ticks)], [(arm, p, ex, seeds * val_ticks)]

    exps = []
    # XL-1
    n_tr = math.ceil(sc.eltra_years_train * 8760 / 720)
    n_ev = math.ceil(sc.eltra_years_eval * 8760 / 720)
    win_epoch = n_tr * 20 * 720
    fits = [(h, T, sc.eltra_seeds_diag if (h, T) in diag else 1) for h, T in grid] + [(h, T, 1) for h, T in diag]
    exps.append(dict(name="XL-1 ELTRA scaling -> classification", key="xl1", groups=len(fits),
                     train=[], eval=[],
                     eltra_train=[(h, T, s * (sc.eltra_epochs * win_epoch + sc.eltra_conf_steps * sc.eltra_batch))
                                  for h, T, s in fits],
                     eltra_infer=[(h, T, s * (sc.eltra_epochs * sc.eltra_val_windows + n_ev * 20 * 720))
                                  for h, T, s in fits],
                     cache=[], contrasts=1))
    # XL-2: five arms, base evaluation
    arms2 = [("hrl2", (64, 24)), ("hrl2", (128, 72)), ("hrl2", (256, 168)), ("hrl2_no_eltra", None),
             ("hrl2_filter", (64, 24))]
    tr, ev = [], []
    for arm, _ in arms2:
        t, v = fit(arm, "m", False)
        tr += t
        ev += v + [(arm, "m", False, S * ev_eps * H)]
    cache = [(st, "m", "base", hT, n) for hT in diag
             for st, n in (("train", pool_eps), ("val", val_eps), ("eval", ev_eps))]
    exps.append(dict(name="XL-2 ELTRA scale -> policy (m, hourly)", key="xl2", groups=5,
                     train=tr, eval=ev, eltra_train=[], eltra_infer=[], cache=cache, contrasts=4))
    # XL-3
    tr, ev = [], []
    for arm, _ in arms2:  # (a) XL-2's 25 policies under six conditions
        ev.append((arm, "m", False, S * 6 * ev_eps * H))
    for arm in ("hrl2", "hrl2_no_eltra"):  # (b)
        t, v = fit(arm, "m", False)
        tr += t
        ev += v + [(arm, "m", False, S * 6 * ev_eps * H)]
    ev.append(("hrl2", "m", False, n_base * 6 * ev_eps * H))  # baselines (charged at hrl2's rate)
    # (c) replay, about 54 episodes: XL-2's arms but the filter (4) and XL-3b's (2), x seeds, and the
    # baselines; ELTRA outputs on the replay are computed per policy and shard (not cached)
    n_real = 54
    ev.append(("hrl2", "m", False, (6 * S + n_base) * n_real * H))
    real_eltra = [((64, 24), 2), ((128, 72), 1), ((256, 168), 1)]
    cache = [(st, "m", c, hT, ev_eps) for hT in diag for c in CONDS for st in ("eval",)]
    cache += [("train_stress", "m", "random", (64, 24), pool_eps), ("val", "m", "base", (64, 24), val_eps)]
    exps.append(dict(name="XL-3 robustness, stress training, sim-to-real", key="xl3", groups=6 + 2 + 1,
                     train=tr, eval=ev, eltra_train=[],
                     eltra_infer=[(hT[0], hT[1], k * S * n_real * H * N["m"]) for hT, k in real_eltra],
                     cache=cache, contrasts=3))
    # XL-4 learning-rate check (one seed, three rates)
    nu_lr = max(1, round(sc.lr_check_ticks / (E * H)))
    tr, ev, cache = [], [], []
    for p in "sml":
        for ex in (False, True):
            for arm in ("hrl2", "flat"):
                tr.append((arm, p, ex, 3 * nu_lr * E * H))
                ev.append((arm, p, ex, 3 * val_eps * H))
        cache += [("train", p, "base", (64, 24), nu_lr * E), ("val", p, "base", (64, 24), val_eps)]
    exps.append(dict(name="XL-4lr learning-rate check (reserve)", key="xl4lr", groups=6, train=tr,
                     eval=ev, eltra_train=[], eltra_infer=[], cache=cache, contrasts=0))
    # XL-4
    tr, ev, cache = [], [], []
    for p in "sml":
        for ex in (False, True):
            for arm in ("hrl2", "flat"):
                t, v = fit(arm, p, ex)
                tr += t
                ev += v + [(arm, p, ex, S * ev_eps * H)]
            ev.append(("hrl2", p, ex, n_base * ev_eps * H))
        cache += [(st, p, "base", (64, 24), n) for st, n in (("train", pool_eps), ("val", val_eps),
                                                             ("eval", ev_eps))]
    exps.append(dict(name="XL-4 assets (4/20/100) x cadence (1h/5min)", key="xl4", groups=12 + 6,
                     train=tr, eval=ev, eltra_train=[], eltra_infer=[], cache=cache, contrasts=3))
    # XL-5
    tr, ev = [], []
    for arm in ("hrl3", "hrl2_cap"):
        t, v = fit(arm, "l", True)
        tr += t
        ev += v + [(arm, "l", True, S * ev_eps * H)]
    exps.append(dict(name="XL-5 hierarchy depth (l, 5 min)", key="xl5", groups=2, train=tr, eval=ev,
                     eltra_train=[], eltra_infer=[], cache=[], contrasts=1))
    # XL-5 extension
    ne = max(1, round(sc.ext_ticks / (E * H)))
    tr, ev = [], []
    for arm in ("hrl3", "hrl2"):
        tr.append((arm, "l", True, sc.ext_seeds * ne * E * H))
        ev += [(arm, "l", True, sc.ext_seeds * (val_eps + ev_eps) * H)]
    exps.append(dict(name="XL-5ext 10M more hours, 3 seeds", key="xl5ext", groups=2, train=tr,
                     eval=ev, eltra_train=[], eltra_infer=[],
                     cache=[("train", "l", "base", (64, 24), (nu + ne) * E)], contrasts=1))
    # unique cache work in experiment order
    covered: dict = {}
    for e in exps:
        for st, p, c, hT, n in e["cache"]:
            k = (st, p, c, hT)
            new = max(0, n - covered.get(k, 0))
            covered[k] = max(covered.get(k, 0), n)
            if new:
                e["eltra_infer"].append((hT[0], hT[1], new * H * N[p]))
    return exps


CONDS = ("base", "crash", "vol_shift", "liquidity_drought", "corr_breakdown", "all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", type=Path, default=None, help="run dir of `run_xl.py --experiment xl0` on CPU")
    ap.add_argument("--gpu", type=Path, default=None,
                    help="run dir of `run_xl.py --experiment xl0` on the campaign GPU: its measured "
                         "rates replace the planning ceilings wherever a cell was measured")
    ap.add_argument("--pilot-gpu-h", type=float, default=2.0, help="GPU-hours billed for XL-0")
    ap.add_argument("--out", type=Path, default=HERE / "xl_sizing.txt")
    ap.add_argument("--note", default="", help="free text recorded in the output (host, load)")
    a = ap.parse_args()
    global REF
    sc = SCALES["full"]
    cpu = load_cpu(a.cpu)
    gpu = load_cpu(a.gpu)
    L: list[str] = []
    say = L.append
    if a.gpu:
        say("ESTIMATE of run_xl.py --scale full from XL-0's MEASURED GPU rates (one program of "
            f"{sc.n_envs} environments, one seed, one PPO update timed, compilation excluded).")
        say(f"GPU input: {a.gpu} ({gpu.get('device')}). A cell XL-0 did not measure keeps its "
            "planning ceiling (column 'GPU used' = lowest ceiling; 'measured' is empty).")
    else:
        say("PLANNING ESTIMATE of run_xl.py --scale full. GPU rates are NOT measured on this code.")
    say(f"CPU input: {a.cpu} ({cpu.get('device')}) {a.note}")
    say("")
    say("Reference: M1's RTX 4090 rates with the recurrent EOA (medians of five GPUs); the totals with "
        "the earlier feed-forward-EOA rates are given at the end for comparison.")
    say("")
    say("1. Rates per (arm, preset, cadence): ticks = simulated hours of one environment; GPU columns "
        "are ceilings from three bottlenecks, the lowest is used")
    say(f"{'arm':14s} {'cell':10s} {'FLOPs/tick':>11s} {'CPU t/s':>9s} {'(update':>9s} {'market)':>9s} "
        f"{'GPU flops':>10s} {'GPU cpu-r':>10s} {'GPU latency':>11s} {'measured':>9s} {'GPU used':>9s}")
    cells = sorted({(arm, p, ex) for e in work(sc) for arm, p, ex, _ in e["train"] + e["eval"]})
    rates = {}
    for arm, p, ex in cells:
        r = gpu_rate(arm, p, ex, cpu, sc)
        rates[(arm, p, ex)] = r
        mode = "5min" if ex else "hourly"
        m = gpu.get("train", {}).get((arm, p, mode))
        if m:  # measured on the campaign GPU: update plus market pass, as the CPU total
            r["gpu_planning_ticks_per_s"] = r["gpu_ticks_per_s"]
            r["gpu_measured_ticks_per_s"] = 1.0 / (1.0 / m["ticks_per_s"] + 1.0 / m["market_ticks_per_s"])
            r["gpu_ticks_per_s"] = r["gpu_measured_ticks_per_s"]
            r["gpu_peak_bytes_in_use"] = m.get("peak_bytes_in_use")
        say(f"{arm:14s} {p + '/' + mode:10s} {r['flops_per_tick']:11.3g} "
            f"{r.get('cpu_ticks_per_s', float('nan')):9,.0f} {r.get('cpu_update_ticks_per_s', float('nan')):9,.0f} "
            f"{r.get('cpu_market_ticks_per_s', float('nan')):9,.0f} {r['gpu_flops_ticks_per_s']:10,.0f} "
            f"{r.get('gpu_cpuratio_ticks_per_s', float('nan')):10,.0f} "
            f"{r['gpu_latency_ticks_per_s']:11,.0f} {r.get('gpu_measured_ticks_per_s', float('nan')):9,.0f} "
            f"{r['gpu_ticks_per_s']:9,.0f}")
    say("")
    say("2. ELTRA (h, T): samples/s (training) and windows/s (inference, the cache)")
    er = {}
    for h in (64, 128, 256):
        for T in (24, 72, 168):
            r = eltra_rates(h, T, cpu)
            er[(h, T)] = r
            m = gpu.get("eltra", {}).get((h, T))
            if m:
                r["gpu_train_planning"], r["gpu_infer_planning"] = r["gpu_train"], r["gpu_infer"]
                r["gpu_train"] = m["samples_per_s"]
                r["gpu_infer"] = m.get("infer_windows_per_s") or r["gpu_infer"]
                r["measured"] = True
            say(f"  h={h:3d} T={T:3d}: FLOPs/window {eltra_flops(h, T):12.4g}; CPU train "
                f"{r.get('cpu_train', float('nan')):8,.0f}, infer {r.get('cpu_infer') or float('nan'):9,.0f}; "
                f"GPU train {r['gpu_train']:10,.0f} (flops {r['gpu_train_flops']:,.0f}), "
                f"infer {r['gpu_infer']:12,.0f} (flops {r['gpu_infer_flops']:,.0f})")
    say("")
    say("3. Work and GPU time per experiment (one RTX 4090; 300 s overhead per job group)")
    say("   GPU-h: the lowest of the three ceilings in every cell (used for planning); cpu-r: the "
        "CPU-ratio ceiling alone")
    say(f"{'experiment':44s} {'train ticks':>12s} {'eval ticks':>11s} {'ELTRA train':>12s} "
        f"{'ELTRA infer':>12s} {'GPU-h':>7s} {'cpu-r':>7s} {'CPU-h':>8s}")
    rows = []
    for e in work(sc):
        g = c = gc = 0.0
        tt = sum(x[3] for x in e["train"])
        te = sum(x[3] for x in e["eval"])
        for arm, p, ex, n in e["train"] + e["eval"]:
            r = rates[(arm, p, ex)]
            g += n / r["gpu_ticks_per_s"]
            gc += n / r.get("gpu_cpuratio_ticks_per_s", r["gpu_ticks_per_s"])
            c += n / r["cpu_ticks_per_s"] if "cpu_ticks_per_s" in r else float("nan")
        for h, T, n in e["eltra_train"]:
            g += n / er[(h, T)]["gpu_train"]
            gc += n / er[(h, T)].get("gpu_train_cpuratio", er[(h, T)]["gpu_train"])
            c += n / er[(h, T)]["cpu_train"] if "cpu_train" in er[(h, T)] else float("nan")
        for h, T, n in e["eltra_infer"]:
            g += n / er[(h, T)]["gpu_infer"]
            gc += n / er[(h, T)].get("gpu_infer_cpuratio", er[(h, T)]["gpu_infer"])
            ci = er[(h, T)].get("cpu_infer")
            c += n / ci if ci else float("nan")
        g_h = g / 3600 + e["groups"] * OVERHEAD_S / 3600
        gc_h = gc / 3600 + e["groups"] * OVERHEAD_S / 3600
        ets = sum(x[2] for x in e["eltra_train"])
        eis = sum(x[2] for x in e["eltra_infer"])
        rows.append(dict(e, gpu_h=g_h, gpu_h_cpuratio=gc_h, cpu_h=c / 3600, train_ticks=tt,
                         eval_ticks=te, eltra_t=ets, eltra_i=eis))
        say(f"{e['name']:44s} {tt:12.3g} {te:11.3g} {ets:12.3g} {eis:12.3g} {g_h:7.2f} {gc_h:7.2f} "
            f"{c / 3600:8.1f}")
    tot = sum(r["gpu_h"] for r in rows)
    totc = sum(r["gpu_h_cpuratio"] for r in rows)
    pil = a.pilot_gpu_h
    say(f"{f'total (incl. XL-0 pilot {pil:.2f} GPU-h)':44s} {'':12s} {'':11s} {'':12s} {'':12s} "
        f"{tot + pil:7.2f} {totc + pil:7.2f}")
    say(f"ceiling {CEILING / PRICE:.1f} GPU-h (${CEILING:.0f} at ${PRICE}/h); target {CEILING / PRICE / 2:.1f}; "
        f"estimate ${(tot + pil) * PRICE:.2f}")
    REF = REFS["ff"]
    tot_ff = 2.0
    for e in work(sc):
        g = sum(n / gpu_rate(arm, p, ex, cpu, sc, REF)["gpu_ticks_per_s"]
                for arm, p, ex, n in e["train"] + e["eval"])
        g += sum(n / eltra_rates(h, T, cpu, REF)["gpu_train"] for h, T, n in e["eltra_train"])
        g += sum(n / eltra_rates(h, T, cpu, REF)["gpu_infer"] for h, T, n in e["eltra_infer"])
        g_h = g / 3600 + e["groups"] * OVERHEAD_S / 3600
        tot_ff += g_h
        next(r for r in rows if r["key"] == e["key"])["gpu_h_ff_reference"] = g_h
    REF = REFS["recurrent"]
    say("   with the feed-forward-EOA reference instead (the rates named in the task): "
        + ", ".join(f"{r['key']} {r['gpu_h_ff_reference']:.2f}" for r in rows)
        + f"; total {tot_ff:.2f} GPU-h (${tot_ff * PRICE:.2f})")
    say("")
    say("4. Information per GPU-hour (protocol questions answered: primary + secondary / GPU-h; a planning heuristic)")
    for r in sorted([r for r in rows if r["contrasts"]], key=lambda r: -(r["contrasts"] / r["gpu_h"])):
        say(f"  {r['name']:44s} contrasts {r['contrasts']:3d}  GPU-h {r['gpu_h']:6.2f}  "
            f"per GPU-h {r['contrasts'] / r['gpu_h']:6.2f}")
    text = "\n".join(L) + "\n"
    a.out.write_text(text)
    (a.out.parent / (a.out.stem + "_budget.json")).write_text(json.dumps(
        {r["key"]: round(r["gpu_h"], 3) for r in rows}, indent=1))
    (a.out.with_suffix(".json")).write_text(json.dumps(dict(
        rates={f"{k[0]}|{k[1]}|{'5min' if k[2] else 'hourly'}": v for k, v in rates.items()},
        eltra={f"{h}|{T}": v for (h, T), v in er.items()},
        experiments=[{k: v for k, v in r.items() if k not in ("train", "eval", "eltra_train", "eltra_infer")}
                     for r in rows]), indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()
