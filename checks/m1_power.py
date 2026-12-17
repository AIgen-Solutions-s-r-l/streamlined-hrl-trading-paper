"""M1 validation pilot: per-hypothesis seed differences, learning checks, power and seed count.

Review item M1, protocol docs/protocol-m1.md Sec. 10 (power before the freeze), issue #1.

Run (the experiment's environment has numpy and scipy):
    cd experiments/m1 && uv run python ../../checks/m1_power.py [RUN_DIR [OUT_FILE]]
Defaults: RUN_DIR = results/m1/pilot-val-2026-12-17 (first pilot, feed-forward EOA, code 8468893),
OUT_FILE = checks/m1_power.out. The pilot with the recurrent (GRU) EOA (code c7a3a2b) is
    cd experiments/m1 && uv run python ../../checks/m1_power.py \
        ../../results/m1/pilot-val-eoa-gru-2026-12-17 ../../checks/m1_power_eoa_gru.out

Inputs (all in RUN_DIR, VALIDATION split only; nothing here reads or computes anything on the
test split):
  raw/train_<arm>_shard<i>.pkl  phase A of `run_campaign.py --scale full`, seed i, the five learned
                                arms, three learning rates each: validation summaries (mean over
                                the 1,280 validation episodes, 256 per scenario) and training logs.
  baselines_val.json            the v1 rules and `cash` on the same validation episodes
                                (experiments/m1/tools/pilot_val_baselines.py, CPU).
  logs/stdout_shard<i>.log      wall-clock of each phase-A worker (one RTX 4090 per seed).

Sections
  1. Configuration selection exactly as protocol Sec. 5 (highest mean validation primary endpoint
     over seeds, non-finite = -100%, ties to the smaller learning rate), and how many of the three
     configurations are within noise of the selected one.
  2. Per-hypothesis (H1-H5) per-seed paired differences of the primary endpoint for the selected
     configurations: values, mean, between-seed SD, and the upper end of the two-sided 80%
     chi-square confidence interval for the SD (the SD used for power).
  2b. Reporting only (protocol Sec. 7, amendment A4): mean exposure (portfolio weight) and turnover
     of both arms next to every hypothesis, and each learned arm's validation endpoint against
     `cash` (95% t-interval over seeds; descriptive, no test).
  3. Learning sanity: training curves (mean training-episode net return per PPO update; the
     validation endpoint is not logged per update), finiteness of parameters and logs, validation
     endpoint against `cash` and against buy-and-hold.
  4. Power of the protocol's analysis by simulation: per-seed differences ~ N(mu, sigma_up^2),
     paired t-tests (two-sided for H1, H3-H5; one-sided non-inferiority for H2 with margin delta),
     Holm over the family at familywise 0.05, using m1/analysis.py's own functions. Effects: 0.5 pp
     (minimum relevant effect) for H1, H3-H5; true difference 0 against margin 0.25 pp for H2.
     Two dependence scenarios bracket Holm: (a) only the hypothesis in question is false, the
     other four true nulls at their boundary (closest to Bonferroni alpha/5, the least favourable
     for Holm); (b) all five alternatives true, independent. The exact noncentral-t power at
     alpha/5 checks the simulation. A stress section asks which SD each n tolerates.
  5. Cost of the recommended n at $0.89 per RTX 4090 GPU-hour, for the primary campaign and with
     the two cost-sensitivity campaigns (0.5x and 2x costs, protocol Sec. 8) added.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "experiments" / "m1"))
from m1 import analysis  # noqa: E402  (numpy/scipy only)

RUN = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "results" / "m1" / "pilot-val-2026-12-17"
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE / "m1_power.out"

ARMS = ["hrl2", "hrl3", "flat", "hrl2_no_eltra", "hrl2_no_skb"]
PRIMARY = "net_return"
MRE = 0.005  # protocol Sec. 8: 0.5 pp of 30-day net return
DELTA = 0.0025  # protocol Sec. 8: non-inferiority margin, 0.25 pp
ALPHA = 0.05
FAMILY = [("H1", "hrl2", "flat", "sup"), ("H2", "hrl2", "hrl3", "ni"),
          ("H3", "hrl2", "hrl2_no_eltra", "sup"), ("H4", "hrl2", "hrl2_no_skb", "sup"),
          ("H5", "hrl2", "buy_and_hold", "sup")]
NS = [5, 10, 15, 20, 30, 40, 60]
N_SIM = 20000
SIM_SEED = 20261217
GPU_PRICE = 0.89  # USD per RTX 4090 GPU-hour (task brief)
PHASE_B_MIN = (1.0, 2.0)  # GPU-minutes per seed for phase B: brief's ~1 min; upper allowance
N_CAMPAIGNS = 3  # primary (1x costs) + cost sensitivity at 0.5x and 2x (protocol Sec. 8, A4)

lines: list[str] = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def pp(x):  # fraction -> percentage points string
    return f"{100 * x:+.4f}"


# --------------------------------------------------------------------------------------------
def load_pilot():
    val, logs, finite = {}, {}, {}
    for arm in ARMS:
        rows, lg, fin = [], {}, {}
        for f in sorted((RUN / "raw").glob(f"train_{arm}_shard*.pkl")):
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            rows += d["validation"]
            for r, (s, c) in enumerate(d["runs"]):
                lg[(s, c)] = {k: np.asarray(v)[r] for k, v in d["logs"].items()}
                leaves = [np.asarray(x)[r] for lv in d["params"].values() for x in _leaves(lv)]
                fin[(s, c)] = bool(all(np.isfinite(x).all() for x in leaves)
                                   and all(np.isfinite(v).all() for v in lg[(s, c)].values()))
        val[arm], logs[arm], finite[arm] = rows, lg, fin
    base = json.loads((RUN / "baselines_val.json").read_text())
    return val, logs, finite, base


def _leaves(t):
    if isinstance(t, dict):
        for v in t.values():
            yield from _leaves(v)
    elif isinstance(t, (list, tuple)):
        for v in t:
            yield from _leaves(v)
    else:
        yield t


def endpoint(r):
    x = r[PRIMARY]
    return x if np.isfinite(x) else -1.0  # protocol Sec. 5/12


# --------------------------------------------------------------------------------------------
def sd_ci80(s, n):
    """Two-sided 80% chi-square CI for a normal SD from n observations."""
    df = n - 1
    return (s * np.sqrt(df / stats.chi2.ppf(0.90, df)), s * np.sqrt(df / stats.chi2.ppf(0.10, df)))


def holm_matrix(P):
    """Holm-adjusted p-values, row-wise (same rule as m1.analysis.holm)."""
    m = P.shape[1]
    order = np.argsort(P, axis=1)
    ps = np.take_along_axis(P, order, 1)
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * ps), axis=1)
    adj = np.empty_like(P)
    np.put_along_axis(adj, order, adj_sorted, 1)
    return adj


def sim_power(n, sig, mu, kinds, rng):
    """sig, mu: arrays [5]; returns (per-hypothesis power, Holm-adjusted p of first sims)."""
    d = rng.standard_normal((N_SIM, n, len(sig))) * sig + mu
    m = d.mean(1)
    se = d.std(1, ddof=1) / np.sqrt(n)
    P = np.empty((N_SIM, len(sig)))
    for j, k in enumerate(kinds):
        if k == "ni":
            P[:, j] = stats.t.sf((m[:, j] + DELTA) / se[:, j], n - 1)
        else:
            P[:, j] = 2 * stats.t.sf(np.abs(m[:, j] / se[:, j]), n - 1)
    adj = holm_matrix(P)
    rej = adj < ALPHA
    for j, k in enumerate(kinds):
        if k == "sup":
            rej[:, j] &= m[:, j] > 0  # power = significant in the direction of the true effect
    # self-check against the protocol's own functions on the first draws
    for i in range(50):
        raw = {}
        for j, (h, *_rest) in enumerate(FAMILY):
            raw[h] = (analysis.noninferiority(d[i, :, j], DELTA)["p"] if kinds[j] == "ni"
                      else analysis.paired_t(d[i, :, j])["p"])
        ref = analysis.holm(raw)
        assert np.allclose([ref[h] for h, *_ in FAMILY], adj[i], rtol=1e-9, atol=1e-12)
    return rej.mean(0)


def exact_power_bonf(n, sig, eff, kind, alpha):
    """Noncentral-t power at level alpha (two-sided for sup; one-sided for ni), effect > 0."""
    df = n - 1
    nc = eff / (sig / np.sqrt(n))
    if kind == "ni":
        return stats.nct.sf(stats.t.ppf(1 - alpha, df), df, nc)
    return stats.nct.sf(stats.t.ppf(1 - alpha / 2, df), df, nc)


def max_sd(n, eff, kind, alpha, target=0.8):
    """Largest sigma with exact power >= target at level alpha."""
    lo, hi = 1e-8, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if exact_power_bonf(n, mid, eff, kind, alpha) >= target:
            lo = mid
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------------------------
def main():
    val, logs, finite, base = load_pilot()
    seeds = sorted({r["seed"] for r in val["hrl2"]})
    lrs = sorted({r["lr"] for r in val["hrl2"]})
    n0 = len(seeds)
    p(f"M1 validation pilot ({RUN.relative_to(ROOT)}): phase A, --scale full, seeds",
      seeds, "; validation split only (1,280 episodes, 256 per scenario); test not evaluated.")
    p("Primary endpoint: mean 30-day net return after costs over validation episodes, per seed.")
    p("All values in percentage points (pp) of 30-day net return.")
    p()

    # ---- 1. selection ---------------------------------------------------------------------
    p("1. Configuration selection (protocol Sec. 5) and configurations within noise")
    tab = {arm: {c: {r["seed"]: endpoint(r) for r in val[arm] if r["config"] == c}
                 for c in range(len(lrs))} for arm in ARMS}
    sel = {}
    for arm in ARMS:
        score = {c: np.mean([tab[arm][c][s] for s in seeds]) for c in tab[arm]}
        best = max(sorted(score), key=lambda c: score[c])  # ties: smaller lr (first)
        sel[arm] = best
        p(f"  {arm:14s} mean over seeds: " + ", ".join(
            f"lr {lrs[c]:.0e} {pp(score[c])}" for c in sorted(score)) + f"  -> selected lr {lrs[best]:.0e}")
        within = []
        for c in sorted(score):
            if c == best:
                continue
            d = np.array([tab[arm][best][s] - tab[arm][c][s] for s in seeds])
            t = analysis.paired_t(d)
            noise = t["ci_low"] <= 0 <= t["ci_high"]
            within.append(noise)
            p(f"      selected - lr {lrs[c]:.0e}: mean {pp(t['mean'])}, SD {100 * t['sd']:.4f}, "
              f"95% t-CI [{pp(t['ci_low'])}, {pp(t['ci_high'])}] -> "
              + ("within noise" if noise else "distinguishable"))
        p(f"      configurations within noise of the selected one: {sum(within)} of {len(within)}"
          f" (so {1 + sum(within)} of {len(lrs)} are indistinguishable at 5 seeds)")
    p()

    # ---- 2. per-hypothesis differences --------------------------------------------------------
    p("2. Per-seed paired differences on validation, selected configurations")
    ep = {arm: np.array([tab[arm][sel[arm]][s] for s in seeds]) for arm in ARMS}
    for rule in ("buy_and_hold", "cash"):
        ep[rule] = np.array([base[rule][str(s)][PRIMARY] for s in seeds])
    p("  per-seed endpoint: " + "; ".join(
        f"{m} [" + ", ".join(f"{100 * x:.4f}" for x in ep[m]) + "]" for m in ep))
    hyp = {}
    p(f"  {'':4s} {'comparison':26s} {'per-seed differences (seeds ' + ','.join(map(str, seeds)) + ')':52s}"
      f" {'mean':>9s} {'SD':>8s} {'SD 80% CI':>19s}")
    for h, a, b, kind in FAMILY:
        d = ep[a] - ep[b]
        s = d.std(ddof=1)
        lo, hi = sd_ci80(s, n0)
        hyp[h] = dict(d=d, mean=d.mean(), sd=s, sd_up=hi, kind=kind)
        p(f"  {h:4s} {a + ' - ' + b:26s} [" + ", ".join(f"{100 * x:+.4f}" for x in d) + "]"
          f" {pp(d.mean()):>9s} {100 * s:8.4f} [{100 * lo:.4f}, {100 * hi:.4f}]")
    p("  SD used for power = upper end of the 80% CI (factor "
      f"{sd_ci80(1.0, n0)[1]:.3f} x the sample SD at n = {n0}).")
    p("  Caveat: these are validation means of the configuration chosen on the same validation")
    p("  data (selection optimism), over 1,280 episodes instead of the 5,120 of test.")
    p()

    # ---- 2b. exposure and turnover (reporting only) -------------------------------------------
    p("2b. Exposure and turnover next to every hypothesis (reporting only; selected configurations)")
    p("   mean weight = mean portfolio weight over hours and episodes; turnover = traded notional /")
    p("   mean value per 30-day episode. Mean over seeds (min-max over seeds).")
    vrow = {arm: {r["seed"]: r for r in val[arm] if r["config"] == sel[arm]} for arm in ARMS}
    for rule in ("buy_and_hold", "cash"):
        vrow[rule] = {s: base[rule][str(s)] for s in seeds}

    def expo(m, k):
        v = np.array([vrow[m][s][k] for s in seeds])
        return f"{v.mean():.3f} ({v.min():.3f}-{v.max():.3f})"
    p(f"  {'':4s} {'comparison':26s} {'weight A':>21s} {'weight B':>21s} {'turnover A':>21s}"
      f" {'turnover B':>21s}")
    for h, a, b, _k in FAMILY:
        p(f"  {h:4s} {a + ' - ' + b:26s} {expo(a, 'mean_weight'):>21s} {expo(b, 'mean_weight'):>21s}"
          f" {expo(a, 'turnover'):>21s} {expo(b, 'turnover'):>21s}")
    p("  Learned arms against `cash` (validation endpoint; cash = 0 on every episode):")
    for arm in ARMS:
        t = analysis.paired_t(ep[arm])
        p(f"    {arm:14s} mean {pp(t['mean'])}, 95% t-CI [{pp(t['ci_low'])}, {pp(t['ci_high'])}],"
          f" seeds > cash {(ep[arm] > 0).sum()}/{n0}, mean weight {expo(arm, 'mean_weight')},"
          f" turnover {expo(arm, 'turnover')}")
    p()

    # ---- 3. learning sanity --------------------------------------------------------------------
    p("3. Learning sanity (training curves = mean net return of the 128 training episodes of each")
    p("   PPO update, stochastic policy; validation is evaluated only after training)")
    nu = len(next(iter(logs["hrl2"].values()))["episode_return"])
    p(f"   {nu} PPO updates per run. Columns: update 1, mean of updates 100-117, mean of the last 20;")
    p("   then validation endpoint and mean portfolio weight of the deterministic policy.")
    for arm in ARMS:
        for c in range(len(lrs)):
            row = []
            for s in seeds:
                er = logs[arm][(s, c)]["episode_return"]
                row.append((er[0], er[99:117].mean(), er[-20:].mean()))
            r = np.array(row)
            vrows = {x["seed"]: x for x in val[arm] if x["config"] == c}
            vals = np.array([endpoint(vrows[s]) for s in seeds])
            w = np.array([vrows[s]["mean_weight"] for s in seeds])
            mark = " (selected)" if c == sel[arm] else ""
            p(f"  {arm:14s} lr {lrs[c]:.0e}{mark:11s} train {100 * r[:, 0].mean():+7.3f} ->"
              f" {100 * r[:, 1].mean():+7.3f} -> {100 * r[:, 2].mean():+7.3f}   val mean"
              f" {pp(vals.mean())} (min {pp(vals.min())}, max {pp(vals.max())}), seeds > cash:"
              f" {(vals > 0).sum()}/{n0}, mean weight {w.mean():.3f}")
    nonfin = [(a, k) for a in ARMS for k, ok in finite[a].items() if not ok]
    p(f"  runs with non-finite parameters or logs: {len(nonfin)} of "
      f"{sum(len(finite[a]) for a in ARMS)} {nonfin if nonfin else ''}")
    for arm in ARMS:
        ent = np.array([[logs[arm][(s, sel[arm])][k][[0, -1], 2] for k in logs[arm][(s, sel[arm])]
                         if k.endswith("_stats")] for s in seeds])
        kl = np.array([[logs[arm][(s, sel[arm])][k][:, 3].max() for k in logs[arm][(s, sel[arm])]
                        if k.endswith("_stats")] for s in seeds])
        lv = [k[:-6] for k in logs[arm][(seeds[0], sel[arm])] if k.endswith("_stats")]
        p(f"  {arm:14s} selected config, policy entropy first -> last update per level "
          + ", ".join(f"{lv[i]} {ent[:, i, 0].mean():.2f} -> {ent[:, i, 1].mean():.2f}"
                      for i in range(len(lv)))
          + f"; max approx-KL {kl.max():.4f}")
    p("  Rules on validation (mean over seeds; same episodes):")
    for rule in base:
        v = np.array([base[rule][str(s)][PRIMARY] for s in seeds])
        bys = base[rule][str(seeds[0])]["net_return_by_scenario"]
        p(f"    {rule:18s} {pp(v.mean())}   by scenario (seed {seeds[0]}): " + ", ".join(
            f"{k} {pp(x)}" for k, x in bys.items()))
    p()

    # ---- 4. power -----------------------------------------------------------------------------
    p("4. Power of the protocol's analysis (paired t, Holm over H1-H5, familywise 0.05)")
    p(f"   sigma = upper 80% CI bound from the pilot; effects: H1,H3-H5 mu = {100 * MRE} pp;"
      f" H2 mu = 0 vs margin {100 * DELTA} pp.")
    p(f"   {N_SIM} simulated campaigns per cell, generator seed {SIM_SEED}; the Holm step of every")
    p("   simulation is checked against m1.analysis.holm/paired_t/noninferiority on 50 draws.")
    kinds = [hyp[h]["kind"] for h, *_ in FAMILY]
    sig = np.array([hyp[h]["sd_up"] for h, *_ in FAMILY])
    eff = np.array([DELTA if k == "ni" else MRE for k in kinds])  # distance from H0 boundary
    mu_alt = np.array([0.0 if k == "ni" else MRE for k in kinds])
    mu_null = np.array([-DELTA if k == "ni" else 0.0 for k in kinds])
    rng = np.random.default_rng(SIM_SEED)
    p(f"   {'n':>3s}  " + "  ".join(f"{h:>26s}" for h, *_ in FAMILY))
    p(f"   {'':>3s}  " + "  ".join(f"{'(a) one false  (b) all  exact a/5':>26s}" for _ in FAMILY))
    power_a = {}
    for n in NS:
        pa = np.empty(5)
        for j in range(5):
            mu = mu_null.copy()
            mu[j] = mu_alt[j]
            pa[j] = sim_power(n, sig, mu, kinds, rng)[j]
        pb = sim_power(n, sig, mu_alt, kinds, rng)
        ex = [exact_power_bonf(n, sig[j], eff[j], kinds[j], ALPHA / 5) for j in range(5)]
        power_a[n] = pa
        p(f"   {n:3d}  " + "  ".join(f"{pa[j]:9.3f} {pb[j]:8.3f} {ex[j]:7.3f}" for j in range(5)))
    req = {}
    for j, (h, *_rest) in enumerate(FAMILY):
        ok = [n for n in NS if power_a[n][j] >= 0.8]
        req[h] = ok[0] if ok else None
    p("   smallest n in the grid with power >= 0.80 under (a): "
      + ", ".join(f"{h} {req[h]}" for h in req))
    p()
    p("   Stress: largest between-seed SD of the paired differences (pp) that still gives 80% power")
    p("   at alpha/5 (Bonferroni, a lower bound for Holm), and pilot SDs for comparison.")
    p(f"   {'n':>3s}  {'sup: 0.5 pp two-sided':>22s}  {'H2: 0.25 pp one-sided':>22s}")
    for n in NS:
        p(f"   {n:3d}  {100 * max_sd(n, MRE, 'sup', ALPHA / 5):22.3f}"
          f"  {100 * max_sd(n, DELTA, 'ni', ALPHA / 5):22.3f}")
    p("   pilot SD (upper 80%) of the selected configurations: "
      + ", ".join(f"{h} {100 * hyp[h]['sd_up']:.4f}" for h, *_ in FAMILY))
    worst = {}
    for h, a, b, kind in FAMILY:
        sds = []
        for ca in range(len(lrs)):
            cbs = range(len(lrs)) if b in ARMS else [None]
            for cb in cbs:
                da = np.array([tab[a][ca][s] for s in seeds])
                db = ep[b] if cb is None else np.array([tab[b][cb][s] for s in seeds])
                sds.append((da - db).std(ddof=1))
        worst[h] = max(sds)
    p("   largest sample SD over all 3x3 configuration pairs (any lr for either arm): "
      + ", ".join(f"{h} {100 * worst[h]:.4f}" for h in worst))
    p("   largest sample SD of a single arm's endpoint over seeds, any config: "
      + f"{100 * max(np.std([tab[a][c][s] for s in seeds], ddof=1) for a in ARMS for c in tab[a]):.4f}")
    p()

    # ---- 5. recommendation and cost -----------------------------------------------------------
    need = max([v for v in req.values() if v is not None] + [10])  # protocol minimum is 10
    p("5. Seeds and cost")
    p(f"   n for 80% power on every hypothesis under (a), with the protocol minimum of 10: {need}")
    wall = []
    for f in sorted((RUN / "logs").glob("stdout_shard*.log")):
        m = re.search(r"real\s+(\d+)m([\d.]+)s", f.read_text())
        wall.append(int(m.group(1)) + float(m.group(2)) / 60)
    wall = np.array(wall)
    p("   phase A wall-clock per seed (one RTX 4090, all five arms, incl. compilation): "
      + ", ".join(f"{x:.1f}" for x in wall) + f" min; mean {wall.mean():.1f}, max {wall.max():.1f}")
    for n in sorted({need, 20, 30}):
        lo = n * (wall.mean() + PHASE_B_MIN[0]) / 60
        hi = n * (wall.max() + PHASE_B_MIN[1]) / 60
        p(f"   n = {n:2d}: {lo:.2f}-{hi:.2f} GPU-h, ${GPU_PRICE * lo:.2f}-${GPU_PRICE * hi:.2f};"
          f" wall-clock one GPU per seed ({n} GPUs) about {wall.max() + PHASE_B_MIN[1]:.0f} min"
          f" + setup; 2 seeds per GPU ({(n + 1) // 2} GPUs) at most about"
          f" {2 * wall.max() + 2 * PHASE_B_MIN[1]:.0f} min (not measured; vmapping two seeds is"
          f" expected to be faster than 2x, bench-4090.json)")
    p(f"   with the cost-sensitivity campaigns (0.5x and 2x costs; {N_CAMPAIGNS} campaigns of the same"
      f" size):")
    for n in sorted({need, 20}):
        lo = N_CAMPAIGNS * n * (wall.mean() + PHASE_B_MIN[0]) / 60
        hi = N_CAMPAIGNS * n * (wall.max() + PHASE_B_MIN[1]) / 60
        p(f"   n = {n:2d}: {lo:.2f}-{hi:.2f} GPU-h, ${GPU_PRICE * lo:.2f}-${GPU_PRICE * hi:.2f}")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
