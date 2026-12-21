#!/usr/bin/env python
"""XL campaign of 2026-12-21 (exploratory): every number quoted in docs/xl-results.md.

EXPLORATORY (docs/protocol-xl.md). No claim of the paper may rest on any number here. Intervals
are 95 % t-intervals over the (seed, path set) units, descriptive: unadjusted for multiplicity,
never a significance or equivalence test.

Inputs:
  results/xl/xl-2026-12-21/<exp>/summary.json, logs, manifests (in the repository);
  results/xl/xl3c-2026-12-21/summary.json (XL-3 (c), if present);
  results/hrl-search/ledger.jsonl (row xl-2026-12-21);
  the release `xl-2026-12-21` (raw fits, per-episode evaluations), downloaded with
      gh release download xl-2026-12-21 -D <dir>
  Its archives are checked against results/xl/xl-2026-12-21/raw-SHA256SUMS and read in place
  (tarfile, nothing extracted).

usage (from the repository root, CPU, a few minutes):
    uv run --project experiments/xl python -I checks/xl_results.py <release dir> > checks/xl_results.out

What is recomputed: (1) the campaign's pre-declared contrasts, from the per-unit values in
summary.json, compared with the contrasts the campaign wrote (they must agree to 1e-9);
(2) exposure and turnover beside every contrast between learned arms; (3) return against gross
exposure per unit; (4) each learned arm against cash, buy-and-hold and equal weight; (5) learning
curves from the fits' validation checkpoints (raw files); (6) integrity: every fit's parameters
finite, every episode finite, logs; (7) compute from the ledger.

"Drift benchmark": buy-and-hold's net return per unit of gross exposure on the same path set and
condition, b = net_BH / gross_BH. A unit's excess over the benchmark is net - gross x b: what the
unit earned beyond holding its average gross exposure passively in the simulator's drift (with
buy-and-hold's own entry cost). It is a descriptive decomposition, linear in gross, and ignores
when the exposure was held.
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "xl" / "xl-2026-12-21"
XL3C = ROOT / "results" / "xl" / "xl3c-2026-12-21"
LEDGER = ROOT / "results" / "hrl-search" / "ledger.jsonl"
EXPS = ("xl1", "xl2", "xl3", "xl4lr", "xl4", "xl5", "xl5ext")


# ------------------------------------------------------------------------------------------------
def tci(d) -> tuple[float, float, float, int]:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return m, float("nan"), float("nan"), n
    h = float(stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return m, m - h, m + h, n


def fmt(m, lo=None, hi=None, p=6) -> str:
    if lo is None:
        return f"{m:+.{p}f}"
    return f"{m:+.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]"


def ci(d, p=6) -> str:
    m, lo, hi, n = tci(d)
    return fmt(m, lo, hi, p)


def out(*a):
    print(*a)


def summary(exp: str) -> dict:
    return json.loads((RES / exp / "summary.json").read_text())


def units(S: dict, label: str, preset="m", mode="hourly", cond="base") -> dict:
    return S["units"][f"{label}|{preset}|{mode}"][cond]


def common(a: dict, b: dict, strict: bool = True) -> list[str]:
    """Units present in both (paired); `strict`: both arms must have exactly these units."""
    ks = sorted(set(a) & set(b))
    assert ks and (not strict or len(ks) == len(a) == len(b)), (len(a), len(b), len(ks))
    return ks


def pset(k: str) -> str:
    return k.split("|")[1]


def bh_rate(S_base: dict, preset: str, mode: str, cond: str) -> dict:
    """Buy-and-hold's net return per unit gross, per path set."""
    u = units(S_base, "buy_and_hold", preset, mode, cond)
    return {pset(k): v["net_return"] / v["gross"] for k, v in u.items()}


def excess(u: dict, rate: dict) -> dict:
    return {k: v["net_return"] - v["gross"] * rate[pset(k)] for k, v in u.items()}


def arm_line(name: str, u: dict, rate: dict | None) -> str:
    nr = [v["net_return"] for v in u.values()]
    g = [v["gross"] for v in u.values()]
    to = [v["turnover"] for v in u.values()]
    s = (f"  {name:24s} n={len(u):2d} net {ci(nr)}  gross {np.mean(g):.4f}  turnover "
         f"{np.mean(to):.4f}  net/gross {np.mean(nr) / np.mean(g) if np.mean(g) > 0 else float('nan'):+.5f}")
    if rate is not None:
        s += f"  excess over drift {ci(list(excess(u, rate).values()))}"
    return s


def contrast(name: str, ua: dict, ub: dict, rate: dict | None, metric="net_return") -> dict:
    """Paired difference a - b of `metric`, with gross, turnover and the excess over the drift
    benchmark beside it; and the pooled regression of net on gross over both arms' units."""
    ks = common(ua, ub)
    d = {m: [ua[k][m] - ub[k][m] for k in ks] for m in (metric, "gross", "turnover", "net_return")}
    out(f"  {name}")
    out(f"    {metric:16s} a - b {ci(d[metric])}  (n={len(ks)})")
    out(f"    gross            a {np.mean([ua[k]['gross'] for k in ks]):.4f}  b "
        f"{np.mean([ub[k]['gross'] for k in ks]):.4f}  a - b {ci(d['gross'], 4)}  ratio a/b "
        f"{np.mean([ua[k]['gross'] for k in ks]) / np.mean([ub[k]['gross'] for k in ks]):.2f}")
    out(f"    turnover         a {np.mean([ua[k]['turnover'] for k in ks]):.4f}  b "
        f"{np.mean([ub[k]['turnover'] for k in ks]):.4f}  a - b {ci(d['turnover'], 4)}")
    r = {}
    if metric == "net_return":
        # within path set: both arms' units demeaned by their path set's mean (fixed effects), so
        # that the market's variation across path sets does not enter the slope
        sets = sorted({pset(k) for k in ks})
        x, y = [], []
        for st in sets:
            kk = [k for k in ks if pset(k) == st]
            gx = [ua[k]["gross"] for k in kk] + [ub[k]["gross"] for k in kk]
            gy = [ua[k]["net_return"] for k in kk] + [ub[k]["net_return"] for k in kk]
            x += list(np.array(gx) - np.mean(gx))
            y += list(np.array(gy) - np.mean(gy))
        sl, _, rr, _, _ = stats.linregress(x, y)
        lo_a, hi_a = min(ua[k]["gross"] for k in ks), max(ua[k]["gross"] for k in ks)
        lo_b, hi_b = min(ub[k]["gross"] for k in ks), max(ub[k]["gross"] for k in ks)
        overlap = max(lo_a, lo_b) <= min(hi_a, hi_b)
        out(f"    net on gross within path set, both arms' units: slope {sl:+.5f}, r {rr:+.3f}; "
            f"gross a {lo_a:.4f}-{hi_a:.4f}, b {lo_b:.4f}-{hi_b:.4f}, ranges overlap: {overlap}")
        if rate is not None:
            ea, eb = excess(ua, rate), excess(ub, rate)
            de = [ea[k] - eb[k] for k in ks]
            raw = tci(d["net_return"])
            share = (f"; share of the raw difference left: {np.mean(de) / raw[0]:+.2f}"
                     if raw[1] > 0 or raw[2] < 0 else "")
            out(f"    excess over drift a - b {ci(de)}{share}")
            r = dict(raw=tci(d["net_return"]), excess=tci(de))
    return r


def check_contrasts(S: dict, label: str) -> None:
    """The campaign's contrasts recomputed from its per-unit values."""
    bad = 0
    for c in S["contrasts"]:
        if "note" in c:
            continue
        if c["a"] == c["b"]:  # crash - base within an arm
            u = S["units"][f"{c['a']}|m|hourly"]
            ks = common(u["crash"], u["base"])
            d = [u["crash"][k][c["metric"]] - u["base"][k][c["metric"]] for k in ks]
        elif label == "xl4":
            p = c["preset"]
            ua = units(S, "hrl2@h64T24", p, "5min")
            ub = units(S, "hrl2@h64T24", p, "hourly")
            ks = common(ua, ub)
            d = [ua[k][c["metric"]] - ub[k][c["metric"]] for k in ks]
        else:
            ua = units(S, c["a"], c.get("preset", "m"), c.get("mode", "hourly"), c["cond"])
            ub = units(S, c["b"], c.get("preset", "m"), c.get("mode", "hourly"), c["cond"])
            ks = common(ua, ub, strict=False)  # the extension has 3 of the 5 seeds
            d = [ua[k][c["metric"]] - ub[k][c["metric"]] for k in ks]
        m, lo, hi, n = tci(d)
        ok = n == c["n"] and abs(m - c["mean"]) < 1e-9 and (
            (np.isnan(lo) and np.isnan(c["ci_low"])) or abs(lo - c["ci_low"]) < 1e-9)
        bad += not ok
    out(f"  {label}: {len(S['contrasts'])} contrasts of the campaign recomputed from its units, "
        f"{bad} differ")
    assert bad == 0


# ------------------------------------------------------------------------------------------------
def verify_release(rel: Path) -> dict:
    want = {}
    for line in (RES / "raw-SHA256SUMS").read_text().splitlines():
        h, f = line.split()
        want[f] = h
    for f, h in sorted(want.items()):
        got = hashlib.sha256((rel / f).read_bytes()).hexdigest()
        assert got == h, f"{f}: sha256 {got} != {h}"
    out(f"release archives: {len(want)} files, SHA-256 equal to results/xl/xl-2026-12-21/raw-SHA256SUMS")
    return {f.split("-raw")[0].split("xl-2026-12-21-")[1]: rel / f for f in want}


def raw_records(tar: Path, pattern: str):
    rx = re.compile(pattern)
    with tarfile.open(tar) as t:
        for m in t.getmembers():
            if m.isfile() and m.name.endswith(".pkl") and rx.search(Path(m.name).name):
                yield Path(m.name).name, pickle.load(io.BytesIO(t.extractfile(m).read()))


# ------------------------------------------------------------------------------------------------
def _leaves(t):
    if isinstance(t, dict):
        return [x for k in sorted(t) for x in _leaves(t[k])]
    if isinstance(t, (list, tuple)):
        return [x for v in t for x in _leaves(v)]
    return [t]


def integrity(arch: dict) -> dict:
    out("\n## 1. Integrity: fits, episodes, logs")
    fits = {}
    for exp in ("xl2", "xl3", "xl4lr", "xl4", "xl5", "xl5ext"):
        n, nf, seeds, curves = 0, 0, {}, {}
        for name, r in raw_records(arch[exp], r"^(xl2|xl3b|xl4lr|xl4|xl5|xl5ext)_"):
            if "params" not in r:
                continue
            n += 1
            nf += not r["params_finite"]
            key = (r["label"], r["preset"], r["mode"])
            seeds.setdefault(key, []).extend(int(s) for s in r["seeds"])
            curves.setdefault(key, []).append(r)
        fits[exp] = curves
        lab = {k: sorted(v) for k, v in seeds.items()}
        out(f"  {exp}: {n} fit files, {nf} with non-finite parameters; "
            f"{len(lab)} (arm, cell) groups, seeds per group {sorted({len(v) for v in lab.values()})}")
    n1 = sum(1 for _ in raw_records(arch["xl1"], r"^xl1_h\d+T\d+_s\d_(vol|novol)_shard"))
    out(f"  xl1: {n1} ELTRA fit files (protocol: 9 grid + 2 x 3 extra diagonal seeds + 3 no-volume = 18)")
    bad_units = 0
    tot_units = 0
    ruined = 0
    for exp in ("xl2", "xl3", "xl4", "xl5", "xl5ext"):
        S = summary(exp)
        for key, by_c in S["units"].items():
            for c, us in by_c.items():
                for u in us.values():
                    tot_units += 1
                    bad_units += u["n_nonfinite"] > 0
                    ruined += u["ruined"] > 0
    out(f"  evaluation units in the summaries: {tot_units}, with a non-finite episode: {bad_units}, "
        f"with a ruined episode: {ruined}")
    pat = re.compile(r"traceback|non-finite|diverged|exception|error|nan", re.I)
    hits = []
    for f in sorted(RES.rglob("*.log")) + sorted(RES.glob("shard*.out")) + [RES / "job.log"]:
        for line in f.read_text(errors="replace").splitlines():
            if pat.search(line) and "net return" not in line:
                hits.append((f.relative_to(RES), line.strip()[:120]))
    out(f"  log lines matching traceback|non-finite|diverged|exception|error|nan: {len(hits)}")
    for h in hits[:10]:
        out(f"    {h[0]}: {h[1]}")
    # XLA's compile-time RET_CHECK messages (seen in XL-0 too): count them, with the log line
    # before each burst and the next fit line after it
    for f in sorted(RES.glob("shard*.out")):
        lines = f.read_text(errors="replace").splitlines()
        idx = [i for i, l in enumerate(lines) if "RET_CHECK failure" in l]
        bursts, last = [], -10
        for i in idx:
            if i - last > 40:
                bursts.append(i)
            last = i
        for i in bursts:
            prev = next((lines[j] for j in range(i - 1, -1, -1) if lines[j].startswith("[")), "")
            nxt = next((lines[j] for j in range(i, len(lines)) if lines[j].startswith("[") and "fit " in lines[j]), "")
            out(f"  {f.name}: XLA RET_CHECK burst at line {i + 1} after '{prev[:90]}'; next fit: '{nxt[:110]}'")
        out(f"  {f.name}: {len(idx)} RET_CHECK lines in {len(bursts)} bursts")
    a2 = units(summary("xl2"), "hrl2@h64T24")
    a4 = units(summary("xl4"), "hrl2@h64T24", "m", "hourly")
    same = a2 == a4
    pa = [r["params"] for r in sorted(fits["xl2"][("hrl2@h64T24", "m", "hourly")], key=lambda r: list(r["seeds"]))]
    pb = [r["params"] for r in sorted(fits["xl4"][("hrl2@h64T24", "m", "hourly")], key=lambda r: list(r["seeds"]))]
    leaves = lambda t: [np.asarray(x) for x in _leaves(t)]  # noqa: E731
    same_p = all(len(leaves(x)) == len(leaves(y)) and all(np.array_equal(u, v) for u, v in
                 zip(leaves(x), leaves(y))) for x, y in zip(pa, pb))
    out(f"  XL-4's hrl2 m/hourly cell and XL-2's hrl2@h64T24: evaluation units identical {same}, "
        f"fitted parameters identical {same_p} (same seeds, rate and pool: one fit, run twice)")
    for exp in EXPS:
        m = json.loads((RES / exp / "manifest.json").read_text())
        out(f"  {exp} manifest: nshards {m['nshards']}" + (f", no_real {m['no_real']}" if "no_real" in m else ""))
    return fits


# ------------------------------------------------------------------------------------------------
def xl1() -> None:
    out("\n## 2. XL-1: ELTRA scaling -> regime classification (test set)")
    S = summary("xl1")["xl1"]
    fits = S["fits"]
    filt = S["filter"]
    by = {(f["h"], f["T"], f["inputs"], f["seed"]): f for f in fits}
    out(f"  fits: {len(fits)}; epochs run {sorted({f['epochs'] for f in fits})} of at most 15 "
        f"(early stopping on validation log-loss)")
    for inp in ("vol", "novol"):
        fl = filt[inp]
        out(f"  reference filter ({inp}): log-loss {fl['log_loss']:.4f}, balanced accuracy "
            f"{fl['balanced_accuracy']:.3f}, macro-F1 {fl['macro_f1']:.3f}, mean delay {fl['mean_delay_h']:.2f} h")
    out("  50 features (vol), seed 0: log-loss (balanced accuracy) by h x T")
    for h in (64, 128, 256):
        out("    h=%3d: " % h + "  ".join(
            f"T={T}: {by[(h, T, 'vol', 0)]['test']['log_loss']:.4f} "
            f"({by[(h, T, 'vol', 0)]['test']['balanced_accuracy']:.3f})" for T in (24, 72, 168)))
    T_eff = [by[(h, 168, "vol", 0)]["test"]["log_loss"] - by[(h, 24, "vol", 0)]["test"]["log_loss"]
             for h in (64, 128, 256)]
    h_eff = [by[(256, T, "vol", 0)]["test"]["log_loss"] - by[(64, T, "vol", 0)]["test"]["log_loss"]
             for T in (24, 72, 168)]
    out(f"  seed 0, T 168 - 24 at h = 64/128/256: {', '.join(f'{x:+.4f}' for x in T_eff)}")
    out(f"  seed 0, h 256 - 64 at T = 24/72/168: {', '.join(f'{x:+.4f}' for x in h_eff)}")
    d = [by[(256, 168, "vol", s)]["test"]["log_loss"] - by[(64, 24, "vol", s)]["test"]["log_loss"]
         for s in (0, 1, 2)]
    m, lo, hi, n = tci(d)
    p = S["primary"]
    out(f"  primary (256/168 - 64/24, 3 seeds): {fmt(m, lo, hi, 4)}; campaign: "
        f"{fmt(p['mean'], p['ci_low'], p['ci_high'], 4)}")
    assert abs(m - p["mean"]) < 1e-9 and abs(lo - p["ci_low"]) < 1e-9
    for s in (0, 1, 2):
        out(f"    seed {s}: 64/24 {by[(64, 24, 'vol', s)]['test']['log_loss']:.4f}, 128/72 "
            f"{by[(128, 72, 'vol', s)]['test']['log_loss']:.4f}, 256/168 "
            f"{by[(256, 168, 'vol', s)]['test']['log_loss']:.4f}")
    ll = [f["test"]["log_loss"] for f in fits if f["inputs"] == "vol"]
    ba = [f["test"]["balanced_accuracy"] for f in fits if f["inputs"] == "vol"]
    out(f"  vol, all 15 fits: log-loss {min(ll):.4f}-{max(ll):.4f} (filter {filt['vol']['log_loss']:.4f}, "
        f"ratio {min(ll) / filt['vol']['log_loss']:.2f}-{max(ll) / filt['vol']['log_loss']:.2f}); "
        f"balanced accuracy {min(ba):.3f}-{max(ba):.3f} (filter {filt['vol']['balanced_accuracy']:.3f}, "
        f"fraction {min(ba) / filt['vol']['balanced_accuracy']:.2f}-{max(ba) / filt['vol']['balanced_accuracy']:.2f})")
    for hT in ((64, 24), (128, 72), (256, 168)):
        a, b = by[(*hT, "vol", 0)]["test"], by[(*hT, "novol", 0)]["test"]
        out(f"  {hT[0]}/{hT[1]} seed 0: with volume {a['log_loss']:.4f} (bal. acc {a['balanced_accuracy']:.3f}); "
            f"without {b['log_loss']:.4f} ({b['balanced_accuracy']:.3f}); without / filter-without "
            f"{b['log_loss'] / filt['novol']['log_loss']:.2f}, bal. acc fraction "
            f"{b['balanced_accuracy'] / filt['novol']['balanced_accuracy']:.2f}")
    ece = [f["test"]["ece"] for f in fits]
    dl = [f["test"]["mean_delay_h"] for f in fits if f["inputs"] == "vol"]
    out(f"  ECE {min(ece):.4f}-{max(ece):.4f}; mean switch delay (vol) {min(dl):.2f}-{max(dl):.2f} h "
        f"(filter {filt['vol']['mean_delay_h']:.2f})")


# ------------------------------------------------------------------------------------------------
def xl2(S3: dict) -> None:
    out("\n## 3. XL-2: ELTRA scale -> policy (m, hourly, base)")
    S = summary("xl2")
    check_contrasts(S, "xl2")
    rate = bh_rate(S3, "m", "hourly", "base")
    out(f"  drift benchmark (buy-and-hold net / gross, per path set): "
        + ", ".join(f"{k} {v:+.5f}" for k, v in sorted(rate.items())))
    labs = ["hrl2@h64T24", "hrl2@h128T72", "hrl2@h256T168", "hrl2_no_eltra", "hrl2_filter@h64T24"]
    for lab in labs:
        out(arm_line(lab, units(S, lab), rate))
    contrast("hrl2@h256T168 - hrl2@h64T24 (primary)", units(S, "hrl2@h256T168"),
             units(S, "hrl2@h64T24"), rate)
    contrast("hrl2@h256T168 - hrl2@h64T24, episode_cvar95 (primary)", units(S, "hrl2@h256T168"),
             units(S, "hrl2@h64T24"), None, "episode_cvar95")
    for lab in labs[:3]:
        contrast(f"{lab} - hrl2_no_eltra (secondary)", units(S, lab), units(S, "hrl2_no_eltra"), rate)
    contrast("hrl2@h64T24 - hrl2_no_eltra, episode_cvar95", units(S, "hrl2@h64T24"),
             units(S, "hrl2_no_eltra"), None, "episode_cvar95")
    contrast("hrl2_filter@h64T24 - hrl2@h64T24 (reference posterior)", units(S, "hrl2_filter@h64T24"),
             units(S, "hrl2@h64T24"), rate)


def xl3(S3: dict) -> None:
    out("\n## 4. XL-3 (a, b): stress conditions and stress-randomised training (m, hourly)")
    check_contrasts(S3, "xl3")
    learned = ["hrl2@h64T24", "hrl2@h128T72", "hrl2@h256T168", "hrl2_no_eltra", "hrl2_filter@h64T24",
               "hrl2_stress@h64T24", "hrl2_no_eltra_stress"]
    out("  crash - base, per arm: max drawdown, episode CVaR, net return; and the crash drawdown per unit gross")
    for lab in learned + ["buy_and_hold", "equal_weight"]:
        u = S3["units"][f"{lab}|m|hourly"]
        ks = common(u["crash"], u["base"])
        dd = [u["crash"][k]["max_drawdown"] - u["base"][k]["max_drawdown"] for k in ks]
        cv = [u["crash"][k]["episode_cvar95"] - u["base"][k]["episode_cvar95"] for k in ks]
        nr = [u["crash"][k]["net_return"] - u["base"][k]["net_return"] for k in ks]
        g = np.mean([u["crash"][k]["gross"] for k in ks])
        ddg = np.mean([u["crash"][k]["max_drawdown"] for k in ks]) / g
        nrg = np.mean([u["crash"][k]["net_return"] for k in ks]) / g
        out(f"    {lab:22s} dd {ci(dd, 4)}  cvar {ci(cv, 4)}  net {ci(nr, 4)}  gross(crash) {g:.4f}  "
            f"crash dd/gross {ddg:.3f}  crash net/gross {nrg:+.3f}")
    conds = ("base", "crash", "vol_shift", "liquidity_drought", "corr_breakdown", "all")
    out("  mean net return per condition (and change from base):  " + " | ".join(conds))
    for lab in learned + ["buy_and_hold", "equal_weight"]:
        u = S3["units"][f"{lab}|m|hourly"]
        b0 = np.mean([v["net_return"] for v in u["base"].values()])
        out(f"    {lab:22s} " + " | ".join(
            f"{np.mean([v['net_return'] for v in u[c].values()]):+.6f} ({np.mean([v['net_return'] for v in u[c].values()]) - b0:+.6f})"
            for c in conds))
    for cond in ("crash", "base", "vol_shift", "all"):
        rate = bh_rate(S3, "m", "hourly", cond)
        for a, b in (("hrl2_stress@h64T24", "hrl2@h64T24"), ("hrl2_no_eltra_stress", "hrl2_no_eltra")):
            ua, ub = units(S3, a, cond=cond), units(S3, b, cond=cond)
            if cond == "crash":
                for m in ("max_drawdown", "episode_cvar95"):
                    contrast(f"{a} - {b}, {cond}, {m} (primary)", ua, ub, None, m)
                ks = common(ua, ub)
                rel = [ua[k]["max_drawdown"] / ua[k]["gross"] - ub[k]["max_drawdown"] / ub[k]["gross"]
                       for k in ks]
                out(f"    drawdown per unit gross, a - b: {ci(rel, 4)}")
            contrast(f"{a} - {b}, {cond}, net_return" + (" (primary)" if cond == "base" else ""),
                     ua, ub, rate)
    out("  learned arms against the baselines, base condition: see section 9")


def xl3c(S3: dict) -> None:
    out("\n## 5. XL-3 (c): simulator-trained policies on the real-data replay")
    f = XL3C / "summary.json"
    if not f.exists():
        out("  not run (no results/xl/xl3c-2026-12-21/summary.json)")
        return
    S = json.loads(f.read_text())
    src = S["real_source"]
    st = src["starts"]
    out(f"  source: {src['hours']} hours (cut at hour {src['cut_at_hour']}), {src['columns']} columns, "
        f"{src['dev_source']}; {len(st)} episodes of 720 h in folds {sorted({a for a, _ in st})}, "
        f"first start hour {min(b for _, b in st)}, last episode ends at hour {max(b for _, b in st) + 721}")
    real = S["real"]
    sim = S3["units"]
    out("  per arm: real net return [t-interval over seed x fold units], gross, turnover, IS bps, "
        "max drawdown; simulator base net; gap real - sim")
    for lab in sorted(real):
        u = real[lab]
        nr = [v["net_return"] for v in u.values()]
        s = sim.get(f"{lab}|m|hourly", {}).get("base")
        sn = np.mean([v["net_return"] for v in s.values()]) if s else float("nan")
        out(f"    {lab:22s} n={len(u):2d} net {ci(nr)}  gross {np.mean([v['gross'] for v in u.values()]):.4f}  "
            f"turnover {np.mean([v['turnover'] for v in u.values()]):.3f}  IS "
            f"{np.nanmean([v['is_bps'] for v in u.values()]):.2f} bps  dd "
            f"{np.mean([v['max_drawdown'] for v in u.values()]):.4f}  sim {sn:+.6f}  gap {np.mean(nr) - sn:+.6f}"
            f"  nonfinite {sum(v['n_nonfinite'] for v in u.values())}")
    # per fold, the baselines and one learned arm
    folds = sorted({k.split("|")[1] for k in real["cash"]}, key=lambda x: int(x[4:]))
    out("  per fold (net return): " + ", ".join(folds))
    for lab in ("buy_and_hold", "equal_weight", "hrl2@h64T24", "hrl2_no_eltra", "hrl2_stress@h64T24"):
        if lab not in real:
            continue
        row = []
        for fo in folds:
            row.append(np.mean([v["net_return"] for k, v in real[lab].items() if k.endswith(f"|{fo}")]))
        out(f"    {lab:22s} " + " ".join(f"{x:+.4f}" for x in row))
    bh = {k.split("|")[1]: v for k, v in real["buy_and_hold"].items()}
    rate = {fo: bh[fo]["net_return"] / bh[fo]["gross"] for fo in bh}
    out("  return per unit gross of buy-and-hold per fold: " + ", ".join(f"{fo} {rate[fo]:+.4f}" for fo in folds))
    learned = [l for l in real if l not in ("cash", "buy_and_hold", "equal_weight", "ma_5_20",
                                              "ma_10_50", "mean_reversion_z2", "momentum_12h", "random")]
    for lab in sorted(learned):
        u = real[lab]
        ex = [v["net_return"] - v["gross"] * rate[k.split("|")[1]] for k, v in u.items()]
        out(f"    {lab:22s} excess over buy-and-hold's return per unit gross, by fold: {ci(ex)}")
    # the folds are consecutive half-years of one market path and the seeds of a deterministic
    # policy see the same episodes: the fold (mean over seeds) is the more honest unit, n = 9
    def by_fold(u, m="net_return"):
        return {fo: np.mean([v[m] for k, v in u.items() if k.endswith(f"|{fo}")]) for fo in folds}
    out("  fold as the unit (mean over seeds per fold, n = 9): net return, and the difference with cash, "
        "buy-and-hold and equal weight")
    bhf, ewf = by_fold(real["buy_and_hold"]), by_fold(real["equal_weight"])
    for lab in sorted(learned) + ["buy_and_hold", "equal_weight", "random"]:
        f_ = by_fold(real[lab])
        out(f"    {lab:22s} net {ci(list(f_.values()))}  - buy-and-hold {ci([f_[x] - bhf[x] for x in folds])}"
            f"  - equal weight {ci([f_[x] - ewf[x] for x in folds])}  folds below 0: "
            f"{sum(v < 0 for v in f_.values())} of 9")
    for a, b in (("hrl2@h256T168", "hrl2@h64T24"), ("hrl2@h64T24", "hrl2_no_eltra"),
                 ("hrl2_stress@h64T24", "hrl2@h64T24"), ("hrl2_no_eltra_stress", "hrl2_no_eltra")):
        fa, fb = by_fold(real[a]), by_fold(real[b])
        ga, gb = by_fold(real[a], "gross"), by_fold(real[b], "gross")
        ea = {x: fa[x] - ga[x] * rate[x] for x in folds}
        eb = {x: fb[x] - gb[x] * rate[x] for x in folds}
        out(f"    fold unit, {a} - {b}: net {ci([fa[x] - fb[x] for x in folds])}, excess over drift "
            f"{ci([ea[x] - eb[x] for x in folds])}, gross {np.mean(list(ga.values())):.4f} vs "
            f"{np.mean(list(gb.values())):.4f}")
    out("  simulator vs replay, per arm: gross, turnover, shortfall (bps) in the simulator's base condition and on the replay")
    for lab in sorted(learned):
        su = sim[f"{lab}|m|hourly"]["base"]
        u = real[lab]
        g0, g1 = np.mean([v['gross'] for v in su.values()]), np.mean([v['gross'] for v in u.values()])
        t0, t1 = np.mean([v['turnover'] for v in su.values()]), np.mean([v['turnover'] for v in u.values()])
        i0, i1 = np.mean([v['is_bps'] for v in su.values()]), np.nanmean([v['is_bps'] for v in u.values()])
        out(f"    {lab:22s} gross {g0:.4f} -> {g1:.4f} (x{g1 / g0:.2f}), turnover {t0:.3f} -> {t1:.3f} "
            f"(x{t1 / t0:.2f}), IS {i0:.2f} -> {i1:.2f} (x{i1 / i0:.1f})")
    for a, b in (("hrl2@h256T168", "hrl2@h64T24"), ("hrl2@h64T24", "hrl2_no_eltra"),
                 ("hrl2_stress@h64T24", "hrl2@h64T24"), ("hrl2_no_eltra_stress", "hrl2_no_eltra")):
        if a in real and b in real:
            r2 = {k: v for k, v in real.items()}
            contrast(f"{a} - {b} on the replay (seed x fold units)", r2[a], r2[b],
                     {fo: rate[fo] for fo in rate})


# The drift benchmark per fold needs pset() to read the fold: units are "seed|foldK"


def xl4(S4: dict) -> None:
    out("\n## 6. XL-4: assets x execution cadence (base)")
    check_contrasts(S4, "xl4")
    for p in ("s", "m", "l"):
        for mode in ("hourly", "5min"):
            rate = bh_rate(S4, p, mode, "base")
            out(f"  preset {p}, {mode}: buy-and-hold net/gross per set "
                + ", ".join(f"{k} {v:+.5f}" for k, v in sorted(rate.items())))
            for lab in ("hrl2@h64T24", "flat"):
                out(arm_line(lab, units(S4, lab, p, mode), rate))
            contrast(f"hrl2 - flat, {p}/{mode} (not pre-declared)", units(S4, "hrl2@h64T24", p, mode),
                     units(S4, "flat", p, mode), rate)
        rate5 = bh_rate(S4, p, "5min", "base")
        rate1 = bh_rate(S4, p, "hourly", "base")
        ua, ub = units(S4, "hrl2@h64T24", p, "5min"), units(S4, "hrl2@h64T24", p, "hourly")
        contrast(f"hrl2 5min - hrl2 hourly, {p}, is_bps (primary)", ua, ub, None, "is_bps")
        contrast(f"hrl2 5min - hrl2 hourly, {p}, net_return (primary; drift benchmark of the 5-minute cell)",
                 ua, ub, rate5)
        _ = rate1
        ua, ub = units(S4, "flat", p, "5min"), units(S4, "flat", p, "hourly")
        contrast(f"flat 5min - flat hourly, {p}, is_bps", ua, ub, None, "is_bps")
        contrast(f"flat 5min - flat hourly, {p}, net_return", ua, ub, rate5)
    out("  cost per unit traded (is_bps is shortfall per traded notional) and gross by cell:")
    for p in ("s", "m", "l"):
        for mode in ("hourly", "5min"):
            row = []
            for lab in ("hrl2@h64T24", "flat"):
                u = units(S4, lab, p, mode)
                row.append(f"{lab} is {np.mean([v['is_bps'] for v in u.values()]):.3f} bps, "
                           f"orders/day {np.mean([v['orders_per_day'] for v in u.values()]):.2f}")
            out(f"    {p}/{mode}: " + "; ".join(row))


def xl4lr(fits: dict) -> None:
    out("\n## 7. XL-4lr: learning-rate check (1M ticks, seed 0, validation net return)")
    S = summary("xl4lr")["selection"]
    gross: dict = {}
    for (label, preset, mode), rs in fits["xl4lr"].items():
        arm, lr = label.split("@lr")
        for r in rs:
            for c in r["curve"]:
                for v in c["val"].values():
                    gross.setdefault(f"{arm}|{preset}|{mode}", {})[float(lr)] = (v["gross"], v["net_return"])
    lowest = 0
    for k, d in sorted(gross.items()):
        sel = float(S[k]["lr"])
        low = min(d, key=lambda x: d[x][0])
        is_low = bool(np.isclose(sel, low, rtol=1e-4))
        lowest += is_low
        out(f"  {k:16s} validation gross by rate: " + ", ".join(f"{x:g}: {d[x][0]:.3f}" for x in sorted(d))
            + f"; selected {sel:g} has the lowest gross: {is_low}")
    out(f"  cells where the selected rate is the one with the lowest validation gross: {lowest} of {len(gross)}")
    neg = 0
    for k, v in sorted(S.items()):
        vals = v["validation_net_return"]
        neg += all(float(x) < 0 for x in vals.values())
        spread = max(vals.values()) - min(vals.values())
        out(f"  {k:16s} selected {v['lr']:g}; validation net return " +
            ", ".join(f"{a}: {float(b):+.5f}" for a, b in vals.items()) + f"; spread {spread:.5f}")
    out(f"  cells where every rate has a negative validation net return: {neg} of {len(S)}")


def xl5(S4: dict) -> None:
    out("\n## 8. XL-5 and XL-5ext: hierarchy depth at scale (l, 5-minute, base)")
    S5, S6 = summary("xl5"), summary("xl5ext")
    check_contrasts(S5, "xl5")
    check_contrasts(S6, "xl5ext")
    rate = bh_rate(S4, "l", "5min", "base")
    for lab in ("hrl2@h64T24", "hrl2_cap@h64T24", "hrl3@h64T24", "flat"):
        out(arm_line(lab, units(S5, lab, "l", "5min"), rate))
    for lab in ("hrl2_ext@h64T24", "hrl3_ext@h64T24"):
        out(arm_line(lab, units(S6, lab, "l", "5min"), rate))
    u = lambda S, lab: units(S, lab, "l", "5min")  # noqa: E731
    for S, lab in ((S5, "hrl2@h64T24"), (S5, "hrl2_cap@h64T24"), (S5, "hrl3@h64T24"), (S5, "flat"),
                   (S6, "hrl2_ext@h64T24"), (S6, "hrl3_ext@h64T24")):
        uu = u(S, lab)
        out(f"  {lab:18s} tracking gap {np.mean([v['tracking_gap'] for v in uu.values()]):.5f}, orders/day "
            f"{np.mean([v['orders_per_day'] for v in uu.values()]):.2f}, decisions/day "
            f"{np.mean([v['decisions_per_day'] for v in uu.values()]):.0f}, is_bps "
            f"{np.mean([v['is_bps'] for v in uu.values()]):.3f}")
    contrast("hrl3 - hrl2, orders_per_day", u(S5, "hrl3@h64T24"), u(S5, "hrl2@h64T24"), None, "orders_per_day")
    contrast("hrl3 - hrl2, is_bps", u(S5, "hrl3@h64T24"), u(S5, "hrl2@h64T24"), None, "is_bps")
    contrast("hrl3 - hrl2 (primary)", u(S5, "hrl3@h64T24"), u(S5, "hrl2@h64T24"), rate)
    contrast("hrl3 - hrl2, tracking_gap (primary)", u(S5, "hrl3@h64T24"), u(S5, "hrl2@h64T24"), None,
             "tracking_gap")
    contrast("hrl2_cap - hrl2 (capacity control)", u(S5, "hrl2_cap@h64T24"), u(S5, "hrl2@h64T24"), rate)
    contrast("hrl3 - hrl2_cap", u(S5, "hrl3@h64T24"), u(S5, "hrl2_cap@h64T24"), rate)
    contrast("hrl3 - flat (not pre-declared)", u(S5, "hrl3@h64T24"), u(S5, "flat"), rate)
    contrast("hrl3_ext - hrl2_ext (primary, 15M ticks)", u(S6, "hrl3_ext@h64T24"), u(S6, "hrl2_ext@h64T24"), rate)
    contrast("hrl3_ext - hrl2_ext, tracking_gap", u(S6, "hrl3_ext@h64T24"), u(S6, "hrl2_ext@h64T24"),
             None, "tracking_gap")
    sub = lambda d: {k: v for k, v in d.items() if int(k.split("|")[0]) < 3}  # noqa: E731
    contrast("hrl3_ext - hrl3 (same seeds 0-2)", u(S6, "hrl3_ext@h64T24"), sub(u(S5, "hrl3@h64T24")), rate)
    contrast("hrl2_ext - hrl2 (same seeds 0-2)", u(S6, "hrl2_ext@h64T24"), sub(u(S5, "hrl2@h64T24")), rate)
    contrast("hrl3 - hrl2 at 5M, seeds 0-2 only", sub(u(S5, "hrl3@h64T24")), sub(u(S5, "hrl2@h64T24")), rate)


def baselines(S3: dict, S4: dict) -> None:
    out("\n## 9. Learned arms against cash, buy-and-hold and equal weight (base condition)")
    out("  net return: learned unit mean [t-interval]; paired by path set with the rule's value on it")
    cells = [("xl2/xl3", S3, "m", "hourly", ["hrl2@h64T24", "hrl2@h256T168", "hrl2_no_eltra",
                                               "hrl2_stress@h64T24", "hrl2_no_eltra_stress"])]
    for p in ("s", "m", "l"):
        for mode in ("hourly", "5min"):
            cells.append((f"xl4 {p}/{mode}", S4, p, mode, ["hrl2@h64T24", "flat"]))
    S5, S6 = summary("xl5"), summary("xl5ext")
    for name, S, p, mode, labs in cells:
        bh = units(S, "buy_and_hold", p, mode)
        ew = units(S, "equal_weight", p, mode)
        rules = {r: np.mean([v["net_return"] for v in units(S, r, p, mode).values()])
                 for r in ("ma_5_20", "ma_10_50", "mean_reversion_z2", "momentum_12h", "random")}
        best_rule = max(rules, key=rules.get)
        out(f"  {name}: buy-and-hold {np.mean([v['net_return'] for v in bh.values()]):+.6f}, "
            f"equal weight {np.mean([v['net_return'] for v in ew.values()]):+.6f}, best v1 rule "
            f"{best_rule} {rules[best_rule]:+.6f}")
        for lab in labs:
            uu = units(S, lab, p, mode)
            d_bh = [v["net_return"] - bh[f"0|{pset(k)}"]["net_return"] for k, v in uu.items()]
            d_ew = [v["net_return"] - ew[f"0|{pset(k)}"]["net_return"] for k, v in uu.items()]
            out(f"    {lab:22s} net (vs cash) {ci([v['net_return'] for v in uu.values()])}  "
                f"- buy-and-hold {ci(d_bh)}  - equal weight {ci(d_ew)}")
    bh = units(S4, "buy_and_hold", "l", "5min")
    for S, lab in ((S5, "hrl3@h64T24"), (S5, "hrl2_cap@h64T24"), (S6, "hrl3_ext@h64T24"),
                   (S6, "hrl2_ext@h64T24")):
        uu = units(S, lab, "l", "5min")
        d_bh = [v["net_return"] - bh[f"0|{pset(k)}"]["net_return"] for k, v in uu.items()]
        out(f"    l/5min {lab:18s} net (vs cash) {ci([v['net_return'] for v in uu.values()])}  "
            f"- buy-and-hold {ci(d_bh)}")
    # where buy-and-hold ranks among all arms
    out("  highest mean net return in the base condition, per cell:")
    for name, S, p, mode, _ in cells:
        allu = {k.split("|")[0]: np.mean([v["net_return"] for v in by["base"].values()])
                for k, by in S["units"].items() if k.endswith(f"|{p}|{mode}") and "base" in by}
        top = sorted(allu, key=allu.get, reverse=True)[:3]
        out(f"    {name}: " + ", ".join(f"{t} {allu[t]:+.6f}" for t in top))
    allu = {}
    for S in (S5, S6):
        for k, by in S["units"].items():
            if k.endswith("|l|5min"):
                allu[k.split("|")[0]] = np.mean([v["net_return"] for v in by["base"].values()])
    allu["buy_and_hold"] = np.mean([v["net_return"] for v in bh.values()])
    top = sorted(allu, key=allu.get, reverse=True)[:3]
    out("    xl5 l/5min: " + ", ".join(f"{t} {allu[t]:+.6f}" for t in top))


def curves(fits: dict) -> None:
    out("\n## 10. Learning curves: validation (64 episodes) at the checkpoints, mean over seeds")
    out("  net return / gross / turnover / net per unit gross at each checkpoint (ticks per seed)")
    for exp in ("xl2", "xl3", "xl4", "xl5", "xl5ext"):
        for key in sorted(fits[exp]):
            rs = fits[exp][key]
            pts: dict = {}
            for r in rs:
                for c in r["curve"]:
                    for (s, _, _), v in c["val"].items():
                        pts.setdefault(c["ticks"], []).append(v)
            row = "; ".join(f"{t / 1e6:.1f}M: {np.mean([v['net_return'] for v in vs]):+.5f} / "
                            f"{np.mean([v['gross'] for v in vs]):.3f} / {np.mean([v['turnover'] for v in vs]):.3f}"
                            f" / {np.mean([v['net_return'] for v in vs]) / np.mean([v['gross'] for v in vs]):+.4f}"
                            f" (n={len(vs)})" for t, vs in sorted(pts.items()))
            out(f"  {exp} {key[0]} {key[1]}/{key[2]}: {row}")
    rat = []
    for exp in ("xl2", "xl3", "xl4", "xl5", "xl5ext"):
        for key in sorted(fits[exp]):
            pts: dict = {}
            for r in fits[exp][key]:
                for c in r["curve"]:
                    pts.setdefault(c["ticks"], []).extend(c["val"].values())
            rat += [np.mean([v["net_return"] for v in vs]) / np.mean([v["gross"] for v in vs])
                    for vs in pts.values()]
            neg = all(np.mean([v["net_return"] for v in vs]) < 0 for vs in pts.values())
            assert neg, (exp, key)
    better = []
    for exp in ("xl2", "xl3", "xl4", "xl5"):
        for key in sorted(fits[exp]):
            pts: dict = {}
            for r in fits[exp][key]:
                for c in r["curve"]:
                    pts.setdefault(c["ticks"], []).extend(c["val"].values())
            t = sorted(pts)
            q = [np.mean([v["net_return"] for v in pts[x]]) / np.mean([v["gross"] for v in pts[x]]) for x in (t[0], t[-1])]
            better.append(q[1] > q[0])
    out(f"  (arm, cell) groups whose validation net per unit gross is higher (less negative) at 5M than "
        f"at 1M: {sum(better)} of {len(better)}")
    out(f"  validation net per unit gross over every (arm, cell, checkpoint): {min(rat):+.4f} to "
        f"{max(rat):+.4f} ({len(rat)} points); mean validation net return negative at every one")
    out("  gross on validation, last checkpoint / first checkpoint, per (arm, cell):")
    ratios = []
    for exp in ("xl2", "xl3", "xl4", "xl5"):
        for key in sorted(fits[exp]):
            pts: dict = {}
            for r in fits[exp][key]:
                for c in r["curve"]:
                    for v in c["val"].values():
                        pts.setdefault(c["ticks"], []).append(v["gross"])
            t = sorted(pts)
            ratios.append((exp, key, np.mean(pts[t[-1]]) / np.mean(pts[t[0]])))
    for exp, key, r in ratios:
        out(f"    {exp} {key[0]} {key[1]}/{key[2]}: {r:.2f}")
    out(f"  (arm, cell) groups whose validation gross fell from 1M to 5M ticks: "
        f"{sum(r < 1 for _, _, r in ratios)} of {len(ratios)}")
    out("  training rollouts (stochastic policy, the training pool's paths): mean episode return "
        "(final value / initial - 1) over the first and the last five PPO iterations, mean over seeds")
    for exp in ("xl2", "xl3", "xl4", "xl5", "xl5ext"):
        for key in sorted(fits[exp]):
            er = [np.stack([np.asarray(lg["episode_return"]) for lg in r["logs"]]) for r in fits[exp][key]]
            er = np.concatenate(er, 1)  # [updates, seeds]
            out(f"    {exp} {key[0]} {key[1]}/{key[2]}: iterations {er.shape[0]}, first five "
                f"{er[:5].mean():+.5f}, last five {er[-5:].mean():+.5f}")


def compute() -> None:
    out("\n## 11. Compute and cost")
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    r = [x for x in rows if x.get("run_id") == "xl-2026-12-21"]
    assert len(r) == 1
    r = r[0]
    out(f"  ledger row xl-2026-12-21: gpu_hours {r['gpu_hours']:.4f}, usd {r['usd']:.3f}, pod_hours "
        f"{r['pod_hours']:.4f}, status {r['status']}, failed_units {r['outcome']['failed_units']}, "
        f"script device-hours {r['outcome']['script_device_hours']}")
    for p in r["pods"]:
        out(f"    pod {p['pod']}: {p['gpus']} GPUs, {p['hours']:.4f} h, {p['gpu_hours']:.4f} GPU-h, "
            f"{p['usd']:.3f} USD, {p['status']}")
    xl0 = [x for x in rows if x.get("cycle") == "xl" and x.get("config", {}).get("experiment") == "xl0"]
    for x in xl0:
        out(f"  ledger XL-0 pilot {x['run_id']}: gpu_hours {x['gpu_hours']:.4f}, usd {x.get('usd', 0):.3f}")
    c = [x for x in rows if x.get("run_id") == "xl3c-cpu-2026-12-21" and x.get("status") != "running"]
    for x in c:
        out(f"  ledger xl3c-cpu-2026-12-21: status {x['status']}, gpu_hours {x['gpu_hours']}, "
            f"usd {x['usd']}, {x.get('compute')}")
    sp = json.loads((RES / "spend.json").read_text())
    out(f"  spend.json device-hours {sp['device_hours']:.3f}")
    total = sum(x["gpu_hours"] for x in rows if x.get("cycle") == "xl" and x.get("gpu_hours"))
    usd = sum(x.get("usd", 0) or 0 for x in rows if x.get("cycle") == "xl" and x.get("gpu_hours"))
    out(f"  cycle xl in the ledger: {total:.4f} GPU-h, {usd:.3f} USD")


def main() -> None:
    rel = Path(sys.argv[1])
    out("XL campaign 2026-12-21: recomputation for docs/xl-results.md. EXPLORATORY: no claim of "
        "the paper rests on it; intervals are descriptive 95 % t-intervals over units.")
    out("summary files: " + ", ".join(
        f"{e} {hashlib.sha256((RES / e / 'summary.json').read_bytes()).hexdigest()[:12]}" for e in EXPS))
    arch = verify_release(rel)
    fits = integrity(arch)
    S3, S4 = summary("xl3"), summary("xl4")
    xl1()
    xl2(S3)
    xl3(S3)
    xl3c(S3)
    xl4(S4)
    xl4lr(fits)
    xl5(S4)
    baselines(S3, S4)
    curves(fits)
    compute()


if __name__ == "__main__":
    main()
