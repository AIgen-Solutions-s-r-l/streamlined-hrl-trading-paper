"""Statistics of edge batch E1 (docs/protocol-real-e1.md §7-8) from results/edge/e1/ledger.

Run:  uv run --with numpy --with scipy python checks/e1_stats.py
Writes its printed results to checks/e1_stats.out (next to this file).

Definitions (all fixed in experiments/edge/grid_e1.json before any result):
  daily net returns r_t of the nine test blocks concatenated (T = 1642);
  SR = sqrt(365) mean / SD (ddof 1); HAC 95% CI by Lo's delta method with a Newey-West
  (Bartlett, 21 lags) long-run covariance of (r - mu, (r - mu)^2 - s^2);
  CVaR_0.95 of daily losses L = -r (Rockafellar-Uryasev, closed form at the empirical VaR, item C);
  DSR (Bailey and Lopez de Prado 2014) with K = 10 and the cross-trial variance of daily SRs;
  PBO by CSCV over the nine test blocks (4/5 splits both ways, 252) and over 18 quarters
  (C(18,9) = 48,620); threshold SR* = 1.5 + Phi^-1(1 - 0.05/K) sqrt((1 + 1.5^2/730)/Y).
"""
from __future__ import annotations

import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parent.parent
LEDGER_DIR = ROOT / "results" / "edge" / "e1"
GRID = json.loads((ROOT / "experiments" / "edge" / "grid_e1.json").read_text())
OUT = Path(__file__).with_suffix(".out")
LINES: list[str] = []
EULER = 0.5772156649015329
K = 10
LAGS = 21


def emit(s: str = "") -> None:
    print(s)
    LINES.append(s)


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def sharpe_d(r: np.ndarray) -> float:
    sd = np.std(r, ddof=1)
    return float(np.mean(r) / sd) if sd > 0 else float("nan")


def hac_sr_se_d(r: np.ndarray, lags: int = LAGS) -> float:
    """Lo (2002) GMM delta-method SE of the daily SR, Newey-West Bartlett weights."""
    T = len(r)
    mu = r.mean()
    s2 = np.mean((r - mu) ** 2)
    if s2 <= 0:
        return float("nan")
    psi = np.stack([r - mu, (r - mu) ** 2 - s2], 1)
    omega = psi.T @ psi / T
    for l in range(1, lags + 1):
        g = psi[l:].T @ psi[:-l] / T
        omega += (1 - l / (lags + 1)) * (g + g.T)
    sig = math.sqrt(s2)
    grad = np.array([1 / sig, -mu / (2 * sig ** 3)])
    return float(math.sqrt(grad @ omega @ grad / T))


def iid_sr_se_d(sr_d: float, T: int) -> float:
    return math.sqrt((1 + sr_d ** 2 / 2) / T)


def cvar95(r: np.ndarray, beta: float = 0.95) -> float:
    L = np.sort(-r)
    N = len(L)
    k = math.ceil(beta * N)
    return float(((k - beta * N) * L[k - 1] + L[k:].sum()) / ((1 - beta) * N))


def max_drawdown(r: np.ndarray) -> float:
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float(np.max(1 - eq / peak))


def moments(r: np.ndarray) -> tuple[float, float]:
    m = r.mean()
    s = r.std()
    if s == 0:
        return float("nan"), float("nan")
    z = (r - m) / s
    return float(np.mean(z ** 3)), float(np.mean(z ** 4))


def emax(k: int) -> float:
    if k <= 1:
        return 0.0
    return (1 - EULER) * norm.ppf(1 - 1 / k) + EULER * norm.ppf(1 - 1 / (k * math.e))


def dsr(r: np.ndarray, v_trials: float, k: int) -> float:
    sr = sharpe_d(r)
    if not np.isfinite(sr):
        return float("nan")
    sk, ku = moments(r)
    sr0 = math.sqrt(v_trials) * emax(k)
    den = 1 - sk * sr + (ku - 1) / 4 * sr ** 2
    return float(norm.cdf((sr - sr0) * math.sqrt(len(r) - 1) / math.sqrt(den)))


def threshold(k: int, T: int, target: float = 1.5) -> tuple[float, float]:
    Y = T / 365
    se = math.sqrt((1 + target ** 2 / 730) / Y)
    return target + norm.ppf(1 - 0.05 / k) * se, se


def ann(sr_d: float) -> float:
    return sr_d * math.sqrt(365)


# CSCV ---------------------------------------------------------------------------------------
def cscv(R: np.ndarray, groups: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]):
    """R [T, N] trial returns; groups [T] block id; splits of block ids (IS, OOS).
    Returns logits, IS-best OOS SRs, IS-best IS SRs, chosen indices."""
    G = int(groups.max()) + 1
    N = R.shape[1]
    S1 = np.stack([R[groups == g].sum(0) for g in range(G)])
    S2 = np.stack([(R[groups == g] ** 2).sum(0) for g in range(G)])
    n = np.array([(groups == g).sum() for g in range(G)], float)

    def sr_of(mask):
        m = mask.astype(float)
        nn = m @ n
        s1 = m @ S1
        s2 = m @ S2
        mean = s1 / nn
        var = (s2 - nn * mean ** 2) / (nn - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sr = np.where(var > 1e-30, mean / np.sqrt(np.maximum(var, 1e-300)), np.nan)
        return sr

    logits, oos_best, is_best, chosen = [], [], [], []
    for is_ids, oos_ids in splits:
        mi = np.zeros(G, bool)
        mi[is_ids] = True
        mo = np.zeros(G, bool)
        mo[oos_ids] = True
        si, so = sr_of(mi), sr_of(mo)
        si_r = np.where(np.isfinite(si), si, -np.inf)
        best = int(np.argmax(si_r))          # ties: first in trial order
        so_r = np.where(np.isfinite(so), so, -np.inf)
        rk = rankdata(so_r, method="average")[best]
        w = rk / (N + 1)
        logits.append(math.log(w / (1 - w)))
        oos_best.append(so[best])
        is_best.append(si[best])
        chosen.append(best)
    return np.array(logits), np.array(oos_best), np.array(is_best), np.array(chosen)


# ---------------------------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------------------------
def load_ledger():
    p = LEDGER_DIR / "ledger.jsonl.gz"
    text = gzip.open(p, "rt").read() if p.exists() else (LEDGER_DIR / "ledger.jsonl").read_text()
    rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    return rows


def series(rows, cell, sid, key="net"):
    """Concatenate the nine folds of (cell, strategy); None if any fold is missing/failed."""
    out = []
    for f in range(9):
        rr = [r for r in rows if r["type"] == "run" and r["cell"] == cell and r["strategy"] == sid
              and r["fold"] == f]
        if len(rr) != 1 or rr[0]["status"] != "ok":
            return None
        x = rr[0]["daily"][key]
        out.append(np.array([np.nan if v is None else v for v in x], float))
    return np.concatenate(out)


def fold_rows(rows, cell, sid):
    return sorted([r for r in rows if r["type"] == "run" and r["cell"] == cell
                   and r["strategy"] == sid], key=lambda r: r["fold"])


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def main() -> None:
    rows = load_ledger()
    run_info = json.loads((LEDGER_DIR / "run.json").read_text())
    ctx = sorted([r for r in rows if r["type"] == "context"], key=lambda r: r["fold"])
    trials = [t["id"] for t in GRID["trials"]]
    names = {t["id"]: t["name"] for t in GRID["trials"]}
    controls = [c["id"] for c in GRID["controls"]["list"]]
    cells = [c["id"] for c in GRID["stress"]]
    days = [d for c in ctx for d in c["days"]]
    T = len(days)
    groups9 = np.concatenate([np.full(len(c["days"]), c["fold"]) for c in ctx])

    emit("E1 statistics (docs/protocol-real-e1.md). Development data only; conditional on "
         "modelled costs.")
    emit(f"prereg commit {run_info['prereg_commit']}  runner commit {run_info['runner_commit']}"
         f"  runner dirty {run_info['runner_dirty']}  data id {run_info['data']['data_id']}")
    emit(f"ledger {run_info['ledger']} sha256 {run_info['ledger_sha256']}  rows {len(rows)}")
    emit(f"days {T} ({days[0]} .. {days[-1]}), folds {len(ctx)}")
    runs = [r for r in rows if r["type"] == "run"]
    failed = [r for r in runs if r["status"] != "ok"]
    emit(f"runs {len(runs)}, failed {len(failed)}, retried "
         f"{sum(1 for r in runs if r.get('attempt', 1) > 1)}, bankrupt "
         f"{sum(1 for r in runs if r.get('bankrupt'))}")
    rec = max(abs(r["recon_max_abs_usdt"]) for r in runs if r["status"] == "ok")
    emit(f"accounting: max |hourly reconciliation residual| over all runs = {rec:.4f} USDT "
         "(float32 replay)")
    emit()

    # 1. Threshold -------------------------------------------------------------------------
    emit("1. Development Sharpe needed for a credible 1.5 (fixed before results)")
    emit("   K   Bonferroni SR*   debiased point 1.5 + E[max_K] SE0   (SE at 1.5 = "
         f"{threshold(1, T)[1]:.4f}, SE at 0 = {math.sqrt(365 / T):.4f})")
    for k in (1, 8, 10, 20, 50, 100):
        t, _ = threshold(k, T)
        emit(f"  {k:3d}   {t:.4f}           {1.5 + emax(k) * math.sqrt(365 / T):.4f}")
    SR_STAR, _ = threshold(K, T)
    emit(f"   rule uses K = {K}: SR* = {SR_STAR:.4f} (grid: "
         f"{GRID['statistics']['threshold_value']})")
    emit()

    # 2. Main table --------------------------------------------------------------------------
    btc = series(rows, "base", "C_btc")
    emit("2. Base cell (1M USDT, cost x1, delay 1 bar, haircut 1): concatenated 2022-01..2026-06")
    hdr = (f"{'id':<11}{'name':<24}{'SRnet':>6} {'HAC 95% CI':>15}{'SRgross':>8}{'ret/yr':>8}"
           f"{'vol/yr':>7}{'total':>8}{'maxDD':>7}{'CVaR95':>7}{'TO/yr':>7}{'cost/yr':>8}"
           f"{'expo':>6}{'beta':>6}")
    emit(hdr)
    summary = {}
    for sid in trials + controls:
        r = series(rows, "base", sid)
        g = series(rows, "base", sid, "gross")
        to = series(rows, "base", sid, "turnover")
        ex = series(rows, "base", sid, "exposure")
        if r is None:
            emit(f"{sid:<11}missing or failed series")
            summary[sid] = None
            continue
        srd = sharpe_d(r)
        se = hac_sr_se_d(r)
        lo, hi = ann(srd - 1.96 * se), ann(srd + 1.96 * se)
        beta = float(np.cov(r, btc)[0, 1] / np.var(btc, ddof=1)) if btc is not None else np.nan
        cost = (g - r).sum() * 365 / T
        summary[sid] = dict(sr=ann(srd), lo=lo, hi=hi, sr_g=ann(sharpe_d(g)), se=ann(se),
                            se_iid=ann(iid_sr_se_d(srd, T)) if np.isfinite(srd) else np.nan)
        emit(f"{sid:<11}{names.get(sid, ''):<24}{fmt(ann(srd)):>6} "
             f"[{fmt(lo):>6},{fmt(hi):>6}]{fmt(ann(sharpe_d(g))):>8}"
             f"{100 * r.mean() * 365:>7.1f}%{100 * r.std(ddof=1) * math.sqrt(365):>6.1f}%"
             f"{100 * (np.prod(1 + r) - 1):>7.0f}%{100 * max_drawdown(r):>6.1f}%"
             f"{100 * cvar95(r):>6.2f}%{to.sum() * 365 / T:>7.1f}{100 * cost:>7.2f}%"
             f"{ex.mean():>6.2f}{beta:>6.2f}")
    emit("   SRnet/SRgross: annualized daily Sharpe; HAC CI: Lo delta method, Newey-West 21 lags;"
         " ret/yr: 365 x mean daily; total: compounded over the nine blocks; CVaR95: daily loss;")
    emit("   TO/yr: traded notional / NAV per year; cost/yr: fee+spread+impact drag per year; "
         "expo: mean gross exposure; beta: to C_btc daily returns.")
    emit("   iid SE vs HAC SE of SRnet (annualized): " + ", ".join(
        f"{s} {fmt(summary[s]['se_iid'])}/{fmt(summary[s]['se'])}" for s in trials
        if summary[s]))
    emit()

    # 3. Costs, fills, exposure vs matched ----------------------------------------------------
    emit("3. Costs, fills and matched benchmarks (base)")
    emit(f"{'id':<6}{'fee/yr':>8}{'spr/yr':>8}{'imp/yr':>8}{'fill%':>7}{'missed':>7}{'decis':>6}"
         f"{'wo_loss%':>9}{'resid%':>8}{'expo':>6}{'M expo':>7}{'M SR':>6}{'act/yr':>8}"
         f"{'act SR':>7}{'act CI':>16}")
    for sid in trials + controls:
        fr = fold_rows(rows, "base", sid)
        if len(fr) != 9 or any(x["status"] != "ok" for x in fr):
            emit(f"{sid:<6} missing")
            continue
        comp = {}
        for k in ("fee", "spread", "impact", "writeoff_loss"):
            tot = 0.0
            for x in fr:
                nav = np.array(x["daily"]["nav"], float)
                v0 = x["env_config"]["initial_value"]
                prev = np.concatenate([[v0], nav[:-1]])
                tot += (np.array(x["daily"][k], float) / prev).sum()
            comp[k] = tot * 365 / T
        resid = sum(x["terminal_residual_loss"] / x["env_config"]["initial_value"] for x in fr)
        dec = [d for x in fr for d in x["decisions"]]
        intended = sum(d["intended_notional"] for d in dec)
        filled = sum(d["filled_notional"] for d in dec)
        missed = sum(d["missed_orders"] for d in dec)
        ex = series(rows, "base", sid, "exposure")
        line = (f"{sid:<6}{100 * comp['fee']:>7.2f}%{100 * comp['spread']:>7.2f}%"
                f"{100 * comp['impact']:>7.2f}%"
                f"{(100 * filled / intended if intended > 0 else float('nan')):>7.1f}"
                f"{missed:>7d}{len(dec):>6d}{100 * comp['writeoff_loss'] * T / 365:>8.2f}%"
                f"{100 * resid:>7.3f}%{ex.mean():>6.2f}")
        if sid in trials:
            m = series(rows, "base", "M_" + sid)
            mex = series(rows, "base", "M_" + sid, "exposure")
            r = series(rows, "base", sid)
            a = r - m
            asd = sharpe_d(a)
            ase = hac_sr_se_d(a)
            line += (f"{mex.mean():>7.2f}{fmt(ann(sharpe_d(m))):>6}{100 * a.mean() * 365:>7.1f}%"
                     f"{fmt(ann(asd)):>7} [{fmt(ann(asd - 1.96 * ase)):>6},"
                     f"{fmt(ann(asd + 1.96 * ase)):>6}]")
        emit(line)
    emit("   fee/spr/imp per year as a fraction of NAV; fill%: filled / intended notional at "
         "rebalance decisions (one working hour); missed: assets with an unfilled residual > 1 "
         "USDT after the hour;")
    emit("   wo_loss%: write-off losses summed over the nine blocks (% of NAV); resid%: "
         "terminal residual valued at zero, summed over blocks (% of initial value);")
    emit("   M: matched equal-weight benchmark with the trial's target gross; act: trial - M "
         "daily (HAC CI as in section 2).")
    emit()

    # 4. Per fold and per regime -------------------------------------------------------------
    emit("4. Net SR per fold (test block), base")
    emit(f"{'id':<11}" + "".join(f"{c['block'][0][:7]:>9}" for c in ctx))
    for sid in trials + controls:
        r = series(rows, "base", sid)
        if r is None:
            continue
        emit(f"{sid:<11}" + "".join(f"{fmt(ann(sharpe_d(r[groups9 == f]))):>9}"
                                    for f in range(9)))
    emit("   Net return per fold (%)")
    for sid in trials + controls:
        r = series(rows, "base", sid)
        if r is None:
            continue
        emit(f"{sid:<11}" + "".join(f"{100 * (np.prod(1 + r[groups9 == f]) - 1):>9.1f}"
                                    for f in range(9)))
    emit()
    reg = np.array([np.nan if x is None else x for c in ctx for x in c["btc_regime_trend"]])
    yr = np.array([int(d[:4]) for d in days])
    masks = {"BTC bull (+1)": reg == 1, "BTC flat (0)": reg == 0, "BTC bear (-1)": reg == -1,
             "2022-2023": yr <= 2023, "2024-2026H1": yr >= 2024}
    emit("5. Net SR and mean return/yr per regime (BTC regime_trend at each day's start, causal),"
         " base")
    emit(f"{'id':<11}" + "".join(f"{k + ' n=' + str(int(m.sum())):>24}" for k, m in masks.items()))
    for sid in trials + controls:
        r = series(rows, "base", sid)
        if r is None:
            continue
        emit(f"{sid:<11}" + "".join(
            f"{fmt(ann(sharpe_d(r[m]))):>12}{100 * r[m].mean() * 365:>11.1f}%"
            for m in masks.values()))
    emit()

    # 6. DSR ---------------------------------------------------------------------------------
    R = np.stack([series(rows, "base", s) for s in trials], 1)
    srs = np.array([sharpe_d(R[:, i]) for i in range(K)])
    fin = np.isfinite(srs)
    v = float(np.var(srs[fin], ddof=1))
    C = np.corrcoef(R.T)
    off = C[~np.eye(K, dtype=bool)]
    rho = float(np.nanmean(off))
    emit("6. Deflated Sharpe ratio (base, net)")
    emit(f"   trial daily SRs: " + ", ".join(f"{s} {x:.4f}" for s, x in zip(trials, srs)))
    emit(f"   variance of trial daily SRs V = {v:.6g} (annualized SD {math.sqrt(v * 365):.4f});"
         f" mean pairwise correlation {rho:.3f}; N_eff = 1 + (K-1)(1-rho) = "
         f"{1 + (K - 1) * (1 - rho):.2f}")
    emit(f"   SR0 (K={K}) = {math.sqrt(v) * emax(K):.5f} daily = "
         f"{ann(math.sqrt(v) * emax(K)):.4f} annualized")
    emit(f"{'id':<6}{'SR':>7}{'skew':>7}{'kurt':>7}{'DSR K=10':>10}{'K=20':>8}{'K=50':>8}"
         f"{'K=100':>8}")
    dsr10 = {}
    for i, s in enumerate(trials):
        sk, ku = moments(R[:, i])
        d = [dsr(R[:, i], v, k) for k in (10, 20, 50, 100)]
        dsr10[s] = d[0]
        emit(f"{s:<6}{fmt(ann(srs[i])):>7}{fmt(sk):>7}{fmt(ku):>7}" +
             "".join(f"{fmt(x, 4):>{10 if j == 0 else 8}}" for j, x in enumerate(d)))
    emit("   correlation matrix of daily net returns (trials):")
    for i, s in enumerate(trials):
        emit(f"   {s:<5}" + "".join(f"{C[i, j]:>6.2f}" for j in range(K)))
    emit()

    # 7. PBO ---------------------------------------------------------------------------------
    emit("7. Probability of backtest overfitting (CSCV, ten trials, net, base)")
    sp9 = []
    for S in itertools.combinations(range(9), 4):
        Sc = tuple(sorted(set(range(9)) - set(S)))
        sp9.append((np.array(S), np.array(Sc)))
        sp9.append((np.array(Sc), np.array(S)))
    lg, ob, ib, ch = cscv(R, groups9, sp9)
    pbo9 = float(np.mean(lg <= 0))
    emit(f"   nine blocks, {len(sp9)} splits: PBO = {int((lg <= 0).sum())}/{len(sp9)} = "
         f"{pbo9:.5f}; mean IS SR of IS-best "
         f"{fmt(ann(np.nanmean(ib)), 3)}, mean OOS SR {fmt(ann(np.nanmean(ob)), 3)}, "
         f"P(OOS SR of IS-best < 0) = {np.mean(np.nan_to_num(ob, nan=-1) < 0):.3f}")
    emit("   IS-best frequency: " + ", ".join(
        f"{trials[i]} {np.mean(ch == i):.3f}" for i in range(K) if np.mean(ch == i) > 0))
    emit("   logit quantiles (5,25,50,75,95%): " + ", ".join(
        f"{x:.2f}" for x in np.quantile(lg, [.05, .25, .5, .75, .95])))
    # 18 quarters
    q = np.array([(int(d[:4]) - 2022) * 4 + (int(d[5:7]) - 1) // 3 for d in days])
    sp18 = []
    for S in itertools.combinations(range(18), 9):
        Sc = tuple(sorted(set(range(18)) - set(S)))
        sp18.append((np.array(S), np.array(Sc)))
    lg18, ob18, ib18, _ = cscv(R, q, sp18)
    emit(f"   sensitivity, 18 quarters, {len(sp18)} splits: PBO = {int((lg18 <= 0).sum())}/"
         f"{len(sp18)} = {np.mean(lg18 <= 0):.5f}; "
         f"mean OOS SR of IS-best {fmt(ann(np.nanmean(ob18)), 3)}")
    emit()

    # 8. Stress ------------------------------------------------------------------------------
    emit("8. Stress cells: net SR (concatenated), and fill rate at rebalances")
    emit(f"{'id':<11}" + "".join(f"{c:>13}" for c in cells))
    stress = {}
    for sid in trials + controls:
        line = f"{sid:<11}"
        for c in cells:
            r = series(rows, c, sid)
            fr = fold_rows(rows, c, sid)
            dec = [d for x in fr if x["status"] == "ok" for d in x["decisions"]]
            it = sum(d["intended_notional"] for d in dec)
            fl = sum(d["filled_notional"] for d in dec)
            sr = ann(sharpe_d(r)) if r is not None else float("nan")
            stress[(sid, c)] = sr
            line += f"{fmt(sr):>7} {(100 * fl / it if it > 0 else float('nan')):>5.1f}"
        emit(line)
    emit()

    # 9. Decision ----------------------------------------------------------------------------
    emit(f"9. Decision rule (fixed): SR_net >= {SR_STAR:.4f}, DSR(K=10) >= 0.95, PBO(9 blocks) "
         "< 0.2, SR_net(cost_x2) >= 1.0")
    n_prom = 0
    for s in trials:
        sm = summary.get(s)
        ok_series = sm is not None and all(
            series(rows, c, s) is not None for c in cells)
        c1 = sm is not None and np.isfinite(sm["sr"]) and sm["sr"] >= SR_STAR
        c2 = np.isfinite(dsr10.get(s, np.nan)) and dsr10[s] >= 0.95
        c3 = pbo9 < 0.2
        c4 = np.isfinite(stress[(s, "cost_x2")]) and stress[(s, "cost_x2")] >= 1.0
        prom = ok_series and c1 and c2 and c3 and c4
        n_prom += prom
        emit(f"   {s} {names[s]:<24} SR {fmt(sm['sr'] if sm else None)} "
             f"[{'pass' if c1 else 'FAIL'}]  DSR {fmt(dsr10.get(s), 4)} "
             f"[{'pass' if c2 else 'FAIL'}]  PBO {pbo9:.3f} [{'pass' if c3 else 'FAIL'}]  "
             f"SR x2 {fmt(stress[(s, 'cost_x2')])} [{'pass' if c4 else 'FAIL'}]  -> "
             f"{'PROMISING' if prom else 'not promising'}")
    emit(f"   batch result: {'NEGATIVE (no trial promising)' if n_prom == 0 else f'{n_prom} promising'}")
    emit()

    # 10. Diagnostics: rank IC -----------------------------------------------------------------
    emit("10. Diagnostic only: Spearman rank IC of each score with the next 7-day label "
         "(common rebalance decisions, label inside the block)")
    for n in ("ret_168h", "-ret_24h", "-sigma_1d_30d", "ridge"):
        x = np.array([v for c in ctx for v in c["rank_ic_next7d"][n] if v is not None])
        emit(f"   {n:<15} n={len(x):3d}  mean {x.mean():+.4f}  t(iid) "
             f"{x.mean() / (x.std(ddof=1) / math.sqrt(len(x))):+.2f}")
    emit("   ridge coefficients per fold (inputs " + ", ".join(ctx[0]["ridge"]["inputs"]) + "):")
    for c in ctx:
        emit(f"   fold {c['fold']}: " + " ".join(f"{b:+.5f}" for b in c["ridge"]["coef"]) +
             f"  (dates {c['ridge']['n_dates']}, obs {c['ridge']['n_obs']})")

    OUT.write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
