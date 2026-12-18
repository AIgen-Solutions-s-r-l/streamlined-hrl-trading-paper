"""Statistics of edge batch E4 (docs/protocol-real-e4.md §7-8) from results/edge/e4/ledger.

Run:  uv run --with numpy --with scipy python checks/e4_stats.py
Writes its printed results to checks/e4_stats.out (next to this file).

Definitions are E1's (checks/e1_stats.py, imported, unchanged): daily net returns of the nine
test blocks concatenated (T = 1642); SR = sqrt(365) mean / SD; HAC 95% CI (Lo delta method,
Newey-West 21 lags); CVaR_0.95 (Rockafellar-Uryasev); DSR (Bailey and Lopez de Prado) now with
K = 16 and the variance of the sixteen trials' daily SRs (E1's ten from E1's ledger, base cell);
PBO by CSCV over the nine blocks (six E4 trials) and over 18 quarters; SR* at K = 16.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e1_stats as S  # noqa: E402

ROOT = HERE.parent
LEDGER_DIR = ROOT / "results" / "edge" / "e4"
GRID = json.loads((ROOT / "experiments" / "edge" / "grid_e4.json").read_text())
OUT = Path(__file__).with_suffix(".out")
LINES: list[str] = []
K = 16


def emit(s: str = "") -> None:
    print(s)
    LINES.append(s)


fmt = S.fmt
ann = S.ann


def load(ledger_dir: Path):
    S.LEDGER_DIR = ledger_dir
    return S.load_ledger()


def comp_per_year(rows, cell, sid, key, T):
    """sum over blocks of daily component / previous NAV, per year (fraction of NAV)."""
    fr = S.fold_rows(rows, cell, sid)
    if len(fr) != 9 or any(x["status"] != "ok" for x in fr):
        return float("nan")
    tot = 0.0
    for x in fr:
        nav = np.array(x["daily"]["nav"], float)
        prev = np.concatenate([[x["initial_value"]], nav[:-1]])
        v = np.array([np.nan if y is None else y for y in x["daily"][key]], float)
        tot += np.nansum(v / prev)
    return tot * 365 / T


def main() -> None:
    rows = load(LEDGER_DIR)
    run_info = json.loads((LEDGER_DIR / "run.json").read_text())
    rows_e1 = load(ROOT / "results" / "edge" / "e1")
    ctx = sorted([r for r in rows if r["type"] == "context"], key=lambda r: r["fold"])
    trials = [t["id"] for t in GRID["trials"]]
    names = {t["id"]: t["name"] for t in GRID["trials"]}
    controls = [c["id"] for c in GRID["controls"]["list"]]
    sleeves = ["C6_carry", "C6_t09"]
    cells = [c["id"] for c in GRID["stress"]]
    days = [d for c in ctx for d in c["days"]]
    T = len(days)
    groups9 = np.concatenate([np.full(len(c["days"]), c["fold"]) for c in ctx])
    series = S.series

    emit("E4 statistics (docs/protocol-real-e4.md). Development data only; conditional on "
         "modelled costs and margin rules.")
    emit(f"prereg commit {run_info['prereg_commit']}  runner commit {run_info['runner_commit']}"
         f"  runner dirty {run_info['runner_dirty']}  data id {run_info['data']['data_id']}")
    emit(f"ledger {run_info['ledger']} sha256 {run_info['ledger_sha256']}  rows {len(rows)}")
    emit(f"days {T} ({days[0]} .. {days[-1]}), folds {len(ctx)}")
    runs = [r for r in rows if r["type"] == "run"]
    failed = [r for r in runs if r["status"] != "ok"]
    emit(f"runs {len(runs)}, failed {len(failed)}, retried "
         f"{sum(1 for r in runs if r.get('attempt', 1) > 1)}")
    rec = max(abs(r["recon_max_abs_usdt"]) for r in runs if r["status"] == "ok")
    emit(f"accounting: max |hourly reconciliation residual| over all runs = {rec:.4f} USDT "
         "(float32 replay; books of 0.25M-2M)")
    liq = {(r["strategy"], r["cell"]): 0 for r in runs}
    for r in runs:
        liq[(r["strategy"], r["cell"])] += r.get("liquidations") or 0
    emit("liquidations (all folds) per cell: " + "; ".join(
        f"{c}: " + ", ".join(f"{s} {liq[(s, c)]}" for s in trials + controls
                             if liq.get((s, c), 0) > 0) for c in cells))
    emit()

    # 1. Threshold ----------------------------------------------------------------------------
    emit("1. Development Sharpe needed for a credible 1.5 (fixed before results)")
    emit("   K   Bonferroni SR*   debiased point 1.5 + E[max_K] SE0")
    for k in (1, 10, 16, 20, 50, 100):
        t, _ = S.threshold(k, T)
        emit(f"  {k:3d}   {t:.4f}           {1.5 + S.emax(k) * math.sqrt(365 / T):.4f}")
    SR_STAR, _ = S.threshold(K, T)
    emit(f"   rule uses K = {K}: SR* = {SR_STAR:.4f} (grid: "
         f"{GRID['statistics']['threshold_value']})")
    emit()

    # 2. Main table ---------------------------------------------------------------------------
    btc = series(rows, "base", "X_btc")
    emit("2. Base cell (1M USDT, taker, cost x1, perp leverage 1): concatenated 2022-01..2026-06")
    emit(f"{'id':<11}{'SRnet':>6} {'HAC 95% CI':>15}{'SRgross':>8}{'ret/yr':>8}{'vol/yr':>7}"
         f"{'total':>8}{'maxDD':>7}{'CVaR95':>7}{'TO/yr':>7}{'cost/yr':>8}{'spot':>6}"
         f"{'perp':>6}{'beta':>6}")
    summary = {}
    for sid in trials + controls + sleeves:
        r = series(rows, "base", sid)
        g = series(rows, "base", sid, "gross")
        to = series(rows, "base", sid, "turnover")
        if r is None:
            emit(f"{sid:<11}missing or failed series")
            summary[sid] = None
            continue
        srd = S.sharpe_d(r)
        se = S.hac_sr_se_d(r)
        lo, hi = ann(srd - 1.96 * se), ann(srd + 1.96 * se)
        beta = float(np.cov(r, btc)[0, 1] / np.var(btc, ddof=1))
        cost = (g - r).sum() * 365 / T
        if sid == "C6_t09":
            sx = series(rows, "base", sid, "exposure")
            px = np.zeros_like(sx)
        else:
            sx = series(rows, "base", sid, "spot_expo")
            px = series(rows, "base", sid, "perp_expo")
        summary[sid] = dict(sr=ann(srd), lo=lo, hi=hi, sr_g=ann(S.sharpe_d(g)), se=ann(se),
                            se_iid=ann(S.iid_sr_se_d(srd, T)) if np.isfinite(srd) else np.nan,
                            ret=r.mean() * 365, vol=r.std(ddof=1) * math.sqrt(365),
                            mdd=S.max_drawdown(r), cvar=S.cvar95(r), to=to.sum() * 365 / T,
                            cost=cost, beta=beta)
        emit(f"{sid:<11}{fmt(ann(srd)):>6} [{fmt(lo):>6},{fmt(hi):>6}]"
             f"{fmt(ann(S.sharpe_d(g))):>8}{100 * r.mean() * 365:>7.2f}%"
             f"{100 * r.std(ddof=1) * math.sqrt(365):>6.2f}%{100 * (np.prod(1 + r) - 1):>7.1f}%"
             f"{100 * S.max_drawdown(r):>6.2f}%{100 * S.cvar95(r):>6.2f}%"
             f"{to.sum() * 365 / T:>7.1f}{100 * cost:>7.2f}%{sx.mean():>6.2f}{px.mean():>6.2f}"
             f"{beta:>6.2f}")
    emit("   SRnet/SRgross: annualized daily Sharpe; HAC CI: Lo delta method, Newey-West 21 lags;"
         " ret/yr: 365 x mean daily; total: compounded over the nine blocks; CVaR95: daily loss;")
    emit("   TO/yr: traded notional of both legs / NAV per year; cost/yr: fee+spread+impact drag;"
         " spot/perp: mean exposure / NAV; beta: to X_btc daily returns.")
    emit("   iid SE vs HAC SE of SRnet (annualized): " + ", ".join(
        f"{s} {fmt(summary[s]['se_iid'])}/{fmt(summary[s]['se'])}" for s in trials
        if summary[s]))
    emit()

    # 3. Breakdown ----------------------------------------------------------------------------
    emit("3. P&L breakdown per year, fraction of NAV (base); margin and hedge diagnostics")
    keys = ("funding", "pnl_spot", "pnl_perp", "pnl_basis", "cost_spot", "cost_perp", "liq_fee",
            "writeoff_loss")
    emit(f"{'id':<11}" + "".join(f"{k:>11}" for k in keys) + f"{'resid%':>8}{'topups':>8}"
         f"{'undrM_h':>8}{'liq':>5}{'maxDelta':>9}{'decis':>6}")
    for sid in trials + controls + ["C6_carry"]:
        fr = S.fold_rows(rows, "base", sid)
        if len(fr) != 9:
            continue
        vals = [comp_per_year(rows, "base", sid, k, T) for k in keys]
        resid = sum((x["terminal_residual_loss"] or 0) / x["initial_value"] for x in fr)
        top = sum(sum(v or 0 for v in x["daily"]["topups"]) for x in fr)
        um = sum(sum(v or 0 for v in x["daily"]["under_margin"]) for x in fr)
        lq = sum(x.get("liquidations") or 0 for x in fr)
        dm = [v for x in fr for v in x["daily"]["delta_max"] if v is not None]
        nd = sum(len(x["decisions"]) for x in fr)
        emit(f"{sid:<11}" + "".join(f"{100 * v:>10.2f}%" for v in vals) +
             f"{100 * resid:>7.3f}%{top:>8.0f}{um:>8.0f}{lq:>5d}"
             f"{(max(dm) if dm else float('nan')):>9.4f}{nd:>6d}")
    emit("   pnl_basis = pnl_spot + pnl_perp (for a hedged book: the basis P&L); resid%: "
         "terminal residual charge summed over blocks (% of initial value);")
    emit("   topups: name-hours with a margin top-up from the pool; undrM_h: name-hours with the "
         "wallet below |units| x mark / leverage after the hour; maxDelta: max daily |net delta| "
         "/ NAV; decis: ledger decision records.")
    # C6 sleeve contributions
    c6 = series(rows, "base", "C6")
    navc = np.concatenate([np.array(x["daily"]["nav"], float) for x in S.fold_rows(rows, "base",
                                                                                     "C6_carry")])
    navt = np.concatenate([np.array(x["daily"]["nav"], float) for x in S.fold_rows(rows, "base",
                                                                                     "C6_t09")])
    navs = np.concatenate([np.array(x["daily"]["nav"], float) for x in S.fold_rows(rows, "base",
                                                                                     "C6")])
    firsts = np.concatenate([[True], groups9[1:] != groups9[:-1]])
    prevc = np.where(firsts, 5e5, np.concatenate([[5e5], navc[:-1]]))
    prevt = np.where(firsts, 5e5, np.concatenate([[5e5], navt[:-1]]))
    prevs = np.where(firsts, 1e6, np.concatenate([[1e6], navs[:-1]]))
    cc = (navc - prevc) / prevs
    ct = (navt - prevt) / prevs
    emit(f"   C6 contributions to mean daily return x 365: carry sleeve {100 * cc.mean() * 365:.2f}%"
         f", T09 sleeve {100 * ct.mean() * 365:.2f}% (sum {100 * c6.mean() * 365:.2f}%); "
         f"correlation of sleeve returns {np.corrcoef(series(rows, 'base', 'C6_carry'), series(rows, 'base', 'C6_t09'))[0, 1]:.3f}")
    emit()

    # 4. Per fold -----------------------------------------------------------------------------
    emit("4. Net SR per fold (test block), base")
    emit(f"{'id':<11}" + "".join(f"{c['block'][0][:7]:>9}" for c in ctx))
    for sid in trials + controls + sleeves:
        r = series(rows, "base", sid)
        if r is None:
            continue
        emit(f"{sid:<11}" + "".join(f"{fmt(ann(S.sharpe_d(r[groups9 == f]))):>9}"
                                    for f in range(9)))
    emit("   Net return per fold (%)")
    for sid in trials + controls + sleeves:
        r = series(rows, "base", sid)
        if r is None:
            continue
        emit(f"{sid:<11}" + "".join(f"{100 * (np.prod(1 + r[groups9 == f]) - 1):>9.2f}"
                                    for f in range(9)))
    emit("   Funding received per fold (% of initial value, summed over the block)")
    for sid in trials[:5] + ["X_hedged_ew", "C6_carry"]:
        fr = S.fold_rows(rows, "base", sid)
        emit(f"{sid:<11}" + "".join(
            f"{100 * sum(v or 0 for v in x['daily']['funding']) / x['initial_value']:>9.2f}"
            for x in fr))
    emit("   Context per block: mean carry candidates; mean annualized trailing 7-day funding "
         "over candidates (%); share of days with aggregate 24 h funding > 0")
    emit(f"{'':<11}" + "".join(f"{np.mean(c['n_carry_candidates']):>9.1f}" for c in ctx))
    emit(f"{'':<11}" + "".join(
        f"{100 * np.nanmean([np.nan if v is None else v for v in c['mean_f7_ann_candidates']]):>9.2f}"
        for c in ctx))
    emit(f"{'':<11}" + "".join(
        f"{np.mean([v is not None and v > 0 for v in c['agg_funding_24h']]):>9.2f}"
        for c in ctx))
    emit()

    # 5. Regimes ------------------------------------------------------------------------------
    reg = np.array([np.nan if x is None else x for c in ctx for x in c["btc_regime_trend"]])
    agg = np.array([np.nan if x is None else x for c in ctx for x in c["agg_funding_24h"]])
    yr = np.array([int(d[:4]) for d in days])
    masks = {"BTC bull": reg == 1, "BTC sideways": reg == 0, "BTC bear": reg == -1,
             "agg fund > 0": agg > 0, "agg fund <= 0": agg <= 0,
             "2022": yr == 2022, "2023-2026H1": yr >= 2023}
    emit("5. Net SR and mean return/yr per regime (states at each day's start, causal), base")
    emit(f"{'id':<11}" + "".join(f"{k + ' n=' + str(int(m.sum())):>22}" for k, m in masks.items()))
    for sid in trials + controls + sleeves:
        r = series(rows, "base", sid)
        if r is None:
            continue
        emit(f"{sid:<11}" + "".join(
            f"{fmt(ann(S.sharpe_d(r[m]))):>11}{100 * r[m].mean() * 365:>10.2f}%"
            for m in masks.values()))
    emit("   Share of the total (sum of daily net returns) earned in 2022 vs 2023-2026H1, and "
         "funding received per year in each period (% of NAV)")
    for sid in trials + ["X_hedged_ew"]:
        r = series(rows, "base", sid)
        fu = np.concatenate([np.array([v or 0 for v in x["daily"]["funding"]], float) /
                             np.concatenate([[x["initial_value"]],
                                             np.array(x["daily"]["nav"], float)[:-1]])
                             for x in S.fold_rows(rows, "base", sid)]) if sid != "C6" else None
        tot = r.sum()
        a22 = r[yr == 2022].sum()
        line = (f"   {sid:<11} 2022 {a22 / tot if tot != 0 else float('nan'):>7.2f}  "
                f"2023-26H1 {(tot - a22) / tot if tot != 0 else float('nan'):>7.2f}")
        if fu is not None:
            line += (f"   funding/yr 2022 {100 * fu[yr == 2022].mean() * 365:>6.2f}%  "
                     f"2023-26H1 {100 * fu[yr >= 2023].mean() * 365:>6.2f}%")
        emit(line)
    emit()

    # 6. DSR ----------------------------------------------------------------------------------
    trials_e1 = [f"T{i:02d}" for i in range(1, 11)]
    R1 = [series(rows_e1, "base", s) for s in trials_e1]
    R4 = [series(rows, "base", s) for s in trials]
    R = np.stack(R1 + R4, 1)
    allids = trials_e1 + trials
    srs = np.array([S.sharpe_d(R[:, i]) for i in range(R.shape[1])])
    v = float(np.var(srs[np.isfinite(srs)], ddof=1))
    C = np.corrcoef(R.T)
    off = C[~np.eye(len(allids), dtype=bool)]
    rho = float(np.nanmean(off))
    emit("6. Deflated Sharpe ratio (base, net), K = 16 cumulative")
    emit("   daily SRs: " + ", ".join(f"{s} {x:.4f}" for s, x in zip(allids, srs)))
    emit(f"   variance of the 16 trial daily SRs V = {v:.6g} (annualized SD "
         f"{math.sqrt(v * 365):.4f}); mean pairwise correlation (16) {rho:.3f}; N_eff = "
         f"{1 + (len(allids) - 1) * (1 - rho):.2f}")
    emit(f"   SR0 (K=16) = {math.sqrt(v) * S.emax(K):.5f} daily = "
         f"{ann(math.sqrt(v) * S.emax(K)):.4f} annualized")
    v6 = float(np.var(srs[10:], ddof=1))
    emit(f"   for reference, variance of the six E4 SRs alone {v6:.6g}; E1's ten {np.var(srs[:10], ddof=1):.6g}")
    emit(f"{'id':<6}{'SR':>7}{'skew':>7}{'kurt':>8}{'DSR K=16':>10}{'K=20':>8}{'K=50':>8}"
         f"{'K=100':>8}")
    dsr16 = {}
    for j, s in enumerate(trials):
        i = 10 + j
        sk, ku = S.moments(R[:, i])
        d = [S.dsr(R[:, i], v, k) for k in (16, 20, 50, 100)]
        dsr16[s] = d[0]
        emit(f"{s:<6}{fmt(ann(srs[i])):>7}{fmt(sk):>7}{fmt(ku):>8}" +
             "".join(f"{fmt(x, 4):>{10 if jj == 0 else 8}}" for jj, x in enumerate(d)))
    emit("   correlation matrix of daily net returns (E4 trials):")
    for a, s in enumerate(trials):
        emit(f"   {s:<5}" + "".join(f"{C[10 + a, 10 + b]:>6.2f}" for b in range(6)))
    emit("   correlation of E4 trials with E1's T09 and T06: " + ", ".join(
        f"{s} {C[10 + a, 8]:+.2f}/{C[10 + a, 5]:+.2f}" for a, s in enumerate(trials)))
    emit()

    # 7. PBO ----------------------------------------------------------------------------------
    R6 = np.stack(R4, 1)
    emit("7. Probability of backtest overfitting (CSCV, six E4 trials, net, base)")
    sp9 = []
    for Sx in itertools.combinations(range(9), 4):
        Sc = tuple(sorted(set(range(9)) - set(Sx)))
        sp9.append((np.array(Sx), np.array(Sc)))
        sp9.append((np.array(Sc), np.array(Sx)))
    lg, ob, ib, ch = S.cscv(R6, groups9, sp9)
    pbo9 = float(np.mean(lg <= 0))
    emit(f"   nine blocks, {len(sp9)} splits: PBO = {int((lg <= 0).sum())}/{len(sp9)} = "
         f"{pbo9:.5f}; mean IS SR of IS-best {fmt(ann(np.nanmean(ib)), 3)}, mean OOS SR "
         f"{fmt(ann(np.nanmean(ob)), 3)}, P(OOS SR of IS-best < 0) = "
         f"{np.mean(np.nan_to_num(ob, nan=-1) < 0):.3f}")
    emit("   IS-best frequency: " + ", ".join(
        f"{trials[i]} {np.mean(ch == i):.3f}" for i in range(6) if np.mean(ch == i) > 0))
    emit("   logit quantiles (5,25,50,75,95%): " + ", ".join(
        f"{x:.2f}" for x in np.quantile(lg, [.05, .25, .5, .75, .95])))
    q = np.array([(int(d[:4]) - 2022) * 4 + (int(d[5:7]) - 1) // 3 for d in days])
    sp18 = []
    for Sx in itertools.combinations(range(18), 9):
        Sc = tuple(sorted(set(range(18)) - set(Sx)))
        sp18.append((np.array(Sx), np.array(Sc)))
    lg18, ob18, _, _ = S.cscv(R6, q, sp18)
    emit(f"   sensitivity, 18 quarters, {len(sp18)} splits: PBO = {int((lg18 <= 0).sum())}/"
         f"{len(sp18)} = {np.mean(lg18 <= 0):.5f}; mean OOS SR of IS-best "
         f"{fmt(ann(np.nanmean(ob18)), 3)}")
    emit()

    # 8. Stress -------------------------------------------------------------------------------
    emit("8. Stress cells: net SR (concatenated); mean return/yr (%) below")
    emit(f"{'id':<11}" + "".join(f"{c:>14}" for c in cells))
    stress = {}
    for sid in trials + controls + sleeves:
        line, line2 = f"{sid:<11}", f"{'':<11}"
        for c in cells:
            r = series(rows, c, sid)
            sr = ann(S.sharpe_d(r)) if r is not None else float("nan")
            stress[(sid, c)] = sr
            line += f"{fmt(sr):>14}"
            line2 += f"{(100 * r.mean() * 365 if r is not None else float('nan')):>13.2f}%"
        emit(line)
        emit(line2)
    emit("   liquidations per cell (all folds): " + "; ".join(
        f"{c}: {sum(liq.get((s, c), 0) for s in trials)}" for c in cells))
    emit("   cost/yr (fee+spread+impact, % of NAV) by size for the trials: " + "; ".join(
        f"{s} " + "/".join(
            f"{100 * (series(rows, c, s, 'gross') - series(rows, c, s)).sum() * 365 / T:.2f}"
            for c in ("size_half", "base", "size_double")) for s in trials))
    emit()

    # 9. Decision -----------------------------------------------------------------------------
    emit(f"9. Decision rule (fixed): SR_net >= {SR_STAR:.4f}, DSR(K=16) >= 0.95, PBO(9 blocks) "
         "< 0.2, SR_net(cost_x2) >= 1.0, no liquidation in the base cell")
    n_prom = 0
    for s in trials:
        sm = summary.get(s)
        ok_series = sm is not None and all(series(rows, c, s) is not None for c in cells)
        c1 = sm is not None and np.isfinite(sm["sr"]) and sm["sr"] >= SR_STAR
        c2 = np.isfinite(dsr16.get(s, np.nan)) and dsr16[s] >= 0.95
        c3 = pbo9 < 0.2
        c4 = np.isfinite(stress[(s, "cost_x2")]) and stress[(s, "cost_x2")] >= 1.0
        c5 = liq.get((s, "base"), 0) == 0 and (s != "C6" or liq.get(("C6_carry", "base"), 0) == 0)
        prom = ok_series and c1 and c2 and c3 and c4 and c5
        n_prom += prom
        emit(f"   {s} {names[s]:<38} SR {fmt(sm['sr'] if sm else None)} "
             f"[{'pass' if c1 else 'FAIL'}]  DSR {fmt(dsr16.get(s), 4)} "
             f"[{'pass' if c2 else 'FAIL'}]  PBO {pbo9:.3f} [{'pass' if c3 else 'FAIL'}]  "
             f"SR x2 {fmt(stress[(s, 'cost_x2')])} [{'pass' if c4 else 'FAIL'}]  "
             f"liq {liq.get((s, 'base'), 0)} [{'pass' if c5 else 'FAIL'}]  -> "
             f"{'PROMISING' if prom else 'not promising'}")
    emit(f"   batch result: "
         f"{'NEGATIVE (no trial promising)' if n_prom == 0 else f'{n_prom} promising'}")
    emit()

    # 10. Funding context ---------------------------------------------------------------------
    emit("10. Descriptive (no strategy): mean annualized trailing 7-day funding over carry "
         "candidates at 00:00 UTC, by half-year (run.json)")
    fc = run_info["funding_context_descriptive"]
    for k in sorted(fc):
        x = fc[k]
        emit(f"   {k}: days {x['days']:3d}  mean {100 * x['mean_f7_ann']:6.2f}%  median "
             f"{100 * x['median_f7_ann']:6.2f}%  share of names negative "
             f"{x['share_negative']:.3f}  candidates {x['mean_candidates']:.1f}")
    # 11. Post-hoc diagnostic (amendment A1), not part of the rule -----------------------------
    dd = LEDGER_DIR / "diag_markfill"
    if (dd / "run.json").exists():
        drows = load(dd)
        dinfo = json.loads((dd / "run.json").read_text())
        emit()
        emit("11. POST-HOC DIAGNOSTIC (protocol amendment A1; outside the decision rule): perp mark "
             "missing in the archive replaced by the trade close")
        emit(f"   runner commit {dinfo['runner_commit']}  dirty {dinfo['runner_dirty']}  hours "
             f"filled {dinfo['diagnostic']['mark_fill_hours']}  ledger sha256 "
             f"{dinfo['ledger_sha256']}")
        emit(f"{'id':<11}{'SR base':>9}{'SR diag':>9} {'diag HAC 95% CI':>16}{'kurt':>8}"
             f"{'kurt diag':>10}{'SR x2':>7}{'x2 diag':>8}{'liq diag':>9}")
        for sid in trials + controls:
            r0 = series(rows, "base", sid)
            r1 = series(drows, "base", sid)
            x0 = series(rows, "cost_x2", sid)
            x1 = series(drows, "cost_x2", sid)
            if r1 is None:
                continue
            sd = S.sharpe_d(r1)
            se = S.hac_sr_se_d(r1)
            lq = sum(x.get("liquidations") or 0 for x in S.fold_rows(drows, "base", sid))
            emit(f"{sid:<11}{fmt(ann(S.sharpe_d(r0))):>9}{fmt(ann(sd)):>9} "
                 f"[{fmt(ann(sd - 1.96 * se)):>6},{fmt(ann(sd + 1.96 * se)):>6}]"
                 f"{fmt(S.moments(r0)[1], 1):>8}{fmt(S.moments(r1)[1], 1):>10}"
                 f"{fmt(ann(S.sharpe_d(x0))):>7}{fmt(ann(S.sharpe_d(x1))):>8}{lq:>9d}")
        R4d = [series(drows, "base", s) for s in trials]
        Rd = np.stack(R1 + R4d, 1)
        srd = np.array([S.sharpe_d(Rd[:, i]) for i in range(Rd.shape[1])])
        vd = float(np.var(srd, ddof=1))
        emit("   DSR K=16 with the diagnostic series (variance of the 16 daily SRs recomputed, "
             f"V = {vd:.6g}): " + ", ".join(
                 f"{s} {S.dsr(Rd[:, 10 + j], vd, K):.4f}" for j, s in enumerate(trials)))
        lgd, _, _, _ = S.cscv(np.stack(R4d, 1), groups9, sp9)
        emit(f"   PBO (nine blocks) with the diagnostic series: {int((lgd <= 0).sum())}/{len(sp9)}"
             f" = {np.mean(lgd <= 0):.5f}")
        emit(f"   SR* = {SR_STAR:.4f}: diagnostic trials at or above it: " + (", ".join(
            s for j, s in enumerate(trials) if ann(srd[10 + j]) >= SR_STAR) or "none"))
    OUT.write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
