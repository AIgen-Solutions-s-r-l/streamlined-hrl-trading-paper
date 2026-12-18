"""Statistics and decision of edge batch E5 (docs/protocol-real-e5.md sections 5-8, amendment A1)
from results/edge/e5/ledger.

Run:  cd experiments/data && uv run --with scipy python ../../checks/e5_stats.py
Writes its printed results to checks/e5_stats.out (next to this file).

E1's statistics functions are imported unchanged (checks/e1_stats.py): SR = sqrt(365) mean / SD
(ddof 1) of daily returns, nine test blocks concatenated (T = 1642); HAC 95% CI (Lo delta method,
Newey-West 21 lags); CVaR_0.95; DSR. The primary series is the excess return e_D = r_D - rf_D
(r in USD: equal to the USDT return except in the depeg cells). K = 17.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e1_stats as S  # noqa: E402

ROOT = HERE.parent
LEDGER_DIR = ROOT / "results" / "edge" / "e5"
GRID = json.loads((ROOT / "experiments" / "edge" / "grid_e5.json").read_text())
G1 = json.loads((ROOT / "experiments" / "edge" / "grid_e1.json").read_text())
G4 = json.loads((ROOT / "experiments" / "edge" / "grid_e4.json").read_text())
OUT = Path(__file__).with_suffix(".out")
LINES: list[str] = []
K = 17
SR_STAR_GRID = GRID["statistics"]["threshold_value"]
ECON_MIN = 0.02          # condition 6: mean excess return >= 2.0% a year
LOBO_MIN = 1.5           # condition 3b
BLOCKS_MIN = 7           # condition 3a
COST_X2_MIN = 1.0        # condition 4
DSR_MIN = 0.95           # condition 2
FRAGILE_SR = 1.0
STRESS_CELLS = ("usdt_depeg_recover", "usdt_depeg_loss", "outage", "adl", "exchange_loss",
                "funding_2022")
fmt = S.fmt
ann = S.ann


def emit(s: str = "") -> None:
    print(s)
    LINES.append(s)


def load(ledger_dir: Path):
    S.LEDGER_DIR = ledger_dir
    return S.load_ledger()


def pct(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}%"


def sr_ci(x):
    d = S.sharpe_d(x)
    se = S.hac_sr_se_d(x)
    return ann(d), ann(d - 1.96 * se), ann(d + 1.96 * se)


def comp_per_year(rows, cell, sid, key, T):
    fr = S.fold_rows(rows, cell, sid)
    tot = 0.0
    for x in fr:
        nav = np.array(x["daily"]["nav"], float)
        prev = np.concatenate([[x["initial_value"]], nav[:-1]])
        v = np.array([np.nan if y is None else y for y in x["daily"][key]], float)
        tot += np.nansum(v / prev)
    return tot * 365 / T


def main() -> None:
    rows = load(LEDGER_DIR)
    info = json.loads((LEDGER_DIR / "run.json").read_text())
    ctx = sorted([r for r in rows if r["type"] == "context"], key=lambda r: r["fold"])
    runs = [r for r in rows if r["type"] == "run"]
    cells = [c["id"] for c in GRID["stress"]]
    sids = ["D1", "X_cash", "X_btc"]
    days = [d for c in ctx for d in c["days"]]
    T = len(days)
    groups = np.concatenate([np.full(len(c["days"]), c["fold"]) for c in ctx])
    rf = np.concatenate([np.array(c["rf_daily"], float) for c in ctx])
    ser = S.series

    emit("E5 statistics (docs/protocol-real-e5.md, amendment A1). Development data only; "
         "conditional on the modelled costs and margin rules.")
    emit(f"prereg commit {info['prereg_commit']}  runner commit {info['runner_commit']}  "
         f"runner dirty {info['runner_dirty']}  data id {info['data']['data_id']}")
    emit(f"mark_rule {info['mark_rule']}  end_hour {info['end_hour']} ({info['end_hour_utc']} "
         f"UTC, rows before it only)  risk-free manifest sha256 "
         f"{info['data']['riskfree_manifest_sha256']}")
    emit(f"ledger {info['ledger']} sha256 {info['ledger_sha256']}  rows {len(rows)} "
         f"(runs {len(runs)}, context {len(ctx)})")
    emit(f"days {T} ({days[0]} .. {days[-1]}), folds {len(ctx)}")
    failed = [r for r in runs if r["status"] != "ok"]
    emit(f"runs failed {len(failed)}, retried {sum(1 for r in runs if r.get('attempt', 1) > 1)}")
    rec = max(abs(r["recon_max_abs_usdt"]) for r in runs if r["status"] == "ok")
    emit(f"accounting: max |hourly reconciliation residual| over all runs = {rec:.4f} USDT "
         "(float32 replay, 1M books)")
    liq = {(s, c): sum(r.get("liquidations") or 0 for r in S.fold_rows(rows, c, s))
           for s in sids for c in cells}
    emit("liquidations (all folds): " + "; ".join(
        f"{c}: " + ", ".join(f"{s} {liq[(s, c)]}" for s in sids) for c in cells))
    emit()

    # 1 -----------------------------------------------------------------------------------------
    sr_star, _ = S.threshold(K, T)
    emit("1. Threshold (fixed before results)")
    emit(f"   SR* (K = {K}, T = {T}) = {sr_star:.4f} (grid {SR_STAR_GRID})")
    emit()

    # 2 -----------------------------------------------------------------------------------------
    emit("2. Base cell (1M USDT, taker, cost x1, perp leverage 1, trade_fill marks), nine blocks "
         "concatenated")
    emit(f"   risk-free (3-month T-bill as known): mean {pct(rf.mean() * 365)} a year, "
         f"compounded {pct(np.prod(1 + rf) - 1)}")
    emit(f"{'id':<7}{'series':<8}{'SR':>7} {'HAC 95% CI':>16}{'SRgross':>8}{'mean/yr':>9}"
         f"{'vol/yr':>8}{'cum':>9}{'maxDD':>8}{'CVaR95':>8}{'skew':>7}{'kurt':>8}")
    summ = {}
    for s in sids:
        r = ser(rows, "base", s)
        g = ser(rows, "base", s, "gross")
        e = ser(rows, "base", s, "excess")
        eg = g - rf
        for lab, x, xg in (("excess", e, eg), ("zero", r, g)):
            sr, lo, hi = sr_ci(x)
            sk, ku = S.moments(x)
            cum = (np.prod(1 + r) - np.prod(1 + rf)) if lab == "excess" else np.prod(1 + r) - 1
            emit(f"{s:<7}{lab:<8}{fmt(sr):>7} [{fmt(lo):>6},{fmt(hi):>6}]"
                 f"{fmt(ann(S.sharpe_d(xg))):>8}{pct(x.mean() * 365):>9}"
                 f"{pct(x.std(ddof=1) * math.sqrt(365)):>8}{pct(cum):>9}"
                 f"{pct(S.max_drawdown(x)):>8}{pct(S.cvar95(x), 3):>8}{fmt(sk):>7}{fmt(ku, 1):>8}")
            summ[(s, lab)] = dict(sr=sr, lo=lo, hi=hi, mean=x.mean() * 365, cum=cum)
    emit("   excess: e = r - rf; cum (excess) = prod(1 + r) - prod(1 + rf) (A1 item 2); cum "
         "(zero) = prod(1 + r) - 1; SRgross: gross of fee, spread and impact.")
    r = ser(rows, "base", "D1")
    g = ser(rows, "base", "D1", "gross")
    to = ser(rows, "base", "D1", "turnover")
    emit(f"   D1: turnover {to.sum() * 365 / T:.1f}/yr, cost (fee+spread+impact) "
         f"{pct((g - r).sum() * 365 / T)} a year, mean spot / perp exposure "
         f"{ser(rows, 'base', 'D1', 'spot_expo').mean():.3f} / "
         f"{ser(rows, 'base', 'D1', 'perp_expo').mean():.3f} of NAV, iid / HAC SE of the excess "
         f"SR {fmt(ann(S.iid_sr_se_d(S.sharpe_d(ser(rows, 'base', 'D1', 'excess')), T)))} / "
         f"{fmt(ann(S.hac_sr_se_d(ser(rows, 'base', 'D1', 'excess'))))}")
    xc = ser(rows, "base", "X_cash", "excess")
    emit(f"   X_cash excess equals -rf: max |e + rf| = {np.max(np.abs(xc + rf)):.3g}")
    emit()

    # 3 -----------------------------------------------------------------------------------------
    emit("3. D1 P&L per year, fraction of NAV (base and cost_x2); margin and hedge diagnostics")
    keys = ("funding", "pnl_spot", "pnl_perp", "pnl_basis", "cost_spot", "cost_perp", "liq_fee",
            "writeoff_loss")
    emit(f"{'cell':<9}" + "".join(f"{k:>11}" for k in keys) + f"{'resid%':>8}{'topups':>8}"
         f"{'undrM_h':>8}{'maxDelta':>9}{'decis':>6}")
    for c in ("base", "cost_x2"):
        fr = S.fold_rows(rows, c, "D1")
        vals = [comp_per_year(rows, c, "D1", k, T) for k in keys]
        resid = sum((x["terminal_residual_loss"] or 0) / x["initial_value"] for x in fr)
        top = sum(sum(v or 0 for v in x["daily"]["topups"]) for x in fr)
        um = sum(sum(v or 0 for v in x["daily"]["under_margin"]) for x in fr)
        dm = max(v for x in fr for v in x["daily"]["delta_max"] if v is not None)
        nd = sum(len(x["decisions"]) for x in fr)
        emit(f"{c:<9}" + "".join(f"{100 * v:>10.2f}%" for v in vals) +
             f"{100 * resid:>7.3f}%{top:>8.0f}{um:>8.0f}{dm:>9.4f}{nd:>6d}")
    fr = S.fold_rows(rows, "base", "D1")
    emit("   held perp name-hours valued at a filled mark (p_mark_src 1, trade close) / carried "
         "(2), base: " + ", ".join(
             f"fold {x['fold']} {x['mark_src_hours_held']['trade_close']}/"
             f"{x['mark_src_hours_held']['carried']}" for x in fr))
    emit("   rows of the block with p_mark_src 1/2: " + "; ".join(
        f"fold {c['fold']} " + ", ".join(
            f"{k[:3]} {v['trade_close']}/{v['carried']}"
            for k, v in c["p_mark_src_rows_in_block"].items()) for c in ctx))
    emit()

    # 4 -----------------------------------------------------------------------------------------
    e = ser(rows, "base", "D1", "excess")
    emit("4. D1 per test block (base)")
    emit(f"{'':<26}" + "".join(f"{c['block'][0][:7]:>9}" for c in ctx))
    rowsd = {
        "excess SR": [ann(S.sharpe_d(e[groups == f])) for f in range(9)],
        "zero SR": [ann(S.sharpe_d(r[groups == f])) for f in range(9)],
        "mean excess/yr (%)": [100 * e[groups == f].mean() * 365 for f in range(9)],
        "net return (%)": [100 * (np.prod(1 + r[groups == f]) - 1) for f in range(9)],
        "T-bill return (%)": [100 * (np.prod(1 + rf[groups == f]) - 1) for f in range(9)],
        "funding (% of v0)": [100 * sum(v or 0 for v in x["daily"]["funding"])
                              / x["initial_value"] for x in fr],
    }
    for k, v in rowsd.items():
        emit(f"   {k:<23}" + "".join(f"{x:>9.2f}" for x in v))
    pos = [bool(e[groups == f].mean() > 0) for f in range(9)]
    emit(f"   blocks with mean daily excess > 0: {sum(pos)} of 9 ({', '.join(c['block'][0][:7] for c, p in zip(ctx, pos) if p) or 'none'})")
    lobo = [ann(S.sharpe_d(e[groups != f])) for f in range(9)]
    emit("   leave-one-block-out excess SR (block left out): " + ", ".join(
        f"{c['block'][0][:7]} {fmt(x)}" for c, x in zip(ctx, lobo)))
    emit()

    # 5 -----------------------------------------------------------------------------------------
    reg = np.array([np.nan if x is None else x for c in ctx for x in c["btc_regime_trend"]])
    agg = np.array([np.nan if x is None else x for c in ctx for x in c["agg_funding_24h"]])
    yr = np.array([int(d[:4]) for d in days])
    masks = {"BTC bull": reg == 1, "BTC sideways": reg == 0, "BTC bear": reg == -1,
             "agg fund > 0": agg > 0, "agg fund <= 0": agg <= 0, "2022": yr == 2022,
             "2023-2026H1": yr >= 2023}
    emit("5. D1 per regime (states at each day's start, causal), base: SR and mean/yr, excess "
         "then zero-based")
    for k, m in masks.items():
        emit(f"   {k:<14} n={int(m.sum()):>4}  excess SR {fmt(ann(S.sharpe_d(e[m]))):>6} "
             f"{pct(e[m].mean() * 365):>8}   zero SR {fmt(ann(S.sharpe_d(r[m]))):>6} "
             f"{pct(r[m].mean() * 365):>8}   rf {pct(rf[m].mean() * 365)}")
    emit()

    # 6 -----------------------------------------------------------------------------------------
    rows_e1 = load(ROOT / "results" / "edge" / "e1")
    rows_e4 = load(ROOT / "results" / "edge" / "e4")
    t1 = [t["id"] for t in G1["trials"]]
    t4 = [t["id"] for t in G4["trials"]]
    R = [ser(rows_e1, "base", s) for s in t1] + [ser(rows_e4, "base", s) for s in t4]
    srs16 = np.array([S.sharpe_d(x) for x in R])
    v17 = float(np.var(np.concatenate([srs16, [S.sharpe_d(e)]]), ddof=1))
    v17z = float(np.var(np.concatenate([srs16, [S.sharpe_d(r)]]), ddof=1))
    sk, ku = S.moments(e)
    emit("6. Deflated Sharpe ratio, K = 17 (16 published trials against zero, base, from their "
         "ledgers; D1's excess)")
    emit("   published daily SRs: " + ", ".join(f"{s} {x:.4f}" for s, x in zip(t1 + t4, srs16)))
    emit(f"   D1 daily excess SR {S.sharpe_d(e):.5f} (annualized {fmt(ann(S.sharpe_d(e)))}), "
         f"skew {fmt(sk)}, raw kurtosis {fmt(ku, 1)}")
    emit(f"   V (17, ddof 1) = {v17:.6g}; SR0 (K=17) = {math.sqrt(v17) * S.emax(K):.5f} daily = "
         f"{fmt(ann(math.sqrt(v17) * S.emax(K)), 4)} annualized")
    dsr17 = S.dsr(e, v17, K)
    emit(f"   DSR(K=17) of D1's excess series = {fmt(dsr17, 4)}")
    emit("   sensitivity: " + ", ".join(f"K={k} {fmt(S.dsr(e, v17, k), 4)}"
                                       for k in (20, 24, 50, 100))
         + f"; V with D1 against zero ({v17z:.6g}): DSR(K=17) of the excess series "
         f"{fmt(S.dsr(e, v17z, K), 4)}, of the zero-based series {fmt(S.dsr(r, v17z, K), 4)}")
    emit()

    # 7 -----------------------------------------------------------------------------------------
    emit("7. Cells: excess net SR, zero-based SR (USD), mean excess/yr, cumulative excess "
         "prod(1+r) - prod(1+rf) (A1 item 2), wealth ratio prod(1+r)/prod(1+rf) - 1 (A1 item 11), "
         "liquidations; fragile by the cell's own condition")
    emit(f"{'cell':<20}{'id':<7}{'exSR':>7}{'zeroSR':>8}{'ex/yr':>9}{'cum ex':>9}{'ratio':>9}"
         f"{'liq':>5}  fragile")
    cellres = {}
    for c in cells:
        for s in sids:
            xe = ser(rows, c, s, "excess")
            xu = ser(rows, c, s, "net_usd")
            if xe is None:
                emit(f"{c:<20}{s:<7} missing or failed")
                cellres[(c, s)] = None
                continue
            sr = ann(S.sharpe_d(xe))
            cum = float(np.prod(1 + xu) - np.prod(1 + rf))
            lq = liq[(s, c)]
            frag = None
            if c in STRESS_CELLS:
                frag = (not np.isfinite(sr)) or sr < FRAGILE_SR or cum <= 0 or (
                    c == "outage" and lq > 0)
            cellres[(c, s)] = dict(sr=sr, cum=cum, liq=lq, fragile=frag,
                                   mean=xe.mean() * 365, srz=ann(S.sharpe_d(xu)))
            ratio = float(np.prod(1 + xu) / np.prod(1 + rf) - 1)
            cellres[(c, s)]["ratio"] = ratio
            if s == "D1" and (ratio > 0) != (cum > 0):
                emit(f"   NOTE: {c} wealth ratio {ratio:.6f} and difference {cum:.6f} disagree")
            emit(f"{c:<20}{s:<7}{fmt(sr):>7}{fmt(ann(S.sharpe_d(xu))):>8}"
                 f"{pct(xe.mean() * 365):>9}{pct(cum):>9}{pct(ratio):>9}{lq:>5d}  "
                 f"{'' if frag is None or s != 'D1' else ('FRAGILE' if frag else 'no')}")
    ls = float(1.0 - np.prod(1 + rf) / np.prod(1 + ser(rows, "base", "D1")))
    emit(f"   L* (base, A1 item 2) = {ls:.4f}  [(1 - L*) prod(1 + r_base) = prod(1 + rf)]; "
         f"simulated exchange_loss cell (L = 0.20) cumulative excess "
         f"{pct(cellres[('exchange_loss', 'D1')]['cum'])} vs (1 - 0.20) prod(1 + r_base) - "
         f"prod(1 + rf) = {pct(0.8 * np.prod(1 + r) - np.prod(1 + rf))}")
    c0 = ctx[0]
    emit(f"   D0 = {c0['D0']} (BTCUSDT spot close {pct(c0['D0_btc_spot_fall'])} on the day)")
    emit("   H* (outage start = close of H* - 1) and H_adl per block:")
    for c in ctx:
        emit(f"     fold {c['fold']} {c['block'][0]}: H* {c['H_star_utc']} "
             f"(|change| {pct(c['H_star_abs_change'])}), H_adl {c['H_adl_utc']} "
             f"(24 h {pct(c['H_adl_24h_fall'])})")
    fq = S.fold_rows(rows, "funding_2022", "D1")[0]["stress_params"].get("funding_events")
    emit(f"   funding_2022 events (test blocks): {json.dumps(fq, sort_keys=True)}")
    adl_rows = S.fold_rows(rows, "adl", "D1")
    emit("   ADL: D1 shorts closed (notional USDT) per block: " + ", ".join(
        f"{x['fold']}: " + "+".join(f"{a['name'][:3]} {a['notional']:.0f}"
                                    for a in x["stress_log"]["adl"]) for x in adl_rows))
    out_rows = S.fold_rows(rows, "outage", "D1")
    emit("   outage: frozen hours per block " + ", ".join(
        str(x["stress_log"]["frozen_hours"]) for x in out_rows) + "; D1 decisions skipped "
         + str(sum(len(x["stress_log"]["skipped_decisions"]) for x in out_rows)))
    fund_cell = {c: comp_per_year(rows, c, "D1", "funding", T) for c in ("base", "funding_2022")}
    emit(f"   D1 funding per year on NAV: base {pct(fund_cell['base'])}, funding_2022 "
         f"{pct(fund_cell['funding_2022'])}")
    emit()

    # 8 -----------------------------------------------------------------------------------------
    b = summ[("D1", "excess")]
    c1 = np.isfinite(b["sr"]) and b["sr"] >= sr_star
    c2 = np.isfinite(dsr17) and dsr17 >= DSR_MIN
    c3a = sum(pos) >= BLOCKS_MIN
    c3b = all(np.isfinite(x) and x >= LOBO_MIN for x in lobo)
    x2 = cellres[("cost_x2", "D1")]["sr"]
    c4 = np.isfinite(x2) and x2 >= COST_X2_MIN
    c5 = liq[("D1", "base")] == 0
    complete = not failed and all(cellres[(c, "D1")] is not None for c in cells)
    c6 = b["mean"] >= ECON_MIN
    frag = [c for c in STRESS_CELLS if cellres[(c, "D1")]["fragile"]]
    c7 = not frag
    P = lambda x: "pass" if x else "FAIL"
    emit("8. Decision rule (section 8; fixed before results)")
    emit(f"   1. excess net SR {fmt(b['sr'])} >= SR* {sr_star:.4f}: {P(c1)}")
    emit(f"   2. DSR(K=17) {fmt(dsr17, 4)} >= 0.95: {P(c2)}")
    emit(f"   3a. blocks with mean excess > 0: {sum(pos)} >= 7: {P(c3a)}")
    emit(f"   3b. min leave-one-block-out excess SR {fmt(min(lobo))} >= 1.5: {P(c3b)}")
    emit(f"   4. excess net SR at cost_x2 {fmt(x2)} >= 1.0: {P(c4)}")
    emit(f"   5. liquidations in D1's base runs {liq[('D1', 'base')]} = 0: {P(c5)}")
    emit(f"   6. mean excess return {pct(b['mean'])} a year >= 2.00%: {P(c6)}")
    emit(f"   7. no stress cell fragile: {P(c7)}" + (f" (fragile: {', '.join(frag)})"
                                                     if frag else ""))
    stat = complete and c1 and c2 and c3a and c3b and c4 and c5
    if not stat:
        label = "FAILS the rule (conditions 1-5); batch NEGATIVE"
    elif c6 and c7:
        label = "PASSES the full rule: frozen for a prospective evaluation"
    else:
        parts = ([] if c6 else ["not useful"]) + ([] if c7 else [f"fragile under {', '.join(frag)}"])
        label = "passes, " + "; ".join(parts)
    emit(f"   complete (no failed run, no missing fold): {P(complete)}")
    emit(f"   D1: {label}")
    emit(f"   cumulative trial count after E5: K = {K}")
    OUT.write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
