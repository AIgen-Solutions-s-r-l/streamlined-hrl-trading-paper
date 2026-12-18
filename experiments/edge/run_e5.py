"""Run batch E5 (docs/protocol-real-e5.md): D1 and the controls x nine test blocks x eight cells.

    cd experiments/data && uv run --with scipy python ../edge/run_e5.py

Writes results/edge/e5/ledger.jsonl(.gz) and results/edge/e5/run.json. CPU only. Refuses to
write the preregistered ledger from a dirty tree (use --out for smoke runs).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import gzip
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "data", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import jax  # noqa: E402

jax.config.update("jax_platforms", "cpu")

import numpy as np  # noqa: E402

import e4  # noqa: E402
import e5  # noqa: E402
import riskfree as RF  # noqa: E402
from envs_carry import data as CD  # noqa: E402
from envs_real import data as RD  # noqa: E402

ROOT = HERE.parent.parent
OUT = ROOT / "results" / "edge" / "e5"
GRID_REL = "experiments/edge/grid_e5.json"
DAILY_KEYS = ("net", "gross", "nav", "funding", "pnl_spot", "pnl_perp", "pnl_basis", "cost_spot",
              "cost_perp", "liq_fee", "insurance", "writeoff_loss", "liquidated", "traded",
              "turnover", "spot_expo", "perp_expo", "delta_max", "topups", "under_margin")
# Every dense array the loader reads (envs_carry.data.load_host and e5.load_panel).
SPOT_READ = ("h_features", "h_episode", "h_close", "h_volume", "h_quote_volume")
PERP_READ = ("p_features", "p_segment", "p_volume", "p_quote_volume", "p_mark_close",
             "p_mark_high", "p_mark_low", "p_close", "p_high", "p_low", "p_funding_rate",
             "p_funding_interval")


def git(*a) -> str:
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def prereg_commit() -> str:
    """The merge commit on v2 that added grid_e5.json (first-parent history)."""
    out = git("log", "--first-parent", "--diff-filter=A", "--format=%H", "--", GRID_REL)
    return out.splitlines()[-1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_rows(path: Path, t_end: int) -> str:
    """SHA-256 of rows [0, t_end) of a dense array (C order), read through a memory map: the
    bytes of later rows are never read."""
    a = np.load(path, mmap_mode="r")
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}{a.shape[1:]}{t_end}".encode())
    step = max(1, (1 << 26) // max(1, a[0].nbytes))
    for i in range(0, t_end, step):
        h.update(np.ascontiguousarray(a[i:min(t_end, i + step)]).tobytes())
    return h.hexdigest()


def data_checksums(t_end: int) -> dict:
    sd = RD.data_dir() / "panel" / "dense"
    pd_ = RD.data_dir() / "panel" / "perp" / "dense"
    out = {"rows_hashed": f"[0, {t_end}) = before {e5.CUTOFF} 00:00 UTC, all columns"}
    out["spot_npy_rows_sha256"] = {n + ".npy": sha_rows(sd / f"{n}.npy", t_end) for n in SPOT_READ}
    out["perp_npy_rows_sha256"] = {n + ".npy": sha_rows(pd_ / f"{n}.npy", t_end)
                                   for n in PERP_READ}
    out["spot_meta_json_sha256"] = sha(sd / "meta.json")
    out["perp_meta_json_sha256"] = sha(pd_ / "meta.json")
    out["riskfree_manifest_sha256"] = sha(RF.MANIFEST)
    out["data_id"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
    return out


def g9(x):
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return float(f"{x:.9g}")


def block_days(block) -> list[dt.date]:
    a, b = (dt.date.fromisoformat(x) for x in block)
    return [a + dt.timedelta(days=i) for i in range((b - a).days)]


def riskfree_block(block, rates) -> tuple[list[float], list[float], list[str]]:
    """Daily risk-free return, rate (percent) and rate date of every day of the block
    (riskfree.daily_returns and riskfree.rate_known, unchanged)."""
    days = block_days(block)
    known = [RF.rate_known(d, rates) for d in days]
    return RF.daily_returns(days, rates), [k[0] for k in known], [k[1].isoformat() for k in known]


def context_row(P: e4.Panel, fold: int, block, prereg, runner, data_id, rates, d0, d0_fall
                ) -> dict:
    days = block_days(block)
    btc = P.cols.index("BTCUSDT")
    reg, agg = [], []
    for d in days:
        h = e5.hour_index(d) - 1
        x = P.h["feat"][h, btc, P.fi["regime_trend"]]
        reg.append(None if not np.isfinite(x) else int(x))
        c = P.base_cand(h)
        f24 = P.f("funding_sum_24h", h)
        m = c & np.isfinite(f24)
        agg.append(g9(f24[m].mean()) if m.any() else None)
    rf, rate, rdate = riskfree_block(block, rates)
    hs, hs_ch = e5.h_star(P, block)
    ha, ha_fall = e5.h_adl(P, block)
    a = e5.hour_index(block[0])
    b = e5.hour_index(block[1])
    src = P.h["p_mark_src"][a:b + 1]          # rows read by the block (h0 + 1 .. h0 + H)
    srcs = {s: {"trade_close": int((src[:, P.cols.index(s)] == CD.MARK_SRC["trade_close"]).sum()),
                "carried": int((src[:, P.cols.index(s)] == CD.MARK_SRC["carried"]).sum())}
            for s in ("BTCUSDT", "ETHUSDT")}
    return {"type": "context", "prereg_commit": prereg, "runner_commit": runner,
            "data_id": data_id, "fold": fold, "block": list(block),
            "days": [d.isoformat() for d in days],
            "rf_daily": [g9(x) for x in rf], "rf_rate_pct": rate, "rf_rate_date": rdate,
            "btc_regime_trend": reg, "agg_funding_24h": agg,
            "D0": d0.isoformat(), "D0_btc_spot_fall": g9(d0_fall),
            "H_star": hs, "H_star_utc": e5.iso_hour(hs), "H_star_abs_change": g9(hs_ch),
            "H_adl": ha, "H_adl_utc": e5.iso_hour(ha), "H_adl_24h_fall": g9(ha_fall),
            "p_mark_src_rows_in_block": srcs}


def stress_params(params: dict, d0: dt.date, ev: dict) -> dict:
    """Ledger record of a cell's stress parameters: the cell's own parameters, D0 and the in-loop
    events of the block (without the long hour lists)."""
    out = dict(params)
    out["D0"] = d0.isoformat()
    out.update({k: v for k, v in ev.items() if k not in ("frozen", "adl_block")})
    return out


def run(cells: list[str] | None, folds: list[int], out: Path = OUT, allow_dirty=False) -> None:
    grid = e5.load_grid()
    prereg = prereg_commit()
    runner = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain")
    if dirty and out == OUT and not allow_dirty:
        raise SystemExit(f"dirty tree; refusing to write the preregistered ledger:\n{dirty}")
    t0 = time.time()
    t_cut = e5.hour_index(e5.CUTOFF)
    ck = data_checksums(t_cut)
    print(f"data id {ck['data_id']} ({time.time() - t0:.0f}s)", flush=True)
    RF.verify()
    rates = RF.load()
    sp = json.loads(RD.SPLITS.read_text())
    blocks = [tuple(sp["folds"][f]["test"]) for f in range(len(sp["folds"]))]
    cells_run = [c for c in grid["stress"] if cells is None or c["id"] in cells]

    host, meta = e5.load_panel()
    if meta["mark_rule"] != "trade_fill" or meta["n_hours_loaded"] != t_cut:
        raise SystemExit("loader is not the preregistered one")
    P = e4.Panel(host, meta)
    print(f"carry panel {host['feat'].shape} loaded ({time.time() - t0:.0f}s)", flush=True)
    d0, d0_fall = e5.d0_day(P)
    d0_fold = e5.block_of_day(d0, blocks)
    print(f"D0 = {d0} (fold {d0_fold})", flush=True)
    bks = e5.books(grid)
    data_base = CD.to_device(host)
    test_first = e5.hour_index(blocks[0][0]) - 1
    test_end = e5.hour_index(blocks[-1][1])
    stress_data = {}
    out.mkdir(parents=True, exist_ok=True)
    rows, timing = [], []
    ctx = {}
    for fold in folds:
        ctx[fold] = context_row(P, fold, blocks[fold], prereg, runner, ck["data_id"], rates, d0,
                                d0_fall)
        rows.append(ctx[fold])
    for cell in cells_run:
        cid = cell["id"]
        params: dict = {"id": cid}
        if cid == "outage":
            starts = [e5.h_star(P, blocks[f])[0] for f in range(len(blocks))]
            data = CD.to_device(e5.outage_data(host, starts))
        elif cid == "funding_2022":
            h2, counts = e5.funding_2022_data(host, P.cols, test_first, test_end)
            params["funding_events"] = counts
            data = CD.to_device(h2)
        else:
            data = data_base
        cfg = e4.carry_config(grid, cell.get("carry", {}))
        hour_fn = e5.make_hour(cfg, data)
        for fold in folds:
            block = blocks[fold]
            ev = e5.events_for(cid, P, block, d0)
            sparams = stress_params(params, d0, ev)
            base = {"type": "run", "prereg_commit": prereg, "runner_commit": runner,
                    "runner_dirty": bool(dirty), "data_id": ck["data_id"], "fold": fold,
                    "cell": cid, "cell_changes": cell, "stress_params": sparams,
                    "mark_rule": meta["mark_rule"]}
            for attempt in (1, 2):
                t = time.time()
                try:
                    res = e5.run_block(P, data, grid, cell, block, bks, hour_fn, ev)
                    err = None
                    break
                except Exception:  # recorded; rerun identically once
                    err = traceback.format_exc()
                    print(err, flush=True)
            dt_s = time.time() - t
            timing.append({"fold": fold, "cell": cid, "seconds": dt_s})
            print(f"  fold {fold} {cid}: {dt_s:.0f}s", flush=True)
            days = block_days(block)
            rf = np.array(riskfree_block(block, rates)[0], float)
            u, u0 = e5.usdt_usd(cid, days, days[0], d0,
                                dt.date.fromisoformat(blocks[d0_fold][0]) if d0_fold is not None
                                else dt.date.max)
            for bi, bk in enumerate(bks):
                row = dict(base, strategy=bk.sid, kind=bk.kind, rule=bk.rule,
                           schedule=bk.schedule, hedged=bk.hedged, value_frac=bk.value_frac,
                           attempt=attempt)
                if err is not None:
                    row.update(status="failed", error=err, daily=None)
                    rows.append(row)
                    continue
                ds = e5.daily_series(res, bi)
                v0 = float(res["v0"][bi])
                net_usd = e5.usd_returns(ds["nav"], v0, u, u0)
                daily = {k: [g9(x) for x in ds[k]] for k in DAILY_KEYS}
                daily.update(rf=[g9(x) for x in rf], usdt_usd=[g9(x) for x in u],
                             net_usd=[g9(x) for x in net_usd],
                             excess=[g9(x) for x in net_usd - rf])
                row.update(status="ok", error=None, block=res["block"],
                           env_config=dataclasses.asdict(res["cfg"]), initial_value=v0,
                           usdt_usd_initial=u0,
                           recon_max_abs_usdt=g9(ds["recon_max_abs"]),
                           terminal_residual_loss=g9(ds["terminal_residual_loss"]),
                           liquidations=ds["liquidations"], daily=daily,
                           decisions=res["decisions"][bk.sid],
                           mark_src_hours_held=res["mark_src_used"][bk.sid],
                           stress_log={"adl": [x for x in res["log"]["adl"]
                                               if x["book"] == bk.sid],
                                       "exchange_loss": res["log"]["exchange_loss"],
                                       "frozen_hours": res["log"]["frozen_hours"],
                                       "skipped_decisions": [x for x in
                                                             res["log"]["skipped_decisions"]
                                                             if x["book"] == bk.sid]})
                rows.append(row)
    text = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n"
    raw = text.encode()
    path = out / "ledger.jsonl"
    if len(raw) > 5_000_000:
        with open(out / "ledger.jsonl.gz", "wb") as f, gzip.GzipFile(
                filename="ledger.jsonl", mode="wb", compresslevel=9, fileobj=f, mtime=0) as fh:
            fh.write(raw)
        if path.exists():
            path.unlink()
        path = out / "ledger.jsonl.gz"
    else:
        path.write_bytes(raw)
    (out / "run.json").write_text(json.dumps({
        "prereg_commit": prereg, "runner_commit": runner, "runner_dirty": bool(dirty),
        "dirty_status": dirty, "data": ck, "mark_rule": meta["mark_rule"],
        "end_hour": t_cut, "end_hour_utc": e5.iso_hour(t_cut), "loader": grid["data"]["loader"],
        "D0": d0.isoformat(), "D0_fold": d0_fold, "n_rows": len(rows), "ledger": path.name,
        "ledger_sha256": sha(path), "uncompressed_bytes": len(raw), "timing": timing,
        "wall_seconds": time.time() - t0, "jax": jax.__version__,
        "device": str(jax.devices()[0])}, indent=1) + "\n")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), {len(rows)} rows, "
          f"{time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(9)))
    ap.add_argument("--out", type=Path, default=OUT, help="smoke runs: write elsewhere")
    a = ap.parse_args()
    run(a.cells, a.folds, a.out)


if __name__ == "__main__":
    main()
