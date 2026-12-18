"""Run batch E4 (docs/protocol-real-e4.md): all books x nine test blocks x seven stress cells.

    cd experiments/data && uv run --with scipy python ../edge/run_e4.py

Writes results/edge/e4/ledger.jsonl(.gz) and results/edge/e4/run.json. CPU only.
Order: (1) T09 sleeves of C6 on envs_real with E1's code (four distinct configurations), then the
envs_real panel is released; (2) carry books on envs_carry for every (fold, cell).
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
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
from envs_carry import data as CD  # noqa: E402
from envs_real import data as RD  # noqa: E402

ROOT = HERE.parent.parent
OUT = ROOT / "results" / "edge" / "e4"
PREREG_FILES = ("docs/protocol-real-e4.md", "experiments/edge/grid_e4.json")
DAILY_KEYS = ("net", "gross", "nav", "funding", "pnl_spot", "pnl_perp", "pnl_basis", "cost_spot",
              "cost_perp", "liq_fee", "insurance", "writeoff_loss", "liquidated", "traded",
              "turnover", "spot_expo", "perp_expo", "delta_max", "topups", "under_margin")
SPOT_READ = None  # E1 hashes every spot dense array (T09 sleeve reads the 5-minute ones)
PERP_READ = ("p_features", "p_segment", "p_mark_close", "p_mark_high", "p_mark_low", "p_volume",
             "p_quote_volume", "p_funding_rate")


def git(*a) -> str:
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def prereg_commit() -> str:
    return git("log", "--diff-filter=A", "--format=%H", "--", PREREG_FILES[1]).splitlines()[-1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def data_checksums() -> dict:
    sd = RD.data_dir() / "panel" / "dense"
    pd_ = RD.data_dir() / "panel" / "perp" / "dense"
    smeta = json.loads((sd / "meta.json").read_text())
    pmeta = json.loads((pd_ / "meta.json").read_text())
    out = {k: smeta.get(k) for k in ("universe_sha256", "manifest_sha256", "splits_sha256")}
    out.update({"perp_" + k: pmeta.get(k) for k in ("perp_universe_sha256",
                                                   "manifest_perp_sha256", "spot_meta_sha256")})
    out["spot_dense_npy_sha256"] = {f.name: sha(f) for f in sorted(sd.glob("*.npy"))}
    out["perp_dense_npy_sha256"] = {n + ".npy": sha(pd_ / f"{n}.npy") for n in PERP_READ}
    out["spot_meta_json_sha256"] = sha(sd / "meta.json")
    out["perp_meta_json_sha256"] = sha(pd_ / "meta.json")
    out["data_id"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
    return out


def g9(x):
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return float(f"{x:.9g}")


# ---------------------------------------------------------------------------------------------
# T09 sleeves (E1 code, E1 grid)
# ---------------------------------------------------------------------------------------------
def t09_configs(grid: dict) -> dict:
    """Distinct T09 sleeve configurations over the stress cells: key -> E1 config changes."""
    v = grid["execution"]["initial_value_usdt"] * 0.5
    out = {}
    for c in grid["stress"]:
        ch = {"initial_value": v}
        ch.update(c["t09"])
        out[c["id"]] = json.dumps(ch, sort_keys=True)
    return out


def run_t09(folds: list[int], grid: dict) -> tuple[dict, list]:
    import e1
    g1 = e1.load_grid()
    t0 = time.time()
    host, meta = e1.load_panel()
    P = e1.Panel(host, meta)
    data = RD.to_device(host)
    print(f"envs_real panel {host['feat'].shape} loaded in {time.time() - t0:.0f}s", flush=True)
    strat = [s for s in e1.strategies(g1) if s.sid == "T09"]
    sp = json.loads(RD.SPLITS.read_text())
    cfgs = t09_configs(grid)
    res = {}
    timing = []
    for key in sorted(set(cfgs.values())):
        changes = json.loads(key)
        for fold in folds:
            t = time.time()
            r = e1.run_block(P, data, g1, fold, {"id": key, "changes": changes}, None, strat)
            ds = e1.daily_series(r, 0, r["cfg"].initial_value)
            res[(key, fold)] = {"daily": ds, "decisions": r["decisions"]["T09"],
                                "env_config": dataclasses.asdict(r["cfg"]),
                                "block": r["block"]}
            timing.append({"t09": key, "fold": fold, "seconds": time.time() - t})
        print(f"  T09 sleeve {key}: done", flush=True)
    del host, P, data
    gc.collect()
    return res, timing


# ---------------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------------
def context_row(P: e4.Panel, fold: int, block, prereg, runner, data_id) -> dict:
    import datetime as dt
    a, b = block
    da = dt.date.fromisoformat(a)
    n = (dt.date.fromisoformat(b) - da).days
    days = [(da + dt.timedelta(days=i)).isoformat() for i in range(n)]
    btc = P.cols.index("BTCUSDT")
    reg, agg, ncand, f7m = [], [], [], []
    for d in days:
        h = e4.hour_index(d) - 1
        x = P.h["feat"][h, btc, P.fi["regime_trend"]]
        reg.append(None if not np.isfinite(x) else int(x))
        c = P.base_cand(h)
        f24 = P.f("funding_sum_24h", h)
        f7 = P.f("funding_sum_7d", h) * 365 / 7
        m = c & np.isfinite(f24)
        agg.append(g9(f24[m].mean()) if m.any() else None)
        ncand.append(int(c.sum()))
        m7 = c & np.isfinite(f7)
        f7m.append(g9(f7[m7].mean()) if m7.any() else None)
    return {"type": "context", "prereg_commit": prereg, "runner_commit": runner,
            "data_id": data_id, "fold": fold, "block": [a, b], "days": days,
            "btc_regime_trend": reg, "agg_funding_24h": agg, "n_carry_candidates": ncand,
            "mean_f7_ann_candidates": f7m}


def funding_context(P: e4.Panel) -> dict:
    """Descriptive (no strategy): mean annualized trailing 7-day funding over carry candidates
    at 00:00 UTC, by half-year, 2020-01 .. 2026-06."""
    import datetime as dt
    out = {}
    d = dt.date(2020, 1, 8)
    acc: dict[str, list] = {}
    while d < dt.date(2026, 7, 1):
        h = e4.hour_index(d) - 1
        c = P.base_cand(h)
        f7 = P.f("funding_sum_7d", h) * 365 / 7
        m = c & np.isfinite(f7)
        if m.any():
            key = f"{d.year}H{1 if d.month <= 6 else 2}"
            acc.setdefault(key, []).append((f7[m].mean(), np.median(f7[m]), (f7[m] < 0).mean(),
                                            m.sum()))
        d += dt.timedelta(days=1)
    for k, v in acc.items():
        a = np.array(v)
        out[k] = {"days": len(v), "mean_f7_ann": g9(a[:, 0].mean()),
                  "median_f7_ann": g9(a[:, 1].mean()), "share_negative": g9(a[:, 2].mean()),
                  "mean_candidates": g9(a[:, 3].mean())}
    return out


# ---------------------------------------------------------------------------------------------
def run(cells: list[str] | None, folds: list[int], out: Path = OUT, mark_fill: bool = False
        ) -> None:
    grid = e4.load_grid()
    prereg = prereg_commit()
    runner = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", "experiments/edge", "experiments/envs_carry")
    t0 = time.time()
    ck = data_checksums()
    print(f"data id {ck['data_id']} ({time.time() - t0:.0f}s)", flush=True)
    sp = json.loads(RD.SPLITS.read_text())
    cells_run = [c for c in grid["stress"] if cells is None or c["id"] in cells]
    t09, timing = run_t09(folds, grid)
    t09_key = t09_configs(grid)

    host, meta = e4.load_panel(mark_fill=mark_fill)
    P = e4.Panel(host, meta)
    if mark_fill:
        print(f"DIAGNOSTIC mark_fill: {meta['mark_fill_hours']} perp mark hours filled from the "
              "trade close", flush=True)
    print(f"carry panel {host['feat'].shape} loaded ({time.time() - t0:.0f}s)", flush=True)
    data_base = CD.to_device(host)
    delayed = None
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    bks = e4.books(grid)
    for fold in folds:
        block = tuple(sp["folds"][fold]["test"])
        rows.append(context_row(P, fold, block, prereg, runner, ck["data_id"]))
    for cell in cells_run:
        if cell["carry"].get("funding") == "next_interval":
            if delayed is None:
                h2 = dict(host, p_funding=e4.funding_next_interval(host["p_funding"],
                                                                   host["p_event"],
                                                                   host["p_seg"]))
                delayed = CD.to_device(h2)
            data = delayed
        else:
            data = data_base
        cfg = e4.carry_config(grid, cell["carry"])
        hour_fn = e4.make_hour(cfg, data)
        for fold in folds:
            block = tuple(sp["folds"][fold]["test"])
            base = {"type": "run", "prereg_commit": prereg, "runner_commit": runner,
                    "runner_dirty": bool(dirty), "data_id": ck["data_id"], "fold": fold,
                    "cell": cell["id"], "cell_changes": cell,
                    "diagnostic": "mark_fill" if mark_fill else None}
            for attempt in (1, 2):
                t = time.time()
                try:
                    res = e4.run_carry_block(P, data, grid, cell, block, bks, hour_fn)
                    err = None
                    break
                except Exception:  # recorded; rerun identically once
                    err = traceback.format_exc()
                    print(err, flush=True)
            dt_s = time.time() - t
            timing.append({"fold": fold, "cell": cell["id"], "seconds": dt_s})
            print(f"  fold {fold} {cell['id']}: {dt_s:.0f}s", flush=True)
            series = {}
            for bi, bk in enumerate(bks):
                row = dict(base, strategy=bk.sid, kind=bk.kind, rule=bk.rule,
                           schedule=bk.schedule, hedged=bk.hedged, value_frac=bk.value_frac,
                           attempt=attempt)
                if err is not None:
                    row.update(status="failed", error=err, daily=None)
                    rows.append(row)
                    continue
                ds = e4.daily_series(res, bi)
                series[bk.sid] = ds
                row.update(status="ok", error=None, block=res["block"],
                           env_config=dataclasses.asdict(res["cfg"]),
                           initial_value=float(res["v0"][bi]),
                           recon_max_abs_usdt=g9(ds["recon_max_abs"]),
                           terminal_residual_loss=g9(ds["terminal_residual_loss"]),
                           liquidations=ds["liquidations"],
                           daily={k: [g9(x) for x in ds[k]] for k in DAILY_KEYS},
                           decisions=res["decisions"][bk.sid])
                rows.append(row)
            # T09 sleeve and C6
            tk = t09_key[cell["id"]]
            ts = t09[(tk, fold)]
            rows.append(dict(base, strategy="C6_t09", kind="sleeve", rule="e1_T09",
                             attempt=1, status="ok", error=None, block=ts["block"],
                             env_config=ts["env_config"],
                             initial_value=ts["env_config"]["initial_value"],
                             recon_max_abs_usdt=g9(ts["daily"]["recon_max_abs"]),
                             terminal_residual_loss=g9(ts["daily"]["terminal_residual_loss"]),
                             liquidations=0,
                             daily={k: [g9(x) for x in ts["daily"][k]]
                                    for k in ("net", "gross", "nav", "fee", "spread", "impact",
                                              "writeoff_loss", "turnover", "exposure")},
                             decisions=ts["decisions"]))
            row = dict(base, strategy="C6", kind="trial", rule="c6", schedule="sleeves",
                       hedged=None, value_frac=1.0, attempt=attempt)
            if err is not None or "C6_carry" not in series:
                row.update(status="failed", error=err or "carry sleeve missing", daily=None)
            else:
                cs, td = series["C6_carry"], ts["daily"]
                vc = float(res["v0"][[b.sid for b in bks].index("C6_carry")])
                vt = float(ts["env_config"]["initial_value"])
                v0 = vc + vt
                nav = cs["nav"] + td["nav"]
                prev = np.concatenate([[v0], nav[:-1]])
                t_cost = td["fee"] + td["spread"] + td["impact"]
                c_cost = cs["cost_spot"] + cs["cost_perp"]
                net = nav / prev - 1.0
                gross = (nav - prev + c_cost + t_cost) / prev
                cprev = np.concatenate([[vc], cs["nav"][:-1]])
                tprev = np.concatenate([[vt], td["nav"][:-1]])
                d = {"net": net, "gross": gross, "nav": nav,
                     "funding": cs["funding"], "pnl_spot": cs["pnl_spot"],
                     "pnl_perp": cs["pnl_perp"], "pnl_basis": cs["pnl_basis"],
                     "cost_spot": cs["cost_spot"] + t_cost, "cost_perp": cs["cost_perp"],
                     "liq_fee": cs["liq_fee"], "insurance": cs["insurance"],
                     "writeoff_loss": cs["writeoff_loss"] + td["writeoff_loss"],
                     "liquidated": cs["liquidated"],
                     "traded": cs["traded"] + td["traded_notional"],
                     "turnover": (cs["turnover"] * cprev + td["turnover"] * tprev) / prev,
                     "spot_expo": (cs["spot_expo"] * cs["nav"] + td["exposure"] * td["nav"]) / nav,
                     "perp_expo": cs["perp_expo"] * cs["nav"] / nav,
                     "delta_max": None, "topups": cs["topups"],
                     "under_margin": cs["under_margin"]}
                row.update(status="ok", error=None, block=res["block"], initial_value=v0,
                           recon_max_abs_usdt=g9(max(cs["recon_max_abs"],
                                                     td["recon_max_abs"])),
                           terminal_residual_loss=g9(cs["terminal_residual_loss"]
                                                     + td["terminal_residual_loss"]),
                           liquidations=cs["liquidations"],
                           daily={k: ([None] * len(net) if d[k] is None else
                                      [g9(x) for x in d[k]]) for k in DAILY_KEYS},
                           decisions=[])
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
        "data": ck, "n_rows": len(rows), "ledger": path.name,
        "ledger_sha256": sha(path), "uncompressed_bytes": len(raw), "timing": timing,
        "funding_context_descriptive": funding_context(P),
        "diagnostic": ({"mark_fill_hours": meta["mark_fill_hours"]} if mark_fill else None),
        "wall_seconds": time.time() - t0, "jax": jax.__version__,
        "device": str(jax.devices()[0])}, indent=1) + "\n")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), {len(rows)} rows, "
          f"{time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(9)))
    ap.add_argument("--out", type=Path, default=OUT, help="smoke runs: write elsewhere")
    ap.add_argument("--diag-mark-fill", action="store_true",
                    help="post-hoc diagnostic (amendment 1): fill missing perp marks from the "
                         "trade close; use with --out results/edge/e4/diag_markfill")
    a = ap.parse_args()
    if a.diag_mark_fill and a.out == OUT:
        raise SystemExit("the diagnostic must not overwrite the preregistered ledger")
    run(a.cells, a.folds, a.out, a.diag_mark_fill)


if __name__ == "__main__":
    main()
