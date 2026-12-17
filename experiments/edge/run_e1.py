"""Run batch E1 (docs/protocol-real-e1.md): all strategies x nine test blocks x stress cells.

    cd experiments/data && uv run --with scipy python ../edge/run_e1.py

Writes results/edge/e1/ledger.jsonl(.gz) and results/edge/e1/run.json. CPU only.
"""
from __future__ import annotations

import argparse
import dataclasses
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
from scipy.stats import spearmanr  # noqa: E402

import e1  # noqa: E402
from envs_real import data as D  # noqa: E402

ROOT = HERE.parent.parent
OUT = ROOT / "results" / "edge" / "e1"
PREREG_FILES = ("docs/protocol-real-e1.md", "experiments/edge/grid_e1.json")
DAILY_KEYS = ("net", "gross", "nav", "fee", "spread", "impact", "writeoff_loss", "writeoffs",
              "traded_notional", "turnover", "exposure", "shortfall_opportunity", "gross_pnl")


def git(*a) -> str:
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def prereg_commit() -> str:
    """The commit that first added the preregistration files."""
    return git("log", "--diff-filter=A", "--format=%H", "--", PREREG_FILES[1]).splitlines()[-1]


def data_checksums(meta: dict) -> dict:
    dense = D.data_dir() / "panel" / "dense"
    out = {k: meta.get(k) for k in ("universe_sha256", "manifest_sha256", "splits_sha256")}
    files = {}
    for f in sorted(dense.glob("*.npy")):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        files[f.name] = h.hexdigest()
    out["dense_npy_sha256"] = files
    out["meta_json_sha256"] = hashlib.sha256((dense / "meta.json").read_bytes()).hexdigest()
    out["data_id"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
    return out


def g9(x):
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return float(f"{x:.9g}")


def context_row(P: e1.Panel, grid: dict, fold: int, ridge: dict, prereg: str, runner: str,
                data_id: str) -> dict:
    """Per fold: dates, BTC regime per day (causal), and diagnostic rank ICs of the four scores
    at the common rebalance decisions whose 7-day label ends inside the block."""
    import datetime as dt
    sp = json.loads(D.SPLITS.read_text())
    a, b = sp["folds"][fold]["test"]
    da, db = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    n_days = (db - da).days
    days = [(da + dt.timedelta(days=i)).isoformat() for i in range(n_days)]
    btc = P.cols.index("BTCUSDT")
    reg = []
    for i in range(n_days):
        h = e1.hour_index(days[i]) - 1
        x = P.h["feat"][h, btc, P.fi["regime_trend"]]
        reg.append(None if not np.isfinite(x) else int(x))
    reb, _ = e1.common_schedule(n_days, grid["schedule"])
    ics = {n: [] for n in e1.SCORE_ORDER}
    for d in reb:
        if d + 7 > n_days:
            continue
        h = e1.hour_index(days[d]) - 1
        for n in e1.SCORE_ORDER:
            s, c = e1.score_values(P, h, n, ridge)
            idx = np.nonzero(c)[0]
            if len(idx) < 3:
                ics[n].append(None)
                continue
            y = e1.label_7d(P, h, idx, grid["execution"]["delist_haircut"])
            ics[n].append(g9(spearmanr(s[idx], y).statistic))
    return {"type": "context", "prereg_commit": prereg, "runner_commit": runner,
            "data_id": data_id, "fold": fold, "block": [a, b], "days": days,
            "btc_regime_trend": reg, "ridge": ridge, "rebalance_days": reb,
            "rank_ic_next7d": ics}


def run(cells: list[str] | None, folds: list[int]) -> None:
    grid = e1.load_grid()
    prereg = prereg_commit()
    runner = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", "experiments/edge")
    t0 = time.time()
    host, meta = e1.load_panel()
    P = e1.Panel(host, meta)
    data = D.to_device(host)
    print(f"panel {host['feat'].shape} loaded in {time.time() - t0:.0f}s", flush=True)
    ck = data_checksums(meta)
    print(f"data id {ck['data_id']}", flush=True)
    strats = e1.strategies(grid)
    cells_all = grid["stress"]
    cells_run = [c for c in cells_all if cells is None or c["id"] in cells]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    timing = []
    for fold in folds:
        tr = json.loads(D.SPLITS.read_text())["folds"][fold]["train"]
        ridge = e1.fit_ridge(P, tuple(tr), grid["ridge"]["penalty"],
                             grid["execution"]["delist_haircut"])
        print(f"fold {fold}: ridge {np.round(ridge['coef'], 5)} n_dates {ridge['n_dates']}",
              flush=True)
        rows.append(context_row(P, grid, fold, ridge, prereg, runner, ck["data_id"]))
        for cell in cells_run:
            base = {"type": "run", "prereg_commit": prereg, "runner_commit": runner,
                    "runner_dirty": bool(dirty), "data_id": ck["data_id"], "fold": fold,
                    "cell": cell["id"], "cell_changes": cell["changes"]}
            for attempt in (1, 2):
                t = time.time()
                try:
                    res = e1.run_block(P, data, grid, fold, cell, ridge, strats)
                    err = None
                    break
                except Exception:  # recorded; rerun identically once
                    err = traceback.format_exc()
                    print(err, flush=True)
            dt_s = time.time() - t
            timing.append({"fold": fold, "cell": cell["id"], "seconds": dt_s})
            print(f"  fold {fold} {cell['id']}: {dt_s:.0f}s", flush=True)
            for bi, s in enumerate(strats):
                row = dict(base, strategy=s.sid, kind=s.kind, matched_to=s.matched_to,
                           rule=s.rule, schedule=s.schedule, attempt=attempt)
                if err is not None:
                    row.update(status="failed", error=err, daily=None)
                    rows.append(row)
                    continue
                v0 = res["cfg"].initial_value
                ds = e1.daily_series(res, bi, v0)
                row.update(
                    status="ok", error=None, block=res["block"],
                    env_config=dataclasses.asdict(res["cfg"]),
                    uses_ridge=s.rule.get("score") == "ridge"
                    or s.rule.get("family") == "gemini_convex",
                    recon_max_abs_usdt=g9(ds["recon_max_abs"]),
                    terminal_residual_loss=g9(ds["terminal_residual_loss"]),
                    bankrupt=ds["bankrupt"],
                    daily={k: [g9(x) for x in ds[k]] for k in DAILY_KEYS},
                    decisions=res["decisions"][s.sid])
                rows.append(row)
    text = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n"
    raw = text.encode()
    path = OUT / "ledger.jsonl"
    if len(raw) > 5_000_000:
        with open(OUT / "ledger.jsonl.gz", "wb") as f, gzip.GzipFile(
                filename="ledger.jsonl", mode="wb", compresslevel=9, fileobj=f, mtime=0) as fh:
            fh.write(raw)
        if path.exists():
            path.unlink()
        path = OUT / "ledger.jsonl.gz"
    else:
        path.write_bytes(raw)
    (OUT / "run.json").write_text(json.dumps({
        "prereg_commit": prereg, "runner_commit": runner, "runner_dirty": bool(dirty),
        "data": ck, "n_rows": len(rows), "ledger": path.name,
        "ledger_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "uncompressed_bytes": len(raw), "timing": timing,
        "wall_seconds": time.time() - t0, "jax": jax.__version__,
        "device": str(jax.devices()[0])}, indent=1) + "\n")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB), {len(rows)} rows, "
          f"{time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(9)))
    a = ap.parse_args()
    run(a.cells, a.folds)


if __name__ == "__main__":
    main()
