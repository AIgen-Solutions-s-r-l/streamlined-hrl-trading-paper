"""Download Binance USDⓈ-M perpetual futures data from data.binance.vision (checksummed, resumable).

    uv run python fetch_perp.py all        # symbols -> select -> bars -> metrics -> manifest
    uv run python fetch_perp.py symbols|select|bars|metrics|manifest

Same conventions as fetch.py: data go to $HRL_DATA_DIR/raw (outside git), every zip is checked
against its published .CHECKSUM (SHA-256) before it is moved into place and skipped on re-runs
when it still matches; months from 2027-01 are refused (frozen final test). Committed:
experiments/data/manifest_perp.json.

Which contracts: every USDT perpetual on the source whose name matches a pair of the spot panel
(universe.json) by perp.candidates (same base, a 1000/10000/1000000/1M multiple, or an alias).
Whether a candidate *is* the spot pair's perpetual is decided in build_perp.py by prices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import common as C
import fetch
import perp as P

MANIFEST = C.HERE / "manifest_perp.json"


def raw(ddir: Path) -> Path:
    return ddir / "raw" / "perp"


def step_symbols(ddir: Path) -> dict:
    _, prefixes = fetch.s3_list(f"{P.UM}/monthly/klines/", delimiter="/")
    listed = sorted(p.rstrip("/").split("/")[-1] for p in prefixes)
    perps = [s for s in listed if P.is_perpetual(s)]
    out = {"listed_symbols": len(listed), "usdt_perpetuals": perps}
    C.write_json(raw(ddir) / "symbols.json", out)
    print(f"symbols: {len(listed)} listed on the USDⓈ-M archive, {len(perps)} USDT perpetuals")
    return out


def step_select(ddir: Path) -> dict:
    perps = set(json.loads((raw(ddir) / "symbols.json").read_text())["usdt_perpetuals"])
    uni = json.loads((C.HERE / "universe.json").read_text())
    cand = {p["symbol"]: P.candidates(p["symbol"], perps) for p in uni["panel"]}
    fetch_syms = sorted({s for c in cand.values() for s, _ in c})
    out = {"candidates": {k: v for k, v in cand.items() if v},
           "no_candidate": sorted(k for k, v in cand.items() if not v),
           "fetch": fetch_syms}
    C.write_json(raw(ddir) / "candidates.json", out)
    print(f"select: {len(out['candidates'])} of {len(cand)} panel pairs have a candidate "
          f"perpetual; {len(fetch_syms)} contracts to fetch")
    return out


def _months_of(keys: list[str]) -> list[str]:
    out = set()
    for k in keys:
        if k.endswith(".zip"):
            m = k[:-4].rsplit("-", 2)
            out.add(f"{m[-2]}-{m[-1]}")
    return sorted(out)


def listing(ddir: Path, dataset: str, symbols: list[str], first: str, last: str,
            workers: int) -> dict[str, list[str]]:
    """Months (or days for metrics) available per symbol, cached in raw/perp/listing_<ds>.json."""
    cache = raw(ddir) / f"listing_{dataset}.json"
    old = json.loads(cache.read_text()) if cache.exists() else {}
    if old.get("range") != [first, last]:
        old = {}
    have = old.get("months", {})
    todo = [s for s in symbols if s not in have]

    def one(s):
        if dataset == P.METRICS:
            keys, _ = fetch.s3_list(f"{P.UM}/daily/{P.METRICS}/{s}/")
            days = sorted({k[:-4].split("-metrics-")[1] for k in keys if k.endswith(".zip")})
            return [d for d in days if first <= d[:7] <= last]
        keys, _ = fetch.s3_list(P.monthly_prefix(dataset, s))
        return [m for m in _months_of(keys) if first <= m <= last]

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, s): s for s in todo}
        for f in as_completed(futs):
            have[futs[f]] = f.result()
    C.write_json(cache, {"range": [first, last], "months": dict(sorted(have.items()))})
    return {s: have[s] for s in symbols}


def rel_path(dataset: str, symbol: str, period: str) -> str:
    if dataset == P.METRICS:
        return P.metrics_path(symbol, period)
    return P.monthly_path(dataset, symbol, period)


def download(ddir: Path, dataset: str, months: dict[str, list[str]], workers: int) -> None:
    rels = [rel_path(dataset, s, m) for s, ms in months.items() for m in ms]
    counts: dict[str, int] = {}
    failed = []
    t = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_download, ddir, r) for r in rels]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                st = f.result()
                counts[st] = counts.get(st, 0) + 1
            except Exception as e:  # reported and fatal at the end; re-run resumes
                failed.append(str(e))
            if i % 5000 == 0:
                print(f"  {dataset}: {i}/{len(rels)} ({time.time() - t:.0f}s)", flush=True)
    print(f"{dataset}: {len(rels)} files {counts}; failed {len(failed)} ({time.time() - t:.0f}s)")
    if failed:
        print("\n".join(failed[:20]))
        raise SystemExit(f"{len(failed)} downloads failed; re-run to resume")


def _download(ddir: Path, rel: str) -> str:
    # fetch.download_one stores under <ddir>/raw/<rel>; rel starts with data/futures/um/...
    return fetch.download_one(ddir, rel)[1]


def local(ddir: Path, rel: str) -> Path:
    return ddir / "raw" / rel


def step_bars(ddir: Path, last: str, workers: int) -> None:
    syms = json.loads((raw(ddir) / "candidates.json").read_text())["fetch"]
    for ds in P.DATASETS:
        months = listing(ddir, ds, syms, P.START_MONTH, last, workers)
        download(ddir, ds, months, workers)


def step_metrics(ddir: Path, last: str, workers: int) -> None:
    syms = json.loads((raw(ddir) / "candidates.json").read_text())["fetch"]
    days = listing(ddir, P.METRICS, syms, P.START_MONTH, last, workers)
    download(ddir, P.METRICS, days, workers)


# --- Manifest ---------------------------------------------------------------------------------
KLINE_STATS = fetch.STAT_COLUMNS
FUNDING_STATS = ["rows", "first", "last", "intervals_h", "max_offset_ms", "duplicates"]
METRICS_STATS = ["days", "rows", "first", "last", "digest_sha256"]


def _verify(p: Path) -> str:
    want, _ = C.parse_checksum(p.with_name(p.name + ".CHECKSUM").read_text())
    got = C.sha256_file(p)
    if got != want:
        raise RuntimeError(f"{p}: sha256 {got} != published {want}")
    return got


def funding_stats(p: Path) -> list:
    a = P.read_funding_zip(p)
    t = a[:, 0].astype(np.int64)
    h = C.INTERVAL_MS["1h"]
    off = np.abs(t - ((t + h // 2) // h) * h) if t.size else np.zeros(0, np.int64)
    iv = sorted({int(x) for x in a[:, 1] if np.isfinite(x)})
    return [int(t.size), fetch.iso(int(t.min())) if t.size else None,
            fetch.iso(int(t.max())) if t.size else None, iv,
            int(off.max()) if off.size else 0, int(t.size - np.unique(t).size)]


def metrics_digest(ddir: Path, symbol: str, days: list[str]) -> list:
    """One entry per (symbol, month): days, rows, first/last snapshot, and the SHA-256 of the
    lines '<day> <sha256>' of its daily files (each verified against its published checksum)."""
    lines, rows, first, last = [], 0, None, None
    for d in days:
        p = local(ddir, P.metrics_path(symbol, d))
        lines.append(f"{d} {_verify(p)}")
        a = P.read_metrics_zip(p)
        rows += a.shape[0]
        if a.shape[0]:
            lo, hi = int(a[:, 0].min()), int(a[:, 0].max())
            first = lo if first is None else min(first, lo)
            last = hi if last is None else max(last, hi)
    dig = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return [len(days), rows, fetch.iso(first) if first is not None else None,
            fetch.iso(last) if last is not None else None, dig]


def _metrics_job(args) -> list:
    ddir, s, m, days = args
    return [s, m, *metrics_digest(ddir, s, days)]


def step_manifest(ddir: Path, last: str, workers: int) -> None:
    sym = json.loads((raw(ddir) / "symbols.json").read_text())
    cand = json.loads((raw(ddir) / "candidates.json").read_text())
    entries: dict[str, list] = {}
    totals: dict[str, dict] = {}
    for ds in list(P.DATASETS) + [P.METRICS]:
        lst = json.loads((raw(ddir) / f"listing_{ds}.json").read_text())["months"]
        if ds == P.METRICS:
            jobs = []
            for s, days in lst.items():
                by_m: dict[str, list[str]] = {}
                for d in days:
                    by_m.setdefault(d[:7], []).append(d)
                jobs += [(s, m, ds_) for m, ds_ in sorted(by_m.items())]

            def one(job):
                s, m, days = job
                return [s, m, *metrics_digest(ddir, s, days)]
        else:
            jobs = [(s, m) for s, ms in lst.items() for m in ms]
            interval = P.DATASETS[ds][1]

            def one(job, ds=ds, interval=interval):
                s, m = job
                p = local(ddir, P.monthly_path(ds, s, m))
                got = _verify(p)
                st = funding_stats(p) if ds == "funding" else fetch.file_stats(p, interval, m)
                return [s, m, got, p.stat().st_size, *st]

        if ds == P.METRICS:  # CPU-bound parsing: processes, not threads
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers) as ex:
                rows = sorted(ex.map(_metrics_job, [(ddir, *j) for j in jobs], chunksize=64))
        else:
            with ThreadPoolExecutor(workers) as ex:
                rows = sorted(ex.map(one, jobs))
        entries[ds] = rows
        if ds == P.METRICS:
            totals[ds] = {"symbol_months": len(rows), "symbols": len({r[0] for r in rows}),
                          "files": int(sum(r[2] for r in rows)),
                          "rows": int(sum(r[3] for r in rows))}
        else:
            totals[ds] = {"files": len(rows), "symbols": len({r[0] for r in rows}),
                          "bytes": int(sum(r[3] for r in rows)),
                          "rows": int(sum(r[4] for r in rows))}
        print(f"manifest {ds}: {totals[ds]}")
    head = {
        "source": f"{C.BASE_URL}/{P.UM}",
        "period_requested": [P.START_MONTH, last],
        "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "usdt_perpetuals_on_source": len(sym["usdt_perpetuals"]),
        "panel_pairs_with_candidate": len(cand["candidates"]),
        "panel_pairs_without_candidate": cand["no_candidate"],
        "candidates": cand["candidates"],
        "checksum": "sha256 of each zip, equal to the published <file>.CHECKSUM; metrics: per "
                    "(symbol, month) the sha256 of the lines '<day> <sha256 of the daily zip>'",
        "file_columns": {
            "klines_1h|klines_5m|mark_1h|premium_1h": ["symbol", "month", "sha256", "bytes"]
            + KLINE_STATS,
            "funding": ["symbol", "month", "sha256", "bytes"] + FUNDING_STATS,
            "metrics": ["symbol", "month"] + METRICS_STATS},
        "totals": totals,
    }
    parts = ["{"]
    for k, v in head.items():
        parts.append(f" {json.dumps(k)}: {json.dumps(v, sort_keys=True)},")
    parts.append(' "files": {')
    for j, (ds, rows) in enumerate(entries.items()):
        parts.append(f"  {json.dumps(ds)}: [")
        parts.append(",\n".join("   " + json.dumps(r, separators=(",", ":")) for r in rows))
        parts.append("  ]" + ("," if j < len(entries) - 1 else ""))
    parts.append(" }")
    parts.append("}")
    MANIFEST.write_text("\n".join(parts) + "\n")
    json.loads(MANIFEST.read_text())
    print(f"wrote {MANIFEST} ({MANIFEST.stat().st_size / 1e6:.1f} MB)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["all", "symbols", "select", "bars", "metrics", "manifest"])
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--last-month", default=None, help="default: latest complete UTC month")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(argv)
    ddir = a.data_dir or C.data_dir()
    last = a.last_month or C.latest_complete_month()
    C.assert_before_final_test(last)
    raw(ddir).mkdir(parents=True, exist_ok=True)
    print(f"data dir {ddir}; months {P.START_MONTH}..{last}")
    steps = ["symbols", "select", "bars", "metrics", "manifest"] if a.step == "all" else [a.step]
    for s in steps:
        if s == "symbols":
            step_symbols(ddir)
        elif s == "select":
            step_select(ddir)
        elif s == "bars":
            step_bars(ddir, last, a.workers)
        elif s == "metrics":
            step_metrics(ddir, last, a.workers)
        elif s == "manifest":
            step_manifest(ddir, last, a.workers)


if __name__ == "__main__":
    main()
