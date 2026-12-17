"""Download Binance spot klines from data.binance.vision with checksums (resumable).

    uv run python fetch.py all            # symbols -> 1d ranking data -> universe -> 1h/5m -> manifest
    uv run python fetch.py symbols|ranking|select|bars|manifest

Data go to $HRL_DATA_DIR (default ~/.cache/hrl-paper/data), never into git. Only
experiments/data/manifest.json and experiments/data/universe.json are committed.

Each monthly zip is downloaded with its published .CHECKSUM, verified (SHA-256) before it is
moved into place, and skipped on re-runs when the file on disk still matches. No API key.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import common as C

NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
UA = {"User-Agent": "hrl-paper-data-fetch/1.0"}
MANIFEST = C.HERE / "manifest.json"


# --- HTTP -------------------------------------------------------------------------------------
def http_get(url: str, tries: int = 6) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(min(30, 2**k))
    raise RuntimeError(f"GET {url} failed after {tries} tries: {err}")


def s3_list(prefix: str, delimiter: str | None = None) -> tuple[list[str], list[str]]:
    """All keys and common prefixes under prefix (paginated S3 ListObjects v1)."""
    keys, prefixes, marker = [], [], ""
    while True:
        q = f"{C.LIST_URL}?prefix={urllib.parse.quote(prefix)}"
        if delimiter:
            q += f"&delimiter={delimiter}"
        if marker:
            q += f"&marker={urllib.parse.quote(marker)}"
        root = ET.fromstring(http_get(q))
        keys += [e.text for e in root.findall("s:Contents/s:Key", NS)]
        prefixes += [e.text for e in root.findall("s:CommonPrefixes/s:Prefix", NS)]
        if root.find("s:IsTruncated", NS).text != "true":
            return keys, prefixes
        nm = root.find("s:NextMarker", NS)
        marker = nm.text if nm is not None else keys[-1]


# --- Steps ------------------------------------------------------------------------------------
def step_symbols(ddir: Path) -> dict:
    _, prefixes = s3_list(C.KLINE_PREFIX + "/", delimiter="/")
    symbols = sorted(p.rstrip("/").split("/")[-1] for p in prefixes)
    usdt = [s for s in symbols if s.endswith(C.QUOTE)]
    bases = {s[: -len(C.QUOTE)] for s in usdt}
    cand, excluded = [], {}
    for s in usdt:
        keep, why = C.is_candidate(s, bases)
        if keep:
            cand.append(s)
        else:
            excluded[s] = why
    out = {"listed_symbols": len(symbols), "usdt_symbols": len(usdt),
           "candidates": cand, "excluded": excluded}
    C.write_json(ddir / "raw" / "symbols.json", out)
    print(f"symbols: {len(symbols)} listed, {len(usdt)} USDT, {len(cand)} candidates, "
          f"{len(excluded)} excluded")
    return out


def list_months(symbol: str, interval: str, first: str, last: str) -> list[str]:
    keys, _ = s3_list(f"{C.KLINE_PREFIX}/{symbol}/{interval}/")
    months = set()
    for k in keys:
        if k.endswith(".zip"):
            m = k.rsplit("-", 2)
            months.add(f"{m[-2]}-{m[-1][:2]}")
    return sorted(m for m in months if first <= m <= last)


def listing(ddir: Path, symbols: list[str], interval: str, first: str, last: str,
            workers: int) -> dict[str, list[str]]:
    """Months available per symbol, cached in raw/listing_<interval>.json."""
    cache = ddir / "raw" / f"listing_{interval}.json"
    old = json.loads(cache.read_text()) if cache.exists() else {}
    if old.get("range") != [first, last]:
        old = {}
    have = old.get("months", {})
    todo = [s for s in symbols if s not in have]
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(list_months, s, interval, first, last): s for s in todo}
        for f in as_completed(futs):
            have[futs[f]] = f.result()
    C.write_json(cache, {"range": [first, last], "months": dict(sorted(have.items()))})
    return {s: have[s] for s in symbols}


def download_one(ddir: Path, rel: str) -> tuple[str, str]:
    """Download rel (+ .CHECKSUM) unless already verified on disk. Returns (rel, status)."""
    dst = ddir / "raw" / rel
    ck = dst.with_name(dst.name + ".CHECKSUM")
    if dst.exists() and ck.exists():
        want, _ = C.parse_checksum(ck.read_text())
        if C.sha256_file(dst) == want:
            return rel, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    ck_text = http_get(f"{C.BASE_URL}/{urllib.parse.quote(rel)}.CHECKSUM").decode()
    want, name = C.parse_checksum(ck_text)
    if name != dst.name:
        raise RuntimeError(f"{rel}: CHECKSUM names {name}")
    for _ in range(3):
        body = http_get(f"{C.BASE_URL}/{urllib.parse.quote(rel)}")
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(body)
        if C.sha256_file(tmp) == want:
            tmp.replace(dst)
            ck.write_text(ck_text)
            return rel, "downloaded"
        tmp.unlink()
    raise RuntimeError(f"{rel}: checksum mismatch after 3 attempts")


def download_all(ddir: Path, months: dict[str, list[str]], interval: str, workers: int) -> None:
    rels = [C.kline_path(s, interval, m) for s, ms in months.items() for m in ms]
    counts: dict[str, int] = {}
    failed = []
    t = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(download_one, ddir, r) for r in rels]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                _, st = f.result()
                counts[st] = counts.get(st, 0) + 1
            except Exception as e:  # keep going; reported and fatal at the end
                failed.append(str(e))
            if i % 2000 == 0:
                print(f"  {interval}: {i}/{len(rels)} ({time.time() - t:.0f}s)", flush=True)
    print(f"{interval}: {len(rels)} files {counts}; failed {len(failed)}")
    if failed:
        print("\n".join(failed[:20]), file=sys.stderr)
        raise SystemExit(f"{len(failed)} downloads failed; re-run to resume")


def step_ranking(ddir: Path, last: str, workers: int) -> None:
    cand = json.loads((ddir / "raw" / "symbols.json").read_text())["candidates"]
    months = listing(ddir, cand, "1d", C.START_MONTH, last, workers)
    download_all(ddir, months, "1d", workers)


def step_select(ddir: Path, last: str) -> dict:
    import universe

    return universe.select(ddir, last)


def step_bars(ddir: Path, last: str, workers: int) -> None:
    uni = json.loads((C.HERE / "universe.json").read_text())
    symbols = [p["symbol"] for p in uni["panel"]]
    for interval in ("1h", "5m"):
        months = listing(ddir, symbols, interval, C.START_MONTH, last, workers)
        download_all(ddir, months, interval, workers)


# --- Manifest ---------------------------------------------------------------------------------
def file_stats(path: Path, interval: str, month: str) -> dict:
    arr = C.read_kline_zip(path)
    step = C.INTERVAL_MS[interval]
    ot = arr[:, 0].astype(np.int64)
    lo, hi = C.month_start_ms(month), C.month_start_ms(C.next_month(month))
    uniq = np.unique(ot)
    in_month = uniq[(uniq >= lo) & (uniq < hi)]
    aligned = in_month[(in_month - C.T0_MS) % step == 0]
    gaps = []
    if aligned.size:
        d = np.diff(aligned) // step - 1
        for i in np.nonzero(d > 0)[0]:
            gaps.append([iso(aligned[i] + step), int(d[i])])
    # Order: STAT_COLUMNS
    return [
        int(arr.shape[0]),
        iso(int(ot.min())) if ot.size else None,
        iso(int(ot.max())) if ot.size else None,
        int(sum(g[1] for g in gaps)),
        int(ot.size - uniq.size),
        int(uniq.size - aligned.size),
        int((arr[:, 8] == 0).sum()) if arr.size else 0,
        sorted(gaps, key=lambda g: -g[1])[:3],
    ]


STAT_COLUMNS = ["rows", "first_open", "last_open", "missing_inside", "duplicates",
                "outside_month_or_misaligned", "zero_trade_bars", "largest_gaps[start,bars]"]


def iso(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M", time.gmtime(ms / 1000))


def step_manifest(ddir: Path, workers: int) -> None:
    sym = json.loads((ddir / "raw" / "symbols.json").read_text())
    uni = json.loads((C.HERE / "universe.json").read_text())
    entries: dict[str, list] = {}
    totals: dict[str, dict] = {}
    for interval in ("1d", "1h", "5m"):
        cache = json.loads((ddir / "raw" / f"listing_{interval}.json").read_text())
        jobs = [(s, m) for s, ms in cache["months"].items() for m in ms]

        def one(job):
            s, m = job
            p = ddir / "raw" / C.kline_path(s, interval, m)
            want, _ = C.parse_checksum(p.with_name(p.name + ".CHECKSUM").read_text())
            got = C.sha256_file(p)
            if got != want:
                raise RuntimeError(f"{p}: sha256 {got} != published {want}")
            return [s, m, got, p.stat().st_size, *file_stats(p, interval, m)]

        with ThreadPoolExecutor(workers) as ex:
            rows = sorted(ex.map(one, jobs))
        entries[interval] = rows
        totals[interval] = {
            "files": len(rows), "symbols": len({r[0] for r in rows}),
            "bytes": int(sum(r[3] for r in rows)), "rows": int(sum(r[4] for r in rows)),
            "missing_inside": int(sum(r[7] for r in rows)),
            "duplicates": int(sum(r[8] for r in rows)),
            "outside_month_or_misaligned": int(sum(r[9] for r in rows)),
            "zero_trade_bars": int(sum(r[10] for r in rows)),
        }
        print(f"manifest {interval}: {totals[interval]}")
    head = {
        "source": C.BASE_URL + "/" + C.KLINE_PREFIX,
        "period": [C.START_MONTH, uni["last_month"]],
        "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "symbols_listed_on_source": sym["listed_symbols"],
        "usdt_symbols": sym["usdt_symbols"],
        "candidates": len(sym["candidates"]),
        "excluded": sym["excluded"],
        "checksum": "sha256 of each zip, equal to the published <file>.CHECKSUM",
        "timestamps": "UTC bar open times, minute precision; source files from 2025 store "
                      "microseconds, earlier ones milliseconds",
        "file_columns": ["symbol", "month", "sha256", "bytes"] + STAT_COLUMNS,
        "totals": totals,
    }
    # One file per line keeps the committed JSON diffable.
    parts = ["{"]
    for k, v in head.items():
        parts.append(f" {json.dumps(k)}: {json.dumps(v, sort_keys=True)},")
    parts.append(' "files": {')
    for j, (interval, rows) in enumerate(entries.items()):
        parts.append(f"  {json.dumps(interval)}: [")
        parts.append(",\n".join("   " + json.dumps(r, separators=(",", ":")) for r in rows))
        parts.append("  ]" + ("," if j < len(entries) - 1 else ""))
    parts.append(" }")
    parts.append("}")
    MANIFEST.write_text("\n".join(parts) + "\n")
    json.loads(MANIFEST.read_text())  # must stay valid JSON
    print(f"wrote {MANIFEST} ({MANIFEST.stat().st_size / 1e6:.1f} MB)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["all", "symbols", "ranking", "select", "bars", "manifest"])
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--last-month", default=None, help="default: latest complete UTC month")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(argv)
    ddir = a.data_dir or C.data_dir()
    last = a.last_month or C.latest_complete_month()
    C.assert_before_final_test(last)
    ddir.mkdir(parents=True, exist_ok=True)
    print(f"data dir {ddir}; months {C.START_MONTH}..{last}")
    steps = ["symbols", "ranking", "select", "bars", "manifest"] if a.step == "all" else [a.step]
    for s in steps:
        if s == "symbols":
            step_symbols(ddir)
        elif s == "ranking":
            step_ranking(ddir, last, a.workers)
        elif s == "select":
            step_select(ddir, last)
        elif s == "bars":
            step_bars(ddir, last, a.workers)
        elif s == "manifest":
            step_manifest(ddir, a.workers)


if __name__ == "__main__":
    main()
