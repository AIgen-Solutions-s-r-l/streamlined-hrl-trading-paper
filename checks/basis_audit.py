"""Data audit of hypothesis 1, BTC inverse quarterly basis (docs/basis-audit-protocol.md; issue #8).

No strategy return, P&L or Sharpe ratio is computed: only quoted basis levels at the entry points
of the proposed rule, contract facts, liquidity, and arithmetic on those quotes. K stays 17.

    cd experiments/data && uv run python -I ../../checks/basis_audit.py fetch    # archive -> manifest
    cd experiments/data && uv run python -I ../../checks/basis_audit.py report   # -> checks/basis_audit.out

fetch: lists what data.binance.vision holds for the BTCUSD COIN-M quarterlies (every dataset, only
       keys dated before 2026-07), downloads the files the audit reads into
       $HRL_DATA_DIR/raw/basis_audit (outside git), each checked against its published .CHECKSUM
       (SHA-256), and writes checks/basis_audit_manifest.json. No file of 2026-07 or later is
       requested: the month is checked before every request.
report: re-verifies every file against the manifest, then measures the protocol's quantities.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import statistics
import sys
import urllib.parse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments" / "data")]

import common as C  # noqa: E402
import fetch as FE  # noqa: E402
import riskfree as R  # noqa: E402

UTC = dt.timezone.utc
CM = "data/futures/cm"
SPOT = "data/spot/monthly/klines"
LAST_MONTH = "2026-06"            # nothing of 2026-07 or later is requested or read
END = dt.datetime(2026, 7, 1, tzinfo=UTC)
FIRST_MONTH = "2021-12"
CONTRACT = re.compile(r"^BTCUSD_(\d{6})$")
CONTRACT_USD = 100.0              # BTCUSD COIN-M contract size (Binance contract specifications)
OUT = Path(__file__).with_suffix(".out")
MANIFEST = Path(__file__).with_name("basis_audit_manifest.json")

# Protocol constants (docs/basis-audit-protocol.md, sections 4-7). Not to be changed.
FALSIFIER = 0.0828
FLOOR = 0.020
LONG_FRAC = 0.90
COST_RT = 0.0038                  # 2 x (10 + 2 + 5 + 2) bp per paired round trip, on notional
FLAT_COST_NAV = 0.0137            # review: 4 x 2 x 19 bp = 1.52% on notional, x 0.90 on NAV
NAV = 1_000_000.0
PARTICIPATION = 0.01
WINDOW_H = 4
RECENT = ("2025H1", "2025H2", "2026H1")

HOUR = dt.timedelta(hours=1)


def raw_dir() -> Path:
    return C.data_dir() / "raw" / "basis_audit"


def month_of(rel: str) -> str:
    m = re.search(r"-(\d{4})-(\d{2})(?:-(\d{2}))?\.zip$", rel)
    if not m:
        raise ValueError(rel)
    return f"{m.group(1)}-{m.group(2)}"


def guard(rel: str) -> None:
    if month_of(rel) > LAST_MONTH:
        raise SystemExit(f"refusing {rel}: on or after 2026-07")


def expiry_from_symbol(sym: str) -> dt.datetime:
    d = dt.datetime.strptime(CONTRACT.match(sym).group(1), "%y%m%d")
    return d.replace(hour=8, tzinfo=UTC)


def last_friday_0800(year: int, month: int) -> dt.datetime:
    d = (dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1))
    while d.weekday() != 4:
        d -= dt.timedelta(days=1)
    return dt.datetime(d.year, d.month, d.day, 8, tzinfo=UTC)


def blocks() -> list[tuple[str, dt.datetime, dt.datetime]]:
    sp = json.loads((ROOT / "experiments" / "data" / "splits.json").read_text())
    out = []
    for f in sp["folds"]:
        s, e = (dt.datetime.fromisoformat(x).replace(tzinfo=UTC) for x in f["test"])
        out.append((f"{s.year}H{1 if s.month == 1 else 2}", s, e))
    return out


def ms(t: dt.datetime) -> int:
    return int(t.timestamp() * 1000)


def from_ms(x: float) -> dt.datetime:
    return dt.datetime.fromtimestamp(int(x) / 1000, tz=UTC)


# --- fetch -------------------------------------------------------------------------------------
def list_keys(prefix: str) -> list[str]:
    keys, _ = FE.s3_list(prefix)
    return sorted(k for k in keys if k.endswith(".zip") and month_of(k) <= LAST_MONTH)


def coverage(keys: list[str]) -> dict:
    if not keys:
        return {"files": 0}
    dates = sorted(re.search(r"(\d{4}-\d{2}(?:-\d{2})?)\.zip$", k).group(1) for k in keys)
    return {"files": len(keys), "first": dates[0], "last": dates[-1]}


def download(rel: str) -> dict:
    guard(rel)
    dst = raw_dir() / rel
    ck = dst.with_name(dst.name + ".CHECKSUM")
    if dst.exists() and ck.exists():
        want, _ = C.parse_checksum(ck.read_text())
        if C.sha256_file(dst) == want:
            return {"sha256_published": want, "sha256": want, "bytes": dst.stat().st_size,
                    "status": "cached"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    ck_text = FE.http_get(f"{C.BASE_URL}/{urllib.parse.quote(rel)}.CHECKSUM").decode()
    want, name = C.parse_checksum(ck_text)
    if name != dst.name:
        raise SystemExit(f"{rel}: CHECKSUM names {name}")
    body = FE.http_get(f"{C.BASE_URL}/{urllib.parse.quote(rel)}")
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(body)
    got = C.sha256_file(tmp)
    if got != want:
        tmp.unlink()
        raise SystemExit(f"{rel}: sha256 {got} != published {want}")
    tmp.replace(dst)
    ck.write_text(ck_text)
    return {"sha256_published": want, "sha256": got, "bytes": dst.stat().st_size,
            "status": "downloaded"}


def entry_schedule(expiries: dict[str, dt.datetime]):
    """[(block, entry time, contract, expiry, stub)] from contract expiries alone (no prices)."""
    out = []
    exp = sorted(expiries.items(), key=lambda kv: kv[1])
    for name, s, e in blocks():
        times = [s] + [x for _, x in exp if s <= x < e]
        for t in times:
            sym, x = min(((k, v) for k, v in exp if v > t), key=lambda kv: kv[1])
            out.append((name, t, sym, x, x > e, e))
    return out


def cmd_fetch() -> None:
    accessed = dt.datetime.now(UTC).isoformat(timespec="seconds")
    _, prefixes = FE.s3_list(f"{CM}/monthly/klines/", delimiter="/")
    syms = sorted(p.rstrip("/").split("/")[-1] for p in prefixes)
    quarterlies = sorted((s for s in syms if CONTRACT.match(s)), key=expiry_from_symbol)
    # Contracts that can be the nearest quarterly at some entry of 2022-01 .. 2026-06 (names only).
    names = {s: expiry_from_symbol(s) for s in quarterlies
             if expiry_from_symbol(s) > dt.datetime(2022, 1, 1, tzinfo=UTC)}
    sched = entry_schedule(names)
    used = sorted({r[2] for r in sched}, key=expiry_from_symbol)

    # What the archive holds per dataset (keys before 2026-07 only).
    datasets_m = ["klines/{s}/1h", "markPriceKlines/{s}/1h", "premiumIndexKlines/{s}/1h",
                  "trades/{s}", "aggTrades/{s}", "bookTicker/{s}"]
    datasets_d = ["klines/{s}/1h", "bookDepth/{s}", "bookTicker/{s}", "metrics/{s}",
                  "liquidationSnapshot/{s}", "trades/{s}"]
    listing: dict = {"contracts_on_archive": quarterlies, "contracts_used": used, "monthly": {},
                     "daily": {}}
    for s in used:
        listing["monthly"][s] = {d.split("/")[0]: coverage(list_keys(f"{CM}/monthly/{d.format(s=s)}/"))
                                 for d in datasets_m}
        listing["daily"][s] = {d.split("/")[0]: coverage(list_keys(f"{CM}/daily/{d.format(s=s)}/"))
                               for d in datasets_d}
    listing["index_monthly_BTCUSD"] = coverage(list_keys(f"{CM}/monthly/indexPriceKlines/BTCUSD/1h/"))
    listing["fundingRate_monthly_BTCUSD_PERP"] = coverage(
        list_keys(f"{CM}/monthly/fundingRate/BTCUSD_PERP/"))
    for top in ("monthly", "daily"):
        _, p = FE.s3_list(f"{CM}/{top}/", delimiter="/")
        listing[f"cm_{top}_datasets"] = sorted(x.rstrip("/").split("/")[-1] for x in p)

    # Files read by the audit.
    want: list[str] = []
    kl = {s: list_keys(f"{CM}/monthly/klines/{s}/1h/") for s in used}
    for s in used:   # every month of every used contract: listing, expiry, entry and exit windows
        want += kl[s]
    win_months = set()
    for _, t, s, _, _, e in sched:
        win_months.add((s, t.strftime("%Y-%m")))
        win_months.add((s, (t + (WINDOW_H - 1) * HOUR).strftime("%Y-%m")))
    for name, s0, e in blocks():   # block-end exit window: the contract held at e
        held = [r for r in sched if r[0] == name][-1][2]
        win_months.add((held, (e - HOUR).strftime("%Y-%m")))
    for s, m in sorted(win_months):
        want.append(f"{CM}/monthly/markPriceKlines/{s}/1h/{s}-1h-{m}.zip")
    for m in C.month_range(FIRST_MONTH, LAST_MONTH):
        want.append(f"{CM}/monthly/indexPriceKlines/BTCUSD/1h/BTCUSD-1h-{m}.zip")
    for m in sorted({m for _, m in win_months}):
        want.append(f"{SPOT}/BTCUSDT/1h/BTCUSDT-1h-{m}.zip")
    for s in used:   # tick data of each last trading day before 2026-07 (amendment A1)
        d = expiry_from_symbol(s)
        if d < END:
            want.append(f"{CM}/daily/aggTrades/{s}/{s}-aggTrades-{d:%Y-%m-%d}.zip")
    want = sorted(set(want))
    files = {}
    for rel in want:
        guard(rel)
        files[rel] = {"url": f"{C.BASE_URL}/{rel}", **download(rel)}
        print(f"{files[rel]['status']:10s} {rel}")
    for v in files.values():
        v.pop("status")
    C.write_json(MANIFEST, {
        "purpose": "docs/basis-audit-protocol.md: files read by checks/basis_audit.py",
        "source": C.BASE_URL, "accessed_utc": accessed,
        "rule": "no key dated 2026-07 or later is requested; listings are filtered to keys before 2026-07",
        "checksum": "sha256_published = the archive's .CHECKSUM; sha256 = our download (must be equal)",
        "listing": listing, "files": files})
    print(f"{len(files)} files, manifest {MANIFEST.name}")


# --- report ------------------------------------------------------------------------------------
LINES: list[str] = []


def emit(s: str = "") -> None:
    print(s)
    LINES.append(s)


def load_rows(rels: list[str]) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for rel in rels:
        guard(rel)
        for row in C.read_kline_zip(raw_dir() / rel):
            out[int(row[0])] = [float(x) for x in row]
    return out


def pct(x: float, nd: int = 2) -> str:
    return f"{100 * x:.{nd}f}%"


def wmean(rows, key, w="h") -> float:
    return sum(r[key] * r[w] for r in rows) / sum(r[w] for r in rows)


def read_aggtrades(rel: str) -> list[tuple[int, float, float]]:
    """(transact time ms, price, quantity in contracts) of a daily aggTrades zip."""
    guard(rel)
    with zipfile.ZipFile(raw_dir() / rel) as z:
        text = z.read(z.namelist()[0]).decode()
    out = []
    for ln in text.splitlines():
        if not ln[:1].isdigit():
            continue
        f = ln.split(",")
        t = int(f[5])
        out.append((t // 1000 if t > 10**15 else t, float(f[1]), float(f[2])))
    return sorted(out)


def expiries(trades, files) -> tuple[dict, dict, list[str], bool]:
    """Both readings of the expiry (protocol s.2 and amendment A1), the A1 evidence lines, and
    whether every completed contract's expiry is established by the A1 reading."""
    first_run, a1, lines, ok = {}, {}, [], True
    for s, rows in trades.items():
        ot = sorted(rows)
        sym = expiry_from_symbol(s)
        # First run (2109916), as run: end of the last bar, unless it lies past 2026-06 or more
        # than a day after the symbol date, then the symbol date at 08:00.
        last_end = from_ms(rows[ot[-1]][6] + 1)
        first_run[s] = last_end if (last_end <= END - HOUR and last_end < sym + dt.timedelta(days=1)) else sym
        if sym >= END:   # trades past 2026-06: last day not requested
            a1[s] = sym
            ok = False   # strict reading of protocol s.7 D: this expiry is not from archive data
            lines.append(f"   {s:14s}  last trading day after 2026-06 (not requested): symbol date "
                         f"08:00, NOT established from archive data")
            continue
        traded = [o for o in ot if rows[o][8] > 0]
        last_day = from_ms(traded[-1]).date()
        x = dt.datetime(last_day.year, last_day.month, last_day.day, 8, tzinfo=UTC)
        ticks = read_aggtrades(next(f for f in files if f"/aggTrades/{s}/" in f))
        before = [t for t in ticks if t[0] < ms(x)]
        after = [t for t in ticks if t[0] >= ms(x)]
        gap = (ms(x) - before[-1][0]) / 1000 if before else float("inf")
        n_last_h = sum(1 for t in before if t[0] >= ms(x - HOUR))
        good = last_day == sym.date() and gap < 600 and n_last_h >= 50
        ok &= good
        a1[s] = x
        aft = (f"{len(after)} prints at/after 08:00, {sum(t[2] for t in after):.0f} contracts, "
               f"last {from_ms(after[-1][0]):%H:%M:%S}") if after else "no print at/after 08:00"
        lines.append(f"   {s:14s}  {x:%Y-%m-%d %H:%M}  last pre-08:00 trade {gap:6.1f} s before, "
                     f"{n_last_h:5d} aggTrades in 07:00-08:00; {aft}  {'ok' if good else 'NOT ESTABLISHED'}")
        padded = sum(1 for o in ot if o > traded[-1])
        lines[-1] += f"; {padded} zero-trade bars after the last traded bar"
    return first_run, a1, lines, ok


def compute(expiry, trades, index, mark, spot, rates, facts_ok) -> dict:
    sched = entry_schedule(expiry)
    rows = []
    for blk, t, s, x, stub, e in sched:
        hb, hm, hs, fi, vol_f, vol_s, traded, idx_ok = [], [], [], [], 0.0, 0.0, 0, True
        for k in range(WINDOW_H):
            o = ms(t + k * HOUR)
            tau = (x - (t + (k + 1) * HOUR)).total_seconds() / 86400
            tr, ix, mk, sp = trades[s].get(o), index.get(o), mark[s].get(o), spot.get(o)
            vol_f += tr[5] * CONTRACT_USD if tr is not None else 0.0
            vol_s += sp[7] if sp is not None else 0.0
            if ix is None:
                idx_ok = False
                continue
            if tr is not None and tr[8] > 0:
                traded += 1
                hb.append((tr[4] / ix[4] - 1) * 365 / tau)
                fi.append(tr[4] / ix[4])
                if sp is not None:
                    hs.append((tr[4] / sp[4] - 1) * 365 / tau)
            if mk is not None:
                hm.append((mk[4] / ix[4] - 1) * 365 / tau)
        ok = idx_ok and traded >= 3
        h = (min(x, e) - t).total_seconds() / 86400
        tau0 = (x - t).total_seconds() / 86400
        r, rdate = R.rate_known(t.date(), rates)
        row = {"block": blk, "t": t, "sym": s, "x": x, "stub": stub, "h": h, "tau": tau0, "ok": ok,
               "traded": traded, "vol_f": vol_f, "vol_s": vol_s, "rf": r / 100, "rdate": rdate,
               "need_f": LONG_FRAC * NAV / PARTICIPATION}
        if ok:
            b = sum(hb) / len(hb)
            row.update(b=b, bm=sum(hm) / len(hm) if hm else float("nan"),
                       bs=sum(hs) / len(hs) if hs else float("nan"),
                       need_f=LONG_FRAC * NAV * (sum(fi) / len(fi)) / PARTICIPATION,
                       e=LONG_FRAC * (b - COST_RT * 365 / h) - r / 100,
                       e_flat=LONG_FRAC * b - FLAT_COST_NAV - r / 100, locked=b * tau0 / 365)
        rows.append(row)

    windows = [{"label": f"entry {r['t']:%Y-%m-%d %H:%M}", "block": r["block"], "sym": r["sym"],
                "vol_f": r["vol_f"], "need_f": r["need_f"], "vol_s": r["vol_s"]} for r in rows]
    for blk, _, e in blocks():   # block-end exit window, contract held at e
        held = [r for r in rows if r["block"] == blk][-1]["sym"]
        vf = sum(trades[held][ms(e - k * HOUR)][5] * CONTRACT_USD
                 for k in range(1, WINDOW_H + 1) if ms(e - k * HOUR) in trades[held])
        vs = sum(spot[ms(e - k * HOUR)][7] for k in range(1, WINDOW_H + 1) if ms(e - k * HOUR) in spot)
        fi = [trades[held][o][4] / index[o][4] for o in (ms(e - k * HOUR) for k in range(1, WINDOW_H + 1))
              if o in trades[held] and o in index and trades[held][o][8] > 0]
        f_over_i = sum(fi) / len(fi) if fi else 1.0
        windows.append({"label": f"exit  {blk} end", "block": blk, "sym": held, "vol_f": vf,
                        "need_f": LONG_FRAC * NAV * f_over_i / PARTICIPATION, "vol_s": vs})
    for w in windows:
        w["need_s"] = LONG_FRAC * NAV / PARTICIPATION
        w["rf_"], w["rs_"] = w["vol_f"] / w["need_f"], w["vol_s"] / w["need_s"]
        w["pass"] = w["rf_"] >= 1 and w["rs_"] >= 1

    good = [r for r in rows if r["ok"]]

    def summ(rs):
        if not rs:
            return None
        bs = [r["b"] for r in rs]
        ns = [r for r in rs if not r["stub"]]
        return {"n": len(rs), "days": sum(r["h"] for r in rs), "B": wmean(rs, "b"),
                "med": statistics.median(bs), "min": min(bs), "max": max(bs),
                "B_nostub": wmean(ns, "b") if ns else float("nan"), "rf": wmean(rs, "rf"),
                "E": wmean(rs, "e"), "Ef": wmean(rs, "e_flat")}

    sets = {"all": summ(good)}
    for y in range(2022, 2027):
        sets[str(y)] = summ([r for r in good if r["t"].year == y])
    for name, _, _ in blocks():
        sets[name] = summ([r for r in good if r["block"] == name])
    sets["2022-2024"] = summ([r for r in good if r["t"].year <= 2024])
    sets["recent"] = summ([r for r in good if r["block"] in RECENT])

    full, recent = sets["all"], sets["recent"]
    n_blk = sum(1 for name, _, _ in blocks() if sets[name] and sets[name]["B"] >= FALSIFIER)
    n_rec = sum(1 for b in RECENT if sets[b] and sets[b]["B"] >= FALSIFIER)
    rec_w = [w for w in windows if w["block"] in RECENT]
    n_pass = sum(w["pass"] for w in windows)
    conds = [
        ("D", "27 entries measured; listing, expiry from archive",
         f"{len(good)}/{len(rows)}; expiries {'established' if facts_ok else 'NOT established'}",
         len(good) == 27 and len(rows) == 27 and facts_ok),
        ("S1", "full-period B >= 8.28%", pct(full["B"]), full["B"] >= FALSIFIER),
        ("S2", "median entry b >= 8.28%", pct(full["med"]), full["med"] >= FALSIFIER),
        ("S3", ">= 7 of 9 blocks with B >= 8.28%", f"{n_blk} of 9", n_blk >= 7),
        ("S4", "recent B >= 8.28% and >= 2 of 3 recent blocks", f"{pct(recent['B'])}, {n_rec} of 3",
         recent["B"] >= FALSIFIER and n_rec >= 2),
        ("X1", "full-period E >= 2.0% a year on NAV", pct(full["E"]), full["E"] >= FLOOR),
        ("X2", "recent E >= 2.0% a year on NAV", pct(recent["E"]), recent["E"] >= FLOOR),
        ("L1", "every recent window >= 100 x order (both legs)",
         f"{sum(w['pass'] for w in rec_w)} of {len(rec_w)}", all(w["pass"] for w in rec_w)),
        ("L2", ">= 90% of all 36 windows >= 100 x order (both legs)",
         f"{n_pass} of {len(windows)}", len(windows) == 36 and n_pass >= 0.9 * 36),
    ]
    return {"rows": rows, "windows": windows, "sets": sets, "conds": conds,
            "verdict": "WORTH ONE TRIAL" if all(c[3] for c in conds) else "REJECT"}


def cmd_report() -> None:
    man = json.loads(MANIFEST.read_text())
    for rel, e in man["files"].items():
        guard(rel)
        got = C.sha256_file(raw_dir() / rel)
        if got != e["sha256"] or got != e["sha256_published"]:
            raise SystemExit(f"{rel}: sha256 mismatch")
    files = list(man["files"])
    used = man["listing"]["contracts_used"]

    emit("BTC inverse quarterly basis: data audit (docs/basis-audit-protocol.md, amendment A1). No")
    emit("strategy return, P&L or Sharpe ratio is computed. Figures marked [quote arithmetic] are")
    emit("arithmetic on quoted prices at the rule's entry points, not returns of a simulated book.")
    emit(f"{len(files)} archive files, every SHA-256 equal to the published .CHECKSUM "
         f"(manifest accessed {man['accessed_utc']}). Nothing of 2026-07 or later was requested.")
    emit()

    trades = {s: load_rows([f for f in files if f"/klines/{s}/1h/" in f]) for s in used}
    index = load_rows([f for f in files if "/indexPriceKlines/" in f])
    spot = load_rows([f for f in files if f"{SPOT}/" in f])
    mark = {s: load_rows([f for f in files if f"/markPriceKlines/{s}/" in f]) for s in used}
    rates = R.load()
    exp_run1, exp_a1, ev, a1_ok = expiries(trades, files)

    emit("1. Contracts (trade klines 1h, all months before 2026-07 on the archive)")
    emit("   contract        first traded bar   expiry (A1)        last Friday  first run reads  "
         "months  VWAP check")
    for s in used:
        ot = sorted(o for o, r in trades[s].items() if r[8] > 0)
        lf = last_friday_0800(expiry_from_symbol(s).year, expiry_from_symbol(s).month)
        rat = [r[5] * CONTRACT_USD / r[7] / r[4] for r in trades[s].values() if r[7] > 0 and r[8] > 0]
        nm = sum(1 for f in files if f"/klines/{s}/1h/" in f)
        emit(f"   {s:14s}  {from_ms(ot[0]):%Y-%m-%d %H:%M}   {exp_a1[s]:%Y-%m-%d %H:%M}   "
             f"{'yes' if exp_a1[s] == lf else 'NO ':3s}          {exp_run1[s]:%m-%d %H:%M}      "
             f"{nm:3d}    {statistics.median(rat):.4f}")
    emit("   VWAP check: median over traded hours of (contracts x 100 USD / BTC volume) / close;")
    emit("   1.0000 confirms the 100 USD contract size. First traded bar = first bar with trades.")
    emit("   Expiry evidence (amendment A1; daily aggTrades of the last trading day):")
    for x in ev:
        emit(x)
    emit(f"   Every used contract's expiry established from archive data: "
         f"{'yes' if a1_ok else 'NO (BTCUSD_260925: symbol name only)'}")
    emit("   Evidence thresholds in the code (fixed after the data were seen, not binding here):")
    emit("   last pre-08:00 trade < 600 s before 08:00 and >= 50 aggTrades in 07:00-08:00.")
    emit()

    res = compute(exp_a1, trades, index, mark, spot, rates, a1_ok)
    res1 = compute(exp_run1, trades, index, mark, spot, rates,
                   all(exp_run1[s] == exp_a1[s] for s in used))

    emit("2. Entry points (protocol s.2-4, A1). b = mean over the 4-hour window of the annualized")
    emit("   trade/index basis; tau = days to expiry, h = days held in the block; rf = 3-month bill")
    emit("   known on the entry date (rate date); e = 0.90 (b - 0.38% x 365/h) - rf [quote arithmetic].")
    emit("   mark = mark/index basis, spot = trade/BTCUSDT basis (secondary, not in the verdict).")
    emit("   block   entry (UTC)       contract       tau     h   stub  b        mark     spot     "
         "locked   rf (date)          e         flat e")
    for r in res["rows"]:
        head = (f"   {r['block']}  {r['t']:%Y-%m-%d %H:%M}  {r['sym']}  {r['tau']:6.1f} {r['h']:6.1f}  "
                f"{'stub' if r['stub'] else '    '}")
        if not r["ok"]:
            emit(head + f"  MISSING (traded hours {r['traded']})")
            continue
        emit(head + f"  {pct(r['b']):>7s}  {pct(r['bm']):>7s}  {pct(r['bs']):>7s}  {pct(r['locked']):>7s}  "
             f"{pct(r['rf']):>6s} ({r['rdate']})  {pct(r['e']):>8s}  {pct(r['e_flat']):>7s}")
    emit("   locked = F/I - 1 at entry, the yield on notional to expiry (stubs do not reach expiry).")
    emit("   flat e = the review's version, 0.90 b - 1.37% - rf (four round trips a year).")
    emit()

    emit("3. Distribution [quote arithmetic]. B, E, rf: holding-weighted (weights h).")
    emit("   set              n    days   B        median   min      max      B no stub  rf      "
         "E         flat E    falsifier")
    labels = (["all", "by calendar year of entry"] + [str(y) for y in range(2022, 2027)]
              + ["by test block"] + [b[0] for b in blocks()] + ["periods", "2022-2024", "recent"])
    for k in labels:
        if k not in res["sets"]:
            emit(f"   {k}")
            continue
        v = res["sets"][k]
        name = "recent 25H1-26H1" if k == "recent" else k
        emit(f"   {name:16s} {v['n']:3d} {v['days']:7.1f}  {pct(v['B']):>7s}  {pct(v['med']):>7s}  "
             f"{pct(v['min']):>7s}  {pct(v['max']):>7s}  {pct(v['B_nostub']):>7s}  "
             f"{pct(v['rf']):>6s}  {pct(v['E']):>8s}  {pct(v['Ef']):>8s}  "
             f"{'>= 8.28' if v['B'] >= FALSIFIER else '< 8.28'}")
    emit()

    emit("4. Liquidity at 1M USDT, 1% participation: window volume against 100 x order")
    emit("   window                 contract        futures traded (USD)  needed      ratio   "
         "spot traded (USDT)  needed      ratio")
    for w in res["windows"]:
        emit(f"   {w['label']:22s} {w['sym']:14s}  {w['vol_f']:18,.0f}  {w['need_f']:10,.0f}  "
             f"{w['rf_']:6.2f}  {w['vol_s']:18,.0f}  {w['need_s']:10,.0f}  {w['rs_']:6.1f}")
    ws = res["windows"]
    rec_w = [w for w in ws if w["block"] in RECENT]
    fr = sorted(w["rf_"] for w in ws)
    emit(f"   windows with both legs >= 100 x order: {sum(w['pass'] for w in ws)} of {len(ws)}; "
         f"recent period: {sum(w['pass'] for w in rec_w)} of {len(rec_w)}")
    emit(f"   futures ratio: median {statistics.median(fr):.2f}, min {fr[0]:.2f}, max {fr[-1]:.2f}; "
         f"futures alone >= 1 in {sum(w['rf_'] >= 1 for w in ws)} of {len(ws)}, "
         f"spot alone >= 1 in {sum(w['rs_'] >= 1 for w in ws)} of {len(ws)}")
    emit()

    emit("5. Verdict (protocol s.7; A1: WORTH ONE TRIAL only if both expiry readings give it)")
    emit("   D under the first run's reading fails whenever A1 moves any expiry, so after A1 the")
    emit("   verdict could not have been WORTH ONE TRIAL whatever S, X and L showed.")
    emit("   cond  condition                                            A1 reading"
         "                               first run's reading")
    for c, c1 in zip(res["conds"], res1["conds"]):
        emit(f"   {c[0]:4s}  {c[1]:52s} {c[2]:30s} {'pass' if c[3] else 'FAIL'}    "
             f"{c1[2]:30s} {'pass' if c1[3] else 'FAIL'}")
    both = ("WORTH ONE TRIAL" if res["verdict"] == res1["verdict"] == "WORTH ONE TRIAL" else "REJECT")
    emit(f"   A1 reading: {res['verdict']} (failed: "
         f"{', '.join(c[0] for c in res['conds'] if not c[3]) or 'none'})")
    emit(f"   first run's reading: {res1['verdict']} (failed: "
         f"{', '.join(c[0] for c in res1['conds'] if not c[3]) or 'none'})")
    emit(f"   Verdict: {both}")
    emit()
    emit("6. Not in the archive (not substituted): delivery/settlement prices; historical fee")
    emit("   schedules; collateral, margin and leverage tiers; contract specifications (size from")
    emit("   Binance docs, checked by the VWAP ratio). Depth (bookDepth), top of book (bookTicker) and")
    emit("   liquidations (liquidationSnapshot) cover only part of the period: see")
    emit("   checks/basis_audit_manifest.json, 'listing'. None of them was read.")
    OUT.write_text("\n".join(LINES) + "\n")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        cmd_fetch()
    elif cmd == "report":
        cmd_report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
