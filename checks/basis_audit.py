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


def cmd_report() -> None:
    man = json.loads(MANIFEST.read_text())
    for rel, e in man["files"].items():
        guard(rel)
        got = C.sha256_file(raw_dir() / rel)
        if got != e["sha256"] or got != e["sha256_published"]:
            raise SystemExit(f"{rel}: sha256 mismatch")
    files = list(man["files"])
    used = man["listing"]["contracts_used"]

    emit("BTC inverse quarterly basis: data audit (docs/basis-audit-protocol.md). No strategy")
    emit("return, P&L or Sharpe ratio is computed. Figures marked [quote arithmetic] are arithmetic")
    emit("on quoted prices at the rule's entry points, not returns of a simulated book.")
    emit(f"{len(files)} archive files, every SHA-256 equal to the published .CHECKSUM "
         f"(manifest accessed {man['accessed_utc']}). Nothing of 2026-07 or later was requested.")
    emit()

    # 1. Contract facts from the archive.
    emit("1. Contracts (trade klines 1h, all months before 2026-07 on the archive)")
    emit("   contract        first bar (UTC)    last bar end (UTC)  expiry used        "
         "last-Fri 08:00  months  VWAP check")
    trades: dict[str, dict[int, list[float]]] = {}
    expiry: dict[str, dt.datetime] = {}
    facts_ok = True
    for s in used:
        rels = [f for f in files if f"/klines/{s}/1h/" in f]
        trades[s] = load_rows(rels)
        ot = sorted(trades[s])
        first, last_end = from_ms(ot[0]), from_ms(trades[s][ot[-1]][6] + 1)
        sym_exp = expiry_from_symbol(s)
        lf = last_friday_0800(sym_exp.year, sym_exp.month)
        if last_end <= END - HOUR and last_end < sym_exp + dt.timedelta(days=1):
            exp, src = last_end, "archive"
        else:
            exp, src = sym_exp, "symbol*"
        if src == "archive" and exp != sym_exp:
            facts_ok = False
        expiry[s] = exp
        # VWAP from contracts x 100 USD / BTC volume vs close: tests the 100 USD multiplier.
        rat = [r[5] * CONTRACT_USD / r[7] / r[4] for r in trades[s].values() if r[7] > 0 and r[8] > 0]
        emit(f"   {s:14s}  {first:%Y-%m-%d %H:%M}   {last_end:%Y-%m-%d %H:%M}    "
             f"{exp:%Y-%m-%d %H:%M} {src:8s} {'yes' if exp == lf else 'NO ':3s}         "
             f"{len(rels):3d}    {statistics.median(rat):.4f}")
    emit("   * BTCUSD_260925 trades past 2026-06; its last bar was not requested. Its expiry is the")
    emit("     date in the archive's symbol name at 08:00 UTC, the delivery time every completed")
    emit("     contract above shows. VWAP check: median over traded hours of")
    emit("     (contracts x 100 USD / BTC volume) / close; 1.0000 confirms the 100 USD contract size.")
    emit(f"   Archive expiries equal symbol date 08:00 UTC: {'all' if facts_ok else 'NOT ALL'}")
    emit()

    index = load_rows([f for f in files if "/indexPriceKlines/" in f])
    spot = load_rows([f for f in files if f"{SPOT}/" in f])
    mark = {s: load_rows([f for f in files if f"/markPriceKlines/{s}/" in f]) for s in used}
    rates = R.load()

    sched = entry_schedule(expiry)
    rows = []
    missing = []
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
            if tr is not None:
                if tr[8] > 0:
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
        row = {"block": blk, "t": t, "sym": s, "x": x, "stub": stub, "h": h, "tau": tau0,
               "ok": ok, "traded": traded, "vol_f": vol_f, "vol_s": vol_s, "rf": r / 100,
               "rdate": rdate}
        if ok:
            b = sum(hb) / len(hb)
            face = LONG_FRAC * NAV * (sum(fi) / len(fi))
            row.update(b=b, bm=sum(hm) / len(hm) if hm else float("nan"),
                       bs=sum(hs) / len(hs) if hs else float("nan"),
                       face=face, need_f=face / PARTICIPATION, need_s=LONG_FRAC * NAV / PARTICIPATION,
                       e=LONG_FRAC * (b - COST_RT * 365 / h) - r / 100,
                       e_flat=LONG_FRAC * b - FLAT_COST_NAV - r / 100,
                       locked=b * tau0 / 365)
        else:
            missing.append(row)
        rows.append(row)

    # Block-end exit windows (liquidity only).
    exits = []
    for blk, s0, e in blocks():
        held = [r for r in rows if r["block"] == blk][-1]["sym"]
        vf = vs = 0.0
        for k in range(WINDOW_H, 0, -1):
            o = ms(e - k * HOUR)
            tr, sp = trades[held].get(o), spot.get(o)
            vf += tr[5] * CONTRACT_USD if tr else 0.0
            vs += sp[7] if sp else 0.0
        exits.append({"block": blk, "sym": held, "vol_f": vf, "vol_s": vs,
                      "need_f": LONG_FRAC * NAV / PARTICIPATION,
                      "need_s": LONG_FRAC * NAV / PARTICIPATION})

    emit("2. Entry points (protocol s.2-4). b = mean over the 4-hour window of the annualized")
    emit("   trade/index basis; tau = days to expiry, h = days held in the block; rf = 3-month bill")
    emit("   known on the entry date (rate date); e = 0.90 (b - 0.38% x 365/h) - rf [quote arithmetic].")
    emit("   mark = mark/index basis, spot = trade/BTCUSDT basis (secondary, not in the verdict).")
    emit("   block   entry (UTC)       contract       tau     h   stub  b        mark     spot     "
         "locked   rf (date)          e         flat e")
    for r in rows:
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

    good = [r for r in rows if r["ok"]]

    def summary(label: str, rs: list[dict]) -> dict:
        if not rs:
            emit(f"   {label:14s} no measured entry")
            return {}
        bs = [r["b"] for r in rs]
        out = {"n": len(rs), "B": wmean(rs, "b"), "E": wmean(rs, "e"), "Ef": wmean(rs, "e_flat"),
               "rf": wmean(rs, "rf"), "med": statistics.median(bs), "min": min(bs), "max": max(bs),
               "days": sum(r["h"] for r in rs),
               "B_nostub": wmean([r for r in rs if not r["stub"]], "b")
               if any(not r["stub"] for r in rs) else float("nan")}
        emit(f"   {label:14s} {out['n']:3d} {out['days']:7.1f}  {pct(out['B']):>7s}  {pct(out['med']):>7s}  "
             f"{pct(out['min']):>7s}  {pct(out['max']):>7s}  {pct(out['B_nostub']):>7s}  "
             f"{pct(out['rf']):>6s}  {pct(out['E']):>8s}  {pct(out['Ef']):>8s}  "
             f"{'>= 8.28' if out['B'] >= FALSIFIER else '< 8.28'}")
        return out

    head = ("   set              n    days   B        median   min      max      B no stub  rf      "
            "E         flat E    falsifier")
    emit("3. Distribution [quote arithmetic]. B, E, rf: holding-weighted (weights h).")
    emit(head)
    full = summary("all", good)
    emit("   by calendar year of entry")
    for y in range(2022, 2027):
        summary(str(y), [r for r in good if r["t"].year == y])
    emit("   by test block")
    by_block = {}
    for name, _, _ in blocks():
        by_block[name] = summary(name, [r for r in good if r["block"] == name])
    emit("   periods")
    summary("2022-2024", [r for r in good if r["t"].year <= 2024])
    recent = summary("recent 25H1-26H1", [r for r in good if r["block"] in RECENT])
    emit()

    emit("4. Liquidity at 1M USDT, 1% participation: window volume / (100 x order)")
    emit("   window              contract         futures traded (USD)  needed      ratio   "
         "spot traded (USDT)  needed      ratio")
    windows = []
    for r in rows:
        need_f = r.get("need_f", LONG_FRAC * NAV / PARTICIPATION)
        need_s = LONG_FRAC * NAV / PARTICIPATION
        windows.append({"label": f"entry {r['t']:%Y-%m-%d %H:%M}", "block": r["block"], "sym": r["sym"],
                        "vol_f": r["vol_f"], "need_f": need_f, "vol_s": r["vol_s"], "need_s": need_s})
    for x in exits:
        windows.append({"label": f"exit  {x['block']} end", **x})
    for w in windows:
        w["rf_"] = w["vol_f"] / w["need_f"]
        w["rs_"] = w["vol_s"] / w["need_s"]
        w["pass"] = w["rf_"] >= 1 and w["rs_"] >= 1
        emit(f"   {w['label']:20s} {w['sym']:14s}  {w['vol_f']:18,.0f}  {w['need_f']:10,.0f}  "
             f"{w['rf_']:6.2f}  {w['vol_s']:18,.0f}  {w['need_s']:10,.0f}  {w['rs_']:6.1f}")
    n_pass = sum(w["pass"] for w in windows)
    rec_w = [w for w in windows if w["block"] in RECENT]
    fr = sorted(w["rf_"] for w in windows)
    emit(f"   windows with both legs >= 100 x order: {n_pass} of {len(windows)}; recent period: "
         f"{sum(w['pass'] for w in rec_w)} of {len(rec_w)}")
    emit(f"   futures ratio: median {statistics.median(fr):.2f}, min {fr[0]:.2f}, max {fr[-1]:.2f}")
    emit()

    # 5. Verdict (protocol s.7).
    n_blk = sum(1 for v in by_block.values() if v and v["B"] >= FALSIFIER)
    n_rec = sum(1 for b in RECENT if by_block.get(b) and by_block[b]["B"] >= FALSIFIER)
    conds = [
        ("D", "27 entry points measured; listing and expiry from the archive",
         f"{len(good)} of {len(rows)} measured; expiries {'all' if facts_ok else 'NOT all'} as expected",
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
    emit("5. Verdict (protocol s.7)")
    for c, d, v, ok in conds:
        emit(f"   {c:3s} {d:52s} {v:38s} {'pass' if ok else 'FAIL'}")
    verdict = "WORTH ONE TRIAL" if all(c[3] for c in conds) else "REJECT"
    emit(f"   Verdict: {verdict}  (failed: {', '.join(c[0] for c in conds if not c[3]) or 'none'})")
    emit()
    emit("6. Not in the archive (not substituted): delivery/settlement prices; historical fee")
    emit("   schedules; collateral, margin and leverage tiers; order-book depth before the archive's")
    emit("   bookDepth start (see the manifest listing); liquidation and ADL history before the")
    emit("   liquidationSnapshot coverage; contract specifications (size taken from Binance docs,")
    emit("   checked by the VWAP ratio in section 1).")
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
