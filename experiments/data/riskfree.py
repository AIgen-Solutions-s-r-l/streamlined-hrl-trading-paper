"""Risk-free rate for the edge search: the US Treasury 3-month (13-week) bill, as known on each day
(autoresearch E5, docs/protocol-real-e5.md section 5; issues #1, #8).

    uv run python riskfree.py fetch     # download the monthly CSVs, write riskfree/manifest.json
    uv run python riskfree.py verify    # check every committed CSV against the manifest

Source: U.S. Department of the Treasury, "Daily Treasury Bill Rates" (official), CSV export of
https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_bill_rates
one file per month, 2021-12 to 2026-06. Only months before 2026-07 are requested, so no rate of
2026-H2 or 2027 is downloaded. The raw files are committed under riskfree/ with their SHA-256 in
riskfree/manifest.json (the source publishes no checksum, so the checksum is of our download).

Series: "13 WEEKS COUPON EQUIVALENT" (percent a year, bond-equivalent / investment yield,
actual/365). It is the yield an investor earns by buying the 13-week bill at the day's closing
bid (Treasury's definition), so it is the return of holding cash in T-bills.

As known on each day (causal rule, fixed before any E5 return is computed):
  - the rate used for UTC calendar day D is the last published rate dated D - 2 or earlier.
    Treasury's daily bill rates are closing bids of the US afternoon (Eastern Time), published
    the same evening, i.e. at the latest a few hours after 00:00 UTC of D; a rate dated D - 1 could
    therefore be unknown at the start of D. D - 2 is known for certain. Weekends and US holidays
    carry the last rate.
  - daily risk-free return of day D = rate(D) / 100 / 365 (simple, every calendar day, as the
    coupon-equivalent yield is quoted on actual/365 and crypto returns are daily on every day).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE / "riskfree"
MANIFEST = DIR / "manifest.json"
FIRST, LAST = "2021-12", "2026-06"   # LAST < 2026-07: the end of the development data
COLUMN = "13 WEEKS COUPON EQUIVALENT"
LAG_DAYS = 2
URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
       "daily-treasury-rates.csv/all/{ym}?type=daily_treasury_bill_rates"
       "&field_tdr_date_value_month={ym}&page&_format=csv")
PAGE = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
        "TextView?type=daily_treasury_bill_rates")


def months(first: str = FIRST, last: str = LAST) -> list[str]:
    y, m = map(int, first.split("-"))
    ly, lm = map(int, last.split("-"))
    out = []
    while (y, m) <= (ly, lm):
        out.append(f"{y:04d}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch() -> None:
    DIR.mkdir(exist_ok=True)
    files = {}
    for ym in months():
        if ym >= "202607":
            raise SystemExit("refusing a month at or after 2026-07")
        path = DIR / f"{ym}.csv"
        req = urllib.request.Request(URL.format(ym=ym), headers={"User-Agent": "research-fetch"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
        rows = read_month(path)
        if not rows:
            raise SystemExit(f"{ym}: no rows")
        files[path.name] = {"url": URL.format(ym=ym), "sha256": sha256(path), "rows": len(rows),
                            "first": min(rows), "last": max(rows)}
        time.sleep(0.3)
    MANIFEST.write_text(json.dumps({
        "source": "U.S. Department of the Treasury, Daily Treasury Bill Rates",
        "page": PAGE, "column": COLUMN, "unit": "percent a year, coupon equivalent (actual/365)",
        "accessed": dt.date.today().isoformat(),
        "checksum_note": "SHA-256 of the file as downloaded; the source publishes no checksum",
        "files": files}, indent=1) + "\n")
    print(f"{len(files)} files")


def read_month(path: Path) -> dict[str, float]:
    """{ISO date: rate in percent} of one monthly CSV (rows without the 13-week rate skipped)."""
    out = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            v = (row.get(COLUMN) or "").strip()
            if not v or v.upper() == "N/A":
                continue
            d = dt.datetime.strptime(row["Date"], "%m/%d/%Y").date().isoformat()
            out[d] = float(v)
    return out


def verify() -> dict:
    man = json.loads(MANIFEST.read_text())
    for name, e in man["files"].items():
        got = sha256(DIR / name)
        if got != e["sha256"]:
            raise SystemExit(f"{name}: sha256 {got} != manifest {e['sha256']}")
    return man


def load(check: bool = True) -> dict[dt.date, float]:
    """{publication date: 13-week coupon-equivalent rate, percent} from the committed files."""
    man = verify() if check else json.loads(MANIFEST.read_text())
    out: dict[dt.date, float] = {}
    for name in man["files"]:
        for d, v in read_month(DIR / name).items():
            out[dt.date.fromisoformat(d)] = v
    return dict(sorted(out.items()))


def rate_known(day: dt.date, rates: dict[dt.date, float]) -> tuple[float, dt.date]:
    """(rate in percent, its date) used for UTC calendar day `day`: the last rate dated
    day - LAG_DAYS or earlier."""
    cut = day - dt.timedelta(days=LAG_DAYS)
    best = None
    for d in rates:
        if d <= cut:
            best = d
        else:
            break
    if best is None:
        raise ValueError(f"no rate known on {day}")
    return rates[best], best


def daily_returns(days: list[dt.date], rates: dict[dt.date, float] | None = None) -> list[float]:
    """Risk-free simple return of each UTC calendar day: rate_known / 100 / 365."""
    rates = rates if rates is not None else load()
    return [rate_known(d, rates)[0] / 100.0 / 365.0 for d in days]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "verify"])
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch()
    man = verify()
    r = load()
    print(f"verified {len(man['files'])} files, {len(r)} daily rates "
          f"{min(r)} .. {max(r)}")


if __name__ == "__main__":
    main()
