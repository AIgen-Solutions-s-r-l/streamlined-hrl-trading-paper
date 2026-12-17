"""Shared constants and helpers for the Binance real-data pipeline.

Everything that defines *what* is downloaded and *how* a kline file is read lives here, so that
fetch.py, universe.py, build.py and the tests agree on it.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- Source -----------------------------------------------------------------------------------
BASE_URL = "https://data.binance.vision"
LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
KLINE_PREFIX = "data/spot/monthly/klines"

# --- Period -----------------------------------------------------------------------------------
START_MONTH = "2018-01"
# Item B (docs/b-evaluation-plan.md): the frozen final test is calendar 2027. Nothing from that
# period may be downloaded or built by research code before the final run.
FINAL_TEST_START = dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc)

QUOTE = "USDT"
INTERVAL_MS = {"5m": 300_000, "1h": 3_600_000, "1d": 86_400_000}
T0 = dt.datetime(2018, 1, 1, tzinfo=dt.timezone.utc)  # origin of every dense grid
T0_MS = int(T0.timestamp() * 1000)

# --- Candidate filter (decision 2026-12-17 in docs/decisions/DATA.md) -------------------------
# The study is about crypto assets. Excluded: (1) fiat currencies and tokens issued to track a
# fiat currency (U, KGST and BKRW were found by their near-constant daily price); (2) leveraged
# tokens; (3) tokens that track a non-crypto asset: gold (PAXG, XAUT) and the tokenized US
# equities/ETFs listed from 2026-06 (rule in universe.py, it needs listing dates).
# Wrapped or staked crypto tokens are kept.
FIAT_PEGGED_BASES = frozenset({
    "AEUR", "AUD", "BFUSD", "BKRW", "BUSD", "DAI", "EUR", "EURI", "FDUSD", "GBP", "KGST", "PAX",
    "PYUSD", "RLUSD", "RWUSD", "SUSD", "TUSD", "U", "USD1", "USDC", "USDE", "USDEB", "USDP",
    "USDS", "USDSB", "USDSOLD", "UST", "USTC", "XUSD",
})
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
LEVERAGED_BASES = frozenset({"BULL", "BEAR"})  # 3x long / short BTC tokens (2020)
REAL_ASSET_BASES = frozenset({"PAXG", "XAUT"})
TOKENIZED_EQUITY_FROM = "2026-06-01"  # pairs <TICKER>B first listed on or after this day

KLINE_COLUMNS = (
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
)


def data_dir() -> Path:
    """Data directory outside git: $HRL_DATA_DIR or ~/.cache/hrl-paper/data."""
    return Path(os.environ.get("HRL_DATA_DIR", Path.home() / ".cache" / "hrl-paper" / "data"))


def month_range(first: str, last: str) -> list[str]:
    y, m = map(int, first.split("-"))
    ly, lm = map(int, last.split("-"))
    out = []
    while (y, m) <= (ly, lm):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def month_start_ms(month: str) -> int:
    y, m = map(int, month.split("-"))
    return int(dt.datetime(y, m, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def next_month(month: str) -> str:
    y, m = map(int, month.split("-"))
    return f"{y + 1:04d}-01" if m == 12 else f"{y:04d}-{m + 1:02d}"


def latest_complete_month(today: dt.date | None = None) -> str:
    today = today or dt.datetime.now(dt.timezone.utc).date()
    y, m = today.year, today.month
    y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return f"{y:04d}-{m:02d}"


def assert_before_final_test(month: str) -> None:
    if month_start_ms(next_month(month)) > int(FINAL_TEST_START.timestamp() * 1000):
        raise SystemExit(
            f"refusing month {month}: the frozen final test starts {FINAL_TEST_START:%Y-%m-%d} "
            "(item B). It is loaded only by the final run, not by this pipeline."
        )


def is_candidate(symbol: str, all_bases: set[str]) -> tuple[bool, str]:
    """(keep, reason). Rule: quote USDT, not fiat-pegged, not a leveraged token."""
    if not symbol.endswith(QUOTE) or len(symbol) <= len(QUOTE):
        return False, "quote is not USDT"
    base = symbol[: -len(QUOTE)]
    if base in FIAT_PEGGED_BASES:
        return False, "fiat or fiat-pegged base"
    if base in LEVERAGED_BASES:
        return False, "leveraged token"
    if base in REAL_ASSET_BASES:
        return False, "tracks a non-crypto asset (gold)"
    for suf in LEVERAGED_SUFFIXES:
        # Leveraged tokens are <BASE><SUFFIX> where <BASE> itself trades against USDT
        # (BTCUP, ETHBEAR, ...). JUP or SYRUP do not qualify: J and SYR are not listed bases.
        if base.endswith(suf) and base[: -len(suf)] in all_bases:
            return False, "leveraged token"
    return True, ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checksum(text: str) -> tuple[str, str]:
    """A Binance .CHECKSUM file is '<sha256>  <filename>'."""
    parts = text.split()
    if len(parts) != 2 or len(parts[0]) != 64:
        raise ValueError(f"malformed CHECKSUM: {text!r}")
    return parts[0].lower(), parts[1]


def kline_path(symbol: str, interval: str, month: str) -> str:
    return f"{KLINE_PREFIX}/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"


def read_kline_zip(path: Path | bytes) -> np.ndarray:
    """Read one monthly kline zip into a float64 array [rows, 11] (column 'ignore' dropped).

    open_time and close_time are converted to integer milliseconds: Binance switched spot files
    to microseconds from 2025-01-01. Optional header rows are skipped.
    """
    raw = path if isinstance(path, bytes) else Path(path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one csv in zip, found {names}")
        text = z.read(names[0]).decode()
    lines = [ln for ln in text.splitlines() if ln and ln[0].isdigit()]
    if not lines:
        return np.zeros((0, 11))
    arr = np.loadtxt(io.StringIO("\n".join(lines)), delimiter=",", dtype=np.float64, ndmin=2)
    arr = arr[:, :11]
    ot = arr[:, 0].astype(np.int64)
    ct = arr[:, 6].astype(np.int64)
    # Timestamps after 2001 are > 1e12 ms and > 1e15 us.
    micro = ot > 10**15
    ot = np.where(micro, ot // 1000, ot)
    ct = np.where(micro, ct // 1000, ct)
    arr[:, 0] = ot
    arr[:, 6] = ct
    return arr


def write_json(path: Path, obj, compact_rows: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, sort_keys=False)
    path.write_text(text + "\n")
