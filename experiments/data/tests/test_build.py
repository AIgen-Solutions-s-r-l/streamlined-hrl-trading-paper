"""Panel construction: field mapping, grid placement, duplicates, refusals, 5m/1h agreement."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

import build
import common as C

H = 3_600_000


def write_zip(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(path.name.replace(".zip", ".csv"), "\n".join(",".join(map(str, r)) for r in rows))
    path.write_bytes(b.getvalue())


def kline(t, o, h, lo, c, v, qv, n, tb, tq):
    return [t, o, h, lo, c, v, t + H - 1, qv, n, tb, tq, 0]


def test_fields_land_in_the_right_columns_and_grid(tmp_path):
    t0 = C.T0_MS
    rows = [
        kline(t0, 1.0, 2.0, 0.5, 1.5, 10.0, 15.0, 3, 4.0, 6.0),
        kline(t0 + 2 * H, 1.1, 2.1, 0.6, 1.6, 11.0, 16.0, 4, 5.0, 7.0),   # hour 1 missing
        kline(t0 + 2 * H, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9, 9.0, 9.0),     # duplicate: dropped
        kline(t0 + 3 * H + 17, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9, 9.0, 9.0),  # off grid: dropped
    ]
    write_zip(tmp_path / "raw" / C.kline_path("XUSDT", "1h", "2018-01"), rows)
    _, out, st = build.load_symbol((tmp_path, "XUSDT", "1h", ["2018-01"], 5))
    assert st == {"rows": 4, "misaligned": 1, "after_end": 0, "duplicates": 1}
    expect = {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0,
              "quote_volume": 15.0, "trades": 3, "taker_buy_base": 4.0, "taker_buy_quote": 6.0}
    for f, v in expect.items():
        assert out[f][0] == v, f
    assert np.isnan(out["close"][1]) and out["close"][2] == 1.6
    assert np.all(np.isnan(out["close"][3:]))


def test_bars_in_the_final_test_are_refused(tmp_path):
    t = int(C.FINAL_TEST_START.timestamp() * 1000)
    write_zip(tmp_path / "raw" / C.kline_path("XUSDT", "1h", "2027-01"),
              [kline(t, 1, 1, 1, 1, 1, 1, 1, 1, 1)])
    with pytest.raises(SystemExit):
        build.load_symbol((tmp_path, "XUSDT", "1h", ["2027-01"], 10**6))


def test_5m_and_1h_archives_agree():
    path = C.HERE / "build_report.json"
    if not path.exists():
        pytest.skip("no build report")
    r = json.loads(path.read_text())["check_5m_aggregates_vs_1h"]
    assert r["hours_compared"] > 1_000_000
    for k in ("close_mismatch", "high_mismatch", "quote_volume_rel_diff_gt_1e-6"):
        assert r[k] / r["hours_compared"] < 0.005, k  # observed: 0.01%, 0.16%, 0.10%
