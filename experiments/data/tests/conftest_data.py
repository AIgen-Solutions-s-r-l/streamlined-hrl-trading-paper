"""Helpers for tests that read the downloaded data; they skip when it is absent."""
from __future__ import annotations

import json

import numpy as np
import pytest

import common as C


def dense_or_skip():
    dense = C.data_dir() / "panel" / "dense"
    if not (dense / "meta.json").exists():
        pytest.skip(f"no panel at {dense}; run fetch.py all and build.py")
    return dense, json.loads((dense / "meta.json").read_text())


def hourly_bars(symbol: str) -> dict[str, np.ndarray]:
    """Float64 hourly bars of one symbol from bars_1h.parquet, on the dense grid."""
    import pyarrow.parquet as pq

    dense, meta = dense_or_skip()
    t = pq.read_table(dense.parent / "bars_1h.parquet", filters=[("symbol", "=", symbol)])
    ts = t.column("ts").to_numpy().astype("datetime64[ms]").astype(np.int64)
    idx = (ts - C.T0_MS) // C.INTERVAL_MS["1h"]
    out = {}
    for f in ("close", "high", "low", "quote_volume", "taker_buy_quote"):
        col = np.full(meta["n_hours"], np.nan)
        col[idx] = t.column(f).to_numpy(zero_copy_only=False)
        out[f] = col
    return out
