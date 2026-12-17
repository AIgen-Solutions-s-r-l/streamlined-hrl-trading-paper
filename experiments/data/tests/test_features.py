"""No look-ahead: features at row t must not change when anything after t changes."""
from __future__ import annotations

import numpy as np
import pytest

import features as F
from conftest_data import dense_or_skip, hourly_bars


def synth(T=3000, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
    h = c * np.exp(np.abs(rng.normal(0, 0.003, T)))
    lo = c * np.exp(-np.abs(rng.normal(0, 0.003, T)))
    qv = rng.lognormal(10, 1, T)
    tbq = qv * rng.uniform(0.3, 0.7, T)
    pit = rng.integers(0, 21, T).astype(np.float32)
    x = np.stack([c, h, lo, qv, tbq])
    x[:, 100:103] = np.nan                    # short outage inside an episode
    x[:, 1500:1500 + 24 * 9] = np.nan          # 9-day gap: new listing episode afterwards
    x[:, :50] = np.nan                         # not yet listed
    return x, pit


def feats(x, pit):
    return F.asset_features(x[0], x[1], x[2], x[3], x[4], pit)


def same(a, b):
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_array_equal(np.nan_to_num(a), np.nan_to_num(b))


@pytest.mark.parametrize("t", [60, 101, 102, 400, 1499, 1505, 1500 + 24 * 6,
                               1500 + 24 * 8, 1500 + 24 * 9 + 5, 2400, 2998])
def test_shuffling_future_rows_leaves_past_features_unchanged(t):
    x, pit = synth()
    base = feats(x, pit)
    rng = np.random.default_rng(t)
    perm = rng.permutation(np.arange(t + 1, x.shape[1]))
    y, p2 = x.copy(), pit.copy()
    y[:, t + 1:] = x[:, perm]
    p2[t + 1:] = pit[perm]
    same(feats(y, p2)[: t + 1], base[: t + 1])


@pytest.mark.parametrize("t", [500, 1700, 2999])
def test_truncation_gives_the_same_features(t):
    x, pit = synth(seed=1)
    same(feats(x[:, : t + 1], pit[: t + 1]), feats(x, pit)[: t + 1])


def test_no_window_crosses_a_listing_episode():
    x, pit = synth(seed=2)
    full = feats(x, pit)
    s = 1500 + 24 * 9  # first bar of the second episode
    alone = feats(x[:, s:], pit[s:])
    same(full[s:], alone)
    k = F.NAMES.index("ret_1h")
    assert np.isnan(full[s, k])
    assert np.all(np.isnan(full[1500 + 24 * 7:s, :-1]))  # gap older than 7 days: no episode
    assert np.all(np.isnan(full[1500:s, k]))             # nothing filled inside the gap


def test_episode_membership_is_causal():
    p = np.ones(400, bool)
    p[100:110] = False      # short outage
    p[200:] = False         # delisting at 200 ...
    p[380:] = True          # ... relisting 180 bars later
    ep = F.episodes_from_presence(p, gap=168)
    assert (ep[:200] == 0).all()
    assert (ep[200:200 + 168] == 0).all() and (ep[200 + 168:380] == -1).all()
    assert (ep[380:] == 1).all()
    for t in (105, 250, 370, 390):  # identical when the future is erased
        q = p.copy()
        q[t + 1:] = False
        assert F.episodes_from_presence(q, gap=168)[t] == ep[t]


def test_missing_bars_are_not_filled():
    x, pit = synth(seed=3)
    f = feats(x, pit)
    k = F.NAMES.index("ret_1h")
    assert np.all(np.isnan(f[100:104, k]))  # returns into and out of the outage
    assert f[102, F.NAMES.index("missing_24h")] == 3


def test_regime_classes():
    x, pit = synth(T=5000, seed=4)
    f = feats(x, pit)
    r = f[:, F.NAMES.index("regime")]
    v = r[~np.isnan(r)]
    assert set(np.unique(v)) <= set(range(6)) and v.size > 1000


@pytest.mark.parametrize("symbol", ["BTCUSDT", "LUNAUSDT"])
def test_real_panel_no_lookahead(symbol):
    """Recompute features of a real pair from the panel with its future shuffled."""
    dense, meta = dense_or_skip()
    j = meta["symbols"].index(symbol)
    b = hourly_bars(symbol)
    stored = np.load(dense / "h_features.npy", mmap_mode="r")[:, j, :]
    pit = np.asarray(stored[:, F.NAMES.index("pit_rank")])
    x = np.stack([b[k] for k in ("close", "high", "low", "quote_volume", "taker_buy_quote")])
    base = feats(x, pit)
    same(base, np.asarray(stored))  # the stored panel features are these
    obs = np.nonzero(~np.isnan(x[0]))[0]
    for t in obs[[len(obs) // 3, 2 * len(obs) // 3]]:
        rng = np.random.default_rng(int(t))
        perm = rng.permutation(np.arange(t + 1, x.shape[1]))
        y, p2 = x.copy(), pit.copy()
        y[:, t + 1:] = x[:, perm]
        p2[t + 1:] = pit[perm]
        same(feats(y, p2)[: t + 1], base[: t + 1])


def test_hourly_and_daily_gap_rules_agree():
    """An episode ends after more than 7 days without a bar, hourly and daily alike."""
    import universe as U
    for missing_days, same in ((7, True), (8, False)):
        h = np.ones(24 * 40, bool)
        h[24 * 10:24 * (10 + missing_days)] = False
        ep = F.episodes_from_presence(h)
        assert (ep[-1] == ep[0]) == same
        d = np.ones((40, 1), bool)
        d[10:10 + missing_days] = False
        st = U.episode_start_asof(d)
        assert (st[-1, 0] == 0) == same
