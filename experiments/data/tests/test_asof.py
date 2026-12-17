"""As-of join: a value is used only from its availability time on, never before."""
from __future__ import annotations

import numpy as np
import pytest

import build
import common as C
import features as F


def test_asof_index_boundaries():
    avail = np.array([10, 20, 30])
    q = np.array([5, 10, 19, 20, 29, 30, 99])
    np.testing.assert_array_equal(F.asof_index(q, avail), [-1, 0, 0, 1, 1, 2, 2])


def test_asof_index_rejects_unsorted():
    with pytest.raises(ValueError):
        F.asof_index(np.array([1]), np.array([3, 2]))


def test_asof_matches_brute_force():
    rng = np.random.default_rng(0)
    avail = np.sort(rng.integers(0, 10_000, 300))
    q = rng.integers(-10, 10_100, 2000)
    got = F.asof_index(q, avail)
    for qi, gi in zip(q, got):
        ok = np.nonzero(avail <= qi)[0]
        assert gi == (ok[-1] if ok.size else -1)


def test_pit_rank_switches_exactly_at_the_month_start():
    uni = {"pit_top20_by_month": {"2018-02": ["AUSDT", "BUSDT"], "2018-03": ["BUSDT"]}}
    n = (C.month_start_ms("2018-04") - C.T0_MS) // 3_600_000
    r = build.pit_rank_matrix(uni, ["AUSDT", "BUSDT"], n)
    h_feb = (C.month_start_ms("2018-02") - C.T0_MS) // 3_600_000  # first hour of February
    h_mar = (C.month_start_ms("2018-03") - C.T0_MS) // 3_600_000
    # Row h is available at the close of hour h: the last January bar closes at Feb 1 00:00.
    assert r[h_feb - 2].tolist() == [0, 0]
    assert r[h_feb - 1].tolist() == [1, 2]
    assert r[h_mar - 2].tolist() == [1, 2]
    assert r[h_mar - 1].tolist() == [0, 1]


def test_pit_rank_is_not_inherited_by_a_relisted_ticker():
    uni = {"pit_top20_by_month": {"2018-02": ["AUSDT"]}}
    n = (C.month_start_ms("2018-03") - C.T0_MS) // 3_600_000
    h_feb = (C.month_start_ms("2018-02") - C.T0_MS) // 3_600_000
    ep = np.zeros((n, 1), np.int64)
    ep[h_feb + 100:, 0] = -1      # old token gone ...
    ep[h_feb + 300:, 0] = 1       # ... ticker reused within the month
    r = build.pit_rank_matrix(uni, ["AUSDT"], n, ep)
    assert r[h_feb + 50, 0] == 1 and r[h_feb + 150, 0] == 0 and r[h_feb + 400, 0] == 0
