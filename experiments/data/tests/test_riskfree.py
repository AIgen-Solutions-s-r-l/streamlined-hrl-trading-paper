"""The committed 3-month T-bill series and its as-known-on-each-day rule (riskfree.py)."""
from __future__ import annotations

import datetime as dt

import pytest

import riskfree as R


def test_checksums_and_range():
    man = R.verify()
    assert man["column"] == R.COLUMN
    assert sorted(man["files"]) == [f"{m}.csv" for m in R.months()]
    assert all(m < "202607" for m in R.months())  # nothing from 2026-H2 or 2027
    rates = R.load()
    assert min(rates) <= dt.date(2021, 12, 31) and max(rates) < dt.date(2026, 7, 1)
    assert all(0 <= v < 10 for v in rates.values())


def test_rate_known_uses_only_rates_dated_two_days_earlier():
    rates = {dt.date(2023, 3, 1): 4.0, dt.date(2023, 3, 2): 4.5, dt.date(2023, 3, 3): 5.0}
    assert R.rate_known(dt.date(2023, 3, 3), rates) == (4.0, dt.date(2023, 3, 1))
    assert R.rate_known(dt.date(2023, 3, 4), rates) == (4.5, dt.date(2023, 3, 2))
    # weekend / holiday: the last published rate is carried
    assert R.rate_known(dt.date(2023, 3, 9), rates) == (5.0, dt.date(2023, 3, 3))
    with pytest.raises(ValueError):
        R.rate_known(dt.date(2023, 3, 2), rates)


def test_rate_known_ignores_later_rates():
    rates = R.load()
    day = dt.date(2024, 5, 20)
    later = {d: (v if d <= day - dt.timedelta(days=2) else 99.0) for d, v in rates.items()}
    assert R.rate_known(day, rates) == R.rate_known(day, later)


def test_daily_return_is_simple_actual_365():
    rates = {dt.date(2022, 1, 1): 3.65}
    assert R.daily_returns([dt.date(2022, 1, 5)], rates) == [pytest.approx(1e-4)]


def test_every_test_day_has_a_known_rate():
    rates = R.load()
    d = dt.date(2022, 1, 1)
    while d < dt.date(2026, 7, 1):
        R.rate_known(d, rates)
        d += dt.timedelta(days=1)
