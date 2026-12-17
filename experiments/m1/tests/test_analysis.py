"""Seed-level paired analysis: t-test, non-inferiority direction, Holm, degenerate cases."""
from __future__ import annotations

import numpy as np
from scipy import stats

from m1 import analysis as an


def test_paired_t_matches_scipy():
    d = np.array([0.01, 0.004, -0.002, 0.007, 0.012, 0.0, 0.003, 0.009, -0.001, 0.006])
    r = an.paired_t(d)
    ref = stats.ttest_1samp(d, 0.0)
    assert np.isclose(r["p"], ref.pvalue) and np.isclose(r["t"], ref.statistic)
    assert r["ci_low"] < d.mean() < r["ci_high"]


def test_zero_variance_is_not_significant():
    assert an.paired_t(np.zeros(10))["p"] == 1.0
    assert np.isnan(an.paired_t(np.full(10, 0.01))["p"])
    assert np.isnan(an.noninferiority(np.full(10, -0.01), 0.0025)["p"])


def test_noninferiority_direction():
    margin = 0.0025
    good = np.random.default_rng(0).normal(0.0, 0.001, 10)  # centred at 0 > -margin
    bad = np.random.default_rng(0).normal(-0.004, 0.001, 10)  # centred below -margin
    assert an.noninferiority(good, margin)["p"] < 0.01
    assert an.noninferiority(bad, margin)["p"] > 0.5


def test_holm():
    adj = an.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)
    assert np.isnan(adj["d"])


def test_crossed_bootstrap_stratified():
    rng = np.random.default_rng(1)
    strata = np.repeat(np.arange(5), 20)
    a = rng.normal(0, 1, (6, 100)) + strata
    b = np.zeros((6, 100))
    r = an.crossed_bootstrap(a, b, strata, n_boot=300)
    assert r["ci_low"] < r["mean"] < r["ci_high"]
    assert np.isclose(r["mean"], a.mean())
