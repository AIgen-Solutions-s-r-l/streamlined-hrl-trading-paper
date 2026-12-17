"""Regime statistics of the environment match the M2 generator P (occupancy, transitions, durations)."""
from __future__ import annotations

import jax
import numpy as np
import pytest
from scipy import stats

from envs_xl import XLEnv, default_params, make_config
from m2_reference import P as M2_P


def stationary_distribution(p):
    w, v = np.linalg.eig(p.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()

from helpers import rollout

B, H = 256, 4000


def _regime(s0, a, s1, r, d, info):
    return info.regime


@pytest.fixture(scope="module", params=[False, True], ids=["hourly", "exec"])
def regimes(request):
    execution = request.param
    cfg = make_config("m", execution=execution, episode_hours=H, init_regime="stationary")
    env = XLEnv(cfg)
    params = default_params(cfg)
    if execution:
        # one value per hour: the regime of the last slice of each hour
        steps = 1000 * cfg.n_sub
        _, reg_all = rollout(env, params, jax.random.key(11), steps, B, collect=_regime)
        reg_all = np.asarray(reg_all)
        reg = reg_all[:, cfg.n_sub - 1 :: cfg.n_sub]
        reg_all = reg_all.reshape(B, -1, cfg.n_sub)
        assert np.all(reg_all == reg_all[:, :, :1]), "regime must be constant within an hour"
    else:
        _, reg = rollout(env, params, jax.random.key(11), H, B, collect=_regime)
        reg = np.asarray(reg)
    return reg


def test_occupancy(regimes):
    pi = stationary_distribution(M2_P)
    occ = np.stack([(regimes == i).mean(1) for i in range(5)], 1)  # per-env occupancy (independent envs)
    z = (occ.mean(0) - pi) / (occ.std(0, ddof=1) / np.sqrt(occ.shape[0]))
    assert np.all(np.abs(z) < 4), (occ.mean(0), pi, z)


def test_transition_matrix(regimes):
    prev, nxt = regimes[:, :-1].ravel(), regimes[:, 1:].ravel()
    counts = np.zeros((5, 5))
    np.add.at(counts, (prev, nxt), 1)
    n_i = counts.sum(1, keepdims=True)
    p_hat = counts / n_i
    z = (p_hat - M2_P) / np.sqrt(M2_P * (1 - M2_P) / n_i)
    assert np.all(np.abs(z) < 4.5), np.round(z, 2)


def _runs(seq):
    """Lengths and states of complete runs (first and last, censored, runs dropped)."""
    change = np.flatnonzero(np.diff(seq)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(seq)]])
    lengths, states = ends - starts, seq[starts]
    return lengths[1:-1], states[1:-1]


def test_durations_geometric(regimes):
    lens, sts = zip(*(_runs(row) for row in regimes))
    lens, sts = np.concatenate(lens), np.concatenate(sts)
    for i in range(5):
        li = lens[sts == i]
        q = 1 - M2_P[i, i]
        mean, se = li.mean(), li.std(ddof=1) / np.sqrt(len(li))
        assert abs(mean - 1 / q) / se < 4, (i, mean, 1 / q)
        # goodness of fit of the geometric law on 1..9 and >= 10
        k = np.arange(1, 10)
        probs = np.concatenate([q * (1 - q) ** (k - 1), [(1 - q) ** 9]])
        obs = np.concatenate([[np.sum(li == kk) for kk in k], [np.sum(li >= 10)]])
        keep = probs * len(li) >= 5
        exp = probs[keep] * len(li)
        o = obs[keep]
        chi2 = ((o - exp) ** 2 / exp).sum() + 0.0
        p = stats.chi2.sf(chi2, df=keep.sum() - 1)
        assert p > 1e-3, (i, p)
