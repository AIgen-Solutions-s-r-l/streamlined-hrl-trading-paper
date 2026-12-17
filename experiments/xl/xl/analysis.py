"""Per-unit summaries and paired descriptive intervals (protocol XL, "Analysis").

The unit of analysis is (seed, path set); hours and episodes are never observations. For two arms
evaluated on the same units, the paired difference per unit is summarised by its mean and a 95 %
t-interval over units. The intervals are descriptive: no p-value, no multiplicity adjustment, no
significance, equivalence or superiority claim (item M4).
"""
from __future__ import annotations

import math

import numpy as np

from . import paths  # noqa: F401
from envs_xl.m1_interface import episode_metrics as m1_episode_metrics  # noqa: E402


def _cvar(x: np.ndarray, beta: float = 0.95) -> float:
    s = np.sort(np.asarray(x, float))
    n = len(s)
    if n == 0:
        return float("nan")
    k = math.ceil(beta * n - 1e-9)
    if k >= n:
        return float(s[-1])
    return float(((k - beta * n) * s[k - 1] + s[k:].sum()) / ((1.0 - beta) * n))


def episode_metrics(hi, v0: float) -> dict[str, np.ndarray]:
    """M1's metric definitions (envs_xl.m1_interface.episode_metrics, N assets) plus XL's
    opportunity cost of unfilled parents, ruin, mean gross exposure, and a divergence flag: an
    episode whose values, targets or actual weights are not all finite (a diverged policy can trade
    nothing and look like cash, so the final value alone does not reveal it)."""
    out = m1_episode_metrics(hi, v0)
    out["opp_bps"] = 1e4 * np.asarray(hi.opp, np.float64).sum(1) / v0
    out["ruined"] = np.asarray(hi.ruined, np.float64).max(1)
    out["gross"] = np.asarray(hi.gross, np.float64).mean(1)
    fin = lambda a: np.isfinite(np.asarray(a, np.float64)).reshape(a.shape[0], -1).all(1)  # noqa: E731
    bad = np.asarray(getattr(hi, "bad", np.zeros(np.shape(hi.value))), np.float64).max(1) > 0
    out["nonfinite"] = (~(fin(hi.value) & fin(hi.w_target) & fin(hi.w_actual)) | bad).astype(np.float64)
    return out


def unit_summary(ep: dict[str, np.ndarray]) -> dict[str, float]:
    """Mean over the unit's episodes of every metric, plus episode CVaR_0.95 of -net_return
    (Rockafellar-Uryasev, item C) across the unit's episodes. A non-finite (diverged) episode counts
    as a total loss (-100 %) in net return and episode CVaR, as in M1, is left out of the other
    means, and is reported (n_nonfinite)."""
    nr = np.asarray(ep["net_return"], float)
    bad = ~np.isfinite(nr) | (np.asarray(ep.get("nonfinite", np.zeros_like(nr))) > 0)

    def mean(v):
        v = np.asarray(v, float)
        m = np.isfinite(v) & ~bad
        return float(v[m].mean()) if m.any() else float("nan")
    out = {k: mean(v) for k, v in ep.items()}
    out["nonfinite"] = float(bad.mean())  # the failure fraction, over all episodes
    nr = np.where(bad, -1.0, nr)
    out["net_return"] = float(nr.mean())
    out["episode_cvar95"] = _cvar(-nr)
    out["n_episodes"] = int(len(nr))
    out["n_nonfinite"] = int(bad.sum())
    return out


def t_interval(d: np.ndarray) -> dict:
    from scipy import stats  # noqa: PLC0415
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    m = float(d.mean()) if n else float("nan")
    if n < 2:
        return dict(n=n, mean=m, sd=float("nan"), ci_low=float("nan"), ci_high=float("nan"))
    sd = float(d.std(ddof=1))
    q = float(stats.t.ppf(0.975, n - 1))
    return dict(n=n, mean=m, sd=sd, ci_low=m - q * sd / math.sqrt(n), ci_high=m + q * sd / math.sqrt(n))


def paired(units_a: dict, units_b: dict, metric: str) -> dict:
    """units_x: {(seed, set): summary}. Difference a - b on the units both have."""
    keys = sorted(set(units_a) & set(units_b))
    d = np.array([units_a[k][metric] - units_b[k][metric] for k in keys], float)
    ok = np.isfinite(d)
    return dict(units=[list(map(str, k)) for k, g in zip(keys, ok) if g],
                excluded_nonfinite=[list(map(str, k)) for k, g in zip(keys, ok) if not g],
                **t_interval(d[ok]))
