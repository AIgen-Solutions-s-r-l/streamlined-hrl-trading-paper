"""Seed-level paired analysis for the M1 protocol (docs/protocol-m1.md, Sections 6-8).

Statistical unit: the training seed. For each method and seed the endpoint is the mean over the
frozen test episodes (all scenarios); methods are paired by seed (same ELTRA seed, same training
data stream, same test episodes). Hours are never treated as observations.

  paired_t            two-sided paired t-test and 95% t-interval on per-seed differences.
  noninferiority      one-sided test of H0: mean difference <= -margin (margin fixed in advance).
  crossed_bootstrap   percentile CI of the mean difference resampling seeds and test episodes
                      (within scenarios) independently (crossed design: both are random).
  holm                Holm step-down adjustment over a declared family.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _degenerate(d: np.ndarray) -> bool:
    """All per-seed differences equal (up to rounding): the t statistic is meaningless."""
    return bool(np.allclose(d, d[0], rtol=1e-9, atol=1e-15))


def paired_t(diff: np.ndarray) -> dict:
    d = np.asarray(diff, float)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return dict(n=n, mean=m, sd=float("nan"), t=float("nan"), p=float("nan"),
                    ci_low=float("nan"), ci_high=float("nan"))
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    if _degenerate(d):  # identical differences: no evidence from a zero difference
        return dict(n=n, mean=m, sd=sd, t=float("nan"), p=1.0 if m == 0 else float("nan"),
                    ci_low=m, ci_high=m, degenerate=True)
    t = m / se
    p = float(2 * stats.t.sf(abs(t), n - 1))
    return dict(n=n, mean=m, sd=sd, t=float(t), p=p, ci_low=m - q * se, ci_high=m + q * se)


def noninferiority(diff: np.ndarray, margin: float) -> dict:
    """H0: mu_diff <= -margin vs H1: mu_diff > -margin (diff = new - reference, higher better)."""
    d = np.asarray(diff, float)
    n = len(d)
    if n < 2:
        return dict(n=n, margin=margin, p=float("nan"), lower_95_one_sided=float("nan"))
    se = d.std(ddof=1) / np.sqrt(n)
    if _degenerate(d):  # identical differences: no inference; never "establish" non-inferiority
        return dict(n=n, margin=margin, p=float("nan"), lower_95_one_sided=float(d.mean()),
                    degenerate=True)
    t = (d.mean() + margin) / se
    p = float(stats.t.sf(t, n - 1))
    lower = float(d.mean() - stats.t.ppf(0.95, n - 1) * se)
    return dict(n=n, margin=margin, p=p, lower_95_one_sided=lower)


def crossed_bootstrap(a: np.ndarray, b: np.ndarray, strata: np.ndarray | None = None,
                      n_boot: int = 2000, seed: int = 0) -> dict:
    """a, b: [seeds, episodes] outcomes of two methods on the same seeds and episodes.
    Episodes are resampled within strata (scenarios), so every replicate keeps the equal
    scenario weights of the primary endpoint."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    s, e = d.shape
    strata = np.zeros(e, int) if strata is None else np.asarray(strata)
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        si = rng.integers(0, s, s)
        ei = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        out[i] = d[np.ix_(si, ei)].mean()
    return dict(mean=float(d.mean()), ci_low=float(np.quantile(out, 0.025)),
                ci_high=float(np.quantile(out, 0.975)), n_seeds=s, n_episodes=e)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = [k for k in pvals if np.isfinite(pvals[k])]
    order = sorted(keys, key=lambda k: pvals[k])
    m = len(order)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    for k in pvals:
        adj.setdefault(k, float("nan"))
    return adj
