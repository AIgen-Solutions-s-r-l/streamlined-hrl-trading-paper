#!/usr/bin/env python
"""H1 of the controlled comparison by the exposure of the flat agent, and an accounting reconstruction
per method (external review of 2026-12-24, R3). Post hoc and descriptive: the two groups were defined
after the outcomes, and no test is made on them.

1. Mean exposure of the flat agent by seed (mean portfolio weight over the 5,120 test episodes), the
   number of seeds near each extreme, and the mean H1 difference within each group.
2. The Holm-adjusted p of H1 when each seed is left out in turn from all five comparisons.
3. Gross return, costs and net return per method, in basis points of initial capital: gross = net +
   spread + impact + fees of the orders actually sent. With no costs the agents would have sent
   other orders, so gross is not the return of a run without costs.

Input, committed: results/m1/m1-campaign-2026-12-18/per_seed.json (primary campaign, test set).
Ported from verifica/verifica_m1.py and verifica/diagnostica.py of the external review (branch
codex/hrl-v2-review-2026-12-24). diagnostica.py also checked that these per-seed means equal the
means over the episodes of the release archive.

usage: uv run --with numpy --with scipy python checks/m1_exposure_modes.py
Writes checks/m1_exposure_modes.out.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "results" / "m1" / "m1-campaign-2026-12-18"
ARMS = ("hrl2", "flat", "hrl3", "hrl2_no_eltra", "hrl2_no_skb", "buy_and_hold")  # H1..H5 against the first
SEEDS = range(20)
lines: list[str] = []


def say(s: str = "") -> None:
    lines.append(s)


rows = {(r["method"], r["seed"]): r for r in json.loads((CAMPAIGN / "per_seed.json").read_text())
        if r["scenario"] == "all"}
get = lambda m, k: np.array([rows[m, s][k] for s in SEEDS])  # noqa: E731
net = 100 * np.stack([get(m, "net_return") for m in ARMS])  # pp


def holm(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H1, H3-H5 two-sided, H2 one-sided with margin 0.25 pp, paired by seed; Holm over the five."""
    d = returns[0] - returns[1:]
    n = returns.shape[1]
    t = (d.mean(1) + np.array([0, .25, 0, 0, 0])) / (d.std(1, ddof=1) / np.sqrt(n))
    p = 2 * stats.t.sf(np.abs(t), n - 1)
    p[1] = stats.t.sf(t[1], n - 1)
    order = p.argsort()
    adj = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(5, 0, -1)))
    return d.mean(1), adj[np.argsort(order)]


diff, adj = holm(net)
say("Primary campaign, test set, 20 seeds. Post hoc and descriptive.")
say()
say("1. THE FLAT AGENT BY SEED: mean exposure")
w = get("flat", "mean_weight")
order = np.argsort(w)
say("   " + ", ".join(f"s{i} {100 * w[i]:.3f}%" for i in order))
low, high = w < 0.001, w > 0.99
assert np.all(low | high), "every seed is in one of the two groups"
say(f"   below 0.1%: {low.sum()} seeds; above 99%: {high.sum()} seeds; mean over the 20 seeds {100 * w.mean():.1f}%, "
    f"nearest seed {100 * np.abs(w - w.mean()).min():.1f} percentage points away")
d1 = net[0] - net[1]
say(f"   H1 (hrl2 minus flat), all seeds {d1.mean():+.4f} pp, Holm-adjusted p {adj[0]:.4f}")
for name, m in (("below 0.1%", low), ("above 99%", high)):
    say(f"   seeds with flat {name}: mean H1 difference {d1[m].mean():+.4f} pp "
        f"(range {d1[m].min():+.4f} to {d1[m].max():+.4f}); mean exposure of hrl2 {100 * get('hrl2', 'mean_weight')[m].mean():.1f}%")
say(f"   mean net return of flat: {net[1][low].mean():+.4f} pp below 0.1%, {net[1][high].mean():+.4f} pp above 99%")
say()
say("2. H1 WITH EACH SEED LEFT OUT IN TURN (from all five comparisons)")
loo = [holm(np.delete(net, i, axis=1)) for i in SEEDS]
ps, ds = np.array([x[1][0] for x in loo]), np.array([x[0][0] for x in loo])
say(f"   difference {ds.min():+.3f} to {ds.max():+.3f} pp; Holm-adjusted p {ps.min():.3f} to {ps.max():.3f}, "
    f"below 0.05 in {(ps < .05).sum()} of 20")
say()
say("3. ACCOUNTING PER METHOD, basis points of initial capital, mean over seeds")
say(f"   {'method':<20}{'gross':>10}{'costs':>10}{'net':>10}")
for m in ("hrl2", "hrl3", "flat", "hrl2_no_eltra", "hrl2_no_skb", "buy_and_hold", "mean_reversion_z2"):
    n_ = 1e4 * get(m, "net_return").mean()
    c = sum(get(m, k) for k in ("spread_bps", "impact_bps", "fee_bps")).mean()
    say(f"   {m:<20}{n_ + c:>+10.2f}{c:>10.2f}{n_:>+10.2f}")
say("   learned arms with a negative net return: "
    f"{int((net[:5] < 0).sum())} of 100 seed-arm pairs")

(ROOT / "checks" / "m1_exposure_modes.out").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
