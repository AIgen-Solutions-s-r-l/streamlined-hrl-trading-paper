"""Amendment A9 item 5: read a replica next to its original, from the merged files.
usage: python3 a9_read.py <original dir> <replica dir>   (needs numpy, scipy)"""
import json, sys
import numpy as np
from scipy import stats
O, R = sys.argv[1], sys.argv[2]
ao, ar = json.load(open(f"{O}/analysis.json")), json.load(open(f"{R}/analysis.json"))
po, pr = json.load(open(f"{O}/per_seed.json")), json.load(open(f"{R}/per_seed.json"))
so, sr = json.load(open(f"{O}/selection.json")), json.load(open(f"{R}/selection.json"))
ARMS = ["hrl2", "hrl3", "flat", "hrl2_no_eltra", "hrl2_no_skb"]
def tab(p, key):
    return {m: np.array([r[key] for r in sorted((r for r in p if r["method"] == m and r["scenario"] == "all"), key=lambda r: r["seed"])]) for m in {r["method"] for r in p}}
print("cost multiplier", ao["cost_multiplier"], ar["cost_multiplier"], "| imputed episodes", ao.get("imputed_episodes"), ar.get("imputed_episodes"))
print("selected learning rates  original:", {a: so[a]["lr"] for a in ARMS}); print("                         replica: ", {a: sr[a]["lr"] for a in ARMS})
print("\nH   comparison                 original: diff pp [t-CI] p_holm | replica: diff pp [t-CI] p_holm")
crd = {c["comparison"]: c for c in ar["comparisons"]}
for i, c in enumerate(ao["comparisons"]):
    d = crd[c["comparison"]]
    f = lambda x: f"{100*x['mean']:+.4f} [{100*x['ci_low']:+.3f},{100*x['ci_high']:+.3f}] boot [{100*x['bootstrap']['ci_low']:+.3f},{100*x['bootstrap']['ci_high']:+.3f}] p_holm {x['p_holm']:.3g}"
    ch = (c["p_holm"] < 0.05) != (d["p_holm"] < 0.05); sg = np.sign(c["mean"]) != np.sign(d["mean"])
    print(f"H{i+1} {c['comparison']:24s} {c['kind'][:5]} {f(c)} | {f(d)}  {'(a) HOLM DECISION CHANGES' if ch else ''} {'sign changes' if sg else ''}")
no, nr = tab(po, "net_return"), tab(pr, "net_return")
print("\nmean net return on test, pp per 30 days: original | replica | paired diff (replica - original), 90% t-interval, inside +-0.25?")
tq = stats.t.ppf(0.95, 19)
for m in ARMS:
    d = 100 * (nr[m] - no[m]); se = d.std(ddof=1) / np.sqrt(len(d)); lo, hi = d.mean() - tq * se, d.mean() + tq * se
    print(f"  {m:14s} {100*no[m].mean():+.4f} | {100*nr[m].mean():+.4f} | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  {'inside' if -0.25 < lo and hi < 0.25 else 'NOT inside'}  (c) positive mean: {nr[m].mean() > 0}")
for key in ("mean_weight", "turnover"):
    xo, xr = tab(po, key), tab(pr, key)
    print(f"\n{key}: original | replica | paired diff mean (sd)")
    for m in ARMS:
        d = xr[m] - xo[m]; print(f"  {m:14s} {xo[m].mean():.4f} | {xr[m].mean():.4f} | {d.mean():+.4f} ({d.std(ddof=1):.4f})")
fo, fr = tab(po, "mean_weight")["flat"], tab(pr, "mean_weight")["flat"]
print("\nflat: seeds with exposure > 0.99 / < 0.001   original", int((fo > .99).sum()), int((fo < .001).sum()), "| replica", int((fr > .99).sum()), int((fr < .001).sum()))
rules = [m for m in no if m not in ARMS]
print("rules identical in the merged per-seed means:", all(np.array_equal(no[m], nr[m]) for m in rules))
