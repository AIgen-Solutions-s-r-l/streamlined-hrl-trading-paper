#!/usr/bin/env python
"""The three replications of amendment A9 (consistent bars) next to their originals, read by the
criteria that A9 item 5 fixed before any of them ran (docs/protocol-m1.md; issue #95).

Input, committed: per_seed.json, analysis.json and selection.json of the six runs in results/m1/.
Recomputed here from the per-seed means: every estimate, t-interval, p, Holm-adjusted p, the 90%
interval of criterion (d) and every paired difference. Read from analysis.json: the bootstrap
intervals and the numbers of imputed episodes, which need the single episodes. The recomputed
statistics must agree with analysis.json or the script stops.

A9 item 5 asks for the criteria on the unrounded episodes of raw/test_shard*.pkl. Those are in two
GitHub releases, so that part is a second script, checks/m1_replica_a9_raw.py, which calls
`criteria` below on the raw episodes, recomputes the bootstrap, the selection, the integrity check
of item 4 and ELTRA's diagnostics, and stops if a merged file does not agree with the raw files.

Status (A9 item 3): the original campaigns stay the preregistered confirmatory results. No claim
is made, changed or withdrawn on the strength of a replica's p-value. The replica is also a fresh draw of
every training run, so a difference between two runs is not attributed to the bars alone.

usage: uv run --with numpy --with scipy python checks/m1_replica_a9.py
Writes checks/m1_replica_a9.out, and fails if a row of the paper's table (tab:m1-replica) does not
match these values.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "m1"
# (cost scale, original, replica); the first is the primary campaign, the only one with a verdict
CAMPAIGNS = ((1.0, "m1-campaign-2026-12-18", "replica-a9-primary"),
             (0.5, "m1-campaign-2026-12-18-cost0.5", "replica-a9-cost0.5"),
             (2.0, "m1-campaign-2026-12-18-cost2", "replica-a9-cost2"))
ARMS = ("hrl2", "hrl3", "flat", "hrl2_no_eltra", "hrl2_no_skb")
FAMILY = (("H1", "hrl2", "flat"), ("H2", "hrl2", "hrl3"), ("H3", "hrl2", "hrl2_no_eltra"),
          ("H4", "hrl2", "hrl2_no_skb"), ("H5", "hrl2", "buy_and_hold"))
MARGIN, RELEVANT, N = 0.25, 0.5, 20  # pp, pp, seeds
yes = lambda b: "yes" if b else "no"  # noqa: E731


def family(net: dict[str, np.ndarray]) -> dict[str, dict]:
    """H1-H5 on the endpoints of 20 seeds, in pp: two-sided paired t-tests, H2 one-sided against
    -0.25 pp, Holm over the five."""
    out = {}
    for h, a, b in FAMILY:
        d = net[a] - net[b]
        se = d.std(ddof=1) / np.sqrt(N)
        q = stats.t.ppf(0.975, N - 1)
        p = (stats.t.sf((d.mean() + MARGIN) / se, N - 1) if h == "H2"
             else 2 * stats.t.sf(abs(d.mean()) / se, N - 1))
        out[h] = dict(mean=d.mean(), sd=d.std(ddof=1), lo=d.mean() - q * se, hi=d.mean() + q * se, p=p)
    order = sorted(out, key=lambda h: out[h]["p"])
    running = 0.0
    for i, h in enumerate(order):
        running = max(running, min(1.0, (5 - i) * out[h]["p"]))
        out[h]["holm"] = running
    return out


def criteria(o: dict[str, np.ndarray], r: dict[str, np.ndarray], say) -> dict[str, bool]:
    """(a) to (d) of A9 item 5 on the endpoints (pp) of the original and of the replica."""
    fo, fr = family(o), family(r)
    a = [h for h in fo if (fo[h]["holm"] < 0.05) != (fr[h]["holm"] < 0.05)]
    say(f"   (a) Holm decision at 0.05 changes for any of H1 to H5: {yes(a)}")
    for h in fo:
        say(f"       {h}: adjusted p {fo[h]['holm']:.3g} -> {fr[h]['holm']:.3g}; below 0.05: "
            f"{yes(fo[h]['holm'] < 0.05)} -> {yes(fr[h]['holm'] < 0.05)}{'   CHANGES' if h in a else ''}")
    b = [h for h in ("H2", "H5") if np.sign(fo[h]["mean"]) != np.sign(fr[h]["mean"])]
    say(f"   (b) sign of the estimate changes for H2 or H5: {yes(b)}")
    for h in ("H2", "H5"):
        say(f"       {h}: {fo[h]['mean']:+.4f} -> {fr[h]['mean']:+.4f} pp")
    c = [m for m in ARMS if r[m].mean() > 0]
    say(f"   (c) a learned arm of the replica has a positive mean net return: {yes(c)}")
    say("       " + ", ".join(f"{m} {r[m].mean():+.4f}" for m in ARMS) + " pp")
    rows, d = [], []
    q = stats.t.ppf(0.95, N - 1)
    for m in ARMS:
        x = r[m] - o[m]
        half = q * x.std(ddof=1) / np.sqrt(N)
        lo, hi = x.mean() - half, x.mean() + half
        inside = -MARGIN < lo and hi < MARGIN
        d += [] if inside else [m]
        rows.append(f"       {m:<14}{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] pp, inside: {yes(inside)}")
    say(f"   (d) for a learned arm, replica minus original is not shown to be inside +-0.25 pp: {yes(d)}")
    say("       mean of the per-seed paired difference in net return and its 90% t-interval")
    for row in rows:
        say(row)
    return dict(a=bool(a), b=bool(b), c=bool(c), d=bool(d))


def verdict(res: dict[str, bool], cost: float, say) -> None:
    held = ", ".join(f"({k})" for k in res if res[k]) or "none"
    if cost == 1.0:
        say(f"   VERDICT (primary campaign): "
            f"{'MATERIALLY DIFFERENT' if any(res.values()) else 'agrees with the original on (a) to (d)'}; "
            f"criteria that hold: {held}")
    else:
        say(f"   Descriptive reading, outside the verdict; criteria that hold: {held}")


def load(run: str) -> dict:
    d = RESULTS / run
    rows = {(r["method"], r["seed"]): r for r in json.loads((d / "per_seed.json").read_text())
            if r["scenario"] == "all"}
    methods = sorted({m for m, _ in rows})
    assert sorted(rows) == [(m, s) for m in methods for s in range(N)], run
    get = lambda k, f=1.0: {m: f * np.array([rows[m, s][k] for s in range(N)]) for m in methods}  # noqa: E731
    sel = json.loads((d / "selection.json").read_text())
    return dict(net=get("net_return", 100.0), weight=get("mean_weight"), turnover=get("turnover"),
                analysis=json.loads((d / "analysis.json").read_text()), lr={m: sel[m]["lr"] for m in ARMS})


def close(x: float, y: float) -> bool:
    return abs(x - y) <= 1e-9 * max(abs(x), abs(y)) + 1e-12


def check_analysis(run: dict) -> dict[str, dict]:
    """The recomputed family; stops if analysis.json disagrees. Adds its bootstrap intervals."""
    fam = family(run["net"])
    for (h, a, b), c in zip(FAMILY, run["analysis"]["comparisons"], strict=True):
        assert c["comparison"] == f"{a} vs {b}"
        p = c["noninferiority"]["p"] if h == "H2" else c["p"]
        for mine, theirs in ((fam[h]["mean"], 100 * c["mean"]), (fam[h]["lo"], 100 * c["ci_low"]),
                             (fam[h]["hi"], 100 * c["ci_high"]), (fam[h]["sd"], 100 * c["sd"])):
            assert close(mine, theirs), (h, mine, theirs)
        assert abs(fam[h]["p"] / p - 1) < 1e-6 and abs(fam[h]["holm"] / c["p_holm"] - 1) < 1e-6, h
        assert (fam[h]["holm"] < 0.05) == (c["p_holm"] < 0.05), h  # A9: for the cost campaigns p_holm decides
        fam[h]["blo"], fam[h]["bhi"] = (100 * c["bootstrap"][k] for k in ("ci_low", "ci_high"))
    return fam


def tex_rows(o: dict, r: dict, fo: dict, fr: dict) -> list[str]:
    """The rows of the paper's table of the replication (Table 11), rounded from the values above."""
    def p_(x: float) -> str:
        if x < 1e-4:
            m, e = f"{x:.0e}".split("e")
            return rf"${m}\times10^{{{int(e)}}}$"
        return f"{x:.4f}"

    tex, rows = lambda m: m.replace("_", r"\_"), []  # noqa: E731
    for h, a, b in FAMILY:
        for name, f in (("original", fo[h]), ("replica", fr[h])):
            label = f"{h} {tex(a)} vs {tex(b)}{' (NI)' if h == 'H2' else ''}" if name == "original" else ""
            rows.append(f"{label} & {name} & ${f['mean']:+.4f}$ & $[{f['lo']:+.4f}, {f['hi']:+.4f}]$ & "
                        f"$[{f['blo']:+.4f}, {f['bhi']:+.4f}]$ & {p_(f['holm'])} \\\\")
    q = stats.t.ppf(0.95, N - 1) / np.sqrt(N)
    for m in ARMS:
        x = r["net"][m] - o["net"][m]
        e = {1e-3: "$10^{-3}$", 3e-4: r"$3\cdot10^{-4}$", 1e-4: "$10^{-4}$"}[o["lr"][m]]
        pair = lambda k, f: " / ".join(format(z[k][m].mean(), f) for z in (o, r))  # noqa: B023, E731
        rows.append(f"{tex(m)} & {e} & ${o['net'][m].mean():+.4f}$ / ${r['net'][m].mean():+.4f}$ & ${x.mean():+.4f}$ "
                    f"$[{x.mean() - q * x.std(ddof=1):+.4f}, {x.mean() + q * x.std(ddof=1):+.4f}]$ & "
                    f"{pair('weight', '.3f')} & {pair('turnover', '.2f')} \\\\")
    return rows


def main() -> None:
    lines: list[str] = []
    say = lambda s="": lines.append(s)  # noqa: E731
    say("The replications of amendment A9 (consistent bars) next to their originals. Test split, 20 seeds, 5,120 episodes per seed.")
    say("pp = percentage points of 30-day net return. A sensitivity analysis decided after the original outcomes: the originals")
    say("stay the preregistered confirmatory results, and a difference between two runs mixes the bars with a fresh training draw.")
    for cost, orig, repl in CAMPAIGNS:
        o, r = load(orig), load(repl)
        assert o["analysis"]["cost_multiplier"] == r["analysis"]["cost_multiplier"] == cost
        assert json.loads((RESULTS / repl / "config.json").read_text())["bars"] == "consistent"
        fo, fr = check_analysis(o), check_analysis(r)
        say()
        say(f"=== COST SCALE {cost:g} ({'primary campaign' if cost == 1.0 else 'sensitivity, descriptive'}): {orig} | {repl}")
        say()
        say("1. SELECTED LEARNING RATES (validation), original | replica")
        say("   " + ", ".join(f"{m} {o['lr'][m]:g} | {r['lr'][m]:g}" for m in ARMS) + f"; all equal: {yes(o['lr'] == r['lr'])}")
        for name, x in (("original", o), ("replica", r)):
            say(f"   imputed test episodes, {name}: {sum(x['analysis']['imputed_episodes'].values())} in "
                f"{len(x['analysis']['imputed_episodes'])} methods")
        say()
        say("2. H1 TO H5, pp")
        say(f"   {'':<34}{'estimate':>9}{'sd':>9}   {'95% t-interval':<20}{'95% bootstrap':<20}{'p':>9}{'p (Holm)':>10}")
        for h, a, b in FAMILY:
            for name, f in (("original", fo[h]), ("replica", fr[h])):
                t, bo = (f"[{f[x]:+.4f}, {f[y]:+.4f}]" for x, y in (("lo", "hi"), ("blo", "bhi")))
                label = f"{h} {a} vs {b}" if name == "original" else ""
                say(f"   {label:<25}{name:<9}{f['mean']:>+9.4f}{f['sd']:>9.4f}   {t:<20}{bo:<20}{f['p']:>9.2g}{f['holm']:>10.3g}")
        say()
        say("3. CRITERIA (a) TO (d) OF A9 ITEM 5, original -> replica")
        verdict(criteria(o["net"], r["net"], say), cost, say)
        say()
        say("4. LEARNED ARMS: original, replica, per-seed paired difference (replica minus original): mean (sd) [min, max]")
        for key, name in (("net", "net return, pp"), ("weight", "mean exposure"), ("turnover", "turnover per episode")):
            say(f"   {name}")
            for m in ARMS:
                x = r[key][m] - o[key][m]
                say(f"     {m:<14}{o[key][m].mean():>+9.4f}{r[key][m].mean():>+9.4f}   {x.mean():+.4f} ({x.std(ddof=1):.4f}) "
                    f"[{x.min():+.4f}, {x.max():+.4f}]")
        rules = [m for m in o["net"] if m not in ARMS]
        assert len(rules) == 7
        say(f"   the seven methods without training: per-seed means of the three quantities identical in the two runs: "
            f"{yes(all(np.array_equal(o[k][m], r[k][m]) for k in ('net', 'weight', 'turnover') for m in rules))}")
        say()
        say("5. PER-SEED PAIRED DIFFERENCES, replica minus original")
        say(f"   {'':>4}" + "".join(f"  {n:<44}" for n in ("net return, pp", "mean exposure", "turnover per episode")))
        short = dict(hrl2="hrl2", hrl3="hrl3", flat="flat", hrl2_no_eltra="no_eltra", hrl2_no_skb="no_skb")
        say(f"   {'seed':>4}" + "".join(" " + "".join(f"{short[m]:>9}" for m in ARMS) for _ in range(3)))
        for s in range(N):
            say(f"   {s:>4}" + "".join(" " + "".join(f"{r[k][m][s] - o[k][m][s]:>+9.4f}" for m in ARMS)
                                       for k in ("net", "weight", "turnover")))
        say()
        say("6. THE FLAT AGENT'S EXPOSURE MODES (seeds) AND H1")
        mode = {}
        for name, x in (("original", o), ("replica", r)):
            w, d = x["weight"]["flat"], x["net"]["hrl2"] - x["net"]["flat"]
            low, high = w < 0.001, w > 0.99
            mode[name] = np.where(low, "low", np.where(high, "high", "between"))
            groups = [("below 0.1%", low), ("above 99%", high), ("between", ~(low | high))]
            say(f"   {name:<9}" + "; ".join(f"{g}: {k.sum()}" + (f" (mean H1 difference {d[k].mean():+.4f} pp)" if k.any() else "")
                                            for g, k in groups)
                + "".join(f"; seed {s} at {100 * w[s]:.3f}%" for s in np.flatnonzero(~(low | high))))
            dw = x["weight"]["hrl2"] - w
            say(f"   {'':<9}correlation over seeds of the H1 difference with the difference in mean exposure: {np.corrcoef(dw, d)[0, 1]:+.2f}")
        moved = np.flatnonzero(mode["original"] != mode["replica"])
        say("   seeds in another group in the replica: " + (", ".join(
            f"{s} ({100 * o['weight']['flat'][s]:.3f}% -> {100 * r['weight']['flat'][s]:.3f}%)" for s in moved) or "none"))
        if cost == 1.0:
            say()
            say("7. THE SIZE OF H1 against the minimum relevant effect of 0.5 pp")
            for name, f in (("original", fo["H1"]), ("replica", fr["H1"])):
                say(f"   {name:<9}{f['mean']:+.4f} pp, {100 * f['mean'] / RELEVANT:.1f}% of 0.5 pp, {RELEVANT - f['mean']:.3f} pp below it; upper limits "
                    f"{f['hi']:+.3f} (t), {f['bhi']:+.3f} (bootstrap); bootstrap interval contains zero: {yes(f['blo'] <= 0 <= f['bhi'])}")
            rows = tex_rows(o, r, fo, fr)
    (ROOT / "checks" / "m1_replica_a9.out").write_text("\n".join(x.rstrip() for x in lines) + "\n")
    print("\n".join(lines))
    paper = (ROOT / "manuscript" / "paper.tex").read_text().splitlines()
    missing = [x for x in rows if x.strip() not in {y.strip() for y in paper}]
    if missing:
        raise SystemExit("rows of the paper's table that do not match these values:\n" + "\n".join(missing))


if __name__ == "__main__":
    main()
