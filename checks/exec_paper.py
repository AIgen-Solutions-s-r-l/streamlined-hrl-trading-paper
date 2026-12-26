#!/usr/bin/env python
"""The execution study's numbers in the paper and in its results page, against the committed records.

Builds from the records every phrase of the paper's section (label sec:exec-study) that holds a number, finds each
phrase in the section, removes it, and fails if a digit is left: so no number of the section lacks a source here.
Numbers written as words are covered where a phrase holds them. Also checked: the futility check recomputed from the 36
fits, the ledger's totals, that the ledger opened no confirmation, the digest of the frozen protocol, the
sentences on the study in the paper's conclusion, and the table rows of docs/exec-study-results.md.
It cannot check wording: whether a sentence suggests a comparison of the two agents is for a reader to judge.

Records: results/exec-study/{freeze,selection,per_seed,analysis}.json, ledger.jsonl, runs/exec-E0/bench.json and runs/exec-E1a/manifest.json,
docs/exec-study-protocol.md (frozen), experiments/xl/tools/exec_sizing.json (the hand-written rule on the design stream).

usage (repository root): python checks/exec_paper.py      (standard library; writes checks/exec_paper.out)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "exec-study"
PROTOCOL = ROOT / "docs" / "exec-study-protocol.md"
WORD = {2: "two", 3: "three", 4: "four", 5: "five", 8: "eight", 9: "nine", 16: "sixteen"}
ORDINAL = {3: "third"}


def need(ok, what: str) -> None:
    if not ok:
        raise SystemExit(f"CHECK FAILED: {what}")


def flat(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def load(name: str) -> dict:
    return json.loads((S / name).read_text())


fr, sel, ps, an = (load(f"{k}.json") for k in ("freeze", "selection", "per_seed", "analysis"))
rows = [json.loads(x) for x in (S / "ledger.jsonl").read_text().splitlines() if x.strip()]
sizing = json.loads((ROOT / "experiments/xl/tools/exec_sizing.json").read_text())
proto = flat(PROTOCOL.read_text())
need(hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == fr["protocol_sha256"], "the protocol is the frozen one")

# --- the futility check, from the fits ------------------------------------------------------------
points, val = sel["tuning"]["points"], sel["tuning"]["validation"]
need(points == ps["tuning"]["points"] and val == ps["tuning"]["validation"], "selection.json against per_seed.json")
grid = [(r, h) for r in fr["tuning"]["learning_rates"] for h in fr["tuning"]["horizons_h"]]
seeds = fr["seeds"]["tune"]
fits = {(p["arm"], p["learning_rate"], p["horizon"], p["seed"]): p["is_bp"] for p in points if p["env"] == "positive"}
need(set(fits) == {(a, r, h, s) for a in "HF" for r, h in grid for s in seeds} and len(points) == len(fits), "the 36 fits")
need(not any(p["diverged"] for p in points), "no diverged fit")
rule = val["passive_first"] - val["belief"]
share = fr["tuning"]["futility_share"]
bar, gain, chosen = share * rule, {}, {}
for a in "HF":
    mean = {g: sum(fits[(a, *g, s)] for s in seeds) / len(seeds) for g in grid}
    chosen[a] = min(grid, key=lambda g: (mean[g], g[0], fr["tuning"]["horizons_h"][g[1]]))
    gain[a] = val["passive_first"] - mean[chosen[a]]
    need(abs(gain[a] - sel["futility"]["gain_bp"][a]) < 1e-9, f"the gain of {a}")
    need([dict(env="positive", arm=a, learning_rate=chosen[a][0], horizon=chosen[a][1])]
         == [x for x in sel["tuning"]["selected"] if x["arm"] == a], f"the point of {a}")
need(abs(bar - sel["futility"]["bar_bp"]) < 1e-9 and max(gain.values()) < bar and sel["futility"]["futile"], "futile")
need(sel["stop"] == ps["stop"] == an["stop"] == "futility", "the stop")
need(an["verdict"]["study"] == "uninformative" and an["verdict"]["reason"] == "futility", "the verdict")
need(min(fits.values()) > val["passive_first"], "no fit below the passive rule")
need(all(chosen[a][1] == max(fr["tuning"]["horizons_h"], key=fr["tuning"]["horizons_h"].get) for a in "HF"),
     "both points at the longest horizon")
dearer = {f"{-g:.1f}" for g in gain.values()}
need(len(dearer) == 1, "the two gains round to one number")
dearer = dearer.pop()
shares = [-100 * g / rule for g in gain.values()]
lo = int(min(shares))
need(all(lo < x < lo + 1 for x in shares), "both shares between the same two percentages")

# --- the ledger -----------------------------------------------------------------------------------
closed = [r for r in rows if "closes" in r]
e0 = [r for r in closed if r["config"]["job"] == "E0"]
usd, hours = sum(r["usd"] for r in closed), sum(r["gpu_hours"] for r in closed)
need({r["closes"] for r in closed} == {r["row_id"] for r in rows if r["status"] == "running"}, "every reservation is closed")
need([(r["config"]["job"], r["status"]) for r in closed]
     == [("E0", "failed"), ("E0", "failed"), ("E0", "ok"), ("E1a", "ok")], "the four runs")
need({r["kind"] for r in rows} == {"exploration"} and closed[-1]["outcome"]["fits_done"] == len(fits), "no opening row")
need(set(an["jobs"].values()) == {"not_opened"} and len(an["jobs"]) == 4, "four confirmation jobs, none opened")
cap = rows[0]["admission"]["cap_usd"]
# run_exec.py --stage bench makes reps + 1 consecutive updates (its median leaves out the first), in each run of E0. Only the
# bench.json of the run that passed is committed
bench = load("runs/exec-E0/bench.json")
need(set(bench["arms"]) == {"H", "F", "H-fixed", "F-belief"} and bench["n_envs"] == fr["fit"]["episodes_per_update"], "E0's speed measurement")

# --- phrases --------------------------------------------------------------------------------------
E, A, T = fr["environments"], fr["arms"]["parameters"], fr["tuning"]
need(E["negative"]["kappa_bp"] == E["positive"]["kappa_bp"] == sizing["kappa"] and E["default"]["kappa_bp"] == 0, "kappa")
need((sizing["period_h"], sizing["sigma"]) == (E["period_h"], E["signal_noise_sd"]), "the sizing's signal")
need("Every unit traded in an expensive hour" in proto and "(F about 1.4 times H)" in proto and len(fr["seeds"]["attribution"]) == 10, "the protocol's wording")
thousands = lambda n: f"{n:,}".replace(",", "{,}")  # noqa: E731
say = an["verdict"]["positive"]["say"][0]
design = sizing["kappas"]["80.0"]["gain"]["belief"]  # the hand-written rule against passive-first
mre = fr["analysis"]["min_relevant_effect_bp"]
hrs = fr["fit"]["simulated_h"]
need(round(hrs / 1e6) == 10 and hrs == fr["fit"]["updates"] * fr["fit"]["episodes_per_update"] * fr["fit"]["episode_h"], "hours")
n_r, n_h = WORD[len(T["learning_rates"])], WORD[len(T["horizons_h"])]
two = WORD[len(seeds)]
section = [
    f"in {WORD[E['expensive_h']]} hours of every {WORD[E['period_h']]}: each unit traded then costs "
    f"{E['positive']['kappa_bp']:.0f}~bp more",
    f"On {thousands(sizing['n_b'])} design episodes of the positive control it cost "
    f"{design:.2f}~bp less",
    f"{thousands(A['H'])} parameters", f"{thousands(A['F'])} parameters",
    "about 1.4 times as many for F",
    f"the hourly level keeps {T['upper_horizon_h']:.1f}~h",
    f"{n_r} learning rates by {n_h} horizons of the advantage estimator, {two} seeds each",
    f"10M simulated hours per fit; "
    f"lowest mean IS on {fr['evaluation']['validation_episodes']} validation episodes",
    f"Minimum relevant effect {mre:.2f}~bp",
    f"{len(fr['seeds']['confirmation'])} paired seeds for the main comparisons, ten for the attribution arms",
    rf"at least {100 * share:.0f}\% of what the hand-written rule gains over the passive rule",
    rf"exceed {100 * fr['analysis']['assay']['share']:.0f}\% of that gain",
    f"{cap:.0f}~USD, failed runs included",
    f"passed on its {ORDINAL[len(e0)]} run",
    f"smoke runs of two updates and in {WORD[len(e0)]} speed measurements of {WORD[bench['reps'] + 1]} consecutive updates per arm",
    f"on the positive control, {len(fits)} fits, none of which diverged",
    f"the {WORD[len(an['jobs'])]} confirmation jobs did not run",
    f"billed {usd:.2f}~USD, the failed runs included, for {hours:.1f} GPU-hours",
    f"the passive rule cost {val['passive_first']:.2f}~bp and the hand-written rule {val['belief']:.2f}, a gain of "
    f"{rule:.2f}~bp, so the bar was {bar:.2f}~bp",
    rf"each agent was about {dearer}~bp \emph{{dearer}} than the passive rule",
    rf"between $-{lo}\%$ and $-{lo + 1}\%$",
    f"None of the {len(fits)} fits had a lower shortfall than the passive rule",
    "``" + say.replace(" %", r"~\%") + "''",
    f"a grid of {WORD[len(grid)]} points with {two} seeds, 10M simulated hours or {fr['fit']['updates']} updates per fit",
    f"where a hand-written rule saves about {rule:.0f}~bp",
]
tex = flat((ROOT / "manuscript" / "paper.tex").read_text())
start = tex.index(r"\label{sec:exec-study}")
end = tex.index(r"\section{Conclusion}")
sec, conclusion = tex[start:end], tex[end:tex.index(r"\section*{Use of AI Tools}")]


def cut(x: str, text: str, where: str) -> str:
    """The text without the phrase, which must be there and not as part of a longer number."""
    pre, post = r"(?<![\w.,}])" if x[0].isalnum() else "", r"(?![\w])(?![.,]\d)" if x[-1].isalnum() else ""
    out, n = re.subn(pre + re.escape(x) + post, " ", text)
    need(n > 0, f"in {where}: {x!r}")
    return out


left = re.sub(r"\\(?:path|texttt|label|ref)\{[^}]*\}|p\{[\d.]+\\textwidth\}|\bv2\b", " ", sec)
for x in section:
    left = cut(x, left, "the paper's section")
need(not re.search(r"\d", left), f"a number without a source: {re.findall(r'.{0,40}[0-9].{0,40}', left)}")
cut(f"where a hand-written rule that uses the signal saves about {rule:.0f}~bp", conclusion, "the conclusion")

# --- the results page -----------------------------------------------------------------------------
doc = flat((ROOT / "docs" / "exec-study-results.md").read_text())
page = [
    f"| hand-written rule | {val['belief']:.2f} | {rule:+.2f} |", f"| passive rule | {val['passive_first']:.2f} | 0 |",
    f"| bar, {100 * share:.0f} % of the hand-written rule's gain | – | {bar:+.2f} |",
    *(f"| {n}, selected point | {val['passive_first'] - gain[a]:.2f} | {gain[a]:+.2f} |"
      for a, n in (("H", "hierarchy H"), ("F", "flat agent F"))),
    *(f"| `{r['closes'][:8]}` | {r['config']['job']} | {r['status']} | {r['config']['fits']} | {r['gpu_hours']:.2f} | "
      f"{r['usd']:.3f} |" for r in closed),
    f"| **total** | | | **{len(fits)}** | **{hours:.2f}** | **{usd:.3f}** |",
]
for x in page:
    need(x in doc, f"row in docs/exec-study-results.md: {x}")

out = ["The execution study in the paper: numbers rebuilt from the committed records",
       f"futility: passive rule {val['passive_first']:.4f} bp, hand-written rule {val['belief']:.4f}, gain {rule:.4f}, bar {bar:.4f}",
       f"gains at the selected points, not a comparison (protocol, Sections 4.2 and 9): H {gain['H']:.4f}, F {gain['F']:.4f}; futile",
       f"fits: {len(fits)}, diverged 0, cheaper than the passive rule 0",
       f"ledger: {len(closed)} runs, {usd:.3f} USD of {cap:.0f}, {hours:.4f} GPU-hours, no opening row",
       f"phrases found in the paper's section: {len(section)}; no other digit in it"]
out += [f"  {x}" for x in section]
out += [f"rows found in docs/exec-study-results.md: {len(page)}"]
(ROOT / "checks" / "exec_paper.out").write_text("\n".join(out) + "\n")
print("\n".join(out))
