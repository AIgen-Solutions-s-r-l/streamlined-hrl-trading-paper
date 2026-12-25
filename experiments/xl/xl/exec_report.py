"""Report of the execution study: `analysis.json`, `report.md`, `per_seed.svg` from `exec_analysis.analyse`'s
result. It formats and decides nothing: every number and sentence comes from the result."""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import exec_analysis as EA

NULL = {"positive_superiority": "D+ = 0", "positive_equivalence": "abs(D+) >= {m:g}",
        "negative_equivalence": "abs(D-) >= {m:g}", "default_superiority": "D0 = 0",
        "default_equivalence": "abs(D0) >= {m:g}", "contrast": "D+ - D- = 0"}
ENV = {"positive": "Positive control", "negative": "Negative control", "default": "Default market",
       "contrast": "Positive minus negative"}


def num(x, d: int = 2, sign: bool = False) -> str:
    return "-" if x is None else f"{x:{'+' if sign else ''}.{d}f}"


def ci(c: dict | None) -> str:
    return "-" if c is None or c["low"] is None else f"{c['mean']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}]"


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def differences(ps: dict) -> dict[str, list[float]]:
    d = {e: EA.differences(ps, e).tolist() for e in EA.FZ.ENVS if e in ps["environments"]}
    if {"positive", "negative"} <= set(d):
        d["contrast"] = [a - b for a, b in zip(d["positive"], d["negative"])]
    return d


def report(res: dict, ps: dict, fr: dict) -> str:
    L: list[str] = ["# Execution study: hierarchy against flat agent", ""]
    if res["kind"] != "confirmation":
        L += [f"**NOT A RESULT: the input is {res['kind']}.**", ""]
    v, an = res["verdict"], fr["analysis"]
    L += [f"Protocol: `docs/exec-study-protocol.md`. D is IS(flat) minus IS(hierarchy), in bp of arrival notional; "
          f"positive means that the hierarchy is cheaper. Unit: the seed (up to {len(fr['seeds']['confirmation'])}). "
          f"Starting pace: `{res['start']}`.", ""]
    if "digests" in res:
        L += [f"- {k}: `{x}`" for k, x in res["digests"].items() if k != "changed_since_freeze"]
        c = res["digests"]["changed_since_freeze"]
        L += [f"- changed since the freeze: {', '.join(c)}. After the opening this needs a dated amendment "
              "(Section 11)." if c else "- protocol and code are the frozen ones", ""]
    L += ["## Verdict (Section 9)", "", f"Study: **{v['study']}**" + (f" ({v['reason']})" if v["reason"] else ""), ""]
    for e in EA.FZ.ENVS:
        if e in v:
            L += [f"**{ENV[e]}: {v[e]['row'].replace('_', ' ')}.** " + " ".join(v[e]["say"]), "",
                  "The paper may not say: " + "; ".join(f'"{x}"' for x in v[e]["may_not_say"]) + ".", ""]
    L += ["Jobs: " + ", ".join(f"{k} {x}" for k, x in res["jobs"].items()) + ".", ""]
    if ps["dropped_arms"]:
        L += [f"Attribution arms without an eligible grid point, dropped: {', '.join(ps['dropped_arms'])}.", ""]

    if res["assay"]:
        s = res["assay"]
        L += ["## Step 1: assay sensitivity", "",
              f"The hand-written rule gains {ci(s['rule_gain'])} bp over passive-first. Bar: "
              f"{100 * an['assay']['share']:g} % of it. One-sided paired t-tests, Holm at {an['alpha']:g}: "
              f"**{'passed' if s['passed'] else 'not passed'}**.", ""]
        L += table(["Arm", "Gain over passive-first, 95 % interval", "Share of the rule's gain", "Above the bar",
                    "p", "level", "rejected"],
                   [[a, ci(x["gain"]), f"{100 * x['share_of_rule']:.0f} %", ci(x["above_bar"]), f"{x['p']:.2g}",
                     f"{x['level']:.4g}", "yes" if x["rejected"] else "no"] for a, x in s["arms"].items()])
    if res["estimates"]:
        L += ["## Step 2: the comparisons", "", "95 % t-intervals, not adjusted for multiplicity:", ""]
        L += table(["Environment", "D, bp", "SD over seeds", "Seeds", "Seeds with a diverged fit"],
                   [[ENV[e], ci(c), num(c["sd"]), c["n"], EA.diverged(ps, e) if e != "contrast" else "-"]
                    for e, c in res["estimates"].items()])
    if res["family"]:
        f = res["family"]
        L += [f"Holm at familywise {f['alpha']:g} with Shaffer's divisors {f['divisors']} ({len(f['nulls'])} nulls):",
              ""]
        L += table(["Null hypothesis", "p", "Level at which it was decided", "Rejected",
                    "Interval at that level (equivalence)"],
                   [[NULL[k].format(m=h.get("margin_bp", 0)), f"{h['p']:.2g}" + ("" if h["tested"] else " (set)"),
                     f"{h['level']:.4g}", "yes" if h["rejected"] else "no",
                     f"{100 * h['interval']['level']:.4g} %: {ci(h['interval'])}" if "interval" in h else "-"]
                    for k, h in f["nulls"].items()])
        c = f["nulls"]["contrast"]
        if c["rejected"]:
            L += [f"The contrast is found, with mean {c['mean']:+.2f} bp. Section 9 gives it a sentence only next to a "
                  "better recipe on the positive control and with the same sign.", ""]
    elif res["estimates"]:
        L += ["No test of Step 2 was made: the study is uninformative.", ""]
    L += descriptive(res, fr)
    L += tuning(res, ps)
    if res["estimates"]:
        L += ["## Every per-seed value", "", "![D per seed](per_seed.svg)", ""]
        for e, d in ps["environments"].items():
            D = EA.differences(ps, e)
            refs = list(d["references"])
            L += [f"{ENV[e]}, IS in bp (`*`: diverged, carries the immediate rule's IS):", ""]
            L += table(["Seed", "H", "F", "D", *refs],
                       [[s, *(num(d["arms"][a]["is_bp"][i]) + ("*" if d["arms"][a]["diverged"][i] else "")
                              for a in ("H", "F")), num(D[i], sign=True), *(num(d["references"][r][i]) for r in refs)]
                        for i, s in enumerate(d["seeds"])])
        if at := ps["attribution"]:
            L += ["Attribution arms, positive control, IS in bp:", ""]
            L += table(["Seed", *at["arms"]],
                       [[s, *(num(r["is_bp"][i]) + ("*" if r["diverged"][i] else "") for r in at["arms"].values())]
                        for i, s in enumerate(at["seeds"])])
    return "\n".join(L).rstrip() + "\n"


def descriptive(res: dict, fr: dict) -> list[str]:
    ds = res["descriptive"]
    if not ds["environments"]:
        return []
    L = ["## Descriptive, no test", "", "Means over the seeds whose fit did not diverge, except the IS and the gain, "
         "where a diverged seed counts with the immediate rule's IS. Intervals are 95 %, not adjusted.", ""]
    for e, d in ds["environments"].items():
        L += [f"### {ENV[e]}", ""]
        rows = [[a, num(x["is_bp"]), ci(x["gain"]), f"{100 * x['share_of_rule']:.0f} %" if x.get("share_of_rule") is not None else "-",
                 x["n"]] for a, x in d["arms"].items()]
        G = d["references"].get("belief", {}).get("gain", {}).get("mean") if e == "positive" else None
        rows += [[f"*{r}*", num(x["is_bp"]), ci(x["gain"]), f"{100 * x['gain']['mean'] / G:.0f} %" if G and G > 0 else "-",
                  x["gain"]["n"]] for r, x in d["references"].items()]
        L += table(["Arm or *rule*", "IS", "Gain over passive-first", "Share of the hand-written rule's gain", "Seeds"],
                   rows)
        show = {"expensive_share": "Expensive hours' share", "upper_share_b_above": "Upper level's share, b > 0.5",
                "upper_share_b_below": "b < 0.5"}
        cols = [k for k in show if any(k in x for x in d["arms"].values())]
        L += table(["Arm", "Cost", "Timing", "Surcharge", *(f"{k} h" for k in EA.DEADLINES), *(show[k] for k in cols)],
                   [[a, *(num(x[k]["mean"]) for k in EA.PARTS), *(num(x["by_deadline_bp"][k]["mean"])
                                                                  for k in EA.DEADLINES),
                     *(num(x[k]["mean"], 3) if k in x else "-" for k in cols)] for a, x in d["arms"].items()])
        L += table(["Arm", "Diverged seeds", "Infrastructure retries", "Episodes with a non-positive price",
                    "Episodes at the gross cap"],
                   [[a, x["diverged"], *(x[k] for k in EA.COUNTS)] for a, x in d["arms"].items()])
        if use := {a: x["use_of_signal"] for a, x in d["arms"].items() if "use_of_signal" in x}:
            L += ["Use of the signal (IS with the negative control's signal minus IS with the true one): "
                  + "; ".join(f"{a} {ci(c)} (n = {c['n']})" for a, c in use.items()) + ".", ""]
        if e == "negative":
            L += ["Gain over passive-first where the signal carries no information: "
                  + "; ".join(f"{a} {ci(x['gain'])}" for a, x in d["arms"].items()) + ".", ""]
    if ds["attribution"]:
        L += ["### Attribution arms, positive control", "", "IS of the arm minus IS of its base arm on the same seeds "
              "(positive: the arm is dearer).", ""]
        L += table(["Arm", "Base", "Difference", "Seeds", "Diverged"],
                   [[a, x["base"], ci(x["difference"]) if x["difference"] else "no comparison",
                     x["difference"]["n"] if x["difference"] else "-", x["diverged"]]
                    for a, x in ds["attribution"].items()])
    return L


def tuning(res: dict, ps: dict) -> list[str]:
    L = ["## Tuning", "", "Validation IS in bp, final checkpoint, by tuning seed.", ""]
    cells: dict = {}
    for p in ps["tuning"]["points"]:
        cells.setdefault((p["env"], p["arm"], p["learning_rate"], p["horizon"]), {})[p["seed"]] = p["is_bp"]
    sel = {(s["env"], s["arm"], s["learning_rate"], s["horizon"]): s["at_edge"] for s in res["selected"]}
    rows = []
    for k, c in cells.items():
        mark = "" if k not in sel else "selected" + (f", at the grid's edge in {' and '.join(sel[k])}" if sel[k] else "")
        rows.append([*k[:2], f"{k[2]:g}", k[3], *(num(c[s]) if c[s] is not None else "diverged" for s in sorted(c)),
                     mark])
    return L + table(["Environment", "Arm", "Learning rate", "T, h", "First seed", "Second seed", ""], rows)


# ------------------------------------------------------------------------------------------------
# Plot: one dot per seed and row, the mean with its 95 % interval, zero and the margins
# ------------------------------------------------------------------------------------------------
INK, SOFT, GRID, DOT = "#191919", "#666666", "#e3e3e3", "#257de0"


def _ticks(lo: float, hi: float) -> list[float]:
    raw = (hi - lo) / 6
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 5, 10) if s * mag >= raw)
    return [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def plot(res: dict, ps: dict, fr: dict) -> str:
    D = differences(ps)
    margins = {h["env"]: h["margin_bp"] for h in fr["analysis"]["nulls"].values() if h["kind"] == "equivalence"}
    vals = [0.0, *(x for v in D.values() for x in v), *(s * m for e, m in margins.items() if e in D for s in (-1, 1)),
            *(res["estimates"][e][k] for e in D for k in ("low", "high"))]
    lo, hi = min(vals), max(vals)
    pad = 0.04 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    lane, left, width, top = 6, 190, 620, 64
    n = len(fr["seeds"]["confirmation"])
    row_h = lane * n + 44
    W, H = left + width + 24, top + row_h * len(D) + 44

    def X(v):
        return left + width * (v - lo) / (hi - lo)

    def text(x, y, s, size=12, fill=INK, anchor="start", extra=""):
        return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>'
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         'font-family="system-ui, sans-serif">', "<title>D = IS(flat) - IS(hierarchy) for every seed</title>",
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         text(16, 24, "D = IS(flat) - IS(hierarchy), one dot per seed" + (
             "" if res["kind"] == "confirmation" else f" - NOT A RESULT ({res['kind']})"), 14, extra=' font-weight="600"'),
         text(16, 44, "Diamond and bar: mean and unadjusted 95 % interval. Dashed: equivalence margins.", 12, SOFT)]
    bottom = top + row_h * len(D)
    for t in _ticks(lo, hi):
        o += [f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{bottom}" stroke="{GRID}"/>',
              text(X(t), bottom + 16, f"{t:g}", 11, SOFT, "middle")]
    o += [f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{top}" y2="{bottom}" stroke="{SOFT}"/>',
          text(left + width / 2, bottom + 34, "bp of arrival notional (positive: the hierarchy is cheaper)", 12, SOFT,
               "middle")]
    for i, (e, v) in enumerate(D.items()):
        y0, c = top + i * row_h, res["estimates"][e]
        o += [text(16, y0 + 24, ENV[e], 13, extra=' font-weight="600"'), text(16, y0 + 42, f"mean {c['mean']:+.2f} bp", 12, SOFT),
              text(16, y0 + 58, f"[{c['low']:+.2f}, {c['high']:+.2f}]", 12, SOFT)]
        for m in ((-margins[e], margins[e]) if e in margins else ()):
            o.append(f'<line x1="{X(m):.1f}" x2="{X(m):.1f}" y1="{y0 + 6}" y2="{y0 + row_h - 6}" stroke="{SOFT}" '
                     'stroke-dasharray="4 3"/>')
        for j, x in enumerate(v):
            o.append(f'<circle cx="{X(x):.1f}" cy="{y0 + 14 + lane * j}" r="4" fill="{DOT}" stroke="#ffffff">'
                     f"<title>seed {fr['seeds']['confirmation'][j]}: {x:+.2f} bp</title></circle>")
        y, m = y0 + 14 + lane * n + 10, X(c["mean"])
        o += [f'<line x1="{X(c["low"]):.1f}" x2="{X(c["high"]):.1f}" y1="{y}" y2="{y}" stroke="{INK}" stroke-width="2"/>',
              f'<path d="M{m:.1f} {y - 6}l6 6l-6 6l-6 -6z" fill="{INK}" stroke="#ffffff"/>']
    return "\n".join([*o, "</svg>"]) + "\n"


def write(res: dict, ps: dict, fr: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    (out / "report.md").write_text(report(res, ps, fr))
    if res["estimates"]:
        (out / "per_seed.svg").write_text(plot(res, ps, fr))
