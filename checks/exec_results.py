#!/usr/bin/env python
"""Independent check of the execution study's analysis (docs/exec-study-protocol.md, sections 6, 7 and 9).

Recomputes, from the published per-seed values and freeze.json alone, the assay, the family of tests and the
row of the decision table of every environment, and compares them with analysis.json as written by
xl/exec_analysis.py. It imports nothing of the study's code: p-values come from SciPy's own tests, and the
equivalence tests from two one-sided tests.

Inputs: DIR/per_seed.json, DIR/freeze.json, DIR/analysis.json (default DIR: results/exec-study); for the
confirmation also DIR/ledger.jsonl, whose one opening row must have opened the jobs that per_seed.json names.
Output: checks/exec_results.out for the study's directory, the terminal for another one.

usage (repository root): python checks/exec_results.py [DIR]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results" / "exec-study"


def need(ok, what: str) -> None:
    if not ok:
        raise SystemExit(f"CHECK FAILED: {what}")


def holm(p: dict[str, float], divisors, alpha: float) -> set[str]:
    found = set()
    for d, k in zip(divisors, sorted(p, key=p.get)):
        if not p[k] < alpha / d:
            break
        found.add(k)
    return found


def p_value(x, test) -> float:
    """1 where the seeds do not differ and the t-test is undefined."""
    flat = x.std(ddof=1) / len(x) ** 0.5 <= 1e-12 * max(1.0, abs(x.mean()))
    return 1.0 if flat else float(test(x))


def recompute(ps: dict, fr: dict) -> dict:
    """{assay p-values, family p-values, rejected nulls, row per environment, D per environment}."""
    an, envs, jobs = fr["analysis"], ps["environments"], ps["jobs"]
    out = dict(assay={}, p={}, rejected=set(), rows={}, D={})
    if ps["stop"]:
        out["rows"]["positive"] = "not_run" if ps["stop"] == "not_paid" else "uninformative"
        return out
    IS = {(e, a): np.array(d["arms"][a]["is_bp"]) for e, d in envs.items() for a in ("H", "F")}
    ref = {(e, r): np.array(v) for e, d in envs.items() for r, v in d["references"].items()}
    for (e, a), x in IS.items():
        need(len(x) == len(fr["seeds"]["confirmation"]) and np.isfinite(x).all(), f"{e} {a}: values")
        bad = np.array(envs[e]["arms"][a]["diverged"])
        need((x[bad] == ref[e, "immediate"][bad]).all(), f"{e} {a}: a diverged seed without the immediate rule's IS")
    fine = {e: sum(h or f for h, f in zip(envs[e]["arms"]["H"]["diverged"], envs[e]["arms"]["F"]["diverged"]))
            <= an["max_diverged_seeds"] for e in envs}
    out["D"] = D = {e: IS[e, "F"] - IS[e, "H"] for e in envs}
    if jobs["C1"] != "complete" or jobs["C2"] != "complete" or not fine["positive"]:
        out["rows"]["positive"] = "uninformative"
        return out
    pf = ref["positive", "passive_first"]
    bar = an["assay"]["share"] * (pf - ref["positive", "belief"])
    for a in ("H", "F"):
        out["assay"][a] = p_value(
            pf - IS["positive", a] - bar, lambda x: stats.ttest_1samp(x, 0.0, alternative="greater").pvalue)
    if not holm(out["assay"], an["assay"]["divisors"], an["alpha"]):
        out["rows"]["positive"] = "uninformative"
        return out
    family = "without_default" if jobs["C3"] in ("cut", "no_eligible_point") else "with_default"
    for k, h in an["nulls"].items():
        if h["env"] == "default" and family == "without_default":
            continue
        if not (fine.get(h["env"], False) and fine.get(h.get("minus", h["env"]), False)):
            out["p"][k] = 1.0
        elif h["kind"] == "equivalence":
            m = h["margin_bp"]
            out["p"][k] = p_value(D[h["env"]], lambda x: max(
                stats.ttest_1samp(x, -m, alternative="greater").pvalue,
                stats.ttest_1samp(x, m, alternative="less").pvalue))
        elif "minus" in h:
            out["p"][k] = p_value(D[h["env"]] - D[h["minus"]], lambda x: stats.ttest_1samp(x, 0.0).pvalue)
        else:
            out["p"][k] = p_value(D[h["env"]], lambda x: stats.ttest_1samp(x, 0.0).pvalue)
    out["rejected"] = found = holm(out["p"], an["divisors"][family], an["alpha"])
    for e in ("positive", "default"):
        if e == "default" and jobs["C3"] != "complete":
            row = "not_run"
        elif not fine[e]:
            row = "uninformative"
        elif f"{e}_equivalence" in found:
            row = "no_relevant_difference"
        elif f"{e}_superiority" in found:
            row = "hierarchy_better" if D[e].mean() > 0 else "flat_better"
        else:
            row = "inconclusive"
        out["rows"][e] = row
    out["rows"]["negative"] = "equivalent" if "negative_equivalence" in found else (
        "equivalence_not_found" if fine["negative"] else "uninformative")
    return out


def compare(r: dict, an: dict) -> None:
    """The recomputed numbers against the analysis's."""
    got = {e: an["verdict"][e]["row"] for e in ("positive", "negative", "default") if e in an["verdict"]}
    need(got == r["rows"], f"rows {got} against {r['rows']}")
    pairs = {f"assay {a}": (p, (an["assay"] or {}).get("arms", {}).get(a, {}).get("p")) for a, p in r["assay"].items()}
    nulls = (an["family"] or {}).get("nulls", {})
    need(set(nulls) == set(r["p"]), "the family's hypotheses")
    pairs |= {k: (p, nulls[k]["p"]) for k, p in r["p"].items()}
    pairs |= {f"mean D {e}": (float(x.mean()), an["estimates"][e]["mean"]) for e, x in r["D"].items()}
    for k, (a, b) in pairs.items():
        need(b is not None and abs(a - b) <= 1e-12 + 1e-6 * abs(a), f"{k}: {a!r} against {b!r}")
    need({k for k, h in nulls.items() if h["rejected"]} == r["rejected"], "the rejected hypotheses")


def main(argv) -> int:
    d = Path(argv[0]).resolve() if argv else STUDY
    files = {k: d / f"{k}.json" for k in ("per_seed", "freeze", "analysis")}
    if missing := [str(f) for f in files.values() if not f.is_file()]:
        print(f"NOT RUN: the study has no published analysis there; missing {missing}")
        return 1
    ps, fr, an = (json.loads(f.read_text()) for f in files.values())
    need(ps["freeze_sha256"] == hashlib.sha256(files["freeze"].read_bytes()).hexdigest(), "freeze.json's digest")
    need(an["digests"]["per_seed_sha256"] == hashlib.sha256(files["per_seed"].read_bytes()).hexdigest(),
         "analysis.json was made from another per_seed.json")
    if ps["kind"] == "confirmation":
        rows = [json.loads(x) for x in (d / "ledger.jsonl").read_text().splitlines() if x.strip()]
        opened = [(r["row_id"], r["config"].get("jobs"), r["freeze_sha256"], r["selection_sha256"]) for r in rows
                  if r["kind"] == "confirmation_open"]
        o = ps["opening"]
        need(opened == ([(o["row_id"], o["jobs"], ps["freeze_sha256"], ps["selection_sha256"])] if o else []),
             "the opening row of the ledger")
    r = recompute(ps, fr)
    compare(r, an)
    L = ["Execution study: independent recomputation of the analysis"
         + ("" if ps["kind"] == "confirmation" else f" (NOT A RESULT: {ps['kind']})")]
    L += [f"D {e}: mean {x.mean():+.4f} bp, SD {x.std(ddof=1):.4f}, seeds {len(x)}" for e, x in r["D"].items()]
    L += [f"assay {a}: p {p:.4g}" for a, p in r["assay"].items()]
    L += [f"{k}: p {p:.4g}, {'rejected' if k in r['rejected'] else 'not rejected'}" for k, p in r["p"].items()]
    L += [f"row, {e}: {x}" for e, x in r["rows"].items()]
    L += ["analysis.json agrees: p-values, rejections, means and rows"]
    if d == STUDY:
        (ROOT / "checks" / "exec_results.out").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
