#!/usr/bin/env python
"""The HRL search as it ended: the numbers of docs/hrl-search-results.md and the counts of the paper.

EXPLORATORY (docs/hrl-search.md, sections 2.1 and 7): counts and labelled descriptions of
exploration cycles on development data. No test, no interval, no effect size, no finding.

Inputs, all committed: results/hrl-search/ledger.jsonl; the summaries, configurations and pod
records of results/hrl-search/runs/*/; the replay controls of cycle `mandate-real-build`.
Output: checks/hrl_search_results.out (written by this script).

What is recomputed: per cycle, H, F, D and its spread from the per-seed values, at the final and at
the validation-selected checkpoints, and compared with the aggregates the runner wrote; the minimum
relevant effect from TWAP; the conditions of section 5.5 (and A3's fixed-pace one) as point values;
runs, fits, pods, GPU-hours and USD from the ledger, against the pods' own spend records and against
the ledger module's budget().
What is only re-applied, not recomputed: N4's CVaR95 and N1's tercile shares pool directives and
parents that only the raw files (GitHub releases) hold; the inequality is applied to the stored values.
From other records, not recomputed: the replay's cost bound (the design review's), XL's fit counts
(docs/xl-results.md), and in cycle 01 N1's terciles, stored as booleans.
Last, the script checks that every table row and the main quantitative sentences built from these numbers
are in the write-up, and the main counts in the paper's section, as whole phrases. It cannot check wording.

usage (repository root, standard library only): python checks/hrl_search_results.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import statistics as st
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HRL = ROOT / "results" / "hrl-search"
OUT = ROOT / "checks" / "hrl_search_results.out"
DOC = ROOT / "docs" / "hrl-search-results.md"
PAPER = ROOT / "manuscript" / "paper.tex"
# cycle -> run directory (mandate-sim-04 ran as c04b; c04 is its failed launch)
CYCLES = {f"{i:02d}": f"mandate-sim-c{i:02d}" for i in range(1, 11)} | {"04": "mandate-sim-c04b"}
TOL = 1e-9

lines: list[str] = []


def out(s: str = "") -> None:
    lines.append(s)


def need(ok: bool, what: str) -> None:
    if not ok:
        raise SystemExit(f"CHECK FAILED: {what}")


def close(a: float, b: float, what: str, tol: float = TOL) -> None:
    need(abs(a - b) <= tol, f"{what}: {a!r} against {b!r}")


def load(p: Path):
    return json.loads(p.read_text())


def sg(x: float, p: int = 2) -> str:
    r = round(x, p) + 0.0
    return f"{r:+.{p}f}"


def dec(x: float, p: str = "0.01") -> str:
    """Recorded amounts (three decimals or more), rounded half up as decimals, not as binary floats."""
    return str(Decimal(str(round(x, 6))).quantize(Decimal(p), ROUND_HALF_UP))


# --- the ledger ---------------------------------------------------------------------------------
rows = [json.loads(x) for x in (HRL / "ledger.jsonl").read_text().splitlines() if x.strip()]
spec = importlib.util.spec_from_file_location("ledger", ROOT / "experiments/xl/xl/ledger.py")
ledger = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ledger  # a dataclass in the module needs it registered before execution
sys.dont_write_bytecode = True
spec.loader.exec_module(ledger)

for i, r in enumerate(rows):  # every row valid, and consistent with the rows before it
    ledger.validate(r)
    ledger.check_relations(r, rows[:i])
closed = [r for r in rows if r["kind"] == "exploration" and r["status"] != "running"]
opened = [r for r in rows if r["kind"] == "exploration" and r["status"] == "running"]
other = Counter(r["kind"] for r in rows if r["kind"] != "exploration")
infra = [r for r in closed if r["cycle"] == "infrastructure"]
runs = [r for r in closed if r["cycle"] != "infrastructure"]
need(len({r["run_id"] for r in closed}) == len(closed), "one closed row per run")
need({r["row_id"] for r in opened} == {r["closes"] for r in closed if "closes" in r}, "every reservation closed")
b = ledger.budget(rows)
usd = sum(r["usd"] for r in closed)
gpuh = sum(r["gpu_hours"] for r in closed)
close(usd, b["billed_usd"], "USD against ledger.budget()")
need(b["reserved_usd"] == 0 and not b["open_reservations"], "no open reservation")
need(b["rows_priced_at_planning_rate"] == 0, "every row carries its billed USD")
spend_files, no_file = [], []
for r in closed:  # each charged row equals the sum of its pods, and the launcher's record of each pod
    if not r["usd"]:
        need(not r.get("pods") and r["gpu_hours"] == 0, f"{r['run_id']}: nothing billed, no pod")
        continue
    close(r["usd"], sum(p["usd"] for p in r["pods"]), f"{r['run_id']} USD, pods", 1e-6)
    close(r["gpu_hours"], sum(p["gpu_hours"] for p in r["pods"]), f"{r['run_id']} GPU-h", 1e-6)
    f = HRL / "runs" / r["run_id"] / "spend.jsonl"
    if not f.exists():
        no_file.append(r["run_id"])
        continue
    spend_files.append(r["run_id"])
    key = lambda q: (q["pod"], q["usd"], q["gpu_hours"], q["hours"], q["status"])  # noqa: E731
    sp = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    need(sorted(map(key, sp)) == sorted(map(key, r["pods"])), f"{r['run_id']}: pods as in spend.jsonl")
need(no_file == ["launcher-test", "launcher-deadline-test", "xl0-2026-12-21", "xl-2026-12-21"],
     "charged runs without a committed spend.jsonl")

cyc: dict[str, list[dict]] = {}
for r in runs:
    cyc.setdefault(r["cycle"], []).append(r)
status = Counter(r["status"] for r in runs)
need(sum(status.values()) == len(runs) and set(status) <= {"ok", "failed", "abandoned"}, "statuses")
gpu_runs = [r for r in runs if r.get("pods")]
need(all(r["config"].get("script") or r["cycle"] == "xl" or r["gpu_hours"] == 0 for r in gpu_runs), "GPU runs")
pods = [p for r in closed for p in r.get("pods") or []]
rejected = [p for p in pods if str(p.get("status", "")).startswith("rejected")]

out("HRL search, as it ended. EXPLORATORY: development data; no test, no finding, no effect size.")
out()
out("1. COUNTS (results/hrl-search/ledger.jsonl)")
out(f"ledger rows {len(rows)}: {len(opened)} reservations, {len(closed)} closed runs, "
    f"{sum(other.values())} rows of any other kind")
need(not other, "no confirmation, seal or correction row")
out("confirmation attempts opened 0, confirmation results 0, seals 0, corrections 0 (no row of those kinds)")
out("candidates frozen 0: from docs/hrl-search-cycles.md, not from the ledger, where a freeze has no row")
out(f"cycles {len(cyc)}; runs in them {len(runs)}: ok {status['ok']}, failed {status['failed']}, "
    f"abandoned {status['abandoned']}; launcher tests outside any cycle {len(infra)}")
out(f"runs on rented GPUs {len(gpu_runs)}, on local CPU {len(runs) - len(gpu_runs)}")
out(f"pods billed {len(pods)}, of which rejected by the launcher's network check {len(rejected)}")
out()
cost_rows = []


def cost(name: str, rs: list[dict]) -> None:
    cost_rows.append(f"| {name} | {len(rs)} | {sum(r['status'] == 'failed' for r in rs)} | "
                     f"{sum(len(r.get('pods') or []) for r in rs)} | {dec(sum(r['gpu_hours'] for r in rs))} | "
                     f"{dec(sum(r['usd'] for r in rs))} |")


for c, rs in cyc.items():
    cost(f"`{c}`", rs)
cost("launcher tests, outside any cycle", infra)
cost("**total**", closed)
out("| Cycle | Runs | Failed | Pods | GPU-hours | USD |")
for r in cost_rows:
    out(r)
out(f"cap {b['cap_usd']:.0f} USD; billed {b['billed_usd']:.2f}; open reservations 0; equal to budget()")
sim_rows = [r for r in runs if re.fullmatch(r"mandate-sim-\d\d", r["cycle"])]
simc = sorted({r["cycle"] for r in sim_rows})
sim_g, sim_u = sum(r["gpu_hours"] for r in sim_rows), sum(r["usd"] for r in sim_rows)
last4 = [r for r in sim_rows if r["cycle"][-2:] in ("07", "08", "09", "10")]
out(f"the {len(simc)} simulator cycles that compare H and F: {len(sim_rows)} runs, {sim_g:.2f} GPU-h, "
    f"{sim_u:.2f} USD; the final round (07-10): {sum(r['usd'] for r in last4):.2f} USD")
xl_g = sum(r["gpu_hours"] for r in cyc["xl"])
out(f"cycle xl: {xl_g:.2f} GPU-h")
out(f"charged runs {len(spend_files) + len(no_file)}: all equal to the pods in their ledger row; {len(spend_files)} also "
    f"equal, pod by pod, to a committed spend.jsonl (none for {', '.join(no_file)})")
# comparisons of H and F computed outside the ten cycles: engineering runs, never read as results
eng = [r["run_id"] for r in runs if r not in sim_rows and isinstance(r["outcome"], dict)
       and "mean_is_h" in json.dumps(r["outcome"])]
out(f"engineering runs whose outcome holds both arms' IS ({len(eng)}; smoke scale, or the easy variant): "
    + ", ".join(eng))
smoke_real = [x for x in eng if x.startswith("mandate-real")]
need(len(smoke_real) == 2, "smoke runs on the replay")
out()

# --- the cycles ---------------------------------------------------------------------------------
COND = ("N1", "N2", "N3", "N4", "N5", "2x", "MRE", "FP")
CONTROLS = ("twap", "immediate", "hourly", "passive_first")


def agg(units: dict, seeds: list[int], tag: str) -> dict:
    ids = sorted(units, key=int)
    need([int(i) for i in ids] == seeds, f"{tag}: units are the planned (or surviving) seeds")
    u = [units[i] for i in ids]
    for x in u:
        for cond in ("base", "cost2x"):
            y = x[cond]
            for k, j in (("d_cost", "is_cost_bp"), ("d_timing", "is_timing_bp"), ("d", "is_bp")):
                close(y[k], y["f"][j] - y["h"][j], f"{tag} {cond} {k}")
            close(y["d"], y["d_cost"] + y["d_timing"], f"{tag} {cond} cost + timing", 1e-6)
            close(y["is_h"], y["h"]["is_bp"], f"{tag} H")
            close(y["is_f"], y["f"]["is_bp"], f"{tag} F")
    d = [x["base"]["is_f"] - x["base"]["is_h"] for x in u]
    m = lambda g: st.fmean(g(x) for x in u)  # noqa: E731
    return dict(ids=ids, d=d, D=st.fmean(d), sd=st.stdev(d), H=m(lambda x: x["base"]["is_h"]),
                F=m(lambda x: x["base"]["is_f"]),
                cost=m(lambda x: x["base"]["f"]["is_cost_bp"] - x["base"]["h"]["is_cost_bp"]),
                timing=m(lambda x: x["base"]["f"]["is_timing_bp"] - x["base"]["h"]["is_timing_bp"]),
                d2=m(lambda x: x["cost2x"]["is_f"] - x["cost2x"]["is_h"]),
                unf=m(lambda x: x["base"]["h"]["unfilled_frac"]))


def same(a: dict, w: dict, tag: str) -> None:
    for k, j in (("D", "mean_d"), ("sd", "sd_d"), ("H", "mean_is_h"), ("F", "mean_is_f"),
                 ("cost", "mean_d_cost"), ("timing", "mean_d_timing"), ("d2", "mean_d_cost2x")):
        close(a[k], w[j], f"{tag} {j}")


def gates(a: dict, s: dict, w: dict, mre: float, tag: str) -> dict:
    ctl = {k: s["controls"][k]["is_bp"]["base"] for k in CONTROLS}
    n1, n4 = w["n1_completion"], w["n4_tail"]
    need(set(n1["parts"]) == {"all", "tercile0", "tercile1", "tercile2"}, f"{tag} N1 parts")
    parts = n1["parts"].values()  # cycle 01 stores booleans, the others margins
    terc = all(p if isinstance(p, bool) else p["h_unfilled"] <= p["twap_unfilled"] + 0.01 for p in parts)
    twap_unf = s["controls"]["twap"]["summary"]["unfilled_frac"]
    g = {"N1": a["unf"] <= twap_unf + 0.01 and terc, "N2": all(a["H"] < v for v in ctl.values()),
         "N3": a["F"] <= ctl["twap"] + mre, "N4": n4["cvar95_h"] <= n4["cvar95_f"] + mre,
         "N5": a["cost"] >= 0.5 * a["D"], "2x": a["d2"] > 0, "MRE": a["D"] >= mre}
    names = dict(N1="n1_completion", N2="n2_beats_controls", N3="n3_flat_competent", N4="n4_tail",
                 N5="n5_cost_not_timing", MRE="mre_reached") | {"2x": "doubled_costs"}
    if "beats_fixed_pace" in w:
        names["FP"] = "beats_fixed_pace"
        fam = {k: s["controls"][k] for k in s["fixed_pace"]["grid"]}
        need(len(fam) == 9, f"{tag} fixed-pace family")
        best = min(fam, key=lambda k: fam[k]["val_is_bp"])  # the lowest validation IS, never development
        need(best == s["fixed_pace"]["best"]["name"], f"{tag} best fixed-pace rule")
        close(fam[best]["is_bp"]["base"], s["fixed_pace"]["best"]["dev_is_bp"], f"{tag} fixed-pace IS")
        g["FP"] = a["H"] < fam[best]["is_bp"]["base"]
    for k, n in names.items():
        need(g[k] == w[n]["holds"], f"{tag} condition {n}")
    return g


def varied(cfg: dict) -> str:
    sh, h = cfg["arms"]["shared"], cfg["arms"]["h"]
    clock = {"hour": "hourly", "decision": "per decision"}[sh.get("lambda_clock", "decision")]
    pace = {"matched": "matched", "default": "unmatched"}[sh.get("init_pace", "default")]
    x = []
    if sh["fit_hours"] != 10_000_000:
        x.append(f"{sh['fit_hours'] // 10**6}M hours per fit")
    need(h["cadences"] in ([1], [4, 1]) and sh["inputs"] in ("feats", "eltra"), "a known configuration")
    if h["cadences"] == [4, 1]:
        x.append("three levels")
    if sh["inputs"] == "eltra":
        x.append("regime inputs")
    if not sh.get("passive", True):
        x.append("passive orders off")
    return f"{clock} | {pace} | {', '.join(x) or '-'}"


C: dict[str, dict] = {}
doc_rows: list[str] = []
cond_rows: list[str] = []
fits_total = failed_fits = hours_total = 0
for c, run in CYCLES.items():
    s, cfg = load(HRL / "runs" / run / "summary.json"), load(HRL / "runs" / run / "config.json")
    led = next(r for r in closed if r["run_id"] == run)
    need(led["cycle"] == f"mandate-sim-{c}", f"{run} cycle")
    twap = s["controls"]["twap"]["summary"]["is_ex_fee_bp"]
    mre = max(1.0, 0.10 * twap)
    close(mre, s["mre_dev"], f"{c} MRE")
    need(s["dev_set"]["split"] == "eval" and s["dev_set"]["sub"] == 0, f"{c} development set")
    # the summary is the one the ledger recorded: seeds, completeness, configuration, outcome
    o = led["outcome"]
    need(led["seeds"] == s["seeds"] and o["complete"] == s["complete"], f"{c} ledger seeds, completeness")
    need(o.get("arms_config_sha", s["arms_config_sha"]) == s["arms_config_sha"], f"{c} configuration")
    if "plan" in o:
        need(o["plan"] == s["plan"] and led["config"]["arms_config_sha"] == s["arms_config_sha"], f"{c} plan")
        need(o["invalid_reasons"] == s["invalid_reasons"] and o["units"] == s["units_ok"], f"{c} units")
        fa = s["aggregate_final_checkpoint"]
        for k in set(o) & set(s) - {"units"}:
            need(o[k] == s[k], f"{c} {k} in the ledger")
        ag = s["aggregate"] or {}
        for k in ("d_by_seed", "mean_is_h", "mean_is_f"):
            need(o[k] == ag.get(k), f"{c} {k} in the ledger")
        need(o["best_fixed_pace"] == s["fixed_pace"]["best"], f"{c} fixed-pace rule in the ledger")
        need(o["controls_is_bp"] == {k: v["is_bp"]["base"] for k, v in s["controls"].items()},
             f"{c} controls in the ledger")
        need(o["mean_d"] == (s["aggregate"] or {}).get("mean_d")
             and o["mean_d_final_checkpoint"] == (fa or {}).get("mean_d"), f"{c} D in the ledger")
    else:
        need(c == "01" and o["aggregate"] == s["aggregate"], f"{c} aggregate in the ledger")
        need(o["conditions"] == {k: v["holds"] for k, v in s["conditions"].items()}, f"{c} conditions")
    man = load(HRL / "runs" / run / "manifest.json")
    sha = hashlib.sha256(json.dumps(cfg["arms"], sort_keys=True).encode()).hexdigest()[:16]
    need(sha == s["arms_config_sha"] and man["arms"] == cfg["arms"], f"{c} configuration digest")
    need(man["source"]["commit"] == (HRL / "runs" / run / "SOURCE_COMMIT").read_text().strip(), f"{c} commit")
    close(s["params"]["f_params"] / s["params"]["h_params"], s["params"]["ratio"], f"{c} parameter ratio")
    # the fits are the planned ones: every seed once per arm at the chosen rate
    chosen = {a: s["lr_selection"][a]["lr"] for a in "HF"}
    for a in "HF":
        val_lr = s["lr_selection"][a]["val_is"]
        need(float(min(val_lr, key=val_lr.get)) == chosen[a], f"{c} rate of {a}")
        got = sorted(int(k.rsplit("_s", 1)[1]) for k, f in s["fits"].items()
                     if f["arm"] == a and f["lr"] == chosen[a] and f.get("role", "assessment") != "tuning")
        need(got == s["seeds"], f"{c} fits of {a}")
    # the inventory: three tuning rates per arm (cycle 01: on seed 0, whose chosen fit is its assessment fit)
    plan = {(a, 900, lr) for a in "HF" for lr in (1e-4, 3e-4, 1e-3)} if c != "01" else \
           {(a, 0, lr) for a in "HF" for lr in (1e-4, 3e-4, 1e-3)}
    plan |= {(a, i, chosen[a]) for a in "HF" for i in s["seeds"]}
    have = [(f["arm"], f.get("seed", int(k.rsplit("_s", 1)[1])), f["lr"]) for k, f in s["fits"].items()]
    need(len(have) == len(plan) and set(have) == plan, f"{c} planned fits")
    need(all(f.get("seed", i) == i for i, f in ((int(k.rsplit("_s", 1)[1]), f) for k, f in s["fits"].items())),
         f"{c} fit names")
    fl_ = {k: f["failures"] for k, f in s["fits"].items() if f.get("failed") or f.get("failures")}
    need(fl_ == ({"H_r1_s8": {"train_gross_scaled_episode": 2}, "F_r0_s8": {"train_gross_scaled_episode": 2}}
                 if c == "04" else {}), f"{c} failed fits")
    if s["complete"]:
        need(s["units_ok"] == s["seeds"] and not s["invalid_reasons"], f"{c} complete")
        sel = agg(s["units"], s["seeds"], f"{c} selected")
        same(sel, s["aggregate"], f"{c} selected")
        gs = gates(sel, s, s["conditions"], mre, f"{c} selected")
        if "units_final_checkpoint" in s:
            fin = agg(s["units_final_checkpoint"], s["seeds"], f"{c} final")
            same(fin, s["aggregate_final_checkpoint"], f"{c} final")
            gf = gates(fin, s, s["conditions_final_checkpoint"], mre, f"{c} final")
            close(fin["F"], s["flat_record"]["mean_is"], f"{c} flat record")
        else:
            fin, gf = None, None  # cycle 01's code evaluated the validation-selected checkpoints only
    else:
        need(c == "04" and all(s[k] is None for k in ("aggregate", "aggregate_final_checkpoint", "units",
             "units_final_checkpoint", "conditions", "conditions_final_checkpoint")), f"{c} withheld")
        bad = {int(k.rsplit("_s", 1)[1]) for k, f in s["fits"].items() if f["failed"]}
        need(bad == {8} and s["units_ok"] == [i for i in s["seeds"] if i not in bad], f"{c} survivors")
        sel, gs, gf = agg(s["survivor_diagnostics"]["units_detail"], s["units_ok"], f"{c} survivors"), None, None
        same(sel, s["survivor_diagnostics"]["aggregate"], f"{c} survivors")
        fin = None
    # selected = final where the best checkpoint is the last one, for every assessed fit
    early = []
    for name, f in s["fits"].items():
        if f.get("role", "assessment") == "tuning" or f["lr"] != s["lr_selection"][f.get("arm")]["lr"]:
            continue
        best, last = f["best"], f["curve"][-1]["update"]
        ups = [v["update"] for v in best.values()] if "update" not in best else [best["update"]]
        if any(u != last for u in ups):
            early.append(name)
    if fin is None and not early and c == "04":  # survivors: selected and final are the same policies
        fin, gf = sel, gs
    need(fin is not None or c == "01", f"{c}: final-checkpoint values")
    main, gm = (fin, gf) if fin else (sel, gs)  # what the tables show: final where it was evaluated
    nf = len(s["fits"])
    ff = sum(bool(f.get("failed")) for f in s["fits"].values())
    hrs = sum(f["curve"][-1]["hours"] for f in s["fits"].values())
    fits_total, failed_fits, hours_total = fits_total + nf, failed_fits + ff, hours_total + hrs
    lr = {a: s["lr_selection"][a]["lr"] for a in "HF"}
    C[c] = dict(s=s, sel=sel, fin=fin, gs=gs, gf=gf, mre=mre, main=main, gm=gm, early=early, lr=lr, seeds=s["seeds"],
                nf=nf, ff=ff, cfg=cfg, man=man, params=s["params"])
    lab = "" if s["complete"] else f" (survivors, n = {len(sel['d'])})"
    doc_rows.append(f"| `mandate-sim-{c}`{lab} | {varied(cfg)} | {s['seeds'][0]}-{s['seeds'][-1]} | "
                    f"{main['H']:.2f} | {main['F']:.2f} | "
                    f"{sg(fin['D']) + ' (' + format(fin['sd'], '.2f') + ')' if fin else 'not evaluated'} | "
                    f"{sg(sel['D'])} ({sel['sd']:.2f}) |")
    if s["complete"]:
        yn = lambda g: " | ".join("n/a" if k not in g else "yes" if g[k] else "no" for k in COND)  # noqa: E731
        cond_rows.append(f"| `mandate-sim-{c}` | {yn(gm)} |")
    else:
        cond_rows.append(f"| `mandate-sim-{c}` | " + " | ".join(["withheld"] * len(COND)) + " |")

out("2. CYCLES (development IS in bp of arrival notional, mean over assessment seeds; D = IS(F) - IS(H))")
out("| Cycle | Advantage clock | Initial pace | Also varied | Seeds | H | F | D (SD), final checkpoints "
    "| D (SD), validation-selected |")
for r in doc_rows:
    out(r)
out()
for c, x in C.items():
    s = x["s"]
    out(f"cycle {c}: complete {s['complete']}; seeds passing {s['units_ok']} of {s['seeds']}; fits "
        f"{x['nf']}, failed {x['ff']}; rates H {x['lr']['H']:g} F {x['lr']['F']:g}; parameters H "
        f"{x['params']['h_params']} F {x['params']['f_params']}")
    if x["fin"]:
        out("  D per seed, final:    " + "  ".join(f"{i}:{sg(d)}" for i, d in zip(x["fin"]["ids"], x["fin"]["d"])))
        out(f"  final:    cost {sg(x['fin']['cost'])} timing {sg(x['fin']['timing'])} doubled costs "
            f"{sg(x['fin']['d2'])}")
    if x["early"]:
        out(f"  selected: H {x['sel']['H']:.2f} F {x['sel']['F']:.2f} cost {sg(x['sel']['cost'])} timing "
            f"{sg(x['sel']['timing'])} doubled costs {sg(x['sel']['d2'])}; an earlier checkpoint was "
            f"selected in {len(x['early'])} fits: {', '.join(x['early'])}")
        out("  D per seed, selected: "
            + "  ".join(f"{i}:{sg(d)}" for i, d in zip(x["sel"]["ids"], x["sel"]["d"])))
        if x["gf"]:
            diff = [k for k in x["gs"] if x["gs"][k] != x["gf"][k]]
            out(f"  conditions that differ at the selected checkpoints: {', '.join(diff) or 'none'}")
    if s["invalid_reasons"]:
        out(f"  aggregate withheld: {'; '.join(s['invalid_reasons'])}")
out(f"fits in all {fits_total}, failed {failed_fits}; simulated hours {hours_total / 1e6:.0f}M")
out()
out("3. CONDITIONS OF SECTION 5.5 AND A3 AS POINT VALUES, final checkpoints (cycle 01: selected ones; they decided nothing)")
out("N1 completion, N2 below every mandatory control, N3 flat within one MRE of TWAP, N4 tail, N5 costs "
    "not timing, 2x doubled costs, MRE reached, FP below the best fixed-pace rule")
out("| Cycle | " + " | ".join(COND) + " |")
for r in cond_rows:
    out(r)
out()
s2 = C["02"]["s"]
ctl = {k: s2["controls"][k]["is_bp"]["base"] for k in CONTROLS}
fp = s2["fixed_pace"]["best"]
for c, x in C.items():
    for k in CONTROLS:
        close(x["s"]["controls"][k]["is_bp"]["base"], ctl[k], f"{c} control {k}", 1e-6)
mre = C["02"]["mre"]
out("controls (the same in every cycle to 1e-6 bp): " + ", ".join(f"{k} {v:.2f}" for k, v in ctl.items())
    + f"; best fixed-pace rule on validation {fp['name']} {fp['dev_is_bp']:.2f}; MRE_dev {mre:.2f}")
passive_on = [c for c, x in C.items() if x["s"]["complete"] and x["cfg"]["arms"]["shared"].get("passive", True)]
above = [min(C[c]["main"][a], C[c]["sel"][a]) - ctl["passive_first"] for c in passive_on for a in "HF"]
need(min(above) > 0, "both arms above passive-first")
out(f"complete cycles whose agents may use passive orders, as passive-first does: {', '.join(passive_on)}; in each, both "
    f"arms are above passive-first at either checkpoint; the smallest gap is {min(above):.4f} bp")
x10 = C["10"]
out(f"cycle 10 (market orders only): H {x10['fin']['H']:.2f} and F {x10['fin']['F']:.2f} against TWAP {ctl['twap']:.2f}")
need(min(x10["fin"]["H"], x10["fin"]["F"]) > ctl["twap"], "cycle 10 above TWAP")
below_fp = [c for c, x in C.items() if x["gf"] and x["gf"].get("FP")]
out(f"H below the best fixed-pace rule in cycles {', '.join(below_fp)}; not in 02 and 10; that family was "
    "not in cycle 01, and cycle 04's conditions are withheld")
need(below_fp == ["03", "05", "06", "07", "08", "09"], "fixed-pace list")
out()

# --- the artefact -------------------------------------------------------------------------------
hour = [c for c, x in C.items() if "hourly" in varied(x["cfg"])]
perdec = [c for c in C if c not in hour]
need(hour == ["02", "03", "04"], "cycles with the hourly clock")
later = [c for c in perdec if c != "01"]
need(later == ["05", "06", "07", "08", "09", "10"] and all(C[c]["s"]["complete"] for c in later), "later cycles")
need(all(C[c][k]["D"] < C[c]["mre"] for c in perdec for k in ("fin", "sel") if C[c][k]), "below the MRE")
out("4. SENSITIVITY TO THE TIME SCALE OF THE ADVANTAGE ESTIMATOR: the common hourly clock of A3")
out(f"cycles with the hourly clock: {', '.join(hour)}; with lambda per decision: {', '.join(perdec)}")
out(f"lambda per slice: 0.95 per decision, {0.95 ** (1 / 12):.4f} on the hourly clock; weight of a cost six "
    f"hours away with lambda per decision: hourly level {0.95 ** 6:.3f}, slice level {0.95 ** 72:.4f}")
for a, bb, pace in (("02", "05", "matched"), ("03", "06", "unmatched")):
    A, B = C[a]["fin"], C[bb]["fin"]
    ca, cb = (json.loads(json.dumps(C[k]["cfg"]["arms"])) for k in (a, bb))
    need((ca["shared"].pop("lambda_clock"), cb["shared"].pop("lambda_clock")) == ("hour", "decision")
         and ca == cb, f"{a} and {bb} differ in the clock only")
    mk = lambda q: {k: v for k, v in q.items() if k not in ("arms", "plan", "reservation", "source")}  # noqa: E731
    pl = lambda q: {k: v for k, v in q["plan"].items() if k != "arms_config_sha"}  # noqa: E731
    need(mk(C[a]["man"]) == mk(C[bb]["man"]) and pl(C[a]["man"]) == pl(C[bb]["man"]),
         f"{a} and {bb}: same code digest, environment, sets, pace, plan")
    out(f"{pace} pace, cycle {a} (hourly) against {bb} (per decision): F {A['F']:.2f} -> {B['F']:.2f} "
        f"({sg(B['F'] - A['F'])}); H {A['H']:.2f} -> {B['H']:.2f} ({sg(B['H'] - A['H'])}); D {sg(A['D'])} -> "
        f"{sg(B['D'])}; rates F {C[a]['lr']['F']:g} -> {C[bb]['lr']['F']:g}, H {C[a]['lr']['H']:g} -> "
        f"{C[bb]['lr']['H']:g}")


def val(c: str, arm: str, h: float) -> list[float]:
    v = []
    for f in C[c]["s"]["fits"].values():
        if f["arm"] != arm or f.get("role", "assessment") == "tuning":
            continue
        p = min(f["curve"], key=lambda q: abs(q["hours"] - h))
        need(abs(p["hours"] - h) < 0.02 * h, f"{c} checkpoint at {h}")
        v += list(p["val_is"].values()) if isinstance(p["val_is"], dict) else [p["val_is"]]
    return v


for c in ("02", "05"):
    for arm in "FH":
        a5, a10 = val(c, arm, 5e6), val(c, arm, 1e7)
        out(f"validation IS of {arm}, cycle {c}, range over seeds: {min(a5):.1f}-{max(a5):.1f} at 5M hours, "
            f"{min(a10):.1f}-{max(a10):.1f} at 10M")
for arm in "FH":
    q = [val("07", arm, h) for h in (6e6, 15e6, 30e6)]
    out(f"validation IS of {arm}, cycle 07, mean over seeds: {st.fmean(q[0]):.2f} at 6M, {st.fmean(q[1]):.2f} at "
        f"15M, {st.fmean(q[2]):.2f} at 30M hours")
fails = [k for k, v in C["02"]["gf"].items() if not v]
out(f"cycle 02 met the minimum relevant effect and failed only {', '.join(fails)}; F passed N3: "
    f"{C['02']['fin']['F']:.2f} <= {ctl['twap'] + mre:.2f}")
need(fails == ["N2", "FP"], "conditions failed by cycle 02")
d2 = C["02"]["fin"]["d"]
pos, reach = sum(x > 0 for x in d2), sum(x >= mre for x in d2)
out(f"cycle 02: D positive in {pos} seeds of {len(d2)}, at or above the minimum relevant effect in {reach}")
out(f"no cycle with lambda per decision reached the minimum relevant effect, at either checkpoint: {', '.join(perdec)}")
# flat champion: complete, and no departure other than the clock (A6 item 2)
fl = {}
for c, x in C.items():
    fr = x["s"]["flat_record"]
    need(bool(fr.get("complete", c == "01")) == (c != "04"), f"{c} flat record complete")
    if fr.get("complete"):
        need(fr["seeds"] == x["seeds"] and fr["checkpoint"] == "final", f"{c} flat record")
        need(abs(x["params"]["ratio"] - 1) <= 0.05, f"{c} parameters within 5 %")
        dep = [d for d in fr["departures"] if d != "shared.lambda_clock = 'decision'"]
        need(sorted(dep) == sorted((["shared.init_pace = 'default'"] if c in ("03", "06") else [])
                                   + (["shared.passive = False"] if c == "10" else [])), f"{c} departures")
        if not dep:
            fl[c] = (fr["mean_is"], bool(fr["departures"] == [] and c in hour))
out("flat agents that rank under A6 (complete, no departure but the clock), development IS: "
    + ", ".join(f"{c} {v[0]:.2f}" for c, v in sorted(fl.items(), key=lambda t: t[1][0])))
need(set(fl) == {"02", "05", "07", "08", "09"}, "flat agents that rank under A6")
need(min(fl, key=lambda c: fl[c][0]) == "08" and [c for c, v in fl.items() if v[1]] == ["02"], "champions")
out("under A3, before A6, only cycle 02 ranked")
out()

# --- limits and the replay ----------------------------------------------------------------------
lg = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
out("5. OTHER QUANTITIES QUOTED")
for q in load(ROOT / "experiments/xl/xl/pace_calibration.json")["calibrations"]:
    ups = [v for k, v in q["h_offsets"].items() if k.startswith("up")]
    need(ups and all(v == [8.0] for v in ups), f"upper offsets at the bound: {q['name']}")
out(f"hour share handed down at offset +8 with unit noise, 2.5 % and 97.5 % points: {lg(8 - 1.959964):.4f} and "
    f"{lg(8 + 1.959964):.5f}")
matched = [c for c, x in C.items() if x["cfg"]["arms"]["shared"].get("init_pace") == "matched"]
out(f"cycles with matched pace (upper levels saturated at the start): {', '.join(matched)}")
rc = load(HRL / "cpu-real-controls-r3-2026-12-21" / "controls.json")
RC = {k: rc["controls"][k]["summary"] for k in ("twap", "immediate", "hourly")}
rmre = max(1.0, 0.10 * RC["twap"]["is_ex_fee_bp"])
close(rmre, rc["mre_dev"], "replay MRE")
out("replay controls, cost part of IS: " + ", ".join(f"{k} {v['is_cost_bp']:.2f}" for k, v in RC.items())
    + f"; replay MRE_dev {rmre:.2f}, half of it (N5) {rmre / 2:.2f} bp. The bound of 1.2101 bp on the cost "
    "difference of any two schedules is the design review's (docs/hrl-search-replay-endpoint.md) and is not "
    "recomputed here")

# --- the write-up and the paper say what the records say -----------------------------------------
flat = lambda s: re.sub(r"\s+", " ", s.replace("\u2212", "-"))  # noqa: E731
doc, tex = flat(DOC.read_text()), flat(PAPER.read_text())
for r in doc_rows + cond_rows + cost_rows:
    need(flat(r) in doc, f"row in {DOC.name}: {r}")
WORD = {6: "six", 10: "ten"}
sec = tex[tex.index(r"\label{sec:hrl-search}"):tex.index(r"\section{A Preregistered Execution Study")]


def printed(x: str, text: str, where: str) -> None:
    """The whole phrase is in the text, not as the tail or the head of a longer number or word."""
    x = flat(x)
    pre, post = r"(?<![\w.,+-])" if x[0].isalnum() else "", r"(?![\w])(?![.,]\d)" if x[-1].isalnum() else ""
    need(re.search(pre + re.escape(x) + post, text) is not None, f"in {where}: {x!r}")


sentences = [
    f"{len(runs)} runs in {len(cyc)} cycles ({status['failed']} failed, none abandoned)",
    f"of which {WORD[len(simc)]} compared the two agents on this task at full scale, with {fits_total} fits",
    f"{dec(gpuh, '1')} GPU-hours and {dec(usd, '1')} USD of a budget of 1{{,}}000 USD",
    f"None of the {WORD[len(later)]} later cycles, all without it, reached the relevant size.",
    r"\textbf{No candidate was frozen and no confirmation attempt was made}",
]
need(status["abandoned"] == 0, "none abandoned")
m2, m5, m3, m6 = (C[k]["fin"] for k in ("02", "05", "03", "06"))
need(m2["D"] > mre > m3["F"] - m6["F"] and m2["F"] - m5["F"] >= mre, "which pair reaches the minimum relevant effect")
sentences += [
    f"favoured the hierarchy by {m2['D']:.2f}~bp, above the minimum relevant effect of {mre:.2f}~bp",
    f"The flat agent's shortfall fell from {m2['F']:.2f} to {m5['F']:.2f}~bp and the hierarchy's from {m2['H']:.2f} to "
    f"{m5['H']:.2f}, so the difference fell from {m2['D']:.2f} to {m5['D']:.2f}.",
    f"The flat agent's fell from {m3['F']:.2f} to {m6['F']:.2f}, an improvement of {m3['F'] - m6['F']:.2f}~bp, below the "
    f"minimum relevant effect. The hierarchy's fell from {m3['H']:.2f} to {m6['H']:.2f}, and the difference from "
    f"{m3['D']:.2f} to {m6['D']:.2f}.",
]
for x in sentences:
    printed(x, sec, "the paper's section")
arrow = lambda k, A, B: f"{A[k]:.2f} to {B[k]:.2f} ({sg(B[k] - A[k])})"  # noqa: E731
v2, v5 = val("02", "F", 1e7), val("05", "F", 1e7)
v7 = {(a, h): st.fmean(val("07", a, h)) for a in "HF" for h in (6e6, 15e6)}
quoted = [
    f"{dec(usd)} USD of a cap of 1,000 USD, {dec(gpuh)} GPU-hours",
    f"**{len(cyc)} cycles, {len(runs)} runs**", f"{status['ok']} closed as ok, {status['failed']} failed",
    f"{len(gpu_runs)} on rented GPUs, {len(runs) - len(gpu_runs)} on local CPU",
    f"{fits_total} fits and {hours_total / 1e6:.0f}M simulated hours",
    f"rejected {len(rejected)} of the {len(pods)} pods", f"{len(spend_files)} of the {len(spend_files) + len(no_file)}",
    f"passive-first {ctl['passive_first']:.2f} (the best), TWAP {ctl['twap']:.2f}, hourly slice {ctl['hourly']:.2f}, "
    f"immediate {ctl['immediate']:.2f}", f"chosen on validation {fp['dev_is_bp']:.2f}. MRE {mre:.2f}",
    f"mean D was {sg(m2['D'])} bp against an MRE of {mre:.2f}, positive in all { {5: 'five'}.get(pos)} seeds and at "
    f"or above the MRE in { {3: 'three'}.get(reach)}.",
    f"Its { {4: 'four'}[len(C['04']['fin']['d'])]} surviving seeds show a D of the same size ({sg(C['04']['fin']['D'])})",
    f"none of the {WORD[len(later)]} complete cycles run later without the hourly clock (05 to 10) reached the MRE.",
    f"| {arrow('F', m2, m5)} | {arrow('H', m2, m5)} | {sg(m2['D'])} to {sg(m5['D'])} |",
    f"| {arrow('F', m3, m6)} | {arrow('H', m3, m6)} | {sg(m3['D'])} to {sg(m6['D'])} |",
    f"{min(v2):.1f}-{max(v2):.1f} bp on validation at 10M hours, against {min(v5):.1f}-{max(v5):.1f}",
    f"{v7['F', 6e6]:.2f} bp for F and {v7['H', 6e6]:.2f} for H at 6M hours, {v7['F', 15e6]:.2f} and "
    f"{v7['H', 15e6]:.2f} at 15M", f"{C['02']['fin']['F']:.2f} against a limit of {ctl['twap'] + mre:.2f}",
    f"champion under A6 ({fl['08'][0]:.2f} bp", f"ranked was cycle 02's, at {fl['02'][0]:.2f} bp",
    f"cost parts of {RC['twap']['is_cost_bp']:.2f}, {RC['immediate']['is_cost_bp']:.2f} and "
    f"{RC['hourly']['is_cost_bp']:.2f} bp", f"0.95 per *hour*, hence {0.95 ** (1 / 12):.4f} per 5-minute slice",
    f"{0.95 ** 6:.3f} at H's hourly level and {0.95 ** 72:.4f} at a 5-minute level",
]
quoted.append(f"{len(eng)} of their runs also computed the shortfall of both arms")
need(pos == 5, "five seeds positive")
for x in quoted:
    printed(x, doc, "the write-up")
out()
out(f"6. AUDIT: {len(doc_rows + cond_rows + cost_rows)} table rows and {len(quoted)} quantitative phrases found in "
    f"docs/{DOC.name}; {len(sentences)} in the paper's section")

OUT.write_text("\n".join(lines) + "\n")
print(OUT.read_text(), end="")
