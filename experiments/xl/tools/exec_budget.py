#!/usr/bin/env python
"""Budget plan of the execution study (docs/exec-study-protocol.md, section 10).

    cd experiments/xl
    uv run python tools/exec_budget.py plan --check initial --out ../../results/exec-study/plan-initial.json
        # before E0: the planning rate (the search's cycles). Needed to reserve E0
    uv run python tools/exec_budget.py plan --check after-E0 --rates rates.json --previous <plan> --out <plan>
    uv run python tools/exec_budget.py plan --check after-E2 --rates rates.json --previous <plan> --out <plan>
    uv run python tools/exec_budget.py plan --check before-opening --rates rates.json --previous <plan> --out <plan>
    uv run python tools/exec_budget.py plan --check after-opening --rates rates.json --previous <plan> --out <plan>
        # only to resume a job that ran out after the opening: same cuts, no new one
    uv run python tools/exec_budget.py reserve --plan <plan> --job E1a
        # admission on the study's terms; merge the row on v2 before the pod starts

In: the rates of E0, the billed cost and the open reservations of the study's ledger, the previous plan.
Out: for every job, in the protocol's order, its fits per shard, estimate, reservation and pod time, the
cuts, and the plan's digest. Exit status 2 if C1 and C2 cannot be paid: the total after the cuts is above the
cap or, just before the opening, billed cost + open reservations + 1.25 times the estimates of C1 and C2 is.

rates.json: {"usd_per_gpu_hour": 0.89, "sim_hours_per_s": {"H": .., "F": .., "H-fixed": .., "F-belief": ..,
"H-free": ..}} (training throughput of `run_exec.py --stage bench`; "H-free" defaults to H's).

The measured rate, per fit and arm: the fit's simulated hours at the arm's throughput, times the search's
ratio of billed GPU-time to training time (evaluation, setup, rejected pods), times the price. Once runs
of fit jobs are billed, it is scaled by (their billed USD) / (what the rates predicted for their fits).

Jobs, cuts, factors and planning rates are those of xl/exec_freeze.py, which `freeze.json` holds. The
freeze takes the plan's `sha256`, `usd_per_fit` (the mean over all planned fits) and `cuts_made`.

The total is billed + open reservations + what is left to run at the measured rate times 1.10. Above
150 USD it cuts what has not been spent: first C4 with E1b, then C3 with E2. A cut stays cut in every
later plan. After the opening nothing is cut: only `after-opening` plans, and admission alone decides.

A job's estimate is its remaining fits at the measured rate, and at least what gives it a reservation
(1.25 times) that pays the launcher's margins and its longest shard: the margins do not shrink with the
job, so this matters when a few fits are left.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xl import exec_freeze as XF  # noqa: E402
from xl import exec_ledger as EL  # noqa: E402
from xl import ledger as LG  # noqa: E402

_C = XF.constants()
# the protocol's three checks, and one plan before E0 and one for resuming after the opening
CHECKS = ("initial", *(c.replace(" ", "-") for c in _C["budget"]["checks"]), "after-opening")
MARGINS_MIN = LG.WATCHDOG_MIN + LG.SETUP_MIN + LG.REJECTED_MIN
# the search's cycles 02, 03, 05 and 06, everything included (protocol, section 10)
SEARCH_USD_PER_FIT = _C["budget"]["planning_usd_per_fit"]
SEARCH_GPU_H_PER_FIT = _C["budget"]["planning_gpu_h_per_fit"]
SEARCH_SIM_H_PER_S = (6987.0, 6501.0)  # H and F in training (docs/hrl-search.md, A2)
FIT_SIM_H = _C["fit"]["simulated_h"]
OVERHEAD = SEARCH_GPU_H_PER_FIT / (FIT_SIM_H / (sum(SEARCH_SIM_H_PER_S) / 2) / 3600)
ARMS = tuple(_C["arms"]["order"])


def predicted(rates: dict | None) -> tuple[dict, dict]:
    """(rates as recorded, predicted USD of one fit of each arm)."""
    if rates is None:
        return (dict(source="planning: the search's cycles", usd_per_gpu_hour=LG.PLANNING_USD_PER_GPU_H,
                     sim_hours_per_s=None), {a: SEARCH_USD_PER_FIT for a in ARMS})
    sph = dict(rates.get("sim_hours_per_s") or {})
    sph.setdefault("H-free", sph.get("H"))
    price = rates.get("usd_per_gpu_hour")
    bad = [k for k, v in [("usd_per_gpu_hour", price), *((a, sph.get(a)) for a in ARMS)]
           if not (LG._num(v) and v > 0)]
    if bad:
        raise ValueError(f"rates: positive numbers are needed for {bad}")
    usd = {a: FIT_SIM_H / sph[a] / 3600 * OVERHEAD * price for a in ARMS}
    return dict(source="E0 bench", usd_per_gpu_hour=float(price),
                sim_hours_per_s={a: float(sph[a]) for a in ARMS}), usd


def calibration(rows: list[dict], fit_usd: dict) -> float:
    """Billed over predicted, over the runs of fit jobs that completed fits; 1 before there is one."""
    billed, pred = 0.0, 0.0
    for j in EL.JOBS:
        if j.env is None:
            continue
        left = len(j.fits())
        mean = sum(fit_usd[a] for a in j.arms) / len(j.arms)
        for r in EL.job_rows(rows, j.name):
            n = EL.run_fits(r, j, left)
            left -= n
            if n:
                billed += LG.row_usd(r)[0] + sum(float(c.get("usd_delta") or 0.0) for c in rows
                                                 if c.get("kind") == "correction"
                                                 and c.get("corrects") == r["row_id"])
                pred += n * mean
    return billed / pred if pred > 0 and billed > 0 else 1.0


def shards(job: EL.Job, gpus: int) -> list[list[dict]]:
    fits = job.fits()
    return [fits[i::gpus] for i in range(gpus)]


def floor_usd(gpus: int, fits: int, usd_per_fit: float, price: float, factor: float) -> float:
    """The least estimate whose reservation pays the margins and `fits` fits shared by `gpus`."""
    run = max(LG.MIN_RUN_MIN, math.ceil(math.ceil(fits / gpus) * usd_per_fit / price * 60))
    return (MARGINS_MIN + run + 1) * gpus * price / 60 / factor  # + 1: pod_minutes rounds down


def make_plan(check: str, rows: list[dict], rates: dict | None = None, previous: dict | None = None) -> dict:
    """The plan from the ledger's rows. A function of its arguments: same inputs, same digest."""
    if check not in CHECKS:
        raise ValueError(f"check must be one of {CHECKS}: {check!r}")
    opened = any(r.get("kind") == "confirmation_open" for r in rows)
    if opened != (check == "after-opening"):
        raise PermissionError("the confirmation is open: nothing is cut any more, and the only check is "
                              "after-opening" if opened else "after-opening: the confirmation is not open")
    if check in CHECKS[2:] and previous is None:
        raise ValueError(f"the check {check} needs the previous plan: its cuts stay")
    if check != "initial" and rates is None:
        raise ValueError(f"the check {check} needs E0's rates")
    if previous is not None and previous.get("sha256") != EL.plan_digest(previous):
        raise PermissionError("the previous plan's content does not match its digest")
    g = EL.programme()
    b = LG.budget(rows, g.cap)
    rec, fit_usd = predicted(rates)
    factor = calibration(rows, fit_usd)
    fit_usd = {a: v * factor for a, v in fit_usd.items()}
    reserved = {(r.get("config") or {}).get("job"): r for r in LG.open_reservations(rows)}

    jobs, cost = {}, {}  # cost: what is left of a job at the measured rate, before the margin
    for j in EL.JOBS:
        left = 0 if EL.is_done(rows, j.name) else EL.fits_left(rows, j.name)
        if j.env is None:
            cost[j.name] = 0.0 if EL.is_done(rows, j.name) else EL.E0_USD
        else:
            # the arms of a job take turns in its fits: what is left is priced at their mean
            cost[j.name] = left * sum(fit_usd[a] for a in j.arms) / len(j.arms)
        status = "done" if EL.is_done(rows, j.name) else "reserved" if j.name in reserved else "to run"
        jobs[j.name] = dict(run_id=j.run_id, env=j.env, arms=list(j.arms), fits=len(j.fits()),
                            fits_left=left, status=status)
    for name in (previous or {}).get("cuts", []):
        if jobs[name]["status"] == "to run":
            jobs[name]["status"] = "cut"

    def margin(name):
        return cost[name] * (1.0 if name == "E0" else EL.MARGIN)

    def total():
        t = b["billed_usd"] + b["reserved_usd"]
        for name, e in jobs.items():
            if e["status"] == "to run":
                t += margin(name)
            elif e["status"] == "reserved":  # what its reservation does not cover
                t += max(0.0, margin(name) - float(reserved[name].get("reserve_usd") or 0.0))
        return t

    before = total()
    if check not in ("initial", "after-opening"):
        for pair in EL.CUTS:
            if total() > g.cap + 1e-9:
                for name in pair:
                    if jobs[name]["status"] == "to run":
                        jobs[name]["status"] = "cut"
    cuts = [n for n, e in jobs.items() if e["status"] == "cut"]
    after = total()

    tight, acc = [], b["billed_usd"] + b["reserved_usd"]
    for j in EL.JOBS:
        e = jobs[j.name]
        e["cost_usd"] = round(cost[j.name], 6)
        if e["status"] != "to run":
            continue
        e["gpus"] = 1 if j.env is None else min(EL.GPUS, e["fits_left"])
        least = 0.0
        if j.env is not None:
            slow = max(fit_usd[a] for a in j.arms)  # which arms are left is not known: the dearest
            least = floor_usd(e["gpus"], e["fits_left"], slow, rec["usd_per_gpu_hour"], g.reserve_factor)
        e["estimate_usd"] = round(max(cost[j.name], least), 6)
        res = min(g.reserve_factor * e["estimate_usd"], g.max_reservation)
        e["reservation_usd"] = res
        e["reservation_capped"] = g.reserve_factor * e["estimate_usd"] > g.max_reservation
        e.update(LG.pod_minutes(res, e["gpus"], rec["usd_per_gpu_hour"]))
        e["shards"] = shards(j, e["gpus"]) if j.env is not None else []
        if acc + res > g.cap + 1e-9:
            tight.append(j.name)
        acc += margin(j.name)

    # just before the opening C1 and C2 must both be admissible, one after the other, if each costs its reservation: 1.25
    # times its estimate, also where one reservation holds less (at most 25 USD)
    level = b["billed_usd"] + b["reserved_usd"] + sum(
        g.reserve_factor * jobs[n]["estimate_usd"] for n in EL.NEVER_CUT if jobs[n]["status"] == "to run")
    payable = opened or (after <= g.cap + 1e-9 and (check != "before-opening" or level <= g.cap + 1e-9))

    all_fits = [f for j in EL.JOBS for f in j.fits()]
    plan = dict(check=check, cap_usd=g.cap, billed_usd=round(b["billed_usd"], 6),
                reserved_usd=round(b["reserved_usd"], 6), rates=rec, rate_calibration=round(factor, 9),
                # `sha256`, `usd_per_fit` and `cuts_made` are what `exec_freeze.build` takes as its plan
                usd_per_fit=round(sum(fit_usd[f["arm"]] for f in all_fits) / len(all_fits), 6),
                usd_per_fit_by_arm={a: round(v, 6) for a, v in fit_usd.items()},
                cuts_made=[group[0] for group in EL.CUTS if group[0] in cuts],
                total_before_cuts_usd=round(before, 6), total_usd=round(after, 6), cuts=cuts,
                confirmation_payable=bool(payable), opening_level_usd=round(level, 6), not_admissible_at_margin=tight,
                order=[j.name for j in EL.JOBS], jobs=jobs,
                previous_sha256=(previous or {}).get("sha256"))
    plan["sha256"] = EL.plan_digest(plan)
    return plan


def show(plan: dict) -> None:
    print(f"check {plan['check']}: billed {plan['billed_usd']:.2f}, reserved {plan['reserved_usd']:.2f}, total "
          f"{plan['total_before_cuts_usd']:.2f} before cuts, {plan['total_usd']:.2f} after, cap {plan['cap_usd']:.0f} USD")
    print("| Job | Status | Fits left | Estimate | Reservation | GPUs | max-minutes |")
    for name, e in plan["jobs"].items():
        run = e["status"] == "to run"
        print(f"| {name} | {e['status']} | {e['fits_left']} | "
              + (f"{e['estimate_usd']:.2f} | {e['reservation_usd']:.2f} | {e['gpus']} | {e['max_minutes']} |"
                 if run else "- | - | - | - |"))
    print(f"cuts: {plan['cuts'] or 'none'}")
    if plan["not_admissible_at_margin"]:
        print(f"WARNING: at 1.10 times the rate the reservation of {plan['not_admissible_at_margin']} would be refused")
    if plan["check"] == "before-opening":
        print(f"C1 and C2 at their reservations, with what is billed and reserved: {plan['opening_level_usd']:.2f} USD")
    if not plan["confirmation_payable"]:
        print("C1 and C2 CANNOT BE PAID: the confirmation is not opened; the study is reported as not run")
    print(f"plan sha256 {plan['sha256']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", type=Path, default=None, help="default: results/exec-study/ledger.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--check", choices=CHECKS, required=True)
    p.add_argument("--rates", type=Path, default=None)
    p.add_argument("--previous", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("reserve")
    r.add_argument("--plan", type=Path, required=True)
    r.add_argument("--job", choices=tuple(EL.BY_NAME), required=True)
    r.add_argument("--commit", default=None)
    r.add_argument("--note", default=None)
    a = ap.parse_args(argv)
    path = a.ledger or EL.programme().path
    if a.cmd == "plan":
        plan = make_plan(a.check, LG.budget_rows(path), json.loads(a.rates.read_text()) if a.rates else None,
                         EL.load_plan(a.previous) if a.previous else None)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
        show(plan)
        return 0 if plan["confirmation_payable"] else 2
    row = EL.reserve_job(EL.load_plan(a.plan), a.job, commit=a.commit or LG.git_commit(require_clean=False),
                         path=path, note=a.note)
    print(json.dumps(dict(row_id=row["row_id"], run_id=row["run_id"], reserve_usd=row["reserve_usd"],
                          gpus=row.get("gpus"), max_minutes=row.get("max_minutes"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
