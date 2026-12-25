#!/usr/bin/env python
"""Operator's entry to the HRL search's ledger and budget counter (docs/hrl-search.md, section 6).

    uv run python tools/hrl_ledger.py status
    uv run python tools/hrl_ledger.py reserve --run-id <id> --cycle <cycle> --estimate-usd <x> \\
        --gpus 5 [--usd-per-gpu-hour 0.89] [--config cfg.json] [--seeds 0 1 2 3 4] [--data '{...}']
        # before a pod starts: admission against the 1,000 USD cap, a `running` row reserving twice
        # the estimate; prints the row id and the launcher's --max-minutes for that reservation
        # production: the local ledger must equal origin/v2's; merge the row on v2 before the pod
    uv run python tools/hrl_ledger.py launch-check --reservation <row_id>
        # the reservation is open and merged on origin/v2; prints the launcher's --max-minutes
    uv run python tools/hrl_ledger.py close --reservation <row_id> --launcher-out <launcher --out> \\
        [--outcome <run dir>/summary.json] [--status ok|failed|abandoned] [--reason "..."]
        # after the pod ends: billed GPU-hours and USD of every pod of the run (rejected, failed,
        # idle and timed-out pods included) from tools/runpod_job.py's spend file
    uv run python tools/hrl_ledger.py cancel --reservation <row_id> --launcher-out <dir> --reason "..."
        # a reservation whose pod never started (nothing billed)
    uv run python tools/hrl_ledger.py enter-billed --run-id <id> --cycle <c> --spend-file <f> \\
        [--run <launcher --name>] --status ok|failed|abandoned [--outcome f.json] [--reason "..."]
        # hand entry of pods already billed before the ledger existed (no reservation)
    uv run python tools/hrl_ledger.py correct --corrects <row_id> --usd-delta <x> --reason "..."
        # reconciliation with the provider's billing

`--ledger` defaults to the search's production ledger (results/hrl-search/ledger.jsonl). With
`--ledger ../../results/exec-study/ledger.jsonl` the same commands serve the execution study, on its
terms (150 USD, reservations of 1.25 times the estimate, at most 25 USD); its reservations are made
from a budget plan with tools/exec_budget.py. Rows are appended, never edited; the authoritative
copy is the one merged on v2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xl import ledger as LG  # noqa: E402


def _commit(arg):
    return arg or LG.git_commit(require_clean=False)


def _json(arg, default):
    if arg is None:
        return default
    p = Path(arg)
    return json.loads(p.read_text()) if p.exists() else json.loads(arg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    r = sub.add_parser("reserve")
    r.add_argument("--run-id", required=True)
    r.add_argument("--cycle", required=True)
    r.add_argument("--estimate-usd", type=float, required=True)
    r.add_argument("--gpus", type=int, default=None)
    r.add_argument("--usd-per-gpu-hour", type=float, default=LG.PLANNING_USD_PER_GPU_H)
    r.add_argument("--config", default=None, help="JSON file or string")
    r.add_argument("--seeds", type=int, nargs="*", default=[])
    r.add_argument("--data", default=None, help="JSON file or string (key streams, sets)")
    r.add_argument("--commit", default=None)
    r.add_argument("--note", default=None)
    c = sub.add_parser("close")
    c.add_argument("--reservation", required=True)
    c.add_argument("--spend-file", type=Path, default=None)
    c.add_argument("--launcher-out", type=Path, default=None,
                   help="the launcher's --out: its spend.jsonl, and pod.json, whose pod must be billed")
    c.add_argument("--run", default=None, help="the launcher's --name (default: the run id)")
    c.add_argument("--gpu-hours", type=float, default=None)
    c.add_argument("--usd", type=float, default=None)
    c.add_argument("--status", choices=LG.CLOSED, default=None)
    c.add_argument("--outcome", default=None, help="JSON file or string")
    c.add_argument("--reason", default=None)
    c.add_argument("--commit", default=None)
    e = sub.add_parser("enter-billed")
    e.add_argument("--run-id", required=True)
    e.add_argument("--cycle", required=True)
    e.add_argument("--spend-file", type=Path, required=True)
    e.add_argument("--run", default=None, help="the launcher's --name (default: the run id)")
    e.add_argument("--status", choices=LG.CLOSED, required=True)
    e.add_argument("--outcome", default=None)
    e.add_argument("--reason", default=None)
    e.add_argument("--config", default=None)
    e.add_argument("--seeds", type=int, nargs="*", default=[])
    e.add_argument("--data", default=None)
    e.add_argument("--commit", default=None)
    lc = sub.add_parser("launch-check")
    lc.add_argument("--reservation", required=True)
    lc.add_argument("--no-fetch", action="store_true", help="do not fetch origin/v2 first")
    cn = sub.add_parser("cancel")
    cn.add_argument("--reservation", required=True)
    cn.add_argument("--reason", required=True)
    cn.add_argument("--launcher-out", type=Path, required=True,
                    help="the launcher's --out; refused if it shows a deployed pod")
    k = sub.add_parser("correct")
    k.add_argument("--corrects", required=True)
    k.add_argument("--usd-delta", type=float, required=True)
    k.add_argument("--reason", required=True)
    k.add_argument("--commit", default=None)
    a = ap.parse_args(argv)
    path = a.ledger

    if a.cmd == "status":
        print(json.dumps(LG.budget(LG.budget_rows(path), LG.terms(path).cap), indent=1))
        return 0
    if a.cmd == "reserve":
        row = LG.reserve(a.run_id, a.cycle, a.estimate_usd, config=_json(a.config, {}),
                         seeds=a.seeds, data=_json(a.data, {}), commit=_commit(a.commit), path=path,
                         gpus=a.gpus, usd_per_gpu_hour=a.usd_per_gpu_hour, note=a.note)
        print(json.dumps(dict(row_id=row["row_id"], reserve_usd=row["reserve_usd"],
                              max_minutes=row.get("max_minutes"),
                              pod_timeout_min=row.get("pod_timeout_min"))))
        return 0
    if a.cmd == "launch-check":
        if not a.no_fetch and LG.is_production(path):
            LG._git("fetch", "-q", "origin", "v2")  # a stale origin/v2 could hide a later close
        r = LG.check_launch(a.reservation, path)
        print(json.dumps(dict(row_id=r["row_id"], run_id=r["run_id"], reserve_usd=r["reserve_usd"],
                              max_minutes=r.get("max_minutes"), gpus=r.get("gpus"))))
        return 0
    if a.cmd == "cancel":
        if (a.launcher_out / "pod.json").exists() or (a.launcher_out / "spend.jsonl").exists():
            raise SystemExit(f"{a.launcher_out} shows a deployed pod: close with its billing")
        row = LG.cancel(a.reservation, a.reason, path=path)
        print(json.dumps(dict(row_id=row["row_id"], status=row["status"])))
        return 0
    if a.cmd == "close":
        res = [r for r in LG.budget_rows(path) if r.get("row_id") == a.reservation]
        if not res:
            raise SystemExit(f"no row {a.reservation}")
        extra = {}
        if a.launcher_out is not None:
            a.spend_file = a.launcher_out / "spend.jsonl"
        if a.spend_file is not None:
            b = LG.billed_from_spend(LG.spend_rows(a.spend_file, a.run or res[0]["run_id"]))
            pj = (a.launcher_out or a.spend_file.parent) / "pod.json"
            if pj.exists():  # the accepted pod (written at deployment) must be among the billed
                last = json.loads(pj.read_text())["pod"]["id"]
                if last not in {x["pod"] for x in b["pods"]}:
                    raise SystemExit(f"pod {last} of {pj} has no billing row: the reservation "
                                     "stays open until the provider's billing is reconciled")
            gh, usd, st = b["gpu_hours"], b["usd"], b["status"]
            extra.update(pods=b["pods"], pod_hours=b["pod_hours"])
        else:
            if a.gpu_hours is None or a.usd is None:
                raise SystemExit("give --spend-file, or --gpu-hours and --usd (billed)")
            gh, usd, st = a.gpu_hours, a.usd, "ok"
        row = LG.close(a.reservation, a.status or st, gpu_hours=gh, usd=usd,
                       outcome=_json(a.outcome, None), path=path, reason=a.reason,
                       commit=a.commit, **extra)
        print(json.dumps(dict(row_id=row["row_id"], status=row["status"], gpu_hours=gh, usd=usd)))
        return 0
    if a.cmd == "enter-billed":
        b = LG.billed_from_spend(LG.spend_rows(a.spend_file, a.run or a.run_id))
        row = LG.enter_billed(a.run_id, a.cycle, a.status, gpu_hours=b["gpu_hours"], usd=b["usd"],
                              outcome=_json(a.outcome, None), commit=_commit(a.commit),
                              config=_json(a.config, {}), seeds=a.seeds, data=_json(a.data, {}),
                              reason=a.reason, path=path, pods=b["pods"],
                              pod_hours=b["pod_hours"], source=str(a.spend_file))
        print(json.dumps(dict(row_id=row["row_id"], gpu_hours=b["gpu_hours"], usd=b["usd"])))
        return 0
    if a.cmd == "correct":
        row = LG.correct(a.corrects, a.usd_delta, a.reason, commit=_commit(a.commit), path=path)
        print(json.dumps(dict(row_id=row["row_id"])))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
