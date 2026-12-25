"""Append-only run ledger of the HRL search (docs/hrl-search.md, section "Ledger").

One JSON object per line in `results/hrl-search/ledger.jsonl` (repository root). Every run of the
programme gets a row, including failed and abandoned runs, and every use of the confirmation
stream gets one (`xl.confirm`). Rows are never edited or deleted: a correction is a new row that
names the row it corrects (`corrects`).

Required fields of every row: `kind`, `run_id`, `commit`, `config`, `seeds`, `data`,
`gpu_hours`, `outcome`, `status`. `ts` (UTC, ISO 8601) and `row_id` are added on append.
`outcome` may be null (a failed, abandoned or still running run), but the key must be present,
so a missing outcome is visible rather than silently absent.

The same discipline serves more than one programme. A `Programme` is a ledger with its terms
(cap, reservation factor, largest reservation). The HRL search's constants are the default one;
the execution study (docs/exec-study-protocol.md, section 10) is the other. A ledger is
"production" (its history is origin/v2's) if it is a programme's; its terms follow from its path.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import fcntl
import json
import math
import os
import subprocess
import threading
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_LEDGER = REPO / "results" / "hrl-search" / "ledger.jsonl"

CLOSED = ("ok", "failed", "abandoned")


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


REQUIRED = ("kind", "run_id", "commit", "config", "seeds", "data", "gpu_hours", "outcome", "status")
KINDS = ("exploration", "confirmation_open", "confirmation_result", "real_data_seal", "correction", "merge_repair")
STATUSES = {
    "exploration": ("running", "ok", "failed", "abandoned"),
    "confirmation_open": ("opened",),
    "confirmation_result": ("pass", "fail", "invalid", "merged"),  # merged: the execution study's, no verdict
    "real_data_seal": ("sealed",),
    "correction": ("ok",),
    "merge_repair": ("authorised",),  # the execution study's (exec_streams.write_repair)
}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                          check=True).stdout


def ledger_dir_rel() -> str:
    return DEFAULT_LEDGER.parent.relative_to(REPO).as_posix()


def git_commit(require_clean: bool = True) -> str:
    """HEAD of the repository; with require_clean, refuse a working tree with changes to tracked
    files or with untracked files that are not ignored (a candidate is frozen at a commit, so the
    code that runs must be that commit's, and an untracked module could be imported). The
    ledger's own directory is excluded: rows appended since the last commit are not code."""
    head = _git("rev-parse", "HEAD").strip()
    if require_clean:
        dirty = _git("status", "--porcelain", "--untracked-files=normal", "--", ".",
                     f":(exclude){ledger_dir_rel()}").strip()
        if dirty:
            raise PermissionError(f"working tree differs from {head} outside {ledger_dir_rel()}: "
                                  f"{dirty.splitlines()[:3]}; commit or remove first")
    return head


def code_changed_since(commit: str) -> list[str]:
    """Files outside the ledger's directory that differ between `commit` and HEAD."""
    out = _git("diff", "--name-only", commit, "HEAD", "--", ".", f":(exclude){ledger_dir_rel()}")
    return [x for x in out.splitlines() if x.strip()]


def committed_rows(ref: str, path: Path | str | None = None) -> list[dict]:
    """Rows of a production ledger (default: the search's) as committed at `ref` (e.g. origin/v2);
    [] if absent."""
    p = Path(path) if path is not None else DEFAULT_LEDGER
    rel = p.resolve().relative_to(REPO.resolve()).as_posix()
    try:
        text = _git("show", f"{ref}:{rel}")
    except subprocess.CalledProcessError:
        listed = _git("ls-tree", "--name-only", ref, "--", rel).strip()
        if listed:
            raise
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def validate(row: dict) -> None:
    missing = [k for k in REQUIRED if k not in row]
    if missing:
        raise ValueError(f"ledger row lacks required fields {missing}")
    if row["kind"] not in KINDS:
        raise ValueError(f"unknown ledger row kind {row['kind']!r}")
    if row["status"] not in STATUSES[row["kind"]]:
        raise ValueError(f"status {row['status']!r} not allowed for kind {row['kind']!r}")
    if not isinstance(row["seeds"], list) or not all(isinstance(s, int) for s in row["seeds"]):
        raise ValueError("seeds must be a list of ints")
    if row["gpu_hours"] is not None and (not isinstance(row["gpu_hours"], (int, float))
                                         or row["gpu_hours"] < 0):
        raise ValueError("gpu_hours must be a non-negative number or null")
    if row["kind"] == "correction" and "corrects" not in row:
        raise ValueError("a correction row must name the row it corrects (corrects)")
    for k in ("usd", "reserve_usd", "estimate_usd", "pod_hours"):
        if k in row and row[k] is not None and not _num(row[k]):
            raise ValueError(f"{k} must be a finite non-negative number")
    if row["gpu_hours"] is not None and not math.isfinite(row["gpu_hours"]):
        raise ValueError("gpu_hours must be finite")
    if row["kind"] == "exploration" and row["status"] == "running" and not _num(row.get("reserve_usd")):
        raise ValueError("a running row must reserve a finite non-negative reserve_usd")
    if "closes" in row and not (row["kind"] == "exploration" and row["status"] in CLOSED):
        raise ValueError("only a closed exploration row may close a reservation")
    if row["kind"] == "correction" and row.get("usd_delta") is not None:
        d = row["usd_delta"]
        if not (isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d)):
            raise ValueError("a correction's usd_delta must be finite")
    if "billed_in" in row and row["kind"] != "confirmation_result":
        raise ValueError("only a confirmation result may name the row that billed its pods")
    if row.get("pods") is not None:
        ids = [x.get("pod") for x in row["pods"]]
        if not ids or not all(ids) or len(set(ids)) != len(ids):
            raise ValueError("every billed pod needs a distinct id")


def check_relations(row: dict, rows: list[dict]) -> None:
    """Invariants between a new row and the ledger it joins (checked by `append` under the lock,
    for every writer): unique row id; a closing row closes an open reservation of its own run;
    a correction of spend targets a charged row and keeps it non-negative; `billed_in` names a
    closed exploration row; no pod is charged twice."""
    if any(r.get("row_id") == row["row_id"] for r in rows):
        raise ValueError(f"row_id {row['row_id']} is already in the ledger")
    if "closes" in row:
        tgt = [r for r in open_reservations(rows) if r["row_id"] == row["closes"]]
        if not tgt or tgt[0].get("run_id") != row.get("run_id"):
            raise PermissionError(f"{row['closes']} is not an open reservation of run "
                                  f"{row.get('run_id')!r}")
    if row["kind"] == "correction" and row.get("usd_delta") is not None:
        tgt = [r for r in _charge_rows(rows) if r.get("row_id") == row.get("corrects")]
        if not tgt:
            raise ValueError(f"no charged row {row.get('corrects')} to correct")
        prev = sum(float(r.get("usd_delta") or 0.0) for r in rows
                   if r.get("kind") == "correction" and r.get("corrects") == row["corrects"])
        if row_usd(tgt[0])[0] + prev + row["usd_delta"] < -1e-9:
            raise ValueError("a correction cannot make a charge negative")
        if not row.get("reason"):
            raise ValueError("a correction needs a reason")
    if "billed_in" in row:
        if not any(r.get("row_id") == row["billed_in"] and r.get("kind") == "exploration"
                   and r.get("status") in CLOSED for r in rows):
            raise ValueError(f"billed_in {row['billed_in']} is not a closed exploration row")
    if row.get("pods") is not None:
        again = sorted({x["pod"] for x in row["pods"]} & _charged_pods(rows))
        if again:
            raise PermissionError(f"pods {again[:3]} are already charged in the ledger")


_LOCKS: dict[str, threading.RLock] = {}
_HELD = threading.local()


@contextlib.contextmanager
def locked(path: Path | str | None = None):
    """Exclusive lock on `<ledger>.lock` for a read-check-append sequence, so that two processes
    (flock) or threads (a lock per ledger) cannot both pass a check (e.g. the attempt cap)
    before either has written its row. Re-entrant within a thread, so `append` takes it too."""
    path = Path(path) if path is not None else DEFAULT_LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    key = str(path.resolve())
    rl = _LOCKS.setdefault(key, threading.RLock())
    with rl:
        depth = getattr(_HELD, "d", {})
        _HELD.d = depth
        if depth.get(key, 0):
            depth[key] += 1
            try:
                yield path
            finally:
                depth[key] -= 1
            return
        with open(path.with_name(path.name + ".lock"), "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            depth[key] = 1
            try:
                yield path
            finally:
                depth[key] = 0
                fcntl.flock(f, fcntl.LOCK_UN)


def append(row: dict, path: Path | str | None = None) -> dict:
    """Validate and append one row (exclusive lock, every relation checked against the rows
    already written, fsync). Returns the row as written."""
    path = Path(path) if path is not None else DEFAULT_LEDGER
    row = dict(row)
    row.setdefault("ts", dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    row.setdefault("row_id", uuid.uuid4().hex)
    validate(row)
    line = json.dumps(row, sort_keys=True, default=str, allow_nan=False)
    if "\n" in line:
        raise ValueError("ledger row serialises to more than one line")
    with locked(path):
        rows = budget_rows(path) if is_production(path) else read(path)
        check_relations(row, rows)
        _write_line(path, line)
    return row


def _write_line(path: Path, line: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read(path: Path | str | None = None) -> list[dict]:
    """All rows, in order. A missing ledger is empty. A malformed line raises: the ledger is the
    record, and a damaged record must be repaired by a person, not skipped."""
    path = Path(path) if path is not None else DEFAULT_LEDGER
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        try:
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"{path}:{i}: malformed ledger line") from e
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return rows


# ------------------------------------------------------------------------------------------------
# Budget counter (docs/hrl-search.md, sections 6 and 8.2)
# ------------------------------------------------------------------------------------------------
CAP_USD = 1000.0  # the phase's GPU budget
RESERVE_FACTOR = 2.0  # a running row reserves twice its estimate
PLANNING_USD_PER_GPU_H = 0.89  # RTX 4090 (docs/protocol-xl.md); only for rows without `usd`
# tools/runpod_job.py: the job's --max-minutes count from the accepted pod's deployment, its
# watchdog removes the pod --max-minutes + 20 after the job starts (setup in between), and up to
# four pods may be rejected first (billed minutes each). The pod time a reservation pays for must
# cover all of it: --max-minutes = reserved minutes - WATCHDOG - SETUP - REJECTED.
WATCHDOG_MIN, SETUP_MIN, REJECTED_MIN, MIN_RUN_MIN = 20, 30, 20, 10


class BudgetExceeded(PermissionError):
    pass


def _charge_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if (r.get("kind") == "exploration" and r.get("status") in CLOSED)
            or r.get("kind") == "confirmation_result"]


def row_usd(row: dict) -> tuple[float, bool]:
    """(billed USD of a row, priced at the planning rate). Closed exploration rows carry billed
    `usd`; corrections `usd_delta`; a confirmation result without `usd` and without a closing row
    that billed its pods (`billed_in`) is priced from its `gpu_hours` at the planning rate."""
    if row.get("kind") == "correction":
        return float(row.get("usd_delta") or 0.0), False
    if row not in _charge_rows([row]) or row.get("billed_in"):
        return 0.0, False
    if _num(row.get("usd")):
        return float(row["usd"]), False
    if _num(row.get("gpu_hours")):
        return float(row["gpu_hours"]) * PLANNING_USD_PER_GPU_H, True
    return 0.0, False


def open_reservations(rows: list[dict]) -> list[dict]:
    """`running` rows that no later closed exploration row of the same run closes."""
    out = []
    for i, r in enumerate(rows):
        if r.get("kind") != "exploration" or r.get("status") != "running":
            continue
        closed = any(x.get("closes") == r["row_id"] and x.get("kind") == "exploration"
                     and x.get("status") in CLOSED and x.get("run_id") == r.get("run_id")
                     for x in rows[i + 1:])
        if not closed:
            out.append(r)
    return out


@dataclasses.dataclass(frozen=True)
class Programme:
    """A ledger and the terms its reservations are admitted on."""

    path: Path
    cap: float  # USD, billed spend and open reservations together
    reserve_factor: float  # a reservation is this times its estimate ...
    max_reservation: float | None = None  # ... and at most this


SEARCH, EXEC_STUDY = "hrl-search", "exec-study"


def programmes() -> dict[str, Programme]:
    """Every programme by name. Made at each call: the paths follow REPO and DEFAULT_LEDGER."""
    return {SEARCH: Programme(DEFAULT_LEDGER, CAP_USD, RESERVE_FACTOR),
            EXEC_STUDY: Programme(REPO / "results" / "exec-study" / "ledger.jsonl", 150.0, 1.25, 25.0)}


def programme_of(path) -> Programme | None:
    """The programme whose ledger `path` is (None: the search's); None for any other file."""
    p = (Path(path) if path is not None else DEFAULT_LEDGER).resolve()
    return next((g for g in programmes().values() if g.path.resolve() == p), None)


def terms(path=None) -> Programme:
    """The terms of a ledger: its programme's; any other file (a test's) has the search's."""
    return programme_of(path) or programmes()[SEARCH]


def budget(rows: list[dict], cap: float = CAP_USD) -> dict:
    billed, priced = 0.0, 0
    for r in rows:
        u, p = row_usd(r)
        billed += u
        priced += p
    reserved = sum(float(r.get("reserve_usd") or 0.0) for r in open_reservations(rows))
    return dict(cap_usd=cap, billed_usd=billed, reserved_usd=reserved,
                free_usd=cap - billed - reserved, rows_priced_at_planning_rate=priced,
                open_reservations=[r["run_id"] for r in open_reservations(rows)])


def is_production(path) -> bool:
    return programme_of(path) is not None


def budget_rows(path: Path | str | None = None) -> list[dict]:
    """Rows the budget counts: for the production ledger, the rows committed on origin/v2 plus
    local rows not yet merged (fail-closed: no origin/v2, no admission); for any other ledger,
    the file."""
    p = Path(path) if path is not None else DEFAULT_LEDGER
    local = read(p)
    if not is_production(p):
        return local
    try:
        _git("rev-parse", "--verify", "origin/v2")
        hist = committed_rows("origin/v2", p)
    except subprocess.CalledProcessError as e:
        raise PermissionError("the authoritative ledger (origin/v2) cannot be read: fetch first; "
                              "no admission without it") from e
    seen = {r.get("row_id") for r in hist}
    return hist + [r for r in local if r.get("row_id") not in seen]


def _require_synced(p: Path) -> None:
    """Production: the local ledger equals origin/v2's, so a reservation is made against the
    whole history; it must then be merged on v2 before its pod starts (`check_launch`), which
    serialises reservations across machines."""
    if is_production(p):
        try:
            _git("rev-parse", "--verify", "origin/v2")
            hist = committed_rows("origin/v2", p)
        except subprocess.CalledProcessError as e:
            raise PermissionError("the authoritative ledger (origin/v2) cannot be read: fetch "
                                  "first; no admission without it") from e
        canon = lambda rs: [json.dumps(r, sort_keys=True, default=str) for r in rs]  # noqa: E731
        if canon(read(p)) != canon(hist):
            raise PermissionError("the local ledger differs from origin/v2's: merge its rows (or "
                                  "fetch) before reserving")


def admit(rows: list[dict], estimate_usd: float, cap: float = CAP_USD,
          reserve_factor: float = RESERVE_FACTOR, max_reservation: float | None = None) -> dict:
    """Admission (section 6): billed spend + open reservations + this run's reservation (twice its
    estimate; a programme's own factor and largest reservation) within the cap. Raises
    BudgetExceeded otherwise."""
    if not _num(estimate_usd):
        raise ValueError("estimate_usd must be a finite non-negative number")
    b = budget(rows, cap)
    need = reserve_factor * float(estimate_usd)
    if max_reservation is not None:
        need = min(need, max_reservation)
    if not math.isfinite(b["billed_usd"]) or b["billed_usd"] < 0:
        raise BudgetExceeded("the ledger's billed spend is not a finite non-negative number")
    if b["billed_usd"] + b["reserved_usd"] + need > cap + 1e-9:
        raise BudgetExceeded(f"admission refused: billed {b['billed_usd']:.2f} + reserved "
                             f"{b['reserved_usd']:.2f} + this reservation {need:.2f} USD exceed the "
                             f"cap of {cap:.2f} USD")
    return dict(b, reserve_usd=need)


def pod_minutes(reserve_usd: float, gpus: int, usd_per_gpu_hour: float) -> dict:
    """The pod time a reservation pays for, and the launcher's --max-minutes within it."""
    total = int(reserve_usd / (gpus * usd_per_gpu_hour) * 60)
    run = total - WATCHDOG_MIN - SETUP_MIN - REJECTED_MIN
    if run < MIN_RUN_MIN:
        raise ValueError(f"a reservation of {reserve_usd:.2f} USD pays {total} minutes of a "
                         f"{gpus}-GPU pod: less than the launcher's setup, rejected pods and "
                         f"watchdog margins plus {MIN_RUN_MIN} minutes")
    return dict(pod_timeout_min=total, max_minutes=run)


def reserve(run_id: str, cycle: str, estimate_usd: float, *, config: dict, seeds: list[int],
            data: dict, commit: str, path: Path | str | None = None, gpus: int | None = None,
            usd_per_gpu_hour: float = PLANNING_USD_PER_GPU_H, note: str | None = None,
            cap: float | None = None, programme: Programme | None = None) -> dict:
    """Write a `running` row that reserves the programme's multiple of the estimate (the search's:
    twice; `programme` defaults to the one of the ledger's path), after the admission check, under
    the ledger's lock. With `gpus`, the row carries the pod time the reservation pays for and the
    launcher's `--max-minutes` (setup, rejected pods and watchdog margins deducted)."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if is_mandate_cycle(config) and (not seeds or any(k not in config for k in PLAN_KEYS)):
        raise ValueError(f"a mandate cycle's reservation names its plan: seeds and {PLAN_KEYS} in "
                         "its config (amendment A3); a bench or controls run names its stage")
    if programme is not None and path is None:
        path = programme.path
    g = programme or terms(path)
    cap = g.cap if cap is None else cap
    with locked(path) as p:
        if float(estimate_usd) > 0:  # a zero reservation (local CPU run) cannot move the cap
            _require_synced(p)
        rows = budget_rows(p)
        if any(r.get("run_id") == run_id for r in open_reservations(rows)):
            raise PermissionError(f"run {run_id!r} already has an open reservation")
        a = admit(rows, estimate_usd, cap, g.reserve_factor, g.max_reservation)
        row = dict(kind="exploration", run_id=run_id, cycle=cycle, commit=commit, config=config,
                   seeds=[int(s) for s in seeds], data=data, gpu_hours=None, outcome=None,
                   status="running", estimate_usd=float(estimate_usd), reserve_usd=a["reserve_usd"],
                   admission=dict(billed_usd=a["billed_usd"], reserved_usd=a["reserved_usd"],
                                  cap_usd=cap))
        if gpus:
            row.update(gpus=int(gpus), usd_per_gpu_hour=float(usd_per_gpu_hour),
                       **pod_minutes(a["reserve_usd"], int(gpus), float(usd_per_gpu_hour)))
        if note:
            row["note"] = note
        return append(row, p)


def check_launch(reservation: str, path: Path | str | None = None,
                 programme: Programme | None = None) -> dict:
    """Before a pod starts: the reservation is open and, for the production ledger, merged on
    origin/v2 (so that no other machine admitted against a history without it)."""
    if programme is not None and path is None:
        path = programme.path
    g = programme or terms(path)
    p = Path(path) if path is not None else DEFAULT_LEDGER
    rows = budget_rows(p) if not is_production(p) else None
    if rows is None:
        budget_rows(p)  # raises without origin/v2
        rows = committed_rows("origin/v2", p)
    opened = open_reservations(rows)
    run = [r for r in opened if r["row_id"] == reservation]
    if not run:
        raise PermissionError(f"{reservation} is not an open reservation"
                              + (" on origin/v2 (merge it first)" if is_production(p) else ""))
    r = run[0]
    if not (r.get("gpus") and float(r.get("reserve_usd") or 0) > 0 and r.get("max_minutes")):
        raise PermissionError(f"{reservation} reserves no pod time (gpus, a positive amount and "
                              "the launcher's --max-minutes are required)")
    if g.max_reservation is not None and float(r["reserve_usd"]) > g.max_reservation + 1e-9:
        raise BudgetExceeded(f"{reservation} reserves {float(r['reserve_usd']):.2f} USD, above the "
                             f"{g.max_reservation:.2f} USD a reservation may hold")
    # the merged history may hold reservations admitted on different machines: this one may
    # launch only if it fits under the cap after the billed spend and every reservation before it
    billed = budget(rows)["billed_usd"]
    before = sum(float(x["reserve_usd"]) for x in opened[:opened.index(r) + 1])
    if billed + before > g.cap + 1e-9:
        raise BudgetExceeded(f"the history on origin/v2 is over the cap at {reservation}: billed "
                             f"{billed:.2f} + reservations up to it {before:.2f} USD")
    return r


def _charged_pods(rows: list[dict]) -> set:
    return {x.get("pod") for r in rows for x in (r.get("pods") or []) if x.get("pod")}


def _check_pods(rows: list[dict], pods) -> None:
    if pods is None:
        return
    ids = [x.get("pod") for x in pods]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("every billed pod needs a distinct id")
    again = sorted(set(ids) & _charged_pods(rows))
    if again:
        raise PermissionError(f"pods {again[:3]} are already charged in the ledger")


PLAN_KEYS = ("scale", "tuning_seed", "lrs", "arms_config_sha", "rate_check")


MANDATE_SCRIPT = "experiments/xl/run_mandate.py"


def is_mandate_cycle(config: dict) -> bool:
    """A reservation of a mandate cycle (run_mandate.py's `all` or `merge`, or no stage named)."""
    return isinstance(config, dict) and config.get("script") == MANDATE_SCRIPT \
        and config.get("stage") in (None, "all", "merge")


def check_plan(reservation_row: dict, outcome) -> None:
    """An outcome that carries its run's plan (run_mandate.py's summary) must be the plan its
    reservation made (review 3, finding 10): the seeds exactly, and every plan key the
    reservation's config names; a complete outcome's units must be the planned seeds. A
    reservation that names a plan (every mandate reservation since amendment A3) needs an outcome
    with its plan, unless the run closes without an outcome (failed or abandoned, with a reason).
    A shortened run cannot close as its reservation's."""
    cfg = reservation_row.get("config") or {}
    planned = is_mandate_cycle(cfg) and all(k in cfg for k in PLAN_KEYS)
    if outcome is None:
        return
    if not isinstance(outcome, dict) or "plan" not in outcome:
        if planned:
            raise PermissionError("this reservation names a plan: its outcome must carry the run's plan")
        return
    plan = outcome["plan"] or {}
    want = reservation_row.get("seeds") or []
    if want and [int(x) for x in plan.get("seeds", [])] != [int(x) for x in want]:
        raise PermissionError(f"the outcome's seeds {plan.get('seeds')} are not the reservation's "
                              f"{want}")
    cfg = reservation_row.get("config") or {}
    diff = [k for k in PLAN_KEYS if k in cfg and json.dumps(cfg[k]) != json.dumps(plan.get(k))]
    if diff:
        raise PermissionError(f"the outcome's plan differs from the reservation's in {diff}")
    if outcome.get("complete") is True and \
            [int(u) for u in outcome.get("units") or []] != [int(x) for x in plan.get("seeds", [])]:
        raise PermissionError(f"a complete outcome's units {outcome.get('units')} are not its plan's "
                              f"seeds {plan.get('seeds')}")


def close(reservation: str, status: str, *, gpu_hours: float, usd: float, outcome,
          path: Path | str | None = None, reason: str | None = None, commit: str | None = None,
          pods: list[dict] | None = None, **extra) -> dict:
    """Close a `running` row with the billed GPU-hours (including failed, idle and timed-out pods)
    and USD, and the outcome (or null with a reason). A pod already charged is refused; an outcome
    whose plan is not the reservation's is refused (`check_plan`)."""
    if status not in CLOSED:
        raise ValueError(f"status must be one of {CLOSED}")
    if not (_num(gpu_hours) and _num(usd)):
        raise ValueError("gpu_hours and usd must be billed, finite, non-negative numbers")
    if outcome is None and not reason:
        raise ValueError("a row without an outcome needs a reason")
    with locked(path) as p:
        rows = budget_rows(p)
        run = [r for r in open_reservations(rows) if r["row_id"] == reservation]
        if not run:
            raise PermissionError(f"{reservation} is not an open reservation")
        _check_pods(rows, pods)
        r0 = run[0]
        check_plan(r0, outcome)
        row = dict(kind="exploration", run_id=r0["run_id"], cycle=r0.get("cycle"),
                   commit=commit or r0["commit"], config=r0["config"], seeds=r0["seeds"],
                   data=r0["data"], gpu_hours=float(gpu_hours), usd=float(usd), outcome=outcome,
                   status=status, closes=reservation, **extra)
        if pods is not None:
            row["pods"] = pods
        if reason:
            row["reason"] = reason
        return append(row, p)


def cancel(reservation: str, reason: str, *, path: Path | str | None = None) -> dict:
    """Release a reservation whose pod never started (nothing billed)."""
    if not reason:
        raise ValueError("a cancellation needs a reason")
    return close(reservation, "abandoned", gpu_hours=0.0, usd=0.0, outcome=None, path=path,
                 reason=reason, cancelled=True, pods=None)


def enter_billed(run_id: str, cycle: str, status: str, *, gpu_hours: float, usd: float, outcome,
                 commit: str, config: dict, seeds: list[int], data: dict, reason: str | None = None,
                 path: Path | str | None = None, pods: list[dict] | None = None, **extra) -> dict:
    """Hand entry of a run whose pods were billed before the ledger existed (section 8.4, item 1):
    one closed row, no reservation. Its pods must not be charged already."""
    if status not in CLOSED:
        raise ValueError(f"status must be one of {CLOSED}")
    if not (_num(gpu_hours) and _num(usd)):
        raise ValueError("gpu_hours and usd must be billed, finite, non-negative numbers")
    if outcome is None and not reason:
        raise ValueError("a row without an outcome needs a reason")
    row = dict(kind="exploration", run_id=run_id, cycle=cycle, commit=commit, config=config,
               seeds=[int(s) for s in seeds], data=data, gpu_hours=float(gpu_hours),
               usd=float(usd), outcome=outcome, status=status, entry="by hand", **extra)
    if pods is not None:
        row["pods"] = pods
    if reason:
        row["reason"] = reason
    with locked(path) as p:
        _check_pods(budget_rows(p), pods)
        return append(row, p)


def correct(corrects: str, usd_delta: float, reason: str, *, commit: str,
            path: Path | str | None = None) -> dict:
    """A reconciliation with the provider's billing: a correction of a charged row's USD. The
    corrected charge (its usd plus every correction of it) stays finite and non-negative."""
    if not (isinstance(usd_delta, (int, float)) and not isinstance(usd_delta, bool)
            and math.isfinite(usd_delta)):
        raise ValueError("usd_delta must be a finite number")
    if not reason:
        raise ValueError("a correction needs a reason")
    with locked(path) as p:
        rows = budget_rows(p)
        tgt = [r for r in _charge_rows(rows) if r.get("row_id") == corrects]
        if not tgt:
            raise ValueError(f"no charged row {corrects} to correct")
        prev = sum(float(r.get("usd_delta") or 0.0) for r in rows
                   if r.get("kind") == "correction" and r.get("corrects") == corrects)
        if row_usd(tgt[0])[0] + prev + usd_delta < -1e-9:
            raise ValueError("a correction cannot make a charge negative")
        return append(dict(kind="correction", run_id=f"correction-{corrects[:8]}", commit=commit,
                           config={}, seeds=[], data={}, gpu_hours=None, outcome=None, status="ok",
                           corrects=corrects, usd_delta=float(usd_delta), reason=reason), p)


def spend_rows(spend_file: Path | str, run: str | None = None) -> list[dict]:
    """Rows of tools/runpod_job.py's spend file (one per pod, rejected pods included)."""
    out = []
    for line in Path(spend_file).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if run is None or r.get("run") == run:
                out.append(r)
    return out


def billed_from_spend(rows: list[dict]) -> dict:
    """Pod-hours, GPU-hours and USD of a run's pods; status ok only if its (last) job exited 0.
    Refused: no pod, or a pod row without its billed numbers."""
    if not rows:
        raise ValueError("no pod of this run in the spend file: the reservation stays open (use "
                         "`cancel` if its pod never started)")
    for r in rows:
        if not (r.get("pod") and _num(r.get("usd")) and _num(r.get("gpu_hours"))
                and _num(r.get("hours"))):
            raise ValueError(f"incomplete billing record in the spend file: {r}")
    st = "ok" if rows[-1].get("status") == "exit 0" else "failed"
    pods = [dict(pod=r["pod"], gpus=r.get("gpus"), hours=r["hours"], gpu_hours=r["gpu_hours"],
                 usd=r["usd"], usd_per_hour=r.get("usd_per_hour"), status=r.get("status"),
                 t_deploy=r.get("t_deploy")) for r in rows]
    return dict(pod_hours=sum(float(r["hours"]) for r in rows),
                gpu_hours=sum(float(r["gpu_hours"]) for r in rows),
                usd=sum(float(r["usd"]) for r in rows), status=st, pods=pods)


__all__ = ["DEFAULT_LEDGER", "REQUIRED", "KINDS", "STATUSES", "append", "read", "validate",
           "git_commit", "code_changed_since", "committed_rows", "locked", "CAP_USD",
           "RESERVE_FACTOR", "BudgetExceeded", "budget", "admit", "reserve", "check_launch",
           "close", "cancel", "enter_billed", "correct", "open_reservations", "budget_rows",
           "row_usd", "spend_rows", "billed_from_spend", "pod_minutes", "is_production", "Programme",
           "programmes", "programme_of", "terms", "SEARCH", "EXEC_STUDY"]
