"""Append-only run ledger of the HRL search (docs/hrl-search.md, section "Ledger").

One JSON object per line in `results/hrl-search/ledger.jsonl` (repository root). Every run of the
programme gets a row, including failed and abandoned runs, and every use of the confirmation
stream gets one (`xl.confirm`). Rows are never edited or deleted: a correction is a new row that
names the row it corrects (`corrects`).

Required fields of every row: `kind`, `run_id`, `commit`, `config`, `seeds`, `data`,
`gpu_hours`, `outcome`, `status`. `ts` (UTC, ISO 8601) and `row_id` are added on append.
`outcome` may be null (a failed, abandoned or still running run), but the key must be present,
so a missing outcome is visible rather than silently absent.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import subprocess
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_LEDGER = REPO / "results" / "hrl-search" / "ledger.jsonl"

REQUIRED = ("kind", "run_id", "commit", "config", "seeds", "data", "gpu_hours", "outcome", "status")
KINDS = ("exploration", "confirmation_open", "confirmation_result", "real_data_seal", "correction")
STATUSES = {
    "exploration": ("running", "ok", "failed", "abandoned"),
    "confirmation_open": ("opened",),
    "confirmation_result": ("pass", "fail", "invalid"),
    "real_data_seal": ("sealed",),
    "correction": ("ok",),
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


def committed_rows(ref: str) -> list[dict]:
    """Rows of the production ledger as committed at `ref` (e.g. origin/v2); [] if absent."""
    rel = DEFAULT_LEDGER.relative_to(REPO).as_posix()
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
    for k in ("usd", "reserve_usd", "estimate_usd"):
        if k in row and row[k] is not None and (not isinstance(row[k], (int, float))
                                                or isinstance(row[k], bool) or not row[k] >= 0):
            raise ValueError(f"{k} must be a non-negative number")


@contextlib.contextmanager
def locked(path: Path | str | None = None):
    """Exclusive lock on `<ledger>.lock` for a read-check-append sequence, so that two processes
    cannot both pass a check (e.g. the attempt cap) before either has written its row."""
    path = Path(path) if path is not None else DEFAULT_LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield path
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def append(row: dict, path: Path | str | None = None) -> dict:
    """Validate and append one row (exclusive lock, fsync). Returns the row as written."""
    path = Path(path) if path is not None else DEFAULT_LEDGER
    row = dict(row)
    row.setdefault("ts", dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    row.setdefault("row_id", uuid.uuid4().hex)
    validate(row)
    line = json.dumps(row, sort_keys=True, default=str)
    if "\n" in line:
        raise ValueError("ledger row serialises to more than one line")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return row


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
WATCHDOG_MIN = 20  # tools/runpod_job.py removes the pod --max-minutes + 20 after its start
CLOSED = ("ok", "failed", "abandoned")


class BudgetExceeded(PermissionError):
    pass


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x >= 0


def row_usd(row: dict) -> tuple[float, bool]:
    """(billed USD of a row, priced at the planning rate). Closed exploration rows and
    confirmation results carry billed spend; a row without `usd` is priced from its billed
    `gpu_hours` at the planning rate (and reported as such); corrections carry `usd_delta`."""
    if row.get("kind") == "correction":
        return float(row.get("usd_delta") or 0.0), False
    closed = (row.get("kind") == "exploration" and row.get("status") in CLOSED) or \
        row.get("kind") == "confirmation_result"
    if not closed:
        return 0.0, False
    if _num(row.get("usd")):
        return float(row["usd"]), False
    if _num(row.get("gpu_hours")):
        return float(row["gpu_hours"]) * PLANNING_USD_PER_GPU_H, True
    return 0.0, False


def open_reservations(rows: list[dict]) -> list[dict]:
    """`running` rows that no later row closes."""
    closed = {r.get("closes") for r in rows if r.get("closes")}
    return [r for r in rows if r.get("kind") == "exploration" and r.get("status") == "running"
            and r["row_id"] not in closed]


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


def budget_rows(path: Path | str | None = None) -> list[dict]:
    """Rows the budget counts: for the production ledger, the rows committed on origin/v2 plus
    local rows not yet merged (a reservation made elsewhere and merged counts here); for any other
    ledger, the file."""
    p = Path(path) if path is not None else DEFAULT_LEDGER
    local = read(p)
    if p.resolve() != DEFAULT_LEDGER.resolve():
        return local
    try:
        hist = committed_rows("origin/v2")
    except subprocess.CalledProcessError:
        hist = []
    seen = {r.get("row_id") for r in hist}
    return hist + [r for r in local if r.get("row_id") not in seen]


def admit(rows: list[dict], estimate_usd: float, cap: float = CAP_USD) -> dict:
    """Admission (section 6): billed spend + open reservations + this run's reservation (twice its
    estimate) within the cap. Raises BudgetExceeded otherwise."""
    if not _num(estimate_usd):
        raise ValueError("estimate_usd must be a non-negative number")
    b = budget(rows, cap)
    need = RESERVE_FACTOR * float(estimate_usd)
    if b["billed_usd"] + b["reserved_usd"] + need > cap + 1e-9:
        raise BudgetExceeded(f"admission refused: billed {b['billed_usd']:.2f} + reserved "
                             f"{b['reserved_usd']:.2f} + this reservation {need:.2f} USD exceed the "
                             f"cap of {cap:.2f} USD")
    return dict(b, reserve_usd=need)


def reserve(run_id: str, cycle: str, estimate_usd: float, *, config: dict, seeds: list[int],
            data: dict, commit: str, path: Path | str | None = None, gpus: int | None = None,
            usd_per_gpu_hour: float = PLANNING_USD_PER_GPU_H, note: str | None = None,
            cap: float = CAP_USD) -> dict:
    """Write a `running` row that reserves twice the estimate, after the admission check, under
    the ledger's lock. With `gpus`, the row also carries the pod timeout the reservation pays for
    (`pod_timeout_min`, watchdog included) and the launcher's `--max-minutes`."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    with locked(path) as p:
        rows = budget_rows(p)
        if any(r.get("run_id") == run_id for r in open_reservations(rows)):
            raise PermissionError(f"run {run_id!r} already has an open reservation")
        a = admit(rows, estimate_usd, cap)
        row = dict(kind="exploration", run_id=run_id, cycle=cycle, commit=commit, config=config,
                   seeds=[int(s) for s in seeds], data=data, gpu_hours=None, outcome=None,
                   status="running", estimate_usd=float(estimate_usd), reserve_usd=a["reserve_usd"],
                   admission=dict(billed_usd=a["billed_usd"], reserved_usd=a["reserved_usd"],
                                  cap_usd=cap))
        if gpus:
            hours = a["reserve_usd"] / (gpus * usd_per_gpu_hour) if usd_per_gpu_hour > 0 else 0.0
            row.update(gpus=int(gpus), usd_per_gpu_hour=float(usd_per_gpu_hour),
                       pod_timeout_min=int(hours * 60),
                       max_minutes=max(int(hours * 60) - WATCHDOG_MIN, 0))
        if note:
            row["note"] = note
        return append(row, p)


def close(reservation: str, status: str, *, gpu_hours: float, usd: float, outcome,
          path: Path | str | None = None, reason: str | None = None, commit: str | None = None,
          **extra) -> dict:
    """Close a `running` row with the billed pod time (GPU-hours, including failed, idle and
    timed-out pods) and USD, and the outcome (or null with a reason)."""
    if status not in CLOSED:
        raise ValueError(f"status must be one of {CLOSED}")
    if not (_num(gpu_hours) and _num(usd)):
        raise ValueError("gpu_hours and usd must be billed, non-negative numbers")
    if outcome is None and not reason:
        raise ValueError("a row without an outcome needs a reason")
    with locked(path) as p:
        rows = budget_rows(p)
        run = [r for r in open_reservations(rows) if r["row_id"] == reservation]
        if not run:
            raise PermissionError(f"{reservation} is not an open reservation")
        r0 = run[0]
        row = dict(kind="exploration", run_id=r0["run_id"], cycle=r0.get("cycle"),
                   commit=commit or r0["commit"], config=r0["config"], seeds=r0["seeds"],
                   data=r0["data"], gpu_hours=float(gpu_hours), usd=float(usd), outcome=outcome,
                   status=status, closes=reservation, **extra)
        if reason:
            row["reason"] = reason
        return append(row, p)


def enter_billed(run_id: str, cycle: str, status: str, *, gpu_hours: float, usd: float, outcome,
                 commit: str, config: dict, seeds: list[int], data: dict, reason: str | None = None,
                 path: Path | str | None = None, **extra) -> dict:
    """Hand entry of a run whose pods were billed before the ledger existed (section 8.4, item 1):
    one closed row, no reservation."""
    if status not in CLOSED:
        raise ValueError(f"status must be one of {CLOSED}")
    if not (_num(gpu_hours) and _num(usd)):
        raise ValueError("gpu_hours and usd must be billed, non-negative numbers")
    if outcome is None and not reason:
        raise ValueError("a row without an outcome needs a reason")
    row = dict(kind="exploration", run_id=run_id, cycle=cycle, commit=commit, config=config,
               seeds=[int(s) for s in seeds], data=data, gpu_hours=float(gpu_hours),
               usd=float(usd), outcome=outcome, status=status, entry="by hand", **extra)
    if reason:
        row["reason"] = reason
    with locked(path) as p:
        return append(row, p)


def correct(corrects: str, usd_delta: float, reason: str, *, commit: str,
            path: Path | str | None = None) -> dict:
    """A reconciliation with the provider's billing: a correction row naming the row it corrects."""
    if not isinstance(usd_delta, (int, float)) or isinstance(usd_delta, bool) or usd_delta != usd_delta:
        raise ValueError("usd_delta must be a number")
    with locked(path) as p:
        if not any(r.get("row_id") == corrects for r in read(p)):
            raise ValueError(f"no row {corrects} to correct")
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
    """GPU-hours and USD of a run's pods; status ok only if its (last) job exited 0."""
    gh = sum(float(r.get("gpu_hours") or 0.0) for r in rows)
    usd = sum(float(r.get("usd") or 0.0) for r in rows)
    st = "ok" if rows and rows[-1].get("status") == "exit 0" else "failed"
    pods = [dict(pod=r.get("pod"), gpus=r.get("gpus"), hours=r.get("hours"), usd=r.get("usd"),
                 status=r.get("status"), t_deploy=r.get("t_deploy")) for r in rows]
    return dict(gpu_hours=gh, usd=usd, status=st, pods=pods)


__all__ = ["DEFAULT_LEDGER", "REQUIRED", "KINDS", "STATUSES", "append", "read", "validate",
           "git_commit", "code_changed_since", "committed_rows", "locked", "CAP_USD",
           "RESERVE_FACTOR", "BudgetExceeded", "budget", "admit", "reserve", "close",
           "enter_billed", "correct", "open_reservations", "budget_rows", "row_usd", "spend_rows",
           "billed_from_spend"]
