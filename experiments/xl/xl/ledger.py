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


__all__ = ["DEFAULT_LEDGER", "REQUIRED", "KINDS", "STATUSES", "append", "read", "validate",
           "git_commit", "code_changed_since", "committed_rows", "locked"]
