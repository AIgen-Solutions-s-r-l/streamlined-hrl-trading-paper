"""Ledger of the execution study (docs/exec-study-protocol.md, section 10; plan, step 5): the study's
programme, its jobs in order, the budget plan's record, and the reservation of a planned job.

The ledger itself is `xl.ledger`'s: the same rows, the same lock, the same origin/v2 discipline, on the
terms of `LG.programmes()["exec-study"]` (150 USD, 1.25 times the estimate, at most 25 USD).

A job's run is `exec-<job>` (the launcher's --name). Its reservation's config names the job and the
plan it came from. Its closing row's outcome may carry `fits_done`, the number of the job's fits that
THIS run completed: a job that ran out of time resumes under a new reservation for the rest. A run
closed `ok` without `fits_done` completed everything that was left; any other close without it,
nothing.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from . import exec_freeze as XF
from . import ledger as LG

# the jobs, cuts, grid and factors are the protocol's constants as `freeze.json` holds them (xl/exec_freeze.py,
# whose `load` refuses a file that differs); the ledger's own terms are in ledger.py, which the launcher loads
# without the package
_C = XF.constants()
_B = _C["budget"]
SCRIPT = "experiments/xl/run_exec.py"
LEARNING_RATES = tuple(_C["tuning"]["learning_rates"])  # protocol, section 4.1
HORIZONS = tuple(_C["tuning"]["horizons_h"])  # labels; their exact hours are in the freeze
GPUS = _B["gpus_per_pod"]
E0_USD = _B["jobs"]["E0"]["usd"]  # the GPU smoke and rates: a fixed amount, not fits
MARGIN = _B["forecast_factor"]  # on what is left to run, in the budget's total
CUTS = tuple(tuple(c) for c in _B["cuts"])  # cut in this order, each group together
NEVER_CUT = tuple(_B["never_cut"])


@dataclasses.dataclass(frozen=True)
class Job:
    name: str
    env: str | None  # positive, negative, default; None: E0, no environment
    arms: tuple[str, ...]
    seeds: tuple[int, ...]
    tuning: bool  # every arm at every grid point; otherwise every arm at its selected point

    @property
    def run_id(self) -> str:
        return f"exec-{self.name}"

    def fits(self) -> list[dict]:
        """One entry per fit, in the order the shards are filled from."""
        if not self.tuning:
            return [dict(env=self.env, arm=a, seed=s) for s in self.seeds for a in self.arms]
        return [dict(env=self.env, arm=a, seed=s, learning_rate=lr, horizon=h) for s in self.seeds
                for a in self.arms for lr in LEARNING_RATES for h in HORIZONS]

    def streams(self) -> list[str]:
        if self.env is None:
            return ["smoke"]
        return ["tune_train", "validation"] if self.tuning else ["confirm_train", "confirm_eval"]


def _the_job(name: str) -> Job:
    j = _B["jobs"][name]
    if "env" not in j:
        return Job(name, None, (), (), False)
    tuning = name.startswith("E")
    attribution = j["arms"] == _C["arms"]["attribution"]
    seeds = _C["seeds"]["tune" if tuning else "attribution" if attribution else "confirmation"]
    return Job(name, j["env"], tuple(j["arms"]), tuple(seeds), tuning)


# the protocol's order (section 10), without its two steps that are not jobs: the futility check and the opening
JOBS = tuple(_the_job(n) for n in _B["order"] if n in _B["jobs"])
BY_NAME = {j.name: j for j in JOBS}


def programme() -> LG.Programme:
    return LG.programmes()[LG.EXEC_STUDY]


def job_rows(rows: list[dict], job: str) -> list[dict]:
    """The closed runs of a job."""
    return [r for r in rows if r.get("kind") == "exploration" and r.get("status") in LG.CLOSED
            and (r.get("config") or {}).get("job") == job]


def run_fits(row: dict, job: Job, left: int) -> int:
    """The fits a closed run completed, of the `left` ones it found."""
    out = row.get("outcome")
    n = out.get("fits_done") if isinstance(out, dict) else None
    if n is None:
        return left if row["status"] == "ok" else 0
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= len(job.fits()):
        raise ValueError(f"row {row.get('row_id')}: fits_done of {job.name} must be an integer in "
                         f"[0, {len(job.fits())}]: {n!r}")
    return min(n, left)


def fits_left(rows: list[dict], job: str) -> int:
    j = BY_NAME[job]
    left = len(j.fits())
    for r in job_rows(rows, job):
        left -= run_fits(r, j, left)
    return left


def is_done(rows: list[dict], job: str) -> bool:
    if BY_NAME[job].env is None:  # E0 holds no fits: done once a run of it ends ok
        return any(r["status"] == "ok" for r in job_rows(rows, job))
    return fits_left(rows, job) == 0


def plan_digest(plan: dict) -> str:
    body = {k: v for k, v in plan.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
                          .encode()).hexdigest()


def load_plan(path: Path | str) -> dict:
    """A plan of tools/exec_budget.py, refused if its content is not its digest's."""
    plan = json.loads(Path(path).read_text())
    if not isinstance(plan, dict) or plan.get("sha256") != plan_digest(plan):
        raise PermissionError(f"{path}: the plan's content does not match its digest; write it again with "
                              "tools/exec_budget.py")
    return plan


def reserve_job(plan: dict, job: str, *, commit: str, path: Path | str | None = None,
                note: str | None = None) -> dict:
    """Reserve a job as the plan has it, on the study's terms. Refused: an altered plan; a study that
    cannot pay C1 and C2; a job that is cut, done or unknown; a plan made before the job's last run."""
    if plan.get("sha256") != plan_digest(plan):
        raise PermissionError("the plan's content does not match its digest")
    if job not in BY_NAME:
        raise ValueError(f"job must be one of {tuple(BY_NAME)}: {job!r}")
    if not plan["confirmation_payable"]:
        raise LG.BudgetExceeded("the plan cannot pay C1 and C2: the confirmation is not opened and the study "
                                "is reported as not run")
    e, j = plan["jobs"][job], BY_NAME[job]
    if e["status"] != "to run":
        raise PermissionError(f"{job} is {e['status']!r} in the plan, not 'to run'")
    g = programme()
    path = Path(path) if path is not None else g.path
    if LG.programme_of(path) not in (None, g):
        raise PermissionError(f"{path} is another programme's ledger")
    with LG.locked(path):
        rows = LG.budget_rows(path)
        if is_done(rows, job) or (j.env is not None and fits_left(rows, job) != e["fits_left"]):
            raise PermissionError(f"the plan is older than the ledger's runs of {job}: write it again")
        return LG.reserve(j.run_id, j.name, e["estimate_usd"], commit=commit, path=path,
                          seeds=list(j.seeds), data=dict(streams=j.streams()),
                          config=dict(script=SCRIPT, job=job, plan_sha256=plan["sha256"], fits=e["fits_left"]),
                          gpus=e["gpus"], usd_per_gpu_hour=plan["rates"]["usd_per_gpu_hour"], note=note,
                          programme=dataclasses.replace(g, path=path))  # the study's terms on any file


__all__ = ["SCRIPT", "LEARNING_RATES", "HORIZONS", "GPUS", "E0_USD", "MARGIN", "Job", "JOBS", "BY_NAME", "CUTS",
           "NEVER_CUT", "programme", "job_rows", "run_fits", "fits_left", "is_done", "plan_digest",
           "load_plan", "reserve_job"]
