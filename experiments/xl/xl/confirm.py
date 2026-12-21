"""Guard of the confirmation stream of the HRL search (docs/hrl-search.md, section 5).

The simulator's confirmation data are a key stream (`confirm`, index 161 under the XL root) and a
range of training seeds that no exploration run may touch. This module is the only way to reach
them, and it records every use in the programme's ledger (`xl.ledger`).

* `config.split_key("confirm")` refuses; the stream's key comes from `confirm_key(auth)`.
* `campaign.fit` / `evaluate_params` / `evaluate_baseline` call `check_fit` / `check_eval` /
  `check_eval_baseline`: confirmation seeds need an authorisation, one seed per fit, and seed s
  trains only on its own pool (sub-stream 2s) and is evaluated only on its own set (2s + 1).
* An authorisation (`ConfirmAuth`) exists only after `open_confirmation(..., spend_alpha=True)`
  has written a `confirmation_open` row. Refused: no explicit flag; a second attempt by a candidate
  on a venue; more attempts than `ALPHA` allows; reused seeds; any opening after a real-data pass;
  simulator openings after a simulator pass; real-data openings after the seal or a real result.
* Production (the ledger `results/hrl-search/ledger.jsonl`): the authoritative history is the
  ledger committed on `origin/v2`. An opening is refused while the local ledger holds rows that
  are not on `origin/v2`, and an authorisation works only once its opening row is on `origin/v2`
  (merged, as the edge search's preregistrations were), with a clean working tree whose code
  equals the opening commit's. Any other ledger is a test ledger, and its keys come from a
  different root, so it can never produce confirmation data.
* An authorisation is revoked once its result is recorded. `record_result` computes the status
  from the statistics with the rule of section 5.5 (`decide`); it does not accept a status.
* Each attempt spends the alpha fixed in `ALPHA`; the sum over every attempt allowed is 0.05.

This guard prevents accidents and records every use; it cannot stop someone who computes the key
by hand or edits this file. The ledger on `v2` and the review of every pull request are the other
half of the control.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import jax

from . import ledger as LG
from .config import CONFIRM_SPLIT, SPLITS, XL_SEED

# Training seeds: exploration uses [0, CONFIRM_SEED_LO); confirmation uses [LO, HI).
CONFIRM_SEED_LO = 1_000_000
CONFIRM_SEED_HI = 2_000_000

VENUES = ("sim", "real")
# Amendment A4 (docs/hrl-search.md, 2026-12-21): the real-data venue is withdrawn; no real-data
# opening, registration or seal is accepted any more (the code paths stay, unreachable)
WITHDRAWN = ("real",)
# Alpha of each attempt, in order, per venue (one-sided tests). Sum over all allowed attempts: 0.05.
ALPHA = {"sim": (0.01, 0.01, 0.01), "real": (0.01, 0.01)}
MAX_ATTEMPTS = {v: len(a) for v, a in ALPHA.items()}
FAMILY_ALPHA = 0.05

PROD_REF = "origin/v2"  # where the authoritative ledger lives
TEST_ROOT = 0x7E57  # key root of test ledgers (never XL_SEED)

# Design of an attempt (docs/hrl-search.md, sections 5.1-5.3).
SIM_SEEDS = (20, 60)  # n from the power and size analysis, within these bounds
REAL_SEEDS = 10  # per arm
REAL_UNITS = 13  # fortnights of 2026-H2 (26 weekly episodes, paired)
MRE_FLOOR_BP = 1.0

# Statistics a result must carry (section 5.5, amendment A3); `decide` computes the status from
# them. Gross and price evidence are explicit counts (review 3, findings 4 and 9): a record that
# omits them is malformed, and a positive count makes the attempt invalid whatever `complete` says.
BOOL_KEYS = ("n1_completion", "n2_beats_controls", "n3_flat_competent", "n4_tail",
             "n5_cost_not_timing", "beats_fixed_pace")
REAL_BOOL_KEYS = ("both_quarters_positive",)
FLOAT_KEYS = ("p_value", "mean_d", "mre", "mean_d_cost2x")
INT_KEYS = ("n_units", "n_failed_episodes", "n_gross_scaled_episodes", "n_price_violation_episodes",
            "n_failed_fits", "n_planned_fits", "n_completed_fits")


@dataclass(frozen=True)
class ConfirmAuth:
    """Proof that a confirmation attempt was opened and recorded. Create it only through
    `open_confirmation`."""

    row_id: str
    candidate: str
    venue: str
    attempt: int  # global attempt number over both venues, 1-based
    venue_attempt: int  # attempt number within the venue, 1-based
    alpha: float
    seeds: tuple[int, ...]
    planned_units: int
    ledger: str

    @property
    def root(self) -> int:
        return key_root(self.ledger)


# ------------------------------------------------------------------------------------------------
# History
# ------------------------------------------------------------------------------------------------
def key_root(ledger) -> int:
    """XL's root for the production ledger, TEST_ROOT for any other (test) ledger."""
    return XL_SEED if is_production(ledger) else TEST_ROOT


def _path(ledger) -> Path:
    return Path(ledger) if ledger is not None else LG.DEFAULT_LEDGER


def is_production(ledger) -> bool:
    return _path(ledger).resolve() == LG.DEFAULT_LEDGER.resolve()


def _history(path: Path) -> list[dict]:
    """The authoritative rows: the ledger on origin/v2 in production, the file otherwise."""
    return LG.committed_rows(PROD_REF) if is_production(path) else LG.read(path)


def _all_rows(path: Path) -> list[dict]:
    """Authoritative rows plus local rows not yet merged (both count for refusals)."""
    rows = _history(path)
    seen = {r.get("row_id") for r in rows}
    return rows + [r for r in LG.read(path) if r.get("row_id") not in seen]


def _of(rows, kind):
    return [r for r in rows if r.get("kind") == kind]


def _require_synced(path: Path) -> None:
    if is_production(path):
        local = [r.get("row_id") for r in LG.read(path)]
        committed = [r.get("row_id") for r in LG.committed_rows(PROD_REF)]
        if local != committed:
            raise PermissionError(f"the local ledger differs from {PROD_REF}'s: merge its rows "
                                  f"(or fetch) before opening or sealing")


def _commit_for(path: Path, commit: str | None) -> str:
    if is_production(path):
        if commit is not None:
            raise PermissionError("the production ledger takes the commit from a clean checkout")
        return LG.git_commit(require_clean=True)
    return commit if commit is not None else "test"


# ------------------------------------------------------------------------------------------------
# Opening, verification, keys
# ------------------------------------------------------------------------------------------------
def open_confirmation(candidate: str, venue: str, seeds, config: dict, *, spend_alpha: bool = False,
                      data: dict | None = None, ledger: Path | str | None = None,
                      commit: str | None = None) -> ConfirmAuth:
    """Open one confirmation attempt: check the programme's rules, write the ledger row, return
    the authorisation. `spend_alpha` must be the literal True. `config` is the frozen candidate
    (or a reference to it with its hash). The design is fixed by the venue: in the simulator
    20-60 seeds, one unit per seed; on real data 10 seeds per arm and 13 fortnightly units."""
    if spend_alpha is not True:
        raise PermissionError("open_confirmation refuses without spend_alpha=True: every attempt "
                              "spends part of the programme's 5% and is published, pass or fail")
    if venue not in VENUES:
        raise ValueError(f"venue must be one of {VENUES}")
    if venue in WITHDRAWN:
        raise PermissionError(f"the {venue} venue is withdrawn from this programme "
                              "(docs/hrl-search.md, amendment A4)")
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("candidate must be a non-empty identifier")
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list without repeats")
    bad = [s for s in seeds if not CONFIRM_SEED_LO <= s < CONFIRM_SEED_HI]
    if bad:
        raise PermissionError(f"confirmation seeds must lie in [{CONFIRM_SEED_LO}, "
                              f"{CONFIRM_SEED_HI}); got {bad[:5]}")
    if venue == "sim" and not SIM_SEEDS[0] <= len(seeds) <= SIM_SEEDS[1]:
        raise ValueError(f"a simulator attempt has {SIM_SEEDS[0]}-{SIM_SEEDS[1]} seeds")
    if venue == "real" and len(seeds) != REAL_SEEDS:
        raise ValueError(f"a real-data attempt has {REAL_SEEDS} seeds per arm")
    planned_units = len(seeds) if venue == "sim" else REAL_UNITS
    path = _path(ledger)
    commit = _commit_for(path, commit)
    with LG.locked(path):
        _require_synced(path)
        rows = _all_rows(path)
        opens, results = _of(rows, "confirmation_open"), _of(rows, "confirmation_result")
        passed = [r for r in results if r["status"] == "pass"]
        if any(r["venue"] == "real" for r in passed):
            raise PermissionError("a real-data attempt has passed: the programme has stopped")
        if venue == "sim" and passed:
            raise PermissionError("a simulator attempt has passed: no further simulator attempts")
        if venue == "real" and passed and candidate not in {r["candidate"] for r in passed}:
            raise PermissionError("after a simulator pass only that candidate may go to real data")
        if venue == "sim":
            done = {r.get("opens") for r in results}
            pending = [r["row_id"] for r in opens if r["venue"] == "sim" and r["row_id"] not in done]
            if pending:
                raise PermissionError("simulator attempts are serialised: an earlier attempt has "
                                      "no result yet")
        if any(r["candidate"] == candidate and r["venue"] == venue for r in opens):
            raise PermissionError(f"candidate {candidate!r} already had its {venue} attempt")
        n_venue = sum(r["venue"] == venue for r in opens)
        if n_venue >= MAX_ATTEMPTS[venue]:
            raise PermissionError(f"all {MAX_ATTEMPTS[venue]} {venue} attempts are spent")
        if venue == "real" and (_of(rows, "real_data_seal")
                                or any(r["venue"] == "real" for r in results)):
            raise PermissionError("2026-H2 is sealed for opening: real-data candidates must all be "
                                  "registered before the seal")
        reused = sorted({s for r in opens for s in r["seeds"]} & set(seeds))
        if reused:
            raise PermissionError(f"seeds {reused[:5]} were used by an earlier confirmation attempt")
        attempt = len(opens) + 1
        alpha = ALPHA[venue][n_venue]
        row = LG.append(dict(kind="confirmation_open", run_id=f"confirm-{attempt:02d}-{candidate}",
                             commit=commit, config=config, seeds=seeds, data=data or {},
                             gpu_hours=None, outcome=None, status="opened", candidate=candidate,
                             venue=venue, attempt=attempt, venue_attempt=n_venue + 1, alpha=alpha,
                             planned_units=int(planned_units),
                             stream=dict(name=CONFIRM_SPLIT, index=SPLITS[CONFIRM_SPLIT],
                                         root=XL_SEED if is_production(path) else TEST_ROOT)),
                        path)
    return ConfirmAuth(row_id=row["row_id"], candidate=candidate, venue=venue, attempt=attempt,
                       venue_attempt=n_venue + 1, alpha=alpha, seeds=tuple(seeds),
                       planned_units=int(planned_units), ledger=str(path))


def _verify(auth, allow_closed: bool = False) -> dict:
    """The authorisation's opening row, after checking that it is recorded (on origin/v2 in
    production), matches the authorisation field by field, is not closed by a result, and that
    the code running is the opening commit's (production)."""
    if not isinstance(auth, ConfirmAuth):
        raise PermissionError("the confirmation stream needs a ConfirmAuth from "
                              "xl.confirm.open_confirmation(..., spend_alpha=True)")
    path = Path(auth.ledger)
    hist = _history(path)
    rows = [r for r in _of(hist, "confirmation_open") if r.get("row_id") == auth.row_id]
    if len(rows) != 1:
        where = PROD_REF if is_production(path) else str(path)
        raise PermissionError(f"confirmation {auth.row_id} is not recorded in {where}")
    r = rows[0]
    if (r["candidate"], r["venue"], r["attempt"], r["venue_attempt"], r["alpha"], tuple(r["seeds"]),
            r["planned_units"]) != (auth.candidate, auth.venue, auth.attempt, auth.venue_attempt,
                                    auth.alpha, auth.seeds, auth.planned_units):
        raise PermissionError(f"confirmation {auth.row_id} does not match its ledger row")
    if not allow_closed and any(x.get("opens") == auth.row_id
                                for x in _of(_all_rows(path), "confirmation_result")):
        raise PermissionError(f"confirmation {auth.row_id} has its result: it is closed")
    if is_production(path):
        LG.git_commit(require_clean=True)
        changed = LG.code_changed_since(r["commit"])
        if changed:
            raise PermissionError(f"code differs from the opening commit {r['commit']}: "
                                  f"{changed[:3]}")
    return r


def confirm_key(auth: ConfirmAuth, sub: int | None = None) -> jax.Array:
    """Key of the confirmation stream for this attempt (attempt number and opening row folded in);
    `sub` selects a path set: 2 * seed for a seed's training pool, 2 * seed + 1 for its
    evaluation set. Simulator attempts only."""
    _verify(auth)
    if auth.venue != "sim":
        raise PermissionError("the confirmation key stream is for simulator attempts")
    if sub is not None and int(sub) // 2 not in auth.seeds:
        raise PermissionError(f"sub-stream {sub} belongs to no seed of confirmation {auth.row_id}")
    k = jax.random.fold_in(jax.random.PRNGKey(auth.root), SPLITS[CONFIRM_SPLIT])
    k = jax.random.fold_in(jax.random.fold_in(k, auth.attempt), int(auth.row_id[:7], 16))
    return k if sub is None else jax.random.fold_in(k, int(sub))


def _same_auth(a, b) -> bool:
    return (isinstance(a, ConfirmAuth) and isinstance(b, ConfirmAuth) and a.row_id == b.row_id
            and Path(a.ledger).resolve() == Path(b.ledger).resolve())


# ------------------------------------------------------------------------------------------------
# Checks called by the campaign
# ------------------------------------------------------------------------------------------------
def check_seeds(seeds, auth: ConfirmAuth | None = None) -> None:
    """Refuse training seeds of the confirmation range unless `auth` covers them."""
    seeds = [int(s) for s in seeds]
    out = [s for s in seeds if not 0 <= s < CONFIRM_SEED_HI]
    if out:
        raise ValueError(f"training seeds must lie in [0, {CONFIRM_SEED_HI}); got {out[:5]}")
    conf = [s for s in seeds if s >= CONFIRM_SEED_LO]
    if not conf:
        return
    if auth is None:
        raise PermissionError(f"seeds {conf[:5]} are confirmation seeds; exploration runs use "
                              f"seeds below {CONFIRM_SEED_LO}")
    _verify(auth)
    foreign = [s for s in conf if s not in auth.seeds]
    if foreign:
        raise PermissionError(f"seeds {foreign[:5]} are not the seeds of confirmation "
                              f"{auth.row_id}")


def check_fit(seeds, pool, val, auth: ConfirmAuth | None) -> None:
    """A fit that touches the confirmation range trains exactly one confirmation seed s on its own
    pool (sub-stream 2s of the same attempt) and uses no confirmation data for validation."""
    seeds = [int(s) for s in seeds]
    check_seeds(seeds, auth)
    conf = [s for s in seeds if s >= CONFIRM_SEED_LO]
    on_confirm = getattr(pool, "split", None) == CONFIRM_SPLIT
    if not conf and not on_confirm:
        if val is not None and getattr(val, "split", None) == CONFIRM_SPLIT:
            raise PermissionError("confirmation data are never used for validation")
        return
    if len(seeds) != 1 or not conf:
        raise PermissionError("a confirmation fit trains exactly one confirmation seed")
    s = seeds[0]
    if not on_confirm or not _same_auth(pool.auth, auth) or pool.sub != 2 * s:
        raise PermissionError(f"confirmation seed {s} trains only on its own pool "
                              f"(confirm stream, sub-stream {2 * s}, same authorisation)")
    if val is not None and getattr(val, "split", None) == CONFIRM_SPLIT:
        raise PermissionError("confirmation data are never used for validation")


def _check_blocks(ds) -> None:
    if ds.chunk <= 0 or ds.n_eps % ds.chunk:
        raise ValueError(f"confirmation set {ds.name}: {ds.n_eps} episodes are not a whole number "
                         f"of blocks of {ds.chunk}; none may be dropped")


def check_eval(seeds, sets) -> None:
    """Evaluation on a confirmation set: one seed s, its own set (sub-stream 2s + 1)."""
    seeds = [int(s) for s in seeds]
    for ds in sets:
        if getattr(ds, "split", None) != CONFIRM_SPLIT:
            continue
        _verify(ds.auth)
        _check_blocks(ds)
        if len(seeds) != 1 or seeds[0] not in ds.auth.seeds or ds.sub != 2 * seeds[0] + 1:
            raise PermissionError("a confirmation evaluation set (sub-stream 2s + 1) is evaluated "
                                  "only with the policies of its seed s")


def check_exploration(seeds, sets) -> None:
    """An exploration run (e.g. run_mandate.py): no confirmation seed, no confirmation data, no
    authorisation. A confirmation attempt goes through `open_confirmation` and the checks above."""
    seeds = [int(s) for s in seeds]
    bad = [s for s in seeds if not 0 <= s < CONFIRM_SEED_LO]
    if bad:
        raise PermissionError(f"exploration seeds lie in [0, {CONFIRM_SEED_LO}); got {bad[:5]}")
    for ds in sets:
        if getattr(ds, "split", None) == CONFIRM_SPLIT or getattr(ds, "auth", None) is not None:
            raise PermissionError(f"{getattr(ds, 'name', ds)}: exploration never uses the "
                                  "confirmation stream")


def check_eval_baseline(sets) -> None:
    """Non-RL controls may run on confirmation evaluation sets (odd sub-streams) only."""
    for ds in sets:
        if getattr(ds, "split", None) == CONFIRM_SPLIT:
            _verify(ds.auth)
            _check_blocks(ds)
            if ds.sub is None or ds.sub % 2 != 1:
                raise PermissionError("controls run only on confirmation evaluation sets")


# ------------------------------------------------------------------------------------------------
# Real-data seal, decision, results
# ------------------------------------------------------------------------------------------------
def seal_real_data(*, author_opens_2026h2: bool = False, ledger: Path | str | None = None,
                   commit: str | None = None) -> dict:
    """The author's irreversible opening event for 2026-H2: closes real-data registration. It must
    be written (and, in production, merged on v2) before any 2026-H2 row is read."""
    if author_opens_2026h2 is not True:
        raise PermissionError("only the author opens 2026-H2: pass author_opens_2026h2=True")
    if "real" in WITHDRAWN:
        raise PermissionError("the real-data venue is withdrawn (docs/hrl-search.md, amendment A4): "
                              "2026-H2 is not opened for this programme")
    path = _path(ledger)
    commit = _commit_for(path, commit)
    with LG.locked(path):
        _require_synced(path)
        rows = _all_rows(path)
        if _of(rows, "real_data_seal"):
            raise PermissionError("2026-H2 has already been sealed for opening")
        reg = [r for r in _of(rows, "confirmation_open") if r["venue"] == "real"]
        if not reg:
            raise PermissionError("no real-data candidate is registered")
        return LG.append(dict(kind="real_data_seal", run_id="real-data-seal-2026H2", commit=commit,
                              config={}, seeds=[], data={"segment": "unused", "period":
                                                         ["2026-07-01", "2027-01-01"]},
                              gpu_hours=None, outcome=None, status="sealed",
                              candidates=[r["candidate"] for r in reg],
                              opens=[r["row_id"] for r in reg]), path)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def decide(stats: dict, venue: str, alpha: float, planned_units: int) -> str:
    """Status of an attempt from its statistics (docs/hrl-search.md, section 5.5 and amendment
    A3). Malformed statistics raise; an incomplete attempt (`complete` is False) is invalid
    whatever else it carries; so is one with a gross-scaled or a non-positive-price episode of any
    executor, a failed fit, or fewer completed fits than planned (explicit counts, required). A
    pass also needs H below the best fixed-pace member chosen on validation (`beats_fixed_pace`)."""
    if not isinstance(stats.get("complete"), bool):
        raise ValueError("`complete` must be a bool")
    if not stats["complete"]:
        return "invalid"
    if "gross_bound" in stats and stats["gross_bound"] is not False:
        raise ValueError("`gross_bound` is not evidence: give n_gross_scaled_episodes")
    bools = BOOL_KEYS + (REAL_BOOL_KEYS if venue == "real" else ())
    missing = [k for k in bools + FLOAT_KEYS + INT_KEYS if k not in stats]
    if missing:
        raise ValueError(f"result statistics lack {missing}")
    bad = [k for k in bools if not isinstance(stats[k], bool)]
    bad += [k for k in FLOAT_KEYS if not _finite(stats[k])]
    bad += [k for k in INT_KEYS if not (isinstance(stats[k], int) and not isinstance(stats[k], bool)
                                        and stats[k] >= 0)]
    if bad:
        raise ValueError(f"malformed result statistics: {bad}")
    if not 0.0 <= stats["p_value"] <= 1.0 or stats["mre"] < MRE_FLOOR_BP:
        raise ValueError("p_value must lie in [0, 1] and the MRE is at least 1 bp")
    if stats["n_units"] != planned_units or stats["n_failed_episodes"] > 0 \
            or stats["n_gross_scaled_episodes"] > 0 or stats["n_price_violation_episodes"] > 0 \
            or stats["n_failed_fits"] > 0 or stats["n_completed_fits"] != stats["n_planned_fits"] \
            or stats["n_planned_fits"] == 0 or not stats["n3_flat_competent"]:
        return "invalid"
    ok = (stats["p_value"] < alpha and stats["mean_d"] >= stats["mre"]
          and all(stats[k] for k in bools if k != "n3_flat_competent")
          and stats["mean_d_cost2x"] > 0)
    return "pass" if ok else "fail"


def record_result(auth: ConfirmAuth, stats: dict, gpu_hours: float | None,
                  commit: str | None = None) -> dict:
    """Write the attempt's result; the status (pass, fail, invalid) is computed by `decide`. One
    result per attempt; the authorisation is closed afterwards. A real-data result needs the seal."""
    _verify(auth)
    status = decide(stats, auth.venue, auth.alpha, auth.planned_units)
    path = Path(auth.ledger)
    commit = _commit_for(path, commit)
    with LG.locked(path):
        rows = _all_rows(path)
        if any(r.get("opens") == auth.row_id for r in _of(rows, "confirmation_result")):
            raise PermissionError(f"confirmation {auth.row_id} already has a result")
        if auth.venue == "real":
            seals = _of(_history(path), "real_data_seal")  # authoritative history only
            if len(seals) != 1 or auth.row_id not in seals[0].get("opens", []):
                raise PermissionError("a real-data result needs the one seal of 2026-H2, "
                                      "recorded (on origin/v2 in production) with this attempt "
                                      "among its registrations")
        return LG.append(dict(kind="confirmation_result", run_id=f"confirm-{auth.attempt:02d}-"
                              f"{auth.candidate}", commit=commit, config={}, seeds=list(auth.seeds),
                              data={}, gpu_hours=gpu_hours, outcome=dict(stats), status=status,
                              opens=auth.row_id, candidate=auth.candidate, venue=auth.venue,
                              attempt=auth.attempt, alpha=auth.alpha), path)


__all__ = ["CONFIRM_SEED_LO", "CONFIRM_SEED_HI", "VENUES", "WITHDRAWN", "ALPHA", "MAX_ATTEMPTS", "SIM_SEEDS",
           "REAL_SEEDS", "REAL_UNITS", "key_root",
           "FAMILY_ALPHA", "PROD_REF", "ConfirmAuth", "open_confirmation", "confirm_key",
           "check_seeds", "check_fit", "check_eval", "check_eval_baseline", "check_exploration", "seal_real_data",
           "decide", "record_result", "is_production"]
