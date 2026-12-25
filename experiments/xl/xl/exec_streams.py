"""Streams, seeds and the confirmation guard of the execution study (docs/exec-study-protocol.md, sections 5
and 10; plan, step 1). The study's only source of keys: no other module derives one from `ROOT`.

* A key is `fold_in(PRNGKey(ROOT), index)`, then the sub-stream (`policy`: the seed, then the arm's index),
  then the episode. `stream_key(name, sub, purpose, auth)` gives it, `ExecDataSet` the episodes.
* A caller declares its purpose. Each purpose reaches only its own streams and seeds (`ALLOWED`,
  `check_seeds`).
* The confirmation streams and seeds need an authorisation, checked at every use (`verify`):
    - `ExecAuth`, the study's. `open_attempt` writes the one opening row of `results/exec-study/ledger.jsonl`.
      It needs a frozen protocol with the digest that `freeze.json` names, the frozen code, and the selection
      record, all committed on origin/v2. The authorisation works once the row is on origin/v2 too, in a clean
      tree, while protocol, freeze, selection and code are those of the opening, and until a result is recorded.
      There is one opening, ever.
    - `RehearsalAuth`, for tests and rehearsals, on a ledger of its own. Its keys come from `TEST_ROOT`, by its
      type: it cannot give a key of the study.
* `test=True` takes any other purpose's key from `TEST_ROOT`, under the same rules.

The guard prevents accidents and records the opening. It cannot stop someone who computes a key by hand or
edits this file; the rows on `v2` and the review of every pull request are the other half of the control.
`origin/v2` is the local remote-tracking branch: fetch first.
"""
from __future__ import annotations

import functools
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp

from . import ledger as LG

ROOT = 20261224  # the search's root is 20261218, M1's 20261217
TEST_ROOT = 0x7E57E  # tests and rehearsals

STREAMS = {"design_a": 201, "design_b": 202, "norm": 211, "pace_calib": 221, "pace_check": 222,
           "tune_train": 231, "validation": 241, "smoke": 251, "confirm_train": 261, "confirm_eval": 262,
           "policy": 271}
# purpose -> the streams it can reach
ALLOWED = {"design": ("design_a", "design_b"), "norm": ("norm",), "pace": ("pace_calib", "pace_check", "policy"),
           "tune": ("tune_train", "validation", "policy"), "smoke": ("smoke", "policy"),
           "confirm": ("confirm_train", "confirm_eval", "policy")}
PURPOSES = tuple(ALLOWED)
BY_SEED = ("tune_train", "confirm_train", "confirm_eval")  # the sub-stream is a seed of the purpose

# an arm's index in the `policy` stream. H-free shares H's: they differ by the starting offsets only
ARM_INDEX = {"H": 0, "F": 1, "H-fixed": 2, "F-belief": 3, "H-free": 0}
ARMS = tuple(ARM_INDEX)
ATTRIBUTION_ARMS = ("H-fixed", "F-belief", "H-free")  # confirmed on the first ATTRIBUTION_SEEDS only
NOT_TUNED = ("H-free",)  # it takes H's selected point

TUNE_SEEDS = (2_000_000, 2_000_001)
CONFIRM_SEEDS = tuple(range(2_100_000, 2_100_020))
ATTRIBUTION_SEEDS = CONFIRM_SEEDS[:10]
PACE_SEED_LO, PACE_SEED_HI = 2_800_000, 2_800_999  # untrained initialisations of the pace calibrations; inclusive
SMOKE_SEED_LO = 2_900_000
SEED_MAX = 2 ** 31  # seeds are traced as int32

REF = "origin/v2"
STUDY = "results/exec-study"  # relative to the repository
LEDGER, FREEZE, SELECTION = f"{STUDY}/ledger.jsonl", f"{STUDY}/freeze.json", f"{STUDY}/selection.json"
PROTOCOL = "docs/exec-study-protocol.md"
CODE = ("experiments/xl/xl", "experiments/envs_xl/src", "experiments/m1/m1")
CODE_FILES = ("experiments/xl/run_mandate.py", "experiments/xl/run_exec.py", "experiments/xl/uv.lock",
              "experiments/xl/tools/exec_sizing.json")  # the reference rules' constants
EVIDENCE = {"protocol_sha256": PROTOCOL, "freeze_sha256": FREEZE, "selection_sha256": SELECTION}


# ------------------------------------------------------------------------------------------------
# Seeds
# ------------------------------------------------------------------------------------------------
def _int(x, what: str) -> int:
    if isinstance(x, bool) or not hasattr(x, "__index__"):
        raise ValueError(f"{what} must be an integer: {x!r}")
    x = int(x)
    if not 0 <= x < SEED_MAX:
        raise ValueError(f"{what} must lie in [0, 2^31): {x}")
    return x


def check_seeds(purpose: str, seeds, auth: ExecAuth | RehearsalAuth | None = None) -> list[int]:
    """The seeds as ints, refused unless they are the purpose's own: `tune` the two tuning seeds, `pace` from
    PACE_SEED_LO to PACE_SEED_HI, `smoke` from SMOKE_SEED_LO, `confirm` those of the authorisation. The other
    purposes have no seeds."""
    _check_purpose(purpose, auth)
    return _own_seeds(purpose, seeds, auth)


def _own_seeds(purpose: str, seeds, auth) -> list[int]:
    seeds = [_int(s, "a seed") for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"repeated seeds: {seeds}")
    ok = {"tune": lambda s: s in TUNE_SEEDS, "pace": lambda s: PACE_SEED_LO <= s <= PACE_SEED_HI,
          "smoke": lambda s: s >= SMOKE_SEED_LO,
          "confirm": lambda s: s in auth.seeds}.get(purpose, lambda s: False)
    bad = [s for s in seeds if not ok(s)]
    if bad:
        raise PermissionError(f"seeds {bad[:5]} are not seeds of the purpose {purpose!r}")
    return seeds


def _check_purpose(purpose: str, auth) -> None:
    if purpose not in ALLOWED:
        raise ValueError(f"purpose must be one of {PURPOSES}: {purpose!r}")
    if purpose == "confirm":
        verify(auth)
    elif auth is not None:
        raise PermissionError(f"an authorisation is for the confirmation, not for the purpose {purpose!r}")


# ------------------------------------------------------------------------------------------------
# Keys
# ------------------------------------------------------------------------------------------------
def _folds(name: str, sub, purpose: str, auth) -> tuple[int, ...]:
    """What is folded in after the stream's index; refuses a sub-stream that is not the purpose's."""
    if name == "policy":
        if not (isinstance(sub, tuple) and len(sub) == 2 and sub[1] in ARMS):
            raise ValueError(f"the policy stream's sub-stream is (seed, arm), arm one of {ARMS}: {sub!r}")
        seed, arm = _int(sub[0], "a seed"), sub[1]
        _own_seeds(purpose, [seed], auth)
        if purpose == "confirm" and arm in ATTRIBUTION_ARMS and seed not in ATTRIBUTION_SEEDS:
            raise PermissionError(f"{arm} is confirmed on the seeds {ATTRIBUTION_SEEDS[0]} to "
                                  f"{ATTRIBUTION_SEEDS[-1]} only: {seed}")
        if purpose == "tune" and arm in NOT_TUNED:
            raise PermissionError(f"{arm} is not tuned")
        return seed, ARM_INDEX[arm]
    if name in BY_SEED:
        return tuple(_own_seeds(purpose, [_int(sub, f"the sub-stream of {name}")], auth))
    if name == "smoke":  # any sub-stream, but one: its episodes must not share keys with sub-streams
        return (_int(sub, "the sub-stream of smoke"),)
    if sub is not None:
        raise ValueError(f"the stream {name} has no sub-streams: {sub!r}")
    return ()


def stream_key(name: str, sub, purpose: str, auth: ExecAuth | RehearsalAuth | None = None, *,
               test: bool = False) -> jax.Array:
    """Key of a stream for a purpose. `sub`: the seed (`tune_train`, `confirm_train`, `confirm_eval`),
    any integer (`smoke`), (seed, arm name) (`policy`), None (the others). Episode e: `fold_in(key, e)`."""
    if name not in STREAMS:
        raise ValueError(f"stream must be one of {tuple(STREAMS)}: {name!r}")
    _check_purpose(purpose, auth)
    if name not in ALLOWED[purpose]:
        raise PermissionError(f"the purpose {purpose!r} cannot use the stream {name!r}")
    folds = _folds(name, sub, purpose, auth)
    if jax.config.jax_default_prng_impl != "threefry2x32":
        raise RuntimeError("the study's streams are defined for the threefry2x32 generator")
    k = jax.random.fold_in(jax.random.PRNGKey(root_of(purpose, auth, test)), STREAMS[name])
    return functools.reduce(jax.random.fold_in, folds, k)


def root_of(purpose: str, auth=None, test: bool = False) -> int:
    """The root a purpose's keys come from. The study's confirmation root needs the study's authorisation."""
    if not isinstance(test, bool):
        raise ValueError(f"test must be a bool: {test!r}")
    if purpose != "confirm":
        return TEST_ROOT if test else ROOT
    if type(auth) is RehearsalAuth:
        return TEST_ROOT
    if type(auth) is ExecAuth and not test:
        return ROOT
    raise PermissionError("the confirmation's keys need an ExecAuth, or a RehearsalAuth in a test")


@dataclass(frozen=True)
class ExecDataSet:
    """A path set of the study, with the interface of `campaign.DataSet` (`block`, `n_blocks`, `key`): base
    condition, episode e = `fold_in(key, first + e)`. The streams' rules, and the
    authorisation, are checked when it is made and at every block."""

    name: str
    stream: str
    sub: int | None
    purpose: str
    n_eps: int
    chunk: int  # episodes per block (a training block: one PPO iteration)
    auth: ExecAuth | RehearsalAuth | None = field(default=None, repr=False)
    test: bool = False
    first: int = 0  # the stream's episode at which the set starts

    cond = "base"

    def __post_init__(self):
        if self.stream == "policy":
            raise ValueError("the policy stream holds no episodes")
        if self.n_eps <= 0 or self.chunk <= 0 or self.n_eps % self.chunk or self.first < 0:
            raise ValueError(f"{self.name}: {self.n_eps} episodes from {self.first} are not a whole number of "
                             f"blocks of {self.chunk}")
        stream_key(self.stream, self.sub, self.purpose, self.auth, test=self.test)

    @property
    def split(self) -> str:
        return self.stream

    @property
    def n_blocks(self) -> int:
        return self.n_eps // self.chunk

    def key(self) -> jax.Array:
        return stream_key(self.stream, self.sub, self.purpose, self.auth, test=self.test)

    def block(self, b: int):
        """(episode keys [chunk, 2], scenario switches [chunk, 4], all off) of block b."""
        if not 0 <= b < self.n_blocks:
            raise IndexError(f"{self.name} has {self.n_blocks} blocks: {b}")
        k = self.key()
        e = self.first + b * self.chunk + jnp.arange(self.chunk)
        return jax.vmap(lambda i: jax.random.fold_in(k, i))(e), jnp.zeros((self.chunk, 4), jnp.float32)

    def ident(self) -> dict:
        """What the set is, for a run's records."""
        return dict(name=self.name, stream=self.stream, index=STREAMS[self.stream], sub=self.sub,
                    purpose=self.purpose, root=root_of(self.purpose, self.auth, self.test), cond=self.cond,
                    first=self.first, n_eps=self.n_eps, chunk=self.chunk)


# ------------------------------------------------------------------------------------------------
# Authorisations
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecAuth:
    """The study's one confirmation attempt. From `open_attempt`, or `study_auth` in a later process."""

    row_id: str
    seeds: tuple[int, ...]
    protocol_sha256: str
    freeze_sha256: str
    selection_sha256: str
    code_sha256: str


@dataclass(frozen=True)
class RehearsalAuth:
    """An attempt on a test ledger, with keys of TEST_ROOT. From `open_rehearsal`, or `rehearsal_auth`."""

    row_id: str
    seeds: tuple[int, ...]
    ledger: str
    files: tuple[tuple[str, str], ...]  # (path, sha256) of the files it is bound to
    code_sha256: str


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_digest() -> str:
    """Hash (name and content) of the runners, of every .py and .json file of the packages the study's runs
    import, ignored by git or not, of the reference rules' constants and of the lock file."""
    h = hashlib.sha256()
    files = [LG.REPO / f for f in CODE_FILES]
    files += [f for d in CODE for f in (LG.REPO / d).rglob("*")
              if f.suffix in (".py", ".json") and "__pycache__" not in f.parts]
    for f in sorted(f for f in files if f.is_file()):
        h.update(f"{f.relative_to(LG.REPO).as_posix()} {_sha(f.read_bytes())}\n".encode())
    return h.hexdigest()


def _at_ref(rel: str) -> bytes | None:
    """A file as committed on origin/v2; None if it is not there."""
    git = ["git", "-C", str(LG.REPO)]
    try:
        if not subprocess.run([*git, "ls-tree", "--name-only", REF, "--", rel], capture_output=True,
                              check=True).stdout.strip():
            return None
        return subprocess.run([*git, "show", f"{REF}:{rel}"], capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise PermissionError(f"{REF} cannot be read: the study's authorisation needs a git checkout with "
                              f"that branch") from e


def _committed(rel: str) -> bytes:
    """A file of the study's evidence: the working copy, refused unless it equals origin/v2's."""
    ref, f = _at_ref(rel), LG.REPO / rel
    if ref is None:
        raise PermissionError(f"{rel} is not on {REF}")
    if not f.is_file() or f.read_bytes() != ref:
        raise PermissionError(f"{rel} differs from {REF}'s")
    return ref


def _rows() -> list[dict]:
    return [json.loads(x) for x in (_at_ref(LEDGER) or b"").decode().splitlines() if x.strip()]


def _clean_head() -> str:
    """HEAD, refused with changed or untracked files outside the study's results."""
    dirty = LG._git("status", "--porcelain", "--untracked-files=normal", "--", ".", f":(exclude){STUDY}").strip()
    if dirty:
        raise PermissionError(f"the working tree is not clean: {dirty.splitlines()[:3]}")
    return LG._git("rev-parse", "HEAD").strip()


def _json(b: bytes, rel: str) -> dict:
    try:
        d = json.loads(b)
    except ValueError as e:
        raise PermissionError(f"{rel} is not JSON") from e
    if not isinstance(d, dict) or not d:
        raise PermissionError(f"{rel} is empty")
    return d


def evidence() -> dict:
    """Digests of the frozen protocol, the freeze, the selection and the code, as they are now; refused
    unless the freeze names this protocol and this code and all are on origin/v2."""
    raw = {k: _committed(rel) for k, rel in EVIDENCE.items()}
    if b"**Status: FROZEN" not in raw["protocol_sha256"]:
        raise PermissionError(f"{PROTOCOL} is not frozen (no line '**Status: FROZEN')")
    fr = _json(raw["freeze_sha256"], FREEZE)
    _json(raw["selection_sha256"], SELECTION)
    now = dict({k: _sha(b) for k, b in raw.items()}, code_sha256=code_digest())
    for k in ("protocol_sha256", "code_sha256"):
        if fr.get(k) != now[k]:
            raise PermissionError(f"{k} {now[k][:12]} is not the one in {FREEZE}: {str(fr.get(k))[:12]}")
    return now


def _openings(rows) -> list[dict]:
    return [r for r in rows if r.get("kind") == "confirmation_open"]


def _opening_row(seeds, root: int, commit: str, config: dict | None, **bound) -> dict:
    return dict(kind="confirmation_open", run_id="exec-confirm" if root == ROOT else "exec-rehearsal",
                commit=commit, config=config or {}, seeds=list(seeds), gpu_hours=None, outcome=None,
                data=dict(root=root, streams={n: STREAMS[n] for n in ALLOWED["confirm"]}), status="opened", **bound)


def open_attempt(*, open_the_confirmation: bool = False, config: dict | None = None) -> ExecAuth:
    """Open the study's confirmation: every check of `evidence`, a clean tree, a local ledger equal to
    origin/v2's, no opening before. Writes the opening row; its keys work once the row is merged on v2."""
    if open_the_confirmation is not True:
        raise PermissionError("the study has one confirmation attempt, published whatever it gives: pass "
                              "open_the_confirmation=True")
    path = LG.REPO / LEDGER
    with LG.locked(path):
        local, merged = LG.read(path), _rows()
        if _openings(local) or _openings(merged):
            raise PermissionError("the confirmation was opened already: there is no second attempt")
        if local != merged:
            raise PermissionError(f"the local ledger differs from {REF}'s: merge its rows, or fetch")
        ev, commit = evidence(), _clean_head()
        row = LG.append(_opening_row(CONFIRM_SEEDS, ROOT, commit, config, **ev), path)
    return ExecAuth(row["row_id"], CONFIRM_SEEDS, **ev)


def study_auth() -> ExecAuth:
    """The authorisation of the opening on origin/v2, verified (for the processes that run after its merge)."""
    rows = _openings(_rows())
    if len(rows) != 1:
        raise PermissionError(f"{REF}'s ledger holds {len(rows)} openings of the confirmation, not one")
    r = rows[0]
    auth = ExecAuth(r["row_id"], tuple(r["seeds"]), *(r.get(k) for k in (*EVIDENCE, "code_sha256")))
    verify(auth)
    return auth


def _test_ledger(ledger) -> Path:
    p = Path(ledger).resolve()
    if any(p.is_relative_to((LG.REPO / d).resolve()) for d in (STUDY, "results/hrl-search")):
        raise PermissionError(f"a rehearsal's ledger is a file of its own, outside {STUDY}: {p}")
    return p


def open_rehearsal(ledger: Path | str, seeds=CONFIRM_SEEDS, files=(), config: dict | None = None) -> RehearsalAuth:
    """Open a test ledger's one attempt. `seeds`: some or all of CONFIRM_SEEDS (their keys come from
    TEST_ROOT). `files` (a draft freeze, a selection record ...) and the code are bound by digest."""
    path = _test_ledger(ledger)
    seeds = tuple(_int(s, "a seed") for s in seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(CONFIRM_SEEDS):
        raise ValueError(f"a rehearsal takes distinct seeds of the confirmation's: {seeds}")
    bound = tuple((str(Path(f).resolve()), _sha(Path(f).read_bytes())) for f in files)
    code = code_digest()
    with LG.locked(path):
        if _openings(LG.read(path)):
            raise PermissionError(f"{path} already has its opening")
        row = LG.append(_opening_row(seeds, TEST_ROOT, "test", config, files=[list(x) for x in bound],
                                     code_sha256=code), path)
    return RehearsalAuth(row["row_id"], seeds, str(path), bound, code)


def rehearsal_auth(ledger: Path | str) -> RehearsalAuth:
    """The authorisation of a test ledger's opening, verified (for another process of the rehearsal)."""
    path = _test_ledger(ledger)
    rows = _openings(LG.read(path))
    if len(rows) != 1:
        raise PermissionError(f"{path} holds {len(rows)} openings, not one")
    r = rows[0]
    auth = RehearsalAuth(r["row_id"], tuple(r["seeds"]), str(path), tuple(tuple(x) for x in r["files"]),
                         r["code_sha256"])
    verify(auth)
    return auth


def verify(auth: ExecAuth | RehearsalAuth) -> dict:
    """The opening row of an authorisation. Refused: no authorisation; no opening row, or more than one; a
    row that says something else; a recorded result; a protocol, freeze, selection or code that is not the
    opening's; for the study also a row not on origin/v2 and a tree that is not clean."""
    if type(auth) is ExecAuth:
        rows, root = _rows(), ROOT
        bound = {k: getattr(auth, k) for k in (*EVIDENCE, "code_sha256")}
        if auth.seeds != CONFIRM_SEEDS:
            raise PermissionError("the study's authorisation covers the protocol's seeds, all of them")
    elif type(auth) is RehearsalAuth:
        rows, root = LG.read(_test_ledger(auth.ledger)), TEST_ROOT
        bound = dict(files=[list(x) for x in auth.files], code_sha256=auth.code_sha256)
    else:
        raise PermissionError("the confirmation needs an authorisation: open_attempt, study_auth, or in a test "
                              "open_rehearsal")
    opened = _openings(rows)
    if len(opened) != 1 or opened[0]["row_id"] != auth.row_id:
        raise PermissionError(f"{auth.row_id} is not the one opening of its ledger"
                              + (f" on {REF}" if root == ROOT else ""))
    row = opened[0]
    want = dict(bound, seeds=list(auth.seeds), root=root)
    if dict({k: row.get(k) for k in bound}, seeds=row["seeds"], root=row["data"].get("root")) != want:
        raise PermissionError(f"the authorisation {auth.row_id} does not match its opening row")
    done = rows + (LG.read(LG.REPO / LEDGER) if root == ROOT else [])  # a result counts before its merge
    if any(r.get("kind") == "confirmation_result" for r in done):
        raise PermissionError("the confirmation has its result: it is closed")
    if root == ROOT:
        _clean_head()
        now = evidence()
    else:
        now = dict(files=[[f, _sha(Path(f).read_bytes()) if Path(f).is_file() else None] for f, _ in auth.files],
                   code_sha256=code_digest())
    changed = [k for k in bound if now[k] != bound[k]]
    if changed:
        raise PermissionError(f"changed since the opening: {changed}")
    return row


__all__ = ["ROOT", "TEST_ROOT", "STREAMS", "ALLOWED", "PURPOSES", "ARMS", "ARM_INDEX", "ATTRIBUTION_ARMS", "TUNE_SEEDS",
           "CONFIRM_SEEDS", "ATTRIBUTION_SEEDS", "PACE_SEED_LO", "PACE_SEED_HI", "SMOKE_SEED_LO", "check_seeds", "stream_key", "root_of",
           "ExecDataSet", "ExecAuth", "RehearsalAuth", "code_digest", "evidence", "open_attempt", "study_auth",
           "open_rehearsal", "rehearsal_auth", "verify"]
