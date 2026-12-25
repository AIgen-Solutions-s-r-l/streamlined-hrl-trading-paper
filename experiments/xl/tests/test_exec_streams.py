"""Streams, seeds and confirmation guard of the execution study (docs/exec-study-protocol.md, section 5; plan,
step 1). No key of the study's confirmation streams is derived here: rehearsals use TEST_ROOT by their type,
and the tests of the study's own path run in a temporary repository with ROOT replaced (`study_repo`)."""
from __future__ import annotations

import ast
import dataclasses
import json
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

from xl import campaign as C
from xl import confirm as CF
from xl import exec_streams as ES
from xl import ledger as LG
from xl.config import SPLITS, split_key

XL = Path(__file__).resolve().parents[1]
REPO = XL.parents[1]
S0, SMOKE, TUNE, PACE = ES.CONFIRM_SEEDS[0], ES.SMOKE_SEED_LO, ES.TUNE_SEEDS[0], ES.PACE_SEED_LO
A = np.asarray


@pytest.fixture
def rehearsal(tmp_path):
    return ES.open_rehearsal(tmp_path / "ledger.jsonl")


# ------------------------------------------------------------------------------------------------
# The table of section 5
# ------------------------------------------------------------------------------------------------
def test_the_constants_are_the_protocols():
    assert ES.ROOT == 20261224 and ES.TEST_ROOT not in (ES.ROOT, CF.TEST_ROOT, 20261218, 20261217)
    assert ES.STREAMS == dict(design_a=201, design_b=202, norm=211, pace_calib=221, pace_check=222, tune_train=231,
                              validation=241, smoke=251, confirm_train=261, confirm_eval=262, policy=271)
    text = (REPO / ES.PROTOCOL).read_text()
    for name, i in ES.STREAMS.items():  # the row of the table that names the stream holds its index
        row = next(x for x in text.splitlines() if x.startswith("| `") and f"`{name}`" in x.split("|")[1])
        names = [n.strip().strip("`") for n in row.split("|")[1].split(",")]
        assert int(row.split("|")[2].split(",")[names.index(name)]) == i
    assert ES.TUNE_SEEDS == (2_000_000, 2_000_001)
    assert (ES.CONFIRM_SEEDS[0], ES.CONFIRM_SEEDS[-1], len(ES.CONFIRM_SEEDS)) == (2_100_000, 2_100_019, 20)
    assert ES.ATTRIBUTION_SEEDS == tuple(range(2_100_000, 2_100_010)) and ES.SMOKE_SEED_LO == 2_900_000
    assert (ES.PACE_SEED_LO, ES.PACE_SEED_HI) == (2_800_000, 2_800_999)
    assert "2,800,000 to 2,800,999" in " ".join(text.split())


OK = {("design", "design_a"), ("design", "design_b"), ("norm", "norm"), ("pace", "pace_calib"),
      ("pace", "pace_check"), ("pace", "policy"), ("tune", "tune_train"), ("tune", "validation"), ("tune", "policy"),
      ("smoke", "smoke"), ("smoke", "policy"), ("confirm", "confirm_train"), ("confirm", "confirm_eval"),
      ("confirm", "policy")}


def sub_of(stream, purpose):
    """A sub-stream that is right for the stream, with a seed of the purpose (if it has any)."""
    seed = {"tune": TUNE, "confirm": S0, "pace": PACE}.get(purpose, SMOKE)
    return {"policy": (seed, "H"), "smoke": 3, "tune_train": seed, "confirm_train": seed,
            "confirm_eval": seed}.get(stream)


@pytest.mark.parametrize("purpose", ES.PURPOSES)
@pytest.mark.parametrize("stream", ES.STREAMS)
def test_every_purpose_stream_pair(purpose, stream, rehearsal):
    auth = rehearsal if purpose == "confirm" else None
    for test in (True, False):  # the same rules under both roots (the rehearsal's is TEST_ROOT either way)
        if (purpose, stream) in OK:
            assert ES.stream_key(stream, sub_of(stream, purpose), purpose, auth, test=test).shape == (2,)
        else:
            with pytest.raises(PermissionError):
                ES.stream_key(stream, sub_of(stream, purpose), purpose, auth, test=test)
            with pytest.raises(ValueError if stream == "policy" else PermissionError):  # policy: no episodes
                ES.ExecDataSet("x", stream, sub_of(stream, purpose), purpose, 4, 2, auth, test)
    with pytest.raises(ValueError):
        ES.ExecDataSet("x", "policy", (SMOKE, "H"), "smoke", 4, 2)


def test_malformed_requests_are_refused():
    for args in (("nope", None, "design"), ("design_a", None, "nope"), ("design_a", 0, "design"),
                 ("validation", TUNE, "tune"), ("tune_train", None, "tune"), ("tune_train", True, "tune"),
                 ("smoke", None, "smoke"), ("smoke", -1, "smoke"), ("smoke", 2 ** 31, "smoke"), ("smoke", 1.0, "smoke"),
                 ("policy", TUNE, "tune"), ("policy", (TUNE, 0), "tune"), ("policy", (TUNE, "G"), "tune")):
        with pytest.raises(ValueError):
            ES.stream_key(*args)
    with pytest.raises(ValueError):
        ES.stream_key("design_a", None, "design", test=1)


def test_seeds_of_each_purpose(rehearsal):
    assert ES.check_seeds("tune", ES.TUNE_SEEDS) == list(ES.TUNE_SEEDS)
    assert ES.check_seeds("smoke", [SMOKE, np.int64(SMOKE + 5)]) == [SMOKE, SMOKE + 5]
    assert ES.check_seeds("pace", [PACE, PACE + 999]) == [PACE, PACE + 999]
    assert ES.check_seeds("confirm", ES.CONFIRM_SEEDS, rehearsal) == list(ES.CONFIRM_SEEDS)
    foreign = [0, 900, CF.CONFIRM_SEED_LO, TUNE, TUNE + 2, S0, S0 + 20, PACE - 1, PACE, PACE + 1000, SMOKE - 1, SMOKE]
    own = {"tune": {TUNE}, "smoke": {SMOKE}, "confirm": {S0}, "pace": {PACE}}
    for p in ES.PURPOSES:
        auth = rehearsal if p == "confirm" else None
        for s in foreign:
            if s not in own.get(p, ()):
                with pytest.raises(PermissionError):
                    ES.check_seeds(p, [s], auth)
    for bad in ([SMOKE, SMOKE], [True], [1.5], [-1]):
        with pytest.raises(ValueError):
            ES.check_seeds("smoke", bad)
    for sub, p in ((S0, "tune"), (SMOKE, "tune")):
        with pytest.raises(PermissionError):
            ES.stream_key("tune_train", sub, p)
    for seed, p in ((S0, "smoke"), (PACE, "smoke"), (PACE, "tune"), (TUNE, "pace"), (SMOKE, "pace"), (S0, "pace")):
        with pytest.raises(PermissionError):  # untrained initialisations have seeds of their own
            ES.stream_key("policy", (seed, "H"), p)


def test_the_policy_streams_arms(rehearsal):
    keys = {a: tuple(A(ES.stream_key("policy", (SMOKE, a), "smoke", test=True))) for a in ES.ARMS}
    assert len(set(keys.values())) == 4 and keys["H-free"] == keys["H"]  # they differ by the starting offsets only
    assert ES.ARM_INDEX == {"H": 0, "F": 1, "H-fixed": 2, "F-belief": 3, "H-free": 0}
    k = jax.random.fold_in(jax.random.PRNGKey(ES.TEST_ROOT), 271)  # section 4.4: the seed, then the arm's index
    np.testing.assert_array_equal(keys["F"], A(jax.random.fold_in(jax.random.fold_in(k, SMOKE), 1)))
    with pytest.raises(PermissionError):  # H-free takes H's selected point
        ES.stream_key("policy", (TUNE, "H-free"), "tune")
    last = ES.CONFIRM_SEEDS[-1]
    ES.stream_key("policy", (last, "F"), "confirm", rehearsal)
    for a in ES.ATTRIBUTION_ARMS:  # the first ten seeds only
        ES.stream_key("policy", (ES.CONFIRM_SEEDS[9], a), "confirm", rehearsal)
        with pytest.raises(PermissionError):
            ES.stream_key("policy", (ES.CONFIRM_SEEDS[10], a), "confirm", rehearsal)


# ------------------------------------------------------------------------------------------------
# Keys
# ------------------------------------------------------------------------------------------------
def test_the_design_streams_are_those_already_drawn():
    """Recorded from tools/exec_sizing.py before it took its keys from this module: episodes 0, 1, 256."""
    want = {"design_a": [[1745070605, 267437074], [2462496991, 3429327365], [665525114, 3951716791]],
            "design_b": [[1388099469, 3708753355], [3350562616, 1475569812], [32340259, 1334524512]]}
    for name, keys in want.items():
        ds = ES.ExecDataSet(name, name, None, "design", 512, 64)
        got = np.concatenate([A(ds.block(b)[0]) for b in range(ds.n_blocks)])
        assert got[[0, 1, 256]].tolist() == keys
        moved = ES.ExecDataSet(name, name, None, "design", 2, 2, first=256)
        np.testing.assert_array_equal(A(moved.block(0)[0]), got[256:258])


def test_the_sizing_script_draws_from_this_module(monkeypatch):
    monkeypatch.syspath_prepend(str(XL / "tools"))
    import exec_sizing as Z  # noqa: PLC0415
    seen = []
    monkeypatch.setattr(Z, "make_market", lambda k, sw, *a: k)
    blocks = Z.build(128, 64)[0]
    for name in ("design_a", "design_b"):
        first = Z.B_FIRST if name == "design_b" else 0
        ds = ES.ExecDataSet(name, name, None, "design", 128, 64, first=first)
        for b, k in enumerate(blocks(name)):
            np.testing.assert_array_equal(A(k), A(ds.block(b)[0]))
            seen.append(b)
    assert seen == [0, 1, 0, 1]


def test_episode_keys_of_all_streams_are_pairwise_distinct(rehearsal):
    """Every stream under the test root, the open ones under the study's, the search's open streams, and the
    keys of the streams and sub-streams themselves: no key twice."""
    sets, bare = [], []
    for test in (True, False):
        sets += [ES.ExecDataSet(n, n, None, p, 256, 128, test=test) for p, n in sorted(OK)
                 if n in ("design_a", "design_b", "norm", "pace_calib", "pace_check", "validation")]
        sets += [ES.ExecDataSet("t", "tune_train", s, "tune", 256, 128, test=test) for s in ES.TUNE_SEEDS]
        sets += [ES.ExecDataSet("s", "smoke", s, "smoke", 256, 128, test=test) for s in (0, 1, 2, SMOKE)]
        bare += [ES.stream_key("policy", (s, a), p, test=test) for p, s in (("tune", TUNE), ("smoke", SMOKE), ("pace", PACE))
                 for a in ES.ARMS if a != "H-free"]  # H-free has H's
    sets += [ES.ExecDataSet("c", n, s, "confirm", 256, 128, rehearsal) for n in ("confirm_train", "confirm_eval")
             for s in ES.CONFIRM_SEEDS]
    bare += [ES.stream_key("policy", (s, "H"), "confirm", rehearsal) for s in ES.CONFIRM_SEEDS]
    bare += [d.key() for d in sets]
    sets += [C.DataSet(n, n, None, "base", 256, 128) for n in SPLITS if n != "confirm"]
    keys = np.concatenate([A(jax.numpy.stack(bare))] + [A(d.block(b)[0]) for d in sets for b in range(2)])
    assert len(keys) > 15_000 and len(np.unique(keys, axis=0)) == len(keys)


def test_the_data_set_has_the_campaigns_interface():
    from m1.market import Normalizer  # noqa: PLC0415
    from xl import mtask as T  # noqa: PLC0415
    from xl.market import Need, env_params  # noqa: PLC0415
    ds = ES.ExecDataSet("smoke_eval", "smoke", 1, "smoke", 4, 2, test=True)
    ref = C.DataSet("dev", "eval", 0, "base", 4, 2)
    (k, sw), (k0, sw0) = ds.block(1), ref.block(1)
    assert ds.n_blocks == ref.n_blocks == 2 and (k.shape, k.dtype, sw.dtype) == (k0.shape, k0.dtype, sw0.dtype)
    np.testing.assert_array_equal(A(sw), A(sw0))
    np.testing.assert_array_equal(A(k[1]), A(jax.random.fold_in(ds.key(), 3)))
    rc = T.task_rc("s", n_envs=2, horizon=24)
    ep = C.market(rc, T.task_params(env_params(rc)), k, sw, Need(),
                  norm=Normalizer(jax.numpy.zeros(50), jax.numpy.ones(50)))
    np.testing.assert_array_equal(A(ep.key), A(k))
    assert ds.ident()["root"] == ES.TEST_ROOT and ds.ident()["index"] == 251 and ds.split == "smoke"
    json.dumps(ds.ident())
    for n, c in ((5, 2), (0, 2), (4, 0)):  # no episode is dropped in silence
        with pytest.raises(ValueError):
            dataclasses.replace(ds, n_eps=n, chunk=c)
    for b in (-1, 2):
        with pytest.raises(IndexError):
            ds.block(b)


# ------------------------------------------------------------------------------------------------
# Source scan: the root has one user
# ------------------------------------------------------------------------------------------------
def _root_uses(src: str) -> list[str]:
    """Lines with the root's number, or that take ROOT from this module or a key of a root of their own."""
    out, lines, tree = [], src.splitlines(), ast.parse(src)
    mod = {a.asname or a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
           for a in n.names if a.name.split(".")[-1] == "exec_streams"}  # the module's names in this file
    for n in ast.walk(tree):
        hit = isinstance(n, ast.Constant) and type(n.value) in (int, float) and n.value == ES.ROOT
        hit |= isinstance(n, ast.ImportFrom) and (n.module or "").endswith("exec_streams") and \
            any(a.name in ("ROOT", "root_of", "*") for a in n.names)
        hit |= isinstance(n, ast.Attribute) and n.attr == "root_of"
        hit |= isinstance(n, ast.Attribute) and n.attr == "ROOT" and \
            getattr(n.value, "id", getattr(n.value, "attr", None)) in mod
        if hit:
            out.append(lines[n.lineno - 1].strip())
    return out


def test_no_other_module_derives_a_key_from_the_root():
    # NumPy generators of the idealised numbers (section 5), and M1's simulator with the review's key,
    # through `split`: neither is a stream of the study. `freeze.json`'s writer records the number
    known = {"experiments/xl/tools/exec_design.py": ["rng = np.random.default_rng(20261224)"],
             "experiments/xl/tools/exec_signal_forms.py": ["rng = np.random.default_rng(20261224)"],
             "experiments/xl/xl/exec_freeze.py": ["root=XS.ROOT,  # written down only: no key is derived here"],
             "checks/m1_eltra_by_scenario.py":
                 ["pred, cls, y, reg, scen, hist = sample(jax.random.PRNGKey(20261224))"]}
    own = {"experiments/xl/xl/exec_streams.py", "experiments/xl/tests/test_exec_streams.py"}
    files = subprocess.run(["git", "-C", str(REPO), "ls-files", "--cached", "--others", "--exclude-standard",
                            "*.py"], capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in files if f and not f.startswith("v1/") and (REPO / f).is_file()]
    assert "experiments/xl/tools/exec_sizing.py" in files and own <= set(files)
    found = {f: u for f in files if f not in own and (u := _root_uses((REPO / f).read_text()))}
    assert found == known


def test_the_scan_sees_the_ways_to_name_the_root():
    for src in ("k = PRNGKey(20261224)", "k = PRNGKey(20_261_224)", f"k = PRNGKey({hex(ES.ROOT)})",
                "from xl.exec_streams import ROOT", "from .exec_streams import *", "from xl import exec_streams as Q\nk = f(Q.ROOT)",
                "import xl.exec_streams\nk = f(xl.exec_streams.ROOT)", "r = ES.root_of('design')"):
        assert _root_uses(src), src
    assert not _root_uses("from xl.exec_streams import stream_key\nx = 'root 20261224'\ny = C.ROOT")


# ------------------------------------------------------------------------------------------------
# Rehearsals: the test ledger and its root
# ------------------------------------------------------------------------------------------------
def test_the_confirmation_needs_an_authorisation(rehearsal):
    for auth in (None, "auth", object()):
        for f in (lambda: ES.stream_key("confirm_eval", S0, "confirm", auth), lambda: ES.verify(auth),
                  lambda: ES.check_seeds("confirm", [S0], auth),
                  lambda: ES.ExecDataSet("e", "confirm_eval", S0, "confirm", 4, 2, auth)):
            with pytest.raises(PermissionError):
                f()
    with pytest.raises(PermissionError):  # an authorisation opens nothing else
        ES.stream_key("validation", None, "tune", rehearsal)


def test_a_rehearsal_never_yields_a_key_of_the_study(rehearsal, monkeypatch):
    roots, real = [], jax.random.PRNGKey
    monkeypatch.setattr(jax.random, "PRNGKey", lambda s, *a, **k: roots.append(s) or real(s, *a, **k))
    for test in (True, False):
        for n in ("confirm_train", "confirm_eval"):
            ES.stream_key(n, S0, "confirm", rehearsal, test=test)
            ES.ExecDataSet(n, n, S0, "confirm", 4, 2, rehearsal, test).block(0)
        ES.stream_key("policy", (S0, "H"), "confirm", rehearsal, test=test)
    assert set(roots) == {ES.TEST_ROOT}
    row = LG.read(rehearsal.ledger)[0]
    assert row["data"]["root"] == ES.TEST_ROOT and row["run_id"] == "exec-rehearsal"
    # the same row as the study's authorisation is not one: it is looked up on origin/v2
    with pytest.raises(PermissionError):
        ES.verify(ES.ExecAuth(rehearsal.row_id, rehearsal.seeds, "", "", "", rehearsal.code_sha256))


def test_a_rehearsals_ledger_is_outside_the_studys(tmp_path):
    for d in (ES.LEDGER, "results/exec-study/x/ledger.jsonl", "results/hrl-search/ledger.jsonl"):
        with pytest.raises(PermissionError):
            ES.open_rehearsal(REPO / d)
        with pytest.raises(PermissionError):
            ES.rehearsal_auth(REPO / d)
    for seeds in ((), (S0, S0), (TUNE,), (S0 + 20,)):
        with pytest.raises(ValueError):
            ES.open_rehearsal(tmp_path / "l.jsonl", seeds)
    assert not (tmp_path / "l.jsonl").exists()


def test_one_opening_per_test_ledger_and_reload(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a = ES.open_rehearsal(p, [S0, S0 + 1])
    with pytest.raises(PermissionError):
        ES.open_rehearsal(p, [S0 + 2])
    assert len(LG.read(p)) == 1 and ES.rehearsal_auth(p) == a
    ES.stream_key("confirm_eval", S0 + 1, "confirm", a)
    with pytest.raises(PermissionError):  # a seed that this attempt does not cover
        ES.stream_key("confirm_eval", S0 + 2, "confirm", a)
    for change in (dict(seeds=(S0,)), dict(row_id="f" * 32), dict(code_sha256="0"), dict(files=(("x", "y"),)),
                   dict(ledger=str(tmp_path / "other.jsonl"))):
        with pytest.raises(PermissionError):
            ES.verify(dataclasses.replace(a, **change))
    LG.append(dict(LG.read(p)[0], row_id="e" * 32), p)  # a second opening written by hand
    with pytest.raises(PermissionError):
        ES.verify(a)


def test_a_rehearsal_is_bound_to_its_files_and_the_code_and_closed_by_its_result(tmp_path, monkeypatch):
    p, f = tmp_path / "ledger.jsonl", tmp_path / "freeze.json"
    f.write_text("{}")
    a = ES.open_rehearsal(p, files=[f])
    ES.verify(a)
    f.write_text("{ }")
    with pytest.raises(PermissionError, match="files"):
        ES.verify(a)
    f.unlink()
    with pytest.raises(PermissionError, match="files"):
        ES.verify(a)
    f.write_text("{}")
    with monkeypatch.context() as m:
        m.setattr(ES, "code_digest", lambda: "0")
        with pytest.raises(PermissionError, match="code_sha256"):
            ES.verify(a)
    ES.verify(a)
    LG.append(_result(a), p)
    with pytest.raises(PermissionError, match="closed"):
        ES.stream_key("confirm_eval", S0, "confirm", a)


def _result(a):
    return dict(kind="confirmation_result", run_id="r", commit="test", config={}, seeds=[], data={}, gpu_hours=0.0,
                outcome=None, status="invalid", opens=a.row_id)


# ------------------------------------------------------------------------------------------------
# The study's own path, in a temporary repository and with another root
# ------------------------------------------------------------------------------------------------
class StudyRepo:
    def __init__(self, path):
        self.path = path
        self.git("init", "-q")
        self.git("config", "user.email", "t@example.invalid")
        self.git("config", "user.name", "t")

    def git(self, *a):
        return subprocess.run(["git", "-C", str(self.path), *a], capture_output=True, text=True, check=True).stdout

    def write(self, rel, text):
        f = self.path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)

    def commit(self, merge=True):
        self.git("add", "-A")
        self.git("commit", "-qm", "x", "--allow-empty")
        if merge:
            self.git("update-ref", "refs/remotes/origin/v2", "HEAD")

    def freeze(self, **over):
        """freeze.json for the files as they are."""
        self.write(ES.FREEZE, json.dumps(dict(dict(
            protocol_sha256=ES._sha((self.path / ES.PROTOCOL).read_bytes()), code_sha256=ES.code_digest()), **over)))


@pytest.fixture
def study_repo(tmp_path, monkeypatch):
    """A frozen study, selection made, everything merged. ROOT is replaced: no key of the study exists here."""
    monkeypatch.setattr(ES, "ROOT", 0x7E57F)
    path = tmp_path / "repo"
    path.mkdir()
    monkeypatch.setattr(LG, "REPO", path)
    r = StudyRepo(path)
    r.write("experiments/xl/xl/code.py", "x = 1\n")
    r.write(ES.PROTOCOL, "**Status: FROZEN on 2027-01-01.**\n")
    r.write(ES.SELECTION, '{"H": [0, 0]}')
    r.write(ES.LEDGER, "")
    r.write(".gitignore", "*.lock\n")
    r.freeze()
    r.commit()
    return r


def _open():
    return ES.open_attempt(open_the_confirmation=True)


def test_the_studys_opening_works_once_merged_and_only_once(study_repo):
    for flag in (False, None, 1, "yes"):
        with pytest.raises(PermissionError):
            ES.open_attempt(open_the_confirmation=flag)
    assert LG.read(study_repo.path / ES.LEDGER) == []
    a = _open()
    with pytest.raises(PermissionError, match="origin/v2"):  # the row is not merged
        ES.stream_key("confirm_eval", S0, "confirm", a)
    with pytest.raises(PermissionError):
        ES.study_auth()
    with pytest.raises(PermissionError, match="second"):  # nor is there a second one, before the merge ...
        _open()
    study_repo.commit()
    with pytest.raises(PermissionError, match="second"):  # ... or after it
        _open()
    assert ES.study_auth() == a
    k = ES.stream_key("confirm_eval", S0, "confirm", a)
    want = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0x7E57F), 262), S0)
    np.testing.assert_array_equal(A(k), A(want))
    with pytest.raises(PermissionError):  # the study's authorisation does not serve a test
        ES.stream_key("confirm_eval", S0, "confirm", a, test=True)
    (row,) = LG.read(study_repo.path / ES.LEDGER)
    assert row["seeds"] == list(ES.CONFIRM_SEEDS) and row["data"]["streams"]["confirm_eval"] == 262
    # a checkout whose local ledger lost the row still sees it on origin/v2
    study_repo.write(ES.LEDGER, "")
    with pytest.raises(PermissionError, match="second"):
        _open()


@pytest.mark.parametrize("what", ["draft", "protocol", "protocol_unmerged", "freeze_missing", "freeze_other_protocol",
                                  "freeze_other_code", "selection_missing", "selection_local", "selection_empty",
                                  "code", "code_merged", "untracked", "unsynced", "no_ref"])
def test_an_opening_is_refused(study_repo, what):
    r = study_repo
    if what == "draft":
        r.write(ES.PROTOCOL, "**Status: DRAFT. NOT FROZEN.**\n")
        r.freeze()
        r.commit()
    elif what == "protocol":  # changed and merged, the freeze names the old one
        r.write(ES.PROTOCOL, "**Status: FROZEN.** other\n")
        r.commit()
    elif what == "protocol_unmerged":
        r.write(ES.PROTOCOL, "**Status: FROZEN.** other\n")
        r.freeze()
        r.commit(merge=False)
    elif what in ("freeze_missing", "selection_missing"):
        (r.path / (ES.FREEZE if what == "freeze_missing" else ES.SELECTION)).unlink()
        r.commit()
    elif what in ("freeze_other_protocol", "freeze_other_code"):
        r.freeze(**{"protocol_sha256" if "protocol" in what else "code_sha256": "0"})
        r.commit()
    elif what == "selection_local":
        r.write(ES.SELECTION, '{"H": [1, 1]}')
    elif what == "selection_empty":
        r.write(ES.SELECTION, "{}")
        r.commit()
    elif what in ("code", "code_merged"):
        r.write("experiments/xl/xl/code.py", "x = 2\n")
        if what == "code_merged":
            r.commit()
    elif what == "untracked":
        r.write("new_module.py", "y = 1\n")
    elif what == "unsynced":
        LG.append(dict(kind="correction", run_id="r", commit="c", config={}, seeds=[], data={}, gpu_hours=None,
                       outcome=None, status="ok", corrects="x"), r.path / ES.LEDGER)
    elif what == "no_ref":
        r.git("update-ref", "-d", "refs/remotes/origin/v2")
    with pytest.raises(PermissionError):
        _open()
    assert not [x for x in LG.read(r.path / ES.LEDGER) if x["kind"] == "confirmation_open"]


def test_the_authorisation_fails_when_anything_changes_after_the_opening(study_repo):
    r = study_repo
    a = _open()
    r.commit()
    ES.verify(a)
    r.write("notes.md", "a later merge that touches no code\n")
    r.commit()
    ES.verify(a)
    ds = ES.ExecDataSet("e", "confirm_eval", S0, "confirm", 4, 2, a)
    base = r.git("rev-parse", "HEAD").strip()

    def refused(match):
        with pytest.raises(PermissionError, match=match):
            ES.verify(a)
        with pytest.raises(PermissionError):
            ES.study_auth()
        with pytest.raises(PermissionError):
            ds.block(0)
        r.git("reset", "-q", "--hard", base)
        r.git("clean", "-qfd")
        r.git("update-ref", "refs/remotes/origin/v2", base)
        ES.verify(a)

    r.write(ES.PROTOCOL, "**Status: FROZEN on 2027-01-01.** amended\n")
    refused("not clean")
    r.write(ES.PROTOCOL, "**Status: FROZEN on 2027-01-01.** amended\n")  # with a freeze made to match, merged
    r.freeze()
    r.commit()
    refused("protocol_sha256")
    r.write(ES.SELECTION, '{"H": [2, 2]}')
    r.commit()
    refused("selection_sha256")
    r.write("experiments/xl/xl/code.py", "x = 3\n")
    r.freeze()
    r.commit()
    refused("code_sha256")
    r.write("experiments/xl/xl/extra.py", "x = 3\n")
    refused("not clean")
    ds.block(0)
    for change in (dict(seeds=ES.CONFIRM_SEEDS[:19]), dict(code_sha256="0"), dict(row_id="f" * 32)):
        with pytest.raises(PermissionError):
            ES.verify(dataclasses.replace(a, **change))
    LG.append(_result(a), r.path / ES.LEDGER)  # closed at once, before the merge
    with pytest.raises(PermissionError, match="closed"):
        ES.verify(a)


def repaired(r, tmp_path, *, amend=True, code="experiments/xl/run_exec.py"):
    """An amendment that repairs the merge, in the working tree: code, protocol, freeze and the ledger row."""
    r.write(code, f"x = {len((r.path / ES.LEDGER).read_text())}\n")
    if amend:
        with open(r.path / ES.PROTOCOL, "a") as h:
            h.write("Amendment: the merge is repaired.\n")
    r.freeze()
    run = tmp_path / "C1"
    return ES.write_repair({"C1": ES.result_files(run)}, "a test's")


@pytest.fixture
def opened(study_repo, tmp_path):
    """The study's repository after the opening, with one closed job."""
    study_repo.write("experiments/xl/run_exec.py", "x = 0\n")
    study_repo.freeze()
    study_repo.commit()
    a, run = _open(), tmp_path / "C1"
    (run / "raw").mkdir(parents=True)
    for n in ("manifest.json", "raw/fit_a.pkl", "raw/references_s1.pkl"):
        (run / n).write_text(n)
    study_repo.commit()
    p = study_repo.path / ES.LEDGER
    row = LG.reserve("exec-C1", "C1", 0.0, config=dict(job="C1"), seeds=[], data={}, commit="c", path=p)
    LG.close(row["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=p, outcome=dict(
        job="C1", fits_done=40, files_sha256=ES.files_digest(ES.result_files(run))))
    study_repo.commit()
    return a


def test_a_repair_of_the_study_is_read_only_and_works_once_merged(study_repo, opened, tmp_path):
    r, a = study_repo, opened
    LG.append(_result(a), r.path / ES.LEDGER)
    r.commit()
    with pytest.raises(PermissionError, match="closed"):
        ES.study_auth(reading=True)
    row = repaired(r, tmp_path)
    assert row["replaced"]["code_sha256"] == a.code_sha256 and row["repaired"]["code_sha256"] == ES.code_digest()
    r.commit(merge=False)
    with pytest.raises(PermissionError):  # on a branch it authorises nothing
        ES.study_auth(reading=True)
    r.git("update-ref", "refs/remotes/origin/v2", "HEAD")
    b = ES.study_auth(reading=True)
    assert b == dataclasses.replace(a, repair=row["row_id"]) and ES.verify(b)["row_id"] == a.row_id
    ES.stream_key("confirm_eval", S0, "confirm", b)
    for f in (ES.study_auth, lambda: ES.verify(a), lambda: ES.stream_key("policy", (S0, "H"), "confirm", b)):
        with pytest.raises(PermissionError):
            f()
    LG.append(_result(a), r.path / ES.LEDGER)  # the first merge's row, merged late: it is not the repaired one's
    ES.verify(b)
    LG.append(dict(_result(a), repair=b.repair), r.path / ES.LEDGER)  # that one closes the attempt again, at once
    with pytest.raises(PermissionError, match="closed"):
        ES.verify(b)


def test_a_repair_that_is_no_amendment_or_changes_other_code_is_refused(study_repo, opened, tmp_path):
    r, base = study_repo, study_repo.git("rev-parse", "HEAD").strip()
    for kw, why in ((dict(amend=False), "amendment"), (dict(code="experiments/xl/xl/code.py"), "merge and the report only"),
                    (dict(code="experiments/xl/xl/new_module.py"), "merge and the report only")):
        with pytest.raises(PermissionError, match=why):
            repaired(r, tmp_path, **kw)
        r.git("reset", "-q", "--hard", base)
        r.git("clean", "-qfd")
    (tmp_path / "C1" / "raw" / "fit_a.pkl").write_text("another")
    with pytest.raises(PermissionError, match="files of its fits"):
        repaired(r, tmp_path)
    r.git("reset", "-q", "--hard", base)
    p = r.path / ES.LEDGER  # a job closed again after a result was read binds nothing
    LG.append(_result(opened), p)
    row = LG.reserve("exec-C1", "C1", 0.0, config=dict(job="C1"), seeds=[], data={}, commit="c", path=p)
    LG.close(row["row_id"], "ok", gpu_hours=0.0, usd=0.0, path=p, outcome=dict(
        job="C1", files_sha256=ES.files_digest(ES.result_files(tmp_path / "C1"))))
    with pytest.raises(PermissionError, match="files of its fits"):
        repaired(r, tmp_path)
    r.git("reset", "-q", "--hard", base)
    (tmp_path / "C1" / "raw" / "fit_a.pkl").write_text("raw/fit_a.pkl")
    repaired(r, tmp_path)
    with open(r.path / ES.PROTOCOL, "a") as h:  # the review rewords the amendment: a second row follows, the code as it is
        h.write("In other words.\n")
    r.freeze()
    ES.write_repair({"C1": ES.result_files(tmp_path / "C1")}, "reworded")
    with pytest.raises(PermissionError, match="nothing to repair"):
        ES.write_repair({"C1": ES.result_files(tmp_path / "C1")}, "again")
    r.commit()
    good = ES.study_auth(reading=True)
    ES.study_repair(ES._rows())
    r.write("experiments/xl/xl/code.py", "x = 9\n")  # more code changes, with a freeze to match, after the row
    r.freeze()
    r.commit()
    for f in (lambda: ES.verify(good), lambda: ES.study_auth(reading=True), lambda: ES.study_repair(ES._rows())):
        with pytest.raises(PermissionError):
            f()


def test_a_row_by_hand_that_does_not_follow_is_no_repair(rehearsal):
    row = dict(kind="merge_repair", run_id="r", commit="test", config={}, seeds=[], data={}, gpu_hours=0.0, outcome=None,
               status="authorised", opens=rehearsal.row_id, files={"C1": {}}, replaced={k: "0" for k in ES.CHANGES},
               repaired={k: "1" for k in ES.CHANGES})
    LG.append(row, rehearsal.ledger)
    for reading in (True, False):
        with pytest.raises(PermissionError, match="does not follow"):
            ES.rehearsal_auth(rehearsal.ledger, reading=reading)


def test_the_study_is_not_open():
    """This repository: a draft protocol cannot be opened (nothing is written)."""
    if b"**Status: FROZEN" in (REPO / ES.PROTOCOL).read_bytes():
        pytest.skip("the protocol is frozen")
    before = (REPO / ES.LEDGER).exists()
    with pytest.raises(PermissionError):
        ES.evidence()
    with pytest.raises(PermissionError):
        ES.study_auth()
    assert (REPO / ES.LEDGER).exists() == before


def test_the_code_digest_covers_code_and_inputs(study_repo):
    d = ES.code_digest()
    for rel in ("experiments/xl/xl/exec_pace.json", "experiments/m1/m1/a.py", "experiments/envs_xl/src/envs_xl/b.py",
                "experiments/xl/run_exec.py", "experiments/xl/uv.lock", "experiments/xl/tools/exec_sizing.json"):
        study_repo.write(rel, "{}")
        assert ES.code_digest() != d, rel
        d = ES.code_digest()
    study_repo.write("experiments/xl/xl/README.md", "x")
    assert ES.code_digest() == d


