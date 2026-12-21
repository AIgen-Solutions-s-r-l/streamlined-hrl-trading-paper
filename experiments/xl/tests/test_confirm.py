"""The HRL search's confirmation guard, run ledger and directive generator (docs/hrl-search.md,
sections 4.3, 5 and 6)."""
from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xl import campaign as C
from xl import confirm as CF
from xl import ledger as LG
from xl import mandate as M
from xl.config import CONFIRM_SPLIT, SCALES, SPLITS, split_key

LO = CF.CONFIRM_SEED_LO
N_SIM = CF.SIM_SEEDS[0]


def block(i, n=None):
    """Seeds of the i-th test block: N_SIM simulator seeds, or `n`."""
    n = N_SIM if n is None else n
    return tuple(LO + 100 * i + j for j in range(n))


def _open(path, candidate="cand-A", venue="sim", seeds=None, **kw):
    if seeds is None:
        seeds = block(0, N_SIM if venue == "sim" else CF.REAL_SEEDS)
    return CF.open_confirmation(candidate, venue, list(seeds), {"arm": candidate},
                                spend_alpha=True, ledger=path, commit="test", **kw)


def _stats(**over):
    s = dict(complete=True, n_units=N_SIM, n_failed_episodes=0, p_value=0.001, mean_d=2.0,
             mre=1.0, n1_completion=True, n2_beats_controls=True, n3_flat_competent=True,
             n4_tail=True, n5_cost_not_timing=True, mean_d_cost2x=0.5,
             both_quarters_positive=True, beats_fixed_pace=True, n_gross_scaled_episodes=0,
             n_price_violation_episodes=0, n_failed_fits=0, n_planned_fits=2 * N_SIM,
             n_completed_fits=2 * N_SIM)
    s.update(over)
    return s


def _real_stats(**over):
    return _stats(n_units=CF.REAL_UNITS, **over)


# ------------------------------------------------------------------------------------------------
# Error spending and the decision rule
# ------------------------------------------------------------------------------------------------
def test_alpha_spending_is_controlled_at_five_percent():
    assert sum(sum(a) for a in CF.ALPHA.values()) <= CF.FAMILY_ALPHA + 1e-12
    assert all(0 < a < CF.FAMILY_ALPHA for v in CF.ALPHA.values() for a in v)
    assert CF.MAX_ATTEMPTS == {"sim": 3, "real": 2}


def test_decision_rule_needs_every_condition():
    def d(venue="sim", **o):
        return CF.decide(_stats(**o), venue, 0.01, N_SIM)
    assert d() == "pass" and d("real") == "pass"
    for k, v in [("p_value", 0.02), ("mean_d", 0.9), ("n1_completion", False),
                 ("n2_beats_controls", False), ("n4_tail", False), ("n5_cost_not_timing", False),
                 ("mean_d_cost2x", 0.0), ("beats_fixed_pace", False)]:
        assert d(**{k: v}) == "fail", k
    assert d("real", both_quarters_positive=False) == "fail"
    assert d(n3_flat_competent=False) == "invalid"
    assert d(n_units=N_SIM - 1) == "invalid"
    assert d(n_failed_episodes=1) == "invalid"  # no imputation: any failed episode invalidates
    # explicit gross and price evidence (review 3, findings 4 and 9): a positive count is invalid
    # even when the caller says complete; a record without the counts is malformed
    assert d(n_gross_scaled_episodes=1) == "invalid"
    assert d(n_price_violation_episodes=2) == "invalid"
    # a failed fit with no failed episode (e.g. a non-finite optimizer state), or a missing fit
    assert d(n_failed_fits=1) == "invalid"
    assert d(n_completed_fits=2 * N_SIM - 1) == "invalid"
    for k in ("n_gross_scaled_episodes", "n_price_violation_episodes", "beats_fixed_pace",
              "n_failed_fits", "n_planned_fits", "n_completed_fits"):
        s = _stats()
        del s[k]
        with pytest.raises(ValueError):
            CF.decide(s, "sim", 0.01, N_SIM)
    with pytest.raises(ValueError):  # the reviewed counterexample: an extra flag is not evidence
        CF.decide(_stats(gross_bound=True), "sim", 0.01, N_SIM)
    assert CF.decide({"complete": False, "n_units": 0}, "sim", 0.01, N_SIM) == "invalid"
    with pytest.raises(ValueError):
        CF.decide({"complete": True, "p_value": 0.0}, "sim", 0.01, N_SIM)
    # malformed evidence (cycle-2 review, finding E) raises instead of passing
    for bad in (dict(n1_completion="False"), dict(p_value=-1.0), dict(p_value=1.5),
                dict(mean_d=float("inf")), dict(n_units=20.5), dict(mre=0.5),
                dict(n_failed_episodes=-1), dict(mean_d=True), dict(complete="yes")):
        with pytest.raises(ValueError):
            CF.decide(_stats(**bad), "sim", 0.01, N_SIM)


# ------------------------------------------------------------------------------------------------
# The stream and the seeds
# ------------------------------------------------------------------------------------------------
def test_split_key_refuses_the_confirmation_stream():
    with pytest.raises(PermissionError):
        split_key(CONFIRM_SPLIT)
    split_key("eval")


def test_open_refuses_without_the_explicit_flag_and_writes_nothing(tmp_path):
    p = tmp_path / "ledger.jsonl"
    for flag in (False, None, 1, "yes"):
        with pytest.raises(PermissionError):
            CF.open_confirmation("cand-A", "sim", list(block(0)), {}, spend_alpha=flag, ledger=p,
                                 commit="test")
    with pytest.raises(PermissionError):
        CF.open_confirmation("cand-A", "sim", list(block(0)), {}, ledger=p, commit="test")
    assert not p.exists()


def test_open_records_the_attempt_and_its_alpha(tmp_path):
    p = tmp_path / "ledger.jsonl"
    auth = _open(p)
    (r,) = LG.read(p)
    assert r["kind"] == "confirmation_open" and r["status"] == "opened"
    assert (r["candidate"], r["venue"], r["attempt"], r["alpha"]) == ("cand-A", "sim", 1, 0.01)
    assert r["seeds"] == list(block(0)) and r["planned_units"] == N_SIM == auth.planned_units
    assert r["stream"] == {"name": "confirm", "index": SPLITS["confirm"], "root": CF.TEST_ROOT}
    assert all(k in r for k in LG.REQUIRED)


def test_dataset_on_the_confirmation_stream_needs_an_authorisation(tmp_path):
    ds = C.DataSet("c", CONFIRM_SPLIT, 2 * LO + 1, "base", 4, 4)
    with pytest.raises(PermissionError):
        ds.block(0)
    auth = _open(tmp_path / "ledger.jsonl")
    tr, ev = C.confirm_sets(auth, LO, 8, 4, 4, 4)
    assert (tr.sub, ev.sub) == (2 * LO, 2 * LO + 1) and tr.name != ev.name
    np.testing.assert_array_equal(np.asarray(ev.key()),
                                  np.asarray(CF.confirm_key(auth, 2 * LO + 1)))
    with pytest.raises(PermissionError):
        CF.confirm_key(auth, 2 * (LO + 99))  # a sub-stream of no seed of this attempt
    with pytest.raises(PermissionError):
        C.confirm_sets(auth, LO + 99, 8, 4, 4, 4)
    with pytest.raises(ValueError):  # 256 episodes in blocks of 50 would drop 6 (review, H)
        C.confirm_sets(auth, LO, 8, 4, 256, 50)
    with pytest.raises(ValueError):
        CF.check_eval([LO], [dataclasses.replace(ev, n_eps=256, chunk=50)])


def _close(p, a, **over):
    return CF.record_result(a, _stats(**over), 1.0, commit="test")


def test_keys_differ_from_exploration_between_attempts_and_from_production(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a1 = _open(p, "cand-A")
    k1 = np.asarray(CF.confirm_key(a1))
    np.testing.assert_array_equal(k1, np.asarray(CF.confirm_key(a1)))
    for s in SPLITS:
        if s != CONFIRM_SPLIT:
            assert not np.array_equal(k1, np.asarray(split_key(s)))
    prod_attempt1 = jax.random.fold_in(jax.random.fold_in(
        jax.random.PRNGKey(20261218), SPLITS["confirm"]), 1)
    assert not np.array_equal(k1, np.asarray(prod_attempt1))
    b1 = _open(tmp_path / "other.jsonl", "cand-A")  # same attempt number, another ledger
    assert not np.array_equal(k1, np.asarray(CF.confirm_key(b1)))
    _close(p, a1, p_value=0.5)
    a2 = _open(p, "cand-B", seeds=block(1))
    assert not np.array_equal(k1, np.asarray(CF.confirm_key(a2)))


def test_seed_is_bound_to_its_own_pool_and_evaluation_set(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a = _open(p)
    s0, s1 = a.seeds[0], a.seeds[1]
    tr0, ev0 = C.confirm_sets(a, s0, 8, 4, 4, 4)
    tr1, ev1 = C.confirm_sets(a, s1, 8, 4, 4, 4)
    CF.check_fit([s0], tr0, None, a)
    CF.check_eval([s0], [ev0])
    CF.check_eval_baseline([ev0, ev1])
    with pytest.raises(PermissionError):
        CF.check_fit([s0, s1], tr0, None, a)  # several seeds on one pool
    with pytest.raises(PermissionError):
        CF.check_fit([s0], tr1, None, a)  # another seed's pool
    with pytest.raises(PermissionError):
        CF.check_fit([s0], ev0, None, a)  # an evaluation set as training pool
    with pytest.raises(PermissionError):
        CF.check_fit([0], tr0, None, None)  # exploration seed on confirmation data
    with pytest.raises(PermissionError):
        CF.check_fit([s0], C.train_pool(SCALES["smoke"], 2), None, a)  # off the confirm stream
    with pytest.raises(PermissionError):
        CF.check_fit([0], C.train_pool(SCALES["smoke"], 2), ev0, None)  # validation on confirm
    with pytest.raises(PermissionError):
        CF.check_eval([s1], [ev0])
    with pytest.raises(PermissionError):
        CF.check_eval([s0, s1], [ev0])
    with pytest.raises(PermissionError):
        CF.check_eval_baseline([tr0])
    # the same opening row copied into another ledger is another authorisation (review, G)
    other = dataclasses.replace(a, ledger=str(tmp_path / "copy.jsonl"))
    with pytest.raises(PermissionError):
        CF.check_fit([s0], tr0, None, other)
    with pytest.raises(PermissionError):  # campaign.fit applies the check before any work
        C.fit(None, "x", None, None, None, None, tr0, None, [s0, s1], [3e-4] * 2, None, None,
              1, auth=a)
    with pytest.raises(ValueError):  # results of two sets would share a key
        C.evaluate_params(None, None, None, [0], None, None,
                          [C.val_set(SCALES["smoke"])] * 2, None, None, None)


def test_fit_refuses_confirmation_seeds_without_authorisation(tmp_path):
    CF.check_seeds([0, 4, LO - 1])
    with pytest.raises(PermissionError):
        CF.check_seeds([0, LO])
    for bad in ([-1], [CF.CONFIRM_SEED_HI]):
        with pytest.raises(ValueError):
            CF.check_seeds(bad)
    a = _open(tmp_path / "ledger.jsonl")
    CF.check_seeds(list(a.seeds), a)
    with pytest.raises(PermissionError):
        CF.check_seeds([LO + 99], a)
    with pytest.raises(PermissionError):
        C.fit(None, "x", None, None, None, None, None, None, [LO], [3e-4], None, None, 1)


# ------------------------------------------------------------------------------------------------
# Attempts, stop states, results
# ------------------------------------------------------------------------------------------------
def test_design_is_fixed_by_the_venue(tmp_path):
    p = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError):
        _open(p, seeds=block(0, CF.SIM_SEEDS[0] - 1))
    with pytest.raises(ValueError):
        _open(p, seeds=block(0, CF.SIM_SEEDS[1] + 1))
    with pytest.raises(ValueError):
        _open(p, venue="real", seeds=block(0, CF.REAL_SEEDS + 1))
    r = _open(p, venue="real")
    assert r.planned_units == CF.REAL_UNITS


def test_one_attempt_per_candidate_serialised_attempts_and_caps(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a0 = _open(p, "cand-0", seeds=block(0))
    with pytest.raises(PermissionError):  # attempt 1 has no result yet (review, F)
        _open(p, "cand-1", seeds=block(1))
    _close(p, a0, p_value=0.5)
    with pytest.raises(PermissionError):
        _open(p, "cand-0", seeds=block(5))
    for i in (1, 2):
        a = _open(p, f"cand-{i}", seeds=block(i))
        assert a.alpha == CF.ALPHA["sim"][i] and a.venue_attempt == i + 1
        _close(p, a, p_value=0.5)
    with pytest.raises(PermissionError):
        _open(p, "cand-renamed", seeds=block(9))
    _open(p, "cand-0", venue="real", seeds=block(6, CF.REAL_SEEDS))  # separate venue


def test_seeds_must_be_fresh_confirmation_seeds(tmp_path):
    p = tmp_path / "ledger.jsonl"
    with pytest.raises(PermissionError):
        _open(p, seeds=tuple(range(N_SIM)))
    with pytest.raises(PermissionError):
        _open(p, seeds=tuple(CF.CONFIRM_SEED_HI + j for j in range(N_SIM)))
    with pytest.raises(ValueError):
        _open(p, seeds=(LO,) * N_SIM)
    a = _open(p, "cand-A", seeds=block(0))
    _close(p, a, p_value=0.5)
    with pytest.raises(PermissionError):
        _open(p, "cand-B", seeds=tuple(LO + j + 1 for j in range(N_SIM)))  # overlaps block 0


def test_result_is_computed_closes_the_authorisation_and_is_unique(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a = _open(p)
    row = _close(p, a, p_value=0.5)
    assert row["status"] == "fail" and row["opens"] == a.row_id and row["alpha"] == a.alpha
    with pytest.raises(PermissionError):
        _close(p, a)
    with pytest.raises(PermissionError):
        CF.confirm_key(a)  # closed
    with pytest.raises(PermissionError):
        CF.check_seeds([a.seeds[0]], a)
    b = _open(p, "cand-B", seeds=block(1))
    assert CF.record_result(b, {"complete": False}, 0.5, commit="test")["status"] == "invalid"


def test_stop_states_after_a_pass(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a = _open(p, "cand-A")
    assert _close(p, a)["status"] == "pass"
    with pytest.raises(PermissionError):
        _open(p, "cand-B", seeds=block(1))  # no simulator attempt after a simulator pass
    with pytest.raises(PermissionError):
        _open(p, "cand-B", venue="real", seeds=block(1, CF.REAL_SEEDS))  # only the passing one
    r = _open(p, "cand-A", venue="real", seeds=block(2, CF.REAL_SEEDS))
    CF.seal_real_data(author_opens_2026h2=True, ledger=p, commit="test")
    assert CF.record_result(r, _real_stats(), 1.0, commit="test")["status"] == "pass"
    with pytest.raises(PermissionError):
        _open(p, "cand-C", venue="real", seeds=block(3, CF.REAL_SEEDS))


def test_forged_or_altered_authorisation_is_refused(tmp_path):
    p = tmp_path / "ledger.jsonl"
    a = _open(p)
    with pytest.raises(PermissionError):
        CF.confirm_key(dataclasses.replace(a, row_id="deadbeef"))
    for change in (dict(seeds=block(7)), dict(alpha=0.05), dict(venue_attempt=2),
                   dict(planned_units=99)):
        with pytest.raises(PermissionError):
            CF.confirm_key(dataclasses.replace(a, **change))
    with pytest.raises(PermissionError):
        CF.confirm_key("not an auth")


# ------------------------------------------------------------------------------------------------
# Real data: the seal
# ------------------------------------------------------------------------------------------------
def test_real_data_registration_closes_at_the_seal(tmp_path):
    p = tmp_path / "ledger.jsonl"
    R = CF.REAL_SEEDS
    with pytest.raises(PermissionError):
        CF.seal_real_data(author_opens_2026h2=True, ledger=p, commit="test")  # nobody registered
    r1 = _open(p, "cand-A", venue="real", seeds=block(0, R))
    with pytest.raises(PermissionError):
        CF.record_result(r1, _real_stats(), 1.0, commit="test")  # no seal yet
    with pytest.raises(PermissionError):
        CF.seal_real_data(ledger=p, commit="test")  # no explicit flag
    seal = CF.seal_real_data(author_opens_2026h2=True, ledger=p, commit="test")
    assert seal["candidates"] == ["cand-A"] and seal["opens"] == [r1.row_id]
    with pytest.raises(PermissionError):  # a slot is still free, but 2026-H2 is open
        _open(p, "cand-B", venue="real", seeds=block(1, R))
    with pytest.raises(PermissionError):
        CF.seal_real_data(author_opens_2026h2=True, ledger=p, commit="test")
    with pytest.raises(PermissionError):
        CF.confirm_key(r1)  # the key stream is the simulator's
    assert CF.record_result(r1, _real_stats(p_value=0.3), 1.0, commit="test")["status"] == "fail"


def test_a_result_needs_its_registration_in_the_seal(tmp_path):
    """Review cycle 2, D: a registration outside the seal cannot record a result."""
    p = tmp_path / "ledger.jsonl"
    R = CF.REAL_SEEDS
    r1 = _open(p, "cand-A", venue="real", seeds=block(0, R))
    CF.seal_real_data(author_opens_2026h2=True, ledger=p, commit="test")
    # a registration smuggled in after the seal (e.g. by merging concurrent branches)
    row = dict(LG.read(p)[0], row_id="f" * 32, candidate="cand-B", seeds=list(block(1, R)),
               attempt=3, venue_attempt=2, run_id="confirm-03-cand-B")
    LG.append(row, p)
    smuggled = CF.ConfirmAuth("f" * 32, "cand-B", "real", 3, 2, row["alpha"], block(1, R),
                              CF.REAL_UNITS, str(p))
    with pytest.raises(PermissionError):
        CF.record_result(smuggled, _real_stats(), 1.0, commit="test")
    assert CF.record_result(r1, _real_stats(), 1.0, commit="test")["status"] == "pass"


# ------------------------------------------------------------------------------------------------
# Production ledger: origin/v2 is the history; the code is bound to the opening commit
# ------------------------------------------------------------------------------------------------
def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


@pytest.fixture
def prod_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "results" / "hrl-search").mkdir(parents=True)
    (repo / "code.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    _git(repo, "update-ref", "refs/remotes/origin/v2", "HEAD")
    monkeypatch.setattr(LG, "REPO", repo)
    monkeypatch.setattr(LG, "DEFAULT_LEDGER", repo / "results" / "hrl-search" / "ledger.jsonl")
    return repo


def _merge_ledger(repo):
    _git(repo, "add", "results/hrl-search/ledger.jsonl")
    _git(repo, "commit", "-qm", "ledger")
    _git(repo, "update-ref", "refs/remotes/origin/v2", "HEAD")


def test_production_history_is_origin_v2_and_code_is_bound(prod_repo):
    with pytest.raises(PermissionError):  # no commit override in production
        CF.open_confirmation("cand-A", "sim", list(block(0)), {}, spend_alpha=True,
                             commit="abc")
    (prod_repo / "code.py").write_text("x = 2\n")
    with pytest.raises(PermissionError):  # tracked change
        CF.open_confirmation("cand-A", "sim", list(block(0)), {}, spend_alpha=True)
    _git(prod_repo, "checkout", "-q", "code.py")
    (prod_repo / "new_module.py").write_text("y = 1\n")
    with pytest.raises(PermissionError):  # untracked, importable file
        CF.open_confirmation("cand-A", "sim", list(block(0)), {}, spend_alpha=True)
    (prod_repo / "new_module.py").unlink()
    a = CF.open_confirmation("cand-A", "sim", list(block(0)), {}, spend_alpha=True)
    assert CF.is_production(a.ledger)
    with pytest.raises(PermissionError):  # opening row not yet on origin/v2
        CF.confirm_key(a)
    with pytest.raises(PermissionError):  # unmerged local rows block the next opening
        CF.open_confirmation("cand-B", "sim", list(block(1)), {}, spend_alpha=True)
    _merge_ledger(prod_repo)
    k = CF.confirm_key(a)  # merged: usable, with the production root
    ref = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(20261218),
                                                SPLITS["confirm"]), 1)
    ref = jax.random.fold_in(ref, int(a.row_id[:7], 16))
    np.testing.assert_array_equal(np.asarray(k), np.asarray(ref))
    (prod_repo / "code.py").write_text("x = 3\n")
    _git(prod_repo, "commit", "-qam", "change code after the opening")
    with pytest.raises(PermissionError):  # the code running is not the opening commit's
        CF.confirm_key(a)


# ------------------------------------------------------------------------------------------------
# Ledger, cache, concurrency, isolation
# ------------------------------------------------------------------------------------------------
def test_ledger_rows_are_validated_and_append_only(tmp_path):
    p = tmp_path / "ledger.jsonl"
    base = dict(kind="exploration", run_id="xl0", commit="abc", config={"exp": "xl0"}, seeds=[0],
                data={"stream": "rl_train"}, gpu_hours=1.5, outcome=None, status="failed")
    LG.append(base, p)
    for bad in ({k: v for k, v in base.items() if k != "outcome"}, dict(base, status="pass"),
                dict(base, kind="other"), dict(base, seeds=["0"]), dict(base, gpu_hours=-1.0),
                dict(base, kind="correction", status="ok")):
        with pytest.raises(ValueError):
            LG.append(bad, p)
    LG.append(dict(base, status="abandoned", outcome={"reason": "budget"}), p)
    LG.append(dict(base, kind="correction", status="ok", corrects=LG.read(p)[0]["row_id"]), p)
    rows = LG.read(p)
    assert [r["status"] for r in rows] == ["failed", "abandoned", "ok"]
    assert all("ts" in r and "row_id" in r for r in rows)
    p.write_text(p.read_text() + "{broken\n")
    with pytest.raises(ValueError):
        LG.read(p)


def test_open_is_serialised_by_the_ledger_lock(tmp_path):
    p = tmp_path / "ledger.jsonl"
    errors, auths = [], []

    def go(i):
        try:
            auths.append(_open(p, f"cand-{i}", seeds=block(i)))
        except PermissionError as e:
            errors.append(e)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    # simulator attempts are serialised: exactly one of eight concurrent openings succeeds
    assert len(auths) == 1 and len(errors) == 7
    assert auths[0].attempt == 1 and len(LG.read(p)) == 1


def test_cache_namespace_separates_attempts_and_keeps_exploration_hashes(tmp_path):
    from helpers import cell, eltra_ref
    rc, pe, _ = cell("s", False)
    e = eltra_ref(64, 24)
    p = tmp_path / "ledger.jsonl"
    a1 = _open(p, "cand-A")
    _close(p, a1, p_value=0.5)
    a2 = _open(p, "cand-B", seeds=block(1))
    d1 = C.DataSet("c", CONFIRM_SPLIT, 1, "base", 4, 4, auth=a1)
    d2 = C.DataSet("c", CONFIRM_SPLIT, 1, "base", 4, 4, auth=a2)
    assert C.fingerprint(rc, pe, d1, e) != C.fingerprint(rc, pe, d2, e)
    a1c = dataclasses.replace(a1, ledger=str(tmp_path / "copy.jsonl"))  # another root's paths
    d1c = C.DataSet("c", CONFIRM_SPLIT, 1, "base", 4, 4, auth=a1c)
    assert d1c != d1
    v = C.val_set(SCALES["smoke"])
    assert C.fingerprint(rc, pe, v, e) == C.fingerprint(rc, pe, dataclasses.replace(v, auth=a1), e)


def test_only_the_guard_names_the_confirmation_stream():
    root = Path(__file__).resolve().parents[1]
    allowed = {"xl/config.py", "xl/confirm.py", "xl/campaign.py"}
    files = [*root.glob("xl/*.py"), root / "run_xl.py", root / "run_mandate.py", *root.glob("tools/*.py")]
    pat = re.compile(r"""["']confirm["']|\b161\b|CONFIRM_SPLIT""")
    hits = [str(f.relative_to(root)) for f in files
            if str(f.relative_to(root)) not in allowed and pat.search(f.read_text())]
    assert hits == []
    assert list(SPLITS.values()).count(SPLITS["confirm"]) == 1


# ------------------------------------------------------------------------------------------------
# Directive generator (section 4.3): known answers, fixed on 2026-12-21
# ------------------------------------------------------------------------------------------------
def test_directive_generator_known_answers():
    assert jax.config.jax_default_prng_impl == "threefry2x32"
    k = M.directive_key_real(123456)
    elig = jnp.array([True] * 18 + [False] * 2)
    expect = [(0.6301466226577759, 12, [0.022847, 0.06539, 0.017096, 0.004759]),
              (0.5862549543380737, 12, [0.013583, 0.028051, 0.017266, 0.050777]),
              (0.869729220867157, 12, [0.034608, 0.006744, 0.056299, 0.083728])]
    for i, (L, D, w4) in enumerate(expect):
        w, Lx, Dx = M.draw_directive(k, i, elig)
        assert abs(float(Lx) - L) < 1e-6 and int(Dx) == D
        np.testing.assert_allclose(np.asarray(w)[:4], w4, atol=2e-6)
        assert abs(float(w.sum()) - L) < 1e-5 and float(w[18:].sum()) == 0.0
    w, L, D = M.draw_directive(M.directive_key_sim(jax.random.PRNGKey(7)), 0, jnp.ones(4, bool))
    assert abs(float(L) - 0.8019336462020874) < 1e-6 and int(D) == 2
    np.testing.assert_allclose(np.asarray(w), [0.1777326, 0.0740815, 0.1227064, 0.4274131],
                               atol=2e-6)
    w, _, _ = M.draw_directive(k, 0, jnp.zeros(5, bool))
    assert float(jnp.abs(w).sum()) == 0.0


def test_parent_units_come_from_the_cost_free_reference_portfolio():
    w = jnp.array([0.5, 0.25])
    px = jnp.array([10.0, 20.0])
    u_ref = jnp.array([10.0, 0.0])
    v_ref = M.reference_value(500.0, u_ref, px)  # 600
    np.testing.assert_allclose(np.asarray(M.parent_units(w, v_ref, px, u_ref)), [20.0, 7.5])
    assert json.dumps(M.DEADLINES_H) == "[2, 6, 12, 24]"
