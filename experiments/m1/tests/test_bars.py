"""Bar convention of the transformed scenarios (`run_campaign.py --bars`, protocol amendment A9).

"v1" (default) reproduces v1's transform, whose open can lie outside [low, high]; "consistent"
extends high and low to the open. Nothing else may differ between the two."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import run_campaign as RC
from m1 import arms as A, baselines as BL, market as M
from m1.config import SCENARIOS
from m1.features import compute_features

RANGE_FEATURES = [1, 2, 3, 39, 40, 41, 42]  # log H/L, H/C, C/L and the four mean ranges
N_PER = 16  # paths per scenario
STREAMS = ("rl_train", "validation", "test")


def _setup(bars):
    return RC.build("full", {"bars": bars})[1]


@pytest.fixture(scope="module")
def paths():
    """{(stream, bars): Path [5 N_PER, n]} drawn as the campaign draws them: the campaign's key,
    streams, scenario arrays and path length, through the one generator every phase uses."""
    ids = RC.layout(N_PER)
    root = jax.random.PRNGKey(RC.CAMPAIGN_SEED)
    out = {}
    for bars in ("v1", "consistent"):
        s = _setup(bars)
        gen = jax.jit(lambda k, s=s: M.simulate_scenarios(k, s.sim, s.scen, ids, M.n_bars(s.env)))
        for st in STREAMS:
            # fold_in(., 0): the key of the first test chunk and of seed 0's training stream
            out[st, bars] = jax.tree_util.tree_map(
                np.asarray, gen(jax.random.fold_in(M.split_key(root, st), 0)))
    return out


SCEN = np.asarray(RC.layout(N_PER))
TRANSFORMED = np.array([s.transform for s in SCENARIOS])[SCEN]


@pytest.mark.parametrize("stream", STREAMS)
def test_consistent_bars_hold_the_invariant_in_every_scenario(paths, stream):
    p = paths[stream, "consistent"]
    body_lo, body_hi = np.minimum(p.open, p.close), np.maximum(p.open, p.close)
    assert np.all(p.low <= body_lo) and np.all(body_lo <= body_hi) and np.all(body_hi <= p.high)
    assert np.all(p.low > 0)


@pytest.mark.parametrize("stream", STREAMS)
def test_v1_default_keeps_the_known_defect(paths, stream):
    """Documents the defect of the frozen campaigns. The default must keep reproducing it: do not
    "fix" it here, use bars="consistent"."""
    assert RC.build("smoke", {})[1].scen["bars"] == "v1"
    p = paths[stream, "v1"]
    outside = (p.open < p.low) | (p.open > p.high)
    assert not outside[~TRANSFORMED].any()
    # bar 0 has no return; a few bars have a return at the limit of float32
    for k, s in enumerate(SCENARIOS):
        if s.transform:
            assert outside[SCEN == k][:, 1:].mean() > 0.999, s.name
    assert not ((p.close < p.low) | (p.close > p.high)).any()


def test_default_of_the_generator_is_v1(paths):
    """A scenario dictionary without the key (bench.py, tools/, older callers) gives v1's bars."""
    s = _setup("v1")
    scen = {k: v for k, v in s.scen.items() if k != "bars"}
    key = jax.random.fold_in(M.split_key(jax.random.PRNGKey(RC.CAMPAIGN_SEED), "test"), 0)
    p = jax.jit(lambda k: M.simulate_scenarios(k, s.sim, scen, RC.layout(N_PER),
                                               M.n_bars(s.env)))(key)
    for a, b in zip(p, paths["test", "v1"]):
        np.testing.assert_array_equal(np.asarray(a), b)


@pytest.mark.parametrize("stream", STREAMS)
def test_only_high_and_low_differ(paths, stream):
    a, b = paths[stream, "v1"], paths[stream, "consistent"]
    for f in ("open", "close", "volume", "regime", "jump"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
    for f in ("high", "low"):
        np.testing.assert_array_equal(getattr(a, f)[~TRANSFORMED], getattr(b, f)[~TRANSFORMED])
    # exactly the minimal extension of v1's range
    np.testing.assert_array_equal(b.high, np.maximum(a.high, np.maximum(a.open, a.close)))
    np.testing.assert_array_equal(b.low, np.minimum(a.low, np.minimum(a.open, a.close)))


@pytest.mark.parametrize("stream", STREAMS)
def test_exactly_the_seven_range_features_differ(paths, stream):
    f = {}
    for bars in ("v1", "consistent"):
        p = paths[stream, bars]
        f[bars] = np.asarray(jax.vmap(compute_features)(
            *[jnp.asarray(x) for x in (p.close, p.high, p.low, p.volume)]))
    diff = f["v1"] != f["consistent"]
    assert not diff[~TRANSFORMED].any()
    for k, s in enumerate(SCENARIOS):
        if s.transform:
            assert np.flatnonzero(diff[SCEN == k].any((0, 1))).tolist() == RANGE_FEATURES, s.name


def test_every_generator_of_the_campaign_uses_the_option():
    """Training and evaluation episodes and the ELTRA banks: the same targets, closes and draws
    under both conventions, and different range features."""
    key = jax.random.PRNGKey(3)
    ep, bank = {}, {}
    for bars in ("v1", "consistent"):
        sc, s = RC.build("smoke", {"bars": bars})
        norm = M.Normalizer(jnp.zeros(50), jnp.ones(50))
        ep[bars] = A.episodes_for(A.ARMS["flat"], s, key, RC.layout(2), norm, None, 10)
        bank[bars] = M.make_eltra_bank(key, 16, s.sim, s.scen, s.env, s.eltra)
    for f in ep["v1"]._fields:
        a, b = np.asarray(getattr(ep["v1"], f)), np.asarray(getattr(ep["consistent"], f))
        if f == "feats":
            assert np.flatnonzero((a != b).any((0, 1))).tolist() == RANGE_FEATURES
        else:
            np.testing.assert_array_equal(a, b, err_msg=f)
    np.testing.assert_array_equal(bank["v1"].y, bank["consistent"].y)
    np.testing.assert_array_equal(bank["v1"].regime, bank["consistent"].regime)
    d = np.asarray(bank["v1"].feats != bank["consistent"].feats).any((0, 1))
    assert np.flatnonzero(d).tolist() == RANGE_FEATURES


@pytest.mark.parametrize("rule", list(BL.BASELINES))
def test_rules_do_not_depend_on_the_convention(rule):
    """The integrity check of A9: rules and cash use closes only, so every output is identical."""
    out = {}
    for bars in ("v1", "consistent"):
        _, s = RC.build("smoke", {"bars": bars})
        norm = M.Normalizer(jnp.zeros(50), jnp.ones(50))
        out[bars] = jax.jit(BL.make_eval(rule, s))(jax.random.PRNGKey(5), RC.layout(4), norm,
                                                   jax.random.PRNGKey(6))
    for a, b in zip(*(jax.tree_util.tree_leaves(out[k]) for k in ("v1", "consistent"))):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_invalid_convention_is_rejected():
    with pytest.raises(ValueError):
        RC.build("smoke", {"bars": "fixed"})


def test_cli_default_and_forwarding(monkeypatch, tmp_path):
    seen = {}

    def fake_build(scale, overrides):
        seen.update(overrides)
        raise SystemExit(0)
    monkeypatch.setattr(RC, "build", fake_build)
    for argv, want in (([], "v1"), (["--bars", "v1"], "v1"), (["--bars", "consistent"],
                                                             "consistent")):
        monkeypatch.setattr("sys.argv", ["run_campaign.py", "--scale", "smoke", "--out",
                                         str(tmp_path), *argv])
        with pytest.raises(SystemExit):
            RC.main()
        assert seen["bars"] == want

    calls = []

    class P:
        def __init__(self, cmd, env):
            calls.append(cmd)

        def wait(self):
            return 0
    monkeypatch.setattr(RC.subprocess, "Popen", P)
    args = type("A", (), dict(scale="full", out=tmp_path, arms=["hrl2"], seeds=None,
                              cost_scale=1.0, bars="consistent"))()
    RC.spawn("a", args, [[0], [1]])
    assert len(calls) == 2 and all(c[c.index("--bars") + 1] == "consistent" for c in calls)


def test_phases_with_different_conventions_are_refused(tmp_path):
    """Phases run on separate machines: an output of the other convention stops the run. A file
    without a record (the original campaigns) counts as v1."""
    RC.require_bars("v1", {}, tmp_path)
    RC.require_bars("v1", {"bars": "v1"}, tmp_path)
    RC.require_bars("consistent", {"bars": "consistent"}, tmp_path)
    for want, rec in (("consistent", {}), ("consistent", {"bars": "v1"}),
                      ("v1", {"bars": "consistent"})):
        with pytest.raises(SystemExit):
            RC.require_bars(want, rec, tmp_path)


def _train_file(path, seed, best, bars=None):
    val = [dict(seed=seed, config=c, lr=lr, net_return=float(c == best))
           for c, lr in enumerate((1e-4, 3e-4))]
    RC.save(dict(arm="flat", validation=val, **({} if bars is None else {"bars": bars})), path)


@pytest.mark.parametrize("stale", [None, "v1"])
def test_selection_refuses_training_files_of_the_other_convention(tmp_path, stale):
    """Stale v1 rows in the output directory would otherwise enter the selection silently."""
    _train_file(tmp_path / "raw" / "train_flat_shard0.pkl", 0, 0, "consistent")
    sel = RC.select_configs(tmp_path, ["flat"], "consistent")["flat"]
    assert sel["config"] == 0 and sel["bars"] == "consistent"
    _train_file(tmp_path / "raw" / "train_flat_shard1.pkl", 1, 1, stale)
    with pytest.raises(SystemExit):
        RC.select_configs(tmp_path, ["flat"], "consistent")
    with pytest.raises(SystemExit):  # and a v1 selection refuses the consistent file
        RC.select_configs(tmp_path, ["flat"])


def test_test_phase_refuses_training_files_of_the_other_convention(tmp_path):
    sc, s = RC.build("smoke", {"bars": "consistent"})
    RC.save(dict(bars="consistent"), tmp_path / "raw" / "eltra.pkl")
    _train_file(tmp_path / "raw" / "train_flat.pkl", 0, 0, "v1")
    with pytest.raises(SystemExit, match="train_flat.pkl"):
        RC.phase_b(sc, s, [0], ["flat"], tmp_path, "", {"flat": {"config": 0}})
    # a selection.json made under v1 (no record) is refused too
    _train_file(tmp_path / "raw" / "train_flat.pkl", 0, 0, "consistent")
    with pytest.raises(SystemExit, match="selection.json"):
        RC.phase_b(sc, s, [0], ["flat"], tmp_path, "", {"flat": {"config": 0}})


def test_v1_selection_file_keeps_its_format(tmp_path):
    _train_file(tmp_path / "raw" / "train_flat.pkl", 0, 1)
    assert set(RC.select_configs(tmp_path, ["flat"])["flat"]) == {"config", "lr",
                                                                  "validation_mean_primary"}
