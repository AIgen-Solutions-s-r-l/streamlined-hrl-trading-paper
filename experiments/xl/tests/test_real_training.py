"""Real-data training infrastructure (docs/hrl-search.md, section 8.3, items 1, 2, 3 and 9).

Skipped without the real panel. NOT A RESULT: nothing here computes a return or compares arms.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_real import data as D
from envs_real import dev_copy as DC
from m1 import eltra as E
from m1.nets import gaussian_logp
from xl import arms as A
from xl.config import SCALES, WARMUP, run_cfg
from xl.market import Need

PANEL = D.data_dir() / "panel" / "dense" / "meta.json"
pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="real panel not built")
CUT = D.dev_end_hour()
# Pairs listed since 2019 (a subset keeps the look-ahead tests' copies small)
SUBSET = ["ADAUSDT", "BNBUSDT", "BTCUSDT", "EOSUSDT", "ETHUSDT", "LINKUSDT", "LTCUSDT",
          "TRXUSDT", "XLMUSDT", "XRPUSDT"]


def R():
    from xl import real  # noqa: PLC0415
    return real


@pytest.fixture(scope="module")
def src():
    return R().build_source(log=lambda *_: None)


@pytest.fixture(scope="module")
def real_copy(tmp_path_factory):
    env = os.environ.get("HRL_DEV_COPY")
    if env:
        DC.verify_copy(Path(env))
        return Path(env)
    out = tmp_path_factory.mktemp("realcopy") / "dev"
    DC.write_copy(out, log=lambda *_: None)
    return out


def tree_bytes_equal(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(la, lb))


# ------------------------------------------------------------------------------------------------
# Item 9: the replay's inputs from the copy equal those of the cut loader
# ------------------------------------------------------------------------------------------------
def test_replay_source_from_copy_is_byte_identical(src, real_copy):
    s, info = src
    t, info2 = R().build_source(ddir=real_copy, log=lambda *_: None)
    assert info.pop("dev_source") == "full_panel_cut" and info2.pop("dev_source") == "dev_copy"
    assert info == info2 and info["hours"] == CUT
    assert tree_bytes_equal(s, t)
    assert s.data.mark5.shape[0] == 12 * CUT and s.raw.shape[0] == CUT
    assert R().dev_n_hours() == CUT and R().protected_hour() == CUT
    with pytest.raises(PermissionError):
        R().build_source(end_hour=CUT + 1, log=lambda *_: None)


# ------------------------------------------------------------------------------------------------
# Item 1: training episodes
# ------------------------------------------------------------------------------------------------
def test_training_starts_stay_in_their_block_with_constant_slots(src):
    from xl import real_sampler as S  # noqa: PLC0415
    s, _ = src
    sl = np.asarray(s.slots)
    splits = json.loads(D.SPLITS.read_text())
    H = 168
    for block, fold in (("train", 0), ("train", 8), ("validation", 3), ("validation", 8),
                        ("confirm_fit", None)):
        st = S.train_starts(s, H, block, fold)
        assert st.size > 100
        a, b = S.block_bounds(block, fold)
        first = D.T0_MS + (st.astype(np.int64) + 1) * D.HOUR_MS
        last = D.T0_MS + (st.astype(np.int64) + H + 1) * D.HOUR_MS
        assert (first >= a).all() and (last <= b).all() and (st >= WARMUP).all()
        for h0 in st[:: max(1, st.size // 300)]:
            assert (sl[h0: h0 + H] == sl[h0]).all()
        if fold is not None:  # never in the fold's own test block, nor in its embargo
            ta, _ = D.segment_bounds("test", fold)
            assert (last <= ta).all()
            if block == "train":
                va, _ = D.segment_bounds("validation", fold)
                assert (last <= va - 30 * 86_400_000 + 86_400_000).all()  # embargo of 29-30 days
    assert S.confirm_fit_range() == ("2019-01-01", "2026-06-01")
    st = S.train_starts(s, H, "confirm_fit")
    assert (D.T0_MS + (st.astype(np.int64) + H + 1) * D.HOUR_MS <= D._ms("2026-06-01")).all()
    st = S.train_starts(s, H, "train", 8, midnight=True)
    assert st.size > 0 and ((st + 1) % 24 == 0).all()
    # month starts are excluded: no admissible episode spans one (rank changes there)
    m_start = (D._ms("2024-03-01") - D.T0_MS) // D.HOUR_MS - 1  # the hour whose close is 03-01
    st8 = S.train_starts(s, H, "train", 8)
    assert not ((st8 < m_start) & (st8 + H > m_start)).any()
    assert splits["embargo_days"] == 30


def test_training_starts_are_refused_outside_their_rules(src):
    from xl import real_sampler as S  # noqa: PLC0415
    s, _ = src
    H = 48
    sl = np.asarray(s.slots)
    with pytest.raises(PermissionError):
        S.block_bounds("test", 3)
    with pytest.raises(PermissionError):
        S.train_starts(s, H, "test", 3)
    ok = S.train_starts(s, H, "train", 5)
    R().make_market(ok[:4], s, H, Need(), block="train", fold=5)
    test_start = R().eval_starts(H, folds=[5], max_per_fold=1)[0][1]
    with pytest.raises(PermissionError):  # a test-block episode is not a training episode
        R().make_market([test_start], s, H, Need(), block="train", fold=5)
    with pytest.raises(PermissionError):  # a training episode is not an evaluation episode
        R().make_market(ok[:1], s, H, Need())
    va = S.train_starts(s, H, "validation", 5)
    with pytest.raises(PermissionError):  # fold 5's validation is not inside fold 5's train
        R().make_market(va[:1], s, H, Need(), block="train", fold=5)
    a, b = S.block_hours("train", 5)
    cross = next(h for h in range(a + WARMUP, b - H) if (sl[h: h + H] != sl[h]).any())
    with pytest.raises(PermissionError):  # a slot changes asset inside the episode
        R().make_market([cross], s, H, Need(), block="train", fold=5)
    with pytest.raises(PermissionError):
        R().make_market([CUT - H - 2], s, H, Need(), block="confirm_fit")
    d1 = S.draw_starts(jax.random.PRNGKey(3), ok, 64)
    d2 = S.draw_starts(jax.random.PRNGKey(3), ok, 64)
    assert (d1 == d2).all() and np.isin(d1, ok).all()


# ------------------------------------------------------------------------------------------------
# Item 2: PPO through the replay
# ------------------------------------------------------------------------------------------------
def _rollout(src, spec, execution, starts, block, fold, seed=0, norm=None, skb_table=None,
             skb_dim=A.SKB_DIM):
    from xl import real_train as RT  # noqa: PLC0415
    s, _ = src
    rc = run_cfg(SCALES["smoke"], "m", execution, n_envs=len(starts), horizon=48)
    be = R().RealBackend(rc, s)
    if norm is None:
        from m1.market import Normalizer  # noqa: PLC0415
        norm = Normalizer(jnp.zeros(50), jnp.ones(50))
    ep = R().make_market(np.asarray(starts), s, rc.horizon, RT.need_of(spec), norm=norm,
                         block=block, fold=fold, skb_table=skb_table)
    p = A.init_params(jax.random.PRNGKey(seed), spec, rc, be.n, skb_dim=skb_dim)
    p = {k: dict(v, log_std=v["log_std"] + 0.5) for k, v in p.items()}
    pe = RT.env_params(be)
    tr, hi = jax.jit(jax.vmap(lambda e, k: A.rollout(p, e, k, spec, be, pe)))(
        ep, jax.random.split(jax.random.PRNGKey(seed + 1), len(starts)))
    return rc, p, tr, hi


def _reeval_gap(rc, p, tr, level):
    t = A._flatten_eoa(tr["eoa"]) if level == "eoa" else tr[level]
    mean, log_std, v = jax.jit(A._apply_seq(level, rc))(p[level], t.obs)
    m = np.asarray(t.vmask) > 0
    dv = np.abs(np.asarray(v) - np.asarray(t.value))[m]
    dl = np.abs(np.asarray(gaussian_logp(mean, log_std, t.act)) - np.asarray(t.logp))[m]
    return dv, dl, int(m.sum())


@pytest.mark.parametrize("execution", [False, True])
def test_ppo_reevaluation_reproduces_the_replay_rollout(src, execution):
    """On training episodes (constant slots) PPO's re-evaluation of every level reproduces the
    rollout's values and log-probabilities, hourly and at 5 minutes."""
    from xl import real_sampler as S  # noqa: PLC0415
    s, _ = src
    st = S.draw_starts(jax.random.PRNGKey(0), S.train_starts(s, 48, "train", 7), 3)
    spec = A.ARMS["hrl2_no_eltra"]
    rc, p, tr, hi = _rollout(src, spec, execution, st, "train", 7)
    for lv in ("spa", "eoa"):
        dv, dl, n = _reeval_gap(rc, p, tr, lv)
        assert n > 0
        assert dv.max() < 1e-3 and dl.max() < 1e-2, (lv, dv.max(), dl.max())
    assert float(np.asarray(hi.bad).max()) == 0.0
    if not execution:
        spec = A.ARMS["flat"]
        rc, p, tr, _ = _rollout(src, spec, False, st, "train", 7)
        dv, dl, n = _reeval_gap(rc, p, tr, "flat")
        assert n > 0 and dv.max() < 1e-3 and dl.max() < 1e-2


def test_ppo_reevaluation_breaks_when_a_slot_changes_asset(src):
    """Why training episodes are cut at slot changes: across a month start the rollout's
    per-asset hidden state and PPO's per-slot re-evaluation disagree."""
    s, _ = src
    sl = np.asarray(s.slots)
    starts = [h for _, h in R().eval_starts(48) if (sl[h + 1: h + 48] != sl[h]).any()][:3]
    rc, p, tr, _ = _rollout(src, A.ARMS["hrl2_no_eltra"], False, starts, "test", None)
    dv, dl, n = _reeval_gap(rc, p, tr, "eoa")
    assert n > 0 and dv.max() > 1e-2


def test_fit_runs_through_the_replay_and_refuses_confirmation_seeds(src):
    from xl import real_sampler as S  # noqa: PLC0415
    from xl import real_train as RT  # noqa: PLC0415
    from m1.market import Normalizer  # noqa: PLC0415
    s, _ = src
    rc = run_cfg(SCALES["smoke"], "m", False, n_envs=4, horizon=48)
    be = R().RealBackend(rc, s)
    st = S.train_starts(s, 48, "validation", 6)
    norm = Normalizer(jnp.zeros(50), jnp.ones(50))
    out = RT.fit(A.ARMS["hrl2_no_eltra"], be, st, "validation", 6, 0, 3e-4, 2, norm=norm,
                 log=lambda *_: None)
    assert out["params_finite"] and out["bad_rollouts"] == 0 and len(out["stats"]) == 2
    assert "episode_return" not in json.dumps(str(out["stats"]))
    with pytest.raises(PermissionError):
        RT.fit(A.ARMS["flat"], be, st, "validation", 6, 1_000_000, 3e-4, 1, norm=norm)
    with pytest.raises(ValueError):  # an ELTRA arm needs the cached outputs
        RT.fit(A.ARMS["hrl2"], be, st, "validation", 6, 0, 3e-4, 1)


# ------------------------------------------------------------------------------------------------
# Item 3: inputs fitted per fold, with no look-ahead
# ------------------------------------------------------------------------------------------------
def _train_end_hour(fold: int) -> int:
    from xl import real_sampler as S  # noqa: PLC0415
    _, b = S.block_bounds("train", fold)
    return (b - D.T0_MS) // D.HOUR_MS


def _perturb(copy: Path, from_hour: int, seed: int = 0) -> None:
    """Every float value of the copy from `from_hour` on (12 x for five-minute arrays) is
    multiplied by lognormal noise, and the regime class is redrawn; listing episodes and ranks
    are kept (the slots after the training end may then be compared)."""
    rng = np.random.default_rng(seed)
    dense = copy / "panel" / "dense"
    meta = json.loads((dense / "meta.json").read_text())
    for p in dense.glob("*.npy"):
        if p.stem == "h_episode":
            continue
        a = np.load(p, mmap_mode="r+")
        r = from_hour * (12 if p.stem.startswith("m5_") else 1)
        x = np.asarray(a[r:])
        noise = np.exp(rng.normal(0, 0.3, x.shape)).astype(x.dtype)
        if p.stem == "h_features":
            keep = [meta["features"].index("pit_rank")]
            noise[..., keep] = 1.0
            reg = meta["features"].index("regime")
            y = x * noise
            y[..., reg] = np.where(np.isfinite(x[..., reg]), rng.integers(0, 6, x[..., reg].shape), x[..., reg])
        else:
            y = x * noise
        a[r:] = y
        a.flush()
        del a
    # the copy's manifest no longer matches: it is a test panel, not a copy for pods
    (copy / DC.MANIFEST).unlink()


@pytest.fixture(scope="module")
def lookahead_panels(tmp_path_factory):
    """Fold 0: a clean subset copy, the same with every value after the training end perturbed,
    and the same truncated at the training end."""
    b = _train_end_hour(0)
    clean = tmp_path_factory.mktemp("la") / "clean"
    DC.write_copy(clean, symbols=SUBSET, log=lambda *_: None)
    pert = tmp_path_factory.mktemp("la") / "pert"
    DC.write_copy(pert, symbols=SUBSET, log=lambda *_: None)
    _perturb(pert, b)
    trunc = tmp_path_factory.mktemp("la") / "trunc"
    DC.write_copy(trunc, symbols=SUBSET, end_hour=b, log=lambda *_: None)
    srcs = {k: R().build_source(ddir=d, log=lambda *_: None)[0]
            for k, d in (("clean", clean), ("pert", pert), ("trunc", trunc))}
    return dict(dirs=dict(clean=clean, pert=pert, trunc=trunc), src=srcs, b=b)


def test_perturbation_reaches_the_source(lookahead_panels):
    s, b = lookahead_panels["src"], lookahead_panels["b"]
    assert s["trunc"].raw.shape[0] == b
    late = slice(b + 24 * 40, b + 24 * 60)
    assert not np.array_equal(np.asarray(s["clean"].raw[late]), np.asarray(s["pert"].raw[late]))


def test_normalizer_has_no_look_ahead(lookahead_panels):
    from xl import real_inputs as I  # noqa: PLC0415
    s = lookahead_panels["src"]
    n = {k: I.fit_normalizer_fold(v, 0) for k, v in s.items()}
    assert tree_bytes_equal(n["clean"], n["pert"]) and tree_bytes_equal(n["clean"], n["trunc"])
    h, _ = I.normalizer_rows(s["clean"], 0)
    assert h.size > 1000 and h.max() < lookahead_panels["b"]
    with pytest.raises(PermissionError):
        I.fit_normalizer_fold(s["clean"], 0, "validation")


def _small_ecfg():
    from xl import real_inputs as I  # noqa: PLC0415
    return I.real_eltra_cfg(16, 24, steps=30, conf_steps=10, batch=32)


def test_eltra_has_no_look_ahead_and_six_classes(lookahead_panels):
    from xl import real_inputs as I  # noqa: PLC0415
    d = lookahead_panels["dirs"]
    ecfg = _small_ecfg()
    out = {k: I.train_eltra_fold(0, ecfg, jax.random.PRNGKey(5), n_train=16, n_calib=8,
                                 horizon=168, ddir=v, log=lambda *_: None) for k, v in d.items()}
    assert tree_bytes_equal(out["clean"][0], out["pert"][0])
    assert tree_bytes_equal(out["clean"][0], out["trunc"][0])
    assert out["clean"][1] == out["pert"][1] == out["trunc"][1]
    st, info = out["clean"]
    assert I.skb_dim(ecfg) == 9 and np.asarray(st.params["head"]["b"]).shape[0] == 9
    assert sum(info["class_counts"]) > 0 and len(info["class_counts"]) == 6
    with pytest.raises(ValueError):
        I.train_eltra_fold(0, dataclasses.replace(ecfg, n_regimes=5), jax.random.PRNGKey(5),
                           ddir=d["clean"], log=lambda *_: None)


def _eltra_state(ecfg, seed=0):
    return E.EltraState(E.init_params(jax.random.PRNGKey(seed), ecfg), jnp.zeros(50),
                        jnp.ones(50), jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))


def test_eltra_cache_has_no_look_ahead_and_is_keyed_by_every_input(lookahead_panels, tmp_path):
    from xl import real_inputs as I  # noqa: PLC0415
    s, b = lookahead_panels["src"], lookahead_panels["b"]
    ecfg = _small_ecfg()
    st = _eltra_state(ecfg)
    hours = (b - 24 * 30, b + 24 * 30)
    tc, kc = I.skb_table(s["clean"], st, ecfg, tmp_path, hours, log=lambda *_: None)
    tp, kp = I.skb_table(s["pert"], st, ecfg, tmp_path, hours, log=lambda *_: None)
    tt, kt = I.skb_table(s["trunc"], st, ecfg, tmp_path, (hours[0], b), log=lambda *_: None)
    tc, tp, tt = np.asarray(tc), np.asarray(tp), np.asarray(tt)
    assert np.abs(tc[hours[0]:b]).sum() > 0
    assert tc[:b].tobytes() == tp[:b].tobytes()
    assert tc[:b].tobytes() == tt[:b].tobytes()
    assert not np.array_equal(tc[b:hours[1]], tp[b:hours[1]])
    assert len({kc, kp, kt}) == 3
    # a hit returns the stored table; any input changes the key
    again, k2 = I.skb_table(s["clean"], st, ecfg, tmp_path, hours, log=lambda *_: None)
    assert k2 == kc and np.asarray(again).tobytes() == tc.tobytes()
    dig = I.source_digest(s["clean"])
    keys = {kc,
            I.skb_key(dig, _eltra_state(ecfg, 1), ecfg, hours),
            I.skb_key(dig, st._replace(conf_sd=jnp.float32(2.0)), ecfg, hours),
            I.skb_key(dig, st._replace(feat_mu=st.feat_sd, feat_sd=st.feat_mu), ecfg, hours),
            I.skb_key(dig, st, dataclasses.replace(ecfg, window=12), hours),
            I.skb_key(dig, st, ecfg, (hours[0], hours[1] + 1)),
            I.skb_key(I.source_digest(s["clean"]._replace(slots=s["clean"].slots.at[b, 0].set(-1))),
                      st, ecfg, hours)}
    assert len(keys) == 7


def test_eltra_cache_equals_the_in_place_pass(src):
    """make_market with the cached table gives the in-place pass's ELTRA outputs (six classes),
    and an ELTRA arm trains through the replay with them."""
    from xl import real_inputs as I  # noqa: PLC0415
    from xl import real_sampler as S  # noqa: PLC0415
    from xl import real_train as RT  # noqa: PLC0415
    s, _ = src
    ecfg = _small_ecfg()
    st = _eltra_state(ecfg)
    starts = S.draw_starts(jax.random.PRNGKey(1), S.train_starts(s, 48, "train", 4), 3)
    hours = (int(starts.min()), int(starts.max()) + 48)
    tab, _ = I.skb_table(s, st, ecfg, None, hours, log=lambda *_: None)
    a = R().make_market(starts, s, 48, Need(skb=True), st, ecfg, block="train", fold=4)
    b = R().make_market(starts, s, 48, Need(skb=True), block="train", fold=4, skb_table=tab)
    assert a.skb.shape[-1] == 9
    np.testing.assert_allclose(np.asarray(a.skb), np.asarray(b.skb), rtol=1e-5, atol=1e-6)
    spec = A.ARMS["hrl2"]
    rc, p, tr, hi = _rollout(src, spec, True, starts, "train", 4, skb_table=tab, skb_dim=9)
    for lv in ("spa", "eoa"):
        dv, dl, n = _reeval_gap(rc, p, tr, lv)
        assert n > 0 and dv.max() < 1e-3 and dl.max() < 1e-2
    rc = run_cfg(SCALES["smoke"], "m", False, n_envs=4, horizon=48)
    out = RT.fit(spec, R().RealBackend(rc, s), starts, "train", 4, 0, 3e-4, 2, skb_table=tab,
                 skb_dim=9, log=lambda *_: None)
    assert out["params_finite"] and out["n_params"]["eoa"] > 0
