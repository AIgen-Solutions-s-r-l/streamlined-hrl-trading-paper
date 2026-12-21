"""Real-data training infrastructure on the real panel (docs/hrl-search.md, section 8.3, items 1,
2, 3 and 9). Skipped without the panel; tests/test_real_synthetic.py always runs.

NOT A RESULT: nothing here computes a return or compares arms.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs_real import data as D
from envs_real import dev_copy as DC
from m1 import eltra as E
from m1.features import FEATURE_LOOKBACK, compute_features
from m1.market import Normalizer
from m1.nets import gaussian_logp
from xl import arms as A
from xl.config import SCALES, T_MAX, WARMUP, run_cfg
from xl.market import Need

PANEL = D.data_dir() / "panel" / "dense" / "meta.json"
pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="real panel not built")
CUT = D.dev_end_hour()
# Monthly members listed since 2019 (a subset keeps the look-ahead tests' copies small)
SUBSET = ["ADAUSDT", "BNBUSDT", "BTCUSDT", "EOSUSDT", "ETHUSDT", "LINKUSDT", "LTCUSDT",
          "TRXUSDT", "XLMUSDT", "XRPUSDT"]
QUIET = dict(log=lambda *_: None)


def R():
    from xl import real  # noqa: PLC0415
    return real


def S():
    from xl import real_sampler  # noqa: PLC0415
    return real_sampler


def I():  # noqa: E743
    from xl import real_inputs  # noqa: PLC0415
    return real_inputs


def RT():
    from xl import real_train  # noqa: PLC0415
    return real_train


def rows_end(block, fold):
    return S().block_rows(block, fold)[1]


@pytest.fixture(scope="module")
def src():
    return R().build_source(**QUIET)


@pytest.fixture(scope="module")
def src0():
    """Fold 0's train block: the source ends at the block's end."""
    return R().build_source(end_hour=rows_end("train", 0), **QUIET)[0]


@pytest.fixture(scope="module")
def src0v():
    return R().build_source(end_hour=rows_end("validation", 0), **QUIET)[0]


@pytest.fixture(scope="module")
def real_copy(tmp_path_factory):
    env = os.environ.get("HRL_DEV_COPY")
    if env:
        DC.verify_copy(Path(env))
        return Path(env)
    out = tmp_path_factory.mktemp("realcopy") / "dev"
    DC.write_copy(out, **QUIET)
    return out


def tree_bytes_equal(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(la, lb))


# ------------------------------------------------------------------------------------------------
# Item 9: the replay's inputs from the copy equal those of the cut loader
# ------------------------------------------------------------------------------------------------
def test_replay_source_from_copy_is_byte_identical(src, src0, real_copy):
    s, info = src
    t, info2 = R().build_source(ddir=real_copy, **QUIET)
    assert info.pop("dev_source") == "full_panel_cut" and info2.pop("dev_source") == "dev_copy"
    assert info == info2 and info["hours"] == CUT
    assert tree_bytes_equal(s, t)
    assert s.data.mark5.shape[0] == 12 * CUT and s.raw.shape[0] == CUT
    assert R().dev_n_hours() == CUT and R().protected_hour() == CUT
    t0 = R().build_source(ddir=real_copy, end_hour=rows_end("train", 0), **QUIET)[0]
    assert tree_bytes_equal(src0, t0)  # a bounded load, too
    with pytest.raises(PermissionError):
        R().build_source(end_hour=CUT + 1, **QUIET)


# ------------------------------------------------------------------------------------------------
# Item 1: training episodes
# ------------------------------------------------------------------------------------------------
def test_embargoes_are_thirty_days():
    splits = json.loads(D.SPLITS.read_text())
    day = 86_400_000
    for f in splits["folds"]:
        assert D._ms(f["validation"][0]) - D._ms(f["train"][1]) >= 30 * day
        assert D._ms(f["test"][0]) - D._ms(f["validation"][1]) >= 30 * day
    assert S().confirm_fit_range() == ("2019-01-01", "2026-06-01")


def test_training_starts_stay_in_their_block_with_constant_slots(src0, src0v):
    H = 168
    for s, block in ((src0, "train"), (src0v, "validation")):
        sl = np.asarray(s.slots)
        st = S().train_starts(s, H, block, 0)
        assert st.size > 100
        a, b = S().block_bounds(block, 0)
        first = D.T0_MS + (st.astype(np.int64) + 1) * D.HOUR_MS
        last = D.T0_MS + (st.astype(np.int64) + H + 1) * D.HOUR_MS
        assert (first >= a).all() and (last <= b).all() and (st >= WARMUP).all()
        for h0 in st[:: max(1, st.size // 300)]:
            assert (sl[h0: h0 + H] == sl[h0]).all()
        assert (last <= D.segment_bounds("test", 0)[0]).all()
    m_start = (D._ms("2020-03-01") - D.T0_MS) // D.HOUR_MS - 1  # the hour whose close is 03-01
    st = S().train_starts(src0, H, "train", 0)
    assert not ((st < m_start) & (st + H > m_start)).any()
    with pytest.raises(PermissionError):  # the source must end at the block's end
        S().train_starts(src0v, H, "train", 0)


def test_confirm_fit_and_midnight_arithmetic():
    """On a source with constant slots (no slot change), the confirmation fit's starts are every
    hour whose episode lies in [2019-01-01, 2026-06-01); with `midnight`, those at 00:00 UTC."""
    T = rows_end("confirm_fit", None)
    s = SimpleNamespace(slots=np.zeros((T, 2), np.int32),
                        data=SimpleNamespace(feat=np.zeros((T, 1, 1))))
    H = 168
    st = S().train_starts(s, H, "confirm_fit")
    a = (D._ms("2019-01-01") - D.T0_MS) // D.HOUR_MS
    assert st[0] == a - 1 and st[-1] == T - H - 1 and st.size == T - H - a + 1
    mid = S().train_starts(s, H, "confirm_fit", midnight=True)
    assert ((mid + 1) % 24 == 0).all() and mid.size == len(range(a - 1, T - H, 24))
    with pytest.raises(PermissionError):
        S().validate_train_starts([T - H], s, H, "confirm_fit")


def test_training_starts_are_refused_outside_their_rules(src, src0):
    H = 48
    sl = np.asarray(src0.slots)
    with pytest.raises(PermissionError):
        S().block_bounds("test", 3)
    with pytest.raises(PermissionError):
        S().train_starts(src0, H, "test", 0)
    ok = S().train_starts(src0, H, "train", 0)
    R().make_market(ok[:4], src0, H, Need(), block="train", fold=0)
    with pytest.raises(PermissionError):  # a training episode is not an evaluation episode
        R().make_market(ok[:1], src0, H, Need())
    a, b = S().block_hours("train", 0)
    cross = next(h for h in range(a + WARMUP, b - H) if (sl[h: h + H] != sl[h]).any())
    with pytest.raises(PermissionError):  # a slot changes asset inside the episode
        R().make_market([cross], src0, H, Need(), block="train", fold=0)
    with pytest.raises(ValueError):
        R().make_market([float(ok[0])], src0, H, Need(), block="train", fold=0)
    # evaluation: the requested fold's test block only, on a source ending at its end
    t0 = R().eval_starts(H, folds=[0], max_per_fold=1)[0][1]
    with pytest.raises(PermissionError):
        R().make_market([t0], src[0], H, Need(), block="test", fold=8)
    with pytest.raises(PermissionError):  # the full source ends after fold 0's test block
        R().make_market([t0], src[0], H, Need(), block="test", fold=0)
    d1 = S().draw_starts(jax.random.PRNGKey(3), ok, 64)
    d2 = S().draw_starts(jax.random.PRNGKey(3), ok, 64)
    assert (d1 == d2).all() and np.isin(d1, ok).all()


# ------------------------------------------------------------------------------------------------
# Item 2: PPO through the replay
# ------------------------------------------------------------------------------------------------
def _rollout(s, spec, execution, starts, block, fold, seed=0, norm=None, skb_table=None,
             skb_dim=A.SKB_DIM):
    rc = run_cfg(SCALES["smoke"], "m", execution, n_envs=len(starts), horizon=48)
    be = R().RealBackend(rc, s)
    norm = Normalizer(jnp.zeros(50), jnp.ones(50)) if norm is None else norm
    ep = R().make_market(np.asarray(starts), s, rc.horizon, RT().need_of(spec), norm=norm,
                         block=block, fold=fold, skb_table=skb_table)
    p = A.init_params(jax.random.PRNGKey(seed), spec, rc, be.n, skb_dim=skb_dim)
    p = {k: dict(v, log_std=v["log_std"] + 0.5) for k, v in p.items()}
    pe = RT().env_params(be)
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
def test_ppo_reevaluation_reproduces_the_replay_rollout(src0, execution):
    """On training episodes (constant slots) PPO's re-evaluation of every level reproduces the
    rollout's values and log-probabilities, hourly and at 5 minutes."""
    st = S().draw_starts(jax.random.PRNGKey(0), S().train_starts(src0, 48, "train", 0), 3)
    spec = A.ARMS["hrl2_no_eltra"]
    rc, p, tr, hi = _rollout(src0, spec, execution, st, "train", 0)
    for lv in ("spa", "eoa"):
        dv, dl, n = _reeval_gap(rc, p, tr, lv)
        assert n > 0
        assert dv.max() < 1e-3 and dl.max() < 1e-2, (lv, dv.max(), dl.max())
    assert float(np.asarray(hi.bad).max()) == 0.0
    if not execution:
        rc, p, tr, _ = _rollout(src0, A.ARMS["flat"], False, st, "train", 0)
        dv, dl, n = _reeval_gap(rc, p, tr, "flat")
        assert n > 0 and dv.max() < 1e-3 and dl.max() < 1e-2


def test_ppo_reevaluation_breaks_when_a_slot_changes_asset(src):
    """Why training episodes are cut at slot changes: across a month start the rollout's
    per-asset hidden state and PPO's per-slot re-evaluation disagree."""
    s, _ = src
    sl = np.asarray(s.slots)
    starts = [h for _, h in R().eval_starts(48) if (sl[h + 1: h + 48] != sl[h]).any()][:3]
    rc, p, tr, _ = _rollout(s, A.ARMS["hrl2_no_eltra"], False, starts, "test", None)
    dv, dl, n = _reeval_gap(rc, p, tr, "eoa")
    assert n > 0 and dv.max() > 1e-2


def test_fit_runs_and_refuses_test_blocks_other_folds_and_confirmation_seeds(src0, src0v):
    rc = run_cfg(SCALES["smoke"], "m", False, n_envs=4, horizon=48)
    be = R().RealBackend(rc, src0v)
    st = S().train_starts(src0v, 48, "validation", 0)
    norm = I().fit_normalizer(src0, 0)
    spec = A.ARMS["hrl2_no_eltra"]
    out = RT().fit(spec, be, st, "validation", 0, 0, 3e-4, 2, norm=norm, **QUIET)
    assert out["params_finite"] and out["bad_rollouts"] == 0 and len(out["stats"]) == 2
    assert "episode_return" not in str(out["stats"])
    with pytest.raises(PermissionError):  # confirmation seed
        RT().fit(spec, be, st, "validation", 0, 1_000_000, 3e-4, 1, norm=norm)
    test_st = np.asarray([h for _, h in R().eval_starts(48, folds=[0], max_per_fold=2)])
    for blk in ("test", "evaluation"):
        with pytest.raises(PermissionError):  # a test block is evaluation only
            RT().fit(spec, be, test_st, blk, 0, 0, 3e-4, 1, norm=norm)
    with pytest.raises(PermissionError):  # starts outside the block
        RT().fit(spec, be, test_st, "validation", 0, 0, 3e-4, 1, norm=norm)
    with pytest.raises(PermissionError):  # a normaliser of another fold
        RT().fit(spec, be, st, "validation", 0, 0, 3e-4, 1, norm=norm._replace(fold=1))
    with pytest.raises(ValueError):  # a plain normaliser: no provenance
        RT().fit(spec, be, st, "validation", 0, 0, 3e-4, 1, norm=Normalizer(norm.mu, norm.sd))
    with pytest.raises(ValueError):  # an ELTRA arm needs the cached outputs
        RT().fit(A.ARMS["hrl2"], be, st, "validation", 0, 0, 3e-4, 1)
    with pytest.raises(PermissionError):  # the normaliser needs a source ending at its block
        I().fit_normalizer(src0v, 0)
    # the update itself refuses a batch of another block (a test-block batch built for
    # evaluation), and cannot be made for a test block
    upd = RT().make_update(spec, be, "validation", 0)
    params, opt = jax.jit(A.make_init(spec, rc, be.n))(jax.random.PRNGKey(0), jnp.float32(3e-4))
    ep = R().make_market(st[:4], src0v, 48, Need(feats=True), norm=norm, block="validation", fold=0)
    upd(params, opt, ep, jax.random.PRNGKey(0), 0, jnp.float32(3e-4))
    src0t = R().build_source(end_hour=(D.segment_bounds("test", 0)[1] - D.T0_MS) // D.HOUR_MS,
                             **QUIET)[0]
    ep_test = R().make_market(test_st[:4], src0t, 48, Need(feats=True), norm=norm, block="test",
                              fold=0)
    with pytest.raises(PermissionError):
        upd(params, opt, ep_test, jax.random.PRNGKey(0), 0, jnp.float32(3e-4))
    with pytest.raises(PermissionError):
        RT().make_update(spec, be, "test", 0)


# ------------------------------------------------------------------------------------------------
# Item 3: inputs fitted per fold, with no look-ahead
# ------------------------------------------------------------------------------------------------
def _perturb(copy: Path, from_hour: int, seed: int = 0) -> None:
    """From `from_hour` on (12 x for five-minute arrays): every float value multiplied by
    lognormal noise, the regime class redrawn, the monthly ranks shuffled across pairs, and some
    listing episodes ended or renumbered."""
    rng = np.random.default_rng(seed)
    dense = copy / "panel" / "dense"
    meta = json.loads((dense / "meta.json").read_text())
    for p in dense.glob("*.npy"):
        a = np.load(p, mmap_mode="r+")
        r = from_hour * (12 if p.stem.startswith("m5_") else 1)
        x = np.asarray(a[r:])
        if p.stem == "h_episode":
            y = np.where(rng.random(x.shape) < 0.3, -1, x + 1).astype(x.dtype)
        else:
            y = x * np.exp(rng.normal(0, 0.3, x.shape)).astype(x.dtype)
            if p.stem == "h_features":
                pit = meta["features"].index("pit_rank")
                reg = meta["features"].index("regime")
                y[..., pit] = np.stack([rng.permutation(x[t, :, pit]) for t in range(x.shape[0])])
                y[..., reg] = np.where(np.isfinite(x[..., reg]),
                                       rng.integers(0, 6, x[..., reg].shape), x[..., reg])
        a[r:] = y
        a.flush()
        del a
    (copy / DC.MANIFEST).unlink()  # a test panel now, not a copy for pods


def _small_ecfg():
    return I().real_eltra_cfg(16, 24, steps=30, conf_steps=10, batch=32)


@pytest.fixture(scope="module")
def lookahead(tmp_path_factory):
    """Fold 0, ten pairs: a clean copy, the same with everything after the training end
    perturbed (prices, volumes, features, ranks, listing episodes), and the same truncated
    there; sources bounded at the training end and unbounded ones; the fold's ELTRA trained on
    each copy."""
    b = rows_end("train", 0)
    dirs = {}
    for k in ("clean", "pert", "trunc"):
        d = tmp_path_factory.mktemp("la") / k
        DC.write_copy(d, symbols=SUBSET, end_hour=b if k == "trunc" else None, **QUIET)
        dirs[k] = d
    _perturb(dirs["pert"], b)
    bounded = {k: R().build_source(ddir=d, end_hour=b, **QUIET)[0] for k, d in dirs.items()}
    full = {k: R().build_source(ddir=dirs[k], **QUIET)[0] for k in ("clean", "pert")}
    ecfg = _small_ecfg()
    eltra = {k: I().train_eltra_fold(0, ecfg, jax.random.PRNGKey(5), 16, 8, 168, d, **QUIET)
             for k, d in dirs.items()}
    return dict(dirs=dirs, bounded=bounded, full=full, eltra=eltra, b=b)


def test_sources_have_no_look_ahead(lookahead):
    """Sources bounded at the training end are byte-identical whatever happens after it.
    Unbounded ones agree on every row before it (raw features where both computed them); the
    perturbation does reach their later rows."""
    bo, full, b = lookahead["bounded"], lookahead["full"], lookahead["b"]
    assert tree_bytes_equal(bo["clean"], bo["pert"]) and tree_bytes_equal(bo["clean"], bo["trunc"])
    c, p = full["clean"], full["pert"]
    both = np.asarray(c.has_raw)[:b] & np.asarray(p.has_raw)[:b]
    assert both.sum() > 1000
    assert np.asarray(c.raw)[:b][both].tobytes() == np.asarray(p.raw)[:b][both].tobytes()
    for f in ("slots", "tradable", "close", "volume", "ret", "rules"):
        assert np.asarray(getattr(c, f))[:b].tobytes() == np.asarray(getattr(p, f))[:b].tobytes(), f
    late = slice(b + 24 * 40, b + 24 * 60)
    assert not np.array_equal(np.asarray(c.close[late]), np.asarray(p.close[late]))


def test_normalizer_has_no_look_ahead(lookahead):
    bo = lookahead["bounded"]
    n = {k: I().fit_normalizer(v, 0) for k, v in bo.items()}
    assert tree_bytes_equal(n["clean"][:2], n["pert"][:2])
    assert tree_bytes_equal(n["clean"][:2], n["trunc"][:2])
    h, _ = I().normalizer_rows(bo["clean"], 0)
    first, end = S().block_rows("train", 0)
    assert h.size > 1000 and h.min() >= first and h.max() < end  # bars inside the block
    with pytest.raises(PermissionError):
        I().fit_normalizer(bo["clean"], 0, "validation")
    with pytest.raises(PermissionError):  # an unbounded source
        I().fit_normalizer(lookahead["full"]["clean"], 0)


def test_eltra_has_no_look_ahead_six_classes_and_rows_inside_the_block(lookahead):
    el = lookahead["eltra"]
    assert tree_bytes_equal(el["clean"].state, el["pert"].state)
    assert tree_bytes_equal(el["clean"].state, el["trunc"].state)
    assert el["clean"].info == el["pert"].info == el["trunc"].info
    fe = el["clean"]
    assert I().skb_dim(fe.ecfg) == 9 and np.asarray(fe.state.params["head"]["b"]).shape[0] == 9
    assert sum(fe.info["class_counts"]) > 0 and len(fe.info["class_counts"]) == 6
    # every row ELTRA fits on lies inside the block (2018 is feature look-back only)
    msrc, _, _ = I().eltra_sources(0, fe.ecfg, 168, lookahead["dirs"]["clean"])
    first, end = S().block_rows("train", 0)
    tab = I().labelled_table(msrc, int(msrc.window_bars), fe.ecfg, first)
    p0 = tab[:, 1].astype(np.int64)
    assert tab.shape[0] > 0
    assert (p0 >= first).all() and (p0 + int(msrc.window_bars) <= end).all()
    with pytest.raises(ValueError):
        I().train_eltra_fold(0, dataclasses.replace(fe.ecfg, n_regimes=5), jax.random.PRNGKey(5),
                             ddir=lookahead["dirs"]["clean"], **QUIET)
    with pytest.raises(ValueError):
        I().eltra_sources(0, dataclasses.replace(fe.ecfg, window=T_MAX + 1), 168)


def test_bank_features_are_the_replays_rows(lookahead):
    """ELTRA's bank and the replay compute a row from the same 64 bars ending at it: a bank path
    (with its BANK_PAD earlier bars, which are then dropped) gives the series' rows, bit for bit,
    on every row, the first rows that m1.eltra fits statistics on included."""
    s = lookahead["bounded"]["clean"]
    c, p0, n, P = 2, 20000, 400, I().BANK_PAD
    assert P == R().FEATURE_WINDOW - 1 - FEATURE_LOOKBACK
    cols = [s.close.T, s.close.T * 1.001, s.close.T * 0.999, s.volume.T]
    path = [a[c: c + 1, p0 - P: p0 + n] for a in cols]
    mine = R().window_rows(compute_features, path, jnp.asarray(
        np.stack([P + np.arange(n), np.zeros(n)], 1).astype(np.int32)))
    ref = R().window_rows(compute_features, cols, jnp.asarray(
        np.stack([p0 + np.arange(n), np.full(n, c)], 1).astype(np.int32)))
    assert np.asarray(mine)[FEATURE_LOOKBACK:].tobytes() == np.asarray(ref)[FEATURE_LOOKBACK:].tobytes()


def test_eltra_cache_has_no_look_ahead_and_is_keyed_by_every_input(lookahead, tmp_path):
    bo, full, b = lookahead["bounded"], lookahead["full"], lookahead["b"]
    fe = lookahead["eltra"]["clean"]
    t = {k: I().skb_table(v, fe, tmp_path, **QUIET) for k, v in bo.items()}
    assert t["clean"].hours == (fe.ecfg.window - 1, b)
    v = {k: np.asarray(x.values) for k, x in t.items()}
    assert np.abs(v["clean"][WARMUP: b // 2]).sum() > 0  # early hours are computed too
    assert v["clean"].tobytes() == v["pert"].tobytes() == v["trunc"].tobytes()
    assert t["clean"].key == t["pert"].key == t["trunc"].key  # same inputs, same key
    # an unbounded source: hours before the end read only rows before it, so later values leave
    # the key and the outputs unchanged. Later membership (the perturbed panel shuffles ranks)
    # changes the column set and slots before the end, hence the key: why training uses
    # bounded sources
    tc = I().skb_table(full["clean"], fe, None, (0, b), **QUIET)
    later = full["clean"]._replace(raw=full["clean"].raw.at[b + 100:].multiply(1.5))
    tl = I().skb_table(later, fe, None, (0, b), **QUIET)
    assert tl.key == tc.key and np.asarray(tl.values).tobytes() == np.asarray(tc.values).tobytes()
    tp = I().skb_table(full["pert"], fe, None, (0, b), **QUIET)
    assert tp.key != tc.key
    hours = t["clean"].hours
    dig = I().rows_digest(bo["clean"], hours[1])
    st = fe.state
    swapped = st._replace(feat_mu=st.feat_sd, feat_sd=st.feat_mu)
    keys = {t["clean"].key,
            I().skb_key(dig, fe._replace(state=st._replace(conf_sd=jnp.float32(2.0))), hours),
            I().skb_key(dig, fe._replace(state=swapped), hours),
            I().skb_key(dig, fe._replace(ecfg=dataclasses.replace(fe.ecfg, window=12)), hours),
            I().skb_key(dig, fe._replace(fold=1), hours),
            I().skb_key(dig, fe, (hours[0], hours[1] - 1)),
            I().skb_key(I().rows_digest(bo["clean"]._replace(
                slots=bo["clean"].slots.at[b - 1, 0].set(-1)), hours[1]), fe, hours)}
    assert len(keys) == 7
    # a tampered cache file, a record relabelled to another identity, or a payload stored under
    # another key are refused; bad ranges and windows are refused
    key = t["clean"].key
    f, rec = tmp_path / f"skb-{key}.npy", tmp_path / f"skb-{key}.json"
    good_rec, good_arr = rec.read_text(), np.load(f)
    meta = json.loads(good_rec)
    meta["fold"] = 1
    rec.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="identity"):
        I().skb_table(bo["clean"], fe, tmp_path, **QUIET)
    rec.write_text(good_rec)
    other = I().skb_table(bo["clean"], fe, tmp_path, (WARMUP, b - 500), **QUIET)  # another key
    assert np.asarray(other.values).tobytes() != good_arr.tobytes()
    of = tmp_path / f"skb-{other.key}.npy"
    f.write_bytes(of.read_bytes())  # its payload under this key, with this key's record
    with pytest.raises(ValueError, match="content"):
        I().skb_table(bo["clean"], fe, tmp_path, **QUIET)
    arr = good_arr.copy()
    arr[WARMUP + 5, 0, 0] += 1.0
    np.save(f, arr)
    with pytest.raises(ValueError):
        I().skb_table(bo["clean"], fe, tmp_path, **QUIET)
    for bad in ((0, -1), (-5, 10), (10, b + 1), (10, 10)):
        with pytest.raises(ValueError):
            I().skb_table(bo["clean"], fe, None, bad, **QUIET)
    with pytest.raises(ValueError):
        I().skb_table(bo["clean"], fe._replace(ecfg=dataclasses.replace(fe.ecfg, window=T_MAX + 1)),
                      None, **QUIET)
    # a table is used only with its own source, fold and hours
    st0 = S().train_starts(bo["clean"], 48, "train", 0)[:2]
    with pytest.raises(ValueError):
        I().check_inputs(full["clean"], st0, 48, "train", 0, None, t["clean"])
    with pytest.raises(PermissionError):
        I().check_inputs(bo["clean"], st0, 48, "train", 1, None, t["clean"])
    short = I().skb_table(bo["clean"], fe, None, (int(st0.max()) + 10, b), **QUIET)
    with pytest.raises(ValueError):
        I().check_inputs(bo["clean"], st0, 48, "train", 0, None, short)
    with pytest.raises(TypeError):
        I().check_inputs(bo["clean"], st0, 48, "train", 0, None, t["clean"].values)
    # same slots, one raw feature changed before the end: the table no longer fits the source
    changed = bo["clean"]._replace(raw=bo["clean"].raw.at[9000, 2, 0].add(1.0))
    with pytest.raises(ValueError):
        I().check_inputs(changed, st0, 48, "train", 0, None, t["clean"])


def test_eltra_cache_equals_the_in_place_pass(src0):
    """make_market with the cached table gives the in-place pass's ELTRA outputs (six classes),
    and an ELTRA arm trains through the replay with them."""
    ecfg = _small_ecfg()
    st = E.EltraState(E.init_params(jax.random.PRNGKey(0), ecfg), jnp.zeros(50), jnp.ones(50),
                      jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    fe = I().FoldEltra(st, ecfg, "train", 0, {})
    starts = S().draw_starts(jax.random.PRNGKey(1), S().train_starts(src0, 48, "train", 0), 3)
    tab = I().skb_table(src0, fe, None, (int(starts.min()), int(starts.max()) + 48), **QUIET)
    a = R().make_market(starts, src0, 48, Need(skb=True), fe, block="train", fold=0)
    with pytest.raises(PermissionError):  # a real-data ELTRA state without its provenance
        R().make_market(starts, src0, 48, Need(skb=True), st, ecfg, block="train", fold=0)
    with pytest.raises(PermissionError):  # an ELTRA of another fold, in place
        R().make_market(starts, src0, 48, Need(skb=True), fe._replace(fold=8), block="train",
                        fold=0)
    b = R().make_market(starts, src0, 48, Need(skb=True), block="train", fold=0, skb_table=tab)
    assert a.skb.shape[-1] == 9
    np.testing.assert_allclose(np.asarray(a.skb), np.asarray(b.skb), rtol=1e-5, atol=1e-6)
    spec = A.ARMS["hrl2"]
    rc, p, tr, hi = _rollout(src0, spec, True, starts, "train", 0, skb_table=tab, skb_dim=9)
    for lv in ("spa", "eoa"):
        dv, dl, n = _reeval_gap(rc, p, tr, lv)
        assert n > 0 and dv.max() < 1e-3 and dl.max() < 1e-2
    rc = run_cfg(SCALES["smoke"], "m", False, n_envs=4, horizon=48)
    out = RT().fit(spec, R().RealBackend(rc, src0), starts, "train", 0, 0, 3e-4, 2, skb_table=tab,
                   skb_dim=9, **QUIET)
    assert out["params_finite"] and out["n_params"]["eoa"] > 0
