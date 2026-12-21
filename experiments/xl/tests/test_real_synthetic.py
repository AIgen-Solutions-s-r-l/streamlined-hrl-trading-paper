"""Real-data training infrastructure on a synthetic panel: runs without market data.

The panel of envs_real/tests/test_dev_cut.py (rows to 300 hours after 2026-07-01, two monthly
members, a listed non-member, a pair ranked only after the cut), once clean and once with every
value from fold 0's training end on replaced by NaN, inf, huge numbers, shuffled ranks and other
listing episodes. Sources bounded at that end, the normaliser and a PPO fit through the replay
must be bit-identical on both. NOT A RESULT.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m1 import eltra as E
from xl import arms as A
from xl import real as R
from xl import real_inputs as I
from xl import real_sampler as S
from xl import real_train as RT
from xl.config import SCALES, run_cfg

QUIET = dict(log=lambda *_: None)
_spec = importlib.util.spec_from_file_location(
    "envs_real_test_dev_cut",
    Path(__file__).resolve().parents[2] / "envs_real" / "tests" / "test_dev_cut.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
write_panel = _mod.write_panel


def leaves_equal(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes()
                                      for x, y in zip(la, lb))


@pytest.fixture(scope="module")
def panels(tmp_path_factory):
    b = S.block_rows("train", 0)[1]
    clean = write_panel(tmp_path_factory.mktemp("clean"))
    poisoned = write_panel(tmp_path_factory.mktemp("poison"), poison_after=b)
    return clean, poisoned, b


def test_bounded_sources_normaliser_and_ppo_ignore_everything_after_the_training_end(panels):
    clean, poisoned, b = panels
    sc = R.build_source(ddir=clean, end_hour=b, **QUIET)[0]
    sp = R.build_source(ddir=poisoned, end_hour=b, **QUIET)[0]
    assert leaves_equal(sc, sp) and sc.raw.shape[0] == b
    nc, npz = I.fit_normalizer(sc, 0), I.fit_normalizer(sp, 0)
    assert leaves_equal(nc[:2], npz[:2]) and np.isfinite(np.asarray(nc.mu)).all()
    starts = S.train_starts(sc, 48, "train", 0)
    assert starts.size > 1000 and (starts == S.train_starts(sp, 48, "train", 0)).all()
    rc = run_cfg(SCALES["smoke"], "m", False, n_envs=2, horizon=48)
    spec = A.ARMS["hrl2_no_eltra"]
    out = [RT.fit(spec, R.RealBackend(rc, s), starts, "train", 0, 0, 3e-4, 2, norm=n, **QUIET)
           for s, n in ((sc, nc), (sp, npz))]
    assert out[0]["params_finite"] and leaves_equal(out[0]["params"], out[1]["params"])
    ecfg = I.real_eltra_cfg(16, 24)
    st = E.EltraState(E.init_params(jax.random.PRNGKey(0), ecfg), jnp.zeros(50), jnp.ones(50),
                      jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))
    fe = I.FoldEltra(st, ecfg, "train", 0, {})
    ta, tb = I.skb_table(sc, fe, **QUIET), I.skb_table(sp, fe, **QUIET)
    assert ta.key == tb.key and np.asarray(ta.values).tobytes() == np.asarray(tb.values).tobytes()


def test_unbounded_source_rows_before_the_end_are_unchanged(panels):
    """Every row is computed from bars up to its hour only: with the whole panel loaded, rows
    before fold 0's training end agree, although the poisoned panel's later rows are NaN/inf."""
    clean, poisoned, b = panels
    sc, ic = R.build_source(ddir=clean, **QUIET)
    sp, ip = R.build_source(ddir=poisoned, **QUIET)
    # later membership changes the column set of an unbounded source (hence the bounded
    # sources of training); align the columns by pair
    assert len(ip["symbols"]) > len(ic["symbols"])
    cols = np.array([ip["symbols"].index(x) for x in ic["symbols"]])
    both = np.asarray(sc.has_raw)[:b] & np.asarray(sp.has_raw)[:b][:, cols]
    assert both.sum() > 1000
    assert np.asarray(sc.raw)[:b][both].tobytes() == np.asarray(sp.raw)[:b][:, cols][both].tobytes()
    for f in ("tradable", "rules"):  # per slot / per column, before the end
        x, y = np.asarray(getattr(sc, f))[:b], np.asarray(getattr(sp, f))[:b]
        if f == "rules":
            y = y[:, cols]
        assert x.tobytes() == y.tobytes(), f
    for f in ("close",):
        assert np.asarray(sc.close)[:b].tobytes() == np.asarray(sp.close)[:b][:, cols].tobytes()
    name = lambda sl, syms: np.where(sl >= 0, np.asarray(syms, object)[np.maximum(sl, 0)], "")  # noqa: E731
    assert (name(np.asarray(sc.slots)[:b], ic["symbols"])
            == name(np.asarray(sp.slots)[:b], ip["symbols"])).all()


def test_training_refusals_without_market_data(panels):
    clean, _, b = panels
    s = R.build_source(ddir=clean, end_hour=b, **QUIET)[0]
    n = I.fit_normalizer(s, 0)
    rc = run_cfg(SCALES["smoke"], "m", False, n_envs=2, horizon=48)
    be = R.RealBackend(rc, s)
    spec = A.ARMS["hrl2_no_eltra"]
    st = S.train_starts(s, 48, "train", 0)
    with pytest.raises(PermissionError):
        RT.fit(spec, be, st, "test", 0, 0, 3e-4, 1, norm=n)
    with pytest.raises(PermissionError):
        RT.fit(spec, be, st, "train", 0, 0, 3e-4, 1, norm=n._replace(fold=3))
    with pytest.raises(PermissionError):
        RT.fit(spec, be, st, "train", 0, 1_500_000, 3e-4, 1, norm=n)
    with pytest.raises(PermissionError):  # a source longer than the block
        S.train_starts(R.build_source(ddir=clean, end_hour=b + 24, **QUIET)[0], 48, "train", 0)


def test_eltra_arm_and_fitted_eltra_ignore_everything_after_the_training_end(panels):
    """A trained ELTRA (fold 0, small), its cached outputs and an ELTRA arm's PPO fit are
    bit-identical on the clean and the poisoned panel."""
    clean, poisoned, b = panels
    ecfg = I.real_eltra_cfg(8, 24, steps=10, conf_steps=4, batch=16)
    fe = [I.train_eltra_fold(0, ecfg, jax.random.PRNGKey(3), 8, 4, 48, d, **QUIET)
          for d in (clean, poisoned)]
    assert leaves_equal(fe[0].state, fe[1].state)
    srcs = [R.build_source(ddir=d, end_hour=b, **QUIET)[0] for d in (clean, poisoned)]
    tabs = [I.skb_table(s, f, **QUIET) for s, f in zip(srcs, fe)]
    assert tabs[0].key == tabs[1].key
    starts = S.train_starts(srcs[0], 48, "train", 0)
    rc = run_cfg(SCALES["smoke"], "m", True, n_envs=2, horizon=48)
    out = [RT.fit(A.ARMS["hrl2"], R.RealBackend(rc, s), starts, "train", 0, 0, 3e-4, 2,
                  skb_table=t, skb_dim=9, **QUIET) for s, t in zip(srcs, tabs)]
    assert out[0]["params_finite"] and leaves_equal(out[0]["params"], out[1]["params"])


def test_short_sources_are_refused_and_reads_stop_at_the_end(panels, monkeypatch):
    clean, _, b = panels
    short = R.build_source(ddir=clean, end_hour=b - 24, **QUIET)[0]
    with pytest.raises(PermissionError):  # a fitted population may not be cut short
        S.train_starts(short, 48, "train", 0)
    with pytest.raises(PermissionError):
        I.fit_normalizer(short, 0)
    # instrumented: the replay's source builder only takes memory-mapped prefixes up to its end
    real_load = np.load

    class Guard:
        def __init__(self, a, limit):
            self.a, self.limit, self.shape, self.dtype, self.ndim = a, limit, a.shape, a.dtype, a.ndim

        def __getitem__(self, key):
            k0 = key[0] if isinstance(key, tuple) else key
            if not (isinstance(k0, slice) and k0.start in (None, 0) and k0.step in (None, 1)
                    and k0.stop is not None and 0 <= k0.stop <= self.limit):
                raise AssertionError(f"read beyond the end: {key!r}")
            return self.a[key]

        def __array__(self, *a, **k):
            raise AssertionError("whole-array read")

    def guarded(path, *a, **k):
        p = Path(path)
        if p.suffix == ".npy" and clean in p.parents:
            if k.get("mmap_mode") != "r":
                raise AssertionError("not memory-mapped")
            return Guard(real_load(path, *a, **k), b * (12 if p.stem.startswith("m5_") else 1))
        return real_load(path, *a, **k)

    monkeypatch.setattr(np, "load", guarded)
    R.build_source(ddir=clean, end_hour=b, **QUIET)
    with pytest.raises(AssertionError):
        R.build_source(ddir=clean, end_hour=b + 1, **QUIET)
