"""XL-1 machinery: classification metrics, switch delay, the reference filter, ELTRA training with
early stopping on XL banks."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from xl import eltra_xl as X
from xl.config import VOLUME_FEATURES, WARMUP, eltra_cfg
from xl.market import env_config, market_path

from helpers import cell


def test_classification_metrics_known_values():
    y = np.array([0, 1, 2, 3, 4, 0, 1])
    perfect = np.eye(5)[y]
    m = X.classification_metrics(perfect * (1 - 1e-9) + 1e-9 / 5, y)
    assert m["balanced_accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["log_loss"] < 1e-6
    assert m["brier"] < 1e-12 and m["ece"] < 1e-6
    u = np.full((7, 5), 0.2)
    m = X.classification_metrics(u, y)
    assert math.isclose(m["log_loss"], math.log(5), rel_tol=1e-9)
    assert math.isclose(m["brier"], 0.8, rel_tol=1e-9)
    # confident and always wrong: ECE = 1
    wrong = np.eye(5)[(y + 1) % 5]
    assert X.classification_metrics(wrong, y)["ece"] > 0.999


def test_switch_delay():
    y = np.array([[0, 0, 1, 1, 1, 2, 2, 0]])
    a = np.array([[0, 0, 0, 1, 1, 1, 1, 0]])  # to 1 after 1 h; to 2 missed; to 0 at once
    r = X.switch_delay(a, y)
    assert r["n_changes"] == 3 and math.isclose(r["detection_rate"], 2 / 3)
    assert math.isclose(r["mean_delay_h"], 0.5)
    # an arg-max that never changes does not detect a switch (review, 2026-12-17), although it is
    # correct from the change on
    r = X.switch_delay(np.array([[1, 1, 1]]), np.array([[0, 1, 1]]))
    assert r["detection_rate"] == 0.0 and r["first_correct_rate"] == 1.0
    assert r["first_correct_delay_h"] == 0.0


def test_reference_filter_is_causal_normalised_and_informative():
    rc, pe, _ = cell("m", False)
    path, _ = market_path(jax.random.PRNGKey(0), env_config(rc), pe, 600)
    post = X.forward_filter(path.close, path.volume, pe, rc, True)
    np.testing.assert_allclose(np.asarray(post.sum(-1)), 1.0, atol=1e-5)
    t = 300
    post_t = X.forward_filter(path.close[: t + 1], path.volume[: t + 1], pe, rc, True)
    np.testing.assert_allclose(np.asarray(post_t), np.asarray(post[: t + 1]), atol=1e-5)
    reg = np.asarray(path.regime)
    acc = (np.asarray(post).argmax(-1)[50:] == reg[50:]).mean()
    majority = np.bincount(reg[50:], minlength=5).max() / len(reg[50:])
    assert acc > majority + 0.2, (acc, majority)


def test_volume_features_removed_in_the_second_input_set():
    rc, pe, _ = cell("s", False)
    nb = X.bank_bars(48, 24)
    f, c, r, _ = X.bank_paths(jax.random.PRNGKey(1), 2, rc, pe, nb)
    keep = jnp.ones(50).at[jnp.asarray(VOLUME_FEATURES)].set(0.0)
    b = X.make_bank(f, c, r, 24, keep)
    assert float(jnp.abs(b.feats[..., jnp.asarray(VOLUME_FEATURES)]).max()) == 0.0
    assert b.lo == WARMUP and b.hi == nb - 24 - 1


def test_training_with_early_stopping_keeps_the_best_epoch():
    rc, pe, _ = cell("s", False)
    nb = X.bank_bars(24, 24)
    mk = lambda k, n: X.make_bank(*X.bank_paths(jax.random.PRNGKey(k), n, rc, pe, nb)[:3], 24)  # noqa: E731
    tr, ca, va = mk(1, 2), mk(2, 1), mk(3, 1)
    ecfg = eltra_cfg(16, 24, batch=32, lr=3e-3)
    logs = []
    st, hist = X.train(jax.random.PRNGKey(0), tr, ca, va, ecfg, epochs=4, patience=1, val_windows=128,
                       conf_steps=3, log=logs.append)
    assert 1 <= hist["epochs_run"] <= 4 and len(hist["val_logloss"]) == hist["epochs_run"]
    # the reported best epoch is the one whose parameters are kept
    assert hist["val_logloss"][hist["best_epoch"] - 1] == hist["best_val_logloss"]
    assert hist["best_val_logloss"] <= min(hist["val_logloss"]) + 1e-6
    if hist["epochs_run"] < 4:  # stopped: the last epoch did not improve on the best
        assert hist["val_logloss"][-1] >= min(hist["val_logloss"]) - 1e-6
    pi = jnp.zeros(8, jnp.int32)
    ti = jnp.full(8, va.lo, jnp.int32)
    out = X.predict(st, va, ecfg, pi, ti)
    assert out.shape == (8, 8) and np.isfinite(np.asarray(out)).all()
    np.testing.assert_allclose(np.asarray(out[:, 2:7].sum(-1)), 1.0, atol=1e-5)
