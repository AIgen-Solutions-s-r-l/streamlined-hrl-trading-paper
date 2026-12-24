"""ELTRA: multi-task LSTM + attention encoder (paper Sec. 3.1, 4.1 and Implementation Details).

Architecture (paper: T = 24, d = 50, h = 64, L = 2, dropout 0.2; layout of the attention and heads
as assumed by checks/complexity.py, item D):
  * 2-layer LSTM, PyTorch parameter layout (two bias vectors per gate), dropout 0.2 between layers;
  * single-head scaled dot-product self-attention over the T hidden states (4 h x h projections
    with biases, as torch.nn.MultiheadAttention(h, 1)); the query of the last step is used, which
    equals the last row of full self-attention;
  * one linear head on the attended vector with 2 + n_regimes + 1 outputs:
    return forecast, volatility forecast, regime logits, confidence.

Parameter count: 62,976 (LSTM) + 16,640 (attention) + 65 (2 + n_regimes + 1) (head).
With the six regime classes assumed by checks/complexity.py this is 80,201, the number in the
paper; with the five simulator regimes of M2 it is 80,136. See docs/decisions/M1.md.

Targets (no look-ahead into the inputs: the window ends at bar t, targets start at t + 1):
  y_ret = log C_{t+H} - log C_t,  y_vol = std(r_{t+1..t+H}),  regime = R_t (latent label of bar t),
  confidence target c~ = |y_ret - y^_ret| / sigma_ret on a separate calibration set
  (paper eq. for L_confidence), trained in a second phase with the encoder frozen.
Losses are normalized as in the paper: targets are standardized with training-set statistics,
the confidence loss is divided by the calibration variance of c~.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .config import EltraConfig
from .features import FEATURE_LOOKBACK


def n_outputs(cfg: EltraConfig) -> int:
    return 2 + cfg.n_regimes + 1


def param_count_formula(d: int, h: int, layers: int, n_out: int) -> int:
    lstm = sum(4 * (h * ((d if k == 0 else h) + h) + 2 * h) for k in range(layers))
    attn = 4 * (h * h + h)
    head = n_out * (h + 1)
    return lstm + attn + head


def init_params(key: jax.Array, cfg: EltraConfig) -> dict:
    h, d = cfg.hidden, cfg.n_features
    keys = jax.random.split(key, 2 * cfg.layers + 4)
    bound = 1.0 / jnp.sqrt(h)
    u = lambda k, s, b: jax.random.uniform(k, s, jnp.float32, -b, b)
    lstm = []
    for layer in range(cfg.layers):
        din = d if layer == 0 else h
        k1, k2 = jax.random.split(keys[2 * layer])
        k3, k4 = jax.random.split(keys[2 * layer + 1])
        lstm.append(dict(w_ih=u(k1, (4 * h, din), bound), w_hh=u(k2, (4 * h, h), bound),
                         b_ih=u(k3, (4 * h,), bound), b_hh=u(k4, (4 * h,), bound)))
    xav = jnp.sqrt(6.0 / (h + 3 * h))
    attn = dict(w_in=u(keys[-4], (3 * h, h), xav), b_in=jnp.zeros((3 * h,)),
                w_out=u(keys[-3], (h, h), bound), b_out=jnp.zeros((h,)))
    head = dict(w=u(keys[-2], (n_outputs(cfg), h), bound), b=u(keys[-1], (n_outputs(cfg),), bound))
    return dict(lstm=lstm, attn=attn, head=head)


def count_params(params) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def _lstm_layer(p, xs):
    h = p["w_hh"].shape[1]

    def cell(carry, x):
        hh, cc = carry
        z = p["w_ih"] @ x + p["b_ih"] + p["w_hh"] @ hh + p["b_hh"]
        i, f, g, o = jnp.split(z, 4)
        cc = jax.nn.sigmoid(f) * cc + jax.nn.sigmoid(i) * jnp.tanh(g)
        hh = jax.nn.sigmoid(o) * jnp.tanh(cc)
        return (hh, cc), hh

    _, hs = jax.lax.scan(cell, (jnp.zeros(h), jnp.zeros(h)), xs)
    return hs


def forward(params: dict, x: jax.Array, key: jax.Array | None = None, dropout: float = 0.0):
    """x: [T, d] standardized features -> [n_out] raw outputs."""
    hs = x
    n_layers = len(params["lstm"])
    for layer, p in enumerate(params["lstm"]):
        hs = _lstm_layer(p, hs)
        if key is not None and dropout > 0 and layer < n_layers - 1:
            key, sub = jax.random.split(key)
            keep = jax.random.bernoulli(sub, 1.0 - dropout, hs.shape)
            hs = jnp.where(keep, hs / (1.0 - dropout), 0.0)
    a = params["attn"]
    h = hs.shape[-1]
    wq, wk, wv = jnp.split(a["w_in"], 3)
    bq, bk, bv = jnp.split(a["b_in"], 3)
    q = wq @ hs[-1] + bq
    k = hs @ wk.T + bk
    v = hs @ wv.T + bv
    att = jax.nn.softmax(k @ q / jnp.sqrt(h))
    z = a["w_out"] @ (att @ v) + a["b_out"]
    return params["head"]["w"] @ z + params["head"]["b"]


class EltraState(NamedTuple):
    params: dict
    feat_mu: jax.Array  # [d]
    feat_sd: jax.Array  # [d]
    y_mu: jax.Array  # [2] return, vol
    y_sd: jax.Array  # [2]
    conf_sd: jax.Array  # []


def skb_outputs(state: EltraState, window: jax.Array, n_regimes: int) -> jax.Array:
    """What ELTRA publishes to the shared knowledge base for one window of raw features [T, d]:
    [return forecast, volatility forecast (standardized units), regime probabilities (n_regimes),
    confidence (predicted standardized error)]."""
    x = jnp.clip((window - state.feat_mu) / state.feat_sd, -10, 10)
    out = forward(state.params, x)
    probs = jax.nn.softmax(out[2:2 + n_regimes])
    return jnp.concatenate([out[:2], probs, out[2 + n_regimes:]])


def skb_dim(cfg: EltraConfig) -> int:
    return n_outputs(cfg)


def windows_outputs(state: EltraState, feats: jax.Array, t_idx: jax.Array, cfg: EltraConfig,
                    batch_size: int = 256) -> jax.Array:
    """SKB outputs for windows ending at bars t_idx (features [n, d]) -> [len(t_idx), n_out]."""

    def one(t):
        w = jax.lax.dynamic_slice_in_dim(feats, t - cfg.window + 1, cfg.window, axis=0)
        return skb_outputs(state, w, cfg.n_regimes)

    return jax.lax.map(one, t_idx, batch_size=batch_size)


# ----------------------------------------------------------------------------------------------
# Supervised training
# ----------------------------------------------------------------------------------------------
class Bank(NamedTuple):
    feats: jax.Array  # [P, n, d] raw features
    y: jax.Array  # [P, n, 2] targets (return, vol), NaN-free; valid only on t in [lo, hi]
    regime: jax.Array  # [P, n]
    lo: int
    hi: int


def targets(close: jax.Array, horizon: int) -> jax.Array:
    """[n] -> [n, 2]: forward log return and forward realized vol over the next `horizon` bars."""
    x = jnp.log(close / close[0])
    r = jnp.concatenate([jnp.diff(x), jnp.zeros((horizon + 1,))])  # r[t] = x[t+1]-x[t]
    n = close.shape[0]
    idx = jnp.arange(n)[:, None] + jnp.arange(horizon)[None, :]
    fwd = r[idx]  # r_{t+1..t+H} as x[t+1]-x[t], ..., x[t+H]-x[t+H-1]
    y_ret = fwd.sum(-1)
    y_vol = fwd.std(-1, ddof=1)
    return jnp.stack([y_ret, y_vol], -1)


def make_bank(feats, close, regime, cfg: EltraConfig) -> Bank:
    n = close.shape[-1]
    y = jax.vmap(lambda c: targets(c, cfg.target_horizon))(close)
    lo = FEATURE_LOOKBACK + cfg.window - 1
    hi = n - cfg.target_horizon - 1
    return Bank(feats, y, regime, lo, hi)


def sample_index(bank: Bank, key, batch: int):
    """(path, bar) of each of the `batch` windows that `_sample` draws with this key."""
    kp, kt = jax.random.split(key)
    p = jax.random.randint(kp, (batch,), 0, bank.feats.shape[0])
    t = jax.random.randint(kt, (batch,), bank.lo, bank.hi + 1)
    return p, t


def _sample(bank: Bank, key, batch: int, window: int):
    p, t = sample_index(bank, key, batch)

    def get(pi, ti):
        w = jax.lax.dynamic_slice_in_dim(bank.feats[pi], ti - window + 1, window, axis=0)
        return w, bank.y[pi, ti], bank.regime[pi, ti]

    return jax.vmap(get)(p, t)


def _valid_stats(bank: Bank):
    f = bank.feats[:, FEATURE_LOOKBACK: bank.hi + 1].reshape(-1, bank.feats.shape[-1])
    y = bank.y[:, bank.lo: bank.hi + 1].reshape(-1, 2)
    return f.mean(0), f.std(0) + 1e-6, y.mean(0), y.std(0) + 1e-9


def train(key: jax.Array, train_bank: Bank, calib_bank: Bank, cfg: EltraConfig):
    """Two-phase training. Returns (EltraState, log dict of per-step losses)."""
    k_init, k_loop, k_conf = jax.random.split(key, 3)
    feat_mu, feat_sd, y_mu, y_sd = _valid_stats(train_bank)
    params = init_params(k_init, cfg)
    nr = cfg.n_regimes
    a1, a2, a3 = cfg.alpha

    def loss_fn(params, w, y, reg, k):
        x = jnp.clip((w - feat_mu) / feat_sd, -10, 10)
        ys = (y - y_mu) / y_sd
        keys = jax.random.split(k, x.shape[0])
        out = jax.vmap(lambda xi, ki: forward(params, xi, ki, cfg.dropout))(x, keys)
        mse = ((out[:, :2] - ys) ** 2).sum(-1).mean()
        ce = optax.softmax_cross_entropy_with_integer_labels(out[:, 2:2 + nr], reg).mean()
        return a1 * mse + a2 * ce, (mse, ce)

    opt = optax.adam(cfg.lr)
    opt_state = opt.init(params)

    def step(carry, k):
        params, opt_state = carry
        ks, kd = jax.random.split(k)
        w, y, reg = _sample(train_bank, ks, cfg.batch, cfg.window)
        (loss, (mse, ce)), g = jax.value_and_grad(loss_fn, has_aux=True)(params, w, y, reg, kd)
        upd, opt_state = opt.update(g, opt_state, params)
        return (optax.apply_updates(params, upd), opt_state), jnp.stack([loss, mse, ce])

    (params, _), log1 = jax.lax.scan(step, (params, opt_state),
                                     jax.random.split(k_loop, cfg.steps))

    # Phase 2: confidence head on the calibration bank, encoder and other heads frozen.
    conf_row = 2 + nr

    def conf_target(params, w, y):
        x = jnp.clip((w - feat_mu) / feat_sd, -10, 10)
        out = jax.vmap(lambda xi: forward(params, xi))(x)
        ys = (y - y_mu) / y_sd
        return jnp.abs(ys[:, 0] - jax.lax.stop_gradient(out[:, 0])), out[:, conf_row]

    kc0, kc1 = jax.random.split(k_conf)
    w0, y0, _ = _sample(calib_bank, kc0, 4 * cfg.batch, cfg.window)
    c0, _ = conf_target(params, w0, y0)
    conf_sd = c0.std() + 1e-6
    mask = jax.tree_util.tree_map(jnp.zeros_like, params)
    mask["head"]["w"] = mask["head"]["w"].at[conf_row].set(1.0)
    mask["head"]["b"] = mask["head"]["b"].at[conf_row].set(1.0)
    opt2 = optax.adam(cfg.lr)
    st2 = opt2.init(params)

    def conf_loss(params, w, y):
        c, chat = conf_target(params, w, y)
        return (((c - chat) / conf_sd) ** 2).mean()

    def step2(carry, k):
        params, st = carry
        w, y, _ = _sample(calib_bank, k, cfg.batch, cfg.window)
        loss, g = jax.value_and_grad(conf_loss)(params, w, y)
        g = jax.tree_util.tree_map(lambda a, m: a * m, g, mask)
        upd, st = opt2.update(g, st, params)
        upd = jax.tree_util.tree_map(lambda a, m: a * m, upd, mask)
        return (optax.apply_updates(params, upd), st), loss

    (params, _), log2 = jax.lax.scan(step2, (params, st2), jax.random.split(kc1, cfg.conf_steps))
    state = EltraState(params, feat_mu, feat_sd, y_mu, y_sd, conf_sd)
    return state, dict(phase1=log1, phase2=log2)


def evaluate(state: EltraState, bank: Bank, cfg: EltraConfig, key, n: int = 4096) -> dict:
    """Out-of-sample diagnostics on a held-out bank: regime accuracy, R^2 of return and vol."""
    w, y, reg = _sample(bank, key, n, cfg.window)
    out = jax.vmap(lambda wi: skb_outputs(state, wi, cfg.n_regimes))(w)
    ys = (y - state.y_mu) / state.y_sd
    r2 = 1.0 - ((out[:, :2] - ys) ** 2).mean(0) / ys.var(0)
    acc = (out[:, 2:2 + cfg.n_regimes].argmax(-1) == reg).mean()
    majority = jnp.bincount(reg, length=cfg.n_regimes).max() / reg.shape[0]
    return dict(regime_accuracy=acc, regime_majority_rate=majority, r2_return=r2[0],
                r2_vol=r2[1])


def _group_diagnostics(pred, y, pred_regime, regime, n_regimes: int) -> dict:
    """Diagnostics of one group of windows (float64, targets in their own units). A quantity that
    is not defined for the group (no window, a constant target or forecast) is NaN."""
    d = dict(n_windows=int(len(y)))
    for j, name in enumerate(("return", "vol")):
        p, t = pred[:, j], y[:, j]
        r2 = corr = float("nan")
        if len(t) and t.std() > 0:
            r2 = float(1.0 - np.mean((t - p) ** 2) / t.var())
            if p.std() > 0:
                corr = float(np.corrcoef(p, t)[0, 1])
        # R^2 after the best affine recalibration inside the group = squared correlation
        d.update({f"r2_{name}": r2, f"corr_{name}": corr, f"r2_recalibrated_{name}": corr ** 2})
    d["regime_accuracy"] = float(np.mean(pred_regime == regime)) if len(y) else float("nan")
    d["regime_majority_rate"] = (float(np.bincount(regime, minlength=n_regimes).max() / len(y))
                                 if len(y) else float("nan"))
    return d


def evaluate_by_scenario(state: EltraState, bank: Bank, path_scenario, names, cfg: EltraConfig,
                         key, n: int = 4096) -> dict:
    """The diagnostics of `evaluate`, on the same windows (same key and n), within each scenario
    and pooled ("all"). `path_scenario` [P] is the scenario index of every path of the bank
    (`market.eltra_bank_scenarios`); `names` are the scenario names in index order."""
    w, y, reg = _sample(bank, key, n, cfg.window)
    path, _ = sample_index(bank, key, n)
    out = jax.vmap(lambda wi: skb_outputs(state, wi, cfg.n_regimes))(w)
    pred = np.asarray(out[:, :2] * state.y_sd + state.y_mu, np.float64)
    pred_reg = np.asarray(out[:, 2:2 + cfg.n_regimes].argmax(-1))
    y, reg = np.asarray(y, np.float64), np.asarray(reg)
    scen = np.asarray(path_scenario)[np.asarray(path)]
    groups = {name: scen == k for k, name in enumerate(names)}
    groups["all"] = np.ones(n, bool)
    return {g: _group_diagnostics(pred[m], y[m], pred_reg[m], reg[m], cfg.n_regimes)
            for g, m in groups.items()}
