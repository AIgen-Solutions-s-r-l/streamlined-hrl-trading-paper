"""XL-1: ELTRA scaling (h, T) on XL paths, classification metrics, and the reference filter.

ELTRA is M1's (`m1.eltra`: architecture, losses, targets, two training phases), applied per
asset with shared weights. XL adds what the protocol asks for:

* banks of asset windows from XL paths (`make_bank`), with one window-end range for every T
  (bars >= WARMUP = 217), so all nine (h, T) configurations are trained and tested on the same
  windows;
* phase 1 in epochs over the training bank, at most `epochs`, early stopping on validation
  log-loss with `patience` (M1 runs a fixed number of steps); the parameters of the best epoch are
  kept; phase 2 (confidence head) is M1's, unchanged;
* regime-classification metrics: balanced accuracy, macro-F1, log-loss, Brier, ECE (15 bins, top
  label), switch-detection delay;
* the reference forward filter (`forward_filter`): true P, Gaussian return emissions with the
  true per-regime mean and factor covariance (jumps ignored), optionally lognormal liquidity
  (volume) emissions. Exact for hours without jumps in the base scenario, approximate otherwise:
  a strong reference, not a proven upper bound.
"""
from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import paths  # noqa: F401
from envs_xl.config import DT_HOUR, EnvParams  # noqa: E402
from m1 import eltra as E  # noqa: E402
from m1.config import EltraConfig  # noqa: E402
from m1.eltra import Bank, EltraState  # noqa: E402
from m1.market import Normalizer  # noqa: E402

from .config import WARMUP, RunCfg  # noqa: E402
from .market import env_config, market_path, raw_features, with_switches  # noqa: E402

F32 = jnp.float32
N_REG = 5


# ------------------------------------------------------------------------------------------------
# Banks
# ------------------------------------------------------------------------------------------------
def bank_paths(key, n_paths: int, rc: RunCfg, params: EnvParams, n_bars: int):
    """XL paths [P, n, N] and their M1 features, asset-major [P * N, n, 50]."""
    cfg = env_config(rc)

    def one(k):
        path, _ = market_path(k, cfg, params, n_bars)
        return raw_features(path), jnp.swapaxes(path.close, 0, 1), path.regime, path.volume

    feats, close, reg, vol = jax.lax.map(one, jax.random.split(key, n_paths))
    P, N = close.shape[:2]
    regs = jnp.broadcast_to(reg[:, None, :], (P, N, reg.shape[-1]))
    return feats.reshape(P * N, n_bars, -1), close.reshape(P * N, -1), regs.reshape(P * N, -1), vol


def make_bank(feats, close, regime, target_horizon: int, keep=None) -> Bank:
    """M1's Bank on asset paths; valid window ends [WARMUP, n - target_horizon - 1] for every T."""
    if keep is not None:
        feats = feats * keep
    y = jax.vmap(lambda c: E.targets(c, target_horizon))(close)
    n = close.shape[-1]
    return Bank(feats, y, regime, WARMUP, n - target_horizon - 1)


def bank_bars(valid_hours: int, target_horizon: int) -> int:
    return WARMUP + valid_hours + target_horizon


def fit_normalizer(bank: Bank) -> Normalizer:
    """Feature standardization for the raw-feature arms, from a training bank only (M1)."""
    from m1.market import fit_normalizer as f  # noqa: PLC0415
    return f(bank)


# ------------------------------------------------------------------------------------------------
# Training with early stopping
# ------------------------------------------------------------------------------------------------
def _windows(bank: Bank, p_idx, t_idx, window: int):
    def get(pi, ti):
        w = jax.lax.dynamic_slice_in_dim(bank.feats[pi], ti - window + 1, window, axis=0)
        return w, bank.y[pi, ti], bank.regime[pi, ti]
    return jax.vmap(get)(p_idx, t_idx)


def predict(state: EltraState, bank: Bank, cfg: EltraConfig, p_idx, t_idx, batch: int = 4096):
    """ELTRA outputs (M1's skb_outputs: forecasts, regime probabilities, confidence) for the
    windows ending at (p_idx, t_idx)."""
    def one(pt):
        w = jax.lax.dynamic_slice_in_dim(bank.feats[pt[0]], pt[1] - cfg.window + 1, cfg.window, 0)
        return E.skb_outputs(state, w, cfg.n_regimes)
    pt = jnp.stack([p_idx, t_idx], -1)
    return jax.lax.map(one, pt, batch_size=min(batch, pt.shape[0]))


def train(key, train_bank: Bank, calib_bank: Bank, val_bank: Bank, cfg: EltraConfig, *,
          epochs: int, patience: int, val_windows: int, conf_steps: int, log=print) -> tuple:
    """M1's two-phase ELTRA training, phase 1 in epochs with early stopping on validation
    log-loss. Returns (EltraState, history dict). One epoch = (#windows of the bank) / batch steps,
    sampled with replacement as in M1."""
    k_init, k_loop, k_conf, k_val = jax.random.split(key, 4)
    feat_mu, feat_sd, y_mu, y_sd = E._valid_stats(train_bank)
    params = E.init_params(k_init, cfg)
    nr = cfg.n_regimes
    a1, a2, _ = cfg.alpha
    n_windows = train_bank.feats.shape[0] * (train_bank.hi - train_bank.lo + 1)
    steps = max(1, n_windows // cfg.batch)

    def loss_fn(params, w, y, reg, k):  # M1's phase-1 loss (m1.eltra.train)
        x = jnp.clip((w - feat_mu) / feat_sd, -10, 10)
        ys = (y - y_mu) / y_sd
        keys = jax.random.split(k, x.shape[0])
        out = jax.vmap(lambda xi, ki: E.forward(params, xi, ki, cfg.dropout))(x, keys)
        mse = ((out[:, :2] - ys) ** 2).sum(-1).mean()
        ce = optax.softmax_cross_entropy_with_integer_labels(out[:, 2:2 + nr], reg).mean()
        return a1 * mse + a2 * ce, (mse, ce)

    opt = optax.adam(cfg.lr)

    @jax.jit
    def epoch(params, opt_state, k):
        def step(carry, kk):
            params, opt_state = carry
            ks, kd = jax.random.split(kk)
            w, y, reg = E._sample(train_bank, ks, cfg.batch, cfg.window)
            (loss, (mse, ce)), g = jax.value_and_grad(loss_fn, has_aux=True)(params, w, y, reg, kd)
            upd, opt_state = opt.update(g, opt_state, params)
            return (optax.apply_updates(params, upd), opt_state), jnp.stack([loss, mse, ce])
        (params, opt_state), lg = jax.lax.scan(step, (params, opt_state), jax.random.split(k, steps))
        return params, opt_state, lg.mean(0)

    kp, kt = jax.random.split(k_val)
    vp = jax.random.randint(kp, (val_windows,), 0, val_bank.feats.shape[0])
    vt = jax.random.randint(kt, (val_windows,), val_bank.lo, val_bank.hi + 1)
    v_reg = val_bank.regime[vp, vt]

    @jax.jit
    def val_logloss(params):
        st = EltraState(params, feat_mu, feat_sd, y_mu, y_sd, jnp.float32(1.0))
        out = predict(st, val_bank, cfg, vp, vt)
        p = out[:, 2:2 + nr]
        return -jnp.log(jnp.clip(jnp.take_along_axis(p, v_reg[:, None], 1)[:, 0], 1e-12)).mean()

    opt_state = opt.init(params)
    best, best_ll, bad, best_ep = params, float("inf"), 0, 0
    hist = dict(train=[], val_logloss=[], epoch_s=[], steps_per_epoch=steps, batch=cfg.batch)
    for ep_i in range(epochs):
        t0 = time.perf_counter()
        params, opt_state, lg = epoch(params, opt_state, jax.random.fold_in(k_loop, ep_i))
        ll = float(val_logloss(params))
        hist["epoch_s"].append(time.perf_counter() - t0)
        hist["train"].append(np.asarray(lg).tolist())
        hist["val_logloss"].append(ll)
        log(f"  ELTRA h={cfg.hidden} T={cfg.window} epoch {ep_i + 1}: val log-loss {ll:.4f} "
            f"({hist['epoch_s'][-1]:.1f}s)")
        if ll < best_ll - 1e-6:
            best, best_ll, bad, best_ep = params, ll, 0, ep_i + 1
        else:
            bad += 1
            if bad >= patience:
                break
    hist["epochs_run"] = len(hist["val_logloss"])
    hist["best_epoch"] = best_ep  # the epoch whose parameters are kept
    hist["best_val_logloss"] = best_ll
    params = best

    # Phase 2: confidence head on the calibration bank, encoder frozen (M1, unchanged).
    conf_row = 2 + nr

    def conf_target(params, w, y):
        x = jnp.clip((w - feat_mu) / feat_sd, -10, 10)
        out = jax.vmap(lambda xi: E.forward(params, xi))(x)
        ys = (y - y_mu) / y_sd
        return jnp.abs(ys[:, 0] - jax.lax.stop_gradient(out[:, 0])), out[:, conf_row]

    kc0, kc1 = jax.random.split(k_conf)
    w0, y0, _ = E._sample(calib_bank, kc0, 4 * cfg.batch, cfg.window)
    c0, _ = conf_target(params, w0, y0)
    conf_sd = c0.std() + 1e-6
    mask = jax.tree_util.tree_map(jnp.zeros_like, params)
    mask["head"]["w"] = mask["head"]["w"].at[conf_row].set(1.0)
    mask["head"]["b"] = mask["head"]["b"].at[conf_row].set(1.0)
    opt2 = optax.adam(cfg.lr)

    def conf_loss(params, w, y):
        c, chat = conf_target(params, w, y)
        return (((c - chat) / conf_sd) ** 2).mean()

    @jax.jit
    def phase2(params):
        def step2(carry, k):
            params, st = carry
            w, y, _ = E._sample(calib_bank, k, cfg.batch, cfg.window)
            loss, g = jax.value_and_grad(conf_loss)(params, w, y)
            g = jax.tree_util.tree_map(lambda a, m: a * m, g, mask)
            upd, st = opt2.update(g, st, params)
            upd = jax.tree_util.tree_map(lambda a, m: a * m, upd, mask)
            return (optax.apply_updates(params, upd), st), loss
        (params, _), l2 = jax.lax.scan(step2, (params, opt2.init(params)),
                                       jax.random.split(kc1, conf_steps))
        return params, l2

    t0 = time.perf_counter()
    params, l2 = phase2(params)
    jax.block_until_ready(params)
    hist["phase2_s"] = time.perf_counter() - t0
    hist["phase2_loss_last"] = float(l2[-1])
    hist["samples_phase1"] = hist["epochs_run"] * steps * cfg.batch
    hist["samples_phase2"] = conf_steps * cfg.batch
    return EltraState(params, feat_mu, feat_sd, y_mu, y_sd, conf_sd), hist


# ------------------------------------------------------------------------------------------------
# Classification metrics (numpy)
# ------------------------------------------------------------------------------------------------
def classification_metrics(probs: np.ndarray, labels: np.ndarray, n_classes: int = N_REG,
                           bins: int = 15) -> dict:
    """probs [M, C], labels [M] -> balanced accuracy, macro-F1 (classes present in the labels),
    log-loss, Brier score (sum over classes), ECE (top label, equal-width bins)."""
    p = np.asarray(probs, np.float64)
    y = np.asarray(labels, np.int64)
    pred = p.argmax(-1)
    present = [c for c in range(n_classes) if (y == c).any()]
    recall = [float((pred[y == c] == c).mean()) for c in present]
    f1 = []
    for c in present:
        tp = float(((pred == c) & (y == c)).sum())
        fp = float(((pred == c) & (y != c)).sum())
        fn = float(((pred != c) & (y == c)).sum())
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    onehot = np.eye(n_classes)[y]
    conf = p.max(-1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return dict(balanced_accuracy=float(np.mean(recall)), macro_f1=float(np.mean(f1)),
                log_loss=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
                brier=float(((p - onehot) ** 2).sum(-1).mean()), ece=float(ece),
                accuracy=float(correct.mean()), n=int(len(y)))


def switch_delay(argmax: np.ndarray, labels: np.ndarray) -> dict:
    """Sequences [S, T]. Protocol: hours from a true regime change to the change of the arg-max.
    For a change at t (labels[t] != labels[t-1]) to regime r, the delay is u - t for the first u
    in the run of r with argmax[u] == r and argmax[u-1] != r (the arg-max switches into r); a
    change whose run ends first is undetected. An arg-max that already sat on r before the change
    did not detect it. Also reported: the time to the first correct arg-max (no switch needed)."""
    a = np.asarray(argmax)
    y = np.asarray(labels)
    delays, missed, first_ok, first_miss = [], 0, [], 0
    for s in range(y.shape[0]):
        ys, as_ = y[s], a[s]
        for t in range(1, len(ys)):
            if ys[t] == ys[t - 1]:
                continue
            d = f = None
            for u in range(t, len(ys)):
                if ys[u] != ys[t]:
                    break
                if f is None and as_[u] == ys[t]:
                    f = u - t
                if as_[u] == ys[t] and as_[u - 1] != ys[t]:
                    d = u - t
                    break
            if d is None:
                missed += 1
            else:
                delays.append(d)
            if f is None:
                first_miss += 1
            else:
                first_ok.append(f)
    n = len(delays) + missed
    return dict(mean_delay_h=float(np.mean(delays)) if delays else float("nan"),
                median_delay_h=float(np.median(delays)) if delays else float("nan"),
                detection_rate=len(delays) / n if n else float("nan"), n_changes=n,
                first_correct_delay_h=float(np.mean(first_ok)) if first_ok else float("nan"),
                first_correct_rate=len(first_ok) / n if n else float("nan"))


def relative(metrics: dict, ref: dict) -> dict:
    """Each metric as a fraction of the reference filter's value."""
    return {k: (metrics[k] / ref[k] if isinstance(ref.get(k), float) and ref[k] not in (0.0,)
                and np.isfinite(ref[k]) else float("nan"))
            for k in metrics if isinstance(metrics[k], float)}


# ------------------------------------------------------------------------------------------------
# Reference forward filter
# ------------------------------------------------------------------------------------------------
VOL_SLICES = 12


def _liq_params(params: EnvParams):
    """Lognormal approximation of an asset's hourly volume (units) given the regime: the
    liquidity level (lognormal, sd liquidity_sd, mean volume_regime) times the mean of 12 slice
    lognormals (sd volume_sd, mean 1), moment-matched."""
    s_l = params.liquidity_sd
    s12 = jnp.log1p(jnp.expm1(params.volume_sd ** 2) / VOL_SLICES)
    mean = jnp.log(params.adv / 24.0)[None, :] + jnp.log(params.volume_regime)[:, None] \
        - 0.5 * s_l ** 2 - 0.5 * s12
    return mean, s_l ** 2 + s12  # [5, N], []


def forward_filter(close, volume, params: EnvParams, rc: RunCfg | None = None,
                   use_volume: bool = True):
    """Posterior P(R_t | bars <= t) [n, 5] of one path (close, volume [n, N]) under the base
    model: regime chain P, per regime r_t ~ N((mu - kappa x_{t-1}) dt, Sigma_i) with Sigma_i =
    sigma_i^2 dt D (rho_i L_i L_i' + (1 - rho_i) I) D, D = diag(vol_mult); jumps ignored. With
    use_volume, also log hourly volume ~ N(m_i, s^2) independently per asset."""
    p = params
    x = jnp.log(close / p.p0)  # [n, N]
    r = jnp.diff(x, axis=0)
    xp = x[:-1]
    N = x.shape[-1]
    D = p.vol_mult
    cov = (p.sigma ** 2 * DT_HOUR)[:, None, None] * (
        p.rho[:, None, None] * jnp.einsum("rak,rbk->rab", p.load, p.load)
        + (1.0 - p.rho)[:, None, None] * jnp.eye(N)[None]) * (D[:, None] * D[None, :])[None]
    chol = jnp.linalg.cholesky(cov)  # [5, N, N]
    logdet = 2.0 * jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)).sum(-1)

    def loglik(rt, xt):
        m = (p.mu[:, None] - p.kappa[:, None] * xt[None, :]) * DT_HOUR  # [5, N]
        z = jax.vmap(lambda c, d: jax.scipy.linalg.solve_triangular(c, d, lower=True))(chol, rt - m)
        return -0.5 * (z ** 2).sum(-1) - 0.5 * logdet - 0.5 * N * math.log(2 * math.pi)

    ll = jax.vmap(loglik)(r, xp)  # [n-1, 5]
    if use_volume:
        lm, lv = _liq_params(p)
        units = jnp.log(jnp.maximum(volume[1:] / close[1:], 1e-30))  # [n-1, N]
        lq = -0.5 * ((units[:, None, :] - lm[None]) ** 2) / lv - 0.5 * jnp.log(2 * math.pi * lv)
        ll = ll + lq.sum(-1)
    logP = p.log_p

    def step(la, l_t):
        prior = jax.scipy.special.logsumexp(la[:, None] + logP, axis=0)
        post = prior + l_t
        return post - jax.scipy.special.logsumexp(post), None

    la0 = jnp.log(jnp.maximum(p.init_probs, 1e-30))
    la0 = la0 - jax.scipy.special.logsumexp(la0)

    def scan_step(la, l_t):
        la2, _ = step(la, l_t)
        return la2, la2

    _, las = jax.lax.scan(scan_step, la0, ll)
    return jnp.exp(jnp.concatenate([la0[None], las], 0)).astype(F32)


def filter_paths(key, n_paths: int, rc: RunCfg, params: EnvParams, n_bars: int, use_volume: bool):
    """Filter posteriors [P, n, 5] and labels [P, n] on paths from `key` (same paths as
    bank_paths with the same key)."""
    cfg = env_config(rc)

    def one(k):
        path, _ = market_path(k, cfg, params, n_bars)
        return forward_filter(path.close, path.volume, params, rc, use_volume), path.regime

    return jax.lax.map(one, jax.random.split(key, n_paths))


__all__ = ["bank_paths", "make_bank", "bank_bars", "fit_normalizer", "train", "predict",
           "classification_metrics", "switch_delay", "relative", "forward_filter", "filter_paths",
           "with_switches", "Normalizer"]
