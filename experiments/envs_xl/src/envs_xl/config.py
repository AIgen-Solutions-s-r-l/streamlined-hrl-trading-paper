"""Static configuration, numeric parameters and presets of the XL environments.

Two kinds of objects:

* ``EnvConfig``: a frozen (hashable) dataclass of *static* choices that fix array shapes and the
  compiled program (number of assets, factors, execution on/off, episode length). It is closed over
  by the environment and never traced.
* ``EnvParams``: a NamedTuple of arrays (a JAX pytree). Everything numeric lives here, including the
  stress-scenario switches, so one compiled ``step`` serves every scenario and a batch of
  environments can be ``vmap``-ped over different parameters (for example, one stress scenario per
  lane).

Provenance of the numbers (see ``docs/decisions/XL.md``):

* ``M2_P`` and ``M2_REGIME`` are the regime chain and the per-regime log-price parameters of the
  AlphaPulse ``MarketDataSimulator`` at commit 7e29554d, as transcribed in
  ``checks/regime_generator.py`` (review item M2). They are not changed here.
* Everything else (factor shares, loadings, common-jump shares, liquidity, impact, stress sizes) is
  an **illustrative simulator setting chosen for XL, not calibrated to any market data**.
"""
from __future__ import annotations

import dataclasses
from typing import NamedTuple

import numpy as np
import jax.numpy as jnp

# ---------------------------------------------------------------- M2 regime process (fixed by item M2)
REGIMES = ("bull", "bear", "sideways", "high-vol", "low-vol")
BULL, BEAR, SIDEWAYS, HIGH_VOL, LOW_VOL = range(5)
HOURS_PER_YEAR = 365 * 24
DT_HOUR = 1.0 / HOURS_PER_YEAR  # market_simulator.py default dt, in years

M2_P = np.array(
    [
        [0.85, 0.05, 0.05, 0.03, 0.02],  # BULL
        [0.03, 0.85, 0.07, 0.03, 0.02],  # BEAR
        [0.10, 0.10, 0.70, 0.05, 0.05],  # SIDEWAYS
        [0.05, 0.10, 0.10, 0.70, 0.05],  # HIGH_VOL
        [0.15, 0.05, 0.15, 0.05, 0.60],  # LOW_VOL
    ]
)
# (mu, sigma, kappa, lambda, mu_J, sigma_J) per regime, code order; rates per year, log-price units.
M2_REGIME = np.array(
    [
        [0.15, 0.4, 0.1, 10.0, 0.02, 0.01],
        [-0.20, 0.6, 0.15, 15.0, -0.03, 0.015],
        [0.0, 0.3, 0.3, 5.0, 0.0, 0.008],
        [0.05, 0.8, 0.05, 25.0, 0.0, 0.025],
        [0.08, 0.2, 0.2, 2.0, 0.01, 0.005],
    ]
)


def stationary_distribution(p: np.ndarray) -> np.ndarray:
    n = p.shape[0]
    a = np.vstack([(p - np.eye(n)).T, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(a, b, rcond=None)
    return pi


# ---------------------------------------------------------------- static configuration
@dataclasses.dataclass(frozen=True)
class EnvConfig:
    """Shape-determining, compile-time choices."""

    n_assets: int = 4
    n_factors: int = 2  # 1 market factor + (n_factors - 1) sector factors
    execution: bool = False  # False: one step = 1 hour; True: one step = 1 execution slice
    n_sub: int = 12  # execution slices per hour (12 -> 5 minutes)
    episode_hours: int = 720  # 30 days
    obs_window: int = 1  # hourly mid log-returns kept in the observation (W x N)
    init_regime: str = "sideways"  # "sideways" (M2 code default) or "stationary"
    structure_seed: int = 0  # seeds the (fixed) loadings, ADV and spread cross-section
    preset: str = "custom"


PRESETS = {
    # name: (n_assets, n_factors)
    "s": (4, 2),
    "m": (20, 3),
    "l": (100, 5),
}


def make_config(preset: str = "s", *, execution: bool = False, **overrides) -> EnvConfig:
    n, k = PRESETS[preset]
    return EnvConfig(n_assets=n, n_factors=k, execution=execution, preset=preset, **overrides)


# ---------------------------------------------------------------- numeric parameters (pytree)
class EnvParams(NamedTuple):
    # regime chain
    log_p: jnp.ndarray  # (5, 5) log of the one-step transition matrix
    init_probs: jnp.ndarray  # (5,)
    # per-regime log-price parameters (M2) and cross-section multipliers
    mu: jnp.ndarray  # (5,) log drift per year
    sigma: jnp.ndarray  # (5,) diffusive vol per sqrt(year)
    kappa: jnp.ndarray  # (5,) mean reversion per year
    lam: jnp.ndarray  # (5,) jump intensity per year (per-asset marginal)
    mu_j: jnp.ndarray  # (5,) log-jump mean
    sig_j: jnp.ndarray  # (5,) log-jump sd
    vol_mult: jnp.ndarray  # (N,) scales sigma and jump sizes of asset a
    # factor structure
    rho: jnp.ndarray  # (5,) share of diffusive variance from common factors
    load: jnp.ndarray  # (5, N, K) loading directions, each row of unit norm
    common_share: jnp.ndarray  # (5,) share of lam coming from common (cross-asset) jumps
    rho_jump: jnp.ndarray  # () correlation of common-jump sizes across assets
    # prices and liquidity
    p0: jnp.ndarray  # (N,) initial price
    adv: jnp.ndarray  # (N,) average daily volume, units of the asset
    half_spread: jnp.ndarray  # (N,) base half spread, fraction of price
    spread_regime: jnp.ndarray  # (5,) multiplier of the half spread
    spread_sd: jnp.ndarray  # () sd of log half-spread noise per asset and hour
    volume_regime: jnp.ndarray  # (5,) multiplier of expected volume
    volume_sd: jnp.ndarray  # () sd of log volume noise per slice
    liquidity_sd: jnp.ndarray  # () sd of the log liquidity level per asset and hour (scales E[volume], depth)
    flow_vol_ref: jnp.ndarray  # () regime-free volatility scale (per sqrt(year)) of the side-flow response
    eta: jnp.ndarray  # () temporary impact: fraction of price per unit of (q / expected slice volume)
    kappa_perm: jnp.ndarray  # (N,) permanent impact: fraction of price per unit of (q / ADV)
    participation: jnp.ndarray  # () max fill per slice as fraction of slice volume
    depth_ratio: jnp.ndarray  # () touch depth as multiple of expected slice volume
    queue_cancel: jnp.ndarray  # () share of the queue ahead cancelled per slice
    flow_adverse: jnp.ndarray  # () sensitivity of side flow to the slice return (adverse selection)
    taker_fee: jnp.ndarray  # () fraction of notional
    maker_fee: jnp.ndarray  # () fraction of notional
    # portfolio
    v0: jnp.ndarray  # () initial cash
    max_gross: jnp.ndarray  # () cap on sum |w|
    ruin_frac: jnp.ndarray  # () episode ends if value < ruin_frac * v0
    # stress and shift scenarios (all off by default; 0/1 switches are floats so they vmap)
    crash_on: jnp.ndarray
    crash_start: jnp.ndarray  # (2,) [lo, hi] hour range for the onset, drawn at reset
    crash_len: jnp.ndarray  # () hours
    crash_regime: jnp.ndarray  # () int regime forced during the episode
    crash_jump: jnp.ndarray  # () mean common log-jump at onset (scaled by vol_mult)
    crash_jump_sd: jnp.ndarray  # () sd of the onset jump
    crash_lam_mult: jnp.ndarray  # () jump-intensity multiplier during the episode
    crash_common: jnp.ndarray  # () common-jump share during the episode
    shift_on: jnp.ndarray
    shift_start: jnp.ndarray  # (2,)
    shift_sigma_mult: jnp.ndarray  # ()
    shift_lam_mult: jnp.ndarray  # ()
    shift_log_p: jnp.ndarray  # (5, 5) transition matrix after the shift
    drought_on: jnp.ndarray
    drought_start: jnp.ndarray  # (2,)
    drought_len: jnp.ndarray  # ()
    drought_k: jnp.ndarray  # () spread x k, depth / k, temporary impact x k
    corr_on: jnp.ndarray
    corr_start: jnp.ndarray  # (2,)
    corr_len: jnp.ndarray  # ()
    corr_rho: jnp.ndarray  # () factor share during the breakdown
    corr_load: jnp.ndarray  # (N, K) loadings during the breakdown


# ---------------------------------------------------------------- illustrative XL settings
# Shares of diffusive variance from the factors, by regime (higher in bear / high-vol).
RHO = np.array([0.40, 0.60, 0.30, 0.70, 0.25])
# Relative factor vols by regime: column 0 market, then sectors (broadcast to K-1 sectors).
FACTOR_VOL_MKT = np.array([1.0, 1.6, 0.9, 2.0, 0.7])
FACTOR_VOL_SEC = np.array([1.0, 0.9, 1.0, 1.2, 0.8])
COMMON_SHARE = np.array([0.2, 0.5, 0.2, 0.5, 0.1])
SPREAD_REGIME = np.array([1.0, 1.5, 1.0, 2.0, 0.8])
VOLUME_REGIME = np.array([1.0, 1.3, 0.8, 1.6, 0.7])


def _loadings(n: int, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Unit-norm loading directions per regime (5, n, k) and a breakdown set (n, k)."""
    beta = rng.uniform(0.6, 1.4, size=n)
    sector = np.arange(n) % max(k - 1, 1)
    raw = np.zeros((n, k))
    raw[:, 0] = beta
    if k > 1:
        raw[np.arange(n), 1 + sector] = rng.uniform(0.5, 1.0, size=n)
    load = np.zeros((5, n, k))
    for i in range(5):
        fv = np.concatenate([[FACTOR_VOL_MKT[i]], np.full(k - 1, FACTOR_VOL_SEC[i])])
        row = raw * fv
        load[i] = row / np.linalg.norm(row, axis=1, keepdims=True)
    # Correlation breakdown: half the assets flip their market loading and sectors are reassigned.
    alt = np.zeros((n, k))
    flip = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    alt[:, 0] = beta * flip
    if k > 1:
        new_sector = rng.permutation(n) % (k - 1)
        alt[np.arange(n), 1 + new_sector] = 1.0
    alt = alt / np.linalg.norm(alt, axis=1, keepdims=True)
    return load, alt


def _persistent(p: np.ndarray, hold_mult: float) -> np.ndarray:
    """Transition matrix whose mean holding times are hold_mult x those of p (same exit law)."""
    q = p.copy()
    stay = np.diag(p)
    new_stay = 1.0 - (1.0 - stay) / hold_mult
    for i in range(p.shape[0]):
        off = p[i].copy()
        off[i] = 0.0
        q[i] = off / off.sum() * (1.0 - new_stay[i])
        q[i, i] = new_stay[i]
    return q


def default_params(cfg: EnvConfig, *, v0: float = 1e7) -> EnvParams:
    n, k = cfg.n_assets, cfg.n_factors
    rng = np.random.default_rng(cfg.structure_seed)
    load, alt = _loadings(n, k, rng)
    if cfg.preset == "s":
        # Every asset has exactly the M2 marginal law (vol multiplier 1).
        vol_mult = np.ones(n)
        adv_notional = np.full(n, 1e9)
    else:
        vol_mult = rng.permutation(np.linspace(0.7, 1.5, n)) if n > 1 else np.ones(1)
        adv_notional = rng.permutation(np.geomspace(1e9, 1e9 / (2.0 * n), n))
    p0 = np.full(n, 100.0)
    adv = adv_notional / p0
    half_spread = np.minimum(1e-4 * np.sqrt(adv_notional.max() / adv_notional), 25e-4)
    if cfg.init_regime == "sideways":
        init = np.eye(5)[SIDEWAYS]
    elif cfg.init_regime == "stationary":
        init = stationary_distribution(M2_P)
    else:
        raise ValueError(cfg.init_regime)
    f = lambda x, dt=jnp.float32: jnp.asarray(x, dtype=dt)  # noqa: E731
    # stress onsets are drawn uniformly in [lo, hi) hours; keep lo < hi for any episode length
    lo = float(min(24.0, cfg.episode_hours / 4))
    window = [lo, float(max(cfg.episode_hours / 2, lo + 1.0))]
    with np.errstate(divide="ignore"):
        log_p = np.log(M2_P)
        shift_log_p = np.log(_persistent(M2_P, 10.0))
    return EnvParams(
        log_p=f(log_p),
        init_probs=f(init),
        mu=f(M2_REGIME[:, 0]),
        sigma=f(M2_REGIME[:, 1]),
        kappa=f(M2_REGIME[:, 2]),
        lam=f(M2_REGIME[:, 3]),
        mu_j=f(M2_REGIME[:, 4]),
        sig_j=f(M2_REGIME[:, 5]),
        vol_mult=f(vol_mult),
        rho=f(RHO),
        load=f(load),
        common_share=f(COMMON_SHARE),
        rho_jump=f(0.8),
        p0=f(p0),
        adv=f(adv),
        half_spread=f(half_spread),
        spread_regime=f(SPREAD_REGIME),
        spread_sd=f(0.25),
        volume_regime=f(VOLUME_REGIME),
        volume_sd=f(0.5),
        liquidity_sd=f(0.25),
        flow_vol_ref=f(0.5),
        eta=f(0.01),
        kappa_perm=f(np.full(n, 0.1)),
        participation=f(0.1),
        depth_ratio=f(0.2),
        queue_cancel=f(0.3),
        flow_adverse=f(1.0),
        taker_fee=f(0.0),
        maker_fee=f(0.0),
        v0=f(v0),
        max_gross=f(1.0),
        ruin_frac=f(0.05),
        crash_on=f(0.0),
        crash_start=f(window),
        crash_len=f(48.0),
        crash_regime=jnp.asarray(BEAR, dtype=jnp.int32),
        crash_jump=f(-0.15),
        crash_jump_sd=f(0.03),
        crash_lam_mult=f(5.0),
        crash_common=f(0.9),
        shift_on=f(0.0),
        shift_start=f(window),
        shift_sigma_mult=f(2.0),
        shift_lam_mult=f(2.0),
        shift_log_p=f(shift_log_p),
        drought_on=f(0.0),
        drought_start=f(window),
        drought_len=f(72.0),
        drought_k=f(5.0),
        corr_on=f(0.0),
        corr_start=f(window),
        corr_len=f(72.0),
        corr_rho=f(0.6),
        corr_load=f(alt),
    )


SCENARIOS = ("base", "crash", "vol_shift", "liquidity_drought", "corr_breakdown", "all")


def with_scenario(params: EnvParams, scenario: str, **kw) -> EnvParams:
    """Select one stress/shift scenario (or "all", or "base" for none); the four switches are set
    explicitly, so the selection replaces any earlier one. Keyword arguments override fields."""
    names = ("crash_on", "shift_on", "drought_on", "corr_on")
    active = {
        "base": (),
        "crash": ("crash_on",),
        "vol_shift": ("shift_on",),
        "liquidity_drought": ("drought_on",),
        "corr_breakdown": ("corr_on",),
        "all": names,
    }[scenario]
    on = {k: jnp.float32(1.0 if k in active else 0.0) for k in names}
    on.update({k: jnp.asarray(v, dtype=getattr(params, k).dtype) for k, v in kw.items()})
    return params._replace(**on)
