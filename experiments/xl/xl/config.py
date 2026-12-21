"""Run configuration of the XL campaign: presets, cadence, scales, split keys.

Reward, PPO and ELTRA hyper-parameters are M1's (`m1/config.py`): XL changes only what N assets
require (docs/protocol-xl.md, "Common design"). Every XL-specific choice is listed in
docs/decisions/XL.md (section of 2026-12-17, "multi-asset agents").
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import jax

from . import paths  # noqa: F401
from m1.config import EltraConfig, EnvConfig as M1Env, PPOConfig  # noqa: E402
from m1.features import FEATURE_LOOKBACK, N_FEATURES  # noqa: E402

XL_SEED = 20261218  # root of every XL key stream (M1 uses 20261217; XL paths are XL's own)
# Disjoint key streams (protocol: training, validation and evaluation paths never overlap).
SPLITS = {"eltra_train": 111, "eltra_calib": 112, "eltra_val": 113, "eltra_test": 114,
          "rl_train": 121, "rl_train_stress": 122, "validation": 131, "eval": 141,
          "norm": 151, "confirm": 161,
          # matched initial pace of the mandate arms (docs/hrl-search.md, amendment A3): the
          # calibration's paths and a second stream for its check, used for nothing else
          "pace_calib": 171, "pace_check": 172}
# The HRL search's confirmation stream (docs/hrl-search.md, section 5). No exploration run may
# use it: `split_key` refuses it, and its key comes only from `xl.confirm.confirm_key(auth)`.
CONFIRM_SPLIT = "confirm"

# The longest ELTRA window of the plan is T = 168, so every XL run uses the warm-up it needs
# (protocol: warmup >= FEATURE_LOOKBACK + T - 1 = 217). One warm-up for all runs keeps every
# arm of every experiment on the same decision bars.
T_MAX = 168
WARMUP = FEATURE_LOOKBACK + T_MAX - 1

# Volume-based columns of m1.features.compute_features (lv, its change, three volume z-scores and
# the volume moving-average spread): removed in ELTRA's second input set (protocol, XL-1).
VOLUME_FEATURES = (4, 5, 43, 44, 45, 46)

# Scenario switches (crash, vol_shift, drought, corr) per condition (envs_xl.with_scenario order).
CONDITIONS = ("base", "crash", "vol_shift", "liquidity_drought", "corr_breakdown", "all")
SWITCHES = {"base": (0, 0, 0, 0), "crash": (1, 0, 0, 0), "vol_shift": (0, 1, 0, 0),
            "liquidity_drought": (0, 0, 1, 0), "corr_breakdown": (0, 0, 0, 1),
            "all": (1, 1, 1, 1)}


def split_key(split: str, root: int = XL_SEED) -> jax.Array:
    if split == CONFIRM_SPLIT:
        raise PermissionError("the confirmation stream is reserved: use "
                              "xl.confirm.confirm_key(auth) after open_confirmation(...)")
    return jax.random.fold_in(jax.random.PRNGKey(root), SPLITS[split])


@dataclass(frozen=True)
class RunCfg:
    """Static configuration of one (preset, cadence) cell: shapes and the compiled program."""

    preset: str = "m"  # envs_xl preset: s (4 assets), m (20), l (100)
    execution: bool = False  # False: hourly execution slice; True: 12 five-minute slices
    horizon: int = 720  # hourly decision steps per episode (M1)
    warmup: int = WARMUP
    n_envs: int = 128  # environments per PPO iteration (M1)
    hidden: int = 64  # policy hidden size (M1); the capacity control of XL-5 raises it
    eoa_assets: int = 0  # assets per environment kept in the EOA's PPO batch (0 = all)
    m1env: M1Env = field(default_factory=M1Env)  # reward weights, intervals, tolerances (M1)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    eltra_chunk: int = 8192  # ELTRA windows evaluated at once (memory bound only)
    market_chunk: int = 32  # episodes per chunk of the market pass (memory bound only)
    unroll: int = 1  # unroll of the 12-slice scan (XL-0 measures 1 vs 12; same numbers)

    @property
    def n_sub(self) -> int:
        return 12 if self.execution else 1

    @property
    def mode(self) -> str:
        return "5min" if self.execution else "hourly"

    def n_bars(self) -> int:
        return self.warmup + self.horizon + 1


def n_assets(preset: str) -> int:
    from envs_xl import PRESETS  # noqa: PLC0415
    return PRESETS[preset][0]


EOA_PPO_BUDGET = 2_000_000  # EOA decisions per PPO update (bounds the recurrent update's memory)


def eoa_assets_for(preset: str, execution: bool, n_envs: int, horizon: int,
                   budget: int = EOA_PPO_BUDGET) -> int:
    """Assets per environment in the EOA's PPO batch: all of them unless the batch would exceed
    `budget` decisions per update. A random subset of assets is drawn per environment and update;
    every asset still acts in the environment. The recurrent EOA's update back-propagates through
    whole episodes (12 x 720 steps at 5 minutes), so its cost and memory grow with the number of
    asset sequences (docs/decisions/XL.md)."""
    n = n_assets(preset)
    per_asset = n_envs * horizon * (12 if execution else 1)
    return int(min(n, max(1, budget // per_asset)))


@dataclass(frozen=True)
class Scale:
    name: str
    seeds: int
    n_envs: int
    horizon: int
    fit_ticks: int  # simulated hours per fit (protocol: 5M)
    checkpoints: tuple[float, ...]  # fractions of fit_ticks evaluated on validation paths
    val_episodes: int
    eval_sets: int
    eval_episodes: int  # per condition and path set
    ppo: PPOConfig = field(default_factory=PPOConfig)
    # XL-1
    eltra_years_train: float = 8.0
    eltra_years_eval: float = 2.0
    eltra_epochs: int = 15
    eltra_patience: int = 2
    eltra_batch: int = 512
    eltra_val_windows: int = 16384
    eltra_calib_paths: int = 8
    eltra_conf_steps: int = 2000
    eltra_seeds_diag: int = 3
    lr_check_ticks: int = 1_000_000
    ext_ticks: int = 10_000_000  # XL-5 extension
    ext_seeds: int = 3
    latency_reps: int = 200
    cache_dtype: str = "float16"


SCALES = {
    "smoke": Scale(name="smoke", seeds=2, n_envs=4, horizon=48, fit_ticks=4 * 48 * 2,
                   checkpoints=(0.5, 1.0), val_episodes=4, eval_sets=2, eval_episodes=4,
                   ppo=PPOConfig(epochs=1, minibatches=2),
                   eltra_years_train=0.02, eltra_years_eval=0.01, eltra_epochs=2,
                   eltra_patience=1, eltra_batch=64, eltra_val_windows=512,
                   eltra_calib_paths=2, eltra_conf_steps=5, eltra_seeds_diag=2,
                   lr_check_ticks=4 * 48, ext_ticks=4 * 48, ext_seeds=1, latency_reps=10),
    "full": Scale(name="full", seeds=5, n_envs=128, horizon=720, fit_ticks=5_000_000,
                  checkpoints=(0.2, 0.5, 1.0), val_episodes=64, eval_sets=3, eval_episodes=200),
}


def run_cfg(scale: Scale, preset: str, execution: bool, **kw) -> RunCfg:
    m1env = M1Env(horizon=scale.horizon, warmup=WARMUP)
    rc = RunCfg(preset=preset, execution=execution, horizon=scale.horizon, n_envs=scale.n_envs,
                m1env=m1env, ppo=scale.ppo)
    rc = replace(rc, eoa_assets=eoa_assets_for(preset, execution, scale.n_envs, scale.horizon))
    return replace(rc, **kw)


def eltra_cfg(h: int, T: int, **kw) -> EltraConfig:
    return EltraConfig(window=T, hidden=h, **kw)


__all__ = ["XL_SEED", "SPLITS", "CONFIRM_SPLIT", "WARMUP", "T_MAX", "VOLUME_FEATURES", "CONDITIONS", "SWITCHES",
           "split_key", "RunCfg", "Scale", "SCALES", "run_cfg", "eltra_cfg", "n_assets",
           "eoa_assets_for", "EltraConfig", "PPOConfig", "M1Env", "FEATURE_LOOKBACK",
           "N_FEATURES"]
