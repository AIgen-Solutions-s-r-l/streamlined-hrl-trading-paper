"""Configuration: v1 simulator parameters, scenarios, cost model and experiment scales.

Everything that a reviewer may want to freeze lives here. Values marked "v1" are copied from
AlphaPulse commit 7e29554d (src/alpha_pulse/research/empirical_validation/simulation/
market_simulator.py and comprehensive_validation.py). Values marked "M1 choice" are decisions of
this experiment, recorded in docs/decisions/M1.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import NamedTuple

import numpy as np

# --------------------------------------------------------------------------------------------
# Simulator (v1)
# --------------------------------------------------------------------------------------------
REGIMES = ("bull", "bear", "sideways", "high_vol", "low_vol")  # enum order of MarketRegime
N_REGIMES = len(REGIMES)


class SimParams(NamedTuple):
    """Parameters of MarketDataSimulator, one entry per regime (enum order)."""

    P: np.ndarray  # [5, 5] one-step (1 hour) transition probabilities, rows sum to 1
    drift: np.ndarray  # annual log drift mu(i)
    vol: np.ndarray  # annual volatility sigma(i)
    kappa: np.ndarray  # mean-reversion strength toward log S0
    jump_lambda: np.ndarray  # jumps per year
    jump_mean: np.ndarray  # mean log jump
    jump_std: np.ndarray  # std of log jump
    dt: float  # year fraction per step (1/365/24)
    s0: float  # initial price
    init_regime: int  # index of the initial regime (SIDEWAYS)
    base_volume: float  # 1e6 in the v1 volume formula


def v1_sim_params() -> SimParams:
    """The simulator exactly as v1 used it (`MarketDataSimulator(initial_price=50000.0)`)."""
    return SimParams(
        P=np.array(
            [
                [0.85, 0.05, 0.05, 0.03, 0.02],
                [0.03, 0.85, 0.07, 0.03, 0.02],
                [0.10, 0.10, 0.70, 0.05, 0.05],
                [0.05, 0.10, 0.10, 0.70, 0.05],
                [0.15, 0.05, 0.15, 0.05, 0.60],
            ]
        ),
        drift=np.array([0.15, -0.20, 0.0, 0.05, 0.08]),
        vol=np.array([0.4, 0.6, 0.3, 0.8, 0.2]),
        kappa=np.array([0.1, 0.15, 0.3, 0.05, 0.2]),
        jump_lambda=np.array([10.0, 15.0, 5.0, 25.0, 2.0]),
        jump_mean=np.array([0.02, -0.03, 0.0, 0.0, 0.01]),
        jump_std=np.array([0.01, 0.015, 0.008, 0.025, 0.005]),
        dt=1.0 / 365.0 / 24.0,
        s0=50000.0,
        init_regime=2,
        base_volume=1_000_000.0,
    )


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    return pi / pi.sum()


def model_annual_vol(p: SimParams) -> float:
    """Stationary std of the hourly return, annualized with sqrt(252*24) as v1 did.

    Law of total variance over the stationary regime distribution, ignoring the mean-reversion
    term (kappa*dt*|log S - log S0| is O(1e-5) per hour) and the simple-vs-log difference.
    Fixed by the parameters, so the market-condition transform below does not depend on the path
    (v1 used the realized full-sample std of each path, a look-ahead; see docs/b-leakage-audit.md).
    """
    pi = stationary_distribution(p.P)
    pj = 1.0 - np.exp(-p.jump_lambda * p.dt)  # P(Poisson(lambda dt) > 0)
    mean_i = p.drift * p.dt + pj * p.jump_mean
    var_i = p.vol**2 * p.dt + pj * (p.jump_std**2 + p.jump_mean**2) - (pj * p.jump_mean) ** 2
    m = float(pi @ mean_i)
    var = float(pi @ (var_i + mean_i**2) - m**2)
    return float(np.sqrt(var) * np.sqrt(252 * 24))


# --------------------------------------------------------------------------------------------
# Scenarios: v1's four market conditions, made causal, plus the untransformed simulator
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    name: str
    transform: bool  # False: raw simulator output
    trend: float = 0.0  # annual, added as trend/(252*24) per hour (v1)
    target_vol: float = 0.0  # annual target volatility (v1)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("base", False),
    Scenario("bull", True, 0.02, 0.15),
    Scenario("bear", True, -0.015, 0.25),
    Scenario("sideways", True, 0.001, 0.12),
    Scenario("high_vol", True, 0.005, 0.35),
)


# Bar convention of the transformed scenarios (simulator.apply_condition). "v1" is the frozen
# protocol's: the open can lie outside [low, high]. "consistent": amendment A9's replication.
BARS = ("v1", "consistent")


def check_bars(bars: str) -> str:
    if bars not in BARS:
        raise ValueError(f"bars must be one of {BARS}, got {bars!r}")
    return bars


def scenario_arrays(sim: SimParams, scenarios=SCENARIOS) -> dict[str, np.ndarray]:
    sigma = model_annual_vol(sim)
    return {
        "transform": np.array([s.transform for s in scenarios], dtype=np.float32),
        "scale": np.array([s.target_vol / sigma if s.transform else 1.0 for s in scenarios],
                          dtype=np.float32),
        "trend": np.array([s.trend / (252 * 24) for s in scenarios], dtype=np.float32),
    }


# --------------------------------------------------------------------------------------------
# Execution and cost model (M1 choice, after paper Sec. 5.2 / 6.3 and docs/b-evaluation-plan.md)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CostConfig:
    half_spread: float = 0.0005  # v1 simulator: bid/ask at +-0.1%/2 around close
    fee: float = 0.0010  # 10 bps of notional (B evaluation plan, assumed)
    impact_coef: float = 1.0  # c in c * sigma_bar * participation^gamma (B plan: c = 1, assumed)
    impact_exp: float = 0.5  # square-root impact (B plan)
    cost_multiplier: float = 1.0  # sensitivity 0.5x / 1x / 2x (B plan)


# --------------------------------------------------------------------------------------------
# Environment / agents
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EnvConfig:
    horizon: int = 720  # hourly decision steps per episode (30 days, v1 medium horizon)
    warmup: int = 96  # bars before the first decision (features need <= 48 + ELTRA window 24)
    initial_capital: float = 1_000_000.0  # M1 choice (v1: 100,000); volume read as notional
    max_leverage: float = 1.0  # L_max: long-only, no borrowing by default
    k_spa: int = 24  # SPA decision interval in hours (daily)
    k_taa: int = 4  # tactical decision interval in hours (three-level variant)
    cvar_window: int = 168  # trailing hours for the CVaR term of the portfolio reward
    cvar_beta: float = 0.95  # loss convention, confidence level (item C)
    lambda_risk: float = 0.1  # weight of CVaR_0.95 of trailing hourly losses (per day)
    lambda_dd: float = 0.01  # weight of current drawdown (per day)
    lambda_fees: float = 1.0  # EOA reward weight on fees
    lambda_impact: float = 0.0  # EOA: impact is already inside implementation shortfall
    lambda_speed: float = 1e-4  # EOA: per-hour penalty on the unfilled fraction
    done_tol: float = 1e-4  # a parent order is complete when |remaining notional| / V < tol
    min_trade_units: float = 0.01  # v1 rule baselines: minimum trade (units)


@dataclass(frozen=True)
class EltraConfig:
    window: int = 24  # T
    n_features: int = 50  # d
    hidden: int = 64  # h
    layers: int = 2  # L
    dropout: float = 0.2
    n_regimes: int = N_REGIMES  # M2: the five simulator states
    target_horizon: int = 24  # hours ahead for the return and volatility targets (M1 choice)
    lr: float = 1e-3
    batch: int = 256
    steps: int = 2000  # supervised steps, phase 1
    conf_steps: int = 500  # confidence head steps, phase 2 (separate calibration data)
    train_paths: int = 256
    calib_paths: int = 64
    alpha: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.9995  # per primitive (hourly) step; a level with interval K uses gamma**K
    gae_lambda: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatches: int = 4
    hidden: int = 64
    reward_scale_portfolio: float = 100.0
    reward_scale_execution: float = 1e3  # a full one-shot rebalance costs O(50 bps) -> O(-5)


@dataclass(frozen=True)
class Scale:
    name: str
    seeds: int
    n_envs: int  # parallel environments per run
    env_steps: int  # hourly env-steps per run (all levels share the primitive clock)
    lrs: tuple[float, ...]  # tuning grid, identical for every learned method
    eltra: EltraConfig = field(default_factory=EltraConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    val_paths_per_scenario: int = 64
    test_paths_per_scenario: int = 256
    latency_reps: int = 200


SCALES: dict[str, Scale] = {
    "smoke": Scale(
        name="smoke",
        seeds=2,
        n_envs=16,
        env_steps=16 * 168 * 3,
        lrs=(3e-4,),
        eltra=EltraConfig(steps=60, conf_steps=20, batch=64, train_paths=16, calib_paths=8),
        env=EnvConfig(horizon=168),
        ppo=PPOConfig(epochs=2, minibatches=2),
        val_paths_per_scenario=4,
        test_paths_per_scenario=8,
        latency_reps=20,
    ),
    # Proposed for the protocol; to be frozen by a person (docs/protocol-m1.md).
    "full": Scale(
        name="full",
        seeds=10,
        n_envs=128,  # per run; 217 PPO iterations of 720-h episodes; runs are vmapped
        env_steps=20_000_000,
        lrs=(1e-4, 3e-4, 1e-3),
        eltra=EltraConfig(steps=20_000, conf_steps=5_000, batch=512, train_paths=2048,
                          calib_paths=512),
        val_paths_per_scenario=256,
        test_paths_per_scenario=1024,
    ),
}


def to_dict(obj) -> dict:
    return asdict(obj)


__all__ = [
    "REGIMES", "N_REGIMES", "SimParams", "v1_sim_params", "stationary_distribution",
    "model_annual_vol", "Scenario", "SCENARIOS", "BARS", "check_bars", "scenario_arrays", "CostConfig", "EnvConfig",
    "EltraConfig", "PPOConfig", "Scale", "SCALES", "to_dict", "replace",
]
