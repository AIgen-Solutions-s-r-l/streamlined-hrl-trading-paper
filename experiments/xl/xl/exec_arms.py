"""The execution study's five arms (docs/exec-study-protocol.md, sections 3 and 4; plan, step 3).

    H         the hourly share per asset, then the market and passive shares per slice and asset
    F         the market and passive shares per slice and asset
    H-fixed   H's upper level; the slices are passive-first's
    F-belief  F with the exact belief b as one more input
    H-free    H without starting offsets (and with H's keys, `exec_streams.ARM_INDEX`)

They are configurations of `xl/marms.py`. `make_arm` builds one, `make_update` and `make_eval` run it in one of
the three environments (`xl/exec_env.py`). An arm is shown what `shown` returns and nothing else of the
environment's hidden series: the signal y, and for F-belief b.

A start is {"H": {"up0": [share], "lo": [market, passive]}, "F": {"f": [market, passive]}, "H-fixed": {"up0": [share]}}:
what is added to the actors' biases before training (section 4.3). F-belief takes F's offsets, H-free none. The
study's start comes from the pace calibrations (`exec_pace.start_that_applies`); `NO_OFFSETS` is the zero one.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import exec_env as X
from . import marms as MA
from . import mtask as T

HORIZONS_H = (1.625, 5.628, 19.496)  # the grid's T, hours (section 4.1)
NO_OFFSETS = {"H": {"up0": [0.0], "lo": [0.0, 0.0]}, "F": {"f": [0.0, 0.0]}, "H-fixed": {"up0": [0.0]}}
# study arm -> (arm of marms, H's options, F's options)
KINDS = {"H": ("H", {}, {}), "F": ("F", {}, {}), "H-fixed": ("H", dict(lower="passive_first"), {}),
         "F-belief": ("F", {}, dict(belief=True)), "H-free": ("H", {}, {})}


def study_cfg(name: str, horizon_h: float, **shared) -> MA.ArmsCfg:
    """The configuration of a study arm at one horizon of the grid. `shared`: other `marms.Shared` fields
    (smoke scale: `n_envs`, `ppo`)."""
    if horizon_h not in HORIZONS_H:
        raise ValueError(f"the horizon must be one of {HORIZONS_H} h: {horizon_h}")
    fixed = dict(signal=1, horizon_h=horizon_h, init_pace="default" if name == "H-free" else "given")
    if set(shared) & set(fixed):
        raise ValueError(f"fixed by the study: {sorted(set(shared) & set(fixed))}")
    _, h, f = KINDS[name]
    cfg = MA.ArmsCfg(MA.Shared(**fixed, **shared), MA.HCfg(lower_full=True, mask_done=True, **h), MA.FCfg(**f))
    cfg.check()
    return cfg


def offsets(name: str, start: dict) -> dict | None:
    """The part of a start that an arm takes: H, F and H-fixed their own, F-belief F's, H-free none."""
    want = {"H": {"up0": 1, "lo": 2}, "F": {"f": 2}, "H-fixed": {"up0": 1}}
    if set(start) != set(want) or not all(MA._valid_offsets(start[a], w) for a, w in want.items()):
        raise ValueError(f"not a start (finite offsets within {MA.PACE_BOUND} for {want}): {start}")
    if name == "H-free":
        return None
    return dict(start["F" if name == "F-belief" else name])


def make_arm(name: str, n: int, horizon_h: float, start: dict, **shared) -> MA.Arm:
    """A study arm for n assets. `start` is the study's one start, whatever the arm (`offsets`). A calibration
    may give `arm._replace(offsets=...)` traced values."""
    h, f, _ = MA.make_arms(study_cfg(name, horizon_h, **shared), n)
    return (h if KINDS[name][0] == "H" else f)._replace(offsets=offsets(name, start))


# ------------------------------------------------------------------------------------------------
# An arm in an environment
# ------------------------------------------------------------------------------------------------
def shown(arm: MA.Arm, o: X.Observed) -> jax.Array:
    """[H, 1 or 2]: the hourly series the arm sees: y, and for F-belief b."""
    return jnp.stack((o.y, o.b)[:arm.signal_dim()], -1)


def runner(env: X.ExecEnv, arm: MA.Arm):
    """`mtask.run_episode` in `env`, with the surcharge booked and `arm`'s signal shown."""
    if not arm.signal_dim():
        raise ValueError("this arm reads no signal: not an arm of the study")

    def run(pol, ep, key, backend, pe, mkt=None, tape="mandate"):
        o = X.observe(env, ep.key, backend.rc.horizon)
        return T.run_episode(pol, ep, key, backend, pe, mkt, tape, surcharge=o.surcharge, signal=shown(arm, o))
    return run


def _check_params(pe) -> None:
    if float(pe.max_gross) != X.MAX_GROSS:
        raise ValueError(f"the study's gross cap is {X.MAX_GROSS}: pass mtask.task_params(pe, exec_env.MAX_GROSS)")


def make_update(arm: MA.Arm, env: X.ExecEnv, backend, pe):
    """As `marms.make_update`, in `env`: update(params, opt, ep [E], policy_key, u, lr) -> (params, opt, log)."""
    _check_params(pe)
    return MA._make_update(arm, backend, pe, "mandate", runner(env, arm))


def make_eval(arm: MA.Arm, env: X.ExecEnv, backend, pe):
    """As `marms.make_eval`, in `env`: evaluate(params, ep [E], key) -> EpOut [E], deterministic policy."""
    _check_params(pe)
    return MA.make_eval(arm, backend, pe, runner=runner(env, arm))


__all__ = ["HORIZONS_H", "NO_OFFSETS", "KINDS", "study_cfg", "offsets", "make_arm", "shown", "runner",
           "make_update", "make_eval"]
