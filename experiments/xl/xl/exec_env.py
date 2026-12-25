"""The execution study's three environments and its reference rules (docs/exec-study-protocol.md, section 2;
plan, step 2).

All three are the search's market. For one stream and episode they have the same prices, volumes and parent
orders. They differ in the surcharge of the expensive hours and in the hourly signal (`ExecEnv`, `observe`):

    positive  surcharge KAPPA in the hours with z_h = 1,  y_h = z_h  - 1/2 + SIGMA e_h
    negative  the same surcharge,                         y_h = z'_h - 1/2 + SIGMA e_h
    default   none,                                       y_h = 0

z is a 16-hour cycle (eight expensive hours, eight cheap) with one uniform phase per episode, z' the same with
an independent phase. Nobody is shown a phase or z. An episode of one executor:

    o = observe(env, ep.key, H)
    T.run_episode(policy, ep, key, backend, T.task_params(pe, MAX_GROSS), mkt,
                  surcharge=o.surcharge, signal=<what this executor may see>)

An arm may see `o.y`, and F-belief also `o.b`. `o.z` is for the rule with perfect knowledge and for measures.

The reference rules (`reference`, `rule_signal`, `run_reference`) are never trained or tuned again: their
constants are those the sizing chose on `design_a`, read from tools/exec_sizing.json.
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from . import mtask as T

F32 = jnp.float32
TAG_PHASE, TAG_DECOY, TAG_NOISE = 0x50484153, 0x4445434F, 0x4E4F4953
PERIOD = 16  # hours
KAPPA = 80.0  # bp of arrival notional
SIGMA = 2.0  # SD of the signal's noise, on a step of 1
MAX_GROSS = 100.0  # the study's gross cap (protocol, section 2.3): no role in the task
PARTICIPATION = 0.1  # envs_xl default: the most an order may take of a slice's volume
SIZING = Path(__file__).resolve().parents[1] / "tools" / "exec_sizing.json"


# ------------------------------------------------------------------------------------------------
# The hidden cycle and its signal
# ------------------------------------------------------------------------------------------------
def cycle(phase, H):
    """z [H]: 1 in the expensive hours."""
    return (((jnp.arange(H) + phase) % PERIOD) < PERIOD // 2).astype(F32)


def signal(ep_key, H, sigma, informative: bool):
    """(z [H] the true state, y [H] what every arm sees at the start of each hour)."""
    ph = jax.random.randint(jax.random.fold_in(ep_key, TAG_PHASE), (), 0, PERIOD)
    de = jax.random.randint(jax.random.fold_in(ep_key, TAG_DECOY), (), 0, PERIOD)
    z = cycle(ph, H)
    e = jax.random.normal(jax.random.fold_in(ep_key, TAG_NOISE), (H,))
    return z, (z if informative else cycle(de, H)) - 0.5 + sigma * e


def belief(y, sigma):
    """P(expensive now | y_0..y_h): exact Bayes over the PERIOD phases (uniform prior)."""
    H = y.shape[0]
    zs = jax.vmap(lambda p: cycle(p, H))(jnp.arange(PERIOD))  # [P, H]
    # running sums over the hours as a product with a triangular matrix, not jnp.cumsum: on a GPU XLA lowers a
    # cumulative sum to a "tiled scan" and refuses a kernel that holds two of them (the market path has one), which
    # stopped the first E0 ("Only one tiled scan per fusion is currently supported")
    upto = (jnp.arange(H)[:, None] <= jnp.arange(H)[None, :]).astype(F32)  # [H, H]: hour i counts at hour j >= i
    ll = (y[None] * (zs - 0.5) / sigma ** 2) @ upto
    return jnp.sum(jax.nn.softmax(ll, 0) * zs, 0)


# ------------------------------------------------------------------------------------------------
# Environments
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecEnv:
    name: str  # positive | negative | default
    kappa: float = KAPPA  # bp; 0 in the default market and only there
    sigma: float = SIGMA

    def __post_init__(self):
        if self.name not in ("positive", "negative", "default"):
            raise ValueError(f"unknown environment {self.name!r}")
        if (self.name == "default") != (self.kappa == 0) or not self.kappa >= 0 or not self.sigma > 0:
            raise ValueError(f"{self}: kappa is 0 in the default market and positive in the controls; sigma > 0")

    @property
    def control(self) -> bool:
        """Has a surcharge."""
        return self.name != "default"


ENVS = {"positive": ExecEnv("positive"), "negative": ExecEnv("negative"), "default": ExecEnv("default", 0.0)}


class Observed(NamedTuple):
    """One episode's hourly series. The first three as in the plan: `z, y, b = observe(...)[:3]`."""

    z: jax.Array  # [H] 1 in the expensive hours (zeros in the default market). Never an arm's input
    y: jax.Array  # [H] the signal
    b: jax.Array  # [H] belief(y): P(expensive | y so far) if y is taken at its word (zeros in the default)
    surcharge: jax.Array | None  # [H] fractions of arrival notional, for `run_episode`; None: off


def observe(env: ExecEnv, ep_key, H: int) -> Observed:
    if not env.control:
        zero = jnp.zeros(H, F32)
        return Observed(zero, zero, zero, None)
    z, y = signal(ep_key, H, env.sigma, env.name == "positive")
    return Observed(z, y, belief(y, env.sigma), 1e-4 * env.kappa * z)


# ------------------------------------------------------------------------------------------------
# Reference rules
# ------------------------------------------------------------------------------------------------
def two_level(score: Callable, th0, th1, pace, slack, th_low=0.0, part=0.0, stop=0.0) -> T.Policy:
    """Upper level, hourly, per asset: hand down nothing while score > th0 + th1 (hours left / 24) AND
    the order can still afford to wait, i.e. the hours after this one are at least `slack` times those
    the participation cap needs for the remainder at the last hour's volume (and at least one);
    otherwise 1 / min(hours left, pace) of the remainder (pace 24 = passive-first's own R / h). The
    deadline hour works everything (the task's rule). Lower level: passive-first's slices, unchanged.
    `score(MHour)` is a number, high = expensive.
    `th_low, part, stop` make a rule without memory use the order's own remainder as one: while waiting,
    a score at or below th_low sends the fraction `part`; once less than `stop` of the order is left, it is
    sent. So the remainder counts the low readings seen so far. Off with part = 0, stop = 0."""
    low = T.control("passive_first")

    def hour(pc, mh, key):
        left = jnp.maximum(mh.hours_left, 1).astype(F32)
        need = jnp.abs(mh.rem) * mh.close / (PARTICIPATION * jnp.maximum(mh.volume, 1.0))
        wait = (score(mh) > th0 + th1 * left / 24.0) & (left - 1.0 >= jnp.maximum(slack * need, 1.0))
        wait &= jnp.abs(mh.rem) >= stop * jnp.abs(mh.q)
        slow = jnp.where(score(mh) <= th_low, part, 0.0)
        return jnp.where(wait, slow, 1.0 / jnp.minimum(left, pace)), pc, None
    return T.Policy(lambda n: (), hour, low.slice)


# rule -> (its name in exec_sizing.json, its channel there, the series it reads)
SIGNAL_RULES = {"two_level": ("belief", 5, "b"), "memoryless": ("last", 1, "y"), "state": ("state", 8, "z")}
REFERENCES = ("passive_first", "twap", *SIGNAL_RULES)


@functools.lru_cache(maxsize=None)
def constants(path: Path = SIZING) -> dict:
    """{rule: (th0, th1, pace, slack, th_low, part, stop)} as the sizing chose them; refused if the sizing
    was made for another cycle, noise or surcharge than this module's."""
    d = json.loads(Path(path).read_text())
    if (d["period_h"], d["sigma"], d["kappa"]) != (PERIOD, SIGMA, KAPPA):
        raise ValueError(f"{path} is for period {d['period_h']}, sigma {d['sigma']}, kappa {d['kappa']}")
    out = {}
    for rule, (name, channel, _) in SIGNAL_RULES.items():
        c, *par = d["chosen"][name]["rule"]
        if int(c) != channel or len(par) != 7:
            raise ValueError(f"{path}: the rule {name!r} does not read channel {channel}")
        out[rule] = tuple(par)
    return out


def reference(name: str) -> T.Policy:
    """A reference rule: one of SIGNAL_RULES, which reads `MHour.signal[0]` (pass `rule_signal`), or a
    control of `mtask`, which reads no signal."""
    if name in SIGNAL_RULES:
        return two_level(lambda mh: mh.signal[0], *constants()[name])
    return T.control(name)


def rule_signal(name: str, o: Observed) -> jax.Array | None:
    """The one series [H, 1] a reference rule reads; None for a control."""
    return getattr(o, SIGNAL_RULES[name][2])[:, None] if name in SIGNAL_RULES else None


def run_reference(name: str, env: ExecEnv, ep, backend, pe) -> T.EpOut:
    """One episode (vmap for a batch) of a reference rule. The rules draw no random numbers."""
    o = observe(env, ep.key, backend.rc.horizon)
    return T.run_episode(reference(name), ep, jax.random.PRNGKey(0), backend, pe,
                         surcharge=o.surcharge, signal=rule_signal(name, o))[0]


__all__ = ["PERIOD", "KAPPA", "SIGMA", "MAX_GROSS", "PARTICIPATION", "cycle", "signal", "belief", "ExecEnv",
           "ENVS", "Observed", "observe", "two_level", "SIGNAL_RULES", "REFERENCES", "constants", "reference",
           "rule_signal", "run_reference"]
