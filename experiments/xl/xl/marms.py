"""Arms of the HRL search's mandate task (docs/hrl-search.md, section 4.4): H and F.

H, the hierarchical agent (the family exploration may vary). Upper levels decide, per asset, the
share of the remaining parent to work (the top level at its cadence, each level below a share of
what the level above allotted; the last upper level is hourly and sets the hour's quantity). They
see every asset's remaining parent, the time to the deadline, the portfolio state and the market
inputs. The lowest level acts at every 5-minute slice, per asset with shared weights (as XL's
EOA): it sees the hour's quantity and its remainder, the slice observations and its asset's market
inputs, and sets the market and passive shares of the hour's remainder. Default: one hourly upper
level (two levels), M1's GRU actor-critic at every level.

F, the flat comparator (fixed rules). At every slice, per asset with shared weights (where H's
lowest level shares them), the market and passive shares of the asset's whole remaining parent.
It sees, at every slice, the union of what H's levels see: the slice level's observation of its
asset (without H's own hourly quantity, which is H's decision, not an input) plus the upper levels'
hourly observation held through the hour, plus a one-hot of its asset (H's upper level knows which
asset is which by position; F's shared network would not without it). So F never sees less than H
(tested). Its hidden size is set so that its trainable parameters are within +-5 % of H's (all
levels). Same reward, settlement, deadline override, action scaling and passive availability as H;
the same simulated hours per fit, tuning grid, selection rule and seeds (`Shared`).

Reward of the executing level (H's lowest level and F alike), per slice and asset with an active
parent: -(cost + w_t timing) / V_ref x scale - lambda_speed |remaining| / |q|, where cost and
timing are that slice's parts of the parent's shortfall (section 4.3) and the settlement's parts
are added at the deadline's last slice. w_t = 1 is the shortfall itself (the programme's reward);
`Shared` makes the weights configuration, applied to both arms. An upper level's reward is the
sum of the executing level's rewards over its period. PPO: m1.ppo, every level separately, GAE
with gamma ** (hours per decision), a parent's end is a terminal state for the executing level
and a directive's deadline for the upper levels.

Change parity (section 4.4): every field of `Shared` applies to H and F alike by construction;
`parity_list` prints each field, its programme default, its value, and how each arm received it.

Options of the execution study (docs/exec-study-protocol.md, section 3), all off by default: the hourly
signal (`Shared.signal`, `FCfg.belief`), the advantage horizon in hours (`Shared.horizon_h`), H's slice level
with F's information (`HCfg.lower_full`), finished assets out of H's upper update (`HCfg.mask_done`), H with
passive-first's slices (`HCfg.lower`) and starting offsets handed in by the caller for either arm
(`init_pace = "given"`, `Arm.offsets`). `xl/exec_arms.py` builds the study's five arms from them. A surcharge
(`Steps.state`) enters the reward whenever the episode has one.
"""
from __future__ import annotations

import dataclasses
import math
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import paths  # noqa: F401
from m1 import ppo as ppo_mod  # noqa: E402
from m1.nets import gaussian_entropy, gaussian_logp, gru_init, sample_action  # noqa: E402

from .arms import SplitObs, gru_step_pre, n_params  # noqa: E402
from .config import N_FEATURES, PPOConfig  # noqa: E402
from . import mtask as T  # noqa: E402

F32 = jnp.float32
TINY = 1e-12
INPUTS = {"feats": N_FEATURES, "eltra": 8, "none": 1}
SKB_DIM = INPUTS["eltra"]
NETS = ("gru", "mlp")
PARAM_TOL = 0.05
LAMBDA_CLOCKS = ("hour", "decision")
DISCOUNTS = ("gamma", "none")
INIT_PACES = ("common", "matched", "default", "given")
LOWERS = ("learned", "passive_first")
UPPER_HORIZON_H = 19.496  # hours: H's levels above the one that sends orders, when `horizon_h` is set
F_EMBEDDINGS = ("joint", "split")
PACE_FILE = Path(__file__).with_name("pace_calibration.json")  # A3's matched pace
PACE_COMMON_FILE = Path(__file__).with_name("pace_common.json")  # A5's common reference pace


# ------------------------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Shared:
    """Everything that is not the hierarchy itself; applies to H and F alike."""

    inputs: str = "feats"  # market inputs per asset: M1's 50 standardized features, ELTRA, none
    net: str = "gru"  # network type of every level: M1's GRU actor-critic, or a feed-forward MLP
    reward_timing: float = 1.0  # weight of the timing part in the reward (1: the shortfall)
    reward_scale: float = 1e4  # reward per unit of shortfall / V_ref (1e4: bp of the reference)
    lambda_speed: float = 0.0  # per-slice penalty on |remaining| / |q|
    lrs: tuple[float, ...] = (1e-4, 3e-4, 1e-3)  # tuning grid (M1's three rates)
    fit_hours: int = 10_000_000  # simulated hours per fit (section 8.2, row 3)
    n_envs: int = 128  # environments per PPO iteration
    slice_assets: int = 0  # asset sequences per environment in the slice level's PPO batch (0: all)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    # Attribution controls (docs/hrl-search.md, amendments A3 and A5; review 3, findings 5-7, 9).
    # Each is one value used by both arms; the first four defaults are those of every cycle.
    init_pace: str = "matched"  # "matched" (A3): H's actor biases set by the committed calibration
    #   (xl/pace_calibration.json) so that untrained H and untrained F realise the same market
    #   and passive fills in each directive's first hour; F keeps zero offsets; H's hour level
    #   saturates (A5). "common" (A5, built, NOT adopted): both arms' biases set by
    #   xl/pace_common.json against one fixed reference rule (pace.REFERENCE), H's upper levels at
    #   a rung of pace.UPPER_RUNGS; no configuration passed its predeclared acceptance, so the
    #   runner refuses it everywhere until the author decides. "default": none. "given": the
    #   caller's, in `Arm.offsets`, for either arm (the execution study); refused without them
    lambda_clock: str = "hour"  # "hour": GAE lambda is ppo.gae_lambda per hour at every level
    #   (lambda ** (1/12) per slice, lambda ** c per c-hour decision); "decision": per decision
    discount: str = "gamma"  # "gamma": ppo.gamma per hour; "none": undiscounted shortfall
    tuning_seed: int = 900  # the learning-rate check's seed, never an assessment seed; -1: the
    #   first assessment seed is tuned and assessed (as before A3)
    validation_controls: bool = True  # every control on the validation set too; the final and
    #   the validation-selected checkpoints evaluated and reported separately
    fixed_pace: bool = True  # the fixed-pace control family (mtask.FIXED_PACE) is run
    passive: bool = True  # False: both arms send market orders only
    queue_reset: bool = False  # True: a resting order loses its queue position when the mid moves
    # the execution study's (off: the search's arms)
    signal: int = 0  # 1: every arm reads the hour's signal y, column 0 of `MHour.signal`
    horizon_h: float = 0.0  # > 0: the advantage estimator's horizon T in hours at the level that sends
    #   orders, lambda = exp(-(hours per decision) / T); the levels above it keep UPPER_HORIZON_H.
    #   Then `lambda_clock` and ppo.gae_lambda are not used


@dataclass(frozen=True)
class HCfg:
    """The hierarchy itself (H only)."""

    cadences: tuple[int, ...] = (1,)  # hours per decision of each upper level, top first; the last
    #                                    is 1 (hourly), each divides the one above and 24
    upper_hidden: tuple[int, ...] = (64,)
    lower_hidden: int = 64
    # the execution study's (off: the search's arms)
    lower: str = "learned"  # "passive_first": no slice level is learned; the slices follow that control's
    #   rule, without the learned arms' deadline floor (H-fixed)
    lower_full: bool = False  # True: the slice level also sees its asset's identity and the signal, as F
    mask_done: bool = False  # True: in the upper levels, an asset with nothing to hand down is no decision:
    #   its coordinate leaves the likelihood, and an hour without any leaves the policy mask


@dataclass(frozen=True)
class FCfg:
    hidden: int = 0  # 0: matched to H's parameter count (within PARAM_TOL)
    # stronger flat challengers (amendment A3; review 3, findings 6 and "checks that held"):
    embedding: str = "joint"  # "split": separate per-asset (slice) and global (hourly) embeddings,
    #   half of the hidden width each, so F's local capacity is not diluted by one projection
    compute_matched: bool = False  # True: F takes as many optimizer steps per batch as H's levels
    #   together (its PPO epochs times the number of H's levels)
    belief: bool = False  # True: F also reads column 1 of `MHour.signal`, P(expensive) (F-belief)


@dataclass(frozen=True)
class ArmsCfg:
    shared: Shared = field(default_factory=Shared)
    h: HCfg = field(default_factory=HCfg)
    f: FCfg = field(default_factory=FCfg)

    def check(self) -> None:
        s, h = self.shared, self.h
        if s.inputs not in INPUTS:
            raise ValueError(f"inputs must be one of {tuple(INPUTS)}")
        if s.net not in NETS:
            raise ValueError(f"net must be one of {NETS}")
        if not h.cadences or h.cadences[-1] != 1 or len(h.upper_hidden) != len(h.cadences):
            raise ValueError("H's upper levels: the last cadence is 1 hour, one hidden size each")
        for a, b in zip(h.cadences[:-1], h.cadences[1:]):
            if a % b or a <= b:
                raise ValueError(f"cadences must decrease, each dividing the one above: {a} h, {b} h")
        if 24 % h.cadences[0]:
            raise ValueError("the top cadence must divide 24 hours (directives are daily)")
        for name, v, allowed in (("init_pace", s.init_pace, INIT_PACES),
                                 ("lambda_clock", s.lambda_clock, LAMBDA_CLOCKS),
                                 ("discount", s.discount, DISCOUNTS), ("h.lower", h.lower, LOWERS),
                                 ("f.embedding", self.f.embedding, F_EMBEDDINGS)):
            if v not in allowed:
                raise ValueError(f"{name} must be one of {allowed}: {v!r}")
        for name in ("validation_controls", "fixed_pace", "passive", "queue_reset"):
            if not isinstance(getattr(s, name), bool):
                raise ValueError(f"shared.{name} must be a bool")
        for name, v in (("f.compute_matched", self.f.compute_matched), ("f.belief", self.f.belief),
                        ("h.lower_full", h.lower_full), ("h.mask_done", h.mask_done)):
            if not isinstance(v, bool):
                raise ValueError(f"{name} must be a bool")
        if isinstance(s.signal, bool) or s.signal not in (0, 1):
            raise ValueError(f"shared.signal must be 0 or 1: {s.signal!r}")
        if self.f.belief and not s.signal:
            raise ValueError("f.belief needs shared.signal = 1")
        if isinstance(s.horizon_h, bool) or not (math.isfinite(s.horizon_h) and s.horizon_h >= 0):
            raise ValueError(f"shared.horizon_h must be finite and >= 0: {s.horizon_h!r}")
        if h.lower != "learned" and not s.passive:
            raise ValueError("passive-first's slices need passive orders")
        if not (isinstance(s.tuning_seed, int) and -1 <= s.tuning_seed < 1_000_000):
            raise ValueError("shared.tuning_seed is an exploration seed, or -1")
        if not isinstance(s.slice_assets, int) or isinstance(s.slice_assets, bool) \
                or s.slice_assets < 0:
            raise ValueError(f"shared.slice_assets must be an integer >= 0: {s.slice_assets!r}")

    def check_n(self, n: int) -> None:
        """Checks that need the number of assets (review 3, finding 11)."""
        self.check()
        if not 0 <= self.shared.slice_assets <= n:
            raise ValueError(f"shared.slice_assets must lie in [0, {n}]: {self.shared.slice_assets}")


STUDY_FIELDS = {"shared": ("signal", "horizon_h"), "h": ("lower", "lower_full", "mask_done"), "f": ("belief",)}


def cfg_to_dict(cfg: ArmsCfg) -> dict:
    """Every field; the execution study's only where set, so the search's configurations keep the
    dictionaries and digests of their committed records."""
    d = dataclasses.asdict(cfg)
    base = dataclasses.asdict(ArmsCfg())
    for part, names in STUDY_FIELDS.items():
        for k in names:
            if d[part][k] == base[part][k]:
                del d[part][k]
    return d


def cfg_from_dict(d: dict | None) -> ArmsCfg:
    """{"shared": {...}, "h": {...}, "f": {...}}; missing fields keep the programme defaults."""
    d = d or {}
    sh = dict(d.get("shared", {}))
    if "ppo" in sh:
        sh["ppo"] = PPOConfig(**sh["ppo"])
    if "lrs" in sh:
        sh["lrs"] = tuple(sh["lrs"])
    hc = dict(d.get("h", {}))
    for k in ("cadences", "upper_hidden"):
        if k in hc:
            hc[k] = tuple(hc[k])
    cfg = ArmsCfg(Shared(**sh), HCfg(**hc), FCfg(**d.get("f", {})))
    cfg.check()
    return cfg


def mkt_dim(cfg: ArmsCfg, skb_dim: int = SKB_DIM) -> int:
    """Market inputs per asset. `skb_dim`: ELTRA's output size (8 in the simulator's five regimes;
    9 for the replay's six causal classes, `real_inputs.skb_dim`)."""
    return skb_dim if cfg.shared.inputs == "eltra" else INPUTS[cfg.shared.inputs]


# ------------------------------------------------------------------------------------------------
# Observations, as named parts (the information test compares them by name)
# ------------------------------------------------------------------------------------------------
def _frac(x, q):
    return jnp.where(q != 0, jnp.abs(x) / jnp.maximum(jnp.abs(q), TINY), 0.0)


def signal_parts(mh: T.MHour, d: int) -> list[tuple[str, jax.Array]]:
    """The hour's global signal, d columns: none, y, or y and the belief. An episode that shows an arm more
    or fewer columns than it reads is refused."""
    if not d:
        return []
    if mh.signal is None or mh.signal.shape != (d,):
        raise ValueError(f"this arm reads {d} signal column(s), the episode shows "
                         f"{None if mh.signal is None else mh.signal.shape}")
    return [("signal", mh.signal[:1]), ("belief", mh.signal[1:2])][:d]


def upper_parts(mh: T.MHour, horizon: int, allot=None, signal: int = 0) -> list[tuple[str, jax.Array]]:
    """What an upper level of H sees at the hour start (per-asset parts [N, d], global [d]).
    `allot` [N]: what the level above allotted (H's own decision; None for the top level). `signal`: the
    signal columns the arm reads."""
    act = mh.active.astype(F32)
    sg = jnp.sign(mh.q)
    move = jnp.where(mh.active, 100.0 * sg * jnp.log(mh.mid / mh.B), 0.0)
    col = lambda x: x[:, None]  # noqa: E731
    parts = [("active", col(act)), ("side", col(sg)), ("rem_frac", col(_frac(mh.rem, mh.q))),
             ("size", col(10.0 * jnp.abs(mh.q) * mh.B / jnp.maximum(mh.v_ref, TINY))),
             ("rem_vs_volume", col(jnp.log1p(jnp.abs(mh.rem) * mh.close
                                             / jnp.maximum(mh.volume, 1.0)))),
             ("move_bp", col(move)), ("sigma", col(100.0 * mh.sigma)), ("ret", col(100.0 * mh.ret)),
             ("half_spread", col(1e4 * mh.half_spread)), ("weights", col(mh.weights)),
             ("mkt", mh.mkt),
             ("hours_left", (mh.hours_left / 24.0)[None].astype(F32)),
             ("is_dl", mh.is_dl[None].astype(F32)), ("time", (mh.h / horizon)[None].astype(F32)),
             ("cash_w", mh.cash_w[None])]
    if allot is not None:
        parts.append(("allot", col(_frac(allot, mh.q))))
    return parts + signal_parts(mh, signal)


def lower_parts(ms: T.MSlice, L: int, full: bool = False, signal: int = 0) -> list[tuple[str, jax.Array]]:
    """What H's slice level sees for each asset [N, d]; `full`: with the asset's identity and the signal."""
    mh = ms.hour
    n = ms.rem.shape[0]
    sg = jnp.sign(mh.q)
    col = lambda x: x[:, None]  # noqa: E731
    bc = lambda x: jnp.broadcast_to(jnp.asarray(x, F32), (n,))[:, None]  # noqa: E731
    move = jnp.where(mh.active, 100.0 * sg * jnp.log(ms.mid / mh.B), 0.0)
    more = [("asset_id", jnp.eye(n, dtype=F32))] + [(k, jnp.broadcast_to(v, (n, 1)))
                                                    for k, v in signal_parts(mh, signal)] if full else []
    return [("qty_h", col(_frac(ms.qty_h, mh.q))), ("rem_h", col(_frac(ms.rem_h, mh.q))),
            ("rem_frac", col(_frac(ms.rem, mh.q))), ("side", col(sg)),
            ("active", col(mh.active.astype(F32))), ("hours_left", bc(mh.hours_left / 24.0)),
            ("is_dl", bc(mh.is_dl)), ("slice", bc(ms.j / L)), ("sub_ret", col(100.0 * ms.sub_ret)),
            ("volume", col(jnp.log(jnp.maximum(ms.volume, 1e-6)))),
            ("half_spread", col(1e4 * ms.half_spread)), ("move_bp", col(move)),
            ("size", col(10.0 * jnp.abs(mh.q) * mh.B / jnp.maximum(mh.v_ref, TINY))),
            ("sigma", col(100.0 * mh.sigma)), ("ret", col(100.0 * mh.ret)), ("mkt", mh.mkt)] + more


H_DECISIONS = ("qty_h", "rem_h", "allot")  # H's own decisions, not information F lacks


def f_step_parts(ms: T.MSlice, L: int) -> list[tuple[str, jax.Array]]:
    n = ms.rem.shape[0]
    return ([(k, v) for k, v in lower_parts(ms, L) if k not in H_DECISIONS]
            + [("asset_id", jnp.eye(n, dtype=F32))])


def f_hourly_parts(mh: T.MHour, horizon: int, signal: int = 0) -> list[tuple[str, jax.Array]]:
    return upper_parts(mh, horizon, None, signal)


def signal_dim(cfg: ArmsCfg, arm: str) -> int:
    """Signal columns the arm "H" or "F" reads: 0 none, 1 y, 2 y and the belief."""
    return cfg.shared.signal + int(arm == "F" and cfg.f.belief)


def flat(parts) -> jax.Array:
    return jnp.concatenate([v.reshape(-1) for _, v in parts])


def per_asset(parts) -> jax.Array:
    return jnp.concatenate([v for _, v in parts], -1)


def obs_dims(cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> dict:
    """Input sizes: {'up<i>': d, 'lo': d, 'f_step': d, 'f_hourly': d}, from the builders."""
    m = mkt_dim(cfg, skb_dim)
    z = jnp.zeros(n, F32)
    one = jnp.float32(1.0)
    mh = T.MHour(h=jnp.int32(1), fresh=jnp.bool_(False), hours_left=jnp.int32(1),
                 is_dl=jnp.bool_(False), active=z > 0, q=z + 1, B=z + 1, rem=z, v_ref=one, pos=z,
                 px=z + 1, mid=z + 1, value=one, weights=z, cash_w=one, half_spread=z, close=z + 1,
                 volume=z + 1, sigma=z, ret=z, mkt=jnp.zeros((n, m), F32))
    ms = T.MSlice(j=jnp.int32(0), hour=mh, rem=z, qty_h=z, rem_h=z, pos=z, px=z + 1, mid=z + 1,
                  value=one, sub_ret=z, volume=z + 1, half_spread=z)
    sh, sf = signal_dim(cfg, "H"), signal_dim(cfg, "F")
    mh = mh._replace(signal=jnp.zeros(sh, F32))
    d = {f"up{i}": flat(upper_parts(mh, 168, None if i == 0 else z, sh)).shape[0]
         for i in range(len(cfg.h.cadences))}
    d["lo"] = per_asset(lower_parts(ms._replace(hour=mh), 12, cfg.h.lower_full, sh)).shape[1]
    d["f_step"] = per_asset(f_step_parts(ms, 12)).shape[1]
    d["f_hourly"] = flat(f_hourly_parts(mh._replace(signal=jnp.zeros(sf, F32)), 168, sf)).shape[0]
    return d


# ------------------------------------------------------------------------------------------------
# Networks: M1's GRU actor-critic, or a feed-forward variant with the same heads
# ------------------------------------------------------------------------------------------------
def _dense(key, din, dout, scale):
    w = jax.nn.initializers.orthogonal(scale)(key, (din, dout), F32)
    return dict(w=w, b=jnp.zeros((dout,), F32))


def net_init(key, kind: str, d_in: int, d_act: int, hidden: int) -> dict:
    if kind == "gru":
        return gru_init(key, d_in, d_act, hidden)
    k = jax.random.split(key, 5)
    s = jnp.sqrt(2.0)
    return dict(emb=_dense(k[0], d_in, hidden, s), h1=_dense(k[1], hidden, hidden, s),
                a=_dense(k[2], hidden, d_act, 0.01), c1=_dense(k[3], hidden, hidden, s),
                c2=_dense(k[4], hidden, 1, 1.0), log_std=jnp.zeros((d_act,), F32))


def hidden_of(p: dict) -> int:
    if "emb" in p:
        return p["emb"]["w"].shape[1]
    return p["emb_l"]["w"].shape[1] + p["emb_g"]["w"].shape[1]


def split_widths(hidden: int) -> tuple[int, int]:
    """(local, global) embedding widths of the split-embedding F: half each."""
    return hidden - hidden // 2, hidden // 2


def f_pre(p: dict, x_step, pre_h):
    """F's embedding pre-activation at a slice: x_step [n, o_s] (per asset), pre_h the hourly
    part's contribution computed once per hour (`f_pre_h`)."""
    if "emb" in p:
        o_s = x_step.shape[-1]
        return x_step @ p["emb"]["w"][:o_s] + pre_h + p["emb"]["b"]
    loc = x_step @ p["emb_l"]["w"] + p["emb_l"]["b"]
    return jnp.concatenate([loc, jnp.broadcast_to(pre_h, loc.shape[:-1] + pre_h.shape[-1:])], -1)


def f_pre_h(p: dict, u):
    """The hourly part's contribution to F's embedding: joint, u @ W[o_s:]; split, the global
    embedding u @ W_g + b_g."""
    if "emb" in p:
        return u @ p["emb"]["w"][-u.shape[-1]:]
    return u @ p["emb_g"]["w"] + p["emb_g"]["b"]


def net_step_pre(kind: str, p: dict, h, pre):
    """One step given the embedding's pre-activation (x @ emb.w + emb.b)."""
    if kind == "gru":
        return gru_step_pre(p, h, pre)
    x = jnp.tanh(jnp.tanh(pre) @ p["h1"]["w"] + p["h1"]["b"])
    mean = x @ p["a"]["w"] + p["a"]["b"]
    v = (jnp.tanh(x @ p["c1"]["w"] + p["c1"]["b"]) @ p["c2"]["w"] + p["c2"]["b"])[..., 0]
    return h, mean, p["log_std"], v


def net_step(kind: str, p: dict, h, obs):
    return net_step_pre(kind, p, h, obs @ p["emb"]["w"] + p["emb"]["b"])


def seq_apply(kind: str):
    """apply_seq for m1.ppo.update: obs [n, T, o] -> (mean, log_std, value), zero initial state."""
    def f(p, obs):
        pre = obs @ p["emb"]["w"] + p["emb"]["b"]

        def one(x):
            def st(h, z):
                h, mean, _, v = net_step_pre(kind, p, h, z)
                return h, (mean, v)
            return jax.lax.scan(st, jnp.zeros((hidden_of(p),), F32), x)[1]
        mean, v = jax.vmap(one)(pre)
        return mean, p["log_std"], v
    return f


def seq_apply_split(kind: str, L: int):
    """As seq_apply for F's SplitObs: the hourly part's embedding once per hour (same arithmetic
    as concatenating it to every slice; tested)."""
    def f(p, obs: SplitObs):
        pre = f_pre(p, obs.step, jnp.repeat(f_pre_h(p, obs.hourly), L, axis=1))

        def one(x):
            def st(h, z):
                h, mean, _, v = net_step_pre(kind, p, h, z)
                return h, (mean, v)
            return jax.lax.scan(st, jnp.zeros((hidden_of(p),), F32), x)[1]
        mean, v = jax.vmap(one)(pre)
        return mean, p["log_std"], v
    return f


# ------------------------------------------------------------------------------------------------
# Parameters: H's levels, F's matched hidden size
# ------------------------------------------------------------------------------------------------
def init_h(key, cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> dict:
    d = obs_dims(cfg, n, skb_dim)
    kind = cfg.shared.net
    out = {f"up{i}": net_init(jax.random.fold_in(key, i), kind, d[f"up{i}"], n, hh)
           for i, hh in enumerate(cfg.h.upper_hidden)}
    if cfg.h.lower == "learned":
        out["lo"] = net_init(jax.random.fold_in(key, 100), kind, d["lo"], 2, cfg.h.lower_hidden)
    return out


def init_f(key, cfg: ArmsCfg, n: int, hidden: int, skb_dim: int = SKB_DIM) -> dict:
    d = obs_dims(cfg, n, skb_dim)
    p = net_init(jax.random.fold_in(key, 200), cfg.shared.net, d["f_step"] + d["f_hourly"], 2, hidden)
    if cfg.f.embedding == "split":
        hl, hg = split_widths(hidden)
        k = jax.random.split(jax.random.fold_in(key, 201), 2)
        s2 = jnp.sqrt(2.0)
        p = {k_: v for k_, v in p.items() if k_ != "emb"}
        p["emb_l"] = _dense(k[0], d["f_step"], hl, s2)
        p["emb_g"] = _dense(k[1], d["f_hourly"], hg, s2)
    return {"f": p}


def count(fn, *args) -> int:
    return n_params(jax.eval_shape(lambda k: fn(k, *args), jax.random.PRNGKey(0)))


def f_hidden(cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> tuple[int, int, int]:
    """(F's hidden size, F's parameters, H's parameters). Closest count to H's; refused outside
    +-PARAM_TOL, and for an H without a learned slice level, which has no matched F."""
    if cfg.h.lower != "learned":
        raise ValueError(f"no F is matched to an H with h.lower = {cfg.h.lower!r}")
    target = count(init_h, cfg, n, skb_dim)
    if cfg.f.hidden:
        hid = cfg.f.hidden
    else:
        best = None
        for hh in range(4, 2049):
            c = count(init_f, cfg, n, hh, skb_dim)
            if best is None or abs(c - target) < abs(best[1] - target):
                best = (hh, c)
            if c > target and best[0] != hh:
                break
        hid = best[0]
    c = count(init_f, cfg, n, hid, skb_dim)
    if abs(c - target) > PARAM_TOL * target:
        raise ValueError(f"F has {c} parameters, H {target}: outside +-{PARAM_TOL:.0%}")
    return hid, c, target


# ------------------------------------------------------------------------------------------------
# Policies
# ------------------------------------------------------------------------------------------------
class MaskedObs(NamedTuple):
    """An upper level's observation and the coordinates of its action that decide something."""

    x: jax.Array  # [..., o]
    live: jax.Array  # [..., a] bool

    @property
    def shape(self):  # the updates read traj.obs.shape[0] (environments)
        return self.x.shape


def fix_passive(mean, log_std, passive: bool):
    """With passive orders off, the executing level's passive coordinate is a constant N(0, 1)
    draw: its mean and log-std are fixed at 0 in the rollout and in PPO's re-evaluation, so the
    unused head adds nothing to the likelihood ratio and gets no gradient (review of A3, B17)."""
    if passive:
        return mean, log_std
    return mean.at[..., 1].set(0.0), log_std.at[1].set(0.0)


def fix_done(mean, log_std, live):
    """The same device per step and coordinate: where `live` [..., a] is False the action moves nothing (the
    asset has nothing to hand down), and its mean and log-std are 0. The log-std becomes [..., a]."""
    return jnp.where(live, mean, 0.0), jnp.where(live, log_std, 0.0)


def _sample(kind, p, h, x, key, det, passive: bool | None = None, live=None):
    h, mean, log_std, v = net_step(kind, p, h, x)
    if live is not None:
        mean, log_std = fix_done(mean, log_std, live)
    if passive is not None:
        mean, log_std = fix_passive(mean, log_std, passive)
    a = sample_action(key, mean, log_std, det)
    return h, a, gaussian_logp(mean, log_std, a), v


def _guard(share, *raw):
    """The share, or NaN everywhere if any raw output (unbounded action, log-probability, value,
    hidden state) is non-finite: the sigmoid maps an infinite action to a valid endpoint, so the
    episode's non-finite flag must see the raw outputs (review 3, finding 3)."""
    ok = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in raw]))
    return jnp.where(ok, share, jnp.nan)


def policy_h(params: dict, cfg: ArmsCfg, n: int, horizon: int, L: int, det: bool) -> T.Policy:
    kind = cfg.shared.net
    cads = cfg.h.cadences
    nl = len(cads)
    sig = signal_dim(cfg, "H")
    learned = cfg.h.lower == "learned"

    def init(_n):
        hu = tuple(jnp.zeros((hidden_of(params[f"up{i}"]),), F32) for i in range(nl))
        allot = tuple(jnp.zeros(n, F32) for _ in range(nl - 1))
        hl = jnp.zeros((n, hidden_of(params["lo"])), F32) if learned else ()
        return (hu, hl, allot, jnp.zeros(n, F32))

    def hour(pc, mh: T.MHour, key):
        hu, hl, allot, rem_prev = pc
        filled = jnp.where(mh.fresh, 0.0, rem_prev - mh.rem)
        # allotments of the levels above the hourly one, in units, net of the fills since
        allot = tuple(jnp.where(mh.fresh, mh.rem,
                                jnp.sign(a) * jnp.maximum(jnp.abs(a) - jnp.abs(filled), 0.0))
                      for a in allot)
        above = mh.rem
        hu2, allot2, aux = [], [], []
        ks = jax.random.split(key, nl)
        share = jnp.zeros_like(mh.rem)
        for i, c in enumerate(cads):
            dec = (mh.h % c) == 0
            obs = flat(upper_parts(mh, horizon, None if i == 0 else above, sig))
            live = mh.active & (jnp.abs(above) > 0) if cfg.h.mask_done else None
            h_new, a, logp, v = _sample(kind, params[f"up{i}"], hu[i], obs, ks[i], det, live=live)
            s = _guard(jax.nn.sigmoid(a), a, logp, v, h_new)
            hu2.append(jnp.where(dec, h_new, hu[i]))
            aux.append((obs, a, logp, v) if live is None else (MaskedObs(obs, live), a, logp, v))
            if i < nl - 1:
                new = jnp.where(dec, s * above, allot[i])
                allot2.append(new)
                above = new
            else:
                share = s * _frac(above, mh.rem)  # the hour's quantity as a share of the parent
        return share, (tuple(hu2), hl, tuple(allot2), mh.rem), tuple(aux)

    def sl(pc, ms: T.MSlice, key):
        hu, hl, allot, rp = pc
        obs = per_asset(lower_parts(ms, L, cfg.h.lower_full, sig))
        keys = jax.random.split(key, n)
        hl, a, logp, v = jax.vmap(lambda h, x, k: _sample(kind, params["lo"], h, x, k, det,
                                                          cfg.shared.passive))(hl, obs, keys)
        g = lambda x: _guard(x, a, logp, v, hl)  # noqa: E731
        return (g(jax.nn.sigmoid(a[:, 0])), g(jax.nn.sigmoid(a[:, 1])), (hu, hl, allot, rp),
                (obs, a, logp, v))

    def remap(pc, src, new):
        hu, hl, allot, rp = pc
        g = lambda x: jnp.where(new.reshape((-1,) + (1,) * (x.ndim - 1)), 0.0, x[src])  # noqa: E731
        return (hu, g(hl) if learned else hl, tuple(g(a) for a in allot), g(rp))

    if not learned:  # the control's own slices: no floor, no decision per slice, nothing recorded
        return T.Policy(init, hour, T.control(cfg.h.lower, L).slice, cadences=tuple(cads), remap=remap,
                        queue_reset=cfg.shared.queue_reset)
    return T.Policy(init, hour, sl, override=True, cadences=tuple(cads), slice_level=True,
                    remap=remap, passive=cfg.shared.passive, queue_reset=cfg.shared.queue_reset)


def policy_f(params: dict, cfg: ArmsCfg, n: int, horizon: int, L: int, det: bool) -> T.Policy:
    kind = cfg.shared.net
    p = params["f"]
    hid = hidden_of(p)

    w_h = hid if "emb" in p else p["emb_g"]["w"].shape[1]  # the hourly part's width
    sig = signal_dim(cfg, "F")

    def init(_n):
        return (jnp.zeros((n, hid), F32), jnp.zeros((w_h,), F32))

    def hour(pc, mh: T.MHour, key):
        h, _ = pc
        u = flat(f_hourly_parts(mh, horizon, sig))
        pre_h = f_pre_h(p, u)  # the hourly inputs' share of the embedding, once per hour
        return _guard(jnp.ones_like(mh.rem), pre_h), (h, pre_h), u

    def sl(pc, ms: T.MSlice, key):
        h, pre_h = pc
        x = per_asset(f_step_parts(ms, L))
        pre = f_pre(p, x, pre_h)
        keys = jax.random.split(key, n)

        def one(hh, z, k):
            hh, mean, log_std, v = net_step_pre(kind, p, hh, z)
            mean, log_std = fix_passive(mean, log_std, cfg.shared.passive)
            a = sample_action(k, mean, log_std, det)
            return hh, a, gaussian_logp(mean, log_std, a), v
        h, a, logp, v = jax.vmap(one)(h, pre, keys)
        g = lambda z: _guard(z, a, logp, v, h)  # noqa: E731
        return g(jax.nn.sigmoid(a[:, 0])), g(jax.nn.sigmoid(a[:, 1])), (h, pre_h), (x, a, logp, v)

    def remap(pc, src, new):
        h, pre_h = pc
        return (jnp.where(new[:, None], 0.0, h[src]), pre_h)

    return T.Policy(init, hour, sl, override=True, slice_level=True, remap=remap,
                    passive=cfg.shared.passive, queue_reset=cfg.shared.queue_reset)



# ------------------------------------------------------------------------------------------------
# Matched initial pace (amendment A3; review 3, finding 5)
# ------------------------------------------------------------------------------------------------
def pace_key(cfg: ArmsCfg, n: int) -> dict:
    """What a matched-pace calibration depends on: H's structure, the market inputs, the asset
    count and the execution settings that change fills. H with passive-first's slices and F with the
    belief take the calibration of H and F."""
    cfg = dataclasses.replace(cfg, h=dataclasses.replace(cfg.h, lower="learned"),
                              f=dataclasses.replace(cfg.f, belief=False))
    more = {k: v for k, v in (("signal", cfg.shared.signal), ("lower_full", cfg.h.lower_full)) if v}
    return dict(n=int(n), net=cfg.shared.net, inputs=cfg.shared.inputs,
                cadences=list(cfg.h.cadences), upper_hidden=list(cfg.h.upper_hidden),
                lower_hidden=int(cfg.h.lower_hidden), passive=bool(cfg.shared.passive),
                queue_reset=bool(cfg.shared.queue_reset), f_embedding=cfg.f.embedding,
                f_hidden=int(f_hidden(cfg, n)[0]), **more)


PACE_BOUND = 8.0


def pace_record(cfg: ArmsCfg, n: int, path: Path | None = None) -> dict:
    """The one matched-pace calibration of this configuration (refused if there is none)."""
    f = path or PACE_FILE
    rows = json.loads(f.read_text())["calibrations"] if f.exists() else []
    key = pace_key(cfg, n)
    hit = [r for r in rows if r["key"] == key]
    if len(hit) != 1:
        raise ValueError(f"no matched-pace calibration for {key} in {f.name} ({len(hit)} found): "
                         "run checks/hrl_pace_calibration.py for it, or set "
                         "shared.init_pace = 'default'")
    return hit[0]


def pace_offsets(cfg: ArmsCfg, n: int, path: Path | None = None) -> dict:
    """H's committed actor-bias offsets {level: [offset per action]} for this configuration
    (`checks/hrl_pace_calibration.py` writes them). No calibration: refused (fail-closed)."""
    r, key = pace_record(cfg, n, path), pace_key(cfg, n)
    off = r.get("h_offsets")
    nl = len(cfg.h.cadences)
    if not _valid_offsets(off, {f"up{i}": 1 for i in range(nl)} | {"lo": 2}):
        raise ValueError(f"the matched-pace calibration for {key} has malformed offsets: {off}")
    if (r.get("check") or {}).get("passed") is not True:
        raise ValueError(f"the matched-pace calibration for {key} did not pass its predeclared "
                         "check on the stream pace_check")
    from . import pace as PC  # noqa: PLC0415 (pace imports this module)
    why = PC.check_matched_record(r, nl)
    if why:  # the flag is not trusted: the acceptance is recomputed from the record's numbers
        raise ValueError(f"the matched-pace calibration for {key} is not a passing calibration: "
                         + "; ".join(why))
    return off


def check_pace_encoder(cfg: ArmsCfg, n: int, encoder: str | None) -> None:
    """With ELTRA inputs a matched-pace calibration holds for the encoder it was made with: the
    record names that encoder's digest, and any other encoder is refused."""
    if cfg.shared.inputs != "eltra" or cfg.shared.init_pace != "matched":
        return
    want = pace_record(cfg, n).get("encoder")
    if not want or encoder != want:
        raise ValueError(f"the matched-pace calibration was made with the ELTRA encoder {want}, "
                         f"not {encoder}")


UPPER_RUNGS = (0.0, 1.0, 2.0, 3.0)  # A5: H's upper-level offset ladder (= pace.UPPER_RUNGS)
REFERENCE = (1.0 - 0.5 ** (1 / 24), 1.0 - 0.5 ** (1 / 24))  # A5's reference (= pace.REFERENCE)


def _valid_offsets(off, want: dict) -> bool:
    return (isinstance(off, dict) and set(off) == set(want)
            and all(isinstance(off[k], list) and len(off[k]) == m for k, m in want.items())
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                    and abs(x) <= PACE_BOUND for v in off.values() for x in v))


def common_offsets(cfg: ArmsCfg, n: int, path: Path | None = None) -> dict:
    """Both arms' committed actor-bias offsets under the common reference pace (amendment A5):
    {"H": {level: [...]}, "F": {"f": [...]}, "rung": H's upper offset}. Refused (fail-closed) when
    the configuration has no calibration, the calibration was made against another reference,
    its offsets are malformed, H's upper offsets are not one rung of the ladder, or any of its
    predeclared checks failed (fills on `pace_check`, the residual, non-degeneracy)."""
    f = path or PACE_COMMON_FILE
    rows = json.loads(f.read_text())["calibrations"] if f.exists() else []
    key = pace_key(cfg, n)
    hit = [r for r in rows if r["key"] == key]
    if len(hit) != 1:
        raise ValueError(f"no common-pace calibration for {key} in {f.name} ({len(hit)} found): "
                         "run checks/hrl_pace_common.py for it, or set shared.init_pace to "
                         "'matched' or 'default' (a named sensitivity)")
    r = hit[0]
    ref = r.get("reference") or {}
    if not (isinstance(ref.get("shares"), list) and len(ref["shares"]) == 2
            and all(abs(a - b) <= 1e-12 for a, b in zip(ref["shares"], REFERENCE))):
        raise ValueError(f"the common-pace calibration for {key} was made against another "
                         f"reference: {ref}")
    nl = len(cfg.h.cadences)
    oh, of = r.get("h_offsets"), r.get("f_offsets")
    if not (_valid_offsets(oh, {f"up{i}": 1 for i in range(nl)} | {"lo": 2})
            and _valid_offsets(of, {"f": 2})):
        raise ValueError(f"the common-pace calibration for {key} has malformed offsets: {oh}, {of}")
    rung = r.get("rung")
    if rung not in UPPER_RUNGS or any(oh[f"up{i}"] != [rung] for i in range(nl)):
        raise ValueError(f"the common-pace calibration for {key}: H's upper offsets must be one "
                         f"rung of {UPPER_RUNGS}: {oh}, rung {rung}")
    if r.get("passed") is not True or not all(
            (r.get(k) or {}).get("passed") is True for k in ("check", "residual", "nondegenerate")):
        raise ValueError(f"the common-pace calibration for {key} did not pass its predeclared "
                         "checks (fills on pace_check, residual, non-degeneracy)")
    from . import pace as PC  # noqa: PLC0415 (pace imports this module)
    why = PC.check_common_record(r, nl, cfg.shared.passive)
    if why:  # the flags are not trusted: the acceptance is recomputed from the record's numbers
        raise ValueError(f"the common-pace calibration for {key} is not a passing calibration: "
                         + "; ".join(why))
    return {"H": oh, "F": of, "rung": rung}


def init_offsets(cfg: ArmsCfg, n: int, arm: str) -> dict | None:
    """The actor-bias offsets of arm "H" or "F" under `shared.init_pace` (None: none), for the levels
    it learns."""
    off = None
    if cfg.shared.init_pace == "common":
        off = common_offsets(cfg, n)[arm]
    elif cfg.shared.init_pace == "matched" and arm == "H":
        off = pace_offsets(cfg, n)
    if off is not None and arm == "H" and cfg.h.lower != "learned":
        off = {k: v for k, v in off.items() if k != "lo"}
    return off


def apply_offsets(params: dict, off: dict) -> dict:
    """Add {level: offsets} to each level's actor bias (`a.b`); a single offset applies to every
    action of the level."""
    out = dict(params)
    for lv, o in off.items():
        b = params[lv]["a"]["b"]
        o = jnp.broadcast_to(jnp.asarray(o, F32), b.shape) if len(o) == 1 else jnp.asarray(o, F32)
        out[lv] = dict(params[lv], a=dict(params[lv]["a"], b=b + o))
    return out


class Arm(NamedTuple):
    name: str  # "H" or "F"
    cfg: ArmsCfg
    n: int
    f_hidden: int
    skb_dim: int = SKB_DIM  # ELTRA's output size, if the inputs are ELTRA's
    offsets: dict | None = None  # {level: [offset per action, or one for all]} with init_pace "given"

    def levels(self) -> tuple[str, ...]:
        """The learned levels, top first; the last one sends the orders (or hands them to the rule)."""
        if self.name == "F":
            return ("f",)
        return (tuple(f"up{i}" for i in range(len(self.cfg.h.cadences)))
                + (("lo",) if self.cfg.h.lower == "learned" else ()))

    def signal_dim(self) -> int:
        return signal_dim(self.cfg, self.name)

    def init(self, key) -> dict:
        """The initial parameters, with the actor-bias offsets of `shared.init_pace`: "common"
        (A5) both arms' committed offsets against the common reference; "matched" (A3) H's only
        (F's are zero: F is the reference pace); "default" none; "given" `self.offsets`, whose values
        may be traced (a calibration searches over them)."""
        given = self.cfg.shared.init_pace == "given"
        if given != (self.offsets is not None) or given and set(self.offsets) != set(self.levels()):
            raise ValueError(f"init_pace = {self.cfg.shared.init_pace!r} with offsets {self.offsets}: "
                             f"'given' needs them for {self.levels()}, the others take none")
        if self.name == "F":
            p = init_f(key, self.cfg, self.n, self.f_hidden, self.skb_dim)
        else:
            p = init_h(key, self.cfg, self.n, self.skb_dim)
        off = self.offsets if given else init_offsets(self.cfg, self.n, self.name)
        return apply_offsets(p, off) if off else p

    def policy(self, params, horizon, L, det) -> T.Policy:
        fn = policy_h if self.name == "H" else policy_f
        return fn(params, self.cfg, self.n, horizon, L, det)


def make_arms(cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> tuple[Arm, Arm | None, dict]:
    """(H, F, their sizes). An H without a learned slice level has no matched F: None."""
    cfg.check_n(n)
    if cfg.shared.init_pace == "matched":
        pace_offsets(cfg, n)  # fail-closed: no calibration, no matched initialisation
    if cfg.shared.init_pace == "common":
        common_offsets(cfg, n)  # fail-closed: no passing calibration, no common initialisation
    if cfg.h.lower != "learned":
        return Arm("H", cfg, n, 0, skb_dim), None, dict(h_params=count(init_h, cfg, n, skb_dim))
    hid, cf, ch = f_hidden(cfg, n, skb_dim)
    return (Arm("H", cfg, n, 0, skb_dim), Arm("F", cfg, n, hid, skb_dim),
            dict(h_params=ch, f_params=cf, f_hidden=hid, ratio=cf / ch))


def market_inputs(ep, cfg: ArmsCfg):
    """[H, N, m] for one episode (MarketEp of one environment)."""
    if cfg.shared.inputs == "feats":
        return ep.feats
    if cfg.shared.inputs == "eltra":
        return ep.skb
    return jnp.zeros(ep.close.shape + (1,), F32)


# ------------------------------------------------------------------------------------------------
# Rewards and trajectories
# ------------------------------------------------------------------------------------------------
def level_lambda(arm: "Arm", level: str, L: int) -> float:
    """GAE lambda of a level: per decision (as before A3), or on the common hourly clock
    (`shared.lambda_clock == "hour"`: lambda ** (hours per decision), so a residual h hours away
    has the same trace weight at every level; review 3, finding 6). With `shared.horizon_h`: T for the last
    learned level, UPPER_HORIZON_H for those above it."""
    if arm.cfg.shared.horizon_h:
        hours = 1.0 / L if level in ("lo", "f") else arm.cfg.h.cadences[int(level[2:])]
        T_h = arm.cfg.shared.horizon_h if level == arm.levels()[-1] else UPPER_HORIZON_H
        return math.exp(-hours / T_h)
    lam = arm.cfg.shared.ppo.gae_lambda
    if arm.cfg.shared.lambda_clock == "decision":
        return lam
    if level in ("lo", "f"):
        return lam ** (1.0 / L)
    return lam ** arm.cfg.h.cadences[int(level[2:])]


def slice_rewards(st: T.Steps, sh: Shared) -> jax.Array:
    """[H, L, N] reward of the executing level (H's slice level and F alike). The surcharge, where there
    is one, is a part of the shortfall like the cost."""
    v = jnp.maximum(st.v_ref, TINY)[:, None, None]
    cost = st.cost if st.state is None else st.cost + st.state
    r = -(cost + sh.reward_timing * st.timing) / v * sh.reward_scale
    r = r - sh.lambda_speed * st.rem_frac
    return jnp.where(st.active, r, 0.0)


def _per_asset_seq(x):
    """[H, L, N, ...] -> [N, H * L, ...]."""
    H, L, N = x.shape[:3]
    return jnp.moveaxis(x.reshape(H * L, N, *x.shape[3:]), 1, 0)


def trajectories(arm: Arm, st: T.Steps, aux_h, aux_s, sh: Shared) -> dict:
    """{level: Traj} of one episode. Slice levels: [N, H L, ...]; upper levels: [H / c, ...]."""
    H, L, N = st.cost.shape
    P = sh.ppo
    r = slice_rewards(st, sh)
    last_slice = (jnp.arange(L) == L - 1)[None, :, None]
    forced = st.is_dl[:, None, None] & last_slice  # aggr is 1 by the override there
    end = jnp.zeros((H, L, N), bool).at[-1, -1].set(True)
    done = (st.done | end).astype(F32)
    vmask = st.active.astype(F32)
    out = {}
    if arm.name == "F":
        x, a, logp, v = aux_s
        pmask = (st.active & st.rem_pos & ~forced).astype(F32)
        tr = ppo_mod.Traj(_per_asset_seq(x), _per_asset_seq(a), _per_asset_seq(logp),
                          _per_asset_seq(v), _per_asset_seq(r), _per_asset_seq(done),
                          _per_asset_seq(pmask), _per_asset_seq(vmask))
        out["f"] = tr._replace(obs=SplitObs(tr.obs, aux_h))  # hourly part [H, o_h], per episode
        return out
    if "lo" in arm.levels():
        x, a, logp, v = aux_s
        pmask = (st.active & st.worked & ~forced).astype(F32)
        out["lo"] = ppo_mod.Traj(_per_asset_seq(x), _per_asset_seq(a), _per_asset_seq(logp),
                                 _per_asset_seq(v), _per_asset_seq(r), _per_asset_seq(done),
                                 _per_asset_seq(pmask), _per_asset_seq(vmask))
    r_t = r.sum(2).reshape(H * L)  # every asset's executing reward, per slice
    g_s = 1.0 if sh.discount == "none" else P.gamma ** (1.0 / L)
    for i, c in enumerate(arm.cfg.h.cadences):
        o, aa, lp, vv = aux_h[i]
        sel = slice(None, None, c)
        # the period's rewards discounted to its start at the executing level's per-slice rate,
        # so both arms value a cost by when it is paid (review cycle 2, finding 50)
        rr = (r_t.reshape(H // c, c * L) * g_s ** jnp.arange(c * L, dtype=F32)).sum(1)
        dn = st.is_dl.reshape(H // c, c).any(1).at[-1].set(True).astype(F32)
        pm = (st.active_h & ~st.is_dl)[sel].astype(F32)
        vm = st.active_h[sel].astype(F32)
        if isinstance(o, MaskedObs):
            o = MaskedObs(o.x[sel], o.live[sel])
            pm = pm * o.live.any(-1)
        else:
            o = o[sel]
        out[f"up{i}"] = ppo_mod.Traj(o, aa[sel], lp[sel], vv[sel], rr, dn, pm, vm)
    return out


def level_gamma(arm: Arm, level: str, L: int) -> float:
    if arm.cfg.shared.discount == "none":
        return 1.0
    g = arm.cfg.shared.ppo.gamma
    if level in ("lo", "f"):
        return g ** (1.0 / L)
    return g ** arm.cfg.h.cadences[int(level[2:])]


def level_apply(arm: Arm, level: str, L: int):
    kind = arm.cfg.shared.net
    f = seq_apply_split(kind, L) if level == "f" else seq_apply(kind)
    if level.startswith("up") and arm.cfg.h.mask_done:
        def m(p, obs: MaskedObs):
            mean, log_std, v = f(p, obs.x)
            return *fix_done(mean, log_std, obs.live), v
        return m
    if level not in ("lo", "f") or arm.cfg.shared.passive:
        return f

    def g(p, obs):
        mean, log_std, v = f(p, obs)
        mean, log_std = fix_passive(mean, log_std, False)
        return mean, log_std, v
    return g


def update_masked(params, opt_state, traj: ppo_mod.Traj, key, apply_seq, opt, cfg: PPOConfig, gamma: float,
                  ent_coef):
    """m1.ppo.update for a level whose log-std varies by step (`fix_done`): m1's takes one log-std for the
    whole batch. The same estimator, loss, minibatches and keys; the entropy is the mean over the policy
    mask. With every coordinate live it gives m1's numbers (tested)."""
    adv, ret = ppo_mod.gae(traj, gamma, cfg.gae_lambda)
    n_env = traj.obs.shape[0]
    mean_of = ppo_mod._masked_mean

    def loss_fn(params, b, adv_b, ret_b):
        mean, log_std, v = apply_seq(params, b.obs)
        log_r = gaussian_logp(mean, log_std, b.act) - b.logp
        ratio = jnp.exp(log_r)
        a_mu = mean_of(adv_b, b.pmask)
        a_n = (adv_b - a_mu) / (jnp.sqrt(mean_of((adv_b - a_mu) ** 2, b.pmask)) + 1e-8)
        pg = mean_of(-jnp.minimum(ratio * a_n, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_n), b.pmask)
        vl = mean_of(0.5 * (v - ret_b) ** 2, b.vmask)
        ent = mean_of(gaussian_entropy(log_std), b.pmask)
        kl = mean_of((ratio - 1) - log_r, b.pmask)
        return pg + cfg.vf_coef * vl - ent_coef * ent, jnp.stack([pg, vl, ent, kl])

    def minibatch(carry, idx):
        params, opt_state = carry
        b = jax.tree_util.tree_map(lambda x: x[idx], traj)
        (_, stats), g = jax.value_and_grad(loss_fn, has_aux=True)(params, b, adv[idx], ret[idx])
        upd, opt_state = opt.update(g, opt_state, params)
        return (jax.tree_util.tree_map(lambda p, d: p + d, params, upd), opt_state), stats

    def epoch(carry, k):
        perm = jax.random.permutation(k, n_env).reshape(cfg.minibatches, n_env // cfg.minibatches)
        carry, stats = jax.lax.scan(minibatch, carry, perm)
        return carry, stats.mean(0)

    (params, opt_state), stats = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, cfg.epochs))
    return params, opt_state, stats.mean(0)


# ------------------------------------------------------------------------------------------------
# Training and evaluation programs
# ------------------------------------------------------------------------------------------------
def make_init(arm: Arm):
    def init(policy_key, lr):
        params = arm.init(jax.random.fold_in(policy_key, 0))
        opt = ppo_mod.make_optimizer(lr, arm.cfg.shared.ppo)
        return params, {lv: opt.init(params[lv]) for lv in params}
    return init


def _take_assets(tr, sel):
    """[E, N, ...] -> [E * K, ...] with the K assets sel[e] of each environment. F's hourly part
    ([E, H, o_h], the same for every asset of an environment) is repeated for each of them."""
    def f(x):
        y = jax.vmap(lambda a, s: a[s])(x, sel)
        return y.reshape(y.shape[0] * y.shape[1], *y.shape[2:])
    if isinstance(tr.obs, SplitObs):
        K = sel.shape[1]
        hourly = jnp.repeat(tr.obs.hourly, K, axis=0)
        rest = jax.tree_util.tree_map(f, tr._replace(obs=tr.obs.step))
        return rest._replace(obs=SplitObs(rest.obs, hourly))
    return jax.tree_util.tree_map(f, tr)


def level_ppo(arm: Arm, level: str, L: int) -> PPOConfig:
    """The PPO configuration of one level: the shared one with the level's GAE lambda, and for the
    compute-matched F its epochs times the number of H's levels (as many optimizer steps per batch
    as H's levels together; review 3, finding 6)."""
    P = arm.cfg.shared.ppo
    ep = P.epochs * (len(arm.cfg.h.cadences) + 1) if (arm.name == "F" and arm.cfg.f.compute_matched) \
        else P.epochs
    return dataclasses.replace(P, gae_lambda=float(level_lambda(arm, level, L)), epochs=ep)


def steps_per_batch(arm: Arm, L: int = 12) -> dict:
    """Optimizer steps per PPO iteration, per level."""
    return {lv: level_ppo(arm, lv, L).epochs * level_ppo(arm, lv, L).minibatches for lv in arm.levels()}


def _all_finite(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(tree)]))


def make_update(arm: Arm, backend, pe, tape: str = "mandate"):
    """update(params, opt, ep [E], policy_key, u, lr) -> (params, opt, log): one PPO iteration of
    every level on one batch of episodes of the simulator (stochastic policies). The replay's
    update is `mtask_real.make_update`, which validates every batch first."""
    return _make_update(arm, backend, pe, tape, T.run_episode)


def _make_update(arm: Arm, backend, pe, tape: str, runner):
    """The update through a task's episode `runner` (unchecked: `make_update` for the simulator,
    `mtask_real.make_update` for the replay wrap it). The log counts, per iteration, the failed
    rollouts (non-finite, gross-scaled, non-positive price) and the levels whose losses,
    parameters or optimizer state (Adam's moments, which a non-finite gradient makes non-finite)
    are non-finite after the update."""
    rc = backend.rc
    H, L, n = rc.horizon, backend.L, backend.n
    sh = arm.cfg.shared
    arm.cfg.check_n(n)
    K = sh.slice_assets or n

    def update(params, opt_states, ep, policy_key, u, lr):
        opt = ppo_mod.make_optimizer(lr, sh.ppo)
        kp = jax.random.fold_in(policy_key, u + 1)
        k_roll, k_upd, k_sel = jax.random.split(kp, 3)
        E = ep.key.shape[0]

        def roll(e, k):
            out, ah, as_ = runner(arm.policy(params, H, L, False), e, k, backend, pe,
                                  market_inputs(e, arm.cfg), tape)
            return out, trajectories(arm, out.steps, ah, as_, sh)

        out, trajs = jax.vmap(roll)(ep, jax.random.split(k_roll, E))
        sel = jax.vmap(lambda k: jax.random.permutation(k, n)[:K])(jax.random.split(k_sel, E))
        new_p, new_o, stats, bad_lv = {}, {}, {}, []
        for i, lv in enumerate(arm.levels()):
            tr = trajs[lv]
            tr = _take_assets(tr, sel) if lv in ("lo", "f") else tr
            P_lv = level_ppo(arm, lv, L)
            n_seq = tr.reward.shape[0]  # static: refused at trace time (review 3, finding 11)
            if n_seq % P_lv.minibatches:
                raise ValueError(f"level {lv}: {n_seq} sequences are not a multiple of "
                                 f"{P_lv.minibatches} minibatches")
            ppo_update = update_masked if isinstance(tr.obs, MaskedObs) else ppo_mod.update
            new_p[lv], new_o[lv], stats[lv] = ppo_update(
                params[lv], opt_states[lv], tr, jax.random.fold_in(k_upd, i),
                level_apply(arm, lv, L), opt, P_lv, level_gamma(arm, lv, L), sh.ppo.ent_coef)
            bad_lv.append(~(_all_finite(stats[lv]) & _all_finite(new_p[lv])
                            & _all_finite(new_o[lv])))
        mass = {f"{lv}_mask": jnp.stack([trajs[lv].pmask.sum(), trajs[lv].vmask.sum()])
                for lv in arm.levels()}  # policy and value mask mass per level (finding 6)
        p = out.parents
        m = p.q != 0
        if hasattr(p, "excluded"):  # the replay: parents excluded by market data are not scored
            m = m & ~p.excluded
        is_bp = 1e4 * jnp.sum(jnp.where(m, p.S, 0.0)) / jnp.maximum(jnp.sum(jnp.where(m, p.notional, 0.0)), TINY)
        log = dict(train_is_bp=is_bp, bad=jnp.sum(out.bad.astype(F32)),
                   gross_bound=jnp.sum(out.gross_bound.astype(F32)),
                   px_bad=jnp.sum(out.px_bad.astype(F32)),
                   nonfinite_update=jnp.sum(jnp.stack(bad_lv).astype(F32)),
                   **{f"{lv}_stats": stats[lv] for lv in arm.levels()}, **mass)
        return new_p, new_o, log

    return update


def make_eval(arm: Arm | None, backend, pe, tape: str = "mandate", control: str | None = None,
              cfg: ArmsCfg | None = None, runner=None):
    """evaluate(params, ep [E], key) -> EpOut [E] (deterministic policies), or a control's.
    `runner` as in `make_update`. With `control="fixed_pace"`, `params` are the member's (market,
    passive) shares."""
    runner = T.run_episode if runner is None else runner
    rc = backend.rc
    H, L = rc.horizon, backend.L

    def evaluate(params, ep, key):
        E = ep.key.shape[0]

        def one(e, k):
            if control == "fixed_pace":
                pol, mk = T.fixed_pace(params[0], params[1]), None
            elif control is not None:
                pol, mk = T.control(control, L), None
            else:
                pol, mk = arm.policy(params, H, L, True), market_inputs(e, arm.cfg)
            return runner(pol, e, k, backend, pe, mk, tape)[0]
        return jax.vmap(one)(ep, jax.random.split(key, E))

    return evaluate


# ------------------------------------------------------------------------------------------------
# Change parity (section 4.4): printed by the campaign script
# ------------------------------------------------------------------------------------------------
def parity_list(cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> list[dict]:
    """Every configuration field: programme default, value, and how H and F received it. A field
    of `Shared` is one value used by both arms (by construction); a field of `HCfg` is the
    hierarchy itself; F's hidden size is derived from H's parameter count."""
    base = ArmsCfg()
    rows = []
    for f in dataclasses.fields(Shared):
        v, d = getattr(cfg.shared, f.name), getattr(base.shared, f.name)
        F_ = "applied (same value)"
        if f.name == "slice_assets" and asymmetric(cfg, n):
            F_ += ("; NOT PARITY: H's upper levels learn from every asset, F and H's slice level "
                   "from a subset")
        if f.name == "horizon_h" and v:
            F_ += f"; H's levels above the one that sends orders keep {UPPER_HORIZON_H} h"
        rows.append(dict(field=f"shared.{f.name}", default=_js(d), value=_js(v), changed=v != d,
                         H="applied", F=F_))
    for f in dataclasses.fields(HCfg):
        v, d = getattr(cfg.h, f.name), getattr(base.h, f.name)
        rows.append(dict(field=f"h.{f.name}", default=_js(d), value=_js(v), changed=v != d,
                         H="applied", F="not applicable: the hierarchy itself"))
    if cfg.h.lower != "learned":
        return rows  # no F is matched to it
    hid, cf, ch = f_hidden(cfg, n, skb_dim)
    rows.append(dict(field="f.hidden", default="matched", value=hid, changed=bool(cfg.f.hidden),
                     H=f"{ch} parameters", F=f"{cf} parameters ({cf / ch - 1:+.1%})"))
    for name in ("embedding", "compute_matched") + (("belief",) if cfg.f.belief else ()):
        v, d = getattr(cfg.f, name), getattr(base.f, name)
        rows.append(dict(field=f"f.{name}", default=_js(d), value=_js(v), changed=v != d,
                         H="not applicable: a stronger flat challenger",
                         F="applied" + (f" ({steps_per_batch(Arm('F', cfg, n, hid))['f']} "
                                        "optimizer steps per batch)" if name == "compute_matched"
                                        else "")))
    return rows


def asymmetric(cfg: ArmsCfg, n: int) -> bool:
    """Anything but every asset in the slice level's PPO batch while H's upper levels see every
    asset's reward (review cycle 2, finding 51): not a parity configuration. Values outside
    [0, N] are refused by `ArmsCfg.check_n` (review 3, finding 11)."""
    k = cfg.shared.slice_assets
    return k not in (0, n)


def _js(v):
    return json.loads(json.dumps(dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v))


def parity_lines(cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> list[str]:
    return parity_lines_rows(parity_list(cfg, n, skb_dim))


def parity_lines_rows(rows: list[dict]) -> list[str]:
    out = ["| field | programme default | value | changed | H | F |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| `{r['field']}` | `{r['default']}` | `{r['value']}` | "
                   f"{'yes' if r['changed'] else 'no'} | {r['H']} | {r['F']} |")
    return out


__all__ = ["Shared", "HCfg", "FCfg", "ArmsCfg", "cfg_from_dict", "cfg_to_dict", "INPUTS",
           "upper_parts", "lower_parts", "f_step_parts", "f_hourly_parts", "H_DECISIONS",
           "obs_dims", "net_init", "net_step", "seq_apply", "seq_apply_split", "init_h", "init_f",
           "f_hidden", "policy_h", "policy_f", "Arm", "make_arms", "market_inputs",
           "slice_rewards", "trajectories", "make_init", "make_update", "make_eval",
           "parity_list", "parity_lines", "parity_lines_rows", "pace_key", "pace_offsets",
           "pace_record", "check_pace_encoder",
           "apply_offsets", "common_offsets", "init_offsets", "UPPER_RUNGS", "REFERENCE",
           "PACE_COMMON_FILE", "level_lambda", "level_ppo", "steps_per_batch", "split_widths",
           "fix_passive", "PACE_BOUND", "UPPER_HORIZON_H", "signal_parts", "signal_dim", "fix_done",
           "MaskedObs", "update_masked"]
