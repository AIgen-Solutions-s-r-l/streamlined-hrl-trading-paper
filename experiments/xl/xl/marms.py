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
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import paths  # noqa: F401
from m1 import ppo as ppo_mod  # noqa: E402
from m1.nets import gaussian_logp, gru_init, sample_action  # noqa: E402

from .arms import SplitObs, gru_step_pre, n_params  # noqa: E402
from .config import N_FEATURES, PPOConfig  # noqa: E402
from . import mtask as T  # noqa: E402

F32 = jnp.float32
TINY = 1e-12
INPUTS = {"feats": N_FEATURES, "eltra": 8, "none": 1}
SKB_DIM = INPUTS["eltra"]
NETS = ("gru", "mlp")
PARAM_TOL = 0.05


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


@dataclass(frozen=True)
class HCfg:
    """The hierarchy itself (H only)."""

    cadences: tuple[int, ...] = (1,)  # hours per decision of each upper level, top first; the last
    #                                    is 1 (hourly), each divides the one above and 24
    upper_hidden: tuple[int, ...] = (64,)
    lower_hidden: int = 64


@dataclass(frozen=True)
class FCfg:
    hidden: int = 0  # 0: matched to H's parameter count (within PARAM_TOL)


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
        if type(s.slice_assets) is not int or s.slice_assets < 0:
            raise ValueError(f"slice_assets must be a non-negative integer (0: all assets), "
                             f"not {s.slice_assets!r}")


def cfg_to_dict(cfg: ArmsCfg) -> dict:
    return dataclasses.asdict(cfg)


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


def upper_parts(mh: T.MHour, horizon: int, allot=None) -> list[tuple[str, jax.Array]]:
    """What an upper level of H sees at the hour start (per-asset parts [N, d], global [d]).
    `allot` [N]: what the level above allotted (H's own decision; None for the top level)."""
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
    return parts


def lower_parts(ms: T.MSlice, L: int) -> list[tuple[str, jax.Array]]:
    """What H's slice level sees for each asset [N, d]."""
    mh = ms.hour
    n = ms.rem.shape[0]
    sg = jnp.sign(mh.q)
    col = lambda x: x[:, None]  # noqa: E731
    bc = lambda x: jnp.broadcast_to(jnp.asarray(x, F32), (n,))[:, None]  # noqa: E731
    move = jnp.where(mh.active, 100.0 * sg * jnp.log(ms.mid / mh.B), 0.0)
    return [("qty_h", col(_frac(ms.qty_h, mh.q))), ("rem_h", col(_frac(ms.rem_h, mh.q))),
            ("rem_frac", col(_frac(ms.rem, mh.q))), ("side", col(sg)),
            ("active", col(mh.active.astype(F32))), ("hours_left", bc(mh.hours_left / 24.0)),
            ("is_dl", bc(mh.is_dl)), ("slice", bc(ms.j / L)), ("sub_ret", col(100.0 * ms.sub_ret)),
            ("volume", col(jnp.log(jnp.maximum(ms.volume, 1e-6)))),
            ("half_spread", col(1e4 * ms.half_spread)), ("move_bp", col(move)),
            ("size", col(10.0 * jnp.abs(mh.q) * mh.B / jnp.maximum(mh.v_ref, TINY))),
            ("sigma", col(100.0 * mh.sigma)), ("ret", col(100.0 * mh.ret)), ("mkt", mh.mkt)]


H_DECISIONS = ("qty_h", "rem_h", "allot")  # H's own decisions, not information F lacks


def f_step_parts(ms: T.MSlice, L: int) -> list[tuple[str, jax.Array]]:
    n = ms.rem.shape[0]
    return ([(k, v) for k, v in lower_parts(ms, L) if k not in H_DECISIONS]
            + [("asset_id", jnp.eye(n, dtype=F32))])


def f_hourly_parts(mh: T.MHour, horizon: int) -> list[tuple[str, jax.Array]]:
    return upper_parts(mh, horizon, None)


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
    d = {f"up{i}": flat(upper_parts(mh, 168, None if i == 0 else z)).shape[0]
         for i in range(len(cfg.h.cadences))}
    d["lo"] = per_asset(lower_parts(ms, 12)).shape[1]
    d["f_step"] = per_asset(f_step_parts(ms, 12)).shape[1]
    d["f_hourly"] = flat(f_hourly_parts(mh, 168)).shape[0]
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
    return p["emb"]["w"].shape[1]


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
        o_s = obs.step.shape[-1]
        w, b = p["emb"]["w"], p["emb"]["b"]
        pre = obs.step @ w[:o_s] + jnp.repeat(obs.hourly @ w[o_s:], L, axis=1) + b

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
    out["lo"] = net_init(jax.random.fold_in(key, 100), kind, d["lo"], 2, cfg.h.lower_hidden)
    return out


def init_f(key, cfg: ArmsCfg, n: int, hidden: int, skb_dim: int = SKB_DIM) -> dict:
    d = obs_dims(cfg, n, skb_dim)
    return {"f": net_init(jax.random.fold_in(key, 200), cfg.shared.net, d["f_step"] + d["f_hourly"],
                          2, hidden)}


def count(fn, *args) -> int:
    return n_params(jax.eval_shape(lambda k: fn(k, *args), jax.random.PRNGKey(0)))


def f_hidden(cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> tuple[int, int, int]:
    """(F's hidden size, F's parameters, H's parameters). Closest count to H's; refused outside
    +-PARAM_TOL."""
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
def _sample(kind, p, h, x, key, det):
    h, mean, log_std, v = net_step(kind, p, h, x)
    a = sample_action(key, mean, log_std, det)
    return h, a, gaussian_logp(mean, log_std, a), v


def policy_h(params: dict, cfg: ArmsCfg, n: int, horizon: int, L: int, det: bool) -> T.Policy:
    kind = cfg.shared.net
    cads = cfg.h.cadences
    nl = len(cads)

    def init(_n):
        hu = tuple(jnp.zeros((hidden_of(params[f"up{i}"]),), F32) for i in range(nl))
        allot = tuple(jnp.zeros(n, F32) for _ in range(nl - 1))
        return (hu, jnp.zeros((n, hidden_of(params["lo"])), F32), allot, jnp.zeros(n, F32))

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
            obs = flat(upper_parts(mh, horizon, None if i == 0 else above))
            h_new, a, logp, v = _sample(kind, params[f"up{i}"], hu[i], obs, ks[i], det)
            s = jax.nn.sigmoid(a)
            hu2.append(jnp.where(dec, h_new, hu[i]))
            aux.append((obs, a, logp, v))
            if i < nl - 1:
                new = jnp.where(dec, s * above, allot[i])
                allot2.append(new)
                above = new
            else:
                share = s * _frac(above, mh.rem)  # the hour's quantity as a share of the parent
        return share, (tuple(hu2), hl, tuple(allot2), mh.rem), tuple(aux)

    def sl(pc, ms: T.MSlice, key):
        hu, hl, allot, rp = pc
        obs = per_asset(lower_parts(ms, L))
        keys = jax.random.split(key, n)
        hl, a, logp, v = jax.vmap(lambda h, x, k: _sample(kind, params["lo"], h, x, k, det))(hl, obs, keys)
        return (jax.nn.sigmoid(a[:, 0]), jax.nn.sigmoid(a[:, 1]), (hu, hl, allot, rp),
                (obs, a, logp, v))

    def remap(pc, src, new):
        hu, hl, allot, rp = pc
        g = lambda x: jnp.where(new.reshape((-1,) + (1,) * (x.ndim - 1)), 0.0, x[src])  # noqa: E731
        return (hu, g(hl), tuple(g(a) for a in allot), g(rp))

    return T.Policy(init, hour, sl, override=True, cadences=tuple(cads), slice_level=True,
                    remap=remap)


def policy_f(params: dict, cfg: ArmsCfg, n: int, horizon: int, L: int, det: bool) -> T.Policy:
    kind = cfg.shared.net
    p = params["f"]
    hid = hidden_of(p)

    def init(_n):
        return (jnp.zeros((n, hid), F32), jnp.zeros((hid,), F32))

    def hour(pc, mh: T.MHour, key):
        h, _ = pc
        u = flat(f_hourly_parts(mh, horizon))
        o_h = u.shape[0]
        pre_h = u @ p["emb"]["w"][-o_h:]  # the hourly inputs' share of the embedding, once per hour
        return jnp.ones_like(mh.rem), (h, pre_h), u

    def sl(pc, ms: T.MSlice, key):
        h, pre_h = pc
        x = per_asset(f_step_parts(ms, L))
        o_s = x.shape[1]
        pre = x @ p["emb"]["w"][:o_s] + pre_h + p["emb"]["b"]
        keys = jax.random.split(key, n)

        def one(hh, z, k):
            hh, mean, log_std, v = net_step_pre(kind, p, hh, z)
            a = sample_action(k, mean, log_std, det)
            return hh, a, gaussian_logp(mean, log_std, a), v
        h, a, logp, v = jax.vmap(one)(h, pre, keys)
        return jax.nn.sigmoid(a[:, 0]), jax.nn.sigmoid(a[:, 1]), (h, pre_h), (x, a, logp, v)

    def remap(pc, src, new):
        h, pre_h = pc
        return (jnp.where(new[:, None], 0.0, h[src]), pre_h)

    return T.Policy(init, hour, sl, override=True, slice_level=True, remap=remap)


class Arm(NamedTuple):
    name: str  # "H" or "F"
    cfg: ArmsCfg
    n: int
    f_hidden: int
    skb_dim: int = SKB_DIM  # ELTRA's output size, if the inputs are ELTRA's

    def levels(self) -> tuple[str, ...]:
        if self.name == "F":
            return ("f",)
        return tuple(f"up{i}" for i in range(len(self.cfg.h.cadences))) + ("lo",)

    def init(self, key) -> dict:
        return (init_h(key, self.cfg, self.n, self.skb_dim) if self.name == "H"
                else init_f(key, self.cfg, self.n, self.f_hidden, self.skb_dim))

    def policy(self, params, horizon, L, det) -> T.Policy:
        fn = policy_h if self.name == "H" else policy_f
        return fn(params, self.cfg, self.n, horizon, L, det)


def make_arms(cfg: ArmsCfg, n: int, skb_dim: int = SKB_DIM) -> tuple[Arm, Arm, dict]:
    cfg.check()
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
def slice_rewards(st: T.Steps, sh: Shared) -> jax.Array:
    """[H, L, N] reward of the executing level (H's slice level and F alike)."""
    v = jnp.maximum(st.v_ref, TINY)[:, None, None]
    r = -(st.cost + sh.reward_timing * st.timing) / v * sh.reward_scale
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
    x, a, logp, v = aux_s
    pmask = (st.active & st.worked & ~forced).astype(F32)
    out["lo"] = ppo_mod.Traj(_per_asset_seq(x), _per_asset_seq(a), _per_asset_seq(logp),
                             _per_asset_seq(v), _per_asset_seq(r), _per_asset_seq(done),
                             _per_asset_seq(pmask), _per_asset_seq(vmask))
    r_t = r.sum(2).reshape(H * L)  # every asset's executing reward, per slice
    g_s = P.gamma ** (1.0 / L)
    for i, c in enumerate(arm.cfg.h.cadences):
        o, aa, lp, vv = aux_h[i]
        sel = slice(None, None, c)
        # the period's rewards discounted to its start at the executing level's per-slice rate,
        # so both arms value a cost by when it is paid (review cycle 2, finding 50)
        rr = (r_t.reshape(H // c, c * L) * g_s ** jnp.arange(c * L, dtype=F32)).sum(1)
        dn = st.is_dl.reshape(H // c, c).any(1).at[-1].set(True).astype(F32)
        pm = (st.active_h & ~st.is_dl)[sel].astype(F32)
        vm = st.active_h[sel].astype(F32)
        out[f"up{i}"] = ppo_mod.Traj(o[sel], aa[sel], lp[sel], vv[sel], rr, dn, pm, vm)
    return out


def level_gamma(arm: Arm, level: str, L: int) -> float:
    g = arm.cfg.shared.ppo.gamma
    if level in ("lo", "f"):
        return g ** (1.0 / L)
    return g ** arm.cfg.h.cadences[int(level[2:])]


def level_apply(arm: Arm, level: str, L: int):
    kind = arm.cfg.shared.net
    return seq_apply_split(kind, L) if level == "f" else seq_apply(kind)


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


def make_update(arm: Arm, backend, pe, tape: str = "mandate"):
    """update(params, opt, ep [E], policy_key, u, lr) -> (params, opt, log): one PPO iteration of
    every level on one batch of episodes of the simulator (stochastic policies). The replay's
    update is `mtask_real.make_update`, which validates every batch first."""
    return _make_update(arm, backend, pe, tape, T.run_episode)


def _make_update(arm: Arm, backend, pe, tape: str, runner):
    """The update through a task's episode `runner` (unchecked: `make_update` for the simulator,
    `mtask_real.make_update` for the replay wrap it)."""
    rc = backend.rc
    H, L, n = rc.horizon, backend.L, backend.n
    sh = arm.cfg.shared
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
        new_p, new_o, stats = {}, {}, {}
        for i, lv in enumerate(arm.levels()):
            tr = trajs[lv]
            tr = _take_assets(tr, sel) if lv in ("lo", "f") else tr
            new_p[lv], new_o[lv], stats[lv] = ppo_mod.update(
                params[lv], opt_states[lv], tr, jax.random.fold_in(k_upd, i),
                level_apply(arm, lv, L), opt, sh.ppo, level_gamma(arm, lv, L), sh.ppo.ent_coef)
        p = out.parents
        m = p.q != 0
        if hasattr(p, "excluded"):  # the replay: parents excluded by market data are not scored
            m = m & ~p.excluded
        is_bp = 1e4 * jnp.sum(jnp.where(m, p.S, 0.0)) / jnp.maximum(jnp.sum(jnp.where(m, p.notional, 0.0)), TINY)
        log = dict(train_is_bp=is_bp, bad=jnp.sum(out.bad.astype(F32)),
                   gross_bound=jnp.sum(out.gross_bound.astype(F32)),
                   **{f"{lv}_stats": stats[lv] for lv in arm.levels()})
        return new_p, new_o, log

    return update


def make_eval(arm: Arm | None, backend, pe, tape: str = "mandate", control: str | None = None,
              cfg: ArmsCfg | None = None, runner=None):
    """evaluate(params, ep [E], key) -> EpOut [E] (deterministic policies), or a control's.
    `runner` as in `make_update`."""
    runner = T.run_episode if runner is None else runner
    rc = backend.rc
    H, L = rc.horizon, backend.L

    def evaluate(params, ep, key):
        E = ep.key.shape[0]

        def one(e, k):
            if control is not None:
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
        rows.append(dict(field=f"shared.{f.name}", default=_js(d), value=_js(v), changed=v != d,
                         H="applied", F=F_))
    for f in dataclasses.fields(HCfg):
        v, d = getattr(cfg.h, f.name), getattr(base.h, f.name)
        rows.append(dict(field=f"h.{f.name}", default=_js(d), value=_js(v), changed=v != d,
                         H="applied", F="not applicable: the hierarchy itself"))
    hid, cf, ch = f_hidden(cfg, n, skb_dim)
    rows.append(dict(field="f.hidden", default="matched", value=hid, changed=bool(cfg.f.hidden),
                     H=f"{ch} parameters", F=f"{cf} parameters ({cf / ch - 1:+.1%})"))
    return rows


def asymmetric(cfg: ArmsCfg, n: int) -> bool:
    """A subset of assets in the slice level's PPO batch while H's upper levels see every asset's
    reward (review cycle 2, finding 51): not a parity configuration. Anything but 0 or n (all
    assets) counts as a subset."""
    return cfg.shared.slice_assets not in (0, n)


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
           "parity_list", "parity_lines", "parity_lines_rows"]
