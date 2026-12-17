"""The compared architectures: rollouts (one environment, vmapped) and the PPO training loop.

Arms (docs/protocol-m1.md, docs/decisions/M1.md):
  hrl2           ELTRA -> SKB -> SPA (daily) -> EOA (hourly): the proposal.
  hrl3           ELTRA -> SKB -> SPA (daily) -> tactical agent TAA (every 4 h) -> EOA.
  flat           one policy acting hourly on the raw features, orders filled at once.
  hrl2_no_eltra  hrl2 with the SKB carrying the 50 raw features instead of ELTRA's outputs.
  hrl2_no_skb    hrl2 where only the SPA reads the SKB; the EOA sees its directive and the market.
The ablation "without the tactical level" is hrl3 -> hrl2.

Every policy, the EOA included, is the same GRU actor-critic trained with recurrent PPO. Its hidden
state is zero at the start of an episode and is carried through it; for the EOA that means across
parent orders, hour by hour, also in hours with no order to work.

All levels share the hourly primitive clock. A level with decision interval K discounts by
gamma**K per decision (semi-MDP). SPA and TAA rewards are the portfolio reward summed over their
option; the EOA reward is the paper's execution reward (implementation shortfall, fees, fill rate).

SPA (2-level) action: (target weight w in [0, L_max], urgency u in [0, 1]); the directive is
  d = [w, deadline = 1 + round(u (K_spa - 1)) hours]. The paper's d_t = [w_target, rho_limits,
  urgency]; with one asset the risk limit is L_max (fixed), see docs/decisions/M1.md.
SPA (3-level) action: (band centre w_c, band half-width b); TAA action: (position in the band,
  urgency); the TAA's target w = clip(w_c - b + 2 b s, 0, L_max) is the EOA's parent order.
EOA action: fraction f in [0, 1] of the remaining parent quantity to execute this hour; at the
  deadline the remainder is executed (forced), so every parent order completes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import ppo as ppo_mod
from .config import CostConfig, EltraConfig, EnvConfig, PPOConfig, SimParams
from .eltra import EltraState, skb_dim
from .execution import PORT_OBS_DIM, Port, hour_step, init_port, port_obs, target_units
from .features import N_FEATURES
from .market import Episodes, Normalizer, make_episodes
from .nets import gaussian_logp, gru_hidden, gru_init, gru_step, sample_action


@dataclass(frozen=True)
class ArmSpec:
    name: str
    levels: int  # 1 flat, 2 SPA+EOA, 3 SPA+TAA+EOA
    skb: str  # "eltra" or "raw": what the decision levels read from the knowledge base
    eoa_skb: bool = True  # the EOA reads the knowledge base

    @property
    def uses_eltra(self) -> bool:
        return self.skb == "eltra"

    @property
    def needs_feats(self) -> bool:
        return self.skb == "raw"


ARMS: dict[str, ArmSpec] = {
    "hrl2": ArmSpec("hrl2", 2, "eltra"),
    "hrl3": ArmSpec("hrl3", 3, "eltra"),
    "flat": ArmSpec("flat", 1, "raw"),
    "hrl2_no_eltra": ArmSpec("hrl2_no_eltra", 2, "raw"),
    "hrl2_no_skb": ArmSpec("hrl2_no_skb", 2, "eltra", eoa_skb=False),
}

FEEDBACK_DIM = 2
EOA_BASE_DIM = 8


@dataclass(frozen=True)
class Setup:
    """Static configuration shared by rollouts and training."""

    sim: SimParams
    scen: dict
    env: EnvConfig
    cost: CostConfig
    ppo: PPOConfig
    eltra: EltraConfig
    eltra_chunk: int = 4096  # ELTRA windows evaluated at once per run (memory bound only)


def mkt_dim(spec: ArmSpec, ecfg: EltraConfig) -> int:
    return skb_dim(ecfg) if spec.skb == "eltra" else N_FEATURES


def obs_dims(spec: ArmSpec, ecfg: EltraConfig) -> dict[str, int]:
    m = mkt_dim(spec, ecfg)
    if spec.levels == 1:
        return {"flat": PORT_OBS_DIM + m}
    d = {"spa": PORT_OBS_DIM + m + FEEDBACK_DIM,
         "eoa": EOA_BASE_DIM + (m if spec.eoa_skb else 0)}
    if spec.levels == 3:
        d["taa"] = PORT_OBS_DIM + m + 3 + FEEDBACK_DIM
    return d


ACT_DIMS = {"flat": 1, "spa": 2, "taa": 2, "eoa": 1}


def level_names(spec: ArmSpec) -> tuple[str, ...]:
    return {1: ("flat",), 2: ("spa", "eoa"), 3: ("spa", "taa", "eoa")}[spec.levels]


def level_interval(level: str, env: EnvConfig) -> int:
    return {"flat": 1, "spa": env.k_spa, "taa": env.k_taa, "eoa": 1}[level]


def init_params(key, spec: ArmSpec, s: Setup) -> dict:
    dims = obs_dims(spec, s.eltra)
    out = {}
    for i, lv in enumerate(level_names(spec)):
        k = jax.random.fold_in(key, i)
        out[lv] = gru_init(k, dims[lv], ACT_DIMS[lv], s.ppo.hidden)
    return out


class HourInfo(NamedTuple):
    value: jax.Array  # portfolio value at close_{t+1}
    ret: jax.Array
    reward: jax.Array  # portfolio reward (unscaled)
    notional: jax.Array
    spread: jax.Array
    impact: jax.Array
    fee: jax.Array
    is_cost: jax.Array  # dq (p_exec - arrival price) + fee, currency
    w_actual: jax.Array
    w_target: jax.Array  # weight targeted by the order-issuing level
    new_order: jax.Array  # a parent order was issued this hour
    order_active: jax.Array  # a parent order was being worked this hour
    decisions: jax.Array  # policy evaluations this hour (all levels; the EOA runs every hour)
    units: jax.Array  # units held after the hour's fill
    q_target: jax.Array  # target units of the parent order being worked (or of the decision)


class Directive(NamedTuple):
    q_target: jax.Array
    x: jax.Array  # signed parent quantity at issue
    p_arr: jax.Array  # arrival (decision) price
    v_arr: jax.Array
    deadline: jax.Array  # hours from issue, 1..K
    active: jax.Array
    w_target: jax.Array


def _new_directive(port: Port, w, deadline, close, env: EnvConfig) -> Directive:
    q = target_units(port, w, close, env)
    x = q - port.units
    active = jnp.abs(x) * close / port.value > env.done_tol
    return Directive(q, x, close, port.value, deadline, active, jnp.clip(w, 0.0, env.max_leverage))


def _mkt(spec: ArmSpec, ep_t) -> jax.Array:
    return ep_t.skb if spec.skb == "eltra" else ep_t.feats


def _deadline(u, k: int):
    return 1 + jnp.round(u * (k - 1)).astype(jnp.int32)


class _Hour(NamedTuple):  # per-hour slice of Episodes for one environment
    close: jax.Array
    close_next: jax.Array
    volume: jax.Array
    volume_next: jax.Array
    sigma: jax.Array
    ret: jax.Array
    feats: jax.Array
    skb: jax.Array


def _hours(ep: Episodes) -> _Hour:
    return _Hour(ep.close, ep.close_next, ep.volume, ep.volume_next, ep.sigma, ep.ret, ep.feats,
                 ep.skb)


def _reshape(x, *lead):
    """Split the leading axis into `lead`."""
    return jax.tree_util.tree_map(lambda a: a.reshape(*lead, *a.shape[1:]), x)


def _merge(x):
    """Merge the two leading axes."""
    return jax.tree_util.tree_map(lambda a: a.reshape(a.shape[0] * a.shape[1], *a.shape[2:]), x)


def _eoa_block(spec: ArmSpec, s: Setup, p_eoa, det: bool, k_opt: int):
    """Scan body over the hours of one parent order (option of length k_opt hours)."""
    env, cost, P = s.env, s.cost, s.ppo

    def hour(carry, xs):
        port, dirv, h_eoa, key, step, is_acc, used = carry
        hx, h = xs
        rem = dirv.q_target - port.units
        absx = jnp.maximum(jnp.abs(dirv.x), 1e-12)
        sgn = jnp.sign(dirv.x)
        base = jnp.stack([
            jnp.abs(rem) / absx, sgn, (dirv.deadline - h) / k_opt,
            absx * hx.close / port.value,
            jnp.log1p(jnp.abs(rem) * hx.close / jnp.maximum(hx.volume, 1.0)),
            100.0 * sgn * jnp.log(hx.close / dirv.p_arr), 100.0 * hx.sigma, 100.0 * hx.ret])
        obs = jnp.concatenate([base, _mkt(spec, hx)]) if spec.eoa_skb else base
        h_eoa, mean, log_std, v = gru_step(p_eoa, h_eoa, obs)
        key, k = jax.random.split(key)
        a = sample_action(k, mean, log_std, det)
        logp = gaussian_logp(mean, log_std, a)
        forced = h >= dirv.deadline - 1
        frac = jax.nn.sigmoid(a[0])
        order = jnp.where(dirv.active, jnp.where(forced, rem, frac * rem), 0.0)
        port2, info = hour_step(port, order, hx.close, hx.close_next, hx.volume_next, hx.sigma,
                                cost, env)
        slip = info.dq * (info.p_exec - dirv.p_arr)
        rem2 = dirv.q_target - port2.units
        complete = jnp.abs(rem2) * hx.close_next / port2.value < env.done_tol
        r = (-slip / dirv.v_arr - env.lambda_fees * info.fee / dirv.v_arr
             - env.lambda_impact * info.impact_cost / dirv.v_arr
             - env.lambda_speed * jnp.abs(rem2) / absx)
        done = dirv.active & (forced | complete)
        act_f = dirv.active.astype(jnp.float32)
        tr = ppo_mod.Traj(obs, a, logp, v, act_f * r * P.reward_scale_execution,
                          done.astype(jnp.float32),
                          (dirv.active & ~forced).astype(jnp.float32), act_f)
        hi = HourInfo(port2.value, info.ret, info.reward, info.notional, info.spread_cost,
                      info.impact_cost, info.fee, slip + info.fee,
                      port2.units * hx.close_next / port2.value, dirv.w_target,
                      jnp.float32(0.0), act_f, jnp.float32(1.0), port2.units, dirv.q_target)
        used = used + act_f
        dirv = dirv._replace(active=dirv.active & ~done)
        return (port2, dirv, h_eoa, key, step + 1, is_acc + slip + info.fee, used), (tr, hi)

    return hour


def _feedback(is_acc, v_arr, used, k_opt):
    return jnp.stack([1e3 * is_acc / v_arr, used / k_opt])  # IS in units of 10 bps; hours used


def rollout(params: dict, ep: Episodes, key, spec: ArmSpec, s: Setup, det: bool = False):
    """One environment, one episode. Returns ({level: Traj [T_level]}, HourInfo [H])."""
    env = s.env
    H = ep.close.shape[0]
    hx_all = _hours(ep)
    port0 = init_port(env)
    L = env.max_leverage

    if spec.levels == 1:
        p = params["flat"]
        h0 = jnp.zeros((gru_hidden(p),))

        def hour(carry, xs):
            port, h, key, step = carry
            hx = xs
            obs = jnp.concatenate([port_obs(port, hx.close, step, env), _mkt(spec, hx)])
            h, mean, log_std, v = gru_step(p, h, obs)
            key, k = jax.random.split(key)
            a = sample_action(k, mean, log_std, det)
            logp = gaussian_logp(mean, log_std, a)
            w = L * jax.nn.sigmoid(a[0])
            order = target_units(port, w, hx.close, env) - port.units
            active = jnp.abs(order) * hx.close / port.value > env.done_tol
            order = jnp.where(active, order, 0.0)
            port2, info = hour_step(port, order, hx.close, hx.close_next, hx.volume_next,
                                    hx.sigma, s.cost, env)
            slip = info.dq * (info.p_exec - hx.close)
            last = (step == H - 1).astype(jnp.float32)
            tr = ppo_mod.Traj(obs, a, logp, v, info.reward * s.ppo.reward_scale_portfolio, last,
                              jnp.float32(1.0), jnp.float32(1.0))
            af = active.astype(jnp.float32)
            hi = HourInfo(port2.value, info.ret, info.reward, info.notional, info.spread_cost,
                          info.impact_cost, info.fee, slip + info.fee,
                          port2.units * hx.close_next / port2.value, w, af, af, jnp.float32(1.0),
                          port2.units, port.units + order)
            return (port2, h, key, step + 1), (tr, hi)

        _, (tr, hi) = jax.lax.scan(hour, (port0, h0, key, jnp.int32(0)), hx_all)
        return {"flat": tr}, hi

    k_spa = env.k_spa
    D = H // k_spa
    days = _reshape(hx_all, D, k_spa)
    p_spa, p_eoa = params["spa"], params["eoa"]
    h_spa0 = jnp.zeros((gru_hidden(p_spa),))
    h_eoa0 = jnp.zeros((gru_hidden(p_eoa),))
    fb0 = jnp.zeros((FEEDBACK_DIM,))

    if spec.levels == 2:
        eoa_hour = _eoa_block(spec, s, p_eoa, det, k_spa)

        def day(carry, xs):
            port, h, h_eoa, fb, key, step = carry
            dx, di = xs
            hx0 = jax.tree_util.tree_map(lambda a: a[0], dx)
            obs = jnp.concatenate([port_obs(port, hx0.close, step, env), _mkt(spec, hx0), fb])
            h, mean, log_std, v = gru_step(p_spa, h, obs)
            key, k = jax.random.split(key)
            a = sample_action(k, mean, log_std, det)
            logp = gaussian_logp(mean, log_std, a)
            w = L * jax.nn.sigmoid(a[0])
            dl = _deadline(jax.nn.sigmoid(a[1]), k_spa)
            dirv = _new_directive(port, w, dl, hx0.close, env)
            c0 = (port, dirv, h_eoa, key, step, jnp.float32(0.0), jnp.float32(0.0))
            (port, _, h_eoa, key, step, is_acc, used), (tr_e, hi) = jax.lax.scan(
                eoa_hour, c0, (dx, jnp.arange(k_spa)))
            hi = hi._replace(new_order=hi.new_order.at[0].set(dirv.active.astype(jnp.float32)),
                             decisions=hi.decisions.at[0].add(1.0))
            r = hi.reward.sum() * s.ppo.reward_scale_portfolio
            last = (di == D - 1).astype(jnp.float32)
            tr_s = ppo_mod.Traj(obs, a, logp, v, r, last, jnp.float32(1.0), jnp.float32(1.0))
            fb = _feedback(is_acc, dirv.v_arr, used, k_spa)
            return (port, h, h_eoa, fb, key, step), (tr_s, tr_e, hi)

        _, (tr_s, tr_e, hi) = jax.lax.scan(day, (port0, h_spa0, h_eoa0, fb0, key, jnp.int32(0)),
                                           (days, jnp.arange(D)))
        return {"spa": tr_s, "eoa": _merge(tr_e)}, _merge(hi)

    # three levels
    k_taa = env.k_taa
    B = k_spa // k_taa
    p_taa = params["taa"]
    h_taa0 = jnp.zeros((gru_hidden(p_taa),))
    eoa_hour = _eoa_block(spec, s, p_eoa, det, k_taa)

    def block(carry, xs):
        port, h_t, h_e, fb, key, step, wc, bw = carry
        bx, bi = xs
        hx0 = jax.tree_util.tree_map(lambda a: a[0], bx)
        obs = jnp.concatenate([port_obs(port, hx0.close, step, env), _mkt(spec, hx0),
                               jnp.stack([wc, bw, bi / B]), fb])
        h_t, mean, log_std, v = gru_step(p_taa, h_t, obs)
        key, k = jax.random.split(key)
        a = sample_action(k, mean, log_std, det)
        logp = gaussian_logp(mean, log_std, a)
        w = jnp.clip(wc - bw + 2.0 * bw * jax.nn.sigmoid(a[0]), 0.0, L)
        dl = _deadline(jax.nn.sigmoid(a[1]), k_taa)
        dirv = _new_directive(port, w, dl, hx0.close, env)
        c0 = (port, dirv, h_e, key, step, jnp.float32(0.0), jnp.float32(0.0))
        (port, _, h_e, key, step, is_acc, used), (tr_e, hi) = jax.lax.scan(
            eoa_hour, c0, (bx, jnp.arange(k_taa)))
        hi = hi._replace(new_order=hi.new_order.at[0].set(dirv.active.astype(jnp.float32)),
                         decisions=hi.decisions.at[0].add(1.0))
        r = hi.reward.sum() * s.ppo.reward_scale_portfolio
        tr_t = (obs, a, logp, v, r)
        fb = _feedback(is_acc, dirv.v_arr, used, k_taa)
        return (port, h_t, h_e, fb, key, step, wc, bw), (tr_t, tr_e, hi, fb)

    def day3(carry, xs):
        # fb_s: the SPA's feedback, aggregated over the previous day's parent orders (summed
        # shortfall, mean fraction of time used); fb_t: the TAA's, from its last parent order
        port, h_s, h_t, h_e, fb_s, fb_t, key, step = carry
        dx, di = xs
        hx0 = jax.tree_util.tree_map(lambda a: a[0], dx)
        obs = jnp.concatenate([port_obs(port, hx0.close, step, env), _mkt(spec, hx0), fb_s])
        h_s, mean, log_std, v = gru_step(p_spa, h_s, obs)
        key, k = jax.random.split(key)
        a = sample_action(k, mean, log_std, det)
        logp = gaussian_logp(mean, log_std, a)
        wc = L * jax.nn.sigmoid(a[0])
        bw = 0.5 * L * jax.nn.sigmoid(a[1])
        bxs = _reshape(dx, B, k_taa)
        c0 = (port, h_t, h_e, fb_t, key, step, wc, bw)
        (port, h_t, h_e, fb_t, key, step, _, _), (tr_t, tr_e, hi, fbs) = jax.lax.scan(
            block, c0, (bxs, jnp.arange(B)))
        fb_s = jnp.stack([fbs[:, 0].sum(), fbs[:, 1].mean()])
        hi = _merge(hi)
        hi = hi._replace(decisions=hi.decisions.at[0].add(1.0))
        r = hi.reward.sum() * s.ppo.reward_scale_portfolio
        last = (di == D - 1).astype(jnp.float32)
        tr_s = ppo_mod.Traj(obs, a, logp, v, r, last, jnp.float32(1.0), jnp.float32(1.0))
        return (port, h_s, h_t, h_e, fb_s, fb_t, key, step), (tr_s, tr_t, _merge(tr_e), hi)

    c0 = (port0, h_spa0, h_taa0, h_eoa0, fb0, fb0, key, jnp.int32(0))
    _, (tr_s, tr_t, tr_e, hi) = jax.lax.scan(day3, c0, (days, jnp.arange(D)))
    obs_t, a_t, lp_t, v_t, r_t = (_merge(x) for x in tr_t)
    last_t = jnp.zeros((D * B,)).at[-1].set(1.0)
    ones = jnp.ones((D * B,))
    tr_taa = ppo_mod.Traj(obs_t, a_t, lp_t, v_t, r_t, last_t, ones, ones)
    return {"spa": tr_s, "taa": tr_taa, "eoa": _merge(tr_e)}, _merge(hi)


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------
def apply_seq(p: dict, obs: jax.Array):
    """Re-evaluate a policy over whole episodes, obs [n, T, o], from a zero hidden state."""

    def step(h, x):
        h, mean, _, v = gru_step(p, h, x)
        return h, (mean, v)

    def one(o):
        return jax.lax.scan(step, jnp.zeros((gru_hidden(p),)), o)[1]

    mean, v = jax.vmap(one)(obs)
    return mean, p["log_std"], v


def episodes_for(spec: ArmSpec, s: Setup, key, scenario_ids, norm: Normalizer,
                 eltra: EltraState | None, n_envs: int) -> Episodes:
    return make_episodes(key, n_envs, scenario_ids, s.sim, s.scen, s.env, s.eltra, norm,
                         eltra if spec.uses_eltra else None, spec.needs_feats,
                         eltra_chunk=s.eltra_chunk)


def make_train(spec: ArmSpec, s: Setup, n_envs: int, n_updates: int):
    """Returns train(data_key, policy_key, lr, ent_coef, eltra_state, norm) -> (params, logs).

    data_key drives the training market paths and scenario draws and is shared by all arms for a
    given seed (common random numbers); policy_key drives initialization and exploration."""
    levels = level_names(spec)
    n_scen = s.scen["scale"].shape[0]

    def train(data_key, policy_key, lr, ent_coef, eltra: EltraState, norm: Normalizer):
        params = init_params(jax.random.fold_in(policy_key, 0), spec, s)
        opt = ppo_mod.make_optimizer(lr, s.ppo)
        opt_states = {lv: opt.init(params[lv]) for lv in levels}

        def update(carry, u):
            params, opt_states = carry
            kd = jax.random.fold_in(data_key, u)
            k_sc, k_ep = jax.random.split(kd)
            ids = jax.random.randint(k_sc, (n_envs,), 0, n_scen)
            ep = episodes_for(spec, s, k_ep, ids, norm, eltra, n_envs)
            kp = jax.random.fold_in(policy_key, u + 1)
            k_roll, k_upd = jax.random.split(kp)
            trajs, hi = jax.vmap(lambda e, k: rollout(params, e, k, spec, s, False))(
                ep, jax.random.split(k_roll, n_envs))
            new_p, new_o, stats = {}, {}, {}
            for i, lv in enumerate(levels):
                gamma = s.ppo.gamma ** level_interval(lv, s.env)
                new_p[lv], new_o[lv], stats[lv] = ppo_mod.update(
                    params[lv], opt_states[lv], trajs[lv], jax.random.fold_in(k_upd, i),
                    apply_seq, opt, s.ppo, gamma, ent_coef)
            log = dict(episode_return=(hi.value[:, -1] / s.env.initial_capital - 1.0).mean(),
                       **{f"{lv}_stats": stats[lv] for lv in levels})
            return (new_p, new_o), log

        (params, _), logs = jax.lax.scan(update, (params, opt_states), jnp.arange(n_updates))
        return params, logs

    return train


def make_eval(spec: ArmSpec, s: Setup):
    """evaluate(params, eltra_state, norm, key, scenario_ids) -> HourInfo [N, H] (deterministic
    policies, mean actions)."""

    def evaluate(params, eltra: EltraState, norm: Normalizer, key, scenario_ids):
        n = scenario_ids.shape[0]
        ep = episodes_for(spec, s, key, scenario_ids, norm, eltra, n)
        _, hi = jax.vmap(lambda e, k: rollout(params, e, k, spec, s, True))(
            ep, jax.random.split(jax.random.fold_in(key, 1), n))
        return hi, ep.regime

    return evaluate
