"""M1's arms on N assets: rollouts (one environment, vmapped), PPO training, evaluation.

Imported from M1 unchanged: the networks (`m1.nets`), the PPO update (`m1.ppo`), the reward
definitions and their weights (`m1.config.EnvConfig`, `PPOConfig`), the option structure and the
deadline rule (`m1.arms`), the CVaR estimator (`m1.execution.cvar_ru`), ELTRA (`m1.eltra`). What N
assets change (docs/decisions/XL.md, 2026-12-17, "multi-asset agents"):

* Portfolio observation (M1's `port_obs`, 6): per-asset weights and eligibility (N + N), cash,
  drawdown, log wealth, time, trailing CVaR: 2N + 5.
* SPA action (item C's action set, Delta^{N-1} x [0, L_max]): leverage l = L_max sigmoid(a_0) and
  simplex s = softmax(a_2..a_{N+1}) over eligible assets, target w = l s (long-only, signed cash
  c = 1 - sum w, gross <= L_max); urgency sigmoid(a_1) -> one deadline for the directive (M1's
  rule). For N = 1 this is M1's SPA plus one inert logit.
* Three levels: SPA band centre w_c = l s and half-width b = 0.5 L_max sigmoid(a_1) / N (M1's band
  for N = 1); the TAA's per-asset position in the band, w_a = clip(w_c,a - b + 2 b sigmoid(a_a)),
  scaled down if sum w > L_max, and its urgency.
* EOA: one recurrent policy (M1's GRU) with shared weights applied per asset (as ELTRA), with
  one hidden state per asset carried through the episode, evaluated at every decision (every hour,
  every slice at 5 minutes) with or without an order, as M1's recurrent EOA. Observation: M1's 8
  quantities of the asset's parent order (+ the asset's ELTRA outputs unless `hrl2_no_skb`) and,
  with 5-minute execution, 4 slice observations (slice index, last slice return, volume, spread).
  Hourly mode:
  M1's action (fraction of the remaining parent this hour; remainder forced at the deadline).
  5-minute mode: per slice, the share of the remaining parent sent as a market order and the share
  rested passively; in the deadline hour the market share is at least the TWAP pace (the
  participation cap can still leave a remainder). M1's per-hour reward, per asset, as a fraction of
  the portfolio value at the decision: -(paid - filled x arrival price)/V (fees included, lambda_fees
  = 1) - lambda_speed |remaining| / |parent| (per slice: lambda_speed / 12). PPO episodes are parent
  orders per asset; with many assets and slices, a random subset of `eoa_assets` assets per
  environment and update enters the EOA's PPO batch (every asset acts).
* Flat: target weights as the SPA (no urgency), filled at once (hourly) or, at the finest cadence
  with 5-minute execution, a new target at every slice sent as market orders; its per-slice
  reward is the slice return minus the hour's risk terms / (24 x 12).

Portfolio reward per hour (M1): R_t - (lambda_risk CVaR_0.95 + lambda_dd DD_t) / 24, with R_t the
net simple return of the portfolio marked at the fundamental (XL's value).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import paths  # noqa: F401
from m1 import ppo as ppo_mod  # noqa: E402
from m1.arms import FEEDBACK_DIM, _deadline, _merge, _reshape  # noqa: E402
from m1.config import EnvConfig as M1Env  # noqa: E402
from m1.execution import cvar_ru  # noqa: E402
from m1.arms import apply_seq as m1_apply_seq  # noqa: E402
from m1.nets import gaussian_logp, gru_hidden, gru_init, gru_step, sample_action  # noqa: E402

from .backend import SliceObs  # noqa: E402
from .config import N_FEATURES, RunCfg  # noqa: E402
from .market import MarketEp  # noqa: E402

F32 = jnp.float32
TINY = 1e-12
SKB_DIM = 8  # ELTRA outputs with M2's five regimes (m1.eltra.skb_dim); the replay's per-fold
#             ELTRA has six classes (xl.real_inputs.skb_dim = 9): pass `skb_dim` to init_params
EOA_BASE = 8  # M1's EOA observation
EOA_SLICE = 4  # slice index, last slice return, slice volume, spread


@dataclass(frozen=True)
class ArmSpec:
    name: str
    levels: int  # 1 flat, 2 SPA+EOA, 3 SPA+TAA+EOA
    skb: str  # "eltra": ELTRA outputs; "raw": M1's 50 features; "filter": ELTRA with the
    #           reference filter's posterior in place of its regime probabilities (XL-2)
    eoa_skb: bool = True
    capacity: bool = False  # hrl2 with the hidden size giving hrl3's parameter count (XL-5)

    @property
    def uses_eltra(self) -> bool:
        return self.skb in ("eltra", "filter")

    @property
    def needs_feats(self) -> bool:
        return self.skb == "raw"


ARMS: dict[str, ArmSpec] = {
    "hrl2": ArmSpec("hrl2", 2, "eltra"),
    "hrl3": ArmSpec("hrl3", 3, "eltra"),
    "flat": ArmSpec("flat", 1, "raw"),
    "hrl2_no_eltra": ArmSpec("hrl2_no_eltra", 2, "raw"),
    "hrl2_no_skb": ArmSpec("hrl2_no_skb", 2, "eltra", eoa_skb=False),
    "hrl2_filter": ArmSpec("hrl2_filter", 2, "filter"),
    "hrl2_cap": ArmSpec("hrl2_cap", 2, "eltra", capacity=True),
}
# Every level is M1's GRU actor-critic with recurrent PPO (M1, "recurrent EOA policy"); the EOA's
# hidden state is per asset and carried through the episode, every hour (every slice at 5 minutes),
# with or without an order to work.
RECURRENT = {"flat": True, "spa": True, "taa": True, "eoa": True}


def level_names(spec: ArmSpec) -> tuple[str, ...]:
    return {1: ("flat",), 2: ("spa", "eoa"), 3: ("spa", "taa", "eoa")}[spec.levels]


def level_interval(level: str, rc: RunCfg) -> float:
    """Hours per decision (the discount of a level is gamma ** interval, M1's semi-MDP)."""
    fine = 1.0 / rc.n_sub
    return {"flat": fine, "spa": rc.m1env.k_spa, "taa": rc.m1env.k_taa, "eoa": fine}[level]


def mkt_dim(spec: ArmSpec, skb_dim: int = SKB_DIM) -> int:
    return N_FEATURES if spec.skb == "raw" else skb_dim


def port_dim(n: int) -> int:
    return 2 * n + 5


def obs_dims(spec: ArmSpec, n: int, execution: bool, skb_dim: int = SKB_DIM) -> dict:
    m = n * mkt_dim(spec, skb_dim)
    P = port_dim(n)
    if spec.levels == 1:
        if execution:
            return {"flat": (P + 3 * n + 1, n * N_FEATURES)}  # (per-slice part, hourly part)
        return {"flat": P + m}
    d = {"spa": P + m + FEEDBACK_DIM,
         "eoa": EOA_BASE + (EOA_SLICE if execution else 0)
         + (mkt_dim(spec, skb_dim) if spec.eoa_skb else 0)}
    if spec.levels == 3:
        d["taa"] = P + m + n + 2 + FEEDBACK_DIM
    return d


def act_dims(spec: ArmSpec, n: int, execution: bool) -> dict:
    return {"flat": n + 1, "spa": n + 2, "taa": n + 1, "eoa": 2 if execution else 1}


def init_params(key, spec: ArmSpec, rc: RunCfg, n: int, hidden: int | None = None,
                skb_dim: int = SKB_DIM) -> dict:
    hidden = hidden or rc.hidden
    dims, acts = obs_dims(spec, n, rc.execution, skb_dim), act_dims(spec, n, rc.execution)
    out = {}
    for i, lv in enumerate(level_names(spec)):
        k = jax.random.fold_in(key, i)
        d = dims[lv]
        d = sum(d) if isinstance(d, tuple) else d
        out[lv] = gru_init(k, d, acts[lv], hidden)
    return out


def n_params(tree) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(tree)))


def matched_hidden(rc: RunCfg, n: int, skb_dim: int = SKB_DIM) -> int:
    """Hidden size of hrl2's levels whose total parameter count is closest to hrl3's at
    rc.hidden (XL-5's capacity control). Parameter counts depend on shapes only."""
    target = n_params(jax.eval_shape(lambda k: init_params(k, ARMS["hrl3"], rc, n,
                                                           skb_dim=skb_dim),
                                     jax.random.PRNGKey(0)))
    best, best_gap = rc.hidden, None
    for h in range(rc.hidden, 4 * rc.hidden + 1, 2):
        c = n_params(jax.eval_shape(lambda k, h=h: init_params(k, ARMS["hrl2"], rc, n, h,
                                                               skb_dim),
                                    jax.random.PRNGKey(0)))
        gap = abs(c - target)
        if best_gap is None or gap < best_gap:
            best, best_gap = h, gap
    return best


def hidden_for(spec: ArmSpec, rc: RunCfg, n: int, skb_dim: int = SKB_DIM) -> int:
    return matched_hidden(rc, n, skb_dim) if spec.capacity else rc.hidden


# ------------------------------------------------------------------------------------------------
# Portfolio risk state (M1's Port without the accounting, which the backend does)
# ------------------------------------------------------------------------------------------------
class Risk(NamedTuple):
    value: jax.Array
    peak: jax.Array
    v0: jax.Array
    buf: jax.Array  # [cvar_window] trailing hourly losses
    idx: jax.Array
    alive: jax.Array  # [] bool; False from the hour the environment reports ruin (absorbing)


def risk_init(v0, env: M1Env) -> Risk:
    v0 = jnp.asarray(v0, F32)
    return Risk(v0, v0, v0, jnp.zeros((env.cvar_window,), F32), jnp.int32(0), jnp.bool_(True))


def risk_step(rk: Risk, value, ret, env: M1Env, ruined=False):
    """M1's execution.hour_step risk part: peak, drawdown, loss buffer, CVaR, reward. After ruin
    the reward is 0 and the state absorbing (no more trading; PPO samples masked)."""
    peak = jnp.maximum(rk.peak, value)
    dd = 1.0 - value / peak
    buf = rk.buf.at[rk.idx].set(-ret)
    cv = cvar_ru(buf, env.cvar_beta)
    reward = jnp.where(rk.alive, ret - (env.lambda_risk * cv + env.lambda_dd * dd) / 24.0, 0.0)
    alive = rk.alive & ~jnp.asarray(ruined, bool)
    return Risk(value, peak, rk.v0, buf, (rk.idx + 1) % env.cvar_window, alive), reward, dd, cv


def port_obs(rk: Risk, value, w, elig, cash_w, step, env: M1Env):
    return jnp.concatenate([
        w, elig, jnp.stack([cash_w, 1.0 - value / jnp.maximum(rk.peak, value),
                            10.0 * jnp.log(value / rk.v0), step / env.horizon,
                            100.0 * cvar_ru(rk.buf, env.cvar_beta)])])


def simplex_weights(a_lev, logits, elig, L):
    """Item C's action set: L sigmoid(a_lev) x softmax over eligible assets."""
    lg = jnp.where(elig > 0, logits, -1e9)
    s = jax.nn.softmax(lg) * (elig > 0)
    return L * jax.nn.sigmoid(a_lev) * s


# ------------------------------------------------------------------------------------------------
# Records
# ------------------------------------------------------------------------------------------------
class HourRec(NamedTuple):
    """M1's HourInfo fields (envs_xl.m1_interface.HourInfo: per-asset fields are [N]) plus XL's
    opportunity cost, gross exposure and ruin flag."""

    value: jax.Array
    ret: jax.Array
    reward: jax.Array  # portfolio reward (M1, unscaled)
    notional: jax.Array
    spread: jax.Array
    impact: jax.Array
    fee: jax.Array
    is_cost: jax.Array  # sum fills x (exec price - issuing decision's mid) + fees
    w_actual: jax.Array  # [N]
    w_target: jax.Array  # [N]
    new_order: jax.Array  # parent orders (assets) issued this hour
    order_active: jax.Array  # a parent order was worked this hour
    decisions: jax.Array  # policy evaluations this hour (per-asset EOA decisions counted)
    units: jax.Array  # [N]
    q_target: jax.Array  # [N]
    opp: jax.Array  # opportunity cost of the hour's unfilled parent (env, vs the hour's arrival)
    gross: jax.Array
    ruined: jax.Array
    px: jax.Array  # [N] conversion price after the hour (to recompute notionals in tests)
    bad: jax.Array  # [] 1 if any policy output of the hour is not finite (a diverged policy)


class Dirv(NamedTuple):
    q: jax.Array  # [N] target units
    x: jax.Array  # [N] signed parent at issue
    p_arr: jax.Array  # [N] arrival mid at the decision
    v_arr: jax.Array  # [] portfolio value at the decision
    deadline: jax.Array  # [] hours from issue, 1..K
    active: jax.Array  # [N] bool
    w: jax.Array  # [N] target weights
    slot: jax.Array  # [N] asset identity of each slot at issue (a directive is bound to it)


class HX(NamedTuple):
    """Per-hour market slice of one environment (from MarketEp) plus the env hour key."""

    close: jax.Array
    volume: jax.Array
    sigma: jax.Array
    ret: jax.Array
    mkt: jax.Array  # [N, mkt_dim]
    elig: jax.Array
    slot: jax.Array  # [N] identity of the asset in each slot this hour
    hkey: jax.Array
    step: jax.Array


def _mkt(spec: ArmSpec, ep: MarketEp):
    if spec.skb == "raw":
        return ep.feats
    if spec.skb == "filter":  # ELTRA's forecasts and confidence, the filter's regime posterior
        post = jnp.broadcast_to(ep.filt[:, None, :], ep.skb.shape[:2] + (ep.filt.shape[-1],))
        return jnp.concatenate([ep.skb[..., :2], post, ep.skb[..., 2 + post.shape[-1]:]], -1)
    return ep.skb


def hours_of(spec: ArmSpec, ep: MarketEp, backend) -> HX:
    rc = backend.rc
    keys = backend.hour_keys(ep)[rc.warmup: rc.warmup + rc.horizon]
    return HX(ep.close, ep.volume, ep.sigma, ep.ret, _mkt(spec, ep), ep.elig, ep.slot,
              keys, jnp.arange(rc.horizon))


def _state_view(backend, bs, params):
    """Positions, prices, value, slot weights and the cash weight from the backend (on the replay,
    holdings outside the slots are neither slot weight nor cash)."""
    pos = backend.pos(bs)
    px, mid, v = backend.marks(bs, params)
    w = pos * px / v
    return pos, px, mid, v, w, backend.cash_w(bs, params)


def _new_dirv(backend, bs, params, w, deadline, env: M1Env, slot, alive) -> Dirv:
    pos, px, mid, v, _, _ = _state_view(backend, bs, params)
    q = w * v / px
    x = q - pos
    active = (jnp.abs(x) * px / v > env.done_tol) & alive
    return Dirv(q, x, mid, v, deadline, active, w, slot)


def _eoa_policy(p, h, obs, key, det):
    """One EOA step for every asset: shared GRU weights, per-asset hidden state h [N, hidden]."""
    h, mean, log_std, v = jax.vmap(gru_step, (None, 0, 0))(p, h, obs)
    a = sample_action(key, mean, log_std, det)
    return a, gaussian_logp(mean, log_std, a), v, h


# ------------------------------------------------------------------------------------------------
# EOA: one hour of a directive (hourly or 5-minute execution)
# ------------------------------------------------------------------------------------------------
def gather_state(h_tab, slot, slot_prev, n_ids: int):
    """The EOA's hidden state belongs to the asset, not to the slot. h_tab [n_ids + 1, hidden] has
    one row per asset identity and a dummy row for empty slots (slot -1). An asset that was in no
    slot in the previous hour (replay: entering the top 20) starts from zero. Returns the
    per-slot states and the rows to write them back to."""
    idx = jnp.where(slot >= 0, slot, n_ids)
    was = (slot[:, None] == slot_prev[None, :]).any(1) & (slot >= 0)
    return jnp.where(was[:, None], h_tab[idx], 0.0), idx


def _eoa_hour_fn(spec: ArmSpec, rc: RunCfg, backend, params_env, p_eoa, det: bool, k_opt: int,
                 sel):
    env, P = rc.m1env, rc.ppo
    L = rc.n_sub
    execution = rc.execution
    tol = env.done_tol

    n_ids = backend.n_ids

    def hour(carry, xs):
        bs, rk, dirv, (h_tab, slot_prev), key, is_acc, used = carry
        hx, h = xs
        # a directive is bound to the asset each slot held at issue; it is cancelled when the slot
        # changes asset (replay: monthly re-ranking), and nothing trades after ruin
        dirv = dirv._replace(active=dirv.active & (hx.slot == dirv.slot) & rk.alive)
        h_e, idx = gather_state(h_tab, hx.slot, slot_prev, n_ids)
        pos, px, mid, v, _, _ = _state_view(backend, bs, params_env)
        rem0 = dirv.q - pos
        absx = jnp.maximum(jnp.abs(dirv.x), TINY)
        sgn = jnp.sign(dirv.x)
        forced = h >= dirv.deadline - 1
        active0 = dirv.active
        # executable this hour: item C can leave no room for a pending buy (no cash); such a
        # parent stays in the directive but gives no policy sample, reward or speed penalty
        feas = backend.feasible(bs, jnp.where(active0, dirv.q, pos), params_env)
        can = jnp.abs(feas - pos) * px / v > tol

        def base(rem, px_, mid_, v_, tfrac):
            return jnp.stack([
                jnp.abs(rem) / absx, sgn, jnp.broadcast_to((dirv.deadline - tfrac) / k_opt, rem.shape),
                absx * px_ / v_, jnp.log1p(jnp.abs(rem) * hx.close / jnp.maximum(hx.volume, 1.0)),
                100.0 * sgn * jnp.log(mid_ / dirv.p_arr), 100.0 * hx.sigma, 100.0 * hx.ret], -1)

        key, k_pol = jax.random.split(key)
        if not execution:
            obs = base(rem0, px, mid, v, h.astype(F32))
            if spec.eoa_skb:
                obs = jnp.concatenate([obs, hx.mkt], -1)
            a, logp, val, h_e = _eoa_policy(p_eoa, h_e, obs, k_pol, det)
            f = jax.nn.sigmoid(a[:, 0])
            g = jnp.where(active0, jnp.where(forced, rem0, f * rem0), 0.0)
            bs2, out, _, _ = backend.hour(bs, pos + g, hx.hkey, params_env)
            aux = jax.tree_util.tree_map(lambda z: z[None], (obs, a, logp, val))
            act = active0[None]
        else:
            target = jnp.where(active0, dirv.q, pos)

            def ex(so: SliceObs, j, c):
                kk, run, h_e = c
                jf = j.astype(F32)
                rem = dirv.q - so.pos
                # completion with the marks of this moment (after slice j - 1): a complete parent
                # stops trading for the rest of its directive
                comp = jnp.abs(rem) * so.px / so.value < tol
                run = run & ~(comp & (j > 0))
                o = jnp.concatenate([
                    base(rem, so.px, so.mid, so.value, h.astype(F32) + jf / L),
                    jnp.stack([jnp.full_like(rem, jf / L), 100.0 * so.sub_ret,
                               jnp.log(jnp.maximum(so.volume, 1e-6)), 1e4 * so.half_spread], -1)],
                    -1)
                if spec.eoa_skb:
                    o = jnp.concatenate([o, hx.mkt], -1)
                kk, ks = jax.random.split(kk)
                a, logp, val, h_e = _eoa_policy(p_eoa, h_e, o, ks, det)
                aggr = jax.nn.sigmoid(a[:, 0])
                aggr = jnp.where(forced, jnp.maximum(aggr, 1.0 / (L - jf)), aggr)
                aggr = jnp.where(run, aggr, 0.0)
                passive = jnp.where(run, jax.nn.sigmoid(a[:, 1]), 0.0)
                return aggr, passive, None, (kk, run, h_e), (o, a, logp, val, run, comp)

            bs2, out, (_, _, h_e), aux6 = backend.hour(bs, target, hx.hkey, params_env, ex,
                                                       (k_pol, active0, h_e))
            o_e, a_e, lp_e, v_e, act, comp_before = aux6
            aux = (o_e, a_e, lp_e, v_e)

        h_tab = h_tab.at[idx].set(h_e)  # back to the assets' rows (empty slots: the dummy row)
        bad = ~jnp.isfinite(aux[1]).all()
        pos2, px2, v2 = out.pos_end, out.px_end, out.value
        w2 = pos2 * px2 / v2  # the hour's end, in the layout of its decision
        slip = out.paid - out.fill * dirv.p_arr  # [L, N]
        rem_after = rem0 - jnp.cumsum(out.fill, 0)
        comp_end = jnp.abs(rem_after[-1]) * px2 / v2 < tol
        if execution:  # completion after slice j = the check before slice j + 1; the last at hour end
            complete = jnp.concatenate([comp_before[1:], comp_end[None]], 0)
        else:
            complete = comp_end[None]
        last = (jnp.arange(L) == L - 1)[:, None]
        ret = jnp.expm1(out.logret)
        rk2, preward, _, _ = risk_step(rk, out.value, ret, env, out.ruined)
        ruin_now = rk.alive & ~rk2.alive
        done = act & (complete | (forced & last) | (ruin_now & last))  # ruin ends every parent
        r = -slip / dirv.v_arr - (env.lambda_speed / L) * jnp.abs(rem_after) / absx
        act_m = act & can[None]
        actf = act_m.astype(F32)
        # the action is fully forced in the deadline's last decision (hourly: the whole hour)
        pmask = act_m & ~(forced & last)
        obs_e, a_e, lp_e, v_e = aux
        take = lambda z: z[:, sel]  # noqa: E731  (EOA PPO subset of assets)
        tr = ppo_mod.Traj(take(obs_e), take(a_e), take(lp_e), take(v_e),
                          take(actf * r * P.reward_scale_execution), take(done.astype(F32)),
                          take(pmask.astype(F32)), take(actf))
        # the recurrent EOA is evaluated for every asset at every decision (M1: every hour)
        hi = HourRec(out.value, ret, preward, out.notional, out.spread, out.impact, out.fee,
                     jnp.sum(slip) + out.extra_is, w2, dirv.w, jnp.float32(0.0),
                     jnp.any(active0).astype(F32), jnp.float32(L * pos.shape[0]), pos2, dirv.q,
                     out.opp, out.gross, out.ruined, px2, bad.astype(F32))
        is_acc = is_acc + jnp.sum(slip)
        used = used + jnp.any(active0).astype(F32)
        dirv = dirv._replace(active=active0 & ~jnp.any(done, 0))
        return (bs2, rk2, dirv, (h_tab, hx.slot), key, is_acc, used), (tr, hi)

    return hour


def _feedback(is_acc, v_arr, used, k_opt):
    return jnp.stack([1e3 * is_acc / v_arr, used / k_opt])


def _first(tree):
    return jax.tree_util.tree_map(lambda a: a[0], tree)


def _eoa_traj(tr, n_axes: int):
    """Merge the first n_axes (time) axes and put the asset axis first: [K, T, ...]."""
    def f(a):
        a = a.reshape(-1, *a.shape[n_axes:])
        return jnp.swapaxes(a, 0, 1)
    return jax.tree_util.tree_map(f, tr)


class SplitObs(NamedTuple):
    """Observation of the flat agent at 5-minute cadence: a per-slice part [T, o_s] and an hourly
    part [H, o_h] (the 50 x N raw features, constant within the hour), stored once per hour. The
    policy input at slice t is concat(step[t], hourly[t // 12]), M1's GRU on that vector."""

    step: jax.Array
    hourly: jax.Array

    @property
    def shape(self):  # m1.ppo.update reads traj.obs.shape[0] (environments)
        return self.step.shape


def gru_step_pre(p: dict, h, pre):
    """m1.nets.gru_step with the embedding's pre-activation given (x = tanh(pre)): the same
    arithmetic after the first dense layer (tested equal)."""
    x = jnp.tanh(pre)
    gx = x @ p["gx"]["w"] + p["gx"]["b"]
    gh = h @ p["gh"]["w"] + p["gh"]["b"]
    xr, xz, xn = jnp.split(gx, 3, axis=-1)
    hr, hz, hn = jnp.split(gh, 3, axis=-1)
    r = jax.nn.sigmoid(xr + hr)
    z = jax.nn.sigmoid(xz + hz)
    n = jnp.tanh(xn + r * hn)
    h = (1.0 - z) * n + z * h
    mean = h @ p["a"]["w"] + p["a"]["b"]
    v = (jnp.tanh(h @ p["c1"]["w"] + p["c1"]["b"]) @ p["c2"]["w"] + p["c2"]["b"])[..., 0]
    return h, mean, p["log_std"], v


# ------------------------------------------------------------------------------------------------
# Rollout of one environment
# ------------------------------------------------------------------------------------------------
def rollout(params: dict, ep: MarketEp, key, spec: ArmSpec, backend, params_env, det: bool = False):
    """One environment, one episode. Returns ({level: Traj}, HourRec [H]). The EOA's Traj is
    [K, H * n_sub, ...] (K assets of the PPO subset); the others [T_level, ...]."""
    rc = backend.rc
    env, P = rc.m1env, rc.ppo
    L_max = env.max_leverage
    H, L = rc.horizon, rc.n_sub
    pe = backend.params(ep, params_env)
    hx_all = hours_of(spec, ep, backend)
    bs0 = backend.start(ep, pe)
    rk0 = risk_init(backend.marks(bs0, pe)[2], env)
    n = ep.close.shape[-1]
    key, k_sel = jax.random.split(key)
    K = rc.eoa_assets or n
    sel = jax.random.permutation(k_sel, n)[:K] if K < n else jnp.arange(n)

    if spec.levels == 1:
        p = params["flat"]
        h0 = jnp.zeros((gru_hidden(p),))
        if not rc.execution:
            def hour(carry, hx):
                bs, rk, h, key = carry
                pos, px, mid, v, w_act, cash_w = _state_view(backend, bs, pe)
                obs = jnp.concatenate([port_obs(rk, v, w_act, hx.elig, cash_w, hx.step, env),
                                       hx.mkt.ravel()])
                h, mean, log_std, val = gru_step(p, h, obs)
                key, k = jax.random.split(key)
                a = sample_action(k, mean, log_std, det)
                logp = gaussian_logp(mean, log_std, a)
                w = simplex_weights(a[0], a[1:], hx.elig, L_max)
                order = w * v / px - pos
                active = (jnp.abs(order) * px / v > env.done_tol) & rk.alive
                order = jnp.where(active, order, 0.0)
                bs2, out, _, _ = backend.hour(bs, pos + order, hx.hkey, pe)
                ret = jnp.expm1(out.logret)
                rk2, preward, _, _ = risk_step(rk, out.value, ret, env, out.ruined)
                pos2, px2, v2 = out.pos_end, out.px_end, out.value
                w2 = pos2 * px2 / v2  # the hour's end, in the layout of its decision
                last = ((hx.step == H - 1) | (rk.alive & ~rk2.alive)).astype(F32)
                m = rk.alive.astype(F32)
                tr = ppo_mod.Traj(obs, a, logp, val, preward * P.reward_scale_portfolio, last, m, m)
                af = jnp.any(active).astype(F32)
                hi = HourRec(out.value, ret, preward, out.notional, out.spread, out.impact,
                             out.fee, jnp.sum(out.paid - out.fill * mid) + out.extra_is, w2, w,
                             jnp.sum(active).astype(F32), af, jnp.float32(1.0), pos2, pos + order,
                             out.opp, out.gross, out.ruined, px2, (~jnp.isfinite(a).all()).astype(F32))
                return (bs2, rk2, h, key), (tr, hi)

            _, (tr, hi) = jax.lax.scan(hour, (bs0, rk0, h0, key), hx_all)
            return {"flat": tr}, hi

        def hour(carry, hx):  # flat at the finest cadence: a target at every slice
            bs, rk, h, key = carry
            pos = backend.pos(bs)
            hourly = hx.mkt.ravel()
            cv0 = cvar_ru(rk.buf, env.cvar_beta)

            def ex(so: SliceObs, j, c):
                h, kk, mid_prev, opp = c
                jf = j.astype(F32)
                # the remainder of the previous slice's order is replaced: its opportunity cost
                # runs from that order's arrival mid to now
                opp = opp + jnp.where(j > 0, jnp.sum(so.rem * (so.mid - mid_prev)), 0.0)
                step_obs = jnp.concatenate([
                    so.weights, hx.elig,
                    jnp.stack([so.cash_w, 1.0 - so.value / jnp.maximum(rk.peak, so.value),
                               10.0 * jnp.log(so.value / rk.v0), (hx.step + jf / L) / H,
                               100.0 * cv0]),
                    100.0 * so.sub_ret, jnp.log(jnp.maximum(so.volume, 1e-6)),
                    1e4 * so.half_spread, jnp.stack([jf / L])])
                h, mean, log_std, val = gru_step(p, h, jnp.concatenate([step_obs, hourly]))
                kk, ks = jax.random.split(kk)
                a = sample_action(ks, mean, log_std, det)
                logp = gaussian_logp(mean, log_std, a)
                w = simplex_weights(a[0], a[1:], hx.elig, L_max)
                tgt = w * so.value / so.px
                order = tgt - so.pos
                act = (jnp.abs(order) * so.px / so.value > env.done_tol) & rk.alive
                one = jnp.ones_like(order)
                return one, jnp.zeros_like(order), jnp.where(act, order, 0.0), \
                    (h, kk, so.mid, opp), (step_obs, a, logp, val, w, jnp.sum(act).astype(F32),
                                           so.mid, jnp.where(act, tgt, so.pos))

            c0 = (h, key, jnp.zeros_like(pos), jnp.float32(0.0))
            bs2, out, (h, key, mid_last, opp), aux = backend.hour(bs, pos, hx.hkey, pe, ex, c0)
            step_obs, a, logp, val, ws, nact, mids, tgts = aux
            opp = opp + jnp.sum(out.rem_end * (out.mid_end - mid_last))
            ret = jnp.expm1(out.logret)
            rk2, preward, dd, cv = risk_step(rk, out.value, ret, env, out.ruined)
            pen = (env.lambda_risk * cv + env.lambda_dd * dd) / (24.0 * L)
            r_sl = (jnp.expm1(out.slice_logret) - pen) * P.reward_scale_portfolio
            r_sl = jnp.where(rk.alive, r_sl, 0.0)
            ends = (hx.step == H - 1) | (rk.alive & ~rk2.alive)
            last = (ends & (jnp.arange(L) == L - 1)).astype(F32)
            m = jnp.full((L,), rk.alive.astype(F32))
            tr = ppo_mod.Traj(step_obs, a, logp, val, r_sl, last, m, m)
            pos2, px2, v2 = out.pos_end, out.px_end, out.value
            w2 = pos2 * px2 / v2  # the hour's end, in the layout of its decision
            # each slice's orders are decided at that slice: arrival = the mid before the slice
            hi = HourRec(out.value, ret, preward, out.notional, out.spread, out.impact, out.fee,
                         jnp.sum(out.paid - out.fill * mids) + out.extra_is, w2, ws[-1],
                         jnp.sum(nact), (jnp.sum(nact) > 0).astype(F32), jnp.float32(L), pos2,
                         tgts[-1], opp, out.gross, out.ruined, px2, (~jnp.isfinite(a).all()).astype(F32))
            return (bs2, rk2, h, key), (tr, hi, hourly)

        _, (tr, hi, hourly) = jax.lax.scan(hour, (bs0, rk0, h0, key), hx_all)
        tr = jax.tree_util.tree_map(lambda a: a.reshape(H * L, *a.shape[2:]), tr)
        tr = tr._replace(obs=SplitObs(tr.obs, hourly))
        return {"flat": tr}, hi

    k_spa = env.k_spa
    D = H // k_spa
    days = _reshape(hx_all, D, k_spa)
    p_spa, p_eoa = params["spa"], params["eoa"]
    h_spa0 = jnp.zeros((gru_hidden(p_spa),))
    # one hidden state per asset identity (+ a dummy row for empty slots), zero at the start
    h_eoa0 = (jnp.zeros((backend.n_ids + 1, gru_hidden(p_eoa))), ep.slot[0])
    fb0 = jnp.zeros((FEEDBACK_DIM,))

    def spa_obs(bs, rk, hx0, fb):
        pos, px, mid, v, w_act, cash_w = _state_view(backend, bs, pe)
        return jnp.concatenate([port_obs(rk, v, w_act, hx0.elig, cash_w, hx0.step, env),
                                hx0.mkt.ravel(), fb])

    if spec.levels == 2:
        eoa_hour = _eoa_hour_fn(spec, rc, backend, pe, p_eoa, det, k_spa, sel)

        def day(carry, xs):
            bs, rk, h, h_e, fb, key = carry
            dx, di = xs
            hx0 = _first(dx)
            obs = spa_obs(bs, rk, hx0, fb)
            h, mean, log_std, val = gru_step(p_spa, h, obs)
            key, k = jax.random.split(key)
            a = sample_action(k, mean, log_std, det)
            logp = gaussian_logp(mean, log_std, a)
            w = simplex_weights(a[0], a[2:], hx0.elig, L_max)
            alive0 = rk.alive
            dirv = _new_dirv(backend, bs, pe, w, _deadline(jax.nn.sigmoid(a[1]), k_spa), env,
                             hx0.slot, alive0)
            c0 = (bs, rk, dirv, h_e, key, jnp.float32(0.0), jnp.float32(0.0))
            (bs, rk, _, h_e, key, is_acc, used), (tr_e, hi) = jax.lax.scan(
                eoa_hour, c0, (dx, jnp.arange(k_spa)))
            hi = hi._replace(new_order=hi.new_order.at[0].set(jnp.sum(dirv.active).astype(F32)),
                             decisions=hi.decisions.at[0].add(1.0),
                             bad=hi.bad.at[0].max((~jnp.isfinite(a).all()).astype(F32)))
            r = hi.reward.sum() * P.reward_scale_portfolio
            last = ((di == D - 1) | (alive0 & ~rk.alive)).astype(F32)
            m = alive0.astype(F32)
            tr_s = ppo_mod.Traj(obs, a, logp, val, r, last, m, m)
            fb = _feedback(is_acc, dirv.v_arr, used, k_spa)
            return (bs, rk, h, h_e, fb, key), (tr_s, tr_e, hi)

        _, (tr_s, tr_e, hi) = jax.lax.scan(day, (bs0, rk0, h_spa0, h_eoa0, fb0, key),
                                           (days, jnp.arange(D)))
        return {"spa": tr_s, "eoa": _eoa_traj(tr_e, 3)}, _merge(hi)

    # three levels
    k_taa = env.k_taa
    B = k_spa // k_taa
    p_taa = params["taa"]
    h_taa0 = jnp.zeros((gru_hidden(p_taa),))
    eoa_hour = _eoa_hour_fn(spec, rc, backend, pe, p_eoa, det, k_taa, sel)

    def block(carry, xs):
        bs, rk, h_t, h_e, fb, key, wc, bw = carry
        bx, bi = xs
        hx0 = _first(bx)
        pos, px, mid, v, w_act, cash_w = _state_view(backend, bs, pe)
        obs = jnp.concatenate([port_obs(rk, v, w_act, hx0.elig, cash_w, hx0.step, env),
                               hx0.mkt.ravel(), wc, jnp.stack([bw * 2.0 * n / L_max, bi / B]), fb])
        h_t, mean, log_std, val = gru_step(p_taa, h_t, obs)
        key, k = jax.random.split(key)
        a = sample_action(k, mean, log_std, det)
        logp = gaussian_logp(mean, log_std, a)
        w = jnp.clip(wc - bw + 2.0 * bw * jax.nn.sigmoid(a[1:]), 0.0, L_max) * (hx0.elig > 0)
        w = w * jnp.minimum(1.0, L_max / jnp.maximum(jnp.sum(w), TINY))
        alive0 = rk.alive
        dirv = _new_dirv(backend, bs, pe, w, _deadline(jax.nn.sigmoid(a[0]), k_taa), env,
                         hx0.slot, alive0)
        c0 = (bs, rk, dirv, h_e, key, jnp.float32(0.0), jnp.float32(0.0))
        (bs, rk, _, h_e, key, is_acc, used), (tr_e, hi) = jax.lax.scan(
            eoa_hour, c0, (bx, jnp.arange(k_taa)))
        hi = hi._replace(new_order=hi.new_order.at[0].set(jnp.sum(dirv.active).astype(F32)),
                         decisions=hi.decisions.at[0].add(1.0),
                         bad=hi.bad.at[0].max((~jnp.isfinite(a).all()).astype(F32)))
        r = hi.reward.sum() * P.reward_scale_portfolio
        fb = _feedback(is_acc, dirv.v_arr, used, k_taa)
        ruin = (alive0 & ~rk.alive).astype(F32)
        return (bs, rk, h_t, h_e, fb, key, wc, bw), ((obs, a, logp, val, r, alive0.astype(F32),
                                                      ruin), tr_e, hi, fb)

    def day3(carry, xs):
        bs, rk, h_s, h_t, h_e, fb_s, fb_t, key = carry
        dx, di = xs
        hx0 = _first(dx)
        obs = spa_obs(bs, rk, hx0, fb_s)
        h_s, mean, log_std, val = gru_step(p_spa, h_s, obs)
        key, k = jax.random.split(key)
        a = sample_action(k, mean, log_std, det)
        logp = gaussian_logp(mean, log_std, a)
        wc = simplex_weights(a[0], a[2:], hx0.elig, L_max)
        bw = 0.5 * L_max * jax.nn.sigmoid(a[1]) / n
        bxs = _reshape(dx, B, k_taa)
        alive0 = rk.alive
        c0 = (bs, rk, h_t, h_e, fb_t, key, wc, bw)
        (bs, rk, h_t, h_e, fb_t, key, _, _), (tr_t, tr_e, hi, fbs) = jax.lax.scan(
            block, c0, (bxs, jnp.arange(B)))
        fb_s = jnp.stack([fbs[:, 0].sum(), fbs[:, 1].mean()])
        hi = _merge(hi)
        hi = hi._replace(decisions=hi.decisions.at[0].add(1.0),
                         bad=hi.bad.at[0].max((~jnp.isfinite(a).all()).astype(F32)))
        r = hi.reward.sum() * P.reward_scale_portfolio
        last = ((di == D - 1) | (alive0 & ~rk.alive)).astype(F32)
        m = alive0.astype(F32)
        tr_s = ppo_mod.Traj(obs, a, logp, val, r, last, m, m)
        return (bs, rk, h_s, h_t, h_e, fb_s, fb_t, key), (tr_s, tr_t, tr_e, hi)

    c0 = (bs0, rk0, h_spa0, h_taa0, h_eoa0, fb0, fb0, key)
    _, (tr_s, tr_t, tr_e, hi) = jax.lax.scan(day3, c0, (days, jnp.arange(D)))
    obs_t, a_t, lp_t, v_t, r_t, m_t, ruin_t = (_merge(x) for x in tr_t)
    last_t = jnp.maximum(jnp.zeros((D * B,)).at[-1].set(1.0), ruin_t)
    tr_taa = ppo_mod.Traj(obs_t, a_t, lp_t, v_t, r_t, last_t, m_t, m_t)
    return {"spa": tr_s, "taa": tr_taa, "eoa": _eoa_traj(tr_e, 4)}, _merge(hi)


# ------------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------
def _apply_seq(level: str, rc: RunCfg):
    if level == "flat" and rc.execution:
        L = rc.n_sub

        def fs(p, obs: SplitObs):  # obs.step [n, T, o_s], obs.hourly [n, H, o_h]
            o_s = obs.step.shape[-1]
            w, b = p["emb"]["w"], p["emb"]["b"]
            pre = obs.step @ w[:o_s] + jnp.repeat(obs.hourly @ w[o_s:], L, axis=1) + b

            def one(x):
                h0 = jnp.zeros((gru_hidden(p),))
                _, (m, v) = jax.lax.scan(
                    lambda h, z: (lambda r: (r[0], (r[1], r[3])))(gru_step_pre(p, h, z)), h0, x)
                return m, v
            m, v = jax.vmap(one)(pre)
            return m, p["log_std"], v
        return fs
    return m1_apply_seq  # every other level: M1's recurrent re-evaluation from a zero state


def _flatten_eoa(tr):
    """[E, K, T, ...] -> [E * K, T, ...]."""
    return jax.tree_util.tree_map(lambda a: a.reshape(a.shape[0] * a.shape[1], *a.shape[2:]), tr)


def make_init(spec: ArmSpec, rc: RunCfg, n: int, skb_dim: int = SKB_DIM):
    """init(policy_key, lr) -> (params, opt_states). `skb_dim`: width of the ELTRA outputs."""
    hidden = hidden_for(spec, rc, n, skb_dim)

    def init(policy_key, lr):
        params = init_params(jax.random.fold_in(policy_key, 0), spec, rc, n, hidden, skb_dim)
        opt = ppo_mod.make_optimizer(lr, rc.ppo)
        return params, {lv: opt.init(params[lv]) for lv in params}

    return init


def make_update(spec: ArmSpec, backend, params_env):
    """update(params, opt_states, ep [E], policy_key, u, lr) -> (params, opt_states, log).

    One PPO iteration of every level on one batch of episodes (M1's make_train body). The episodes
    are an argument, so they can be shared by all arms and seeds (common random numbers) and their
    ELTRA outputs cached."""
    rc = backend.rc
    levels = level_names(spec)

    def update(params, opt_states, ep: MarketEp, policy_key, u, lr):
        opt = ppo_mod.make_optimizer(lr, rc.ppo)
        kp = jax.random.fold_in(policy_key, u + 1)
        k_roll, k_upd = jax.random.split(kp)
        E = ep.key.shape[0]
        trajs, hi = jax.vmap(lambda e, k: rollout(params, e, k, spec, backend, params_env))(
            ep, jax.random.split(k_roll, E))
        if "eoa" in trajs:
            trajs["eoa"] = _flatten_eoa(trajs["eoa"])
        new_p, new_o, stats = {}, {}, {}
        for i, lv in enumerate(levels):
            gamma = rc.ppo.gamma ** level_interval(lv, rc)
            new_p[lv], new_o[lv], stats[lv] = ppo_mod.update(
                params[lv], opt_states[lv], trajs[lv], jax.random.fold_in(k_upd, i),
                _apply_seq(lv, rc), opt, rc.ppo, gamma, rc.ppo.ent_coef)
        v0 = params_env.v0
        log = dict(episode_return=(hi.value[:, -1] / v0 - 1.0).mean(),
                   **{f"{lv}_stats": stats[lv] for lv in levels})
        return new_p, new_o, log

    return update


def make_eval(spec: ArmSpec, backend, params_env):
    """evaluate(params, ep [E], key) -> HourRec [E, H] (deterministic policies: mean actions)."""

    def evaluate(params, ep: MarketEp, key):
        E = ep.key.shape[0]
        _, hi = jax.vmap(lambda e, k: rollout(params, e, k, spec, backend, params_env, True))(
            ep, jax.random.split(key, E))
        return hi

    return evaluate
