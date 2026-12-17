"""Multi-asset regime factor market with optional intrahour execution. Pure JAX, fixed shapes.

Functional interface (``docs`` in ``experiments/envs_xl/README.md``)::

    env = XLEnv(cfg)                      # cfg: EnvConfig, static
    params = default_params(cfg)          # EnvParams, a pytree of arrays
    state, obs = env.reset(key, params)
    state, obs, reward, done, info = env.step(state, action, key, params)

Every function is pure, has no Python control flow on traced values, and can be ``jit``-ed and
``vmap``-ed over (state, action, key) and, if wanted, over params.

Time. ``t`` counts hours. With ``cfg.execution = False`` one ``step`` is one hour: the target weights
are traded in one slice at the start of the hour, then the market moves to the end of the hour.
With ``cfg.execution = True`` one ``step`` is one execution slice (``cfg.n_sub`` per hour, 5 minutes
for 12): at slice 0 the target weights fix the hour's parent order; at every slice the executor
action (``aggr``, ``passive``) sends a market order and rests a passive order at the touch.
``step_hour`` runs a whole hour with a scripted or learned executor in a nested ``lax.scan``, which
is the efficient path under ``vmap`` (see ``docs/envs-xl-sizing.md``).

Prices. ``x`` is the exogenous log fundamental, log(P_f / p0), following the M2 regime-switching
jump diffusion per asset (marginal law) with a regime-dependent factor structure across assets.
The agent's own permanent impact is a separate displacement ``d`` (fraction of the fundamental):
mid = P_f (1 + d). The fundamental is never affected by the agent, so the market path is the same
for every policy given the key. Portfolio value, weights, targets and rewards all use P_f (see
``docs/decisions/XL.md``: marking at the impacted mid would let an agent book its own impact as
profit). Cash and positions are float32 pairs (hi, lo) with compensated summation, and the reward is
computed from the exact value change, so small trades cannot gain from rounding.

Execution prices (per unit, M3 convention: each order pays the permanent impact of all orders up to
and including itself; linear temporary impact)::

    market:  P_f * (1 + d + sgn(q) * hs + (khat + ehat) * q),   then d <- d + khat * q
    passive: P_f * (1 + d - sgn(q) * hs + khat * q),            then d <- d + khat * q
             (fill at the touch, no temporary impact, own permanent impact paid as for market orders)

with khat = kappa_perm / ADV and ehat = eta / E[slice volume]. With constant P_f and no spread, a
schedule q_0..q_{T-1} costs sum_t q_t P_f (khat * cum_incl_t + ehat * q_t), i.e. eq. (80) of the
paper with kappa_p = P_f * khat and eta = P_f * ehat (tested in ``tests/test_execution.py``).
Fills that would raise gross exposure above ``max_gross`` x (pre-trade value) are scaled down
(fixed-shape pre-trade check, as a margin check on current equity); price moves and the step's own
costs can still push gross / value above the cap, trades never raise the exposure past it.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from .config import DT_HOUR, EnvConfig, EnvParams

F32 = jnp.float32
TINY = 1e-12


class Action(NamedTuple):
    target_w: jnp.ndarray  # (N,) target weights of portfolio value (net; cash = 1 - sum w)
    aggr: jnp.ndarray  # (N,) in [0, 1]: share of the remaining parent sent as a market order
    passive: jnp.ndarray  # (N,) in [0, 1]: share of what remains rested passively at the touch


class Obs(NamedTuple):
    ret: jnp.ndarray  # (W, N) last W hourly log-returns of the mid, most recent last
    sub_ret: jnp.ndarray  # (N,) last slice log-return of the mid (0 in hourly mode)
    weights: jnp.ndarray  # (N,) position value / portfolio value
    cash_w: jnp.ndarray  # () cash / portfolio value
    half_spread: jnp.ndarray  # (N,) last observed half spread (fraction of price)
    volume: jnp.ndarray  # (N,) last slice volume / regime-free baseline ADV / 24 / n_sub
    remaining: jnp.ndarray  # (N,) remaining parent order as a weight (0 in hourly mode after the step)
    sub_frac: jnp.ndarray  # () slice index / n_sub
    t_frac: jnp.ndarray  # () hour / episode_hours


class EnvState(NamedTuple):
    t: jnp.ndarray  # () int32, hours elapsed
    sub: jnp.ndarray  # () int32, next slice within the hour
    regime: jnp.ndarray  # () int32, regime of the current (or last simulated) hour
    jump: jnp.ndarray  # (N,) bool, a jump occurred in the current (or last simulated) hour
    x: jnp.ndarray  # (N,) log(P_f / p0) now
    d: jnp.ndarray  # (N,) permanent impact displacement, fraction of P_f
    cash: jnp.ndarray  # () high part
    cash_lo: jnp.ndarray  # () low part (compensated summation)
    pos: jnp.ndarray  # (N,) units, high part
    pos_lo: jnp.ndarray  # (N,) low part
    ruined: jnp.ndarray  # () bool, value fell below ruin_frac * v0 at some step
    ret_window: jnp.ndarray  # (W, N)
    last_sub_ret: jnp.ndarray  # (N,)
    last_vol: jnp.ndarray  # (N,) last slice volume / regime-free baseline
    # plan of the current hour
    x_hour0: jnp.ndarray  # (N,)
    x_end: jnp.ndarray  # (N,)
    path: jnp.ndarray  # (L, N) cumulative fundamental log-increment at the end of each slice
    vol: jnp.ndarray  # (L, N) slice volumes, units
    flow_bid: jnp.ndarray  # (L, N) share of slice volume that hits the bid
    ev: jnp.ndarray  # (N,) expected slice volume this hour (baseline x regime x liquidity noise)
    hs: jnp.ndarray  # (N,) half spread this hour
    eta_eff: jnp.ndarray  # () temporary impact coefficient this hour
    depth: jnp.ndarray  # (N,) touch depth this hour
    # parent order of the current hour
    parent: jnp.ndarray  # (N,)
    remaining: jnp.ndarray  # (N,)
    resting: jnp.ndarray  # (N,) passive quantity resting at the touch (signed)
    queue: jnp.ndarray  # (N,) quantity ahead of the resting order
    arrival: jnp.ndarray  # (N,) mid at the start of the hour
    w_target: jnp.ndarray  # (N,) the hour's target weights after the gross cap
    filled: jnp.ndarray  # (N,) quantity filled this hour
    paid: jnp.ndarray  # (N,) notional paid this hour (incl. fees), signed
    # scenario timing (hours), drawn at reset
    crash_t0: jnp.ndarray
    shift_t0: jnp.ndarray
    drought_t0: jnp.ndarray
    corr_t0: jnp.ndarray


class Info(NamedTuple):
    regime: jnp.ndarray  # () regime of the hour this step belongs to (latent; never in obs)
    value: jnp.ndarray  # () portfolio value marked at P_f, after the step
    hour_end: jnp.ndarray  # () bool
    gross: jnp.ndarray  # () sum |position after trades| * P_f / value before the trades
    notional: jnp.ndarray  # () traded notional at execution prices (summed over slices in step_hour)
    w_target: jnp.ndarray  # (N,) the hour's target weights after the gross cap
    mkt_fill: jnp.ndarray  # (N,) market-order fill this step (signed units)
    pas_fill: jnp.ndarray  # (N,) passive fill this step
    cap: jnp.ndarray  # (N,) participation cap this step (units; summed over slices in step_hour)
    slice_volume: jnp.ndarray  # (N,) (summed over slices in step_hour)
    parent: jnp.ndarray  # (N,)
    remaining: jnp.ndarray  # (N,) after the step (before being dropped at the hour end)
    spread_paid: jnp.ndarray  # () >= 0
    temp_impact: jnp.ndarray  # () >= 0
    perm_own: jnp.ndarray  # () >= 0, permanent impact each market order pays on itself
    perm_carry: jnp.ndarray  # () signed, earlier own impact carried in the execution price
    fees: jnp.ndarray  # () >= 0
    spread_captured: jnp.ndarray  # () >= 0, half spread earned by passive fills
    trade_dvalue: jnp.ndarray  # () value change at fixed P_f from this step's trades (= -sum of costs)
    is_exec: jnp.ndarray  # () implementation shortfall of the hour's fills vs arrival (hour end)
    is_opp: jnp.ndarray  # () opportunity cost of the unfilled remainder (hour end)
    turnover: jnp.ndarray  # () traded notional / value, this step


def _sel(pred, a, b):
    return jax.tree.map(lambda u, v: jnp.where(pred, u, v), a, b)


def _two_sum(hi, lo, delta):
    """(hi, lo) + delta with compensated summation (Knuth TwoSum, then renormalise)."""
    s = hi + delta
    bb = s - hi
    err = (hi - (s - bb)) + (delta - bb)
    lo = lo + err
    t = s + lo
    return t, lo - (t - s)


def _gross_scale(pos, fill, pf, v, max_gross):
    """Per-asset factor in [0, 1] for fills that raise |position|, so that gross exposure after the
    fills is at most max(max_gross * v, gross from the other legs). Uses convexity of |pos + a f| in a,
    so the bound also holds for fills that cross zero."""
    new = pos + fill
    inc = jnp.abs(new) > jnp.abs(pos)
    a0 = jnp.sum(jnp.where(inc, jnp.abs(pos) * pf, 0.0))
    a1 = jnp.sum(jnp.where(inc, jnp.abs(new) * pf, 0.0))
    other = jnp.sum(jnp.where(inc, 0.0, jnp.abs(new) * pf))
    room = max_gross * jnp.maximum(v, 0.0) - other - a0
    alpha = jnp.clip(room / jnp.maximum(a1 - a0, TINY), 0.0, 1.0)
    return jnp.where(inc, alpha, 1.0)


# ---------------------------------------------------------------- executors (scripted EOAs)
Executor = Callable[[Obs, jnp.ndarray, int], tuple[jnp.ndarray, jnp.ndarray]]


def twap_executor(obs: Obs, j: jnp.ndarray, n_sub: int):
    """Market orders, equal shares of what remains: aggr = 1 / (slices left)."""
    a = 1.0 / (n_sub - j).astype(F32)
    return jnp.full_like(obs.sub_ret, a), jnp.zeros_like(obs.sub_ret)


def immediate_executor(obs: Obs, j: jnp.ndarray, n_sub: int):
    """Everything as market orders as soon as the participation cap allows."""
    return jnp.ones_like(obs.sub_ret), jnp.zeros_like(obs.sub_ret)


def passive_first_executor(obs: Obs, j: jnp.ndarray, n_sub: int, catch_up: int = 3):
    """Rest everything passively, then catch up with TWAP market orders in the last slices."""
    late = j >= n_sub - catch_up
    a = jnp.where(late, 1.0 / (n_sub - j).astype(F32), 0.0)
    return jnp.full_like(obs.sub_ret, a), jnp.full_like(obs.sub_ret, jnp.where(late, 0.0, 1.0))


# ---------------------------------------------------------------- environment
class XLEnv:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.n = cfg.n_assets
        self.k = cfg.n_factors
        self.L = cfg.n_sub if cfg.execution else 1

    # -- spaces -------------------------------------------------------------------------------
    def zero_action(self) -> Action:
        z = jnp.zeros(self.n, F32)
        return Action(z, z, z)

    def sample_action(self, key) -> Action:
        k1, k2, k3 = jax.random.split(key, 3)
        w = jax.random.uniform(k1, (self.n,), F32, -1.0, 1.0) * (2.0 / self.n)  # mean gross ~ 1
        return Action(w, jax.random.uniform(k2, (self.n,), F32), jax.random.uniform(k3, (self.n,), F32))

    # -- reset --------------------------------------------------------------------------------
    def reset(self, key, params: EnvParams):
        n, L, W = self.n, self.L, self.cfg.obs_window
        k_r, k_c, k_s, k_d, k_q = jax.random.split(key, 5)

        def draw_t0(k, lohi):
            return jnp.floor(jax.random.uniform(k, (), F32, lohi[0], lohi[1])).astype(jnp.int32)

        z = jnp.zeros(n, F32)
        zl = jnp.zeros((L, n), F32)
        regime0 = jax.random.categorical(k_r, jnp.log(params.init_probs)).astype(jnp.int32)
        state = EnvState(
            t=jnp.int32(0),
            sub=jnp.int32(0),
            regime=regime0,
            jump=jnp.zeros(n, bool),
            x=z,
            d=z,
            cash=params.v0.astype(F32),
            cash_lo=jnp.float32(0.0),
            pos=z,
            pos_lo=z,
            ruined=jnp.bool_(False),
            ret_window=jnp.zeros((W, n), F32),
            last_sub_ret=z,
            last_vol=jnp.ones(n, F32),
            x_hour0=z,
            x_end=z,
            path=zl,
            vol=zl,
            flow_bid=zl + 0.5,
            ev=params.adv / 24.0 / L,
            hs=params.half_spread * params.spread_regime[regime0],
            eta_eff=params.eta,
            depth=params.depth_ratio * params.adv / 24.0 / L,
            parent=z,
            remaining=z,
            resting=z,
            queue=z,
            arrival=params.p0,
            w_target=z,
            filled=z,
            paid=z,
            crash_t0=draw_t0(k_c, params.crash_start),
            shift_t0=draw_t0(k_s, params.shift_start),
            drought_t0=draw_t0(k_d, params.drought_start),
            corr_t0=draw_t0(k_q, params.corr_start),
        )
        return state, self._obs(state, params)

    # -- observation ----------------------------------------------------------------------------
    def _value(self, state: EnvState, params: EnvParams):
        pf = params.p0 * jnp.exp(state.x)
        return state.cash + (jnp.sum(state.pos * pf) + (state.cash_lo + jnp.sum(state.pos_lo * pf))), pf

    def _obs(self, state: EnvState, params: EnvParams) -> Obs:
        v, pf = self._value(state, params)
        vs = jnp.where(jnp.abs(v) > TINY, v, TINY)
        return Obs(
            ret=state.ret_window,
            sub_ret=state.last_sub_ret,
            weights=(state.pos + state.pos_lo) * pf / vs,
            cash_w=(state.cash + state.cash_lo) / vs,
            half_spread=state.hs,
            volume=state.last_vol,
            remaining=state.remaining * pf / vs,
            sub_frac=state.sub.astype(F32) / self.L,
            t_frac=state.t.astype(F32) / self.cfg.episode_hours,
        )

    # -- the hour's market plan -----------------------------------------------------------------
    def _plan_hour(self, state: EnvState, key, params: EnvParams) -> EnvState:
        """Draw the regime and the fundamental path of hour ``state.t``; liquidity of the hour."""
        n, K, L = self.n, self.k, self.L
        t = state.t
        ks = jax.random.split(key, 14)
        active = lambda on, t0, ln: (on > 0) & (t >= t0) & (t < t0 + ln)  # noqa: E731
        crash = active(params.crash_on, state.crash_t0, params.crash_len)
        onset = (params.crash_on > 0) & (t == state.crash_t0)
        shift = (params.shift_on > 0) & (t >= state.shift_t0)
        drought = active(params.drought_on, state.drought_t0, params.drought_len)
        corr = active(params.corr_on, state.corr_t0, params.corr_len)

        # regime: one draw from the row of the previous hour's regime (M2: R_k ~ P[R_{k-1}, .])
        row = jnp.where(shift, params.shift_log_p[state.regime], params.log_p[state.regime])
        r = jax.random.categorical(ks[0], row).astype(jnp.int32)
        r = jnp.where(crash, params.crash_regime, r)

        mu, kap = params.mu[r], params.kappa[r]
        sig = params.sigma[r] * jnp.where(shift, params.shift_sigma_mult, 1.0)
        lam = params.lam[r] * jnp.where(shift, params.shift_lam_mult, 1.0) * jnp.where(crash, params.crash_lam_mult, 1.0)
        cshare = jnp.where(crash, params.crash_common, params.common_share[r])
        rho = jnp.where(corr, params.corr_rho, params.rho[r])
        load = jnp.where(corr, params.corr_load, params.load[r])  # (N, K)
        m = params.vol_mult
        sig_a = sig * m

        # jumps: a common (cross-asset) and an idiosyncratic Bernoulli per hour; at most one jump per
        # asset and hour, as in M2. P(jump) = 1 - exp(-lam dt) and size ~ N(mu_J, sig_J^2) per asset.
        p_c = 1.0 - jnp.exp(-cshare * lam * DT_HOUR)
        p_i = 1.0 - jnp.exp(-(1.0 - cshare) * lam * DT_HOUR)
        common = jax.random.uniform(ks[1], (), F32) < p_c
        idio = jax.random.uniform(ks[2], (n,), F32) < p_i
        zc = jax.random.normal(ks[3], (), F32)
        e = jax.random.normal(ks[4], (n,), F32)
        mu_j, sig_j = params.mu_j[r], params.sig_j[r]
        rj = params.rho_jump
        size_c = mu_j + sig_j * (jnp.sqrt(rj) * zc + jnp.sqrt(1.0 - rj) * e)
        size_i = mu_j + sig_j * e
        xi = m * jnp.where(common, size_c, jnp.where(idio, size_i, 0.0))
        crash_jump = params.crash_jump + params.crash_jump_sd * jax.random.normal(ks[5], (n,), F32)
        xi = xi + jnp.where(onset, m * crash_jump, 0.0)

        # diffusion with factor structure: each asset's shock is N(0, 1) (rows of load have unit norm)
        zf = jax.random.normal(ks[6], (K,), F32)
        eps = jax.random.normal(ks[7], (n,), F32)
        g = jnp.sqrt(rho) * (load @ zf) + jnp.sqrt(1.0 - rho) * eps
        x0 = state.x
        x_end = x0 + xi + (mu - kap * (x0 + xi)) * DT_HOUR + sig_a * jnp.sqrt(DT_HOUR) * g

        if L == 1:
            path = (x_end - x0)[None, :]
        else:
            # Brownian bridge of the continuous part (same factor structure), jump at a random slice.
            h = DT_HOUR / L
            zb = jax.random.normal(ks[8], (L, K), F32)
            eb = jax.random.normal(ks[9], (L, n), F32)
            gb = jnp.sqrt(rho) * (zb @ load.T) + jnp.sqrt(1.0 - rho) * eb
            w = jnp.cumsum(sig_a * jnp.sqrt(h) * gb, axis=0)
            frac = (jnp.arange(L, dtype=F32) + 1.0) / L
            cont = x_end - x0 - xi
            bridge = w - frac[:, None] * w[-1] + frac[:, None] * cont
            u = jax.random.randint(ks[10], (), 0, L)
            path = bridge + xi[None, :] * (jnp.arange(L)[:, None] >= u)

        # liquidity of the hour
        # one liquidity level per asset and hour: regime multiplier x lognormal noise. Expected volume,
        # depth and temporary impact all go through it, so execution reveals the regime only as noisily
        # as the level itself does.
        lev = params.volume_regime[r] * jnp.exp(
            params.liquidity_sd * jax.random.normal(ks[13], (n,), F32) - 0.5 * params.liquidity_sd**2)
        ev = params.adv / 24.0 / L * lev
        vol = ev * jnp.exp(params.volume_sd * jax.random.normal(ks[11], (L, n), F32) - 0.5 * params.volume_sd**2)
        dr = jnp.where(drought, params.drought_k, 1.0)
        steps = jnp.diff(path, axis=0, prepend=jnp.zeros((1, n), F32))
        sd = params.flow_vol_ref * m * jnp.sqrt(DT_HOUR / L)  # regime-free scale (no sigma(R) leak)
        flow_bid = jax.nn.sigmoid(-params.flow_adverse * steps / jnp.maximum(sd, TINY))
        return state._replace(
            regime=r,
            jump=common | idio | onset,
            x_hour0=x0,
            x_end=x_end,
            path=path,
            vol=vol,
            flow_bid=flow_bid,
            ev=ev,
            hs=params.half_spread * params.spread_regime[r] * dr
            * jnp.exp(params.spread_sd * jax.random.normal(ks[12], (n,), F32) - 0.5 * params.spread_sd**2),
            eta_eff=params.eta * dr,
            depth=params.depth_ratio * ev / dr,
        )

    def _begin_hour(self, state: EnvState, target_w, key, params: EnvParams) -> EnvState:
        state = self._plan_hour(state, key, params)
        v, pf = self._value(state, params)
        mid = pf * (1.0 + state.d)
        w = jnp.nan_to_num(jnp.asarray(target_w, F32))
        gross = jnp.sum(jnp.abs(w))
        w = w * jnp.minimum(1.0, params.max_gross / jnp.maximum(gross, TINY))
        # target units at the fundamental, the same price that obs.weights uses: holding obs.weights
        # gives a zero parent order
        parent = w * jnp.maximum(v, 0.0) / pf - (state.pos + state.pos_lo)
        z = jnp.zeros_like(parent)
        return state._replace(
            parent=parent, remaining=parent, resting=z, queue=z, arrival=mid, filled=z, paid=z, w_target=w
        )

    # -- one execution slice --------------------------------------------------------------------
    def _slice(self, state: EnvState, aggr, passive, params: EnvParams):
        j = state.sub
        last = j == self.L - 1
        v_before, pf = self._value(state, params)
        pos_tot = state.pos + state.pos_lo
        vol = state.vol[j]
        flow_bid = state.flow_bid[j]
        hs = state.hs
        khat = params.kappa_perm / params.adv
        ehat = state.eta_eff / state.ev
        cap = params.participation * vol
        aggr = jnp.clip(jnp.asarray(aggr, F32), 0.0, 1.0)
        passive = jnp.clip(jnp.asarray(passive, F32), 0.0, 1.0)

        # market order: participation cap, then the gross-exposure check
        R = state.remaining
        mkt_req = aggr * R
        mkt = jnp.sign(mkt_req) * jnp.minimum(jnp.abs(mkt_req), cap)
        mkt = mkt * _gross_scale(pos_tot, mkt, pf, v_before, params.max_gross)
        d0 = state.d
        pm = pf * (1.0 + d0 + jnp.sign(mkt) * hs + (khat + ehat) * mkt)
        d1 = d0 + khat * mkt
        R1 = R - mkt

        # passive order at the touch: queue position, side flow, participation room, gross check
        p_target = passive * R1
        requeue = jnp.abs(p_target) > jnp.abs(state.resting) * (1.0 + 1e-6)
        queue0 = jnp.where(requeue, state.depth, state.queue)
        side_flow = vol * jnp.where(p_target > 0, flow_bid, 1.0 - flow_bid)
        avail = jnp.maximum(side_flow - queue0, 0.0)
        room = jnp.maximum(cap - jnp.abs(mkt), 0.0)
        pas = jnp.sign(p_target) * jnp.minimum(jnp.minimum(jnp.abs(p_target), avail), room)
        pas = pas * _gross_scale(pos_tot + mkt, pas, pf, v_before, params.max_gross)
        pp = pf * (1.0 + d1 - jnp.sign(pas) * hs + khat * pas)
        d2 = d1 + khat * pas
        queue1 = jnp.where(p_target != 0, jnp.maximum(queue0 - side_flow, 0.0) * (1.0 - params.queue_cancel), 0.0)

        fee_m = params.taker_fee * jnp.abs(mkt) * pm
        fee_p = params.maker_fee * jnp.abs(pas) * pp
        paid = mkt * pm + pas * pp + fee_m + fee_p
        cash, cash_lo = _two_sum(state.cash, state.cash_lo, -jnp.sum(paid))
        pos, pos_lo = _two_sum(state.pos, state.pos_lo, mkt + pas)
        R2 = R1 - pas

        # cost decomposition relative to P_f (exact identity: trade value change = -sum)
        spread_paid = jnp.sum(jnp.abs(mkt) * hs * pf)
        temp = jnp.sum(ehat * mkt * mkt * pf)
        perm_own = jnp.sum(khat * (mkt * mkt + pas * pas) * pf)
        perm_carry = jnp.sum((mkt * d0 + pas * d1) * pf)
        fees = jnp.sum(fee_m + fee_p)
        captured = jnp.sum(jnp.abs(pas) * hs * pf)
        trade_dvalue = -(spread_paid + temp + perm_own + perm_carry + fees - captured)

        # advance the fundamental to the end of the slice; value change computed from deltas
        x_new = jnp.where(last, state.x_end, state.x_hour0 + state.path[j])
        new_tot = pos_tot + mkt + pas
        market_dvalue = jnp.sum(new_tot * pf * jnp.expm1(x_new - state.x))
        dv = trade_dvalue + market_dvalue
        v_after = v_before + dv
        # log1p of the small change: no float32 rounding of the large balance enters the reward
        reward = jnp.log1p(jnp.maximum(dv / jnp.maximum(v_before, TINY), -1.0 + 1e-7))
        gross = jnp.sum(jnp.abs(new_tot) * pf) / jnp.maximum(v_before, TINY)

        pf_new = pf * jnp.exp(x_new - state.x)
        mid_old = pf * (1.0 + d0)
        mid_new = pf_new * (1.0 + d2)
        state = state._replace(
            x=x_new,
            d=d2,
            cash=cash,
            cash_lo=cash_lo,
            pos=pos,
            pos_lo=pos_lo,
            ruined=state.ruined | (v_after < params.ruin_frac * params.v0),
            remaining=R2,
            resting=p_target - pas,
            queue=queue1,
            filled=state.filled + mkt + pas,
            paid=state.paid + paid,
            last_sub_ret=jnp.log(mid_new / mid_old) if self.L > 1 else jnp.zeros_like(pf),
            last_vol=vol / (params.adv / 24.0 / self.L),
        )
        info = Info(
            regime=state.regime,
            value=v_after,
            hour_end=last,
            gross=gross,
            notional=jnp.sum(jnp.abs(mkt) * pm + jnp.abs(pas) * pp),
            w_target=state.w_target,
            mkt_fill=mkt,
            pas_fill=pas,
            cap=cap,
            slice_volume=vol,
            parent=state.parent,
            remaining=R2,
            spread_paid=spread_paid,
            temp_impact=temp,
            perm_own=perm_own,
            perm_carry=perm_carry,
            fees=fees,
            spread_captured=captured,
            trade_dvalue=trade_dvalue,
            is_exec=jnp.float32(0.0),
            is_opp=jnp.float32(0.0),
            turnover=jnp.sum(jnp.abs(mkt) * pm + jnp.abs(pas) * pp) / jnp.maximum(v_before, TINY),
        )
        return state, reward, info

    def _end_hour(self, state: EnvState, info: Info, params: EnvParams):
        pf = params.p0 * jnp.exp(state.x)
        mid = pf * (1.0 + state.d)
        is_exec = jnp.sum(state.paid - state.filled * state.arrival)
        is_opp = jnp.sum(state.remaining * (mid - state.arrival))
        ret = jnp.log(mid / state.arrival)
        window = jnp.concatenate([state.ret_window[1:], ret[None, :]], axis=0)
        z = jnp.zeros_like(state.remaining)
        state = state._replace(
            t=state.t + 1, sub=jnp.int32(0), ret_window=window, remaining=z, resting=z, queue=z
        )
        done = (state.t >= self.cfg.episode_hours) | state.ruined
        return state, info._replace(is_exec=is_exec, is_opp=is_opp), done

    # -- public step functions ------------------------------------------------------------------
    def step(self, state: EnvState, action: Action, key, params: EnvParams):
        """One hour (execution off) or one execution slice (execution on).

        With execution on, ``done`` is True at the end of the episode's last hour, or at the slice
        where the value first falls below ``ruin_frac * v0``.
        """
        if not self.cfg.execution:
            state = self._begin_hour(state, action.target_w, key, params)
            ones = jnp.ones(self.n, F32)
            state, reward, info = self._slice(state, ones, jnp.zeros_like(ones), params)
            state, info, done = self._end_hour(state, info, params)
            return state, self._obs(state, params), reward, done, info

        state = jax.lax.cond(
            state.sub == 0,
            lambda s: self._begin_hour(s, action.target_w, key, params),
            lambda s: s,
            state,
        )
        state, reward, info = self._slice(state, action.aggr, action.passive, params)

        def finish(s):
            return self._end_hour(s, info, params)

        def cont(s):
            return s._replace(sub=s.sub + 1), info, s.ruined

        state, info, done = jax.lax.cond(info.hour_end, finish, cont, state)
        return state, self._obs(state, params), reward, done, info

    def step_hour(self, state: EnvState, target_w, key, params: EnvParams, executor: Executor = twap_executor):
        """One hour in either mode; with execution on, the slices run in a nested scan.

        Must be called at an hour boundary (``state.sub == 0``). The executor sees the same
        information as with 12 calls of ``step``: at slice 0 the observation from before the hour
        starts, then the observation after each slice. Returns the summed reward and the hour-end
        info, with fills, caps, volumes and costs summed over the slices. Runs all slices even if the
        value breaches the ruin level mid-hour (``done`` is then True at the hour end).
        """
        if not self.cfg.execution:
            return self.step(state, Action(target_w, target_w, target_w), key, params)
        obs_pre = self._obs(state, params)
        state = self._begin_hour(state, target_w, key, params)

        def body(s, j):
            obs = _sel(j == 0, obs_pre, self._obs(s, params))
            aggr, passive = executor(obs, j, self.L)
            s, r, info = self._slice(s, aggr, passive, params)
            return s._replace(sub=jnp.minimum(s.sub + 1, self.L - 1)), (r, info)

        state, (rs, infos) = jax.lax.scan(body, state, jnp.arange(self.L))
        summed = ("mkt_fill", "pas_fill", "cap", "slice_volume", "notional", "spread_paid", "temp_impact", "perm_own",
                  "perm_carry", "fees", "spread_captured", "trade_dvalue", "turnover")
        last = jax.tree.map(lambda a: a[-1], infos)
        info = last._replace(**{f: jnp.sum(getattr(infos, f), axis=0) for f in summed})
        state, info, done = self._end_hour(state, info, params)
        return state, self._obs(state, params), jnp.sum(rs), done, info

    def step_auto(self, state: EnvState, action: Action, key, params: EnvParams):
        """``step`` followed by a reset when done (both branches are evaluated under vmap)."""
        k_step, k_reset = jax.random.split(key)
        state, obs, reward, done, info = self.step(state, action, k_step, params)
        rs, ro = self.reset(k_reset, params)
        return _sel(done, rs, state), _sel(done, ro, obs), reward, done, info
