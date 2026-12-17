"""Edge batch E1: predeclared non-RL spot strategies on the Binance replay (docs/protocol-real-e1.md).

Everything that decides a trade reads host arrays at rows <= the decision hour h only. All
parameters come from experiments/edge/grid_e1.json, never from code defaults.

Clock (envs_real): decision hour h = close of hourly bar h; its parent order is executed in hour
h+1. A decision "at 00:00 UTC of day D" is h = hour_index(D) - 1.
"""
from __future__ import annotations

import datetime as dt
import functools
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import rankdata

from envs_real import data as D
from envs_real import env as E

HERE = Path(__file__).resolve().parent
GRID = HERE / "grid_e1.json"
SUBS = E.SUBS
CUTOFF = "2026-07-01"  # host arrays end here; 2026-H2 and 2027 are never loaded
SCORE_ORDER = ("ret_168h", "-ret_24h", "-sigma_1d_30d", "ridge")
RIDGE_INPUTS = ("ret_168h", "ret_24h", "sigma_1d_30d", "taker_imb_24h", "adv_30d")
# gemini_convex constants as written in grid_e1.json ("0 <= w_i <= 0.2", "< 0.02");
# tests/test_e1.py checks that the grid text still states them.
CONVEX_CAP = 0.2
CONVEX_BAND = 0.02
HOUR_FIELDS = ("value", "fee", "spread", "impact", "writeoff_loss", "traded_notional",
               "writeoffs", "unfilled_notional", "shortfall_opportunity", "gross_exposure",
               "intended_notional", "missed", "bankrupt", "gross_pnl", "recon_residual")


def load_grid(path: Path = GRID) -> dict:
    return json.loads(path.read_text())


def hour_index(day: str | dt.date) -> int:
    d = dt.date.fromisoformat(day) if isinstance(day, str) else day
    t = dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc)
    return int((t - D.T0).total_seconds() // 3600)


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
HOURLY = ("feat", "present_h", "eligible", "known", "adv", "sigma")
FIVE_MIN = ("vwap5", "qv5", "mark5", "exit5")


def truncate(host: dict, t_hours: int) -> dict:
    """Drop every row at or after hour t_hours (5-minute arrays at 12 x t_hours)."""
    out = dict(host)
    for k in HOURLY:
        out[k] = np.ascontiguousarray(host[k][:t_hours])
    for k in FIVE_MIN:
        out[k] = np.ascontiguousarray(host[k][:SUBS * t_hours])
    return out


def load_panel() -> tuple[dict, dict]:
    grid = load_grid()
    d = grid["data"]
    host, meta = D.load_host(assets=d["assets"], eligibility=d["eligibility"], pit_k=d["pit_k"])
    host = truncate(host, hour_index(CUTOFF))
    meta = dict(meta, n_hours=host["feat"].shape[0], cutoff=CUTOFF)
    return host, meta


# ---------------------------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------------------------
def common_schedule(n_days: int, sched: dict) -> tuple[list[int], list[int]]:
    """Rebalance days and exit days (block days) of the 21-day cycle."""
    L0 = sched["cycle_days"]
    reb, ex = [], []
    for c0 in range(0, n_days, L0):
        L = min(L0, n_days - c0)
        for k in sched["rebalance_days_in_cycle"]:
            if k < L and L - k >= 7:
                reb.append(c0 + k)
        ex.append(c0 + L - 1)
    return reb, ex


def hold_schedule(n_days: int) -> tuple[list[int], list[int]]:
    return ([0] if n_days >= 7 else []), [n_days - 1]


def hour_modes(n_days: int, reb: list[int], ex: list[int]) -> np.ndarray:
    """Per block hour: 0 hold, 1 rebalance (target from the strategy), 2 exit (target 0)."""
    m = np.zeros(24 * n_days, np.int8)
    for d in reb:
        m[24 * d] = 1
    for d in ex:
        m[24 * d: 24 * d + 24] = 2
    return m


# ---------------------------------------------------------------------------------------------
# Signals (host, rows <= h only)
# ---------------------------------------------------------------------------------------------
class Panel:
    """Host arrays + feature lookup. Every accessor takes the decision hour h."""

    def __init__(self, host: dict, meta: dict):
        self.h = host
        self.meta = meta
        self.cols = list(meta["columns"])
        self.fi = {n: i for i, n in enumerate(meta["features"])}
        self.sym_rank = rankdata(np.array(self.cols), method="ordinal")  # symbol ascending
        self.N = len(self.cols)

    def f(self, name: str, h: int) -> np.ndarray:
        x = self.h["feat"][h, :, self.fi[name]].astype(np.float64)
        return np.log(x) if name == "adv_30d" else x

    def base_cand(self, h: int) -> np.ndarray:
        return self.h["eligible"][h] & self.h["present_h"][h] & self.h["known"][h]

    def cand(self, h: int, need: tuple[str, ...] = ()) -> np.ndarray:
        c = self.base_cand(h).copy()
        for n in need:
            x = self.h["feat"][h, :, self.fi[n]]
            c &= np.isfinite(x)
            if n == "adv_30d":
                c &= x > 0
        return c

    def mark(self, h: int) -> np.ndarray:
        """Decision mark: last 5-minute close of hour h (as envs_real.decide)."""
        return self.h["mark5"][SUBS * (h + 1) - 1].astype(np.float64)

    def btc_gate(self, h: int) -> bool:
        b = self.cols.index("BTCUSDT")
        r = self.h["feat"][h, b, self.fi["ret_90d"]]
        return bool(self.h["known"][h, b] and self.h["present_h"][h, b] and np.isfinite(r)
                    and r > 0)


def pct_rank(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n == 1:
        return np.zeros(1)
    return (rankdata(x, method="average") - 1.0) / (n - 1.0) - 0.5


def ridge_design(P: Panel, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Candidates with all ridge inputs finite, and their centred percentile-rank inputs."""
    c = P.cand(h, RIDGE_INPUTS)
    idx = np.nonzero(c)[0]
    X = np.stack([pct_rank(P.f(n, h)[idx]) for n in RIDGE_INPUTS], 1) if len(idx) else \
        np.zeros((0, len(RIDGE_INPUTS)))
    return idx, X


def label_7d(P: Panel, h: int, idx: np.ndarray, haircut: float = 1.0) -> np.ndarray:
    """Simple return from the decision mark at h over the next 168 decision hours, stopped at a
    forced exit (not eligible at a later decision; then cash) or a write-off (episode end in an
    executed bar: return -haircut... i.e. recovery (1 - haircut) x last mark)."""
    H = P.h
    p0 = P.mark(h)[idx]
    out = np.empty(len(idx))
    elig = H["eligible"][h + 1: h + 169][:, idx]                     # decision hours h+1..h+168
    ex5 = H["exit5"][SUBS * (h + 1): SUBS * (h + 169)][:, idx]       # bars of hours h+1..h+168
    m5 = H["mark5"]
    for k, i in enumerate(idx):
        bad = np.nonzero(~elig[:, k])[0]
        hf = h + 1 + bad[0] if len(bad) else None                    # forced-exit decision
        w = np.nonzero(ex5[:, k])[0]
        wbar = SUBS * (h + 1) + w[0] if len(w) else None
        end_bar = SUBS * (hf + 1) - 1 if hf is not None else SUBS * (h + 169) - 1
        if wbar is not None and wbar <= end_bar:
            # written off at the mark before the exit bar x (1 - haircut)
            rec = m5[wbar - 1, i] * (1.0 - haircut)
            out[k] = rec / p0[k] - 1.0
            continue
        p1 = m5[end_bar, i]
        out[k] = p1 / p0[k] - 1.0 if p1 > 0 else -1.0
    return out


def fit_ridge(P: Panel, train: tuple[str, str], penalty: float, haircut: float = 1.0) -> dict:
    """Date-averaged cross-sectional MSE + penalty ||b||^2, no intercept, labels inside train."""
    a, b = dt.date.fromisoformat(train[0]), dt.date.fromisoformat(train[1])
    k = len(RIDGE_INPUTS)
    A, v, n_dates, n_obs = np.zeros((k, k)), np.zeros(k), 0, 0
    d = a
    while d + dt.timedelta(days=7) <= b:
        h = hour_index(d) - 1
        idx, X = ridge_design(P, h)
        if len(idx) >= 2:
            y = label_7d(P, h, idx, haircut)
            y = y - y.mean()
            A += X.T @ X / len(idx)
            v += X.T @ y / len(idx)
            n_dates += 1
            n_obs += len(idx)
        d += dt.timedelta(days=1)
    A /= n_dates
    v /= n_dates
    coef = np.linalg.solve(A + penalty * np.eye(k), v)
    return {"coef": coef.tolist(), "inputs": list(RIDGE_INPUTS), "n_dates": n_dates,
            "n_obs": n_obs, "train": list(train), "penalty": penalty}


def score_values(P: Panel, h: int, name: str, ridge: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """(score [N] with NaN for non-candidates, candidate mask)."""
    s = np.full(P.N, np.nan)
    if name == "ridge":
        idx, X = ridge_design(P, h)
        if len(idx):
            s[idx] = X @ np.asarray(ridge["coef"])
        c = np.zeros(P.N, bool)
        c[idx] = True
        return s, c
    feat = name.lstrip("-")
    sign = -1.0 if name.startswith("-") else 1.0
    c = P.cand(h, (feat,))
    s[c] = sign * P.f(feat, h)[c]
    return s, c


def rank_top(P: Panel, h: int, score: str, ridge: dict | None, top_k: int, weight: float
             ) -> np.ndarray:
    scores = {n: score_values(P, h, n, ridge)[0] for n in SCORE_ORDER}
    s, c = score_values(P, h, score, ridge)
    idx = np.nonzero(c)[0]
    w = np.zeros(P.N)
    if not len(idx):
        return w
    others = [n for n in SCORE_ORDER if n != score]
    # np.lexsort: last key is primary. Descending scores -> negate; NaN -> +inf (last).
    keys = [P.sym_rank[idx]]
    for n in reversed(others):
        keys.append(np.nan_to_num(-scores[n][idx], nan=np.inf))
    keys.append(-s[idx])
    order = idx[np.lexsort(keys)]
    w[order[:top_k]] = weight
    return w


def ew_weights(P: Panel, h: int, gross: float) -> np.ndarray:
    c = P.base_cand(h)
    w = np.zeros(P.N)
    if c.any() and gross > 0:
        w[c] = gross / c.sum()
    return w


def tstrend_weights(P: Panel, h: int, g: dict) -> np.ndarray:
    w = np.zeros(P.N)
    c = P.cand(h, ("ret_90d", "sigma_1d_30d"))
    for sym in g["assets"]:
        i = P.cols.index(sym)
        if not c[i]:
            continue
        r = P.f("ret_90d", h)[i]
        vol = P.f("sigma_1d_30d", h)[i] * np.sqrt(365.0)
        if r > 0 and vol > 0:
            w[i] = g["sleeve_weight"] * min(1.0, g["target_vol_annual"] / vol)
    return w


def convex_weights(P: Panel, h: int, ridge: dict, w0: np.ndarray, value: float, g: dict,
                   fee: float, cap_impact: float) -> np.ndarray:
    """max mu w - lam/2 s^2 w^2 - c |w - w0|, 0 <= w <= cap, sum w <= 1, then no-trade band."""
    idx, X = ridge_design(P, h)
    w = np.zeros(P.N)
    if not len(idx):
        return w
    mu = X @ np.asarray(ridge["coef"])
    sig = P.f("sigma_1d_30d", h)[idx]
    adv = P.h["feat"][h, idx, P.fi["adv_30d"]].astype(np.float64)
    hs = P.h["half_spread"][idx].astype(np.float64)
    c = np.minimum(fee + hs + sig * np.sqrt(0.2 * value / adv), fee + hs + cap_impact)
    a = g["risk_aversion_lambda"] * 7.0 * sig ** 2
    x0 = w0[idx]
    cap = CONVEX_CAP

    def sol(nu):
        wb = (mu - nu - c) / a
        ws = (mu - nu + c) / a
        x = np.where(wb > x0, wb, np.where(ws < x0, ws, x0))
        return np.clip(x, 0.0, cap)

    x = sol(0.0)
    if x.sum() > 1.0:
        lo, hi = 0.0, float(np.max(np.abs(mu)) + np.max(c) + 1.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if sol(mid).sum() > 1.0:
                lo = mid
            else:
                hi = mid
        x = sol(hi)
    x = np.where(np.abs(x - x0) < CONVEX_BAND, x0, x)
    w[idx] = x
    return w


# ---------------------------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------------------------
@dataclass
class Strategy:
    sid: str
    kind: str                       # trial | control | matched
    rule: dict = field(default_factory=dict)
    schedule: str = "common"        # common | hold
    matched_to: str | None = None


def strategies(grid: dict) -> list[Strategy]:
    out = []
    for t in grid["trials"]:
        out.append(Strategy(t["id"], "trial", t))
    for c in grid["controls"]["list"]:
        sch = "hold" if c["id"] in ("C_btc", "C_eth") else "common"
        out.append(Strategy(c["id"], "control", c, sch))
    for t in grid["trials"]:
        out.append(Strategy("M_" + t["id"], "matched", {}, "common", t["id"]))
    return out


def targets_at(P: Panel, h: int, strats: list[Strategy], grid: dict, ridge: dict,
               w_now: np.ndarray, values: np.ndarray, bankrupt: np.ndarray) -> np.ndarray:
    """Target weights [B, N] at a rebalance decision. Trials first, then matched benchmarks."""
    cr = grid["codex_rank"]
    gate = P.btc_gate(h)
    W = np.zeros((len(strats), P.N))
    gross = {}
    for b, s in enumerate(strats):
        if s.kind == "matched":
            continue
        r = s.rule
        if s.kind == "trial":
            fam = r["family"]
            if fam == "codex_rank":
                w = rank_top(P, h, r["score"], ridge, cr["top_k"], cr["weight_each"])
                if r["gate"] == "btc_ret90_pos" and not gate:
                    w[:] = 0.0
            elif fam == "gemini_tstrend":
                w = tstrend_weights(P, h, grid["gemini_tstrend"])
            elif fam == "gemini_convex":
                w = convex_weights(P, h, ridge, w_now[b], float(values[b]),
                                   grid["gemini_convex"], grid["execution"]["fee_bps"] * 1e-4,
                                   grid["execution"]["impact_cap"])
            else:
                raise ValueError(fam)
            gross[s.sid] = float(w.sum())
        else:
            cid = s.sid
            if cid == "C_cash":
                w = np.zeros(P.N)
            elif cid == "C_ew":
                w = ew_weights(P, h, 1.0)
            elif cid == "C_ew_btc90":
                w = ew_weights(P, h, 1.0 if gate else 0.0)
            elif cid in ("C_btc", "C_eth"):
                w = np.zeros(P.N)
                i = P.cols.index("BTCUSDT" if cid == "C_btc" else "ETHUSDT")
                if P.base_cand(h)[i]:
                    w[i] = 1.0
            else:
                raise ValueError(cid)
        W[b] = w
    for b, s in enumerate(strats):
        if s.kind == "matched":
            W[b] = ew_weights(P, h, gross[s.matched_to])
    W[bankrupt] = 0.0
    return W


# ---------------------------------------------------------------------------------------------
# Batched replay step (device)
# ---------------------------------------------------------------------------------------------
def hold_decide(cfg: E.Config, data, s: E.State) -> E.State:
    """Decision that keeps every holding except compulsory sales (as decide with target = q)."""
    j = SUBS * (s.h + 1) - 1
    mark = data.mark5[j]
    v = E._value(data, s.cash, s.q, j)
    must = ((~data.eligible[s.h]) | s.must_exit) & (s.q > 0)
    parent = jnp.where(must, -s.q, 0.0)
    return s._replace(sub=jnp.int32(0), parent=parent.astype(E.F32),
                      exec_notional=jnp.zeros_like(s.q), arrival=mark, must_exit=must,
                      v_decision=v, acc=jnp.zeros_like(s.acc))


def _one_hour(cfg: E.Config, data, s: E.State, w, mode):
    """One strategy, one hour: decide (mode 1/2) or hold (0), 12 TWAP bars, finish_hour.
    Also an independent P&L decomposition for the accounting reconciliation."""
    n = s.q.shape[0]
    sd = E.decide(cfg, data, s, w)
    sh = hold_decide(cfg, data, s)
    s1 = jax.tree_util.tree_map(lambda a, b: jnp.where(mode > 0, a, b), sd, sh)
    intended = jnp.sum(jnp.abs(s1.parent) * s1.arrival)
    v0 = s1.v_decision
    fr = E.twap_fracs(cfg, n)

    def bar(st, f):
        k = st.sub
        j = SUBS * (st.h + 1) + k
        q_before = st.q
        acc0 = st.acc
        st2, ex = E.execute(cfg, data, st, f)
        m_prev, m_now = data.mark5[j - 1], data.mark5[j]
        p = jnp.where(jnp.isfinite(data.vwap5[j]), data.vwap5[j], 0.0)
        fill, wo = ex["fill"], ex["writeoff"]
        hold_pnl = jnp.sum(jnp.where(wo | (q_before == 0), 0.0, q_before * (m_now - m_prev)))
        fill_pnl = jnp.sum(jnp.where(fill != 0, fill * (m_now - p), 0.0))
        d = st2.acc - acc0
        costs = d[0] + d[1] + d[2]
        return st2, (hold_pnl + fill_pnl, costs, d[3])

    s2, (gpnl, costs, woloss) = jax.lax.scan(bar, s1, fr)
    s3, reward, done, info = E.finish_hour(cfg, data, s2)
    j_end = SUBS * (s2.h + 2) - 1
    hold_val = jnp.sum(jnp.where(s3.q != 0, s3.q * data.mark5[j_end], 0.0))
    gross_pnl = jnp.sum(gpnl)
    resid = (info["value"] - v0) - (gross_pnl - jnp.sum(costs) - jnp.sum(woloss))
    live = (s3.parent != 0) & (s3.arrival > 0)
    missed = jnp.sum(live & (jnp.abs(s3.parent) * s3.arrival > 1.0))
    out = {"value": info["value"], "fee": info["fee"], "spread": info["spread"],
           "impact": info["impact"], "writeoff_loss": info["writeoff_loss"],
           "traded_notional": info["traded_notional"], "writeoffs": info["writeoffs"],
           "unfilled_notional": info["unfilled_notional"],
           "shortfall_opportunity": info["shortfall_opportunity"],
           "gross_exposure": hold_val, "intended_notional": intended,
           "missed": missed.astype(E.F32), "bankrupt": info["bankrupt"].astype(E.F32),
           "gross_pnl": gross_pnl, "recon_residual": resid}
    return s3, out


def make_step(cfg: E.Config, data):
    f = jax.vmap(lambda s, w, m: _one_hour(cfg, data, s, w, m), in_axes=(0, 0, 0))
    return jax.jit(f)


def make_hold_day(cfg: E.Config, data):
    """24 hold hours in one call (no rebalance, no exit in the day)."""
    one = jax.vmap(lambda s, w, m: _one_hour(cfg, data, s, w, m), in_axes=(0, 0, 0))

    def day(s, w, m):
        def body(st, _):
            st2, o = one(st, w, m)
            return st2, o
        return jax.lax.scan(body, s, None, length=24)
    return jax.jit(day)


# ---------------------------------------------------------------------------------------------
# One (fold, stress cell): all strategies batched
# ---------------------------------------------------------------------------------------------
def env_config(grid: dict, cell: dict, n_hours: int) -> E.Config:
    ex = grid["execution"]
    cfg = E.Config(episode_hours=n_hours, lookback=1, initial_value=ex["initial_value_usdt"],
                   max_gross=ex["max_gross"], fee_bps=ex["fee_bps"],
                   participation=ex["participation"], impact_coef=ex["impact_coef"],
                   impact_exp=ex["impact_exp"], impact_cap=ex["impact_cap"],
                   cost_scale=ex["cost_scale"], exec_delay_5m=ex["exec_delay_5m"],
                   delist_haircut=ex["delist_haircut"])
    return replace(cfg, **cell["changes"])


def run_block(P: Panel, data, grid: dict, fold: int, cell: dict, ridge: dict,
              strats: list[Strategy] | None = None, block: tuple[str, str] | None = None,
              check_segments: bool = True) -> dict:
    strats = strats or strategies(grid)
    sp = json.loads(D.SPLITS.read_text())
    a, b = block or tuple(sp["folds"][fold]["test"])
    n_days = (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
    h0 = hour_index(a) - 1
    n_hours = 24 * n_days
    cfg = env_config(grid, cell, n_hours)
    B = len(strats)
    s0, _ = E.reset_at(cfg, data, h0, check_segments=check_segments)
    state = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), s0)
    common = hour_modes(n_days, *common_schedule(n_days, grid["schedule"]))
    holdm = hour_modes(n_days, *hold_schedule(n_days))
    modes = np.stack([holdm if s.schedule == "hold" else common for s in strats])  # [B, H]
    step = make_step(cfg, data)
    hold_day = make_hold_day(cfg, data)
    W = jnp.zeros((B, P.N), E.F32)
    zero_mode = jnp.zeros(B, jnp.int32)
    hours: list[dict] = []
    decisions = {s.sid: [] for s in strats}
    bankrupt = np.zeros(B, bool)
    for d in range(n_days):
        hh = slice(24 * d, 24 * d + 24)
        if not modes[:, hh].any() and not bankrupt.any():
            state, out = hold_day(state, W, zero_mode)
            hours.append({k: np.asarray(v) for k, v in out.items()})   # [24, B]
            continue
        for k in range(24 * d, 24 * d + 24):
            h = h0 + k
            m = modes[:, k].astype(np.int32)
            Wn = np.zeros((B, P.N))
            if (m == 1).any():
                q = np.asarray(state.q, np.float64)
                cash = np.asarray(state.cash, np.float64)
                mk = P.mark(h)
                hv = np.where(q != 0, q * mk[None, :], 0.0)
                val = cash + hv.sum(1)
                w_now = hv / np.where(val > 0, val, 1.0)[:, None]
                T = targets_at(P, h, strats, grid, ridge, w_now, val, bankrupt)
                for bi in np.nonzero(m == 1)[0]:
                    Wn[bi] = T[bi]
            m = np.where(bankrupt, 2, m)
            state, out = step(state, jnp.asarray(Wn, E.F32), jnp.asarray(m))
            o = {kk: np.asarray(v)[None] for kk, v in out.items()}
            hours.append(o)
            for bi in np.nonzero(m == 1)[0]:
                nz = np.nonzero(Wn[bi])[0]
                decisions[strats[bi].sid].append({
                    "day": d, "hour": int(h), "target_gross": float(Wn[bi].sum()),
                    "targets": {P.cols[i]: round(float(Wn[bi, i]), 6) for i in nz},
                    "intended_notional": float(o["intended_notional"][0, bi]),
                    "filled_notional": float(o["traded_notional"][0, bi]),
                    "unfilled_notional": float(o["unfilled_notional"][0, bi]),
                    "missed_orders": int(o["missed"][0, bi])})
            bankrupt |= o["bankrupt"][0] > 0
    Hs = {k: np.concatenate([x[k] for x in hours], 0) for k in HOUR_FIELDS}  # [H, B]
    return {"fold": fold, "block": [a, b], "n_days": n_days, "cfg": cfg, "hours": Hs,
            "decisions": decisions, "strats": strats,
            "final_q": np.asarray(state.q), "final_cash": np.asarray(state.cash)}


def daily_series(res: dict, b: int, v0: float) -> dict:
    """Daily aggregates for strategy b; terminal residual valued at zero on the last day."""
    H = res["hours"]
    nd = res["n_days"]
    r = lambda k: H[k][:, b].astype(np.float64).reshape(nd, 24)
    value = r("value")[:, -1].copy()
    # terminal residual: holdings at the block end, zero recovery (grid: execution)
    hold_end = float(H["gross_exposure"][-1, b])
    value_adj = value.copy()
    value_adj[-1] = value[-1] - hold_end
    prev = np.concatenate([[v0], value_adj[:-1]])
    costs = r("fee").sum(1) + r("spread").sum(1) + r("impact").sum(1)
    net = value_adj / prev - 1.0
    gross = (value_adj - prev + costs) / prev
    return {
        "net": net, "gross": gross, "nav": value_adj,
        "fee": r("fee").sum(1), "spread": r("spread").sum(1), "impact": r("impact").sum(1),
        "writeoff_loss": r("writeoff_loss").sum(1), "writeoffs": r("writeoffs").sum(1),
        "traded_notional": r("traded_notional").sum(1),
        "turnover": (r("traded_notional") / np.maximum(
            np.concatenate([[v0], H["value"][:-1, b].astype(np.float64)]).reshape(nd, 24),
            1e-9)).sum(1),
        "exposure": (r("gross_exposure") / np.maximum(r("value"), 1e-9)).mean(1),
        "shortfall_opportunity": r("shortfall_opportunity").sum(1),
        "gross_pnl": r("gross_pnl").sum(1),
        "recon_max_abs": float(np.max(np.abs(H["recon_residual"][:, b]))),
        "terminal_residual_loss": hold_end,
        "bankrupt": bool(H["bankrupt"][:, b].max() > 0),
    }
