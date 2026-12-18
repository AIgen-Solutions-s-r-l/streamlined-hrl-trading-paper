"""Edge batch E4: predeclared delta-neutral funding/basis carry (docs/protocol-real-e4.md).

Every target is computed from host arrays at rows <= the decision hour h. All constants come from
experiments/edge/grid_e4.json; the few that are used as numbers in code are checked against the
grid text by tests/test_e4.py.

Books. A strategy is a book: one spot USDT pool and, per asset column, an envs_carry
sub-account (State with spot cash, spot units, isolated futures wallet, perp units). Each hour:
pool cash is moved into the sub-accounts that need it (margin top-ups, re-targeted names), every
sub-account takes one envs_carry.step (hold=True unless re-targeted), then all sub-account spot
cash is swept back to the pool. NAV = pool + sum(cash + qs x S + W).

Clock (envs_carry): decision at the close of hour h, fills in hour h+1, valuation at the close of
h+1, funding if that close is a funding time. A decision "at 00:00 UTC of day D" is
h = hour_index(D) - 1.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from envs_carry import data as CD
from envs_carry import env as CE
from envs_real import data as RD

HERE = Path(__file__).resolve().parent
GRID = HERE / "grid_e4.json"
CUTOFF = "2026-07-01"
F32 = jnp.float32

# Constants as written in grid_e4.json (tests/test_e4.py checks the grid text states them).
DEPLOY = 0.95
BAND = 0.10
MARGIN_TRIGGER = 0.8
WINDOW = 4
TOP_N = 10
W_EACH = 0.10
C2_THR = 0.10
C3_IN, C3_OUT = 0.15, 0.05
C4_BASIS = (0.0, 0.01)
C5_ADV_MIN, C5_ADV_CAP = 25_000_000.0, 0.005
RESIDUAL_CHARGE = 0.10
FILLED_TOL = 1e-4

SIGNALS = ("funding_sum_7d", "funding_sum_24h", "basis_mean_24h", "perp_adv_30d")


def load_grid(path: Path = GRID) -> dict:
    return json.loads(path.read_text())


def hour_index(day: str | dt.date) -> int:
    d = dt.date.fromisoformat(day) if isinstance(day, str) else day
    t = dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc)
    return int((t - RD.T0).total_seconds() // 3600)


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
TIME_KEYS = ("feat", "s_mark", "s_vwap", "s_qv", "s_exit", "s_ok", "s_adv", "sigma", "p_mark",
             "p_mark_high", "p_mark_low", "p_vwap", "p_qv", "p_adv", "p_funding", "p_exit",
             "p_ok", "known", "p_event", "p_seg", "p_mark_src", "s_mark_src", "p_funding_missing")


def truncate(host: dict, t_hours: int) -> dict:
    out = dict(host)
    for k in TIME_KEYS:
        if k in host:
            out[k] = np.ascontiguousarray(host[k][:t_hours])
    return out


def load_panel(mark_fill: bool = False) -> tuple[dict, dict]:
    """envs_carry host arrays for the grid's universe, cut at 2026-07-01 00:00 UTC, plus the
    funding event mask and the joined-segment ids (for the funding_delay stress).

    mark_fill (post-hoc diagnostic only, docs/protocol-real-e4.md amendment 1; never used by the
    preregistered run): where the archive has no mark-price kline for an hour in which the perp
    traded, use that hour's perp trade close (and trade high/low for the liquidation path)
    instead of the forward-filled mark."""
    g = load_grid()["data"]
    # mark_rule="ffill": the rule of the preregistered run (envs_carry's default became
    # "trade_fill" on 2026-12-18, docs/decisions/DATA.md); E4 stays reproducible as published.
    host, meta = CD.load_host(assets="pit20_union", eligibility="pit20", pit_k=g["pit_k"],
                              mark_rule="ffill")
    t_cut = hour_index(CUTOFF)
    pd_ = RD.data_dir() / "panel" / "perp" / "dense"
    allsyms = json.loads((pd_ / "meta.json").read_text())["symbols"]
    cols = np.array([allsyms.index(s) for s in meta["columns"]])
    ld = lambda n: np.asarray(np.load(pd_ / f"{n}.npy", mmap_mode="r")[:t_cut][:, cols])
    fr = ld("p_funding_rate")
    seg = ld("p_segment")
    host = truncate(host, t_cut)
    host["p_event"] = np.isfinite(fr)
    host["p_seg"] = seg.astype(np.int32)
    if mark_fill:
        mk = ld("p_mark_close").astype(np.float64)
        pc, ph, pl, pv = (ld(n).astype(np.float64) for n in ("p_close", "p_high", "p_low",
                                                             "p_volume"))
        gap = (seg >= 0) & ~np.isfinite(mk) & np.isfinite(pc) & (pv > 0)
        mk = np.where(gap, pc, mk)
        pm = np.nan_to_num(RD.ffill_within(mk, seg), nan=0.0)
        host["p_mark"] = pm.astype(np.float32)
        host["p_mark_high"] = np.where(gap, ph, host["p_mark_high"]).astype(np.float32)
        host["p_mark_low"] = np.where(gap, pl, host["p_mark_low"]).astype(np.float32)
        meta = dict(meta, mark_fill_hours=int(gap.sum()))
    meta = dict(meta, n_hours=t_cut, cutoff=CUTOFF)
    return host, meta


def funding_next_interval(p_funding: np.ndarray, p_event: np.ndarray, p_seg: np.ndarray
                          ) -> np.ndarray:
    """funding_delay stress: the rate settled at event i of a column is paid at event i+1 of the
    same joined segment; a segment's last rate is never paid."""
    out = np.zeros_like(p_funding)
    for j in range(p_funding.shape[1]):
        t = np.nonzero(p_event[:, j])[0]
        if len(t) < 2:
            continue
        same = (p_seg[t[1:], j] == p_seg[t[:-1], j]) & (p_seg[t[:-1], j] >= 0)
        out[t[1:][same], j] = p_funding[t[:-1][same], j]
    return out


class Panel:
    """Host arrays and feature lookup; every accessor takes the decision hour h."""

    def __init__(self, host: dict, meta: dict):
        self.h = host
        self.meta = meta
        self.cols = list(meta["columns"])
        self.fi = {n: i for i, n in enumerate(meta["features"])}
        self.N = len(self.cols)
        self.sym_order = np.argsort(np.argsort(np.array(self.cols)))

    def f(self, name: str, h: int) -> np.ndarray:
        return self.h["feat"][h, :, self.fi[name]].astype(np.float64)

    def base_cand(self, h: int) -> np.ndarray:
        return self.h["s_ok"][h] & self.h["p_ok"][h] & self.h["known"][h]

    def signals(self, h: int) -> dict:
        f7 = self.f("funding_sum_7d", h) * 365.0 / 7.0
        return {"f7": f7, "f24": self.f("funding_sum_24h", h),
                "basis": self.f("basis_mean_24h", h), "adv": self.f("perp_adv_30d", h)}


# ---------------------------------------------------------------------------------------------
# Strategy rules (weights per name at a decision; host, rows <= h)
# ---------------------------------------------------------------------------------------------
@dataclass
class Book:
    sid: str
    kind: str            # trial | control | sleeve
    rule: str            # c1 c2 c3 c4 c5 cash spot_ew btc hedged_ew
    schedule: str        # weekly | daily | once | never
    hedged: bool = True
    value_frac: float = 1.0   # of the cell's initial value (C6 carry sleeve: 0.5)
    meta: dict = field(default_factory=dict)


def books(grid: dict) -> list[Book]:
    return [
        Book("C1", "trial", "c1", "weekly"),
        Book("C2", "trial", "c2", "weekly"),
        Book("C3", "trial", "c3", "daily"),
        Book("C4", "trial", "c4", "daily"),
        Book("C5", "trial", "c5", "daily"),
        Book("C6_carry", "sleeve", "c3", "daily", value_frac=0.5),
        Book("X_cash", "control", "cash", "never"),
        Book("X_spot_ew", "control", "spot_ew", "weekly", hedged=False),
        Book("X_btc", "control", "btc", "once", hedged=False),
        Book("X_hedged_ew", "control", "hedged_ew", "weekly"),
    ]


def rank_order(P: Panel, idx: np.ndarray, sig: dict) -> np.ndarray:
    """idx sorted by f7 descending, then perp ADV descending, then symbol ascending."""
    f7 = np.nan_to_num(sig["f7"][idx], nan=-np.inf)
    adv = np.nan_to_num(sig["adv"][idx], nan=-np.inf)
    return idx[np.lexsort((P.sym_order[idx], -adv, -f7))]


def weights(P: Panel, h: int, rule: str, held: np.ndarray) -> np.ndarray:
    """Target weight per column at decision hour h. `held`: names held before the decision
    (spot units > 0) - used by the hysteresis rules only."""
    w = np.zeros(P.N)
    c = P.base_cand(h)
    if rule == "cash":
        return w
    if rule == "btc":
        i = P.cols.index("BTCUSDT")
        if P.h["s_ok"][h, i] and P.h["known"][h, i]:
            w[i] = 1.0
        return w
    if rule == "c1":
        for s in ("BTCUSDT", "ETHUSDT"):
            i = P.cols.index(s)
            if c[i]:
                w[i] = 0.5
        return w
    if rule in ("spot_ew", "hedged_ew"):
        if c.any():
            w[c] = 1.0 / c.sum()
        return w
    sig = P.signals(h)
    f7 = sig["f7"]
    cf = c & np.isfinite(f7)
    if rule == "c2":
        idx = np.nonzero(cf & (f7 > C2_THR))[0]
        w[rank_order(P, idx, sig)[:TOP_N]] = W_EACH
        return w
    if rule in ("c3", "c4", "c5"):
        entry_ok = cf & (f7 > C3_IN)
        stay_ok = cf & (f7 >= C3_OUT)
        if rule == "c4":
            b = sig["basis"]
            entry_ok &= np.isfinite(b) & (b >= C4_BASIS[0]) & (b <= C4_BASIS[1])
        if rule == "c5":
            adv, f24 = sig["adv"], sig["f24"]
            liq = np.isfinite(adv) & (adv >= C5_ADV_MIN) & np.isfinite(f24) & (f24 >= 0)
            entry_ok &= liq
            stay_ok &= liq
        keep = np.nonzero(held & stay_ok)[0]
        keep = rank_order(P, keep, sig)[:TOP_N]
        new = np.nonzero(entry_ok & ~held)[0]
        new = rank_order(P, new, sig)[: TOP_N - len(keep)]
        w[keep] = W_EACH
        w[new] = W_EACH
        return w
    raise ValueError(rule)


# ---------------------------------------------------------------------------------------------
# Device: one hour for all books x assets
# ---------------------------------------------------------------------------------------------
def k_spot(cfg: CE.Config, hs):
    """Cost reserve the env's spot budget rule requires per unit of purchase notional."""
    return cfg.cost_scale * (cfg.spot_fee_bps * 1e-4 + hs + (1 + cfg.impact_exp) * cfg.impact_cap)


HOUR_OUT = ("nav", "pnl_spot", "pnl_perp", "funding", "cost_spot", "cost_perp", "liq_fee",
            "insurance", "writeoff_loss", "liquidated", "traded", "spot_expo", "perp_expo",
            "delta_abs", "topups", "under_margin", "recon")


def make_hour(cfg: CE.Config, data: CE.CarryData):
    """jit(hour)(state [B,N], pool [B], trade [B,N] bool, us [B,N] target spot units,
    up [B,N] target perp units) -> (state, pool, out dict of [B])."""
    L = cfg.perp_leverage
    step_bn = jax.vmap(jax.vmap(lambda s, a, hd: CE.step(cfg, data, s, a, hd)))

    def hour(state: CE.State, pool, trade, us, up):
        h = state.h[0, 0]
        k = h + 1
        S0, M0 = data.s_mark[h], data.p_mark[h]                         # [N]
        hs = data.half_spread
        nav0 = pool + jnp.sum(state.cash + state.qs * S0 + state.W, axis=1)
        need_m = jnp.maximum(jnp.abs(jnp.where(trade, up, state.qp)), jnp.abs(state.qp)) * M0 / L
        deficit = jnp.maximum(need_m - state.W, 0.0)
        deficit = jnp.where(trade | (state.qp != 0), deficit, 0.0)
        buy = jnp.where(trade, jnp.maximum(us - state.qs, 0.0) * S0 * (1.0 + k_spot(cfg, hs)),
                        0.0)
        req = deficit + buy
        tot = jnp.sum(req, axis=1)
        scale = jnp.where(tot > pool, pool / jnp.maximum(tot, 1e-30), 1.0)
        give = req * scale[:, None]
        pool1 = pool - jnp.sum(give, axis=1)
        cash = state.cash + give
        st = state._replace(cash=cash.astype(F32))
        Va = cash + state.qs * S0 + state.W
        Vs = jnp.where(Va > 0, Va, 1.0)
        w_s = jnp.where(Va > 0, us * S0 / Vs, 0.0)
        w_p = jnp.where(Va > 0, up * M0 / Vs, 0.0)
        act = jnp.stack([w_s, w_p], -1)
        ns, _, _, _, info = step_bn(st, act, ~trade)
        sweep = jnp.sum(ns.cash, axis=1)
        pool2 = pool1 + sweep
        ns = ns._replace(cash=jnp.zeros_like(ns.cash))
        S1 = jnp.where(data.s_mark[k] > 0, data.s_mark[k], S0)
        M1 = jnp.where(data.p_mark[k] > 0, data.p_mark[k], M0)
        nav1 = pool2 + jnp.sum(ns.qs * S1 + ns.W, axis=1)
        sm = lambda x: jnp.sum(x, axis=1)
        comp = (sm(info["pnl_spot"]) + sm(info["pnl_perp"]) + sm(info["funding"])
                - sm(info["cost_spot"]) - sm(info["cost_perp"]) - sm(info["liq_fee"])
                + sm(info["insurance"]) - sm(info["writeoff_loss"]))
        ps = jnp.where(jnp.isfinite(data.s_vwap[k]), data.s_vwap[k], 0.0)
        pp = jnp.where(jnp.isfinite(data.p_vwap[k]), data.p_vwap[k], 0.0)
        traded = sm(jnp.abs(info["spot_fill"]) * ps + jnp.abs(info["perp_fill"]) * pp)
        under = (ns.qp != 0) & (ns.W < (1.0 - 1e-6) * jnp.abs(ns.qp) * M1 / L)
        out = {"nav": nav1, "pnl_spot": sm(info["pnl_spot"]), "pnl_perp": sm(info["pnl_perp"]),
               "funding": sm(info["funding"]), "cost_spot": sm(info["cost_spot"]),
               "cost_perp": sm(info["cost_perp"]), "liq_fee": sm(info["liq_fee"]),
               "insurance": sm(info["insurance"]), "writeoff_loss": sm(info["writeoff_loss"]),
               "liquidated": sm(info["liquidated"].astype(F32)), "traded": traded,
               "spot_expo": sm(ns.qs * S1), "perp_expo": sm(jnp.abs(ns.qp) * M1),
               "delta_abs": jnp.abs(sm(info["delta"])),
               "topups": sm(((~trade) & (give > 0)).astype(F32)),
               "under_margin": sm(under.astype(F32)),
               "recon": (nav1 - nav0) - comp}
        return ns, pool2, out

    return jax.jit(hour)


def init_state(N: int, B: int, h0: int, n_hours: int) -> CE.State:
    z = jnp.zeros((B, N), F32)
    a = jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32), (B, N))
    hh = jnp.full((B, N), h0, jnp.int32)
    return CE.State(a=a, h=hh, h_end=hh + n_hours, cash=z, qs=z, W=z, qp=z, peak=z)


# ---------------------------------------------------------------------------------------------
# One (fold, cell): all carry books
# ---------------------------------------------------------------------------------------------
def carry_config(grid: dict, changes: dict) -> CE.Config:
    ex = grid["execution"]
    cfg = CE.Config(episode_hours=1, lookback=1, initial_value=ex["initial_value_usdt"],
                    spot_fee_bps=ex["spot_fee_bps"], perp_fee_bps=ex["perp_fee_bps"],
                    participation=ex["participation"], impact_coef=ex["impact_coef"],
                    impact_exp=ex["impact_exp"], impact_cap=ex["impact_cap"],
                    cost_scale=ex["cost_scale"], perp_leverage=ex["perp_leverage"],
                    maint_margin=ex["maint_margin"], delist_haircut=ex["delist_haircut"],
                    min_value_frac=ex["min_value_frac"], couple_legs=ex["couple_legs"])
    ch = {k: v for k, v in changes.items() if k != "funding"}
    return dataclasses.replace(cfg, **ch)


def decision_days(n_days: int, schedule: str) -> set[int]:
    last = n_days - 1
    if schedule == "daily":
        return set(range(0, last))
    if schedule == "weekly":
        return set(range(0, last, 7))
    if schedule == "once":
        return {0} if last > 0 else set()
    return set()


def run_carry_block(P: Panel, data: CE.CarryData, grid: dict, cell: dict, block: tuple[str, str],
                    bks: list[Book] | None = None, hour_fn=None) -> dict:
    """Simulate every book over the block [a, b). Returns hourly outputs [H, B] and decisions."""
    bks = bks or books(grid)
    a, b = block
    n_days = (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
    h0 = hour_index(a) - 1
    H = 24 * n_days
    cfg = carry_config(grid, cell["carry"])
    L = cfg.perp_leverage
    B, N = len(bks), P.N
    hour = hour_fn or make_hour(cfg, data)
    state = init_state(N, B, h0, H)
    v0 = np.array([cfg.initial_value * bk.value_frac for bk in bks])
    pool = jnp.asarray(v0, F32)
    hedged = np.array([bk.hedged for bk in bks])
    dsets = [decision_days(n_days, bk.schedule) for bk in bks]
    c5 = np.array([bk.rule == "c5" for bk in bks])
    us = np.zeros((B, N))
    up = np.zeros((B, N))
    win_mask = np.zeros((B, N), bool)
    win_left = np.zeros(B, int)
    hours = []
    decisions = {bk.sid: [] for bk in bks}
    for t in range(H):
        d, hod = divmod(t, 24)
        h = h0 + t
        qs = np.asarray(state.qs, np.float64)
        qp = np.asarray(state.qp, np.float64)
        Wl = np.asarray(state.W, np.float64)
        S0 = P.h["s_mark"][h].astype(np.float64)
        M0 = P.h["p_mark"][h].astype(np.float64)
        held = (qs > 0) | (qp != 0)
        trade = np.zeros((B, N), bool)
        last_day = d == n_days - 1
        for bi, bk in enumerate(bks):
            if last_day:
                win_left[bi] = 0
                trade[bi] = held[bi]
                us[bi] = 0.0
                up[bi] = 0.0
                continue
            if hod == 0 and d in dsets[bi]:
                nav = float(np.asarray(pool)[bi]) + float(np.sum(qs[bi] * S0 + Wl[bi]))
                w = weights(P, h, bk.rule, qs[bi] > 0)
                n = DEPLOY * max(nav, 0.0) * w / ((1.0 + 1.0 / L) if bk.hedged else 1.0)
                if bk.rule == "c5":
                    adv = P.f("perp_adv_30d", h)
                    n = np.where(w > 0, np.minimum(n, C5_ADV_CAP * np.nan_to_num(adv)), 0.0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    u = np.where((n > 0) & (S0 > 0), n / np.where(S0 > 0, S0, 1.0), 0.0)
                cur = qs[bi] * S0
                both = (qs[bi] > 0) & (n > 0)
                margin_low = (qp[bi] != 0) & (Wl[bi] < MARGIN_TRIGGER * np.abs(qp[bi]) * M0 / L)
                drift = np.abs(n - cur) > BAND * np.where(n > 0, n, 1.0)
                m = np.where(both, drift | (margin_low & bk.hedged), (n > 0) | held[bi])
                us[bi] = np.where(m, u, qs[bi])
                up[bi] = np.where(m, -u if bk.hedged else 0.0, qp[bi])
                win_mask[bi] = m
                win_left[bi] = WINDOW
                decisions[bk.sid].append({
                    "day": d, "hour": int(h), "nav": round(nav, 2),
                    "targets": {P.cols[i]: round(float(n[i]), 2) for i in np.nonzero(n)[0]},
                    "retargeted": [P.cols[i] for i in np.nonzero(m)[0]]})
            if win_left[bi] > 0:
                done_ = (np.abs(qs[bi] - us[bi]) <= FILLED_TOL * np.maximum(np.abs(us[bi]), 1e-12)
                         ) & (np.abs(qp[bi] - up[bi]) <= FILLED_TOL
                              * np.maximum(np.abs(up[bi]), 1e-12))
                done_ |= (us[bi] == 0) & (up[bi] == 0) & ~held[bi]
                trade[bi] = win_mask[bi] & ~done_
                win_left[bi] -= 1
            # compulsory two-leg exit, every hour
            s_ok, p_ok = P.h["s_ok"][h], P.h["p_ok"][h]
            comp = held[bi] & (~s_ok | (hedged[bi] & ~p_ok))
            if c5[bi]:
                f24 = P.f("funding_sum_24h", h)
                fx = held[bi] & np.isfinite(f24) & (f24 < 0)
                if fx.any():
                    win_mask[bi] &= ~fx
                    decisions[bk.sid].append({"day": d, "hour": int(h), "funding_exit":
                                              [P.cols[i] for i in np.nonzero(fx)[0]]})
                comp |= fx
            if comp.any():
                trade[bi] |= comp
                us[bi] = np.where(comp, 0.0, us[bi])
                up[bi] = np.where(comp, 0.0, up[bi])
        state, pool, out = hour(state, pool, jnp.asarray(trade), jnp.asarray(us, F32),
                                jnp.asarray(up, F32))
        hours.append({k: np.asarray(v, np.float64) for k, v in out.items()})
    Hs = {k: np.stack([x[k] for x in hours], 0) for k in HOUR_OUT}   # [H, B]
    qs = np.asarray(state.qs, np.float64)
    qp = np.asarray(state.qp, np.float64)
    hl = h0 + H
    resid_notional = (np.abs(qs) * P.h["s_mark"][hl] + np.abs(qp) * P.h["p_mark"][hl]).sum(1)
    return {"block": [a, b], "n_days": n_days, "cfg": cfg, "hours": Hs, "decisions": decisions,
            "books": bks, "v0": v0, "terminal_residual_loss": RESIDUAL_CHARGE * resid_notional}


def daily_series(res: dict, bi: int) -> dict:
    H = res["hours"]
    nd = res["n_days"]
    v0 = float(res["v0"][bi])
    r = lambda k: H[k][:, bi].reshape(nd, 24)
    nav = r("nav")[:, -1].copy()
    nav[-1] -= res["terminal_residual_loss"][bi]
    prev = np.concatenate([[v0], nav[:-1]])
    costs = r("cost_spot").sum(1) + r("cost_perp").sum(1)
    net = nav / prev - 1.0
    gross = (nav - prev + costs) / prev
    navh = H["nav"][:, bi].reshape(nd, 24)
    prevh = np.concatenate([[v0], H["nav"][:-1, bi]]).reshape(nd, 24)
    out = {"net": net, "gross": gross, "nav": nav}
    for k in ("pnl_spot", "pnl_perp", "funding", "cost_spot", "cost_perp", "liq_fee", "insurance",
              "writeoff_loss", "liquidated", "traded", "topups", "under_margin"):
        out[k] = r(k).sum(1)
    out["pnl_basis"] = out["pnl_spot"] + out["pnl_perp"]
    out["turnover"] = (r("traded") / np.maximum(prevh, 1e-9)).sum(1)
    out["spot_expo"] = (r("spot_expo") / np.maximum(navh, 1e-9)).mean(1)
    out["perp_expo"] = (r("perp_expo") / np.maximum(navh, 1e-9)).mean(1)
    out["delta_max"] = (r("delta_abs") / np.maximum(navh, 1e-9)).max(1)
    out["recon_max_abs"] = float(np.max(np.abs(H["recon"][:, bi])))
    out["terminal_residual_loss"] = float(res["terminal_residual_loss"][bi])
    out["liquidations"] = int(round(float(H["liquidated"][:, bi].sum())))
    return out
