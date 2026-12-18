"""Edge batch E5 (docs/protocol-real-e5.md): E4's C1 as trial D1, on trade_fill marks, with the
Sharpe ratio in excess of the 3-month T-bill and six risk stresses.

Everything E4 defines is reused unchanged from e4.py: the rule (e4.weights "c1"), targets, the
no-trade band, the working window, margin top-ups, compulsory exits, the last-day exit, the
terminal residual charge, the accounting and the daily series. What is new here:

  - load_panel: envs_carry.data.load_host(..., mark_rule="trade_fill", end_hour=2026-07-01), so
    rows at or after 2026-07-01 00:00 UTC are never read from disk;
  - event dates from BTCUSDT prices only (d0_day, h_star, h_adl), never from a book;
  - stress transforms on the data (outage_data, funding_2022_data), on the valuation (usdt_usd)
    and inside the hourly loop (run_block: outage freeze, ADL, exchange loss);
  - returns in excess of riskfree.daily_returns (excess_returns).

Clock (envs_carry, as E4): a decision at the close of hour h fills in hour h+1 (row k = h+1),
which is valued at its close; funding settles at that close. Row h of an hourly array is the bar
that opens at T0 + h hours and closes at T0 + h + 1 hours.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import e4
from envs_carry import data as CD
from envs_carry import env as CE
from envs_real import data as RD

HERE = Path(__file__).resolve().parent
GRID = HERE / "grid_e5.json"
CUTOFF = e4.CUTOFF                        # 2026-07-01: nothing at or after it is read
TEST_FIRST, TEST_LAST = dt.date(2022, 1, 1), dt.date(2026, 6, 30)
F32 = jnp.float32

# Constants as written in grid_e5.json (tests/test_e5.py checks that the grid text states them).
PIT_K = 20
DEPEG_RECOVER, DEPEG_RECOVER_DAYS = 0.90, 7
DEPEG_LOSS = 0.95
OUTAGE_HOURS = 24
WICK = 0.25
ADL_BLOCK_HOURS = 24
EXCHANGE_LOSS = 0.20
FRAGILE_SR = 1.0
FUNDING_NAMES = ("BTCUSDT", "ETHUSDT")


def load_grid(path: Path = GRID) -> dict:
    return json.loads(path.read_text())


def hour_index(day) -> int:
    return e4.hour_index(day)


def day_of_hour(h: int) -> dt.date:
    return (RD.T0 + dt.timedelta(hours=int(h))).date()


def iso_hour(h: int) -> str:
    return (RD.T0 + dt.timedelta(hours=int(h))).strftime("%Y-%m-%dT%H:%M")


# ---------------------------------------------------------------------------------------------
# Books
# ---------------------------------------------------------------------------------------------
def books(grid: dict) -> list[e4.Book]:
    """D1 = E4's C1 book; the controls X_cash and X_btc as in E4."""
    ids = [t["id"] for t in grid["trials"]] + [c["id"] for c in grid["controls"]["list"]]
    if ids != ["D1", "X_cash", "X_btc"]:
        raise ValueError(ids)
    return [e4.Book("D1", "trial", "c1", "weekly"),
            e4.Book("X_cash", "control", "cash", "never"),
            e4.Book("X_btc", "control", "btc", "once", hedged=False)]


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def load_panel() -> tuple[dict, dict]:
    """Host arrays of the E5 loader (grid_e5.json data.loader), plus the funding event mask and
    the joined-segment ids, all cut at 2026-07-01 00:00 UTC (rows before it only)."""
    t_cut = hour_index(CUTOFF)
    host, meta = CD.load_host(assets="pit20_union", eligibility="pit20", pit_k=PIT_K,
                              mark_rule="trade_fill", end_hour=t_cut)
    pd_ = RD.data_dir() / "panel" / "perp" / "dense"
    allsyms = json.loads((pd_ / "meta.json").read_text())["symbols"]
    cols = np.array([allsyms.index(s) for s in meta["columns"]])
    ld = lambda n: np.asarray(np.load(pd_ / f"{n}.npy", mmap_mode="r")[:t_cut][:, cols])
    fr = ld("p_funding_rate")
    seg = ld("p_segment")
    host["p_event"] = np.isfinite(fr)
    host["p_seg"] = seg.astype(np.int32)
    for k in e4.TIME_KEYS:
        if k in host and host[k].shape[0] != t_cut:
            raise ValueError(f"{k}: {host[k].shape[0]} rows, expected {t_cut}")
    meta = dict(meta, n_hours=t_cut, cutoff=CUTOFF)
    return host, meta


# ---------------------------------------------------------------------------------------------
# Event dates: BTCUSDT prices only (docs/protocol-real-e5.md section 6)
# ---------------------------------------------------------------------------------------------
def day_close_row(d: dt.date) -> int:
    """Row of the last hourly bar of UTC day d (23:00-24:00)."""
    return hour_index(d + dt.timedelta(days=1)) - 1


def d0_day(P: e4.Panel, first: dt.date = TEST_FIRST, last: dt.date = TEST_LAST
           ) -> tuple[dt.date, float]:
    """UTC day of the largest one-day fall of the BTCUSDT spot close (close of the day's last
    hourly bar against the previous day's), days first..last."""
    i = P.cols.index("BTCUSDT")
    s = P.h["s_mark"][:, i].astype(np.float64)
    days = [first + dt.timedelta(days=j) for j in range((last - first).days + 1)]
    c = np.array([s[day_close_row(d)] for d in days])
    cp = np.array([s[day_close_row(d - dt.timedelta(days=1))] for d in days])
    ok = (c > 0) & (cp > 0)
    fall = np.where(ok, c / np.where(cp > 0, cp, 1.0) - 1.0, np.inf)
    j = int(np.argmin(fall))
    return days[j], float(fall[j])


def _btc_mark(P: e4.Panel) -> np.ndarray:
    return P.h["p_mark"][:, P.cols.index("BTCUSDT")].astype(np.float64)


def h_star(P: e4.Panel, block: tuple[str, str]) -> tuple[int, float]:
    """Hour (bar row) of the block's largest absolute hourly change of the BTCUSDT perp mark
    close, |M_h / M_{h-1} - 1|, excluding the block's first and last day."""
    a, b = block
    M = _btc_mark(P)
    h = np.arange(hour_index(a) + 24, hour_index(b) - 24)
    ok = (M[h] > 0) & (M[h - 1] > 0)
    ch = np.where(ok, np.abs(M[h] / np.where(M[h - 1] > 0, M[h - 1], 1.0) - 1.0), -np.inf)
    j = int(np.argmax(ch))
    return int(h[j]), float(ch[j])


def h_adl(P: e4.Panel, block: tuple[str, str]) -> tuple[int, float]:
    """Hour (bar row) of the block's largest fall of the BTCUSDT perp mark close over 24 hours,
    M_h / M_{h-24} - 1, excluding the block's first and last two days."""
    a, b = block
    M = _btc_mark(P)
    h = np.arange(hour_index(a) + 48, hour_index(b) - 48)
    ok = (M[h] > 0) & (M[h - 24] > 0)
    fall = np.where(ok, M[h] / np.where(M[h - 24] > 0, M[h - 24], 1.0) - 1.0, np.inf)
    j = int(np.argmin(fall))
    return int(h[j]), float(fall[j])


def block_of_day(d: dt.date, blocks: list[tuple[str, str]]) -> int | None:
    for f, (a, b) in enumerate(blocks):
        if dt.date.fromisoformat(a) <= d < dt.date.fromisoformat(b):
            return f
    return None


# ---------------------------------------------------------------------------------------------
# Stress transforms on the data
# ---------------------------------------------------------------------------------------------
def outage_rows(hs: int) -> np.ndarray:
    """Fill rows of an outage that starts at the close of hour hs - 1: bars hs .. hs + 23."""
    return np.arange(hs, hs + OUTAGE_HOURS)


def outage_frozen_decisions(hs: int) -> set[int]:
    """Decision hours whose fills fall in the outage: h = hs - 1 .. hs + 22."""
    return set(range(hs - 1, hs - 1 + OUTAGE_HOURS))


def outage_data(host: dict, starts: list[int]) -> dict:
    """Outage cell: in the bars of each outage no fill is possible (no VWAP on either leg), and
    the mark high / low of every name with a mark is widened to at least +/-25% of its last
    mark close before the outage (row hs - 1). Funding, marks and eligibility are unchanged."""
    out = dict(host)
    sv, pv = host["s_vwap"].copy(), host["p_vwap"].copy()
    hi, lo = host["p_mark_high"].copy(), host["p_mark_low"].copy()
    for hs in starts:
        rows = outage_rows(hs)
        sv[rows] = np.nan
        pv[rows] = np.nan
        pre = host["p_mark"][hs - 1].astype(np.float64)
        has = pre > 0
        up = np.where(has, (1.0 + WICK) * pre, 0.0)
        dn = np.where(has, (1.0 - WICK) * pre, np.inf)
        hi[rows] = np.where(has, np.maximum(hi[rows], up), hi[rows]).astype(np.float32)
        lo[rows] = np.where(has, np.minimum(lo[rows], dn), lo[rows]).astype(np.float32)
    out.update(s_vwap=sv, p_vwap=pv, p_mark_high=hi, p_mark_low=lo)
    return out


def map_to_2022(h: int) -> int | None:
    """Row of the same UTC hour and month/day in 2022 (29 February -> 28 February 2022)."""
    t = RD.T0 + dt.timedelta(hours=int(h))
    m, d = t.month, t.day
    if (m, d) == (2, 29):
        d = 28
    t22 = dt.datetime(2022, m, d, t.hour, tzinfo=dt.timezone.utc)
    return int((t22 - RD.T0).total_seconds() // 3600)


def funding_2022_data(host: dict, cols: list[str], first_row: int, end_row: int) -> tuple[dict, dict]:
    """funding_2022 cell: every BTCUSDT / ETHUSDT funding event in rows [first_row, end_row)
    pays the rate of the same contract at the same UTC hour and month/day of 2022; an event with
    no 2022 counterpart pays 0. Returns (host, counts)."""
    out = dict(host)
    fr = host["p_funding"].copy()
    counts = {}
    for s in FUNDING_NAMES:
        j = cols.index(s)
        ev = np.nonzero(host["p_event"][first_row:end_row, j]
                        & (host["p_seg"][first_row:end_row, j] >= 0))[0] + first_row
        n_map = n_zero = 0
        for h in ev:
            g = map_to_2022(h)
            if g is not None and host["p_event"][g, j] and host["p_seg"][g, j] >= 0:
                fr[h, j] = host["p_funding"][g, j]
                n_map += 1
            else:
                fr[h, j] = 0.0
                n_zero += 1
        counts[s] = {"events": int(ev.size), "mapped": n_map, "no_2022_counterpart": n_zero}
    out["p_funding"] = fr.astype(np.float32)
    return out, counts


# ---------------------------------------------------------------------------------------------
# USDT/USD (depeg cells) and risk-free
# ---------------------------------------------------------------------------------------------
def usdt_usd(cell_id: str, days: list[dt.date], block_first: dt.date, d0: dt.date,
             d0_block_first: dt.date) -> tuple[np.ndarray, float]:
    """USDT/USD of each day of one block, and the rate at which the block's initial capital is
    valued (the rate of the day before the block's first day, as this cell defines it for this
    block). usdt_depeg_recover: one 7-day episode D0 .. D0+6 on the calendar (it may span a block
    boundary). usdt_depeg_loss: 0.95 from D0 to the end of D0's block, 1.00 in every other
    block (so the next block starts at par). Other cells: 1."""
    n = len(days)
    if cell_id == "usdt_depeg_recover":
        f = lambda d: DEPEG_RECOVER if d0 <= d <= d0 + dt.timedelta(days=DEPEG_RECOVER_DAYS - 1) \
            else 1.0
    elif cell_id == "usdt_depeg_loss":
        same = block_first == d0_block_first
        f = lambda d: DEPEG_LOSS if (same and d >= d0) else 1.0
    else:
        return np.ones(n), 1.0
    return np.array([f(d) for d in days]), float(f(block_first - dt.timedelta(days=1)))


def usd_returns(nav: np.ndarray, v0: float, u: np.ndarray, u_prev0: float) -> np.ndarray:
    """Daily simple returns of USD NAV = USDT NAV x USDT/USD of the day."""
    usd = nav * u
    prev = np.concatenate([[v0 * u_prev0], usd[:-1]])
    return usd / prev - 1.0


# ---------------------------------------------------------------------------------------------
# Device: one hour for all books x assets, with an outage freeze
# ---------------------------------------------------------------------------------------------
def make_hour(cfg: CE.Config, data: CE.CarryData):
    """hour(state, pool, trade, us, up, frozen) with `frozen` a Python bool. A normal hour is
    e4.make_hour's compiled function itself, so a cell without an outage follows E4's path bit
    for bit (tested). A frozen (outage) hour is frozen_hour(..., True)."""
    normal = e4.make_hour(cfg, data)
    frozen_fn = make_frozen_hour(cfg, data)
    true = jnp.asarray(True)

    def hour(state, pool, trade, us, up, frozen: bool):
        if frozen:
            return frozen_fn(state, pool, trade, us, up, true)
        return normal(state, pool, trade, us, up)

    return hour


def make_frozen_hour(cfg: CE.Config, data: CE.CarryData):
    """e4.make_hour with one extra argument `frozen` (bool scalar): in a frozen (outage) hour no
    pool cash is given to sub-accounts (no top-up), the wallets' excess is not released to spot
    cash and nothing is swept to the pool. The caller passes trade = False (no fill; the outage
    data have no VWAP). Funding and liquidation run as usual. With frozen = False the arithmetic
    is e4's hour (equal up to float32 rounding of a different XLA fusion; tested)."""
    L = cfg.perp_leverage
    step_bn = jax.vmap(jax.vmap(lambda s, a, hd: CE.step(cfg, data, s, a, hd)))

    def hour(state: CE.State, pool, trade, us, up, frozen):
        h = state.h[0, 0]
        k = h + 1
        S0, M0 = data.s_mark[h], data.p_mark[h]
        hs = data.half_spread
        nav0 = pool + jnp.sum(state.cash + state.qs * S0 + state.W, axis=1)
        need_m = jnp.maximum(jnp.abs(jnp.where(trade, up, state.qp)), jnp.abs(state.qp)) * M0 / L
        deficit = jnp.maximum(need_m - state.W, 0.0)
        deficit = jnp.where(trade | (state.qp != 0), deficit, 0.0)
        buy = jnp.where(trade, jnp.maximum(us - state.qs, 0.0) * S0 * (1.0 + e4.k_spot(cfg, hs)),
                        0.0)
        req = deficit + buy
        tot = jnp.sum(req, axis=1)
        scale = jnp.where(tot > pool, pool / jnp.maximum(tot, 1e-30), 1.0)
        give = jnp.where(frozen, 0.0, req * scale[:, None])
        pool1 = pool - jnp.sum(give, axis=1)
        cash = state.cash + give
        st = state._replace(cash=cash.astype(F32))
        Va = cash + state.qs * S0 + state.W
        Vs = jnp.where(Va > 0, Va, 1.0)
        w_s = jnp.where(Va > 0, us * S0 / Vs, 0.0)
        w_p = jnp.where(Va > 0, up * M0 / Vs, 0.0)
        act = jnp.stack([w_s, w_p], -1)
        ns, _, _, _, info = step_bn(st, act, ~trade | frozen)
        # frozen: undo the end-of-hour release (rel = -transfer when nothing was deposited)
        rel = jnp.where(frozen, jnp.maximum(-info["transfer"], 0.0), 0.0)
        W_end = ns.W + rel
        cash_end = ns.cash - rel
        sweep = jnp.where(frozen, 0.0, jnp.sum(cash_end, axis=1))
        pool2 = pool1 + sweep
        ns = ns._replace(W=W_end.astype(F32),
                         cash=jnp.where(frozen, cash_end, 0.0).astype(F32))
        S1 = jnp.where(data.s_mark[k] > 0, data.s_mark[k], S0)
        M1 = jnp.where(data.p_mark[k] > 0, data.p_mark[k], M0)
        nav1 = pool2 + jnp.sum(ns.cash + ns.qs * S1 + ns.W, axis=1)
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


# ---------------------------------------------------------------------------------------------
# One (fold, cell): every book, with the in-loop stresses
# ---------------------------------------------------------------------------------------------
def events_for(cell_id: str, P: e4.Panel, block: tuple[str, str], d0: dt.date) -> dict:
    """In-loop stress parameters of one cell in one block (empty for the other cells)."""
    ev: dict = {}
    a, b = block
    if cell_id == "outage":
        hs, ch = h_star(P, block)
        ev.update(H_star=hs, H_star_utc=iso_hour(hs), H_star_abs_change=ch,
                  frozen=sorted(outage_frozen_decisions(hs)))
    elif cell_id == "adl":
        ha, fall = h_adl(P, block)
        ev.update(H_adl=ha, H_adl_utc=iso_hour(ha), H_adl_24h_fall=fall,
                  adl_block=list(range(ha, ha + ADL_BLOCK_HOURS)),
                  adl_retarget=ha + ADL_BLOCK_HOURS)
    elif cell_id == "exchange_loss":
        if dt.date.fromisoformat(a) <= d0 < dt.date.fromisoformat(b):
            ev.update(loss_hour=hour_index(d0) - 1, loss=EXCHANGE_LOSS, D0=d0.isoformat())
    return ev


def run_block(P: e4.Panel, data: CE.CarryData, grid: dict, cell: dict, block: tuple[str, str],
              bks: list[e4.Book], hour_fn=None, ev: dict | None = None) -> dict:
    """e4.run_carry_block with the in-loop stresses of `ev` (events_for). With ev = {} the path is
    E4's exactly (tested against e4.run_carry_block)."""
    ev = ev or {}
    a, b = block
    n_days = (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
    h0 = hour_index(a) - 1
    H = 24 * n_days
    cfg = e4.carry_config(grid, cell.get("carry", {}))
    L = cfg.perp_leverage
    B, N = len(bks), P.N
    hour = hour_fn or make_hour(cfg, data)
    state = e4.init_state(N, B, h0, H)
    v0 = np.array([cfg.initial_value * bk.value_frac for bk in bks])
    pool = jnp.asarray(v0, F32)
    hedged = np.array([bk.hedged for bk in bks])
    dsets = [e4.decision_days(n_days, bk.schedule) for bk in bks]
    us = np.zeros((B, N))
    up = np.zeros((B, N))
    win_mask = np.zeros((B, N), bool)
    win_left = np.zeros(B, int)
    hours = []
    decisions = {bk.sid: [] for bk in bks}
    frozen_set = set(ev.get("frozen", ()))
    adl_hour = ev.get("H_adl")
    adl_block = set(ev.get("adl_block", ()))
    adl_retarget = ev.get("adl_retarget")
    loss_hour = ev.get("loss_hour")
    log = {"adl": [], "exchange_loss": [], "frozen_hours": 0, "skipped_decisions": []}
    src = P.h.get("p_mark_src")
    src_used = np.zeros((B, 2), np.int64)        # held perp name-hours with mark source 1, 2
    adl_closed = np.zeros((B, N), bool)
    for t in range(H):
        d, hod = divmod(t, 24)
        h = h0 + t
        if loss_hour is not None and h == loss_hour:
            keep = 1.0 - ev["loss"]
            before = np.asarray(pool, np.float64) + np.asarray(
                jnp.sum(state.cash + state.qs * jnp.asarray(P.h["s_mark"][h]) + state.W, axis=1),
                np.float64)
            pool = (pool * keep).astype(F32)
            state = state._replace(cash=(state.cash * keep).astype(F32),
                                   qs=(state.qs * keep).astype(F32),
                                   W=(state.W * keep).astype(F32),
                                   qp=(state.qp * keep).astype(F32))
            log["exchange_loss"].append({"hour": int(h), "utc": iso_hour(h + 1), "keep": keep,
                                         "nav_before": [round(float(x), 2) for x in before]})
        qs = np.asarray(state.qs, np.float64)
        qp = np.asarray(state.qp, np.float64)
        Wl = np.asarray(state.W, np.float64)
        S0 = P.h["s_mark"][h].astype(np.float64)
        M0 = P.h["p_mark"][h].astype(np.float64)
        held = (qs > 0) | (qp != 0)
        trade = np.zeros((B, N), bool)
        last_day = d == n_days - 1
        frozen = h in frozen_set
        blocked = h in adl_block
        log["frozen_hours"] += int(frozen)
        for bi, bk in enumerate(bks):
            if frozen or blocked:
                # outage: no fill, decision, top-up, transfer or sweep; ADL: no short opened and
                # no spot traded for 24 hours. A decision due now is skipped (the next scheduled
                # one applies); a working window keeps counting down.
                if (hod == 0 and d in dsets[bi]) or last_day:
                    log["skipped_decisions"].append({"book": bk.sid, "hour": int(h)})
                if win_left[bi] > 0:
                    win_left[bi] -= 1
                continue
            if last_day:
                win_left[bi] = 0
                trade[bi] = held[bi]
                us[bi] = 0.0
                up[bi] = 0.0
                continue
            forced = (adl_retarget is not None and h == adl_retarget and bk.hedged
                      and adl_closed[bi].any())
            if (hod == 0 and d in dsets[bi]) or forced:
                nav = float(np.asarray(pool)[bi]) + float(np.sum(qs[bi] * S0 + Wl[bi]))
                w = e4.weights(P, h, bk.rule, qs[bi] > 0)
                n = e4.DEPLOY * max(nav, 0.0) * w / ((1.0 + 1.0 / L) if bk.hedged else 1.0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    u = np.where((n > 0) & (S0 > 0), n / np.where(S0 > 0, S0, 1.0), 0.0)
                cur = qs[bi] * S0
                both = (qs[bi] > 0) & (n > 0)
                margin_low = (qp[bi] != 0) & (Wl[bi] < e4.MARGIN_TRIGGER * np.abs(qp[bi]) * M0 / L)
                drift = np.abs(n - cur) > e4.BAND * np.where(n > 0, n, 1.0)
                if forced:   # ADL: every name is re-targeted to its hedge (no band)
                    m = (n > 0) | held[bi]
                else:
                    m = np.where(both, drift | (margin_low & bk.hedged), (n > 0) | held[bi])
                us[bi] = np.where(m, u, qs[bi])
                up[bi] = np.where(m, -u if bk.hedged else 0.0, qp[bi])
                win_mask[bi] = m
                win_left[bi] = e4.WINDOW
                rec = {"day": d, "hour": int(h), "nav": round(nav, 2),
                       "targets": {P.cols[i]: round(float(n[i]), 2) for i in np.nonzero(n)[0]},
                       "retargeted": [P.cols[i] for i in np.nonzero(m)[0]]}
                if forced:
                    rec["adl_retarget"] = True
                decisions[bk.sid].append(rec)
            if win_left[bi] > 0:
                done_ = (np.abs(qs[bi] - us[bi]) <= e4.FILLED_TOL
                         * np.maximum(np.abs(us[bi]), 1e-12)) & (
                    np.abs(qp[bi] - up[bi]) <= e4.FILLED_TOL * np.maximum(np.abs(up[bi]), 1e-12))
                done_ |= (us[bi] == 0) & (up[bi] == 0) & ~held[bi]
                trade[bi] = win_mask[bi] & ~done_
                win_left[bi] -= 1
            s_ok, p_ok = P.h["s_ok"][h], P.h["p_ok"][h]
            comp = held[bi] & (~s_ok | (hedged[bi] & ~p_ok))
            if comp.any():
                trade[bi] |= comp
                us[bi] = np.where(comp, 0.0, us[bi])
                up[bi] = np.where(comp, 0.0, up[bi])
        state, pool, out = hour(state, pool, jnp.asarray(trade), jnp.asarray(us, F32),
                                jnp.asarray(up, F32), bool(frozen))
        k = h + 1
        if adl_hour is not None and k == adl_hour:
            qpk = np.asarray(state.qp, np.float64)
            shorts = qpk < 0
            if shorts.any():
                Mk = P.h["p_mark"][k].astype(np.float64)
                for bi, bk in enumerate(bks):
                    for i in np.nonzero(shorts[bi])[0]:
                        log["adl"].append({"book": bk.sid, "name": P.cols[i], "hour": int(k),
                                           "utc_close": iso_hour(k + 1),
                                           "units": float(qpk[bi, i]),
                                           "mark": float(Mk[i]),
                                           "notional": round(float(-qpk[bi, i] * Mk[i]), 2)})
                adl_closed |= shorts
                # closed at the hour's mark close, at which the wallet is already marked: no
                # P&L, no cost; the wallet equity stays and is released by the env's rule.
                state = state._replace(qp=jnp.where(jnp.asarray(shorts), 0.0, state.qp
                                                    ).astype(F32))
        if src is not None:
            held_p = np.asarray(state.qp) != 0
            sk = src[k]
            src_used[:, 0] += (held_p & (sk == CD.MARK_SRC["trade_close"])[None, :]).sum(1)
            src_used[:, 1] += (held_p & (sk == CD.MARK_SRC["carried"])[None, :]).sum(1)
        hours.append({kk: np.asarray(v, np.float64) for kk, v in out.items()})
    Hs = {kk: np.stack([x[kk] for x in hours], 0) for kk in e4.HOUR_OUT}
    qs = np.asarray(state.qs, np.float64)
    qp = np.asarray(state.qp, np.float64)
    cash = np.asarray(state.cash, np.float64)
    hl = h0 + H
    resid_notional = (np.abs(qs) * P.h["s_mark"][hl] + np.abs(qp) * P.h["p_mark"][hl]).sum(1)
    if np.any(cash != 0):
        raise RuntimeError("spot cash left in a sub-account at the end of the block")
    return {"block": [a, b], "n_days": n_days, "cfg": cfg, "hours": Hs, "decisions": decisions,
            "books": bks, "v0": v0, "terminal_residual_loss": e4.RESIDUAL_CHARGE * resid_notional,
            "events": ev, "log": log,
            "mark_src_used": {bk.sid: {"trade_close": int(src_used[bi, 0]),
                                       "carried": int(src_used[bi, 1])}
                              for bi, bk in enumerate(bks)}}


def daily_series(res: dict, bi: int) -> dict:
    return e4.daily_series(res, bi)


# ---------------------------------------------------------------------------------------------
# Statistics helpers used by the runner and checks/e5_stats.py
# ---------------------------------------------------------------------------------------------
def cumulative_excess(r: np.ndarray, rf: np.ndarray) -> float:
    """Compounded return over the concatenated blocks minus the compounded T-bill return."""
    return float(np.prod(1.0 + r) - np.prod(1.0 + rf))


def l_star(r: np.ndarray, rf: np.ndarray) -> float:
    """Loss fraction L at D0 that makes the cumulative excess return zero, when the loss scales
    the book's wealth by (1 - L) and the book continues (wealth is scale-free in the model up
    to costs): (1 - L) prod(1 + r) = prod(1 + rf)."""
    return float(1.0 - np.prod(1.0 + rf) / np.prod(1.0 + r))
