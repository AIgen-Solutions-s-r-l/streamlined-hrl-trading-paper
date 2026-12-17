"""Load the spot panel (build.py) and the perpetual panel (build_perp.py) for the carry environment.

Host-side preparation (numpy) happens once here; env.py only gathers rows by index from the
device arrays. Every array is causal: spot listing episodes and joined spot/perp segments come
from causal ids (features.episodes_from_presence), as-of values never cross them.

Prices of the perpetual are per unit of the spot token (contract price / multiplier), so a hedge
of q spot units is a perp position of -q.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np

from envs_real.data import (FORBIDDEN_SEGMENTS, HALF_SPREAD_BPS_MAJOR, HALF_SPREAD_BPS_OTHER,
                            MAJORS, data_dir, episode_starts, exit_flags, ffill_within)

__all__ = ["CarryData", "FORBIDDEN_SEGMENTS", "load_host", "to_device", "pair_starts",
           "episode_starts"]


class CarryData(NamedTuple):
    """Device arrays. T hours, N assets (spot columns), F features (spot + perp)."""
    feat: object        # [T, N, F] float32, spot features then perp features; NaN if unknown
    s_mark: object      # [T, N] spot close, last in the listing episode up to h; 0 outside
    s_vwap: object      # [T, N] spot hourly VWAP (quote volume / volume); NaN if no trade
    s_qv: object        # [T, N] spot hourly quote volume (USDT), 0 if missing
    s_exit: object      # [T, N] bool: first hour after a spot listing episode ended
    s_ok: object        # [T, N] bool: spot may be held after the decision at the close of h
    s_adv: object       # [T, N] as-of spot adv_30d (USDT/day), 0 if unknown
    sigma: object       # [T, N] as-of spot sigma_1d_30d (daily), NaN if unknown
    p_mark: object      # [T, N] perp mark close (per spot unit), last in the segment; 0 outside
    p_mark_high: object  # [T, N] mark high of hour h (NaN -> p_mark)
    p_mark_low: object  # [T, N] mark low of hour h (NaN -> p_mark)
    p_vwap: object      # [T, N] perp hourly VWAP per spot unit; NaN if no trade
    p_qv: object        # [T, N] perp hourly quote volume (USDT), 0 if missing
    p_adv: object       # [T, N] as-of perp_adv_30d, 0 if unknown
    p_funding: object   # [T, N] rate settled at the close of hour h, 0 if no event
    p_exit: object      # [T, N] bool: first hour after a joined segment ended
    p_ok: object        # [T, N] bool: perp leg may be held after the decision at the close of h
    known: object       # [T, N] bool: asset known at h (observations hide the others)
    half_spread: object  # [N] float32 fraction of notional (spot and perp, assumed)


def select_columns(meta: dict, pmeta: dict, assets: str | Sequence[str]) -> list[str]:
    matched = sorted({g["spot"] for g in pmeta["segments"]}, key=meta["symbols"].index)
    if isinstance(assets, str):
        if assets == "matched":
            pool = matched
        elif assets == "top60":
            pool = [s for s in meta["top60"] if s in matched]
        elif assets == "pit20_union":
            pool = [s for s in meta["pit_top20_union"] if s in matched]
        else:
            raise ValueError(assets)
    else:
        pool = list(assets)
    if len(set(pool)) != len(pool):
        raise ValueError("duplicate symbols")
    unknown = set(pool) - set(meta["symbols"])
    if unknown:
        raise ValueError(f"not in panel: {sorted(unknown)}")
    return pool


def load_host(ddir: Path | None = None, assets: str | Sequence[str] = "matched",
              n_assets: int | None = None, eligibility: str = "listed",
              pit_k: int = 20) -> tuple[dict, dict]:
    """Numpy arrays for the chosen spot columns and meta.

    `assets="matched"` (default): every spot pair of the panel with at least one joined perpetual
    segment, chosen by contract identity only (no returns). `eligibility="listed"`: spot tradable
    inside its listing episode with known ADV, volatility and price; `"pit20"` also requires the
    monthly point-in-time top `pit_k` (as envs_real). The perp leg additionally needs a joined
    segment with a known mark and perp ADV.
    """
    root = ddir or data_dir()
    sd, pd_ = root / "panel" / "dense", root / "panel" / "perp" / "dense"
    meta = json.loads((sd / "meta.json").read_text())
    pmeta = json.loads((pd_ / "meta.json").read_text())
    if pmeta["symbols"] != meta["symbols"]:
        raise ValueError("perp panel was built from a different spot panel")
    syms = select_columns(meta, pmeta, assets)
    syms = syms[:n_assets] if n_assets else syms
    cols = np.array([meta["symbols"].index(s) for s in syms])
    ld = lambda d, n: np.asarray(np.load(d / f"{n}.npy", mmap_mode="r")[:, cols])
    names, pnames = meta["features"], pmeta["features"]
    sfeat = ld(sd, "h_features").astype(np.float32)
    pfeat = ld(pd_, "p_features").astype(np.float32)
    ep = ld(sd, "h_episode").astype(np.int32)
    seg = ld(pd_, "p_segment").astype(np.int32)
    close = ld(sd, "h_close").astype(np.float64)
    vol, qv = ld(sd, "h_volume"), ld(sd, "h_quote_volume")
    adv = ffill_within(sfeat[:, :, names.index("adv_30d")], ep)
    sigma = ffill_within(sfeat[:, :, names.index("sigma_1d_30d")], ep)
    s_mark = ffill_within(close, ep)
    s_ok = (ep >= 0) & np.isfinite(adv) & np.isfinite(sigma) & np.isfinite(s_mark)
    seen = ep >= 0
    if eligibility == "pit20":
        rank = sfeat[:, :, names.index("pit_rank")]
        s_ok &= (rank >= 1) & (rank <= pit_k)
        seen = rank >= 1
    elif eligibility != "listed":
        raise ValueError(eligibility)
    p_mark = ffill_within(ld(pd_, "p_mark_close").astype(np.float64), seg)
    mh, ml = ld(pd_, "p_mark_high"), ld(pd_, "p_mark_low")
    p_adv = ffill_within(pfeat[:, :, pnames.index("perp_adv_30d")], seg)
    pvol, pqv = ld(pd_, "p_volume"), ld(pd_, "p_quote_volume")
    p_ok = (seg >= 0) & s_ok & np.isfinite(p_mark) & np.isfinite(p_adv)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_vwap = np.where(vol > 0, qv / vol, np.nan)
        p_vwap = np.where(pvol > 0, pqv / pvol, np.nan)
    pm0 = np.nan_to_num(p_mark, nan=0.0)
    host = {
        "feat": np.concatenate([sfeat, pfeat], axis=2),
        "s_mark": np.nan_to_num(s_mark, nan=0.0).astype(np.float32),
        "s_vwap": s_vwap.astype(np.float32),
        "s_qv": np.nan_to_num(qv, nan=0.0).astype(np.float32),
        "s_exit": exit_flags(ep),
        "s_ok": s_ok,
        "s_adv": np.nan_to_num(adv, nan=0.0).astype(np.float32),
        "sigma": sigma.astype(np.float32),
        "p_mark": pm0.astype(np.float32),
        "p_mark_high": np.where(np.isfinite(mh) & (seg >= 0), mh, pm0).astype(np.float32),
        "p_mark_low": np.where(np.isfinite(ml) & (seg >= 0), ml, pm0).astype(np.float32),
        "p_vwap": np.where(seg >= 0, p_vwap, np.nan).astype(np.float32),
        "p_qv": np.where(seg >= 0, np.nan_to_num(pqv, nan=0.0), 0.0).astype(np.float32),
        "p_adv": np.nan_to_num(p_adv, nan=0.0).astype(np.float32),
        "p_funding": np.where(seg >= 0, np.nan_to_num(ld(pd_, "p_funding_rate"), nan=0.0),
                              0.0).astype(np.float32),
        "p_exit": exit_flags(seg),
        "p_ok": p_ok,
        "known": np.maximum.accumulate(seen, axis=0),
        "half_spread": np.array([(HALF_SPREAD_BPS_MAJOR if s in MAJORS else HALF_SPREAD_BPS_OTHER)
                                 * 1e-4 for s in syms], dtype=np.float32),
    }
    meta = dict(meta, columns=syms, eligibility=eligibility, pit_k=pit_k,
                features=list(names) + list(pnames), perp_segments=pmeta["segments"])
    return host, meta


def to_device(host: dict) -> CarryData:
    import jax

    return CarryData(**{k: jax.device_put(host[k]) for k in CarryData._fields})


def pair_starts(host: dict, n_hours: int, episode_hours: int, lookback: int, segment: str,
                fold: int | None = None, require: str = "perp") -> np.ndarray:
    """[K, 2] int32 (asset, start hour): the episode lies in the split segment (envs_real rule)
    and, with require="perp", the perp leg is eligible at the first decision (with "spot", the
    spot leg). Admission uses information at the first decision only (no survivorship filter)."""
    hs = episode_starts(n_hours, episode_hours, lookback, segment, fold)
    ok = host["p_ok"] if require == "perp" else host["s_ok"]
    a_idx, h_idx = np.nonzero(ok[hs].T)
    return np.stack([a_idx, hs[h_idx]], 1).astype(np.int32)
