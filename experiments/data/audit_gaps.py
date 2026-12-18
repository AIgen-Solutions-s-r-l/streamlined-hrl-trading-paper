"""Data-quality audit of gaps in the spot and perpetual panels (autoresearch step 1, issues #1, #8).

    uv run python audit_gaps.py            # needs build.py and build_perp.py outputs
    -> gap_audit.json (committed: counts only, no prices, no returns)

Counts every gap of the kind that left the E4 perp leg at a stale mark (docs/e4-results.md,
amendment A1): missing mark-price, premium-index, trade (spot and perp) bars and missing funding
events, inside the hours where they matter (spot listing episodes, joined spot/perp segments).
No strategy is defined and no strategy return is computed. Only rows before 2026-07-01 00:00 UTC
are read (the end of the development data, docs/autoresearch.md): 2026-H2 and 2027 are never
loaded.

Scopes:
  all_dev         every column, 2018-01-01 (spot) / 2020-01 (perp archive start) to 2026-07-01
  test_blocks     2022-01-01 to 2026-07-01 (the nine walk-forward test blocks)
  test_blocks_held  test blocks, only hours where both legs are eligible as in E4/E5
                    (envs_carry p_ok with eligibility pit20; the perp leg's p_ok needs s_ok)
  BTCUSDT, ETHUSDT  test blocks, per column (the E5 trial's two names)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
OUT = HERE / "gap_audit.json"
CUTOFF = dt.datetime(2026, 7, 1, tzinfo=dt.timezone.utc)
TEST_START = dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc)
HOUR_MS = 3_600_000


def hidx(t: dt.datetime) -> int:
    return int((t - C.T0).total_seconds() // 3600)


def whole_days(mask: np.ndarray, h0: int) -> list[str]:
    """UTC days (from hour h0 on) on which mask is true for all 24 hours."""
    n = (mask.shape[0] // 24) * 24
    full = mask[:n].reshape(-1, 24).all(axis=1)
    return [(C.T0 + dt.timedelta(days=int(d))).date().isoformat()
            for d in np.nonzero(full)[0] if d * 24 >= h0]


def missing_funding_events(fr: np.ndarray, iv: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """[T] count of funding events that should have settled between two published events of the
    same joined segment but are absent from the archive, booked at the hour after the earlier
    event. Expected spacing = the interval published with the later event (the interval in force
    after a change); a gap of g hours with interval i holds round(g / i) - 1 missing events."""
    out = np.zeros(fr.shape[0], dtype=np.int64)
    ev = np.nonzero(np.isfinite(fr) & (seg >= 0))[0]
    for a, b in zip(ev[:-1], ev[1:]):
        if seg[a] != seg[b] or not np.isfinite(iv[b]) or iv[b] <= 0:
            continue
        k = int(round((b - a) / iv[b])) - 1
        if k > 0:
            out[a + 1] += k
    return out


def audit(ddir: Path) -> dict:
    sd, pd_ = ddir / "panel" / "dense", ddir / "panel" / "perp" / "dense"
    meta = json.loads((sd / "meta.json").read_text())
    pmeta = json.loads((pd_ / "meta.json").read_text())
    if pmeta["symbols"] != meta["symbols"]:
        raise SystemExit("perp panel was built from a different spot panel")
    syms = meta["symbols"]
    t_cut, t_test = hidx(CUTOFF), hidx(TEST_START)
    ld = lambda d, n: np.asarray(np.load(d / f"{n}.npy", mmap_mode="r")[:t_cut])

    s_close, s_ep = ld(sd, "h_close"), ld(sd, "h_episode").astype(np.int32)
    s_vol = ld(sd, "h_volume")
    feats = meta["features"]
    rank = np.asarray(np.load(sd / "h_features.npy", mmap_mode="r")[:t_cut, :,
                                                                     feats.index("pit_rank")])
    seg = ld(pd_, "p_segment").astype(np.int32)
    p_close, p_vol = ld(pd_, "p_close"), ld(pd_, "p_volume")
    mk_c, mk_h, mk_l = ld(pd_, "p_mark_close"), ld(pd_, "p_mark_high"), ld(pd_, "p_mark_low")
    prem = ld(pd_, "p_premium_close")
    fr, iv = ld(pd_, "p_funding_rate"), ld(pd_, "p_funding_interval")

    in_spot = s_ep >= 0
    in_seg = seg >= 0
    s_trade = np.isfinite(s_close) & (s_vol > 0)
    p_trade = np.isfinite(p_close) & (p_vol > 0)
    mk_miss = in_seg & ~np.isfinite(mk_c)
    pit = (rank >= 1) & (rank <= 20)
    miss_fund = np.stack([missing_funding_events(fr[:, j], iv[:, j], seg[:, j])
                          for j in range(len(syms))], axis=1)

    gaps = {
        "spot_bar_missing_in_spot_episode": in_spot & ~s_trade,
        "spot_bar_missing_in_joined_segment": in_seg & ~s_trade,
        "spot_bar_missing_while_perp_traded": in_seg & ~s_trade & p_trade,
        "perp_bar_missing_in_joined_segment": in_seg & ~p_trade,
        "perp_bar_missing_while_spot_traded": in_seg & ~p_trade & s_trade,
        "mark_missing_in_joined_segment": mk_miss,
        "mark_missing_perp_traded": mk_miss & p_trade,
        "mark_missing_perp_not_traded": mk_miss & ~p_trade,
        "mark_high_or_low_missing_close_present": in_seg & np.isfinite(mk_c)
        & ~(np.isfinite(mk_h) & np.isfinite(mk_l)),
        "premium_missing_in_joined_segment": in_seg & ~np.isfinite(prem),
        "premium_missing_perp_traded": in_seg & ~np.isfinite(prem) & p_trade,
    }
    held = in_seg & pit  # both legs could be eligible (pit20, joined segment)

    def block(rows: slice, cols=None, mask=None) -> dict:
        sel = (lambda a: a[rows] if cols is None else a[rows][:, cols])
        m = sel(mask) if mask is not None else None
        if m is None:
            out = {"hours_in_spot_episodes": int(sel(in_spot).sum()),
                   "hours_in_joined_segments": int(sel(in_seg).sum())}
        else:
            out = {"hours_in_scope": int(m.sum())}
        for k, g in gaps.items():
            out[k] = int((sel(g) & m).sum()) if m is not None else int(sel(g).sum())
        mf = sel(miss_fund)
        out["funding_events_published"] = int(
            ((np.isfinite(sel(fr)) & sel(in_seg)) & (m if m is not None else True)).sum())
        out["funding_events_missing"] = int((mf * (m if m is not None else 1)).sum())
        return out

    rep: dict = {
        "generated_by": "experiments/data/audit_gaps.py",
        "cutoff": CUTOFF.isoformat(),
        "note": "counts of hours (column x hour) unless stated; no prices, no returns; rows at or "
                "after 2026-07-01 00:00 UTC were not loaded",
        "spot_meta_sha256": C.sha256_file(sd / "meta.json"),
        "perp_meta_sha256": C.sha256_file(pd_ / "meta.json"),
        "definitions": {
            "spot_bar_missing": "no spot hourly kline with volume > 0 in an hour of the column's "
                                "causal listing episode",
            "perp_bar_missing": "no perp hourly kline with trades in an hour of a joined segment "
                                "(zero-trade bars count as missing, build_perp.py)",
            "mark_missing": "no mark-price kline close in an hour of a joined segment",
            "premium_missing": "no premium-index kline close in an hour of a joined segment",
            "funding_events_missing": "events implied by the published interval between two "
                                      "published events of the same joined segment but absent",
            "test_blocks_held": "hours of a joined segment in a month the spot pair is in the "
                                "point-in-time top 20 (where E4/E5 books may hold both legs)",
        },
        "scopes": {
            "all_dev": block(slice(0, t_cut)),
            "test_blocks": block(slice(t_test, t_cut)),
            "test_blocks_held": block(slice(t_test, t_cut), mask=held),
        },
        "per_symbol_test_blocks": {},
        "whole_days_test_blocks": {},
        "top_columns_mark_missing_perp_traded_test_blocks": {},
    }
    for s in ("BTCUSDT", "ETHUSDT"):
        j = syms.index(s)
        rep["per_symbol_test_blocks"][s] = block(slice(t_test, t_cut), cols=[j])
        rep["whole_days_test_blocks"][s] = {
            k: whole_days(gaps[k][:, j], t_test) for k in
            ("mark_missing_in_joined_segment", "mark_missing_perp_not_traded",
             "spot_bar_missing_in_joined_segment", "perp_bar_missing_in_joined_segment",
             "premium_missing_in_joined_segment")}
        mf = np.nonzero(miss_fund[t_test:, j])[0] + t_test
        rep["whole_days_test_blocks"][s]["funding_events_missing_at"] = [
            (C.T0 + dt.timedelta(hours=int(h))).isoformat() for h in mf]
    g = gaps["mark_missing_perp_traded"][t_test:]
    cnt = g.sum(axis=0)
    for j in np.argsort(-cnt)[:15]:
        if cnt[j]:
            rep["top_columns_mark_missing_perp_traded_test_blocks"][syms[j]] = int(cnt[j])
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    rep = audit(a.data_dir or C.data_dir())
    a.out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep["scopes"], indent=1))
    print(json.dumps(rep["per_symbol_test_blocks"], indent=1))


if __name__ == "__main__":
    main()
