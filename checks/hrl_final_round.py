#!/usr/bin/env python
"""What each level of H and F sees in cycles mandate-sim-08 and mandate-sim-09, and how often an upper
level's decision has nothing left to decide (docs/decisions/XL.md, 2026-12-22, final round).

    cd experiments/xl && uv run python ../../checks/hrl_final_round.py --xl1 <XL-1 run> \
        > ../../checks/hrl_final_round.out

1. Inputs, from the observation builders themselves (`xl.marms`): the named parts of each network's
   input and their sizes; every part of H that is not H's own decision must be a part of F.
2. H's upper levels: PPO's policy mask of an hourly-or-slower decision is on while a directive's window
   is open. Share of those decisions in which no asset had anything left to allot (the parent's
   remainder for the top level, the allotment for a level below), so the action could change nothing;
   and the share in which less than 0.1 % of the directive's arrival notional was left. Untrained H
   with the matched-pace offsets, stochastic, 32 episodes of `pace_check`, seeds 804-807.

Untrained policies only: nothing is trained and no H-against-F outcome is computed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XL = ROOT / "experiments" / "xl"
sys.path.insert(0, str(XL))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import run_mandate as R  # noqa: E402
from xl import marms as MA  # noqa: E402
from xl import mtask as T  # noqa: E402
from xl import pace as PC  # noqa: E402

E_TOTAL = 32


def blank(n: int, m: int):
    """An hour and a slice of zeros, for the parts' names and sizes."""
    z, one = jnp.zeros(n), jnp.float32(1.0)
    mh = T.MHour(h=jnp.int32(1), fresh=jnp.bool_(False), hours_left=jnp.int32(1), is_dl=jnp.bool_(False),
                 active=z > 0, q=z + 1, B=z + 1, rem=z, v_ref=one, pos=z, px=z + 1, mid=z + 1, value=one,
                 weights=z, cash_w=one, half_spread=z, close=z + 1, volume=z + 1, sigma=z, ret=z,
                 mkt=jnp.zeros((n, m)))
    return mh, T.MSlice(j=jnp.int32(0), hour=mh, rem=z, qty_h=z, rem_h=z, pos=z, px=z + 1, mid=z + 1,
                        value=one, sub_ret=z, volume=z + 1, half_spread=z)


def inputs(cfg, n: int) -> None:
    mh, ms = blank(n, MA.mkt_dim(cfg))
    size = lambda parts: ", ".join(f"{k} {'x'.join(map(str, v.shape))}" for k, v in parts)  # noqa: E731
    nl = len(cfg.h.cadences)
    H = {f"up{i} (every {c} h, all assets)": MA.upper_parts(mh, 168, None if i == 0 else jnp.zeros(n))
         for i, c in enumerate(cfg.h.cadences)}
    H["lo (every slice, per asset)"] = MA.lower_parts(ms, 12)
    F = {"f, step part (every slice, per asset)": MA.f_step_parts(ms, 12),
         "f, hourly part (held through the hour, all assets)": MA.f_hourly_parts(mh, 168)}
    for k, v in (H | F).items():
        print(f"  {'H' if k in H else 'F'} {k}: {size(v)}")
    fs, fh = ({k for k, _ in v} for v in F.values())
    lost = [k for lv, v in H.items() for k, _ in v
            if k not in MA.H_DECISIONS and k not in (fs if lv.startswith("lo") else fh)]
    own = sorted({k for v in H.values() for k, _ in v} & set(MA.H_DECISIONS))
    print(f"  parts of H that F lacks, H's own decisions {own} left out: {lost or 'none'}")
    if lost:
        raise SystemExit("F sees less than H")
    _, _, info = MA.make_arms(cfg, n)
    print(f"  parameters: H {info['h_params']}, F {info['f_params']} (hidden {info['f_hidden']}, "
          f"{100 * (info['ratio'] - 1):+.2f} %); {nl + 1} levels against 1")


def empty_decisions(cfg, rc, pe, be, norm, eref) -> None:
    need = R.need_of(cfg)
    ep = PC.episodes(rc, pe, "pace_check", E_TOTAL, norm if need.feats else None, None, need, eref)
    keys = jax.random.split(jax.random.PRNGKey(17), E_TOTAL)
    h = MA.make_arms(cfg, be.n)[0]
    S = len(PC.CHECK_SEEDS)
    ps = PC.stack(PC.init_params(h, PC.CHECK_SEEDS, MA.pace_offsets(cfg, be.n)))
    n = be.n
    names = [k for k, _ in MA.upper_parts(blank(n, MA.mkt_dim(cfg))[0], 168)]
    j_rem, j_size = names.index("rem_frac"), names.index("size")

    def one(p, e, k):
        out, up, _ = T.run_episode(h.policy(p, rc.horizon, be.L, False), e, k, be, pe,
                                   MA.market_inputs(e, cfg))
        st, res = out.steps, []
        for i, c in enumerate(cfg.h.cadences):
            o = up[i][0]
            left = o[:, -n:] if i else o[:, j_rem * n:(j_rem + 1) * n]  # share of |q| still to allot
            w = o[:, j_size * n:(j_size + 1) * n]  # |q| B / V_ref, x 10
            on = (st.active_h & ~st.is_dl)[::c]
            res.append((on, jnp.all(left <= 0, 1)[::c], ((left * w).sum(1) / jnp.maximum(w.sum(1), 1e-12))[::c]))
        return res
    sp = lambda a: a.reshape((S, E_TOTAL // S) + a.shape[1:])  # noqa: E731
    res = jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, 0, 0))))(
        ps, jax.tree_util.tree_map(sp, ep), sp(keys))
    for i, c in enumerate(cfg.h.cadences):
        on, empty, left = (np.asarray(x).reshape(-1) for x in res[i])
        k = int(on.sum())
        print(f"  up{i} (every {c} h): {k} decisions with the policy mask on; nothing left to allot in "
              f"{100 * (on & empty).sum() / k:.2f} %; less than 0.1 % of the notional in "
              f"{100 * (on & (left < 1e-3)).sum() / k:.2f} %")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--xl1", type=Path, required=True, help="XL-1 run directory (ELTRA encoder)")
    eref, sha = R.load_eltra_dep(ap.parse_args().xl1)
    sc = R.SCALES["full"]
    rc, pe, be = R.setup(sc)
    norm = R.fit_normalizer(sc, rc, pe)
    print(__doc__.split("\n\n")[0])
    for name in ("mandate-sim-05", "mandate-sim-08", "mandate-sim-09"):
        cfg = R.arms_cfg(sc, XL / "configs" / f"{name}.json")
        MA.check_pace_encoder(cfg, be.n, sha)
        ref = " (the round's reference, for comparison)" if name.endswith("05") else ""
        print(f"\n[{name}]{ref} arms_config_sha {R.cfg_sha(cfg)}")
        inputs(cfg, be.n)
        empty_decisions(cfg, rc, pe, be, norm, eref if cfg.shared.inputs == "eltra" else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
