#!/usr/bin/env python
"""Rule baselines (v1 rules + cash) on the VALIDATION split of a phase-A pilot.

Phase A of run_campaign.py evaluates only the learned arms on validation; the rules are evaluated
on test only (phase B). The power analysis of protocol Sec. 10 needs H5 (hrl2 vs buy_and_hold)
and the learning check of Sec. 11 needs `cash`, on validation. This script evaluates every rule on
exactly the validation episodes phase A used (same key `split_key(root, "validation")`, same
scenario layout, so the paths are those the learned arms saw) and the random rule with the
per-seed key of phase B. The test split is not touched.

    cd experiments/m1
    uv run python tools/pilot_val_baselines.py ../../results/m1/pilot-val-2026-12-17

Writes <run>/baselines_val.json: {rule: {seed: run_summary + net_return_by_scenario}}.
CPU, about 2 minutes.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import numpy as np  # noqa: E402

import run_campaign as RC  # noqa: E402
from m1 import baselines as BL, market as M  # noqa: E402
from m1.config import SCENARIOS  # noqa: E402
from m1.metrics import episode_metrics, run_summary  # noqa: E402


def main(run: Path) -> None:
    sc, setup = RC.build("full", {})
    root = jax.random.PRNGKey(RC.CAMPAIGN_SEED)
    val_key = M.split_key(root, "validation")
    val_ids = RC.layout(sc.val_paths_per_scenario)
    eltra = {}
    for p in sorted((run / "raw").glob("eltra_shard*.pkl")):
        with open(p, "rb") as f:
            e = pickle.load(f)
        for i, s in enumerate(e["seeds"]):
            eltra[s] = RC.take(e["norms"], i)
    out: dict = {}
    for rule in BL.BASELINES:
        ev = jax.jit(BL.make_eval(rule, setup))
        out[rule] = {}
        for s in sorted(eltra):
            pk = RC.seed_keys(root, s)["baseline_policy"]
            hi, _ = ev(val_key, val_ids, eltra[s], pk)
            em = episode_metrics(hi, sc.env.initial_capital)
            ids = np.asarray(val_ids)
            out[rule][s] = dict(**run_summary(em), net_return_by_scenario={
                scn.name: float(em["net_return"][ids == k].mean())
                for k, scn in enumerate(SCENARIOS)})
        print(rule, {s: round(v["net_return"] * 100, 4) for s, v in out[rule].items()}, flush=True)
    (run / "baselines_val.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
