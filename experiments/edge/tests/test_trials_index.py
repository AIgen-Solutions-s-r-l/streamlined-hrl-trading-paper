"""results/edge/trials.json matches the published ledgers and statistics (docs/autoresearch.md).

Reads the committed ledgers only (results already published); computes no new strategy return."""
from __future__ import annotations

import gzip
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
INDEX = ROOT / "results" / "edge" / "trials.json"
LEDGERS = {"E1": ROOT / "results" / "edge" / "e1" / "ledger.jsonl.gz",
           "E4": ROOT / "results" / "edge" / "e4" / "ledger.jsonl.gz",
           "E5": ROOT / "results" / "edge" / "e5" / "ledger.jsonl.gz"}
GRIDS = {"E1": ROOT / "experiments" / "edge" / "grid_e1.json",
         "E4": ROOT / "experiments" / "edge" / "grid_e4.json",
         "E5": ROOT / "experiments" / "edge" / "grid_e5.json"}


@pytest.fixture(scope="module")
def index():
    return json.loads(INDEX.read_text())


@pytest.fixture(scope="module")
def ledgers():
    out = {}
    for b, p in LEDGERS.items():
        rows = [json.loads(x) for x in gzip.open(p, "rt") if x.strip()]
        out[b] = [r for r in rows if r["type"] == "run"]
    return out


def sharpe(rows, sid, cell, key="net"):
    rr = sorted([r for r in rows if r["strategy"] == sid and r["cell"] == cell],
                key=lambda r: r["fold"])
    assert [r["fold"] for r in rr] == list(range(9)) and all(r["status"] == "ok" for r in rr)
    x = np.concatenate([np.array([np.nan if v is None else v for v in r["daily"][key]], float)
                        for r in rr])
    assert x.size == 1642 and np.isfinite(x).all()
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365))


def test_k_counts_every_selectable_trial(index, ledgers):
    assert index["K"] == len(index["trials"]) == 17
    assert index["K_cap"] == 24
    for b, rows in ledgers.items():
        in_ledger = {r["strategy"] for r in rows if r["kind"] == "trial"}
        in_grid = {t["id"] for t in json.loads(GRIDS[b].read_text())["trials"]}
        in_index = {t["trial"] for t in index["trials"] if t["batch"] == b}
        assert in_index == in_ledger == in_grid, b
    assert all(not d["counted_in_K"] for d in index["diagnostics_not_counted"])


def test_preregistration_commits(index, ledgers):
    for t in index["trials"]:
        rows = [r for r in ledgers[t["batch"]] if r["strategy"] == t["trial"]]
        assert {r["prereg_commit"] for r in rows} == {t["prereg_commit_in_ledger"]}
    try:
        for c in {t["prereg_commit_on_v2"] for t in index["trials"]}:
            subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", c, "HEAD"],
                           check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:  # shallow clone or no git
        pytest.skip(f"git history unavailable: {e}")


def test_sharpe_ratios_match_the_ledgers(index, ledgers):
    for t in index["trials"]:
        rows = ledgers[t["batch"]]
        key = t.get("ledger_series", "net")
        assert round(sharpe(rows, t["trial"], "base", key), 2) == pytest.approx(
            t["net_sharpe"]), t
        assert round(sharpe(rows, t["trial"], "cost_x2", key), 2) == pytest.approx(
            t["net_sharpe_cost_x2"]), t
        if "net_sharpe_vs_zero" in t:
            assert round(sharpe(rows, t["trial"], "base"), 2) == pytest.approx(
                t["net_sharpe_vs_zero"]), t


def test_decisions_follow_the_rules(index):
    for t in index["trials"]:
        if t["batch"] == "E5":   # docs/protocol-real-e5.md section 8: PBO replaced by 3a, 3b
            sr_star = index["thresholds"]["E5"]["sr_star"]
            b = t["pbo_replacement"]
            stat = (t["net_sharpe"] >= sr_star and t["dsr_k17"] >= 0.95
                    and b["positive_blocks"] >= 7 and b["min_leave_one_block_out_sr"] >= 1.5
                    and t["net_sharpe_cost_x2"] >= 1.0 and t["liquidations_base"] == 0)
            full = stat and t["mean_excess_per_year"] >= 0.02 and not t["fragile_cells"]
            assert t["decision"] == ("passes" if full else
                                     "passes, not full rule" if stat else "fails"), t
            continue
        sr_star = index["thresholds"][t["batch"]]["sr_star"]
        k = index["thresholds"][t["batch"]]["K"]
        promising = (t["net_sharpe"] >= sr_star and t[f"dsr_k{k}"] >= 0.95
                     and t["pbo_batch"] < 0.2 and t["net_sharpe_cost_x2"] >= 1.0
                     and t.get("liquidations_base", 0) == 0)
        assert t["decision"] == ("promising" if promising else "not promising"), t
