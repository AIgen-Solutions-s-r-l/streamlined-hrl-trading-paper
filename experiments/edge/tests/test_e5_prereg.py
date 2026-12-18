"""E5 preregistration: the grid is E4's C1 unchanged, the threshold is E1's formula at K = 17, and
the corrected data layer equals E4's mark diagnostic for the trial's names. No return is computed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "checks"))

import e1_stats as S  # noqa: E402

G4 = json.loads((HERE / "grid_e4.json").read_text())
G5 = json.loads((HERE / "grid_e5.json").read_text())


def test_one_trial_identical_to_e4_c1():
    assert [t["id"] for t in G5["trials"]] == ["D1"]
    c1 = next(t for t in G4["trials"] if t["id"] == "C1")
    assert G5["trials"][0]["rule"] == c1["rule"]
    assert G5["execution"] == G4["execution"]
    assert G5["portfolio"] == G4["portfolio"]
    assert G5["cumulative_trials"]["K"] == 17 == G4["cumulative_trials"]["K"] + 1
    assert G5["cumulative_trials"]["K_cap"] == 24


def test_threshold_at_k17():
    assert round(S.threshold(17, 1642)[0], 4) == G5["statistics"]["threshold_value"] == 2.8006
    assert "2.8006" in G5["decision_rule"]["statistical_pass_if_all"][0]


def test_every_stress_states_when_it_is_fragile():
    ids = [c["id"] for c in G5["stress"]]
    assert ids[:2] == ["base", "cost_x2"]
    for need in ("usdt_depeg_recover", "usdt_depeg_loss", "outage", "adl", "exchange_loss",
                 "funding_2022"):
        cell = next(c for c in G5["stress"] if c["id"] == need)
        assert cell["fragile_if"]


def test_index_lists_e5_once_at_k17():
    """Before the run the index listed D1 as preregistered, not run; after it, D1 is trial 17."""
    idx = json.loads((ROOT / "results" / "edge" / "trials.json").read_text())
    assert "preregistered_not_run" not in idx
    e5 = [t for t in idx["trials"] if t["batch"] == "E5"]
    assert [t["trial"] for t in e5] == ["D1"] and idx["K"] == 17
    assert e5[0]["prereg_commit_on_v2"] == "b89bc9f"


@pytest.fixture(scope="module")
def panels():
    import e4
    from envs_carry import data as CD

    try:
        diag, _ = e4.load_panel(mark_fill=True)
    except (FileNotFoundError, OSError):
        pytest.skip("panel not built")
    new, meta = CD.load_host(assets="pit20_union", eligibility="pit20", pit_k=20,
                             mark_rule="trade_fill", end_hour=e4.hour_index(e4.CUTOFF))
    return diag, new, meta


def test_e5_loader_equals_the_e4_mark_diagnostic_for_btc_and_eth(panels):
    diag, new, meta = panels
    cols = [meta["columns"].index(s) for s in ("BTCUSDT", "ETHUSDT")]
    for k in ("p_mark", "p_mark_high", "p_mark_low", "p_ok", "s_ok", "s_mark", "p_vwap",
              "s_vwap", "p_funding"):
        np.testing.assert_array_equal(new[k][:, cols], diag[k][:, cols], err_msg=k)
    # elsewhere only one contract differs, and only in p_ok (marks known earlier in its segment)
    differ = {meta["columns"][j] for j in np.nonzero((new["p_ok"] != diag["p_ok"]).any(0))[0]}
    assert len(differ) <= 1
    for k in ("p_mark", "p_mark_high", "p_mark_low"):
        np.testing.assert_array_equal(new[k], diag[k], err_msg=k)
