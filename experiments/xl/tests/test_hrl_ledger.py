"""Ledger wiring and budget counter of the HRL search (docs/hrl-search.md, section 6), the
operator's command line, and the exploration guard of run_mandate.py (section 5.1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from xl import campaign as C
from xl import confirm as CF
from xl import ledger as LG
from xl.config import CONFIRM_SPLIT

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hrl_ledger  # noqa: E402

KW = dict(config={"exp": "mandate"}, seeds=[0, 1], data={"streams": ["rl_train"]}, commit="abc")


def test_reservation_lifecycle_and_rows(tmp_path):
    p = tmp_path / "ledger.jsonl"
    r = LG.reserve("c1", "mandate-sim-1", 100.0, path=p, gpus=5, usd_per_gpu_hour=0.89, **KW)
    assert r["status"] == "running" and r["reserve_usd"] == 200.0 and r["gpu_hours"] is None
    assert r["pod_timeout_min"] == int(200.0 / (5 * 0.89) * 60)
    assert r["max_minutes"] == r["pod_timeout_min"] - LG.WATCHDOG_MIN
    b = LG.budget(LG.read(p))
    assert b["reserved_usd"] == 200.0 and b["billed_usd"] == 0.0 and b["open_reservations"] == ["c1"]
    with pytest.raises(PermissionError):  # one open reservation per run id
        LG.reserve("c1", "mandate-sim-1", 1.0, path=p, **KW)
    with pytest.raises(ValueError):  # billed numbers are required
        LG.close(r["row_id"], "ok", gpu_hours=None, usd=3.0, outcome={}, path=p)
    with pytest.raises(ValueError):  # no outcome needs a reason
        LG.close(r["row_id"], "failed", gpu_hours=1.0, usd=0.9, outcome=None, path=p)
    c = LG.close(r["row_id"], "failed", gpu_hours=6.5, usd=5.79, outcome=None, path=p,
                 reason="pod timed out")
    assert c["closes"] == r["row_id"] and c["run_id"] == "c1" and c["seeds"] == [0, 1]
    with pytest.raises(PermissionError):  # closed once
        LG.close(r["row_id"], "ok", gpu_hours=1.0, usd=1.0, outcome={}, path=p)
    b = LG.budget(LG.read(p))
    assert b["reserved_usd"] == 0 and b["billed_usd"] == pytest.approx(5.79)
    a = LG.reserve("c2", "mandate-sim-1", 10.0, path=p, **KW)
    LG.close(a["row_id"], "abandoned", gpu_hours=0.5, usd=0.45, outcome=None, path=p,
             reason="stopped by the operator")
    rows = LG.read(p)
    assert [x["status"] for x in rows] == ["running", "failed", "running", "abandoned"]
    for x in rows:
        LG.validate(x)


def test_admission_against_the_cap(tmp_path):
    p = tmp_path / "ledger.jsonl"
    LG.enter_billed("xl0", "xl", "ok", gpu_hours=300.0, usd=600.0, outcome={"rates": "x"}, path=p, **KW)
    r = LG.reserve("big", "c", 100.0, path=p, **KW)  # 600 + 200 <= 1000
    with pytest.raises(LG.BudgetExceeded):  # 600 billed + 200 reserved + 2 x 101 > 1000
        LG.reserve("next", "c", 101.0, path=p, **KW)
    n = len(LG.read(p))
    with pytest.raises(LG.BudgetExceeded):
        LG.reserve("next", "c", 101.0, path=p, **KW)
    assert len(LG.read(p)) == n  # a refused admission writes nothing
    LG.reserve("fits", "c", 100.0, path=p, **KW)  # exactly at the cap
    LG.close(r["row_id"], "ok", gpu_hours=20.0, usd=17.8, outcome={"d": 0}, path=p)
    b = LG.budget(LG.read(p))
    assert b["billed_usd"] == pytest.approx(617.8) and b["reserved_usd"] == 200.0
    assert b["free_usd"] == pytest.approx(1000 - 617.8 - 200)
    # a correction from the provider's billing moves the billed spend
    LG.correct(r["row_id"], 2.2, "provider invoice", commit="abc", path=p)
    assert LG.budget(LG.read(p))["billed_usd"] == pytest.approx(620.0)
    # a confirmation result without usd is priced from its billed gpu_hours (and reported)
    LG.append(dict(kind="confirmation_result", run_id="confirm-01-x", commit="abc", config={},
                   seeds=[], data={}, gpu_hours=10.0, outcome={}, status="fail", opens="x"), p)
    b = LG.budget(LG.read(p))
    assert b["billed_usd"] == pytest.approx(620.0 + 8.9) and b["rows_priced_at_planning_rate"] == 1


def test_billed_from_the_launchers_spend_file(tmp_path):
    f = tmp_path / "spend.jsonl"
    rows = [dict(run="c1", pod="a", gpus=5, usd_per_hour=4.45, hours=0.1, usd=0.445, gpu_hours=0.5,
                 status="rejected: CUDA does not initialize"),
            dict(run="c1", pod="b", gpus=5, usd_per_hour=4.45, hours=2.0, usd=8.9, gpu_hours=10.0,
                 status="exit 0"),
            dict(run="other", pod="c", gpus=1, usd_per_hour=0.89, hours=1.0, usd=0.89, gpu_hours=1.0,
                 status="exit 0")]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    b = LG.billed_from_spend(LG.spend_rows(f, "c1"))
    assert b["gpu_hours"] == pytest.approx(10.5) and b["usd"] == pytest.approx(9.345)
    assert b["status"] == "ok" and len(b["pods"]) == 2  # the rejected pod is billed too
    f2 = tmp_path / "spend2.jsonl"
    f2.write_text(json.dumps(dict(rows[1], status="timeout")) + "\n")
    assert LG.billed_from_spend(LG.spend_rows(f2))["status"] == "failed"


def test_operator_command_line(tmp_path, capsys):
    p = tmp_path / "ledger.jsonl"
    assert hrl_ledger.main(["--ledger", str(p), "reserve", "--run-id", "c1", "--cycle", "m1",
                            "--estimate-usd", "10", "--gpus", "5", "--seeds", "0", "1",
                            "--commit", "abc"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reserve_usd"] == 20.0 and out["max_minutes"] == int(20 / (5 * 0.89) * 60) - 20
    spend = tmp_path / "spend.jsonl"
    spend.write_text(json.dumps(dict(run="c1", pod="b", gpus=5, hours=1.0, usd=4.45, gpu_hours=5.0,
                                     status="exit 0")) + "\n")
    summ = tmp_path / "summary.json"
    summ.write_text(json.dumps({"mean_d": 0.1}))
    assert hrl_ledger.main(["--ledger", str(p), "close", "--reservation", out["row_id"],
                            "--spend-file", str(spend), "--outcome", str(summ)]) == 0
    closed = json.loads(capsys.readouterr().out)
    assert closed["status"] == "ok" and closed["usd"] == pytest.approx(4.45)
    rows = LG.read(p)
    assert rows[-1]["outcome"] == {"mean_d": 0.1} and rows[-1]["pods"][0]["pod"] == "b"
    assert hrl_ledger.main(["--ledger", str(p), "enter-billed", "--run-id", "xl0-pilot", "--cycle",
                            "xl", "--spend-file", str(spend), "--run", "c1", "--status", "ok",
                            "--reason", "billed before the ledger", "--commit", "abc"]) == 0
    capsys.readouterr()
    assert hrl_ledger.main(["--ledger", str(p), "status"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["billed_usd"] == pytest.approx(8.9) and st["open_reservations"] == []


def test_exploration_guard_refuses_the_reserved_stream_and_seeds(tmp_path):
    with pytest.raises(PermissionError):
        CF.check_exploration([CF.CONFIRM_SEED_LO], [])
    with pytest.raises(PermissionError):
        CF.check_exploration([0], [C.DataSet("x", CONFIRM_SPLIT, 1, "base", 4, 4)])
    a = CF.open_confirmation("cand", "sim", list(range(CF.CONFIRM_SEED_LO, CF.CONFIRM_SEED_LO + 20)),
                             {}, spend_alpha=True, ledger=tmp_path / "l.jsonl", commit="test")
    with pytest.raises(PermissionError):  # even an authorised set is not exploration
        CF.check_exploration([0], [C.DataSet("x", "eval", 1, "base", 4, 4, auth=a)])
    CF.check_exploration([0, 999_999], [C.DataSet("x", "eval", 0, "base", 4, 4)])
    import run_mandate as RM
    with pytest.raises(PermissionError):
        RM.main(["--scale", "smoke", "--out", str(tmp_path / "o"), "--seeds", str(CF.CONFIRM_SEED_LO),
                 "--stage", "merge"])
    names = {ds.split for ds in RM.data_sets(RM.SCALES["full"], [0, 1, 2, 3, 4], 3).values()}
    assert CONFIRM_SPLIT not in names
