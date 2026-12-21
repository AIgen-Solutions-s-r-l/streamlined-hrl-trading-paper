"""Tests of tools/runpod_job.py that need no pod and no provider key: the reservation checks, the
single-use claim, the self-removal deadline in the pod's start command, and the ledger module loaded by path.
Run: python3 -m pytest tools/test_runpod_job.py   (or python3 tools/test_runpod_job.py)"""
import json, os, subprocess, sys, tempfile, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runpod_job as J

ROW = {"row_id": "r-abc", "run_id": "mandate-x", "gpus": 3, "usd_per_gpu_hour": 0.89, "max_minutes": 120, "reserve_usd": 10.0}


def test_reservation_accepted():
    assert J.reservation_problems(ROW, '{"row_id": "r-abc"}\n', "mandate-x", 3, 120) == []


def test_reservation_refusals():
    assert any("does not contain" in p for p in J.reservation_problems(ROW, "", "mandate-x", 3, 120))
    assert any("--name" in p for p in J.reservation_problems(ROW, "r-abc", "other", 3, 120))
    assert any("--gpu-count" in p for p in J.reservation_problems(ROW, "r-abc", "mandate-x", 5, 120))
    assert any("--max-minutes" in p for p in J.reservation_problems(ROW, "r-abc", "mandate-x", 3, 121))
    assert len(J.reservation_problems(ROW, "", "other", 1, 999)) == 4


def test_price():
    assert J.price_ok({"costPerHr": 2.67}, ROW)
    assert not J.price_ok({"costPerHr": 2.68}, ROW)


def test_claim_is_single_use():
    with tempfile.TemporaryDirectory() as d:
        f = J.claim(os.path.join(d, "claims"), "r-abc", {"run": "mandate-x"})
        assert json.load(open(f)) == {"run": "mandate-x"}
        try:
            J.claim(os.path.join(d, "claims"), "r-abc", {"run": "again"})
        except SystemExit as e:
            assert "already started a launch" in str(e)
        else:
            raise AssertionError("a second claim of the same reservation was accepted")
        assert json.load(open(f)) == {"run": "mandate-x"}  # the first claim is untouched
        J.claim(os.path.join(d, "claims"), "r-other", {})  # another reservation is independent


def test_deploy_arms_the_deadline_in_the_start_command():
    seen = {}

    def fake_gql(query, variables=None):
        seen.update(variables["i"]); return {"podFindAndDeployOnDemand": {"id": "p1", "costPerHr": 0.89}}
    a = types.SimpleNamespace(name="t", gpu_count=1, gpu_type=["X"], disk_gb=10, max_minutes=90, terminate_margin=20, deploy_minutes=1)
    old, J.R.gql = J.R.gql, fake_gql
    try:
        pod = J.deploy(a, "ssh-ed25519 AAAA")
    finally:
        J.R.gql = old
    cmd = seen["dockerArgs"]
    assert "sleep 6600;" in cmd and "runpodctl remove pod $RUNPOD_POD_ID" in cmd and cmd.rstrip("'").endswith("exec /start.sh")
    assert "terminateAfter" not in seen  # accepted by the provider but not enforced (2026-12-21)
    assert pod["self_removal_s"] == 6600 and pod["gpus"] == 1


def test_ledger_module_loads_by_path():
    clone = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = J.load_ledger(clone)
    assert callable(m.check_launch) and m.pod_minutes(10.0, 3, 0.89)["max_minutes"] == int(10.0 / (3 * 0.89) * 60) - 70


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
