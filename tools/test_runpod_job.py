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


def test_deploy_records_the_placement_and_pins_a_data_centre():
    seen = []

    def fake_gql(query, variables=None):
        seen.append(variables["i"])
        if variables["i"].get("dataCenterId") == "FULL":
            raise RuntimeError("There are no longer any instances available with the requested specifications")
        return {"podFindAndDeployOnDemand": {"id": "p1", "costPerHr": 0.89, "machineId": "m1",
                                             "machine": {"dataCenterId": "DC-1", "location": "IE"}}}
    a = types.SimpleNamespace(name="t", gpu_count=1, gpu_type=["X"], disk_gb=10, max_minutes=90, terminate_margin=20, deploy_minutes=1)
    old, J.R.gql = J.R.gql, fake_gql
    try:
        pod = J.deploy(a, "ssh-ed25519 AAAA", "DC-1")
        none = J.deploy(a, "ssh-ed25519 AAAA", "FULL")   # a pinned data centre without capacity: no wait, None
        free = J.deploy(a, "ssh-ed25519 AAAA")
    finally:
        J.R.gql = old
    assert seen[0]["dataCenterId"] == "DC-1" and "dataCenterId" not in seen[-1]
    assert (pod["machineId"], pod["data_center"], pod["location"]) == ("m1", "DC-1", "IE") and "machine" not in pod
    assert none is None and free["id"] == "p1"


def test_rejected_machines_are_remembered():
    with tempfile.TemporaryDirectory() as d:
        assert J.bad_machines(d) == {}
        J.remember_bad(d, {"id": "p1", "machineId": "m1", "data_center": None, "location": "GB"}, "download rate 0.3 MB/s is below 5.0")
        J.remember_bad(d, {"id": "p2"}, "no machine id: nothing to remember")
        b = J.bad_machines(d)
        assert list(b) == ["m1"] and b["m1"]["location"] == "GB" and "0.3 MB/s" in b["m1"]["why"]


def test_a_claim_is_released_only_by_an_explicit_call():
    with tempfile.TemporaryDirectory() as d:
        J.claim(d, "r-abc", {"run": "x"})
        assert J.release_claim(d, "r-abc") is True and J.release_claim(d, "r-abc") is False
        J.claim(d, "r-abc", {"run": "x, again"})  # after a release the reservation can start a launch


def test_a_refused_second_launch_does_not_release_the_first_claim():
    """main() end to end up to the claim, with the ledger and git replaced: a reservation that has
    started a launch refuses a second one, and that refusal leaves the claim in place."""
    with tempfile.TemporaryDirectory() as d:
        claims = os.path.join(d, "claims")
        J.claim(claims, "r-abc", {"run": "mandate-x", "first": True})
        ledger = types.SimpleNamespace(check_launch=lambda rid: dict(ROW))
        real_run, real_load, argv = subprocess.run, J.load_ledger, sys.argv

        def fake_run(cmd, *a, **k):
            out = "0" * 40 + "\n" if "rev-parse" in cmd else '{"row_id": "r-abc"}\n' if "show" in cmd else ""
            return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
        subprocess.run, J.load_ledger = fake_run, lambda clone: ledger
        sys.argv = ["runpod_job.py", "--name", "mandate-x", "--ref", "x", "--cmd", "true", "--fetch", "f", "--out", os.path.join(d, "out"),
                    "--gpu-count", "3", "--max-minutes", "120", "--reservation", "r-abc", "--claims-dir", claims, "--state-dir", d]
        try:
            J.main()
        except SystemExit as e:
            assert "already started a launch" in str(e)
        else:
            raise AssertionError("the second launch was not refused")
        finally:
            subprocess.run, J.load_ledger, sys.argv = real_run, real_load, argv
        assert json.load(open(os.path.join(claims, "r-abc.json"))) == {"run": "mandate-x", "first": True}


def _repo(d):
    """A clone-like repository: two commits on origin/v2, a third beside it, a remote URL that holds a token."""
    src = os.path.join(d, "src")
    subprocess.run(["git", "init", "-q", src], check=True)
    for k, v in (("user.email", "t@example.invalid"), ("user.name", "t")):
        J.git(src, "config", k, v)
    J.git(src, "remote", "add", "origin", f"https://x-access-token:{TOKEN}@github.invalid/r.git")
    J.git(src, "config", "http.extraheader", f"Authorization: Bearer {TOKEN}")
    for name in ("a", "b", "c"):
        open(os.path.join(src, name), "w").write(name + "\n")
        J.git(src, "add", name); J.git(src, "commit", "-qm", name)
        if name == "b":
            J.git(src, "update-ref", "refs/remotes/origin/v2", "HEAD")
    J.git(src, "branch", "unrelated", "HEAD")
    return src


TOKEN = "ghp_not_a_real_token_0123456789"


def test_the_bundle_gives_a_checkout_with_origin_v2_and_no_credential():
    with tempfile.TemporaryDirectory() as d:
        src = _repo(d)
        refs = J.git(src, "for-each-ref")
        for i, ref in enumerate(("HEAD", "refs/remotes/origin/v2", "HEAD~2")):  # beside v2, its tip, behind it
            sha, v2 = J.git(src, "rev-parse", ref), J.git(src, "rev-parse", "origin/v2")
            bundle, dest = os.path.join(d, f"{i}.bundle"), os.path.join(d, f"pod{i}", "repo")
            J.make_bundle(src, sha, bundle)
            os.makedirs(os.path.dirname(dest))
            subprocess.run(["bash", "-c", J.checkout_cmd(sha, bundle, dest)], check=True, capture_output=True)
            assert J.git(dest, "rev-parse", "HEAD") == sha and J.git(dest, "rev-parse", "origin/v2") == v2
            assert J.git(dest, "status", "--porcelain") == "" and J.git(dest, "remote") == ""
            assert J.git(dest, "show", "origin/v2:b") == "b"
            assert sorted(x.split()[1] for x in J.git(src, "bundle", "list-heads", bundle).splitlines()) == \
                [J.JOB_REF, J.BUNDLE_REF]
            assert TOKEN.encode() not in open(bundle, "rb").read()
            for root, _, files in os.walk(os.path.join(dest, ".git")):
                for f in files:
                    assert TOKEN.encode() not in open(os.path.join(root, f), "rb").read(), f
        assert J.git(src, "for-each-ref") == refs  # the clone is not touched


def test_no_bundle_without_origin_v2():
    with tempfile.TemporaryDirectory() as d:
        src = _repo(d)
        J.git(src, "update-ref", "-d", "refs/remotes/origin/v2")
        try:
            J.make_bundle(src, J.git(src, "rev-parse", "HEAD"), os.path.join(d, "x.bundle"))
        except subprocess.CalledProcessError:
            pass
        else:
            raise AssertionError("a bundle without origin/v2 was made")


def _start(bundle):
    """start() with ssh and scp replaced: the commands it sends."""
    sent = []

    def fake_run(cmd, *a, **k):
        sent.append((cmd, k.get("input")))
        out = "1\n" if "nvidia-smi -L | wc -l" in cmd[-1] else "started\n"
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
    a = types.SimpleNamespace(bundle=bundle, sha="0" * 40, gpu_count=1, tarball="/l/repo-x", upload=[], watchdog_seconds=None,
                              max_minutes=10, cmd="true")
    real, subprocess.run = subprocess.run, fake_run
    try:
        J.start(a, {"id": "p1"}, ["ssh", "root@h"], "h", 22)
    finally:
        subprocess.run = real
    return sent


def test_start_ships_the_bundle_or_the_archive():
    sent = _start(True)
    scp = [c for c, _ in sent if c[0] == "scp"]
    assert [c[-2:] for c in scp] == [["/l/repo-x", "root@h:/root/repo.bundle"]]
    assert any(J.checkout_cmd("0" * 40) in c[-1] for c, _ in sent)
    sent = _start(False)
    assert [c[-2:] for c, _ in sent if c[0] == "scp"] == [["/l/repo-x", "root@h:/root/repo.tar"]]
    assert any("tar -xf /root/repo.tar -C /root/repo" in c[-1] for c, _ in sent) and not any("git" in c[-1] for c, _ in sent)
    # nothing of the provider key or of GitHub reaches the pod
    assert not any(w in f"{c} {i}" for c, i in _start(True) for w in ("Bearer", "x-access-token", "config/runpod", "GITHUB_TOKEN"))


def _launch(d, argv, ledger):
    """main() up to the reservation check, with git and the ledger replaced; returns (error, git commands)."""
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        out = "0" * 40 + "\n" if "rev-parse" in cmd else '{"row_id": "other"}\n' if "show" in cmd else ""
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
    real_run, real_load, old = subprocess.run, J.load_ledger, sys.argv
    subprocess.run, J.load_ledger = fake_run, lambda clone: ledger
    sys.argv = ["runpod_job.py", "--name", "exec-E1a", "--ref", "x", "--cmd", "true", "--fetch", "f", "--out", os.path.join(d, "out"),
                "--max-minutes", "10", "--claims-dir", os.path.join(d, "claims"), "--state-dir", d, *argv]
    try:
        J.main()
    except SystemExit as e:
        return e, calls
    finally:
        subprocess.run, J.load_ledger, sys.argv = real_run, real_load, old
    raise AssertionError("the launch was not refused")


def test_the_programme_selects_the_ledger():
    with tempfile.TemporaryDirectory() as d:
        seen = {}
        ledger = types.SimpleNamespace(programmes=lambda: {"exec-study": "the study"},
                                       check_launch=lambda rid, programme=None: seen.update(rid=rid, programme=programme) or dict(ROW))
        e, calls = _launch(d, ["--programme", "exec-study", "--reservation", "r-abc"], ledger)
        assert "does not contain the reservation row" in str(e) and seen == {"rid": "r-abc", "programme": "the study"}
        assert any(c[-1].endswith(":results/exec-study/ledger.jsonl") for c in calls)
        e, calls = _launch(d, ["--programme", "exec-study"], ledger)  # no pod of the study without a reservation
        assert e.code == 2 and calls == []
        assert not os.path.exists(os.path.join(d, "claims"))


def test_the_programmes_are_the_ledgers():
    clone = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = J.load_ledger(clone)
    assert tuple(m.programmes()) == J.PROGRAMMES
    g = m.programmes()["exec-study"]
    assert (g.cap, g.reserve_factor, g.max_reservation) == (150.0, 1.25, 25.0)
    assert str(g.path) == os.path.join(clone, "results", "exec-study", "ledger.jsonl")


def test_ledger_module_loads_by_path():
    clone = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = J.load_ledger(clone)
    assert callable(m.check_launch) and m.pod_minutes(10.0, 3, 0.89)["max_minutes"] == int(10.0 / (3 * 0.89) * 60) - 70


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
