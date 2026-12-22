"""Tests of the CUDA check and of the spend line of tools/runpod_run.py. They need no pod, no RunPod key and no network:
the deploy, ssh, check and terminate steps are replaced by fakes.

    python3 -m unittest tools/test_runpod_run.py     (from the repository root)
"""
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runpod_run as R  # noqa: E402  (imports without ~/.config/runpod/env: the key is read lazily)


class Fake:
    """Pods p0, p1, ... ; `bad` is the set of pod ids on which cuInit does not return 0."""

    def __init__(self, bad):
        self.bad, self.n, self.terminated, self.deployed, self.log = set(bad), 0, [], [], []
        self.pod_of_ssh = {}

    def deploy(self):
        self.n += 1
        pod = {"id": f"p{self.n}"}
        self.deployed.append(pod["id"])
        return pod

    def wait(self, pod):
        ssh = ["ssh", pod["id"]]
        self.pod_of_ssh[pod["id"]] = pod["id"]
        return ssh, "1.2.3.4", 22

    def check(self, ssh):
        return ssh[1] not in self.bad

    def terminate(self, pid):
        self.terminated.append(pid)

    def acquire(self, max_attempts):
        first = {"id": "p0"}
        return R.acquire_cuda_pod("shard 0", first, max_attempts, self.deploy, self.wait,
                                  self.check, self.terminate, log=self.log.append)


class AcquireCudaPod(unittest.TestCase):
    def test_good_pod_is_kept_and_nothing_is_deployed_or_terminated(self):
        f = Fake(bad=[])
        pod, ssh, ip, port = f.acquire(3)
        self.assertEqual(pod["id"], "p0")
        self.assertEqual((f.deployed, f.terminated), ([], []))

    def test_bad_pod_is_terminated_and_replaced(self):
        f = Fake(bad=["p0"])
        pod, *_ = f.acquire(3)
        self.assertEqual(pod["id"], "p1")
        self.assertEqual(f.terminated, ["p0"])
        self.assertEqual(f.deployed, ["p1"])

    def test_attempts_are_bounded_and_the_error_says_the_command_was_not_run(self):
        f = Fake(bad=["p0", "p1", "p2", "p3", "p4"])
        with self.assertRaises(RuntimeError) as cm:
            f.acquire(3)
        self.assertIn("not run", str(cm.exception))
        self.assertEqual(f.deployed, ["p1", "p2"])        # 3 pods in all, never a 4th
        self.assertEqual(f.terminated, ["p0", "p1"])      # the last one is left to the final cleanup

    def test_one_attempt_means_no_replacement(self):
        f = Fake(bad=["p0"])
        with self.assertRaises(RuntimeError):
            f.acquire(1)
        self.assertEqual((f.deployed, f.terminated), ([], []))

    def test_success_on_the_last_allowed_attempt(self):
        f = Fake(bad=["p0", "p1"])
        pod, *_ = f.acquire(3)
        self.assertEqual(pod["id"], "p2")
        self.assertEqual(f.terminated, ["p0", "p1"])


class CudaCommand(unittest.TestCase):
    def test_check_calls_cuinit_zero_and_exits_with_its_return_code(self):
        self.assertIn("libcuda.so.1", R.CUDA_CHECK)
        self.assertIn(".cuInit(0)", R.CUDA_CHECK)
        self.assertIn("sys.exit(", R.CUDA_CHECK)

    def test_cuda_ok_follows_the_exit_status(self):
        calls = []

        class P:
            def __init__(self, rc):
                self.returncode = rc

        orig = R.subprocess.run
        try:
            for rc, want in [(0, True), (999, False), (1, False)]:
                R.subprocess.run = lambda cmd, **k: (calls.append(cmd), P(rc))[1]
                self.assertIs(R.cuda_ok(["ssh", "x"]), want)
            self.assertEqual(calls[0], ["ssh", "x", R.CUDA_CHECK])
        finally:
            R.subprocess.run = orig

    def test_cuda_ok_is_false_on_timeout(self):
        orig = R.subprocess.run

        def boom(cmd, **k):
            raise R.subprocess.TimeoutExpired(cmd, 1)
        try:
            R.subprocess.run = boom
            self.assertIs(R.cuda_ok(["ssh", "x"]), False)
        finally:
            R.subprocess.run = orig


class SpendOfTheRun(unittest.TestCase):
    def test_price_times_hours_with_rejected_and_running_pods(self):
        t = [0.0]
        s = R.Spend(clock=lambda: t[0])
        s.start({"id": "rejected", "costPerHr": 0.5}); s.start({"id": "used", "costPerHr": 1.0})
        t[0] = 1800; s.stop("rejected")
        t[0] = 7200
        self.assertAlmostEqual(s.usd(), 0.5 * 0.5 + 1.0 * 2)  # "used" still runs: billed until now
        s.stop("used"); t[0] = 9000; s.stop("used"); s.stop("unknown")
        self.assertAlmostEqual(s.usd(), 2.25)                 # a second stop changes nothing

    def run_main(self, bad, left=(), stuck=()):
        """main() with every pod, ssh and git call replaced; returns what it printed and the queries it sent."""
        out, queries, n, now = [], [], [0], [0.0]
        self.terminate_calls = []

        def deploy(*a):
            n[0] += 1
            return {"id": f"p{n[0]}", "costPerHr": 1.0}

        def cuda_ok(ssh):
            now[0] += 3600 if ssh[1] in bad else 0  # an hour passes before a pod is rejected
            return ssh[1] not in bad

        def sleep(s):  # only the final cleanup sleeps here
            now[0] += 3600

        def gql(q, variables=None):
            queries.append(q)
            return {"myself": {"pods": [{"id": i} for i in left]}}

        def run(cmd, **k):
            return types.SimpleNamespace(returncode=0, stdout="0" * 40 + "\n", stderr="")
        spend = R.Spend(clock=lambda: now[0])
        with tempfile.TemporaryDirectory() as d:
            key = os.path.join(d, "key.pub"); open(key, "w").write("ssh-ed25519 test")
            argv = ["runpod_run.py", "--gpus", "2", "--ref", "x", "--cmd", "true", "--fetch", "r", "--out", d]
            with mock.patch.multiple(R, deploy=deploy, gql=gql, terminate=lambda pid: (self.terminate_calls.append(pid), pid not in stuck)[1],
                                     wait_ssh=lambda pod: (["ssh", pod["id"]], "1.2.3.4", 22),
                                     cuda_ok=cuda_ok, Spend=lambda: spend), \
                    mock.patch.object(R.subprocess, "run", run), mock.patch.object(R.time, "sleep", sleep), \
                    mock.patch.object(R.os.path, "expanduser", lambda p: key), mock.patch.object(sys, "argv", argv), \
                    mock.patch("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a)))):
                R.main()
        return "\n".join(out), queries

    def test_main_reports_the_spend_and_never_the_account_balance(self):
        out, queries = self.run_main(bad={"p1"})
        self.assertIn("terminated 3 pods; pods left: 0; spent about $2.00 ", out)  # p1 one hour, p2 one hour, p3 none
        self.assertNotIn("balance", out.lower())
        self.assertFalse([q for q in queries if "balance" in q.lower()])
        self.assertNotIn("still listed", out)

    def test_main_names_its_own_pods_that_are_still_running(self):
        out, _ = self.run_main(bad={"p1"}, left=["p1", "of-another-run"], stuck=["p1"])
        self.assertIn("terminated 2 pods; pods left: 2; spent about $3.00 ", out)  # p1 keeps counting
        self.assertIn("still listed by the provider, check them: p1;", out)
        self.assertEqual(self.terminate_calls.count("p1"), 2)  # when rejected, and again at the end


if __name__ == "__main__":
    unittest.main()
