#!/usr/bin/env python
"""E0 of the execution study (docs/exec-study-protocol.md, section 10; docs/exec-study-runbook.md): the rates of every
arm on one GPU, then a two-update smoke of tune, confirm and merge with a kill and a resume. NOT A RESULT.

    python tools/exec_e0.py --reservation <E0's row> --out ../../results/exec-study/runs/exec-E0      # on the pod
    python tools/exec_e0.py --cpu --out <dir>                                                         # its check on a CPU

Every key is the test root's, every ledger row but the reservation a test ledger's, kept in a temporary directory
and copied to smoke/ at the end. Writes in --out:
plan-initial.json (the plan of the reservation, made again: same inputs, same digest), bench.json and rates.json
(for tools/exec_budget.py), summary.json (the checks) and smoke/. No shortfall is printed or put into summary.json;
smoke/ holds some, and stays out of git. With --cpu the bench has 4 environments and writes no rates.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

XL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(XL), str(XL / "tools")]
PRICE = 0.89  # USD per GPU-hour: the protocol's, and the most a pod of the study may cost
JOBS = ("C1", "C2", "C3", "C4")


def start(args, log: Path, script: str = "run_exec.py", **env) -> subprocess.Popen:
    """A command of the study in a process group of its own, its output in `log`."""
    with open(log, "w") as h:
        return subprocess.Popen([sys.executable, str(XL / script), *map(str, args)], cwd=XL, stdout=h,
                                stderr=subprocess.STDOUT, env=dict(os.environ, **env), start_new_session=True)


def finish(p: subprocess.Popen, log: Path) -> str:
    if p.wait():
        raise SystemExit(f"a command failed ({log}):\n{log.read_text()[-3000:]}")
    return log.read_text()


def run(args, log: Path, script: str = "run_exec.py", **env) -> str:
    return finish(start(args, log, script, **env), log)


def kill_when(p: subprocess.Popen, ready, log: Path) -> None:
    """SIGKILL to the whole group as soon as `ready()`; the command must not have ended before."""
    while not ready():
        if p.poll() is not None:
            raise SystemExit(f"it ended before the kill ({log}):\n{log.read_text()[-3000:]}")
        time.sleep(0.005)
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()


def killed_and_resumed(args, d: Path, name: str) -> bool:
    """A run that gets SIGKILL after its first checkpoint and is taken over by a second launch. True if the second went
    on from the checkpoint."""
    a, b = (d.with_name(f"{d.name}.{k}.log") for k in ("killed", "resumed"))
    p = start([*args, "--out", d], a, LAUNCH_ID=f"{name}-1")
    kill_when(p, lambda: any((d / "raw").glob("ckpt_*.pkl")), a)
    return "resumed at update 1" in run([*args, "--out", d, "--dead-launch", f"{name}-1"], b, LAUNCH_ID=f"{name}-2")


def made_up_selection(E, freeze: Path) -> dict:
    """A selection record on invented validation values, as `select` writes it: the smoke stage of E0 tunes E1a only,
    and nobody reads what two updates gave."""
    small = E.load_freeze(freeze, smoke=True)

    def recs(job):
        j = small["budget"]["jobs"][job]
        return [dict(env=j["env"], arm=a, learning_rate=lr, horizon=h, seed=s, is_bp=50.0 + i, diverged=False)
                for a in j["arms"] for i, lr in enumerate(small["tuning"]["learning_rates"])
                for h in small["tuning"]["horizons_h"] for s in small["seeds"]["tune"]]
    s = None
    for j in E.tuning_jobs(small):
        s = E.make_selection({j: recs(j)}, dict(passive_first=66.0, belief=50.0), small, s)
    return dict(s, schema=E.SCHEMA, kind="smoke", note=E.NOTE, freeze_sha256=E.XF.sha256(freeze), inputs={}, previous_sha256=None)


def leaks(texts: str) -> bool:
    """Does a log name an outcome or a failure flag?"""
    return bool(re.search(r"diverg|nonfinite|non-finite|is_bp|gross|flag", texts.lower()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reservation", default=None, help="ledger row of E0's reservation (required on a GPU)")
    ap.add_argument("--plan", type=Path, default=None, help="the plan of the reservation; default: the first plan, made "
                    "from an empty ledger. A second try of E0 has a plan of its own")
    ap.add_argument("--cpu", action="store_true", help="the check of this script on a CPU: no rates")
    a = ap.parse_args(argv)
    if a.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    elif not a.reservation:
        ap.error("--reservation is needed")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    out = a.out.resolve()
    smoke = out / "smoke"
    if smoke.exists():
        raise SystemExit(f"{smoke} exists: E0 starts in a fresh --out")
    smoke.mkdir(parents=True)
    t0, times, checks = time.time(), {}, {}

    def lap(what):
        times[what] = round(time.time() - t0 - sum(times.values()), 1)
        print(f"E0: {what} done, {times[what]:.0f} s", flush=True)
    plan, freeze, sel = out / "plan-initial.json", smoke / "freeze-draft.json", smoke / "selection.json"
    # the test ledger: a rehearsal's ledger is refused inside results/exec-study/, where the pod's --out is (the second
    # E0 stopped there). It lives in a temporary directory and is copied into smoke/ at the end, for the record
    ledger = Path(tempfile.mkdtemp(prefix="exec-e0-ledger-")) / "ledger.jsonl"
    if a.plan:
        plan.write_bytes(a.plan.read_bytes())
    else:
        run(["--ledger", smoke / "none.jsonl", "plan", "--check", "initial", "--out", plan], smoke / "plan.log", "tools/exec_budget.py")
    run(["--stage", "draft", "--plan", plan, "--out", freeze], smoke / "draft.log")
    row = ["--plan", plan, *(["--reservation", a.reservation] if a.reservation else [])]
    print(run(["--stage", "bench", "--freeze", freeze, "--usd-per-gpu-hour", PRICE, "--out", out, *row,
               *(["--bench-envs", 4, "--bench-reps", 1] if a.cpu else [])], smoke / "bench.log"), flush=True)
    bench = json.loads((out / "bench.json").read_text())
    checks["a rate of every tuned arm"] = len(bench["arms"]) == 4 and (a.cpu or (out / "rates.json").exists())
    lap("bench")

    if a.cpu:  # one cache for the smoke stage: the resumed runs need not compile again
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(smoke / "programs")
    checks["tune: killed, resumed from its checkpoint"] = killed_and_resumed(
        ["--stage", "tune", "--smoke", "--job", "E1a", "--freeze", freeze, *row], smoke / "E1a", "e1a")
    lap("tune")
    import run_exec as E  # noqa: PLC0415
    E.put_json(sel, made_up_selection(E, freeze))
    base = ["--smoke", "--freeze", freeze, "--selection", sel, "--ledger", ledger]
    run(["--stage", "open", *base], smoke / "open.log")
    checks["confirm: killed, resumed from its checkpoint"] = killed_and_resumed(
        ["--stage=confirm", "--job", "C1", *base, *row], smoke / "C1", "c1")
    ps = {j: start(["--stage=confirm", "--job", j, *base, *row, "--out", smoke / j], smoke / f"{j}.log", LAUNCH_ID=j)
          for j in JOBS[1:]} if a.cpu else {}
    for j in JOBS[1:]:  # one after the other on the one GPU
        p = ps.get(j) or start(["--stage=confirm", "--job", j, *base, *row, "--out", smoke / j], smoke / f"{j}.log", LAUNCH_ID=j)
        finish(p, smoke / f"{j}.log")
    lap("confirmation")
    run(["--stage", "merge", *base, "--runs", *(smoke / j for j in JOBS), "--out", smoke / "merged"], smoke / "merge.log")
    merged = json.loads((smoke / "merged" / "per_seed.json").read_text())
    checks["merge: every job complete, a smoke file"] = merged["kind"] == "smoke" and set(merged["jobs"].values()) == {"complete"}
    checks["no log names an outcome or a failure flag"] = not leaks("".join(f.read_text() for f in [
        *smoke.glob("*.log"), *smoke.glob("*/logs/*")]))
    lap("merge")
    (smoke / "test-ledger.copy.jsonl").write_bytes(ledger.read_bytes())
    ok = all(checks.values())
    E.put_json(out / "summary.json", dict(note="NOT A RESULT", job="E0", device=bench["device"], peak_gib=bench["peak_gib"],
                                          sim_hours_per_s={k: v["sim_hours_per_s"] for k, v in bench["arms"].items()},
                                          seconds=times, checks=checks, ok=ok))
    for k, v in checks.items():
        print(f"{'ok  ' if v else 'FAIL'}  {k}")
    print("E0: all checks pass" if ok else "E0: A CHECK FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
