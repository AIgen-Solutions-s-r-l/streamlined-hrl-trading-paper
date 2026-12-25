#!/usr/bin/env python
"""A rehearsal of the execution study's sealed confirmation at smoke scale on CPU (docs/exec-study-plan.md, step 7):
open, C1 to C4, merge. NOT A RESULT: 2 seeds, 3 environments, all five arms, 2 updates of 4 episodes, keys of the test
root, a test ledger, made-up selected points. No shortfall is printed.

    cd experiments/xl && uv run python ../../checks/exec_confirm_smoke.py > ../../checks/exec_confirm_smoke.out

The jobs run at the same time, one process each. C1 runs a second time as two shards that get SIGKILL in the middle of
a fit and are resumed by one process: its records must be the straight run's, bit for bit, apart from `meta`. A merge is
tried while a job is missing. About a minute on 96 cores. Exits with 1 if a check fails.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

XL = Path(__file__).resolve().parents[1] / "experiments" / "xl"
sys.path[:0] = [str(XL), str(XL / "tools")]
os.environ["JAX_PLATFORMS"] = "cpu"
JOBS = ("C1", "C2", "C3", "C4")
FITS = dict(C1=4, C2=4, C3=4, C4=6)


def start(args, log: Path, **env) -> subprocess.Popen:
    with open(log, "w") as h:
        return subprocess.Popen([sys.executable, str(XL / "run_exec.py"), "--smoke", *map(str, args)], cwd=XL, stdout=h,
                                stderr=subprocess.STDOUT, env=dict(os.environ, **env), start_new_session=True)


def done(p: subprocess.Popen, log: Path) -> None:
    if p.wait():
        raise SystemExit(f"a run failed:\n{log.read_text()[-3000:]}")


def killed_and_resumed(args, d: Path) -> None:
    logs = [d.with_suffix(f".{k}.log") for k in range(3)]
    ps = [start([*args, "--out", d], logs[k], LAUNCH_ID="first", SHARD=str(k), NSHARDS="2") for k in range(2)]
    while not list((d / "raw").glob("ckpt_*.pkl")):
        if any(p.poll() not in (None, 0) for p in ps):
            raise SystemExit("a shard failed:\n" + "".join(f.read_text()[-1500:] for f in logs[:2]))
        time.sleep(0.005)
    for p in ps:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    done(start([*args, "--out", d, "--dead-launch", "first"], logs[2], LAUNCH_ID="second"), logs[2])


def made_up_selection(E, small: dict, freeze: Path) -> dict:
    """A selection record on invented validation values, as `select` writes it."""
    def recs(job):
        j = small["budget"]["jobs"][job]
        return [dict(env=j["env"], arm=a, learning_rate=lr, horizon=h, seed=s, is_bp=50.0 + i, diverged=False)
                for a in j["arms"] for i, lr in enumerate(small["tuning"]["learning_rates"])
                for h in small["tuning"]["horizons_h"] for s in small["seeds"]["tune"]]
    first, *rest = E.tuning_jobs(small)
    s = E.make_selection({first: recs(first)}, dict(passive_first=66.0, belief=50.0), small)
    s = E.make_selection({j: recs(j) for j in rest}, None, small, s)
    return dict(s, schema=E.SCHEMA, kind="smoke", note=E.NOTE, freeze_sha256=E.XF.sha256(freeze), inputs={}, previous_sha256=None)


def numbers(x) -> set:
    """Every fractional number in a JSON value."""
    if isinstance(x, dict):
        return set().union(*map(numbers, x.values()))
    if isinstance(x, list):
        return set().union(*map(numbers, x))
    return {x} if isinstance(x, float) and x != round(x) else set()


def main() -> int:
    import numpy as np  # noqa: PLC0415
    import exec_budget  # noqa: PLC0415
    import run_exec as E  # noqa: PLC0415
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        freeze, sel, ledger = t / "freeze.json", t / "selection.json", t / "ledger.jsonl"
        E.put_json(freeze, E.draft_freeze(exec_budget.make_plan("initial", [])))
        E.put_json(sel, made_up_selection(E, E.load_freeze(freeze, smoke=True), freeze))
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(t / "programs")  # the resumed run need not compile again
        base = ["--freeze", freeze, "--selection", sel, "--ledger", ledger]
        done(start(["--stage", "open", *base], t / "open.log"), t / "open.log")
        run = lambda j: ["--stage", "confirm", "--job", j, *base]  # noqa: E731
        part, whole = t / "part.log", t / "whole.log"
        with ThreadPoolExecutor(5) as ex:
            again = ex.submit(killed_and_resumed, run("C1"), t / "again")
            fs = [ex.submit(lambda j=j: done(start([*run(j), "--out", t / j], t / f"{j}.log", LAUNCH_ID=j), t / f"{j}.log"))
                  for j in JOBS]
            [f.result() for f in fs]
            refused = start(["--stage", "merge", *base, "--runs", *(t / j for j in JOBS[:3]), "--out", t / "part"], part).wait()
            done(start(["--stage", "merge", *base, "--runs", *(t / j for j in JOBS), "--out", t / "merged"], whole), whole)
            again.result()
        checks["every job made its fits"] = all(len(list((t / j / "raw").glob("fit_*.pkl"))) == n for j, n in FITS.items())
        names = sorted(f.name for f in (t / "C1" / "raw").glob("fit_*.pkl"))
        pairs = [[E.C.load(t / d / "raw" / n) for d in ("C1", "again")] for n in names]

        def same(x, y):
            lx, tx = E.jax.tree_util.tree_flatten({k: v for k, v in x.items() if k != "meta"})
            ly, ty = E.jax.tree_util.tree_flatten({k: v for k, v in y.items() if k != "meta"})
            return tx == ty and all(np.array_equal(p, q, equal_nan=np.asarray(p).dtype.kind == "f") for p, q in zip(lx, ly))
        checks["C1 killed and resumed gives the straight run's records, bit for bit"] = all(same(*p) for p in pairs)
        checks["the interrupted fit's restart is counted"] = sum(p[1]["meta"]["infrastructure_retries"] for p in pairs) >= 1

        checks["a merge without one job is refused and writes nothing"] = \
            refused != 0 and "missing" in part.read_text() and not (t / "part").exists()
        ps = json.loads((t / "merged" / "per_seed.json").read_text())
        checks["the merge is a smoke file with every job complete"] = \
            ps["kind"] == "smoke" and set(ps["jobs"].values()) == {"complete"} and len(ps["attribution"]["arms"]) == 3
        try:
            E.EA.analyse(ps, json.loads(freeze.read_text()))
            checks["the analysis refuses it"] = False
        except PermissionError:
            checks["the analysis refuses it"] = True
        after = start([*run("C2"), "--out", t / "late"], t / "late.log")
        checks["after the merge the attempt is closed"] = after.wait() != 0 and "closed" in (t / "late.log").read_text()
        logs = "".join(f.read_text() for f in [*t.glob("*.log"), *t.glob("*/logs/*"), *t.glob("*/config_*.json"),
                                               *t.glob("*/stats_*.json")])
        vals = numbers(dict(e=ps["environments"], a=ps["attribution"]))
        checks["no log holds a value of the merge"] = len(vals) > 100 and not any(
            re.search(rf"(?<![\d.]){re.escape(f'{v:.{n}f}')}(?!\d)", logs) for v in vals for n in (3, 4, 5))
        checks["no log holds a failure flag"] = not re.search(r"diverg|nonfinite|non-finite|is_bp|gross|flag", logs.lower())
    print("NOT A RESULT: smoke rehearsal of the sealed confirmation (2 seeds, 3 environments, 5 arms, 2 updates of 4 episodes)")
    for k, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'}  {k}")
    print("all checks pass" if all(checks.values()) else "A CHECK FAILED")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
