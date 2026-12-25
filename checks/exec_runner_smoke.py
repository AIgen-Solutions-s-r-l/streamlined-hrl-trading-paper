#!/usr/bin/env python
"""A tuning cycle of the execution study at smoke scale on CPU, once straight and once killed and resumed
(docs/exec-study-plan.md, step 6). NOT A RESULT: 2 grid points, H and F, 1 seed, 2 updates of 4 episodes of the
smoke stream under the test root. No shortfall is printed.

    cd experiments/xl && uv run python ../../checks/exec_runner_smoke.py > ../../checks/exec_runner_smoke.out

The second run starts as two shards, gets SIGKILL in the middle of a fit, and is resumed by one shard. Every fit's
record must then be the straight run's, bit for bit, apart from its `meta` (times, launch, restarts), and so must
the selected points. About a minute. Exits with 1 if a check fails.
"""
from __future__ import annotations

import json
import os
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
JOB, KILL_AT = "E1a", "ckpt_positive_F_lr0.0003_T1.6_s2900000.pkl"


def start(args, log: Path, **env) -> subprocess.Popen:
    with open(log, "w") as h:
        return subprocess.Popen([sys.executable, str(XL / "run_exec.py"), "--smoke", *map(str, args)], cwd=XL, stdout=h,
                                stderr=subprocess.STDOUT, env=dict(os.environ, **env), start_new_session=True)


def done(p: subprocess.Popen, log: Path) -> None:
    if p.wait():
        raise SystemExit(f"a run failed:\n{log.read_text()[-3000:]}")


def straight(d: Path, freeze: Path) -> None:
    done(start(["--stage", "tune", "--job", JOB, "--freeze", freeze, "--out", d], d.with_suffix(".log"), LAUNCH_ID="one"),
         d.with_suffix(".log"))


def interrupted(d: Path, freeze: Path) -> None:
    args = ["--stage", "tune", "--job", JOB, "--freeze", freeze, "--out", d]
    ps = [start(args, d.with_suffix(f".{k}.log"), LAUNCH_ID="first", SHARD=str(k), NSHARDS="2") for k in range(2)]
    while not (d / "raw" / KILL_AT).exists():
        if any(p.poll() not in (None, 0) for p in ps):
            raise SystemExit(f"a shard failed:\n{d.with_suffix('.0.log').read_text()[-1500:]}"
                             f"{d.with_suffix('.1.log').read_text()[-1500:]}")
        time.sleep(0.005)
    for p in ps:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    log = d.with_suffix(".2.log")
    done(start([*args, "--dead-launch", "first"], log, LAUNCH_ID="second"), log)


def main() -> int:
    import numpy as np  # noqa: PLC0415
    import exec_budget  # noqa: PLC0415
    import run_exec as E  # noqa: PLC0415
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        a, b, freeze = Path(tmp) / "straight", Path(tmp) / "resumed", Path(tmp) / "freeze.json"
        E.put_json(freeze, E.draft_freeze(exec_budget.make_plan("initial", [])))
        with ThreadPoolExecutor(2) as ex:
            [f.result() for f in [ex.submit(straight, a, freeze), ex.submit(interrupted, b, freeze)]]
        names = sorted(f.name for f in (a / "raw").glob("fit_*.pkl"))
        recs = {n: [E.C.load(d / "raw" / n) for d in (a, b)] for n in names}

        def same(x, y):
            lx, tx = E.jax.tree_util.tree_flatten({k: v for k, v in x.items() if k != "meta"})
            ly, ty = E.jax.tree_util.tree_flatten({k: v for k, v in y.items() if k != "meta"})
            return tx == ty and all(np.array_equal(p, q, equal_nan=np.asarray(p).dtype.kind == "f") for p, q in zip(lx, ly))
        retries = [r[1]["meta"]["infrastructure_retries"] for r in recs.values()]
        checks["4 fits in each run"] = len(names) == 4 == len(list((b / "raw").glob("fit_*.pkl")))
        checks["a fit was interrupted, resumed from its checkpoint and its restart counted"] = \
            sum(retries) >= 1 and "resumed at update 1" in b.with_suffix(".2.log").read_text()
        checks["every record of the resumed run is the straight run's, bit for bit"] = all(same(*r) for r in recs.values())
        outs = [d.with_suffix(".json") for d in (a, b)]
        ps = [(start(["--stage", "select", "--freeze", freeze, "--runs", d, "--out", o], d.with_suffix(".sel.log")),
               d.with_suffix(".sel.log")) for d, o in zip((a, b), outs)]
        for p, log in ps:
            done(p, log)
        s = [json.loads(o.read_text()) for o in outs]
        checks["both runs give the same selection record, input digests apart"] = \
            all(s[0][k] == s[1][k] for k in s[0] if k != "inputs") and s[0]["jobs"] == [JOB]
        numbers = {v for p in s[0]["tuning"]["points"] if (v := p["is_bp"]) is not None} | set(s[0]["tuning"]["validation"].values())
        logs = "".join(f.read_text() for f in [*Path(tmp).glob("*.log"), *Path(tmp).glob("*/logs/*")])
        checks["no log holds a shortfall"] = bool(numbers) and not any(f"{v:.{n}f}" in logs for v in numbers for n in (2, 3, 4))
        done_ = [E.status(d, None)["fits_done"] for d in (a, b)]
        checks["the closing outcome counts the fits"] = done_ == [4, 4]
    print("NOT A RESULT: smoke run of the execution study's tuning (2 points, H and F, 1 seed, 2 updates of 4 episodes)")
    for k, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'}  {k}")
    print("all checks pass" if all(checks.values()) else "A CHECK FAILED")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
