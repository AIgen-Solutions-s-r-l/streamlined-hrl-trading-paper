"""Golden records of the search's code paths, for the execution study (docs/exec-study-plan.md, step 1).

    cd experiments/xl && uv run python tests/golden_exec.py --write    # only at a commit whose numbers are the reference
    uv run python tests/golden_exec.py --xl <another experiments/xl>    # prints that tree's records

With the study's options off, the search's episode, arms and runner must return what they returned before the
study's steps, bit for bit. Two weekly episodes of preset m from the search's `validation` stream, untrained
arms at the search's default configuration (matched pace), one PPO update through `run_mandate.fit`. Every
array is stored as a digest of its bytes under its name, so a field added later does not break the record and
a field changed or lost does. No outcome is stored in readable form.

Floats depend on the machine's instruction set and on the library versions, so the record names its host. On
another host the test makes the reference again, there, from the recorded commit (`reference`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILE = HERE / "golden_exec.json"
PARTS = ("rules", "H", "F")


def host() -> dict:
    """What the bits depend on besides the code."""
    import importlib.metadata as im  # noqa: PLC0415
    cpu = platform.processor() or platform.machine()
    try:
        cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                   if x.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return dict(cpu=cpu, threads=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                xla_flags=os.environ.get("XLA_FLAGS", ""), python=platform.python_version(),
                **{d: im.version(d) for d in ("jax", "jaxlib", "numpy", "optax")})


def record(part: str) -> dict:
    """{name: digest} of one part, from the `xl` package and runner on sys.path."""
    import dataclasses  # noqa: PLC0415

    import jax  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import run_mandate as R  # noqa: PLC0415
    from xl import campaign as C, marms as MA, mtask as T  # noqa: PLC0415

    out: dict[str, str] = {}

    def put(name, x):
        if isinstance(x, (np.ndarray, jax.Array, np.generic)):
            a = np.ascontiguousarray(np.asarray(x))
            b = f"{a.dtype}{a.shape}".encode() + a.tobytes()
        else:
            b = json.dumps(x, sort_keys=True).encode()  # floats by repr: exact
        out[name] = hashlib.sha256(b).hexdigest()[:16]

    def tree(name, t):
        for path, leaf in jax.tree_util.tree_flatten_with_path(t)[0]:
            put(name + jax.tree_util.keystr(path), leaf)

    sc = dataclasses.replace(R.SCALES["smoke"], n_envs=2, val_episodes=2, eval_episodes=2, fit_hours=2 * 168,
                             norm_episodes=2, checkpoints=(1.0,))
    cfg = R.arms_cfg(sc, None)
    rc, pe, be = R.setup(sc)
    sets = R.data_sets(sc, [0], 1)
    val, need = sets["val"], R.need_of(cfg)

    if part == "rules":
        for k, ds in sets.items():
            put(f"keys.{k}", R.planned_keys(ds))
        tree("market", C.market(rc, pe, *val.block(0), R.need_of(None)))
        for c in ("passive_first", "twap", "fixed_m1_p1"):
            res = R.evaluate(None, rc, pe, be, val, R.need_of(None), None, None, evs=("base",), control=c)[(0, "base")]
            tree(f"{c}.parents", res["parents"])
            tree(f"{c}.episode", res["episode"])
            for k, v in T.summary(T.parents_np(R._wrap(res))).items():
                put(f"{c}.summary.{k}", v)
        ep = C.market(rc, pe, *val.block(0), R.need_of(None))
        one = jax.vmap(lambda e: T.run_episode(T.control("passive_first"), e, jax.random.PRNGKey(0), be, pe)[0])
        for k, v in jax.jit(one)(ep).steps._asdict().items():
            put(f"steps.{k}", v)
        return out

    class Quiet:  # the runner's context, without its log lines (they hold validation numbers)
        def __init__(self, d):
            self.out = Path(d)

        def log(self, msg):
            pass

        def add_stat(self, key, **kw):
            pass

    norm = R.fit_normalizer(sc, rc, pe)
    tree("norm", norm)
    arm = {a.name: a for a in MA.make_arms(cfg, be.n)[:2]}[part]
    with tempfile.TemporaryDirectory() as d:
        r = R.fit(Quiet(d), part, arm, rc, pe, be, sets["pool0"], val, [0], 3e-4, 1, [1], need, norm, None)
    assert not r["failed"][0]
    tree("final_params", r["final_params"][0])
    tree("selected_params", r["params"][0])
    for c in r["curve"]:
        put(f"curve.{c['update']}.val_is", c["val_is"][0])  # update 0: the untrained arm
    for k, v in r["logs"][0].items():
        if k == "levels":
            for a, b in v.items():
                put(f"log.levels.{a}", b)
        else:
            put(f"log.{k}", v)
    return out


def differences(want: dict, got: dict) -> list[str]:
    """Recorded names whose digest changed or that are gone (new names are allowed)."""
    return sorted(k for k, v in want.items() if got.get(k) != v)


def reference(part: str, golden: dict, tmp: Path) -> dict:
    """The recorded digests on the recording host; elsewhere those of the recorded commit's code, run here."""
    if golden["host"] == host():
        return golden["records"][part]
    repo = HERE.parents[2]
    tar = tmp / "base.tar"
    subprocess.run(["git", "-C", str(repo), "archive", "-o", str(tar), golden["commit"], "experiments"], check=True)
    with tarfile.open(tar) as f:
        f.extractall(tmp, filter="data")
    return run(part, tmp / "experiments" / "xl")


def run(part: str, xl: Path) -> dict:
    """`record(part)` of the tree `xl`, in a process of its own."""
    env = dict(os.environ, PYTHONPATH=str(xl.parent / "envs_xl" / "src"), JAX_PLATFORMS="cpu")
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--xl", str(xl), "--part", part],
                       capture_output=True, text=True, env=env, cwd=xl)
    if p.returncode:
        raise RuntimeError(p.stderr[-3000:])
    return json.loads(p.stdout.splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xl", type=Path, default=HERE.parent)
    ap.add_argument("--part", choices=PARTS)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.part:
        sys.path.insert(0, str(a.xl.resolve()))
        print(json.dumps(record(a.part)))
        return
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    with ThreadPoolExecutor() as ex:
        recs = dict(zip(PARTS, ex.map(lambda p: run(p, a.xl.resolve()), PARTS)))
    if a.write:
        git = lambda *x: subprocess.run(["git", "-C", str(HERE), *x], capture_output=True, text=True, check=True).stdout  # noqa: E731
        if git("status", "--porcelain", "--", *(str(HERE.parent / x) for x in ("xl", "run_mandate.py"))).strip():
            raise SystemExit("the search's code has uncommitted changes: a golden record names a commit")
        FILE.write_text(json.dumps(dict(commit=git("rev-parse", "HEAD").strip(), host=host(), records=recs),
                                   indent=1, sort_keys=True) + "\n")
    print({p: len(r) for p, r in recs.items()})


if __name__ == "__main__":
    main()
