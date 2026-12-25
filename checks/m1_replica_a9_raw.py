#!/usr/bin/env python
"""Amendment A9 item 5 read from the raw episodes of the six M1 runs (issue #95): the part of the
check of the replications that needs two GitHub releases. checks/m1_replica_a9.py reads the
committed files and prints the full tables; the criteria (a) to (d) are the same function.

For each campaign and its replica, from raw/ of the release archives:
  0. the archives against the committed SHA-256 sums;
  1. the integrity check of A9 item 4: the seven methods without training, per episode, value by
     value, no tolerance. It is done first, and the script stops if any value differs;
  2. the selection of the learning rates (run_campaign.select_configs on the validation rows);
  3. the endpoints with Section 12's imputation (a non-finite net return counts as -100%), the
     number of imputed episodes and of non-finite exposures and turnovers; the criteria; and the
     agreement of the committed per_seed.json and analysis.json with the episodes, bootstrap included;
  4. ELTRA's diagnostics by scenario: the original's encoders on the original's bars, the replica's
     encoders on the consistent bars, on the same validation windows (same paths and hours, same
     targets). CPU inference with trained encoders; nothing is trained and no test path is generated.

Not run by checks/run_all.sh: it needs the releases (430 MB each; never committed).

usage (repository root, CPU, a few minutes, about 4 GB of temporary space):
    gh release download m1-campaign-2026-12-18 -D <originals-dir>
    gh release download m1-replica-a9-2026-12-25 -D <replicas-dir>
    UV_PROJECT_ENVIRONMENT=/tmp/m1venv uv run --project experiments/m1 python -I \\
        checks/m1_replica_a9_raw.py <originals-dir> <replicas-dir>
Writes checks/m1_replica_a9_raw.out.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments" / "m1"), str(ROOT / "checks")]

import jax  # noqa: E402
import numpy as np  # noqa: E402
import run_campaign as RC  # noqa: E402
from m1 import analysis  # noqa: E402

import m1_replica_a9 as A9  # noqa: E402

RULES = ("buy_and_hold", "ma_5_20", "ma_10_50", "mean_reversion_z2", "momentum_12h", "random", "cash")
lines: list[str] = []


def say(s: str = "") -> None:
    lines.append(s)
    print(s, flush=True)


def unpack(archive: Path, sums: Path, to: Path) -> Path:
    want = {n.lstrip("*"): h for h, n in (x.split() for x in sums.read_text().splitlines())}[archive.name]
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != want:
            raise SystemExit(f"SHA256 mismatch for {archive.name}")
    with tarfile.open(archive) as f:
        f.extractall(to, filter="data")
    return to / archive.name.removeprefix("m1-" if "replica" in archive.name else "").removesuffix("-raw.tar.gz")


def tests(run: Path, bars: str) -> tuple[list[dict], np.ndarray]:
    """The results of the 20 test files, not looked at, and the scenario of each episode."""
    files = [RC.load(run / "raw" / f"test_shard{s}.pkl") for s in range(A9.N)]
    for s, t in enumerate(files):
        assert t["seeds"] == [s] and t.get("bars", "v1") == bars
        assert np.array_equal(t["scenario_ids"], files[0]["scenario_ids"])
    return [t["results"] for t in files], np.asarray(files[0]["scenario_ids"])


def arrays(res: list[dict], methods) -> dict:
    """{method: {metric: [seed, episode]}} of the given methods only (A9 item 4 reads seven)."""
    return {m: {k: np.stack([r[m][s][k] for s, r in enumerate(res)]) for k in res[0][m][0]} for m in methods}


def integrity(o: dict, r: dict) -> None:
    """A9 item 4. Counted per method, seed and metric, as the operator's a9_integrity.py does."""
    n = bad = 0
    for m in RULES:
        assert sorted(o[m]) == sorted(r[m])
        for k in o[m]:
            for s in range(A9.N):
                n += 1
                bad += not np.array_equal(o[m][k][s], r[m][k][s], equal_nan=True)
    say(f"   integrity (item 4): {n} arrays of the seven methods without training compared value by value, {bad} different: "
        f"{'passed' if not bad else 'FAILED'}")
    if bad:
        raise SystemExit("the replica is invalid (A9 item 4): nothing else is read")


def endpoints(run: dict, scen: np.ndarray, committed: dict, name: str) -> dict[str, np.ndarray]:
    """Endpoints in pp from the episodes, and their agreement with the committed merged files."""
    ep = {m: np.where(np.isfinite(x["net_return"]), x["net_return"], -1.0) for m, x in run.items()}
    net = {m: 100 * e.mean(1) for m, e in ep.items()}
    imputed = sum(int((~np.isfinite(x["net_return"])).sum()) for x in run.values())
    other = sum(int((~np.isfinite(x[k])).sum()) for x in run.values() for k in ("mean_weight", "turnover"))
    assert ep["hrl2"].shape == (A9.N, 5120)
    say(f"   {name}: imputed episodes {imputed} of {sum(e.size for e in ep.values())}, non-finite exposures or turnovers {other}")
    if imputed or other:
        raise SystemExit("A9 item 5 also asks for the numbers without the imputed episodes: not written, none existed")
    gap = max(np.abs(net[m] - committed["net"][m]).max() for m in net)
    for k, metric in (("weight", "mean_weight"), ("turnover", "turnover")):
        gap = max(gap, max(np.abs(run[m][metric].mean(1) - committed[k][m]).max() for m in run))
    fam = A9.check_analysis(dict(net=net, analysis=committed["analysis"]))  # stops on a disagreement
    boot = 0.0
    for h, a, b in A9.FAMILY:
        x = analysis.crossed_bootstrap(ep[a], ep[b], scen)
        boot = max(boot, abs(100 * x["ci_low"] - fam[h]["blo"]), abs(100 * x["ci_high"] - fam[h]["bhi"]))
    if max(gap, boot) > 1e-10:
        raise SystemExit(f"{name}: the merged files do not agree with the episodes ({gap:.2g}, {boot:.2g})")
    say(f"   {name}: per_seed.json (net return, exposure, turnover) and the bootstrap intervals agree with the episodes within 1e-10; "
        "the other statistics of analysis.json within 1e-6 relative")
    return net


def encoders(run: Path, bars: str) -> list[dict]:
    """evaluate_by_scenario of every encoder on the campaign's validation windows made with `bars`,
    after checking the numbers that the run stored."""
    sc, setup = RC.build("full", dict(seeds=A9.N, cost_scale=1.0, bars=bars))
    n = max(8, sc.eltra.calib_paths)
    key = jax.random.fold_in(RC.M.split_key(jax.random.PRNGKey(RC.CAMPAIGN_SEED), "validation"), 1000)
    bank = RC.M.make_eltra_bank(key, n, setup.sim, setup.scen, sc.env, sc.eltra)
    WINDOWS[bars] = tuple(np.asarray(x) for x in RC.E._sample(bank, jax.random.PRNGKey(5), 4096, sc.eltra.window)[1:])
    scen = RC.M.eltra_bank_scenarios(key, n, setup.scen)
    out = []
    for s in range(A9.N):
        e = RC.load(run / "raw" / f"eltra_shard{s}.pkl")
        assert e["seeds"] == [s] and e.get("bars", "v1") == bars
        d = RC.E.evaluate_by_scenario(RC.take(e["states"], 0), bank, scen, NAMES, sc.eltra, jax.random.PRNGKey(5))
        stored = e["diag_by_scenario"][0] if bars == "consistent" else {"all": e["diag"][0]}
        for g, q in stored.items():
            for k, v in q.items():
                GAPS.append(abs(float(v) - d[g][k]))
                if GAPS[-1] > 5e-3:  # GPU against CPU: a few windows change class
                    raise SystemExit(f"{run.name}, encoder {s}, {g}, {k}: {d[g][k]} against the stored {float(v)}")
        out.append(d)
    return out


NAMES = [s.name for s in RC.SCENARIOS]
WINDOWS: dict[str, tuple] = {}
GAPS: list[float] = []  # |recomputed - stored| of every diagnostic that a run stored


def main() -> None:
    dirs = [Path(x) for x in sys.argv[1:3]]
    sums = [A9.RESULTS / "m1-campaign-raw-SHA256SUMS", A9.RESULTS / "m1-replica-a9-raw-SHA256SUMS"]
    say("Amendment A9 item 5 from the raw episodes of the releases m1-campaign-2026-12-18 and m1-replica-a9-2026-12-25.")
    say("Same status as checks/m1_replica_a9.out: a sensitivity analysis; the originals stay the confirmatory results.")
    for cost, orig, repl in A9.CAMPAIGNS:
        say()
        say(f"=== COST SCALE {cost:g} ({'primary campaign' if cost == 1.0 else 'sensitivity, descriptive'}): {orig} | {repl}")
        with tempfile.TemporaryDirectory() as tmp:
            po = unpack(dirs[0] / f"{orig}-raw.tar.gz", sums[0], Path(tmp))
            pr = unpack(dirs[1] / f"m1-{repl}-raw.tar.gz", sums[1], Path(tmp))
            say("   both archives match their committed SHA-256 sums")
            (o, so), (r, sr) = tests(po, "v1"), tests(pr, "consistent")
            assert np.array_equal(so, sr)
            integrity(arrays(o, RULES), arrays(r, RULES))
            assert sorted(o[0]) == sorted(r[0]) == sorted((*RULES, *A9.ARMS))
            o, r = arrays(o, o[0]), arrays(r, r[0])
            co, cr = A9.load(orig), A9.load(repl)
            for path, bars, c, name in ((po, "v1", co, "original"), (pr, "consistent", cr, "replica")):
                lr = {m: x["lr"] for m, x in RC.select_configs(path, list(A9.ARMS), bars).items()}
                assert lr == c["lr"], (name, lr, c["lr"])
            say("   learning rates selected again from the validation rows of both runs: those of the committed selection.json")
            eo, er = endpoints(o, so, co, "original"), endpoints(r, sr, cr, "replica")
            say()
            say("   CRITERIA (a) TO (d) OF A9 ITEM 5, original -> replica, unrounded episodes")
            A9.verdict(A9.criteria(eo, er, say), cost, say)
            say()
            GAPS.clear()
            do, dr = encoders(po, "v1"), encoders(pr, "consistent")
            assert all(np.array_equal(x, y) for x, y in zip(WINDOWS["v1"], WINDOWS["consistent"], strict=True))
            say("   ELTRA ON THE 4,096 VALIDATION WINDOWS (same targets and regimes in both runs), mean over 20 encoders, original | replica")
            say(f"   the {len(GAPS)} diagnostics that the two runs stored (GPU) are reproduced on CPU within {'0.001' if max(GAPS) <= 1e-3 else '0.005'}")
            say(f"   {'':<9}{'n':>5}   " + "".join(f"{x:<18}" for x in ("R2 return", "R2 volatility", "R2 vol. >= 0", "corr volatility",
                                                                           "R2 vol. recal.", "corr return", "regime accuracy")))
            for g in [*NAMES, "all"]:
                v = lambda k, d: np.array([x[g][k] for x in d])  # noqa: B023, E731
                pair = lambda k, f: " | ".join(format(v(k, d).mean(), f) for d in (do, dr))  # noqa: B023, E731
                pos = " | ".join(str(int((v("r2_vol", d) >= 0).sum())) for d in (do, dr))
                assert do[0][g]["n_windows"] == dr[0][g]["n_windows"]
                say(f"   {'pooled' if g == 'all' else g:<9}{do[0][g]['n_windows']:>5}   " + "".join(f"{x:<18}" for x in (
                    pair("r2_return", "+.3f"), pair("r2_vol", "+.3f"), pos, pair("corr_vol", "+.3f"),
                    pair("r2_recalibrated_vol", ".3f"), pair("corr_return", "+.3f"), pair("regime_accuracy", ".3f"))))
            say("   R2 vol. >= 0: encoders of 20. recal.: squared correlation, the R2 after the best affine recalibration inside the group")
    (ROOT / "checks" / "m1_replica_a9_raw.out").write_text("\n".join(x.rstrip() for x in lines) + "\n")


if __name__ == "__main__":
    main()
