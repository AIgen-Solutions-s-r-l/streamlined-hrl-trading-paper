#!/usr/bin/env python
"""M1 results: an independent recomputation of the selection and the merge outputs of the three
frozen campaigns of 2026-12-18 from their raw outputs (GitHub release `m1-campaign-2026-12-18`),
with the frozen code, compared with the campaigns' original files.

The originals (selection.json, per_seed.json, analysis.json, accounting.json, summary.md,
config.json, logs) are in `results/m1/` (branch `data/m1-campaign`, commit 90d88e8, restored in
v2; `results/m1/CAMPAIGN-2026-12-18.md`). They were first left out of the repository by
`results/.gitignore`, and PR #37 recomputed them with this script; they are not lost. The script is
kept as a check: it never writes into `results/m1/`; its output goes to a separate directory
(default `checks/m1_recomputed/`, not committed) and it then compares each file with the original.
Both steps recomputed here are deterministic functions of the raw files:

  selection  `run_campaign.select_configs`: reads only the validation rows of train_<arm>*.pkl.
  merge      `run_campaign.merge_and_summarize`: reads the test outputs already in test_shard*.pkl
             (per-episode metrics of the selected configurations and of the rules) and the
             throughput files. It evaluates nothing: no policy is run and no test episode is
             generated. Its bootstrap has a fixed seed (analysis.crossed_bootstrap, seed=0).

The one non-deterministic part of the merge, the batch-1 latency microbenchmark on the campaign
GPU (protocol Sec. 7, 9), cannot be reproduced on another device and is not re-measured: it is
replaced by NaN. Expected comparison with the originals: analysis.json, per_seed.json,
selection.json and throughput.json identical; accounting.json equal except the latency fields;
summary.md equal except the `commit` and `devices` lines and the latency column.

No phase of the campaign (A, B) is run: nothing is trained and the test split is not evaluated.

usage (from the repository root, CPU only, any directory outside experiments/ for the venv):
    UV_PROJECT_ENVIRONMENT=/tmp/m1venv uv sync --project experiments/m1
    gh release download m1-campaign-2026-12-18 -D <release-dir>
    UV_PROJECT_ENVIRONMENT=/tmp/m1venv uv run --project experiments/m1 python -I \
        checks/m1_results.py <release-dir> [<recompute-dir>] > checks/m1_results.out
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "m1"))

import run_campaign as RC  # noqa: E402  (frozen code, tag m1-protocol-frozen)
from m1 import analysis  # noqa: E402

RUNS = {"m1-campaign-2026-12-18": 1.0, "m1-campaign-2026-12-18-cost0.5": 0.5,
        "m1-campaign-2026-12-18-cost2": 2.0}
FROZEN_COMMIT = "a171847b091bae8992c8cf44ba2a50a27477443d"  # tag m1-protocol-frozen^{commit}
LEARNED = ["hrl2", "hrl3", "flat", "hrl2_no_eltra", "hrl2_no_skb"]
OUTPUTS = ["selection.json", "per_seed.json", "analysis.json", "accounting.json",
           "throughput.json", "summary.md"]


def verify(release: Path) -> dict:
    sums = {}
    for line in (release / "SHA256SUMS").read_text().splitlines():
        h, name = line.split()
        name = name.lstrip("*")
        got = hashlib.sha256((release / name).read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"SHA256 mismatch for {name}")
        sums[name] = h
    return sums


def no_latency(*_a, **_k):
    nan = float("nan")
    return dict(p50_us=nan, p95_us=nan, p99_us=nan, not_measured=True)


def t_interval(x: np.ndarray) -> tuple[float, float, float]:
    r = analysis.paired_t(np.asarray(x, float))
    return r["mean"], r["ci_low"], r["ci_high"]


def pp(x: float, nd: int = 3) -> str:
    return "nan" if not np.isfinite(x) else f"{100 * x:+.{nd}f}"


def compare_with_original(run: str, new: Path, orig: Path) -> None:
    """Report, file by file, whether the recomputation equals the original byte for byte."""
    print(f"\ncomparison with the originals in {orig}:")
    for f in OUTPUTS:
        o, n = orig / f, new / f
        if not o.exists():
            print(f"  {f:16s} original not present")
        else:
            print(f"  {f:16s} " + ("identical" if o.read_bytes() == n.read_bytes() else "DIFFERS"))


def main() -> None:
    release = Path(sys.argv[1])
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "checks" / "m1_recomputed"
    originals = ROOT / "results" / "m1"
    if dest.resolve() == originals.resolve():
        raise SystemExit("refusing to write over the original campaign files in results/m1")
    sums = verify(release)
    print("# M1 results recomputed from release m1-campaign-2026-12-18 (frozen code)")
    print(f"release SHA256 verified: {sorted(sums)}")
    RC.latency = no_latency  # the only device-dependent step of the merge; not re-measured
    for run, cs in RUNS.items():
        tgz = release / f"{run}-raw.tar.gz"
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(tgz) as tf:
                tf.extractall(tmp, filter="data")
            out = Path(tmp) / run
            (out / "logs").mkdir(exist_ok=True)
            sc, setup = RC.build("full", dict(seeds=20, cost_scale=cs))
            assert setup.cost.cost_multiplier == cs
            sel = RC.select_configs(out, list(RC.A.ARMS))
            tags = sorted((p.name[len("test"):-len(".pkl")]
                           for p in (out / "raw").glob("test_shard*.pkl")),
                          key=lambda t: int(t[len("_shard"):]))
            assert len(tags) == 20, tags
            meta = dict(git=dict(commit=f"{FROZEN_COMMIT} (recomputed, see PROVENANCE.md)",
                                 dirty=False),
                        devices=dict(device_kinds=["n/a: merge recomputed on CPU"], n_devices=0),
                        cost=dict(cost_multiplier=cs))
            RC.merge_and_summarize(sc, setup, out, list(RC.A.ARMS), tags, meta)
            d = dest / run
            d.mkdir(parents=True, exist_ok=True)
            for f in OUTPUTS:
                shutil.copy(out / f, d / f)
            compare_with_original(run, d, originals / run)

            # ---- report -------------------------------------------------------------------
            an = json.loads((out / "analysis.json").read_text())
            per = json.loads((out / "per_seed.json").read_text())
            print(f"\n## {run}  (cost x {cs:g}; "
                  f"{'confirmatory' if cs == 1.0 else 'secondary, descriptive p-values'})")
            print(f"test shards: {len(tags)}; imputed non-finite episodes: "
                  f"{sum(an['imputed_episodes'].values())}")
            print("\nselection (validation only): arm lr | validation mean primary per lr (pp)")
            for a in LEARNED:
                v = sel[a]["validation_mean_primary"]
                print(f"  {a:14s} {sel[a]['lr']:.0e} | "
                      + "  ".join(f"cfg{c}: {pp(v[c])}" for c in sorted(v, key=int)))
            print("\nvalidation sanity (Sec. 11), selected config, per-seed mean over validation "
                  "episodes; cash = 0 by construction")
            print("  arm            mean pp   95% t-CI over seeds     mean weight  turnover  "
                  "seeds>0")
            for a in LEARNED:
                rows = []
                for p in sorted((out / "raw").glob(f"train_{a}_shard*.pkl")):
                    rows += [r for r in RC.load(p)["validation"] if r["config"] == sel[a]["config"]]
                x = np.array([r["net_return"] if np.isfinite(r["net_return"]) else -1.0
                              for r in rows])
                m, lo, hi = t_interval(x)
                print(f"  {a:14s} {pp(m):>8s}  [{pp(lo)}, {pp(hi)}]   "
                      f"{np.mean([r['mean_weight'] for r in rows]):.3f}        "
                      f"{np.mean([r['turnover'] for r in rows]):.3f}     "
                      f"{int((x > 0).sum())}/{len(x)}")
            print("\ntest, all scenarios: mean over seeds (sd) of the per-seed mean")
            print("  method              net pp            weight          turnover   "
                  "max DD %   IS bps")
            methods = sorted({r["method"] for r in per})
            for m_ in methods:
                rs = [r for r in per if r["method"] == m_ and r["scenario"] == "all"]
                f = {k: np.array([r[k] for r in rs]) for k in
                     ("net_return", "mean_weight", "turnover", "max_drawdown", "is_bps")}
                print(f"  {m_:18s} {pp(f['net_return'].mean()):>8s} ({100 * f['net_return'].std(ddof=1):.3f})"
                      f"  {f['mean_weight'].mean():.3f} [{f['mean_weight'].min():.3f},"
                      f"{f['mean_weight'].max():.3f}]  {f['turnover'].mean():7.2f}  "
                      f"{100 * f['max_drawdown'].mean():7.2f}  {f['is_bps'].mean():8.2f}")
            print("\ndeclared comparisons (H1-H5), diff in pp of 30-day net return")
            for c in an["comparisons"]:
                p = c["noninferiority"]["p"] if c["kind"] == "noninferiority" else c["p"]
                b = c["bootstrap"]
                ex = " / ".join(f"{e['mean_weight']['mean']:.3f}" for e in c["exposure"].values())
                tu = " / ".join(f"{e['turnover']['mean']:.2f}" for e in c["exposure"].values())
                extra = ""
                if c["kind"] == "noninferiority":
                    extra = f" lower95(1-sided) {pp(c['noninferiority']['lower_95_one_sided'])}"
                print(f"  {c['comparison']:24s} {c['kind']:15s} mean {pp(c['mean'])} "
                      f"t-CI [{pp(c['ci_low'])}, {pp(c['ci_high'])}] "
                      f"boot [{pp(b['ci_low'])}, {pp(b['ci_high'])}] "
                      f"sd {100 * c['sd']:.4f} p {p:.3g} p_holm {c['p_holm']:.3g}{extra} "
                      f"| weight {ex} | turnover {tu}")

            # ---- exploratory (outside the protocol's family; labelled so in docs) ----------
            print("\nEXPLORATORY, not in the protocol's family: each learned arm minus cash on "
                  "test (cash = 0), same statistics as the declared comparisons, no adjustment")
            tests = [RC.load(out / "raw" / f"test{t}.pkl") for t in tags]
            res = {m_: {} for m_ in tests[0]["results"]}
            for t in tests:
                for m_ in res:
                    res[m_].update(t["results"][m_])
            seeds = sorted(res["hrl2"])
            scen = tests[0]["scenario_ids"]
            ep = {m_: np.stack([res[m_][s]["net_return"] for s in seeds]) for m_ in res}
            for a in LEARNED:
                r = analysis.paired_t(ep[a].mean(1) - ep["cash"].mean(1))
                b = analysis.crossed_bootstrap(ep[a], ep["cash"], scen)
                print(f"  {a:14s} mean {pp(r['mean'])} t-CI [{pp(r['ci_low'])}, "
                      f"{pp(r['ci_high'])}] boot [{pp(b['ci_low'])}, {pp(b['ci_high'])}] "
                      f"p {r['p']:.3g} seeds>0 {int((ep[a].mean(1) > 0).sum())}/{len(seeds)}")
            print("\nEXPLORATORY: per-seed paired difference vs per-seed difference in mean weight "
                  "(A minus B), Pearson r over seeds and OLS slope (pp per unit of weight)")
            w = {m_: np.array([res[m_][s]["mean_weight"].mean() for s in seeds]) for m_ in res}
            for a, b_, _k in RC.FAMILY:
                dy = ep[a].mean(1) - ep[b_].mean(1)
                dx = w[a] - w[b_]
                if np.std(dx) == 0 or np.std(dy) == 0:
                    print(f"  {a} vs {b_}: weight difference constant over seeds")
                    continue
                r_ = float(np.corrcoef(dx, dy)[0, 1])
                slope, icpt = np.polyfit(dx, dy, 1)
                print(f"  {a + ' vs ' + b_:24s} r {r_:+.2f}  slope {100 * slope:+.3f} pp  "
                      f"intercept {pp(icpt)} pp  (weight diff range [{dx.min():+.3f}, "
                      f"{dx.max():+.3f}])")
            print("\nEXPLORATORY: per-scenario test net return (pp), mean over seeds")
            names = [s_.name for s_ in RC.SCENARIOS]
            print("  method            " + " ".join(f"{n:>9s}" for n in names))
            for m_ in ["hrl2", "hrl3", "flat", "hrl2_no_eltra", "hrl2_no_skb", "buy_and_hold",
                       "mean_reversion_z2", "random"]:
                print(f"  {m_:17s} " + " ".join(
                    f"{pp(ep[m_][:, scen == k].mean(), 3):>9s}" for k in range(len(names))))


if __name__ == "__main__":
    main()
