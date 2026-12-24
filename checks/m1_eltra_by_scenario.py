#!/usr/bin/env python
"""What ELTRA predicts, inside each scenario and pooled (external review of 2026-12-24, R4).

Post hoc and descriptive. CPU inference with the 20 encoders of the primary campaign, as trained: no
parameter and no normalizer is updated, and the test split is not touched.

Sample: the 4,096 validation windows of run_campaign.py (the campaign's own diagnostics), the
same for the 20 encoders; windows can overlap. The script first checks that it reproduces the R^2
and the regime accuracy that the campaign stored. Second sample: another 4,096 windows from 512 new paths
of the same simulator (the review's key, 20261224), for the sign of the within-scenario values.

Definitions. R^2 of a group = 1 - sum of squared errors / sum of squared deviations from the group's own
mean, per encoder, then averaged over the 20 encoders. After affine recalibration = squared
correlation, i.e. the R^2 of the best straight line of the forecast fitted on the same windows:
a level or scale error of the forecast cannot lower it. Share between scenarios = 1 - within /
total sum of squares. The group means use labels that no agent observes.

Ported from verifica/diagnostica.py and verifica/validazione.py of the external review (branch
codex/hrl-v2-review-2026-12-24) and from the counter-review's r4_check.py
(docs/review/2026-12-24-hrl-v2-oracle/).

Not run by checks/run_all.sh: it needs the release archive (139 MB; never committed).

usage (repository root, CPU, about a minute):
    gh release download m1-campaign-2026-12-18 -p 'm1-campaign-2026-12-18-raw.tar.gz' -D <release-dir>
    UV_PROJECT_ENVIRONMENT=/tmp/m1venv uv run --project experiments/m1 python -I \
        checks/m1_eltra_by_scenario.py <release-dir>
Writes checks/m1_eltra_by_scenario.out.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import tarfile
from collections import namedtuple
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "m1"))

import jax  # noqa: E402
import numpy as np  # noqa: E402
import run_campaign as rc  # noqa: E402

NAME = "m1-campaign-2026-12-18-raw.tar.gz"
archive = Path(sys.argv[1]) / NAME
want = {n.lstrip("*"): h for h, n in (x.split() for x in
        (ROOT / "results/m1/m1-campaign-raw-SHA256SUMS").read_text().splitlines())}[NAME]
with archive.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != want:
        raise SystemExit(f"SHA256 mismatch for {NAME}")


class Reader(pickle.Unpickler):
    """Reads NumPy arrays and the release's two containers, and refuses any other class."""
    classes = {
        ("m1.market", "Normalizer"): namedtuple("Normalizer", "mu sd"),
        ("m1.eltra", "EltraState"): namedtuple("EltraState", "params feat_mu feat_sd y_mu y_sd conf_sd"),
        ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}

    def find_class(self, module, name):
        return self.classes[module, name]


lines: list[str] = []


def say(s: str = "") -> None:
    lines.append(s)


sc, setup = rc.build("full", dict(seeds=20, cost_scale=1.0))
cfg, N, K = sc.eltra, 4096, 20
names = [s.name for s in rc.SCENARIOS]
states, diag = {}, {}
with tarfile.open(archive, "r|gz") as f:
    for member in f:
        if member.isfile() and Path(member.name).name.startswith("eltra_shard"):
            row = Reader(f.extractfile(member)).load()
            for i, seed in enumerate(row["seeds"]):
                states[seed] = rc.E.EltraState(*rc.take(row["states"], i))
                diag[seed] = {k: float(x) for k, x in row["diag"][i].items()}
if sorted(states) != list(range(K)):
    raise SystemExit("20 encoders expected")


@jax.jit
def predict(state, windows):
    out = jax.vmap(lambda win: rc.E.skb_outputs(state, win, cfg.n_regimes))(windows)
    return out[:, :2] * state.y_sd + state.y_mu, out[:, 2:2 + cfg.n_regimes].argmax(-1)


def r2(pred, real):
    return 1 - np.mean((real - pred) ** 2, -1) / real.var()


def corr(pred, real):
    return np.array([np.corrcoef(x, real)[0, 1] for x in np.atleast_2d(pred)])


def sample(key):
    """The windows drawn by eltra.evaluate for a bank made from `key` (run_campaign.py)."""
    n = cfg.calib_paths
    ids = np.asarray(jax.random.randint(jax.random.split(key)[0], (n,), 0, len(names)))
    bank = rc.M.make_eltra_bank(key, n, setup.sim, setup.scen, sc.env, cfg)
    wk = jax.random.PRNGKey(5)
    w, y, reg = rc.E._sample(bank, wk, N, cfg.window)
    kp, kt = jax.random.split(wk)
    path = np.asarray(jax.random.randint(kp, (N,), 0, n))
    # the labels are right: the paths simulated again with `ids` give the same targets at (path, t),
    # the same regimes, and the 48-hour estimate as the sd of the last 48 log returns
    t = np.asarray(jax.random.randint(kt, (N,), bank.lo, bank.hi + 1))
    again = rc.M.simulate_scenarios(jax.random.split(key)[1], setup.sim, setup.scen, ids, rc.M.n_bars(sc.env) + cfg.target_horizon)
    r = np.diff(np.log(np.asarray(again.close, float)), axis=1)  # r[p, i] is the return of bar i + 1
    ahead = np.stack([r[p, i:i + cfg.target_horizon] for p, i in zip(path, t)])
    past = np.stack([r[p, i - 48:i] for p, i in zip(path, t)])
    if not (np.allclose(ahead.sum(1), y[:, 0], atol=1e-5) and np.allclose(ahead.std(1, ddof=1), y[:, 1], atol=1e-5)
            and np.array_equal(np.asarray(again.regime)[path, t], reg)
            and min(np.abs(past.std(1, ddof=d) - np.asarray(w[:, -1, 10])).max() for d in (0, 1)) < 1e-5):
        raise SystemExit("the reconstructed windows are not those of the bank")
    out = [predict(states[k], w) for k in range(K)]
    return (np.stack([np.asarray(o[0], float) for o in out]), np.stack([np.asarray(o[1]) for o in out]),
            np.asarray(y, float), np.asarray(reg), ids[path], np.asarray(w[:, -1, 10], float))


def groups(scen):
    return [(n, scen == i) for i, n in enumerate(names)] + [("pooled", np.ones(N, bool))]


say("ELTRA of the primary campaign, 20 encoders, 4,096 windows, mean over encoders. Post hoc, descriptive.")
val_key = jax.random.fold_in(rc.M.split_key(jax.random.PRNGKey(rc.CAMPAIGN_SEED), "validation"), 1000)
pred, cls, y, reg, scen, hist = sample(val_key)
acc = (cls == reg).mean(1)
for k in range(K):
    for a, b, tol in ((r2(pred[k, :, 0], y[:, 0]), diag[k]["r2_return"], 1e-3),
                      (r2(pred[k, :, 1], y[:, 1]), diag[k]["r2_vol"], 1e-3), (acc[k], diag[k]["regime_accuracy"], 1e-3)):
        if abs(a - b) > tol:
            raise SystemExit(f"encoder {k}: {a} against the stored {b}")
say("the campaign's stored diagnostics are reproduced for every encoder (within 0.001); targets, regimes, scenario labels and "
    "the 48-hour estimate are recomputed from the paths")
say()
say("1. VALIDATION WINDOWS OF THE CAMPAIGN")
say("   ret = 24-hour log return ahead, vol = standard deviation of the 24 hourly log returns ahead")
say(f"   {'group':<9}{'n':>5}{'R2 ret':>8}{'R2 vol':>8}{'>=0':>4}{'corr vol':>10}{'R2 vol recal.':>15}{'corr ret':>10}"
    f"{'48h est. R2':>13}{'48h corr':>10}{'vol by regime':>15}")
for name, g in groups(scen):
    t, e = y[g], pred[:, g]
    c = corr(e[:, :, 1], t[:, 1])
    v = t[:, 1]
    within = sum(((v[reg[g] == r] - v[reg[g] == r].mean()) ** 2).sum() for r in np.unique(reg[g]))
    share = 100 * (1 - within / ((v - v.mean()) ** 2).sum())
    rv = r2(e[:, :, 1], v)
    say(f"   {name:<9}{g.sum():>5}{r2(e[:, :, 0], t[:, 0]).mean():>+8.3f}{rv.mean():>+8.3f}{int((rv >= 0).sum()):>4}"
        f"{c.mean():>+10.3f}{(c ** 2).mean():>15.3f}{corr(e[:, :, 0], t[:, 0]).mean():>+10.3f}"
        f"{r2(hist[g], v):>+13.3f}{corr(hist[g], v)[0]:>+10.3f}{f'{share:.1f}%':>15}")
say("   >=0: encoders of 20 with an R2 of volatility that is not negative. 48h est.: standard deviation of the last 48 hourly returns.")
say("   vol by regime: share of the variance of the volatility target between the true current regimes")
means = np.array([y[scen == i, 1].mean() for i in range(5)])
say(f"   share of the variance of the volatility target between the five scenarios: "
    f"{100 * (1 - np.mean((y[:, 1] - means[scen]) ** 2) / y[:, 1].var()):.1f}%")
rr = r2(pred[:, :, 0], y[:, 0])
say(f"   R2 of the return, pooled: {rr.min():+.3f} to {rr.max():+.3f}, positive for {(rr > 0).sum()} of 20 encoders")
say(f"   current regime: accuracy {100 * acc.mean():.1f}% ({100 * acc.min():.1f} to {100 * acc.max():.1f}), majority class "
    f"{100 * np.bincount(reg).max() / N:.1f}%")
say()
say("2. SECOND SAMPLE, new paths of the same simulator (key 20261224)")
pred, cls, y, reg, scen, hist = sample(jax.random.PRNGKey(20261224))
for name, g in groups(scen):
    c, rv = corr(pred[:, g, 1], y[g, 1]), r2(pred[:, g, 1], y[g, 1])
    say(f"   {name:<9}{g.sum():>5}  R2 ret {r2(pred[:, g, 0], y[g, 0]).mean():+.3f}  R2 vol {rv.mean():+.3f} "
        f"(positive in {(rv > 0).sum()} of 20)  corr vol {c.mean():+.3f}  recalibrated R2 {(c ** 2).mean():.3f}")

(ROOT / "checks" / "m1_eltra_by_scenario.out").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
