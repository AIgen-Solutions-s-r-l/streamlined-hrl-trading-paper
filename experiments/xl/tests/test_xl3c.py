"""`run_xl.py --experiment xl3c`: XL-3 (c) alone, from a finished campaign's xl1, xl2 and xl3
directories, on a development-only copy of a synthetic panel (no market data needed).

The campaign directories are fakes at smoke scale: ELTRA states and policies freshly initialised
(not trained), one simulator unit per policy. The test checks the wiring, not any number: the
policies of XL-2 and of XL-3 (b) are consolidated over shard files, the filter arm is not
replayed, the baselines are, the dependencies' files are left byte-identical, the output
directory is bound to the panel it replayed, and the run refuses a panel that is not a
development-only copy. NOT A RESULT.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from envs_real import data as D
from envs_real import dev_copy as DC
from m1 import eltra as ME
from xl import arms as A
from xl import campaign as C
from xl.config import N_FEATURES, SCALES, eltra_cfg, run_cfg

_spec = importlib.util.spec_from_file_location(
    "envs_real_test_dev_cut_xl3c",
    Path(__file__).resolve().parents[2] / "envs_real" / "tests" / "test_dev_cut.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

SC = SCALES["smoke"]


def _finished(d: Path, exp: str, nshards: int) -> None:
    (d / "raw").mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(dict(experiment=exp, scale=SC.name,
                                                     nshards=nshards, deps={})))
    for k in range(nshards):
        (d / "raw" / f"done_shard{k}").write_text("x")
    (d / "raw" / "merged").write_text("x")


def _policy(arm: str, seeds: list[int]):
    rc = run_cfg(SC, "m", False)
    keys = jax.numpy.stack([jax.random.PRNGKey(100 + s) for s in seeds])
    params, _ = jax.vmap(A.make_init(A.ARMS[arm], rc, 20))(keys, jax.numpy.full(len(seeds), 3e-4))
    return C.to_np(params)


def _episodes(v: float, n: int = 3) -> dict:
    return {"net_return": np.full(n, v), "gross": np.full(n, 0.1), "turnover": np.full(n, 0.2)}


def _campaign(root: Path) -> dict:
    xl1, xl2, xl3 = root / "xl1", root / "xl2", root / "xl3"
    _finished(xl1, "xl1", 1)
    _finished(xl2, "xl2", 2)
    _finished(xl3, "xl3", 2)
    for h, T in ((64, 24), (128, 72), (256, 168)):
        ecfg = eltra_cfg(h, T)
        st = ME.EltraState(ME.init_params(jax.random.PRNGKey(h), ecfg), np.zeros(N_FEATURES),
                           np.ones(N_FEATURES), np.zeros(2), np.ones(2), np.ones(()))
        C.save(dict(state=tuple(st)), xl1 / "raw" / f"xl1_{C.eltra_name(h, T)}_shard0.pkl")
    C.save(dict(mu=np.zeros(N_FEATURES), sd=np.ones(N_FEATURES)), xl1 / "raw" / "norm.pkl")
    # XL-2: seed 0 in shard 0, seed 1 in shard 1 (consolidated by label); the filter arm
    for k, seeds in ((0, [0]), (1, [1])):
        for label, arm, e in (("hrl2@h64T24", "hrl2", "h64T24_s0_vol"),
                              ("hrl2_filter@h64T24", "hrl2_filter", "h64T24_s0_vol")):
            C.save(dict(label=label, arm=arm, preset="m", mode="hourly", seeds=seeds, eltra=e,
                        params=_policy(arm, seeds)),
                   xl2 / "raw" / f"xl2_{label}_m_hourly_shard{k}.pkl")
    # XL-3: (b) both seeds in shard 0; (a) and a baseline in the simulator's base condition
    C.save(dict(label="hrl2_no_eltra_stress", arm="hrl2_no_eltra", preset="m", mode="hourly",
                seeds=[0, 1], eltra=None, params=_policy("hrl2_no_eltra", [0, 1]),
                eval={(s, "eval0", "base"): _episodes(0.0) for s in (0, 1)}),
           xl3 / "raw" / "xl3b_hrl2_no_eltra_stress_m_hourly_shard0.pkl")
    C.save(dict(label="hrl2@h64T24", arm="hrl2", eltra="h64T24_s0_vol", seeds=[0, 1],
                eval={(s, "eval0", "base"): _episodes(0.01 * (s + 1)) for s in (0, 1)}),
           xl3 / "raw" / "xl3a_hrl2@h64T24_shard0.pkl")
    C.save(dict(label="cash", eval={(0, "eval0", "base"): _episodes(0.0)}),
           xl3 / "raw" / "xl3base_cash_shard0.pkl")
    return dict(xl1=xl1, xl2=xl2, xl3=xl3)


def _digest(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def dev_copy(tmp_path_factory):
    panel = _mod.write_panel(tmp_path_factory.mktemp("panel"))
    copy = tmp_path_factory.mktemp("copy") / "dev"
    DC.write_copy(copy, panel, log=lambda *_: None)
    return panel, copy


def test_xl3c_alone_from_a_finished_campaign(tmp_path, monkeypatch, dev_copy):
    import run_xl as R  # noqa: PLC0415
    panel, copy = dev_copy
    deps = _campaign(tmp_path / "campaign")
    before = _digest(tmp_path / "campaign")
    args = argparse.Namespace(stage="all", scale="smoke", cells=None, no_real=False)
    monkeypatch.delenv("SHARD", raising=False)
    monkeypatch.delenv("NSHARDS", raising=False)

    # not a development-only run: refused before anything is read
    monkeypatch.setenv("HRL_DATA_DIR", str(copy))
    monkeypatch.delenv(D.DEV_ONLY_ENV, raising=False)
    with pytest.raises(SystemExit, match="HRL_DEV_ONLY"):
        R.run_one("xl3c", args, tmp_path / "refused", deps, None)
    # the full (synthetic) panel with HRL_DEV_ONLY=1: refused by envs_real's loader
    monkeypatch.setenv(D.DEV_ONLY_ENV, "1")
    monkeypatch.setenv("HRL_DATA_DIR", str(panel))
    with pytest.raises((Exception, SystemExit)):
        R.run_one("xl3c", args, tmp_path / "refused-full", deps, None)

    monkeypatch.setenv("HRL_DATA_DIR", str(copy))
    out = tmp_path / "xl3c"
    R.run_one("xl3c", args, out, deps, None)
    S = json.loads((out / "summary.json").read_text())
    real = S["real"]
    assert set(real) == {"hrl2@h64T24", "hrl2_no_eltra_stress"} | set(R.BL.BASELINES)
    starts = S["real_source"]["starts"]
    assert len(starts) == 2 and S["real_source"]["dev_source"] == "dev_copy"
    folds = sorted({f"fold{f}" for f, _ in starts})
    # both seeds of the XL-2 policy (two shard files) and of the stress policy, per fold
    for lab in ("hrl2@h64T24", "hrl2_no_eltra_stress"):
        assert sorted(real[lab]) == sorted(f"{s}|{f}" for s in (0, 1) for f in folds)
    assert all(np.isfinite(u["net_return"]) for v in real.values() for u in v.values())
    md = (out / "summary.md").read_text()
    assert "| hrl2@h64T24 | 4 |" in md and "Sim-to-real" in md
    m = json.loads((out / "manifest.json").read_text())
    assert m["experiment"] == "xl3c" and m["dev_only"] == "1"
    assert m["data_dir"] == str(copy.resolve())
    assert _digest(tmp_path / "campaign") == before  # the campaign's files are only read
    # the same directory cannot be reused with another panel
    monkeypatch.setenv("HRL_DATA_DIR", str(panel))
    with pytest.raises(SystemExit, match="refusing"):
        R.check_manifest(out, "xl3c", SC, 1, args, deps)
