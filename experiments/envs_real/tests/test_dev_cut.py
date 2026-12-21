"""The development cut at the disk read and the development-only copy (docs/hrl-search.md,
section 8.3, item 9).

Synthetic panels on disk (no market data needed) check the mechanics; the real panel, when
present, checks that the cut loader and the copy give byte-identical arrays.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from envs_real import data as D
from envs_real import dev_copy as DC
from envs_real import m1_episodes as ME

CUT = D.dev_end_hour()
SYMS = ["AUSDT", "BUSDT", "CUSDT", "DUSDT"]  # D is first listed after the cut
FEATS = ["adv_30d", "sigma_1d_30d", "regime", "pit_rank"]


def write_panel(root: Path, T: int = CUT + 300, seed: int = 0, poison_after: int | None = None):
    """A dense panel like build.py's: A and B are monthly members, C is listed but never a
    member, D is listed and ranked only from the cut on. With `poison_after`, every value from
    that row on is replaced by noise (NaN, inf or a large number) and ranks are shuffled."""
    rng = np.random.default_rng(seed)
    N = len(SYMS)
    d = root / "panel" / "dense"
    d.mkdir(parents=True)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, (T, N)), 0))
    ep = np.zeros((T, N), np.int16)
    ep[:, 3] = -1
    ep[CUT + 10:, 3] = 0
    ep[CUT + 200:, 1] = 1  # B's second listing episode after the cut
    feat = np.zeros((T, N, len(FEATS)), np.float32)
    feat[:, :, 0] = 1e8
    feat[:, :, 1] = 0.03
    feat[:, :, 2] = rng.integers(0, 6, (T, N))
    feat[:, 0, 3] = 1
    feat[:, 1, 3] = 2
    feat[CUT + 20:, 3, 3] = 3
    arrs = {"h_features": feat, "h_episode": ep, "h_close": close.astype(np.float32),
            "h_high": (close * 1.001).astype(np.float32), "h_low": (close * 0.999).astype(np.float32),
            "h_quote_volume": np.full((T, N), 1e6, np.float32),
            "h_open": close.astype(np.float32), "h_volume": np.full((T, N), 1e4, np.float32),
            "h_trades": np.full((T, N), 10, np.float32),
            "m5_close": np.repeat(close, 12, 0).astype(np.float32),
            "m5_volume": np.full((12 * T, N), 1e3, np.float32),
            "m5_quote_volume": np.full((12 * T, N), 1e5, np.float32)}
    if poison_after is not None:
        for k, a in arrs.items():
            r = poison_after * (12 if k.startswith("m5_") else 1)
            if a.dtype == np.int16:
                a[r:] = rng.integers(-1, 3, a[r:].shape)
            else:
                noise = rng.choice(np.array([np.nan, np.inf, 1e30, -5.0], np.float32), a[r:].shape)
                a[r:] = noise
                if k == "h_features":
                    a[r:, :, 3] = np.stack([rng.permutation(N) + 1 for _ in range(T - r)])
    for k, a in arrs.items():
        np.save(d / f"{k}.npy", a)
    meta = {"symbols": SYMS, "t0": "2018-01-01T00:00:00+00:00", "n_hours": T, "n_5m": 12 * T,
            "last_month": "2026-07", "publication_lag_s": 0, "features": FEATS,
            "dense_1h": ["open", "high", "low", "close", "volume", "quote_volume", "trades"],
            "dense_5m": ["close", "volume", "quote_volume"], "top60": SYMS,
            "pit_top20_union": SYMS, "universe_sha256": "x", "manifest_sha256": "y",
            "splits_sha256": "z"}
    (d / "meta.json").write_text(json.dumps(meta))
    return root


def assert_same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, k
        assert a[k].tobytes() == b[k].tobytes(), k  # byte-identical, NaN payloads included


@pytest.fixture(scope="module")
def panels(tmp_path_factory):
    clean = write_panel(tmp_path_factory.mktemp("clean"))
    poisoned = write_panel(tmp_path_factory.mktemp("poisoned"), poison_after=CUT)
    copy = tmp_path_factory.mktemp("copy") / "dev"
    man = DC.write_copy(copy, clean, log=lambda *_: None)
    return clean, poisoned, copy, man


def test_cut_is_the_first_hour_of_unused():
    splits = json.loads(D.SPLITS.read_text())
    assert splits["segments"]["unused"][0] == "2026-07-01"
    assert D.T0_MS + CUT * D.HOUR_MS == D._ms("2026-07-01")
    assert CUT == 74472


def test_loader_stops_at_the_cut_and_drops_later_metadata(panels):
    clean, _, _, _ = panels
    host, meta = D.load_host(clean, eligibility="pit20", allow_partial=True)  # pit20_dev
    assert meta["n_hours"] == CUT and meta["n_5m"] == 12 * CUT
    assert host["feat"].shape[0] == CUT and host["mark5"].shape[0] == 12 * CUT
    assert meta["symbols"] == ["AUSDT", "BUSDT", "CUSDT"]  # D is listed only after the cut
    assert meta["pit_top20_union"] == ["AUSDT", "BUSDT"]
    assert meta["columns"] == ["AUSDT", "BUSDT"] and "top60" not in meta
    assert meta["last_month"] == "2026-06"
    # the union as built (E1's request) keeps its columns; rows stop at the cut all the same
    built, mb = D.load_host(clean, assets="pit20_union", allow_partial=True)
    assert mb["columns"] == SYMS and built["feat"].shape[:2] == (CUT, 4)
    assert not built["known"][:, 3].any() and not built["eligible"][:, 3].any()
    assert mb["pit_top20_union"] == ["AUSDT", "BUSDT"] and "DUSDT" not in mb["symbols"]
    with pytest.raises(ValueError):
        D.load_host(clean, assets="top60")
    with pytest.raises(ValueError):
        D.load_host(clean, assets=["DUSDT"], eligibility="listed")


def test_nothing_at_or_after_the_cut_is_readable(panels):
    clean, _, copy, _ = panels
    with pytest.raises(PermissionError):
        D.load_host(clean, end_hour=CUT + 1)
    with pytest.raises(PermissionError):
        D.open_panel(clean, end_hour=CUT + 1)
    dense = clean / "panel" / "dense"
    for name in ("h_close", "m5_close", "h_features"):
        with pytest.raises(PermissionError):
            D.read_rows(dense, name, CUT + 1)
    host, meta = D.load_host(clean, assets=["AUSDT"], eligibility="listed", end_hour=1000)
    assert host["feat"].shape[0] == 1000 and host["vwap5"].shape[0] == 12000
    with pytest.raises(PermissionError):
        ME.make_source(ME.EnvConfig(horizon=24, warmup=10), "development", ddir=clean,
                       end_hour=CUT + 24)


def test_rows_after_the_cut_change_nothing(panels):
    """Whatever the panel holds from the cut on (NaN, inf, shuffled ranks, other episodes), the
    loader returns the same bytes."""
    clean, poisoned, _, _ = panels
    for kw in (dict(allow_partial=True), dict(assets="pit20_union", allow_partial=True),
               dict(assets="all", eligibility="listed")):
        a, ma = D.load_host(clean, **kw)
        b, mb = D.load_host(poisoned, **kw)
        assert_same(a, b)
        assert ma == mb


def test_copy_is_byte_identical_to_the_cut_loader(panels):
    clean, _, copy, man = panels
    assert man["end_hour"] == CUT and man["columns"] == 3
    for kw in (dict(allow_partial=True), dict(assets="all", eligibility="listed"),
               dict(assets=["AUSDT", "CUSDT"], eligibility="listed", with_5m=False)):
        a, ma = D.load_host(clean, **kw)
        b, mb = D.load_host(copy, **kw)
        assert_same(a, b)
        assert ma.pop("dev_source") == "full_panel_cut" and mb.pop("dev_source") == "dev_copy"
        assert ma == mb
    dense = copy / "panel" / "dense"
    names = sorted(p.stem for p in dense.glob("*.npy"))
    assert names == sorted(DC.ARRAYS)  # h_open, h_volume, h_trades are not copied
    for p in dense.glob("*.npy"):
        a = np.load(p, mmap_mode="r")
        assert a.shape[0] == (12 if p.stem.startswith("m5_") else 1) * CUT
        assert a.shape[1] == 3
    disk = json.loads((dense / "meta.json").read_text())
    assert "DUSDT" not in json.dumps(disk) and "top60" not in disk
    assert disk[D.DEV_MARK]["end_hour"] == CUT


def test_copy_manifest_verifies_and_detects_changes(panels, tmp_path):
    _, _, copy, _ = panels
    DC.verify_copy(copy)
    bad = tmp_path / "bad"
    DC.write_copy(bad, panels[0], log=lambda *_: None)
    f = bad / "panel" / "dense" / "h_close.npy"
    b = bytearray(f.read_bytes())
    b[-1] ^= 1
    f.write_bytes(bytes(b))
    with pytest.raises(ValueError):
        DC.verify_copy(bad)
    extra = tmp_path / "extra"
    DC.write_copy(extra, panels[0], log=lambda *_: None)
    (extra / "panel" / "dense" / "h_open.npy").write_bytes(b"x")
    with pytest.raises(ValueError):
        DC.verify_copy(extra)
    with pytest.raises(FileExistsError):
        DC.write_copy(extra, panels[0], log=lambda *_: None)


def test_dev_only_mode_refuses_the_full_panel(panels, monkeypatch):
    clean, _, copy, _ = panels
    monkeypatch.setenv(D.DEV_ONLY_ENV, "1")
    with pytest.raises(PermissionError):
        D.load_host(clean, assets="all", eligibility="listed")
    D.load_host(copy, assets="all", eligibility="listed")


def test_every_panel_read_goes_through_the_cut():
    """Static guard: in envs_real and the replay modules of experiments/xl, the panel's arrays are
    opened only by data.read_rows and its metadata only by data.open_panel; nothing reads the
    committed universe files (which list monthly members after the cut)."""
    exp = Path(__file__).resolve().parents[2]
    files = sorted((exp / "envs_real").glob("*.py")) + sorted((exp / "xl" / "xl").glob("real*.py"))
    assert any(p.name == "real.py" for p in files)
    for p in files:
        src = p.read_text()
        loads = [m.start() for m in re.finditer(r"np\.load\(", src)]
        metas = [m.start() for m in re.finditer(r'"meta\.json"', src)]
        if p.name == "data.py":
            a, b = src.index("def read_rows"), src.index("def _month")
            assert len(loads) == 1 and a < loads[0] < b
            a, b = src.index("def open_panel"), src.index("def select_columns")
            assert metas and all(a < i < b for i in metas)
        elif p.name == "dev_copy.py":
            assert not loads  # reads through data.read_rows; hashes the source meta.json
        elif p.name == "real_inputs.py":
            assert len(loads) == 1 and "tab = np.load(f)" in src  # its own cache files only
            assert not metas
        else:
            assert not loads and not metas, p
        assert "universe.json" not in src and "perp_universe" not in src, p


# ------------------------------------------------------------------------------------------------
# The real panel (skipped without it)
# ------------------------------------------------------------------------------------------------
REAL = D.data_dir() / "panel" / "dense" / "meta.json"


def real_copy(tmp_path_factory) -> Path:
    """The development-only copy of the real panel: $HRL_DEV_COPY if set (verified against its
    manifest), else a fresh copy in a temporary directory."""
    import os  # noqa: PLC0415
    env = os.environ.get("HRL_DEV_COPY")
    if env:
        DC.verify_copy(Path(env))
        return Path(env)
    out = tmp_path_factory.mktemp("realcopy") / "dev"
    DC.write_copy(out, log=lambda *_: None)
    return out


@pytest.mark.skipif(not REAL.exists(), reason="real panel not built")
def test_real_copy_and_cut_loader_are_byte_identical(tmp_path_factory):
    """Every array of the replay's loaders, every development hour: the cut loader on the full
    panel and the plain loader on the copy agree byte for byte; neither has a row of 2026-H2."""
    copy = real_copy(tmp_path_factory)
    full_meta = json.loads(REAL.read_text())
    assert full_meta["n_hours"] > CUT  # the full panel does hold 2026-H2 rows
    for kw in (dict(), dict(assets="all", eligibility="listed")):
        a, ma = D.load_host(**kw)
        b, mb = D.load_host(copy, **kw)
        assert_same(a, b)
        ma.pop("dev_source"), mb.pop("dev_source")
        assert ma == mb and ma["n_hours"] == CUT and a["vwap5"].shape[0] == 12 * CUT
        del a, b
    env = ME.EnvConfig(horizon=720, warmup=217)
    sa, ia = ME.make_source(env, "train", 8)
    sb, ib = ME.make_source(env, "train", 8, ddir=copy)
    assert ia == ib
    for f in sa._fields:
        x, y = np.asarray(getattr(sa, f)), np.asarray(getattr(sb, f))
        assert x.tobytes() == y.tobytes(), f
    assert np.asarray(sa.close).shape[0] == CUT
