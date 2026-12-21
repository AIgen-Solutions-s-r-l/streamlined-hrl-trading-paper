"""The development cut at the disk read and the development-only copy (docs/hrl-search.md,
section 8.3, item 9).

Synthetic panels on disk (no market data needed) check the mechanics; the real panel, when
present, checks that the cut loader and the copy give byte-identical arrays.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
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
    # pairs: the monthly members before the cut (C is listed but never a member; D is a member
    # only after the cut): the column set reveals nothing decided after the cut
    assert meta["symbols"] == meta["pit_top20_union"] == ["AUSDT", "BUSDT"]
    assert meta["columns"] == ["AUSDT", "BUSDT"] and "top60" not in meta
    assert meta["last_month"] == "2026-06"
    assert not {"universe_sha256", "manifest_sha256"} & set(meta)  # full-period fingerprints
    # the union as built (E1's request) keeps its columns; rows stop at the cut all the same
    built, mb = D.load_host(clean, assets="pit20_union", allow_partial=True)
    assert mb["columns"] == SYMS and built["feat"].shape[:2] == (CUT, 4)
    assert not built["known"][:, 3].any() and not built["eligible"][:, 3].any()
    assert mb["pit_top20_union"] == ["AUSDT", "BUSDT"] and "DUSDT" not in mb["symbols"]
    with pytest.raises(ValueError):
        D.load_host(clean, assets="top60")
    for s in ("DUSDT", "CUSDT"):
        with pytest.raises(ValueError):
            D.load_host(clean, assets=[s], eligibility="listed")
    assert "universe_sha256" in mb  # E1's data id needs the file's fingerprints


def test_nothing_at_or_after_the_cut_is_readable(panels):
    clean, _, copy, _ = panels
    with pytest.raises(PermissionError):
        D.load_host(clean, end_hour=CUT + 1)
    with pytest.raises(PermissionError):
        D.open_panel(clean, end_hour=CUT + 1)
    dense = clean / "panel" / "dense"
    P = D.open_panel(clean)
    for name in ("h_close", "m5_close", "h_features"):
        with pytest.raises(PermissionError):
            D.read_rows(P, name, n_hours=CUT + 1)
        with pytest.raises(PermissionError):
            D._read(dense, name, CUT + 1)
    with pytest.raises(TypeError):  # arrays are read only through a validated panel
        D.read_rows(dense, "h_close")
    with pytest.raises(PermissionError):  # nor beyond the rows it was opened for
        D.read_rows(D.open_panel(clean, end_hour=100), "h_close", n_hours=101)
    host, meta = D.load_host(clean, assets=["AUSDT"], eligibility="listed", end_hour=1000)
    assert host["feat"].shape[0] == 1000 and host["vwap5"].shape[0] == 12000
    # negative, zero, narrow-integer and non-integer counts cannot reach the file's end
    for n in (-1, 0, np.int64(-3)):
        with pytest.raises((ValueError, PermissionError)):
            D.read_rows(P, "m5_close", n_hours=n)
    assert D.read_rows(P, "m5_close", n_hours=np.int16(5461)).shape[0] == 12 * 5461  # no overflow
    with pytest.raises(TypeError):
        D.read_rows(P, "h_close", n_hours=10.0)
    with pytest.raises(ValueError):
        D._read(dense, "h_close", 10, cols=[-1])
    with pytest.raises(ValueError):  # a pair that is not a development pair of the panel
        D.read_rows(P, "h_close", ["DUSDT"], n_hours=10)
    with pytest.raises(ValueError):
        D.open_panel(clean, end_hour=-5)
    for f in (-1, 9, 1.0):
        with pytest.raises((ValueError, TypeError)):
            D.segment_bounds("test", f)
    # the M1 adapter stops at its segment's end whatever end_hour asks
    src, _ = ME.make_source(ME.EnvConfig(horizon=24, warmup=10), "development", ddir=clean,
                            end_hour=CUT + 24)
    assert np.asarray(src.close).shape[0] == CUT
    b = (D.segment_bounds("train", 0)[1] - D.T0_MS) // D.HOUR_MS
    src, _ = ME.make_source(ME.EnvConfig(horizon=24, warmup=10), "train", 0, ddir=clean)
    assert np.asarray(src.close).shape[0] == b
    # a source is used only with the configuration it was admitted for
    env = ME.EnvConfig(horizon=24, warmup=10)
    src, _ = ME.make_source(env, "train", 0, ddir=clean)
    with pytest.raises(ValueError):
        ME.make_episodes(jax.random.PRNGKey(0), 2, jnp.zeros(2, jnp.int32),
                         env=ME.EnvConfig(horizon=24, warmup=9), source=src)
    with pytest.raises(ValueError):  # an ELTRA window reaching before the window's first bar
        ME.make_episodes(jax.random.PRNGKey(0), 2, jnp.zeros(2, jnp.int32), env=env,
                         ecfg=ME.EltraConfig(window=12), eltra=object(), source=src)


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
    assert man["end_hour"] == CUT and man["columns"] == 2
    for kw in (dict(allow_partial=True), dict(assets="all", eligibility="listed"),
               dict(assets=["AUSDT", "BUSDT"], eligibility="listed", with_5m=False)):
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
        assert a.shape[1] == 2
    disk = json.loads((dense / "meta.json").read_text())
    for absent in ("DUSDT", "CUSDT", "top60", "universe_sha256", "manifest_sha256"):
        assert absent not in json.dumps(disk)
    assert "source_meta_sha256" not in (copy / DC.MANIFEST).read_text()
    assert (copy.parent / "dev.source.json").exists()
    assert disk[D.DEV_MARK]["end_hour"] == CUT


def test_copy_manifest_verifies_and_detects_changes(panels, tmp_path, monkeypatch):
    _, _, copy, _ = panels
    DC.verify_copy(copy)

    def fresh(name):
        d = tmp_path / name
        DC.write_copy(d, panels[0], log=lambda *_: None)
        return d

    bad = fresh("bad")
    f = bad / "panel" / "dense" / "h_close.npy"
    b = bytearray(f.read_bytes())
    b[-1] ^= 1
    f.write_bytes(bytes(b))
    with pytest.raises(ValueError):
        DC.verify_copy(bad)
    for where in ("panel/dense/h_open.npy", "raw/backup.npy", "notes.txt"):
        extra = fresh("extra-" + where.replace("/", "-"))
        (extra / where).parent.mkdir(parents=True, exist_ok=True)
        (extra / where).write_bytes(b"x")
        with pytest.raises(ValueError):  # any file outside the manifest, anywhere in the tree
            DC.verify_copy(extra)
    with pytest.raises(FileExistsError):
        DC.write_copy(bad, panels[0], log=lambda *_: None)
    # a longer array with a manifest rewritten to match its size and shape is refused from its
    # header, before any payload byte is hashed
    big = fresh("big")
    f = big / "panel" / "dense" / "h_close.npy"
    a = np.load(f)
    np.save(f, np.concatenate([a, a[:24]]))
    man = json.loads((big / DC.MANIFEST).read_text())
    rec = man["files"]["panel/dense/h_close.npy"]
    rec.update(bytes=f.stat().st_size, shape=[a.shape[0] + 24, a.shape[1]])
    (big / DC.MANIFEST).write_text(json.dumps(man))
    monkeypatch.setattr(DC, "sha256", lambda p: (_ for _ in ()).throw(AssertionError("hashed")))
    with pytest.raises(ValueError, match="header"):
        DC.verify_copy(big)
    man["end_hour"] = CUT + 1
    (big / DC.MANIFEST).write_text(json.dumps(man))
    with pytest.raises(PermissionError):
        DC.verify_copy(big)
    monkeypatch.undo()
    # trailing bytes after a correct array, with a manifest rewritten to match: refused from
    # the header's implied size; a file declared in the manifest but outside the inventory too
    trail = fresh("trail")
    f = trail / "panel" / "dense" / "h_close.npy"
    f.write_bytes(f.read_bytes() + np.zeros(24 * 2, np.float32).tobytes())
    man = json.loads((trail / DC.MANIFEST).read_text())
    man["files"]["panel/dense/h_close.npy"]["bytes"] = f.stat().st_size
    (trail / DC.MANIFEST).write_text(json.dumps(man))
    with pytest.raises(ValueError, match="implies"):
        DC.verify_copy(trail)
    decl = fresh("declared")
    (decl / "raw").mkdir()
    (decl / "raw" / "backup.bin").write_bytes(b"x")
    man = json.loads((decl / DC.MANIFEST).read_text())
    man["files"]["raw/backup.bin"] = dict(bytes=1, sha256=DC.hashlib.sha256(b"x").hexdigest())
    (decl / DC.MANIFEST).write_text(json.dumps(man))
    with pytest.raises(ValueError, match="inventory"):
        DC.verify_copy(decl)


def test_dev_only_mode_refuses_the_full_panel(panels, monkeypatch, tmp_path):
    clean, _, copy, _ = panels
    monkeypatch.setenv(D.DEV_ONLY_ENV, "1")
    with pytest.raises(PermissionError):
        D.load_host(clean, assets="all", eligibility="listed")
    D.load_host(copy, assets="all", eligibility="listed")
    # a full panel with a forged or empty mark is refused, with or without the switch
    forged = write_panel(tmp_path / "forged")
    m = forged / "panel" / "dense" / "meta.json"
    for mark in (None, {}, {"end_hour": CUT}, {"end_hour": "74472"}):
        meta = json.loads(m.read_text())
        meta[D.DEV_MARK] = mark
        m.write_text(json.dumps(meta))
        with pytest.raises(PermissionError):
            D.open_panel(forged)
    monkeypatch.delenv(D.DEV_ONLY_ENV)
    with pytest.raises(PermissionError):
        D.open_panel(forged)


def test_panel_schema_is_checked(tmp_path):
    """The cut is an hour index from 2018-01-01 00:00 UTC: a panel with another origin, a
    publication lag, or arrays whose rows disagree with its metadata is refused."""
    for k, v in (("t0", "2018-01-02T00:00:00+00:00"), ("publication_lag_s", 60), ("n_5m", 7)):
        d = write_panel(tmp_path / k)
        m = d / "panel" / "dense" / "meta.json"
        meta = json.loads(m.read_text())
        meta[k] = v
        m.write_text(json.dumps(meta))
        with pytest.raises(ValueError):
            D.open_panel(d)
    d = write_panel(tmp_path / "short")
    f = d / "panel" / "dense" / "m5_volume.npy"
    np.save(f, np.load(f)[:-12])
    with pytest.raises(ValueError):
        D.open_panel(d)


def test_reads_never_reach_the_cut(panels, monkeypatch):
    """Instrumented: every memory map of the panel rejects any access other than a prefix
    slice ending at or before the cut (12 x for five-minute arrays) and any whole-array copy.
    The loaders, the M1 adapter and the copy tool pass; a loader that copies the whole file and
    slices afterwards (the negative control) is caught."""
    clean, _, _, _ = panels
    real_load = np.load

    class Guard:
        def __init__(self, a, limit):
            self.a, self.limit, self.shape, self.dtype, self.ndim = a, limit, a.shape, a.dtype, a.ndim

        def __getitem__(self, key):
            k0 = key[0] if isinstance(key, tuple) else key
            if not (isinstance(k0, slice) and k0.start in (None, 0) and k0.step in (None, 1)
                    and k0.stop is not None and 0 <= k0.stop <= self.limit):
                raise AssertionError(f"read beyond the cut: {key!r}")
            return self.a[key]

        def __array__(self, *a, **k):
            raise AssertionError("whole-array read")

    def guarded(path, *a, **k):
        p = Path(path)
        if p.suffix == ".npy" and clean in p.parents:
            if k.get("mmap_mode") != "r":  # an eager load would read the whole file first
                raise AssertionError(f"not memory-mapped: {p.name}")
            return Guard(real_load(path, *a, **k), CUT * (12 if p.stem.startswith("m5_") else 1))
        return real_load(path, *a, **k)

    monkeypatch.setattr(np, "load", guarded)
    D.load_host(clean, allow_partial=True)
    D.load_host(clean, assets="pit20_union", allow_partial=True)
    ME.make_source(ME.EnvConfig(horizon=24, warmup=10), "development", ddir=clean)
    DC.write_copy(clean.parent / "guarded-copy", clean, log=lambda *_: None)

    def full_then_slice(dense, name, n_hours, cols=None, feature=None):
        m = np.load(dense / f"{name}.npy", mmap_mode="r")
        return np.array(m)[: (12 if name.startswith("m5_") else 1) * n_hours]

    def eager(dense, name, n_hours, cols=None, feature=None):
        return np.load(dense / f"{name}.npy")[: (12 if name.startswith("m5_") else 1) * n_hours]

    for bad, msg in ((full_then_slice, "whole-array"), (eager, "not memory-mapped")):
        monkeypatch.setattr(D, "_read", bad)
        with pytest.raises(AssertionError, match=msg):
            D.load_host(clean, allow_partial=True)


def test_every_panel_read_goes_through_the_cut():
    """Static guard: in envs_real and the replay modules of experiments/xl, the panel's arrays are
    opened only by data.read_rows and its metadata only by data.open_panel; nothing reads the
    committed universe files (which list monthly members after the cut)."""
    exp = Path(__file__).resolve().parents[2]
    files = sorted((exp / "envs_real").glob("*.py")) + sorted((exp / "xl" / "xl").glob("real*.py"))
    assert any(p.name == "real.py" for p in files)
    allowed_open = {"data.py": "def _header", "dev_copy.py": "def sha256",
                    "real_inputs.py": "def _keyed_sha"}
    for p in files:
        src = p.read_text()
        loads = [m.start() for m in re.finditer(r"np\.load\(", src)]
        metas = [m.start() for m in re.finditer(r'"meta\.json"', src)]
        opens = [m.start() for m in re.finditer(r"(?<![\w.])open\(", src)]
        for pat in (r"np\.memmap", r"np\.fromfile", r"pd\.read_", r"pq\.read", r"pyarrow",
                    r"universe\.json", r"perp_universe", r"\.read_bytes\("):
            assert not re.search(pat, src), (p.name, pat)
        if p.name in allowed_open:
            fn = src.index(allowed_open[p.name])
            assert all(fn < i < fn + 400 for i in opens), p.name
        else:
            assert not opens, p.name
        if p.name == "data.py":
            a, b = src.index("def _read("), src.index("def _month")
            assert len(loads) == 1 and a < loads[0] < b
            a, b = src.index("def _disk_meta"), src.index("def open_panel")
            assert metas and all(a < i < b for i in metas)
        elif p.name == "dev_copy.py":
            assert not loads  # reads through data.read_rows; hashes the source meta.json
        elif p.name == "real_inputs.py":
            assert len(loads) == 1 and "tab = np.load(f)" in src  # its own cache files only
            assert not metas
        else:
            assert not loads and not metas, p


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
    # the M1 adapter's fold source ends at the train block's end (2025-05-02)
    assert np.asarray(sa.close).shape[0] == (D._ms("2025-05-02") - D.T0_MS) // D.HOUR_MS
