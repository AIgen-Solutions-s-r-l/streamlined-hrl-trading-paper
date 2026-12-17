"""Downloads are verified against the published SHA-256; the manifest matches the files."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

import common as C
import fetch


def make_zip(rows: str, name="XUSDT-1h-2025-01.csv") -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, rows)
    return b.getvalue()


def test_parse_checksum():
    h = "a" * 64
    assert C.parse_checksum(f"{h}  X-1h-2018-01.zip\n") == (h, "X-1h-2018-01.zip")
    with pytest.raises(ValueError):
        C.parse_checksum("abc  file.zip")


def test_download_verifies_and_resumes(tmp_path, monkeypatch):
    body = make_zip("1514764800000,1,2,0.5,1.5,10,1514768399999,15,3,5,7.5,0\n")
    rel = C.kline_path("XUSDT", "1h", "2018-01")
    good = hashlib.sha256(body).hexdigest()
    calls = []

    def fake_get(url, tries=6):
        calls.append(url)
        if url.endswith(".CHECKSUM"):
            return f"{good}  XUSDT-1h-2018-01.zip\n".encode()
        return body

    monkeypatch.setattr(fetch, "http_get", fake_get)
    assert fetch.download_one(tmp_path, rel)[1] == "downloaded"
    assert fetch.download_one(tmp_path, rel)[1] == "cached"  # resumable: verified file kept
    assert len(calls) == 2
    # A corrupted file on disk is detected and replaced.
    (tmp_path / "raw" / rel).write_bytes(b"garbage")
    assert fetch.download_one(tmp_path, rel)[1] == "downloaded"


def test_download_rejects_a_bad_body(tmp_path, monkeypatch):
    rel = C.kline_path("XUSDT", "1h", "2018-01")

    def fake_get(url, tries=6):
        if url.endswith(".CHECKSUM"):
            return f"{'0' * 64}  XUSDT-1h-2018-01.zip\n".encode()
        return b"not the file"

    monkeypatch.setattr(fetch, "http_get", fake_get)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        fetch.download_one(tmp_path, rel)
    assert not (tmp_path / "raw" / rel).exists()


def test_microsecond_timestamps_are_normalised():
    ms = make_zip("1514764800000,1,2,0.5,1.5,10,1514768399999,15,3,5,7.5,0\n")
    us = make_zip("1735689600000000,1,2,0.5,1.5,10,1735693199999999,15,3,5,7.5,0\n")
    assert C.read_kline_zip(ms)[0, 0] == 1514764800000
    assert C.read_kline_zip(us)[0, 0] == 1735689600000
    assert C.read_kline_zip(us)[0, 6] == 1735693199999


def test_manifest_matches_files_on_disk():
    man_path = C.HERE / "manifest.json"
    ddir = C.data_dir()
    if not man_path.exists() or not (ddir / "raw").exists():
        pytest.skip("no manifest or no data")
    man = json.loads(man_path.read_text())
    n = 0
    for interval, rows in man["files"].items():
        for sym, month, sha, size, *_ in rows:
            p = ddir / "raw" / C.kline_path(sym, interval, month)
            assert p.stat().st_size == size, p
            assert C.sha256_file(p) == sha, p
            want, _ = C.parse_checksum(p.with_name(p.name + ".CHECKSUM").read_text())
            assert want == sha, p
            n += 1
    assert n == sum(t["files"] for t in man["totals"].values())
    assert np.isfinite(n)
