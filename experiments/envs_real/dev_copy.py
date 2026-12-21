"""Write a development-only copy of the panel: the arrays the replay reads, rows before the cut.

    cd experiments/data && uv run python ../envs_real/dev_copy.py --out ~/.cache/hrl-paper/dev-2026-07-01
    cd experiments/data && uv run python ../envs_real/dev_copy.py --verify ~/.cache/hrl-paper/dev-2026-07-01

docs/hrl-search.md, section 8.3, item 9. The copy is what GPU pods receive: rows from 2026-07-01
on (`data.dev_end_hour()`) are physically absent, and so are the pairs that are not monthly
top-20 members before the cut.
Its layout is a data directory (`<out>/panel/dense/*.npy` and `meta.json`). Upload it to a
fresh directory on the pod and point `HRL_DATA_DIR` at it, with `HRL_DEV_ONLY=1`:

    tools/runpod_job.py ... --upload <out>:/root/hrl-dev-data \
        --cmd 'export HRL_DATA_DIR=/root/hrl-dev-data HRL_DEV_ONLY=1; ...'

Contents:

- `panel/dense/<name>.npy` for every array that `data.load_host`, `xl.real.build_source` and
  `m1_episodes.make_source` read (`ARRAYS`), rows [0, end) (12 x end for five-minute arrays),
  columns = the monthly top-20 members before the end, in the panel's order. Bytes are those of
  the same slice of the full panel (float32 / int16, unchanged).
- `panel/dense/meta.json`: the development metadata (`data.open_panel`: the fields of
  `data.DEV_META_KEYS` and those recomputed from the rows), with `dev_cut` marking the copy. No
  list ranked over the whole panel (`top60`), no pair first ranked after the end, no fingerprint
  of the full-period universe or manifest.
- `MANIFEST.json` (outside `panel/`): end hour and date, the shape, dtype, size and SHA-256 of
  every file, the git commit of this tool. The SHA-256 of the source panel's meta.json is written
  to `<out>.source.json`, beside the copy, because it depends on rows after the cut.

`data.load_host` on the copy and on the full panel return byte-identical arrays, and the same
metadata except `dev_source`, which names the kind of panel (tested). `--verify` checks a copy against its manifest (file tree, headers, sizes before any
payload is read; then SHA-256).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from envs_real import data as D  # noqa: E402

# Every array the replay's loaders read (data.load_host, xl.real.build_source,
# m1_episodes.make_source). h_open, h_volume and h_trades are not read by them and are not copied.
ARRAYS = ("h_features", "h_episode", "h_close", "h_high", "h_low", "h_quote_volume",
          "m5_close", "m5_volume", "m5_quote_volume")
MANIFEST = "MANIFEST.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_copy(out: Path, src: Path | None = None, end_hour: int | None = None,
               symbols: list[str] | None = None, log=print) -> dict:
    """Write the copy to `out` (a new or empty directory). `end_hour` (at most the cut) and
    `symbols` (a subset, in the panel's order) exist for tests; the copy for pods uses neither.
    Columns: the monthly top-20 members before the end (`data.open_panel`), so the copy's column
    set reveals nothing decided after it. Returns the manifest. The source panel's provenance
    (SHA-256 of its meta.json, which depends on rows after the cut) goes to `<out>.source.json`,
    beside the copy, not into it."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    P = D.open_panel(src, end_hour)
    dense, meta = P.dense, P.meta
    end = meta["n_hours"]
    keep = [s for s in meta["symbols"] if symbols is None or s in symbols]
    if symbols is not None and len(keep) != len(set(symbols)):
        raise ValueError(f"not a monthly member before hour {end}: "
                         f"{sorted(set(symbols) - set(keep))}")
    od = out / "panel" / "dense"
    od.mkdir(parents=True)
    files = {}
    for name in ARRAYS:
        a = D.read_rows(P, name, keep)
        np.save(od / f"{name}.npy", a)
        files[f"{name}.npy"] = dict(shape=list(a.shape), dtype=str(a.dtype))
        log(f"{name}: {a.shape} {a.dtype} {a.nbytes / 2**20:.0f} MiB")
        del a
    disk_meta = {k: meta[k] for k in D.DEV_META_KEYS if k in meta}
    end_iso = (D.T0 + dt.timedelta(hours=end)).isoformat()
    disk_meta.update(symbols=keep, pit_top20_union=list(keep), n_hours=end, n_5m=12 * end,
                     last_month=meta["last_month"])
    disk_meta[D.DEV_MARK] = dict(end_hour=end, end=end_iso, arrays=list(ARRAYS))
    (od / "meta.json").write_text(json.dumps(disk_meta, indent=1) + "\n")
    files["meta.json"] = {}
    for f, rec in files.items():
        p = od / f
        rec.update(bytes=p.stat().st_size, sha256=sha256(p))
    man = dict(
        what="development-only copy of the panel (docs/hrl-search.md, section 8.3, item 9)",
        end_hour=end, end=end_iso, rows_hourly=end, rows_5m=12 * end, columns=len(keep),
        tool_commit=_commit(),
        created=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        total_bytes=sum(r["bytes"] for r in files.values()),
        files={f"panel/dense/{k}": v for k, v in files.items()})
    (out / MANIFEST).write_text(json.dumps(man, indent=1) + "\n")
    side = out.parent / f"{out.name}.source.json"
    side.write_text(json.dumps(dict(copy=str(out), source_dense=str(dense),
                                    source_meta_sha256=sha256(dense / "meta.json")),
                               indent=1) + "\n")
    log(f"wrote {out}: {man['total_bytes'] / 2**30:.2f} GiB, {len(keep)} columns, rows < hour "
        f"{end} ({end_iso}); provenance in {side}")
    return man


def verify_copy(root: Path) -> dict:
    """Check a copy, refusing before any payload byte is read when: the copy ends after the cut;
    the tree holds anything but MANIFEST.json, panel/dense/meta.json and the arrays of ARRAYS (a
    fixed inventory, whatever the manifest lists); a file is a symbolic link; a .npy file's size
    is not exactly its header plus shape x itemsize (no trailing bytes), or its header's shape or
    dtype differs from the manifest, or it has another row count than the end (12 x for
    five-minute arrays). Then re-hash every file against the manifest. Raises on any mismatch."""
    root = Path(root)
    man = json.loads((root / MANIFEST).read_text())
    end = man.get("end_hour")
    if type(end) is not int or not 0 < end <= D.dev_end_hour():
        raise PermissionError(f"copy end_hour {end!r} is not in (0, {D.dev_end_hour()}]")
    allowed = {f"panel/dense/{n}.npy" for n in ARRAYS} | {"panel/dense/meta.json"}
    if set(man["files"]) != allowed:
        raise ValueError(f"manifest inventory differs from the copy's: "
                         f"{sorted(set(man['files']) ^ allowed)}")
    present = {str(p.relative_to(root)) for p in root.rglob("*") if not p.is_dir()}
    extra = present - allowed - {MANIFEST}
    if extra:
        raise ValueError(f"files not in the copy's inventory: {sorted(extra)}")
    missing = allowed - present
    if missing:
        raise ValueError(f"files missing: {sorted(missing)}")
    for f, rec in man["files"].items():
        p = root / f
        if p.is_symlink():
            raise ValueError(f"{f}: a symbolic link")
        size = p.stat().st_size
        if size != rec["bytes"]:
            raise ValueError(f"{f}: {size} bytes, manifest {rec['bytes']}")
        if f.endswith(".npy"):
            shape, dtype, offset = D._header(p, with_offset=True)
            rows = 12 * end if Path(f).name.startswith("m5_") else end
            if list(shape) != rec["shape"] or str(dtype) != rec["dtype"] or shape[0] != rows:
                raise ValueError(f"{f}: header {shape} {dtype}, manifest {rec['shape']} "
                                 f"{rec['dtype']}, end {end}")
            if size != offset + int(np.prod(shape)) * dtype.itemsize:
                raise ValueError(f"{f}: {size} bytes, its header implies "
                                 f"{offset + int(np.prod(shape)) * dtype.itemsize}")
    for f, rec in man["files"].items():
        got = sha256(root / f)
        if got != rec["sha256"]:
            raise ValueError(f"{f}: sha256 {got} != manifest {rec['sha256']}")
    return man


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, help="new directory for the copy")
    ap.add_argument("--src", type=Path, default=None, help="data dir of the full panel "
                    "(default: $HRL_DATA_DIR or ~/.cache/hrl-paper/data)")
    ap.add_argument("--verify", type=Path, default=None, help="verify an existing copy")
    a = ap.parse_args(argv)
    if a.verify:
        man = verify_copy(a.verify)
        print(f"ok: {len(man['files'])} files, {man['total_bytes'] / 2**30:.2f} GiB, "
              f"end {man['end']}")
        return
    if not a.out:
        ap.error("--out or --verify")
    write_copy(a.out, a.src)


if __name__ == "__main__":
    main()
