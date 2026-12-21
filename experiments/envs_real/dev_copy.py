"""Write a development-only copy of the panel: the arrays the replay reads, rows before the cut.

    cd experiments/data && uv run python ../envs_real/dev_copy.py --out ~/.cache/hrl-paper/dev-2026-07-01
    cd experiments/data && uv run python ../envs_real/dev_copy.py --verify ~/.cache/hrl-paper/dev-2026-07-01

docs/hrl-search.md, section 8.3, item 9. The copy is what GPU pods receive: rows from 2026-07-01
on (`data.dev_end_hour()`) are physically absent, and so are the pairs first listed after the cut.
Its layout is a data directory (`<out>/panel/dense/*.npy` and `meta.json`), so a pod points
`HRL_DATA_DIR` at it (or uploads it to `~/.cache/hrl-paper/data`):

    tools/runpod_job.py ... --upload <out>:/root/.cache/hrl-paper/data

Contents:

- `panel/dense/<name>.npy` for every array that `data.load_host`, `xl.real.build_source` and
  `m1_episodes.make_source` read (`ARRAYS`), rows [0, end) (12 x end for five-minute arrays),
  columns = the symbols listed before the end, in the panel's order. Bytes are those of the same
  slice of the full panel (float32 / int16, unchanged).
- `panel/dense/meta.json`: the development metadata (`data.open_panel`), with `dev_cut` marking
  the copy. No list ranked over the whole panel (`top60`), no symbol first listed after the end.
- `MANIFEST.json` (outside `panel/`): end hour and date, the shape, dtype, size and SHA-256 of
  every file, the SHA-256 of the source panel's meta.json, the git commit of this tool.

`data.load_host` on the copy and on the full panel return byte-identical arrays and metadata
(tested). `--verify` re-hashes a copy against its manifest.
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
               symbols: list[str] | None = None, arrays=ARRAYS, log=print) -> dict:
    """Write the copy to `out` (a new or empty directory). `end_hour` (at most the cut) and
    `symbols` (a subset, in the panel's order) exist for tests; the copy for pods uses neither.
    Returns the manifest."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    dense, meta, index, _ = D.open_panel(src, end_hour)
    end = meta["n_hours"]
    keep = [s for s in meta["symbols"] if symbols is None or s in symbols]
    if symbols is not None and len(keep) != len(set(symbols)):
        raise ValueError(f"not listed before hour {end}: {sorted(set(symbols) - set(keep))}")
    cols = np.array([index[s] for s in keep])
    od = out / "panel" / "dense"
    od.mkdir(parents=True)
    files = {}
    for name in arrays:
        a = D.read_rows(dense, name, end, cols)
        np.save(od / f"{name}.npy", a)
        files[f"{name}.npy"] = dict(shape=list(a.shape), dtype=str(a.dtype))
        log(f"{name}: {a.shape} {a.dtype} {a.nbytes / 2**20:.0f} MiB")
        del a
    # Metadata of the copy: recomputed from its own rows and columns, so that open_panel on the
    # copy returns what it returns on the full panel (a subset of symbols changes the lists).
    pit = D.read_rows(od, "h_features", end, feature=meta["features"].index("pit_rank")) \
        if "h_features" in arrays else None
    union = [s for j, s in enumerate(keep) if pit is not None and (pit[:, j] >= 1).any()]
    disk_meta = {k: v for k, v in meta.items() if k not in ("dev_end_hour", "dev_source")}
    end_iso = (D.T0 + dt.timedelta(hours=end)).isoformat()
    disk_meta.update(symbols=keep, pit_top20_union=union)
    disk_meta[D.DEV_MARK] = dict(end_hour=end, end=end_iso, arrays=list(arrays))
    (od / "meta.json").write_text(json.dumps(disk_meta, indent=1) + "\n")
    files["meta.json"] = {}
    for f, rec in files.items():
        p = od / f
        rec.update(bytes=p.stat().st_size, sha256=sha256(p))
    man = dict(
        what="development-only copy of the panel (docs/hrl-search.md, section 8.3, item 9)",
        end_hour=end, end=end_iso, rows_hourly=end, rows_5m=12 * end, columns=len(keep),
        source_meta_sha256=sha256(dense / "meta.json"), tool_commit=_commit(),
        created=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        total_bytes=sum(r["bytes"] for r in files.values()),
        files={f"panel/dense/{k}": v for k, v in files.items()})
    (out / MANIFEST).write_text(json.dumps(man, indent=1) + "\n")
    log(f"wrote {out}: {man['total_bytes'] / 2**30:.2f} GiB, {len(keep)} columns, rows < hour "
        f"{end} ({end_iso})")
    return man


def verify_copy(root: Path) -> dict:
    """Re-hash every file against MANIFEST.json; check that no file outside the manifest exists
    under panel/ and that the copy ends at or before the cut. Raises on any mismatch."""
    root = Path(root)
    man = json.loads((root / MANIFEST).read_text())
    if man["end_hour"] > D.dev_end_hour():
        raise PermissionError(f"copy ends at hour {man['end_hour']}, after the cut")
    present = {str(p.relative_to(root)) for p in (root / "panel").rglob("*") if p.is_file()}
    extra = present - set(man["files"])
    if extra:
        raise ValueError(f"files not in the manifest: {sorted(extra)}")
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
