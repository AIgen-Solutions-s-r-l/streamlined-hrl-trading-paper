#!/usr/bin/env python
"""Compare the regenerated files of checks/ with the committed ones (HEAD). Used by run_all.sh.

*.out files are compared number by number: a pair of numbers passes if it differs by at most 1e-9
relative or 1e-12 absolute, so that rounding in the last digits on another CPU does not fail the
run. An integer matches only the same integer. Everything else, digits inside a word included (T06, x1.5, a
hash), must be identical, and so must the text between the numbers. Any other file, and a file
that is new or missing, must match byte for byte. With --strict every file must.

With --restore, a file that differs within the tolerance only is put back to its committed version,
so that the run leaves the tree clean. Only run_all.sh passes it, after it has checked that checks/
had no uncommitted or untracked file when the run started. Staged changes are never touched: they fail.

usage: python checks/compare_outputs.py [--strict | --restore]    (standard library; exit 1 on a difference)
       python checks/compare_outputs.py --self-test
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL, ABS = 1e-9, 1e-12
NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?!\w|\.\d)")
INTEGER = re.compile(r"[+-]?\d+")


def first_difference(old: str, new: str) -> str | None:
    """None if the two texts agree; otherwise where they first differ."""
    a, b = old.split("\n"), new.split("\n")
    if len(a) != len(b):
        return f"{len(a)} lines committed, {len(b)} regenerated"
    for i, (x, y) in enumerate(zip(a, b), 1):
        same = NUMBER.split(x) == NUMBER.split(y)
        for p, q in zip(NUMBER.findall(x), NUMBER.findall(y)):
            if INTEGER.fullmatch(p) or INTEGER.fullmatch(q):
                same &= bool(INTEGER.fullmatch(p) and INTEGER.fullmatch(q)) and int(p) == int(q)
            else:
                u, v = float(p), float(q)
                same &= math.isfinite(u) and math.isfinite(v) and abs(u - v) <= max(REL * max(abs(u), abs(v)), ABS)
        if not same:
            return f"line {i}\n    - {x}\n    + {y}"
    return None


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def self_test() -> None:
    ok = [("err 4.44e-16 a", "err 2.22e-16 a"), ("x = 0.00e+00", "x = 9.46e-14"), ("J 9615.5709901470", "J 9615.5709901471"),
          ("d -0.00 pp", "d +0.00 pp"), ("[1.5, 2]", "[1.5, 2]")]
    bad = [("p 0.053", "p 0.054"), ("n 13 seeds", "n 14 seeds"), ("T06 1.0", "T09 1.0"), ("[PASS] 1.0", "[FAIL] 1.0"),
           ("x 1.0", "x nan"), ("a 1.0", "a 1.0 2.0"), ("a\nb", "a"), ("err 1.32e-09", "err 1.07e-09"), ("1.0  b", "1.0 b"),
           ("n 1000000000001", "n 1000000000002"), ("d 0.5", "d -0.5"), ("sha 1e5f", "sha 1e6f"),
           ("n 1000000000001", "n 1000000000002.0"), ("n 1000000000001.", "n 1000000000002."), ("x 1e309", "x 1.0"), ("a 1.0\n", "a 1.0\r\n")]
    assert all(first_difference(*p) is None for p in ok), [p for p in ok if first_difference(*p)]
    assert all(first_difference(*p) for p in bad), [p for p in bad if not first_difference(*p)]
    print("self-test passed")


def main() -> int:
    args = sys.argv[1:]
    if args not in ([], ["--strict"], ["--restore"], ["--self-test"]):
        print(__doc__)
        return 2
    if args == ["--self-test"]:
        self_test()
        return 0
    strict, restore = args == ["--strict"], args == ["--restore"]
    status = git("status", "--porcelain", "-z", "--untracked-files=all", "--", "checks").decode().split("\0")
    failed, tolerated = [], []
    for state, name in ((s[:2], s[3:]) for s in status if s):
        if state != " M":
            failed.append(f"{name}: {'not committed' if state == '??' else 'status ' + state.strip()}")
            continue
        why = "bytes differ"
        if name.endswith(".out") and not strict:
            why = first_difference(git("show", f"HEAD:{name}").decode(), (ROOT / name).read_bytes().decode())
        if why is None:
            tolerated.append(name)
        else:
            failed.append(f"{name}: {why}")
    if tolerated:
        if restore:
            git("checkout", "--", *tolerated)
        print(f"last-digit differences only (relative {REL:g}, absolute {ABS:g})"
              + (", committed version restored: " if restore else ": ") + ", ".join(tolerated))
    if failed:
        print("DIFFERENT outputs:", *failed, sep="\n  ")
        return 1
    print("outputs identical to the committed ones" + (", within the tolerance" if tolerated else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
