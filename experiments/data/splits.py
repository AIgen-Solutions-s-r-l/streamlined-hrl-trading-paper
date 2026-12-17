"""Walk-forward folds with embargo and the frozen final test -> experiments/data/splits.json.

Follows the item B evaluation plan (docs/b-evaluation-plan.md, "Split and walk-forward"):
development 2019-01-01..2026-06-30, nine 6-month out-of-sample blocks from 2022-01, expanding
training window from 2019, the last 6 months before each block (minus the embargo) as validation,
2026-07..2026-12 unused, calendar 2027 the frozen final test. 2018 is feature warm-up only.

All intervals are half-open [start, end) in UTC. A sample or episode belongs to a segment only if
*all* of its bars (and its labels) lie inside the segment; feature windows may look back across a
boundary (they read data, not fitted statistics).

    uv run python splits.py
"""
from __future__ import annotations

import datetime as dt
import json

import common as C

EMBARGO_DAYS = 30
DEV_START = dt.date(2019, 1, 1)
WARMUP_START = dt.date(2018, 1, 1)
FIRST_TEST = dt.date(2022, 1, 1)
N_FOLDS = 9
BLOCK_MONTHS = 6
VAL_MONTHS = 6
UNUSED = (dt.date(2026, 7, 1), dt.date(2027, 1, 1))
FINAL_TEST = (dt.date(2027, 1, 1), dt.date(2028, 1, 1))


def add_months(d: dt.date, n: int) -> dt.date:
    y, m = divmod(d.month - 1 + n, 12)
    return dt.date(d.year + y, m + 1, 1)


def build() -> dict:
    emb = dt.timedelta(days=EMBARGO_DAYS)
    folds = []
    for k in range(N_FOLDS):
        t0 = add_months(FIRST_TEST, BLOCK_MONTHS * k)
        t1 = add_months(t0, BLOCK_MONTHS)
        v1 = t0 - emb
        v0 = add_months(t0, -VAL_MONTHS) - emb
        tr1 = v0 - emb
        folds.append({
            "fold": k,
            "train": [DEV_START.isoformat(), tr1.isoformat()],
            "validation": [v0.isoformat(), v1.isoformat()],
            "test": [t0.isoformat(), t1.isoformat()],
        })
    assert folds[-1]["test"][1] == UNUSED[0].isoformat()
    assert UNUSED[1] == FINAL_TEST[0] == C.FINAL_TEST_START.date()
    return {
        "status": "proposal for the protocol freeze (review plan step 3); dated amendments only",
        "source": "docs/b-evaluation-plan.md, section 'Split and walk-forward'",
        "convention": "UTC, half-open [start, end); an episode or sample (inputs, fills and "
                      "labels) must lie entirely inside one segment; feature look-back may cross "
                      "a boundary",
        "embargo_days": EMBARGO_DAYS,
        "embargo_reason": "at least label horizon + longest holding period (item B); 30 days covers "
                          "labels up to 7 days and holding periods up to 23 days. Episodes are "
                          "confined to their segment by the environment, so no episode spans it.",
        "segments": {
            "warmup": [WARMUP_START.isoformat(), DEV_START.isoformat()],
            "development": [DEV_START.isoformat(), UNUSED[0].isoformat()],
            "unused": [UNUSED[0].isoformat(), UNUSED[1].isoformat()],
            "final_test": [FINAL_TEST[0].isoformat(), FINAL_TEST[1].isoformat()],
        },
        "segment_use": {
            "warmup": "feature look-back only; no training samples, no labels",
            "development": "walk-forward folds; all tuning and model selection",
            "unused": "never sampled: may already have been seen by AlphaPulse scripts (item B)",
            "final_test": "frozen; not downloaded or built before the final run (fetch.py refuses)",
        },
        "folds": folds,
    }


def main() -> None:
    out = build()
    path = C.HERE / "splits.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for f in out["folds"]:
        print(f["fold"], f["train"], f["validation"], f["test"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
