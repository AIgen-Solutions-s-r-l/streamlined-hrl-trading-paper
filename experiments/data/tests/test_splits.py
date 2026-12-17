"""Walk-forward folds: disjoint, embargoed, inside development; final test frozen."""
from __future__ import annotations

import datetime as dt
import json

import pytest

import common as C
import splits as S

D = lambda s: dt.date.fromisoformat(s)


@pytest.fixture(scope="module")
def sp():
    committed = json.loads((C.HERE / "splits.json").read_text())
    assert committed == json.loads(json.dumps(S.build()))  # file is what splits.py produces
    return committed


def test_segments_ordered_and_contiguous(sp):
    seg = sp["segments"]
    order = ["warmup", "development", "unused", "final_test"]
    for a, b in zip(order, order[1:]):
        assert seg[a][1] == seg[b][0]
    assert D(seg["final_test"][0]) == C.FINAL_TEST_START.date()


def test_folds_disjoint_with_embargo(sp):
    emb = dt.timedelta(days=sp["embargo_days"])
    assert sp["embargo_days"] >= 30
    dev0, dev1 = map(D, sp["segments"]["development"])
    prev_test_end = None
    for f in sp["folds"]:
        tr, va, te = ([D(x) for x in f[k]] for k in ("train", "validation", "test"))
        assert dev0 <= tr[0] < tr[1] <= va[0] < va[1] <= te[0] < te[1] <= dev1
        assert va[0] - tr[1] >= emb and te[0] - va[1] >= emb
        if prev_test_end is not None:
            assert te[0] == prev_test_end  # test blocks tile 2022-01 .. 2026-06
        prev_test_end = te[1]
    assert prev_test_end == D(sp["segments"]["unused"][0])


def test_no_test_block_used_for_training_of_its_own_or_earlier_fold(sp):
    for f in sp["folds"]:
        te0 = D(f["test"][0])
        assert D(f["train"][1]) <= te0 and D(f["validation"][1]) <= te0


def test_final_test_is_refused():
    C.assert_before_final_test("2026-11")
    C.assert_before_final_test("2026-12")
    with pytest.raises(SystemExit):
        C.assert_before_final_test("2027-01")


def test_panel_stops_before_the_final_test():
    meta_path = C.data_dir() / "panel" / "dense" / "meta.json"
    if not meta_path.exists():
        pytest.skip("no panel")
    meta = json.loads(meta_path.read_text())
    end_ms = C.T0_MS + meta["n_hours"] * C.INTERVAL_MS["1h"]
    assert end_ms <= int(C.FINAL_TEST_START.timestamp() * 1000)
