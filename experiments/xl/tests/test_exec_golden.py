"""The search's code paths keep their numbers bit for bit with the execution study's options off
(docs/exec-study-plan.md, rules for every step). Records and how they are made: tests/golden_exec.py."""
from __future__ import annotations

import json

import golden_exec as G
import pytest

GOLDEN = json.loads(G.FILE.read_text())


@pytest.mark.parametrize("part", G.PARTS)
def test_the_searchs_paths_are_unchanged_bit_for_bit(part, tmp_path):
    want = G.reference(part, GOLDEN, tmp_path)
    assert set(want) == set(GOLDEN["records"][part]) and len(want) > 30
    assert G.differences(want, G.run(part, G.HERE.parent)) == []


def test_on_another_host_the_reference_is_the_recorded_commits_code(tmp_path):
    """Forced here: the recorded commit's own tree, run on this host, gives a full set of records."""
    ref = G.reference("rules", dict(GOLDEN, host={"cpu": "another"}), tmp_path)
    assert (tmp_path / "experiments" / "xl" / "xl" / "mtask.py").exists()
    assert set(ref) == set(GOLDEN["records"]["rules"])
    if GOLDEN["host"] == G.host():
        assert ref == GOLDEN["records"]["rules"]


def test_a_changed_or_lost_number_is_reported_and_a_new_one_is_not():
    want = GOLDEN["records"]["rules"]
    k = "passive_first.parents['S']"
    assert G.differences(want, dict(want, new="1")) == []
    assert G.differences(want, dict(want, **{k: "0"})) == [k]
    assert G.differences(want, {a: b for a, b in want.items() if a != k}) == [k]
