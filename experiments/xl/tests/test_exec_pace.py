"""Pace calibrations of the execution study (docs/exec-study-protocol.md, section 4.3; plan, step 4). Rollouts use
the test root; the passing records are constructed, not results."""
from __future__ import annotations

import copy
import functools
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xl import exec_arms as EA
from xl import exec_env as X
from xl import exec_freeze as FZ
from xl import exec_pace as EP
from xl import exec_streams as ES
from xl import pace as PC

SMALL = EP.Sizes(preset="s", horizon=48, episodes=16, nd_draws=3, nd_episodes=8)
OFF = {"H": {"up0": [0.5], "lo": [-1.0, -0.5]}, "F": {"f": [-1.5, -1.0]}, "H-fixed": {"up0": [-1.0]}}


# ------------------------------------------------------------------------------------------------
# Rollouts
# ------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def lab():
    return EP.Lab(SMALL, test=True)


def test_the_check_shares_nothing_with_the_calibration():
    a, b = EP.INIT_SEEDS[EP.CALIB], EP.INIT_SEEDS[EP.CHECK]
    assert len(set(a + b)) == 8 and ES.check_seeds("pace", a + b) == list(a + b)
    keys = [tuple(np.asarray(ES.stream_key("policy", (s, n), "pace", test=True))) for s in a + b for n in EP.ARMS]
    assert len(set(keys)) == len(keys)  # initialisation and noise both come from these keys
    paths = [np.asarray(ES.ExecDataSet(s, s, None, "pace", 16, 16, test=True).block(0)[0]) for s in (EP.CALIB, EP.CHECK)]
    assert len(np.unique(np.concatenate(paths), axis=0)) == 32


def test_the_lab_runs_the_studys_arm_from_its_keys():
    """Block 3 of the check is the second block of the second initialisation; the same episode by hand."""
    L, b = lab(), 3
    assert SMALL.block == 2 and SMALL.n_blocks == 8 and SMALL.nd_blocks() == [0, 2, 4, 6]
    got = L.run("H", "positive", EP.CHECK, b, OFF["H"])
    key = ES.stream_key("policy", (EP.INIT_SEEDS[EP.CHECK][1], "H"), "pace", test=True)
    arm = L.arm("H")._replace(offsets=OFF["H"])
    p = arm.init(jax.random.fold_in(key, 0))
    e = jax.tree_util.tree_map(lambda x: x[1], L.episodes(EP.CHECK, b))
    k = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(key, 1), 0), 3)  # draw 0, the seed's 4th episode
    out = jax.jit(lambda: EA.runner(X.ENVS["positive"], arm)(arm.policy(p, 48, 12, False), e, k, L.be, L.pe,
                                                             e.feats)[0])()
    want = jax.tree_util.tree_map(np.asarray, PC.first_hour(out))
    for f in ("q", "mkt", "pas"):
        np.testing.assert_allclose(got[f][1], want[f], rtol=1e-4, atol=1e-3, err_msg=f)
    assert want["mkt"].sum() > 0 and want["pas"].sum() > 0 and not got["failed"].any()


def test_a_head_alone_keeps_its_noise_and_draws_differ():
    L = lab()
    for name in EP.ARMS:
        arm = L.arm(name)
        assert [f"{name}:{PC.head_name(h)}" for h in EP.heads(arm)] == list(EP.head_names(name))
        if name != "H-fixed":  # A5's own list and isolation
            assert EP.heads(arm) == PC.heads(arm)
        for h in EP.heads(arm):
            x, y, again = (L.run(name, "positive", EP.CHECK, 0, OFF[name], h, d) for d in (1, 2, 1))
            np.testing.assert_array_equal(x["mkt"], again["mkt"])
            assert not np.array_equal(x["mkt"] + x["pas"], y["mkt"] + y["pas"])
    mute = ("none", None)  # no head keeps its noise: the draw does not matter
    x, y = (L.run("H", "positive", EP.CHECK, 0, OFF["H"], mute, d) for d in (1, 2))
    np.testing.assert_allclose(x["mkt"], y["mkt"], rtol=1e-5, atol=1e-3)


def test_offsets_move_the_pace_and_the_target_lies_between_the_rules():
    L = lab()
    fill = lambda f: sum((f[k] * f["B"]).sum() for k in EP.LEGS) / (f["q"] * f["B"]).sum()  # noqa: E731
    for name in EP.ARMS:
        low = {lv: [x - 2.0 for x in o] for lv, o in OFF[name].items()}
        assert fill(L.run(name, "positive", EP.CALIB, 0, low)) < fill(L.run(name, "positive", EP.CALIB, 0, OFF[name]))
    rules = {r: {k: PC.cells(L.run(r, "positive", EP.CALIB, 0), L.adv)["all"][k] for k in EP.LEGS} for r in EP.RULES}
    t = EP.midpoint(rules)
    assert rules["twap"]["pas"] == 0 < t["pas"] < rules["passive_first"]["pas"]
    assert rules["passive_first"]["mkt"] < t["mkt"] < rules["twap"]["mkt"]


# ------------------------------------------------------------------------------------------------
# Searches, on a toy arm whose fills are known
# ------------------------------------------------------------------------------------------------
def make_cells(mkt, pas, tilt=0.0):
    """Twelve equal cells around the pooled fills; `tilt`: a cell pattern that cancels in the pool."""
    c = {n: dict(w=1 / 12, mkt=mkt + tilt * (1 if i % 2 else -1), pas=pas, mkt0=0.0, pas0=0.0)
         for i, n in enumerate(PC.CELL_NAMES)}
    c["all"] = dict(w=1.0, **{k: sum(v["w"] * v[k] for v in c.values()) for k in ("mkt", "pas", "mkt0", "pas0")})
    return c


def toy(asks):
    s = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
    out = []
    for arm, t in asks:
        up, a, b = (1.0, *t) if arm == "F" else (s(t[0]), *(t[1:] if len(t) == 3 else (0.0, 0.0)))
        out.append(make_cells(up * (1 - math.exp(-12 * s(a))), up * (1 - math.exp(-6 * s(b)))))
    return out


def test_the_joint_search_reaches_the_target_and_matches_the_arms():
    target = dict(mkt=0.11, pas=0.07)
    fits = EP.drive([EP.fit_common(u, target) for u in (0.0, 1.5, 3.0)], toy)
    for u, (h, f, ch, cf, n) in zip((0.0, 1.5, 3.0), fits):
        assert h[0] == u and 0 < n < EP.MAX_STEPS
        assert (ch, cf) == tuple(toy([("H", h), ("F", f)]))  # the cells returned are those of the offsets returned
        assert EP.ratio(PC.gap(ch, cf)) < 0.01
        for k in EP.LEGS:
            assert abs(cf["all"][k] - target[k]) < 1e-4
    alone = EP.drive([EP.fit_common(1.5, target)], toy)[0]
    assert alone[:2] == fits[1][:2]  # searches that run side by side do not mix


def test_a3s_search_recovers_a_known_offset():
    (ref,) = toy([("H", (2.0, 0.25, -0.375))])
    th, obj, n = EP.drive([EP.scan_and_refine("H", EP.COARSE_H, 3, lambda c: PC.gap(c, ref)["objective"])], toy)[0]
    (got,) = toy([("H", th)])
    assert obj == PC.gap(got, ref)["objective"] < 1e-6 and n > len(EP.COARSE_H)
    asked = []
    EP.drive([EP.scan_and_refine("H-fixed", EP.COARSE_FIXED, 1, lambda c: -c["all"]["mkt"])],
             lambda a: asked.extend(a) or toy(a))
    assert max(abs(t[0]) for _, t in asked) == 8.0  # never beyond the bound


def test_the_load_and_the_choice():
    nd = {"a": 0.04, "b": 0.02}
    assert EP.load(0.3, nd) == pytest.approx(0.5) and EP.load(0.7, nd) == 0.7
    assert EP.load(0.0, {"a": 0.0}) > 1
    for m, t in ((0.0025, 0.0), (0.0026, 0.0), (0.0, 0.0099), (0.0, 0.0101)):  # ratio and acceptance agree
        g = PC.gap(make_cells(0.1 + m, 0.1, t), make_cells(0.1, 0.1))
        assert (EP.ratio(g) <= 1 + 1e-9) == (m < 0.0026 and t < 0.01)
    assert EP.choose({0.0: 0.9, 0.5: 0.5, 1.0: 0.1}) == 0.5  # the smallest with room, not the best
    assert EP.choose({0.0: 0.9, 0.5: 0.6, 1.0: 0.7}) == 0.5 and EP.choose({0.0: 3.0, 0.5: 2.0}) == 0.5


# ------------------------------------------------------------------------------------------------
# Records and the rule
# ------------------------------------------------------------------------------------------------
def make_record(kind, gap=0.0, tilt=0.0, spread=0.02, fixed_spread=0.02, failed=0, env=None, fixed_gap=0.0):
    """A constructed record; the fault is in `env` only, or in all three."""
    def one(e):
        hit = env in (None, e)
        f = make_cells(0.11, 0.07)
        cells = {"H": make_cells(0.11 + gap * hit, 0.07, tilt * hit), "F": f, "H-fixed": make_cells(0.04 + fixed_gap * hit, 0.14)}
        nd = {h: (fixed_spread if a == "H-fixed" else spread) if hit else 0.02 for a in EP.ARMS for h in EP.head_names(a)}
        return dict(cells=cells, spread=nd, failed_episodes={"H": failed * hit, "F": 0, "H-fixed": 0}, hour_share={})
    offs = dict(OFF) if kind == "common" else dict(OFF, F=EA.NO_OFFSETS["F"])
    rules = dict(twap=dict(mkt=0.2, pas=0.0), passive_first=dict(mkt=0.02, pas=0.14))
    nd = {h: 0.03 for a in ("H", "F") for h in EP.head_names(a)}
    tried = [dict(u=u, offsets={"H": dict(OFF["H"], up0=[u]), "F": OFF["F"]}, gap_ratio=x, spread=nd, load=EP.load(x, nd))
             for u, x in zip(EP.UPPER, (0.8, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1))]
    search, target = (dict(tried=tried), dict(EP.midpoint(rules), rules=rules)) if kind == "common" else ({}, None)
    return EP.seal(kind, offs, {e: one(e) for e in X.ENVS}, search, target)


@functools.lru_cache(maxsize=None)
def good(kind):
    return json.dumps(make_record(kind))


def both(**kw):
    return dict({k: json.loads(good(k)) for k in EP.RECORDS}, **kw)


def test_the_rule_of_section_4_3():
    s = EP.start_that_applies(both())
    assert s == dict(applies="common", start=OFF, why=dict(common=[], match=[]))
    bad = make_record("common", gap=0.004)
    s = EP.start_that_applies(both(common=bad))
    assert s["applies"] == "match" and s["start"]["F"] == {"f": [0.0, 0.0]} and len(s["why"]["common"]) == 3
    s = EP.start_that_applies(both(common=bad, match=make_record("match", gap=0.004)))
    assert s["applies"] is None and s["start"] is None and all(s["why"].values())
    assert EP.start_that_applies(both(match=make_record("match", gap=0.004)))["applies"] == "common"
    records = both()
    before = copy.deepcopy(records)
    EP.start_that_applies(records)
    assert records == before  # pure


@pytest.mark.parametrize("env", X.ENVS)
@pytest.mark.parametrize("fault", [dict(gap=0.0026), dict(tilt=0.0101), dict(spread=0.0099), dict(failed=1)])
def test_one_environment_is_enough_to_fail(env, fault):
    assert [w.split(":")[0] for w in EP.check_record("common", make_record("common", env=env, **fault))] == [env]
    # the match has no condition on the spread (section 4.3, item 3)
    assert bool(EP.check_record("match", make_record("match", env=env, **fault))) == ("spread" not in fault)


def test_h_fixed_loses_its_offset_and_nothing_else_does():
    for kind in EP.RECORDS:
        for fault in (dict(fixed_spread=0.0099), dict(fixed_gap=0.003), dict(env="default", fixed_gap=0.003)):
            r = make_record(kind, **fault)
            assert not EP.check_record(kind, r) and not r["h_fixed_passed"]
            assert r["offsets"]["H-fixed"] == OFF["H-fixed"] and r["start"]["H-fixed"] == {"up0": [0.0]}
            assert {a: r["start"][a] for a in "HF"} == {a: r["offsets"][a] for a in "HF"}
    r = make_record("common")  # its legs differ from F's by 7 pp and their sum does not
    assert r["h_fixed_passed"] and r["start"] == r["offsets"]


def _set(r, path, v):
    for k in path[:-1]:
        r = r[k]
    r[path[-1]] = v(r[path[-1]]) if callable(v) else v


TAMPER = {
    "a fill": (("check", "negative", "cells", "H", "D6_t1", "mkt"), lambda x: x + 1e-4),
    "a pooled fill": (("check", "negative", "cells", "F", "all", "pas"), lambda x: x + 1e-4),
    "a weight": (("check", "default", "cells", "H", "D2_t0", "w"), 0.2),
    "a spread that turns the verdict": (("check", "positive", "spread", "H:up0.share"), 0.001),
    "failed episodes": (("check", "positive", "failed_episodes", "F"), 1),
    "a NaN": (("check", "positive", "cells", "F", "D2_t0", "mkt"), "NaN"),
    "the verdict": (("verdict", "positive", "accepted"), False),
    "the pass flag": (("passed",), False),
    "the start": (("start", "H", "up0"), [1.0]),
    "the offsets": (("offsets", "H", "up0"), [1.0]),
    "offsets out of bounds": (("offsets", "H", "lo"), [9.0, 0.0]),
    "the arms": (("setup", "arms", "f_hidden"), 1),
    "the initialisations": (("setup", "check", "init_seeds"), [2_800_000, 2_800_001, 2_800_002, 2_800_003]),
    "the sizes": (("setup", "check", "episodes"), 64),
    "the acceptance": (("setup", "acceptance", "cell"), 0.02),
    "the root": (("setup", "root"), ES.TEST_ROOT),
    "the kind": (("kind",), "other"),
}
COMMON_ONLY = {"the target": (("target", "mkt"), 0.2), "a load": (("search", "tried", 0, "load"), 0.1),
               "a candidate's gap": (("search", "tried", 0, "gap_ratio"), 0.1)}


@pytest.mark.parametrize("kind,what", [(k, w) for k in EP.RECORDS for w in TAMPER] + [("common", w) for w in COMMON_ONLY])
def test_a_changed_record_is_refused(kind, what):
    """With the digest left as it was, and with a digest made again."""
    path, v = (TAMPER | COMMON_ONLY)[what]
    for again in (False, True):
        r = json.loads(good(kind))
        _set(r, path, v)
        if again:
            r["sha256"] = EP.digest(r)
        with pytest.raises(ValueError, match="refused"):
            EP.check_record(kind, r)
        with pytest.raises(ValueError):  # and never read as a calibration that failed
            EP.start_that_applies(both(**{kind: r}))


def test_changes_that_are_consistent_with_each_other_are_refused():
    """The digest and every derived number made again after the change (review by Gemini Hydrogen)."""
    def reseal(r):
        return EP.seal(r["kind"], r["offsets"], r["check"], r["search"], r["target"])
    # every cell 0.9 pp apart, which fails in the pool, hidden by weights that do not add up to 1
    r = make_record("common", gap=0.009)
    assert EP.check_record("common", r)
    for w in (0.01, 0.0):
        s = copy.deepcopy(r)
        for c in s["check"].values():
            for cells in c["cells"].values():
                for x in PC.CELL_NAMES if w else ("D2_t0",):
                    cells[x]["w"] = w
                for k in ("mkt", "pas"):
                    cells["all"][k] = sum(cells[x]["w"] * cells[x][k] for x in PC.CELL_NAMES)
        with pytest.raises(ValueError, match="weights"):
            EP.check_record("common", reseal(s))
    # a candidate without its worst head, or at another upper offset than it says
    for change in (lambda t: t["spread"].pop("H:lo.passive"), lambda t: t["offsets"]["H"].update(up0=[3.0]),
                   lambda t: t.update(gap_ratio=-1.0)):
        s = json.loads(good("common"))
        t = s["search"]["tried"][3]
        change(t)
        t["load"] = EP.load(t["gap_ratio"], t["spread"])
        with pytest.raises(ValueError, match="candidate"):
            EP.check_record("common", reseal(s))


def test_a_missing_part_is_refused():
    for path in (("check", "default"), ("check", "positive", "cells", "H-fixed"), ("check", "positive", "spread", "F:f.market"),
                 ("check", "negative", "cells", "H", "D24_t2"), ("verdict",), ("setup", "check"), ("sha256",)):
        r = json.loads(good("common"))
        d = functools.reduce(lambda a, k: a[k], path[:-1], r)
        del d[path[-1]]
        if "sha256" in r:
            r["sha256"] = EP.digest(r)
        with pytest.raises(ValueError, match="refused"):
            EP.check_record("common", r)
    for bad in ({}, dict(common=json.loads(good("common"))), both(extra={}), both(common=json.loads(good("match")))):
        with pytest.raises(ValueError):
            EP.start_that_applies(bad)
    for bad in (None, [], {}):
        with pytest.raises(ValueError, match="refused"):
            EP.check_record("match", bad)


# ------------------------------------------------------------------------------------------------
# The committed records
# ------------------------------------------------------------------------------------------------
def test_the_committed_records_are_sound_and_their_report_is_theirs():
    records, files = EP.read_records()
    s = EP.start_that_applies(records)
    assert set(files) == set(EP.RECORDS.values())
    out = (EP.LG.REPO / "checks" / "exec_pace_calibration.out").read_text()
    assert f"applies: {s['applies']}\nstart: {json.dumps(s['start'])}\n" in out
    for r in records.values():
        assert f"calibrated offsets: {json.dumps(r['offsets'])}\n" in out and f"start: {json.dumps(r['start'])}\n" in out


def test_the_freeze_takes_the_start_from_the_records(monkeypatch, tmp_path):
    for k, name in EP.RECORDS.items():
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(good(k))
    monkeypatch.setattr(EP.LG, "REPO", tmp_path)
    field = EP.freeze_start()
    assert field["applies"] == "common" and set(field["records"]) == set(EP.RECORDS.values())
    monkeypatch.undo()
    FZ.check(dict(FZ.constants(), status="draft", start=field, protocol_sha256="0" * 64, code_sha256="0" * 64,
                  plan=dict(sha256="0" * 64, usd_per_fit=0.4, cuts_made=[])))
    monkeypatch.setattr(EP.LG, "REPO", tmp_path)
    start = EP.start_of(field)
    assert start == OFF and EA.offsets("H-fixed", start) == OFF["H-fixed"]
    with pytest.raises(ValueError):  # another choice, or other files, than the committed ones
        EP.start_of(dict(field, applies="match"))
    (tmp_path / EP.RECORDS["match"]).write_text(json.dumps(make_record("match", gap=0.001)))
    with pytest.raises(ValueError):
        EP.start_of(field)
    for k, name in EP.RECORDS.items():
        (tmp_path / name).write_text(json.dumps(make_record(k, gap=0.004)))
    with pytest.raises(ValueError, match="no fit may start"):
        EP.freeze_start()
