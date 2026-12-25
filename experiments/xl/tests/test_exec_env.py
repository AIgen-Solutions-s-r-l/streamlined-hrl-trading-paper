"""The execution study's environments, surcharge and reference rules (docs/exec-study-protocol.md, section 2;
plan, step 2). Keys come from the smoke stream under the test root. "Options off gives the search's numbers"
is tests/test_exec_golden.py; the committed numbers of the sizing are checked by checks/exec_reference_rules.py."""
from __future__ import annotations

import functools
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xl import exec_arms as EA
from xl import exec_env as X
from xl import exec_streams as ES
from xl import marms as MA
from xl import mtask as T
from xl.backend import SimBackend
from xl.market import Need, env_params, make_market

H48 = 48
CFG = MA.ArmsCfg(MA.Shared(n_envs=2, init_pace="default"))  # the search's arms, no matched pace
RULES = ("passive_first", "twap", "immediate", "fixed_m1_p1")


def keys(n, sub=2_900_002):
    k = ES.stream_key("smoke", sub, "smoke", test=True)
    return jax.vmap(lambda e: jax.random.fold_in(k, e))(jnp.arange(n))


@functools.lru_cache(maxsize=None)
def cell(max_gross=X.MAX_GROSS, n=4):
    rc = T.task_rc("s", n_envs=n, horizon=H48)
    pe = T.task_params(env_params(rc), max_gross)
    ep = jax.jit(make_market, static_argnames=("rc", "need", "ecfg"))(
        keys(n), jnp.zeros((n, 4)), rc=rc, params=pe, need=Need())
    return rc, pe, SimBackend(rc), ep


def lazy():
    """Trades a little by market and passive orders, no deadline override: most of an order is settled."""
    return T.Policy(lambda n: (), lambda pc, mh, k: (jnp.ones_like(mh.rem), pc, None),
                    lambda pc, ms, k: (jnp.full_like(ms.rem, 0.01), jnp.full_like(ms.rem, 0.05), pc, None))


@functools.lru_cache(maxsize=None)
def runner(rule, max_gross=X.MAX_GROSS):
    """f(surcharge [E, H]) of a fixed rule, one compiled program."""
    _, pe, be, ep = cell(max_gross)
    pol = lazy() if rule == "lazy" else T.control(rule)
    f = jax.jit(jax.vmap(lambda e, s: T.run_episode(pol, e, jax.random.PRNGKey(0), be, pe, surcharge=s)[0]))
    return lambda s: f(ep, s)


def rates(seed=0, E=4):
    """A different surcharge every hour, some of them zero."""
    r = np.random.default_rng(seed).uniform(0.0, 0.01, (E, H48)) * (np.random.default_rng(seed + 1).random((E, H48)) > 0.3)
    return jnp.asarray(r, jnp.float32)


# ------------------------------------------------------------------------------------------------
# Cycle, signal, belief
# ------------------------------------------------------------------------------------------------
def test_the_cycle_has_eight_expensive_hours_in_sixteen_for_every_phase():
    zs = np.stack([np.asarray(X.cycle(p, 48)) for p in range(16)])
    want = [[float((h + p) % 16 < 8) for h in range(48)] for p in range(16)]
    np.testing.assert_array_equal(zs, want)
    assert len({tuple(z) for z in zs}) == 16 and (zs.sum(1) == 24).all()


def test_the_signal_has_one_law_and_only_the_positive_control_informs():
    n, H = 20000, 32
    f = lambda inf: jax.vmap(lambda k: X.signal(k, H, 2.0, inf))(keys(n))  # noqa: E731
    (z1, y1), (z0, y0) = (tuple(np.asarray(a, np.float64) for a in f(i)) for i in (True, False))
    np.testing.assert_array_equal(z1, z0)  # the cost cycle is the same episode by episode
    se = 1 / math.sqrt(n)
    np.testing.assert_allclose(z1.mean(0), 0.5, atol=5 * 0.5 * se)  # the phase is uniform
    # marginals and all autocovariances within an episode: equal to theory, so equal to each other
    zs = np.stack([np.asarray(X.cycle(p, H)) for p in range(16)]) - 0.5
    cov = zs.T @ zs / 16 + 4.0 * np.eye(H)
    for y in (y1, y0):
        np.testing.assert_allclose(y.mean(0), 0.0, atol=5 * math.sqrt(4.25) * se)
        np.testing.assert_allclose(y.T @ y / n, cov, atol=6 * 4.25 * math.sqrt(2) * se)
    # correlation with the state, by episode-clustered means: 1 / sqrt(17) and 0
    c1, c0 = ((y * (z1 - 0.5)).mean() / (0.5 * math.sqrt(4.25)) for y in (y1, y0))
    assert abs(c1 - 1 / math.sqrt(17)) < 0.01 and abs(c0) < 0.01
    # the noise is the same; only the cycle under it is replaced
    np.testing.assert_allclose((y1 - y0)[:50], ((y1 - y0)[:50]).round(), atol=1e-5)


def test_the_belief_is_bayes_by_brute_force():
    rng = np.random.default_rng(3)
    for sigma in (0.7, 2.0):
        y = rng.normal(0, sigma, 20)
        got = np.asarray(X.belief(jnp.asarray(y, jnp.float32), sigma))
        for h in range(20):
            num = den = 0.0
            for p in range(16):
                like = 1.0
                for i in range(h + 1):
                    m = (0.5 if (i + p) % 16 < 8 else -0.5)
                    like *= math.exp(-(y[i] - m) ** 2 / (2 * sigma ** 2))
                den += like
                num += like * ((h + p) % 16 < 8)
            assert got[h] == pytest.approx(num / den, abs=2e-5)


def test_the_belief_is_calibrated_in_the_positive_control_only():
    for name, want in (("positive", True), ("negative", False)):
        o = jax.vmap(lambda k: X.observe(X.ENVS[name], k, 168)[:3])(keys(4000))
        z, b = np.asarray(o[0]), np.asarray(o[2])
        hi, lo = z[b > 0.8].mean(), z[b < 0.2].mean()
        if want:
            assert abs(hi - b[b > 0.8].mean()) < 0.02 and abs(lo - b[b < 0.2].mean()) < 0.02
        else:
            assert abs(hi - 0.5) < 0.05 and abs(lo - 0.5) < 0.05


def test_the_environments():
    k = keys(1)[0]
    p, n, d = (X.observe(X.ENVS[e], k, H48) for e in ("positive", "negative", "default"))
    np.testing.assert_array_equal(p.surcharge, n.surcharge)
    np.testing.assert_allclose(p.surcharge, 80e-4 * np.asarray(p.z), rtol=1e-6)
    assert not np.array_equal(p.y, n.y)
    assert d.surcharge is None and not np.asarray(jnp.stack(d[:3])).any()  # a constant input, both options off
    for bad in (("positive", 0.0), ("default", 80.0), ("negative", -1.0), ("other", 80.0), ("positive", 80.0, 0.0),
                ("positive", math.nan)):
        with pytest.raises(ValueError):
            X.ExecEnv(*bad)
    pe = env_params(cell()[0])
    assert float(T.task_params(pe).max_gross) == 2.0 and float(T.task_params(pe, X.MAX_GROSS).max_gross) == 100.0
    assert float(pe.participation) == pytest.approx(X.PARTICIPATION)


# ------------------------------------------------------------------------------------------------
# The surcharge in the episode
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rule", (*RULES, "lazy"))
def test_every_unit_pays_its_hours_surcharge_once_in_the_reward_and_in_the_endpoint(rule):
    s = rates()
    out, off = runner(rule)(s), runner(rule)(jnp.zeros_like(s))
    p, st = out.parents, out.steps
    a = lambda x: np.asarray(x, np.float64)  # noqa: E731
    E, K, N = p.q.shape
    r = a(s).reshape(E, K, 24)
    B, D = a(p.B), a(p.deadline).astype(int)
    legs = {f: (np.abs(a(getattr(st, f))).sum(2).reshape(E, K, 24, N) * r[..., None]).sum(2) * B for f in ("mkt", "pas")}
    at_dl = np.take_along_axis(r, (D - 1)[..., None], 2)  # the rate of the deadline hour
    legs["settle"] = at_dl * np.abs(a(p.settled)) * B
    for f, x in legs.items():
        np.testing.assert_allclose(a(getattr(p, f"state_{f}")), x, rtol=2e-5, atol=1e-2, err_msg=f)
    total = sum(legs.values())
    np.testing.assert_allclose(a(p.state), total, rtol=2e-5, atol=1e-2)
    # the reward's parts: the same amount, booked at the slice of the fill, the settlement at its slice
    np.testing.assert_allclose(a(st.state).reshape(E, K, 24, 12, N).sum((2, 3)), total, rtol=2e-5, atol=1e-2)
    e = np.arange(E)[:, None]
    settle_slice = a(st.state)[e, 24 * np.arange(K) + D - 1, 11]
    assert (settle_slice >= legs["settle"] * (1 - 1e-5) - 1e-2).all()
    # the endpoint: the default market's shortfall plus the surcharge
    np.testing.assert_allclose(a(p.S), a(off.parents.S) + total, rtol=1e-5, atol=0.05)
    if rule == "lazy":  # each source is present
        assert all(x.sum() > 100 for x in legs.values())


@pytest.mark.parametrize("rule", (*RULES, "lazy"))
def test_the_surcharge_changes_the_shortfall_and_nothing_else(rule):
    s = rates()
    on, off = runner(rule)(s), runner(rule)(jnp.zeros_like(s))
    skip = {"S", *T.STATE_FIELDS}
    for f in T.Parents._fields:
        same = np.array_equal(getattr(on.parents, f), getattr(off.parents, f))
        assert same == (f not in skip) or (f == "state_settle" and not np.asarray(on.parents.settled).any()) \
            or (f == "state_pas" and not np.asarray(on.parents.pas_filled).any()), f
    for f in T.Steps._fields:
        assert np.array_equal(getattr(on.steps, f), getattr(off.steps, f)) == (f != "state"), f
    for f in T.EpOut._fields[2:]:
        np.testing.assert_array_equal(getattr(on, f), getattr(off, f), err_msg=f)


def test_off_there_is_no_state_part_and_the_numbers_are_those_of_a_zero_surcharge():
    _, pe, be, ep = cell()
    out = jax.jit(jax.vmap(lambda e: T.run_episode(T.control("passive_first"), e, jax.random.PRNGKey(0), be, pe)[0]))(ep)
    zero = runner("passive_first")(jnp.zeros((4, H48)))
    assert all(getattr(out.parents, f) is None for f in T.STATE_FIELDS) and out.steps.state is None
    np.testing.assert_allclose(out.parents.S, zero.parents.S, rtol=1e-6, atol=1e-2)
    d = T.parents_np(out)
    assert not set(T.STATE_FIELDS) & set(d) and "is_state_bp" not in T.summary(d)
    assert T.pooled_is(d, part="state") == 0.0
    d = T.parents_np(runner("passive_first")(rates()))
    m = T.summary(d)
    assert m["is_state_bp"] > 1 and m["is_bp"] == pytest.approx(
        m["is_cost_bp"] + m["is_timing_bp"] + m["is_state_bp"], abs=1e-3)


def test_wrong_shapes_are_refused():
    _, pe, be, ep = cell()
    e = jax.tree_util.tree_map(lambda a: a[0], ep)
    for kw in (dict(surcharge=jnp.zeros(H48 - 1)), dict(surcharge=jnp.zeros((H48, 1))), dict(signal=jnp.zeros(3)),
               dict(signal=jnp.zeros((H48, 2, 2))), dict(signal=jnp.zeros(()))):
        with pytest.raises(ValueError):
            T.run_episode(T.control("twap"), e, jax.random.PRNGKey(0), be, pe, **kw)


# ------------------------------------------------------------------------------------------------
# What an executor sees
# ------------------------------------------------------------------------------------------------
def _spy():
    """Records every input of the hour and of the slices while trading passive-first's slices."""
    low = T.control("passive_first")
    return T.Policy(lambda n: (), lambda pc, mh, k: (low.hour(pc, mh, k)[0], pc, mh),
                    lambda pc, ms, k: (*low.slice(pc, ms, k)[:2], pc, ms))


def _policy(name):
    if name == "spy":
        return _spy()
    if name in EA.KINDS and name not in ("H", "F") or name.startswith("study "):
        arm = EA.make_arm(name.removeprefix("study "), cell()[2].n, 5.628, EA.NO_OFFSETS)
        return arm.policy(arm.init(jax.random.PRNGKey(1)), H48, 12, False)
    arm = {a.name: a for a in MA.make_arms(CFG, cell()[2].n)[:2]}[name]
    return arm.policy(arm.init(jax.random.PRNGKey(1)), H48, 12, False)


@pytest.mark.parametrize("name", ["spy", "H", "F", "study H", "study F", "H-fixed", "F-belief"])
def test_no_input_depends_on_the_state_or_the_phase_except_through_the_signal(name):
    """The cycle under the surcharge is replaced, the signal is held: every input and action of the hour and
    of the slices (cash, weights, value, remainders ... of the spy; the networks' inputs of the arms) is the
    same bit for bit. This is the negative control, whose signal does not depend on the state."""
    _, pe, be, ep = cell()
    mk = None if name == "spy" else jnp.zeros((H48, be.n, MA.mkt_dim(CFG)))  # any fixed market input will do
    f = jax.jit(lambda e, s, y: T.run_episode(_policy(name), e, jax.random.PRNGKey(7), be, pe, mk,
                                              surcharge=s, signal=y))
    e = jax.tree_util.tree_map(lambda a: a[0], ep)
    o = X.observe(X.ENVS["negative"], e.key, H48)
    y = jnp.stack([o.y, o.b], -1) if name == "F-belief" else o.y
    res = [f(e, 80e-4 * X.cycle(p, H48), y) for p in (0, 3, 8)]
    assert len({float(r[0].parents.S.sum()) for r in res}) > 1  # the costs do differ
    base = jax.tree_util.tree_flatten_with_path(res[0][1:])[0]
    assert len(base) >= (30 if name == "spy" else 5)
    for r in res[1:]:
        for (path, a), b in zip(base, jax.tree_util.tree_leaves(r[1:])):
            np.testing.assert_array_equal(a, b, err_msg=jax.tree_util.keystr(path))
    if name == "spy":  # the signal arrives as given, at its hour, and moves nothing else
        mh, ms = res[0][1:]
        np.testing.assert_array_equal(np.asarray(mh.signal)[:, 0], y)
        np.testing.assert_array_equal(np.asarray(ms.hour.signal)[:, :, 0], np.repeat(np.asarray(y)[:, None], 12, 1))
        _, m2, _ = f(e, 80e-4 * X.cycle(0, H48), y + 1)
        for fld in T.MHour._fields:
            assert np.array_equal(getattr(mh, fld), getattr(m2, fld)) == (fld != "signal"), fld


# ------------------------------------------------------------------------------------------------
# Reference rules
# ------------------------------------------------------------------------------------------------
def test_the_rules_constants_are_the_sizings(tmp_path):
    d = json.loads(X.SIZING.read_text())
    assert X.constants() == {"two_level": (0.3, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0),
                             "memoryless": (-1.5, -2.0, 1.0, 2.0, 0.0, 0.0, 0.0),
                             "state": (0.5, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0)}
    for i, bad in enumerate((dict(d, kappa=60.0), dict(d, sigma=1.5), dict(d, period_h=8), dict(d, chosen=dict(
            d["chosen"], belief=d["chosen"]["state"])))):
        f = tmp_path / f"{i}.json"
        f.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            X.constants(f)


def test_the_two_level_rule_waits_only_when_it_should_and_can():
    n = 3
    v = lambda x: jnp.full(n, x, jnp.float32)  # noqa: E731
    base = dict(h=jnp.int32(1), fresh=jnp.bool_(False), is_dl=jnp.bool_(False), active=jnp.ones(n, bool), q=v(100.0),
                B=v(1.0), v_ref=1.0, pos=v(0.0), px=v(1.0), mid=v(1.0), value=1.0, weights=v(0.0), cash_w=1.0,
                half_spread=v(0.0), close=v(1.0), sigma=v(0.0), ret=v(0.0), mkt=jnp.zeros((n, 1)))
    pol = X.reference("two_level")

    def share(b, left, volume):
        mh = T.MHour(**base, hours_left=jnp.int32(left), rem=jnp.asarray([100.0, -100.0, 50.0]), volume=v(volume),
                     signal=jnp.asarray([b], jnp.float32))
        return np.asarray(pol.hour((), mh, None)[0]).tolist()
    assert share(0.31, 12, 1e9) == [0, 0, 0] and share(0.29, 12, 1e9) == [1, 1, 1]
    assert share(0.9, 2, 1e9) == [0, 0, 0] and share(0.9, 1, 1e9) == [1, 1, 1]  # the deadline hour
    # the cap needs 100 / (0.1 x 200) = 5 hours, twice that is 10: 11 hours left suffice, 10 do not
    assert share(0.9, 11, 200.0) == [0, 0, 0] and share(0.9, 10, 200.0) == [1, 1, 0]


def test_the_reference_rules_run_in_every_environment():
    """One tape, the same fills and costs at both caps, a surcharge in the controls only; the rule that knows
    the state avoids the expensive hours best and does not notice which signal is shown."""
    res = {}
    for r in ("two_level", "memoryless", "state"):
        for name, env in X.ENVS.items():
            f = jax.jit(jax.vmap(lambda e, p: X.run_reference(r, env, e, cell()[2], p), (0, None)))
            for cap in (2.0, X.MAX_GROSS):
                res[cap, r, name] = f(cell()[3], cell(cap)[1])
    for (cap, r, name), out in res.items():
        assert not np.asarray(out.bad | out.gross_bound | out.px_bad).any()
        other = res[2.0, r, name]
        for f in ("S", "filled", "settled"):
            np.testing.assert_array_equal(getattr(out.parents, f), getattr(other.parents, f), err_msg=f"{r} {name} {f}")
        assert (out.parents.state is None) == (name == "default")
        np.testing.assert_array_equal(out.parents.q, res[2.0, "state", "default"].parents.q)  # one tape
    share = {k[1:]: T.pooled_is(T.parents_np(o), part="state") / 80 for k, o in res.items() if k[0] == X.MAX_GROSS}
    assert share["state", "positive"] == share["state", "negative"] < share["two_level", "positive"]
    assert X.rule_signal("twap", X.observe(X.ENVS["positive"], keys(1)[0], 24)) is None


# ------------------------------------------------------------------------------------------------
# The runner's accounting checks
# ------------------------------------------------------------------------------------------------
def _result(out, ks, v0):
    import run_mandate as R
    ep = {f: np.asarray(getattr(out, f)) for f in R.EP_FIELDS}
    return dict(parents=R._parents_np(out), episode=ep, keys=np.asarray(ks), episodes=len(ks), v0=float(v0), bad=0,
                gross_bound=0, px_bad=0, settle_cap=0, gross_legs=float(ep["gross_legs"].sum()))


@pytest.mark.parametrize("rule", ["passive_first", "lazy"])
def test_the_runners_checks_take_the_surcharge(rule):
    import run_mandate as R
    _, pe, be, ep = cell()
    x = _result(runner(rule)(rates()), ep.key, pe.v0)
    chk = lambda x, on: R.check_result(x, np.asarray(ep.key), 2, be.n, be.L, "x", float(pe.v0), surcharge=on)  # noqa: E731
    assert chk(x, True) == []
    assert "fields" in chk(x, False)[0]  # a surcharged result is never a result of the search
    p = x["parents"]
    off = dict(x, parents={k: v for k, v in p.items() if k not in T.STATE_FIELDS})
    assert "fields" in chk(off, True)[0]
    assert any("parts" in r for r in chk(off, False))  # S without its surcharge part
    paid = dict(x, episode=dict(x["episode"], cash_end=x["episode"]["cash_end"] - p["state"].sum((1, 2))))
    assert any("cash" in r for r in chk(paid, True))  # a surcharge paid in cash
    legs = dict(x, parents=dict(p, state_mkt=p["state_mkt"] + 1.0))
    assert any("state check" in r for r in chk(legs, True))
    neg = dict(x, parents=dict(p, state=-p["state"], S=p["S"] - 2 * p["state"],
                               **{f: -p[f] for f in T.STATE_FIELDS[1:]}))
    assert any("state check" in r for r in chk(neg, True))
