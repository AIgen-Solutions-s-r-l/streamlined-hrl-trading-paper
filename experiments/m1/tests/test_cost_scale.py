"""`run_campaign.py --cost-scale`: the cost-sensitivity campaigns of protocol Sec. 8 (0.5x, 2x)
scale every cost component (half spread, impact, fee) and nothing else."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import run_campaign as RC
from m1.config import CostConfig, EnvConfig
from m1.execution import hour_step, init_port


def test_default_is_the_primary_cost_model():
    _, setup = RC.build("smoke", {})
    assert setup.cost == CostConfig()
    assert setup.cost.cost_multiplier == 1.0


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_build_scales_only_the_multiplier(scale):
    sc1, s1 = RC.build("smoke", {"cost_scale": 1.0})
    sck, sk = RC.build("smoke", {"cost_scale": scale})
    assert sk.cost == dataclasses.replace(CostConfig(), cost_multiplier=scale)
    # nothing else in the campaign changes: scale, env, PPO, ELTRA, simulator, scenarios
    assert sck == sc1
    assert (sk.env, sk.ppo, sk.eltra) == (s1.env, s1.ppo, s1.eltra)
    for a, b in zip(jax.tree_util.tree_leaves(sk.sim), jax.tree_util.tree_leaves(s1.sim)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert all(np.array_equal(sk.scen[k], s1.scen[k]) for k in s1.scen)


@pytest.mark.parametrize("bad", [-0.5, float("nan"), float("inf")])
def test_invalid_scale_is_rejected(bad):
    with pytest.raises(ValueError):
        RC.build("smoke", {"cost_scale": bad})


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_every_cost_component_scales(scale):
    """Same order, same market: spread and impact costs scale exactly by the factor, and the fee
    rate (fee / executed notional at p_exec) too; the executed quantity does not change."""
    env = EnvConfig()
    c1 = CostConfig()
    ck = CostConfig(cost_multiplier=scale)
    port = init_port(env)
    args = (jnp.float32(10.0), jnp.float32(50_000.0), jnp.float32(50_100.0), jnp.float32(2e6),
            jnp.float32(0.004))
    _, i1 = jax.jit(lambda *a: hour_step(port, *a, c1, env))(*args)
    _, ik = jax.jit(lambda *a: hour_step(port, *a, ck, env))(*args)
    assert float(ik.dq) == float(i1.dq)
    assert np.isclose(float(ik.spread_cost), scale * float(i1.spread_cost), rtol=1e-6)
    assert np.isclose(float(ik.impact_cost), scale * float(i1.impact_cost), rtol=1e-6)
    rate = lambda i: float(i.fee) / (abs(float(i.dq)) * float(i.p_exec))  # noqa: E731
    assert np.isclose(rate(ik), scale * rate(i1), rtol=1e-6)
    assert np.isclose(rate(i1), c1.fee, rtol=1e-6)


def test_cli_option_default_and_forwarding(monkeypatch, tmp_path):
    """--cost-scale defaults to 1.0, and the GPU workers receive the same value."""
    seen = {}

    def fake_build(scale, overrides):
        seen.update(overrides)
        raise SystemExit(0)
    monkeypatch.setattr(RC, "build", fake_build)
    for argv, want in ([[], 1.0], [["--cost-scale", "2.0"], 2.0], [["--cost-scale", "0.5"], 0.5]):
        monkeypatch.setattr("sys.argv", ["run_campaign.py", "--scale", "smoke", "--out",
                                         str(tmp_path), *argv])
        with pytest.raises(SystemExit):
            RC.main()
        assert seen["cost_scale"] == want

    calls = []

    class P:
        def __init__(self, cmd, env):
            calls.append(cmd)

        def wait(self):
            return 0
    monkeypatch.setattr(RC.subprocess, "Popen", P)
    args = type("A", (), dict(scale="full", out=tmp_path, arms=["hrl2"], seeds=None,
                              cost_scale=0.5, bars="v1"))()
    RC.spawn("a", args, [[0], [1]])
    assert all(c[c.index("--cost-scale") + 1] == "0.5" for c in calls) and len(calls) == 2


def test_git_info_falls_back_to_source_commit(monkeypatch):
    """On a pod the repository is a `git archive` (no .git): the commit comes from SOURCE_COMMIT,
    set by tools/runpod_run.py."""
    def no_git(*a, **k):
        raise FileNotFoundError("not a git repository")
    monkeypatch.setattr(RC.subprocess, "check_output", no_git)
    monkeypatch.setenv("SOURCE_COMMIT", "0123abcd")
    g = RC.git_info()
    assert g["commit"] == "0123abcd" and g["dirty"] is False and g["source"] == "git archive"
    monkeypatch.delenv("SOURCE_COMMIT")
    assert RC.git_info()["commit"] is None
