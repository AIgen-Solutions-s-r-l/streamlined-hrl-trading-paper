#!/usr/bin/env python
"""What M1 ran, against the theory of Sections 4 and 9 (external review of 2026-12-24, R2 and R5).

Descriptive, written after the outcomes. Nothing is trained and no test episode is generated.

1. The rows of the paper's table "theory / what M1 ran": for each fact, the file and line of the code that
   holds it. The script fails if the quoted code is not on exactly one line of the file.
2. The same facts observed on one simulated episode of 720 hours per architecture, with untrained
   policies: number of decisions per level, block rewards, trading after an order is complete, the
   reward formula and its CVaR buffer, cash after a purchase with all capital.
3. Parameters of every arm, ELTRA included, counted on the arrays that the code creates and
   compared with accounting.json; analytic training FLOPs per environment step.
4. Weight of a residual 24 hours ahead in the advantage estimator (GAE), per level.

Starting points: verifica/verifica_m1.py of the external review (branch
codex/hrl-v2-review-2026-12-24; the GAE weights) and the counter-review
(docs/review/2026-12-24-hrl-v2-oracle/CONTRO-REVIEW.md, R2; the code locations).

usage: cd experiments/m1 && uv run python ../../checks/m1_systems.py      (CPU, about a minute)
Writes checks/m1_systems.out.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "experiments" / "m1"
sys.path.insert(0, str(M1))
CAMPAIGN = ROOT / "results" / "m1" / "m1-campaign-2026-12-18"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import run_campaign as rc  # noqa: E402
from m1 import arms as A  # noqa: E402
from m1 import eltra as E  # noqa: E402
from m1 import execution as X  # noqa: E402
from m1.market import Normalizer  # noqa: E402

lines: list[str] = []


def dicts(x):
    """Every dictionary inside a JSON value."""
    if isinstance(x, (dict, list)):
        if isinstance(x, dict):
            yield x
        for y in x.values() if isinstance(x, dict) else x:
            yield from dicts(y)


def say(s: str = "") -> None:
    lines.append(s)


def need(ok, what: str) -> None:
    if not bool(ok):
        raise SystemExit(f"CHECK FAILED: {what}")


def at(file: str, code: str) -> str:
    """`file:line` of the only line of experiments/m1/<file> that contains `code`."""
    hits = [i for i, x in enumerate((M1 / file).read_text().splitlines(), 1) if code in x]
    need(len(hits) == 1, f"{code!r} on {len(hits)} lines of {file}")
    return f"{file}:{hits[0]}"


# --- 1. code locations ---------------------------------------------------------------------------
FACTS = [
    ("decision times", [
        ("m1/config.py", "k_spa: int = 24", "SPA every 24 hours"),
        ("m1/config.py", "k_taa: int = 4", "tactical level every 4 hours"),
        ("m1/arms.py", 'return {"flat": 1, "spa": env.k_spa, "taa": env.k_taa, "eoa": 1}[level]', "one interval per level"),
        ("m1/arms.py", "days = _reshape(hx_all, D, k_spa)", "the episode is cut into fixed days"),
        ("m1/arms.py", "return 1 + jnp.round(u * (k - 1)).astype(jnp.int32)", "deadline inside the block, 1..K hours"),
        ("m1/arms.py", "dirv = dirv._replace(active=dirv.active & ~done)", "a completed order is not followed by another before the next decision"),
    ]),
    ("discount", [
        ("m1/config.py", "gamma: float = 0.9995", "per hour"),
        ("m1/arms.py", "r = hi.reward.sum() * s.ppo.reward_scale_portfolio", None),  # once per level with blocks
        ("m1/arms.py", "gamma = s.ppo.gamma ** level_interval(lv, s.env)", "gamma^K at the continuation"),
    ]),
    ("SPA reward", [
        ("m1/execution.py", "reward = ret - (env.lambda_risk * cv + env.lambda_dd * dd) / 24.0", "hourly reward"),
        ("m1/config.py", "lambda_risk: float = 0.1", "CVaR weight"),
        ("m1/config.py", "lambda_dd: float = 0.01", "drawdown weight"),
    ]),
    ("CVaR", [
        ("m1/config.py", "cvar_window: int = 168", "hours"),
        ("m1/config.py", "cvar_beta: float = 0.95", "confidence level"),
        ("m1/execution.py", "return Port(v0, jnp.float32(0.0), v0, v0, v0, jnp.zeros((env.cvar_window,), jnp.float32),", "the buffer starts at zero losses"),
        ("m1/metrics.py", 'out["episode_cvar95"] = float(cvar_ru(-ep["net_return"], 0.95))', "the results table: across episodes"),
    ]),
    ("SPA action", [
        ("m1/arms.py", 'ACT_DIMS = {"flat": 1, "spa": 2, "taa": 2, "eoa": 1}', "SPA: weight and urgency; in hrl3, band centre and half-width"),
        ("m1/config.py", "max_leverage: float = 1.0", "the only risk limit, fixed"),
    ]),
    ("execution", [
        ("m1/execution.py", "p_exec = close * (1.0 + sgn * (hs + imp))", "market orders only"),
        ("m1/execution.py", "part = notional / jnp.maximum(volume_next, 1.0)", "impact at the volume of the next hour"),
        ("m1/execution.py", "value = cash + units * close_next", "marked at the next close"),
        ("m1/simulator.py", "open_ = close * (1.0 + 0.001 * jax.random.normal(k_o, (n_steps,)))", "base scenario: an open is drawn around the close of its own bar"),
        ("m1/simulator.py", "open=jnp.concatenate([c2[:1], c2[:-1]]),", "rescaled scenarios: an open is the previous close"),
        ("m1/arms.py", "order = jnp.where(dirv.active, jnp.where(forced, rem, frac * rem), 0.0)", "a fraction of the remainder; all of it at the deadline"),
        ("m1/arms.py", "active = jnp.abs(x) * close / port.value > env.done_tol", "smaller orders are not worked"),
        ("m1/arms.py", "complete = jnp.abs(rem2) * hx.close_next / port2.value < env.done_tol", "complete within the tolerance"),
        ("m1/config.py", "done_tol: float = 1e-4", "tolerance, fraction of portfolio value"),
    ]),
    ("EOA reward", [
        ("m1/arms.py", "r = (-slip / dirv.v_arr - env.lambda_fees * info.fee / dirv.v_arr", "shortfall and fees"),
        ("m1/arms.py", "- env.lambda_speed * jnp.abs(rem2) / absx)", "unfilled fraction"),
        ("m1/config.py", "lambda_impact: float = 0.0", "impact is inside the shortfall"),
        ("m1/config.py", "lambda_speed: float = 1e-4", "per hour"),
    ]),
    ("weight constraint", [
        ("m1/execution.py", "return jnp.clip(w, 0.0, env.max_leverage) * port.value / close", "applied to the target, before costs"),
        ("m1/baselines.py", "return jnp.where(bought, hold, v0 / close)", "buy-and-hold buys with all capital"),
        ("m1/execution.py", "cash = port.cash - dq * p_exec - fee", "costs are paid from cash, which can become negative; no interest"),
    ]),
]
say("1. THE CODE BEHIND EACH ROW OF THE TABLE (experiments/m1/)")
for row, facts in FACTS:
    say(f"   {row}")
    for file, code, note in facts:
        if note is None:
            hits = [i for i, x in enumerate((M1 / file).read_text().splitlines(), 1) if code in x]
            need(len(hits) == 3, "block reward in the SPA of hrl2, the tactical level and the SPA of hrl3")
            say(f"      {file}:{','.join(map(str, hits))}  hourly rewards summed without discount inside a block")
        else:
            say(f"      {at(file, code)}  {note}")
sc, setup = rc.build("full", dict(seeds=20, cost_scale=1.0))
env, ppo = setup.env, setup.ppo
need(env.horizon == 720 and env.max_leverage == 1.0 and ppo.gae_lambda == 0.95, "campaign configuration")
conf = json.loads((CAMPAIGN / "config.json").read_text())
for k, v in (("k_spa", 24), ("k_taa", 4), ("cvar_window", 168), ("lambda_risk", 0.1), ("lambda_dd", 0.01),
             ("done_tol", 1e-4), ("gamma", 0.9995), ("gae_lambda", 0.95), ("lambda_speed", 1e-4)):
    found = [d[k] for d in dicts(conf) if k in d]
    need(found and all(x == v for x in found), f"{k} = {v} wherever it is in the campaign's config.json: {found}")
say("   the same constants are in the primary campaign's config.json")
g = ppo.gamma
say(f"   last reward of a 24-hour block: weight 1 in the code, gamma^23 = {g ** 23:.6f} in the theory, difference "
    f"{100 * (1 - g ** 23):.2f} %; for a 4-hour block {100 * (1 - g ** 3):.2f} %")
say()

# --- 2. the same facts, observed -----------------------------------------------------------------
say("2. OBSERVED ON ONE SIMULATED EPISODE PER ARCHITECTURE, UNTRAINED POLICIES (720 hours, key 0)")
key = jax.random.PRNGKey(0)
nf = setup.eltra.n_features
norm = Normalizer(jnp.zeros(nf), jnp.ones(nf))
eparams = E.init_params(jax.random.fold_in(key, 1), setup.eltra)
state = E.EltraState(eparams, jnp.zeros(nf), jnp.ones(nf), jnp.zeros(2), jnp.ones(2), jnp.float32(1.0))


def cvar(buf: np.ndarray, beta: float = 0.95) -> float:
    s, n = np.sort(buf), len(buf)
    k = int(np.ceil(beta * n - 1e-9))
    return ((k - beta * n) * s[k - 1] + s[k:].sum()) / ((1 - beta) * n)


for name in ("hrl2", "hrl3", "flat"):
    spec = A.ARMS[name]
    ep = A.episodes_for(spec, setup, jax.random.fold_in(key, 2), jnp.zeros((1,), jnp.int32), norm, state, 1)
    params = A.init_params(jax.random.fold_in(key, 3), spec, setup)
    one = jax.tree_util.tree_map(lambda a: a[0], ep)
    traj, hi = jax.jit(lambda e, k: A.rollout(params, e, k, spec, setup, False))(one, jax.random.fold_in(key, 4))
    traj, hi = jax.tree_util.tree_map(np.asarray, (traj, hi))
    say(f"   {name}: policy evaluations per level " + ", ".join(f"{lv} {traj[lv].reward.shape[0]}" for lv in traj))
    # reward of every hour from the hourly returns alone
    buf, peak, val, worst = np.zeros(168), 1.0, 1.0, 0.0
    for t, ret in enumerate(hi.ret.astype(float)):
        val *= 1 + ret
        peak = max(peak, val)
        buf[t % 168] = -ret
        worst = max(worst, abs(ret - (0.1 * cvar(buf) + 0.01 * (1 - val / peak)) / 24 - hi.reward[t]))
    need(worst < 1e-6, f"{name}: hourly reward {worst}")
    for lv in set(traj) - {"eoa"}:
        n = traj[lv].reward.shape[0]
        blocks = hi.reward.astype(float).reshape(n, -1).sum(1) * ppo.reward_scale_portfolio
        need(np.abs(blocks - traj[lv].reward).max() < 1e-4, f"{name} {lv}: plain sums")
    say("      hourly reward = return - (0.1 CVaR_0.95 of 168 hours, zeros first, + 0.01 drawdown) / 24; level rewards = plain "
        "sums over the block")
    if name != "flat":
        idle = hi.order_active < 0.5
        need(np.all(hi.notional[idle] == 0), "no trade without an active order")
        k = 24 if name == "hrl2" else 4
        first = hi.order_active.reshape(-1, k)
        need(np.all(np.diff(first, axis=1) <= 0), "an order never restarts inside a block")
        need(idle.any(), "some hours have no order to work")
        say(f"      in the hours after an order is complete nothing is traded; no order starts inside a {k}-hour block")
port = X.init_port(env)
one_dollar = jnp.float32(1.0)
p2, info = X.hour_step(port, X.target_units(port, jnp.float32(1.0), one_dollar, env), one_dollar, one_dollar,
                       jnp.float32(1e6), jnp.float32(0.005), setup.cost, env)
need(float(p2.cash) < 0, "negative cash")
need(abs(float(p2.cash) + float(info.spread_cost + info.impact_cost + info.fee)) < 1.0, "cash = - costs")
say("   a purchase with target weight 1 leaves negative cash, equal to its costs (within 1 of 1,000,000)")
buf = np.zeros(168)
buf[0] = 1.0
say(f"   CVaR of the buffer after one loss L, the other 167 entries zero: {cvar(buf):.4f} L")
rows = json.loads((CAMPAIGN / "per_seed.json").read_text())
bh = {r["mean_weight"] for r in rows if r["method"] == "buy_and_hold" and r["scenario"] == "all"}
need(len(bh) == 1, "buy-and-hold is the same for every seed")
say(f"   mean exposure of buy-and-hold on the test set (per_seed.json): {bh.pop():.3f}")
say()

# --- 3. parameters and training cost -------------------------------------------------------------
say("3. PARAMETERS AND TRAINING COST PER ARM (primary campaign)")
acc = json.loads((CAMPAIGN / "accounting.json").read_text())["methods"]
size = lambda tree: sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(tree))  # noqa: E731
n_eltra = size(eparams)
say(f"   {'arm':<14}{'policies':>9}{'ELTRA':>8}{'total':>9}{'analytic FLOPs/step':>21}{'steps/s':>9}")
flops, rate = {}, {}
for name, spec in A.ARMS.items():
    n_pol = size(jax.eval_shape(lambda k, sp=spec: A.init_params(k, sp, setup), key))
    ne = n_eltra if spec.uses_eltra else 0
    a = acc[name]
    need((n_pol, ne) == (a["policy_params"], a["eltra_params"]), f"{name}: accounting.json")
    flops[name] = a["train_flops_per_run"] / a["env_steps_per_run"]
    rate[name] = a["env_steps_per_s"]
    say(f"   {name:<14}{n_pol:>9,}{ne:>8,}{n_pol + ne:>9,}{flops[name]:>21,.0f}{rate[name]:>9,.0f}")
tot = lambda n: acc[n]["policy_params"] + acc[n]["eltra_params"]  # noqa: E731
say(f"   hrl2 against flat: parameters x{tot('hrl2') / tot('flat'):.2f}, analytic FLOPs per environment step "
    f"x{flops['hrl2'] / flops['flat']:.2f}, measured wall-clock per step x{rate['flat'] / rate['hrl2']:.2f}")
say("   FLOPs: policy training and ELTRA inference (accounting.json); the supervised training of ELTRA is not included")
say()

# --- 4. GAE --------------------------------------------------------------------------------------
say("4. ADVANTAGE ESTIMATOR: weight (gamma^K lambda)^(24/K) of a residual 24 hours ahead, no termination in between")
lam = ppo.gae_lambda
for lv, who in (("flat", "flat"), ("taa", "tactical level of hrl3"), ("spa", "SPA")):
    K = A.level_interval(lv, env)
    n = 24 // K
    tr = rc.A.ppo_mod.Traj(*[jnp.zeros((1, n + 2))] * 8)
    # impulse in the reward 24 hours ahead, zero values: the advantage at 0 is the weight
    tr = tr._replace(reward=tr.reward.at[0, n].set(1.0))
    adv, _ = rc.A.ppo_mod.gae(tr, g ** K, lam)
    w = (g ** K * lam) ** n
    need(abs(float(adv[0, 0]) - w) < 1e-6, f"{lv}: the code's GAE gives the same weight")
    say(f"   {who:<24} K = {K:>2} h, lambda = {lam} per decision: {w:.3f}")
say("   the code's own gae() returns the same weights")

(ROOT / "checks" / "m1_systems.out").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
