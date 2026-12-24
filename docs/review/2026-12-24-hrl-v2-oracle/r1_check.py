"""Counter-review, R1 (CPU, read-only): what the OHLC defect changes in the agents' inputs.
Run from the repo root at cbda581: uv run --project experiments/m1 --frozen python r1_check.py"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / "experiments/m1"))
import jax, jax.numpy as jnp
import run_campaign as rc
from m1.features import compute_features

sc, setup = rc.build("full", dict(seeds=20, cost_scale=1.0))
ids = rc.layout(sc.test_paths_per_scenario)
key = rc.M.split_key(jax.random.PRNGKey(rc.CAMPAIGN_SEED), "test")
n_bars = rc.M.n_bars(sc.env)
names = [s.name for s in rc.SCENARIOS]
done = set()
print("feature index: 0 = log return r, 1 = log(H/L), 2 = log(H/C), 3 = log(C/L); 41-44 = rolling means of log(H/L)")
for a, b in rc._chunks(len(ids), rc.TEST_CHUNK):
    s = int(ids[a])
    if s in done: continue
    done.add(s)
    p = rc.M.simulate_scenarios(jax.random.fold_in(key, a), setup.sim, setup.scen, ids[a:b], n_bars)
    O, H, L, C, V = [np.asarray(x, np.float64) for x in (p.open, p.high, p.low, p.close, p.volume)]
    f0 = np.asarray(jax.vmap(compute_features)(p.close, p.high, p.low, p.volume), np.float64)
    f1 = np.asarray(jax.vmap(compute_features)(p.close, jnp.maximum(p.high, p.open), jnp.minimum(p.low, p.open), p.volume), np.float64)
    changed = [j for j in range(f0.shape[-1]) if np.abs(f0[..., j] - f1[..., j]).max() > 1e-7]
    viol_o = np.mean((O < L) | (O > H)); viol_c = np.mean((C < L) | (C > H))
    r = f0[..., 0]; rs = np.expm1(r)[:, 1:]; a_ = np.abs(rs)        # simple return of bar t
    hl0, lh0, ll0 = f0[:, 1:, 1], f0[:, 1:, 2], f0[:, 1:, 3]
    hl1, lh1, ll1 = f1[:, 1:, 1], f1[:, 1:, 2], f1[:, 1:, 3]
    line = f"{names[s]:9s} open outside [L,H] {viol_o:8.4%}  close outside {viol_c:8.4%}  features changed by the fix: {changed}"
    if s > 0:
        # original construction: H/C = 1+a/2, C/L = 1/(1-a/2): exact functions of |r|
        e_orig = max(np.abs(lh0 - np.log1p(a_/2)).max(), np.abs(ll0 + np.log1p(-a_/2)).max())
        # fixed construction: for r>0 L=O -> C/L = 1+r ; for r<0 H=O -> H/C = 1/(1+r)
        lh_f = np.where(rs < 0, -np.log1p(rs), np.log1p(a_/2)); ll_f = np.where(rs > 0, np.log1p(rs), -np.log1p(-a_/2))
        e_fix = max(np.abs(lh1 - lh_f).max(), np.abs(ll1 - ll_f).max())
        line += f"\n          original H,L are a function of the return alone: max abs error {e_orig:.2e}; after the fix too: {e_fix:.2e}"
        line += f"\n          mean log(H/L): {hl0.mean():.6f} -> {hl1.mean():.6f} (x{hl1.mean()/hl0.mean():.3f}); corr(log(H/L), |r|) {np.corrcoef(hl0.ravel(), np.abs(r[:,1:]).ravel())[0,1]:.6f} -> {np.corrcoef(hl1.ravel(), np.abs(r[:,1:]).ravel())[0,1]:.6f}"
    else:
        line += f"\n          base: corr(log(H/L), |r|) = {np.corrcoef(hl0.ravel(), np.abs(r[:,1:]).ravel())[0,1]:+.4f}; mean log(H/L) {hl0.mean():.6f}; corr(log(H/L), regime vol) n/a (H,L are i.i.d. noise around the close in v1's generator)"
    print(line)
print("JAX", jax.__version__)
