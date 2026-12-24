"""Counter-review, R4 (CPU, inference only, no parameter is updated): is the negative within-scenario
R2 of ELTRA's volatility head a lack of ranking ability, or a level (calibration) error per scenario?
Usage: python r4_check.py <m1 raw archive> <repo root>   (run inside the review's verifica/ folder)"""
import sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[3]).resolve()))
from diagnostica import Reader
import numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, str(Path(sys.argv[2]).resolve() / 'experiments/m1'))
import run_campaign as rc

sc, setup = rc.build('full', dict(seeds=20, cost_scale=1.0)); cfg = sc.eltra
key = jax.random.fold_in(rc.M.split_key(jax.random.PRNGKey(rc.CAMPAIGN_SEED), 'validation'), 1000)
n = cfg.calib_paths
k_s, k_p = jax.random.split(key)
ids = jax.random.randint(k_s, (n,), 0, len(rc.SCENARIOS))
vb = rc.M.make_eltra_bank(key, n, setup.sim, setup.scen, sc.env, cfg)
wk = jax.random.PRNGKey(5)
w, y, reg = rc.E._sample(vb, wk, 4096, cfg.window)
kp, kt = jax.random.split(wk)
pi = np.asarray(jax.random.randint(kp, (4096,), 0, n)); ti = np.asarray(jax.random.randint(kt, (4096,), vb.lo, vb.hi + 1))
scen = np.asarray(ids)[pi]; y = np.asarray(y, float); reg = np.asarray(reg)

@jax.jit
def predict(state, windows):
    out = jax.vmap(lambda win: rc.E.skb_outputs(state, win, cfg.n_regimes))(windows)
    return out[:, :2] * state.y_sd + state.y_mu

preds = []
with tarfile.open(sys.argv[1], 'r|gz') as f:
    for m in f:
        if m.isfile() and Path(m.name).name.startswith('eltra_shard'):
            row = Reader(f.extractfile(m)).load()
            for i, _ in enumerate(row['seeds']):
                preds.append(np.asarray(predict(rc.E.EltraState(*rc.take(row['states'], i)), w), float))
P = np.stack(preds); assert P.shape[0] == 20
hist = {h: np.asarray(w[:, -1, i], float) for i, h in ((9, 24), (10, 48))}
names = [s.name for s in rc.SCENARIOS]
def r2(p, t): return 1 - np.mean((t - p) ** 2) / t.var()
def r2cal(p, t):  # R2 after the best affine recalibration inside the group = squared correlation
    return np.corrcoef(p, t)[0, 1] ** 2
print("distinct (path, time) pairs among the 4,096 windows:", len(set(zip(pi.tolist(), ti.tolist()))), "| paths:", n, "| distinct paths drawn:", len(set(pi.tolist())))
print("volatility target, per scenario: mean, sd | ELTRA (mean of 20 encoders): R2, bias/sd, corr, R2 after affine recalibration | 48 h historical estimate: R2, corr")
for s, name in enumerate(names + ['all']):
    mk = (scen == s) if s < 5 else np.ones(4096, bool)
    t = y[mk, 1]
    e_r2 = np.mean([r2(P[k, mk, 1], t) for k in range(20)])
    e_bias = np.mean([(P[k, mk, 1].mean() - t.mean()) / t.std() for k in range(20)])
    e_c = np.mean([np.corrcoef(P[k, mk, 1], t)[0, 1] for k in range(20)])
    e_cal = np.mean([r2cal(P[k, mk, 1], t) for k in range(20)])
    h = hist[48][mk]
    print(f"{name:9s} n {mk.sum():4d}  target {t.mean():.5f} {t.std():.5f} | ELTRA R2 {e_r2:+.3f} bias/sd {e_bias:+.3f} corr {e_c:+.3f} R2cal {e_cal:.3f} | hist48 R2 {r2(h, t):+.3f} corr {np.corrcoef(h, t)[0,1]:+.3f}")
print("return target, per scenario: ELTRA corr (mean of 20), share of encoders with corr > 0")
for s, name in enumerate(names + ['all']):
    mk = (scen == s) if s < 5 else np.ones(4096, bool)
    c = np.array([np.corrcoef(P[k, mk, 0], y[mk, 0])[0, 1] for k in range(20)])
    print(f"{name:9s} corr {c.mean():+.4f}  positive in {int((c > 0).sum())} of 20")
# how much of the within-scenario volatility variance is the latent regime at the window's end?
for s, name in enumerate(names):
    mk = scen == s; t = y[mk, 1]; g = reg[mk]
    within = sum(((t[g == r] - t[g == r].mean()) ** 2).sum() for r in np.unique(g))
    print(f"{name:9s} share of future-vol variance between current regimes (label known): {1 - within / ((t - t.mean()) ** 2).sum():.3f}")
print("JAX", jax.__version__)
