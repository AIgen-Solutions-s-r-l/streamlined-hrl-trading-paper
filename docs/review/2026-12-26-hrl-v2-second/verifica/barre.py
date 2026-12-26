"""Verifica sul percorso effettivo con entrambe le opzioni, nessuna politica."""
import sys
import jax
import numpy as np
sys.path.insert(0,'experiments/m1')
import run_campaign as rc

sc,old = rc.build('full',{'bars':'v1'})
_,new = rc.build('full',{'bars':'consistent'})
env = sc.env
ids = rc.layout(sc.test_paths_per_scenario)
key = rc.M.split_key(jax.random.PRNGKey(rc.CAMPAIGN_SEED),'test')


@jax.jit
def both(k, labels):
    return [rc.M.simulate_scenarios(k,s.sim,s.scen,labels,rc.M.n_bars(env)) for s in (old,new)]


print('JAX',jax.__version__,jax.devices())
tot = np.zeros((5,5),dtype=int)
for i in range(0,len(ids),512):
    a,b = jax.device_get(both(jax.random.fold_in(key,i),ids[i:i+512]))
    for field in ('regime','volume','open','close','jump'):
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
    np.testing.assert_array_equal(b.high,np.maximum.reduce([a.high,a.open,a.close]))
    np.testing.assert_array_equal(b.low,np.minimum.reduce([a.low,a.open,a.close]))
    j = slice(env.warmup,env.warmup+env.horizon)
    bad = lambda p: np.count_nonzero(((p.open>p.high)|(p.open<p.low)|(p.close>p.high)|(p.close<p.low))[:,j])
    gap = abs(b.open[:,env.warmup+1:env.warmup+env.horizon+1]/b.close[:,j]-1)
    tot[int(ids[i])] += [gap.size,bad(a),bad(b),(gap!=0).sum(),(gap>1e-6).sum()]
print('scenario barre violazioni_v1 violazioni_A9 O(t+1)!=C(t) scarto>1ppm')
for s,row in zip(rc.SCENARIOS,tot):
    print(s.name,*row)
print('Chiusure, aperture, regimi, salti e volumi invariati anche nel riscaldamento')
