"""Analisi esplorativa CPU di ELTRA per scenario. Usa il medesimo campione di validazione
della campagna primaria e i suoi encoder salvati. Non esegue addestramento.
Uso: python validazione.py /percorso/m1-campaign-2026-12-18-raw.tar.gz /percorso/del/repository
Serve l'ambiente uv di experiments/m1. Vedere LEGGIMI.md.
"""
import sys, hashlib, tarfile
from pathlib import Path
from diagnostica import Reader, EXPECTED
import numpy as np
import jax
import jax.numpy as jnp
sys.path.insert(0,str(Path(sys.argv[2]).resolve()/'experiments/m1'))
import run_campaign as rc
from m1.features import compute_features

sc, setup = rc.build('full',dict(seeds=20,cost_scale=1.0))
cfg=sc.eltra
key=jax.random.fold_in(rc.M.split_key(jax.random.PRNGKey(rc.CAMPAIGN_SEED),'validation'),1000)
nuovo = '--nuovo' in sys.argv
if nuovo:
    key=jax.random.PRNGKey(20261224)
    print('Campione diagnostico supplementare della review, chiave 20261224')
n=cfg.calib_paths
k_s,k_p=jax.random.split(key)
ids=jax.random.randint(k_s,(n,),0,len(rc.SCENARIOS))
vb=rc.M.make_eltra_bank(key,n,setup.sim,setup.scen,sc.env,cfg)
wk=jax.random.PRNGKey(5)
w,y,reg=rc.E._sample(vb,wk,4096,cfg.window)
pi=jax.random.randint(jax.random.split(wk)[0],(4096,),0,n)
scenario=np.asarray(ids[pi])
y=np.asarray(y,dtype=float)
reg=np.asarray(reg)
def r2(pred, real):
    return 1-((real-pred)**2).mean(axis=-1)/real.var()
@jax.jit
def predict(state,windows):
    out=jax.vmap(lambda win:rc.E.skb_outputs(state,win,cfg.n_regimes))(windows)
    return out[:,:2]*state.y_sd+state.y_mu,out[:,2:7].argmax(axis=-1)
archive=Path(sys.argv[1])
with archive.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=EXPECTED: raise ValueError('Archivio inatteso')
# Stress sulle sole feature, senza riaddestrare i modelli. Corregge anche il warm-up.
paths=rc.M.simulate_scenarios(k_p,setup.sim,setup.scen,ids,rc.M.n_bars(sc.env)+cfg.target_horizon)
opening=paths.open
features2=jax.vmap(compute_features)(paths.close,jnp.maximum(opening,paths.high),jnp.minimum(opening,paths.low),paths.volume)
wb,yb,rb=rc.E._sample(vb._replace(feats=features2),wk,4096,cfg.window)
assert np.array_equal(reg,rb) and np.array_equal(y,yb)
assert np.array_equal(np.array(w)[scenario==0],np.array(wb)[scenario==0])
results={}
alt=[]
errors=[]
with tarfile.open(archive,'r|gz') as f:
    for m in f:
        if not m.isfile() or not Path(m.name).name.startswith('eltra_shard'): continue
        row=Reader(f.extractfile(m)).load()
        for i,seed in enumerate(row['seeds']):
            state=rc.E.EltraState(*rc.take(row['states'],i))
            dp,cls=map(np.asarray,predict(state,w))
            dp2,cls2=map(np.asarray,predict(state,wb))
            alt.append((dp2,cls2,cls))
            ref=row['diag'][i]
            results[seed]=dp
            errors.append([r2(dp[:,0],y[:,0])-float(ref['r2_return']),
                r2(dp[:,1],y[:,1])-float(ref['r2_vol']),
                (cls==reg).mean()-float(ref['regime_accuracy'])])
assert len(results)==20
pred=np.stack([results[k] for k in sorted(results)])
print('JAX',jax.__version__,jax.devices()[0].platform)
if not nuovo:
    print('Scarto assoluto massimo rispetto ai log per R² rendimento, R² volatilità, accuratezza')
    print(np.max(np.abs(errors),axis=0))
print('R² medio dei 20 modelli. La media del target è ricalcolata nel gruppo considerato.')
for idx,name in enumerate([i.name for i in rc.SCENARIOS]+['tutti']):
    mask=(scenario==idx) if idx<5 else np.ones(4096,dtype=bool)
    print(name,mask.sum(), 'rendimento',r2(pred[:,mask,0],y[mask,0]).mean(),
          'volatilità',r2(pred[:,mask,1],y[mask,1]).mean())
# Quota della variabilità totale del target spiegata dalle 5 medie campionarie.
# È un'identità descrittiva, gli scenari non sono una feature fornita all'agente.
for j,title in enumerate(['rendimento','volatilità']):
    means=np.array([y[scenario==i,j].mean() for i in range(5)])
    vp=y[:,j]
    resid=vp-means[scenario]
    print(title,'quota tra scenari',1-np.mean(resid**2)/vp.var(),
          'R² con varianza entro scenari al denominatore',1-np.mean((pred[:,:,j]-vp)**2)/np.mean(resid**2))

# Due riferimenti causali disponibili al tempo t. Feature 9 e 10, fino a t incluso.
print('R² del rendimento previsto sempre nullo',r2(0., y[:,0]))
for i,h in [(9,24),(10,48)]:
    past_vol=np.asarray(w[:,-1,i],dtype=float)
    print(f'R² volatilità con stima storica a {h} ore',r2(past_vol,y[:,1]))
print('N. di modelli con R² positivo entro scenario per la volatilità')
for idx,item in enumerate(rc.SCENARIOS):
    mask = scenario==idx
    print(item.name, int(np.sum(r2(pred[:,mask,1],y[mask,1])>0)))

newpred=np.stack([m[0] for m in alt])
print('Sensibilità al solo ritocco di massimi e minimi a modelli congelati, campione aggregato')
print('R² medio rendimento e volatilità', *[r2(newpred[:,:,i],y[:,i]).mean() for i in [0,1]])
print('Accuratezza regime prima e dopo',np.mean([cls==reg for _,_,cls in alt]),np.mean([cls==reg for _,cls,_ in alt]))
print('Quota classificazioni del regime modificate nei quattro scenari trasformati',np.mean([a[scenario>0]!=b[scenario>0] for _,a,b in alt]))
