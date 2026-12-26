"""Verifica di A9 su sei archivi. Non importa codice della campagna."""
import hashlib
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from diagnostica import Reader

ROOT = Path('results/m1')
RAW = Path(sys.argv[1])
METHODS = ['hrl2','flat','hrl3','hrl2_no_eltra','hrl2_no_skb','buy_and_hold']
RULES = ['buy_and_hold','cash','random','mean_reversion_z2','ma_5_20','ma_10_50','momentum_12h']


def read(folder):
    archive = RAW / (('m1-' if folder.startswith('replica') else '') + folder + '-raw.tar.gz')
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert any(digest+'  '+archive.name in p.read_text().splitlines() for p in ROOT.glob('*raw-SHA256SUMS'))
    data, val = {}, defaultdict(list)
    with tarfile.open(archive, 'r|gz') as f:
        for member in f:
            if not member.isfile() or not Path(member.name).name.startswith(('train_', 'test_shard')):
                continue
            row = Reader(f.extractfile(member)).load()
            assert row.get('bars','v1') == ('consistent' if folder.startswith('replica') else 'v1')
            if 'validation' in row:
                val[row['arm']].extend(row['validation'])
            else:
                np.testing.assert_array_equal(row['scenario_ids'], np.repeat(np.arange(5),1024))
                for method, seeds in row['results'].items():
                    for s, metrics in seeds.items():
                        assert (method,s) not in data
                        data[method,s] = metrics
    print(folder)
    selected = json.loads((ROOT/folder/'selection.json').read_text())
    for arm in METHODS[:5]:
        grid = {}
        rates = [1e-4,3e-4,1e-3]
        scores = []
        for rate in rates:
            rows = [r for r in val[arm] if r['lr']==rate]
            assert sorted(r['seed'] for r in rows)==list(range(20))
            scores.append([r['net_return'] for r in sorted(rows,key=lambda r:r['seed'])])
            grid[rate] = np.mean([r['net_return'] for r in rows])
        best = max(grid,key=grid.get)
        assert selected[arm]['lr']==best
        print(arm, best, 'val pp', *[round(x*100,7) for x in grid.values()])
        if folder in ('m1-campaign-2026-12-18','replica-a9-primary'):
            # Sensibilità descrittiva post hoc, nessuna nuova valutazione sul test.
            scores = np.array(scores)
            omit = (scores.sum(axis=1,keepdims=True)-scores).argmax(axis=0)
            sample = np.random.default_rng(20261226).integers(20,size=(10000,20))
            winner = scores[:,sample].mean(axis=2).argmax(axis=0)
            print('  cambi di scelta omettendo un seed su 20',sum(omit!=rates.index(best)),
                  'ricampionando i seed su 10000',sum(winner!=rates.index(best)))
    count = 0
    for r in json.loads((ROOT/folder/'per_seed.json').read_text()):
        if r['scenario']!='all':
            continue
        for k, arr in data[r['method'],r['seed']].items():
            assert len(arr)==5120 and abs(arr.mean()-r[k])<1e-12
            if k in ('mean_weight','net_return','turnover'):
                assert np.isfinite(arr).all()
            count += 1
    assert count==2880
    print(count, 'medie verificate, nessuna imputazione')
    return data


def test(data, folder):
    x = np.array([[data[m,s]['net_return'] for s in range(20)] for m in METHODS],float)*100
    net = x.mean(axis=2)
    diff = x[0]-x[1:]
    d = diff.mean(axis=2)
    delta = d.mean(axis=1)
    p = [stats.ttest_1samp(y,-.25,alternative='greater').pvalue if i==1
         else stats.ttest_1samp(y,0).pvalue for i,y in enumerate(d)]
    holm = np.empty(5)
    running = 0
    for rank,i in enumerate(np.argsort(p)):
        running = max(running, (5-rank)*p[i])
        holm[i] = min(1.,running)
    # Pesi di ricampionamento comuni ai cinque confronti. Seed 0 come nell'analisi originale.
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        w = np.bincount(rng.integers(20,size=20),minlength=20)/20
        e = rng.integers(1024,size=(5,1024))+1024*np.arange(5)[:,None]
        freqs = np.bincount(e.ravel(),minlength=5120)/5120
        boot.append((diff @ freqs) @ w)
    ci = np.percentile(boot,[2.5,97.5],axis=0)
    print(folder, 'H media sd IC95(t) IC95(incrociato) p Holm')
    compare = json.loads((ROOT/folder/'analysis.json').read_text())['comparisons']
    for i,rec in enumerate(compare):
        t = stats.t.interval(.95,19,loc=delta[i],scale=stats.sem(d[i]))
        print(i+1, *[f'{z:.9g}' for z in [delta[i],d[i].std(ddof=1),*t,*ci[:,i],p[i],holm[i]]])
        np.testing.assert_allclose([delta[i], *t, *ci[:,i]],
            [100*r[k] for r,k in [(rec,'mean'),(rec,'ci_low'),(rec,'ci_high'),
              (rec['bootstrap'],'ci_low'),(rec['bootstrap'],'ci_high')]],atol=1e-10)
        np.testing.assert_allclose([p[i],holm[i]],[rec.get('noninferiority',rec)['p'],rec['p_holm']],rtol=1e-9,atol=0)
    weights = np.array([data['flat',s]['mean_weight'].mean() for s in range(20)])
    for group in (weights<.001,weights>.99,(weights>=.001)&(weights<=.99)):
        if group.any():
            print('flat n, peso medio, H1 pp',group.sum(),weights[group].mean(),d[0,group].mean())
    print('Medie pp', net.mean(axis=1),'sd buy and hold',net[-1].std())
    print('sd random pp',np.std([data['random',s]['net_return'].mean()*100 for s in range(20)],ddof=1))
    return delta,holm,net[:5]


for suffix in ('','-cost0.5','-cost2'):
    a = 'm1-campaign-2026-12-18'+suffix
    b = 'replica-a9'+(suffix or '-primary')
    old,new = read(a),read(b)
    n = 0
    for m in RULES:
        for s in range(20):
            for k,v in old[m,s].items():
                assert np.array_equal(v,new[m,s][k])
                n += 1
    assert n==1680
    print(n,'array delle regole identici')
    x,p,u = test(old,a)
    y,q,v = test(new,b)
    lo,hi = stats.t.interval(.9,19,loc=(v-u).mean(axis=1),scale=stats.sem(v-u,axis=1))
    print('Variazioni e IC90 pp')
    for m,z,l,h in zip(METHODS,(v-u).mean(axis=1),lo,hi):
        print(m,*[round(t,7) for t in (z,l,h)])
    dz = (v[0]-v[1])-(u[0]-u[1])
    print('Variazione H1, IC95 appaiato solo sui seed, post hoc',dz.mean(),
          *stats.t.interval(.95,19,loc=dz.mean(),scale=stats.sem(dz)))
    print('a',np.flatnonzero((p<.05)!=(q<.05))+1,'b',np.any(x[[1,4]]*y[[1,4]]<0),
          'c',np.any(v.mean(axis=1)>0),'d',np.any((lo<=-.25)|(hi>=.25)))
