"""E0 ed E1a. Legge solo dati, nessun modello eseguito."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from statistics import mean

import numpy as np
from diagnostica import Reader

ROOT = Path('results/exec-study')
RAW = Path(sys.argv[1])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def archive(name, expected):
    path = RAW/name
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    with tarfile.open(path,'r|gz') as f:
        for member in f:
            if member.isfile():
                yield member.name, f.extractfile(member).read()


fr = json.loads((ROOT/'freeze.json').read_text())
sel = json.loads((ROOT/'selection.json').read_text())
assert sha((ROOT/'freeze.json').read_bytes())==sel['freeze_sha256']
assert sha(Path('docs/exec-study-protocol.md').read_bytes())==fr['protocol_sha256']
for name,digest in fr['start']['records'].items():
    assert sha(Path(name).read_bytes())==digest
files = [Path('experiments/xl',p) for p in
         ['run_mandate.py','run_exec.py','uv.lock','tools/exec_sizing.json','tools/exec_budget.py']]
for folder in ['xl/xl','envs_xl/src','m1/m1']:
    files += [p for p in Path('experiments',folder).rglob('*') if p.suffix in ('.json','.py')]
code = sha(''.join(f'{p} {sha(p.read_bytes())}\n' for p in sorted(files)).encode())
assert code==fr['code_sha256']
print('Hash codice, protocollo, freeze e calibrazioni verificati',code,fr['protocol_sha256'],sel['freeze_sha256'])
ledger = [json.loads(s) for s in (ROOT/'ledger.jsonl').read_text().splitlines()]
assert len(ledger)==8 and all(r['kind']=='exploration' for r in ledger)
for r in ledger:
    print(r['ts'],r['cycle'],r['status'],r.get('closes',r['row_id'])[:8],r['commit'][:7],r.get('usd'))
print('USD, ore GPU',*[sum(r[k] for r in ledger if 'closes' in r) for k in ('usd','gpu_hours')])
for name,b in archive('exec-study-E0-runs.tar.gz','a1be2087fd150ca57d3529ffa2c52d0fbbc27575d5f29322b0990db141f69aa2'):
    if name.endswith('/bench.json'):
        x = json.loads(b)
        print(name,x['started'],'env',x['n_envs'],'reps',x['reps'],'+ 1',
              list(x['arms']),[round(v['sim_hours_per_s']) for v in x['arms'].values()])
    if name.endswith('/smoke/E1a/config_e1a-1.json'):
        config = json.loads(b)
        print(name,config['commit'][:7],config['note'],config['started'])
        assert '--smoke' in config['argv'] and b'"root": 517502' in b
    if name.endswith('/job.log') and name.count('/')==1:
        for line in b.decode().splitlines():
            if 'tiled scan' in line or 'PermissionError:' in line:
                print(name,line)
    if name.endswith('/summary.json'):
        print(name,json.loads(b).get('checks'))

def key(r):
    return (r['arm'],r['learning_rate'],float(r['horizon']),r['seed'])


def stop(points,ref):
    passive = ref['passive_first']
    gain = passive-ref['belief']
    print('passiva, manuale, guadagno, soglia, IS massimo',passive,ref['belief'],gain,gain/4,passive-gain/4)
    assert len(points)==36 and gain>0
    passed = []
    for arm in 'HF':
        grid = []
        for lr in (1e-4,3e-4,1e-3):
            for h in (1.6,5.6,19.5):
                scores = [points[arm,lr,h,s] for s in (2000000,2000001)]
                grid.append((mean(scores),lr,h))
                print(arm,lr,h,*scores,mean(scores))
        score,lr,h = min(grid)
        g = passive-score
        print(arm,'selezionato',lr,h,'IS',score,'guadagno',g,'quota %',100*g/gain)
        passed.append(g>=gain/4)
    print('IS minimo sui 36',min(points.values()))
    print('sotto la passiva',sum(x<passive for x in points.values()),'su',len(points),'stop',not any(passed))
    assert not any(passed) and sel['stop']=='futility'


print('Da selection.json')
pts = {key(p):p['is_bp'] for p in sel['tuning']['points'] if not p['diverged']}
stop(pts,sel['tuning']['validation'])
print('Dagli archivi')
run = ROOT/'runs/exec-E1a'
expected = {s.split()[1]:s.split()[0] for s in (run/'raw-SHA256SUMS').read_text().splitlines()}
tapes,values,refs,orders,starts = {},{},{},[],[]


def score(record):
    p = record['parents']
    q = p['q'].astype(float)
    assert q.shape==(256,7,20)
    m = q!=0
    for name in ('q','B','deadline'):
        if orders:
            assert np.array_equal(p[name],orders[0][name])
    if not orders:
        orders.append(p)
        print(m.sum(),'ordini con quantità diversa da zero')
    return 10000*p['S'][m].sum(dtype=float)/(abs(q[m])*p['B'][m]).sum()


for path,b in archive('exec-study-E1a-raw.tar.gz','b23fc8aba2837ab26a82a4f544055825342482a9122a4ebd591c0a4851be3e77'):
    rel = path.split('/exec-E1a/')[-1]
    if rel in expected:
        assert sha(b)==expected.pop(rel)
    name = Path(path).name
    if name not in sel['inputs']['E1a']:
        continue
    assert sha(b)==sel['inputs']['E1a'][name]
    if name.endswith('.json'):
        assert json.loads(b)['code_sha256']==code
        continue
    x = Reader(io.BytesIO(b)).load()
    if name=='references.pkl':
        refs = {k:score(v) for k,v in x['results'].items()}
    else:
        ident = x['ident']
        assert not x['diverged'] and ident['updates']==len(x['logs'])==465
        assert ident['pool']['n_eps']==465*128 and x['meta']['infrastructure_retries']==0
        starts.append(x['meta']['started'])
        assert tapes.setdefault(ident['seed'],x['tape'])==x['tape']
        values[key(ident)] = score(x['evaluation'])
assert not expected and len(tapes)==2
print('Hash verificati',len((run/'raw-SHA256SUMS').read_text().splitlines()),'file grezzi, inclusi i checkpoint')
print('Primo avvio registrato',min(starts),'aggiornamenti',465,'ore',465*128*168)
print('Scarto massimo rispetto a selection',max(abs(v-pts[k]) for k,v in values.items()))
np.testing.assert_allclose([values[k] for k in pts],list(pts.values()),rtol=0,atol=1e-10)
stop(values,refs)
