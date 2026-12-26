"""Cronologia git, tentativi e risultati secondari. Dalla radice del repository."""
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


print(git('log','--reverse','--format=%h %cI %s','cbda581..b1866e8'))
pin = git('rev-parse','49dc927')
tree = git('rev-parse','49dc927:experiments/m1')
print('A9',pin,tree)
protocol = git('show','5ea9da0:docs/protocol-m1.md')
assert pin in protocol and tree in protocol
assert protocol.split('**A9,')[1].split('## 15.')[0].strip()==Path(
    'docs/protocol-m1.md').read_text().split('**A9,')[1].split('**A10,')[0].strip()
for left,right in [('49dc927','5ea9da0'),('5ea9da0','1304ea1'),('453c637','c5dfa52'),('c5dfa52','3dbd8bf')]:
    git('merge-base','--is-ancestor',left,right)
    print(left,'antenato di',right)
root = Path('results/m1/replica-a9-launch-logs')
assert pin in (root/'replica.sh').read_text()
aborted = list((root/'aborted-launch').glob('*.log'))
print('Interrotto',len(aborted),'log, con deployed',sum('deployed {' in p.read_text() for p in aborted))
print((root/'aborted-launch/WHY.txt').read_text().strip())
attempts = defaultdict(list)
fails = Counter()
for line in (root/'replica_all.log').read_text().splitlines():
    if line.startswith('=='):
        run = line.split('[')[1].split(']')[0]
        print(line)
        cfg = json.loads((root.parent/run/'config.json').read_text())
        assert cfg['git']['commit']==pin and cfg['bars']=='consistent'
    if 'INTEGRITY OK' in line:
        print(line)
    found = re.fullmatch(r' +seed (\d+) phase ([AB]) attempt (\d+): (ok|no-result)',line)
    if not found:
        continue
    s,phase,i,status = found.groups()
    ident = f'{run}-{phase.lower()}-s{s}-r{i}'
    log = (root/'launcher'/(ident+'.log')).read_text()
    group = attempts[run,phase,s]
    assert int(i)==len(group)+1 and 'ok' not in group
    group.append(status)
    if status=='ok':
        continue
    stdout = root/'no-result'/(ident+'.stdout.log')
    out = stdout.read_text() if stdout.exists() else ''
    if 'cannot lock ref' in log and 'deployed {' not in log:
        why = 'git'
    elif 'no ssh after 600s' in log:
        why = 'ssh'
    elif 'cuInit(0) failed' in out and 'AssertionError: cpu' in out:
        why = 'CUDA'
    elif 'command exit 124' in out and 'backend' not in out:
        why = '124 senza backend'
    else:
        raise ValueError(ident)
    print(ident,why)
    fails[why] += 1
assert len(attempts)==120 and all(x[-1]=='ok' for x in attempts.values())
print('Gruppi campagna/fase/seed',len(attempts),'tentativi per gruppo',Counter(map(len,attempts.values())),fails)
print('E1a',Path('results/exec-study/runs/exec-E1a/SOURCE_COMMIT').read_text().strip())
print('Differenze dopo il freeze nei file dello studio',
      git('diff','--name-only','453c637','b1866e8','--','experiments','docs/exec-study-protocol.md',
          'results/exec-study/freeze.json') or 'nessuna')
for rev in ('07e9c54','b5f8f68','19326af'):
    runner = git('show',rev+':experiments/xl/run_exec.py')
    print(rev,*[s.strip() for s in runner.splitlines() if 'range(args.bench_reps' in s or
                'params, opt, lg = comp(' in s or 'add_argument("--bench-reps"' in s])
for rev in ('04f7a39','8943a28'):
    print(rev,git('show',rev+':experiments/xl/tools/exec_sizing.txt').splitlines()[1])
    print(*[s for s in git('show',rev+':docs/exec-study-protocol.md').splitlines()
            if '25 %' in s or 'hand-written two-level rule (belief)' in s])
print(git('diff','07e9c54','453c637','--','docs/exec-study-protocol.md'))
print(git('show','4ec1b36','--','experiments/xl/xl/exec_env.py'))
print(git('show','711cee4','--','experiments/xl/tools/exec_e0.py'))
print('Controlli sul testo')
paper = Path('manuscript/paper.tex').read_text().splitlines()
print('Parole separate da spazi, abstract TeX e arXiv',len(paper[38].split()),
      len(Path('docs/arxiv-submission.md').read_text().splitlines()[50].split()))
for doc in ['docs/hrl-search.md','docs/protocol-m1.md']:
    print(doc,[(i,line[:52]) for i,line in enumerate(Path(doc).read_text().splitlines(),1)
               if re.match(r'^(### |\*\*)A[0-9]+,',line)])
for i in [2,3,5,6,7]:
    x = json.loads(Path(f'results/hrl-search/runs/mandate-sim-c{i:02}/summary.json').read_text())
    rows = list(x['units_final_checkpoint'].values())
    h,f = [mean(r['base'][k] for r in rows) for k in ('is_h','is_f')]
    print('Ciclo',i,'H F divario, passiva, soglia',h,f,f-h,x['controls']['passive_first']['is_bp']['base'],x['mre_dev'])
print('Scelte sul campione di progetto')
for rev in ['04f7a39', '8943a28']:
    print(rev)
    for line in git('show',rev+':docs/exec-study-protocol.md').splitlines():
        if any(s in line for s in ['bar of the assay is','served no choice','memoryless: the current',
                                   'Assay bar','38 %','37 %','6.05 (','5.82 (']):
            print(line)
    for line in git('show',rev+':experiments/xl/tools/exec_sizing.py').splitlines():
        if 'B_FIRST' in line or 'fold_in(root, e)' in line:
            print(line)
    for line in git('show',rev+':docs/decisions/XL.md').splitlines():
        if 'Assay bar 50 %' in line:
            print(line)
print('Avvio E1a')
print(*Path('results/exec-study/runs/exec-E1a/job.log').read_text().splitlines()[:4],sep='\n')
