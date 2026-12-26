"""Confronti diretti con il sorgente TeX, dai soli file versionati a b1866e8."""
from pathlib import Path
import json
from statistics import mean, stdev
import re

tex = Path('manuscript/paper.tex').read_text().splitlines()
m1 = Path('results/m1')
arms = ['hrl2','hrl3','flat','hrl2_no_eltra','hrl2_no_skb']
runs = []
for name in ['m1-campaign-2026-12-18','replica-a9-primary']:
    data = json.loads((m1/name/'per_seed.json').read_text())
    rows = {(r['method'],r['seed']):r for r in data if r['scenario']=='all'}
    runs.append(rows)

n = 0
for i,m in enumerate(arms):
    line = 1715+i
    cells = tex[line-1].split('&')
    assert cells[0].strip().replace('\\','')==m
    for j,key,factor,prec in [(2,'net_return',100,4),(4,'mean_weight',1,3),(5,'turnover',1,2)]:
        printed = re.findall(r'-?\d+\.\d+',cells[j])
        for r,rows in enumerate(runs):
            value = factor*mean(rows[m,s][key] for s in range(20))
            print(line,m,key,['originale','replica'][r],value,printed[r])
            assert format(value,f'.{prec}f')==printed[r]
            n += 1
print(n,'celle numeriche verificate')
account = json.loads((m1/'m1-campaign-2026-12-18/accounting.json').read_text())['methods']
for m in ('hrl2','flat'):
    d = account[m]
    print(m,'parametri',d['policy_params']+d['eltra_params'],'FLOP/passo',
          d['train_flops_per_run']/d['env_steps_per_run'],'s/run',d['train_wall_s_per_run'])
for m in ('random','buy_and_hold'):
    print(m,'deviazione standard pp',stdev(100*runs[0][m,s]['net_return'] for s in range(20)))
print('Scelte implementative')
cfg = json.loads((m1/'m1-campaign-2026-12-18/config.json').read_text())['scale']
print(cfg['env'],cfg['ppo'])
print('Peso ultimo premio, perdita di peso %',cfg['ppo']['gamma']**23,100*(1-cfg['ppo']['gamma']**23))
print('Stato del conto, esempio per il §9.3')
for peak in (100,125):
    print('patrimonio 100, massimo',peak,'drawdown',1-100/peak)
