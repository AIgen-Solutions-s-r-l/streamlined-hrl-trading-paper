"""Diagnostica indipendente delle tabelle 8 e 9 della v2, commit cbda581.
Uso: python3 check_edge.py /percorso/del/repository
Python 3.10+ con la sola libreria standard. Legge unicamente i ledger nel repository.
Nessuna nuova strategia, nessun accesso alla rete, nessun backtest.
"""
import argparse
import datetime as dt
import gzip
import json
import math
import statistics as st
from itertools import groupby
from pathlib import Path


def load(root, run):
    path = root / 'results' / 'edge' / run / 'ledger.jsonl.gz'
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return sorted([row for row in map(json.loads, stream)
                       if row.get('cell') == 'base' or row['type'] == 'context'],
                      key=lambda row: row['fold'])


def series(data, name, key='net'):
    rows = [r for r in data if r.get('strategy') == name]
    assert [r['fold'] for r in rows] == list(range(9))
    return [v for r in rows for v in r['daily'][key]]


def context(data, key):
    return [v for r in data if r['type'] == 'context' for v in r[key]]


def excess(x, rf):
    return [v - r for v, r in zip(x, rf, strict=True)]


def sr(x, periods=365):
    return st.mean(x) / st.stdev(x) * math.sqrt(periods)


def monthly(dates, x):
    groups = groupby(zip(dates, x, strict=True), key=lambda t: t[0][:7])
    ret = [math.prod(1.0 + v for _, v in g) - 1.0 for _, g in groups]
    assert len(ret) == 54
    return ret


def main(root):
    e1, e4, diag, e5 = [load(root, p) for p in ('e1', 'e4', 'e4/diag_markfill', 'e5')]
    dates = [(dt.date(2022, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(1642)]
    assert all(context(d, 'days') == dates for d in (e1, e4, diag, e5))
    stale, fixed = series(e4, 'C1'), series(diag, 'C1')
    rf = context(e5, 'rf_daily')
    assert fixed == series(e5, 'D1')
    print("C1 diagnostica E4 e D1 base E5 coincidono su tutti i 1.642 rendimenti giornalieri.")
    print("Media aritmetica giornaliera x 365 per D1 e T-bill",
          f"{st.mean(fixed)*365:.4%}", f"{st.mean(rf)*365:.4%}")
    print("Sharpe scalato per frequenza, con deviazione standard campionaria")
    for title, x, benchmark in [('C1 originario', stale, [0.0]*len(stale)),
                                ('C1 con prezzi sostitutivi', fixed, [0.0]*len(fixed)),
                                ('D1 oltre i T-bill', fixed, rf)]:
        daily = excess(x, benchmark)
        mon = excess(monthly(dates, x), monthly(dates, benchmark))
        print(f'{title:28s} {sr(daily):8.4f} al giorno x √365  {sr(mon, 12):8.4f} al mese x √12')
    # Giorni senza mark e giorno seguente, dal protocollo E5, righe 110–113.
    gaps = ('2022-07-31', '2022-10-02', '2023-02-24', '2026-06-29')
    idx = {dates.index(d) + j for d in gaps for j in (0, 1)}
    for title, x in [('C1 originario', stale), ('C1 con prezzi sostitutivi', fixed)]:
        mu = st.mean(x)
        share = sum((x[i]-mu)**2 for i in idx) / sum((v-mu)**2 for v in x)
        print(f'{title}, quota della somma degli scarti quadratici negli 8 giorni {share:.3%}')
    # Otto confini interni tra i semestri. Quota per data, non risparmio controfattuale.
    boundaries = [i for i in range(1, len(dates)) if dates[i][5:] in ('01-01', '07-01')]
    edge = {i-j for i in boundaries for j in (0, 1)}
    assert len(edge) == 16
    drag = excess(series(e5, 'D1', 'gross'), fixed)
    avg = st.mean(fixed)
    fraction = sum((fixed[i]-avg)**2 for i in edge) / sum((v-avg)**2 for v in fixed)
    print(f'D1, 16 giorni ai confini tra blocchi, quota dei costi {sum(drag[i] for i in edge)/sum(drag):.3%}')
    print(f'Incidenza annualizzata {sum(drag[i] for i in edge)*365/len(drag):.4%}'
          f' su {st.mean(drag)*365:.4%}, quota degli scarti quadratici {fraction:.3%}')
    # Un unico benchmark a fini diagnostici, senza cambiare la decisione preregistrata.
    trials = {**{f'T{i:02d}': series(e1, f'T{i:02d}') for i in range(1,11)},
              **{f'C{i}': series(e4, f'C{i}') for i in range(1,7)}}
    scores = {name: sr(excess(x, rf)) for name, x in trials.items()}
    # Formula SR0 per il DSR. K=17 include ancora D1, come nel protocollo.
    gamma = 0.5772156649015329
    norm = st.NormalDist()
    multiplier = ((1-gamma) * norm.inv_cdf(1-1/17)
                  + gamma * norm.inv_cdf(1-1/(17*math.e)))
    sr_d1 = sr(excess(fixed, rf))
    for title, ratios in [('misto', [sr(x) for x in trials.values()]),
                          ('T-bill', list(scores.values()))]:
        print(f'SR0 per DSR a K=17, benchmark {title}: '
              f'{st.stdev(ratios+[sr_d1])*multiplier:.4f}')
    winner = max(scores, key=scores.get)
    print(f'Miglior Sharpe giornaliero scalato in eccesso sui T-bill, 16 regole: '
          f'{winner} {scores[winner]:.5f}')
    print('Sharpe giornalieri scalati in eccesso sui T-bill, E4 con prezzi sostitutivi')
    for i in range(1,7):
        print(f'C{i} {sr(excess(series(diag, f"C{i}"),rf)):.5f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path, nargs='?', default=Path('.'))
    main(parser.parse_args().repository)
