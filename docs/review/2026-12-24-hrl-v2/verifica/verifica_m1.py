"""Verifiche indipendenti ed esplorative del confronto sintetico M1.

Eseguire dalla radice di streamlined-hrl-trading-paper al commit
cbda5814ad7afa311c9351762316e8c1e89669d8.
    uv run --project experiments/m1 --frozen python /percorso/verifica_m1.py
Per il solo ricalcolo statistico, bastano NumPy e SciPy.
    python /percorso/verifica_m1.py --solo-statistiche

L'analisi usa le configurazioni già selezionate. Non ripete la selezione
o il training. La verifica OHLC rigenera le serie con le chiavi del test
sulla CPU locale. L'arrotondamento può variare in base al dispositivo.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import brentq

ROOT = Path.cwd()
DATA = ROOT / "results/m1/m1-campaign-2026-12-18/per_seed.json"
ARMS = ("hrl2", "flat", "hrl3", "hrl2_no_eltra", "hrl2_no_skb", "buy_and_hold")


def test_holm(returns):
    """H1 e H3-H5 bilaterali, H2 unilaterale con margine di 0,25 pp."""
    d = returns[0] - returns[1:]
    n = returns.shape[1]
    statistic = (d.mean(1) + np.array([0, .25, 0, 0, 0])) / (d.std(1, ddof=1) / np.sqrt(n))
    p = 2 * stats.t.sf(abs(statistic), n - 1)
    p[1] = stats.t.sf(statistic[1], n - 1)
    order = p.argsort()
    corrected = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(5, 0, -1)))
    return d.mean(1), corrected[np.argsort(order)]


def seed_analysis():
    data = json.loads(DATA.read_text())
    rows = {(r["method"], r["seed"]): r for r in data if r["scenario"] == "all"}
    net = 100 * np.array([[rows[m, s]["net_return"] for s in range(20)] for m in ARMS])
    w = np.array([rows["flat", s]["mean_weight"] for s in range(20)])
    assert all(rows["cash", s]["net_return"] == 0 for s in range(20))
    print("Rendimenti netti negativi per metodo e seed", int((net[:5] < 0).sum()), "su 100")
    print("Differenze in punti percentuali e p corretti con Holm")
    for h, (delta, p) in enumerate(zip(*test_holm(net)), 1):
        print(f"H{h}  {delta:+.7f}   {p:.7g}")
    print("H1 per esposizione media di flat, analisi descrittiva post hoc")
    assert np.all((w > .99) | (w < .001))
    for label, mask in [("> 99%", w > .99), ("< 0,1%", w < .001)]:
        print(label, int(mask.sum()), "seed", (net[0] - net[1])[mask].mean(), "pp")
    print("H1 escludendo a turno ciascun seed da tutti e cinque i confronti")
    loo = np.array([test_holm(np.delete(net, i, axis=1)) for i in range(20)])
    print("Intervallo delle differenze in pp", loo[:, 0, 0].min(), loo[:, 0, 0].max())
    p = loo[:, 1, 0]
    print("Intervallo dei p con Holm", p.min(), p.max(), "sotto 0,05 in", (p < .05).sum(), "su 20")
    print("Deviazione standard in pp per potenza 80%, 20 seed e soglia 0,01")
    for effect, sides in ((.5, 2), (.25, 1)):
        critical = stats.t.ppf(1 - .01/sides, 19)
        def residual(sd):
            nc = effect * np.sqrt(20) / sd
            power = stats.nct.sf(critical, 19, nc)
            if sides == 2:
                power += stats.nct.cdf(-critical, 19, nc)
            return power - .8
        print(effect, "pp", sides, "code", brentq(residual, .01, 1.5))
    print("Peso nella GAE di un residuo temporale a distanza di 24 ore")
    for k in (1, 4, 24):
        print(k, "ore per decisione", (.9995**k * .95)**(24/k))


def ohlc():
    sys.path.insert(0, str(ROOT / "experiments/m1"))
    import jax
    import jax.numpy as jnp
    import run_campaign as rc

    sc, setup = rc.build("full", dict(seeds=20, cost_scale=1.0))
    ids = rc.layout(sc.test_paths_per_scenario)
    key = rc.M.split_key(jax.random.PRNGKey(rc.CAMPAIGN_SEED), "test")

    @jax.jit
    def compute(k, scen_ids):
        paths = rc.M.simulate_scenarios(k, setup.sim, setup.scen, scen_ids, rc.M.n_bars(sc.env))
        window = slice(sc.env.warmup, sc.env.warmup + sc.env.horizon)
        op, hi, lo = [a[:, window] for a in (paths.open, paths.high, paths.low)]
        bad = (op < lo) | (op > hi)
        beyond_tol = (op < lo * .999999) | (op > hi * 1.000001)
        counts = jnp.array([jnp.sum(bad), jnp.sum(beyond_tol), bad.size])
        widths = jnp.array([jnp.sum(jnp.log(hi/lo)),
                            jnp.sum(jnp.log(jnp.maximum(hi, op)/jnp.minimum(lo, op)))])
        return counts, widths

    totals = np.zeros((5, 3), dtype=np.int64)
    widths = np.zeros((5, 2), dtype=float)
    for a, b in rc._chunks(len(ids), rc.TEST_CHUNK):
        index = int(ids[a])
        assert int(ids[b - 1]) == index
        counts, widths_chunk = compute(jax.random.fold_in(key, a), ids[a:b])
        totals[index] += np.array(counts)
        widths[index] += np.array(widths_chunk)
    print("JAX", jax.__version__, jax.devices())
    print("Apertura fuori da [minimo, massimo] | oltre 1 ppm | barre di decisione")
    for scenario, row in zip(rc.SCENARIOS, totals):
        print(scenario.name, *row)
    print("Quattro scenari trasformati", *totals[1:].sum(0))
    before, after = widths[1:].sum(0) / totals[1:, 2].sum()
    print("Ampiezza media log(H/L) negli scenari trasformati", before)
    print("Con H=max(H,O) e L=min(L,O)", after, "variazione %", 100 * (after/before - 1))


if __name__ == "__main__":
    seed_analysis()
    if "--solo-statistiche" not in sys.argv:
        ohlc()
