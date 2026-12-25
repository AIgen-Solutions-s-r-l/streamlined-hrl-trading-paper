"""Amendment A9, item 4: the rule baselines and cash use closes only, so their per-episode test
results in a replica must equal the original's value by value. Reads ONLY these seven methods.
usage (from experiments/m1, its environment): python a9_integrity.py <original raw dir> <replica raw dir>"""
import pickle, sys
from pathlib import Path
import numpy as np

RULES = ("buy_and_hold", "ma_5_20", "ma_10_50", "mean_reversion_z2", "momentum_12h", "random", "cash")
orig, repl = Path(sys.argv[1]), Path(sys.argv[2])
bad = n = 0
seeds_done = []
for s in range(20):
    fo, fr = orig / f"test_shard{s}.pkl", repl / f"test_shard{s}.pkl"
    if not (fo.exists() and fr.exists()):
        print(f"seed {s}: file missing (original {fo.exists()}, replica {fr.exists()})"); bad += 1; continue
    o, r = pickle.load(open(fo, "rb")), pickle.load(open(fr, "rb"))
    assert r.get("bars") == "consistent", r.get("bars")
    assert np.array_equal(np.asarray(o["scenario_ids"]), np.asarray(r["scenario_ids"]))
    for m in RULES:
        po, pr = o["results"][m], r["results"][m]
        assert sorted(po) == sorted(pr) == [s], (m, sorted(po), sorted(pr))
        for sd in po:
            assert sorted(po[sd]) == sorted(pr[sd]), (m, sd)
            for k in po[sd]:
                a, b = np.asarray(po[sd][k]), np.asarray(pr[sd][k]); n += 1
                if not (a.shape == b.shape and np.array_equal(a, b, equal_nan=True)):
                    bad += 1; print(f"DIFFERENT seed {s} method {m} metric {k}: max abs diff {np.nanmax(np.abs(a - b)) if a.shape == b.shape else 'shape'}")
    seeds_done.append(s)
print(f"seeds compared: {len(seeds_done)} of 20; arrays compared: {n}; different: {bad}")
print("INTEGRITY OK: the seven rule methods are identical to the original, value by value" if bad == 0 and len(seeds_done) == 20 else "INTEGRITY FAILED")
