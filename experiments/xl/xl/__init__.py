"""Exploratory XL campaign (issue #1, docs/protocol-xl.md): M1's agents on N assets.

EXPLORATORY ONLY. No output of this package goes into the paper, and nothing here is evaluated on
M1's frozen test split or on the real-data final test period.

Modules:
    paths      puts experiments/m1 and experiments/ on sys.path (M1 is imported, never modified)
    config     run configuration (presets, cadence, scales), split keys, constants
    market     market pass on XL paths: features, per-asset ELTRA outputs (shared weights)
    backend    environment backends behind one hour-step interface: XL simulator, real replay
    arms       multi-asset arms (hrl2, hrl3, flat, hrl2_no_eltra, hrl2_no_skb, filter, capacity
               control): rollouts, chunked PPO training, evaluation
    eltra_xl   ELTRA scaling (h, T) training with early stopping, classification metrics,
               reference forward filter
    baselines  non-RL baselines (equal weight + TWAP, M1's v1 rules per asset, cash)
    real       slot view of the real-data replay (point-in-time top-20) and its market data
    analysis   per-unit summaries and paired descriptive intervals
    confirm    guard of the HRL search's confirmation stream and seeds (docs/hrl-search.md)
    ledger     append-only run ledger of the HRL search
    mandate    the HRL search's mandate task: directive generator, reference-portfolio parents
"""
from . import paths  # noqa: F401
