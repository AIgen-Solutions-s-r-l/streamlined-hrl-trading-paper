"""Review item M1: JAX experiment comparing hierarchical and flat RL trading architectures.

Modules (interfaces documented in ../README.md):
    config      simulator parameters (v1), scenarios, cost model, experiment scales
    simulator   pure-JAX port of AlphaPulse MarketDataSimulator @ 7e29554d
    features    causal bar features (d = 50) for ELTRA and the agents
    eltra       ELTRA multi-task LSTM + attention encoder and its supervised training
    market      episode construction: paths, scenario transforms, features, ELTRA outputs
    execution   execution and cost model, portfolio accounting (one hourly step)
    nets        MLP / GRU actor-critic networks
    ppo         PPO update for one level (masked, recurrent or feed-forward)
    arms        the compared architectures: rollout + training loop
    baselines   the six v1 rule-based strategies (and a cash baseline) in JAX
    metrics     per-episode metrics (net return, drawdown, CVaR (RU), turnover, IS, ...)
    analysis    paired, seed-level summaries for the protocol
"""
