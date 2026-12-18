# `envs_carry`: spot-long / perp-short carry environment (batch E4 preparation)

Pure-JAX replay of the Binance spot panel (`experiments/data/build.py`) and the USDⓈ-M
perpetual panel (`experiments/data/build_perp.py`) for one asset per environment: a spot long and
a short perpetual on the same token. Delta-hedged carry and unhedged spot are the same
environment with different actions. Issues #1, #8. **No strategy is defined, run or evaluated
here.** Batch E4 preregisters its strategies separately.

## Quick start

```python
import jax, jax.numpy as jnp
from envs_carry import Config, load_host, to_device, pair_starts, reset, step

host, meta = load_host()                     # 158 spot pairs with a matched perpetual
data = to_device(host)
cfg = Config(episode_hours=720)
pairs = pair_starts(host, meta["n_hours"], cfg.episode_hours, cfg.lookback, "train", fold=3)
a, h0 = jnp.asarray(pairs[:256, 0]), jnp.asarray(pairs[:256, 1])
state, obs = jax.vmap(lambda a, h: reset(cfg, data, a, h))(a, h0)
f = jax.jit(jax.vmap(lambda s, act: step(cfg, data, s, act)))
act = jnp.tile(jnp.array([0.5, -0.5]), (256, 1))   # hedged: w_s = 0.5, w_p = -0.5
state, obs, reward, done, info = f(state, act)
```

Run from `experiments/data` with `uv run` (that uv project carries the dependencies). The
tests' `conftest.py` puts `experiments/` and `experiments/data/` on `sys.path`.

## Data (`data.py`)

`load_host(assets="matched" | "top60" | "pit20_union" | [symbols], eligibility="listed" |
"pit20", mark_rule="trade_fill" | "ffill", end_hour=None)`. Columns are spot pairs; the perpetual of a column is the contract joined to it on
that hour (`experiments/data/perp_universe.json`; LUNA is Terra's `LUNAUSDT` until May 2022 and
`LUNA2USDT` from September 2022). Perp prices are per unit of the spot token (contract price /
multiplier, e.g. `1000SHIBUSDT` / 1000), so a hedge of `q` spot units is a perp position of
`-q`. `"matched"` (default) selects every pair with a joined segment, by contract identity only.
`"top60"` is chosen with hindsight: throughput only.

| Field | Shape | Meaning |
|---|---|---|
| `feat` | [T, N, 32] | spot features then perp features (`experiments/data/FEATURES.md`) |
| `s_mark`, `s_vwap`, `s_qv` | [T, N] | spot close (last in the listing episode), hourly VWAP, quote volume |
| `s_exit`, `s_ok` | [T, N] | first hour after a spot listing episode ended; spot leg eligible |
| `s_adv`, `sigma` | [T, N] | as-of spot 30-day ADV and daily volatility (impact) |
| `p_mark`, `p_mark_high`, `p_mark_low` | [T, N] | perp mark close (last in the segment), high, low of the hour |
| `p_vwap`, `p_qv`, `p_adv` | [T, N] | perp hourly VWAP, quote volume, as-of 30-day ADV |
| `p_funding` | [T, N] | rate settled at the close of hour h (0 if none) |
| `p_exit`, `p_ok` | [T, N] | first hour after a joined segment ended; perp leg eligible |
| `known`, `half_spread` | [T, N], [N] | as `envs_real` |
| `p_mark_src`, `s_mark_src` | [T, N] int8 | host only: source of the mark / spot value used (`MARK_SRC`, `SPOT_SRC`) |
| `p_funding_missing` | [T, N] int16 | host only: funding events implied by the published interval but absent, booked at the hour after the earlier event (not paid) |

**Missing marks** (`mark_rule`, decision 2026-12-18 in `docs/decisions/DATA.md`). The default,
`"trade_fill"`, values an hour of a joined segment that has no mark-price kline at that hour's
perp trade close, with the trade high and low as the liquidation range, when the perp traded.
Otherwise it carries the segment's last mark. `"ffill"` carries the last mark in every case. It is
the rule of E4's preregistered run, and `experiments/edge/e4.py` requests it. `end_hour=h` reads
only rows `< h` from disk; the edge search passes 2026-07-01 00:00 UTC. The audit of every gap
kind is `experiments/data/gap_audit.json`.

`pair_starts(host, n_hours, episode_hours, lookback, segment, fold, require="perp")` returns
`(asset, start)` pairs whose whole episode lies in the split segment (`envs_real` rule, same
`splits.json`; `warmup`, `unused` and `final_test` raise `PermissionError`) and whose perp leg
is eligible at the first decision. Nothing after the first decision admits or rejects a pair.

## Accounts, clock and action (`env.py`)

- **Accounts**: spot cash `cash >= 0` and units `qs >= 0`; a futures wallet `W` (isolated to
  the asset) with a perp position `qp` (spot units, signed). `W` is marked to market at the perp
  mark every hour, so it is the perp leg's equity. `V = cash + qs * S + W`.
- **Clock**: decision at the close of hour *h*; fills of both legs during hour *h+1* at that
  hour's VWAP of each market; valuation at the close of *h+1*; then funding settles if the close
  of *h+1* is a funding time.
- **Funding**: settled at τ, it accrues to the position held at τ, i.e. after the fills of the
  hour that closes at τ. Cash flow to the wallet: `-qp * M_τ * rate` (rate > 0: longs pay,
  shorts receive). Times and intervals as published (8 h, 4 h, 2 h, 1 h; intervals changed for
  41 contracts, history in `perp_universe.json`).
- **Action** `[w_s, w_p]`: spot weight in [0, 1], perp weight <= 0 (short). Projected to
  `w_s + |w_p| / perp_leverage <= 1`; an ineligible leg's target is 0. Hedged carry:
  `w_p = -w_s` (equal notionals at the decision marks). Unhedged spot: `w_p = 0`.
- **Margin buffer**: at the decision spot cash is deposited so that the wallet covers
  max(|current|, |target|) perp notional / `perp_leverage`; after the fills and funding, the
  excess over the held position's margin goes back to spot cash (free transfers). Cash freed by
  reducing the short is available to spot from the next hour.
- **Liquidation** (isolated): when perp equity reaches `maint_margin` x |qp| x mark at the
  mark price. Checked against the hour's mark high (short) or low (long) for the position before
  and after the fills, and after funding at the close mark. The position is closed at the
  liquidation price (or the current mark if already below maintenance); remaining equity is lost
  (`liq_fee`), negative equity is absorbed (`insurance`); the wallet becomes 0; the spot leg stays.
- **Listing**: a spot episode end writes off the spot holding at the last mark x
  (1 - `delist_haircut`); a segment end (perp delisted, spot episode ended, contract change)
  settles the perp at its last mark. No trade in the hour of an exit.
- `step(cfg, data, state, action) -> (state, Obs, reward, done, info)`;
  `reward = log(V_{h+1} / V_h)`. `step_autoreset` restarts finished environments at a random pair.

`info`: `value`, `pnl_spot`, `pnl_perp` (price P&L of each leg against the marks, fills at
VWAP included), `pnl_basis` (their sum: for a hedged position, the basis P&L), `funding`,
`cost_spot`, `cost_perp`, `liq_fee`, `insurance`, `writeoff_loss`, `liquidated`, `spot_fill`,
`perp_fill`, `transfer`, `delta` (net USDT exposure at the close), `turnover`. Identity checked by
the tests every hour:

    ΔV = pnl_spot + pnl_perp + funding - cost_spot - cost_perp - liq_fee + insurance - writeoff_loss

## Costs and margin (`Config`; all *assumed* until calibrated before the freeze)

| Parameter | Default | Source |
|---|---|---|
| `spot_fee_bps` | 10 | as `envs_real` (item B proposal; Binance spot VIP 0) |
| `perp_fee_bps` | 5 | Binance USDⓈ-M VIP 0 taker 0.05% (maker 0.02%; sensitivity `perp_fee_bps=2`): Binance FAQ "Binance Futures Fee Structure & Fee Calculations", page dated 2026-05-01, accessed 2026-12-17, where the rates appear as a worked example. The fee history 2020-2026 is not in the archive (unverified) |
| half spread | 2 / 10 bps | `envs_real` (BTC/ETH / others), both legs, assumed |
| `impact_coef`, `impact_exp`, `impact_cap` | 1, 0.5, 0.10 | `envs_real`; per leg and hour, on that leg's ADV |
| `participation` | 0.01 | of each leg's hourly quote volume |
| `couple_legs` | True | a hedged rebalance fills the same fraction of both legs |
| `perp_leverage` | 1 | wallet = perp notional (no liquidation below a +98% move at 1% maintenance) |
| `maint_margin` | 0.01 | one tier for every contract; Binance's tiers by notional are not in the archive (unverified) |
| `delist_haircut` | 0 | as `envs_real` |
| `cost_scale` | 1 | 0.5 / 1 / 2 sensitivity |

Not modelled: spot margin or borrowing, interest on idle USDT, cross margin, auto-deleveraging,
Binance's tiered maintenance margin and liquidation clearance fee schedule, the predicted funding
rate (only settled rates are used), 5-minute execution (the 5-minute perp bars are in the panel for
later use). Replayed prices do not react to our trades.

## Tests and throughput

    cd experiments/data && uv run pytest ../envs_carry/tests -q
    cd experiments/data && uv run python ../envs_carry/bench.py

`tests/test_carry_env.py` (synthetic, always runs): the NAV identity every hour with costs, basis,
funding, liquidations and exits (float32, and in x64 mode); a perfectly hedged position does not
move with ±50-200% price paths; hedged P&L equals the basis P&L; funding signs; funding accrues
only to the position held at the funding time (opening and closing timing); unhedged spot gets
no funding; liquidation price against brute force; liquidation on the mark high at 5x and not at
1x, wallet lost, spot kept; maintenance after funding; costs per leg and the maker-fee
sensitivity; participation and coupled legs; no fill without trades; projection; delisting
write-off and segment settlement; vmap over (asset, start) equals a loop; no future and hidden
unknown assets in observations; autoreset under jit. `tests/test_carry_real_panel.py` (needs the
panels): the identity through the Terra and FTX collapses, funding against the published BTC
events, pair starts inside fold blocks and forbidden segments. CPU throughput:
`docs/envs-carry-sizing.md`.
