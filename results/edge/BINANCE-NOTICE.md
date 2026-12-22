# Notice: results computed from Binance data

**Source data: [Binance Vision](https://data.binance.vision/), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Changed by AIgen Solutions S.r.l. Non-commercial use only.**

**What it covers in this folder.** Everything in this folder: the four ledgers (`e1/`, `e4/`, `e4/diag_markfill/`, `e5/`), the run records and
logs, and `trials.json`. The ledgers hold daily series, among them the daily returns of simply holding BTC (all four)
and ETH (E1), from which much of the price history can be rebuilt. E4 and E5 also hold funding rates averaged across contracts and a
BTC trend series. The USDT/USD series in E5 is an assumed stress path, not market data, and its Treasury rates are not Binance data.

**What is not settled.** Whether the daily series in the ledgers are a "derivative ... historical data feed", which the terms
forbid to host or license (§4.3). Binance was not asked. The licence below is granted on what AIgen Solutions S.r.l. holds and gives no
permission that Binance's terms withhold. Whoever wants to redistribute the ledgers has to judge this for themselves.

**What was changed.** Files of the archive were selected, checked and joined, and the results were computed from them. No
price file of the archive is in this repository.

**What you may do.** Share and adapt the files above, for non-commercial purposes only, with this credit, a note of your
own changes, and under the same licence ([text](../../LICENSES/CC-BY-NC-SA-4.0.txt)). The archive's own
[terms](https://github.com/binance/binance-public-data/blob/bd110bb04caad6ad964a0098809f18343b1e104b/TERMS_AND_CONDITIONS.md)
apply too. They cover "any data derived from, calculated with, or extracted from the Datasets" (§2.4) and forbid to "license, sub-license,
sell, rent, lease, host, or commercially exploit the Datasets or any derivative real-time or historical data feeds" (§4.3).
Commercial use needs a written agreement with Binance (§3.4). Binance does not sponsor, endorse or approve this work.

More: [`NOTICE`](../../NOTICE), section 3. All licences: [`README.md`](../../README.md#licences).
