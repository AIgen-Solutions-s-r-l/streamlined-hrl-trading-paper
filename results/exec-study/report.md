# Execution study: hierarchy against flat agent

Protocol: `docs/exec-study-protocol.md`. D is IS(flat) minus IS(hierarchy), in bp of arrival notional; positive means that the hierarchy is cheaper. Unit: the seed (up to 20). Starting pace: `common`.

- per_seed_sha256: `ef68db17e1df77d20d73f4d175ffeac72de9ee2dc1caa8d3630b01111adf2f7c`
- freeze_sha256: `fd3de2472150fc7477d504118d2392aae7b552c0620b228be74be5c43a0dd9b9`
- selection_sha256: `9add7a7a619c34dab0c69129073269c0a4baab04ae573df1b5ee8d72ebaee591`
- protocol and code are the frozen ones

## Verdict (Section 9)

Study: **uninformative** (futility)

**Positive control: uninformative.** In the tuning, neither agent gained 25 % of what a simple rule that uses the signal gains. The study stopped there, and it cannot tell the recipes apart.

The paper may not say: "anything about D, in any environment".

Jobs: C1 not_opened, C2 not_opened, C3 not_opened, C4 not_opened.

## Tuning

Validation IS in bp, final checkpoint, by tuning seed.

| Environment | Arm | Learning rate | T, h | First seed | Second seed |  |
|---|---|---|---|---|---|---|
| positive | H | 0.0001 | 1.6 | 70.23 | 72.42 |  |
| positive | H | 0.0001 | 5.6 | 70.61 | 71.45 |  |
| positive | H | 0.0001 | 19.5 | 71.27 | 71.40 |  |
| positive | H | 0.0003 | 1.6 | 69.84 | 72.68 |  |
| positive | H | 0.0003 | 5.6 | 69.63 | 70.54 |  |
| positive | H | 0.0003 | 19.5 | 69.65 | 70.34 | selected, at the grid's edge in horizon |
| positive | H | 0.001 | 1.6 | 73.22 | 72.92 |  |
| positive | H | 0.001 | 5.6 | 71.84 | 71.91 |  |
| positive | H | 0.001 | 19.5 | 70.10 | 70.93 |  |
| positive | F | 0.0001 | 1.6 | 81.94 | 78.11 |  |
| positive | F | 0.0001 | 5.6 | 76.92 | 76.76 |  |
| positive | F | 0.0001 | 19.5 | 71.83 | 71.73 |  |
| positive | F | 0.0003 | 1.6 | 94.14 | 93.06 |  |
| positive | F | 0.0003 | 5.6 | 78.95 | 73.87 |  |
| positive | F | 0.0003 | 19.5 | 70.05 | 69.88 | selected, at the grid's edge in horizon |
| positive | F | 0.001 | 1.6 | 124.46 | 104.06 |  |
| positive | F | 0.001 | 5.6 | 78.11 | 75.82 |  |
| positive | F | 0.001 | 19.5 | 72.57 | 70.72 |  |
