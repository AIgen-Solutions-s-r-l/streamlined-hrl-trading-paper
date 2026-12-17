# Decisions, review item D

| Date | Decision | Reason |
|---|---|---|
| 2026-12-17 | Count LSTM parameters with PyTorch's two bias vectors per gate. | Allows an exact comparison with `torch.nn.LSTM`; the textbook count is also printed by the check. |
| 2026-12-17 | Assume single-head self-attention and linear heads for attention and head counts, and label them as assumptions. | v1 does not specify either layer. |
| 2026-12-17 | State the decision interval as a hard upper bound on latency and set no tighter target. | Any tighter figure would be invented without a measured cost of delay. |
| 2026-12-17 | ELTRA inference is taken to be hourly and the shortest EOA interval one minute, both marked in the table. | v1 gives the data resolution (hourly) and "minutes to hours" for the EOA only. |
| 2026-12-17 | Keep the infrastructure cost figures, labelled unverified. | The break-even analysis (item M5) takes its operating expense from them. |
