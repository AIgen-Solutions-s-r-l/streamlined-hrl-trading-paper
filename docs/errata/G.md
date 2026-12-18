# Errata v1 → v2, review item G (reproducibility)

Page numbers refer to `v1/paper_overleaf_safe.pdf`. The map from tables to artifacts is in `README.md`.

| Item | v1 location | Problem | v2 resolution | Status |
|---|---|---|---|---|
| G | p. 33, "Data Availability" | "Code ... is available through the project repository, enabling full replication of results." The v1 code is in AlphaPulse, a private repository, and no commit was given. | The text names the commit (`7e29554d`), says that the code base is private, and lists what this repository holds: verbatim copies of the simulator, the baseline strategies and the result file, not the script that ran them. The v1 runs have not been repeated. | claim withdrawn |
| G | none: not in v1. v2 text on ELTRA (architecture, confidence head, targets) | v2 described ELTRA only through v1's prototype (confidence head not trained, target contained in the input), and said that no experiment measures its accuracy. | The text also describes the ELTRA trained in the controlled comparison (second phase for the confidence head, targets over the next 24 hours, `experiments/m1/m1/eltra.py`). Its validation diagnostics exist in the raw files and are stated as not analysed. | fixed |
