# Errata v1 → v2, review item D (complexity and latency)

> **2026-12-21.** v1 figures that these rows leave in the paper marked "unverified" have since been removed or, where committed files allow, recomputed. The current resolution is in the rows of `docs/errata.md` dated 2026-12-21.

Page numbers refer to `v1/paper_overleaf_safe.pdf`. Numbers are from `checks/complexity.out`.

| Item | v1 location | Problem | v2 resolution | Status |
|---|---|---|---|---|
| D | p. 21, eq. (36) | LSTM forward given as $O(Td^2h+h^3)$: quadratic in $d$, a spurious $h^3$ term, no batch or layers. | $\Theta(BTh(d+Lh))$, with exact MAC and parameter counts, checked against an instrumented forward pass and `torch.nn.LSTM`. | fixed |
| D | p. 21, eq. (37) | Attention $O(T^2d)$, without batch or projections; the layer is never specified. | $\Theta(B(T^2h+Th^2))$ for an explicitly assumed single-head self-attention on the hidden states. The layer itself is not specified by v1. | unverified |
| D | p. 21, eq. (38)–(39) | BPTT $O(Td^2h)$ and training $O(EBTd^2h)$: wrong dimension dependence; training omits the number of examples. | Backward same order as forward; training $\Theta(EN[Th(d+Lh)+T^2h]+E\lceil N/B\rceil P)$. | fixed |
| D | p. 21, practical example | "≈1 billion" forward and "≈10 billion" training-iteration operations for $T=1000$, $d=50$, $h=200$; neither follows from eq. (36). | 200 million MACs (about 400 million FLOPs) per forward pass; training-iteration figure removed; counts given for the paper's own configuration. | fixed |
| D | p. 21–22, wall-clock times | 50–200 ms per LSTM inference on RTX 4090 and 500–2000 ms for the QP solver, with no measurement, batch, precision or percentiles. | Removed. No latency has been measured. | claim withdrawn |
| D | p. 22, eq. (40)–(42) | QP $O(n^3)$ not qualified as per iteration; CVaR evaluation cost presented as the cost of the risk constraint; "≈1 million operations". | Per-iteration cost; evaluation separated from Rockafellar–Uryasev optimization, $O(N_s n^2+n^3)$ per iteration. | fixed |
| D | p. 22, latency budget | HFT-style budget (≤1/10/100/10 ms, total ≤121 ms, "current" 561–2211 ms, "5–18× slower", opportunities lasting 100–500 ms) for a system deciding over minutes to weeks. | Removed. Replaced by the decision interval of each level as a hard upper bound. | claim withdrawn |
| D | p. 22–23, eq. (43)–(44) and requirements | Eq. (43) mixes activations, parameters and inputs inconsistently; 800 KB, 3.2 GB, 100 MB and 4 GB+ have no derivation or measurement. | Lower-bound formulas and counts (0.34 MB, 4.7 MB, 8.1 MB; ELTRA inference 0.33 MB since the five-class head, M1 row of `docs/errata.md`). Process memory not measured. | fixed |
| D | p. 23, challenges list | Claimed that the analysis shows GPU acceleration is required. | Claim removed; RL policies and actual latencies are stated as open. | claim withdrawn |
| D | Implementation Details, Rademacher bound | $P\approx35{,}000$ does not match the stated 2-layer, $d=50$, $h=64$ LSTM. | 62,976 (encoder, PyTorch convention). The bound itself belongs to item M6. | fixed |
| D | Streamlined Communication | "This reduces latency" with no measurement. | "Expected to reduce latency (not measured)". | unverified |
| D | Online Learning Computational Overhead | +50–100 ms adaptation latency, +15–25% compute, +2–5 GB storage, unsupported. | Latency removed; the other two labelled unverified assumptions. | unverified |
| D | Infrastructure and Operational Requirements | GPU cluster, bandwidth and co-location presented as requirements, with no derivation; co-location is an HFT-style requirement. | Labelled unverified and not implied by the decision frequencies. Figures kept because the break-even analysis (item M5) uses them. | unverified |
| D | Computational Requirements (before Conclusion) | Runtime of 5–10 minutes with no log or hardware. | Labelled an unverified estimate. | unverified |
| D | none: not in v1. v2 complexity section, conclusion and future work | v2 still said that "no latency has been measured for any component", that the policy networks are unspecified and that their cost is unknown. The controlled comparison (M1) has since specified, trained and timed them. | The text separates v1 (no measurement; wall-clock figures removed) from the controlled comparison: policy sizes 60,744 / 91,341 / 32,899 parameters (`docs/m1-results.md`), single forward passes timed at batch size 1 (`results/m1/*/accounting.json`). The latency of a complete decision is stated as not measured. | fixed |
