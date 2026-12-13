# Paper discrepancies and unresolved experimental choices

| Topic | Published facts | Reproduction handling |
|---|---|---|
| banknote TANGO scores | `PAPER_EXPLICIT`: Figure 5 gives ARI 96.24%, NMI 93.17%, ACC 99.05%; Table 2 gives 96.53%, 93.59%, 99.13%. | Keep both reference CSVs; Table 2 primary for reported-parameter comparison, an `IMPLEMENTATION_DECISION`, not proof that Table 2 is more accurate. |
| Neighborhood search versus Table 2 | `PAPER_EXPLICIT`: Appendix C.1 says k=2..100. Table 2 reports DPC-DBFN wdbc k=198 and KNN-SC ver2 k=190. | Stage A preserves reported parameters; Stage B preserves C.1 grid. Never combine the two protocols silently. |
| USPEC on Leukemia | `PAPER_EXPLICIT`: C.1 representative search starts at 100 and uses multiples of 100 below n for smaller datasets. Table 1 Leukemia n=72; Table 2 reports 70 representatives. | The n<100 grid is `UNRESOLVED`; reported configuration is preserved independently. No claim that the reported 70 follows the written C.1 grid. |
| USPEC k endpoints | C.1 says all possible values under each representative-point count without explicit endpoint/self-neighbor conventions. | `UNRESOLVED` until official adapter validation; the symbolic grid remains in config. |
| CPF presets | C.1 delegates the k,beta combinations to source code without listing/versioning them. Current official library documents rho/alpha instead of beta. | Exact preset list and mapping `UNRESOLVED`; no arbitrary Cartesian grid substituted. |
| Similarity and C=1 | Definition 1 sums up to k shared-neighbor contributions and can exceed one; Definition 5 calls within-subcluster C=1 the maximum possible value. Algorithm 3/Appendix A.2 contract each subcluster assuming internal edges cannot be bottlenecks. | Mathematically incompatible scales in some graphs; preserve the core's documented policy, compare optimized contraction with explicit max-min reference on small inputs, and label interpretation. No unexplained normalization. |
| TANGO-b mode selection | Appendix C.6 says mode-seeking without typicality, but does not define a replacement mode-selection rule or threshold. | Non-typicality rule chosen by the implementation must be marked approximate; never claim exact original TANGO-b. |
| Ablation k | C.6/Figure 10 do not state k per variant. | Table 2 TANGO k used consistently in a controlled ablation; this is `IMPLEMENTATION_DECISION`, not a published Figure 10 setting. |
| Seeds and spectral details | Paper does not state experiment seeds, tie-breaking, K-means starts, or complete eigen-solver settings. | Seed 42 and explicit deterministic/library settings are implementation decisions. No seed filtering. |
| NMI and best configuration | NMI averaging convention and the metric used to select the optimal configuration are not fully specified. | Arithmetic-average NMI and primary ARI selection are implementation decisions; other scores come from the same configuration. Ground-truth tuning is oracle-style. |
| DCDP-ASC/DEMOS core selection | C.1 uses the best-performing manual selection at each parameter value; selections are unpublished. | Exact manual choices `UNRESOLVED`; no silent automatic replacement. |
| Synthetic DS3 noise | Official DS3 contains 47 labels -1 and seven positive classes. Figure 4 does not specify whether noise counts toward requested final clusters or is excluded from metrics. | Preserve all points/labels, include -1 in metrics and use eight distinct ground-truth categories for the current declared protocol. `IMPLEMENTATION_DECISION`; exact paper noise policy `UNRESOLVED`. |
| Known unproduced baseline results | C.2: LDP-MST/isolet1234 and NDP-Kmeans/ionosphereEW have too few local density peaks. | Preserve missing reference scores; never convert to zero. Reproduction availability/failure tracked independently. |

The full mathematical and execution-specific interpretation is documented in
the core implementation notes and experiment manifests. The entries above do
not establish that any untested hypothesis explains an observed score gap.
