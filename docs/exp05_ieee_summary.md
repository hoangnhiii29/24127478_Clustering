# EXP05 — report-ready summary

## Custom component ablations

We evaluate two component-level ablations of TANGO beyond the removal studies
in Appendix C.6. EXP05A retains typicality-aware mode seeking and aggregation
while replacing rank-based dependency weights with globally normalized SNN
similarity, a constant matched to the mean rank weight, or unit weights. A
range-matched similarity sensitivity control is also included. EXP05B reuses
identical rank-based modes and sub-clusters and removes only the endpoint
density multiplier from inter-sub-cluster aggregation edges.

For an initial leader edge i→j, the dependency strategies are
B_rank=exp[-(rank_i/R_max)^2], B_sim=A_ij/max(A),
B_matched=mean_edges(B_rank), and B_uniform=1. Typicality satisfies
T=B^T T+rho and is propagated in ascending density order. The original cut rule
T_i≥T_j is retained. Uniform weights imply T_j>T_i along every valid edge, so
no dependency is cut; this is a mathematical control rather than a defect.
For aggregation, both arms use A_agg=A/max(1,max(A)); cross-edge C is
A_agg*rho_i*rho_j or A_agg. Internal connectivity remains one and descending
Kruskal computes maximum bottleneck PBSim. This declared experimental scaling
resolves the raw-SNN/intra-unit scale ambiguity while preserving the original
estimator defaults.

The frozen Core protocol contains 610 configurations: 450 for EXP05A and 160
for EXP05B. Each setting uses ten independent dataset seeds, k=20, known K=2,
200 core observations per class, and spectral seed 42. Gaussian peak-density
ratios range from 1 to 32; surrounding structures use ratios 8, 32 and 64.
Bridge ratios range from 0 to 20%, and labeled legitimate corridors use 5% and
10%. Nuisance points participate in clustering but are excluded from external
scores; legitimate corridors are evaluated. ARI is primary, with NMI and
Hungarian ACC secondary. All 610 runs completed, and an independent validator
checked their invariants and 170 paired groups.

Rank reduced the observed association between dependency weight and estimated
density: at Gaussian ratio 32, mean source-density Spearman correlation was
−.130 versus .555 for Similarity. However, all strategies produced identical
final scores at Gaussian ratios 2–32. At surrounding ratio 64, mean ARI was
.596 for Rank, .634 for Similarity and .670 for range-matched Similarity.
Uniform cut zero edges in all 90 Core runs, confirming the attenuation control.

Density weighting reduced cross-sub-cluster PBSim but also weakened within-class
connectivity. At bridge 10%, mean ARI was .974 with Density and .941 without.
At 20%, the direction reversed: .624 versus .858, with paired difference
−.234 and percentile bootstrap 95% CI [−.468,−.007]. The latter does not
establish significance: its exact permutation p=.125 and Holm p=1.
Importantly, mean estimated bridge density at 20% was .858 versus .756 for core
points; the assumption that this bridge was low-density was not supported by
TANGO's estimator. Legitimate corridors showed weaker within-class PBSim under
Density, without increased false splitting in these Core settings.

No comparison passed the predeclared Holm correction across all setting,
comparison and metric tests within each study. Ten dataset replicates and the
large test family limit power; bootstrap intervals are not simultaneous
intervals. Synthetic overlap, separation changes, density-estimator mismatch,
known K, a fixed k, and incomplete distribution matching limit generalization.
The evidence supports a mechanism-level distinction between rank information,
attenuation and endpoint density weighting, but does not establish a universally
superior weighting strategy.

A separately frozen Extended cohort used ten new seeds, k∈{10,20,30,50},
non-convex imbalanced moons and background noise, completing 998/1,000
configurations. The two remaining terminal runs were mathematically infeasible:
Uniform and Uniform-Matched each produced q=1<K=2 on one surrounding
realization at k=50; their final scores remain missing. On moons at k=30,
Rank/Similarity mean ARI was .617/.900, but Holm p=1. Noise robustness also
changed direction with k: at 5% noise, Density/NoDensity ARI was .775/.886
for k=20 and .998/.742 for k=30. No Extended comparison passed Holm correction.
These sensitivity results reinforce the dependence on geometry and k without
supporting universal superiority. Real-world validation was not run.

Suggested main figures are A2/A3/A9 and B2/B5/B8 in the verified Core artifact
directories; detailed tables, negative results and all hypothesis/RQ statuses
are in [EXP05 findings](exp05_findings.md). Core raw results, statistical tables
and source/configuration identities are preserved under
`results/exp05_custom_ablation/core/`. W&B records are offline and not yet
synced. Core and Extended use separate protocols and seed cohorts; their scores
are not pooled for inference.
