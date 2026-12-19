# EXP06 results and interpretation

This analysis uses the full artifacts in `results/exp06/full/`. The
434 search configurations and 40 repeats yielded 448 completed runs
and 26 invalid configurations with $q<C$. None failed or remained pending.
The verifier checked all 474 checkpoints, recomputed internal and external
metrics for the 448 completed partitions, and checked preprocessing,
sampling, the plan, and the selections.

## TANGO and baseline results — RQ1/RQ2

Table 1 gives the mean over five seeds at each locked TANGO setting.
External metrics are percentages. The four standard deviations round
to 0.00 at two decimal places, and the raw CSV retains floating-point
differences of order 10⁻¹⁶. Protocol A uses a label-informed oracle.
Protocol B selects hyperparameters without pointwise labels and assumes
a known cluster count. Both evaluate the same data used for selection.

| Dataset | Protocol | k | ARI | NMI | ACC | Silhouette | Modes |
|---|---|---:|---:|---:|---:|---:|---:|
| Wine | A | 47 | 91.49 | 89.26 | 97.19 | 0.300955 | 3 |
| Wine | B | 56 | 88.37 | 86.50 | 96.07 | 0.301637 | 3 |
| Optdigits | A | 24 | 88.87 | 91.13 | 94.43 | 0.166569 | 95 |
| Optdigits | B | 73 | 83.22 | 88.12 | 88.90 | 0.167125 | 33 |

On Wine, Ward exceeded TANGO under both protocols, with ARI 93.10,
NMI 90.86, and ACC 97.75. TANGO and KNN-SC matched on all three
external metrics within each protocol. Partition identity requires a
direct comparison. K-means achieved a mean ARI of 86.26 ± 0.82 over
five seeds, so simple baselines also performed well on Wine.

On Optdigits, TANGO led all five evaluated methods on all three external
metrics under both protocols. In A, KNN-SC at `k=12` achieved ARI 86.70,
NMI 91.11, and ACC 92.37. TANGO led by about 2.17 ARI points and 2.06
ACC points, with a smaller NMI gap of about 0.013 point. In repeated
evaluation under B, TANGO led KNN-SC at `k=100` by about 4.96 ARI points.
These descriptive results apply to the two evaluated datasets.

All 15 Wine DBSCAN candidates ran. None simultaneously achieved coverage
≥90%, at least two non-noise clusters, and valid Silhouette. Neither
protocol therefore has a selected Wine DBSCAN score. On Optdigits,
Protocol B selected two clusters with ARI of about 0.01% and coverage
of 98.36%. These outcomes apply to the fixed search grid.

## Dataset characteristics and failure cases — RQ3

Wine uses all 13 chemical features. Featurewise Min–Max scaling limits
differences in influence on Euclidean distance due to units of measurement.
This is a design rationale. Optdigits retains all 64 pixel features,
including constant columns 0 and 39, and all 5,620 rows. Both datasets have
distinct feature vectors. Exploratory analysis and PCA are descriptive.
Quality and runtime can also depend on distributions, densities, geometry,
and class counts, in addition to sample and feature counts.

On Optdigits, 23.51% of cross-class 8–9 pairs share a cluster under A,
and 65.34% under B. Hungarian matching places 406 of 562 class-9 images
(72.24%) in the class-matched cluster under A and 139 of 562 (24.73%)
under B. These measures describe pairwise mixing and partition agreement
with the labels. Figure 07 shows representative images selected after
clustering.

Sub-cluster majority-label purity was 97.74% under A and 96.83% under B.
Final Hungarian ACC was 94.43% and 88.90%, respectively. Purity is an
upper bound for the accuracy attainable by merging indivisible
sub-clusters. The gap leaves room to investigate both mode formation
and merging. It does not isolate PBSim, spectral aggregation, or a
particular density mechanism as the cause.

## Neighborhood sensitivity — RQ4

On Wine, 73 of 99 neighborhood sizes were feasible. The other 26
produced only one or two modes for $C=3$. At `k=82` and `k=90`,
TANGO produced a final partition with low ARI, while many nearby
settings were infeasible. At scored `k≥50` settings, ARI ranged from
45.17% to 91.49%. The range 35–55 was within two percentage points of
the best ARI. Figure 03 shows infeasible settings as gaps.

On Optdigits, all 99 settings were feasible. At `k≥50`, ARI ranged from
74.66% to 87.70%. The range 32–39 and some isolated settings elsewhere
came within two points of the best observed ARI. This single-seed
sweep is descriptive. The trend in Appendix C.5 is also empirical.

## Hyperparameter selection without pointwise labels — RQ5

B selects a different `k` from A on both datasets. The A-minus-B ARI
gap is 3.1170 points on Wine and 5.6528 on Optdigits in both selection
and repeated evaluation at the reported precision. Silhouette increased
by about 0.000682 and 0.000556, respectively. A small improvement in
the internal score can accompany a noticeable loss of external agreement.
Optdigits Silhouette uses the same 2,000 sampled indices throughout.
Sensitivity to the sampling seed remains unmeasured, so close rankings
require caution.

B still supplies $C$ to TANGO, KNN-SC, K-means, and agglomerative
clustering. DBSCAN chooses its own cluster count. B therefore evaluates
internal selection at a known cluster count where the method requires it.

## Modes, compression, and computational cost — RQ6

Wine has $q=C=3$ under both selectors, with two original roots and one
cut dependency. The final clusters are the mode-centered sub-clusters.
This execution branch bypasses stochastic spectral aggregation, explaining
the observed repeatability for these Wine settings.

On Optdigits, A has 76 original roots and 19 cuts, producing 95 modes.
B has 23 roots and 10 cuts, producing 33 modes. Vertex counts fell by
98.31% and 99.41%, respectively. B compresses the graph further and
has lower external agreement. The two `k` settings also change density,
dependencies, typicality, and affinity, so the effect of compression
cannot be isolated.

On completed TANGO fits with usable timing, similarity accounts for
about 93.3% of model time on Wine and 97.5% on Optdigits. Mean model
times are approximately 0.267 s (73 Wine fits) and 18.157 s
(97 Optdigits fits). Stage timing combines KNN and SNN. Peak memory
is unmeasured and remains NA.

Two Optdigits fits at `k=87` and `k=88` experienced host interruptions,
with recorded wall times of 10824.57 s and 18454.50 s. The raw times
remain in checkpoints, `all_runs`, and totals. Only the two annotated
IDs in `runtime_events.json` are excluded from speed comparisons and
stage means. The annotations predate protocol selection. The comparable
aggregate timing covers 97 of 99 fits. Other jobs shared the machine,
so these timings cannot establish a speedup over Appendix C.4 or an
asymptotic complexity trend.

## Reproducibility and interpretation limits

Seeds 42, 123, 2025, 2026, and 3407 repeat the locked settings, reusing
the stage-one seed-42 observation once. This measures algorithmic
variation at fixed settings. Deterministic Ward and DBSCAN have one
observation each and SD is NA.

The implementation uses raw contraction from Algorithm 3 and Appendix A.2.
The affinity-scale caveat relative to literal Definition 5 applies. The
known cluster count, label-informed oracle, unequal finite search budgets,
two datasets, and possible differences between reference classes and
natural clusters limit inference. Local full results were verified for
this analysis. Hosted evidence and public tracking are documented in
the [README](../README.md#colab-and-wb-verification).

The full output contains `best_case_results.csv`, `label_free_results.csv`,
`repeated_results.csv`, `parameter_selection_gap.csv`, `class_analysis.csv`,
`class_mixing.csv`, `subcluster_quality.csv`, `tango_diagnostics.csv`,
`runtime_breakdown.csv`, `computational_efficiency.csv`, manifest, and
checkpoints. The 300 DPI PNG and PDF figures have captions in
`figures/captions.json`.
