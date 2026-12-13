# EXP05B — Endpoint density weighting in path similarity

## Motivation and mathematical ablation

Section 4.4 and Definition 5 of TANGO adjust point-level similarities by endpoint
densities before constructing maximum bottleneck connectivity between modes.
We test whether this adjustment improves aggregation while preserving the
complete typicality-aware mode-seeking pipeline. Appendix C.6 removes entire
components; this custom study changes only one multiplier, with no claim of
field-wide novelty or copied author algorithm code.

For the same upstream raw SNN A, density rho, rank dependency, Typicality,
cuts, modes and sub-cluster labels g, set s=max(1,max(A)) and A_agg=A/s.

| Variant | C on a supported edge with g(i)≠g(j) |
|---|---|
| TANGO-Density | A_agg_ij*rho_i*rho_j |
| TANGO-NoDensity | A_agg_ij |

Both keep internal connectivity one. Missing raw inter edges remain missing;
unit-weight cross edges are retained using support/membership rather than C≠1.
Density estimation remains in leader selection and Typicality in both arms.
PBSim(r_u,r_v)=max_paths min_edges C is computed by descending Kruskal, with
disconnected pairs and the affinity diagonal zero. The same normalized-cut
spectral implementation and random seed aggregate both matrices. The common
aggregation scale resolves the raw-A/intra-unit inconsistency and changes no
upstream value; default raw contracted TANGO behavior is preserved separately.

Only adjusted C, edge ordering, bottlenecks, PBSim and final labels may change.
The upstream stage is computed once per paired realization and shared. If q<K,
the runner records mathematical infeasibility and leaves final scores absent,
without changing k, K, cut thresholds or clustering algorithm. For q=K, the
existing partition is a trivial aggregation.

## Frozen protocol, masks and execution

Core contains **160/160 completed runs**: eight dataset settings × ten independent
dataset seeds × two variants. All use k=20, K=2, spectral seed 42 and dataset
seeds 100–109. No Core run failed or had q<K. The separate smoke seeds/smaller
datasets are execution checks, not final evidence. Core validation checks all
610 runs across A/B and 170 paired groups; upstream equality is part of those
checks. W&B records exist offline and have not been synced.

Two Gaussian cores have 200 samples each, sigma=.35 and centroid separation
3.2. Unlabeled bridge ratios n_bridge/n_core are 0,.01,.025,.05,.10,.20; bridge
width is .08. Independent RNG streams keep identical core observations across
bridge ratios. Legitimate datasets contain two labeled dumbbell classes with
corridor/core ratios .05 and .10. All legitimate corridor points are evaluated.
No feature-wise or class-wise normalization changes the controlled geometry.

Unlabeled bridge points participate fully in clustering but are excluded from
ARI, arithmetic NMI and Hungarian ACC; K remains two. ARI is primary. Pairwise
FalseMergeRate=FP/(FP+TN) and FalseSplitRate=FN/(TP+FN) use the same evaluation
mask and contingency counts. Sub-cluster purity/ACC_upper is a majority-label
upper bound, separate from one-to-one final ACC. Undefined denominators are
missing, never automatically zero.

## Core quantitative results

All means use ten independent dataset realizations per setting.

| Family / ratio | Density ARI | NoDensity ARI | Density NMI | NoDensity NMI | Density ACC | NoDensity ACC |
|---|---:|---:|---:|---:|---:|---:|
| Bridge 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| Bridge .01 | 1 | 1 | 1 | 1 | 1 | 1 |
| Bridge .025 | 1 | 1 | 1 | 1 | 1 | 1 |
| Bridge .05 | 1 | 1 | 1 | 1 | 1 | 1 |
| Bridge .10 | .97390 | .94073 | .96987 | .93032 | .99300 | .98400 |
| Bridge .20 | .62403 | .85807 | .62973 | .84599 | .87350 | .96025 |
| Legitimate .05 | .77508 | .77603 | .80346 | .80415 | .92524 | .92571 |
| Legitimate .10 | 1 | 1 | 1 | 1 | 1 | 1 |

Density-minus-NoDensity paired ARI difference at bridge .10 is .03317,
percentile bootstrap CI [−.04871,.12724]. At bridge .20 it is −.23404,
CI [−.46848,−.00721]. The latter CI excludes zero, but the exact two-sided
permutation p=.125 and Holm-adjusted p=1; it is not significant under the frozen
analysis plan. All 24 setting×metric comparisons in B are corrected together;
none has Holm p<.05. Inference uses dataset seeds, not edge or point counts.
Bootstrap uses 2,000 resamples, seed 90210; intervals are not simultaneous CIs.

At bridge .10, Density lowers mean false merging from .03200 to .01400 and
false splitting from .02726 to .01210. At .20, the directions reverse: Density
false merging=.25300 versus .07950, and false splitting=.12292 versus .06241.
Legitimate .05 has the same false split rate .07535 in both arms. Detailed
SD, medians, intervals and counts are in
[summary_results.csv](../results/exp05_custom_ablation/core/EXP05B/summary_results.csv)
and [statistical_analysis.csv](../results/exp05_custom_ablation/core/EXP05B/statistical_analysis.csv).

## Mechanism analysis and negative evidence

Endpoint density products directly attenuate supported inter edges. At bridge
.20, mean product is .55398. Pure-sub-cluster mean cross PBSim drops from
.57725 to .30145, while within PBSim drops from .69914 to .36325. Therefore
lower cross connectivity does not guarantee a better normalized-cut partition.
At legitimate .05, within PBSim falls from .42908 to .23075, without a higher
false split rate between variants. Weakening valid connectivity and changing
external quality are distinct observations.

All B Core upstream sub-clusters have labeled ACC_upper=1 and mixed-label
fraction zero. Thus observed B errors are downstream aggregation/graph effects
for these realizations, not irreversible upstream mixing. Pure-sub-cluster
coverage is 99.375% at bridge .05/.10 and 91.047% at .20; nuisance-only
sub-clusters cannot receive fabricated ground-truth labels. Majority-label
sensitivity and point coverage are retained in diagnostics.

The assumed low-density bridge mechanism is only partly realized. Mean bridge
rho versus core rho is .63369/.79426 at .01, .67836/.79891 at .025,
.70952/.79802 at .05, but .81446/.79159 at .10 and .85832/.75589 at .20.
Hence the largest-ratio bridges are not low-density according to the very
estimator used by TANGO. Their errors cannot be described as an isolated test
of suppressing low-rho bridges. Bridge ratio is a sample-count ratio, not a
density measurement.

The core-core cross-edge affinity ratio is zero because only edges with two
labeled endpoints enter that metric. Cross paths through unlabeled bridge
points still yield positive PBSim. Do not interpret that ratio as absence of
cross-path connectivity. Representative spanning forests retain endpoint
densities and bridge flags with deterministic tie-breaking; they are not claims
of unique optimal paths. The intervention directly weights two endpoints of
each **inter-sub-cluster** edge, not the densities of every intermediate point
on a path. An internal low-density point remains protected by unit connectivity.

## Research questions and hypotheses

| RQ / hypothesis | Conclusion from Core |
|---|---|
| RQ6 / H6: better separate affinities? | **Hypothesis supported** for direct endpoint attenuation only. Both within and cross PBSim decrease; better overall separation is not established universally. |
| RQ7 / H7: NoDensity causes more false merging with bridges? | **Hypothesis not supported** as a general empirical pattern: Density helps descriptively at .10 and hurts at .20; neither comparison survives Holm and large bridges are not low-rho on average. |
| RQ8: background noise robustness? | **Insufficient evidence** from Core, which contains no background noise. Bridge results cannot substitute for that experiment. |
| RQ9 / H8: weaken legitimate connections? | **Hypothesis partially supported:** within PBSim weakens, but increased false splitting is not observed between Core variants. |
| RQ10 / H9: upstream-quality dependence? | **Insufficient evidence** for an interaction effect: all B Core labeled sub-clusters are pure. The indivisible-sub-cluster ACC ceiling is valid, but quality was not independently manipulated. |
| H10: Density need not improve every case | **Hypothesis supported** within this scope by multiple ties and a negative sample result at .20; this does not establish universal NoDensity superiority. |

## Limitations and reproduction

Synthetic bridge geometry and estimated-density mismatch limit mechanism
generalization. Results depend on k, known K, spectral seed, sub-cluster
structure and normalization. Ten realizations yield uncertain effects, and
the large testing family limits power. Pure-sub-cluster path summaries use
unweighted pairs and are descriptive. Core does not establish real-world or
background-noise robustness. A mixed sub-cluster on another dataset cannot be
repaired by aggregation alone.

Use [reproduction commands](exp05_reproducibility.md) and
[paper audit](exp05_paper_audit.md). Recommended figures are B2 (performance),
B4 (edge weights), B5 (affinities), B6 (representative forest), B8 (pair errors)
and B9 (legitimate connectivity) under the verified Core EXP05B artifact folder.

## Extended noise robustness and multi-k sensitivity

The separate Extended cohort uses ten new seeds 110–119 and shared
k∈{10,20,30,50}. All **400/400 B runs completed**. Four background noise/core
ratios .05,.10,.20,.30 are added with bridge/core ratio fixed at .10; the fifth
setting is legitimate corridor/core ratio .10. Nuisance noise and bridge
points stay inside clustering and outside external score masks. Each setting
has ten independent dataset realizations, not forty independent k×seed samples.

Mean ARI is shown as Density / NoDensity:

| Noise ratio | k=10 | k=20 | k=30 | k=50 |
|---|---:|---:|---:|---:|
| .05 | .56157 / .55116 | .77549 / .88648 | .99800 / .74214 | 1 / 1 |
| .10 | .57683 / .62372 | .67832 / .87016 | .99700 / .83792 | 1 / 1 |
| .20 | .58655 / .65419 | .70576 / .88188 | .97363 / .82902 | 1 / .99900 |
| .30 | .57279 / .68880 | .55710 / .84563 | .79700 / .80403 | 1 / .95742 |

Legitimate .10 reaches ARI/NMI/ACC=1 for both variants at all four k values in
this cohort. For noise .05/k=30, Density-minus-NoDensity ARI difference=.25587,
bootstrap CI [.07758,.47005], permutation p=.125, Holm p=1. At noise .30/k=20,
the difference reverses to −.28854, CI [−.57978,.03029], permutation p=.125,
Holm p=1. All 60 Extended B tests have Holm p=1; no significance is claimed.
Do not choose a different best k per arm or pool Core with this different seed cohort.

RQ8 therefore has measured noise data, but the answer is conditional: mean
NoDensity is higher at k=20 across these four noise levels, Density is higher
at k=30 for the first three levels, and k=50 mostly reaches ceiling. There is
no consistent or corrected-significant robustness advantage. Eighteen of
400 B records contain mixed labeled sub-clusters, with minimum ACC_upper=.995;
upstream quality was not independently manipulated, so H9 remains
**Insufficient evidence** for causal interaction. Other conservative Core
hypothesis statuses are not upgraded merely because the scope grew.

Full secondary scores, uncertainty, masks, mechanism diagnostics and paired
comparisons are preserved in the
[Extended B tables](../results/exp05_custom_ablation/extended/EXP05B/summary_results.csv).
Real-world validation was not run. W&B Core and Extended records remain
offline, without verified public run links.
