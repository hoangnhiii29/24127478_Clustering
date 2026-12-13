# EXP05A — Dependency weighting ablation

## Motivation and relation to the original paper

Section 4.2 of TANGO uses relative leader rank rather than absolute similarity
to avoid favoring dense regions. We test this design choice while retaining
typicality-aware mode seeking and graph-cut aggregation. This differs from
Appendix C.6: TANGO-a removes mode seeking, TANGO-b removes typicality, and
TANGO-c removes aggregation. EXP05A changes only dependency weights and is a
custom study, without a claim of field-wide novelty. The implementation extends
the project's independently written algorithm; no author algorithm code was copied.

## Mathematical formulation and controls

Definitions 1–4, Equations (1)–(6), and Algorithm 2 supply raw SNN A, normalized
density rho, strict higher-density leaders, one-based leader ranks among all
positive-similarity neighbors, and the typicality recurrence. The initial forest
is identical for every arm. R_max is the maximum rank over existing leader
edges, with zero weights at roots. Strategies are:

| Variant | Existing edge weight B_ij |
|---|---|
| TANGO-Rank | exp[-(rank_i/R_max)^2], original Equation (6) |
| TANGO-Similarity | A_ij/max(A), a custom global normalization |
| TANGO-Uniform-Matched | c=mean_edges(B_rank), recomputed for each dataset and k |
| TANGO-Uniform | 1, an extreme no-attenuation control |
| TANGO-Similarity-Scale-Matched | Linear monotone mapping of initial edge A values into the Rank min/max range; custom sensitivity check |

Empty leader support gives all-zero B without dividing by an absent mean or
rank maximum. Normalization and matching use no labels. Typicality satisfies
T=B^T T+rho and is propagated by ascending density; a dependency is cut exactly
when T_source≥T_leader. Downstream modes and sub-clusters are recomputed for each
arm. For Uniform, strict density ascent implies T_leader>T_source, hence no cut;
its modes equal initial roots. This statement is a mathematical consequence,
not an experimental hypothesis. Appendix B's tail claim is not transferred to B=1.

Aggregation is held density-weighted with common A_agg=A/max(1,max(A)).
Internal sub-cluster connectivity stays one. Descending Kruskal computes max-min
PBSim, and the same normalized-cut spectral configuration merges modes. This
declared experimental scaling addresses the raw-SNN/intra-unit inconsistency;
it does not silently change default raw contracted TANGO. Existing unit cross
edges are retained by support/membership filtering. If q<K, the protocol saves
`insufficient_subclusters`, leaves final scores missing, and does not change k,
K, cuts, or clustering algorithm.

## Frozen Core protocol and execution status

There are **450/450 completed runs**: nine dataset settings × ten independent
dataset seeds × five strategies. Seeds are 100–109; the separate development
seeds are 7–8. Every run uses k=20, K=2, spectral seed 42, and 200 samples per
ground-truth class. Gaussian peak-density ratios are 1,2,4,8,16,32; surrounding
ratios are 8,32,64. For Gaussian data sigma_low=sqrt(r)*sigma_high in 2D, and
centroid distance/(sigma_high+sigma_low)=2.5. The surrounding generator combines
a Gaussian center and uniform annulus, inspired by C.7.2 rather than reproducing
Figure 12 exactly. No per-feature or per-class normalization alters this geometry.

No Core run failed or had q<K. Ground truth enters evaluation and diagnostics
only; K is supplied separately to clustering. ARI is primary; arithmetic NMI and
Hungarian ACC are secondary. Source/config identities, raw arrays, warnings,
timings, seeds and failure statuses are preserved under
`results/exp05_custom_ablation/core/`. The independently validated Core contains
610 runs across both studies; all invariants and 170 paired groups passed.
W&B is offline and not synced, not published.

## Quantitative results

Mean ARI across ten seeds follows; all entries have 10 valid runs.

| Family / ratio | Rank | Similarity | Uniform-Matched | Uniform | Scale-Matched |
|---|---:|---:|---:|---:|---:|
| Gaussian 1 | .96449 | .95621 | .96449 | .96449 | .95621 |
| Gaussian 2 | .96833 | .96833 | .96833 | .96833 | .96833 |
| Gaussian 4 | .96540 | .96540 | .96540 | .96540 | .96540 |
| Gaussian 8 | .94940 | .94940 | .94940 | .94940 | .94940 |
| Gaussian 16 | .95021 | .95021 | .95021 | .95021 | .95021 |
| Gaussian 32 | .94727 | .94727 | .94727 | .94727 | .94727 |
| Surrounding 8 | .22751 | .21871 | .12631 | .12631 | .20592 |
| Surrounding 32 | .54043 | .50074 | .50465 | .50465 | .49665 |
| Surrounding 64 | .59591 | .63367 | .56884 | .56884 | .66979 |

Per-setting NMI, ACC, SD, median, valid/failed counts, and bootstrap intervals are
in [summary_results.csv](../results/exp05_custom_ablation/core/EXP05A/summary_results.csv).
For surrounding 64, Rank NMI/ACC=.58948/.87850,
Similarity=.61714/.89025, and Scale-Matched=.64368/.90850.

At Gaussian ratios 2–32, all paired final score vectors agree to numerical
precision, although intermediate stages differ. Surrounding 8 favors Rank over
Uniform-Matched descriptively: ARI difference .10120, percentile bootstrap CI
[.04885,.15653]. At surrounding 64, Rank minus Scale-Matched is −.07388,
CI [−.17118,.00394]. These are setting-specific effects, not a consistent ranking.

Dataset seeds, not points or edges, are inferential units. Paired bootstrap uses
2,000 resamples and seed 90210; exact two-sided sign flips and Holm cover all
108 setting×comparison×metric tests in this study. No test passes .05 after
correction (minimum Holm p=.84375). The positive CI at surrounding 8 does not
override this prespecified testing result. At n=10, the minimum exact p is
.001953, which cannot survive Holm across 108 tests; statistical power is limited.
Full comparisons and effect sizes are in
[statistical_analysis.csv](../results/exp05_custom_ablation/core/EXP05A/statistical_analysis.csv).

## Mechanism-level findings

At Gaussian ratio 32, mean Spearman(weight,rho_source) is −.12989 for Rank and
.55492 for Similarity; leader-density correlations are −.15998 and .37070.
Rank class-wise weights are .98157/.98234 versus .85501/.80244 for Similarity.
This supports lower descriptive density association, without establishing that
all density bias is removed. The TANGO estimated class-density ratio is only
1.06808 despite analytical peak ratio 32; rho is not a calibrated physical density.

Raw Typicality class means at that setting are 4.15791/3.67571 for Rank and
2.98338/2.47410 for Similarity. Mean modes are 15.8 versus 26.6; Uniform keeps
10.9 roots. Similarity has stronger average attenuation, so its behavior cannot
be attributed only to density association. Range matching does not match mean
or distribution; mean-matched constants do not match path products.

Uniform cuts zero edges in all 90 runs, exactly as predicted. Uniform-Matched
cuts zero edges in 87/90 runs, an empirical observation rather than a general
property for c<1. At surrounding 64, mean initial cross-class dependencies are
26/run; Rank retains 97.74%, Similarity 93.87%. Upstream ACC_upper is .91250 for
Rank and .93350 for Similarity. Neither strategy resolves all upstream mixing,
and aggregation cannot split an indivisible mixed sub-cluster.

## Research questions and hypothesis status

| RQ / hypothesis | Evidence-based conclusion |
|---|---|
| RQ1 / H1: reduce density dependence? | **Hypothesis partially supported:** descriptive weight-density associations are smaller for Rank; causal attribution and elimination of bias are not established. |
| RQ2 / H2: more stable performance as contrast increases? | **Hypothesis not supported:** Gaussian final scores are shared by controls and surrounding rankings vary. |
| RQ3 / H4: advantage beyond mean attenuation? | **Insufficient evidence:** descriptive Rank gains over Uniform-Matched exist in surrounding settings but do not survive Holm. |
| RQ4 / H3: attenuation and Typicality accumulation? | **Hypothesis partially supported:** weights, class-wise Typicality and mode counts differ. Uniform's exact no-cut consequence is validated separately. |
| RQ5 / H5: overcome the extreme-density limitation? | **Hypothesis partially supported** for the stated limitation that Rank need not solve every discrepancy: surrounding errors remain, while alternatives are sometimes descriptively better; this is not exact Figure 12 validation. |

## Limitations and reproduction

Synthetic geometry, changing absolute separation and overlap, the mismatch
between peak density and SNN rho, a known K, a single fixed k, ten independent
seeds, and incomplete weight-distribution matching limit conclusions. No
universal superiority follows from this experiment. The full setting-level
tables retain negative and tied results; no failed score is replaced by zero.

Use [reproduction commands](exp05_reproducibility.md) and
[paper/implementation decisions](exp05_paper_audit.md). Suggested figures are
A2 (performance), A3 (weights), A6 (margins), and A9 (limitation), generated from
saved numerical artifacts under the Core EXP05A figures directory.

## Extended sensitivity, reported separately

The separately frozen Extended cohort uses seeds 110–119 and shared
k∈{10,20,30,50}. Its EXP05A scope is 600 scheduled runs on Gaussian ratio 16,
surrounding ratio 64, and moons nominal sampling ratio 4 (200/50 observations;
this is not a Gaussian peak-density ratio). There are 598 completed and two
`insufficient_subclusters` terminal runs: Uniform and Uniform-Matched at
surrounding ratio 64, k=50, seed 112, each with q=1<K=2. No final scores are
assigned to those runs. Both affected variant-settings have 9/10 valid runs;
reported means remain conditional on feasibility. No implementation failure occurred.

| Family | k | Rank ARI | Similarity ARI | Scale-Matched ARI | Uniform/Uniform-Matched ARI |
|---|---:|---:|---:|---:|---:|
| Gaussian 16 | 10 | .94579 | .94579 | .94579 | .94579 |
| Gaussian 16 | 20 | .95861 | .95861 | .95861 | .95861 |
| Gaussian 16 | 30 | .95472 | .95472 | .95472 | .95472 |
| Gaussian 16 | 50 | .94029 | .94029 | .94597 | .94029 |
| Moons sampling ratio 4 | 10 | .92416 | 1 | 1 | .92416 |
| Moons sampling ratio 4 | 20 | .89554 | .99447 | .99447 | .67452 |
| Moons sampling ratio 4 | 30 | .61728 | .90047 | .90047 | .00908 |
| Moons sampling ratio 4 | 50 | .45814 | .67410 | .60412 | .06206 |
| Surrounding 64 | 10 | .57064 | .50760 | .52744 | .51616 |
| Surrounding 64 | 20 | .67252 | .71449 | .71449 | .64896 |
| Surrounding 64 | 30 | .69793 | .70523 | .70523 | .63693 |
| Surrounding 64 | 50 | .55551 | .64761 | .64173 | .06258 (9/10) |

Moons k=30 Rank-minus-Similarity difference is −.28320, bootstrap CI
[−.56724,−.09235], exact permutation p=.25 and Holm p=1. At k=50 it is −.21596,
CI [−.46580,−.01582], p=.125, Holm p=1. No comparison survives correction across
the 144 Extended A tests (minimum Holm p=.5625). Confidence intervals are not
simultaneously adjusted and do not override those tests. The same ten
realizations recur across k; they are not forty independent datasets.

The descriptive changes reinforce geometry and k sensitivity, not a universally
better strategy. The original hypothesis statuses remain conservative: H2 is
not supported, and H4 lacks corrected inferential evidence. Core and Extended
use different seed cohorts and are not pooled. Full ARI/NMI/ACC, SD, intervals,
feasibility and mechanisms are in the
[Extended A tables](../results/exp05_custom_ablation/extended/EXP05A/summary_results.csv).
Real-world validation and quantile-matched sensitivity were not executed.
