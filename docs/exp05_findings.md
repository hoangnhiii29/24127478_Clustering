# EXP05 results and scientific interpretation

## Evidence scope

All **610 Core configurations** completed, including 450 for EXP05A and 160 for
EXP05B. Independent validation checked those configurations and 170 paired
setting groups. [Core artifact inventory](../reports/release_preparation/bundle_inventories/exp05_core.json)

The original Core run saved two offline W&B records with status
`offline_not_synced`. The README lists the later hosted runs and public
tracking links. [Colab and W&B verification](../README.md#colab-and-wb-verification)

- Protocol: `EXP05-v1`; configuration SHA256
  `d4ad0528adc8199d10c27d9b0ec4a7bebab6e1ba97691cd19b67e2884d976e8a`.
- Source/package SHA256:
  `87980623f2c72f4a60777ce566f743cc49d84c79017bd4791d2246727e881572`.
- 10 independent dataset seeds 100–109; spectral seed 42; bootstrap seed 90210;
  shared k=20 and K=2; 200 core observations per class, plus nuisance or
  legitimate corridor points by configuration.
- Synthetic geometry is kept intact, without feature-wise scaling or
  normalization according to ground truth. Labels and masks are only in
  evaluation.
- Smoke uses seeds 7–8 and smaller sizes, for execution checks. Two
  cases of q<K in smoke are not considered to be Core failure rates.

The custom ablations test dependency weighting and endpoint-density weighting.
Core provides the main evidence. Extended uses distinct settings and seed
cohorts. [Paper audit](exp05_paper_audit.md)

## Methods and statistics

EXP05A varies dependency weights while holding raw SNN affinities, densities, leaders, and ranks fixed.
Rank uses Eq. (6). Similarity uses A_ij/max(A) on the initial leader edges.
Uniform-Matched assigns the mean Rank weight of the same graph, and Uniform
assigns 1. Similarity-Scale-Matched linearly maps SNN edge weights to the
observed Rank-weight range as a sensitivity check. Each strategy recomputes
typicality and all downstream outputs.

EXP05B holds the rank-based dependency graph, typicality, modes, and sub-clusters
fixed. NoDensity replaces inter-sub-cluster weights A_agg·ρᵢ·ρⱼ with A_agg.
Both variants use s = max(1, max(A)) and A_agg = A/s at aggregation. The upstream
stages use raw A. Within a sub-cluster, edge connectivity is 1. Descending
Kruskal computes max–min PBSim with a zero diagonal and the existing cross-edge
support. This normalization applies to the EXP05B variants. The default TANGO
baseline uses raw contracted weights.

ARI is the primary metric; NMI and Hungarian ACC are secondary metrics. Nuisance
bridge/noise points are still involved in clustering, but scores only use core
labels; legitimate corridor points are labeled and fully rated. The
FalseMergeRate is FP/(FP+TN), the FalseSplitRate is FN/(TP+FN), calculated from
the contingency table. Purity or ACC_upper is the majority-assignment ceiling of
indivisible sub-clusters, not final Hungarian ACC.

We summarize means, standard deviations, medians, and 95% percentile bootstrap
intervals with the dataset seed as the experimental unit. Each paired
comparison subtracts the alternative from the baseline on the same dataset
realization. Multiple spectral seeds, when present, are paired and pooled
within the dataset seed. The CI of the mean score or paired
difference cannot be substituted for the hypothesis test. Exact two-sided
sign-flip permutation and Holm correction apply to all setting×comparison×metric
tests **in each study**: 108 tests for A, 24 for B. No Holm-adjusted p<.05:
minimum is .84375 for A and 1 for B.

With 10 independent pairs, the minimum exact two-sided p is 2/2^10=.001953125.
Holm correction across the 108 EXP05A tests therefore cannot reach .05 even when all paired differences point in the same direction; this is the power limit of the frozen protocol, not
proof of equivalent strategies. The bootstrap CI does not validate simultaneous
coverage; there is a CI that does not contain 0 but the permutation/Holm remains
insignificant.

## EXP05A: Performance by setting

Each cell reports the mean ARI over all 10 seeds at the fixed `k`. The
export includes NMI, ACC, standard deviations, and confidence intervals.
[EXP05A summary results](../results/submission/exp05_core/EXP05A/summary_results.csv)

| Family | Density ratio | Rank | Similarity | Uniform-Matched | Uniform | Similarity-Scale-Matched |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 1 | .96449 | .95621 | .96449 | .96449 | .95621 |
| Gaussian | 2 | .96833 | .96833 | .96833 | .96833 | .96833 |
| Gaussian | 4 | .96540 | .96540 | .96540 | .96540 | .96540 |
| Gaussian | 8 | .94940 | .94940 | .94940 | .94940 | .94940 |
| Gaussian | 16 | .95021 | .95021 | .95021 | .95021 | .95021 |
| Gaussian | 32 | .94727 | .94727 | .94727 | .94727 | .94727 |
| Surrounding | 8 | .22751 | .21871 | .12631 | .12631 | .20592 |
| Surrounding | 32 | .54043 | .50074 | .50465 | .50465 | .49665 |
| Surrounding | 64 | .59591 | .63367 | .56884 | .56884 | .66979 |

In Gaussian ratios 2–32, final ARI/NMI/ACC is the same in numerical error
between all strategies on each paired realization (NMI maximum deviation
2.22e-16), although Typicality and number of modes differ. So there's no
evidence that Rank maintains better performance at increasing contrast in this
group. At the ratio 32, Rank reaches NMI=.91824, ACC=.98650; controls achieve
the same scores.

Surrounding shows results dependent on setting: Rank better than constant
controls at ratio 8 (paired ARI difference .10120, bootstrap CI [.04885,.15653]
compared to Uniform-Matched), but Holm p=.84375. At ratio 64, Similarity and
Similarity-Scale-Matched mean higher Rank respectively .03776 and .07388; the
rank's CI excluding scale-matched is [-.17118,.00394], Holm p=1. This is a
negative result for the assumption that Rank is always better, but has not yet
confirmed the population advantage of alternative. No strategy completely
overcomes the surrounding limitation.

The pooled values are only meant to describe nine settings with equal weight:
Rank ARI/NMI/ACC=.78988/.76935/.93381; Similarity=.78777/.76721/.93169;
Uniform-Matched and Uniform=.77166/.75650/.92389;
scale-matched=.78991/.76808/.93278. No pooled differences are used to infer
statistical significance or general assumptions for any geometry.

### Mechanisms of dependency and typicality

Rank reduction describes the association between edge weight and estimated local
density in the data run. At the Gaussian ratio 32, mean Spearman(weight,
rho_source) is -.12989 for Rank and .55492 for Similarity; with rho_leader being
-.15998 and .37070. At the surrounding ratio 64, the source association is
-.10639 and .70020 respectively. This is the relationship described in each
graph, without using edges as independent replicates and without proving to have
eliminated any density bias.

At the Gaussian ratio 32, mean weights for two ground-truth classes are
.98157/.98234 for Rank, .85501/.80244 for Similarity. Mean raw Typicality by
class is 4.15791/3.67571 for Rank, 2.98338/2.47410 for Similarity. Similarity
generates average 26.6 modes, Rank 15.8 and Uniform 10.9 initial roots. Raw
Typicality is used intact in the Algorithm 2; normalization for drawing is not
put back into clustering.

Different attenuation levels are true confound: mean Rank weight ranges from
.982 to .988 in settings; Similarity ranges from .779 to .829. Range matching
does not match mean, so the weight scale cannot be completely separated from
order/rank information. Uniform-Matched controls mean but does not control
distribution or path products. Constant control with the same mean can still
hold more trees than Rank.

Uniform breaks **0 edges on both 90/90 Core runs** and modes correctly by
initial roots, matching the T_leader>T_source result of B=1. Uniform-Matched
also doesn't break into 87/90 runs, but this is an observation of these
datasets, not a theorem for every constant c<1. No threshold, k or K was
adjusted to save feasibility. The Power-law tail claim of Appendix B is not
assigned to Uniform.

Surrounding ratio 64 actually has cross-class dependencies: average 26 initial
edges/run. Rank holds 97.74%, Similarity 93.87%, scale-matched 94.56%. ACC_upper
before aggregation .91250, .93350 and .93200 respectively. This indicates that
both upstream mixing and downstream aggregation are limited; density weighting
cannot divide the created mixed sub-cluster. This is a dataset inspired by
Appendix C.7.2, not exact Figure 12 reproduction.

## EXP05B: bridge and legitimate connectivity

Both variants have enough 80/80 valid runs. The following table uses mean over 10seeds/setting.

| Family | Corridor/bridge ratio | Density ARI | NoDensity ARI | Density NMI/ACC | NoDensity NMI/ACC |
|---|---:|---:|---:|---:|---:|
| Bridge | 0 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .01 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .025 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .05 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .10 | .97390 | .94073 | .96987 / .99300 | .93032 / .98400 |
| Bridge | .20 | .62403 | .85807 | .62973 / .87350 | .84599 / .96025 |
| Legitimate | .05 | .77508 | .77603 | .80346 / .92524 | .80415 / .92571 |
| Legitimate | .10 | 1 | 1 | 1 / 1 | 1 / 1 |

At bridge 10%, the paired Density-minus-NoDensity ARI difference was .03317
(95% CI [-.04871,.12724], Holm-adjusted p=1). At bridge 20%, the
difference was -.23404 (95% CI [-.46848,-.00721], exact permutation p=.125,
Holm-adjusted p=1). These are descriptive estimates under the inference
plan. The pooled ARI/NMI/ACC values were .92163/.92538/.97397 for Density
and .94685/.94756/.98375 for NoDensity.

At bridge 10%, Density reduced mean FalseMergeRate from .03200 to .01400
and FalseSplitRate from .02726 to .01210. At bridge 20%, it increased
FalseMergeRate from .07950 to .25300 and FalseSplitRate from .06241 to
.12292. At the legitimate corridor ratio of 5%, FalseSplitRate was
.07535 in both variants. These Core corridor results give no evidence of
increased false splitting under density weighting.

### Direct mechanisms and things that can't be broken down

True to the formula, the density multiplier reduces inter-edge weights when
rho_i*rho_j<1. Mean endpoint product on inter edges is .55398 at bridge 20% and
.63497 at legitimate 5%. PBSim on pure sub-clusters also changes:

| Setting | Cross PBSim Density / NoDensity | Within PBSim Density / NoDensity |
|---|---:|---:|
| Bridge 5% | .11718 / .43253 | .41179 / .70773 |
| Bridge 10% | .24680 / .57781 | .40508 / .70506 |
| Bridge 20% | .30145 / .57725 | .36325 / .69914 |
| Legitimate 5% | 0 / 0 | .23075 / .42908 |
| Legitimate 10% | 0 / 0 | .26380 / .55468 |

Pure sub-cluster coverage is 99.375% at bridge 5%/10% and 91.047% at bridge 20%;
nuisance-only sub-clusters are not labeled false. Majority-label sensitivity and
point coverage are stored in diagnostics. These mean PBSims are unweighted
sub-cluster-pair summaries, not independent samples for the hypothesis test.

Lower cross PBSim does not guarantee better partition: Density decreases even
within connectivity. Bridge 20% directly illustrates this limit. With legitimate
corridors, within connectivity weakens but the core shows no increase in
splitting. All B sub-clusters have ACC_upper=1 on the evaluation mask, so errors
B in these runs are in aggregation/graph structure, not mixed labeled
sub-clusters. This doesn't mean upstream is always perfect in other datasets.

Not every bridge in the experiment is called low-density by TANGOestimator. Mean
bridge rho/core rho is .63369/.79426 at 1%, .67836/.79891 at 2.5%, .70952/.79802
at 5%, but **.81446/.79159 at 10% and .85832/.75589 at 20%**. So failure at 20%
is not the only proof that endpoint weighting doesn't handle a low-density
bridge as originally assumed. This is a density-estimator mismatch and
geometry-dependent aggregation effect that needs to be reported.

The core-core cross-edge affinity ratio is 0 in B settings as the evaluation
only considers two labeled endpoints; links through unlabeled bridges can still
create a positive cross PBSim. Don't compare this ratio to no cross-path
connectivity. Representative maximum spanning forests save endpoint densities
and bridge membership, using deterministic tie-breaking; not assuming a single
optimal path. Density directly affects the two endpoints of the inter edge, not
multiplying the density of any intermediate point on a path. Points have been
placed together in a sub-cluster with internal connectivity 1.

## Conclusions from each research question

| Research question | Core findings |
|---|---|
| RQ1: Does Rank reduce density association? | Rank weights had a weaker absolute association with source density in the tested settings. Effects on overall density bias and clustering quality remain unresolved. |
| RQ2: Does Rank stabilize performance as density contrast increases? | All strategies had equal final scores on the Gaussian datasets at ratios 2–32. Their relative performance varied on the surrounding dataset. |
| RQ3: Does Rank outperform the mean-matched constant? | Rank had a descriptive advantage on the surrounding dataset, clearest at ratio 8. No difference survived Holm correction. The Gaussian scores were largely equal. |
| RQ4: How does attenuation affect typicality and mode detection? | Attenuation changed raw typicality, margins, and the number of cuts and modes. Unit dependency weights produced zero typicality-based cuts. Aggregation often yielded equal final scores despite these differences. |
| RQ5: Does weighting resolve the surrounding-cluster limitation? | The limitation persisted across all strategies. Similarity and the range-matched control had higher mean scores than Rank at ratio 64, with substantial uncertainty. |
| RQ6: Do density weights improve affinity separation? | Density weighting reduced both cross-cluster and within-cluster PBSim. The experiments did not establish better separation across the tested settings. |
| RQ7: Do density weights reduce false mergers caused by bridge points? | The descriptive effect was favorable at 10%, adverse at 20%, and neutral at 0–5%. At 10–20%, mean bridge density was at least the mean core density. |
| RQ8: Do density weights improve robustness to background noise? | Core had no background noise. In Extended, the direction of the effect varied with `k`. No advantage survived correction. |
| RQ9: Do density weights weaken valid low-density connections? | Within-cluster PBSim decreased. The Core settings with legitimate connections showed no increase in false splitting between the two variants. |
| RQ10: How do the path bottleneck and final affinity change? | Both C and PBSim changed with the same upstream weighting. The effect on the final partition varied by setting. |

## State of the hypotheses

The following labels speak of this data scope, not proving or disproving the
universal assertion.

| Hypothesis | State of play | Bases and limitations |
|---|---|---|
| H1: Rank reduces the dependence of weight on local density | Hypothesis partially supported | Descriptive correlations and class-wise weights support the mechanism; not completely separate scale/distribution effects. |
| H2: Rank has better stable performance when the imbalance increases | Hypothesis not supported | Gaussian scores with controls at ratios 2–32; surrounding order changes. |
| H3: Similarity weighting changes typicality between dense and sparse classes | Hypothesis partially supported | Weight and raw typicality by class differ; the association does not sufficiently demonstrate causal density bias in final scores. |
| H4: Rank better than Uniform-Matched after mean control | Insufficient evidence | Some descriptive gains and positive CI bootstrap, but no tests through Holm. |
| H5: Rank doesn't solve every extreme discrepancy | Hypothesis partially supported | Surrounding still faults and cross dependencies hold; geometry inspired, there are overlaps, no exact paper dataset. |
| H6: Density weighting attenuates weights at low-density endpoints | Hypothesis supported | The formula and actual edge diagnostics confirm attenuation; this is a direct mechanism, not guaranteeing final quality. |
| H7: NoDensity produces more false merges when nuisance bridges are present | Hypothesis not supported | Direction changes; Density is worse at 20%, uncertainty is high, bridge density assumptions are incorrect at large levels. |
| H8: Density can weaken legitimate connectivity | Hypothesis partially supported | Within PBSim weakened; increased false splitting is not supported by Core. |
| H9: efficiency depends on upstream sub-cluster quality | Insufficient evidence | ACC_upper ceiling is tested, but the entire B Core has labeled purity=1; there is no controlled manipulation of quality to infer interaction. |
| H10: Density does not improve everything | Hypothesis supported | Multiple ties and negative sample results at bridge 20%; do not infer the overall advantage of NoDensity. |

## Restrictions and content should be included in the main report

Synthetic data does not represent every real-world distribution. The Gaussian
theoretical peak ratio is sigma_low^2/sigma_high^2, while the estimated rho
contrast is much smaller: at the ratio 32, the mean class-density ratio follows
TANGO only about 1.06808. SNN rho is not a calibrated probability density; the
peak-density ratio cannot be changed by this value or vice versa. Gaussian
separation/(sum sigmas) is kept at 2.5, but absolute separation and
class-specific overlap remain variable. The annulus outer radius changes in the
same ratio; Gaussian tails overlap the annulus. Surrounding difficulties are not
just due to a density mechanism.

Core only has k=20, K knows in advance, a spectral seed and 10 dataset
realizations per setting. Range matching does not match mean/distribution and
Uniform-Matched does not match path products. Mixed/nuisance-only sub-clusters
affect coverage. In the Core every feasible run; this does not negate
mathematical q<K on other inputs, has appeared in smoke and is processed with
its own status. CI at n=10 and Holm with multiple tests with limited power.
There is no real-world validation in the Core data presented here.

Three findings best suited for the IEEE report: (1) Rank decreases association
weight-rho but does not give a final score advantage over Gaussian controlled
settings; (2) Uniform confirms the role of attenuation in mode formation, while
downstream aggregation can eliminate differences in final scores; (3) density
weighting decreases both cross and legitimate within connectivity, has negative
result at bridge 20%, and bridge density according to estimator must be verified
rather than assumed.

Figures should be prioritized:
[A2 performance](../results/submission/exp05_core/EXP05A/figures/A2_performance.pdf),
[A3 weights](../results/submission/exp05_core/EXP05A/figures/A3_weights.pdf),
[A9 limitation](../results/submission/exp05_core/EXP05A/figures/A9_limitation.pdf),
[B2 performance](../results/submission/exp05_core/EXP05B/figures/B2_performance.pdf),
[B5 affinity](../results/submission/exp05_core/EXP05B/figures/B5_affinities.pdf) and
[B8 pair errors](../results/submission/exp05_core/EXP05B/figures/B8_errors.pdf).
They're all made from experimental artifacts, not copies of paper figures.

## Extended: multi-k, non-convex geometry and background noise

Extended is completed after Core with its own protocol `EXP05-extended-v1`,
seeds 110–119, shared k∈{10,20,30,50} and source/package hashes similar to
Core. Configuration SHA256 is
`9c6d7f48d31323ccb7c999c739f2709b5506d0fa627c88075a14fdb7f8fd5fb0`. The entire
**1,000 configuration has reached terminal status**: EXP05A 598 completed and
two `insufficient_subclusters` on 600 scheduled; EXP05B 400/400 completed. There
was no implementation failure. Two infeasible runs are surrounding ratio 64,
k=50, seed 112 of Uniform and Uniform-Matched: q=1<K=2. Final ARI/NMI/ACC is
left missing, not duplicated by 0 or replaced with k/K. Success 9/10 in those
two variant-setting; the corresponding mean score is only conditional on nine
valid runs.

The k values use the same realizations in the Extended cohort, so 40 k-by-seed
observations share ten independent datasets. Core and Extended use different
seed cohorts, so their k=20 means do not isolate a controlled change.
Moons ratio 4 is the nominal sampling ratio (200 and 50 samples over two arcs),
not Gaussian peak-density ratio 4. SNN/density/leader rules remain the same.

| Extended family | k | Rank ARI | Similarity ARI | Scale-Matched ARI | Uniform/Uniform-Matched ARI |
|---|---:|---:|---:|---:|---:|
| Gaussian ratio 16 | 10 | .94579 | .94579 | .94579 | .94579 |
| Gaussian ratio 16 | 20 | .95861 | .95861 | .95861 | .95861 |
| Gaussian ratio 16 | 30 | .95472 | .95472 | .95472 | .95472 |
| Gaussian ratio 16 | 50 | .94029 | .94029 | .94597 | .94029 |
| Moons sampling ratio 4 | 10 | .92416 | 1 | 1 | .92416 |
| Moons sampling ratio 4 | 20 | .89554 | .99447 | .99447 | .67452 |
| Moons sampling ratio 4 | 30 | .61728 | .90047 | .90047 | .00908 |
| Moons sampling ratio 4 | 50 | .45814 | .67410 | .60412 | .06206 |
| Surrounding ratio 64 | 10 | .57064 | .50760 | .52744 | .51616 |
| Surrounding ratio 64 | 20 | .67252 | .71449 | .71449 | .64896 |
| Surrounding ratio 64 | 30 | .69793 | .70523 | .70523 | .63693 |
| Surrounding ratio 64 | 50 | .55551 | .64761 | .64173 | .06258 (9/10 valid) |

Moons k=30 for Rank-Similarity mean difference=-.28320, bootstrap CI
[-.56724,-.09235], permutation p=.25 and Holm p=1. At k=50, difference=-.21596,
CI [-.46580,-.01582], permutation p=.125 and Holm p=1. Not using CI to declare
significance against the analysis plan. Holm correction across 144 EXP05A tests have a minimum .5625;
no test passes through .05. Extended reinforcement describes the conclusion that
final behavior depends on geometry/k and Rank does not always win, but does not
confirm universal superiority of Similarity.

EXP05B Extended hold bridge ratio=.10 and add background-noise/core ratios
.05,.10,.20,.30, with labeled legitimate ratio=.10. Nuisance is still involved
in clustering and only core/legitimate points are calculated by external
metrics.

| Noise ratio | k=10 Density / NoDensity ARI | k=20 | k=30 | k=50 |
|---|---:|---:|---:|---:|
| .05 | .56157 / .55116 | .77549 / .88648 | .99800 / .74214 | 1 / 1 |
| .10 | .57683 / .62372 | .67832 / .87016 | .99700 / .83792 | 1 / 1 |
| .20 | .58655 / .65419 | .70576 / .88188 | .97363 / .82902 | 1 / .99900 |
| .30 | .57279 / .68880 | .55710 / .84563 | .79700 / .80403 | 1 / .95742 |

Legitimate ratio .10 reaches ARI/NMI/ACC=1 in both variants for every k in this
cohort. Noise effect direction changes: k=20 has a higher mean NoDensity at all
four noise levels; k=30 has a higher mean Density at the lowest three levels; k=50
mostly near ceiling scores. For example, noise .05/k=30 has paired
difference=.25587, CI [.07758,.47005], permutation p=.125 and Holm p=1. All 60B
tests have Holm p=1. Not enough evidence to favor noise robustness after
correction; do not select best k to represent a variant. In 400B records there
are 18 records containing mixed labeled sub-clusters, with a minimum
ACC_upper=.995; the quality has not been independently manipulated so H9 remains
**Insufficient evidence** for a causal interaction claim.

RQ8 Extended data is available but the conclusion is that there is no consistent
dominance by k and no corrected statistical evidence yet. The above Core-based hypothesis
states are not upgraded simply because they have expanded the scope. The NMI/ACC, SD, CI,
failure counts and full diagnostic mechanism tables are in
[Extended A summary](../results/submission/exp05_extended/EXP05A/summary_results.csv) and
[Extended B summary](../results/submission/exp05_extended/EXP05B/summary_results.csv).
Real-world validation, other geometries such as spirals, and quantile-matched sensitivity
are not run; not presented as completed. Two W&B Extended runs are also offline and not
synchronized.
