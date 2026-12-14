# EXP06 — IEEE report-ready content

Local full evidence verified; hosted Colab and W&B sync remain unverified. See exp06_findings.md for Vietnamese critical analysis.

## Evaluation on New Real-World Datasets

**Evidence scope: full; consult Table 1 for search completion.** We evaluate Wine (178 observations, 13 chemical features, three classes) and full UCI Optdigits (5,620 observations, 64 pixel features, ten classes), which are absent from the paper's 16-dataset benchmark. These are new benchmark datasets, rather than supervised held-out test sets. Optdigits combines its original 3,823/1,797 source partitions while retaining sample provenance. We apply featurewise Min-Max normalization without supervised selection, resampling, feature reduction, or duplicate removal. All methods receive the same full-dimensional features.

The independently implemented shared TANGO pipeline is compared with KNN-SC, K-means, DBSCAN and Agglomerative clustering. Advanced paper baselines without validated adapters are omitted rather than approximated. TANGO and KNN-SC use a full target grid k=2,...,100; smoke evidence uses its separately declared reduced grid. Known cluster counts are supplied where required. Frozen configurations and exact attempted scope appear in the manifest and completion table.

Table 1. Search completion; invalid denotes mathematical infeasibility, failed denotes runtime or implementation failure, and pending means unattempted.

| dataset | algorithm | planned | attempted | successful | invalid | failed | pending |
| --- | --- | --- | --- | --- | --- | --- | --- |
| optdigits | Agglomerative | 3 | 3 | 3 | 0 | 0 | 0 |
| optdigits | DBSCAN | 15 | 15 | 15 | 0 | 0 | 0 |
| optdigits | K-means | 1 | 1 | 1 | 0 | 0 | 0 |
| optdigits | KNN-SC | 99 | 99 | 99 | 0 | 0 | 0 |
| optdigits | TANGO | 99 | 99 | 99 | 0 | 0 | 0 |
| wine | Agglomerative | 3 | 3 | 3 | 0 | 0 | 0 |
| wine | DBSCAN | 15 | 15 | 15 | 0 | 0 | 0 |
| wine | K-means | 1 | 1 | 1 | 0 | 0 | 0 |
| wine | KNN-SC | 99 | 99 | 99 | 0 | 0 | 0 |
| wine | TANGO | 99 | 99 | 73 | 26 | 0 | 0 |

Protocol B selects the largest Silhouette on normalized features with fixed, label-independent tie-breaking. It is label-free hyperparameter selection with known cluster count. DBSCAN requires at least 90% coverage and two non-noise clusters. After saving B's selection, we compute external metrics and choose Protocol A by descending ARI, NMI and ACC, followed by fixed order. A is a label-informed best-observed evaluation on the same eligible candidates. Stage 1 uses seed 42; selected stochastic configurations are subsequently evaluated using the predeclared seeds without reselection. NMI uses arithmetic normalization; ACC uses Hungarian matching. Noise is included as a group in ARI/NMI, excluded from ACC matching, and retained in ACC's denominator.

Table 2. Protocol A selection-stage scores; ARI/NMI/ACC are percentages from a single selected configuration per method and dataset.

optdigits:

| algorithm | parameters | ARI | NMI | ACC | Silhouette |
| --- | --- | --- | --- | --- | --- |
| Agglomerative | {"linkage": "ward", "metric": "euclidean"} | 71.70 | 82.49 | 80.89 | 0.17831 |
| DBSCAN | {"min_samples": 5, "eps": 1.3199255447682043, "eps_quantile": 0.8} | 26.45 | 54.50 | 38.22 | 0.0044256 |
| K-means | {"n_init": 20, "init": "k-means++"} | 67.11 | 75.70 | 79.16 | 0.18699 |
| KNN-SC | {"k": 12} | 86.70 | 91.11 | 92.37 | 0.17479 |
| TANGO | {"k": 24} | **88.87** | **91.13** | **94.43** | 0.16657 |

wine:

| algorithm | parameters | ARI | NMI | ACC | Silhouette |
| --- | --- | --- | --- | --- | --- |
| Agglomerative | {"linkage": "ward", "metric": "euclidean"} | **93.10** | **90.86** | **97.75** | 0.29483 |
| K-means | {"n_init": 20, "init": "k-means++"} | 86.85 | 85.29 | 95.51 | 0.30135 |
| KNN-SC | {"k": 15} | 91.49 | 89.26 | 97.19 | 0.30096 |
| TANGO | {"k": 47} | 91.49 | 89.26 | 97.19 | 0.30096 |

Table 3. Protocol B selection-stage scores; ARI/NMI/ACC are percentages from a single selected configuration per method and dataset.

optdigits:

| algorithm | parameters | ARI | NMI | ACC | Silhouette |
| --- | --- | --- | --- | --- | --- |
| Agglomerative | {"linkage": "ward", "metric": "euclidean"} | 71.70 | 82.49 | 80.89 | 0.17831 |
| DBSCAN | {"min_samples": 10, "eps": 1.5770923591145085, "eps_quantile": 0.9} | 0.01 | 0.68 | 10.27 | 0.096719 |
| K-means | {"n_init": 20, "init": "k-means++"} | 67.11 | 75.70 | 79.16 | 0.18699 |
| KNN-SC | {"k": 100} | 78.27 | 83.97 | 87.26 | 0.17871 |
| TANGO | {"k": 73} | **83.22** | **88.12** | **88.90** | 0.16713 |

wine:

| algorithm | parameters | ARI | NMI | ACC | Silhouette |
| --- | --- | --- | --- | --- | --- |
| Agglomerative | {"linkage": "ward", "metric": "euclidean"} | **93.10** | **90.86** | **97.75** | 0.29483 |
| K-means | {"n_init": 20, "init": "k-means++"} | 86.85 | 85.29 | 95.51 | 0.30135 |
| KNN-SC | {"k": 51} | 88.37 | 86.50 | 96.07 | 0.30164 |
| TANGO | {"k": 56} | 88.37 | 86.50 | 96.07 | 0.30164 |

The following repeated-evaluation tables keep the selected configurations fixed. Each row reports mean ± sample standard deviation in percent, using successful observations from one hardware environment only. `n / expected` states that environment's observed count and the predeclared cohort size (five for stochastic methods, one for deterministic methods). A single observation has SD=NA. Different environments are not pooled, even when their rows belong to the same complete seed cohort.

Table 4. Protocol A repeated evaluation of locked configurations; ARI/NMI/ACC are mean ± sample SD (%), separate from selection-stage Tables 2–3.

| dataset | algorithm | protocol | parameters | n / expected | environment_id | cohort_status | ARI (%) mean ± SD | NMI (%) mean ± SD | ACC (%) mean ± SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| optdigits | Agglomerative | A | {"linkage": "ward", "metric": "euclidean"} | 1 / 1 | 620da2974dd07c12 | complete | 71.70 ± NA (n=1) | 82.49 ± NA (n=1) | 80.89 ± NA (n=1) |
| optdigits | DBSCAN | A | {"min_samples": 5, "eps": 1.3199255447682043, "eps_quantile": 0.8} | 1 / 1 | 620da2974dd07c12 | complete | 26.45 ± NA (n=1) | 54.50 ± NA (n=1) | 38.22 ± NA (n=1) |
| optdigits | K-means | A | {"n_init": 20, "init": "k-means++"} | 5 / 5 | 620da2974dd07c12 | complete | 67.10 ± 0.04 | 75.68 ± 0.04 | 79.17 ± 0.02 |
| optdigits | KNN-SC | A | {"k": 12} | 5 / 5 | 620da2974dd07c12 | complete | 86.70 ± 0.00 | 91.11 ± 0.00 | 92.37 ± 0.00 |
| optdigits | TANGO | A | {"k": 24} | 5 / 5 | 620da2974dd07c12 | complete | 88.87 ± 0.00 | 91.13 ± 0.00 | 94.43 ± 0.00 |
| wine | Agglomerative | A | {"linkage": "ward", "metric": "euclidean"} | 1 / 1 | 620da2974dd07c12 | complete | 93.10 ± NA (n=1) | 90.86 ± NA (n=1) | 97.75 ± NA (n=1) |
| wine | K-means | A | {"n_init": 20, "init": "k-means++"} | 5 / 5 | 620da2974dd07c12 | complete | 86.26 ± 0.82 | 84.84 ± 0.62 | 95.28 ± 0.31 |
| wine | KNN-SC | A | {"k": 15} | 5 / 5 | 620da2974dd07c12 | complete | 91.49 ± 0.00 | 89.26 ± 0.00 | 97.19 ± 0.00 |
| wine | TANGO | A | {"k": 47} | 5 / 5 | 620da2974dd07c12 | complete | 91.49 ± 0.00 | 89.26 ± 0.00 | 97.19 ± 0.00 |

Table 5. Protocol B repeated evaluation of locked configurations; ARI/NMI/ACC are mean ± sample SD (%), separate from selection-stage Tables 2–3.

| dataset | algorithm | protocol | parameters | n / expected | environment_id | cohort_status | ARI (%) mean ± SD | NMI (%) mean ± SD | ACC (%) mean ± SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| optdigits | Agglomerative | B | {"linkage": "ward", "metric": "euclidean"} | 1 / 1 | 620da2974dd07c12 | complete | 71.70 ± NA (n=1) | 82.49 ± NA (n=1) | 80.89 ± NA (n=1) |
| optdigits | DBSCAN | B | {"min_samples": 10, "eps": 1.5770923591145085, "eps_quantile": 0.9} | 1 / 1 | 620da2974dd07c12 | complete | 0.01 ± NA (n=1) | 0.68 ± NA (n=1) | 10.27 ± NA (n=1) |
| optdigits | K-means | B | {"n_init": 20, "init": "k-means++"} | 5 / 5 | 620da2974dd07c12 | complete | 67.10 ± 0.04 | 75.68 ± 0.04 | 79.17 ± 0.02 |
| optdigits | KNN-SC | B | {"k": 100} | 5 / 5 | 620da2974dd07c12 | complete | 78.26 ± 0.02 | 83.96 ± 0.03 | 87.25 ± 0.02 |
| optdigits | TANGO | B | {"k": 73} | 5 / 5 | 620da2974dd07c12 | complete | 83.22 ± 0.00 | 88.12 ± 0.00 | 88.90 ± 0.00 |
| wine | Agglomerative | B | {"linkage": "ward", "metric": "euclidean"} | 1 / 1 | 620da2974dd07c12 | complete | 93.10 ± NA (n=1) | 90.86 ± NA (n=1) | 97.75 ± NA (n=1) |
| wine | K-means | B | {"n_init": 20, "init": "k-means++"} | 5 / 5 | 620da2974dd07c12 | complete | 86.26 ± 0.82 | 84.84 ± 0.62 | 95.28 ± 0.31 |
| wine | KNN-SC | B | {"k": 51} | 5 / 5 | 620da2974dd07c12 | complete | 88.37 ± 0.00 | 86.50 ± 0.00 | 96.07 ± 0.00 |
| wine | TANGO | B | {"k": 56} | 5 / 5 | 620da2974dd07c12 | complete | 88.37 ± 0.00 | 86.50 ± 0.00 | 96.07 ± 0.00 |

Raw per-seed scores and cohort completion are retained in repeated_results.csv and all_runs.csv. Do not interpret partial or smoke tables as the final benchmark. The generated sensitivity curves show observed k dependence, and the A/B parameter gap quantifies how well Silhouette agrees with external evaluation. Shared PCA figures are qualitative only. Mode counts, dependency cuts, q/n compression and measured stage times provide mechanism diagnostics without establishing causal explanations or asymptotic complexity.

Only two datasets are considered; known cluster counts, finite and unequal search spaces, oracle label use and seed variation limit generalization. TANGO retains the repository's contracted Algorithm 3/A.2 aggregation and its documented raw-SNN/Definition-5 scale ambiguity. Optdigits uses existing pixel features, so this evaluation does not test representation learning. Runtime comparisons are grouped by environment and do not establish a speedup over the paper's different hardware and parallel implementation. No broad statistical-superiority claim follows from this two-dataset study.

Suggested main-report figures: 03_*_sensitivity, one 04_*_partitions panel and 06_*_compression; other figures and diagnostics can remain supplementary. Captions are in figures/captions.json. Actual RQ observations and partial-status qualifications are recorded in summary.md.

A recorded tool-host interruption affected the wall times of explicitly listed configurations in runtime_events.json. Raw times and all clustering scores remain preserved; only those declared IDs are excluded from runtime comparisons and stage-time averages. The efficiency table includes raw and comparable time totals, with an exclusion count.
