# EXP06 — Paper and project requirements audit

The audit covers `paper/TANGO.pdf` (19 pages), its text extract in
`data/paper_extracted.txt`, `clustering-paper.md`, `AGENTS.md`, `README.md`,
`configs/paper_protocol.json`, the implementation in `src/`, and the EXP01–05
notebooks. EXP06 uses the independent implementation. The result artifacts
record execution evidence.

## Scope and sources of reference

Table 1 includes wdbc, heartEW, segmentation, semeion, semeionEW, ver2,
synthetic-control, waveform, CongressEW, mfeat-zer, ionosphereEW, banknote,
isolet1234, Leukemia, MNIST (AE), Umist (AE). **Wine and Optdigits are not
included in this list**. EXP06 extends the evaluation to two new datasets.
Figure 5 and Table 2 describe separate experiments, and Optdigits is distinct
from MNIST and mfeat-zer.

| Paper reference | Application in EXP06 |
|---|---|
| Sections 4.1–4.2, Definitions 1–4, Equations (1)–(6) | Preserve Euclidean KNN, weighted SNN, normalized density, strictly higher-density leaders, rank weights, and typicality. |
| Section 4.3, Algorithm 2 | Propagate in ascending density order. Cut the edge when the child's typicality is at least its leader's typicality. |
| Section 4.4, Definition 5, Equation (7), Algorithm 3 and Appendix A.2 | Use density-weighted inter-sub-cluster similarity, descending Kruskal for maximum bottleneck values, and normalized-cut spectral aggregation. See the discussion of scale below. |
| Section 4.5 | Report theoretical complexity separately from the measured Python runtime. Dense PBSim requires O(q²) memory. |
| Section 5.2 | Use featurewise Min–Max scaling, a known cluster count, ARI/NMI/ACC, and a benchmark with tuned hyperparameters. |
| Table 1, Figure 5, and Table 2 | Identify which datasets are new and report the three external metrics as percentages. Use measured EXP06 results for its figure. |
| Appendix C.1 | Sweep all integer values of `k` from 2 through 100 for TANGO and KNN-SC. |
| Appendix C.2 | Report the best result observed in the search space. Retain configurations with too few modes and record why they were ineligible. |
| Appendix C.4 | The original benchmark used 154,401 image pixels, 20 similarity threads, Windows 11, an i7-13700KF, and 32 GB of RAM. EXP06 reports its own timings. |
| Appendix C.5 | The paper observed stability across `k` for six datasets. Wine and Optdigits require their own evidence. |
| Appendix C.7.2 | A sparse surrounding cluster can preserve incorrect dependencies under an extreme density disparity. Relate this failure mode to EXP06 only when diagnostics support it. |
| Section 6 | The paper leaves automatic `k` selection to future work. EXP06 adds selection by silhouette as a practical evaluation. |

## Shared implementation

| Component | Reused module | Preserved behavior |
|---|---|---|
| KNN/SNN | `src/similarity.py` | Euclidean KNN excludes self. SNN uses OR for directed membership and sums weighted shared neighbors. The raw A matrix retains its scale. |
| Density, leader, and rank | `src/dependency.py` | Sum the `k` largest similarities per point, then divide by the maximum sum. Require strictly higher density for leaders. Rank all positive-similarity neighbors from one and use the global maximum rank. |
| Typicality and modes | `src/typicality.py` | Compute T = ρ + BᵀT in ascending density order. Evaluate cuts using the complete pre-cut T vector. |
| PBSim | `src/path_similarity.py` | Use the strongest parallel cross-edge, the product of endpoint densities, and descending Kruskal. Disconnected pairs and the diagonal are zero. |
| Aggregation and labels | `src/model.py` | Run spectral clustering on the `q` sub-clusters and propagate labels to points. Return an error if `q < C` and use the sub-clusters directly if `q = C`. |
| External metrics | `src/metrics.py` | Use ARI, arithmetic-mean NMI, and rectangular Hungarian assignment for ACC. EXP06 excludes noise from label matching for ACC. |
| Paper baseline | `src/baselines.py` | The KNN-SC adapter uses scikit-learn, where `n_neighbors` includes the point itself. |
| Provenance and storage | `src/experiment_store.py` | Write JSON safely, hash sources and content, record environment metadata, lock output directories, and verify output hashes. |

The point-index tie rule, seed 42, spectral ARPACK with K-means and
`n_init=20`, and arithmetic-mean NMI are implementation decisions. The paper
does not establish byte-for-byte equivalence for those settings.

## Similarity scale in Definitions 1 and 5

Definition 1 sums several contributions, so A and density-weighted cross-edge C
can exceed 1. Definition 5 assigns C = 1 within a sub-cluster and calls it
maximum connectivity. Appendix A.2 contracts each sub-cluster into a vertex.
A point-level max-min path can therefore have an internal bottleneck of 1 even
when its contracted counterpart exceeds 1.

EXP06 uses the established raw, contracted formulation from Algorithm 3 and
Appendix A.2. EXP05 evaluates a separate normalized formulation. The core
implementation and the interpretation of the earlier results retain their
original formulations. Filtering by sub-cluster membership preserves valid
cross-edges with weight 1. [EXP05 paper audit](exp05_paper_audit.md) ·
[Implementation notes](implementation_notes.md)

## EXP06 evaluation design

Wine uses the scikit-learn copy of UCI Wine (178 × 13, class counts 59/71/48).
Full Optdigits concatenates the 3,823 `.tra` rows followed by the 1,797 `.tes`
rows (5,620 × 64). Sample IDs encode the split and row. Featurewise Min–Max
scaling retains all 64 features and all observations. The protocol excludes
autoencoders, PCA inputs, supervised feature selection, class balancing,
duplicate removal, and synthetic graph edges. Labels support dataset description
and evaluation.

The benchmark includes TANGO, KNN-SC, K-means, DBSCAN, and agglomerative
clustering. Nine specialized baselines in `src/baselines.py` lack verified
executable adapters. The standard baselines use scikit-learn, and TANGO uses the
independent implementation. DBSCAN determines its own number of clusters.

Protocol B selects by silhouette with known `C` and locks the selection before
using pointwise labels for external evaluation. Protocol A selects by ARI, then
NMI, ACC, and fixed order, and reports all three metrics for the same candidate.
The tie rule, silhouette sampling up to 2,000 observations with seed 42, DBSCAN
coverage of at least 90%, epsilon quantiles, and the two-stage repeat protocol
are project decisions. DBSCAN eligibility is the same in both protocols. ARI
and NMI treat noise as a predicted group. ACC excludes noise from label matching
and retains all `n` points in the denominator.

Stage 1 uses seed 42. Stage 2 fixes the selected configurations and evaluates
stochastic methods with seeds 42, 123, 2025, 2026, and 3407. It reports the full
set of repeats without reselection. Deterministic algorithms have one run.
Variability across seeds measures sensitivity to the seed on the same
observations.

## Project requirements and evidence limitations

`clustering-paper.md` requires independent implementation, experimentation on the
new datasets with analysis, at least three clustering metrics, reproducibility,
W&B, and an IEEE report with captions. Execution records, completion counts,
and final artifacts document how EXP06 meets those requirements. The project
uses Jupyter notebooks on Colab and keeps reusable code in Python modules.
EXP01–05 results remain available in their original locations.

Two datasets provide insufficient evidence for a Friedman/Nemenyi claim of
statistical superiority. The results depend on the known cluster count,
label-informed oracle selection, finite grids, differing baseline budgets,
possible differences between natural clusters and reference classes, silhouette
geometry, and hardware. Record a run as pending when evidence is unavailable.
Local fresh-kernel runs and hosted Colab runs each need execution evidence.
W&B sync requires a separate record.

Dataset references. [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine),
[UCI Optdigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits),
[sklearn load_wine](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html).

The baseline adapters use scikit-learn.
[KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html),
[DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html),
[AgglomerativeClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html),
[SpectralClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html) for
KNN-SC. Numerical package versions are pinned in `requirements-colab.txt` and
recorded in each environment.
