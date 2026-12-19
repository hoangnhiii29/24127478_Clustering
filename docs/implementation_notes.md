# Implementation decisions and independence

These notes describe the paper's prescriptions and the choices needed for an
executable, verifiable implementation. Numerical findings are reported in the
experiment reports and run artifacts. [Algorithm design](algorithm_design.md) ·
[Results and limitations](results_and_limitations.md)

## Specified by the paper

- Definition 1: weighted shared-neighbor similarity, OR KNN membership, global KNN maximum distance. Not normalize A; total similarity can be >1.
- Definition 2: density is the sum of the top k affinities divided by the maximum raw density.
- Definition 3–4: strict higher-density leader, similarity argmax, rank on the entire neighbor list by similarity.
- Eq. (6): the dependency weight uses the leader's rank relative to the global maximum rank. Each point has at most one leader.
- Eqs. (1)–(2) and Algorithm 2: propagate typicality on the original forest in increasing density order. Retain a dependency only if the leader has higher typicality. Each point without a retained leader is a mode.
- Algorithm 3, Appendix A.2: contracted sub-cluster graph, density-weighted inter-cluster edges, Kruskal maximum bottleneck connectivity, spectral aggregation with specified clusters.
- Section 5.2: min-max normalization for experimental data; the actual cluster number is used as a target, not using the actual label to fit; find k in 2..100 in the benchmark. Run k=86 for WDBC as a sanity check at the Table 2 parameter, without repeating grid search.

## Implementation decision

### Data and representation

The core accepts finite, real-valued 2D arrays and computes in float64.
The input array remains unchanged and scaling is external to the model.
Boolean, complex, text, NaN, and infinite values are rejected. Integer
parameters exclude booleans. The model requires 2≤k<n and the standalone
KNN functions require 1≤k<n. `n_clusters` is a positive integer no greater than n.

$A$ is a symmetric, nonnegative CSR matrix of shape `(n,n)` with a zero
diagonal. The implementation retains KNN distances and indices of shape
`(n,k)` for debugging. The dependency vectors `leaders,ranks,weights`
use O(n) storage, and $B$ is constructed as CSR on request. Sparse
validation copies the caller's CSR graph, using O(n+m) transient space.

`leaders=-1`, `ranks=0`, `weights=0` represent without a leader. `parents` after pruning separates from the original `leaders`. `roots` contains the mode sample index; `sub_labels` is the continuous index of the sub-cluster. `mode_labels[sub_labels]` is the final assignment.

### Ties and numerical behavior

- KNN uses the Euclidean KD-tree; self is excluded by index. The duplicate coordinates of the other points remain valid.
- The radius query expands the $k$th distance with `nextafter` to include floating-point boundary candidates. It sorts by `(distance,index)` and selects the first $k$. Sample order can affect tied cases.
- Similarity ties are broken by increasing neighbor index. Leader selection and one-based ranking use the same total order. The paper leaves this convention unspecified.
- Shared-neighbor indices and candidate pairs are sorted for a stable summation order. The complexity analysis includes this sorting cost.
- Leader selection uses strict density comparison `>` without epsilon or tolerance. Typicality cuts use `>=` as specified by Algorithm 2. Small floating-point differences can change the forest near a tie.
- The sparse symmetry test has an absolute tolerance 1e-12; this tolerance uses input testing, without changing the threshold of the algorithm. Mathematical residual tests use `allclose` to match rounding.
- `d_max=0` raises `ValueError` because Definition 1 would divide by zero.
  Duplicate coordinates remain valid when a positive KNN distance exists.
  All-zero raw density also raises an error. Isolated points can have
  rho=0 when the maximum density is positive.
- An overflowing raw-density sum in a caller-supplied graph raises an error.
  Complex PBSim arrays are rejected before conversion. Finite features can
  still produce overflowing Euclidean distances and require external rescaling.

### Graph and spectral clustering

Each undirected edge of $A$ is visited once in the upper triangle.
Inter-sub-cluster edges are identified by different endpoint labels,
including legitimate edges of weight 1. Parallel edges retain the
maximum weight because weaker edges cannot improve the bottleneck.

PBSim is initiated 0, diagonal=0; unconnected components retain similarity=0. Kruskal sort weights decrease gradually; ties do not change max-min connectivity. DSU automatically installs find, path compression, union by size and member lists. Oracle tests use max-min Floyd–Warshall independently; oracle is not used as a core.

Spectral uses `affinity="precomputed"`, `eigen_solver="arpack"`, `assign_labels="kmeans"`, `n_init=20`, random seed default 42. These parameters are the implementation options. Spectral embedding uses normalized Laplacian of scikit-learn; does not directly fit X or recalculate RBF affinity from PBSim.

- c=1: assign all 0 labels after counting the previous stages.
- q<c: error message, because only adding sub-clusters cannot create additional modes; do not automatically change k/c.
- q=c: each sub-cluster into a cluster, without the need for eigendecomposition.
- 1<c<q with an all-zero PBSim raises an error because affinity provides no basis for merging.
- A disconnected graph with nonzero affinity generates a warning and is passed to the spectral routine as given. The partition may be ambiguous when the target count differs from the number of components.

No `predict(X_new)` because TANGO is currently transductive clustering; no paper-defined out-of-sample designation has yet been made.

### Metrics and reproducibility

ARI/NMI uses scikit-learn; NMI normalization selects arithmetic. ACC uses contingency matrix and Hungarian one-to-one matching; supports rectangular matrix when the cluster number is different from the class number. The return value keeps the scale raw; ARI may be negative.

Synthetic generation and spectral K-means use random_state=42. Results need to save Python/package versions, config, stage timings, warnings and execution status. Fixed Seed does not guarantee the same absolute results between OS/BLAS/library versions. Floating-point summation, eigensolver and K-means can all lead to differences around near tie cases. Runtime is also dependent on machine load; not interpreted as a single measurement as an official performance benchmark.

Notebooks using Jupyter `.ipynb` and Google Colab have been decidedly confirmed by faculty in
`AGENTS.md`. It doesn't need a GPU. The original sanity-check debug had no W&B; the EXP01–EXP05
experiments kept integrated W&B offline/online in runner and notebook instructions. The
indicator Colab ran when it actually ran on Colab; local clean execution did not replace that
proof. See [The Colab manual](google_colab_setup_guide.md).

## Unresolved ambiguity

### Intra-cluster C=1 and intergroup weight greater than 1

Definition 1 sums exponential terms, so $A$ can exceed 1. Even with
rho≤1, an adjusted inter-sub-cluster weight Aij·rhoi·rhoj can exceed 1.
Definition 5 assigns internal edges C=1. A sufficient condition for
contraction to preserve literal widest-path similarity between modes
is that each inter-sub-cluster affinity is at most 1 and internal
unit-weight paths connect each mode to its crossing-edge endpoints.
The dependency forests provide internal connectivity. The paper's
raw inter-sub-cluster weights need not satisfy the bound.

For example, consider 0—1—2, with sub-clusters `{0,1}` and `{2}` and
modes 0 and 2. The internal edge C01=1 and crossing edge C12=2 give
literal Definition 5 similarity min(1,2)=1. The contracted graph keeps
only the weight-2 crossing edge, so Kruskal returns 2.

Implementation maintains the default density-weighted inter-cluster weights and follows the **contracted procedure** Algorithm 3 / Appendix A.2 as required by the task. No C-clips, no normalize A, no other edges. Test cases for weights equal to 1 and >1 together with counterexamples help explain this option. This is ambiguity between the paper sections; not confirming the author's intended literal or contracted behavior by reference code.

### The `C != 1` line in Algorithm 3

Filtering by the numeric value can discard a legitimate crossing edge
of weight 1. Appendix A.2 defines the edge set by membership in different
sub-clusters. The implementation uses sub-cluster labels to keep all
such edges.

### The paper details aren't clear enough

The paper leaves tie-breaking, duplicate handling, all-zero graph behavior,
spectral initialization and solver settings, NMI normalization, and
out-of-sample prediction unspecified. Table 2 reports tuned scores on
the authors' datasets. The scikit-learn WDBC dataset name alone does not
establish identical ordering, preprocessing, or software. Diagnosing an
ARI discrepancy requires evidence at the relevant stages.

Theorem 3's shorthand bound assumes q≪n. Appendix A.2 includes O(q²)
work. When q≈n, dense PBSim and spectral aggregation can dominate graph
construction. KD-tree queries can approach brute-force behavior in high
dimensions, and deterministic radius queries can return many boundary
candidates. Typicality propagation takes O(n) after sorting.

## Limitations of current methods and scope

Appendix C.7.2 states the case of low-density points lying around high-density groups with very large density discrepancy: their typicality does not exceed the leader so the wrong dependency may not be cut. The aggregation phase only aggregates sub-clusters, not separates a sub-cluster that has mistakenly mixed the groups.

Other cases to monitor include empty SNN graphs at small `k`, multiple roots
when densities tie, `q < c`, disconnected graphs, the O(q²) memory cost for
large `q`, high-dimensional KNN, outliers, and low-density bridges. Document
these conditions using the agreed equations and parameter selection protocol.

At the initial implementation snapshot, evidence covered the core,
module and integration validation, synthetic smoke tests, the WDBC
sanity check, and the debug notebook. The [current report](../Report.pdf)
documents the later evaluation scope.

## The process of independent implementation

1. Read the local PDF, formula, pseudocode, Appendix A and request a draft.
2. Self-defined into Python modules; write tests from hand calculations, invariants and independent max-min oracles.
3. Run module tests in stages, full tests, synthetic validation, WDBC and local notebook execution; record actual results and warnings.
4. Configuration and implementation status before each reference code step. Do not commit/push or change Git history by yourself.

The official source code is only used during the separate verification phase after the independent implementation has been completed and there is a status record. Not to copy, translate, rename for reuse, import or insert reference source into `src/`. If the verification is made later, any editing must have a reason independent of paper/mathematics, accompanied by recording differences and evidence; not editing merely to compress metrics.

## Reference verification at the initial snapshot

The independent implementation was developed from the paper. At this
stage, the WDBC check only compared reported metrics. The separate
reference implementation comparison is documented under
[EXP07](exp07_reproducibility.md).

## Code reading for the oral examination

| Order and file | Main roles and functions | Relevant sections of the paper | Questions to check your understanding |
|---|---|---|---|
| 1. `src/utils.py` | Input validation, sparse A, labels and vectors | Input assumptions, Definitions 1–3 | Why do we require finite values, symmetry, and a zero diagonal? How much memory does a validation copy use? |
| 2. `src/similarity.py` | `find_knn`, `build_similarity` | Definition 1, Figure 2 | Why does the implementation use OR? How is `d_max` computed? How does a duplicate differ from a self-neighbor? Why can an entry of A exceed 1? |
| 3. `src/dependency.py` | `compute_density`, `build_dependency`, `build_dependency_matrix` | Definitions 2–4, Eqs. (3)–(6) | How does top-k similarity differ from k-nearest neighbors? Which candidates enter the rank calculation? Why is the dependency graph acyclic? |
| 4. `src/typicality.py` | `compute_typicality`, `find_modes` | Eqs. (1)–(2), Theorems 1–2, Algorithm 2 | Why does density order suffice for propagation? Can T exceed 1? Why cut on equality? Does the algorithm recompute T after a cut? |
| 5. `src/path_similarity.py` | Edge construction, disjoint sets, Kruskal's algorithm, PBSim | Definition 5, Eq. (7), Algorithm 3, Appendix A.2 | Why does keeping the maximum parallel edge suffice? Why does the edge at a disjoint-set merge give the widest-path value? How does this implementation represent contraction? |
| 6. `src/model.py` | `TANGO.fit`, `fit_predict`, `aggregate_subclusters` | Section 4.4, Algorithm 3 | What input does spectral clustering receive? How does the code handle `q < c`? How does each point inherit its mode's cluster label? |
| 7. `src/metrics.py` | `clustering_accuracy`, `evaluate_clustering` | Section 5.2 | Why must clustering accuracy align the labels first? What objective does the Hungarian assignment optimize? Which NMI normalization does the code use? |
| 8. `tests/` | Hand calculations, residual checks, max-min oracle, integration | The corresponding formulas | How do the tests verify expected values independently? Which tests can detect using AND instead of OR or computing the wrong rank? |
| 9. `scripts/validate_tango.py`, `scripts/validate_wdbc.py` | Smoke tests and comparison with the paper | Section 5.2, Table 2, Appendix C.7.2 | Which configuration is fixed first? At what stage do the ground-truth labels enter? What could explain the observed discrepancies? |
| 10. `notebooks/00_algorithm_debug.ipynb` | Full pipeline, mathematical invariants, and figures | Figure 2 and the three stages | What do the plots establish? How do sub-clusters become final clusters? What separate evidence establishes local and hosted execution? |

Calculate the typicality chain `[0.2, 0.4, 0.6, 0.9]` with weights
`[0.8, 0.7, 0.5, 0]` by hand to obtain `[0.2, 0.56, 0.992, 1.396]`.
Explain each contribution, then calculate the widest paths in the three-vertex
graph before reading the Kruskal loop.
