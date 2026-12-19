# TANGO algorithm design

The independent implementation follows Sections 3–4 and Appendix A of
*TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut
Optimization* (ICML 2025). [Original paper](../paper/TANGO.pdf)

## Problem and notation

The inputs are finite real-valued data $X\in\mathbb{R}^{n\times d}$,
neighborhood size $k$, and requested cluster count $c$. The model returns
`labels_` with $n$ elements. It requires at least one feature and $2\le k<n$.
Standalone KNN and similarity helpers allow $k=1$ for degenerate-case tests.
Preprocessing is external to the model. Reference labels are used for evaluation.

| Symbol | Meaning | Representation |
|---|---|---|
| $n,d,k$ | Sample count, feature count, and neighborhood size | Integers |
| $N_k(i)$ | Neighbors of $i$, excluding $i$ itself | `knn_indices_`, shape `(n,k)` |
| $A$ | Weighted shared-neighbor similarity | CSR, shape `(n,n)` |
| $\rho_i$ | Normalized density | `rho_`, shape `(n,)` |
| $B_{ij}$ | Dependency weight from $i$ to $j$ | `leaders_` and `weights_`, which can be assembled into CSR |
| $T_i$ | Typicality | `typicality_`, shape `(n,)` |
| $r(i)$ | Representative mode after cutting dependencies | `roots_` |
| $q$ | Number of modes or sub-clusters detected from the data | `n_modes_` |
| $m$ | Number of positive undirected edges in $A$ | `A.nnz // 2`, $m\le nk$ |
| $s$ | Number of inter-sub-cluster edges after graph contraction | $s\le m$ |
| PBSim | Maximum bottleneck similarity between sub-clusters | Dense `(q,q)` |

Neighborhood size $k$ controls local structure. The user supplies $c$,
while typicality-aware mode seeking determines $q$. Aggregation merges
whole sub-clusters, so $q<c$ makes the requested partition infeasible.

## Three-stage pipeline

```text
X → KNN → weighted SNN A → density rho → leader/rank/weight
  → typicality T → cut dependencies → modes and sub-clusters
  → contracted graph → Kruskal PBSim → spectral clustering → labels
```

Figure 2 distinguishes local structure exploration, global structure exploration,
and global similarity exploration. [The model](../src/model.py) coordinates the
three stages and delegates each calculation to its module.

## 1. Similarity from shared neighbors

The sparse affinity graph combines Euclidean nearest neighbors with
shared-neighbor structure to capture local geometry. The similarity module
keeps the KNN indices and distances and computes each eligible undirected
pair. [Similarity implementation](../src/similarity.py)

In Definition 1, $SNN_k(i,j)=N_k(i)\cap N_k(j)$. A pair is eligible if
$i\in N_k(j)$ or $j\in N_k(i)$.

$$
A_{ij}=\sum_{p\in SNN_k(i,j)}
\exp\left[-\left(\frac{d(p,i)+d(p,j)}{2d_{max}}\right)^2\right].
$$

$d_{max}$ is the maximum distance over the KNN relations. The distances
from shared neighbor $p$ to $i$ and $j$ are already available in KNN.

`find_knn` excludes the query point by index and retains other points with
the same coordinates. It sorts by `(distance,index)`. A radius query at
the $k$th distance collects boundary ties before selecting exactly $k$
neighbors. `build_similarity(..., return_details=True)` returns
`SimilarityResult(A, indices, distances, d_max)` for inspecting the
intermediate values.

Each eligible pair enters a set once, and the shared indices are sorted
for a stable summation order. Weights are stored symmetrically in CSR with
a zero diagonal. A weight can exceed 1 because it sums exponential terms.

## 2. Density, leader selection, rank, and dependencies

This stage assigns each point a local density and at most one denser leader.
The dependency forest lets points propagate information toward their
representatives. The dependency module processes sparse rows directly.
[Dependency implementation](../src/dependency.py)

Definition 2, Eq. (3):

$$
u_i=\sum_{p\in L(i)}A_{ip},\qquad
\rho_i=\frac{u_i}{\max_j u_j},
$$

Here $L(i)$ contains the $k$ largest affinities in row $i$. These can
include points outside the Euclidean KNN list. `compute_density` uses
`numpy.partition` when a row has more than $k$ positive entries. Missing
entries contribute zero. An all-zero density numerator raises an error.

Definition 3, Eq. (4):

$$
H(i)=\{j:\rho_j>\rho_i,\ A_{ij}>0\},\qquad
leader(i)=\arg\max_{j\in H(i)}A_{ij}.
$$

When $H(i)$ is empty, `leaders[i]=-1`. The strict inequality excludes
equal-density pairs. Density increases along every dependency, so the
graph is acyclic.

For Definition 4, Eq. (5), sort the full positive row in decreasing
affinity and break ties by increasing index. The leader's one-based rank
is its position in this list. For affinities `[0.95,0.87,0.81,0.65]`,
if the first two points have lower density and the third is the first
denser point, the rank is 3.

Eq. (6):

$$
B_{i,leader(i)}=\exp\left[-\left(\frac{rank(i)}{\max_t rank(t)}\right)^2\right].
$$

`build_dependency` returns `leaders,ranks,weights`. Points without a leader
have zero rank and weight. If every point is leaderless, division by the
maximum rank is skipped. A point with a leader has weight in $[e^{-1},1)$.
`build_dependency_matrix` constructs CSR $B$ for equation checks or visualization.

## 3. Typicality propagation through the dependency forest

A point accumulates its own density and the weighted contributions of its
descendants. Points with similar local densities can therefore represent
basins of different sizes. The implementation propagates once in density
order. [Typicality implementation](../src/typicality.py)

Equations (1) and (2):

$$
T_i=\rho_i+\sum_j B_{ji}T_j,\qquad T=B^T T+\rho.
$$

`compute_typicality(rho, leaders, weights)` initializes `T=rho.copy()` and
adds `weights[i]*T[i]` to the leader of each point in increasing density
order. Its descendants have already contributed before it propagates.
The one-pass calculation leaves $\rho$ fixed and returns unnormalized $T$.

In Theorem 1 and Appendix A.1, increasing density order makes $B$ strictly
upper triangular, so $I-B^T$ is lower triangular with a unit diagonal and
the solution is unique. Since $B$ is nilpotent, Remark 2's Neumann expansion
terminates after at most $n$ terms.

$$T=\sum_{\ell=0}^{n-1}(B^T)^\ell\rho.$$

Theorem 2 gives $O(n)$ propagation after the $O(n\log n)$ sort.
The closed form $T=(I-B^T)^{-1}\rho$ explains the calculation. Small
tests use a linear solve and the residual $T-(B^TT+\rho)$ to check it.

## 4. Typicality-aware mode seeking

Cutting lets a representative of a large basin become a mode even when a
denser point is nearby. `find_modes` works from the computed $T$, preserves
the original `leaders`, and stores the edited forest in `parents`.

Algorithm 2 retains an edge if $T_i<T_{leader(i)}$ and cuts it if
$T_i\ge T_{leader(i)}$. Every parentless point is a mode. These comparisons
use the same precomputed vector $T$ throughout.

In decreasing density order, a parent's root is known before its child's.
`roots[i]` stores the representative mode index, `modes` lists the mode
indices, and `sub_labels[i]` maps each root to a label in $0,\ldots,q-1$.
Each sub-cluster has one mode and the retained edges point toward higher typicality.

## 5. Path-based similarity between sub-clusters

Path-based similarity measures the strongest connection between sub-clusters
through the graph. Nonadjacent modes can still share a strong path along a
manifold. The module contracts sub-clusters to vertices and uses descending
Kruskal with a disjoint-set union (DSU). [Path similarity implementation](../src/path_similarity.py)

Definition 5, Eq. (7):

$$
PBSim(r_i,r_j)=\max_{P:r_i\leadsto r_j}\min_{(p,t)\in P} C(p,t),
$$

For an internal sub-cluster edge, $C(p,t)=1$. For an inter-sub-cluster
edge, $C(p,t)=A_{pt}\rho_p\rho_t$. The widest path maximizes its minimum
edge weight.

The contracted procedure of Algorithm 3 and Appendix A.2 preserves
$A_{ij}\rho_i\rho_j$ for inter-sub-cluster edges and visits the upper
triangle of $A$. For parallel edges, the strongest edge is sufficient:
weaker edges with the same endpoints cannot improve a path's bottleneck.

`build_intercluster_edges` constructs the edges and
`kruskal_path_similarity(edges,q)` sorts them by decreasing weight. When
an edge connects two DSU components, its weight is the first threshold
at which every cross-component pair connects. The routine fills those
entries symmetrically and unions the components. DSU uses path
compression, union by size, and member lists. Each pair is filled at
most once. PBSim is zero between disconnected components and on the
diagonal (Algorithm 3).

For edges 0–1 = 0.8, 1–2 = 0.6, and 0–2 = 0.3, PBSim between 0 and 2
is 0.6. Small-graph tests compare it with an independent max–min
Floyd–Warshall calculation.

Raw contracted weights follow Algorithm 3 and Appendix A.2. When an
inter-sub-cluster weight exceeds 1, contraction can differ from literal
Definition 5 with unit internal weights. The default implementation
uses the unclipped and unnormalized $A$. [Analysis and counterexample](implementation_notes.md)

## 6. Spectral aggregation and final labels

The spectral graph cut merges $q$ sub-clusters into the requested $c$
clusters. The modes represent initial basins, and the cut considers the
partition jointly. `TANGO.fit` passes PBSim to
`sklearn.cluster.SpectralClustering` with `affinity="precomputed"`.

Section 4.4 uses Normalized Cut. Spectral embedding comes from the
normalized Laplacian, followed by K-means on the embedding.
`aggregate_subclusters` implements this stage. The defaults
`eigen_solver="arpack"`, `n_init=20`, and `random_state=42` are
implementation choices. The paper leaves some solver and initialization
details unspecified.

When $q<c$, the model raises an error. When $q=c$, each sub-cluster
retains its own label. When $c=1$, all points receive label 0. For
$1<c<q$, an all-zero PBSim raises an error, while other disconnected
graphs generate a warning and retain their original edges. Point labels
are `mode_labels_[sub_labels_]`. The estimator is transductive.

## 7. Evaluation

The metrics module provides `clustering_accuracy` and
`evaluate_clustering`. Adjusted Rand index can be negative. NMI uses
`average_method="arithmetic"`. ACC uses a contingency table and optimal
one-to-one Hungarian assignment, which can be rectangular when the
number of predicted clusters differs from the class count. Metrics are
returned on their raw scale and multiplied by 100 for percentage display.
Ground truth is used after fitting. [Metrics implementation](../src/metrics.py)

## Mapping from paper to code

| Paper component | Formula/Algorithm | Python function | Source file |
|---|---|---|---|
| KNN, weighted SNN similarity | Definition 1 | `find_knn`, `build_similarity` | `src/similarity.py` |
| Normalized top-k similarity density | Definition 2, Eq. (3) | `compute_density` | `src/dependency.py` |
| Density-ascending leader | Definition 3, Eq. (4) | `build_dependency` | `src/dependency.py` |
| Full similarity-neighbor rank | Definition 4, Eq. (5) | `build_dependency` | `src/dependency.py` |
| Rank-based dependency B | Eq. (6) | `build_dependency`, `build_dependency_matrix` | `src/dependency.py` |
| Scalar typicality | Eq. (1) | `compute_typicality` | `src/typicality.py` |
| Vector typicality system | Eq. (2), Theorem 1–2 | `compute_typicality` | `src/typicality.py` |
| Detect modes by typicality | Algorithm 2, Section 4.3 | `compute_typicality`, `find_modes` | `src/typicality.py` |
| Density-weighted contracted edges | Definition 5, Eq. (7) | `build_intercluster_edges` | `src/path_similarity.py` |
| Maximum bottleneck connectivity | Theorem 3, Appendix A.2 | `kruskal_path_similarity`, `compute_path_similarity` | `src/path_similarity.py` |
| Normalized-cut aggregation | Section 4.4, Algorithm 3 line 12 | `aggregate_subclusters` | `src/model.py` |
| Final assignment | Algorithm 3 lines 13–15 | `TANGO.fit`, `TANGO.fit_predict` | `src/model.py` |
| Full orchestration | Algorithm 3 | `TANGO` | `src/model.py` |

## Implementation complexity

Let $\delta_i$ be the number of positive entries in row $i$, with
$\sum_i\delta_i=2m$. Sparse validation costs $O(n+m)$ for copying CSR,
canonicalization, and symmetry checks. Sparse sorting depends on the
input order. The core builds a canonical graph.

| Stage | Time | Main additional storage |
|---|---|---|
| KNN KD-tree + radius tie queries | Depends on $d$ and data distribution. Worst case O(n²d), plus sorting for tie-heavy rows | O(nd+nk), with O(n) transient candidates per row |
| KNN candidate pairs | O(nk log(nk)) to sort the pairs | O(nk) |
| Weighted SNN | O(nk² log k) worst case to sort shared indices. Hash intersections alone take O(nk²) | O(nk) retained and O(k) per pair |
| CSR construction | O(nk) entries, with order-dependent canonicalization and sorting | O(n+m) |
| Density top-k | O(n+m) using partition | O(n+max δi), plus a sparse validation copy |
| Leader/rank | O(n+Σ δi log δi) | O(n+max δi), plus a sparse validation copy |
| Dependency weights | O(n) | O(n) |
| Density order | O(n log n) | O(n) |
| Typicality propagation | O(n) after sorting | O(n) |
| Break dependency | O(n) | O(n) |
| Root assignment | O(n) after obtaining descending order, plus O(n log n) if sorted separately | O(n) |
| Inter-cluster edges | O(n+m+s log s), including sorting the endpoint pairs after aggregation | O(n+m+s), including sparse validation and upper-triangle copies |
| Kruskal edge sort / DSU | O(s log s+s α(q)+q log q) before filling the matrix | O(s+q) |
| PBSim allocation/fill | O(q²) | O(q²) |
| Spectral clustering | Dense eigendecomposition takes O(q³). Iterative eigensolvers depend on the number of vectors, iterations, and convergence. K-means depends on q, c, and n_init | At least O(q²) for dense affinity, plus solver workspace |
| Final assignment | O(n) | O(n) |

If all KNN rows have boundary ties, sorting can add O(n² log n).
A conservative deterministic KNN bound is O(n²(d+log n)). The graph
built by the estimator has m≤nk. The core avoids dense n×n distance
and point-affinity matrices, but PBSim is dense q×q and can still
require quadratic space when q approaches n.

Section 4.5 gives O(dn log n+nk²d) for similarity, O(n log n) for
typicality with sorting, O(nk log(nk)) for the path stage assuming q≪n,
and O(q³+n) for the spectral stage. Appendix A.2 states the path cost
as O(|E|log|E|+|V|²). The general bound includes q². This implementation
reuses KNN distances and sorts shared indices for repeatability, adding
a worst-case factor of log k. The paper's simplified O(nk²d) bound has
more specific assumptions.

Potential bottlenecks include high-dimensional or tie-heavy KNN, Python
loops over shared neighbors, sparse validation copies, dense PBSim for
large q, and spectral decomposition. Possible optimizations include
reusing validated graphs, reducing duplicate sorts, compiling or
parallelizing SNN loops, and using a maximum spanning forest or a more
space-efficient PBSim representation. Each change should preserve the
objective and be checked against the oracle.
