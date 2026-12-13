# EXP05 paper and implementation audit

This audit was prepared before implementing the custom ablations. Its sources
are the complete supplied `paper/TANGO.pdf` (19 pages), its existing text
extraction `data/paper_extracted.txt`, `clustering-paper.md`, and the independent
implementation in `src/`. No author algorithm source was copied. This document
records mathematical interpretation; execution evidence is stored separately
with EXP05 results and validation artifacts.

## Scope relative to the published ablations

Appendix C.6 tests TANGO-a (remove all typicality-aware mode-seeking), TANGO-b
(mode-seeking without typicality), and TANGO-c (remove aggregation). EXP05A
retains mode-seeking, propagation, cutting, and aggregation while replacing only
dependency weights. EXP05B retains the complete upstream rank-based pipeline
and aggregation while replacing only the endpoint-density multiplier on
inter-sub-cluster edges. These are custom ablations absent as isolated tests
from C.6; this is not a claim of novelty across the clustering literature.

## Pipeline map and conformance before modification

| Mathematical object or operation | Existing independent implementation | Audit finding |
|---|---|---|
| Euclidean nonself KNN and global d_max | `src/similarity.py:find_knn` | Boundary ties resolved by distance then point index; deterministic policy not specified by paper. |
| Direct weighted SNN matrix A, Definition 1 | `src/similarity.py:build_similarity` | OR of directed KNN membership; sum over shared neighbors; raw symmetric nonnegative similarities, zero diagonal, no normalization. A can exceed one. |
| Density rho, Equation (3) | `src/dependency.py:compute_density` | Sum largest k similarities per row, then divide by maximum raw density. Missing similarities contribute zero. |
| Leaders, Equation (4) | `src/dependency.py:build_dependency` | Highest-similarity neighbor with strictly greater density; equal similarities use ascending index. At most one parent, no self-edge or cycle. |
| Rank and B, Equations (5)-(6) | `src/dependency.py:build_dependency` | One-based rank among all positive-similarity neighbors, not only higher-density neighbors; global maximum rank. Roots have sentinel -1 and zero rank/weight. Empty forest gives all-zero B. |
| Sparse B diagnostics | `src/dependency.py:build_dependency_matrix` | Existing validation permits only 0 < B < 1 on dependencies. EXP05 requires extending the upper bound to include 1 for Uniform and globally normalized Similarity. |
| Typicality, Equations (1)-(2) | `src/typicality.py:compute_typicality` | Starts at rho and propagates completed child typicality in increasing-density order, with no matrix inverse. |
| Mode selection, Algorithm 2 | `src/typicality.py:find_modes` | Cuts exactly when child T >= parent T, using the fully computed, unmodified T vector. Original roots are modes. |
| Tree-like sub-clusters | `src/typicality.py:find_modes` | Reverse-density sweep finds the mode reached by every point; contiguous sub-cluster labels. These are not ground-truth labels. |
| Adjusted inter-sub-cluster edges | `src/path_similarity.py:build_intercluster_edges` | Positive original A support and different sub-cluster membership; endpoint-density product. Strongest parallel edge retained. |
| PBSim and W, Algorithm 3 / A.2 | `src/path_similarity.py:kruskal_path_similarity` | Descending Kruskal fills each newly connected vertex pair with the current bottleneck. Symmetric, nonnegative, zero diagonal; disconnected pairs remain zero. |
| Normalized-cut spectral aggregation | `src/model.py:aggregate_subclusters` | Precomputed affinity, ARPACK, K-means labels, n_init=20, fixed algorithm seed; library settings are implementation choices. |
| Final point labels | `src/model.py:TANGO.fit` | Indexes sub-cluster partition by each point's sub-cluster label. |

The reviewed rank/density/leader/typicality/mode rules conform to the supplied
paper. The path interpretation needs the explicit scale qualification below.
The original defaults and EXP01-EXP04 artifacts must remain preserved.

## The Definition 1 / Definition 5 scale ambiguity

Definition 1 sums several positive contributions and imposes no division by k
or global maximum. Therefore raw A and raw inter-sub-cluster C can exceed one.
Definition 5 fixes intra-sub-cluster C at one and describes this as maximum
connectivity. Appendix A.2 then contracts each sub-cluster into one vertex,
assuming its internal edges can never be path bottlenecks. Those statements are
not equivalent for arbitrary raw A.

For example, let two sub-clusters each contain a mode and another point, with
their internal edges set to one. If a single nonmode-to-nonmode cross edge has
C=2, literal mode-to-mode max-min connectivity is one, but contracted
connectivity is two. This is a mathematical inconsistency between two published
formulations, not evidence that Equation (6) or the independent rank code is
wrong.

The existing default deliberately implements the contracted Algorithm 3 / A.2
interpretation and retains raw inter weights above one. It must not be silently
described as literal point-level Equation (7) in this case.

For EXP05, a separately declared **normalized experimental formulation** uses
the common, label-free scale

\[
s=\max(1,\max_{i\ne j}A_{ij}),\qquad A^{agg}_{ij}=A_{ij}/s.
\]

Raw A remains unchanged for density, leaders, ranks, and all dependency
strategies. Only aggregation uses A^agg. Both EXP05B arms use exactly the same
s; EXP05A holds the same density-weighted aggregation formulation fixed across
all dependency strategies. Inter C is A^agg*rho_i*rho_j for Density and
A^agg for NoDensity, while every existing intra-sub-cluster graph edge has C=1
in both arms. Missing original inter edges remain missing.

Since rho is in [0,1], cross C cannot exceed one after this scaling. Each
sub-cluster contains its retained positive-A dependency tree, so its internal
unit edges connect all its points. Contraction now agrees with literal
mode-to-mode max-min paths. For any fixed sub-cluster partition, the contracted
normalized PBSim equals contracted raw PBSim divided by s. The zero-diagonal
normalized Laplacian and Normalized Cut objective are invariant to a common
positive affinity scale. Numerical spectral equivalence should be checked with
regression tests, not assumed bit-for-bit for degenerate eigenspaces.

Algorithm 3's `C != 1` filter must not be copied literally: a valid cross edge
can equal one. The existing implementation already filters by different
sub-cluster labels and retains unit cross edges. EXP05 must preserve this.

## Dependency ablations and theoretical limits

Rank is the exact Equation (6) control. Similarity uses A_ij/max(A), only on the
same initial leader edges, without modifying A or rho. Uniform-Matched uses the
mean of the Rank edge weights for the current dataset and k, and no labels.
Uniform gives each existing dependency weight one. Optional range-matched
Similarity is a custom sensitivity analysis, not a paper formula; it must
declare its mapping and degenerate all-equal case.

Theorems 1-2 depend on the acyclic strict-density hierarchy: after density
ordering B is strictly triangular, hence nilpotent. The finite propagation
solution remains unique even if an allowed custom edge weight equals one.
There is no need to change the solver for Uniform. On each Uniform edge i->j,
T_j contains T_i plus rho_j and any other descendants. Strict density ascent
and nonnegative rho imply rho_j>0 and T_j>T_i in exact arithmetic. Therefore
Uniform cuts no valid dependency; its modes are exactly the initial roots.
Finite-precision verification must report any violation rather than adjust the
cutting threshold to rescue the variant.

Appendix B models an asymptotic stochastic recursion with independence and
regular variation assumptions, and Theorem 4 explicitly assumes B<1. A finite
acyclic dependency forest alone does not establish those probabilistic
assumptions, and that tail conclusion must not be transferred to Uniform.

## Feasibility and degenerate inputs

The existing aggregator rejects q<K because aggregation cannot split a
sub-cluster. EXP05 must preserve q and K, record
`insufficient_subclusters`, retain diagnostic intermediates, and leave final
metrics missing. It must not add modes or change k/K. If q=K, each sub-cluster
is already a final cluster; if K=1, all vertices share one label. Nontrivial
all-zero affinity is undefined and must receive an explicit failure status.
Disconnected affinity is retained without artificial edges and its warnings
must be logged.

Duplicate coordinates are allowed with deterministic KNN ties. If every local
distance is zero, Definition 1's denominator is undefined and the existing
implementation raises. All-zero raw density likewise makes Equation (3)
undefined. Isolated points in a graph with some positive similarities have
rho=0, no leader, T=0, and are modes. An empty leader edge set gives zero B for
every strategy and requires no division by a missing maximum rank or mean.

## Experimental implications from the full paper

C.5 varies k and discusses neighborhood-dependent similarity; it does not
justify choosing a separate best k using final labels for each EXP05 arm.
C.7.1 offers visual noise examples; it does not establish universal robustness.
C.7.2 describes sparse points surrounding a dense region with extreme density
discrepancy, where cross-region dependencies remain unbroken. A generated
surrounding-structure case must be called inspired by that limitation, not the
exact Figure 12 dataset.

Density weighting acts directly on two endpoints of a cross-sub-cluster edge.
It does not multiply the density of every intermediate point in a path. A
bridge wholly absorbed into one sub-cluster has unit internal connectivity and
cannot be repaired by changing aggregation. Weakening cross weights also does
not guarantee a better normalized-cut partition. Those distinctions govern
mechanism analysis and interpretation of negative results.

## Required verification evidence

Before refactoring: save default small-dataset outputs and intermediate arrays,
and run existing baseline tests. After implementation: retain regression
equality for defaults; independently check handmade dependency trees, the
Uniform no-cut property, q<K status, literal Floyd-Warshall max-min paths under
the common scale, exact unit cross edges, global positive scaling of PBSim and
spectral partitions, identical upstream arrays for EXP05B, and label-free
clustering calls. Execution records must state what was actually run.

The university rubric requires an independent implementation, separate explained
notebooks with clean execution, ARI/NMI/Hungarian ACC, reproducibility and W&B
records (or explicit offline status). The instructor-approved platform correction
requires Jupyter `.ipynb` notebooks and Google Colab, superseding the original
notebook-platform requirement. Hosted execution and publication status must be reported
honestly. No public URL should be invented. Smoke tests validate
execution only and must remain distinct from frozen core evaluation runs.
