"""Contracted maximum-bottleneck similarity (Algorithm 3, Appendix A.2).

The contracted graph interpretation is intentional. Since Definition 1 permits
similarities above one, it is not always equivalent to literal point-level paths
with intra-sub-cluster edges fixed at one; see the implementation notes.
"""

from numbers import Real

import numpy as np
from scipy import sparse

from .utils import validate_integer, validate_similarity, validate_vector


class DisjointSetUnion:
    """Maintain graph components with compression and union by size.

    Parameters
    ----------
    n : int
        Number of vertices, indexed from zero.

    Attributes
    ----------
    parent : ndarray of shape (n,)
        Parent links in the disjoint-set forest.
    size : ndarray of shape (n,)
        Component sizes, meaningful at component roots.
    members : list of list of int
        Members indexed by component root; nonroot entries are empty.

    Raises
    ------
    ValueError
        If ``n`` is not a positive integer.
    """

    def __init__(self, n):
        """Initialize ``n`` singleton vertices and their parent, size, and member tables.

        ``n`` must be a positive integer. This constructor returns None.
        """
        n = validate_integer(n, "n")
        self.parent = np.arange(n, dtype=np.intp)
        self.size = np.ones(n, dtype=np.intp)
        self.members = [[vertex] for vertex in range(n)]

    def find(self, vertex):
        """Find a component root, compressing the traversed parent links.

        Parameters
        ----------
        vertex : int
            Vertex index in ``[0, n)``.

        Returns
        -------
        int
            Representative of the vertex's component.

        Raises
        ------
        ValueError
            If the index is invalid.
        """
        vertex = validate_integer(
            vertex, "vertex", minimum=0, maximum=len(self.parent) - 1
        )
        root = vertex
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[vertex] != vertex:
            following = int(self.parent[vertex])
            self.parent[vertex] = root
            vertex = following
        return root

    def union(self, u, v):
        """Merge two components and return their representative.

        Parameters
        ----------
        u, v : int
            Valid vertex indices. They may already share a component.

        Returns
        -------
        int
            Root of the merged component. The smaller component is attached to
            the larger one; equal sizes choose the smaller root index.

        Raises
        ------
        ValueError
            If either vertex index is invalid.
        """
        root_u, root_v = self.find(u), self.find(v)
        if root_u == root_v:
            return root_u
        if (self.size[root_u] < self.size[root_v]
                or (self.size[root_u] == self.size[root_v] and root_u > root_v)):
            root_u, root_v = root_v, root_u
        self.parent[root_v] = root_u
        self.size[root_u] += self.size[root_v]
        self.members[root_u].extend(self.members[root_v])
        self.members[root_v] = []
        return root_u


def _validate_sub_labels(sub_labels, n):
    """Return contiguous sub-cluster indices and their count in linear time."""
    labels = np.asarray(sub_labels)
    if labels.shape != (n,) or labels.dtype.kind not in "iu":
        raise ValueError("sub_labels must be an integer vector of length n")
    if np.any(labels < 0) or np.any(labels >= n):
        raise ValueError("sub_labels must be in [0, n_samples)")
    labels = labels.astype(np.intp, copy=False)
    counts = np.bincount(labels)
    if np.any(counts == 0):
        raise ValueError("sub_labels must be contiguous starting at zero")
    return labels, len(counts)


def aggregation_scale(A, normalization="none"):
    """Return a common label-free aggregation scale without modifying raw A.

    Parameters
    ----------
    A : scipy sparse matrix of shape (n_samples, n_samples)
        Nonempty, real similarity graph with finite nonnegative entries, zero
        diagonal, and symmetry within an absolute tolerance of ``1e-12``.
    normalization : {"none", "global_max"}, default="none"
        ``none`` keeps the raw similarity scale. ``global_max`` scales large
        similarities so that density-weighted inter-sub-cluster edges are at
        most one when densities are normalized to ``[0, 1]``.
    Returns
    -------
    float
        Divisor ``1.0`` for ``none`` or a graph without edges. Otherwise, the
        divisor is the greater of ``1.0`` and the maximum similarity in ``A``.
    Raises
    ------
    ValueError
        If ``A`` or ``normalization`` is invalid.
    """
    if normalization not in ("none", "global_max"):
        raise ValueError("aggregation_normalization must be 'none' or 'global_max'")
    A = validate_similarity(A)
    return max(1., float(A.data.max())) if normalization == "global_max" and A.nnz else 1.


def build_adjusted_similarity(A, rho, sub_labels, *, density_weighted=True,
                              normalization="none"):
    """Build the sparse point-edge affinity C for diagnostics and reference checks.

    Parameters
    ----------
    A : scipy sparse matrix of shape (n_samples, n_samples)
        Nonempty, real similarity graph with finite nonnegative entries, zero
        diagonal, and symmetry within an absolute tolerance of ``1e-12``.
    rho : array-like of shape (n_samples,)
        Finite, real, nonnegative density per sample.
    sub_labels : integer array-like of shape (n_samples,)
        Sub-cluster index per sample. Distinct indices must be contiguous from
        zero.
    density_weighted : bool, default=True
        When true, multiply inter-sub-cluster affinities by both endpoint
        densities. When false, use scaled similarities alone.
    normalization : {"none", "global_max"}, default="none"
        Mode passed to ``aggregation_scale`` to obtain the divisor ``s``.
    Returns
    -------
    csr_matrix of float, shape (n_samples, n_samples)
        Existing intra-sub-cluster edges have weight ``1.0``. Inter-sub-cluster
        edges use ``A[i, j] / s`` with the optional density factor. Nonedges
        remain absent and zero-weight entries are removed.
    Raises
    ------
    ValueError
        If the graph, densities, sub-cluster indices, or mode are invalid.
    """
    A = validate_similarity(A)
    rho = validate_vector(rho, "rho", A.shape[0])
    labels, _ = _validate_sub_labels(sub_labels, A.shape[0])
    scale = aggregation_scale(A, normalization)
    C = A.tocoo(copy=True)
    within = labels[C.row] == labels[C.col]
    C.data /= scale
    if density_weighted:
        C.data *= rho[C.row] * rho[C.col]
    C.data[within] = 1.
    C = C.tocsr()
    C.eliminate_zeros()
    return C


def build_intercluster_edges(A, rho, sub_labels, *, density_weighted=True,
                             normalization="none"):
    """Contract weighted similarity edges between mode-centered sub-clusters.

    Parameters
    ----------
    A : scipy sparse matrix of shape (n_samples, n_samples)
        Finite, symmetric, nonnegative similarity graph with zero diagonal.
    rho : array-like of shape (n_samples,)
        Normalized densities from Equation (3), finite and nonnegative.
    sub_labels : integer array-like of shape (n_samples,)
        Contiguous sub-cluster indices in ``[0, q)``.

    Returns
    -------
    list of tuple of (float, int, int)
        Edges ``(weight, u, v)`` with ``u < v``, ordered by endpoints. Each
        weight is the largest ``A[i, j] * rho[i] * rho[j]`` connecting this
        pair of sub-clusters. Zero weights and intra-sub-cluster edges vanish.

    Raises
    ------
    ValueError
        If graph, density, labels or resulting weights are invalid.

    Notes
    -----
    Definition 5 and Appendix A.2. Keeping only the strongest parallel edge
    preserves every maximum path bottleneck: a weaker parallel edge can always
    be replaced by the stronger one. Inter-cluster weights equal to one or
    above one are retained. Defaults use raw similarities. EXP05 explicitly
    sets normalization to ``global_max`` in both variants, toggling only
    ``density_weighted``.
    """
    A = validate_similarity(A)
    rho = validate_vector(rho, "rho", A.shape[0])
    labels, _ = _validate_sub_labels(sub_labels, A.shape[0])
    if not isinstance(density_weighted, (bool, np.bool_)):
        raise ValueError("density_weighted must be boolean")
    scale = aggregation_scale(A, normalization)
    upper = sparse.triu(A, k=1, format="coo")
    maxima = {}
    for i, j, similarity in zip(upper.row, upper.col, upper.data):
        u, v = int(labels[i]), int(labels[j])
        if u == v:
            continue
        if u > v:
            u, v = v, u
        # Preserve the original multiplication order in the default baseline.
        weight = float(similarity)
        if density_weighted:
            weight = weight * float(rho[i]) * float(rho[j])
        weight /= scale
        if not np.isfinite(weight):
            raise ValueError("density-weighted similarities must be finite")
        if weight > maxima.get((u, v), 0.0):
            maxima[u, v] = weight
    return [(weight, u, v) for (u, v), weight in sorted(maxima.items())]


def kruskal_path_similarity(edges, q):
    """Compute maximum-bottleneck connectivity with descending Kruskal.

    Parameters
    ----------
    edges : iterable of tuple of (float, int, int)
        Nonnegative finite weighted edges ``(weight, u, v)``. Duplicate edges
        and either endpoint orientation are accepted; self-loops have no effect.
    q : int
        Positive number of sub-cluster vertices, including isolated vertices.

    Returns
    -------
    ndarray of shape (q, q)
        Symmetric path-based affinities. The diagonal and disconnected pairs
        are zero, following Algorithm 3's initialization.

    Raises
    ------
    ValueError
        If the vertex count, an edge, a weight or an endpoint is invalid.

    Notes
    -----
    When an edge first joins two components, its weight is the maximum possible
    minimum edge weight for every cross-component pair. Each matrix entry is
    filled once. Time is ``O(e log e + q**2)`` and space ``O(e + q**2)`` for
    ``e`` input edges, retaining the quadratic output cost from Appendix A.2.
    """
    q = validate_integer(q, "q")
    ordered = []
    for edge in edges:
        try:
            weight, u, v = edge
        except (TypeError, ValueError) as error:
            raise ValueError("each edge must contain (weight, u, v)") from error
        if (isinstance(weight, (bool, np.bool_)) or not isinstance(weight, Real)
                or not np.isfinite(weight) or weight < 0):
            raise ValueError("edge weights must be finite nonnegative real numbers")
        u = validate_integer(u, "edge endpoint", minimum=0, maximum=q - 1)
        v = validate_integer(v, "edge endpoint", minimum=0, maximum=q - 1)
        ordered.append((float(weight), min(u, v), max(u, v)))
    ordered.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
    components = DisjointSetUnion(q)
    pbsim = np.zeros((q, q), dtype=float)
    for weight, u, v in ordered:
        if weight == 0:
            continue
        root_u, root_v = components.find(u), components.find(v)
        if root_u == root_v:
            continue
        members_u, members_v = components.members[root_u], components.members[root_v]
        pbsim[np.ix_(members_u, members_v)] = weight
        pbsim[np.ix_(members_v, members_u)] = weight
        components.union(root_u, root_v)
    return pbsim


def compute_path_similarity(A, rho, sub_labels, q, *, density_weighted=True,
                            normalization="none"):
    """Build contracted graph and compute its path-based similarity matrix.

    Parameters
    ----------
    A : scipy sparse matrix of shape (n_samples, n_samples)
        Point-level similarity graph from Definition 1.
    rho : array-like of shape (n_samples,)
        Normalized density vector from Equation (3).
    sub_labels : integer array-like of shape (n_samples,)
        Contiguous mode-centered sub-cluster labels.
    q : int
        Number of modes; must match the observed number of sub-clusters.

    Returns
    -------
    ndarray of shape (q, q)
        Contracted max-min affinities from Algorithm 3 and Appendix A.2.

    Raises
    ------
    ValueError
        If inputs are invalid or ``q`` disagrees with the sub-cluster labels.
    """
    q = validate_integer(q, "q")
    edges = build_intercluster_edges(A, rho, sub_labels,
        density_weighted=density_weighted, normalization=normalization)
    if int(np.max(sub_labels)) + 1 != q:
        raise ValueError("q must match the number of sub-clusters in sub_labels")
    return kruskal_path_similarity(edges, q)
