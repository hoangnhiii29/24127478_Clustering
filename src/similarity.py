"""Euclidean KNN and sparse weighted SNN similarity (Definition 1)."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from .utils import validate_data, validate_integer


@dataclass
class SimilarityResult:
    """Similarity graph and reusable KNN diagnostics from Definition 1."""

    A: csr_matrix
    indices: np.ndarray
    distances: np.ndarray
    d_max: float


def find_knn(X, k):
    """Find k nonself neighbors, resolving distance ties by sample index.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite real observations; duplicate coordinates are allowed.
    k : int
        Neighborhood size, 1 <= k < n_samples.

    Returns
    -------
    indices : ndarray of shape (n_samples, k)
        Neighbor indices sorted by (Euclidean distance, index).
    distances : ndarray of shape (n_samples, k)
        Corresponding Euclidean distances.

    Raises
    ------
    ValueError
        If X or k is invalid.

    Notes
    -----
    Definition 1 does not prescribe a tie policy. A radius query at the kth
    distance includes all boundary ties before selecting exactly k indices.
    Queries are processed per row to avoid a dense n-by-n distance matrix,
    including when every point has the same coordinates.
    """
    X = validate_data(X)
    n = len(X)
    k = validate_integer(k, "k", maximum=n - 1)
    search = NearestNeighbors(algorithm="kd_tree", metric="euclidean").fit(X)
    initial_distances, initial_indices = search.kneighbors(X, n_neighbors=k + 1)
    if not np.isfinite(initial_distances).all():
        raise ValueError("Euclidean KNN distances overflowed; rescale X before fitting")
    indices = np.empty((n, k), dtype=np.intp)
    distances = np.empty((n, k), dtype=float)
    for i in range(n):
        nonself = initial_indices[i] != i
        boundary = np.sort(initial_distances[i, nonself])[k - 1]
        radius = np.nextafter(boundary, np.inf)
        row_distances, row_indices = search.radius_neighbors(
            X[i:i + 1], radius=radius, return_distance=True
        )
        candidates = row_indices[0]
        candidate_distances = row_distances[0]
        keep = candidates != i
        candidates, candidate_distances = candidates[keep], candidate_distances[keep]
        if len(candidates) < k:
            raise ValueError("KNN radius query returned fewer than k nonself neighbors")
        order = np.lexsort((candidates, candidate_distances))[:k]
        indices[i] = candidates[order]
        distances[i] = candidate_distances[order]
    return indices, distances


def build_similarity(X, k, *, return_details=False):
    """Build weighted shared-neighbor similarities without dense point graphs.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Finite real observations.
    k : int
        Neighborhood size, 1 <= k < n_samples.
    return_details : bool, default=False
        Also expose KNN indices, distances and global d_max.

    Returns
    -------
    csr_matrix or SimilarityResult
        Symmetric unnormalized similarity A with zero diagonal, or diagnostics.

    Raises
    ------
    ValueError
        For invalid X/k or d_max = 0, where Definition 1 is undefined.

    Notes
    -----
    For each unordered pair satisfying the OR of directed KNN membership,
    sum exp(-((d(p,i)+d(p,j))/(2*d_max))**2) over shared neighbors p.
    Empty intersections give zero similarity. A may exceed one.
    """
    indices, distances = find_knn(X, k)
    n = len(indices)
    d_max = float(distances.max())
    if d_max == 0:
        raise ValueError("d_max is zero; weighted SNN similarity is undefined")
    neighbor_maps = [dict(zip(row, dist)) for row, dist in zip(indices, distances)]
    pairs = {(min(i, int(j)), max(i, int(j)))
             for i, row in enumerate(indices) for j in row}
    rows, columns, values = [], [], []
    for i, j in sorted(pairs):
        left, right = neighbor_maps[i], neighbor_maps[j]
        shared = sorted(left.keys() & right.keys())
        if not shared:
            continue
        scaled_distances = np.array(
            [(left[p] / d_max + right[p] / d_max) / 2 for p in shared]
        )
        weight = float(np.exp(-scaled_distances ** 2).sum())
        rows.extend((i, j))
        columns.extend((j, i))
        values.extend((weight, weight))
    A = csr_matrix((values, (rows, columns)), shape=(n, n))
    result = SimilarityResult(A, indices, distances, d_max)
    return result if return_details else A
