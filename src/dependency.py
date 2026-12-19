"""Normalized density and hierarchical rank-based dependency (Definitions 2-4)."""

import numpy as np
from scipy.sparse import csr_matrix

from .utils import (
    validate_integer,
    validate_leaders,
    validate_similarity,
    validate_vector,
)


def compute_density(A, k):
    """Compute normalized sums of the k largest similarities (Equation 3).

    Parameters
    ----------
    A : sparse matrix of shape (n_samples, n_samples)
        Nonnegative symmetric similarity matrix.
    k : int
        Number of similarities to sum. Missing entries contribute zero.

    Returns
    -------
    ndarray of shape (n_samples,)
        Density rho, normalized by the largest raw density.

    Raises
    ------
    ValueError
        If A/k is invalid or every raw density is zero.
    """
    A = validate_similarity(A)
    k = validate_integer(k, "k", maximum=A.shape[0] - 1)
    raw_density = np.zeros(A.shape[0])
    for i in range(A.shape[0]):
        row = A.data[A.indptr[i]:A.indptr[i + 1]]
        top = np.partition(row, len(row) - k)[-k:] if len(row) > k else row
        try:
            with np.errstate(over="raise", invalid="raise"):
                raw_density[i] = top.sum()
        except FloatingPointError as error:
            raise ValueError("Raw density overflowed; similarities are too large") from error
    maximum = raw_density.max()
    if maximum == 0:
        raise ValueError("All raw densities are zero; density normalization is undefined")
    return raw_density / maximum


def build_dependency(A, rho):
    """Select leaders, full-neighbor ranks and weights (Equations 4-6).

    Parameters
    ----------
    A : sparse matrix of shape (n_samples, n_samples)
        Weighted SNN similarities.
    rho : array-like of shape (n_samples,)
        Nonnegative normalized densities.

    Returns
    -------
    leaders : ndarray of shape (n_samples,)
        Most similar strictly higher-density neighbor, or -1.
    ranks : ndarray of shape (n_samples,)
        One-based leader position among ALL positive-similarity neighbors,
        with equal similarities ordered by index. Zero for roots.
    weights : ndarray of shape (n_samples,)
        exp(-(rank / global_max_rank)**2), or zero for roots.

    Raises
    ------
    ValueError
        If A or rho is invalid.
    """
    A = validate_similarity(A)
    n = A.shape[0]
    rho = validate_vector(rho, "rho", n)
    leaders = np.full(n, -1, dtype=np.intp)
    ranks = np.zeros(n, dtype=np.intp)
    for i in range(n):
        start, end = A.indptr[i:i + 2]
        neighbors, similarities = A.indices[start:end], A.data[start:end]
        order = np.lexsort((neighbors, -similarities))
        ordered_neighbors = neighbors[order]
        eligible_positions = np.flatnonzero(rho[ordered_neighbors] > rho[i])
        if eligible_positions.size:
            position = eligible_positions[0]
            leaders[i] = ordered_neighbors[position]
            ranks[i] = position + 1
    weights = np.zeros(n)
    has_leader = leaders >= 0
    if has_leader.any():
        weights[has_leader] = np.exp(-(ranks[has_leader] / ranks.max()) ** 2)
    return leaders, ranks, weights


def dependency_weights(A, leaders, ranks, strategy="rank"):
    """Weight a fixed initial forest without changing leaders or density.

    Parameters
    ----------
    A : scipy sparse matrix of shape (n_samples, n_samples)
        Nonempty, real similarity graph with finite nonnegative entries, zero
        diagonal, and symmetry within an absolute tolerance of ``1e-12``.
    leaders : integer array-like of shape (n_samples,)
        Parent indices in the fixed forest, with ``-1`` for roots. Each nonroot
        must point to another sample with positive similarity in ``A``.
    ranks : integer array-like of shape (n_samples,)
        One-based ranks of leaders among positive-similarity neighbors, with
        zero for roots.
    strategy : str, default="rank"
        Accepted strategies are ``rank``, ``similarity``, ``uniform_matched``,
        ``uniform``, and ``similarity_scale_matched``. ``rank`` uses Equation
        (6). ``similarity`` divides dependency-edge similarities by the global
        off-diagonal maximum in ``A``. ``uniform_matched`` assigns the mean
        rank weight on the forest. ``uniform`` assigns weight one.
        ``similarity_scale_matched`` maps the range of dependency-edge
        similarities to the observed rank-weight range and uses the mean
        rank weight when all dependency-edge similarities are tied.
    Returns
    -------
    ndarray of float, shape (n_samples,)
        One outgoing dependency weight per sample. Roots retain weight zero,
        including when the forest has no edges.
    Raises
    ------
    ValueError
        If the graph, parent indices, ranks, or strategy fail validation.
    """
    strategies = {"rank", "similarity", "uniform_matched", "uniform",
                  "similarity_scale_matched"}
    if strategy not in strategies:
        raise ValueError(f"Unknown dependency weighting: {strategy}")
    A = validate_similarity(A)
    n = A.shape[0]
    leaders = validate_leaders(leaders, n)
    ranks = np.asarray(ranks)
    if ranks.shape != (n,) or ranks.dtype.kind not in "iu":
        raise ValueError("ranks must be an integer vector of length n")
    children = np.flatnonzero(leaders >= 0)
    if (np.any(ranks[leaders < 0] != 0)
            or np.any(ranks[children] <= 0)):
        raise ValueError("ranks must be positive for children and zero at roots")
    weights = np.zeros(n)
    if not children.size:
        return weights
    values = np.asarray(A[children, leaders[children]]).ravel()
    if np.any(values <= 0):
        raise ValueError("Dependency edges must have positive SNN similarity")
    rank_weights = np.exp(-(ranks[children] / ranks[children].max()) ** 2)
    if strategy == "rank":
        weights[children] = rank_weights
    elif strategy == "similarity":
        weights[children] = values / A.data.max()
    elif strategy == "uniform_matched":
        weights[children] = rank_weights.mean()
    elif strategy == "uniform":
        weights[children] = 1.
    elif values.max() == values.min():
        weights[children] = rank_weights.mean()
    else:
        fraction = (values - values.min()) / (values.max() - values.min())
        weights[children] = (rank_weights.min()
                             + (rank_weights.max() - rank_weights.min()) * fraction)
    return weights


def build_dependency_matrix(leaders, weights, *, allow_unit=False):
    """Convert compact dependency vectors to sparse B for inspection.

    Parameters
    ----------
    leaders : integer array-like of shape (n_samples,)
        Parent indices (-1 for roots).
    weights : array-like of shape (n_samples,)
        Zero at roots and strictly between zero and one elsewhere.
    allow_unit : bool, default=False
        Accept weights equal to one for the explicit EXP05 controls. The
        original rank-based API retains its strict default validation.

    Returns
    -------
    csr_matrix of shape (n_samples, n_samples)
        At most one outgoing nonzero per row, B[i, leaders[i]].

    Raises
    ------
    ValueError
        If vectors or dependency weights are invalid.
    """
    n = len(leaders)
    leaders = validate_leaders(leaders, n)
    weights = validate_vector(weights, "weights", n)
    has_leader = leaders >= 0
    if (np.any(weights[~has_leader] != 0)
            or np.any(weights[has_leader] <= 0)
            or np.any(weights[has_leader] > 1 if allow_unit
                      else weights[has_leader] >= 1)):
        interval = "(0, 1]" if allow_unit else "(0, 1)"
        raise ValueError(f"Dependency weights must be in {interval}, and zero at roots")
    rows = np.flatnonzero(has_leader)
    return csr_matrix((weights[rows], (rows, leaders[rows])), shape=(n, n))
