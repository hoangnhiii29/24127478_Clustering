"""Hand-calculated density, leader, full-neighbor rank and DAG invariants."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.dependency import build_dependency, build_dependency_matrix, compute_density


def test_density_uses_top_similarity_not_euclidean_neighbors():
    A = csr_matrix([[0, 1, 3, 2], [1, 0, 0, 4], [3, 0, 0, 0], [2, 4, 0, 0]])
    # Point zero sums its top two similarities (3+2), not columns one and two.
    np.testing.assert_allclose(compute_density(A, 2), np.array([5, 5, 3, 6]) / 6)
    assert compute_density(A, 2).max() == 1


def test_leaders_ranks_global_max_and_tie_breaking():
    A = np.zeros((5, 5))
    A[0, 1:] = [.95, .87, .81, .65]
    A[1:, 0] = A[0, 1:]
    rho = np.array([.5, .3, .4, .7, .8])
    leaders, ranks, weights = build_dependency(csr_matrix(A), rho)
    assert leaders.tolist() == [3, 0, 0, -1, -1]
    assert ranks.tolist() == [3, 1, 1, 0, 0]
    np.testing.assert_allclose(weights[:3], np.exp(-(np.array([3, 1, 1]) / 3) ** 2))
    assert np.all(weights[leaders == -1] == 0)
    rows = np.flatnonzero(leaders >= 0)
    assert np.all(rho[leaders[rows]] > rho[rows])
    B = build_dependency_matrix(leaders, weights)
    assert np.all(np.diff(B.indptr) <= 1)
    # Strict density increase precludes a directed cycle.
    assert np.linalg.matrix_power(B.toarray(), 5).sum() == 0


def test_equal_density_and_no_leader():
    A = csr_matrix([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    leaders, ranks, weights = build_dependency(A, np.ones(3))
    assert np.all(leaders == -1)
    assert np.all(ranks == 0)
    assert np.all(weights == 0)
    leaders, ranks, _ = build_dependency(A, [.2, .9, 1.])
    assert leaders[0] == 1  # Highest similarity, then smallest index, not density.
    assert ranks[0] == 1


def test_zero_density_and_invalid_graph():
    with pytest.raises(ValueError, match="zero"):
        compute_density(csr_matrix((4, 4)), 2)
    for A in [np.eye(3), csr_matrix([[0, -1], [-1, 0]]),
              csr_matrix([[0, 1], [0, 0]]), csr_matrix(np.eye(3))]:
        with pytest.raises(ValueError):
            compute_density(A, 1)


def test_density_rejects_overflow_in_external_similarity_graph():
    A = csr_matrix((np.ones((3, 3)) - np.eye(3)) * 1e308)
    with pytest.raises(ValueError, match="overflowed"):
        compute_density(A, 2)


@pytest.mark.parametrize("leaders,weights", [([0, -1], [.5, 0]),
                                            ([1, -1], [1, 0]),
                                            ([1, -1], [.5, .1]),
                                            ([2, -1], [.5, 0])])
def test_invalid_dependency_vectors(leaders, weights):
    with pytest.raises(ValueError):
        build_dependency_matrix(leaders, weights)
