"""Hand calculations and independent max-min closure for path affinities."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from src.path_similarity import (
    DisjointSetUnion,
    build_intercluster_edges,
    compute_path_similarity,
    kruskal_path_similarity,
)


def max_min_reference(edges, q):
    """Independent Floyd-Warshall max-min closure for tiny test graphs only."""
    result = np.zeros((q, q))
    np.fill_diagonal(result, np.inf)
    for weight, u, v in edges:
        result[u, v] = max(result[u, v], weight)
        result[v, u] = max(result[v, u], weight)
    for pivot in range(q):
        for i in range(q):
            for j in range(q):
                result[i, j] = max(result[i, j], min(result[i, pivot], result[pivot, j]))
    np.fill_diagonal(result, 0)
    return result


def test_hand_computed_widest_path_not_direct_edge():
    edges = [(0.3, 0, 2), (0.6, 1, 2), (0.8, 0, 1)]
    expected = [[0, 0.8, 0.6], [0.8, 0, 0.6], [0.6, 0.6, 0]]
    assert_allclose(kruskal_path_similarity(edges, 3), expected)


def test_weighted_contraction_keeps_strongest_parallel_edge():
    A = sparse.csr_matrix([
        [0, 9, 0.9, 0], [9, 0, 0.7, 1],
        [0.9, 0.7, 0, 0], [0, 1, 0, 0],
    ])
    original = A.copy()
    edges = build_intercluster_edges(A, [0.5, 0.8, 0.8, 0.5], [0, 0, 1, 2])
    assert_allclose(edges, [(0.448, 0, 1), (0.4, 0, 2)])
    assert (A != original).nnz == 0
    assert_allclose(compute_path_similarity(
        A, [0.5, 0.8, 0.8, 0.5], [0, 0, 1, 2], 3
    ), [[0, 0.448, 0.4], [0.448, 0, 0.4], [0.4, 0.4, 0]])


def test_intercluster_one_and_above_one_are_never_filtered():
    A = sparse.csr_matrix([[0, 1, 0], [1, 0, 2], [0, 2, 0]])
    edges = build_intercluster_edges(A, np.ones(3), [0, 1, 2])
    assert edges == [(1.0, 0, 1), (2.0, 1, 2)]
    assert_allclose(compute_path_similarity(A, np.ones(3), [0, 1, 2], 3),
                    [[0, 1, 1], [1, 0, 2], [1, 2, 0]])


def test_literal_mode_paths_can_differ_from_graph_contraction():
    # Mode 0 reaches mode 3 through a unit edge inside each sub-cluster.
    A = sparse.csr_matrix([
        [0, 3, 0, 0], [3, 0, 2, 0],
        [0, 2, 0, 3], [0, 0, 3, 0],
    ])
    contracted = compute_path_similarity(A, np.ones(4), [0, 0, 1, 1], 2)
    literal = max_min_reference([(1, 0, 1), (2, 1, 2), (1, 2, 3)], 4)
    assert contracted[0, 1] == 2
    assert literal[0, 3] == 1


def test_dsu_union_members_sizes_and_path_compression():
    dsu = DisjointSetUnion(6)
    dsu.union(0, 1)
    dsu.union(2, 3)
    dsu.union(4, 5)
    dsu.union(2, 4)
    root = dsu.union(0, 2)
    assert root == 2  # Four-member component absorbs the two-member component.
    assert dsu.find(1) == root
    assert dsu.parent[1] == root
    assert dsu.size[root] == 6
    assert sorted(dsu.members[root]) == list(range(6))
    assert dsu.union(3, 5) == root
    assert all(not members for i, members in enumerate(dsu.members) if i != root)


@pytest.mark.parametrize("q,edges", [
    (1, []),
    (4, []),
    (5, [(0.7, 0, 1), (0.4, 2, 3)]),
    (4, [(0.5, 0, 1), (0.5, 1, 2), (0.5, 2, 3), (0.5, 0, 3)]),
    (3, [(0.2, 0, 1), (0.9, 1, 0), (0.6, 1, 2), (8, 1, 1)]),
    (3, [(0, 0, 1), (1.5, 1, 2)]),
])
def test_special_graphs_against_independent_reference(q, edges):
    actual = kruskal_path_similarity(edges, q)
    assert_allclose(actual, max_min_reference(edges, q))
    assert_array_equal(actual, actual.T)
    assert_array_equal(actual.diagonal(), np.zeros(q))
    assert (actual >= 0).all()


@pytest.mark.parametrize("seed", range(8))
def test_random_graphs_against_independent_reference(seed):
    rng = np.random.default_rng(seed)
    for q in range(2, 9):
        edges = [(float(rng.choice([0.1, 0.4, 0.8, 1.0, 1.8])), u, v)
                 for u in range(q) for v in range(u + 1, q)
                 if rng.random() < 0.35]
        rng.shuffle(edges)
        assert_allclose(kruskal_path_similarity(edges, q), max_min_reference(edges, q))


def test_zero_density_removes_intercluster_connectivity():
    A = sparse.csr_matrix([[0, 2], [2, 0]])
    assert build_intercluster_edges(A, [0, 1], [0, 1]) == []
    assert_array_equal(compute_path_similarity(A, [0, 1], [0, 1], 2), np.zeros((2, 2)))


@pytest.mark.parametrize("labels", [[0, 2, 2], [-1, 0, 1], [0.0, 1.0, 1.0],
                                   [0, 1], [True, False, True]])
def test_invalid_subcluster_labels(labels):
    with pytest.raises(ValueError, match="sub_labels"):
        build_intercluster_edges(sparse.csr_matrix((3, 3)), np.ones(3), labels)


def test_q_must_agree_with_observed_subclusters():
    with pytest.raises(ValueError, match="q must match"):
        compute_path_similarity(sparse.csr_matrix((3, 3)), np.ones(3), [0, 0, 1], 3)


@pytest.mark.parametrize("q,edges", [
    (0, []), (True, []), (2.0, []), (2, [(np.nan, 0, 1)]),
    (2, [(np.inf, 0, 1)]), (2, [(-1, 0, 1)]), (2, [(1, -1, 1)]),
    (2, [(1, 0, 2)]), (2, [(1, 0.0, 1)]), (2, [(1, 0)]),
    (2, [(True, 0, 1)]),
])
def test_invalid_kruskal_arguments(q, edges):
    with pytest.raises(ValueError):
        kruskal_path_similarity(edges, q)


def test_invalid_density_and_similarity_are_rejected():
    A = sparse.csr_matrix([[0, 1], [1, 0]])
    for rho in ([np.nan, 1], [-1, 1], [1]):
        with pytest.raises(ValueError, match="rho"):
            build_intercluster_edges(A, rho, [0, 1])
    with pytest.raises(ValueError, match="symmetric"):
        build_intercluster_edges(sparse.csr_matrix([[0, 1], [0, 0]]), [1, 1], [0, 1])
