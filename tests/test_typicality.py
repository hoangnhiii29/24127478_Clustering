"""Equation-based checks independent of fitted clustering outputs."""

import numpy as np
import pytest

from src.dependency import build_dependency_matrix
from src.typicality import compute_typicality, find_modes


def test_hand_chain_and_no_density_mutation():
    rho = np.array([.2, .4, .6, .9])
    original = rho.copy()
    leaders, weights = [1, 2, 3, -1], [.8, .7, .5, 0]
    typicality = compute_typicality(rho, leaders, weights)
    np.testing.assert_allclose(typicality, [.2, .56, .992, 1.396])
    np.testing.assert_array_equal(rho, original)
    assert typicality.max() > 1


def test_branching_multiple_roots_and_unsorted_input():
    rho = np.array([.9, .2, .4, .7, .3])
    leaders = [-1, 2, 0, -1, 2]
    weights = [0, .5, .8, 0, .6]
    typicality = compute_typicality(rho, leaders, weights)
    np.testing.assert_allclose(typicality, [1.444, .2, .68, .7, .3])
    B = build_dependency_matrix(leaders, weights)
    np.testing.assert_allclose(typicality, B.T @ typicality + rho)
    np.testing.assert_allclose(
        typicality, np.linalg.solve(np.eye(5) - B.toarray().T, rho)
    )


@pytest.mark.parametrize("seed", range(5))
def test_random_forest_linear_equation(seed):
    rng = np.random.default_rng(seed)
    n = 14
    rho = np.linspace(.05, 1, n)
    leaders = np.full(n, -1, dtype=int)
    weights = np.zeros(n)
    for i in range(n - 1):
        if rng.random() < .8:
            leaders[i] = rng.integers(i + 1, n)
            weights[i] = rng.uniform(.1, .99)
    permutation = rng.permutation(n)
    # Permute graph indices to ensure computation is not relying on index order.
    inverse = np.argsort(permutation)
    reordered = leaders[permutation]
    reordered = np.where(reordered >= 0, inverse[np.maximum(reordered, 0)], -1)
    actual = compute_typicality(rho[permutation], reordered, weights[permutation])
    B = build_dependency_matrix(reordered, weights[permutation])
    np.testing.assert_allclose(actual, B.T @ actual + rho[permutation])
    np.testing.assert_allclose(actual, np.linalg.solve(np.eye(n) - B.toarray().T, rho[permutation]))


def test_cut_equal_typicality_keep_and_root_assignment_no_recompute():
    rho = [.1, .2, .3, .4, .5]
    leaders = np.array([1, 2, 3, -1, -1])
    original = leaders.copy()
    # Inject explicit typicalities to isolate decision logic from propagation.
    T = np.array([.1, 3., 3., 2., .5])
    parents, roots, modes, labels = find_modes(rho, leaders, T)
    assert parents.tolist() == [1, -1, -1, -1, -1]
    assert roots.tolist() == [1, 1, 2, 3, 4]
    assert modes.tolist() == [1, 2, 3, 4]
    assert labels.tolist() == [0, 0, 1, 2, 3]
    np.testing.assert_array_equal(leaders, original)
    np.testing.assert_array_equal(T, [.1, 3., 3., 2., .5])
    kept = np.flatnonzero(parents >= 0)
    assert np.all(T[kept] < T[parents[kept]])


def test_propagated_cut_does_not_recompute_typicality():
    rho = [.2, .4, .6, .9]
    leaders = [1, 2, 3, -1]
    T = compute_typicality(rho, leaders, [.9, .1, .1, 0])
    parents, roots, modes, labels = find_modes(rho, leaders, T)
    assert parents.tolist() == [1, 2, 3, -1]
    assert modes.tolist() == [3]
    assert np.all(roots == 3)
    assert np.all(labels == 0)


@pytest.mark.parametrize("rho,leaders,weights", [([.2, .2], [1, -1], [.5, 0]),
                                                ([.3, .2], [1, -1], [.5, 0]),
                                                ([.2, .3], [1, 0], [.5, .5]),
                                                ([.2, .3], [1, -1], [.5, 1])])
def test_invalid_hierarchy(rho, leaders, weights):
    with pytest.raises(ValueError):
        compute_typicality(rho, leaders, weights)
