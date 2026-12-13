"""Independent point-graph and normalized-cut checks for the paper protocol.

These tests make the sufficient conditions for the Appendix A.2 contraction
explicit. They do not assert equivalence for weights above the unit intra-tree
similarity in Definition 5: that inconsistency is documented separately.
"""

import numpy as np
import pytest
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

from src.dependency import build_dependency, compute_density
from src.model import TANGOGraphWarning, aggregate_subclusters
from src.path_similarity import compute_path_similarity
from src.typicality import compute_typicality, find_modes


def point_graph_reference(A, rho, sub_labels, modes):
    """Evaluate literal Eq. 7 by max-min Floyd-Warshall on a tiny point graph."""
    A = np.asarray(A)
    labels = np.asarray(sub_labels)
    values = A * np.outer(rho, rho)
    intra = labels[:, None] == labels[None, :]
    values[intra & (A > 0)] = 1.0
    np.fill_diagonal(values, np.inf)
    for pivot in range(len(A)):
        values = np.maximum(values, np.minimum(values[:, pivot, None], values[pivot, None, :]))
    result = values[np.ix_(modes, modes)]
    np.fill_diagonal(result, 0)
    return result


@pytest.mark.parametrize("seed", range(6))
def test_contraction_matches_literal_paths_when_inter_weights_are_bounded(seed):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), [3, 2, 3, 2])
    modes = np.array([0, 3, 5, 8])
    n = len(labels)
    A = np.zeros((n, n))
    # Each component has an internal spanning tree, as the dependency forest
    # guarantees. Internal raw A can exceed one, while literal C is exactly 1.
    for cluster in range(4):
        points = np.flatnonzero(labels == cluster)
        for left, right in zip(points[:-1], points[1:]):
            A[left, right] = A[right, left] = rng.uniform(1.0, 4.0)
    for left in range(n):
        for right in range(left + 1, n):
            if labels[left] != labels[right] and rng.random() < 0.3:
                A[left, right] = A[right, left] = rng.uniform(0.05, 1.0)
    rho = rng.uniform(0.1, 1.0, n)
    actual = compute_path_similarity(sparse.csr_matrix(A), rho, labels, 4)
    np.testing.assert_allclose(actual, point_graph_reference(A, rho, labels, modes))


def test_isolated_point_is_a_zero_density_mode_without_artificial_edges():
    A = sparse.csr_matrix([[0, 2, 1, 0], [2, 0, 1, 0],
                           [1, 1, 0, 0], [0, 0, 0, 0]])
    rho = compute_density(A, 2)
    leaders, _, weights = build_dependency(A, rho)
    typicality = compute_typicality(rho, leaders, weights)
    parents, roots, modes, labels = find_modes(rho, leaders, typicality)
    assert rho[3] == typicality[3] == 0
    assert leaders[3] == parents[3] == -1
    assert roots[3] == 3 and modes[labels[3]] == 3
    pbsim = compute_path_similarity(A, rho, labels, len(modes))
    assert np.all(pbsim[labels[3]] == 0)


def test_spectral_normalized_cut_recovers_two_strong_blocks():
    affinity = np.full((8, 8), 0.001)
    affinity[:4, :4] = 0.9
    affinity[4:, 4:] = 0.6
    np.fill_diagonal(affinity, 0)
    original = affinity.copy()
    labels = aggregate_subclusters(affinity, 2, random_state=42)
    assert adjusted_rand_score(np.repeat([0, 1], 4), labels) == 1
    np.testing.assert_array_equal(affinity, original)


def test_zero_degree_affinity_emits_warning_and_preserves_graph():
    affinity = np.array([[0, 1, 0, 0], [1, 0, 0, 0],
                         [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float)
    original = affinity.copy()
    with pytest.warns(TANGOGraphWarning, match="connected components"):
        labels = aggregate_subclusters(affinity, 2, random_state=42)
    assert labels.shape == (4,) and np.unique(labels).size == 2
    np.testing.assert_array_equal(affinity, original)


def test_typicality_rejects_nonfinite_accumulation():
    with pytest.raises(ValueError, match="Typicality overflowed"):
        compute_typicality([1.0e308, 1.5e308, 1.7e308],
                           [1, 2, -1], [0.9, 0.9, 0.0])
