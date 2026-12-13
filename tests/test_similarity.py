"""Definition 1 checks against hand values and an independent dense oracle."""

import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr

from src.similarity import build_similarity, find_knn


def test_knn_self_duplicates_and_boundary_ties():
    X = np.array([[0.], [0.], [0.], [1.], [-1.]])
    indices, distances = find_knn(X, 3)
    assert all(i not in row for i, row in enumerate(indices))
    assert indices[0].tolist() == [1, 2, 3]
    assert distances[0].tolist() == [0, 0, 1]
    all_duplicates, _ = find_knn(np.zeros((6, 2)), 2)
    assert all_duplicates[5].tolist() == [0, 1]


def test_weighted_similarity_hand_example_global_max_and_or():
    # 0 -> 2 is one-way KNN. Shared neighbor is 1; dmax=2, not diameter=3.
    result = build_similarity(np.arange(4.)[:, None], 2, return_details=True)
    A = result.A
    assert result.d_max == 2
    assert result.indices[0].tolist() == [1, 2]
    assert result.indices[2].tolist() == [1, 3]
    assert A[0, 2] == pytest.approx(np.exp(-0.25))
    assert A[0, 3] == 0
    assert A[1, 2] == 0  # Adjacent points can have empty SNN.
    assert A[0, 1] == pytest.approx(np.exp(-0.5625))
    assert isspmatrix_csr(A)
    np.testing.assert_array_equal(A.toarray(), A.T.toarray())
    assert np.all(A.diagonal() == 0)
    assert np.all(A.data >= 0)


def test_similarity_matches_dense_definition_and_not_clipped():
    X = np.array([[0.], [.1], [.3], [.6], [1.]])
    indices, distances = find_knn(X, 4)
    expected = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            if i != j and (i in indices[j] or j in indices[i]):
                for p in set(indices[i]).intersection(indices[j]):
                    expected[i, j] += np.exp(-(
                        (np.linalg.norm(X[i] - X[p]) + np.linalg.norm(X[j] - X[p]))
                        / (2 * distances.max())) ** 2)
    A = build_similarity(X, 4)
    np.testing.assert_allclose(A.toarray(), expected)
    assert A.max() > 1


@pytest.mark.parametrize("k", [0, -1, 4, 1.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="k"):
        find_knn(np.arange(4.)[:, None], k)


@pytest.mark.parametrize("X", [[], [1, 2], [[np.nan]], [[np.inf]],
                              [["a"]], [[1j]], np.empty((3, 0))])
def test_invalid_data(X):
    with pytest.raises(ValueError, match="X"):
        build_similarity(X, 2)


def test_zero_max_distance_is_explicit_and_k_one_has_empty_similarity():
    with pytest.raises(ValueError, match="d_max"):
        build_similarity(np.zeros((4, 2)), 2)
    assert build_similarity(np.arange(4.)[:, None], 1).nnz == 0


def test_finite_features_with_unrepresentable_distances_raise_clear_error():
    with pytest.raises(ValueError, match="distances overflowed"):
        find_knn(np.array([[0.], [1e308], [-1e308]]), 2)
