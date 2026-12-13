"""Hungarian ACC, label permutations and known ARI/NMI cases."""

import numpy as np
import pytest

from src.metrics import clustering_accuracy, evaluate_clustering


def test_permuted_nonconsecutive_and_string_labels():
    actual = evaluate_clustering([0, 0, 1, 1, 2, 2], [80, 80, -4, -4, 19, 19])
    assert actual == {"ARI": 1., "NMI": 1., "ACC": 1.}
    assert clustering_accuracy(["a", "a", "b"], [9, 9, 2]) == 1
    assert all(isinstance(v, float) for v in actual.values())


def test_hungarian_rectangular_and_one_to_one():
    assert clustering_accuracy([0, 0, 1, 1], [10, 11, 12, 12]) == .75
    assert clustering_accuracy([0, 0, 1, 1], [5, 5, 5, 5]) == .5
    # Row-wise independent maxima would overcount this rectangular table.
    assert clustering_accuracy([0, 0, 1, 1, 2, 2], [1, 1, 1, 1, 2, 2]) == pytest.approx(4 / 6)


def test_orthogonal_partition_ari_negative_nmi_zero():
    actual = evaluate_clustering([0, 0, 1, 1], [0, 1, 0, 1])
    assert actual["ARI"] == pytest.approx(-.5)
    assert actual["NMI"] == pytest.approx(0)
    assert actual["ACC"] == .5


@pytest.mark.parametrize("a,b", [([], []), ([0], [0, 1]), ([[0]], [0]),
                                ([np.nan], [0]), ([0], [np.inf])])
def test_invalid_labels(a, b):
    with pytest.raises(ValueError):
        evaluate_clustering(a, b)
