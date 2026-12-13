"""End-to-end and spectral aggregation contract tests."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import MinMaxScaler

from src.dependency import build_dependency_matrix
from src.model import TANGO, TANGOGraphWarning, aggregate_subclusters


def test_full_pipeline_shapes_invariants_reproducibility_and_input_unchanged():
    X, _ = make_moons(n_samples=180, noise=.05, random_state=42)
    X = MinMaxScaler().fit_transform(X)
    original = X.copy()
    model = TANGO(k=15, n_clusters=2)
    assert model.fit(X) is model
    predicted = TANGO(k=15, n_clusters=2).fit_predict(X)
    assert adjusted_rand_score(model.labels_, predicted) == 1
    np.testing.assert_array_equal(X, original)
    n, q = len(X), model.n_modes_
    assert model.A_.shape == (n, n)
    for name in ["rho_", "leaders_", "ranks_", "weights_", "typicality_",
                 "parents_", "roots_", "sub_labels_", "labels_"]:
        assert getattr(model, name).shape == (n,)
    assert model.pbsim_.shape == (q, q)
    assert model.modes_.shape == model.mode_labels_.shape == (q,)
    assert model.knn_indices_.shape == model.knn_distances_.shape == (n, 15)
    assert len(np.unique(model.labels_)) == 2
    assert model.n_features_in_ == 2 and model.n_samples_ == n
    np.testing.assert_array_equal(model.labels_, model.mode_labels_[model.sub_labels_])
    np.testing.assert_array_equal(model.roots_, model.modes_[model.sub_labels_])
    B = build_dependency_matrix(model.leaders_, model.weights_)
    np.testing.assert_allclose(model.typicality_, B.T @ model.typicality_ + model.rho_)
    assert all(seconds >= 0 for seconds in model.stage_timings_.values())


def test_single_cluster_and_too_few_modes_end_to_end():
    X, _ = make_blobs(n_samples=60, centers=1, random_state=42)
    assert np.all(TANGO(k=10, n_clusters=1).fit_predict(X) == 0)
    # Every mode is a subset of the 60 samples; requiring 60 final clusters
    # cannot split the nontrivial mode-centered sub-clusters generated here.
    with pytest.raises(ValueError, match="aggregation cannot split"):
        TANGO(k=10, n_clusters=60).fit(X)


def test_aggregation_q_equals_target_and_single_cluster():
    A = np.array([[0., .8, .6], [.8, 0, .6], [.6, .6, 0]])
    np.testing.assert_array_equal(aggregate_subclusters(A, 3), [0, 1, 2])
    np.testing.assert_array_equal(aggregate_subclusters(A, 1), [0, 0, 0])
    with pytest.raises(ValueError, match="Only 3 modes"):
        aggregate_subclusters(A, 4)


def test_zero_affinity_explicit_error_and_disconnected_warning():
    with pytest.raises(ValueError, match="zero affinities"):
        aggregate_subclusters(np.zeros((4, 4)), 2)
    A = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0.]])
    with pytest.warns(TANGOGraphWarning, match="connected components"):
        labels = aggregate_subclusters(A, 2)
    assert len(np.unique(labels)) == 2


def test_complex_affinity_is_rejected_before_numeric_conversion():
    A = np.array([[0, 1 + 2j], [1 - 2j, 0]])
    with pytest.raises(ValueError, match="real affinities"):
        aggregate_subclusters(A, 2)


@pytest.mark.parametrize("kwargs", [{"k": 1}, {"k": True}, {"k": 8},
                                   {"n_clusters": 0}, {"n_clusters": 9},
                                   {"n_clusters": 2.5}])
def test_invalid_parameters(kwargs):
    options = {"k": 2, "n_clusters": 2, **kwargs}
    with pytest.raises(ValueError):
        TANGO(**options).fit(np.arange(16.).reshape(8, 2))


@pytest.mark.parametrize("X", [[], [1, 2], [[np.nan, 1]], np.empty((3, 0)), [["1"], ["2"]]])
def test_invalid_features(X):
    with pytest.raises(ValueError):
        TANGO(k=2).fit(X)
