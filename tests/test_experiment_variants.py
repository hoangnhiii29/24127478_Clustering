"""Verify Appendix C.6 component removal and exact fixed-stage toy reuse."""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.datasets import make_moons
from sklearn.preprocessing import MinMaxScaler

from src.experiment_variants import (
    fit_variant, prepare_toy_stage, toy_threshold_clustering,
)
from src.model import TANGO
from src.resources import ResourceUnavailable, check_affinity_memory


@pytest.fixture
def observations():
    return MinMaxScaler().fit_transform(make_moons(n_samples=120, noise=.03,
                                                  random_state=42)[0])


def test_full_variant_uses_same_core(observations):
    labels, info = fit_variant(observations, k=12, n_clusters=2)
    model = TANGO(k=12, n_clusters=2).fit(observations)
    np.testing.assert_array_equal(labels, model.labels_)
    np.testing.assert_array_equal(info["parents"], model.parents_)
    np.testing.assert_allclose(info["typicality"], model.typicality_)


def test_variant_a_has_singletons_and_performs_no_mode_seeking(observations, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("TANGO-a must not seek modes or compute typicality")

    monkeypatch.setattr("src.experiment_variants.build_dependency", forbidden)
    monkeypatch.setattr("src.experiment_variants.compute_typicality", forbidden)
    labels, info = fit_variant(observations, k=12, n_clusters=2, variant="TANGO-a")
    np.testing.assert_array_equal(info["sub_labels"], np.arange(len(observations)))
    assert np.all(info["leaders"] == -1)
    assert info["typicality"].size == 0
    assert np.unique(labels).size == 2


def test_variant_b_has_uncut_forest_without_computing_typicality(observations, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("TANGO-b must not compute typicality")

    monkeypatch.setattr("src.experiment_variants.compute_typicality", forbidden)
    labels, info = fit_variant(observations, k=12, n_clusters=2, variant="TANGO-b")
    np.testing.assert_array_equal(info["parents"], info["leaders"])
    assert info["typicality"].size == 0
    for start in range(len(observations)):
        root = start
        while info["parents"][root] >= 0:
            root = info["parents"][root]
        assert info["modes"][info["sub_labels"][start]] == root
    assert np.unique(labels).size == 2


def test_variant_c_omits_path_and_spectral_aggregation(observations, monkeypatch):
    core = TANGO(k=12, n_clusters=2).fit(observations)

    def forbidden(*args, **kwargs):
        raise AssertionError("TANGO-c must not construct path or spectral affinities")

    monkeypatch.setattr("src.experiment_variants.build_intercluster_edges", forbidden)
    monkeypatch.setattr("src.experiment_variants.kruskal_path_similarity", forbidden)
    monkeypatch.setattr("src.experiment_variants.aggregate_subclusters", forbidden)
    labels, info = fit_variant(observations, k=12, n_clusters=1, variant="TANGO-c")
    np.testing.assert_array_equal(labels, core.sub_labels_)
    np.testing.assert_allclose(info["typicality"], core.typicality_)
    assert np.unique(labels).size == len(info["modes"])
    assert "spectral" not in info["stage_timings"]


def test_full_core_preflight_runs_before_dense_allocation(observations, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Dense PBSim allocation reached despite memory budget")

    monkeypatch.setattr("src.model.kruskal_path_similarity", forbidden)
    with pytest.raises(ResourceUnavailable, match="no approximation used"):
        TANGO(k=12, n_clusters=2, max_memory_gb=1e-12).fit(observations)


def test_variant_a_preflight_runs_before_dense_allocation(observations, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Dense PBSim allocation reached despite memory budget")

    monkeypatch.setattr("src.experiment_variants.kruskal_path_similarity", forbidden)
    with pytest.raises(ResourceUnavailable, match="no approximation used"):
        fit_variant(observations, k=12, n_clusters=2, variant="TANGO-a",
                    max_memory_gb=1e-12)


@pytest.mark.parametrize("budget", [0, -1, np.nan, np.inf, True, "2"])
def test_invalid_memory_budget_rejected(budget):
    with pytest.raises(ValueError, match="max_memory_gb"):
        check_affinity_memory(10, budget)


def test_memory_budget_uses_available_ram(monkeypatch):
    monkeypatch.setattr("src.resources.psutil.virtual_memory",
                        lambda: SimpleNamespace(available=100))
    with pytest.raises(ResourceUnavailable):
        check_affinity_memory(10, max_memory_gb=2)


@pytest.mark.parametrize("algorithm,parameters", [
    ("Quick Shift", {"similarity_quantile": .4}),
    ("DPC", {"similarity_quantile": .7, "density_threshold": .6}),
])
def test_toy_preparation_reuse_equals_independent_execution(observations, monkeypatch,
                                                          algorithm, parameters):
    expected, expected_info = toy_threshold_clustering(observations, 12, algorithm, parameters)
    prepared = prepare_toy_stage(observations, 12)
    parents_original = prepared["leaders"].copy()

    def forbidden(*args, **kwargs):
        raise AssertionError("Cached stage was recomputed")

    monkeypatch.setattr("src.experiment_variants.build_similarity", forbidden)
    actual, info = toy_threshold_clustering(observations, 12, algorithm, parameters,
                                           prepared=prepared)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(info["parents"], expected_info["parents"])
    np.testing.assert_array_equal(prepared["leaders"], parents_original)
    assert info["shared_stage_reused"] is True
    assert info["stage_timings"]["shared_preparation"] == prepared["preparation_runtime"]


def test_toy_preparation_rejects_incompatible_features_and_k(observations):
    prepared = prepare_toy_stage(observations, 12)
    for X, k in ((observations + .01, 12), (observations, 13)):
        with pytest.raises(ValueError, match="does not match X and k"):
            toy_threshold_clustering(X, k, "Quick Shift", {}, prepared=prepared)
