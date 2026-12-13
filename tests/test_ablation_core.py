"""Independent equations and graph references for controlled custom ablations."""

import inspect

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.ablation import Upstream, finish_aggregation, prepare_upstream, seek_modes
from src.dependency import build_dependency, build_dependency_matrix, dependency_weights
from src.model import TANGO, aggregate_subclusters
from src.path_similarity import (aggregation_scale, build_adjusted_similarity,
    build_intercluster_edges, kruskal_path_similarity)
from src.typicality import compute_typicality, find_modes


STRATEGIES = ("rank", "similarity", "uniform_matched", "uniform",
              "similarity_scale_matched")


def closure_reference(C):
    """Small-graph max-min Floyd closure independent of contracted Kruskal."""
    C = np.array(C, dtype=float, copy=True)
    np.fill_diagonal(C, np.inf)
    for pivot in range(len(C)):
        C = np.maximum(C, np.minimum(C[:, pivot, None], C[None, pivot, :]))
    np.fill_diagonal(C, 0.)
    return C


def handmade_upstream():
    A = csr_matrix([[0, 3, 2, 1], [3, 0, 4, 0],
                    [2, 4, 0, 5], [1, 0, 5, 0]])
    rho = np.array([.2, .4, .7, 1.])
    leaders, ranks, weights = build_dependency(A, rho)
    return Upstream(A, rho, leaders, ranks, weights,
                    np.empty((4, 0), dtype=int), np.empty((4, 0)), 1., {})


def test_all_weight_strategies_on_one_fixed_edge_set():
    prepared = handmade_upstream()
    original = (prepared.A.copy(), prepared.rho.copy(), prepared.leaders.copy(),
                prepared.ranks.copy())
    children = np.flatnonzero(prepared.leaders >= 0)
    rank = dependency_weights(prepared.A, prepared.leaders, prepared.ranks)
    for strategy in STRATEGIES:
        stage = seek_modes(prepared, strategy)
        assert_array_equal(stage.leaders, original[2])
        assert_array_equal(stage.rho, original[1])
        assert_array_equal(stage.ranks, original[3])
        assert (stage.A != original[0]).nnz == 0
        assert np.all(stage.weights[children] > 0)
        assert np.all(stage.weights[stage.leaders < 0] == 0)
        B = build_dependency_matrix(stage.leaders, stage.weights, allow_unit=True)
        assert_allclose(stage.typicality, B.T @ stage.typicality + stage.rho,
                        rtol=1e-13, atol=1e-13)
        assert np.all(B.diagonal() == 0)
        assert np.linalg.matrix_power(B.toarray(), len(stage.rho)).sum() == 0
    assert_allclose(rank[children], np.exp(-(
        prepared.ranks[children] / prepared.ranks[children].max()) ** 2))
    matched = dependency_weights(prepared.A, prepared.leaders, prepared.ranks,
                                  "uniform_matched")
    assert_allclose(matched[children], rank[children].mean())
    assert matched[children].mean() < 1
    similarity = dependency_weights(prepared.A, prepared.leaders, prepared.ranks,
                                     "similarity")
    assert_allclose(similarity[children], np.asarray(
        prepared.A[children, prepared.leaders[children]]).ravel() / 5.)


def test_similarity_uses_global_graph_maximum_instead_of_only_dependency_edges():
    A = csr_matrix([[0, 2, 10], [2, 0, 0], [10, 0, 0.]])
    # The maximum is a nondependency edge: only the supplied forest is weighted.
    result = dependency_weights(A, [1, -1, -1], [2, 0, 0], "similarity")
    assert_allclose(result, [.2, 0, 0])


def test_scale_matched_similarity_ties_use_rank_mean_and_are_label_free():
    A = csr_matrix([[0, 2, 0], [2, 0, 2], [0, 2, 0.]])
    leaders, ranks = [1, 2, -1], [1, 2, 0]
    result = dependency_weights(A, leaders, ranks, "similarity_scale_matched")
    expected = np.mean(np.exp(-(np.array([1, 2]) / 2) ** 2))
    assert_allclose(result, [expected, expected, 0])
    prepared = handmade_upstream()
    varied = dependency_weights(prepared.A, prepared.leaders, prepared.ranks,
                                 "similarity_scale_matched")
    rank = prepared.rank_weights[prepared.leaders >= 0]
    assert varied[prepared.leaders >= 0].min() == rank.min()
    assert varied[prepared.leaders >= 0].max() == rank.max()


def test_uniform_tree_has_no_cuts_and_only_original_roots():
    rho = np.array([.1, .2, .4, .8, .3])
    leaders = np.array([2, 2, 3, -1, -1])
    weights = np.array([1., 1., 1., 0, 0])
    T = compute_typicality(rho, leaders, weights, allow_unit=True)
    assert_allclose(T, [.1, .2, .7, 1.5, .3])
    children = np.flatnonzero(leaders >= 0)
    assert np.all(T[leaders[children]] > T[children])
    parents, roots, modes, labels = find_modes(rho, leaders, T)
    assert_array_equal(parents, leaders)
    assert_array_equal(modes, [3, 4])
    assert_array_equal(roots, [3, 3, 3, 3, 4])
    assert_array_equal(labels, [0, 0, 0, 0, 1])
    # Unit weights remain opt-in, preserving the original validation contract.
    with pytest.raises(ValueError, match="weights"):
        compute_typicality(rho, leaders, weights)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_empty_forest_has_zero_weights_without_denominator(strategy):
    A = csr_matrix((3, 3))
    leaders, ranks, _ = build_dependency(A, np.ones(3))
    assert_array_equal(dependency_weights(A, leaders, ranks, strategy), np.zeros(3))
    assert_array_equal(compute_typicality(np.ones(3), leaders, np.zeros(3)), np.ones(3))


def test_insufficient_subclusters_preserves_diagnostics_without_final_labels():
    stage = seek_modes(handmade_upstream(), "uniform")
    assert len(stage.modes) == 1
    result = finish_aggregation(stage, 2)
    assert result.status == "insufficient_subclusters"
    assert result.labels is None and result.mode_labels is None
    assert "aggregation cannot split" in result.error
    assert_array_equal(result.typicality, stage.typicality)
    assert_array_equal(result.sub_labels, stage.sub_labels)
    assert result.pbsim.shape == (1, 1)
    assert stage.status == "mode_seeking_complete"


def test_normalized_contraction_matches_literal_definition5_point_paths():
    A = csr_matrix([[0, 9, 0, 0, 0, 0], [9, 0, 8, 0, 3, 0],
        [0, 8, 0, 9, 0, 0], [0, 0, 9, 0, 7, 0],
        [0, 3, 0, 7, 0, 9], [0, 0, 0, 0, 9, 0.]])
    labels, modes = np.array([0, 0, 1, 1, 2, 2]), [0, 3, 5]
    rho = np.array([.3, .5, .6, .7, .8, 1.])
    for density in (False, True):
        C = build_adjusted_similarity(A, rho, labels,
             density_weighted=density, normalization="global_max")
        assert C.max() == 1.
        assert C[0, 1] == C[2, 3] == C[4, 5] == 1.
        assert C[0, 2] == 0  # An absent graph edge is never invented.
        literal = closure_reference(C.toarray())[np.ix_(modes, modes)]
        edges = build_intercluster_edges(A, rho, labels,
             density_weighted=density, normalization="global_max")
        contracted = kruskal_path_similarity(edges, 3)
        assert_allclose(contracted, literal, rtol=1e-13, atol=1e-13)
        assert_allclose(contracted, contracted.T)
    assert aggregation_scale(A, "global_max") == 9.
    assert aggregation_scale(A, "none") == 1.


def test_unit_intercluster_edge_is_retained_in_both_formulations():
    A = csr_matrix([[0., 4, 0], [4, 0, 1], [0, 1, 0]])
    expected = [(1., 0, 1), (.25, 1, 2)]
    for density in (False, True):
        edges = build_intercluster_edges(A, np.ones(3), [0, 1, 2],
             density_weighted=density, normalization="global_max")
        assert edges == expected


def test_exp05b_shares_exact_upstream_without_recomputation_or_mutation():
    X, _ = make_moons(n_samples=90, noise=.07, random_state=88)
    stage = seek_modes(prepare_upstream(X, 10))
    before = {key: getattr(stage, key).copy() for key in
              ("rho", "leaders", "ranks", "weights", "typicality", "parents",
               "roots", "modes", "sub_labels")}
    with threadpool_limits(limits=1):
        density = finish_aggregation(stage, 2, density_weighted=True)
        plain = finish_aggregation(stage, 2, density_weighted=False)
    for key, values in before.items():
        assert_array_equal(getattr(density, key), values)
        assert_array_equal(getattr(plain, key), values)
        assert getattr(density, key) is getattr(plain, key)
    assert density.A is plain.A is stage.A
    assert density.aggregation_scale == plain.aggregation_scale
    assert {(u, v) for _, u, v in density.edges} == {(u, v) for _, u, v in plain.edges}
    for weighted, unweighted in zip(density.edges, plain.edges):
        assert weighted[0] <= unweighted[0]
    assert stage.pbsim is None and stage.labels is None


def test_common_scaling_preserves_max_min_affinity_and_normalized_cut():
    edges = [(9., 0, 1), (8., 1, 2), (2., 2, 3), (1., 0, 3),
             (7., 3, 4), (6., 4, 5)]
    raw = kruskal_path_similarity(edges, 6)
    scaled = kruskal_path_similarity([(w / 11., u, v) for w, u, v in edges], 6)
    assert_allclose(scaled, raw / 11.)
    with threadpool_limits(limits=1):
        raw_labels = aggregate_subclusters(raw, 2, 42)
        scaled_labels = aggregate_subclusters(scaled, 2, 42)
    assert adjusted_rand_score(raw_labels, scaled_labels) == 1.
    def normalized_cut(W, labels):
        return sum(W[np.ix_(labels == lab, labels != lab)].sum()
                   / W[labels == lab].sum() for lab in np.unique(labels))
    assert_allclose(normalized_cut(raw, raw_labels),
                    normalized_cut(scaled, scaled_labels))


def test_original_default_estimator_equals_explicit_baseline_and_shared_helpers():
    X, _ = make_blobs(n_samples=90, centers=2, random_state=144)
    with threadpool_limits(limits=1):
        default = TANGO(k=10).fit(X)
        explicit = TANGO(k=10, dependency_weighting="rank",
             density_weighted_path_similarity=True, aggregation_normalization="none").fit(X)
        staged = finish_aggregation(seek_modes(prepare_upstream(X, 10)), 2,
             aggregation_normalization="none")
    for key in ("rho", "leaders", "ranks", "weights", "typicality", "modes", "pbsim"):
        assert_allclose(getattr(default, key + "_"), getattr(explicit, key + "_"))
        assert_allclose(getattr(default, key + "_"), getattr(staged, key))
    assert adjusted_rand_score(default.labels_, staged.labels) == 1.


def test_partial_duplicates_and_all_duplicate_undefined_case():
    X = np.array([[0., 0], [0, 0], [1, 0], [2, 0], [2, 0], [3, 0]])
    left, right = prepare_upstream(X, 3), prepare_upstream(X, 3)
    assert_array_equal(left.leaders, right.leaders)
    assert_allclose(left.A.toarray(), right.A.toarray())
    with pytest.raises(ValueError, match="d_max is zero"):
        prepare_upstream(np.zeros((6, 2)), 3)


def test_no_ground_truth_or_evaluation_mask_in_algorithm_signatures():
    for function in (prepare_upstream, seek_modes, finish_aggregation,
                     dependency_weights, compute_typicality):
        assert not {"y", "y_true", "evaluation_mask", "labels"}.intersection(
            inspect.signature(function).parameters)


def test_unknown_strategies_and_normalizations_fail_explicitly():
    prepared = handmade_upstream()
    with pytest.raises(ValueError, match="Unknown dependency"):
        seek_modes(prepared, "made_up")
    result = finish_aggregation(seek_modes(prepared), 2,
                                 aggregation_normalization="made_up")
    assert result.status == "failed" and result.labels is None
    assert result.error_type == "ValueError"
