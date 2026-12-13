"""Hand-calculated evaluation, nuisance masks and independent-replicate tests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.ablation_datasets import AblationDataset, dataset_digest, generate_dataset
from src.ablation_diagnostics import (analyze_result, distribution, pair_error_rates,
    paired_statistics, point_edge_table, subcluster_quality, summarize_records)


@pytest.mark.parametrize("family", ["gaussian", "surrounding", "bridge", "legitimate", "background", "moons"])
def test_generators_are_reproducible_and_masks_explicit(family):
    first = generate_dataset(family, seed=123, n_per_cluster=40, density_ratio=4)
    second = generate_dataset(family, seed=123, n_per_cluster=40, density_ratio=4)
    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_array_equal(first.y, second.y)
    np.testing.assert_array_equal(first.evaluation_mask, first.y >= 0)
    assert dataset_digest(first) == dataset_digest(second)
    assert first.metadata["dataset_sha256"] == dataset_digest(first)
    json.dumps(first.metadata, allow_nan=False)


def test_gaussian_ratio_is_peak_density_not_standard_deviation():
    data = generate_dataset("gaussian", 42, 40, density_ratio=16)
    assert data.metadata["sigma_low"] / data.metadata["sigma_high"] == 4
    assert data.metadata["theoretical_peak_density_ratio"] == 16
    assert data.metadata["distance_over_sum_sigmas"] == pytest.approx(2.5)
    assert data.metadata["nearest_centroid_population_error"] >= 0


def test_surrounding_ratio_uses_annulus_area_and_is_not_exact_reproduction():
    data = generate_dataset("surrounding", 1, 40, density_ratio=32)
    meta = data.metadata
    ratio = (meta["annulus_outer"] ** 2 - meta["annulus_inner"] ** 2) / (2 * meta["sigma_high"] ** 2)
    assert ratio == pytest.approx(32)
    assert "not exact" in meta["reference"]


def test_nuisance_ratio_preserves_identical_core_and_legitimate_is_evaluated():
    plain = generate_dataset("bridge", 4, 40)
    bridge = generate_dataset("bridge", 4, 40, bridge_ratio=.1, noise_ratio=.2)
    np.testing.assert_array_equal(plain.X, bridge.X[:80])
    assert np.sum(bridge.roles == "bridge") == 8
    assert np.sum(bridge.roles == "noise") == 16
    assert bridge.evaluation_mask.sum() == 80
    assert len(bridge.X) == 104
    legitimate = generate_dataset("legitimate", 4, 40)
    assert (legitimate.roles == "legitimate").any()
    assert legitimate.evaluation_mask.all()
    assert set(legitimate.y) == {0, 1}
    few = generate_dataset("legitimate", 4, 40, bridge_ratio=.05)
    many = generate_dataset("legitimate", 4, 40, bridge_ratio=.2)
    np.testing.assert_array_equal(few.X[few.roles == "core"], many.X[many.roles == "core"])
    assert np.sum(few.roles == "legitimate") == 4
    assert np.sum(many.roles == "legitimate") == 16


@pytest.mark.parametrize("kwargs", [{"n_per_cluster": 3}, {"density_ratio": .2},
                                    {"bridge_ratio": -1}, {"seed": -2}, {"seed": True}])
def test_invalid_generation_settings(kwargs):
    with pytest.raises(ValueError):
        generate_dataset("gaussian", **({"seed": 5} | kwargs))


def test_pair_error_rates_contingency_counts_and_label_permutations():
    rates = pair_error_rates([0, 0, 1, 1], [0, 1, 0, 1])
    assert rates == {"false_merge_rate": .5, "false_split_rate": 1., "TP": 0, "FP": 2, "FN": 2, "TN": 2}
    assert rates == pair_error_rates([8, 8, 9, 9], [10, 11, 10, 11])
    assert pair_error_rates([0, 1], [0, 1])["false_split_rate"] is None
    assert pair_error_rates([0, 0], [0, 0])["false_merge_rate"] is None


def test_subcluster_majority_upper_bound_and_mixed_coverage():
    quality = subcluster_quality([0, 0, 1, 1, -1], [0, 0, 0, 1, 2], [1, 1, 1, 1, 0])
    assert quality["ACC_upper"] == .75
    assert quality["purity"] == .75
    assert quality["mixed_subclusters"] == 1
    assert quality["mixed_point_fraction"] == .75
    assert quality["pure_subcluster_coverage"] == pytest.approx(1 / 3)
    assert quality["pure_point_coverage"] == .25
    assert quality["majority_labels"] == {0: 0, 1: 1}
    assert quality["pure_labels"] == {1: 1}
    assert quality["per_cluster"]["1"]["pairwise_recall"] == 0


def _handmade_data_result():
    # Last point is an unlabeled bridge; it affects the graph but not scores.
    data = AblationDataset(np.arange(10).reshape(5, 2), np.array([0, 0, 1, 1, -1]),
        np.array([1, 1, 1, 1, 0], dtype=bool), np.array(["core"] * 4 + ["bridge"]), {})
    result = SimpleNamespace(A=csr_matrix([[0, 2, 0, 0, 0], [2, 0, 1, 0, 1], [0, 1, 0, 2, 0],
        [0, 0, 2, 0, 0], [0, 1, 0, 0, 0]]), rho=np.array([.55, .6, .7, .8, .5]),
        leaders=np.array([1, 2, 3, -1, 1]), weights=np.array([.5, .1, .5, 0, .5]),
        typicality=np.array([.55, 1.125, .8125, 1.20625, .5]), parents=np.array([1, -1, 3, -1, 1]),
        modes=np.array([1, 3]), sub_labels=np.array([0, 0, 1, 1, 0]),
        pbsim=np.array([[0, .21], [.21, 0]]), labels=np.array([0, 0, 1, 1, 1]),
        aggregation_scale=2., density_weighted=True)
    return data, result


def test_masked_metrics_no_nuisance_leak_and_json_missing_values():
    data, result = _handmade_data_result()
    report = analyze_result(data, result)
    assert report["ARI"] == report["NMI"] == report["ACC"] == 1
    assert report["n_evaluated"] == 4
    assert report["false_merge_rate"] == report["false_split_rate"] == 0
    assert report["n_cross_cluster_dependencies"] == 1
    assert report["cross_dependency_break_rate"] == 1
    assert report["point_edges"]["cross_affinity_ratio"] == 1
    assert report["dependency"]["cross_margin"]["mean"] == pytest.approx(.3125)
    assert report["pbsim"]["pure"]["cross"]["mean"] == .21
    assert report["maximum_spanning_forest"]["n_components"] == 1
    assert report["maximum_spanning_forest"]["edges"][0]["C"] == pytest.approx(.21)
    json.dumps(report, allow_nan=False)
    result.labels = None
    report = analyze_result(data, result)
    assert report["ARI"] is report["NMI"] is report["ACC"] is None
    assert report["n_subclusters"] == 2
    assert report["subclusters"]["ACC_upper"] == 1


def test_point_edge_support_once_unit_edges_and_density_toggle():
    data, result = _handmade_data_result()
    rows = point_edge_table(data, result)
    assert len(rows) == 1
    assert rows[0]["i"] == 1 and rows[0]["j"] == 2
    assert rows[0]["C"] == pytest.approx(.21)
    result.density_weighted = False
    other = point_edge_table(data, result)
    assert other[0]["C"] == .5
    assert other[0]["density_product"] == rows[0]["density_product"]
    result.aggregation_scale = 1.
    assert point_edge_table(data, result)[0]["C"] == 1


def _records():
    rows = []
    for dataset_seed in (1, 2, 3):
        for algorithm_seed in (10, 11):
            for variant, score in (("TANGO-Rank", .8), ("TANGO-Similarity", .6), ("TANGO-Uniform", None)):
                rows.append(dict(setting_id="fixed", family="gaussian", dataset_seed=dataset_seed,
                    algorithm_seed=algorithm_seed, k=20, variant=variant,
                    status="completed" if score else "insufficient_subclusters",
                    ARI=score, NMI=score, ACC=score))
    return rows


def test_summaries_keep_failures_and_do_not_count_spectral_seeds_as_datasets():
    summary = {row["variant"]: row for row in summarize_records(_records())}
    assert summary["TANGO-Rank"]["ARI_n_datasets"] == 3
    assert summary["TANGO-Rank"]["n_valid_runs"] == 6
    assert summary["TANGO-Uniform"]["n_failed_runs"] == 6
    assert summary["TANGO-Uniform"]["success_rate"] == 0
    assert summary["TANGO-Uniform"]["ARI_mean"] is None
    assert summary["TANGO-Rank"]["ARI_ci95_low"] == pytest.approx(.8)
    assert summary["TANGO-Uniform"]["ARI_ci95_low"] is None


def test_paired_statistics_dataset_seed_ci_holm_and_failed_pairs():
    stats = paired_statistics(_records(), n_bootstrap=50)
    primary = next(row for row in stats if row["alternative"] == "TANGO-Similarity" and row["metric"] == "ARI")
    assert primary["n_paired_datasets"] == 3
    assert primary["n_paired_algorithm_runs"] == 6
    assert primary["mean_difference"] == pytest.approx(.2)
    assert primary["ci95_low"] == pytest.approx(.2)
    assert primary["paired_permutation_p"] == .25
    assert primary["holm_p"] >= primary["paired_permutation_p"]
    failed = next(row for row in stats if row["alternative"] == "TANGO-Uniform")
    assert failed["n_paired_datasets"] == 0
    assert failed["mean_difference"] is failed["ci95_low"] is failed["holm_p"] is None
    json.dumps(stats, allow_nan=False)


def test_pair_algorithm_seeds_before_dataset_average_and_insufficient_replication():
    rows = [dict(setting_id="s", dataset_seed=1, algorithm_seed=algorithm_seed, variant=variant,
             status=status, ARI=score, NMI=score, ACC=score)
        for algorithm_seed, variant, status, score in [
            (1, "TANGO-Density", "completed", 1.), (2, "TANGO-Density", "completed", .1),
            (1, "TANGO-NoDensity", "completed", .5), (2, "TANGO-NoDensity", "failed", None)]]
    primary = paired_statistics(rows, n_bootstrap=20)[0]
    assert primary["mean_difference"] == .5
    assert primary["n_paired_datasets"] == primary["n_paired_algorithm_runs"] == 1
    assert primary["ci95_low"] is primary["ci95_high"] is primary["paired_permutation_p"] is None
    assert primary["inference_status"] == "insufficient_replicates"


def test_undefined_distribution_and_no_evaluated_subclusters():
    assert distribution([])["mean"] is None
    quality = subcluster_quality([-1], [0], [False])
    assert quality["ACC_upper"] is None
    assert quality["pure_subcluster_coverage"] == 0
