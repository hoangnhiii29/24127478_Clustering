"""Scientific boundary tests for the separate EXP07 comparison workflow."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.datasets import DatasetMismatch, DatasetUnavailable, REPORTED_K
from src.exp07_data import array_fingerprint, load_comparison_dataset, paper_results
from src.exp07_analysis import (build_comparison_tables, clustering_agreement,
                               relative_deviation)


# Independently transcribed from the supplied original PDF's Table 2, p.14.
TABLE2_PERCENT = [
    (85.01, 77.35, 96.13), (39.40, 30.70, 81.48), (64.21, 71.87, 73.19),
    (65.37, 71.89, 81.42), (63.49, 71.11, 79.35), (42.85, 32.41, 73.55),
    (72.23, 84.65, 80.00), (39.77, 41.49, 73.12), (69.54, 59.80, 91.72),
    (66.33, 72.41, 78.65), (49.15, 41.39, 85.47), (96.53, 93.59, 99.13),
    (59.57, 77.91, 60.44), (83.72, 73.99, 95.83), (83.40, 83.95, 92.01),
    (82.88, 91.87, 85.22),
]


def test_table2_all_tango_scores_and_primary_k():
    reference = paper_results()
    np.testing.assert_allclose(reference[["ARI", "NMI", "ACC"]], np.array(TABLE2_PERCENT) / 100,
                               atol=1e-14, rtol=0)
    assert dict(zip(reference.dataset, reference.k)) == REPORTED_K
    banknote = reference.loc[reference.dataset == "banknote"].iloc[0]
    assert banknote.ARI == pytest.approx(.9653)  # Figure 5 instead prints .9624.
    assert reference.loc[reference.dataset == "MNIST (AE)", "n_features"].item() == 64
    assert reference.loc[reference.dataset == "Umist (AE)", "n_samples"].item() == 575


def test_fingerprint_binds_dtype_labels_and_sample_order():
    X = np.array([[.2, .5], [.4, .9], [.6, .7]], dtype=np.float64)
    y = np.array([1., 1., 2.])
    key = array_fingerprint(X, y)
    assert key == array_fingerprint(np.asfortranarray(X), y.copy())
    assert key != array_fingerprint(X.astype(np.float32), y)
    assert key != array_fingerprint(X[::-1], y[::-1])
    assert key != array_fingerprint(X, np.array([2., 1., 1.]))
    with pytest.raises(ValueError):
        array_fingerprint(X, y[:-1])


def test_missing_and_modified_official_asset_are_explicit(tmp_path):
    with pytest.raises(DatasetUnavailable):
        load_comparison_dataset("heartEW", tmp_path)
    path = tmp_path / "Datasets/Real-world/heartEW.txt"
    path.parent.mkdir(parents=True)
    np.savetxt(path, np.zeros((270, 14)))
    with pytest.raises(DatasetMismatch, match="pinned author data"):
        load_comparison_dataset("heartEW", tmp_path)
    with pytest.raises(ValueError, match="official asset only"):
        load_comparison_dataset("heartEW", tmp_path, source="project", protocol="native")


def test_relative_deviation_units_negative_ari_and_zero_reference():
    result = relative_deviation(.5, .4)
    assert result["absolute_difference"] == pytest.approx(.1)
    assert result["percentage_point_difference"] == pytest.approx(10)
    assert result["relative_deviation_percent"] == pytest.approx(20)
    assert relative_deviation(-.5, -.4)["relative_deviation_percent"] == pytest.approx(20)
    for ref in (0, 1e-15):
        result = relative_deviation(ref, .4)
        assert result["relative_status"] == "undefined_near_zero_reference"
        assert math.isnan(result["relative_deviation_percent"])
        assert result["absolute_difference"] == pytest.approx(.4)
    assert relative_deviation(None, .4)["relative_status"] == "unavailable"


def test_agreement_is_permutation_invariant_and_rejects_unaligned_samples():
    first, permuted = [0, 0, 1, 1], [9, 9, 5, 5]
    result = clustering_agreement(first, permuted, official_fingerprint="same", our_fingerprint="same")
    assert result["agreement_ari"] == 1
    assert result["agreement_nmi"] == 1
    result = clustering_agreement(first, [0, 1, 0, 1], official_fingerprint="same", our_fingerprint="same")
    assert result["agreement_ari"] == pytest.approx(-.5)
    with pytest.raises(ValueError, match="fingerprints"):
        clustering_agreement(first, permuted, official_fingerprint="first", our_fingerprint="second")
    with pytest.raises(ValueError, match="sample IDs"):
        clustering_agreement(first, permuted, official_fingerprint="same", our_fingerprint="same",
                             official_sample_ids=np.arange(4), our_sample_ids=np.arange(4)[::-1])


def _example_records(output):
    predictions = output / "predictions"
    predictions.mkdir()
    rows = []
    for impl, labels, runtime in (("official", [0, 0, 1, 1], 4.), ("ours", [9, 9, 5, 5], 2.)):
        np.save(predictions / (impl + ".npy"), np.array(labels))
        rows.append({"dataset": "example", "protocol": "controlled", "implementation": impl,
                     "seed": 42, "repeat": 0, "k": 2, "n_clusters": 2,
                     "dataset_fingerprint": "identical-ordered-array", "status": "completed",
                     "ARI": .4, "NMI": .5, "ACC": .8, "runtime_seconds": runtime,
                     "prediction_path": "predictions/" + impl + ".npy", "environment_id": "same-hardware",
                     "measurement_boundary": "clustering_api", "thread_configuration": {"native": 1},
                     "runtime_eligible": False, "provenance": "fresh_run"})
    paper = pd.DataFrame([{"dataset": "example", "k": 2, "n_clusters": 2,
                           "ARI": .5, "NMI": .5, "ACC": .9}])
    return rows, paper


def test_export_keeps_failures_agreement_and_withholds_incomparable_speedup(tmp_path):
    rows, paper = _example_records(tmp_path)
    rows += [{**rows[0], "seed": 43, "status": "failed", "ARI": None, "NMI": None,
              "ACC": None, "runtime_seconds": None, "error": "observable failure"}]
    tables = build_comparison_tables(rows, paper, tmp_path)
    assert len(tables["official_results"]) == 2
    assert tables["comparison_results"].iloc[0].official_status == "partial"
    assert tables["clustering_agreement"].iloc[0].agreement_ari == 1
    timing = tables["runtime_comparison"].iloc[0]
    assert timing.official_seconds_median == 4
    assert timing.ours_seconds_median == 2
    assert not timing.speedup_eligible
    assert math.isnan(timing.runtime_ratio)
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 8
    assert len(list((tmp_path / "figures").glob("*.png"))) == 8
    assert (tmp_path / "result_provenance.csv").is_file()
    assert (tmp_path / "relative_deviation.csv").is_file()


def test_ratio_requires_verified_boundary_and_hardware_and_threads(tmp_path, monkeypatch):
    import src.exp07_analysis as analysis
    monkeypatch.setattr(analysis, "generate_figures", lambda *args: [])
    rows, paper = _example_records(tmp_path)
    for row in rows:
        row["runtime_eligible"] = True
    tables = build_comparison_tables(rows, paper, tmp_path)
    assert tables["runtime_comparison"].iloc[0].runtime_ratio == 2
    rows[0]["thread_configuration"] = {"native": 1, "processes": 15}
    tables = build_comparison_tables(rows, paper, tmp_path)
    assert math.isnan(tables["runtime_comparison"].iloc[0].runtime_ratio)


def test_mismatched_fingerprint_withholds_agreement_and_between_implementation_deviation(tmp_path, monkeypatch):
    import src.exp07_analysis as analysis
    monkeypatch.setattr(analysis, "generate_figures", lambda *args: [])
    rows, paper = _example_records(tmp_path)
    rows[1]["dataset_fingerprint"] = "different-array"
    tables = build_comparison_tables(rows, paper, tmp_path)
    assert tables["clustering_agreement"].iloc[0].status == "unavailable"
    between = tables["relative_deviation"].query("comparison == 'official_vs_ours'")
    assert between.relative_deviation_percent.isna().all()
    assert (between.relative_status == "incompatible_inputs_or_configuration").all()


def test_native_protocol_has_no_invented_our_results(tmp_path, monkeypatch):
    import src.exp07_analysis as analysis
    monkeypatch.setattr(analysis, "generate_figures", lambda *args: [])
    rows, paper = _example_records(tmp_path)
    rows = [{**rows[0], "protocol": "native"}]
    tables = build_comparison_tables(rows, paper, tmp_path)
    assert tables["our_results"].empty
    assert (tables["comparison_results"].ours_status == "not_selected").all()
    assert (tables["clustering_agreement"].status == "unavailable").all()
    assert tables["runtime_comparison"].runtime_ratio.isna().all()


def test_partial_seed_failure_withholds_between_implementation_means(tmp_path, monkeypatch):
    import src.exp07_analysis as analysis
    monkeypatch.setattr(analysis, "generate_figures", lambda *args: [])
    rows, paper = _example_records(tmp_path)
    rows += [{**rows[0], "seed": 43, "ARI": .8, "NMI": .9, "ACC": 1.},
             {**rows[1], "seed": 43, "status": "failed", "ARI": None, "NMI": None,
              "ACC": None, "runtime_seconds": None, "error_message": "observable failure"}]
    tables = build_comparison_tables(rows, paper, tmp_path)
    ari = tables["comparison_results"].query("metric == 'ARI'").iloc[0]
    assert ari.official_mean == pytest.approx(.6)
    assert ari.ours_mean == .4
    assert ari.official_n == 2 and ari.ours_n == 1
    assert ari.ours_status == "partial"
    assert not ari.cohort_compatible
    assert "successful seed/repeat cohorts differ" in ari.cohort_incompatibility_reason
    between = tables["relative_deviation"].query("comparison == 'official_vs_ours'")
    assert between.absolute_difference.isna().all()
    assert between.relative_deviation_percent.isna().all()
    assert (between.relative_status == "incompatible_inputs_or_configuration").all()
    paper_official = tables["relative_deviation"].query("comparison == 'paper_vs_official' and metric == 'ARI'").iloc[0]
    assert paper_official.absolute_difference == pytest.approx(.1)
    # Keep the matched seed's partition evidence, the failed raw attempt and
    # both conditional means without inferring consistency of unmatched means.
    assert len(tables["official_results"]) == 2 and len(tables["our_results"]) == 2
    assert tables["our_results"].iloc[1].error_message == "observable failure"
    assert tables["clustering_agreement"].iloc[0].agreement_ari == 1
    diagnostic = tables["diagnostic_summary"].iloc[0]
    assert diagnostic.interpretation == "insufficient paired observations; discrepancy unresolved"
    assert "cohorts differ" in diagnostic.cohort_incompatibility_reason
