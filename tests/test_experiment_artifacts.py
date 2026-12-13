"""Scientific reporting invariants: no missing-score imputation or stage mixing."""

import numpy as np
import pandas as pd

from src import experiment_artifacts as artifacts


def _record(**changes):
    record = {"dataset": "wdbc", "algorithm": "TANGO", "variant": "TANGO",
              "parameters": {"k": 86}, "status": "completed", "ARI": .8,
              "NMI": .7, "ACC": .9, "config_id": "test_fixture",
              "runtime_seconds": 1., "n_predicted_clusters": 2,
              "n_ground_truth_clusters": 2, "n_modes": 4}
    record.update(changes)
    return record


def test_stage_variant_scores_are_kept_together_and_numeric_k_breaks_ties():
    frame = artifacts._frame([
        _record(parameters={"k": 10}, NMI=.25, config_id="ten"),
        _record(parameters={"k": 2}, NMI=.15, config_id="two"),
        _record(variant="TANGO (typicality)", ARI=.9, NMI=.95, config_id="subclusters"),
    ])
    selected = artifacts._selected(frame, distinguish_variants=True)
    assert set(selected["config_id"]) == {"two", "subclusters"}
    assert selected.loc[selected["config_id"] == "two", "NMI"].item() == .15


def test_benchmark_grid_selection_and_missing_cells_survive_reporting(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "_matrix_figure", lambda *args, **kwargs: [])
    records = [
        _record(protocol_stage="reported", ARI=.99, config_id="A"),
        _record(protocol_stage="grid", ARI=.8, NMI=.7, config_id="B"),
        _record(algorithm="CPF", protocol_stage="grid", status="unavailable", ARI=None, NMI=None, ACC=None),
    ]
    artifacts._benchmark(artifacts._frame(records), tmp_path, "UNIT TEST FIXTURES")
    table = pd.read_csv(tmp_path / "table_02_reproduction.csv")
    assert len(table) == 16 * 11
    tango = table[(table["dataset"] == "wdbc") & (table["algorithm"] == "TANGO")].iloc[0]
    assert tango["ARI"] == .8
    assert tango["NMI"] == .7
    unavailable = table[(table["dataset"] == "wdbc") & (table["algorithm"] == "CPF")].iloc[0]
    assert unavailable["status"] == "unavailable"
    assert np.isnan(unavailable["ARI"])
    comparison = pd.read_csv(tmp_path / "paper_vs_reproduction.csv")
    matched = comparison[(comparison["dataset"] == "wdbc") & (comparison["algorithm"] == "TANGO")].iloc[0]
    assert np.isclose(matched["ARI_absolute_difference_pp"], 5.01)
    assert len(pd.read_csv(tmp_path / "reported_parameter_results.csv")) == 1
    assert len(pd.read_csv(tmp_path / "full_grid_search_results.csv")) == 2


def test_synthetic_outside_range_results_stay_supplementary(tmp_path, monkeypatch):
    def discard_figure(figure, *args, **kwargs):
        artifacts.plt.close(figure)
        return []

    monkeypatch.setattr(artifacts, "_save_figure", discard_figure)
    records = [
        _record(dataset="synthetic_1", algorithm="Quick Shift", variant="Quick Shift",
                n_predicted_clusters=8, ARI=.95, config_id="outside"),
        _record(dataset="synthetic_2", algorithm="Quick Shift", variant="Quick Shift",
                n_predicted_clusters=8, ARI=.99, config_id="outside_better"),
        _record(dataset="synthetic_2", algorithm="Quick Shift", variant="Quick Shift",
                n_predicted_clusters=3, ARI=.7, config_id="eligible"),
    ]
    artifacts._synthetic(artifacts._frame(records), tmp_path, "UNIT TEST FIXTURES")
    selected = pd.read_csv(tmp_path / "synthetic_selected_configurations.csv")
    first = selected[selected["dataset"] == "synthetic_1"]
    assert set(first["display_scope"]) == {"supplementary"}
    assert not first["selection_eligible"].any()
    second = selected[selected["dataset"] == "synthetic_2"]
    assert set(second["config_id"]) == {"eligible"}
    assert second["selection_eligible"].all()
    assert len(pd.read_csv(tmp_path / "synthetic_metrics.csv")) == 3


def test_paper_comparison_preserves_pending_invalid_and_failed_states(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "_matrix_figure", lambda *args, **kwargs: [])
    records = [
        _record(protocol_stage="grid", status="pending", ARI=None, NMI=None, ACC=None),
        _record(dataset="Leukemia", protocol_stage="grid", status="invalid",
                parameters={"k": 100}, ARI=None, NMI=None, ACC=None),
        _record(dataset="heartEW", protocol_stage="grid", status="failed",
                ARI=None, NMI=None, ACC=None),
    ]
    artifacts._benchmark(artifacts._frame(records), tmp_path, "UNIT TEST FIXTURES")
    comparison = pd.read_csv(tmp_path / "paper_vs_reproduction.csv")
    for dataset, expected in [("wdbc", "pending"), ("Leukemia", "invalid"), ("heartEW", "failed")]:
        row = comparison[(comparison["dataset"] == dataset) & (comparison["algorithm"] == "TANGO")].iloc[0]
        assert row["status"] == expected
        assert np.isnan(row["reproduced_ARI_percent"])


def test_ablation_analysis_identifies_each_variant(tmp_path):
    frame = artifacts._frame([
        _record(variant="TANGO-a", ARI=.3),
        _record(variant="TANGO-b", ARI=.5),
        _record(variant="TANGO-c", ARI=.4),
        _record(variant="TANGO", ARI=.8),
    ])
    report = artifacts._analysis("EXP04", frame, tmp_path, "UNIT TEST FIXTURES").read_text(encoding="utf-8")
    for variant in ["TANGO-a", "TANGO-b", "TANGO-c"]:
        assert f"wdbc / TANGO / {variant}: ARI=" in report


def test_notebook_bundle_rejects_a_valid_run_from_another_experiment(tmp_path, monkeypatch):
    import json
    from src import experiment_store

    (tmp_path / "manifest.json").write_text(json.dumps({"experiment": "EXP01"}), encoding="utf-8")
    monkeypatch.setattr(experiment_store, "validate_run", lambda *args, **kwargs: {"valid": True, "errors": []})
    matched = artifacts.load_artifact_bundle(tmp_path, expected_experiment="EXP01")
    assert matched["provenance"]["valid"]
    mismatched = artifacts.load_artifact_bundle(tmp_path, expected_experiment="EXP04")
    assert not mismatched["provenance"]["valid"]
    assert any("Experiment mismatch" in error for error in mismatched["provenance"]["errors"])
