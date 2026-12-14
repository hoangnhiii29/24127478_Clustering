"""Scientific result presentation preserves real states and locked selections."""

import json

import numpy as np
import pandas as pd
import pytest

from src.experiment_store import digest_file
from src.exp06.artifacts import (_class_diagnostics, _prediction, _repeated, _selected,
                                  generate_artifacts)


def _record(identifier, algorithm="TANGO", seed=42, stage="search", **changes):
    record = {"config_id": identifier, "dataset": "wine", "algorithm": algorithm,
              "parameters": {"k": 2}, "seed": seed, "stage": stage,
              "status": "completed", "environment_id": "cpu-a", "runtime_seconds": 1.5,
              "internal": {"Silhouette": .2, "selection_eligible": True, "coverage": 1.},
              "metrics": {"ARI": -.1, "NMI": .4, "ACC": .5},
              "diagnostics": {}, "stage_timings": {}, "output_hashes": {}}
    record.update(changes)
    return record


def test_locked_selection_keeps_metrics_from_the_same_configuration():
    rows = [_record("chosen"), _record("other", metrics={"ARI": .9, "NMI": .1, "ACC": .8})]
    chosen = _selected({"B": {"wine/TANGO": "chosen"}}, rows, "B").iloc[0]
    assert chosen["config_id"] == "chosen"
    assert chosen["ARI"] == -.1
    assert chosen["NMI"] == .4
    assert chosen["ACC"] == .5


def test_repeat_summary_reuses_stage_one_and_records_pending_seeds():
    selected = _record("selected")
    repeated = _record("repeat", seed=123, stage="repeat",
                       metrics={"ARI": .3, "NMI": .6, "ACC": .7})
    manifest = {"mode": "full", "config": {"repeat_seeds": [42, 123, 2025, 2026, 3407]}}
    frame = _repeated([selected, repeated], {"A": {"wine/TANGO": "selected"}}, manifest)
    row = frame.iloc[0]
    assert row["planned_seed_count"] == 5
    assert row["completed_seed_count"] == 2
    assert row["pending_seed_count"] == 3
    assert row["seeds"] == [42, 123]
    assert row["ARI_mean"] == pytest.approx(.1)
    assert row["ARI_std"] == pytest.approx(np.std([-.1, .3], ddof=1))
    assert row["completion_status"] == "partial"


def test_deterministic_and_smoke_outputs_do_not_invent_repeat_variation():
    record = _record("deterministic", algorithm="Agglomerative")
    selection = {"A": {"wine/Agglomerative": "deterministic"}}
    config = {"repeat_seeds": [42, 123, 2025, 2026, 3407]}
    full = _repeated([record], selection, {"mode": "full", "config": config}).iloc[0]
    assert full["planned_seed_count"] == 1
    assert full["successful"] == 1
    assert full["ARI_std"] is None
    assert full["completion_status"] == "complete"
    assert _repeated([record], selection, {"mode": "smoke", "config": config}).empty


def test_prediction_hash_is_checked_before_rendering(tmp_path):
    path = tmp_path / "predictions" / "example.npz"
    path.parent.mkdir()
    np.savez_compressed(path, labels=np.array([0, 1]))
    record = _record("example", output_hashes={"predictions/example.npz": digest_file(path)})
    assert _prediction(tmp_path, record)["labels"].tolist() == [0, 1]
    np.savez_compressed(path, labels=np.array([1, 1]))
    with pytest.raises(ValueError, match="Invalid prediction artifact"):
        _prediction(tmp_path, record)


def test_posthoc_class_analysis_separates_mixing_fragmentation_and_acc_ceiling():
    y = np.array([0, 0, 1, 1])
    labels = np.array([3, 3, 3, 5])
    subclusters = np.array([0, 1, 1, 2])
    classes, mixing, contingency, quality = _class_diagnostics(y, labels, subclusters)
    assert classes[0]["hungarian_matched_correct"] == 2
    assert classes[1]["hungarian_matched_correct"] == 1
    assert classes[0]["n_final_nonnoise_clusters_containing_class"] == 1
    assert classes[1]["n_final_nonnoise_clusters_containing_class"] == 2
    assert classes[0]["n_subclusters_containing_class"] == 2
    assert sum(row["n_samples"] for row in contingency) == 4
    assert mixing[0]["co_cluster_cross_class_pairs"] == 2
    assert mixing[0]["co_cluster_cross_class_pair_rate"] == .5
    assert quality["n_mixed_subclusters"] == 1
    assert quality["mixed_subcluster_point_fraction"] == .5
    assert quality["subcluster_majority_accuracy_upper_bound"] == .75


def test_posthoc_noise_is_not_counted_as_a_recovered_class_cluster():
    classes, mixing, _, quality = _class_diagnostics(
        np.array([0, 0, 1, 1]), np.array([-1, 3, -1, 5]))
    assert [row["n_noise_samples"] for row in classes] == [1, 1]
    assert [row["hungarian_matched_correct"] for row in classes] == [1, 1]
    assert [row["n_final_nonnoise_clusters_containing_class"] for row in classes] == [1, 1]
    assert mixing == []
    assert quality is None


def test_subcluster_majority_ceiling_is_distinct_from_final_hungarian_acc():
    classes, _, _, quality = _class_diagnostics(
        np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), np.arange(4))
    final_acc = sum(row["hungarian_matched_correct"] for row in classes) / 4
    assert final_acc == .5
    assert quality["subcluster_majority_accuracy_upper_bound"] == 1.


def test_generated_tables_distinguish_failed_invalid_and_unattempted(tmp_path, monkeypatch):
    # These tiny fixtures exercise presentation invariants, not benchmark scores.
    import src.exp06.artifacts as module
    monkeypatch.setattr(module, "_runtime", lambda *args: None)
    (tmp_path / "configurations").mkdir()
    (tmp_path / "predictions").mkdir()
    path = tmp_path / "predictions" / "selected.npz"
    np.savez_compressed(path, labels=np.array([0, 1]), sample_ids=np.array(["a", "b"]))
    rows = [_record("selected", output_hashes={"predictions/selected.npz": digest_file(path)}),
            _record("invalid", status="invalid", metrics={}, internal={}, error_message="Only 1 modes for 3 clusters"),
            _record("failed", status="failed", metrics={}, internal={}, error_message="RuntimeError: unavailable")]
    plan = [{"config_id": identifier, "dataset": "wine", "algorithm": "TANGO", "stage": "search"}
            for identifier in ["selected", "invalid", "failed", "pending"]]
    plan.extend({"config_id": f"repeat-{seed}", "dataset": "wine", "algorithm": "TANGO", "stage": "repeat"}
                for seed in [123, 2025, 2026, 3407])
    manifest = {"mode": "full", "plan": plan, "active_configuration_ids": [r["config_id"] for r in plan],
                "config": {"repeat_seeds": [42, 123, 2025, 2026, 3407]}}
    selections = {"A": {"wine/TANGO": "selected"}, "B": {"wine/TANGO": "selected"},
                  "locked_groups": ["wine/TANGO"], "complete_search": False}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "selections.json").write_text(json.dumps(selections), encoding="utf-8")
    runtime_events = {"exclude_from_runtime_comparison": [
        {"config_id": "selected", "reason": "Observed host interruption", "raw_runtime_seconds": 1.5}]}
    (tmp_path / "runtime_events.json").write_text(json.dumps(runtime_events), encoding="utf-8")
    for row in rows:
        (tmp_path / "configurations" / f"{row['config_id']}.json").write_text(json.dumps(row), encoding="utf-8")
    checkpoint_hash = digest_file(tmp_path / "configurations" / "selected.json")
    result = generate_artifacts(tmp_path)
    assert result["counts"]["search_pending"] == 1
    assert result["counts"]["repeat_pending"] == 4
    assert result["counts"]["pending"] == 5
    actual = pd.read_csv(tmp_path / "all_runs.csv")
    assert actual.loc[actual["status"] == "completed", "ARI"].iloc[0] == -.1
    assert actual.loc[actual["config_id"] == "selected", "runtime_seconds"].iloc[0] == 1.5
    assert not bool(actual.loc[actual["config_id"] == "selected", "runtime_comparable"].iloc[0])
    assert digest_file(tmp_path / "configurations" / "selected.json") == checkpoint_hash
    efficiency = pd.read_csv(tmp_path / "computational_efficiency.csv").iloc[0]
    assert efficiency["raw_wall_time_sum_seconds"] == 4.5
    assert efficiency["comparable_search_seconds"] == 3.0
    assert efficiency["excluded_runtime_count"] == 1
    assert "runtime_events.json" in result["artifact_hashes"]
    assert actual.loc[actual["status"].isin(["invalid", "failed"]), "ARI"].isna().all()
    completion = pd.read_csv(tmp_path / "search_completion.csv").iloc[0]
    assert completion[["successful", "invalid", "failed", "pending"]].tolist() == [1, 1, 1, 1]
    gap = pd.read_csv(tmp_path / "parameter_selection_gap.csv")
    assert set(gap["stage"]) == {"search", "repeat"}
    assert gap["ARI_gap"].tolist() == [0, 0]
    assert not bool(gap.loc[gap["stage"] == "repeat", "complete_repeated_evaluation"].iloc[0])
