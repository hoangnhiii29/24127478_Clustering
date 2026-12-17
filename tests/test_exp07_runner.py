"""EXP07 checkpoint/failure contracts using temporary, clearly synthetic fixtures."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import exp07_analysis, exp07_data, exp07_runner as runner, official_tango_adapter
from src.experiment_store import stable_digest


@pytest.fixture
def isolated_runner(tmp_path, monkeypatch):
    """Keep scientific fixture outputs outside all delivered experiment evidence."""
    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.repeat([0, 1], 4)
    state = SimpleNamespace(calls={"official": 0, "ours": 0}, fail_official=False,
                            unavailable=False, fingerprint="fixture-ordered-X-y",
                            corrupt_transport=False)
    version = {"core_sources": {"src/model.py": "fixture-source"},
               "core_sha256": "fixture-core", "sha256": "fixture-computation",
               "packages": {"numpy": "fixture-version"}}
    environment = {"python": "fixture-python", "operating_system": "fixture-os",
                   "cpu": "fixture-cpu", "logical_cpu_count": 2, "physical_cpu_count": 1,
                   "packages": {"numpy": "fixture-version"}}
    monkeypatch.setattr(runner, "computation_version", lambda: copy.deepcopy(version))
    monkeypatch.setattr(runner, "environment_metadata", lambda: copy.deepcopy(environment))
    monkeypatch.setattr(official_tango_adapter, "audit_repository", lambda *a, **k: {
        "commit": runner.REVISION, "content_hashes": {"TANGO.py": "fixture-committed-source"},
        "working_tree_status": "", "dirty": False})

    def load_dataset(*args, **kwargs):
        if state.unavailable:
            raise FileNotFoundError("fixture dataset asset unavailable")
        return X.copy(), y.copy(), {"dataset_fingerprint": state.fingerprint,
                                   "n_samples": len(X), "preprocessing": "fixture-only"}

    def fit_official(*args, **kwargs):
        state.calls["official"] += 1
        if state.fail_official:
            raise RuntimeError("fixture public API failure")
        return {"labels": y.copy(), "runtime_seconds": .2,
                "input_feature_sha256": ("different-worker-values" if state.corrupt_transport else
                                         hashlib.sha256(X.tobytes()).hexdigest()),
                "input_shape": list(X.shape), "input_dtype": X.dtype.str,
                "native_metrics": {"ARI": 1., "NMI": 1., "ACC": 1.}}

    def fit_ours(*args, **kwargs):
        state.calls["ours"] += 1
        return {"labels": 1 - y, "runtime_seconds": .1, "n_modes": 2,
                "input_feature_sha256": hashlib.sha256(X.tobytes()).hexdigest(),
                "input_shape": list(X.shape), "input_dtype": X.dtype.str,
                "stage_timings": {"total": .1}}

    class FixtureEstimator:
        def __init__(self, **kwargs):
            self.n_modes_ = 2
            self.stage_timings_ = {"total": .1}

        def fit_predict(self, X):
            state.calls["ours"] += 1
            return 1 - y

    monkeypatch.setattr(exp07_data, "load_comparison_dataset", load_dataset)
    monkeypatch.setattr(official_tango_adapter, "run_official", fit_official)
    monkeypatch.setattr(runner, "TANGO", FixtureEstimator)
    # Fixtures never spawn a real algorithm worker.
    monkeypatch.setattr(runner, "run_ours", fit_ours)
    monkeypatch.setattr(exp07_data, "paper_results", lambda: pd.DataFrame([
        {"dataset": "wdbc", "k": 86, "n_clusters": 2, "ARI": .85, "NMI": .77, "ACC": .96}]))
    monkeypatch.setattr(exp07_data, "audit_datasets", lambda *a, **k: pd.DataFrame([
        {"dataset": "wdbc", "official_status": "fixture_only"}]))
    reuse = lambda *a, **k: pd.DataFrame([{"dataset": "wdbc", "reuse_eligible": False}])
    monkeypatch.setattr(exp07_data, "audit_previous_results", reuse)
    if hasattr(runner, "audit_previous_results"):
        monkeypatch.setattr(runner, "audit_previous_results", reuse)

    def export(records, paper, output, **kwargs):
        frame = pd.DataFrame([{k: r.get(k) for k in (
            "dataset", "implementation", "status", "ARI", "NMI", "ACC")} for r in records])
        frame.to_csv(output / "fixture_results.csv", index=False)
        return {"fixture_only_results": frame}

    monkeypatch.setattr(exp07_analysis, "build_comparison_tables", export)
    config = {**runner.default_config("smoke"), "datasets": ["wdbc"],
              "official_repo": str(tmp_path / "external_fixture"),
              "output": str(tmp_path / "experiment"), "wandb": "disabled"}
    return config, state, version, environment


def _records(config):
    return json.loads((Path(config["output"]) / "records.json").read_text(encoding="utf-8"))


def test_completed_predictions_resume_without_refitting(isolated_runner):
    config, state, _, _ = isolated_runner
    first = runner.run_experiment(config)
    assert first["status_counts"] == {"completed": 2}
    assert state.calls == {"official": 1, "ours": 1}
    assert all(row["ARI"] == row["NMI"] == row["ACC"] == 1 for row in _records(config))
    second = runner.run_experiment({**config, "resume": True})
    assert second["invocations"][-1]["resumed"] == 2
    assert second["invocations"][-1]["executed"] == 0
    assert state.calls == {"official": 1, "ours": 1}
    assert {row["execution_status"] for row in _records(config)} == {"resumed"}


def test_equivalent_cli_numeric_values_keep_checkpoint_identity(isolated_runner):
    config, state, _, _ = isolated_runner
    runner.run_experiment({**config, "timeout": 600, "max_memory_gb": 2})
    resumed = runner.run_experiment({**config, "resume": True,
                                    "timeout": 600.0, "max_memory_gb": 2.0})
    assert resumed["invocations"][-1]["resumed"] == 2
    assert resumed["invocations"][-1]["executed"] == 0
    assert state.calls == {"official": 1, "ours": 1}


@pytest.mark.parametrize("damage", ["missing_prediction", "corrupt_prediction", "corrupt_checkpoint",
                                     "unbound_prediction", "missing_diagnostic", "nonfinite_checkpoint",
                                     "malformed_output_inventory"])
def test_damaged_artifact_reruns_only_affected_configuration(isolated_runner, damage):
    config, state, _, _ = isolated_runner
    runner.run_experiment(config)
    official = next(row for row in _records(config) if row["implementation"] == "official")
    base = Path(config["output"])
    prediction = base / official["prediction_path"]
    if damage == "missing_prediction":
        prediction.unlink()
    elif damage == "corrupt_prediction":
        prediction.write_bytes(b"incomplete npy artifact")
    elif damage == "corrupt_checkpoint":
        (base / "checkpoints" / (official["config_id"] + ".json")).write_text("{partial", encoding="utf-8")
    elif damage == "unbound_prediction":
        # A self-consistent record checksum cannot replace mandatory artifact
        # membership: the prediction bytes themselves must be hash-bound.
        official["output_hashes"].pop(official["prediction_path"])
        official["record_checksum"] = stable_digest(
            {k: v for k, v in official.items() if k != "record_checksum"})
        (base / "checkpoints" / (official["config_id"] + ".json")).write_text(
            json.dumps(official), encoding="utf-8")
    elif damage == "nonfinite_checkpoint":
        official["ARI"] = float("nan")
        (base / "checkpoints" / (official["config_id"] + ".json")).write_text(
            json.dumps(official), encoding="utf-8")
    elif damage == "malformed_output_inventory":
        official["output_hashes"] = [official["prediction_path"]]
        official["record_checksum"] = stable_digest(
            {k: v for k, v in official.items() if k != "record_checksum"})
        (base / "checkpoints" / (official["config_id"] + ".json")).write_text(
            json.dumps(official), encoding="utf-8")
    else:
        (base / "diagnostics" / (official["config_id"] + ".json")).unlink()
    resumed = runner.run_experiment({**config, "resume": True})
    assert resumed["status_counts"] == {"completed": 2}
    assert resumed["invocations"][-1]["resumed"] == 1
    assert resumed["invocations"][-1]["executed"] == 1
    assert state.calls == {"official": 2, "ours": 1}


def test_failed_configuration_is_exported_and_retried_on_resume(isolated_runner):
    config, state, _, _ = isolated_runner
    state.fail_official = True
    failed = runner.run_experiment(config)
    assert failed["status_counts"] == {"failed": 1, "completed": 1}
    row = next(row for row in _records(config) if row["implementation"] == "official")
    assert row["provenance"] == "failed" and "fixture public API failure" in row["error_message"]
    assert not row["output_hashes"] and "prediction_path" not in row
    state.fail_official = False
    completed = runner.run_experiment({**config, "resume": True})
    assert completed["status_counts"] == {"completed": 2}
    assert state.calls == {"official": 2, "ours": 1}
    attempts = list((Path(config["output"]) / "checkpoints" / "history" /
                     row["config_id"]).glob("*.json"))
    assert attempts, "Retry must preserve the previous failure record"
    preserved = [json.loads(path.read_text(encoding="utf-8")) for path in attempts]
    assert any(attempt["status"] == "failed" and "fixture public API failure" in
               attempt["error_message"] for attempt in preserved)


def test_missing_dataset_is_retained_for_both_implementations(isolated_runner):
    config, state, _, _ = isolated_runner
    state.unavailable = True
    manifest = runner.run_experiment(config)
    assert manifest["status_counts"] == {"unavailable": 2}
    assert state.calls == {"official": 0, "ours": 0}
    assert all(row["provenance"] == "unavailable" and "fixture dataset asset unavailable" in
               row["error_message"] for row in _records(config))


def test_changed_worker_input_is_failed_before_metrics_are_accepted(isolated_runner):
    config, state, _, _ = isolated_runner
    state.corrupt_transport = True
    manifest = runner.run_experiment(config)
    assert manifest["status_counts"] == {"failed": 1, "completed": 1}
    official = next(row for row in _records(config) if row["implementation"] == "official")
    assert official["status"] == "failed" and not official["output_hashes"]
    assert "input" in official["error_message"].lower()
    assert not any(metric in official for metric in ("ARI", "NMI", "ACC"))


def test_fresh_output_protects_existing_evidence(isolated_runner):
    config, state, _, _ = isolated_runner
    runner.run_experiment(config)
    before = (Path(config["output"]) / "records.json").read_bytes()
    with pytest.raises(FileExistsError, match="Fresh output is not empty"):
        runner.run_experiment(config)
    assert (Path(config["output"]) / "records.json").read_bytes() == before
    assert state.calls == {"official": 1, "ours": 1}


@pytest.mark.parametrize("changed", ["source", "scientific_config"])
def test_resume_rejects_source_or_scientific_configuration_change(isolated_runner, changed):
    config, state, version, _ = isolated_runner
    runner.run_experiment(config)
    resumed = {**config, "resume": True}
    if changed == "source":
        version["sha256"] = "different-computation"
    else:
        resumed["seeds"] = [123]
    with pytest.raises(ValueError, match="Resume source/config"):
        runner.run_experiment(resumed)
    assert state.calls == {"official": 1, "ours": 1}


def test_pending_configuration_runs_in_later_session(isolated_runner):
    config, state, _, _ = isolated_runner
    partial = runner.run_experiment({**config, "max_configurations": 1})
    assert partial["status"] == "partial"
    assert partial["status_counts"] == {"completed": 1, "pending": 1}
    complete = runner.run_experiment({**config, "resume": True})
    assert complete["status_counts"] == {"completed": 2}
    assert complete["invocations"][-1]["resumed"] == 1
    assert state.calls == {"official": 1, "ours": 1}


def test_resume_across_hardware_preserves_producer_timing_environment(isolated_runner):
    config, state, _, environment = isolated_runner
    first = runner.run_experiment({**config, "max_configurations": 1})
    first_records = _records(config)
    original = next(row for row in first_records if row["implementation"] == "official")
    environment.update(cpu="different-host-cpu", logical_cpu_count=8, physical_cpu_count=4)
    resumed = runner.run_experiment({**config, "resume": True})
    rows = {row["implementation"]: row for row in _records(config)}
    assert resumed["invocations"][-1]["resumed"] == 1
    assert rows["official"]["environment_id"] == original["environment_id"]
    assert rows["ours"]["environment_id"] != original["environment_id"]
    assert first["invocations"][0]["runtime_environment_id"] != resumed["invocations"][-1]["runtime_environment_id"]
    for row in rows.values():
        assert row["record_checksum"] == stable_digest(
            {k: v for k, v in row.items() if k != "record_checksum"})
    assert state.calls == {"official": 1, "ours": 1}


def test_resume_cannot_redirect_tracking_destination(isolated_runner):
    config, state, _, _ = isolated_runner
    runner.run_experiment(config)
    with pytest.raises(ValueError, match="recorded W&B destination"):
        runner.run_experiment({**config, "resume": True, "wandb_project": "different-destination"})
    assert state.calls == {"official": 1, "ours": 1}


def test_offline_sdk_null_nested_tables_resume_dedup_and_analysis_updates(tmp_path):
    """Real SDK validation is offline-only and must never be synced as science."""
    root = Path(__file__).resolve().parents[1]
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "TANGO_"))}
    environment.update(WANDB_MODE="offline", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true",
        WANDB_ERROR_REPORTING="false", WANDB_CONSOLE="off", WANDB_SILENT="true",
        PYTHONDONTWRITEBYTECODE="1", WANDB_CONFIG_DIR=str(tmp_path / "config"),
        WANDB_CACHE_DIR=str(tmp_path / "cache"), WANDB_DATA_DIR=str(tmp_path / "data"),
        EXP07_TRACKING_FIXTURE=str(tmp_path))
    code = '''
import json, os
from pathlib import Path
import pandas as pd
import wandb
from src.exp07_runner import _track, default_config
out = Path(os.environ["EXP07_TRACKING_FIXTURE"])
config = {**default_config("smoke"), "wandb": "offline", "wandb_project": "local-exp07-sdk-tests"}
records = [{"dataset": "fixture_only", "implementation": "official", "status": "completed",
            "execution_status": "completed", "record_checksum": "original-fixture-checksum",
            "provenance": "test_fixture_only", "ARI": 1.}]
manifest = {"scientific_config": {"test_fixture_only": True, "scientific_results": False},
            "environment": {}, "implementation": {"core_sha256": "fixture-source"},
            "status_counts": {"completed": 1}}
tables = {"fixture_only": pd.DataFrame({
    "test_fixture_only": [1, 1], "metric": [1., None],
    "nested": [{"configuration": "fixture"}, ["fixture", 1]],
    "execution_status": ["completed", "pending"],
    "record_checksum": ["original-fixture-checksum", "pending-fixture-checksum"]})}
assert _track(out, config, manifest, records, tables) == []
records[0]["execution_status"] = "resumed"
records[0]["record_checksum"] = "resumed-fixture-checksum"
tables["fixture_only"].loc[0, "execution_status"] = "resumed"
tables["fixture_only"].loc[0, "record_checksum"] = "resumed-fixture-checksum"
assert _track(out, config, manifest, records, tables) == []
unchanged = json.loads((out / "tracking.json").read_text())
assert len(unchanged["runs"]) == 1, "Resume-only metadata must not duplicate offline evidence"
# Changed analysis values need a new export receipt even when fitted records
# remain identical, avoiding stale tables after a corrected analysis export.
tables["fixture_only"].loc[0, "metric"] = .75
assert _track(out, config, manifest, records, tables) == []
wandb.teardown()
tracking = json.loads((out / "tracking.json").read_text())
assert len(tracking["runs"]) == 2
assert len({run["signature"] for run in tracking["runs"]}) == 2
assert len({run["id"] for run in tracking["runs"]}) == 2
assert all(run["mode"] == "offline" and run["url"] is None for run in tracking["runs"])
assert not tracking["public_visibility_verified"]
assert len(list((out / "wandb").glob("offline-run-*/run-*.wandb"))) == 2
ledger = json.loads((out / "tracking_ledger.json").read_text())
assert len(ledger["units"]) == 2
assert all(unit["state"] == "completed" for unit in ledger["units"].values())
saved = list((out / "wandb").glob("offline-run-*/files/media/table/*.table.json"))
assert len(saved) == 2
values = set()
for path in saved:
    table = json.loads(path.read_text())
    columns = table["columns"]
    metric, nested = columns.index("metric"), columns.index("nested")
    assert table["data"][1][metric] is None, "Missing numeric values must remain JSON null"
    values.add(table["data"][0][metric])
    assert json.loads(table["data"][0][nested]) == {"configuration": "fixture"}
    assert json.loads(table["data"][1][nested]) == ["fixture", 1]
assert values == {1., .75}
'''
    completed = subprocess.run([sys.executable, "-B", "-c", code], cwd=root,
                               env=environment, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
