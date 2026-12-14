"""Runner-level resume, resource budgets and corruption recovery with tiny fits."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import common
from src.experiment_store import digest_file, run_directory_lock, save_json
from src.resources import ResourceUnavailable


@pytest.fixture
def runner(tmp_path, monkeypatch):
    import src.datasets
    import src.experiment_artifacts

    X = np.arange(24, dtype=float).reshape(12, 2)
    y = np.repeat([0, 1], 6)
    asset = tmp_path / "asset.txt"
    asset.write_text("actual tiny dataset source", encoding="utf-8")
    metadata = {"representation_sha256": "fixed-representation",
                "file_path": str(asset), "sha256": digest_file(asset),
                "preprocessing": "none; test fixture"}
    specs = [common._configuration("fixture", parameters={"k": k}) for k in (2, 3, 4)]
    calls = []

    def fit_variant(X, *, k, n_clusters, **kwargs):
        calls.append((k, kwargs))
        parents = np.repeat([0, 6], 6)
        parents[[0, 6]] = -1
        return y.copy(), {"leaders": parents, "parents": parents.copy(),
            "modes": np.array([0, 6]), "sub_labels": y.copy(),
            "rho": np.linspace(.1, 1., 12), "typicality": np.ones(12),
            "stage_timings": {"total": .001}, "n_connected_components": 2}

    monkeypatch.setattr(common, "configurations", lambda *args: iter(specs))
    monkeypatch.setattr(common, "implementation_version", lambda: {"sha256": "test-version"})
    monkeypatch.setattr(common, "environment_metadata", lambda: {"native_thread_limit": 1})
    monkeypatch.setattr(common, "fit_variant", fit_variant)
    monkeypatch.setattr(src.datasets, "load_dataset", lambda name: (X, y, dict(metadata)))
    monkeypatch.setattr(src.experiment_artifacts, "generate_artifacts", lambda *args: [])
    return SimpleNamespace(output=tmp_path / "run", specs=specs, calls=calls,
                           fit=fit_variant, metadata=metadata, X=X, y=y)


def execute(runner, *args):
    return common.run("EXP02", ["--output", str(runner.output), "--no-cache", *args])


def checkpoints(runner):
    manifest = json.loads((runner.output / "manifest.json").read_text(encoding="utf-8"))
    records = [json.loads((runner.output / "configurations" / f"{key}.json").read_text(encoding="utf-8"))
               for key in manifest["active_configuration_ids"]]
    return manifest, records


def test_budget_and_resume_preserve_completed_and_continue_running(runner):
    assert execute(runner, "--mode", "full", "--max-configurations", "1") == 0
    manifest, records = checkpoints(runner)
    assert manifest["status_counts"] == {"completed": 1, "pending": 2}
    completed_bytes = (runner.output / records[0]["labels_path"]).read_bytes()
    # Emulate forced termination after a later configuration marked itself running.
    records[1]["status"] = "running"
    save_json(runner.output / "configurations" / f"{records[1]['config_id']}.json", records[1])
    assert execute(runner, "--mode", "resume") == 0
    manifest, records = checkpoints(runner)
    assert manifest["status_counts"] == {"completed": 3}
    assert [k for k, _ in runner.calls] == [2, 3, 4]
    assert (runner.output / records[0]["labels_path"]).read_bytes() == completed_bytes
    assert not (runner.output / ".run.lock").exists()
    assert ".run.lock" not in manifest["artifact_hashes"]


def test_resume_refuses_changed_code_before_writing(runner, monkeypatch):
    execute(runner, "--max-configurations", "0")
    before = (runner.output / "manifest.json").read_bytes()
    monkeypatch.setattr(common, "implementation_version", lambda: {"sha256": "changed-version"})
    with pytest.raises(SystemExit):
        execute(runner, "--mode", "resume")
    assert (runner.output / "manifest.json").read_bytes() == before
    assert not (runner.output / ".run.lock").exists()


def test_corrupt_completed_prediction_is_rejected_without_repair(runner):
    execute(runner, "--max-configurations", "1")
    _, records = checkpoints(runner)
    prediction = runner.output / records[0]["labels_path"]
    prediction.write_bytes(b"corrupt saved labels")
    before = (runner.output / "manifest.json").read_bytes()
    with pytest.raises(SystemExit):
        execute(runner, "--mode", "resume", "--max-configurations", "1")
    assert [k for k, _ in runner.calls] == [2]
    assert prediction.read_bytes() == b"corrupt saved labels"
    assert (runner.output / "manifest.json").read_bytes() == before


def test_failed_fit_consumes_budget_and_retry_is_explicit(runner, monkeypatch):
    attempted = []

    def failure(*args, **kwargs):
        attempted.append(kwargs["k"])
        raise ValueError("intentional fit failure")

    monkeypatch.setattr(common, "fit_variant", failure)
    execute(runner, "--max-configurations", "1")
    manifest, _ = checkpoints(runner)
    assert attempted == [2]
    assert manifest["status_counts"] == {"failed": 1, "pending": 2}
    execute(runner, "--mode", "resume", "--max-configurations", "1")
    assert attempted == [2, 3]
    execute(runner, "--mode", "resume", "--retry-failed", "--max-configurations", "1")
    assert attempted == [2, 3, 2]


def test_resource_preflight_failure_consumes_budget(runner, monkeypatch):
    attempted = []

    def unavailable(*args, **kwargs):
        attempted.append(kwargs["k"])
        raise ResourceUnavailable("exact matrix exceeds declared resource budget")

    monkeypatch.setattr(common, "fit_variant", unavailable)
    execute(runner, "--max-configurations", "1")
    manifest, _ = checkpoints(runner)
    assert attempted == [2]
    assert manifest["status_counts"] == {"unavailable": 1, "pending": 2}


def test_memory_policy_is_saved_restored_and_changed_scope_rejected(runner):
    execute(runner, "--max-configurations", "0", "--max-memory-gb", ".5")
    before, _ = checkpoints(runner)
    assert before["execution_settings"]["max_memory_gb"] == .5
    execute(runner, "--mode", "resume", "--max-configurations", "1")
    assert runner.calls[0][1]["max_memory_gb"] == .5
    with pytest.raises(SystemExit):
        execute(runner, "--mode", "resume", "--max-memory-gb", "2")
    runner.output = runner.output.parent / "different-budget"
    execute(runner, "--max-configurations", "0", "--max-memory-gb", "2")
    other, _ = checkpoints(runner)
    assert before["active_configuration_ids"] != other["active_configuration_ids"]


def test_resume_refuses_changed_dataset_and_seed(runner):
    execute(runner, "--max-configurations", "0")
    before = (runner.output / "manifest.json").read_bytes()
    runner.metadata["representation_sha256"] = "changed-representation"
    with pytest.raises(SystemExit):
        execute(runner, "--mode", "resume")
    assert (runner.output / "manifest.json").read_bytes() == before
    runner.metadata["representation_sha256"] = "fixed-representation"
    with pytest.raises(SystemExit):
        execute(runner, "--mode", "resume", "--seed", "24")


def test_nonempty_output_without_manifest_is_preserved(runner):
    runner.output.mkdir()
    existing = runner.output / "prior_results.csv"
    existing.write_text("preserve old scientific results", encoding="utf-8")
    with pytest.raises(SystemExit):
        execute(runner)
    assert existing.read_text(encoding="utf-8") == "preserve old scientific results"


def test_lock_rejects_concurrent_writer_and_recovers_stale_process(tmp_path, monkeypatch):
    output = tmp_path / "locked"
    with run_directory_lock(output):
        with pytest.raises(RuntimeError, match="already locked"):
            with run_directory_lock(output):
                raise AssertionError("Second writer entered")
    assert not (output / ".run.lock").exists()
    save_json(output / ".run.lock", {"pid": os.getpid(), "process_created": -1})
    with run_directory_lock(output):
        owner = json.loads((output / ".run.lock").read_text(encoding="utf-8"))
        assert owner["process_created"] > 0
    assert not (output / ".run.lock").exists()
