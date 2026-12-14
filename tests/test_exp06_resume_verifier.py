"""Run-level resume and independently recomputed metric checks on tiny fixtures."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import exp06_new_datasets as runner
from scripts.verify_exp06_outputs import verify
from src.exp06.datasets import DatasetData, _fingerprint
from src.experiment_store import stable_digest


@pytest.fixture
def tiny_run(tmp_path, monkeypatch):
    import src.exp06.artifacts

    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.repeat([0, 1], 4)
    data = DatasetData(X=X, y=y, n_clusters=2,
        sample_ids=np.array([f"fixture:{i}" for i in range(8)]),
        metadata={"fingerprint": _fingerprint(X, y), "n_samples": 8,
                  "n_features": 2, "n_clusters": 2})
    calls = []
    monkeypatch.setattr(runner, "load_dataset", lambda *a, **k: data)
    monkeypatch.setattr(runner, "computation_version", lambda: {"sha256": "fixed-fixture-source"})
    monkeypatch.setattr(runner, "environment_metadata", lambda: {"device": "CPU", "fixture": True})
    monkeypatch.setattr(src.exp06.artifacts, "generate_artifacts", lambda output: {"artifact_hashes": {}})

    def plan(config, mode, mapping, version):
        rows = []
        for order in range(2):
            entry = {"experiment": "EXP06", "dataset": "wine", "algorithm": "K-means",
                "parameters": {"n_init": order + 1}, "seed": 42, "stage": "search",
                "order": order, "dataset_fingerprint": data.metadata["fingerprint"],
                "source_version": version["sha256"], "config_hash": stable_digest(config),
                "preprocessing": config["preprocessing"], "target_n_clusters": 2}
            entry["config_id"] = stable_digest(entry)
            rows.append(entry)
        return rows

    def fit(X, algorithm, parameters, seed, n_clusters):
        calls.append(parameters["n_init"])
        return y.copy(), None

    monkeypatch.setattr(runner, "build_plan", plan)
    monkeypatch.setattr(runner, "fit_candidate", fit)
    return SimpleNamespace(output=tmp_path / "run", calls=calls, data=data, fit=fit)


def _run(fixture, **kwargs):
    return runner.run_experiment(mode="smoke", output=fixture.output,
                                 wandb_mode="disabled", download=False, **kwargs)


def _state(fixture):
    manifest = runner._read(fixture.output / "manifest.json")
    return manifest, runner._records(fixture.output, manifest["plan"])


def test_resume_executes_only_pending_and_preserves_existing_predictions(tiny_run):
    _run(tiny_run, max_runs=1)
    manifest, records = _state(tiny_run)
    assert len(records) == 1
    first = next(iter(records.values()))
    prediction = tiny_run.output / next(iter(first["output_hashes"]))
    original = prediction.read_bytes()
    _run(tiny_run)
    assert tiny_run.calls == [1, 2]
    assert prediction.read_bytes() == original
    before = _state(tiny_run)[1]
    _run(tiny_run)
    assert tiny_run.calls == [1, 2]
    assert _state(tiny_run)[1] == before
    assert not (tiny_run.output / ".run.lock").exists()
    checked = verify(tiny_run.output)
    assert checked["internal_metrics_checked"] == 2
    assert checked["internal_metric_scope"] == "all_completed"
    assert checked["complete_search"] is True
    assert checked["complete_repeated_evaluation"] is False


def test_failed_retry_is_explicit_and_unlocks_selection(tiny_run, monkeypatch):
    def failure(X, algorithm, parameters, seed, n_clusters):
        tiny_run.calls.append(parameters["n_init"])
        raise ValueError("controlled fixture execution failure")
    monkeypatch.setattr(runner, "fit_candidate", failure)
    _run(tiny_run, max_runs=1)
    manifest, records = _state(tiny_run)
    assert next(iter(records.values()))["status"] == "failed"
    monkeypatch.setattr(runner, "fit_candidate", tiny_run.fit)
    _run(tiny_run)
    assert tiny_run.calls == [1, 2]
    selection = runner._read(tiny_run.output / "selections.json")
    assert selection["A"] == selection["B"] == {}
    _run(tiny_run, retry_failed=True)
    assert tiny_run.calls == [1, 2, 1]
    selection = runner._read(tiny_run.output / "selections.json")
    assert "wine/K-means" in selection["locked_groups"]
    assert selection["complete_search"] is True


def test_verifier_recomputes_internal_score_even_with_valid_checkpoint_hash(tiny_run):
    _run(tiny_run)
    manifest, records = _state(tiny_run)
    row = copy.deepcopy(next(iter(records.values())))
    row["internal"]["Silhouette"] += .01
    runner._save_record(tiny_run.output, row)
    # Record hash is valid; independent numerical recomputation detects the error.
    with pytest.raises(ValueError, match="Internal metric differs"):
        verify(tiny_run.output)


def test_prediction_corruption_blocks_resume_before_running_more_fits(tiny_run):
    _run(tiny_run, max_runs=1)
    _, records = _state(tiny_run)
    record = next(iter(records.values()))
    (tiny_run.output / next(iter(record["output_hashes"]))).write_bytes(b"damaged prediction")
    with pytest.raises(RuntimeError, match="Prediction checkpoint hash failed"):
        _run(tiny_run)
    assert tiny_run.calls == [1]


def test_changed_dataset_rejected_without_overwriting_completed_evidence(tiny_run):
    _run(tiny_run, max_runs=1)
    before = (tiny_run.output / "manifest.json").read_bytes()
    tiny_run.data.metadata["fingerprint"] = "changed-fixture-data"
    with pytest.raises(RuntimeError, match="Dataset fingerprint changed"):
        _run(tiny_run)
    assert (tiny_run.output / "manifest.json").read_bytes() == before
    assert tiny_run.calls == [1]


def test_verifier_rebuilds_plan_when_source_and_config_hashes_still_match(tiny_run):
    _run(tiny_run)
    manifest, records = _state(tiny_run)
    entry = manifest["plan"][0]
    entry["parameters"]["n_init"] = 999
    row = copy.deepcopy(records[entry["config_id"]])
    row["parameters"] = copy.deepcopy(entry["parameters"])
    runner._save_record(tiny_run.output, row)
    # Existing checksums and row/manifest identity now agree. Rebuilding the
    # frozen feature-only grid must still reject this unplanned configuration.
    from src.experiment_store import save_json
    save_json(tiny_run.output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="independently rebuilt"):
        verify(tiny_run.output)
