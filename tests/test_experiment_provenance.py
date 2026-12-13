"""Checkpoint tampering and interrupted-output validation, using temporary runs."""

import json

import pytest

from src.experiment_store import (
    digest_file, save_json, stable_digest, valid_record, validate_run,
)


def make_record(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    dataset = tmp_path / "observations.npz"
    dataset.write_bytes(b"verified dataset fixture")
    prediction = output / "labels.npz"
    prediction.write_bytes(b"actual prediction fixture")
    artifact = output / "results.csv"
    artifact.write_text("ARI,NMI,ACC\n1,1,1\n", encoding="utf-8")
    record = {
        "config_id": "trial", "dataset": "fixture", "status": "completed",
        "output_hashes": {"labels.npz": digest_file(prediction)},
        "dataset_metadata": {"file_path": str(dataset),
                             "file_sha256": digest_file(dataset)},
    }
    manifest = {
        "implementation": {"sha256": "old-code-fingerprint"},
        "active_configuration_ids": ["trial"],
        "artifact_hashes": {"results.csv": digest_file(artifact)},
    }
    save_json(output / "configurations" / "trial.json", record)
    save_json(output / "manifest.json", manifest)
    return output, record, dataset


def test_checkpoint_requires_complete_outputs_and_preserves_status_semantics(tmp_path):
    output, record, _ = make_record(tmp_path)
    assert valid_record(record, output)
    for status in ("pending", "running", "failed", "invalid", "unavailable"):
        assert not valid_record({**record, "status": status}, output)
    (output / "labels.npz").unlink()
    assert not valid_record(record, output)


def test_prediction_tampering_invalidates_checkpoint_and_run(tmp_path):
    output, record, _ = make_record(tmp_path)
    (output / "labels.npz").write_bytes(b"modified predictions")
    assert not valid_record(record, output)
    validation = validate_run(output, check_current_source=False)
    assert not validation["valid"]
    assert any("completed outputs" in error for error in validation["errors"])


def test_dataset_tampering_invalidates_run(tmp_path):
    output, _, dataset = make_record(tmp_path)
    assert validate_run(output, check_current_source=False)["valid"]
    dataset.write_bytes(b"different dataset representation")
    validation = validate_run(output, check_current_source=False)
    assert not validation["valid"]
    assert any("Dataset asset changed" in error for error in validation["errors"])


def test_source_mismatch_is_detected_before_reuse(tmp_path, monkeypatch):
    output, _, _ = make_record(tmp_path)
    monkeypatch.setattr("src.experiment_store.implementation_version",
                        lambda: {"sha256": "different-code-fingerprint"})
    validation = validate_run(output)
    assert not validation["valid"]
    assert any("source/package fingerprint" in error for error in validation["errors"])


def test_missing_checkpoint_and_changed_derived_artifact_are_reported(tmp_path):
    output, _, _ = make_record(tmp_path)
    (output / "configurations" / "trial.json").unlink()
    (output / "results.csv").write_text("changed table", encoding="utf-8")
    validation = validate_run(output, check_current_source=False)
    assert not validation["valid"]
    assert any("Missing configuration checkpoint" in error for error in validation["errors"])
    assert any("Artifact changed" in error for error in validation["errors"])


def test_canonical_config_id_ignores_key_order_and_changes_with_protocol():
    assert stable_digest({"k": 10, "seed": 42}) == stable_digest({"seed": 42, "k": 10})
    assert stable_digest({"k": 10, "seed": 42}) != stable_digest({"k": 10, "seed": 0})
    with pytest.raises(ValueError):
        stable_digest({"k": float("nan")})


def test_atomic_json_failed_serialization_preserves_prior_checkpoint(tmp_path):
    checkpoint = tmp_path / "config.json"
    save_json(checkpoint, {"status": "running"})
    with pytest.raises(ValueError):
        save_json(checkpoint, {"status": "completed", "ARI": float("nan")})
    assert json.loads(checkpoint.read_text(encoding="utf-8")) == {"status": "running"}
