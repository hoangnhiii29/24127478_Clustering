"""A live-run snapshot must preserve source files and never invent completions."""

import json
from pathlib import Path

import pytest

from scripts import snapshot_reproduction as snapshot
from src.experiment_store import digest_file, implementation_version, save_json


def _source(tmp_path):
    source = tmp_path/"source"
    source.mkdir()
    prediction = source/"predictions"/"done.npy"
    prediction.parent.mkdir()
    prediction.write_bytes(b"prediction fixture")
    records = [
        {"config_id":"done", "dataset":"fixture", "algorithm":"TANGO", "variant":"TANGO",
         "status":"completed", "labels_path":"predictions/done.npy",
         "output_hashes":{"predictions/done.npy":digest_file(prediction)}},
        {"config_id":"active", "dataset":"fixture", "algorithm":"TANGO", "status":"running"},
        {"config_id":"missing", "dataset":"fixture", "algorithm":"CPF", "status":"unavailable"},
    ]
    for record in records:
        save_json(source/"configurations"/(record["config_id"]+".json"), record)
    save_json(source/"manifest.json", {"experiment":"EXP03", "execution_mode":"full",
        "implementation":implementation_version(), "active_configuration_ids":[r["config_id"] for r in records],
        "seed":42, "stage":"reported"})
    return source


def test_snapshot_copies_verified_completions_and_never_writes_source(tmp_path, monkeypatch):
    source = _source(tmp_path)
    before = {str(p.relative_to(source)):p.read_bytes() for p in source.rglob("*") if p.is_file()}
    monkeypatch.setattr(snapshot, "generate_artifacts", lambda *args: [])
    output = tmp_path/"snapshot"
    result = snapshot.capture_snapshot(source, output)
    assert result["status_counts"] == {"completed":1, "running":1, "unavailable":1}
    assert result["new_algorithm_fits"] == 0
    assert result["validation"]["valid"]
    assert (output/"predictions"/"done.npy").read_bytes() == b"prediction fixture"
    assert before == {str(p.relative_to(source)):p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert not (source/".run.lock").exists()


def test_snapshot_rejects_nonempty_destination_and_nested_source(tmp_path, monkeypatch):
    source = _source(tmp_path)
    monkeypatch.setattr(snapshot, "generate_artifacts", lambda *args: [])
    with pytest.raises(ValueError, match="outside"):
        snapshot.capture_snapshot(source, source/"nested")
    output = tmp_path/"existing"
    output.mkdir()
    (output/"keep.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(ValueError, match="new or empty"):
        snapshot.capture_snapshot(source, output)
    assert (output/"keep.txt").read_text(encoding="utf-8") == "preserve"


def test_snapshot_rejects_corrupt_completed_output_instead_of_inventing_result(tmp_path, monkeypatch):
    source = _source(tmp_path)
    (source/"predictions"/"done.npy").write_bytes(b"tampered")
    monkeypatch.setattr(snapshot, "generate_artifacts", lambda *args: [])
    output = tmp_path/"snapshot"
    result = snapshot.capture_snapshot(source, output)
    assert result["status_counts"] == {"pending":1, "running":1, "unavailable":1}
    assert not (output/"predictions"/"done.npy").exists()
    record = json.loads((output/"configurations"/"done.json").read_text(encoding="utf-8"))
    assert record["snapshot_source_status"] == "completed"
    assert record["status"] == "pending"
