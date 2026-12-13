"""Historical review uses exact source snapshots without relabeling saved results."""

import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

from scripts import preserve_result_source as preservation
from scripts import continue_frozen_reproduction as continuation

CHECK_LOADED_SOURCES = preservation._check_loaded_sources


@pytest.fixture
def historical_run(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    (root / "src").mkdir(parents=True)
    (root / "experiments").mkdir()
    (root / "src/__init__.py").write_text("", encoding="utf-8")
    (root / "src/model.py").write_text("def fit():\n    return 42\n", encoding="utf-8")
    (root / "experiments/__init__.py").write_text("", encoding="utf-8")
    packages = {"numpy": "2.4.6", "scipy": "1.17.1", "scikit-learn": "1.9.1"}
    monkeypatch.setattr(preservation.metadata, "version", packages.__getitem__)
    original = preservation.implementation_identity(root)
    output = root / "results/experiment"
    output.mkdir(parents=True)
    manifest = {"implementation": original, "status_counts": {"completed": 1}}
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    snapshot = root / "results/source_snapshots" / original["sha256"]
    snapshot.mkdir(parents=True)
    for relative in original["sources"]:
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)
    inventory = {"implementation": original, "files_sha256": original["sources"]}
    (snapshot / "snapshot_manifest.json").write_text(json.dumps(inventory), encoding="utf-8")
    (root / "src/model.py").write_text("def fit():\n    return 43\n", encoding="utf-8")
    # Other test modules import the real project before this isolated fixture;
    # source-selection tests model a fresh kernel and a separate test covers conflicts.
    monkeypatch.setattr(preservation, "_check_loaded_sources", lambda selected: None)
    return root, output, snapshot, packages


def test_only_exact_historical_snapshot_is_selected_without_modifying_evidence(historical_run):
    root, output, snapshot, _ = historical_run
    before = (output / "manifest.json").read_bytes()
    current_identity = preservation.implementation_identity(root)
    assert preservation.choose_review_source(root, output) == snapshot
    assert preservation.implementation_identity(root) == current_identity
    assert (output / "manifest.json").read_bytes() == before


def test_changed_snapshot_source_is_rejected(historical_run):
    root, output, snapshot, _ = historical_run
    (snapshot / "src/model.py").write_text("def fit():\n    return 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        preservation.choose_review_source(root, output)


def test_changed_numerical_package_is_rejected(historical_run):
    root, output, _, packages = historical_run
    packages["numpy"] = "different-version"
    with pytest.raises(ValueError, match="does not match"):
        preservation.choose_review_source(root, output)


def test_execution_always_uses_requested_current_source(historical_run):
    root, output, snapshot, _ = historical_run
    (snapshot / "src/model.py").write_text("untrusted snapshot", encoding="utf-8")
    assert preservation.choose_review_source(root, output, execute=True) == root


def test_missing_snapshot_falls_back_to_strict_current_source_validation(historical_run):
    root, output, snapshot, _ = historical_run
    (snapshot / "snapshot_manifest.json").unlink()
    assert preservation.choose_review_source(root, output) == root


def test_unexpected_computational_file_in_snapshot_is_rejected(historical_run):
    root, output, snapshot, _ = historical_run
    (snapshot / "src/extra.py").write_text("unexpected = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        preservation.choose_review_source(root, output)


def test_preloaded_different_source_requires_restart(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "src.review_fixture",
                        SimpleNamespace(__file__=str(tmp_path / "current/src/model.py")))
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        preservation._check_loaded_sources(tmp_path / "historical")


def test_execution_rejects_preloaded_historical_modules(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "src.review_fixture",
                        SimpleNamespace(__file__=str(tmp_path / "historical/src/model.py")))
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        preservation.choose_review_source(tmp_path / "current", tmp_path / "output", execute=True)


def test_matching_current_manifest_rejects_preloaded_other_sources(historical_run, monkeypatch):
    root, output, _, _ = historical_run
    manifest = {"implementation": preservation.implementation_identity(root)}
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(preservation, "_check_loaded_sources", CHECK_LOADED_SOURCES)
    monkeypatch.setitem(sys.modules, "src.review_fixture",
                        SimpleNamespace(__file__=str(root / "different/src/model.py")))
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        preservation.choose_review_source(root, output)


def test_existing_frozen_support_keeps_recorded_bytes_when_current_files_change(tmp_path):
    repository, frozen = tmp_path / "current", tmp_path / "frozen"
    (repository / "scripts").mkdir(parents=True)
    (frozen / "scripts").mkdir(parents=True)
    relative = "scripts/report.py"
    original = b"historical support bytes\n"
    (frozen / relative).write_bytes(original)
    (repository / relative).write_bytes(b"current cleaned support bytes\n")
    recorded = {relative: continuation.digest(original)}
    assert continuation.snapshot_inventory(repository, frozen, [relative], recorded) == recorded
    assert (frozen / relative).read_bytes() == original


def test_existing_frozen_support_tampering_is_rejected(tmp_path):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "requirements.txt").write_bytes(b"changed\n")
    recorded = {"requirements.txt": continuation.digest(b"original\n")}
    with pytest.raises(ValueError, match="recorded inventory"):
        continuation.snapshot_inventory(tmp_path / "current", frozen, [], recorded)
