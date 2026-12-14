"""Exercise strict historical review against the real 474-record EXP06 bundle.

All mutations use private copies. Test-only re-anchoring is limited to structural
negative tests; no test writes a production registry, dataset or result file.
"""
import csv
import json
from pathlib import Path
import shutil

import pytest

from src.provenance import (digest, file_digest, review_run,
                            validate_historical_candidate, discover_historical_source)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results/exp06/full"
PRODUCER = ROOT / "results/historical_sources/81851d96125c2946b6c5f6cb22340f3664eb3b6bc04794ed57676c254bb27465"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


@pytest.fixture(scope="module", autouse=True)
def preserve_real_bundle():
    """Make preservation an assertion over real artifacts, not an assumption."""
    before = {p.relative_to(BUNDLE).as_posix(): file_digest(p)
              for p in BUNDLE.rglob("*") if p.is_file()}
    yield
    after = {p.relative_to(BUNDLE).as_posix(): file_digest(p)
             for p in BUNDLE.rglob("*") if p.is_file()}
    assert before == after


@pytest.fixture
def bundle(tmp_path):
    output, repo, producer = tmp_path / "run", tmp_path / "repository", tmp_path / "producer"
    shutil.copytree(BUNDLE, output)
    shutil.copytree(PRODUCER, producer)
    # The review result also reports its reader source identity independently.
    shutil.copytree(ROOT / "src", repo / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "experiments").mkdir()
    shutil.copyfile(ROOT / "experiments/exp06_new_datasets.py", repo / "experiments/exp06_new_datasets.py")
    registry = ROOT / "references/historical_runs.json"
    destination = repo / "references/historical_runs.json"
    destination.parent.mkdir(parents=True)
    shutil.copyfile(registry, destination)
    return output, repo, producer


def review(bundle):
    output, repo, producer = bundle
    return review_run(output, producer, repo)


def reanchor_fixture_manifest(bundle, manifest):
    """Simulate a malformed but independently approved test manifest only."""
    output, repo, _ = bundle
    save(output / "manifest.json", manifest)
    anchor = {"implementation_sha256": manifest["implementation"]["sha256"],
              "experiment": "EXP06", "source_revision": "test-only"}
    save(repo / "references/historical_runs.json", {"runs": {file_digest(output / "manifest.json"): anchor}})


def first_record(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    path = output / "configurations" / (manifest["plan"][0]["config_id"] + ".json")
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_real_historical_bundle_has_independently_bound_records_and_results():
    result = review_run(BUNDLE, PRODUCER)
    assert result["valid"]
    assert result["checked_configurations"] == 474
    assert result["checked_predictions"] == 448
    assert result["status_counts"] == {"completed": 448, "invalid": 26}
    assert result["checked_artifacts"] == 78
    assert result["checked_datasets"] == 2
    assert not result["retrospective_inventory_used"]
    assert "CSV config_id + record_checksum" in result["trust_chain"]


def test_real_runner_load_results_uses_strict_historical_review_without_writes(monkeypatch):
    from experiments import exp06_new_datasets as runner
    monkeypatch.setattr(runner, "fit_candidate", lambda *a, **k: pytest.fail("Review fitted a model"))
    monkeypatch.setattr(runner, "run_directory_lock", lambda *a: pytest.fail("Review acquired a writer lock"))
    monkeypatch.setattr(runner, "_track", lambda *a, **k: pytest.fail("Review appended tracking records"))
    result = runner.run_experiment(mode="load_results", output=BUNDLE)
    assert result["review_only"] and result["historical_validation"]["valid"]
    assert result["counts"] == {"completed": 448, "invalid": 26}


@pytest.mark.parametrize("scope, expected", [("core", 610), ("extended", 1000)])
def test_real_exp05_schema_family_uses_its_existing_official_anchor(scope, expected):
    output = ROOT / "results/exp05_custom_ablation" / scope
    original = (output / "manifest.json").read_bytes()
    manifest = json.loads(original)
    assert "experiment" not in manifest and manifest["schema_version"] == "EXP05-1"
    source = discover_historical_source(ROOT, manifest["implementation"])
    checked = review_run(output, source)
    assert checked["valid"] and checked["checked_configurations"] == expected
    assert (output / "manifest.json").read_bytes() == original


@pytest.mark.parametrize("recompute_self_checksum", [False, True])
def test_modified_record_rejected_even_with_recomputed_self_checksum(bundle, recompute_self_checksum):
    path, row = first_record(bundle[0])
    row["metrics"]["ARI"] = 0.123
    if recompute_self_checksum:
        row["record_checksum"] = digest({k: v for k, v in row.items() if k != "record_checksum"})
    save(path, row)
    with pytest.raises(ValueError, match="checksum"):
        review(bundle)


def test_missing_configuration_rejected(bundle):
    path, _ = first_record(bundle[0])
    path.unlink()
    with pytest.raises(ValueError, match="configuration record files"):
        review(bundle)


def test_duplicate_configuration_id_in_extra_file_rejected(bundle):
    path, row = first_record(bundle[0])
    save(path.with_name("duplicate.json"), row)
    with pytest.raises(ValueError, match="configuration record files"):
        review(bundle)


def test_duplicate_plan_id_rejected_even_in_test_approved_manifest(bundle):
    output = bundle[0]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest["plan"].append(manifest["plan"][0])
    manifest["active_configuration_ids"].append(manifest["plan"][0]["config_id"])
    reanchor_fixture_manifest(bundle, manifest)
    with pytest.raises(ValueError, match="duplicate"):
        review(bundle)


@pytest.mark.parametrize("missing", [False, True])
def test_changed_or_missing_prediction_rejected(bundle, missing):
    output = bundle[0]
    _, row = first_record(output)
    path = output / next(iter(row["output_hashes"]))
    if missing:
        path.unlink()
    else:
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="artifact|prediction"):
        review(bundle)


def test_modified_dataset_rejected(bundle):
    path = bundle[0] / "datasets/wine.npz"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Dataset artifact hash"):
        review(bundle)


def test_source_mismatch_rejected(bundle):
    path = bundle[2] / "src/model.py"
    path.write_bytes(path.read_bytes() + b"\n# changed source\n")
    with pytest.raises(ValueError, match="source snapshot"):
        review(bundle)


def test_untrusted_manifest_rejected(bundle):
    output = bundle[0]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest["untrusted_added_field"] = "changed"
    save(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="trust anchor"):
        review(bundle)


@pytest.mark.parametrize("unsafe", ["../outside", r"C:\outside", r"\\host\share\artifact"])
def test_unsafe_path_rejected_even_in_test_approved_manifest(bundle, unsafe):
    output = bundle[0]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest["artifact_hashes"][unsafe] = "0" * 64
    reanchor_fixture_manifest(bundle, manifest)
    with pytest.raises(ValueError, match="path"):
        review(bundle)


def test_record_and_csv_tampering_cannot_escape_trusted_manifest_hash(bundle):
    output = bundle[0]
    path, row = first_record(output)
    old = row["record_checksum"]
    row["metrics"]["ARI"] = 0.123
    row["record_checksum"] = digest({k: v for k, v in row.items() if k != "record_checksum"})
    save(path, row)
    table = output / "all_runs.csv"
    table.write_text(table.read_text(encoding="utf-8").replace(old, row["record_checksum"]), encoding="utf-8")
    with pytest.raises(ValueError, match="Artifact hash mismatch: all_runs.csv"):
        review(bundle)


def test_absent_independent_record_binding_fails_closed(bundle):
    output = bundle[0]
    table = output / "all_runs.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        names, rows = reader.fieldnames, list(reader)
    names.remove("record_checksum")
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest["artifact_hashes"]["all_runs.csv"] = file_digest(table)
    reanchor_fixture_manifest(bundle, manifest)
    with pytest.raises(ValueError, match="trust gap"):
        review(bundle)


def test_candidate_checks_never_approve_a_new_anchor(bundle):
    output, repo, producer = bundle
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest["candidate_annotation"] = "proposed retrospective review"
    save(output / "manifest.json", manifest)
    registry = repo / "references/historical_runs.json"
    original_registry = registry.read_bytes()
    proposed = {"manifest_sha256": file_digest(output / "manifest.json"),
                "implementation_sha256": manifest["implementation"]["sha256"],
                "source_revision": "test-only", "experiment": "EXP06"}
    result = validate_historical_candidate(output, producer, repo, proposed_anchor=proposed)
    assert result["candidate_checks_passed"] and result["approval_required"]
    assert not result["valid"] and result["trust_status"] == "PROPOSED_NOT_APPROVED"
    with pytest.raises(ValueError, match="trust anchor"):
        review(bundle)
    assert registry.read_bytes() == original_registry
