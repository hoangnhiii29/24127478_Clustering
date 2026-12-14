"""Historical review requires source bytes, trusted manifest, config/data/assets."""
import json
from pathlib import Path
import pytest
from src.provenance import (digest, file_digest, import_closure, layered_identity,
                            review_run, source_identity, verify_source, validate_layered)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def historical(tmp_path):
    producer = tmp_path / "producer"
    for rel in ("src/__init__.py", "src/algorithm.py", "experiments/__init__.py"):
        path = producer / rel; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("# historical\n")
    identity = source_identity(producer, {"numpy": "recorded", "scipy": "recorded", "scikit-learn": "recorded"})
    repo, output = tmp_path / "repository", tmp_path / "run"
    output.mkdir(); (output / "arrays").mkdir(); (output / "arrays/x.npz").write_bytes(b"raw arrays")
    row = {"config_id": "sample", "experiment": "EXP05A", "status": "completed",
           "output_hashes": {r"arrays\x.npz": file_digest(output / "arrays/x.npz")}}
    save(output / "configurations/sample.json", row)
    manifest = {"implementation": identity, "config": {"seed": 42}, "config_hash": digest({"seed": 42}),
                "active_configuration_ids": ["sample"], "artifact_hashes": {
                    r"configurations\sample.json": file_digest(output / "configurations/sample.json"),
                    r"arrays\x.npz": file_digest(output / "arrays/x.npz")}}
    save(output / "manifest.json", manifest)
    save(repo / "references/historical_runs.json", {"runs": {file_digest(output / "manifest.json"):
        {"implementation_sha256": identity["sha256"], "source_revision": "trusted-revision"}}})
    return producer, repo, output, manifest


def test_review_reads_legacy_windows_paths_without_mutating_evidence(historical):
    producer, repo, output, manifest = historical
    original = (output / "manifest.json").read_bytes()
    result = review_run(output, producer, repo)
    assert result["valid"] and result["source_kind"] == "historical"
    assert result["producer_fingerprint"] == manifest["implementation"]["sha256"]
    assert (output / "manifest.json").read_bytes() == original


@pytest.mark.parametrize("tamper", ["source", "artifact", "config", "registry", "checkpoint"])
def test_historical_tampering_is_rejected(historical, tamper):
    producer, repo, output, manifest = historical
    if tamper == "source": (producer / "src/algorithm.py").write_text("modified")
    elif tamper == "artifact": (output / "arrays/x.npz").write_bytes(b"modified")
    elif tamper == "checkpoint": (output / "configurations/sample.json").write_text("{}")
    elif tamper == "config":
        manifest["config"]["seed"] = 0; save(output / "manifest.json", manifest)
    else: save(repo / "references/historical_runs.json", {"runs": {}})
    with pytest.raises((ValueError, KeyError)):
        review_run(output, producer, repo)


def test_omitting_shared_module_cannot_hide_source_mismatch(historical):
    producer, _, _, manifest = historical
    recorded = manifest["implementation"]
    del recorded["sources"]["src/algorithm.py"]
    recorded["sha256"] = digest({"sources": recorded["sources"], "packages": recorded["numerical_packages"]})
    with pytest.raises(ValueError): verify_source(recorded, producer)


def test_transitive_closure_includes_shared_modules_deferred_imports_and_initializers():
    closure = import_closure("EXP01")
    for path in ("src/model.py", "src/typicality.py", "src/dependency.py", "src/path_similarity.py",
                 "src/similarity.py", "src/metrics.py", "src/datasets.py", "src/baselines.py",
                 "src/experiment_variants.py", "src/portable_paths.py", "src/provenance.py",
                 "experiments/common.py", "experiments/__init__.py", "src/__init__.py"):
        assert path in closure, path
    assert "experiments/exp06_new_datasets.py" not in closure


def test_new_identity_changes_when_a_transitive_module_changes(tmp_path):
    for rel, text in {"src/__init__.py": "", "src/shared.py": "value=1\n",
                      "experiments/__init__.py": "", "experiments/exp01_synthetic.py": "from src import shared\n"}.items():
        p = tmp_path / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    before = import_closure("EXP01", tmp_path)
    (tmp_path / "src/shared.py").write_text("value=2\n")
    assert import_closure("EXP01", tmp_path) != before


@pytest.mark.parametrize("experiment", ["EXP01", "EXP02", "EXP03", "EXP04", "EXP05", "EXP06"])
def test_all_experiments_include_shared_algorithm_evaluation_and_infrastructure(experiment):
    closure = import_closure(experiment)
    for name in ("src/model.py", "src/dependency.py", "src/typicality.py", "src/path_similarity.py",
                 "src/similarity.py", "src/metrics.py", "src/experiment_store.py", "src/portable_paths.py"):
        assert name in closure
    if experiment == "EXP06":
        assert "src/exp06/datasets.py" in closure and "src/exp06/evaluation.py" in closure
    if experiment == "EXP05":
        assert "src/ablation.py" in closure and "src/ablation_diagnostics.py" in closure


def test_forged_additive_identity_is_rejected_without_relaxing_legacy_source():
    config = {"seed": 42}
    implementation = {"sha256": "legacy-source"}
    manifest = {"implementation": implementation,
                "provenance": layered_identity("EXP01", config, implementation)}
    validate_layered(manifest, "EXP01", config)
    del manifest["provenance"]["experiment_computation"]["sources"]["src/model.py"]
    with pytest.raises(ValueError): validate_layered(manifest, "EXP01", config)


def test_environment_changes_cannot_resume_even_with_same_source_and_packages():
    config = {"seed": 42}; implementation = {"sha256": "source"}
    manifest = {"implementation": implementation, "provenance": layered_identity("EXP01", config, implementation)}
    env = manifest["provenance"]["numerical_environment"]
    env["platform"] = "other numerical platform"
    env["sha256"] = digest({k: v for k, v in env.items() if k != "sha256"})
    with pytest.raises(ValueError, match="Numerical environment changed"):
        validate_layered(manifest, "EXP01", config)
