"""Workflow routing and offline cache/bundle integrity at notebook boundaries."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from scripts import notebook_common, prepare_datasets
from src.notebook_controls import configure_run, prepare_artifacts, prepare_storage
from src.provenance import digest, file_digest, source_identity


NOTEBOOKS = [
    ("01_synthetic_datasets.ipynb", "EXP01"),
    ("02_real_world_benchmark.ipynb", "EXP02"),
    ("03_parameter_sensitivity.ipynb", "EXP03"),
    ("04_original_ablation.ipynb", "EXP04"),
    ("05a_dependency_weighting.ipynb", "EXP05A"),
    ("05b_density_weighting.ipynb", "EXP05B"),
    ("06_new_dataset_evaluation.ipynb", "EXP06"),
]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def settings(tmp_path, experiment, **overrides):
    return {"SOURCE_REF": "", "REPO_URL": "https://example.invalid/repo.git",
            "EXPERIMENT": experiment, "WORKFLOW": "fresh", "RUN_SCOPE": "smoke",
            "BENCHMARK_STAGE": "reported", "RUN_LABEL": "existing_run", "USE_DRIVE": False,
            "OUTPUT_ROOT": str(tmp_path / "store"), "BUNDLE_ID": "",
            "BUNDLE_SOURCE": "file", "BUNDLE_LOCATION": "", **overrides}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))


@pytest.fixture
def adapter_root(tmp_path, monkeypatch):
    """Keep validation evidence under the adapter's declared project root."""
    (tmp_path / "notebooks").mkdir()
    for filename, _ in [("00_algorithm_debug.ipynb", "DEBUG"), *NOTEBOOKS]:
        shutil.copyfile(notebook_common.ROOT / "notebooks" / filename, tmp_path / "notebooks" / filename)
    monkeypatch.setattr(notebook_common, "ROOT", tmp_path)


@pytest.mark.parametrize("filename,experiment", NOTEBOOKS)
@pytest.mark.parametrize("workflow", ["fresh", "resume", "historical_review"])
def test_cli_workflow_wins_over_execution_flags(tmp_path, monkeypatch, adapter_root, filename, experiment, workflow):
    """Exercise the adapter, Cell A and storage guard together; no mock runner fit."""
    captures = []

    def worker(command, **kwargs):
        captures.append(kwargs["env"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(notebook_common.subprocess, "run", worker)
    scope = "core" if experiment.startswith("EXP05") else "full"
    output = tmp_path / "store/existing_run"
    output.mkdir(parents=True)
    field = "scope" if experiment.startswith("EXP05") else "mode" if experiment == "EXP06" else "execution_mode"
    manifest_path = output / "manifest.json"
    save(manifest_path, {field: scope, "stage": "grid", "seed": 42})
    original = manifest_path.read_bytes()
    env = {"TANGO_WORKFLOW_MODE": workflow, "TANGO_EXECUTE_EXPERIMENT": "1",
           "TANGO_EXP05_EXECUTE_SMOKE": "1", "TANGO_EXECUTION_SCOPE": scope,
           "TANGO_EXP06_MODE": scope, "TANGO_BENCHMARK_STAGE": "grid",
           "TANGO_EXPERIMENT_OUTPUT": str(output), "TANGO_EXP06_OUTPUT_DIR": str(output),
           "WANDB_PROJECT": "original-project", "WANDB_ENTITY": "original-team"}
    notebook = notebook_common.ROOT / "notebooks" / filename
    notebook_common.validate_notebooks([notebook], tmp_path / "validation", environment=env)
    controls = json.loads(captures[0]["TANGO_NOTEBOOK_CONFIG"])
    assert controls["WORKFLOW"] == workflow
    assert controls["RUN_SCOPE"] == scope
    if workflow != "historical_review":
        assert Path(controls["OUTPUT_ROOT"]) / controls["RUN_LABEL"] == output
    # Run the actual Cell A with the adapter output; its interactive defaults
    # and fixed experiment identity remain the authority for notebook settings.
    import nbformat
    cell_a = next(cell for cell in nbformat.read(notebook, as_version=4).cells
                  if "tango-control-A" in cell.metadata.get("tags", []))
    os.environ["TANGO_NOTEBOOK_CONFIG"] = captures[0]["TANGO_NOTEBOOK_CONFIG"]
    namespace = {}
    exec(cell_a.source, namespace)
    state = configure_run(tmp_path, False, namespace["_control_settings"], expected_experiment=experiment)
    if workflow == "fresh":
        with pytest.raises(FileExistsError, match="Fresh output already exists"):
            prepare_storage(state)
    else:
        prepare_storage(state)
    assert manifest_path.read_bytes() == original


@pytest.mark.parametrize("filename,experiment", NOTEBOOKS)
def test_explicit_cell_a_controls_are_forwarded_unchanged(tmp_path, monkeypatch, adapter_root, filename, experiment):
    encoded = json.dumps({"WORKFLOW": "resume", "RUN_SCOPE": "smoke", "RUN_LABEL": "chosen"})
    captured = []
    monkeypatch.setattr(notebook_common.subprocess, "run", lambda *a, **kw:
                        captured.append(kw["env"]["TANGO_NOTEBOOK_CONFIG"]) or SimpleNamespace(returncode=0))
    notebook_common.validate_notebooks(["notebooks/" + filename], tmp_path / "validation",
        environment={"TANGO_NOTEBOOK_CONFIG": encoded, "TANGO_WORKFLOW_MODE": "fresh",
                     "TANGO_EXECUTE_EXPERIMENT": "1", "TANGO_EXP06_MODE": "full"})
    assert captured == [encoded]


@pytest.mark.parametrize("filename,experiment", NOTEBOOKS)
def test_legacy_execute_without_explicit_workflow_still_selects_fresh(tmp_path, monkeypatch, adapter_root, filename, experiment):
    captures = []
    monkeypatch.setattr(notebook_common.subprocess, "run", lambda *a, **kw:
                        captures.append(json.loads(kw["env"]["TANGO_NOTEBOOK_CONFIG"]))
                        or SimpleNamespace(returncode=0))
    notebook_common.validate_notebooks(["notebooks/" + filename], tmp_path / "validation",
        environment={"TANGO_EXECUTE_EXPERIMENT": "1", "TANGO_EXECUTION_MODE": "smoke",
                     "TANGO_EXP06_MODE": "smoke"})
    assert captures[0]["WORKFLOW"] == "fresh"


def test_debug_retains_fresh_demo_in_legacy_all_notebook_review(tmp_path, monkeypatch, adapter_root):
    captures = []
    monkeypatch.setattr(notebook_common.subprocess, "run", lambda *a, **kw:
                        captures.append(json.loads(kw["env"]["TANGO_NOTEBOOK_CONFIG"]))
                        or SimpleNamespace(returncode=0))
    notebook_common.validate_notebooks(["notebooks/00_algorithm_debug.ipynb"], tmp_path / "validation",
                                       environment={"TANGO_WORKFLOW_MODE": "historical_review"})
    assert captures[0]["WORKFLOW"] == "fresh"


def inventory(root):
    return {path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def cached_bundle(tmp_path, request):
    """A private cache plus a real, independently anchored strict-review fixture."""
    experiment = request.param
    name = {"EXP01": "synthetic_1", "EXP02": "wdbc", "EXP03": "wdbc", "EXP04": "heartEW"}[experiment]
    relative = "Synthetic/DS1.txt" if name == "synthetic_1" else f"Real-world/{name}.txt"
    payload = b"1 2 0\n3 4 1\n"
    asset = tmp_path / "data/official" / relative
    asset.parent.mkdir(parents=True)
    asset.write_bytes(payload)
    url = (f"https://raw.githubusercontent.com/SWJTU-ML/TANGO_code/{prepare_datasets.REVISION}/"
           "Datasets/" + relative)
    registry = tmp_path / "references/dataset_manifest.csv"
    registry.parent.mkdir()
    row = {"dataset": name, "file_path": "data/official/" + relative,
           "version": prepare_datasets.REVISION, "sha256": hashlib.sha256(payload).hexdigest(),
           "download_url": url}
    with registry.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    entry = {"path": "Datasets/" + relative, "type": "blob", "size": len(payload),
             "sha": prepare_datasets.blob_hash(payload)}
    save(asset.parents[1] / "source_tree.json", {"revision": prepare_datasets.REVISION,
         "api": prepare_datasets.API, "assets": [entry]})
    receipt = {"path": relative, "revision": prepare_datasets.REVISION, "url": url,
               "sha256": row["sha256"], "git_blob_sha1": entry["sha"], "bytes": len(payload),
               "verified_at_utc": "original timestamp"}
    save(tmp_path / "data/official/download_manifest.json", [receipt])
    values = settings(tmp_path, experiment, WORKFLOW="historical_review")
    extraction = tmp_path / "store/_artifacts" / (experiment.lower() + "_full_" + "a" * 12)
    output, producer = extraction / "run", extraction / "source"
    (producer / "src").mkdir(parents=True)
    (producer / "src/algorithm.py").write_text("# exact recorded producer\n", encoding="utf-8")
    identity = source_identity(producer, {"numpy": "recorded"})
    computation = {"dataset": name, "dataset_checksum": row["sha256"], "preprocessing": "fixture",
                   "algorithm": "TANGO", "variant": "TANGO", "parameters": {"k": 2},
                   "seed": 42, "implementation": identity["sha256"], "native_thread_limit": 1}
    cid = digest({"experiment": experiment, "scope": "full", "stage": "reported",
                  "computation": computation, "execution_settings": {"max_memory_gb": 2.0}})
    record = {**computation, "config_id": cid, "computation_id": digest(computation), "status": "completed",
              "dataset_metadata": {"file_path": row["file_path"], "file_sha256": row["sha256"],
                                   "preprocessing": "fixture"}}
    record_path = output / "configurations" / (cid + ".json")
    save(record_path, record)
    manifest = {"experiment": experiment, "execution_mode": "full", "stage": "reported", "seed": 42,
                "implementation": identity, "active_configuration_ids": [cid],
                "artifact_hashes": {"configurations/" + cid + ".json": file_digest(record_path)}}
    save(output / "manifest.json", manifest)
    save(tmp_path / "references/historical_runs.json", {"runs": {file_digest(output / "manifest.json"):
        {"experiment": experiment, "implementation_sha256": identity["sha256"], "source_revision": "test-only"}}})
    item = {"bundle_id": experiment.lower() + "_full", "sha256": "a" * 64, "filename": "bundle.tar.gz",
            "run_root_relative": "run", "source_root_relative": "source",
            "manifest_sha256": file_digest(output / "manifest.json")}
    # EXP02 selects its reported bundle by default.
    if experiment == "EXP02":
        item["bundle_id"] = "exp02_reported"
        renamed = extraction.with_name("exp02_reported_" + "a" * 12)
        extraction.rename(renamed)
        output, producer = renamed / "run", renamed / "source"
    save(tmp_path / "reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json", {"bundles": [item]})
    return SimpleNamespace(root=tmp_path, experiment=experiment, name=name, asset=asset,
                           payload=payload, receipt=receipt, values=values, output=output, producer=producer)


def offline(monkeypatch):
    calls = []

    def unavailable(url):
        calls.append(url)
        raise URLError("simulated offline connection")

    monkeypatch.setattr(prepare_datasets, "fetch", unavailable)
    return calls


@pytest.mark.parametrize("cached_bundle", ["EXP01", "EXP02", "EXP03", "EXP04"], indirect=True)
def test_offline_historical_review_uses_verified_cache_and_bundle(cached_bundle, monkeypatch):
    fixture = cached_bundle
    calls = offline(monkeypatch)
    before = inventory(fixture.root)
    state = configure_run(fixture.root, False, fixture.values, expected_experiment=fixture.experiment)
    assert os.environ["TANGO_PREPARE_DATA"] == "0"
    prepare_storage(state)
    assert prepare_artifacts(fixture.root, state) == fixture.output
    # Repeated cached review repeats real source/artifact/data validation.
    assert prepare_artifacts(fixture.root, state) == fixture.output
    assert calls == []
    assert inventory(fixture.root) == before


@pytest.mark.parametrize("cached_bundle", ["EXP01", "EXP02", "EXP03", "EXP04"], indirect=True)
def test_offline_missing_cache_fails_clearly_without_rewriting_evidence(cached_bundle, monkeypatch):
    fixture = cached_bundle
    fixture.asset.unlink()
    calls = offline(monkeypatch)
    before = inventory(fixture.root)
    state = configure_run(fixture.root, False, fixture.values, expected_experiment=fixture.experiment)
    with pytest.raises(RuntimeError, match="Missing dataset .*network unavailable.*Restore the exact verified cache"):
        prepare_artifacts(fixture.root, state)
    assert calls == [fixture.receipt["url"]]  # No unnecessary GitHub tree request.
    assert inventory(fixture.root) == before


@pytest.mark.parametrize("cached_bundle", ["EXP01", "EXP02", "EXP03", "EXP04"], indirect=True)
@pytest.mark.parametrize("recompute_receipt", [False, True])
def test_offline_modified_cache_is_rejected_without_repair(cached_bundle, monkeypatch, recompute_receipt):
    fixture = cached_bundle
    fixture.asset.write_bytes(b"altered data\n")
    if recompute_receipt:
        receipt = {**fixture.receipt, "sha256": file_digest(fixture.asset),
                   "git_blob_sha1": prepare_datasets.blob_hash(fixture.asset.read_bytes()),
                   "bytes": fixture.asset.stat().st_size}
        save(fixture.root / "data/official/download_manifest.json", [receipt])
    calls = offline(monkeypatch)
    before = inventory(fixture.root)
    state = configure_run(fixture.root, False, fixture.values, expected_experiment=fixture.experiment)
    with pytest.raises(ValueError, match="checksum mismatch|provenance mismatch"):
        prepare_artifacts(fixture.root, state)
    assert calls == []
    assert inventory(fixture.root) == before


@pytest.mark.parametrize("cached_bundle", ["EXP01"], indirect=True)
@pytest.mark.parametrize("tamper", ["manifest", "source", "record"])
def test_cached_offline_bundle_still_requires_strict_provenance(cached_bundle, monkeypatch, tamper):
    fixture = cached_bundle
    if tamper == "manifest":
        (fixture.output / "manifest.json").write_text("{}", encoding="utf-8")
    elif tamper == "source":
        (fixture.producer / "src/algorithm.py").write_text("# modified\n", encoding="utf-8")
    else:
        record_path = next((fixture.output / "configurations").glob("*.json"))
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["seed"] = 7
        save(record_path, record)
    calls = offline(monkeypatch)
    before = inventory(fixture.root)
    state = configure_run(fixture.root, False, fixture.values, expected_experiment=fixture.experiment)
    with pytest.raises(ValueError, match="Manifest|source snapshot|Artifact hash"):
        prepare_artifacts(fixture.root, state)
    assert calls == []
    assert inventory(fixture.root) == before


@pytest.mark.parametrize("cached_bundle", ["EXP01"], indirect=True)
def test_missing_asset_downloads_only_its_pinned_payload(cached_bundle, monkeypatch):
    fixture = cached_bundle
    fixture.asset.unlink()
    calls = []
    monkeypatch.setattr(prepare_datasets, "fetch", lambda url: calls.append(url) or fixture.payload)
    state = configure_run(fixture.root, False, fixture.values, expected_experiment=fixture.experiment)
    assert prepare_artifacts(fixture.root, state) == fixture.output
    assert fixture.asset.read_bytes() == fixture.payload
    assert calls == [fixture.receipt["url"]]


@pytest.mark.parametrize("cached_bundle", ["EXP01"], indirect=True)
def test_downloaded_payload_is_verified_before_installation(cached_bundle, monkeypatch):
    fixture = cached_bundle
    fixture.asset.unlink()
    before = inventory(fixture.root)
    monkeypatch.setattr(prepare_datasets, "fetch", lambda url: b"incorrect download")
    with pytest.raises(ValueError, match="Dataset checksum mismatch"):
        prepare_datasets.ensure_datasets(fixture.root)
    assert inventory(fixture.root) == before


@pytest.mark.parametrize("cached_bundle", ["EXP01"], indirect=True)
def test_missing_download_receipt_is_rebuilt_from_verified_cached_bytes(cached_bundle, monkeypatch):
    fixture = cached_bundle
    (fixture.root / "data/official/download_manifest.json").unlink()
    calls = offline(monkeypatch)
    result = prepare_datasets.ensure_datasets(fixture.root)
    assert result[0]["sha256"] == fixture.receipt["sha256"]
    assert calls == []
    assert fixture.asset.read_bytes() == fixture.payload


@pytest.mark.parametrize("cached_bundle", ["EXP01"], indirect=True)
def test_unreferenced_missing_assets_do_not_trigger_network(cached_bundle, monkeypatch):
    fixture = cached_bundle
    path = fixture.root / "references/dataset_manifest.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    extra = {**rows[0], "dataset": "synthetic_2", "file_path": "data/official/Synthetic/DS2.txt",
             "download_url": rows[0]["download_url"].replace("DS1.txt", "DS2.txt")}
    with path.open("a", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=list(extra)).writerow(extra)
    calls = offline(monkeypatch)
    state = configure_run(fixture.root, False, fixture.values, expected_experiment=fixture.experiment)
    assert prepare_artifacts(fixture.root, state) == fixture.output
    assert calls == []


@pytest.mark.parametrize("cached_bundle", ["EXP01"], indirect=True)
def test_missing_source_provenance_offline_reports_resource(cached_bundle, monkeypatch):
    fixture = cached_bundle
    (fixture.root / "data/official/source_tree.json").unlink()
    calls = offline(monkeypatch)
    before = inventory(fixture.root)
    with pytest.raises(RuntimeError, match="Missing pinned dataset source provenance.*network unavailable"):
        prepare_datasets.ensure_datasets(fixture.root)
    assert calls == [prepare_datasets.API]
    assert inventory(fixture.root) == before


@pytest.mark.parametrize("cached_bundle", ["EXP01"], indirect=True)
def test_modified_source_revision_is_not_replaced_by_network(cached_bundle, monkeypatch):
    fixture = cached_bundle
    path = fixture.root / "data/official/source_tree.json"
    tree = json.loads(path.read_text(encoding="utf-8"))
    tree["revision"] = "changed"
    save(path, tree)
    calls = offline(monkeypatch)
    before = inventory(fixture.root)
    with pytest.raises(ValueError, match="source identity mismatch"):
        prepare_datasets.ensure_datasets(fixture.root)
    assert calls == []
    assert inventory(fixture.root) == before
