"""Workflow controls preserve results, scope identities and artifact trust."""

import hashlib
import json
import os
from pathlib import Path

import nbformat
import pytest

from src.notebook_controls import configure_run, prepare_artifacts, prepare_storage, summarize_run


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    return {"SOURCE_REF": "", "REPO_URL": "https://example.com/repo.git",
            "EXPERIMENT": "EXP01", "WORKFLOW": "fresh", "RUN_SCOPE": "smoke",
            "BENCHMARK_STAGE": "reported", "RUN_LABEL": "test_run", "USE_DRIVE": False,
            "OUTPUT_ROOT": "", "BUNDLE_ID": "", "BUNDLE_SOURCE": "file", "BUNDLE_LOCATION": "",
            "WANDB_PROJECT": "chosen-project", "WANDB_ENTITY": "chosen-team"}


def state_for(tmp_path, settings, **overrides):
    values = {**settings, "OUTPUT_ROOT": str(tmp_path / "outputs"), **overrides}
    return configure_run(tmp_path, False, values, expected_experiment=values["EXPERIMENT"])


def test_fresh_preserves_existing_output_and_does_not_create_empty_run(tmp_path, settings):
    state = state_for(tmp_path, settings)
    prepare_storage(state)
    assert not state["RUN_OUTPUT"].exists()
    assert (state["TRACKING_ROOT"] / "data").is_dir()
    state["RUN_OUTPUT"].mkdir()
    sentinel = state["RUN_OUTPUT"] / "original.txt"
    sentinel.write_text("preserve me")
    with pytest.raises(FileExistsError, match="RUN_LABEL"):
        prepare_storage(state)
    assert sentinel.read_text() == "preserve me"


def test_new_controls_clear_previous_study_overrides_and_keep_offline(tmp_path, settings):
    os.environ.update(TANGO_RUN_DIR="old_review", TANGO_EXP06_DATASETS="optdigits",
                      TANGO_EXP05_EXECUTE_SMOKE="1", WANDB_MODE="online")
    state = state_for(tmp_path, settings)
    assert not any(key in os.environ for key in ("TANGO_RUN_DIR", "TANGO_EXP06_DATASETS", "TANGO_EXP05_EXECUTE_SMOKE"))
    assert os.environ["WANDB_MODE"] == os.environ["TANGO_WANDB_MODE"] == "offline"
    assert os.environ["TANGO_EXPERIMENT_OUTPUT"] == str(state["RUN_OUTPUT"])


@pytest.mark.parametrize("experiment,scope", [("DEBUG", "full"), ("EXP05A", "full"), ("EXP01", "core")])
def test_scope_validation(tmp_path, settings, experiment, scope):
    with pytest.raises(ValueError, match="RUN_SCOPE"):
        state_for(tmp_path, settings, EXPERIMENT=experiment, RUN_SCOPE=scope)


def test_debug_requires_fresh_and_experiment_identity_cannot_be_overridden(tmp_path, settings):
    with pytest.raises(ValueError, match="DEBUG"):
        state_for(tmp_path, settings, EXPERIMENT="DEBUG", WORKFLOW="resume")
    with pytest.raises(ValueError, match="EXPERIMENT"):
        configure_run(tmp_path, False, settings, expected_experiment="EXP02")


@pytest.mark.parametrize("field,value,match", [("execution_mode", "full", "RUN_SCOPE"),
                                              ("stage", "grid", "BENCHMARK_STAGE")])
def test_resume_rejects_scope_or_stage_changes_without_touching_manifest(tmp_path, settings, field, value, match):
    state = state_for(tmp_path, settings, EXPERIMENT="EXP02", WORKFLOW="resume")
    state["RUN_OUTPUT"].mkdir(parents=True)
    manifest = {"execution_mode": "smoke", "stage": "reported", field: value}
    path = state["RUN_OUTPUT"] / "manifest.json"
    path.write_text(json.dumps(manifest))
    original = path.read_bytes()
    with pytest.raises(ValueError, match=match):
        prepare_storage(state)
    assert path.read_bytes() == original


def test_fresh_and_resume_skip_artifact_downloads(tmp_path, settings, monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected download"))
    for workflow in ("fresh", "resume"):
        state = state_for(tmp_path, settings, WORKFLOW=workflow)
        assert prepare_artifacts(tmp_path, state) == state["RUN_OUTPUT"]
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("experiment,field", [("EXP01", "execution_mode"), ("EXP05A", "scope"), ("EXP06", "mode")])
def test_compatible_resume_accepts_original_family_scope_without_rewriting(tmp_path, settings, experiment, field):
    state = state_for(tmp_path, settings, EXPERIMENT=experiment, WORKFLOW="resume")
    state["RUN_OUTPUT"].mkdir(parents=True)
    path = state["RUN_OUTPUT"] / "manifest.json"
    path.write_text(json.dumps({field: "smoke"}))
    original = path.read_bytes()
    prepare_storage(state)
    assert path.read_bytes() == original


def test_exp06_validator_options_remain_explicit_while_interactive_defaults_stay_offline(tmp_path, settings):
    state_for(tmp_path, settings, EXPERIMENT="EXP06", EXP06_DATASETS="wine", EXP06_WANDB_MODE="disabled")
    assert os.environ["TANGO_EXP06_DATASETS"] == "wine"
    assert os.environ["TANGO_EXP06_WANDB_MODE"] == "disabled"
    state_for(tmp_path, settings, EXPERIMENT="EXP06")
    assert "TANGO_EXP06_DATASETS" not in os.environ
    assert os.environ["TANGO_EXP06_WANDB_MODE"] == "offline"


def test_cached_historical_bundle_is_revalidated_and_manifest_anchor_is_enforced(tmp_path, settings, monkeypatch):
    from src import provenance
    state = state_for(tmp_path, settings, WORKFLOW="historical_review")
    index_dir = tmp_path / "reports/release_preparation"
    index_dir.mkdir(parents=True)
    extraction = state["STORE_ROOT"] / "_artifacts/exp01_full_aaaaaaaaaaaa"
    run = extraction / "run"
    run.mkdir(parents=True)
    manifest = run / "manifest.json"
    manifest.write_text('{"execution_mode":"full"}')
    item = {"bundle_id": "exp01_full", "sha256": "a" * 64, "filename": "bundle.tar.gz",
            "run_root_relative": "run", "source_root_relative": "source",
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (index_dir / "ARTIFACT_BUNDLE_INDEX.json").write_text(json.dumps({"bundles": [item]}))
    calls = []
    monkeypatch.setattr(provenance, "review_run", lambda *a: calls.append(a) or {"valid": True})
    assert prepare_artifacts(tmp_path, state) == run
    assert prepare_artifacts(tmp_path, state) == run
    assert len(calls) == 2
    manifest.write_text("tampered")
    with pytest.raises(ValueError, match="Manifest"):
        prepare_artifacts(tmp_path, state)
    assert manifest.read_text() == "tampered"
    assert len(calls) == 2


def test_summary_reads_actual_wandb_binaries_and_counts_without_writing(tmp_path, settings):
    state = state_for(tmp_path, settings)
    output = state["RUN_OUTPUT"]
    output.mkdir(parents=True)
    (output / "results.csv").write_text("status\ncompleted\ninvalid\ncompleted\n")
    binary = output / "wandb/offline-run-example/run-example.wandb"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"offline")
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    summary = summarize_run(state)
    assert summary["counts"] == {"completed": 2, "invalid": 1}
    assert summary["offline_binaries"] == [{"path": str(binary.resolve()), "bytes": 7}]
    assert {p: p.read_bytes() for p in output.rglob("*") if p.is_file()} == before


def test_all_notebooks_embed_controls_with_the_correct_fixed_identity(monkeypatch):
    monkeypatch.delenv("TANGO_NOTEBOOK_CONFIG", raising=False)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    expected = ("DEBUG", "EXP01", "EXP02", "EXP03", "EXP04", "EXP05A", "EXP05B", "EXP06")
    for path, experiment in zip(sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb")), expected):
        nb = nbformat.read(path, as_version=4)
        cells = {tag.removeprefix("tango-control-"): cell for cell in nb.cells
                 for tag in cell.metadata.get("tags", []) if tag.startswith("tango-control-")}
        namespace = {}
        exec(cells["A"].source, namespace)
        values = namespace["_control_settings"]
        assert values["EXPERIMENT"] == experiment
        assert values["WORKFLOW"] == "fresh" and values["RUN_SCOPE"] == "smoke"
        assert f'expected_experiment="{experiment}"' in cells["B"].source
        assert list(cells) == ["A", "B", "setup", "C", "D", "E"]
