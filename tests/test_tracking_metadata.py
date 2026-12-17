"""Presentation contracts use actual plans and never become scientific inputs."""

import copy
import json
import os
from pathlib import Path

import pytest

from experiments.common import configurations
from src.experiment_store import stable_digest
from src.notebook_controls import configure_run
from src.wandb_tracking import (DEFAULT_ENTITY, FRESH_PROJECT, SCOPES,
                                tracking_metadata)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items()
                                       if not k.startswith(("TANGO_", "WANDB_"))})


@pytest.mark.parametrize("experiment", ["EXP01", "EXP02", "EXP03", "EXP04"])
@pytest.mark.parametrize("scope", ["smoke", "full"])
def test_actual_configuration_names_are_deterministic_distinct_and_preserve_inputs(experiment, scope):
    names = []
    for stage in (["reported", "grid"] if experiment == "EXP02" else ["reported"]):
        for spec in configurations(experiment, scope, stage):
            record = {**spec, "experiment": experiment, "execution_mode": scope,
                      "seed": 42, "config_id": stable_digest([experiment, scope, stage, spec])}
            original = copy.deepcopy(record)
            metadata = tracking_metadata(experiment, scope, record=record, stage=stage,
                                         run_label="campaign_a", platform="local")
            assert metadata == tracking_metadata(experiment, scope, record=record, stage=stage,
                                                  run_label="campaign_a", platform="local")
            assert metadata.name.startswith(experiment + "_" + scope + "_")
            assert metadata.group == experiment + "_" + scope + ("_" + stage if experiment == "EXP02" else "")
            assert metadata.job_type == "configuration"
            assert {experiment.lower(), scope, "configuration", "local"} <= set(metadata.tags)
            assert len(metadata.name) <= 255
            assert record == original and stable_digest(record) == stable_digest(original)
            names.append(metadata.name)
    assert len(names) == len(set(names))


@pytest.mark.parametrize("experiment,study", [("EXP05A", "DependencyWeight"), ("EXP05B", "DensityWeight")])
@pytest.mark.parametrize("scope", ["smoke", "core", "extended"])
def test_study_names_cover_the_entire_study(experiment, study, scope):
    metadata = tracking_metadata(experiment, scope, identity="a" * 64)
    assert metadata.name.startswith(f"{experiment}_{scope}_{study}_")
    assert metadata.group == experiment + "_" + scope
    assert metadata.job_type == "ablation-study"
    assert "study" in metadata.tags and "ablation" in metadata.tags
    assert not ({"rank", "similarity", "uniform", "density", "no-density"} & set(metadata.tags))


@pytest.mark.parametrize("scope", ["smoke", "full"])
def test_batch_names_do_not_imply_one_dataset_or_method(scope):
    metadata = tracking_metadata("EXP06", scope, identity="b" * 16)
    assert metadata.name.startswith(f"EXP06_{scope}_BenchmarkBatch_")
    assert metadata.job_type == "benchmark-batch"
    assert "batch" in metadata.tags and "evaluation" in metadata.tags
    assert "tango" not in metadata.tags and "wine" not in metadata.tags


def test_debug_and_exp04_verified_variant_names():
    row = dict(dataset="synthetic_1", algorithm="TANGO", parameters={"k": 20}, seed=42, config_id="a" * 64)
    metadata = tracking_metadata("DEBUG", "smoke", record=row)
    assert metadata.name.startswith("DEBUG_smoke_synthetic-1_TANGO_k20_seed42_")
    assert metadata.group == "DEBUG_smoke" and metadata.job_type == "debug"
    row.update(variant="TANGO-a")
    metadata = tracking_metadata("EXP04", "full", record=row)
    assert "TANGO-a" in metadata.name and "tango-a" in metadata.tags


@pytest.mark.parametrize("experiment,scope", [("DEBUG", "full"), ("EXP05A", "full"),
                                             ("EXP01", "core"), ("EXP06", "resume")])
def test_invalid_or_resume_scopes_are_never_guessed(experiment, scope):
    with pytest.raises(ValueError):
        tracking_metadata(experiment, scope, identity="a" * 64)


@pytest.mark.parametrize("kwargs", [{}, {"record": {"dataset": "wdbc"}},
    {"record": {"experiment": "EXP03"}}, {"record": {"execution_mode": "full"}}])
def test_missing_and_conflicting_metadata_is_rejected(kwargs):
    with pytest.raises(ValueError):
        tracking_metadata("EXP01", "smoke", **kwargs)


@pytest.mark.parametrize("stage,record_stage", [(None, None), ("grid", "reported"), ("other", None)])
def test_exp02_requires_unambiguous_stage(stage, record_stage):
    with pytest.raises(ValueError):
        tracking_metadata("EXP02", "full", stage=stage,
            record={"protocol_stage": record_stage}, identity="a" * 64)


def test_discriminators_resolve_slug_collisions_and_repeated_execution_labels():
    base = dict(dataset="MNIST (AE)", algorithm="TANGO", parameters={"k": 33}, seed=42)
    a = tracking_metadata("EXP02", "full", stage="reported", record=base, identity="a" * 64, run_label="run_a")
    b = tracking_metadata("EXP02", "full", stage="reported", record={**base, "dataset": "MNIST-AE"},
                          identity="b" * 64, run_label="run_a")
    c = tracking_metadata("EXP02", "full", stage="reported", record=base, identity="a" * 64, run_label="run_b")
    assert len({a.name, b.name, c.name}) == 3
    long_a = tracking_metadata("EXP05A", "core", identity="a" * 64, run_label="x" * 150 + "a")
    long_b = tracking_metadata("EXP05A", "core", identity="a" * 64, run_label="x" * 150 + "b")
    assert long_a.name != long_b.name and len(long_a.name) <= 255
    observation_a = tracking_metadata("EXP02", "full", stage="reported", record=base,
        identity="a" * 64, run_label="run_a", observation="c" * 64)
    observation_b = tracking_metadata("EXP02", "full", stage="reported", record=base,
        identity="a" * 64, run_label="run_a", observation="d" * 64)
    assert observation_a.name != observation_b.name


def test_platform_tags_require_explicit_execution_context(monkeypatch):
    assert "colab" not in tracking_metadata("EXP06", "full", identity="a" * 16).tags
    monkeypatch.setenv("TANGO_EXECUTION_PLATFORM", "colab")
    assert "colab" in tracking_metadata("EXP06", "full", identity="a" * 16).tags
    with pytest.raises(ValueError):
        tracking_metadata("EXP06", "full", identity="a" * 16, platform="unknown")


def controls(tmp_path, **overrides):
    values = dict(SOURCE_REF="", REPO_URL="https://example.invalid/repo", EXPERIMENT="EXP01",
        WORKFLOW="fresh", RUN_SCOPE="smoke", BENCHMARK_STAGE="reported", RUN_LABEL="campaign_a",
        USE_DRIVE=False, OUTPUT_ROOT=str(tmp_path), BUNDLE_ID="", BUNDLE_SOURCE="file", BUNDLE_LOCATION="",
        WANDB_MODE="offline", WANDB_PROJECT="", WANDB_ENTITY="")
    values.update(overrides)
    return configure_run(tmp_path, False, values, expected_experiment="EXP01")


def test_fresh_defaults_are_central_and_cache_is_scoped_to_campaign(tmp_path):
    state = controls(tmp_path)
    assert state["WANDB_PROJECT"] == FRESH_PROJECT
    assert state["WANDB_ENTITY"] == DEFAULT_ENTITY
    assert os.environ["TANGO_EXECUTION_PLATFORM"] == "local"
    assert Path(os.environ["TANGO_REPRODUCTION_CACHE_ROOT"]) == tmp_path
    assert SCOPES["EXP05A"] == {"smoke", "core", "extended"}


def test_resume_recovers_old_destination_without_redirecting_or_changing_evidence(tmp_path):
    folder = tmp_path / "_tracking/campaign_a"
    folder.mkdir(parents=True)
    receipt = folder / "setup_original.json"
    payload = json.dumps({"project": "tango_reproduction", "entity": "original-team"}).encode()
    receipt.write_bytes(payload)
    state = controls(tmp_path, WORKFLOW="resume")
    assert state["WANDB_PROJECT"] == "tango_reproduction" and state["WANDB_ENTITY"] == "original-team"
    assert receipt.read_bytes() == payload
    with pytest.raises(ValueError, match="original"):
        controls(tmp_path, WORKFLOW="resume", WANDB_PROJECT=FRESH_PROJECT)


def test_legacy_resume_with_no_destination_requires_explicit_original_project(tmp_path):
    with pytest.raises(ValueError, match="original explicit"):
        controls(tmp_path, WORKFLOW="resume")
    assert controls(tmp_path, WORKFLOW="resume", WANDB_PROJECT="tango_reproduction")["WANDB_PROJECT"] == "tango_reproduction"


def test_historical_review_does_not_select_fresh_project(tmp_path):
    state = controls(tmp_path, WORKFLOW="historical_review")
    assert state["WANDB_PROJECT"] != FRESH_PROJECT
