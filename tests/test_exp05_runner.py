"""Fast integration checks for EXP05 control boundaries and resume provenance."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import exp05_ablation as runner
from src import ablation_artifacts
from src.experiment_store import digest_file, save_json


@pytest.fixture
def run_setup(tmp_path, monkeypatch):
    config = {"schema_version": 1, "scope": "smoke", "protocol_version": "test",
        "dataset_seeds": [721], "algorithm_seeds": [42], "bootstrap_seed": 9,
        "k_values": [8], "n_per_cluster": 24, "n_clusters": 2,
        "aggregation_normalization": "global_max", "max_memory_gb": .1,
        "A": {"variants": ["rank", "similarity", "uniform_matched", "uniform"],
              "datasets": [{"family": "gaussian", "density_ratio": 4}]},
        "B": {"variants": ["density", "no_density"],
              "datasets": [{"family": "bridge", "bridge_ratio": .1}]}}
    config_path = tmp_path / "config.json"
    save_json(config_path, config)
    monkeypatch.setattr(runner, "implementation_version", lambda: {"sha256": "test-source"})
    monkeypatch.setattr(runner, "environment_metadata", lambda: {"native_thread_limit": 1})
    monkeypatch.setattr(ablation_artifacts, "generate_artifacts", lambda *args: None)
    calls = {"prepare": [], "seek": [], "finish": []}
    prepare, seek, finish = runner.prepare_upstream, runner.seek_modes, runner.finish_aggregation

    def prepare_spy(X, k):
        assert isinstance(X, np.ndarray) and X.ndim == 2
        calls["prepare"].append((X.copy(), k))
        return prepare(X, k)

    def seek_spy(upstream, dependency_weighting="rank"):
        calls["seek"].append((id(upstream), dependency_weighting))
        return seek(upstream, dependency_weighting)

    def finish_spy(stage, *args, **kwargs):
        calls["finish"].append((id(stage), kwargs["density_weighted"]))
        return finish(stage, *args, **kwargs)

    monkeypatch.setattr(runner, "prepare_upstream", prepare_spy)
    monkeypatch.setattr(runner, "seek_modes", seek_spy)
    monkeypatch.setattr(runner, "finish_aggregation", finish_spy)
    args = SimpleNamespace(output=str(tmp_path / "run"), config=str(config_path),
        mode="smoke", study="all", max_configurations=None, time_budget_seconds=None,
        retry_failed=False, wandb="disabled", wandb_project=None, wandb_entity=None)
    return args, calls, config


def saved_records(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    return manifest, [json.loads((output / "configurations" / (key + ".json")).read_text(
        encoding="utf-8")) for key in manifest["active_configuration_ids"]]


def test_shared_stage_boundaries_follow_the_ablated_component(run_setup):
    args, calls, _ = run_setup
    assert runner.execute(args) == 0
    assert len(calls["prepare"]) == 2  # one dataset realization for A and one for B
    assert [strategy for _, strategy in calls["seek"]] == [
        "rank", "similarity", "uniform_matched", "uniform", "rank"]
    assert len(calls["finish"]) == 6
    assert calls["finish"][-1][0] == calls["finish"][-2][0]  # exact B stage reuse
    assert calls["finish"][-2][1] is True and calls["finish"][-1][1] is False
    manifest, rows = saved_records(args.output)
    assert len(rows) == manifest["planned_configurations"] == 6
    by_study = {study: [r for r in rows if r["experiment"] == study]
                for study in ("EXP05A", "EXP05B")}
    for study, selected in by_study.items():
        assets = [dict(np.load(Path(args.output) / "arrays" / (r["config_id"] + ".npz"),
                               allow_pickle=False)) for r in selected]
        shared = ("A_data", "A_indices", "A_indptr", "rho", "leaders", "ranks")
        if study == "EXP05B":
            shared += ("weights", "typicality", "parents", "modes", "sub_labels")
        for asset in assets[1:]:
            for key in shared:
                np.testing.assert_array_equal(asset[key], assets[0][key])
        if study == "EXP05A":
            assert not np.array_equal(assets[0]["typicality"], assets[-1]["typicality"])
    for row in by_study["EXP05B"]:
        assert row["n_evaluated"] == 48
        assert row["n_samples"] > row["n_evaluated"]


def test_unchanged_resume_performs_zero_fits_and_preserves_raw_artifacts(run_setup):
    args, calls, _ = run_setup
    runner.execute(args)
    manifest, rows = saved_records(args.output)
    hashes = {key: value for key, value in manifest["artifact_hashes"].items()
              if key.startswith("arrays/")}
    before = {key: len(value) for key, value in calls.items()}
    args.mode = "resume"
    assert runner.execute(args) == 0
    assert before == {key: len(value) for key, value in calls.items()}
    new_manifest, new_rows = saved_records(args.output)
    assert new_rows == rows
    assert hashes == {key: new_manifest["artifact_hashes"][key] for key in hashes}
    for relative, checksum in hashes.items():
        assert digest_file(Path(args.output) / relative) == checksum


def test_changed_source_rejected_before_checkpoint_writes(run_setup, monkeypatch):
    args, _, _ = run_setup
    args.max_configurations = 0
    runner.execute(args)
    before = {p: p.read_bytes() for p in Path(args.output).rglob("*.json")}
    monkeypatch.setattr(runner, "implementation_version", lambda: {"sha256": "different"})
    args.mode = "resume"
    with pytest.raises(ValueError, match="Source/packages changed"):
        runner.execute(args)
    assert all(path.read_bytes() == contents for path, contents in before.items())


def test_changed_frozen_config_hash_rejected_before_writes(run_setup):
    args, _, _ = run_setup
    args.max_configurations = 0
    runner.execute(args)
    path = Path(args.output) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["config"]["k_values"] = [9]
    save_json(path, manifest)
    corrupted = path.read_bytes()
    args.mode = "resume"
    with pytest.raises(ValueError, match="(?i)config|hash|changed|integrity"):
        runner.execute(args)
    assert path.read_bytes() == corrupted


def test_modified_checkpoint_metrics_are_not_laundered_on_resume(run_setup):
    args, _, _ = run_setup
    args.study = "B"
    runner.execute(args)
    _, rows = saved_records(args.output)
    path = Path(args.output) / "configurations" / (rows[0]["config_id"] + ".json")
    row = json.loads(path.read_text(encoding="utf-8"))
    row["ARI"] = .123456789
    save_json(path, row)
    corrupted = path.read_bytes()
    args.mode = "resume"
    with pytest.raises(ValueError, match="(?i)checkpoint|artifact|hash|changed|integrity"):
        runner.execute(args)
    assert path.read_bytes() == corrupted


def test_corrupt_raw_array_is_rejected_without_overwriting_evidence(run_setup):
    args, calls, _ = run_setup
    args.study = "B"
    runner.execute(args)
    _, rows = saved_records(args.output)
    path = Path(args.output) / "arrays" / (rows[0]["config_id"] + ".npz")
    path.write_bytes(b"corrupt saved numerical output")
    before = len(calls["finish"])
    original_manifest = (Path(args.output) / "manifest.json").read_bytes()
    args.mode = "resume"
    with pytest.raises(ValueError, match="corrupt"):
        runner.execute(args)
    assert len(calls["finish"]) == before
    assert path.read_bytes() == b"corrupt saved numerical output"
    assert (Path(args.output) / "manifest.json").read_bytes() == original_manifest


def test_terminal_record_without_output_hashes_is_rejected_after_interruption(run_setup):
    args, calls, _ = run_setup
    args.study = "B"; runner.execute(args)
    manifest, rows = saved_records(args.output)
    manifest.pop("artifact_hashes", None)
    save_json(Path(args.output) / "manifest.json", manifest)
    rows[0]["output_hashes"] = {}
    save_json(Path(args.output) / "configurations" / (rows[0]["config_id"] + ".json"), rows[0])
    before = (Path(args.output) / "manifest.json").read_bytes(); fits = len(calls["finish"])
    args.mode = "resume"
    with pytest.raises(ValueError, match="corrupt"): runner.execute(args)
    assert len(calls["finish"]) == fits
    assert (Path(args.output) / "manifest.json").read_bytes() == before


def test_diagnostic_labels_and_masks_do_not_change_predictions(run_setup, monkeypatch):
    args, _, _ = run_setup
    args.study = "B"
    runner.execute(args)
    _, original_rows = saved_records(args.output)
    original_generate = runner.generate_dataset

    def relabeled_dataset(**kwargs):
        data = original_generate(**kwargs)
        y = np.roll(data.y.copy(), 7)
        mask = y >= 0
        return replace(data, y=y, evaluation_mask=mask)

    monkeypatch.setattr(runner, "generate_dataset", relabeled_dataset)
    original_output = Path(args.output)
    args.output = str(original_output.with_name("relabeled"))
    runner.execute(args)
    _, relabeled_rows = saved_records(args.output)
    for left, right in zip(original_rows, relabeled_rows):
        assert left["dataset_checksum"] == right["dataset_checksum"]
        old = np.load(original_output / "arrays" / (left["config_id"] + ".npz"), allow_pickle=False)
        new = np.load(Path(args.output) / "arrays" / (right["config_id"] + ".npz"), allow_pickle=False)
        for key in ("X", "rho", "leaders", "weights", "typicality", "sub_labels", "pbsim", "labels"):
            np.testing.assert_array_equal(old[key], new[key])
        assert not np.array_equal(old["y"], new["y"])


def test_interrupted_resume_can_continue_without_rejecting_its_own_checkpoint(run_setup, monkeypatch):
    args, calls, _ = run_setup
    args.study = "B"
    args.max_configurations = 1
    runner.execute(args)
    _, rows = saved_records(args.output)
    args.max_configurations = None
    args.mode = "resume"

    def interrupted_artifact_generation(*args):
        raise KeyboardInterrupt("simulate interruption after saving a newly completed checkpoint")

    monkeypatch.setattr(ablation_artifacts, "generate_artifacts", interrupted_artifact_generation)
    with pytest.raises(KeyboardInterrupt):
        runner.execute(args)
    before = len(calls["finish"])
    monkeypatch.setattr(ablation_artifacts, "generate_artifacts", lambda *args: None)
    assert runner.execute(args) == 0
    assert len(calls["finish"]) == before


def test_mathematical_infeasibility_records_no_final_scores_or_rescue(run_setup):
    args, calls, config = run_setup
    config["n_clusters"] = 48
    config["A"]["variants"] = ["uniform"]
    save_json(args.config, config)
    args.study = "A"
    runner.execute(args)
    _, rows = saved_records(args.output)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "insufficient_subclusters"
    assert row["q"] < row["K"] == 48
    assert row["k"] == 8
    assert not {"ARI", "NMI", "ACC"}.intersection(row)
    arrays = np.load(Path(args.output) / "arrays" / (row["config_id"] + ".npz"),
                     allow_pickle=False)
    assert "labels" not in arrays.files
    assert "typicality" in arrays.files and "sub_labels" in arrays.files
    before = len(calls["finish"])
    args.mode = "resume"
    runner.execute(args)
    assert len(calls["finish"]) == before
