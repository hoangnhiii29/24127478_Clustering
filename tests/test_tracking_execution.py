"""Mocked SDK integration: no remote runs or historical evidence writes."""

import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import common, exp05_ablation, exp06_new_datasets
from src.experiment_store import WandbTracker, save_json, stable_digest
from src.wandb_tracking import TrackingLedger, init_wandb_run, tracking_metadata


class FakeRun:
    def __init__(self, sdk, options):
        self.sdk = sdk
        self.id = options.get("id", f"mock{len(sdk.runs) + 1}")
        self.dir = str(Path(options["dir"]) / "wandb" / self.id / "files")
        self.url = "https://example.invalid/" + self.id
        self.settings = SimpleNamespace(mode=options["mode"])
        self.config = copy.deepcopy(options["config"])
        self.summary, self.logs = {}, []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def log(self, values):
        if self.sdk.fail_log:
            self.sdk.fail_log = False
            raise RuntimeError("test-secret-must-not-be-recorded")
        self.logs.append(values)

    def log_artifact(self, artifact):
        pass


class FakeTable:
    def __init__(self, columns, data=None):
        self.columns, self.data = columns, data or []

    def add_data(self, *values):
        self.data.append(values)


class FakeSDK:
    Settings = staticmethod(lambda **kw: kw)
    Table = FakeTable
    Image = staticmethod(lambda path: path)
    Artifact = staticmethod(lambda *a, **kw: SimpleNamespace(add_file=lambda *a, **kw: None))

    def __init__(self):
        self.calls, self.runs = [], []
        self.fail_init = 0
        self.fail_log = False

    def init(self, **options):
        self.calls.append(copy.deepcopy(options))
        if self.fail_init:
            self.fail_init -= 1
            raise RuntimeError("test-secret-must-not-be-recorded")
        run = FakeRun(self, options)
        self.runs.append(run)
        return run


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items()
                                       if not k.startswith(("TANGO_", "WANDB_"))})
    value = FakeSDK()
    monkeypatch.setitem(sys.modules, "wandb", value)
    return value


def row(**overrides):
    return {"experiment": "EXP02", "execution_mode": "full", "protocol_stage": "grid",
        "dataset": "wdbc", "algorithm": "TANGO", "variant": "TANGO", "parameters": {"k": 20},
        "config_id": "a" * 64, "implementation_version": "same-source", "seed": 42,
        "status": "completed", "ARI": .5, "NMI": .6, "ACC": .7, "runtime_seconds": 1.25,
        **overrides}


def test_configuration_init_preserves_scientific_config_and_success_is_deduplicated(tmp_path, sdk):
    record = row()
    original = copy.deepcopy(record)
    tracker = WandbTracker("online", "chosen", "team", scope="full", stage="grid")
    tracker.log(record, {"test": True}, tmp_path)
    tracker.log(record, {"test": True}, tmp_path)
    assert not tracker.errors and len(sdk.runs) == 1
    options = sdk.calls[0]
    assert options["name"].startswith("EXP02_full_grid_wdbc_TANGO_k20_seed42_")
    assert options["group"] == "EXP02_full_grid" and options["job_type"] == "configuration"
    assert {"exp02", "full", "grid", "reproduction", "tango", "configuration"} <= set(options["tags"])
    assert options["config"] == {key: record.get(key) for key in
        ("experiment", "dataset", "algorithm", "variant", "parameters", "seed",
         "implementation_version", "dataset_checksum")}
    assert "id" not in options and "resume" not in options  # Original SDK ID allocation.
    assert record == original
    receipts = json.loads((tmp_path / "tracking.json").read_text())["runs"]
    assert len(receipts) == 1 and receipts[0]["project"] == "chosen"


def test_failure_before_initialization_retries_without_duplicate_success(tmp_path, sdk):
    sdk.fail_init = 1
    tracker = WandbTracker("offline", "chosen", "team", scope="full", stage="grid")
    tracker.log(row(), {}, tmp_path)
    assert not sdk.runs and tracker.errors
    tracker.log(row(), {}, tmp_path)
    tracker.log(row(), {}, tmp_path)
    assert len(sdk.runs) == 1
    assert "test-secret" not in (tmp_path / "tracking.json").read_text()
    assert "test-secret" not in str(tracker.errors)


def test_runner_resume_recovers_destination_for_new_results_and_rejects_redirect(tmp_path, sdk):
    WandbTracker("offline", "original-project", "original-team").log(row(), {}, tmp_path)
    WandbTracker("offline").log(row(config_id="b" * 64), {}, tmp_path)
    assert len(sdk.runs) == 2
    assert sdk.calls[1]["project"] == "original-project" and sdk.calls[1]["entity"] == "original-team"
    tracker = WandbTracker("offline", "different-project", "original-team")
    tracker.log(row(config_id="c" * 64), {}, tmp_path)
    assert tracker.errors and len(sdk.runs) == 2


def test_interrupted_online_tracking_reuses_saved_sdk_id_without_renaming(tmp_path, sdk):
    sdk.fail_log = True
    tracker = WandbTracker("online", "chosen", "team", scope="full", stage="grid")
    tracker.log(row(), {}, tmp_path)
    identity = sdk.runs[0].id
    tracker.log(row(), {}, tmp_path)
    assert sdk.calls[1]["id"] == identity and sdk.calls[1]["resume"] == "must"
    assert not ({"name", "group", "tags", "job_type"} & sdk.calls[1].keys())
    assert len({run.id for run in sdk.runs}) == 1
    tracker.log(row(), {}, tmp_path)
    assert len(sdk.calls) == 2


def test_online_recovery_failure_does_not_create_offline_duplicate(tmp_path, sdk):
    sdk.fail_log = True
    tracker = WandbTracker("online", "chosen", "team", scope="full", stage="grid")
    tracker.log(row(), {}, tmp_path)
    sdk.fail_init = 1
    tracker.log(row(), {}, tmp_path)
    assert len(sdk.calls) == 2 and len(sdk.runs) == 1
    assert all(call["mode"] == "online" for call in sdk.calls)
    assert "without offline duplication" in tracker.errors[-1]
    tracker.log(row(), {}, tmp_path)
    assert len(sdk.calls) == 2  # Process fallback marker also blocks recovery offline.


def test_unfinished_offline_attempt_is_preserved_without_duplicate_or_overwrite(tmp_path, sdk):
    sdk.fail_log = True
    tracker = WandbTracker("offline", "chosen", "team", scope="full", stage="grid")
    tracker.log(row(), {}, tmp_path)
    original = (tmp_path / "tracking_ledger.json").read_bytes()
    tracker.log(row(), {}, tmp_path)
    assert len(sdk.calls) == 1
    assert (tmp_path / "tracking_ledger.json").read_bytes() == original


def test_configuration_legacy_receipts_are_not_renamed_or_reuploaded(tmp_path, sdk):
    path = tmp_path / "tracking.json"
    path.write_text(json.dumps({"runs": [{"id": "historical", "config_id": "old"}]}))
    original = path.read_bytes()
    WandbTracker("offline", "chosen", "team").log(row(), {}, tmp_path)
    assert not sdk.calls and path.read_bytes() == original


def test_disabled_and_historical_review_are_read_only(tmp_path, sdk, monkeypatch):
    WandbTracker("disabled").log(row(), {}, tmp_path)
    monkeypatch.setenv("TANGO_WORKFLOW_MODE", "historical_review")
    WandbTracker("offline").log(row(), {}, tmp_path)
    exp05_ablation.track_results(tmp_path, [], {}, "offline")
    exp06_new_datasets._track(tmp_path, {}, "offline", "chosen", "team")
    with pytest.raises(ValueError, match="Historical"):
        init_wandb_run(mode="online")
    assert not sdk.calls and not list(tmp_path.iterdir())


@pytest.fixture
def campaign(tmp_path, monkeypatch, sdk):
    import src.datasets
    import src.experiment_artifacts
    X = np.random.default_rng(42).normal(size=(12, 2))
    y = np.repeat([0, 1], 6)
    calls = []
    def specs(experiment, scope, stage):
        return iter(common._configuration("fixture", parameters={"k": k}, protocol_stage=stage) for k in (2, 3))
    def fit(*args, **kw):
        calls.append(kw["k"])
        return y.copy(), {}
    monkeypatch.setattr(common, "configurations", specs)
    monkeypatch.setattr(common, "fit_variant", fit)
    monkeypatch.setattr(common, "implementation_version", lambda: {"sha256": "same-source"})
    monkeypatch.setattr(common, "environment_metadata", lambda: {})
    monkeypatch.setattr(src.datasets, "load_dataset", lambda name: (X, y, {"representation_sha256": "fixture", "preprocessing": "none"}))
    monkeypatch.setattr(src.experiment_artifacts, "generate_artifacts", lambda *a: [])
    monkeypatch.setenv("TANGO_REPRODUCTION_CACHE_ROOT", str(tmp_path))
    return tmp_path, calls


def execute(output, *, stage="grid", mode="full", tracking="offline"):
    return common.run("EXP02", ["--output", str(output), "--mode", mode,
        "--stage", stage, "--wandb", tracking, "--wandb-project", "chosen", "--wandb-entity", "team"])


def test_exp02_cached_grid_tracking_keeps_producer_provenance_and_no_new_runtime(campaign, sdk):
    root, fits = campaign
    assert execute(root / "reported", stage="reported", tracking="disabled") == 0
    assert fits == [2, 3]
    assert execute(root / "grid") == 0
    assert fits == [2, 3]  # Scientific cache reuse is retained.
    assert len(sdk.runs) == 2
    for run in sdk.runs:
        provenance = run.summary["tracking_provenance"]
        assert provenance["result_origin"] == "cached"
        assert "/reported/" in provenance["producer_reference"]
        assert provenance["producer_implementation"] == "same-source"
        assert provenance["stage"] == "grid" and provenance["scope"] == "full"
        assert "runtime_seconds" not in run.logs[0] and "producer_runtime_seconds" in run.logs[0]
    before = {p: p.read_bytes() for p in (root / "grid/predictions").iterdir()}
    assert execute(root / "grid", mode="resume") == 0
    assert len(sdk.runs) == 2 and fits == [2, 3]
    assert all(path.read_bytes() == payload for path, payload in before.items())


def test_resume_retries_missing_configuration_tracking_without_refitting(campaign, sdk):
    root, fits = campaign
    sdk.fail_init = 1
    assert execute(root / "grid") == 0
    assert len(sdk.runs) == 1 and fits == [2, 3]
    assert execute(root / "grid", mode="resume") == 0
    assert len(sdk.runs) == 2 and fits == [2, 3]
    assert execute(root / "grid", mode="resume") == 0
    assert len(sdk.runs) == 2


def study_data():
    config = json.loads((exp05_ablation.ROOT / "configs/exp05_smoke.json").read_text())
    specs = list(exp05_ablation.configurations(config, "all"))
    records = [{**spec, "config_id": stable_digest(spec), "status": "pending"} for spec in specs]
    manifest = {"scope": "smoke", "config": config, "config_hash": stable_digest(config),
                "implementation": {"sha256": "same-source"}, "environment": {}}
    return manifest, records


def test_study_resume_dedup_and_legitimate_new_results_preserve_all_receipts(tmp_path, sdk):
    manifest, records = study_data()
    original = copy.deepcopy((manifest, records))
    first = exp05_ablation.track_results(tmp_path, records, manifest, "offline", "chosen", "team")
    assert len(first["runs"]) == len(sdk.runs) == 2
    exp05_ablation.track_results(tmp_path, list(reversed(records)), manifest, "offline", "chosen", "team")
    assert len(sdk.runs) == 2
    assert (manifest, records) == original
    updated = copy.deepcopy(records)
    updated[0].update(status="completed", ARI=.5)
    exp05_ablation.track_results(tmp_path, updated, manifest, "offline", "chosen", "team")
    assert len(sdk.runs) == 3
    history = json.loads((tmp_path / "tracking.json").read_text())["runs"]
    assert len(history) == 3 and history[:2] == first["runs"]
    assert all(call["job_type"] == "ablation-study" for call in sdk.calls)
    assert all("study" in call["tags"] for call in sdk.calls)


def test_study_init_failure_offline_fallback_and_retry(tmp_path, sdk):
    manifest, records = study_data()
    sdk.fail_init = 1
    result = exp05_ablation.track_results(tmp_path, records, manifest, "online", "chosen", "team")
    assert [c["mode"] for c in sdk.calls] == ["online", "offline", "offline"]
    assert result["status"] == "offline_not_synced"
    exp05_ablation.track_results(tmp_path, records, manifest, "online", "chosen", "team")
    assert len(sdk.runs) == 2


def test_study_failed_init_retries_and_legacy_receipts_remain_byte_identical(tmp_path, sdk):
    manifest, records = study_data()
    records = [r for r in records if r["experiment"] == "EXP05A"]
    sdk.fail_init = 1
    result = exp05_ablation.track_results(tmp_path, records, manifest, "offline", "chosen", "team")
    assert result["status"] == "failed" and not sdk.runs
    exp05_ablation.track_results(tmp_path, records, manifest, "offline", "chosen", "team")
    assert len(sdk.runs) == 1
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    receipt = legacy / "tracking.json"
    receipt.write_text(json.dumps({"runs": [{"study": "EXP05A", "id": "original"}]}))
    before = receipt.read_bytes()
    exp05_ablation.track_results(legacy, records, manifest, "offline", "chosen", "team")
    assert len(sdk.runs) == 1 and receipt.read_bytes() == before


def test_corrupt_study_tracking_ledger_is_preserved_without_interrupting_finalization(tmp_path, sdk):
    manifest, records = study_data()
    path = tmp_path / "tracking_ledger.json"
    path.write_bytes(b"interrupted ledger; preserve for inspection")
    original = path.read_bytes()
    result = exp05_ablation.track_results(tmp_path, records, manifest, "offline", "chosen", "team")
    assert result["status"] == "failed" and result["errors"]
    assert path.read_bytes() == original and not sdk.calls


def test_exp06_keeps_batch_id_config_and_ledger_skip(tmp_path, sdk):
    record = {"config_id": "configuration-a", "dataset": "wine", "algorithm": "TANGO", "stage": "search",
        "seed": 42, "status": "completed", "parameters": {"k": 5}, "metrics": {"ARI": .5},
        "internal": {}, "environment_id": "environment", "diagnostics": {}}
    save_json(tmp_path / "configurations/configuration-a.json", record)
    save_json(tmp_path / "selections.json", {"B": {}})
    manifest = {"plan": [{"config_id": "configuration-a"}], "mode": "smoke", "config": {"test": True},
                "implementation": {"sha256": "same-source"}, "environments": {"environment": {}}}
    original = copy.deepcopy(manifest)
    exp06_new_datasets._track(tmp_path, manifest, "offline", "chosen", "team")
    exp06_new_datasets._track(tmp_path, manifest, "offline", "chosen", "team")
    assert len(sdk.runs) == 1 and manifest == original
    options = sdk.calls[0]
    assert options["id"] == stable_digest([stable_digest(record)])[:16]
    assert options["group"] == "EXP06_smoke" and options["job_type"] == "benchmark-batch"
    assert options["config"] == {"experiment_id": "EXP06", "mode": "smoke", "source_version": "same-source", "config": manifest["config"]}


def test_reproduction_export_metadata_and_fallback_receipt(tmp_path, sdk, monkeypatch):
    from scripts import log_reproduction_wandb as exporter
    output = tmp_path / "experiment"
    save_json(output / "manifest.json", {"experiment":"EXP02", "execution_mode":"full", "stage":"grid",
        "seed":42, "implementation":{"sha256":"source"}, "environment":{},
        "active_configuration_ids":["a"], "status_counts":{"completed":1},
        "reproduction_status":"TEST_FIXTURE_ONLY"})
    save_json(output / "configurations/a.json", row())
    monkeypatch.setattr(exporter, "validate_run", lambda *a: {"valid":True})
    sdk.fail_init = 1
    assert exporter.main([str(output), "--mode", "online", "--project", "chosen", "--tracking-output", str(tmp_path/"export")]) == 0
    assert sdk.calls[-1]["job_type"] == "result-export"
    assert sdk.calls[-1]["group"] == "EXP02_full_grid"
    receipt = json.loads((tmp_path / "export/experiment_tracking.json").read_text())
    assert receipt["mode"] == "offline"


def test_exp05_export_metadata_and_fallback_receipt(tmp_path, sdk):
    from scripts import log_exp05_wandb as exporter
    manifest, records = study_data()
    for name in ("raw_results.csv", "summary_results.csv", "statistical_analysis.csv", "mechanism_metrics.csv", "failed_runs.csv", "report.md"):
        path = tmp_path / "EXP05A" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("mocked SDK export fixture; no scientific results")
    sdk.fail_init = 1
    args = SimpleNamespace(mode="online", project="chosen", entity="team")
    receipt = exporter.log_study(sdk, tmp_path, manifest, "EXP05A", records[:1], args, "a" * 64)
    assert receipt["mode"] == "offline" and receipt["status"] == "offline_not_synced" and receipt["url"] is None
    assert sdk.calls[-1]["job_type"] == "result-export" and sdk.calls[-1]["group"] == "EXP05A_smoke"
