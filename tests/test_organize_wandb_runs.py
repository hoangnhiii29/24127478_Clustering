"""Maintenance-only tests: no scientific imports, fits, notebooks or real API."""

import copy
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import organize_wandb_runs as org


class FakeRun:
    def __init__(self, backend, run_id):
        self.backend, self.run_id = backend, run_id
        self.__dict__.update(copy.deepcopy(backend.data[run_id]))

    def update(self):
        self.backend.writes.append(self.id)
        if self.id in self.backend.fail:
            raise ConnectionError("simulated")
        self.backend.data[self.id]["name"] = self.name
        if self.backend.corrupt:
            self.backend.data[self.id]["summary_metrics"]["ARI"] = -99

    def scan_history(self, **kwargs):
        return iter([{"_step": 0, "ARI": .75}])

    def files(self):
        return [SimpleNamespace(name="results.csv", md5="fixed", size=50)]

    def logged_artifacts(self):
        return [SimpleNamespace(id="artifact-id", name="results:v0", digest="fixed")]

    def used_artifacts(self):
        return []


class FakeApi:
    def __init__(self, count=1):
        self.writes, self.fail, self.corrupt = [], set(), False
        self.data = {}
        for index in range(count):
            identifier = f"run{index}"
            self.data[identifier] = dict(id=identifier, name="hex" + str(index),
                url=f"https://wandb.ai/{org.TARGET}/runs/{identifier}", state="finished",
                entity=org.ENTITY, project=org.PROJECT, group="EXP03", job_type="",
                tags=["preserved"], notes="notes", description="description", created_at="2026-12-15T00:00:00Z",
                config={"experiment": "EXP03", "scope": "full", "dataset": "wdbc",
                        "algorithm": "TANGO", "variant": "full", "parameters": {"k": 20 + index}, "seed": 42},
                summary_metrics={"ARI": .75, "nested": {"one": 1}})

    def flush(self):
        pass

    def runs(self, path, **kwargs):
        assert path == org.TARGET
        return [FakeRun(self, key) for key in self.data]

    def run(self, path):
        assert path.startswith(org.TARGET + "/")
        return FakeRun(self, path.rsplit("/", 1)[1])


@pytest.fixture
def api():
    return FakeApi()


def record(api):
    return org.snapshot(api.run(org.TARGET + "/run0"))


def test_config_name_and_real_run_id_are_separate(api):
    row = org.propose(record(api))
    assert row["proposed_name"] == "EXP03_full_wdbc_TANGO_k20_seed42"
    assert row["run_id"] == "run0"
    assert row["action"] == "rename"


@pytest.mark.parametrize("exp", sorted(org.EXPERIMENTS))
def test_identification_and_tracking_units(api, exp):
    data = api.data["run0"]
    data["group"] = exp
    data["config"] = {"experiment": exp, "scope": "core" if exp.startswith("EXP05") else "smoke",
                      "dataset": "DS1", "algorithm": "TANGO", "benchmark_stage": "reported"}
    row = org.propose(record(api))
    assert row["experiment"] == exp
    assert row["proposed_name"].startswith(exp + "_")
    if exp.startswith("EXP05"):
        assert row["tracking_unit"] == "study" and row["dataset"] == ""
    if exp == "EXP06":
        assert row["tracking_unit"] == "batch" and row["dataset"] == ""


def test_scope_never_inferred_from_hex_name_or_tags(api):
    del api.data["run0"]["config"]["scope"]
    api.data["run0"].update(name="EXP03_full_wdbc_TANGO", tags=["full", "colab"])
    row = org.propose(record(api))
    assert row["action"] == "unresolved" and row["scope"] == ""
    assert row["proposed_name"] == row["old_name"]


def test_bound_local_evidence_and_conflicts(api):
    r = record(api)
    assert org.propose(r, {"scope": "full"})["action"] == "unresolved"
    assert org.propose(r, {"scope": "smoke", "config_sha256": r["config_sha256"]})["action"] == "unresolved"
    del api.data["run0"]["config"]["scope"]
    r = record(api)
    assert org.propose(r, {"scope": "full", "config_sha256": r["config_sha256"]})["action"] == "rename"


def test_missing_metadata_and_exp02_stage(api):
    api.data["run0"]["config"].update(experiment="EXP02")
    api.data["run0"]["group"] = "EXP02"
    assert org.propose(record(api))["action"] == "unresolved"
    api.data["run0"]["config"]["stage"] = "grid"
    assert org.propose(record(api))["proposed_name"].startswith("EXP02_full_grid_")
    del api.data["run0"]["config"]["dataset"]
    assert org.propose(record(api))["action"] == "unresolved"


@pytest.mark.parametrize("state", ["running", "pending", "preempting", "unrecognized", None])
def test_skip_active_and_unknown_states(api, state):
    api.data["run0"]["state"] = state
    assert org.propose(record(api))["action"] == "skip"


def test_collisions_determinism_and_post_rename_idempotency():
    api = FakeApi(2)
    api.data["run1"]["config"] = copy.deepcopy(api.data["run0"]["config"])
    records = org.inventory(api)
    rows, collisions = org.build_mapping(records)
    assert len(collisions) == 2
    assert len({r["proposed_name"] for r in rows}) == 2
    assert org.build_mapping(list(reversed(records))) == (rows, collisions)
    for row in rows:
        api.data[row["run_id"]]["name"] = row["proposed_name"]
    second, _ = org.build_mapping(org.inventory(api))
    assert all(r["action"] == "unchanged" for r in second)


def test_no_invented_seed_or_colab_tag(api):
    del api.data["run0"]["config"]["seed"]
    row = org.propose(record(api))
    assert "seed" not in row["proposed_name"]
    assert "colab" not in row["proposed_tags"]
    assert "preserved" in row["proposed_tags"]


def test_project_identity():
    org.validate_identity(org.ENTITY, org.PROJECT)
    with pytest.raises(ValueError):
        org.validate_identity(org.ENTITY, "tango-reproduction")


def make_audit(tmp_path, api, monkeypatch, allow_unknown_scope=False):
    monkeypatch.setattr(org, "revision", lambda: "revision")
    audit = tmp_path / "audit"
    org.emit_audit(audit, org.inventory(api), allow_unknown_scope=allow_unknown_scope)
    args = Namespace(audit=audit, approved_manifest_sha256=org.file_digest(audit / "approval_manifest.json"),
                     mode="apply", allow_mutations=True, sessions_stopped=True, output=tmp_path / "operation",
                     pilot_size=1, continue_after_pilot=False, entity=org.ENTITY, project=org.PROJECT)
    return args


def test_dry_run_safety_no_writes(tmp_path, api, monkeypatch):
    args = make_audit(tmp_path, api, monkeypatch)
    assert api.writes == []
    assert org.read_json(args.audit / "original_metadata_backup.json")["runs"][0]["summary"] == {"ARI": .75, "nested": {"one": 1}}
    with pytest.raises(FileExistsError):
        org.emit_audit(args.audit, org.inventory(api))


def test_approved_mapping_rejects_tampering(tmp_path, api, monkeypatch):
    args = make_audit(tmp_path, api, monkeypatch)
    with pytest.raises(ValueError):
        org.load_approved(args.audit, "incorrect")
    path = args.audit / "rename_mapping.csv"
    path.write_text(path.read_text(encoding="utf-8-sig") + "\n", encoding="utf-8-sig")
    with pytest.raises(ValueError):
        org.load_approved(args.audit, args.approved_manifest_sha256)


def test_write_flags_required(tmp_path, api, monkeypatch):
    args = make_audit(tmp_path, api, monkeypatch)
    args.allow_mutations = False
    with pytest.raises(ValueError):
        org.maintenance(args, api)
    assert api.writes == []


def test_active_run_blocks_entire_project(tmp_path, monkeypatch):
    api = FakeApi(2)
    args = make_audit(tmp_path, api, monkeypatch)
    api.data["run1"]["state"] = "running"
    with pytest.raises(RuntimeError):
        org.maintenance(args, api)
    assert api.writes == []


def test_apply_idempotency_verify_and_rollback(tmp_path, api, monkeypatch):
    args = make_audit(tmp_path, api, monkeypatch)
    original = copy.deepcopy(api.data)
    assert org.maintenance(args, api) == 0
    assert api.writes == ["run0"]
    assert org.maintenance(args, api) == 0
    assert api.writes == ["run0"]
    args.mode, args.allow_mutations = "verify", False
    assert org.maintenance(args, api) == 0
    args.mode, args.allow_mutations = "rollback", True
    assert org.maintenance(args, api) == 0
    assert api.data == original
    assert org.maintenance(args, api) == 0
    assert api.writes == ["run0", "run0"]
    args.mode, args.allow_mutations = "verify", False
    assert org.maintenance(args, api) == 0


def test_concurrent_metadata_change_skipped(tmp_path, api, monkeypatch):
    args = make_audit(tmp_path, api, monkeypatch)
    api.data["run0"]["config"]["seed"] = 100
    assert org.maintenance(args, api) == 1
    assert api.writes == []
    events = [org.json.loads(line) for line in (args.output / "journal.jsonl").read_text().splitlines()]
    assert events[-1]["status"] == "skipped_concurrent_change"


def test_partial_api_failure_and_resume(tmp_path, monkeypatch):
    api = FakeApi(3)
    args = make_audit(tmp_path, api, monkeypatch)
    args.pilot_size = 3
    api.fail.add("run1")
    assert org.maintenance(args, api) == 1
    assert api.writes == ["run0", "run1"]
    report = next(args.output.glob("*/apply_report.json"))
    statuses = [r["status"] for r in org.read_json(report)["results"]]
    assert statuses == ["updated_verified", "failed_ConnectionError", "not_processed"]
    api.fail.clear()
    assert org.maintenance(args, api) == 0
    assert api.writes == ["run0", "run1", "run1", "run2"]


def test_pilot_required_before_continuing(tmp_path, monkeypatch):
    api = FakeApi(2)
    args = make_audit(tmp_path, api, monkeypatch)
    args.continue_after_pilot = True
    with pytest.raises(ValueError):
        org.maintenance(args, api)
    args.continue_after_pilot = False
    assert org.maintenance(args, api) == 0
    assert api.writes == ["run0"]
    args.continue_after_pilot = True
    assert org.maintenance(args, api) == 0
    assert api.writes == ["run0", "run1"]


def test_protected_change_stops_batch(tmp_path, monkeypatch):
    api = FakeApi(2)
    args = make_audit(tmp_path, api, monkeypatch)
    args.pilot_size, api.corrupt = 2, True
    assert org.maintenance(args, api) == 1
    assert api.writes == ["run0"]


def test_unjournaled_target_name_is_not_claimed_as_success(api):
    original = record(api)
    row = org.propose(original)
    api.data["run0"]["name"] = row["proposed_name"]
    assert org.change_name(api, row, original, row["old_name"], row["proposed_name"], lambda x: None) == "skipped_unjournaled_target_name"
    assert api.writes == []


def test_retry_and_credentials_never_exported():
    calls, waits = [], []
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("private diagnostic")
        return 5
    assert org.retry(flaky, sleep=waits.append) == 5
    assert waits == [1, 2]
    assert org.clean({"WANDB_API_KEY": "value", "nested": {"password": "value", "k": 20}}) == {"nested": {"k": 20}}


def test_inventory_rejects_wrong_project(api):
    api.data["run0"]["project"] = "other"
    with pytest.raises(ValueError):
        org.inventory(api)


def test_producer_cli_provides_scope_and_stage_without_using_name(api):
    data = api.data["run0"]
    data["config"].update(experiment="EXP02")
    del data["config"]["scope"]
    data["group"] = "EXP02"
    r = record(api)
    evidence = org.execution_evidence(r, {"program": "-m experiments.exp02_benchmark",
        "args": ["--mode", "full", "--stage=grid", "--wandb-project", "ignored"],
        "colab": "https://colab.research.google.com/drive/example"}, "filehash")
    row = org.propose(r, evidence)
    assert row["proposed_name"].startswith("EXP02_full_grid_")
    assert "colab" in row["proposed_tags"]
    assert evidence["sources"][0]["sha256"] == "filehash"
    assert "ignored" not in str(evidence)


def test_linux_and_content_path_do_not_prove_colab(api):
    evidence = org.execution_evidence(record(api), {"program": "/content/experiments/exp03_sensitivity.py",
        "args": ["--mode", "smoke"], "os": "Linux"}, "filehash")
    assert "colab_verified" not in evidence


def test_resume_cli_does_not_invent_original_scope(api):
    evidence = org.execution_evidence(record(api), {"program": "-m experiments.exp03_sensitivity",
        "args": ["--mode", "resume"]}, "filehash")
    assert evidence["workflow"] == "resume" and "scope" not in evidence


def test_wrong_producer_does_not_supply_scope(api):
    evidence = org.execution_evidence(record(api), {"program": "-m experiments.exp01_synthetic",
        "args": ["--mode", "full"]}, "filehash")
    assert "scope" not in evidence and "experiment" not in evidence


def test_invalid_study_scope_is_unresolved(api):
    api.data["run0"]["group"] = "EXP05A"
    api.data["run0"]["config"]["experiment"] = "EXP05A"
    assert org.propose(record(api))["action"] == "unresolved"


def test_http_rate_limit_backoff():
    class RateLimit(Exception):
        response = SimpleNamespace(status_code=429)
    calls = []
    def call():
        calls.append(1)
        if len(calls) == 1:
            raise RateLimit()
        return True
    waits = []
    assert org.retry(call, sleep=waits.append)
    assert waits == [1]


def test_auth_errors_are_not_retried():
    class AuthError(Exception):
        response = SimpleNamespace(status_code=401)
    def call():
        raise AuthError()
    with pytest.raises(AuthError):
        org.retry(call, sleep=lambda _: pytest.fail("Authentication failure must stop"))


def test_lost_write_response_reconciled_by_readback(api):
    row, baseline = org.propose(record(api)), record(api)
    original = FakeRun.update
    def lost_response(run):
        original(run)
        raise ConnectionError("Response lost after successful server update")
    from unittest.mock import patch
    with patch.object(FakeRun, "update", lost_response):
        assert org.change_name(api, row, baseline, row["old_name"], row["proposed_name"], lambda x: None) == "updated_verified"
    assert api.writes == ["run0"]


def test_uncommitted_source_drift_blocks_write(tmp_path, api, monkeypatch):
    args = make_audit(tmp_path, api, monkeypatch)
    monkeypatch.setattr(org, "source_inventory", lambda: {"changed": "bytes"})
    with pytest.raises(ValueError):
        org.maintenance(args, api)
    assert api.writes == []


def test_active_run_with_missing_metadata_is_skipped(api):
    api.data["run0"]["state"] = "running"
    del api.data["run0"]["config"]["scope"]
    row = org.propose(record(api))
    assert row["action"] == "skip" and row["proposed_name"] == row["old_name"]


def test_default_cli_is_read_only(tmp_path, api, monkeypatch):
    monkeypatch.setattr(org, "connect", lambda *args, **kwargs: api)
    monkeypatch.setattr(org, "collect_local_evidence", lambda records: {})
    assert org.main(["--entity", org.ENTITY, "--project", org.PROJECT, "--output", str(tmp_path / "review")]) == 0
    assert api.writes == []


def test_cached_producer_evidence_needs_no_network(tmp_path, api, monkeypatch):
    args = make_audit(tmp_path, api, monkeypatch)
    monkeypatch.setattr(org, "connect", lambda *args, **kwargs: pytest.fail("Offline evidence processing must not contact W&B"))
    monkeypatch.setattr(org, "collect_local_evidence", lambda records: {})
    cache = tmp_path / "cache"
    cache.mkdir()
    r = record(api)
    org.write_json(cache / "run0.json", {"config_sha256": r["config_sha256"], "scope": "full", "sources": []})
    assert org.main(["dry-run", "--entity", org.ENTITY, "--project", org.PROJECT,
                     "--from-inventory", str(args.audit / "remote_inventory.json"),
                     "--execution-cache", str(cache), "--output", str(tmp_path / "offline-review")]) == 0
    assert api.writes == []


def scope_fixture(tmp_path, monkeypatch, scope="full", fingerprint_scope=None):
    """A tiny receipt-bound producer bundle; no executable scientific code."""
    from zipfile import ZipFile
    api = FakeApi()
    config = api.data["run0"]["config"]
    del config["scope"]
    revision = "a" * 40
    source_bytes = {"src/fixture.py": b"producer source fixture, never executed\n", "configs/minimal.json": b"{}\n"}
    source_hash = {"src/fixture.py": org.hashlib.sha256(source_bytes["src/fixture.py"]).hexdigest()}
    packages = {"numpy": "recorded"}
    implementation = {"sources": source_hash, "numerical_packages": packages,
                      "sha256": org.scientific_digest({"sources": source_hash, "packages": packages})}
    config.update(implementation_version=implementation["sha256"], dataset_checksum="dataset-sha", environment={"git_commit": revision})
    api.data["run0"]["summary_metrics"]["execution_status"] = "completed"
    r = record(api)
    computation = {"dataset": config["dataset"], "dataset_checksum": config["dataset_checksum"], "preprocessing": "fixed",
        "algorithm": config["algorithm"], "variant": config["variant"], "parameters": config["parameters"], "seed": config["seed"],
        "implementation": implementation["sha256"], "native_thread_limit": 1}
    settings = {"max_memory_gb": 2.0}
    cid = org.scientific_digest({"experiment": "EXP03", "scope": fingerprint_scope or scope, "stage": "reported",
        "computation": computation, "execution_settings": settings})
    saved = {k: config[k] for k in ("experiment", "dataset", "algorithm", "variant", "parameters", "seed", "implementation_version", "dataset_checksum")}
    saved.update(config_id=cid, computation_id=org.scientific_digest(computation), execution_mode=scope, status="completed",
                 dataset_metadata={"preprocessing": "fixed"}, numerical_environment_identity="environment-sha", ARI=.75)
    producer = {"program": "-m experiments.exp03_sensitivity", "args": ["--mode", "resume"], "git": {"commit": revision}}
    producer_bytes = org.json.dumps(producer).encode()
    receipt = {"id": "run0", "config_id": cid, "mode": "online", "directory": "/original-output/wandb/producer-run0/files", "url": r["run_url"]}
    checkpoint = "configurations/" + cid + ".json"
    contents = {checkpoint: org.json.dumps(saved).encode(), "tracking.json": org.json.dumps({"runs": [receipt]}).encode(),
                "wandb/producer-run0/files/wandb-metadata.json": producer_bytes}
    spec = {k: saved[k] for k in ("dataset", "algorithm", "variant", "parameters")}
    m = {"experiment": "EXP03", "execution_mode": scope, "stage": "reported", "seed": 42, "output_path": "/original-output",
        "implementation": implementation, "environment": {"git_commit": revision}, "execution_settings": settings,
        "active_configuration_ids": [cid], "provenance": {"global_source": {"sources": source_hash, "sha256": org.scientific_digest(source_hash)},
        "configuration_sha256": org.scientific_digest({"scope": scope, "stage": "reported", "seed": 42, "specs": [spec], "max_memory_gb": 2.0}),
        "numerical_environment": {"sha256": "environment-sha"}},
        "artifact_hashes": {k: org.hashlib.sha256(v).hexdigest() for k, v in contents.items() if not k.startswith("wandb/")}}
    archive = tmp_path / "neutral-name.zip"
    with ZipFile(archive, "w") as z:
        for name, data in contents.items():
            z.writestr("neutral/" + name, data)
        z.writestr("neutral/manifest.json", org.json.dumps(m))
    paths = [archive]
    for workflow in ("fresh", "resume"):
        path = tmp_path / (workflow + ".json")
        org.write_json(path, {"experiment": "EXP03", "workflow": workflow, "scope": scope, "requested_execution_scope": scope,
            "active_run": "/original-output", "tracking_root": "/tracking/original", "source_ref": revision, "source_pin": revision,
            "source_worktree_status": "", "benchmark_stage": "reported", "evidence_kind": "session_setup_only", "pip_check_exit": 0,
            "config_sha256": {"minimal.json": org.hashlib.sha256(source_bytes["configs/minimal.json"]).hexdigest()},
            "wandb_tracking": {"entity": org.ENTITY, "project": org.PROJECT}})
        paths.append(path)
    def git_show(cmd, **kwargs):
        relative = cmd[-1].split(":", 1)[1]
        return SimpleNamespace(returncode=0 if relative in source_bytes else 1, stdout=source_bytes.get(relative, b""))
    monkeypatch.setattr(org.subprocess, "run", git_show)
    cache = {"run0": {"config_sha256": r["config_sha256"], "workflow": "resume", "sources": [
        {"file": "wandb-metadata.json", "sha256": org.hashlib.sha256(producer_bytes).hexdigest()}]}}
    return api, paths, cache


@pytest.mark.parametrize("scope", ["full", "smoke"])
def test_scope_recovered_from_receipt_fingerprint_and_pinned_sessions(tmp_path, monkeypatch, scope):
    api, paths, cache = scope_fixture(tmp_path, monkeypatch, scope)
    before = {str(p): org.file_digest(p) for p in paths}
    result = org.recover_exp03_scopes([record(api)], paths, ["run0"], cache)
    evidence = result["evidence"]["run0"]
    assert evidence["scope"] == scope and evidence["scope_recovery_verified"]
    row = org.propose(record(api), evidence)
    assert row["scope_provenance_status"] == "verified_producer_chain"
    assert row["display_name_resolution"] == "verified_scope"
    assert row["scientific_status"] == "completed"
    assert {str(p): org.file_digest(p) for p in paths} == before
    assert api.writes == []


def test_conflicting_session_does_not_classify_full(tmp_path, monkeypatch):
    api, paths, cache = scope_fixture(tmp_path, monkeypatch)
    session = org.read_json(paths[-1])
    session["scope"] = "smoke"
    paths[-1].write_text(org.json.dumps(session), encoding="utf-8")
    result = org.recover_exp03_scopes([record(api)], paths, ["run0"], cache)
    row = org.propose(record(api), result["evidence"]["run0"], allow_unknown_scope=True)
    assert row["scope"] == "" and row["scope_provenance_status"] == "conflicting_evidence"
    assert row["proposed_name"].startswith("EXP03_scope-unknown_")
    assert row["scope_dependent_selection"] == "excluded_scope_unknown"


def test_missing_original_fresh_receipt_keeps_scope_unknown(tmp_path, monkeypatch):
    api, paths, cache = scope_fixture(tmp_path, monkeypatch)
    result = org.recover_exp03_scopes([record(api)], [paths[0], paths[-1]], ["run0"], cache)
    row = org.propose(record(api), result["evidence"]["run0"])
    assert not row["scope"] and row["action"] == "unresolved"
    assert "scope_recovery_verified" not in result["evidence"]["run0"]


def test_wrong_scoped_fingerprint_is_rejected(tmp_path, monkeypatch):
    api, paths, cache = scope_fixture(tmp_path, monkeypatch, scope="full", fingerprint_scope="smoke")
    result = org.recover_exp03_scopes([record(api)], paths, ["run0"], cache)
    evidence = result["evidence"]["run0"]
    assert evidence.get("scope_recovery_conflicts") and not evidence.get("scope")


def test_scope_unknown_fallback_is_display_only_and_deterministic(api):
    del api.data["run0"]["config"]["scope"]
    api.data["run0"]["summary_metrics"]["execution_status"] = "completed"
    baseline = copy.deepcopy(api.data)
    first = org.propose(record(api), allow_unknown_scope=True)
    assert first["proposed_name"] == "EXP03_scope-unknown_wdbc_TANGO_k20_seed42"
    assert first["scope"] == "" and first["scope_provenance_status"] == "unresolved"
    assert first["display_name_resolution"] == "scope_unknown_fallback"
    assert first["scope_dependent_selection"] == "excluded_scope_unknown"
    assert first["scientific_status"] == "completed" and api.data == baseline
    assert first == org.propose(record(api), allow_unknown_scope=True)
    assert org.propose(record(api))["action"] == "unresolved"


def test_fallback_minimal_identity_uses_original_run_id(api):
    config = api.data["run0"]["config"]
    for key in ("scope", "dataset", "algorithm"):
        del config[key]
    r = record(api)
    evidence = {"workflow": "resume", "config_sha256": r["config_sha256"]}
    row = org.propose(r, evidence, allow_unknown_scope=True)
    assert row["proposed_name"] == "EXP03_scope-unknown_resume_run0"
    assert row["scope"] == ""


def test_fallback_collision_and_idempotency():
    api = FakeApi(2)
    del api.data["run0"]["config"]["scope"]
    api.data["run1"]["config"] = copy.deepcopy(api.data["run0"]["config"])
    rows, collisions = org.build_mapping(org.inventory(api), allow_unknown_scope=True)
    assert len(collisions) == 2
    for row in rows:
        assert row["proposed_name"].endswith("_id" + row["run_id"])
        api.data[row["run_id"]]["name"] = row["proposed_name"]
    again, _ = org.build_mapping(org.inventory(api), allow_unknown_scope=True)
    assert all(r["action"] == "unchanged" and r["scope"] == "" for r in again)


def test_fallback_remains_in_unresolved_scientific_report(tmp_path, api, monkeypatch):
    del api.data["run0"]["config"]["scope"]
    monkeypatch.setattr(org, "revision", lambda: "revision")
    folder = tmp_path / "fallback-review"
    rows = org.emit_audit(folder, org.inventory(api), allow_unknown_scope=True)
    unresolved = list(org.csv.DictReader((folder / "unresolved_runs.csv").open(encoding="utf-8-sig")))
    cannot_rename = list(org.csv.DictReader((folder / "cannot_rename_runs.csv").open(encoding="utf-8-sig")))
    assert rows[0]["action"] == "rename" and unresolved[0]["action"] == "rename"
    assert unresolved[0]["scope"] == "" and cannot_rename == []
    assert api.writes == []


def test_invalid_evidence_config_digest_cannot_trigger_fallback(api):
    del api.data["run0"]["config"]["scope"]
    row = org.propose(record(api), {"config_sha256": "incorrect", "workflow": "resume"}, allow_unknown_scope=True)
    assert row["action"] == "unresolved" and row["proposed_name"] == row["old_name"]


def test_fallback_does_not_add_unknown_scope_tag(api):
    del api.data["run0"]["config"]["scope"]
    row = org.propose(record(api), allow_unknown_scope=True)
    assert row["proposed_tags"] == api.data["run0"]["tags"]


def test_unknown_scope_flag_does_not_affect_other_experiments(api):
    api.data["run0"]["group"] = "EXP04"
    api.data["run0"]["config"]["experiment"] = "EXP04"
    del api.data["run0"]["config"]["scope"]
    assert org.propose(record(api), allow_unknown_scope=True)["action"] == "unresolved"


def test_fallback_mock_apply_preserves_config_and_execution_status(tmp_path, api, monkeypatch):
    del api.data["run0"]["config"]["scope"]
    api.data["run0"]["summary_metrics"]["execution_status"] = "completed"
    before = copy.deepcopy(api.data["run0"])
    args = make_audit(tmp_path, api, monkeypatch, allow_unknown_scope=True)
    assert org.maintenance(args, api) == 0
    assert api.data["run0"]["config"] == before["config"]
    assert api.data["run0"]["summary_metrics"] == before["summary_metrics"]
    assert "scope" not in api.data["run0"]["config"]
    assert org.maintenance(args, api) == 0 and api.writes == ["run0"]


def test_dataset_k_seed_match_without_receipt_run_id_cannot_recover_scope(tmp_path, monkeypatch):
    from zipfile import ZipFile
    api, paths, cache = scope_fixture(tmp_path, monkeypatch)
    # Mutate only a synthetic fixture: scientific fields match but immutable ID does not.
    with ZipFile(paths[0]) as z:
        members = {name: z.read(name) for name in z.namelist()}
    tracking = org.json.loads(members["neutral/tracking.json"])
    tracking["runs"][0]["id"] = "different-run"
    members["neutral/tracking.json"] = org.json.dumps(tracking).encode()
    manifest = org.json.loads(members["neutral/manifest.json"])
    manifest["artifact_hashes"]["tracking.json"] = org.hashlib.sha256(members["neutral/tracking.json"]).hexdigest()
    members["neutral/manifest.json"] = org.json.dumps(manifest).encode()
    with ZipFile(paths[0], "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    result = org.recover_exp03_scopes([record(api)], paths, ["run0"], cache)
    assert result["evidence"] == {}
    assert not org.propose(record(api))["scope"]


def test_superseded_candidate_cannot_be_applied(tmp_path, api, monkeypatch):
    root = tmp_path / "workspace"
    review_parent = root / "reports/wandb_organization"
    args = make_audit(review_parent, api, monkeypatch)
    org.write_json(review_parent / "LATEST_APPROVAL_CANDIDATE.json", {
        "audit_directory": str(review_parent / "new-candidate"), "approval_manifest_sha256": "new-approval"})
    monkeypatch.setattr(org, "ROOT", root)
    with pytest.raises(ValueError, match="superseded"):
        org.maintenance(args, api)
    assert api.writes == []


def presentation_pair(api, description="old-name", notes=None):
    api.data["run0"].update(name="old-name", description=description, notes=notes)
    before = record(api)
    api.data["run0"]["name"] = "new-name"
    return before, record(api)


def exact_presentation_proposal(before, after):
    def field(record, key):
        return {"presence": "present", "value": record[key]} if key in record else {"presence": "missing"}
    return {"run_id": before["run_id"], "before_snapshot_sha256": before["snapshot_sha256"], "after_snapshot_sha256": after["snapshot_sha256"],
            "old_name": field(before, "name"), "new_name": field(after, "name"),
            "old_description": field(before, "description"), "new_description": field(after, "description")}


@pytest.mark.parametrize("description", ["old-name", "Independent descriptive text", None, ""])
def test_description_guard_preserves_each_original_value(api, description):
    before, after = presentation_pair(api, description)
    assessment = org.assess_presentation_transition(before, after)
    assert org.same_protected(before, after)
    assert assessment["strict_preservation_passed"]
    assert assessment["exact_fields"]["description"]["before"]["value"] == description
    assert not assessment["proposal_authorizes_remote_mutation"]


@pytest.mark.parametrize("changed_description", ["new-name", "unexpected text", None, ""])
def test_unexpected_description_mutation_remains_blocked(api, changed_description):
    before, _ = presentation_pair(api)
    api.data["run0"]["description"] = changed_description
    after = record(api)
    assessment = org.assess_presentation_transition(before, after)
    assert not assessment["strict_preservation_passed"]
    assert assessment["requires_explicit_new_review"]
    assert not org.same_protected(before, after)


def test_null_empty_missing_description_are_distinct(api):
    before, after = presentation_pair(api, None)
    empty = copy.deepcopy(after)
    empty["description"] = ""
    missing = copy.deepcopy(after)
    del missing["description"]
    assert not org.same_protected(before, empty)
    assert not org.same_protected(before, missing)
    assert not org.same_protected(empty, missing)
    assessed = org.assess_presentation_transition(before, missing)
    assert assessed["exact_fields"]["description"]["before"] == {"presence": "present", "value": None}
    assert assessed["exact_fields"]["description"]["after"] == {"presence": "missing"}


def test_exact_description_proposal_is_not_an_authorization_or_alias_proof(api):
    before, _ = presentation_pair(api)
    api.data["run0"]["description"] = "new-name"
    after = record(api)
    proposal = exact_presentation_proposal(before, after)
    # Even an input claiming approval cannot activate a diagnostic-only proposal.
    proposal["explicit_user_approval"] = True
    assessment = org.assess_presentation_transition(before, after, proposal)
    assert assessment["exact_proposed_transition_matches"]
    assert not assessment["strict_preservation_passed"]
    assert not assessment["alias_or_derived_semantics_established"]
    assert not assessment["proposal_authorizes_remote_mutation"]


def test_description_transition_must_match_exact_pinned_proposal(api):
    before, _ = presentation_pair(api)
    api.data["run0"]["description"] = "new-name"
    after = record(api)
    proposal = exact_presentation_proposal(before, after)
    proposal["new_description"]["value"] = "different"
    assert not org.assess_presentation_transition(before, after, proposal)["exact_proposed_transition_matches"]


@pytest.mark.parametrize("notes", [None, "", "Independent user-authored notes"])
def test_notes_are_preserved_exactly_in_description_investigation(api, notes):
    before, _ = presentation_pair(api, notes=notes)
    api.data["run0"]["description"] = "new-name"
    after = record(api)
    assert org.assess_presentation_transition(before, after)["notes_exactly_preserved"]
    changed = copy.deepcopy(after)
    changed["notes"] = "altered"
    assert not org.assess_presentation_transition(before, changed, exact_presentation_proposal(before, changed))["exact_proposed_transition_matches"]
    assert not org.same_protected(before, changed)


def test_concurrent_metadata_change_invalidates_exact_presentation_proposal(api):
    before, _ = presentation_pair(api)
    api.data["run0"]["description"] = "new-name"
    after = record(api)
    proposal = exact_presentation_proposal(before, after)
    changed = copy.deepcopy(after)
    changed["config"]["seed"] = 99
    assert not org.assess_presentation_transition(before, changed, proposal)["exact_proposed_transition_matches"]
    assert not org.same_protected(before, changed)


def test_previously_renamed_pilot_is_reconciled_and_rollback_guard_stays_strict(api):
    before, _ = presentation_pair(api)
    api.data["run0"]["description"] = "new-name"
    after = record(api)
    assessment = org.assess_presentation_transition(before, after, exact_presentation_proposal(before, after))
    assert assessment["state"] == "already_renamed_with_protected_delta"
    row = {"run_id": "run0"}
    assert org.change_name(api, row, before, "new-name", "old-name", lambda event: None) == "skipped_concurrent_change"
    assert api.writes == []


def test_investigation_is_idempotent_and_preserves_original_backup(api):
    before, _ = presentation_pair(api)
    api.data["run0"]["description"] = "new-name"
    after = record(api)
    original = copy.deepcopy((before, after))
    proposal = exact_presentation_proposal(before, after)
    assert org.assess_presentation_transition(before, after, proposal) == org.assess_presentation_transition(before, after, proposal)
    assert (before, after) == original


@pytest.mark.parametrize("description", ["old-label", "Independent description", None, ""])
def test_exact_installed_sdk_name_setter_and_request_fields_offline(tmp_path, monkeypatch, description):
    from wandb.apis.public import Run
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "sdk-fixture-storage"))
    class RecordingService:
        app_url = "https://synthetic.invalid/"
        def __init__(self):
            self.calls = []
        def execute_graphql(self, query, variables, **kwargs):
            self.calls.append((query, copy.deepcopy(variables)))
            return {"upsertBucket": {"bucket": {"id": "storage-fixture", "displayName": "new-label", "description": "new-label"}}}
    service = RecordingService()
    run = Run(service, "synthetic", "synthetic", "run-fixture", attrs={"id": "storage-fixture", "name": "run-fixture",
        "displayName": "old-label", "description": description, "notes": "Do not change", "state": "finished",
        "tags": [], "group": "group-fixture", "jobType": None, "config": {"k": {"value": 36}}, "summaryMetrics": {"ARI": .25}}, lazy=False)
    run.name = "new-label"
    assert run.name == run.display_name == "new-label"
    assert run.description == description
    run.update()  # Fake service only; installed SDK is neither patched nor replaced.
    assert len(service.calls) == 2
    assert service.calls[0][1]["display_name"] == "new-label"
    assert service.calls[0][1]["description"] == description
    assert service.calls[0][1]["notes"] == "Do not change"
    assert org.json.loads(service.calls[1][1]["summaryMetrics"]) == {"ARI": .25}
    assert run.description == description  # Returned metadata mutation response is ignored.


class OptionFRun(FakeRun):
    def update(self):
        super().update()
        if self.backend.description_result == "proposed":
            self.backend.data[self.id]["description"] = self.name
        elif self.backend.description_result == "unexpected":
            self.backend.data[self.id]["description"] = "Unexpected replacement"
        if self.backend.after_write:
            self.backend.after_write(self.backend.data[self.id])
        if self.backend.lost_response:
            raise ConnectionError("simulated lost response after write")


class OptionFApi(FakeApi):
    def __init__(self, count=1):
        super().__init__(count)
        self.description_result, self.after_write, self.lost_response = "original", None, False
        for rid, data in self.data.items():
            data.update(description=data["name"], notes=None, storage_id="storage-" + rid)
            data["summary_metrics"]["execution_status"] = "completed"

    def run(self, path):
        assert path.startswith(org.TARGET + "/")
        return OptionFRun(self, path.rsplit("/", 1)[1])

    def runs(self, path, **kwargs):
        assert path == org.TARGET
        return [OptionFRun(self, key) for key in self.data]


def option_f_one():
    api = OptionFApi()
    original, fields = org.option_f_observe(api.run(org.TARGET + "/run0"))
    proposed = org.propose(original)["proposed_name"]
    row = org.option_f_transition(original, original, proposed, fields)
    return api, original, row


def run_option_f_one(api, original, row, events, proof=None):
    return org.option_f_change_name(api, row, original, events.append, proof,
                                    option_f_enabled=True, policy_approved=True)


@pytest.mark.parametrize("outcome", ["original", "proposed"])
def test_option_f_only_exact_description_outcomes_are_accepted(outcome):
    api, original, row = option_f_one()
    api.description_result = outcome
    events = []
    result = run_option_f_one(api, original, row, events)
    assert result["status"] == "updated_verified"
    assert result["description_outcome"] == ("retained_original" if outcome == "original" else "changed_to_proposed_name")
    after, fields = org.option_f_observe(api.run(org.TARGET + "/run0"))
    assert org.option_f_state_matches(original, after, row, row["proposed_display_name"], fields, option_f_enabled=True)
    assert after["summary"]["execution_status"] == "completed"
    assert org.same_protected(original, after) == (outcome == "original")
    assert events[0]["event"] == "prepared" and events[0]["proof"] == result["proof"]


def test_option_f_unexpected_description_stops_immediately():
    api, original, row = option_f_one()
    api.description_result = "unexpected"
    with pytest.raises(RuntimeError, match="Unexpected"):
        run_option_f_one(api, original, row, [])
    assert api.writes == ["run0"]


@pytest.mark.parametrize("description", [None, "", "Independent scientific explanation", 0, False])
def test_option_f_invalid_original_descriptions_are_protected(description):
    api, original, row = option_f_one()
    original["description"] = description
    fields = {"description": org.exact_metadata_field(original, "description"), "notes": row["original_notes"], "storage_id": row["storage_id_pin"]}
    candidate = org.option_f_transition(original, original, row["proposed_display_name"], fields)
    assert not candidate["eligible"] and candidate["expected_action"] == "excluded"
    with pytest.raises(ValueError):
        run_option_f_one(api, original, candidate, [])
    assert api.writes == []


def test_option_f_missing_original_description_is_distinct():
    api, original, row = option_f_one()
    del original["description"]
    fields = {"description": {"presence": "missing"}, "notes": row["original_notes"], "storage_id": row["storage_id_pin"]}
    candidate = org.option_f_transition(original, original, row["proposed_display_name"], fields)
    assert not candidate["eligible"] and candidate["original_description"] == {"presence": "missing"}
    assert org.exact_metadata_field({"description": None}, "description") != candidate["original_description"]


@pytest.mark.parametrize("field", [{"presence": "missing"}, {"presence": "present", "value": None}, {"presence": "present", "value": ""}, {"presence": "present", "value": "conflicting"}])
def test_option_f_missing_null_empty_conflicting_current_description_excluded(field):
    _, original, row = option_f_one()
    fields = {"description": field, "notes": row["original_notes"], "storage_id": row["storage_id_pin"]}
    assert not org.option_f_transition(original, original, row["proposed_display_name"], fields)["eligible"]


@pytest.mark.parametrize("key,value", [("notes", "changed"), ("group", "changed"), ("job_type", "changed"), ("tags", []), ("storage_id", "another-run"), ("state", "running"), ("created_at", "changed")])
def test_option_f_protected_concurrent_changes_prevent_write(key, value):
    api, original, row = option_f_one()
    api.data["run0"][key] = value
    with pytest.raises(RuntimeError):
        run_option_f_one(api, original, row, [])
    assert api.writes == []


@pytest.mark.parametrize("change", [lambda d: d["config"].update(seed=99),
    lambda d: d["summary_metrics"].update(ARI=-1), lambda d: d["summary_metrics"].update(execution_status="failed"),
    lambda d: d.update(notes="changed")])
def test_option_f_scientific_and_notes_postwrite_changes_halt(change):
    api, original, row = option_f_one()
    api.after_write = change
    with pytest.raises(RuntimeError):
        run_option_f_one(api, original, row, [])
    assert api.writes == ["run0"]


def test_option_f_rechecks_concurrency_after_history_scan(monkeypatch):
    api, original, row = option_f_one()
    fingerprint = org.deep_fingerprint
    def concurrent(run):
        proof = fingerprint(run)
        api.data["run0"]["notes"] = "Concurrent writer"
        return proof
    monkeypatch.setattr(org, "deep_fingerprint", concurrent)
    with pytest.raises(RuntimeError, match="Concurrent"):
        run_option_f_one(api, original, row, [])
    assert api.writes == []


@pytest.mark.parametrize("key", ["history_sha256", "artifact_references_sha256", "files_sha256"])
def test_option_f_history_file_artifact_changes_are_not_ignored(monkeypatch, key):
    api, original, row = option_f_one()
    fingerprint = org.deep_fingerprint
    def different_after_write(run):
        proof = fingerprint(run)
        if api.writes:
            proof[key] = "changed"
        return proof
    monkeypatch.setattr(org, "deep_fingerprint", different_after_write)
    with pytest.raises(RuntimeError, match="history/artifacts/files"):
        run_option_f_one(api, original, row, [])


def test_option_f_lost_response_and_resume_are_idempotent():
    api, original, row = option_f_one()
    api.description_result, api.lost_response = "proposed", True
    events = []
    first = run_option_f_one(api, original, row, events)
    assert first["status"] == "updated_verified"
    second = run_option_f_one(api, original, row, events, events[0]["proof"])
    assert second["status"] == "already_verified"
    assert api.writes == ["run0"] and len(events) == 1
    assert original["name"] == original["description"] == "hex0"


def test_option_f_unjournaled_target_and_missing_activation_are_blocked():
    api, original, row = option_f_one()
    with pytest.raises(ValueError):
        org.option_f_change_name(api, row, original, lambda e: None)
    with pytest.raises(ValueError):
        org.option_f_state_matches(original, original, row, original["name"])
    api.data["run0"].update(name=row["proposed_display_name"], description=row["proposed_display_name"])
    with pytest.raises(RuntimeError, match="Unjournaled"):
        run_option_f_one(api, original, row, [])
    assert api.writes == []


def make_option_f_bundle(tmp_path, monkeypatch, count=5):
    monkeypatch.setattr(org, "revision", lambda: "revision")
    api = OptionFApi(count)
    api.data[org.OPTION_F_PILOT] = api.data.pop("run0")
    api.data[org.OPTION_F_PILOT].update(id=org.OPTION_F_PILOT, url=f"https://wandb.ai/{org.TARGET}/runs/{org.OPTION_F_PILOT}")
    originals = {r["run_id"]: r for r in org.inventory(api)}
    old = tmp_path / "original-audit"
    org.emit_audit(old, list(originals.values()))
    org.write_json(old / "evidence_file_inventory.json", [])
    _, _, mapping = org.load_approved(old, org.file_digest(old / "approval_manifest.json"))
    proposed = next(r["proposed_name"] for r in mapping if r["run_id"] == org.OPTION_F_PILOT)
    proof = org.deep_fingerprint(api.run(org.TARGET + "/" + org.OPTION_F_PILOT))
    halted = tmp_path / "halted-operation"
    halted.mkdir()
    org.write_json(halted / "pilot_before.json", {org.OPTION_F_PILOT: {"snapshot": originals[org.OPTION_F_PILOT], "proof": proof}})
    old_events = [{"event": "prepared", "run_id": org.OPTION_F_PILOT, "old_name": originals[org.OPTION_F_PILOT]["name"], "target_name": proposed, "proof": proof},
                  {"event": "result", "run_id": org.OPTION_F_PILOT, "status": "failed_RuntimeError"}]
    (halted / "journal.jsonl").write_text("\n".join(org.json.dumps(e) for e in old_events) + "\n", encoding="utf-8")
    api.data[org.OPTION_F_PILOT].update(name=proposed, description=proposed)
    pilot_snapshot = org.snapshot(api.run(org.TARGET + "/" + org.OPTION_F_PILOT))
    org.write_json(halted / "pilot_observed_after_stop.json", {org.OPTION_F_PILOT: {"snapshot": pilot_snapshot, "proof": proof}})
    live = org.option_f_live_inventory(api)
    current = {"target": org.TARGET, "complete": True, "runs": [r for r, _ in live.values()],
               "presentation_fields": {rid: f for rid, (_, f) in live.items()}}
    inputs = {"snapshot": pilot_snapshot, "proof": proof, "exactly_matches_recorded_halted_snapshot": True, "deep_fingerprints_match_original_pilot": True}
    candidate = tmp_path / "option-f-candidate"
    org.prepare_option_f_candidate(candidate, old, halted, current, inputs, {"status": "passed", "fixture": True})
    args = Namespace(audit=candidate, approved_manifest_sha256=org.file_digest(candidate / "approval_manifest.json"),
        mode="apply", allow_mutations=True, sessions_stopped=True, output=tmp_path / "option-f-operation",
        pilot_size=3, continue_after_pilot=False, option_f=True, option_f_batch_size=100, entity=org.ENTITY, project=org.PROJECT)
    return api, args, originals, halted


def test_option_f_candidate_and_existing_pilot_stay_pending_before_approval(tmp_path, monkeypatch):
    api, args, originals, halted = make_option_f_bundle(tmp_path, monkeypatch)
    old_bytes = (halted / "journal.jsonl").read_bytes()
    reconciliation = org.read_json(args.audit / "existing_pilot_reconciliation.json")
    assert reconciliation["read_only_checks_passed"]
    assert not reconciliation["classified_as_verified_under_option_f"]
    assert api.writes == []
    manifest, _, rows, plan = org.load_option_f_approved(args.audit, args.approved_manifest_sha256, option_f_enabled=True)
    pilot = next(r for r in rows if r["run_id"] == org.OPTION_F_PILOT)
    with pytest.raises(ValueError):
        org.option_f_reconcile_existing(api, originals[org.OPTION_F_PILOT], pilot, reconciliation)
    assert org.OPTION_F_PILOT not in plan["new_pilot_run_ids"]
    assert len(plan["new_pilot_run_ids"]) == 3
    assert (halted / "journal.jsonl").read_bytes() == old_bytes
    assert manifest["schema"] == "TANGO-WANDB-OPTION-F-1"


def test_option_f_three_new_pilots_continuation_verify_and_idempotency(tmp_path, monkeypatch):
    api, args, originals, halted = make_option_f_bundle(tmp_path, monkeypatch, count=7)
    old_bytes = (halted / "journal.jsonl").read_bytes()
    api.description_result = "proposed"
    assert org.option_f_maintenance(args, api) == 0
    assert len(api.writes) == 3 and org.OPTION_F_PILOT not in api.writes
    assert org.option_f_maintenance(args, api) == 0
    assert len(api.writes) == 3
    args.continue_after_pilot, args.option_f_batch_size = True, 2
    assert org.option_f_maintenance(args, api) == 0 and len(api.writes) == 5
    assert org.option_f_maintenance(args, api) == 0 and len(api.writes) == 6
    args.mode, args.allow_mutations = "verify", False
    assert org.option_f_maintenance(args, api) == 0 and len(api.writes) == 6
    assert (halted / "journal.jsonl").read_bytes() == old_bytes
    assert all(d["summary_metrics"]["execution_status"] == "completed" and d["notes"] is None for d in api.data.values())


def test_option_f_partial_failure_halts_then_resumes_without_repeating_success(tmp_path, monkeypatch):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    plan = org.read_json(args.audit / "controlled_pilot_plan.json")["new_pilot_run_ids"]
    api.fail.add(plan[1])
    assert org.option_f_maintenance(args, api) == 1
    assert api.writes == plan[:2]
    args.continue_after_pilot = True
    with pytest.raises(ValueError, match="All three"):
        org.option_f_maintenance(args, api)
    api.fail.clear()
    args.continue_after_pilot = False
    assert org.option_f_maintenance(args, api) == 0
    assert api.writes == [plan[0], plan[1], plan[1], plan[2]]


def test_option_f_bad_description_halts_before_next_pilot(tmp_path, monkeypatch):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    api.description_result = "unexpected"
    assert org.option_f_maintenance(args, api) == 1 and len(api.writes) == 1
    assert org.option_f_maintenance(args, api) == 1 and len(api.writes) == 1


@pytest.mark.parametrize("mutation", [lambda api: api.data["run1"].update(notes="concurrent"),
    lambda api: api.data["run1"].update(state="running"), lambda api: api.data.pop("run1"),
    lambda api: api.data[org.OPTION_F_PILOT].update(description="other")])
def test_option_f_global_preflight_prevents_any_write(tmp_path, monkeypatch, mutation):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    mutation(api)
    assert org.option_f_maintenance(args, api) == 1
    assert api.writes == []


@pytest.mark.parametrize("field,value", [("option_f", False), ("allow_mutations", False), ("sessions_stopped", False), ("pilot_size", 1), ("option_f_batch_size", 101), ("option_f_batch_size", 0)])
def test_option_f_explicit_gates_are_required(tmp_path, monkeypatch, field, value):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    setattr(args, field, value)
    with pytest.raises(ValueError):
        org.option_f_maintenance(args, api)
    assert api.writes == []


def test_option_f_cannot_reuse_old_approval_or_old_journal_or_rollback(tmp_path, monkeypatch):
    api, args, _, halted = make_option_f_bundle(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        org.load_option_f_approved(args.audit, args.approved_manifest_sha256)
    with pytest.raises(ValueError):
        org.load_approved(args.audit, args.approved_manifest_sha256)
    old = tmp_path / "original-audit"
    with pytest.raises(ValueError):
        org.load_option_f_approved(old, org.file_digest(old / "approval_manifest.json"), option_f_enabled=True)
    args.output = halted
    with pytest.raises(ValueError):
        org.option_f_maintenance(args, api)
    args.mode = "rollback"
    with pytest.raises(ValueError, match="does not authorize rollback"):
        org.option_f_maintenance(args, api)
    assert api.writes == []


@pytest.mark.parametrize("filename", ["transition_mapping.json", "transition_mapping.csv", "option_f_policy.json", "original_backup_references.json", "source_fingerprints.json"])
def test_option_f_manifest_tampering_rejected(tmp_path, monkeypatch, filename):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    with (args.audit / filename).open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        org.option_f_maintenance(args, api)
    assert api.writes == []


def test_option_f_resealed_broader_description_set_still_rejected(tmp_path, monkeypatch):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    path = args.audit / "transition_mapping.json"
    rows = org.read_json(path)
    rows[0]["allowed_post_update_description_values"].append("arbitrary")
    path.write_text(org.json.dumps(rows), encoding="utf-8")
    seal_path = args.audit / "approval_manifest.json"
    seal = org.read_json(seal_path)
    seal["files"][path.name] = org.file_digest(path)
    seal_path.write_text(org.json.dumps(seal), encoding="utf-8")
    args.approved_manifest_sha256 = org.file_digest(seal_path)
    with pytest.raises(ValueError, match="description set exceeds"):
        org.option_f_maintenance(args, api)
    assert api.writes == []


def test_option_f_planning_refuses_mutation_flags_without_connecting():
    with pytest.raises(ValueError, match="Planning is read-only"):
        org.main(["plan-option-f", "--entity", org.ENTITY, "--project", org.PROJECT, "--option-f", "--allow-mutations"])


@pytest.mark.parametrize("notes", [None, "", "Original meaningful notes"])
def test_option_f_notes_are_preserved_in_both_description_outcomes(notes):
    api = OptionFApi()
    api.data["run0"]["notes"] = notes
    original, fields = org.option_f_observe(api.run(org.TARGET + "/run0"))
    row = org.option_f_transition(original, original, org.propose(original)["proposed_name"], fields)
    api.description_result = "proposed"
    assert run_option_f_one(api, original, row, [])["status"] == "updated_verified"
    assert api.data["run0"]["notes"] == notes


def test_option_f_reference_tampering_and_wrong_manifest_sha_are_rejected(tmp_path, monkeypatch):
    api, args, _, halted = make_option_f_bundle(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="SHA256"):
        org.load_option_f_approved(args.audit, "old-or-wrong-sha", option_f_enabled=True)
    with (halted / "journal.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Original backup/journal/evidence"):
        org.option_f_maintenance(args, api)
    assert api.writes == []


def test_option_f_current_source_must_match_new_source_fingerprints(tmp_path, monkeypatch):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    monkeypatch.setattr(org, "revision", lambda: "unreviewed-revision")
    with pytest.raises(ValueError, match="source revision/bytes/SDK"):
        org.option_f_maintenance(args, api)
    assert api.writes == []


def test_option_f_prior_pilot_deep_fingerprint_drift_halts_without_mutation(tmp_path, monkeypatch):
    api, args, _, _ = make_option_f_bundle(tmp_path, monkeypatch)
    real = org.deep_fingerprint
    def changed(run):
        proof = real(run)
        if run.id == org.OPTION_F_PILOT:
            proof["files_sha256"] = "new-files"
        return proof
    monkeypatch.setattr(org, "deep_fingerprint", changed)
    assert org.option_f_maintenance(args, api) == 1
    assert api.writes == []


class RetryClock:
    def __init__(self):
        self.value, self.waits = 0, []

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.value += seconds


def init_probe(failures, settings=None, cleanup=None, duration=0):
    clock, calls, logs, cleaned = RetryClock(), [], [], []
    client = object()
    def factory(**kwargs):
        calls.append(kwargs)
        clock.value += duration
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return client
    def release():
        cleaned.append(True)
        if cleanup:
            cleanup()
    def execute():
        return org.initialize_public_api(factory, release, settings, sleep=clock.sleep,
            clock=clock, jitter=lambda: 1, log=logs.append)
    return execute, client, clock, calls, logs, cleaned


def auth_wrapper(cause=None, message="Verification unavailable"):
    error = type("AuthenticationError", (Exception,), {})(message)
    error.__cause__ = cause
    return error


def test_sdk_init_first_attempt_needs_no_cleanup_or_wait():
    execute, client, clock, calls, logs, cleaned = init_probe([])
    assert execute() is client
    assert calls == [{"timeout": 15}] and clock.waits == [] and cleaned == []
    assert logs[-1]["status"] == "ready" and logs[-1]["attempt"] == 1


@pytest.mark.parametrize("cause", [TimeoutError("read timeout"), ConnectionError("temporary reset"),
    OSError(org.errno.ENETUNREACH, "temporary network unavailable"),
    type("WandbApiFailedError", (Exception,), {})("the service process is busy and did not respond in time"),
    type("WandbApiFailedError", (Exception,), {})("the service process is not running"),
    type("WandbApiFailedError", (Exception,), {})("context deadline exceeded"),
    type("WandbApiFailedError", (Exception,), {})("context canceled")])
def test_sdk_init_transient_authentication_wrappers_recover(cause):
    execute, client, clock, calls, logs, cleaned = init_probe([auth_wrapper(cause)])
    assert execute() is client
    assert len(calls) == 2 and len(cleaned) == 1 and clock.waits == [5]
    assert logs[0]["classification"] == "transient"


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_sdk_init_structured_transient_status_and_retry_after(status):
    error = Exception("body must not be exported")
    error.response = SimpleNamespace(http_status=status, headers={"Retry-After": "9", "Authorization": "SECRET"})
    execute, client, clock, calls, logs, cleaned = init_probe([auth_wrapper(error)])
    assert execute() is client and clock.waits == [9] and len(calls) == 2
    assert "SECRET" not in org.json.dumps(logs)


@pytest.mark.parametrize("error", [auth_wrapper(), auth_wrapper(message="invalid API key; context deadline exceeded"),
    PermissionError("access denied"), ValueError("unknown service state")])
def test_sdk_init_confirmed_or_ambiguous_authentication_failures_do_not_repeat(error):
    execute, _, clock, calls, _, cleaned = init_probe([error])
    with pytest.raises(type(error)):
        execute()
    assert len(calls) == len(cleaned) == 1 and clock.waits == []


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_sdk_init_rejection_wins_over_nested_timeout(status):
    error = auth_wrapper(TimeoutError())
    error.response = SimpleNamespace(status_code=status, headers={})
    execute, _, clock, calls, logs, _ = init_probe([error])
    with pytest.raises(type(error)):
        execute()
    assert len(calls) == 1 and clock.waits == [] and logs[0]["classification"] == "rejected"


def test_sdk_init_exhaustion_cleans_every_attempt_and_caps_exponential_backoff():
    settings = org.SDKInitRetry(initial_backoff=10, max_backoff=12)
    execute, _, clock, calls, _, cleaned = init_probe([TimeoutError()] * 5, settings)
    with pytest.raises(TimeoutError):
        execute()
    assert len(calls) == len(cleaned) == 5 and clock.waits == [10, 12, 12, 12]


def test_sdk_init_jitter_and_total_budget_prevent_extra_attempts():
    clock, logs, calls = RetryClock(), [], []
    def factory(**kwargs):
        calls.append(kwargs)
        raise TimeoutError()
    with pytest.raises(TimeoutError):
        org.initialize_public_api(factory, lambda: None, org.SDKInitRetry(total_budget=10),
            sleep=clock.sleep, clock=clock, jitter=lambda: 0, log=logs.append)
    assert clock.waits == [2.5, 5]
    assert len(calls) == 3 and calls[-1]["timeout"] <= 2
    assert clock.value <= 10


def test_sdk_init_late_success_is_released_instead_of_used_after_budget():
    execute, _, clock, calls, _, cleaned = init_probe([], org.SDKInitRetry(total_budget=10), duration=11)
    with pytest.raises(TimeoutError):
        execute()
    assert len(calls) == len(cleaned) == 1 and clock.waits == []


def test_sdk_init_does_not_retry_before_large_retry_after():
    error = ConnectionError()
    error.response = SimpleNamespace(status_code=429, headers={"Retry-After": "120"})
    execute, _, clock, calls, _, cleaned = init_probe([error])
    with pytest.raises(ConnectionError):
        execute()
    assert len(calls) == len(cleaned) == 1 and clock.waits == []


def test_sdk_init_cleanup_time_consumes_retry_budget():
    clock, calls = RetryClock(), []
    def factory(**kwargs):
        calls.append(kwargs)
        raise TimeoutError()
    def cleanup():
        clock.value += 11
    with pytest.raises(TimeoutError):
        org.initialize_public_api(factory, cleanup, org.SDKInitRetry(total_budget=10),
            sleep=clock.sleep, clock=clock, log=lambda e: None)
    assert len(calls) == 1 and clock.waits == []


@pytest.mark.parametrize("settings", [org.SDKInitRetry(attempts=0), org.SDKInitRetry(attempts=11),
    org.SDKInitRetry(total_budget=float("inf")), org.SDKInitRetry(multiplier=0),
    org.SDKInitRetry(max_backoff=1), org.SDKInitRetry(request_timeout=0)])
def test_sdk_init_rejects_unbounded_or_invalid_settings(settings):
    with pytest.raises(ValueError):
        org.initialize_public_api(lambda **kw: pytest.fail("must not initialize"), lambda: None, settings)


def test_sdk_init_cleanup_failure_and_cancellation_never_start_another_attempt():
    def failed_cleanup():
        raise RuntimeError("api_key=DO_NOT_LOG")
    execute, _, clock, calls, logs, _ = init_probe([TimeoutError()], cleanup=failed_cleanup)
    with pytest.raises(RuntimeError, match="cleanup"):
        execute()
    assert len(calls) == 1 and clock.waits == [] and "DO_NOT_LOG" not in org.json.dumps(logs)
    execute, _, clock, calls, _, cleaned = init_probe([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        execute()
    assert len(calls) == len(cleaned) == 1 and clock.waits == []


def test_sdk_init_logs_never_export_credentials_or_raw_errors():
    error = auth_wrapper(TimeoutError("Bearer PRIVATE_TOKEN api_key=PRIVATE_KEY Authorization: PRIVATE_HEADER"))
    execute, _, _, _, logs, _ = init_probe([error])
    execute()
    text = org.json.dumps(logs)
    assert not any(word in text for word in ("PRIVATE_TOKEN", "PRIVATE_KEY", "PRIVATE_HEADER", "Authorization", "Bearer"))
    assert "TimeoutError" in text


@pytest.mark.parametrize("fails", [False, True])
def test_sdk_init_logging_failure_still_cleans_up(fails):
    cleaned = []
    def factory(**kwargs):
        if fails:
            raise TimeoutError()
        return object()
    def log(event):
        raise OSError("diagnostics unavailable")
    with pytest.raises(OSError):
        org.initialize_public_api(factory, lambda: cleaned.append(True), log=log)
    assert cleaned == [True]


def test_connect_uses_supported_cleanup_and_refuses_active_scientific_run(monkeypatch):
    import sys
    clock = RetryClock()
    api = SimpleNamespace(viewer={"username": "test"}, project=lambda *a, **kw: SimpleNamespace(name=org.PROJECT, entity=org.ENTITY))
    fake = SimpleNamespace(Api=lambda **kwargs: api, teardown=lambda: None, run=object())
    monkeypatch.setitem(sys.modules, "wandb", fake)
    with pytest.raises(RuntimeError, match="isolated"):
        org.connect(org.ENTITY, org.PROJECT)
    fake.run = None
    assert org.connect(org.ENTITY, org.PROJECT, init_log=lambda e: None) is api


def make_retry_revision(tmp_path, monkeypatch, count=8, processed=4):
    api, args, originals, _ = make_option_f_bundle(tmp_path, monkeypatch, count=count)
    api.description_result = "proposed"
    assert org.option_f_maintenance(args, api) == 0
    args.continue_after_pilot = True
    if processed > 4:
        args.option_f_batch_size = processed - 4
        assert org.option_f_maintenance(args, api) == 0
    args.option_f_batch_size = 100
    previous = args.audit
    previous_sha = args.approved_manifest_sha256
    before = (args.output / "journal.jsonl").read_bytes()
    identity = (args.output / "operation.json").read_bytes()
    candidate = tmp_path / "retry-candidate"
    sha = org.prepare_option_f_retry_candidate(candidate, previous, previous_sha, args.output,
        Path(org.__file__), {"status": "passed", "fixture": True})
    args.audit, args.approved_manifest_sha256 = candidate, sha
    return api, args, originals, previous_sha, before, identity


def test_retry_revision_preserves_104_and_completes_1116_without_duplicate_mutations(tmp_path, monkeypatch):
    api, args, originals, old_sha, prefix, identity = make_retry_revision(tmp_path, monkeypatch, 1220, 104)
    completed_before = set(api.writes) | {org.OPTION_F_PILOT}
    assert len(completed_before) == 104
    checkpoint = org.read_json(args.audit / "resume_checkpoint.json")
    assert len(checkpoint["processed_run_ids"]) == 104 and len(checkpoint["pending_run_ids"]) == 1116
    with pytest.raises(ValueError, match="fresh verification gate"):
        org.option_f_maintenance(args, api)
    args.mode, args.allow_mutations = "verify", False
    assert org.option_f_maintenance(args, api) == 0
    args.mode, args.allow_mutations = "apply", True
    for _ in range(12):
        assert org.option_f_maintenance(args, api) == 0
    assert len(api.writes) == len(set(api.writes)) == 1219
    assert set(api.writes[103:]).isdisjoint(completed_before)
    assert len(api.writes[103:]) == 1116
    args.mode, args.allow_mutations = "verify", False
    assert org.option_f_maintenance(args, api) == 0
    assert (args.output / "journal.jsonl").read_bytes().startswith(prefix)
    assert (args.output / "operation.json").read_bytes() == identity
    assert all(api.data[rid]["summary_metrics"] == original["summary"] and api.data[rid]["notes"] == original["notes"]
               for rid, original in originals.items())
    with pytest.raises(ValueError, match="SHA256"):
        org.load_option_f_approved(args.audit, old_sha, option_f_enabled=True)


def test_retry_revision_failure_invalidates_gate_and_requires_readonly_recovery(tmp_path, monkeypatch):
    api, args, _, _, _, _ = make_retry_revision(tmp_path, monkeypatch)
    args.mode, args.allow_mutations = "verify", False
    assert org.option_f_maintenance(args, api) == 0
    live, count = org.option_f_live_inventory, [0]
    def postcheck_failure(client):
        count[0] += 1
        if count[0] == 2:
            raise ConnectionError("exhausted simulated read retries")
        return live(client)
    monkeypatch.setattr(org, "option_f_live_inventory", postcheck_failure)
    args.mode, args.allow_mutations = "apply", True
    assert org.option_f_maintenance(args, api) == 1
    writes = list(api.writes)
    with pytest.raises(ValueError, match="fresh verification gate"):
        org.option_f_maintenance(args, api)
    assert api.writes == writes
    monkeypatch.setattr(org, "option_f_live_inventory", live)
    args.mode, args.allow_mutations = "verify", False
    assert org.option_f_maintenance(args, api) == 0
    args.mode, args.allow_mutations = "apply", True
    assert org.option_f_maintenance(args, api) == 0 and api.writes == writes


def test_retry_revision_startup_exhaustion_finalizes_failure_without_writes(tmp_path, monkeypatch):
    api, args, _, _, _, _ = make_retry_revision(tmp_path, monkeypatch)
    args.mode, args.allow_mutations = "verify", False
    before = list(api.writes)
    def fail(*a, **kw):
        raise auth_wrapper(TimeoutError("private api_key=MUST_NOT_ESCAPE"))
    monkeypatch.setattr(org, "connect", fail)
    assert org.option_f_maintenance(args) == 1
    report = org.read_json(sorted(args.output.glob("*/option_f_report.json"))[-1])
    assert report["stopped_on_error"] and api.writes == before
    assert "MUST_NOT_ESCAPE" not in (args.output / "journal.jsonl").read_text()


@pytest.mark.parametrize("tamper", ["settings", "prefix", "identity", "source", "mapping"])
def test_retry_revision_source_journal_mapping_and_settings_guards(tmp_path, monkeypatch, tamper):
    api, args, _, _, _, _ = make_retry_revision(tmp_path, monkeypatch)
    args.mode, args.allow_mutations = "verify", False
    if tamper == "settings":
        args.sdk_init_attempts = 6
    elif tamper == "prefix":
        path = args.output / "journal.jsonl"
        path.write_bytes(b" " + path.read_bytes())
    elif tamper == "identity":
        (args.output / "operation.json").write_text("{}")
    elif tamper == "source":
        monkeypatch.setattr(org, "revision", lambda: "unexpected")
    else:
        with (args.audit / "transition_mapping.csv").open("a") as f:
            f.write("tamper")
    before = list(api.writes)
    with pytest.raises(ValueError):
        org.option_f_maintenance(args, api)
    assert api.writes == before
