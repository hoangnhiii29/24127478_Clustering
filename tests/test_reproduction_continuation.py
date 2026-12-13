"""Unattended continuation must leave truthful terminal state after failures."""

import json

import pytest

from scripts import continue_reproduction as continuation
from scripts import report_reproduction as reporting


def _state(root):
    return json.loads(next(root.glob("results/reproduction_continuation/*/state.json")).read_text())


def test_failed_child_stops_sequence_and_records_exit_code(tmp_path, monkeypatch):
    calls = []

    class Child:
        pid = 123

        def wait(self):
            return 17

    def launch(*args, **kwargs):
        calls.append(args)
        return Child()

    monkeypatch.setattr(continuation, "ROOT", tmp_path)
    monkeypatch.setattr(continuation.subprocess, "Popen", launch)
    assert continuation.main() == 17
    state = _state(tmp_path)
    assert state["status"] == "failed"
    assert state["failed_step"] == "EXP02_grid"
    assert len(calls) == len(state["steps"]) == 1
    assert state["steps"][0]["exit_code"] == 17


def test_spawn_error_is_not_left_running(tmp_path, monkeypatch):
    def launch(*args, **kwargs):
        raise OSError("interpreter unavailable")

    monkeypatch.setattr(continuation, "ROOT", tmp_path)
    monkeypatch.setattr(continuation.subprocess, "Popen", launch)
    assert continuation.main() == 1
    state = _state(tmp_path)
    assert state["status"] == "failed"
    assert state["steps"][0]["error_type"] == "OSError"
    assert state["steps"][0]["end_timestamp"]


def test_interrupt_stops_owned_child_and_records_interruption(tmp_path, monkeypatch):
    class Child:
        pid = 123
        waits = 0
        terminated = False

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt()
            return 0

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    child = Child()
    monkeypatch.setattr(continuation, "ROOT", tmp_path)
    monkeypatch.setattr(continuation.subprocess, "Popen", lambda *a, **k: child)
    assert continuation.main() == 130
    state = _state(tmp_path)
    assert state["status"] == state["steps"][0]["status"] == "interrupted"
    assert child.terminated


def test_live_manifest_does_not_claim_artifact_inventory_validation(tmp_path, monkeypatch):
    output = tmp_path / "results" / "reproduction" / "exp01_full"
    output.mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (output / "manifest.json").write_text(json.dumps({
        "active_configuration_ids": [], "experiment": "EXP01", "stage": "reported",
        "execution_mode": "full", "artifact_hashes": {},
    }))
    monkeypatch.setattr(reporting, "ROOT", tmp_path)
    monkeypatch.setattr(reporting, "validate_run", lambda *a: {
        "valid": True, "checked_configurations": 0, "checked_artifacts": 0,
    })
    assert reporting.main() == 0
    report = (tmp_path / "docs" / "experimental_reproduction_report.md").read_text(encoding="utf-8")
    assert "Checkpoint hợp lệ; artifact inventory đang chờ" in report
