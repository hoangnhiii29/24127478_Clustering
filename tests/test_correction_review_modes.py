"""Explicit full review selection must never grant trust or launch experiments."""
from pathlib import Path
import json
import pytest
from scripts.notebook_runtime import select_historical_run, review_status


@pytest.mark.parametrize("experiment,default,full", [
    ("EXP01", "exp01_full", "exp01_full"),
    ("EXP02", "exp02_reported", "exp02_reported"),
    ("EXP03", "exp03_checkpoint", "exp03_full"),
    ("EXP04", "exp04_smoke", "exp04_full"),
])
def test_scope_selection_is_explicit(monkeypatch, experiment, default, full):
    monkeypatch.delenv("TANGO_REVIEW_SCOPE", raising=False)
    monkeypatch.delenv("TANGO_BENCHMARK_STAGE", raising=False)
    assert select_historical_run(".", experiment).endswith(default)
    assert select_historical_run(".", experiment, scope="full").endswith(full)
    assert select_historical_run(".", experiment, "chosen_run", scope="full") == "chosen_run"
    if experiment == "EXP02":
        assert select_historical_run(".", experiment, stage="grid").endswith("exp02_grid")


def test_same_current_fingerprint_does_not_bypass_historical_trust(tmp_path, monkeypatch):
    from scripts import notebook_runtime
    from experiments.exp06_new_datasets import computation_version
    (tmp_path / "manifest.json").write_text(json.dumps({"experiment": "EXP06",
        "implementation": computation_version()}), encoding="utf-8")
    monkeypatch.setenv("TANGO_WORKFLOW_MODE", "historical_review")
    monkeypatch.setattr(notebook_runtime, "historical_source_for", lambda *a, **kw: Path("producer"))
    def reject(*args):
        raise ValueError("untrusted test manifest")
    monkeypatch.setattr(notebook_runtime, "review_run", reject)
    status = review_status(tmp_path, tmp_path)
    assert status["valid"] is False
    assert "untrusted test manifest" in status["errors"]
