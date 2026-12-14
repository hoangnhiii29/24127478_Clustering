"""Notebook source pin guards and genuinely read-only EXP06 load_results."""
import json
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import pytest
from experiments import exp06_new_datasets as runner
from scripts.notebook_setup_code import environment_cells


def test_colab_setup_refuses_missing_immutable_pin(monkeypatch):
    original = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace()
                        if name == "google.colab" else original(name))
    monkeypatch.delenv("TANGO_SOURCE_REF", raising=False)
    with pytest.raises(RuntimeError, match="official published commit"):
        exec(environment_cells()[1].source, {})


def test_setup_refuses_mismatched_checkout_without_installing_or_switching(monkeypatch):
    import subprocess
    monkeypatch.setenv("TANGO_SOURCE_REF", "0" * 40)
    monkeypatch.setenv("TANGO_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "1" * 40)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Must not clone/install/switch"))
    with pytest.raises(RuntimeError, match="Checkout differs"):
        exec(environment_cells()[1].source, {})


def test_exp06_load_results_does_not_lock_render_or_rewrite(tmp_path, monkeypatch):
    manifest = {"mode": "smoke", "implementation": {"sha256": "source"}, "counts": {"completed": 2}}
    path = tmp_path / "manifest.json"; path.write_text(json.dumps(manifest))
    before = path.read_bytes(); verified = []
    monkeypatch.setattr(runner, "_verify", lambda output, data: verified.append((output, data)))
    monkeypatch.setattr(runner, "run_directory_lock", lambda *a: pytest.fail("Review acquired writer lock"))
    result = runner.run_experiment(mode="load_results", output=tmp_path)
    assert result["review_only"] and result["counts"] == {"completed": 2}
    assert verified == [(tmp_path, manifest)]
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
