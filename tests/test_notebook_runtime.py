"""Colab installation, stale imports and restart diagnostics at notebook setup."""

import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.notebook_runtime import check_environment
from scripts.notebook_setup_code import environment_cells


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def environment(tmp_path, monkeypatch):
    versions = {"numpy": "2.4.6", "scipy": "1.17.1", "scikit-learn": "1.9.1", "wandb": "0.31.3"}
    (tmp_path / "requirements-colab.txt").write_text(
        "# Test pins\n" + "\n".join(f"{name}=={version}" for name, version in versions.items()),
        encoding="utf-8")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.delenv("TANGO_WORKFLOW_MODE", raising=False)
    for name in ("numpy", "scipy", "sklearn", "wandb"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    def version(name):
        if name not in versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    return tmp_path, versions


@pytest.mark.parametrize("mode", [None, "fresh", "resume", "historical_review"])
def test_matching_installation_and_imports_keep_workflow(environment, monkeypatch, mode):
    root, versions = environment
    if mode is not None:
        monkeypatch.setenv("TANGO_WORKFLOW_MODE", mode)
    for name, version in versions.items():
        module_name = "sklearn" if name == "scikit-learn" else name
        monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(__version__=version))
    # The host kernel is independent of experiment pins.
    monkeypatch.setitem(sys.modules, "ipykernel", SimpleNamespace(__version__="host-version"))
    assert check_environment(root) == (mode or "historical_review")


def test_all_stale_imports_are_reported_without_reloading(environment, monkeypatch):
    root, _ = environment
    old_numpy = SimpleNamespace(__version__="2.0.0")
    old_sklearn = SimpleNamespace(__version__="1.5.0")
    monkeypatch.setitem(sys.modules, "numpy", old_numpy)
    monkeypatch.setitem(sys.modules, "sklearn", old_sklearn)
    with pytest.raises(RuntimeError) as error:
        check_environment(root)
    message = str(error.value)
    assert "numpy: imported 2.0.0, installed 2.4.6, require 2.4.6" in message
    assert "scikit-learn: imported 1.5.0, installed 1.9.1, require 1.9.1" in message
    assert "Runtime > Restart session" in message and "Run all from Cell A" in message
    assert sys.modules["numpy"] is old_numpy and sys.modules["sklearn"] is old_sklearn
    # Simulate a restarted kernel: the pinned installation now imports cleanly.
    monkeypatch.delitem(sys.modules, "numpy")
    monkeypatch.delitem(sys.modules, "sklearn")
    assert check_environment(root) == "historical_review"


def test_missing_and_wrong_installed_versions_require_installation(environment):
    root, versions = environment
    del versions["numpy"]
    versions["scipy"] = "1.0.0"
    with pytest.raises(RuntimeError) as error:
        check_environment(root)
    assert "numpy: require 2.4.6, not installed" in str(error.value)
    assert "scipy: require 1.17.1, installed 1.0.0" in str(error.value)
    assert "Install requirements-colab.txt" in str(error.value)


def test_unimported_pinned_packages_are_not_loaded_by_check(environment):
    root, _ = environment
    assert check_environment(root) == "historical_review"
    assert not {"numpy", "scipy", "sklearn", "wandb"}.intersection(sys.modules)


def test_unsupported_python_and_workflow_still_fail(environment, monkeypatch):
    root, _ = environment
    monkeypatch.setenv("TANGO_WORKFLOW_MODE", "typo")
    with pytest.raises(ValueError, match="TANGO_WORKFLOW_MODE"):
        check_environment(root)
    monkeypatch.setattr(sys, "version_info", (3, 10))
    with pytest.raises(RuntimeError, match="Python >=3.11"):
        check_environment(root)


def test_colab_requirements_preserve_experiment_pins_without_host_tooling():
    def pins(filename):
        return dict(line.split("==") for line in (ROOT / filename).read_text(encoding="utf-8").splitlines()
                    if "==" in line and not line.lstrip().startswith("#"))

    colab, local = pins("requirements-colab.txt"), pins("requirements.txt")
    assert colab == {name: local[name] for name in (
        "numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "seaborn", "networkx",
        "wandb", "psutil", "threadpoolctl")}
    assert {"ipykernel", "nbformat", "nbclient", "nbconvert"}.issubset(local)


def test_colab_setup_installs_then_checks_without_importing_experiment_packages(environment, monkeypatch):
    root, versions = environment
    (root / "src").mkdir()
    (root / "src/model.py").touch()
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("TANGO_PROJECT_ROOT", str(root))
    monkeypatch.setenv("TANGO_SOURCE_REF", "a" * 40)
    monkeypatch.setenv("TANGO_PREPARE_DATA", "0")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace())
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "a" * 40)
    installed_numpy = versions.pop("numpy")
    calls = []

    def install(command, **kwargs):
        assert command == [sys.executable, "-m", "pip", "install", "-q", "-r",
                           str(root / "requirements-colab.txt")]
        assert kwargs == {"check": True}
        calls.append(command)
        versions["numpy"] = installed_numpy

    monkeypatch.setattr(subprocess, "run", install)
    namespace = {}
    exec(environment_cells()[1].source, namespace)
    assert len(calls) == 1
    assert namespace["IN_COLAB"] is True
    assert namespace["WORKFLOW_MODE"] == "historical_review"
    assert not {"numpy", "scipy", "sklearn", "wandb"}.intersection(sys.modules)
