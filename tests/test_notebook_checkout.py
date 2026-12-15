"""Exercise embedded Colab bootstrap after a restart outside the checkout."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts.notebook_setup_code import environment_cells


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(path.name for path in (ROOT / "notebooks").glob("*.ipynb"))


def bootstrap_source(filename=None):
    if filename is None:
        source = environment_cells()[1].source
    else:
        notebook = json.loads((ROOT / "notebooks" / filename).read_text(encoding="utf-8"))
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if "tango-control-B" in cell.get("metadata", {}).get("tags", []))
    # Stop before imports/storage/dependencies; exercise the actual discovery
    # and immutable HEAD guard without an experiment or a network install.
    return source.split("os.chdir(project_root)", 1)[0]


def make_project(path):
    (path / "src").mkdir(parents=True)
    (path / "src/model.py").write_text("# fixture\n", encoding="utf-8")
    (path / "requirements-colab.txt").write_text("# fixture\n", encoding="utf-8")


@pytest.fixture
def colab_checkout(tmp_path, monkeypatch):
    content = tmp_path / "content"
    checkout = content / "TANGO_Project"
    make_project(checkout)
    monkeypatch.chdir(content)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.delenv("TANGO_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("TANGO_CHECKOUT_DIR", str(checkout))
    monkeypatch.setenv("TANGO_SOURCE_REF", "a" * 40)
    original = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace()
                        if name == "google.colab" else original(name))
    state = SimpleNamespace(content=content, checkout=checkout, head="a" * 40, checks=[])

    def head(command, **kwargs):
        assert command == ["git", "-C", str(state.checkout.resolve()), "rev-parse", "HEAD"]
        assert kwargs == {"text": True}
        state.checks.append(command)
        return state.head

    monkeypatch.setattr(subprocess, "check_output", head)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Existing checkout must not clone/install/switch"))
    return state


@pytest.mark.parametrize("filename", [None, *NOTEBOOKS], ids=["template", *NOTEBOOKS])
def test_restart_finds_existing_checkout_outside_cwd(colab_checkout, filename):
    state = colab_checkout
    before = {path.relative_to(state.checkout): path.read_bytes()
              for path in state.checkout.rglob("*") if path.is_file()}
    namespace = {}
    exec(bootstrap_source(filename), namespace)
    assert namespace["IN_COLAB"] is True
    assert namespace["project_root"] == state.checkout.resolve()
    assert Path.cwd() == state.content
    assert len(state.checks) == 1
    assert before == {path.relative_to(state.checkout): path.read_bytes()
                      for path in state.checkout.rglob("*") if path.is_file()}


@pytest.mark.parametrize("filename", [None, *NOTEBOOKS], ids=["template", *NOTEBOOKS])
def test_discovered_checkout_still_requires_exact_source_pin(colab_checkout, filename):
    colab_checkout.head = "b" * 40
    with pytest.raises(RuntimeError, match="Checkout differs from SOURCE_REF"):
        exec(bootstrap_source(filename), {})
    assert len(colab_checkout.checks) == 1


@pytest.mark.parametrize("missing", ["src/model.py", "requirements-colab.txt"])
def test_incomplete_existing_directory_reports_missing_project_files(colab_checkout, missing):
    state = colab_checkout
    (state.checkout / missing).unlink()
    with pytest.raises(RuntimeError, match="missing src/model.py or requirements-colab.txt") as error:
        exec(bootstrap_source(), {})
    assert str(state.checkout) in str(error.value)
    assert state.checks == []


def test_explicit_project_root_takes_precedence_over_checkout_hint(colab_checkout, monkeypatch):
    state = colab_checkout
    explicit = state.content / "chosen_project"
    make_project(explicit)
    monkeypatch.setenv("TANGO_PROJECT_ROOT", str(explicit))
    state.checkout = explicit
    namespace = {}
    exec(bootstrap_source(), namespace)
    assert namespace["project_root"] == explicit.resolve()


def test_missing_checkout_clones_once_at_pinned_revision(colab_checkout, monkeypatch):
    state = colab_checkout
    state.checkout = state.content / "new_checkout"
    monkeypatch.setenv("TANGO_CHECKOUT_DIR", str(state.checkout))
    calls = []

    def clone(command, **kwargs):
        assert kwargs == {"check": True}
        calls.append(command)
        if "clone" in command:
            assert "--no-checkout" in command
            assert command[-1] == str(state.checkout)
            make_project(state.checkout)
        else:
            assert command == ["git", "-C", str(state.checkout), "checkout", "--detach", state.head]

    monkeypatch.setattr(subprocess, "run", clone)
    namespace = {}
    exec(bootstrap_source(), namespace)
    assert len(calls) == 2 and len(state.checks) == 1
    assert namespace["project_root"] == state.checkout.resolve()


def test_local_session_does_not_select_colab_checkout_hint(colab_checkout, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="Clone the repository and set TANGO_PROJECT_ROOT"):
        exec(bootstrap_source(), {})
    assert colab_checkout.checks == []
