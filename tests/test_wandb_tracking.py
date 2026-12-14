"""Automatic authentication and failure fallback never change scientific inputs."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import nbformat
import pytest

from src.notebook_controls import configure_run
from src.wandb_tracking import configure_tracking, init_wandb_run, wandb_cli_args


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for key in list(os.environ):
        if key.startswith(("WANDB_", "TANGO_")):
            del os.environ[key]
    values = {"SOURCE_REF": "", "REPO_URL": "https://example.invalid/repo.git",
              "EXPERIMENT": "EXP01", "WORKFLOW": "fresh", "RUN_SCOPE": "smoke",
              "BENCHMARK_STAGE": "reported", "RUN_LABEL": "test", "USE_DRIVE": False,
              "OUTPUT_ROOT": str(tmp_path / "runs"), "BUNDLE_ID": "",
              "BUNDLE_SOURCE": "file", "BUNDLE_LOCATION": "",
              "WANDB_MODE": "auto", "WANDB_PROJECT": "chosen-project", "WANDB_ENTITY": "chosen-team"}
    return configure_run(tmp_path, False, values, expected_experiment="EXP01")


def test_no_key_records_offline_without_prompt_or_network(state, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected network probe"))
    result = configure_tracking(state)
    assert result["effective_mode"] == "offline"
    assert result["reason"] == "credentials_unavailable"
    assert os.environ["TANGO_WANDB_MODE"] == os.environ["TANGO_EXP06_WANDB_MODE"] == "offline"
    assert not state["RUN_OUTPUT"].exists()


def test_colab_secret_enables_all_runner_modes_without_leaking_key(state, monkeypatch, capsys):
    calls = []
    secret = "private-test-credential"
    state["IN_COLAB"] = True
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(
        userdata=SimpleNamespace(get=lambda name: secret if name == "WANDB_API_KEY" else pytest.fail(name))))

    def probe(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=secret, stderr=secret)

    monkeypatch.setattr(subprocess, "run", probe)
    result = configure_tracking(state)
    assert result["effective_mode"] == "online" and result["credential_source"] == "colab_secret"
    assert os.environ["WANDB_API_KEY"] == secret
    assert os.environ["TANGO_WANDB_MODE"] == os.environ["TANGO_EXP06_WANDB_MODE"] == "online"
    assert calls[0][1]["timeout"] == 20
    assert secret not in str(calls[0][0])  # Never pass credentials on the command line.
    assert secret not in capsys.readouterr().out
    receipts = list(state["TRACKING_ROOT"].glob("setup_*.json"))
    assert len(receipts) == 1
    assert secret not in receipts[0].read_text()
    assert json.loads(receipts[0].read_text()) == result
    assert wandb_cli_args() == ["--wandb-project", "chosen-project", "--wandb-entity", "chosen-team"]


@pytest.mark.parametrize("failure", ["rejected", "timeout"])
def test_failed_authentication_falls_back_and_preserves_prior_receipts(state, monkeypatch, capsys, failure):
    os.environ["WANDB_API_KEY"] = "private-test-credential"
    sentinel = state["TRACKING_ROOT"] / "setup_original.json"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("original evidence")

    def probe(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args[0], 20, output="private-test-credential")
        return SimpleNamespace(returncode=1, stderr="private-test-credential")

    monkeypatch.setattr(subprocess, "run", probe)
    assert configure_tracking(state)["effective_mode"] == "offline"
    assert sentinel.read_text() == "original evidence"
    assert "private-test-credential" not in capsys.readouterr().out


@pytest.mark.parametrize("reason", ["offline", "disabled", "historical_review"])
def test_explicit_offline_disabled_and_historical_review_do_not_read_secrets(state, monkeypatch, reason):
    state["IN_COLAB"] = True
    if reason == "historical_review":
        state["WORKFLOW"] = reason
    else:
        state["WANDB_MODE"] = reason
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=SimpleNamespace(
        get=lambda *a: pytest.fail("Unexpected secret access"))))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected authentication"))
    assert configure_tracking(state)["effective_mode"] == ("disabled" if reason == "disabled" else "offline")
    if reason == "historical_review":
        assert not state["TRACKING_ROOT"].exists()


def test_inaccessible_secret_continues_offline(state, monkeypatch):
    state["IN_COLAB"] = True

    def unavailable(name):
        raise RuntimeError("Notebook access denied")

    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=SimpleNamespace(get=unavailable)))
    assert configure_tracking(state)["effective_mode"] == "offline"


def test_online_init_failure_retries_offline_once_with_identical_scientific_config(state, monkeypatch, capsys):
    calls = []

    def initialize(**kwargs):
        calls.append(kwargs)
        if kwargs["mode"] == "online":
            raise RuntimeError("authentication failed: private-test-credential")
        return SimpleNamespace(settings=SimpleNamespace(mode=kwargs["mode"]))

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=initialize))
    config = {"dataset": "wine", "seed": 42, "parameters": {"k": 20}}
    arguments = dict(project="chosen-project", entity="chosen-team", mode="online", config=config)
    assert init_wandb_run(**arguments).settings.mode == "offline"
    assert init_wandb_run(**arguments).settings.mode == "offline"
    assert [c["mode"] for c in calls] == ["online", "offline", "offline"]
    assert all({k: v for k, v in c.items() if k != "mode"} ==
               {k: v for k, v in arguments.items() if k != "mode"} for c in calls)
    assert arguments["mode"] == "online"
    assert "private-test-credential" not in capsys.readouterr().out


def test_all_notebooks_expose_tracking_controls_and_authenticate_after_setup():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "notebooks").glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        code = {tag.removeprefix("tango-control-"): cell.source for cell in notebook.cells
                for tag in cell.metadata.get("tags", []) if tag.startswith("tango-control-")}
        assert 'WANDB_MODE = "auto"' in code["A"]
        assert 'WANDB_PROJECT = "tango-reproduction"' in code["A"]
        assert 'WANDB_ENTITY = ""' in code["A"]
        assert "configure_tracking(_tango_control)" in code["D"]
        assert "userdata.get" not in code["B"]  # Dependencies have not been installed yet.


@pytest.mark.parametrize("study", ["a", "b"])
def test_exp05_notebook_passes_selected_mode_project_and_entity(state, monkeypatch, study):
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(next((root / "notebooks").glob("05" + study + "_*.ipynb")), as_version=4)
    source = next(c.source for c in notebook.cells if c.cell_type == "code"
                  and "experiments.exp05_ablation" in c.source)
    calls = []
    os.environ["TANGO_WANDB_MODE"] = "online"

    def runner(command, **kwargs):
        calls.append((command, kwargs["env"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", runner)
    exec(source, {"os": os, "subprocess": subprocess, "sys": sys, "Path": Path,
                  "execution_requested": True, "WORKFLOW_MODE": "fresh", "study": study.upper(),
                  "project_root": root, "wandb_cli_args": wandb_cli_args})
    assert len(calls) == 1
    command, environment = calls[0]
    assert command[command.index("--wandb") + 1] == "online"
    assert command[command.index("--wandb-project") + 1] == "chosen-project"
    assert command[command.index("--wandb-entity") + 1] == "chosen-team"
    assert environment["TANGO_WANDB_MODE"] == "online"


def test_configuration_tracker_retains_offline_fallback_receipts_and_metrics(state, monkeypatch):
    from src.experiment_store import WandbTracker

    logs, configurations = [], []

    class Run:
        id = "test-id"
        dir = str(state["RUN_OUTPUT"] / "wandb/offline-run-test/files")
        settings = SimpleNamespace(mode="offline")

        def __init__(self):
            self.config, self.summary = {}, {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def log(self, values):
            logs.append(values)

        @property
        def url(self):
            pytest.fail("An offline fallback must not claim an online URL")

    def initialize(**kwargs):
        if kwargs["mode"] == "online":
            raise RuntimeError("connection unavailable")
        configurations.append(kwargs["config"])
        return Run()

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=initialize, Settings=lambda **kw: kw))
    state["RUN_OUTPUT"].mkdir(parents=True)
    tracker = WandbTracker("online", "chosen-project", "chosen-team")
    record = {"config_id": "configuration-1", "experiment": "EXP01", "dataset": "wine",
              "seed": 42, "parameters": {"k": 20}, "status": "completed", "ARI": 0.5, "NMI": 0.6}
    tracker.log(record, {}, state["RUN_OUTPUT"])
    tracker.log({**record, "config_id": "configuration-2"}, {}, state["RUN_OUTPUT"])
    assert not tracker.errors
    assert logs == [{"ARI": 0.5, "NMI": 0.6}] * 2
    assert all(c["seed"] == 42 and c["parameters"] == {"k": 20} for c in configurations)
    ledger = json.loads((state["RUN_OUTPUT"] / "tracking.json").read_text())
    assert [r["config_id"] for r in ledger["runs"]] == ["configuration-1", "configuration-2"]
    assert all(r["mode"] == "offline" and r["url"] is None for r in ledger["runs"])


@pytest.mark.parametrize("index", ["01", "02", "03", "04"])
def test_reproduction_notebook_passes_online_project_entity_to_runner(state, monkeypatch, index):
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(next((root / "notebooks").glob(index + "_*.ipynb")), as_version=4)
    source = next(c.source for c in notebook.cells if c.cell_type == "code" and "_command =" in c.source)
    calls = []
    os.environ["TANGO_WANDB_MODE"] = "online"
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: calls.append(command))
    exec(source, {"os": os, "subprocess": subprocess, "sys": sys, "WORKFLOW_MODE": "fresh",
                  "project_root": root, "wandb_cli_args": wandb_cli_args})
    assert len(calls) == 1
    command = calls[0]
    assert command[command.index("--wandb") + 1] == "online"
    assert command[command.index("--wandb-project") + 1] == "chosen-project"
    assert command[command.index("--wandb-entity") + 1] == "chosen-team"
