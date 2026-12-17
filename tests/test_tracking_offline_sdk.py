"""One isolated offline SDK fixture; it must never be synced as an experiment."""

import json
import os
from pathlib import Path
import subprocess
import sys


def test_pinned_sdk_accepts_metadata_and_writes_only_offline_records(tmp_path):
    root = Path(__file__).resolve().parents[1]
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "TANGO_"))}
    environment.update(WANDB_MODE="offline", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true",
        WANDB_ERROR_REPORTING="false", WANDB_CONSOLE="off", WANDB_SILENT="true",
        PYTHONDONTWRITEBYTECODE="1", WANDB_CONFIG_DIR=str(tmp_path / "config"),
        WANDB_CACHE_DIR=str(tmp_path / "cache"), WANDB_DATA_DIR=str(tmp_path / "data"),
        TRACKING_FIXTURE_OUTPUT=str(tmp_path))
    code = '''
import inspect, json, os
from pathlib import Path
import wandb
from src.wandb_tracking import init_wandb_run, tracking_metadata
out = Path(os.environ["TRACKING_FIXTURE_OUTPUT"])
metadata = tracking_metadata("EXP06", "smoke", identity="offline-sdk-fixture", platform="local")
assert set(metadata.init_kwargs()) <= set(inspect.signature(wandb.init).parameters)
with init_wandb_run(project="local-tracking-sdk-tests", mode="offline", dir=str(out),
                    config={"test_fixture_only": True, "scientific_results": False},
                    **metadata.init_kwargs()) as run:
    assert run.name == metadata.name and run.group == metadata.group
    assert run.job_type == metadata.job_type and tuple(run.tags) == metadata.tags
    assert run.settings.mode == "offline"
    run.log({"tracking_fixture_only": 1})
    identity = run.id
wandb.teardown()
binaries = list((out / "wandb").glob("offline-run-*/run-*.wandb"))
assert len(binaries) == 1
(out / "offline_sdk_result.json").write_text(json.dumps({"mode": "offline", "run_id": identity,
    "fixture_only": True, "remote_run_created": False, "binary_count": len(binaries)}))
'''
    completed = subprocess.run([sys.executable, "-B", "-c", code], cwd=root,
                               env=environment, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads((tmp_path / "offline_sdk_result.json").read_text())
    assert result["mode"] == "offline" and result["fixture_only"]
    assert not result["remote_run_created"] and result["binary_count"] == 1
