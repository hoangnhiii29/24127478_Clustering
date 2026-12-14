"""Shared notebook authentication and W&B initialization; no scientific changes."""

import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def configure_tracking(state):
    """Resolve auto/online without an interactive login or exposing credentials.

    Called after dependency setup, inside the notebook process (Colab Secrets
    cannot be fetched from experiment subprocesses). A bounded child process
    verifies credentials without changing the notebook's W&B singleton. Missing
    credentials or failed verification select offline tracking. Historical review
    never fetches credentials or contacts W&B.
    """
    requested = state.get("WANDB_MODE", "auto")
    effective = "disabled" if requested == "disabled" else "offline"
    reason = "explicit_" + effective
    credential_source = None
    if state["WORKFLOW"] == "historical_review":
        reason = "historical_review"
    elif requested in {"auto", "online"}:
        key = os.environ.get("WANDB_API_KEY", "").strip()
        if key:
            credential_source = "environment"
        elif state["IN_COLAB"]:
            try:
                from google.colab import userdata
                key = (userdata.get("WANDB_API_KEY") or "").strip()
                if key:
                    credential_source = "colab_secret"
            except Exception:
                # Secret access errors may be shown by Colab itself. Never
                # serialize exceptions, returned secrets, or the environment.
                key = ""
        reason = "credentials_unavailable"
        if key:
            os.environ["WANDB_API_KEY"] = key
            try:
                probe = subprocess.run(
                    [sys.executable, "-c",
                     "import wandb; wandb.Api(timeout=10).viewer"],
                    cwd=state["project_root"], env=dict(os.environ),
                    capture_output=True, text=True, timeout=20,
                )
                if probe.returncode == 0:
                    effective, reason = "online", "authentication_verified"
                else:
                    reason = "authentication_unavailable"
            except (OSError, subprocess.TimeoutExpired):
                reason = "authentication_unavailable"
    os.environ.update(WANDB_MODE=effective, TANGO_WANDB_MODE=effective,
                      TANGO_EXP06_WANDB_MODE=effective)
    os.environ.pop("TANGO_WANDB_ONLINE_UNAVAILABLE", None)
    summary = {"requested_mode": requested, "effective_mode": effective,
               "reason": reason, "credential_source": credential_source,
               "project": os.environ["WANDB_PROJECT"],
               "entity": os.environ.get("WANDB_ENTITY") or None}
    state["WANDB_TRACKING"] = summary
    if state["WORKFLOW"] != "historical_review":
        folder = Path(state["TRACKING_ROOT"])
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        with (folder / ("setup_" + stamp + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
    print("W&B tracking:", json.dumps(summary))
    return summary


def wandb_cli_args():
    """Pass the notebook's project/entity explicitly to every runner family."""
    args = ["--wandb-project", os.environ.get("WANDB_PROJECT", "tango-reproduction")]
    if os.environ.get("WANDB_ENTITY"):
        args += ["--wandb-entity", os.environ["WANDB_ENTITY"]]
    return args


def init_wandb_run(**kwargs):
    """Retain offline records if online initialization becomes unavailable.

    An online initialization failure changes subsequent initializations in this
    process to offline, avoiding repeated network waits for every configuration.
    Existing runs and their files are never deleted or resubmitted.
    """
    import wandb

    options = dict(kwargs)
    if options.get("mode") == "online" and os.environ.get("TANGO_WANDB_ONLINE_UNAVAILABLE") == "1":
        options["mode"] = "offline"
    try:
        return wandb.init(**options)
    except Exception as error:
        if options.get("mode") != "online":
            raise
        os.environ["TANGO_WANDB_ONLINE_UNAVAILABLE"] = "1"
        print(f"W&B online initialization unavailable ({type(error).__name__}); recording offline.")
        return wandb.init(**{**options, "mode": "offline"})


def run_mode(run, default):
    """Read the actual mode after a possible offline fallback."""
    return getattr(getattr(run, "settings", None), "mode", default)
