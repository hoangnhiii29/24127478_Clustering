"""Shared notebook authentication and W&B initialization; no scientific changes."""

import json
import os
import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


FRESH_PROJECT = "tango_reproduction_final"
DEFAULT_ENTITY = "nhnhi2436-faculty-of-it-university-of-science-vnuhcm"
TRACKING_SCHEMA = "TANGO-tracking-1"
SCOPES = {"DEBUG": {"smoke"},
          **{e: {"smoke", "full"} for e in ("EXP01", "EXP02", "EXP03", "EXP04", "EXP06")},
          **{e: {"smoke", "core", "extended"} for e in ("EXP05A", "EXP05B")}}


def tracking_digest(value):
    """Hash a tracking observation, independently of scientific ID generation."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _token(value):
    """Normalize `value` to a nonempty run-name component and return it."""
    token = re.sub(r"[^A-Za-z0-9.-]+", "-", str(value)).strip("-.")
    if not token:
        raise ValueError("Empty tracking name component")
    return token


@dataclass(frozen=True)
class TrackingMetadata:
    """Presentation only; never an input to a scientific hash or resume guard."""
    name: str
    group: str
    tags: tuple
    job_type: str

    def init_kwargs(self):
        """Return this run's name, group, job type, and list of tags for W&B initialization."""
        return {**asdict(self), "tags": list(self.tags)}


def tracking_metadata(experiment, scope, *, record=None, stage=None, identity=None,
                      run_label=None, platform=None, purpose="experiment", observation=None):
    """Build metadata from verified runner inputs without mutating those inputs.

    A config/study/batch suffix and output label distinguish settings and fresh
    executions. Missing/conflicting scientific scope is rejected, never guessed
    from a filename. Callers handling legacy evidence must keep its old metadata.
    """
    record = record or {}
    if experiment not in SCOPES or scope not in SCOPES[experiment]:
        raise ValueError("Unsupported experiment/scientific scope")
    if record.get("experiment", experiment) != experiment:
        raise ValueError("Conflicting tracking experiment")
    if record.get("execution_mode", scope) != scope:
        raise ValueError("Conflicting tracking scope")
    if purpose not in {"experiment", "result-export"}:
        raise ValueError("Unsupported tracking purpose")
    stage_values = {v for v in (stage, record.get("protocol_stage")) if v is not None}
    if experiment == "EXP02":
        if len(stage_values) != 1 or next(iter(stage_values)) not in {"reported", "grid"}:
            raise ValueError("EXP02 requires one verified reported/grid stage")
        stage = next(iter(stage_values))
    else:
        stage = None
    group = "_".join(filter(None, (experiment, scope, stage)))
    tags = [experiment.lower(), scope]
    if stage:
        tags.append(stage)
    category = ("ablation" if experiment in {"EXP04", "EXP05A", "EXP05B"} else
                "evaluation" if experiment == "EXP06" else
                "debug" if experiment == "DEBUG" else "reproduction")
    tags.append(category)
    if platform is None:
        platform = os.environ.get("TANGO_EXECUTION_PLATFORM")
    if platform is not None:
        if platform not in {"colab", "local"}:
            raise ValueError("Unknown execution platform")
        tags.append(platform)
    parts = [experiment, scope]
    if stage:
        parts.append(stage)
    if purpose == "result-export":
        unit, job_type = "batch", "result-export"
        parts.append("ResultExport")
        tags.append("result-export")
    elif experiment.startswith("EXP05"):
        unit, job_type = "study", "ablation-study"
        parts.append("DependencyWeight" if experiment == "EXP05A" else "DensityWeight")
    elif experiment == "EXP06":
        unit, job_type = "batch", "benchmark-batch"
        parts.append("BenchmarkBatch")
    else:
        unit = "debug" if experiment == "DEBUG" else "configuration"
        job_type = unit
        if not record.get("dataset") or not record.get("algorithm"):
            raise ValueError("Configuration/debug tracking requires dataset and algorithm")
        parts.append(_token(record["dataset"]))
        method = record.get("variant") or record["algorithm"]
        method = {"Quick Shift": "QuickShift", "TANGO (typicality)": "TANGO-typicality"}.get(method, method)
        parts.append(_token(method))
        tags.append(_token(method).lower())
        params = record.get("parameters") or {}
        for key, label in (("k", "k"), ("similarity_quantile", "sq"),
                           ("density_threshold", "dt"), ("beta", "beta")):
            if key in params and params[key] is not None:
                parts.append(label + _token(params[key]))
        if record.get("seed") is not None:
            parts.append("seed" + _token(record["seed"]))
    tags.append(unit)
    identity = identity or record.get("config_id")
    if not identity:
        raise ValueError("Tracking requires a verified config/study/batch identity")
    suffix = "_id" + _token(identity)[:16]
    if observation is not None:
        suffix += "_obs" + _token(observation)[:10]
    if run_label:
        # Include a digest of long labels to avoid collisions after truncation.
        label = _token(run_label)
        if len(label) > 48:
            label = label[:36] + "-" + tracking_digest(run_label)[:10]
        suffix += "_" + label
    name = "_".join(parts)[:255-len(suffix)].rstrip("_-.") + suffix
    return TrackingMetadata(name, group, tuple(dict.fromkeys(tags)), job_type)


def historical_review():
    """Return whether the environment has selected the read-only historical review workflow."""
    return os.environ.get("TANGO_WORKFLOW_MODE") == "historical_review"


class TrackingRecoveryRequired(ValueError):
    """Known initialized evidence must be recovered without creating a new run."""


def tracking_failure(error):
    """Keep recovery instructions, while never serializing SDK exception text."""
    return str(error) if isinstance(error, TrackingRecoveryRequired) else type(error).__name__


def tracking_destination(project, entity, receipts=()):
    """Retain one recorded destination across new observations in a resumed run."""
    known = {(r["project"], r.get("entity")) for r in receipts if r.get("project")}
    if len(known) > 1:
        raise ValueError("Conflicting recorded tracking destinations")
    if known:
        saved_project, saved_entity = next(iter(known))
        if project is not None and project != saved_project or entity is not None and entity != saved_entity:
            raise ValueError("Tracking destination changed; retain the original project/entity")
        return saved_project, saved_entity
    return project or FRESH_PROJECT, entity


class TrackingLedger:
    """Small local deduplication journal, separate from scientific checkpoints.

    Runner directory locks serialize writes. Initial run IDs remain SDK-created.
    A known online interrupted run can resume by its saved ID without renaming.
    Offline SDK runs cannot resume: an initialized, unfinished offline attempt
    is retained for recovery, never automatically duplicated or overwritten.
    """
    def __init__(self, output):
        """Load the tracking ledger for the run directory ``output``.

        If absent, initialize an empty ledger in memory. Reject an unrecognized
        schema. The constructor returns None.
        """
        self.path = Path(output) / "tracking_ledger.json"
        self.data = (json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file()
                     else {"schema": TRACKING_SCHEMA, "units": {}, "events": []})
        if self.data.get("schema") != TRACKING_SCHEMA:
            raise ValueError("Unknown tracking ledger schema")

    def _save(self, key, state, **details):
        """Store ``state`` and additional ``details`` for observation ``key``.

        Append a timestamped event and atomically replace the ledger file.
        This method returns None and rejects writes in historical review.
        """
        if historical_review():
            raise ValueError("Historical review cannot write tracking records")
        self.data["units"].setdefault(key, {}).update(state=state, **details)
        self.data["events"].append({"key": key, "state": state,
            "timestamp": datetime.now(timezone.utc).isoformat(), **details})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(temporary, self.path)

    def options(self, key, project, entity, metadata):
        """Resolve W&B initialization options for observation ``key``.

        Validate ``project`` and ``entity`` against the saved destination. Return
        None for a completed observation, initialization options for the saved
        online run, or new options from ``metadata``. A known unfinished offline
        run requires manual recovery.
        """
        if historical_review():
            raise ValueError("Historical review cannot initialize W&B")
        tracking_destination(project, entity, self.data["units"].values())
        entry = self.data["units"].get(key, {})
        if entry and (entry["project"], entry.get("entity")) != (project, entity):
            raise ValueError("Tracking destination changed; retain the original project/entity")
        if entry.get("state") == "completed":
            return None
        if entry.get("id"):
            if entry["mode"] != "online":
                raise TrackingRecoveryRequired("Unfinished offline tracking attempt retained; recover its original directory before retrying")
            return {"id": entry["id"], "resume": "must"}
        self._save(key, "pending", project=project, entity=entity,
                   metadata=metadata.init_kwargs())
        return metadata.init_kwargs()

    def destination(self, project, entity):
        """Return the effective `(project, entity)` pair using any destination already recorded."""
        return tracking_destination(project, entity, self.data["units"].values())

    def initialized(self, key, run, mode):
        """Record the W&B ``run`` that was created for observation ``key``.

        Use ``mode`` as the fallback when resolving the SDK's actual mode. Save
        the run ID and directory, plus the URL for an online run. Return None.
        """
        actual = run_mode(run, mode)
        self._save(key, "initialized", id=run.id, mode=actual, directory=str(run.dir),
                   url=run.url if actual == "online" else None)

    def complete(self, key, receipt):
        """Mark observation `key` completed, save its tracking `receipt`, and return None."""
        self._save(key, "completed", receipt=receipt)

    def receipt(self, key):
        """Return the saved receipt for observation `key`, or None if incomplete or absent."""
        entry = self.data["units"].get(key, {})
        return entry.get("receipt") if entry.get("state") == "completed" else None


def append_tracking_receipts(output, receipts, *, mode=None, errors=()):
    """Append receipts, retaining every earlier entry and per-entry destination."""
    from .experiment_store import save_json
    path = Path(output) / "tracking.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"runs": []}
    for receipt in receipts:
        if receipt not in data["runs"]:
            data["runs"].append(receipt)
    data["schema"] = TRACKING_SCHEMA
    data["public_visibility_verified"] = False
    if mode is not None:
        data["mode"] = mode
        data["status"] = ("failed" if errors else "synced" if data["runs"] and
            all(r.get("mode") == "online" for r in data["runs"]) else "offline_not_synced")
    if errors:
        data.setdefault("errors", []).extend(errors)
    save_json(path, data)
    return data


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
        destination = folder / "destination.json"
        # This sidecar belongs to the execution's tracking storage, never to an
        # original scientific manifest. Do not overwrite a prior destination.
        if not destination.exists() and effective != "disabled":
            with destination.open("x", encoding="utf-8") as stream:
                json.dump({"project": summary["project"], "entity": summary["entity"]}, stream, indent=2)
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
    if historical_review():
        raise ValueError("Historical review cannot initialize W&B")
    import wandb

    options = dict(kwargs)
    if options.get("mode") == "online" and os.environ.get("TANGO_WANDB_ONLINE_UNAVAILABLE") == "1":
        options["mode"] = "offline"
    recovering = options.get("id") and options.get("resume") in {"allow", "must"}
    if recovering and options.get("mode") != "online":
        raise TrackingRecoveryRequired("Known online tracking run requires online recovery; original evidence retained")
    try:
        return wandb.init(**options)
    except Exception as error:
        if options.get("mode") != "online":
            raise
        os.environ["TANGO_WANDB_ONLINE_UNAVAILABLE"] = "1"
        if recovering:
            raise TrackingRecoveryRequired("Online recovery unavailable; original run retained without offline duplication") from None
        print(f"W&B online initialization unavailable ({type(error).__name__}); recording offline.")
        return wandb.init(**{**options, "mode": "offline"})


def run_mode(run, default):
    """Read the actual mode after a possible offline fallback."""
    return getattr(getattr(run, "settings", None), "mode", default)
