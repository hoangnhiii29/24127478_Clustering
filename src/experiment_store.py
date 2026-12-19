"""Atomic experiment checkpoints and content-based provenance validation."""

from datetime import datetime, timezone
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import psutil
from .portable_paths import artifact_path, dataset_path
from .wandb_tracking import (TRACKING_SCHEMA, TrackingLedger,
    TrackingMetadata, append_tracking_receipts, historical_review, init_wandb_run,
    run_mode, tracking_digest, tracking_failure, tracking_metadata)


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def run_directory_lock(output):
    """Serialize writers to a run directory, recovering locks from dead processes.

    The PID and process creation time must both match to regard an existing
    lock as live. This handles forced termination and operating-system PID
    reuse without unlocking another active experiment. Locks contain no secrets.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / ".run.lock"
    identity = {"pid": os.getpid(),
                "process_created": psutil.Process(os.getpid()).create_time(),
                "acquired_timestamp": utc_now()}
    while True:
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError:
            try:
                owner = json.loads(path.read_text(encoding="utf-8"))
                live = (psutil.Process(owner["pid"]).create_time()
                        == owner["process_created"])
            except (psutil.NoSuchProcess, FileNotFoundError):
                live = False
            except (ValueError, KeyError, TypeError, psutil.AccessDenied):
                # An incomplete or unreadable lock may be in the middle of
                # creation by another process. Do not delete it speculatively.
                raise RuntimeError(f"Run output has an unreadable lock: {path}")
            if live:
                raise RuntimeError(f"Run output is already locked by PID {owner['pid']}: {output}")
            try:
                path.unlink()
            except FileNotFoundError:
                pass
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(identity, stream)
        yield
    finally:
        try:
            if json.loads(path.read_text(encoding="utf-8")) == identity:
                path.unlink()
        except (FileNotFoundError, ValueError):
            pass


def utc_now():
    """Return an unambiguous UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def digest_file(path):
    """SHA256 of file contents, streamed to bound memory usage."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_digest(value):
    """Hash a canonical JSON-serializable configuration."""
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def save_json(path, value):
    """Write JSON atomically; a partial write cannot become a valid checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def implementation_version():
    """Fingerprint computation sources and numerical package versions.

    Exclude plots/docs/notebooks, which do not affect computed predictions.
    No Git commit alone is used for this dirty working tree.
    """
    paths = sorted((ROOT / "src").glob("*.py"))
    paths += sorted((ROOT / "experiments").glob("*.py"))
    excluded = {"experiment_artifacts.py"}
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): digest_file(p)
              for p in paths if p.name not in excluded}
    packages = {name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "scikit-learn")}
    return {"sha256": stable_digest({"sources": hashes, "packages": packages}),
            "sources": hashes, "numerical_packages": packages}


def environment_metadata():
    """Capture actual interpreter, packages, CPU, RAM, native-thread policy and Git."""
    packages = ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib",
                "nbformat", "nbclient", "ipykernel", "wandb", "psutil", "threadpoolctl", "pytest")
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": sys.version, "executable": sys.executable,
            "operating_system": platform.platform(), "cpu": platform.processor(),
            "logical_cpu_count": psutil.cpu_count(),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "ram_bytes": psutil.virtual_memory().total,
            "gpu_used": False, "native_thread_limit": 1,
            "thread_environment": {name: os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "packages": versions, "git_commit": commit,
            "working_tree": "dirty; source hashes are authoritative",
            "reference_source_accessed": False}


def valid_record(record, base):
    """Validate every recorded output hash before reusing a completed result."""
    if record.get("status") != "completed" or not record.get("output_hashes"):
        return False
    for relative, checksum in record["output_hashes"].items():
        try:
            path = artifact_path(base, relative)
        except ValueError:
            return False
        if not path.is_file() or digest_file(path) != checksum:
            return False
    return True


def validate_run(output, check_current_source=True, *, historical_source=None):
    """Verify the recorded source, checkpoints, datasets, and artifacts at ``output``.

    ``check_current_source`` enables source matching against the current tree.
    When ``historical_source`` is supplied, verify against the recorded producer
    instead. Return a validation mapping with validity, errors, and checked counts.
    """
    output = Path(output)
    if historical_source is not None:
        from .provenance import review_run
        try:
            return review_run(output, historical_source, ROOT)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {"valid": False, "errors": [str(error)], "checked_configurations": 0,
                    "checked_artifacts": 0, "mode": "historical_review"}
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    errors = []
    if check_current_source and manifest["implementation"]["sha256"] != implementation_version()["sha256"]:
        errors.append("Computation source/package fingerprint differs from current code")
    if manifest.get("provenance"):
        from .provenance import validate_layered
        from experiments.common import configurations
        try:
            validate_layered(manifest, manifest["experiment"], {"scope": manifest["execution_mode"],
                "stage": manifest["stage"], "seed": manifest["seed"],
                "specs": list(configurations(manifest["experiment"], manifest["execution_mode"], manifest["stage"])),
                "max_memory_gb": manifest["execution_settings"]["max_memory_gb"]})
        except (ValueError, KeyError, TypeError) as error:
            errors.append(str(error))
    records = []
    for config_id in manifest.get("active_configuration_ids", []):
        try:
            path = artifact_path(output, f"configurations/{config_id}.json")
        except ValueError as error:
            errors.append(str(error)); continue
        if not path.is_file():
            errors.append(f"Missing configuration checkpoint: {config_id}")
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        records.append(record)
        if record.get("status") == "completed" and not valid_record(record, output):
            errors.append(f"Corrupt/missing completed outputs: {config_id}")
        asset = record.get("dataset_metadata", {}).get("file_path")
        checksum = record.get("dataset_metadata", {}).get("file_sha256",
                    record.get("dataset_metadata", {}).get("sha256"))
        if asset and checksum:
            try:
                data_path = dataset_path(ROOT, asset)
            except ValueError as error:
                errors.append(str(error)); continue
            if not data_path.is_file() or digest_file(data_path) != checksum:
                errors.append(f"Dataset asset changed: {record['dataset']}")
    for relative, checksum in manifest.get("artifact_hashes", {}).items():
        try:
            path = artifact_path(output, relative)
        except ValueError as error:
            errors.append(str(error)); continue
        if not path.is_file() or digest_file(path) != checksum:
            errors.append(f"Artifact changed: {relative}")
    return {"valid": not errors, "errors": sorted(set(errors)),
            "checked_configurations": len(records),
            "checked_artifacts": len(manifest.get("artifact_hashes", {}))}


class WandbTracker:
    """Optional W&B logging; local checkpoints remain the source of truth."""

    def __init__(self, mode, project=None, entity=None, *, scope=None, stage=None):
        """Configure tracking for a single experiment runner and return None.

        ``mode`` selects tracking behavior and ``project`` and ``entity`` select the
        destination. Online mode requires a project. ``scope`` and ``stage`` supply
        the scientific scope and benchmark stage for run metadata.
        """
        self.mode, self.project, self.entity = mode, project, entity
        self.scope, self.stage = scope, stage
        if mode == "online" and not project:
            raise ValueError("Online W&B requires an explicit --wandb-project")
        self.errors = []

    def log(self, record, environment, output):
        """Log one real configuration without uploading raw datasets or credentials."""
        if self.mode == "disabled" or historical_review():
            return
        try:
            import wandb
            output = Path(output)
            ledger = TrackingLedger(output)
            previous_path = output / "tracking.json"
            # A legacy receipt is evidence, not a request to re-upload or rename.
            if previous_path.is_file() and not ledger.path.is_file():
                previous = json.loads(previous_path.read_text(encoding="utf-8"))
                if previous.get("schema") != TRACKING_SCHEMA:
                    return
            signature = tracking_digest(record)
            scope = self.scope or record.get("execution_mode")
            if scope is None:
                # Standalone legacy records may not identify their scope.
                metadata = TrackingMetadata(record["config_id"][:16], record["experiment"],
                                            ("legacy-metadata",), "configuration")
            else:
                metadata = tracking_metadata(record["experiment"], scope, record=record,
                    stage=self.stage, run_label=output.name, observation=signature)
            project, entity = ledger.destination(self.project, self.entity)
            key = "configuration:" + record["config_id"] + ":" + signature
            options = ledger.options(key, project, entity, metadata)
            if options is None:
                append_tracking_receipts(output, [ledger.receipt(key)])
                return
            with init_wandb_run(
                project=project, entity=entity, mode=self.mode,
                dir=str(output), **options,
                config={key: record.get(key) for key in
                    ("experiment", "dataset", "algorithm", "variant", "parameters",
                     "seed", "implementation_version", "dataset_checksum")},
                settings=wandb.Settings(init_timeout=30),
            ) as run:
                ledger.initialized(key, run, self.mode)
                run.config.update({"environment": environment})
                metrics = {key: record[key] for key in
                    ("ARI", "NMI", "ACC", "runtime_seconds", "n_predicted_clusters",
                     "n_modes") if key in record}
                provenance = {"result_origin": "cached" if record.get("reused_from") else "computed",
                    "producer_reference": record.get("reused_from"),
                    "producer_implementation": record.get("implementation_version"),
                    "runtime_source": record.get("runtime_source", "current computation"),
                    "experiment": record["experiment"], "scope": scope,
                    "stage": self.stage or record.get("protocol_stage")}
                if record.get("reused_from") and "runtime_seconds" in metrics:
                    metrics["producer_runtime_seconds"] = metrics.pop("runtime_seconds")
                run.log(metrics)
                run.summary["tracking_provenance"] = provenance
                run.summary["execution_status"] = record["status"]
                if record.get("error_message"):
                    run.summary["error_message"] = record["error_message"]
                actual_mode = run_mode(run, self.mode)
                receipt = {"config_id": record["config_id"], "id": run.id,
                           "mode": actual_mode, "directory": str(run.dir),
                           "url": run.url if actual_mode == "online" else None,
                           "project": project, "entity": entity,
                           "signature": signature, "metadata": metadata.init_kwargs(),
                           "provenance": provenance}
            # Append to the runner's ledger only after W&B has finished. Retain
            # earlier invocations when resuming; online URLs imply no public check.
            ledger.complete(key, receipt)
            append_tracking_receipts(output, [receipt])
        except Exception as error:
            # Tracking failure must never erase successfully saved local outputs.
            self.errors.append(tracking_failure(error))
