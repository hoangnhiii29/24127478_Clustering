"""Notebook workflow, storage and receipts; scientific runners stay unchanged.

The pre-install storage step uses only the standard library. Scientific imports
are deferred until after the notebook has installed requirements-colab.txt.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from .wandb_tracking import DEFAULT_ENTITY, FRESH_PROJECT, SCOPES


def manifest_scope(manifest):
    """Read the original scope field used by each runner family."""
    return manifest.get("execution_mode", manifest.get("scope", manifest.get("mode")))


def configure_run(root, in_colab, settings, *, expected_experiment):
    """Validate controls, reset workflow overrides and select absolute paths.

    No experiment directory is created here. Existing outputs and tracking
    records are never deleted. Local execution accepts an uncommitted working
    tree; Colab's bootstrap requires a published immutable source pin.
    """
    root = Path(root).resolve()
    settings = dict(settings)
    experiment, workflow, scope = (settings[k] for k in ("EXPERIMENT", "WORKFLOW", "RUN_SCOPE"))
    if experiment != expected_experiment or experiment not in SCOPES or scope not in SCOPES[experiment]:
        raise ValueError("EXPERIMENT/RUN_SCOPE does not match this notebook")
    if workflow not in {"fresh", "resume", "historical_review"}:
        raise ValueError("WORKFLOW must be fresh, resume or historical_review")
    if experiment == "DEBUG" and workflow != "fresh":
        raise ValueError("DEBUG requires fresh demonstration output")
    if settings["BENCHMARK_STAGE"] not in {"reported", "grid"}:
        raise ValueError("BENCHMARK_STAGE must be reported or grid")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", settings["RUN_LABEL"]):
        raise ValueError("RUN_LABEL may contain only letters, digits, _ and -")
    if settings["BUNDLE_SOURCE"] not in {"file", "url"}:
        raise ValueError("BUNDLE_SOURCE must be file or url")
    if not isinstance(settings["USE_DRIVE"], bool):
        raise ValueError("USE_DRIVE must be a boolean")
    if settings["USE_DRIVE"] and not in_colab:
        raise ValueError("USE_DRIVE requires Google Colab; use OUTPUT_ROOT locally")
    tracking_mode = settings.get("WANDB_MODE", "auto")
    if experiment == "EXP06" and tracking_mode == "auto":
        tracking_mode = settings.get("EXP06_WANDB_MODE", tracking_mode)
    if tracking_mode not in {"auto", "offline", "online", "disabled"}:
        raise ValueError("Invalid WANDB_MODE")
    initial_tracking_mode = "offline" if tracking_mode == "auto" else tracking_mode
    project = (settings.get("WANDB_PROJECT") or "").strip()
    entity = (settings.get("WANDB_ENTITY") or "").strip()

    default_store = ("/content/drive/MyDrive/TANGO/colab_runs" if settings["USE_DRIVE"]
                     else "/content/tango_runs") if in_colab else root / "results/colab_runs"
    store = Path(settings["OUTPUT_ROOT"] or default_store).expanduser().resolve()
    output = store / settings["RUN_LABEL"]
    tracking = store / "_tracking" / settings["RUN_LABEL"]
    saved_destinations = []
    if workflow == "resume":
        destination_path = tracking / "destination.json"
        if destination_path.is_file():
            saved_destinations.append(json.loads(destination_path.read_text(encoding="utf-8")))
        else:
            for path in sorted(tracking.glob("setup_*.json")):
                saved_destinations.append(json.loads(path.read_text(encoding="utf-8")))
            for name in ("tracking.json", "wandb_status.json"):
                receipt_path = output / name
                if receipt_path.is_file():
                    saved_destinations += json.loads(receipt_path.read_text(encoding="utf-8")).get("runs", [])
        known = {(r["project"], r.get("entity") or "") for r in saved_destinations if r.get("project")}
        if len(known) > 1:
            raise ValueError("Resume has conflicting recorded tracking destinations; preserve receipts")
        if known:
            saved_project, saved_entity = next(iter(known))
            if project and project != saved_project or entity and entity != saved_entity:
                raise ValueError("Resume must retain the original WANDB_PROJECT/WANDB_ENTITY")
            project, entity = saved_project, saved_entity
        elif not project:
            # Scientific resume is still available without tracking when no
            # original project evidence exists. Never guess a fresh destination.
            if tracking_mode == "disabled":
                project = "tracking-disabled"
            else:
                raise ValueError("Legacy resume requires the original explicit WANDB_PROJECT; its destination is unknown")
    elif workflow == "fresh":
        project = project or FRESH_PROJECT
        entity = entity or DEFAULT_ENTITY
    else:
        project = project or "historical-review"
    cache = Path(settings.get("DATA_CACHE") or (store / "_data_cache/exp06" if in_colab
                                              else root / "data/exp06")).expanduser().resolve()
    state = {**settings, "WANDB_MODE": tracking_mode, "WANDB_PROJECT": project,
             "WANDB_ENTITY": entity, "project_root": root, "IN_COLAB": in_colab,
             "STORE_ROOT": store, "RUN_OUTPUT": output, "ACTIVE_RUN": output,
             "TRACKING_ROOT": tracking, "SESSION_ROOT": store / "_sessions", "DATA_CACHE": cache}

    # Do not carry a previous notebook's review/output/dataset/execute selectors.
    for key in list(os.environ):
        if key.startswith("TANGO_") and key != "TANGO_NOTEBOOK_CONFIG":
            del os.environ[key]
    os.environ.update({
        "TANGO_PROJECT_ROOT": str(root), "TANGO_CHECKOUT_DIR": str(root),
        "TANGO_SOURCE_REF": settings["SOURCE_REF"], "TANGO_REPO_URL": settings["REPO_URL"],
        "TANGO_WORKFLOW_MODE": workflow,
        # Review prepares only the assets referenced by its selected bundle,
        # after extraction. Fresh/resume retain the shared cache-first setup.
        "TANGO_PREPARE_DATA": "1" if experiment in {"EXP01", "EXP02", "EXP03", "EXP04"}
                              and workflow != "historical_review" else "0",
        "TANGO_EXECUTION_MODE": scope, "TANGO_EXECUTION_SCOPE": scope,
        "TANGO_EXECUTION_PLATFORM": "colab" if in_colab else "local",
        "TANGO_REPRODUCTION_CACHE_ROOT": str(store),
        "TANGO_BENCHMARK_STAGE": settings["BENCHMARK_STAGE"],
        "TANGO_EXPERIMENT_OUTPUT": str(output), "TANGO_DEBUG_OUTPUT": str(output),
        "TANGO_EXP06_MODE": "load_results" if workflow == "historical_review" else scope,
        "TANGO_EXP06_OUTPUT_DIR": str(output), "TANGO_EXP06_CACHE_DIR": str(cache),
        "TANGO_EXP06_USE_DRIVE": "1" if settings["USE_DRIVE"] and workflow != "historical_review" else "0",
        "TANGO_EXP06_DRIVE_ROOT": str(store),
        "TANGO_WANDB_MODE": initial_tracking_mode, "TANGO_EXP06_WANDB_MODE": initial_tracking_mode,
        "WANDB_MODE": initial_tracking_mode, "WANDB_PROJECT": project,
        "WANDB_CONFIG_DIR": str(tracking / "config"),
        "WANDB_CACHE_DIR": str(tracking / "cache"), "WANDB_DATA_DIR": str(tracking / "data"),
    })
    if entity:
        os.environ["WANDB_ENTITY"] = entity
    else:
        os.environ.pop("WANDB_ENTITY", None)
    # Preserve deliberately selected options of the existing EXP06 CLI validator.
    if experiment == "EXP06" and settings.get("EXP06_DATASETS"):
        os.environ["TANGO_EXP06_DATASETS"] = settings["EXP06_DATASETS"]
    return state


def prepare_storage(state):
    """Mount selected Drive storage and reject unsafe fresh/resume outputs."""
    if state["USE_DRIVE"] or state["BUNDLE_LOCATION"].startswith("/content/drive/"):
        if not state["IN_COLAB"]:
            raise ValueError("A /content/drive bundle path requires Google Colab")
        from google.colab import drive
        drive.mount("/content/drive")
    output, workflow = state["RUN_OUTPUT"], state["WORKFLOW"]
    if workflow == "fresh" and output.exists():
        raise FileExistsError("Fresh output already exists: change RUN_LABEL or select compatible resume: " + str(output))
    if workflow == "resume":
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest_scope(manifest) != state["RUN_SCOPE"]:
            raise ValueError("Resume must retain the original RUN_SCOPE")
        if state["EXPERIMENT"] == "EXP02" and manifest.get("stage") != state["BENCHMARK_STAGE"]:
            raise ValueError("EXP02 resume must retain the original BENCHMARK_STAGE")
    if workflow != "historical_review":
        for name in ("config", "cache", "data"):
            (state["TRACKING_ROOT"] / name).mkdir(parents=True, exist_ok=True)
    print({key: str(state[key]) for key in
           ("EXPERIMENT", "WORKFLOW", "RUN_SCOPE", "BENCHMARK_STAGE", "RUN_OUTPUT", "SOURCE_REF")})


def _prepare_historical_datasets(root, active, experiment):
    """Prepare only raw assets referenced by the selected review's records.

    This does not grant artifact trust. The ordinary strict reviewer still
    checks the manifest anchor, producer identity, data and every output.
    """
    if experiment not in {"EXP01", "EXP02", "EXP03", "EXP04"}:
        return
    manifest_path = active / "manifest.json"
    if not manifest_path.is_file():
        return  # Existing notebook consumers report missing review artifacts.
    from scripts.prepare_datasets import ensure_datasets
    from src.portable_paths import artifact_path

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    datasets = set()
    for config_id in manifest.get("active_configuration_ids", []):
        record = json.loads(artifact_path(active, f"configurations/{config_id}.json").read_text(encoding="utf-8"))
        if record.get("dataset_metadata", {}).get("file_path"):
            datasets.add(record["dataset"])
    if datasets:
        ensure_datasets(root, datasets=sorted(datasets))


def prepare_artifacts(root, state):
    """Verify the selected historical bundle, or leave fresh/resume untouched.

    Producer source is only read for provenance; it is never imported. An
    existing extraction is revalidated and never overwritten or repaired.
    Explicit local review directories support the existing validation tools.
    """
    if state["WORKFLOW"] != "historical_review":
        print("Fresh/resume: current source; no historical bundle is loaded")
        return state["ACTIVE_RUN"]
    explicit = state.get("REVIEW_RUN_DIRECTORY")
    if explicit:
        active = Path(explicit).expanduser().resolve()
        _prepare_historical_datasets(root, active, state["EXPERIMENT"])
        overrides = {"TANGO_RUN_DIR": str(active), "TANGO_EXP05_OUTPUT": str(active),
                     "TANGO_EXP06_OUTPUT_DIR": str(active)}
        if state.get("HISTORICAL_SOURCE"):
            overrides["TANGO_HISTORICAL_SOURCE"] = state["HISTORICAL_SOURCE"]
        os.environ.update(overrides)
        state["ACTIVE_RUN"] = active
        return active

    from scripts.fetch_artifact_bundle import extract_verified
    from src.portable_paths import artifact_path
    from src.provenance import review_run

    experiment = state["EXPERIMENT"]
    allowed = {"EXP01": {"exp01_full"}, "EXP02": {"exp02_reported", "exp02_grid"},
               "EXP03": {"exp03_full"}, "EXP04": {"exp04_full"},
               "EXP05A": {"exp05_core", "exp05_extended"},
               "EXP05B": {"exp05_core", "exp05_extended"}, "EXP06": {"exp06_full"}}
    default = ("exp05_core" if experiment.startswith("EXP05") else
               "exp02_" + state["BENCHMARK_STAGE"] if experiment == "EXP02" else experiment.lower() + "_full")
    bundle_id = state["BUNDLE_ID"] or default
    if bundle_id not in allowed[experiment]:
        raise ValueError("BUNDLE_ID does not match this notebook/study")
    index = json.loads((Path(root) / "reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json").read_text(encoding="utf-8"))
    matches = [item for item in index["bundles"] if item["bundle_id"] == bundle_id]
    if len(matches) != 1:
        raise ValueError("Select exactly one bundle from the release index")
    item = matches[0]
    extraction = (Path("/content/tango_artifacts") if state["IN_COLAB"] else
                  state["STORE_ROOT"] / "_artifacts") / (bundle_id + "_" + item["sha256"][:12])
    if not extraction.exists():
        if state["BUNDLE_SOURCE"] == "file":
            archive = Path(state["BUNDLE_LOCATION"] or str(Path("/content") / item["filename"])).expanduser()
            if not archive.is_file():
                raise FileNotFoundError("Upload the bundle and set BUNDLE_LOCATION: " + str(archive))
            extract_verified(archive, item["sha256"], extraction)
        else:
            url = state["BUNDLE_LOCATION"] or item.get("download_url")
            if not url:
                raise ValueError("No published bundle URL; use file upload or provide a real HTTPS URL")
            subprocess.run([sys.executable, "-m", "scripts.fetch_artifact_bundle", "--url", url,
                            "--sha256", item["sha256"], "--destination", str(extraction)], cwd=root, check=True)
    active = artifact_path(extraction, item["run_root_relative"])
    producer = artifact_path(extraction, item["source_root_relative"])
    if hashlib.sha256((active / "manifest.json").read_bytes()).hexdigest() != item["manifest_sha256"]:
        raise ValueError("Manifest does not match the release index")
    _prepare_historical_datasets(root, active, experiment)
    validation = review_run(active, producer, root)
    if not validation.get("valid"):
        raise ValueError(validation)
    os.environ.update({"TANGO_HISTORICAL_SOURCE": str(producer), "TANGO_RUN_DIR": str(active),
                       "TANGO_EXP05_OUTPUT": str(active), "TANGO_EXP06_OUTPUT_DIR": str(active),
                       "TANGO_EXP06_MODE": "load_results", "TANGO_EXP06_USE_DRIVE": "0",
                       "TANGO_REVIEW_SCOPE": "full",
                       "TANGO_BENCHMARK_STAGE": "grid" if bundle_id == "exp02_grid" else "reported"})
    state.update(ACTIVE_RUN=active, BUNDLE_ID=bundle_id)
    print("Verified historical scope:", bundle_id)
    print(json.dumps(validation, indent=2, ensure_ascii=False))
    return active


def record_session(root, state):
    """Record actual source, packages, controls and config hashes before fitting.

    This receipt is setup evidence, not a Run All or hosted-execution claim.
    A local working tree is recorded honestly; hosted source must be clean.
    """
    import src.model

    root = Path(root).resolve()
    actual_sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if state["SOURCE_REF"] and actual_sha.lower() != state["SOURCE_REF"].lower():
        raise RuntimeError("Checkout differs from SOURCE_REF")
    if not Path(src.model.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Model was imported from outside the current checkout")
    git_status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--", "src", "experiments", "scripts",
         "notebooks", "configs", "references", "requirements-colab.txt"], text=True)
    if state["IN_COLAB"] and git_status.strip():
        raise RuntimeError("Colab source checkout has uncommitted changes; use the published source revision")
    pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    manifest_path = state["ACTIVE_RUN"] / "manifest.json"
    scope = state["RUN_SCOPE"]
    if state["WORKFLOW"] == "historical_review" and manifest_path.is_file():
        scope = manifest_scope(json.loads(manifest_path.read_text(encoding="utf-8")))
    timestamp = datetime.now(timezone.utc)
    session = {"recorded_utc": timestamp.isoformat(), "source_ref": actual_sha,
               "source_pin": state["SOURCE_REF"] or None, "source_worktree_status": git_status,
               "experiment": state["EXPERIMENT"], "workflow": state["WORKFLOW"], "scope": scope,
               "requested_execution_scope": state["RUN_SCOPE"], "bundle_id": state["BUNDLE_ID"] or None,
               "benchmark_stage": os.environ["TANGO_BENCHMARK_STAGE"],
               "active_run": str(state["ACTIVE_RUN"]), "data_cache": str(state["DATA_CACHE"]),
               "tracking_root": str(state["TRACKING_ROOT"]),
               "wandb_tracking": state.get("WANDB_TRACKING"), "python": sys.version,
               "platform": platform.platform(), "in_colab_runtime": state["IN_COLAB"],
               "evidence_kind": "session_setup_only",
               "packages": {name: importlib.metadata.version(name) for name in
                            ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "wandb")},
               "config_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((root / "configs").glob("*.json"))},
               "pip_check_exit": pip_check.returncode,
               "pip_check_output": pip_check.stdout + pip_check.stderr}
    state["SESSION_ROOT"].mkdir(parents=True, exist_ok=True)
    path = state["SESSION_ROOT"] / (state["RUN_LABEL"] + "_" + state["WORKFLOW"] + "_" +
                                     timestamp.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(session, stream, indent=2, ensure_ascii=False)
    print("Model:", src.model.__file__)
    print("pip check:", pip_check.returncode, session["pip_check_output"])
    print("Session receipt:", path)
    return path


def summarize_run(state):
    """Show runner statuses, tracking setup and retained W&B binaries."""
    active = state["ACTIVE_RUN"]
    path = active / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    counts = manifest.get("status_counts", manifest.get("counts", {}))
    results = active / "results.csv"
    if not counts and results.is_file():
        with results.open(encoding="utf-8", newline="") as stream:
            counts = dict(Counter(row["status"] for row in csv.DictReader(stream)))
    receipts = {}
    for name in ("tracking.json", "tracking_complete.json", "wandb_status.json", "debug_tracking.json"):
        path = active / name
        if path.is_file():
            receipts[name] = json.loads(path.read_text(encoding="utf-8"))
    binaries = sorted(set(p.resolve() for base in (active / "wandb", state["TRACKING_ROOT"])
                          if base.is_dir() for p in base.rglob("*.wandb") if p.is_file()))
    summary = {"run": str(active), "scope": manifest_scope(manifest), "counts": counts,
               "producer": manifest.get("implementation", {}).get("sha256"),
               "tracking_setup": state.get("WANDB_TRACKING"), "tracking_receipts": receipts,
               "offline_binaries": [{"path": str(p), "bytes": p.stat().st_size} for p in binaries]}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
