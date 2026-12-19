"""EXP07 orchestration; the independent estimator is never modified here.

Only immutable committed reference sources run, in a separate interpreter.
Scientific checkpoints are atomic and validated against their artifacts on resume.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import sys
import tempfile
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .datasets import REAL_DATASETS, REPORTED_K, SPECS, REVISION
from .experiment_store import (ROOT, digest_file, environment_metadata,
    run_directory_lock, save_json, stable_digest, utc_now, valid_record)
from .metrics import evaluate_clustering
from .model import TANGO
from .portable_paths import artifact_path
from .wandb_tracking import (FRESH_PROJECT, TrackingLedger, TrackingMetadata,
    append_tracking_receipts, init_wandb_run, run_mode, tracking_failure)

CORE_SOURCES = tuple("src/" + name + ".py" for name in (
    "model", "similarity", "dependency", "typicality", "path_similarity",
    "utils", "resources", "metrics"))
SCHEMA = "TANGO-EXP07-1"
RUNTIME_BOUNDARY = "whole clustering API; imports, IO, preprocessing, scoring and tracking excluded"


def computation_version():
    """Identify the independent algorithm separately from EXP07 infrastructure."""
    packages = {p: importlib.metadata.version(p) for p in
                ("numpy", "scipy", "scikit-learn", "threadpoolctl")}
    core = {p: digest_file(ROOT / p) for p in CORE_SOURCES}
    infrastructure_paths = ("src/exp07_runner.py", "src/exp07_data.py",
                            "src/official_tango_adapter.py", "src/datasets.py",
                            "src/experiment_store.py", "src/portable_paths.py",
                            "references/paper_table_2.csv", "references/dataset_manifest.csv")
    infrastructure = {p: digest_file(ROOT / p) for p in infrastructure_paths}
    return {"core_sources": core, "packages": packages,
            "core_sha256": stable_digest({"sources": core, "packages": packages}),
            "infrastructure_sources": infrastructure,
            "sha256": stable_digest({"sources": core, "infrastructure": infrastructure,
                                      "packages": packages})}


def default_config(mode="smoke"):
    """Return an explicit primary Table 2 plan; full does not search k."""
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be smoke or full")
    return {"schema": SCHEMA, "mode": mode,
            "datasets": ["wdbc", "heartEW"] if mode == "smoke" else list(REAL_DATASETS),
            "seeds": [42], "protocols": ["controlled"], "official_commit": REVISION,
            "threads": 1, "repeats": 1, "timeout": 600.0, "max_memory_gb": 2.0,
            "metric_threshold": 0.05, "agreement_threshold": 0.95,
            "zero_tolerance": 1e-12, "wandb": "offline",
            "wandb_project": FRESH_PROJECT, "wandb_entity": None}


def validate_config(config):
    """Reject ambiguous or malformed settings before creating any output."""
    for key in ("datasets", "seeds", "protocols"):
        if not config[key] or len(set(config[key])) != len(config[key]):
            raise ValueError(f"{key} must be nonempty and contain no duplicates")
    if set(config["datasets"]) - set(REAL_DATASETS):
        raise ValueError("Unknown paper dataset; use exact canonical names")
    if set(config["protocols"]) - {"controlled", "native"}:
        raise ValueError("Supported protocols are controlled and native")
    for seed in config["seeds"]:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("Seeds must be integers in [0, 2**32)")
    for key in ("threads", "repeats"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("timeout", "max_memory_gb", "zero_tolerance"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not 0 <= config["metric_threshold"] <= 2 or not -1 <= config["agreement_threshold"] <= 1:
        raise ValueError("Invalid diagnostic heuristic thresholds")
    if config["mode"] not in {"smoke", "full"}:
        raise ValueError("Invalid execution scope")
    if config["official_commit"] != REVISION:
        raise ValueError("EXP07 is audited only for the pinned author revision")
    # CLI defaults and explicit values may arrive as 600 versus 600.0.
    # Canonicalize equivalent settings before hashing checkpoint identities.
    for key in ("timeout", "max_memory_gb", "metric_threshold", "agreement_threshold", "zero_tolerance"):
        config[key] = float(config[key])


def _read(path):
    """Read and return the JSON metadata stored at `path`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_record(output, record):
    """Update the checksum of ``record`` and save it under ``output/checkpoints``.

    The file name comes from the configuration ID. This write returns None.
    """
    record["record_checksum"] = stable_digest(
        {k: v for k, v in record.items() if k != "record_checksum"})
    save_json(output / "checkpoints" / (record["config_id"] + ".json"), record)


def checkpoint_valid(record, output, expected):
    """Validate metadata, every output byte, prediction shape and metric finiteness."""
    try:
        if record.get("identity") != expected or record.get("config_id") != stable_digest(expected):
            return False
        checksum = stable_digest({k: v for k, v in record.items() if k != "record_checksum"})
        if checksum != record.get("record_checksum") or not valid_record(record, output):
            return False
        required = {record.get("prediction_path"), f"diagnostics/{record['config_id']}.json"}
        if None in required or set(record["output_hashes"]) != required:
            return False
        labels = np.load(artifact_path(output, record["prediction_path"]), allow_pickle=False)
        return (labels.shape == (record["n_samples"],) and labels.dtype.kind in "iuf"
                and np.isfinite(labels).all()
                and all(np.isfinite(record[m]) for m in ("ARI", "NMI", "ACC"))
                and -1 <= record["ARI"] <= 1
                and 0 <= record["NMI"] <= 1 and 0 <= record["ACC"] <= 1
                and np.isfinite(record["runtime_seconds"]) and record["runtime_seconds"] > 0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _save_arrays(path, labels):
    """Atomically write the numeric ``labels`` array to ``path`` and return None.

    Use a temporary NumPy file and disable pickle serialization.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npy.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, labels, allow_pickle=False)
    os.replace(temporary, path)


def _our_worker(request_path):
    """Execute only the existing independent estimator in a fresh interpreter."""
    from threadpoolctl import threadpool_info
    request = _read(request_path)
    try:
        with np.load(request["input"], allow_pickle=False) as data:
            X = data["X"].copy()
        random.seed(request["seed"])
        np.random.seed(request["seed"])
        model = TANGO(k=request["k"], n_clusters=request["n_clusters"],
                      random_state=request["seed"], max_memory_gb=request["max_memory_gb"])
        with threadpool_limits(limits=request["threads"]), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = perf_counter()
            labels = model.fit_predict(X)
            elapsed = perf_counter() - start
            pools = threadpool_info()
        _save_arrays(Path(request["prediction"]), labels)
        save_json(request["metadata"], {"runtime_seconds": elapsed,
            "input_feature_sha256": hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),
            "input_shape": list(X.shape), "input_dtype": X.dtype.str,
            "n_modes": model.n_modes_, "stage_timings": model.stage_timings_,
            "warnings": [str(item.message) for item in caught],
            "thread_configuration": {"native_threads_per_process": request["threads"],
                                     "threadpool_info": pools},
            "seed_control": "TANGO(random_state=seed), Python random and NumPy seeded",
            "our_processes": 1})
        return 0
    except Exception as exc:
        save_json(request["metadata"], {"error_message": f"{type(exc).__name__}: {exc}"})
        return 1


def run_ours(X, k, n_clusters, seed, output, threads=1, timeout=600, max_memory_gb=2):
    """Run an independent TANGO fit in a worker and return its results.

    ``X`` is the feature matrix, ``k`` the neighborhood size, ``n_clusters``
    the target count, and ``seed`` the random seed. Use ``output`` for
    temporary files. ``threads``, ``timeout`` in seconds, and ``max_memory_gb``
    bound the worker. The result contains labels, fit metadata and timing
    that excludes worker startup, and worker diagnostics.
    """
    from .official_tango_adapter import THREAD_VARIABLES, _terminate_process_tree
    with tempfile.TemporaryDirectory(prefix="our_io_", dir=output) as temporary:
        folder = Path(temporary)
        np.savez(folder / "input.npz", X=X)
        request = {"input": str(folder / "input.npz"), "prediction": str(folder / "prediction.npy"),
                   "metadata": str(folder / "metadata.json"), "k": k, "n_clusters": n_clusters,
                   "seed": seed, "threads": threads, "max_memory_gb": max_memory_gb}
        save_json(folder / "request.json", request)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=str(seed))
        environment.update({name: str(threads) for name in THREAD_VARIABLES})
        worker = subprocess.Popen([sys.executable, "-B", "-m", "src.exp07_runner", "--our-worker",
            str(folder / "request.json")], cwd=ROOT, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        try:
            stdout, stderr = worker.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate_process_tree(worker)
            raise RuntimeError(f"Independent clustering exceeded {timeout} seconds") from None
        result = _read(folder / "metadata.json") if (folder / "metadata.json").is_file() else {}
        if worker.returncode:
            raise RuntimeError(result.get("error_message", stderr[-4000:] or "Independent worker failed"))
        result["labels"] = np.load(folder / "prediction.npy", allow_pickle=False)
        result["worker_diagnostics"] = {"stdout": stdout[-4000:], "stderr": stderr[-4000:]}
        return result


def _tracking_signature(records, tables):
    """Identify the actual exported observation, ignoring resume display state."""
    transient = {"execution_status", "resumed_timestamp", "record_checksum"}
    rows = [{k: v for k, v in record.items() if k not in transient} for record in records]
    exported = {name: json.loads(frame.drop(columns=list(transient), errors="ignore").to_json(
        orient="split", double_precision=15)) for name, frame in tables.items()}
    return stable_digest({"records": rows, "tables": exported,
                          "analysis_source_sha256": digest_file(ROOT / "src/exp07_analysis.py")})


def _track(output, config, manifest, records, tables):
    """Use the existing deduplication ledger and offline fallback for one EXP07 batch."""
    if config["wandb"] == "disabled":
        return []
    try:
        for key, folder in (("WANDB_CONFIG_DIR", "config"), ("WANDB_CACHE_DIR", "cache"),
                            ("WANDB_DATA_DIR", "data")):
            os.environ.setdefault(key, str(output / "_tracking" / folder))
        for key, value in (("WANDB_DISABLE_GIT", "true"), ("WANDB_DISABLE_CODE", "true"),
                           ("WANDB_ERROR_REPORTING", "false"), ("WANDB_CONSOLE", "off")):
            os.environ.setdefault(key, value)
        import wandb
        ledger = TrackingLedger(output)
        project, entity = ledger.destination(config["wandb_project"], config.get("wandb_entity"))
        signature = _tracking_signature(records, tables)
        key = "exp07-batch:" + signature
        metadata = TrackingMetadata(
            name=f"EXP07_{config['mode']}_OfficialComparison_{output.name}_id{signature[:12]}",
            group=f"EXP07_{config['mode']}",
            tags=("exp07", config["mode"], "reproduction", "official-comparison"),
            job_type="benchmark-batch")
        options = ledger.options(key, project, entity, metadata)
        if options is None:
            return []
        mode = config["wandb"]
        if mode == "auto":
            mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
        with init_wandb_run(project=project, entity=entity, mode=mode, dir=str(output),
                **options, config={"experiment": "EXP07", "scientific_config": manifest["scientific_config"],
                                   "environment": manifest["environment"],
                                   "official_commit": config["official_commit"],
                                   "analysis_source_sha256": digest_file(ROOT / "src/exp07_analysis.py"),
                                   "our_implementation": manifest["implementation"]["core_sha256"]},
                settings=wandb.Settings(init_timeout=30)) as run:
            ledger.initialized(key, run, mode)
            for record in records:
                run.log({k: v for k, v in record.items() if k in {
                    "dataset", "protocol", "implementation", "dataset_fingerprint", "seed", "k",
                    "n_clusters", "official_commit", "implementation_version", "status", "provenance",
                    "ARI", "NMI", "ACC", "runtime_seconds", "error_message"}})
            for name, frame in tables.items():
                logged = frame.copy()
                for column in logged:
                    logged[column] = logged[column].map(
                        lambda value: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value)
                # Preserve missing numerical values as JSON null. Empty strings
                # would mix String and Number in the SDK's typed table columns.
                run.log({name: wandb.Table(columns=list(logged.columns),
                    data=json.loads(logged.to_json(orient="values", double_precision=15)))})
            for figure in sorted((output / "figures").glob("*.png")):
                run.log({figure.stem: wandb.Image(str(figure))})
            run.summary["status_counts"] = manifest["status_counts"]
            run.summary["hosted_execution_verified"] = False
            actual = run_mode(run, mode)
            receipt = {"id": run.id, "mode": actual, "directory": str(run.dir),
                       "url": run.url if actual == "online" else None,
                       "project": project, "entity": entity, "signature": signature,
                       "metadata": metadata.init_kwargs()}
        ledger.complete(key, receipt)
        append_tracking_receipts(output, [receipt], mode=actual)
        return []
    except Exception as error:
        errors = [tracking_failure(error)]
        append_tracking_receipts(output, [], mode=config["wandb"], errors=errors)
        return errors


def run_experiment(config):
    """Execute/resume explicit configurations and export all completed and failed rows.

    ``config`` extends ``default_config`` with ``output`` and ``official_repo``.
    A fresh output must be empty. Resume requires identical scientific, numerical
    and implementation identities, and revalidates predictions/checkpoints.
    Hardware can change between sessions; original per-record timing contexts remain.
    """
    from .official_tango_adapter import audit_repository, run_official
    from .exp07_data import audit_datasets, audit_previous_results, load_comparison_dataset, paper_results
    from .exp07_analysis import build_comparison_tables

    config = {**default_config(config.get("mode", "smoke")), **config}
    validate_config(config)
    output = Path(config["output"]).resolve()
    repository = Path(config["official_repo"]).resolve()
    if output == repository or output.is_relative_to(repository):
        raise ValueError("Outputs must be outside the official repository")
    if not config.get("resume", False) and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Fresh output is not empty: {output}; choose a new output or --resume")
    with run_directory_lock(output):
        if not config.get("resume") and any(p.name != ".run.lock" for p in output.iterdir()):
            raise FileExistsError("Fresh output acquired existing contents; choose a new run directory")
        version = computation_version()
        environment = environment_metadata()
        environment.update(reference_source_accessed=True, native_thread_limit=config["threads"],
                           hardware_name=socket.gethostname(), runtime_boundary=RUNTIME_BOUNDARY,
                           official_process_policy="multiprocessing.cpu_count()-1; unmodified commit",
                           our_process_policy="one estimator process")
        runtime_context = {k: environment[k] for k in (
            "python", "operating_system", "cpu", "logical_cpu_count", "physical_cpu_count",
            "packages", "native_thread_limit", "hardware_name")}
        runtime_context["platform"] = platform.system()
        environment_id = stable_digest(runtime_context)
        numerical_id = stable_digest({"packages": version["packages"],
                                     "python": platform.python_version()})
        audit = audit_repository(repository)
        # A changed working tree is recorded; only committed sources execute.
        scientific = {k: config[k] for k in (
            "schema", "mode", "datasets", "seeds", "protocols", "official_commit", "threads",
            "repeats", "timeout", "max_memory_gb", "metric_threshold", "agreement_threshold",
            "zero_tolerance")}
        manifest_path = output / "execution_manifest.json"
        identity = {"scientific_config": scientific, "implementation": version,
                    "numerical_environment_id": numerical_id}
        if config.get("resume"):
            if not manifest_path.is_file():
                raise ValueError("Resume requires an EXP07 execution_manifest.json")
            manifest = _read(manifest_path)
            if manifest.get("run_identity") != identity:
                raise ValueError("Resume source/config/environment mismatch; use the original configuration or a new output")
            if (manifest.get("wandb_project"), manifest.get("wandb_entity")) != (
                    config["wandb_project"], config.get("wandb_entity")):
                raise ValueError("Resume must retain the recorded W&B destination")
        else:
            manifest = {"schema": SCHEMA, "experiment": "EXP07", "created": utc_now(),
                "run_identity": identity, "scientific_config": scientific,
                "implementation": version, "environment": environment,
                "environment_id": environment_id, "wandb_project": config["wandb_project"],
                "wandb_entity": config.get("wandb_entity"), "invocations": [],
                "google_colab_execution_verified": False}
        invocation = {"started": utc_now(), "resume": bool(config.get("resume")),
                      "status": "running", "resumed": 0, "executed": 0,
                      "runtime_environment_id": environment_id, "environment": environment}
        manifest["invocations"].append(invocation)
        manifest["official_audit_before"] = audit
        save_json(manifest_path, manifest)
        save_json(output / "experiment_config.json", {**scientific,
            "official_repo": str(repository), "output": str(output),
            "runtime_boundary": RUNTIME_BOUNDARY, "diagnostic_thresholds_are_heuristics": True})
        save_json(output / "environment.json", environment)
        for folder in ("checkpoints", "predictions", "diagnostics", "figures"):
            (output / folder).mkdir(exist_ok=True)
        paper = paper_results()
        paper.to_csv(output / "paper_results.csv", index=False)
        validation = audit_datasets(config["datasets"], repository)
        validation.to_csv(output / "dataset_validation.csv", index=False)
        audit_previous_results().to_csv(
            output / "reuse_audit.csv", index=False)

        records = []
        active = []
        for name in config["datasets"]:
            for protocol in config["protocols"]:
                error = None
                try:
                    X, y, metadata = load_comparison_dataset(name, repository, protocol=protocol)
                except (OSError, ValueError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    X = y = None
                    metadata = {"dataset_fingerprint": "unavailable", "n_samples": SPECS[name][0]}
                fingerprint = metadata.get("dataset_fingerprint", metadata.get("fingerprint"))
                if not fingerprint:
                    raise ValueError("Dataset loader did not provide an ordered input fingerprint")
                for seed in config["seeds"]:
                    for repeat in range(config["repeats"]):
                        for implementation in ("official", "ours"):
                            entry = {"dataset": name, "protocol": protocol,
                                "implementation": implementation, "k": REPORTED_K[name],
                                "n_clusters": SPECS[name][2], "seed": seed, "repeat": repeat,
                                "dataset_fingerprint": fingerprint,
                                "implementation_version": (config["official_commit"] if implementation == "official"
                                                           else version["core_sha256"]),
                                "source_version": version["sha256"], "numerical_environment_id": numerical_id,
                                "configuration_hash": stable_digest(scientific)}
                            config_id = stable_digest(entry)
                            active.append(config_id)
                            path = output / "checkpoints" / (config_id + ".json")
                            if path.exists():
                                try:
                                    previous = _read(path)
                                except (ValueError, OSError):
                                    previous = {}
                                if checkpoint_valid(previous, output, entry):
                                    resumed = {**previous, "execution_status": "resumed"}
                                    resumed["record_checksum"] = stable_digest(
                                        {k: v for k, v in resumed.items() if k != "record_checksum"})
                                    records.append(resumed)
                                    invocation["resumed"] += 1
                                    print(f"resumed {name} {protocol} {implementation} seed={seed} repeat={repeat}", flush=True)
                                    continue
                                history = output / "checkpoints" / "history" / config_id
                                history.mkdir(parents=True, exist_ok=True)
                                stamp = utc_now().replace(":", "").replace("+", "_")
                                # Retain failed, incomplete or corrupt original bytes
                                # before replacing the active checkpoint on retry.
                                history.joinpath(stamp + ".json").write_bytes(path.read_bytes())
                            record = {**entry, "identity": entry, "config_id": config_id,
                                "official_commit": config["official_commit"], "experiment": "EXP07",
                                "execution_mode": config["mode"], "status": "pending",
                                "environment_id": environment_id,
                                "execution_status": "pending", "provenance": "fresh_run",
                                "n_samples": metadata.get("n_samples", len(X) if X is not None else None),
                                "dataset_metadata": metadata, "output_hashes": {}, "started": utc_now(),
                                "runtime_eligible": False,
                                "runtime_ineligible_reason": "official native process pool versus one-process independent estimator; no equal CPU-budget benchmark",
                                "runtime_boundary": RUNTIME_BOUNDARY}
                            if error or protocol == "native" and implementation == "ours":
                                record.update(status="unavailable", execution_status="unavailable",
                                    provenance="unavailable", error_message=error or
                                    "Native demo protocol is official-only raw float32; primary implementation comparison uses controlled MinMax float64")
                                _write_record(output, record)
                                records.append(record)
                                continue
                            if config.get("max_configurations") is not None and invocation["executed"] >= config["max_configurations"]:
                                _write_record(output, record)
                                records.append(record)
                                continue
                            record["execution_status"] = "running"
                            _write_record(output, record)
                            print(f"running {name} {protocol} {implementation} seed={seed} repeat={repeat}", flush=True)
                            invocation["executed"] += 1
                            try:
                                before_fingerprint = fingerprint
                                with warnings.catch_warnings(record=True) as captured:
                                    warnings.simplefilter("always")
                                    if implementation == "official":
                                        result = run_official(X=X, y=y, k=entry["k"],
                                            n_clusters=entry["n_clusters"], seed=seed,
                                            repo=repository, workdir=output / "diagnostics",
                                            threads=config["threads"], timeout=config["timeout"],
                                            commit=config["official_commit"])
                                        labels = np.asarray(result.pop("labels"))
                                        record.update(result)
                                    else:
                                        result = run_ours(X, entry["k"], entry["n_clusters"], seed,
                                            output / "diagnostics", threads=config["threads"],
                                            timeout=config["timeout"], max_memory_gb=config["max_memory_gb"])
                                        labels = result.pop("labels")
                                        record.update(result)
                                expected_sha = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
                                if (record.get("input_feature_sha256") != expected_sha
                                        or record.get("input_shape") != list(X.shape)
                                        or record.get("input_dtype") != X.dtype.str):
                                    raise ValueError("Worker did not receive the exact prepared input values/shape/dtype")
                                if labels.shape != y.shape or not np.isfinite(labels).all():
                                    raise ValueError("Estimator returned malformed or non-finite prediction labels")
                                # Loading again also verifies the source asset has not changed.
                                _, _, after = load_comparison_dataset(name, repository, protocol=protocol)
                                if after.get("dataset_fingerprint", after.get("fingerprint")) != before_fingerprint:
                                    raise ValueError("Dataset changed while a configuration was running")
                                record.update(evaluate_clustering(y, labels))
                                record["n_predicted_clusters"] = int(len(np.unique(labels)))
                                record["warnings"] = [str(w.message) for w in captured] + record.get("warnings", [])
                                pred = output / "predictions" / (config_id + ".npy")
                                _save_arrays(pred, labels)
                                record["prediction_path"] = pred.relative_to(output).as_posix()
                                diagnostic = output / "diagnostics" / (config_id + ".json")
                                save_json(diagnostic, {k: v for k, v in record.items()
                                    if k in {"native_metrics", "native_metrics_percent", "worker_environment",
                                             "warnings", "n_modes", "stage_timings", "source_identity",
                                             "official_processes", "runtime_boundary"}})
                                record["output_hashes"] = {p.relative_to(output).as_posix(): digest_file(p)
                                                           for p in (pred, diagnostic)}
                                record.update(status="completed", execution_status="completed")
                            except Exception as exc:
                                record.update(status="failed", execution_status="failed", provenance="failed",
                                              error_message=f"{type(exc).__name__}: {exc}")
                                if getattr(exc, "diagnostics", None):
                                    record["failure_diagnostics"] = exc.diagnostics
                            record["finished"] = utc_now()
                            _write_record(output, record)
                            records.append(record)
                            manifest["active_configuration_ids"] = active
                            manifest["status_counts"] = dict(Counter(r["status"] for r in records))
                            save_json(manifest_path, manifest)

        after_audit = audit_repository(repository)
        manifest["official_audit_after"] = after_audit
        # Audit includes OS paths and timestamps on some platforms; compare immutable
        # content and Git status fields through the adapter's returned inventory.
        manifest["official_repository_unchanged"] = audit == after_audit
        if not manifest["official_repository_unchanged"]:
            raise RuntimeError("Official repository audit changed during execution; review snapshots before using results")
        tables = build_comparison_tables(records, paper, output,
            thresholds={"metric_threshold": config["metric_threshold"],
                        "agreement_threshold": config["agreement_threshold"],
                        "zero_tolerance": config["zero_tolerance"]})
        # Keep all nested provenance in JSON even when human-readable CSVs flatten it.
        save_json(output / "records.json", records)
        manifest.update(active_configuration_ids=active,
                        status_counts=dict(Counter(r["status"] for r in records)),
                        record_count=len(records), updated=utc_now())
        manifest["analysis_source_sha256"] = digest_file(ROOT / "src/exp07_analysis.py")
        invocation.update(finished=utc_now(), status="completed")
        manifest["tracking_errors"] = _track(output, config, manifest, records, tables)
        derived_artifacts = [*output.glob("*.csv"), *output.glob("figures/*.png"),
                             *output.glob("figures/*.pdf"), output / "records.json"]
        manifest["artifact_hashes"] = {p.relative_to(output).as_posix(): digest_file(p)
            for p in sorted(derived_artifacts)}
        manifest["status"] = ("partial" if manifest["status_counts"].get("pending") else
                              "completed_with_errors" if manifest["status_counts"].get("failed") else "completed")
        save_json(manifest_path, manifest)
        print(json.dumps({"output": str(output), "status": manifest["status"],
                          "status_counts": manifest["status_counts"],
                          "resumed": invocation["resumed"], "executed": invocation["executed"],
                          "tracking_errors": manifest["tracking_errors"]}), flush=True)
        return manifest


def main(argv=None):
    """Standalone local/Colab entry point; no implicit package installation or cloning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-repo", type=Path, default=Path(
        os.environ.get("TANGO_OFFICIAL_REPO", "D:/TANGO_code" if os.name == "nt" else "/content/TANGO_code")))
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--protocols", nargs="+", choices=("controlled", "native"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-memory-gb", type=float, default=2)
    parser.add_argument("--max-configurations", type=int)
    parser.add_argument("--metric-threshold", type=float, default=.05)
    parser.add_argument("--agreement-threshold", type=float, default=.95)
    parser.add_argument("--wandb", choices=("auto", "offline", "online", "disabled"), default="offline")
    parser.add_argument("--wandb-project", default=FRESH_PROJECT)
    parser.add_argument("--wandb-entity")
    args = parser.parse_args(argv)
    config = default_config(args.mode)
    config.update({k: v for k, v in vars(args).items() if v is not None})
    if config.get("max_configurations") is not None and config["max_configurations"] < 0:
        parser.error("--max-configurations must be nonnegative")
    manifest = run_experiment(config)
    return 1 if manifest["status_counts"].get("failed") else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--our-worker":
        raise SystemExit(_our_worker(sys.argv[2]))
    raise SystemExit(main())

