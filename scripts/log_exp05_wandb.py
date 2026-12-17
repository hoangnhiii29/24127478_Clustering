"""Export verified EXP05 results and complete metadata to W&B without fitting.

Offline is the default. Configuration CSVs, summary/statistical tables, and
generated figures are tracked; numerical point arrays and credentials remain
local. Set WANDB_DATA_DIR, WANDB_CACHE_DIR and WANDB_CONFIG_DIR in the invoking
environment if writable local W&B directories are needed.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from src.ablation_artifacts import load_bundle
from src.experiment_store import (ROOT, digest_file, environment_metadata,
    run_directory_lock, save_json, utc_now)
from src.wandb_tracking import FRESH_PROJECT, historical_review, init_wandb_run, run_mode, tracking_metadata


SCRIPT = Path(__file__).resolve()
SCORES = ("ARI", "NMI", "ACC")
FINISHED = {"completed", "insufficient_subclusters", "failed"}


def flatten_scalars(value, prefix=""):
    """Flatten scalar diagnostics while bounding variable-length edge lists.

    Density-quantile summaries are expanded by quantile index. Variable-length
    forest edge records remain available in the tracked mechanism/raw CSVs;
    making one W&B column for every edge would obscure the shared schema.
    Nonfinite diagnostics remain missing instead of receiving numeric zeros.
    """
    result = {}
    if not isinstance(value, dict):
        return result
    for key, item in value.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(item, dict):
            result.update(flatten_scalars(item, name))
        elif key == "density_quantiles" and isinstance(item, list):
            for index, quantile in enumerate(item):
                result.update(flatten_scalars(quantile, f"{name}/{index}"))
        elif item is None or isinstance(item, (str, bool, int, float)):
            result[name] = (None if isinstance(item, float) and not math.isfinite(item)
                            else item)
    return result


def table_record(row):
    """Include explicit design parameters and prevent scores on failed rows."""
    parameters = row.get("dataset_parameters", {})
    metadata = row.get("dataset_metadata", {})
    values = {key: row.get(key) for key in (
        "config_id", "setting_id", "experiment", "family", "variant", "strategy",
        "dataset_seed", "algorithm_seed", "k", "K", "status", "error",
        "dataset_checksum", "implementation_version", "n_samples", "n_evaluated",
        "runtime_seconds", "pipeline_runtime_seconds", "aggregation_scale")}
    for key in ("density_ratio", "bridge_ratio", "noise_ratio"):
        values[key] = parameters.get(key, metadata.get(key))
    for key in ("actual_bridge_ratio", "actual_noise_ratio", "actual_legitimate_ratio",
                "theoretical_peak_density_ratio", "centroid_distance", "n_bridge", "n_noise"):
        values[key] = metadata.get(key)
    values["dataset_parameters_json"] = json.dumps(parameters, sort_keys=True,
                                                     ensure_ascii=False)
    values["dataset_metadata_json"] = json.dumps(metadata, sort_keys=True,
                                                   ensure_ascii=False)
    values["n_modes"] = row.get("q")
    values["n_subclusters"] = row.get("diagnostics", {}).get("n_subclusters", row.get("q"))
    values.update({metric: row.get(metric) if row.get("status") == "completed" else None
                   for metric in SCORES})
    diagnostics = flatten_scalars(row.get("diagnostics", {}), "diagnostics")
    if row.get("status") != "completed":
        for metric in SCORES:
            diagnostics[f"diagnostics/{metric}"] = None
        for metric in ("false_merge_rate", "false_split_rate"):
            diagnostics[f"diagnostics/{metric}"] = None
    values.update(diagnostics)
    return values


def log_study(wandb, output, manifest, study, rows, args, verified_manifest_hash):
    """Create one study/scope run with aligned tables, history and artifacts."""
    records = [table_record(row) for row in rows]
    fixed_columns = ["config_id", "setting_id", "experiment", "family", "variant",
        "strategy", "dataset_seed", "algorithm_seed", "k", "K", "density_ratio",
        "bridge_ratio", "noise_ratio", "dataset_parameters_json", "status", "error",
        "ARI", "NMI", "ACC", "n_modes", "n_subclusters", "runtime_seconds"]
    columns = fixed_columns + sorted(set().union(*(record.keys() for record in records))
                                     - set(fixed_columns))
    reference = {"study": study, "scope": manifest["scope"], "mode": args.mode,
                 "logged_rows": len(rows), "score_rows": sum(
                     row["status"] == "completed" for row in rows)}
    metadata = tracking_metadata(study, manifest["scope"], identity=verified_manifest_hash,
                                 run_label=output.name, purpose="result-export")
    with init_wandb_run(project=args.project, entity=args.entity, **metadata.init_kwargs(),
        mode=args.mode, dir=str(output),
        config={"study": study, "scope": manifest["scope"],
            "protocol": manifest["config"], "source_hash": manifest["implementation"]["sha256"],
            "config_hash": manifest["config_hash"], "verified_manifest_sha256": verified_manifest_hash,
            "computation_environment": manifest["environment"],
            "export_environment": environment_metadata(),
            "supplemental_export_script_sha256": digest_file(SCRIPT),
            "scores_for_failed_runs": "missing; never imputed",
            "raw_point_arrays_uploaded": False},
        settings=wandb.Settings(init_timeout=30)) as run:
        actual_mode = run_mode(run, args.mode)
        reference.update(id=run.id, directory=str(Path(run.dir).resolve()), mode=actual_mode,
                         url=run.url if actual_mode == "online" else None)
        run.log({"configurations_complete": wandb.Table(columns=columns,
            data=[[record.get(column) for column in columns] for record in records])})
        for index, record in enumerate(records):
            scalars = {key: value for key, value in record.items()
                       if isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value)}
            scalars["configuration_index"] = index
            scalars["configuration_completed"] = int(record["status"] == "completed")
            run.log(scalars)
        destination = output / study
        artifact = wandb.Artifact(
            f"{study.lower()}-{manifest['scope']}-verified-results", type="experiment-results",
            metadata={"config_hash": manifest["config_hash"],
                "source_hash": manifest["implementation"]["sha256"],
                "row_count": len(rows), "point_arrays_included": False,
                "manifest_sha256_at_verification": verified_manifest_hash})
        filenames = ("raw_results.csv", "summary_results.csv", "statistical_analysis.csv",
                     "mechanism_metrics.csv", "failed_runs.csv", "report.md")
        included = []
        for name in filenames:
            path = destination / name
            artifact.add_file(str(path), name=name)
            included.append({"path": f"{study}/{name}", "sha256": digest_file(path)})
        figures = sorted((destination / "figures").glob("*"))
        png_count = 0
        for path in figures:
            if path.suffix.lower() not in (".png", ".pdf"):
                continue
            artifact.add_file(str(path), name=f"figures/{path.name}")
            included.append({"path": f"{study}/figures/{path.name}", "sha256": digest_file(path)})
            if path.suffix.lower() == ".png":
                run.log({f"figures/{path.stem}": wandb.Image(str(path))})
                png_count += 1
        run.log_artifact(artifact)
        run.summary.update({"status_counts": dict(Counter(row["status"] for row in rows)),
                            "metadata_complete": True, "logged_configuration_count": len(rows),
                            "missing_failed_scores": True, "raw_point_arrays_uploaded": False})
        reference.update(table_columns=len(columns), figure_png_count=png_count,
                         tracked_files=included)
    reference["status"] = "synced" if reference["mode"] == "online" else "offline_not_synced"
    return reference


def export(args):
    """Verify all evidence before logging; preserve original tracking history."""
    if historical_review():
        raise ValueError("Historical review cannot export W&B runs")
    output = Path(args.output).resolve()
    with run_directory_lock(output):
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        study_selection = manifest.get("study_selection", "all")
        studies = [f"EXP05{letter}" for letter in ("A", "B")
                   if study_selection in ("all", letter)]
        bundles = {study: load_bundle(output, study) for study in studies}
        for study, bundle in bundles.items():
            if bundle["errors"]:
                raise ValueError(f"Refusing unverified {study} evidence: {bundle['errors']}")
            unfinished = [row["config_id"] for row in bundle["records"]
                          if row.get("status") not in FINISHED]
            if unfinished:
                raise ValueError(f"Export requires a finished scope; {study} has {len(unfinished)} pending/running rows")
        verified_manifest_hash = digest_file(manifest_path)
        batch = {"schema_version": "EXP05-WANDB-COMPLETE-1", "started": utc_now(),
            "mode": args.mode, "project": args.project, "entity": args.entity,
            "scope": manifest["scope"], "config_hash": manifest["config_hash"],
            "source_hash": manifest["implementation"]["sha256"],
            "verified_manifest_sha256": verified_manifest_hash,
            "export_script_sha256": digest_file(SCRIPT), "runs": [], "errors": [],
            "raw_point_arrays_uploaded": False}
        import wandb
        for study, bundle in bundles.items():
            try:
                reference = log_study(wandb, output, manifest, study, bundle["records"],
                                      args, verified_manifest_hash)
                batch["runs"].append(reference)
                print(json.dumps({key: reference[key] for key in
                    ("study", "id", "directory", "status", "logged_rows", "table_columns")}), flush=True)
            except Exception as error:
                batch["errors"].append({"study": study,
                    "error": f"{type(error).__name__}: {error}"})
        batch["ended"] = utc_now()
        batch["status"] = ("failed" if batch["errors"] else "synced" if batch["runs"] and
                           all(r["mode"] == "online" for r in batch["runs"]) else "offline_not_synced")
        history_path = output / "tracking_complete.json"
        history = (json.loads(history_path.read_text(encoding="utf-8"))
                   if history_path.exists() else {"schema_version": 1, "exports": []})
        history["exports"].append(batch)
        save_json(history_path, history)
        manifest.setdefault("tracking_complete", []).append(batch)
        manifest.setdefault("supplemental_sources", {})[SCRIPT.relative_to(ROOT).as_posix()] = digest_file(SCRIPT)
        manifest["artifact_hashes"] = {path.relative_to(output).as_posix(): digest_file(path)
            for path in output.rglob("*") if path.is_file()
            and "wandb" not in path.relative_to(output).parts
            and path.name not in ("manifest.json", ".run.lock") and not path.name.endswith(".tmp")}
        save_json(manifest_path, manifest)
        print(json.dumps({"status": batch["status"], "runs": len(batch["runs"]),
                          "errors": batch["errors"], "tracking": str(history_path)}), flush=True)
        return 1 if batch["errors"] else 0


def main(argv=None):
    """CLI export; online mode uses the explicitly selected W&B project."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--project", default=FRESH_PROJECT)
    parser.add_argument("--entity")
    return export(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
