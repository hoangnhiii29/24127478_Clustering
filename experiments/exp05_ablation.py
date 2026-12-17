"""Paired EXP05A/B runner with atomic, source-checked resumable checkpoints.

Run with ``python -m experiments.exp05_ablation --help`` from the Git root.
Labels and evaluation masks enter diagnostics only after the clustering stages.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

from src.ablation import prepare_upstream, seek_modes, finish_aggregation
from src.ablation_datasets import generate_dataset
from src.ablation_diagnostics import analyze_result
from src.experiment_store import (ROOT, digest_file, stable_digest, save_json,
    environment_metadata, implementation_version, run_directory_lock, utc_now)
from src.metrics import evaluate_clustering
from src.portable_paths import artifact_path
from src.provenance import layered_identity, validate_layered
from src.wandb_tracking import (TRACKING_SCHEMA, TrackingLedger,
    append_tracking_receipts, historical_review, init_wandb_run, run_mode,
    tracking_digest, tracking_failure, tracking_metadata)

SCHEMA = "EXP05-1"
VARIANT_NAMES = {"rank":"TANGO-Rank", "similarity":"TANGO-Similarity",
    "uniform_matched":"TANGO-Uniform-Matched", "uniform":"TANGO-Uniform",
    "similarity_scale_matched":"TANGO-Similarity-Scale-Matched",
    "density":"TANGO-Density", "no_density":"TANGO-NoDensity"}
TERMINAL = {"completed", "insufficient_subclusters", "failed"}


def configurations(config, study="all"):
    """Yield paired settings in a predeclared order; never select by score."""
    for letter in ("A", "B"):
        if study not in (letter, "all"):
            continue
        for dataset in config[letter]["datasets"]:
            for k in config["k_values"]:
                params = {"n_per_cluster": config["n_per_cluster"], **dataset}
                setting = {"study": "EXP05" + letter, "dataset_parameters":params,
                           "k":k, "K":config["n_clusters"]}
                for seed in config["dataset_seeds"]:
                    for algorithm_seed in config["algorithm_seeds"]:
                        for strategy in config[letter]["variants"]:
                            yield {**setting, "setting_id":stable_digest(setting),
                                "family":dataset["family"], "dataset_seed":seed,
                                "algorithm_seed":algorithm_seed, "strategy":strategy,
                                "variant":VARIANT_NAMES[strategy], "experiment":"EXP05" + letter}


def feature_hash(X):
    """Hash feature shape, dtype and bytes, independently of diagnostic labels."""
    X = np.ascontiguousarray(X)
    return hashlib.sha256(str((X.shape, X.dtype.str)).encode() + X.tobytes()).hexdigest()


def save_arrays(path, data, result):
    """Atomically save sufficient raw artifacts for plots without rerunning fits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {"X":data.X, "y":data.y, "evaluation_mask":data.evaluation_mask,
              "roles":data.roles}
    if result is not None:
        for key in ("rho", "leaders", "ranks", "weights", "typicality", "parents",
                    "roots", "modes", "sub_labels", "pbsim", "labels"):
            value = getattr(result, key, None)
            if value is not None:
                values[key] = value
        if result.A is not None:
            values.update(A_data=result.A.data, A_indices=result.A.indices,
                          A_indptr=result.A.indptr, A_shape=np.array(result.A.shape))
        values["edges"] = np.asarray(result.edges or [], dtype=float).reshape(-1, 3)
        values["aggregation_scale"] = np.array(result.aggregation_scale)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(temporary, path)


def checkpoint_valid(record, output):
    """Accept terminal checkpoints only when their raw artifact hash matches."""
    if record.get("status") not in TERMINAL or not record.get("output_hashes"):
        return False
    return all(artifact_path(output, relative).is_file() and digest_file(artifact_path(output, relative)) == checksum
               for relative, checksum in record["output_hashes"].items())


def track_results(output, records, manifest, mode, project=None, entity=None):
    """Reuse the repository's W&B project convention; record real rows and figures.

    A study run contains a table of every configuration (including failures).
    No credentials or raw observations are logged. Offline is never called synced.
    """
    if mode == "disabled" or historical_review():
        return {"mode":mode, "status":"disabled", "runs":[], "errors":[]}
    tracking = {"mode":mode, "status":"pending", "runs":[], "errors":[]}
    try:
        ledger = TrackingLedger(output)
        prior_path = Path(output) / "tracking.json"
        if prior_path.is_file() and not ledger.path.is_file():
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            if prior.get("schema") != TRACKING_SCHEMA:
                return {**prior, "legacy_receipts_preserved": True}
    except Exception as error:
        # Preserve corrupt/unknown tracking evidence and let scientific artifact
        # finalization continue. Never repair a ledger by discarding its history.
        return {**tracking, "status":"failed", "errors":[tracking_failure(error)]}
    try:
        import wandb
        for study in sorted({r["experiment"] for r in records}):
            selected = [r for r in records if r["experiment"] == study]
            signature = tracking_digest(sorted(selected, key=lambda r: r["config_id"]))
            key = f"study:{study}:{manifest['config_hash']}:{signature}"
            metadata = tracking_metadata(study, manifest["scope"],
                identity=tracking_digest([manifest["config_hash"], signature]),
                run_label=Path(output).name)
            destination, tracking_entity = ledger.destination(project, entity)
            options = ledger.options(key, destination, tracking_entity, metadata)
            if options is None:
                tracking["runs"].append(ledger.receipt(key))
                continue
            with init_wandb_run(project=destination, entity=tracking_entity,
                mode=mode, dir=str(output), **options,
                config={"protocol":manifest["config"], "source_hash":manifest["implementation"]["sha256"],
                        "config_hash":manifest["config_hash"], "environment":manifest["environment"]},
                settings=wandb.Settings(init_timeout=30)) as run:
                ledger.initialized(key, run, mode)
                columns = ["config_id","family","variant","dataset_seed","algorithm_seed",
                           "k","K","status","ARI","NMI","ACC","q","runtime_seconds","error"]
                table = wandb.Table(columns=columns)
                for row in selected:
                    table.add_data(*[row.get(key) for key in columns])
                    scalars = {key:row[key] for key in ("ARI","NMI","ACC","q","runtime_seconds")
                               if row.get(key) is not None}
                    scalars.update({f"diagnostics/{key}":value for key,value in row.get("diagnostics", {}).items()
                                    if isinstance(value, (float,int)) and not isinstance(value,bool)})
                    run.log(scalars)
                run.log({"configurations":table})
                figures = sorted((output / study / "figures").glob("*.png"))
                for figure in figures:
                    run.log({f"figures/{figure.stem}":wandb.Image(str(figure))})
                run.summary["status_counts"] = dict(Counter(row["status"] for row in selected))
                actual_mode = run_mode(run, mode)
                receipt = {"study":study, "id":run.id, "mode":actual_mode,
                    "directory":str(run.dir), "url":run.url if actual_mode == "online" else None,
                    "project":destination, "entity":tracking_entity, "signature":signature,
                    "metadata":metadata.init_kwargs()}
            ledger.complete(key, receipt)
            tracking["runs"].append(receipt)
        tracking["status"] = "synced" if tracking["runs"] and all(
            r["mode"] == "online" for r in tracking["runs"]) else "offline_not_synced"
    except Exception as error:
        tracking["status"] = "failed"
        tracking["errors"].append(tracking_failure(error))
    append_tracking_receipts(output, tracking["runs"], mode=mode, errors=tracking["errors"])
    return tracking


def execute(args):
    """Execute the frozen scope, or safely resume exactly the saved scope."""
    output = Path(args.output).resolve()
    with run_directory_lock(output):
        manifest_path = output / "manifest.json"
        previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        if previous and args.mode != "resume":
            raise ValueError("Output already contains a run. Use --mode resume or a new output directory.")
        if args.mode == "resume":
            if previous is None:
                raise ValueError("Resume requires an existing manifest")
            config = previous["config"]
            if stable_digest(config) != previous.get("config_hash"):
                raise ValueError("Frozen configuration hash mismatch; preserve the run for inspection")
            # Refuse changed metrics/specifications before writing any checkpoint.
            # Corrupt raw arrays may be recomputed below, never reused as evidence.
            for relative,checksum in previous.get("artifact_hashes",{}).items():
                if relative.startswith("configurations/"):
                    checkpoint_path = artifact_path(output, relative)
                    if not checkpoint_path.is_file() or digest_file(checkpoint_path) != checksum:
                        raise ValueError(f"Configuration checkpoint changed: {relative}")
            study = previous["study_selection"]
        else:
            config_path = Path(args.config) if args.config else ROOT / "configs" / f"exp05_{args.mode}.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            study = args.study
        version = implementation_version()
        if previous and previous["implementation"]["sha256"] != version["sha256"]:
            raise ValueError("Source/packages changed. Preserve this run; use a new output directory.")
        if previous:
            validate_layered(previous, "EXP05", config)
        specs = list(configurations(config, study))
        config_hash = stable_digest(config)
        manifest = previous or {"schema_version":SCHEMA,"scope":config["scope"],
            "study_selection":study,"config":config,"config_hash":config_hash,
            "implementation":version,"environment":environment_metadata(),
            "created":utc_now(),"planned_configurations":len(specs),
            "evidence_status":"smoke_only" if config["scope"] == "smoke" else "final_evaluation",
            "computational_plan":{"dataset_settings":len({r['setting_id'] for r in specs}),
                "configurations":len(specs),"n_per_cluster":config["n_per_cluster"],
                "native_threads":1,"source_frozen_before_execution":True}}
        records = []
        manifest.setdefault("provenance", layered_identity("EXP05", config, version))
        for spec in specs:
            identity = stable_digest({"schema":SCHEMA,"spec":spec,"config":config_hash,
                                      "source":version["sha256"]})
            path = output / "configurations" / f"{identity}.json"
            row = {**spec,"config_id":identity,"config_hash":config_hash,
                   "implementation_version":version["sha256"],"status":"pending"}
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if any(old.get(key) != value for key,value in spec.items()):
                    raise ValueError(f"Checkpoint specification differs: {identity}")
                if old.get("status") in TERMINAL and not checkpoint_valid(old, output):
                    raise ValueError("Terminal checkpoint is corrupt; preserve it instead of repairing in place")
                if checkpoint_valid(old,output) and not (args.retry_failed and old["status"] == "failed"):
                    row = old
            records.append(row)
        # Validate every existing checkpoint before any run file is written.
        if previous:
            previous.pop("artifact_hashes", None)
        for row in records:
            save_json(output / "configurations" / f"{row['config_id']}.json", row)
        manifest["active_configuration_ids"] = [r["config_id"] for r in records]
        save_json(manifest_path,manifest)
        prepared_key = stage_key = None
        upstream = stage = data = None
        started = perf_counter()
        executed = 0
        for index,row in enumerate(records):
            if row["status"] in TERMINAL:
                continue
            if args.max_configurations is not None and executed >= args.max_configurations:
                break
            if args.time_budget_seconds is not None and perf_counter()-started >= args.time_budget_seconds:
                break
            path = output / "configurations" / f"{row['config_id']}.json"
            row.update(status="running",started=utc_now())
            save_json(path,row)
            result = None
            tick = perf_counter()
            try:
                key = stable_digest({"parameters":row["dataset_parameters"],
                                     "dataset_seed":row["dataset_seed"],"k":row["k"]})
                with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=1):
                    warnings.simplefilter("always")
                    if key != prepared_key:
                        data = None
                        data = generate_dataset(seed=row["dataset_seed"], **row["dataset_parameters"])
                        upstream = prepare_upstream(data.X,row["k"])
                        prepared_key, stage_key = key, None
                    mode_strategy = "rank" if row["experiment"] == "EXP05B" else row["strategy"]
                    new_stage_key = (key,mode_strategy)
                    if new_stage_key != stage_key:
                        stage = seek_modes(upstream,dependency_weighting=mode_strategy)
                        stage_key = new_stage_key
                    result = finish_aggregation(stage,row["K"],row["algorithm_seed"],
                        density_weighted=row["strategy"] != "no_density",
                        aggregation_normalization=config["aggregation_normalization"],
                        max_memory_gb=config["max_memory_gb"])
                row.update(status=result.status, error=result.error, q=len(result.modes),
                    dataset_checksum=feature_hash(data.X), dataset_metadata=data.metadata,
                    n_samples=len(data.X), n_evaluated=int(data.evaluation_mask.sum()),
                    aggregation_scale=float(result.aggregation_scale),
                    stage_timings=result.stage_timings,
                    pipeline_runtime_seconds=result.runtime_seconds,
                    warnings=[f"{w.category.__name__}: {w.message}" for w in captured])
                row["diagnostics"] = analyze_result(data,result)
                if result.labels is not None and row["status"] == "completed":
                    mask = data.evaluation_mask
                    row.update(evaluate_clustering(data.y[mask],result.labels[mask]))
                asset = Path("arrays") / f"{row['config_id']}.npz"
                save_arrays(output / asset,data,result)
                row["output_hashes"] = {asset.as_posix():digest_file(output / asset)}
            except Exception as error:
                row.update(status="failed",error=f"{type(error).__name__}: {error}")
                # Dataset construction errors remain explicit and resumable with --retry-failed.
                if data is not None:
                    asset = Path("arrays") / f"{row['config_id']}.npz"
                    save_arrays(output / asset,data,result)
                    row["output_hashes"] = {asset.as_posix():digest_file(output / asset)}
                evidence = Path("errors") / f"{row['config_id']}.json"
                save_json(output / evidence,{"configuration":row["config_id"],"error":row["error"]})
                row.setdefault("output_hashes",{})[evidence.as_posix()] = digest_file(output / evidence)
            row.update(runtime_seconds=perf_counter()-tick,ended=utc_now())
            save_json(path,row)
            executed += 1
            manifest.update(status_counts=dict(Counter(r["status"] for r in records)),updated=utc_now())
            save_json(manifest_path,manifest)
            print(f"{index+1}/{len(records)} {row['experiment']} {row['family']} seed={row['dataset_seed']} "
                  f"{row['variant']} {row['status']} ARI={row.get('ARI')}",flush=True)
        from src.ablation_artifacts import generate_artifacts
        generate_artifacts(output,records,manifest)
        if args.wandb != "disabled":
            manifest["tracking"] = track_results(output,records,manifest,args.wandb,args.wandb_project,args.wandb_entity)
        else:
            manifest.setdefault("tracking",{"mode":"disabled","status":"disabled","runs":[]})
        manifest.update(status_counts=dict(Counter(r["status"] for r in records)),
                        updated=utc_now(),execution_seconds=perf_counter()-started)
        manifest["artifact_hashes"] = {p.relative_to(output).as_posix():digest_file(p)
            for p in output.rglob("*") if p.is_file()
            and "wandb" not in p.relative_to(output).parts
            and p.name not in ("manifest.json",".run.lock") and not p.name.endswith(".tmp")}
        save_json(manifest_path,manifest)
        print(json.dumps({"output":str(output),"counts":manifest["status_counts"]}),flush=True)
    return 0


def main():
    """Command-line entry point; output directories are never silently replaced."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",choices=["A","B","all"],default="all")
    parser.add_argument("--mode",choices=["smoke","core","extended","resume"],default="smoke")
    parser.add_argument("--config")
    parser.add_argument("--output",required=True)
    parser.add_argument("--max-configurations",type=int)
    parser.add_argument("--time-budget-seconds",type=float)
    parser.add_argument("--retry-failed",action="store_true")
    parser.add_argument("--wandb",choices=["disabled","offline","online"],default="offline")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    args = parser.parse_args()
    if args.wandb == "online" and not args.wandb_project:
        parser.error("Online logging requires --wandb-project identifying the user's project")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
