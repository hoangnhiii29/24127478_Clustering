"""Shared protocol, execution, checkpoint/resume and W&B for EXP01–EXP04."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

from src.experiment_store import (ROOT, WandbTracker, digest_file,
    environment_metadata, implementation_version, save_json, stable_digest,
    utc_now, valid_record, validate_run, run_directory_lock)
from src.experiment_variants import fit_variant, toy_threshold_clustering, ResourceUnavailable
from src.metrics import evaluate_clustering
from src.portable_paths import artifact_path
from src.provenance import layered_identity, validate_layered


DATASETS = ["wdbc", "heartEW", "segmentation", "semeion", "semeionEW", "ver2",
            "synthetic-control", "waveform", "CongressEW", "mfeat-zer",
            "ionosphereEW", "banknote", "isolet1234", "Leukemia", "MNIST (AE)", "Umist (AE)"]
REPORTED_K = dict(zip(DATASETS, [86,35,98,19,21,13,18,50,9,40,15,66,48,10,33,6]))
ALGORITHMS = ["LDP-SC", "DCDP-ASC", "LDP-MST", "NDP-Kmeans", "DEMOS", "CPF",
              "QKSPP", "DPC-DBFN", "USPEC", "KNN-SC", "TANGO"]
SENSITIVITY_DATASETS = ["wdbc", "CongressEW", "heartEW", "isolet1234", "mfeat-zer", "MNIST (AE)"]
ABLATION_DATASETS = ["heartEW", "segmentation", "semeion", "semeionEW", "waveform",
                     "ionosphereEW", "isolet1234", "Umist (AE)"]
VARIANTS = ["TANGO-a", "TANGO-b", "TANGO-c", "TANGO"]


def _configuration(dataset, algorithm="TANGO", parameters=None, variant=None, **extra):
    """Return a plan row for ``dataset``, ``algorithm``, and ``parameters``.

    Use the algorithm name when ``variant`` is unspecified and include
    protocol-specific fields supplied in ``extra``.
    """
    return {"dataset": dataset, "algorithm": algorithm,
            "variant": variant or algorithm, "parameters": parameters or {}, **extra}


def _reported_parameters(dataset, algorithm):
    """Look up paper Table 2 parameters for ``dataset`` and ``algorithm``.

    Return a parameter mapping with integer k for KNN-SC when parseable,
    or a reported_parameters entry with the source text or None.
    """
    path = ROOT / "references" / "paper_table_2.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("dataset", row.get("Dataset")) == dataset and row.get("algorithm", row.get("Algorithm")) == algorithm:
                    raw = row.get("reported_parameters", row.get("reported_parameter", row.get("parameters", "")))
                    if algorithm == "KNN-SC":
                        try:
                            return {"k": int(float(raw))}
                        except (ValueError, TypeError):
                            pass
                    return {"reported_parameters": raw}
    return {"reported_parameters": None}


def configurations(experiment, scope, stage="reported"):
    """Materialize exact supported grids and explicit unavailable scope records.

    Unavailable algorithms are represented once per dataset with the full
    published grid in protocol.json; their skipped cardinality is explicit.
    This avoids pretending their unavailable runs have been executed.
    """
    smoke = scope == "smoke"
    if experiment == "EXP01":
        for index in ([1] if smoke else range(1, 5)):
            dataset, k = f"synthetic_{index}", [20,30,70,30][index-1]
            for variant in ("TANGO (typicality)", "TANGO"):
                yield _configuration(dataset, "TANGO", {"k": k}, variant)
            quantiles = [0., .5, 1.] if smoke else [i / 10 for i in range(11)]
            densities = [.5] if smoke else [i / 10 for i in range(11)]
            for quantile in quantiles:
                yield _configuration(dataset, "Quick Shift", {"k": k, "similarity_quantile": quantile})
                for threshold in densities:
                    yield _configuration(dataset, "DPC", {"k": k,
                        "similarity_quantile": quantile, "density_threshold": threshold})
    elif experiment == "EXP02":
        for dataset in (["wdbc"] if smoke else DATASETS):
            for algorithm in ALGORITHMS:
                if stage == "reported":
                    params = {"k": REPORTED_K[dataset]} if algorithm == "TANGO" else _reported_parameters(dataset, algorithm)
                    yield _configuration(dataset, algorithm, params, protocol_stage=stage)
                elif algorithm in ("TANGO", "KNN-SC"):
                    for k in ([20, REPORTED_K[dataset]] if smoke else range(2,101)):
                        yield _configuration(dataset, algorithm, {"k": k}, protocol_stage=stage)
                else:
                    yield _configuration(dataset, algorithm, {"scope": "C.1 full grid; see protocol.json"},
                                         protocol_stage=stage, unavailable_scope=True)
    elif experiment == "EXP03":
        for dataset in (["wdbc"] if smoke else SENSITIVITY_DATASETS):
            for algorithm in ("DPC-DBFN", "QKSPP", "CPF", "TANGO"):
                if algorithm == "TANGO":
                    for k in ([2,20,86] if smoke else range(2,101)):
                        yield _configuration(dataset, algorithm, {"k": k})
                else:
                    params = {"k_grid": [2,100,1], "scope": "all 99 settings unavailable"}
                    if algorithm in ("QKSPP", "CPF"):
                        params["beta"] = .7 if algorithm == "QKSPP" else .5
                    yield _configuration(dataset, algorithm, params, unavailable_scope=True,
                                         unavailable_configuration_count=99)
    elif experiment == "EXP04":
        for dataset in (["heartEW"] if smoke else ABLATION_DATASETS):
            for variant in VARIANTS:
                yield _configuration(dataset, "TANGO", {"k": REPORTED_K[dataset]}, variant)
    else:
        raise ValueError(experiment)


def paper_protocol():
    """Published search spaces plus clearly tagged implementation decisions."""
    return {
        "PAPER_EXPLICIT": {
            "k_2_to_100_inclusive": ["TANGO","LDP-SC","DEMOS","QKSPP","DPC-DBFN","KNN-SC"],
            "noise_ratio_0_to_0.2_step_0.001": ["DCDP-ASC","NDP-Kmeans"],
            "LDP-MST": {"minimum_cluster_proportion": .018},
            "QKSPP": {"beta": [i/10 for i in range(11)], "joint_with_k": True},
            "CPF": "Official preset combinations; unresolved until verified source available",
            "USPEC": "representatives=100,200,...,min(1000,floor(n/100)*100); all feasible k per representative count",
            "manual_core_selection": ["DCDP-ASC","DEMOS"],
            "EXP03": {"k": list(range(2,101)), "QKSPP_beta": .7, "CPF_beta": .5},
            "preprocessing": "MinMaxScaler for real-world datasets",
        },
        "IMPLEMENTATION_DECISION": {
            "seed": 42, "selection_metric": "ARI; ties smaller parameter tuple",
            "NMI_average_method": "arithmetic", "ACC": "Hungarian one-to-one matching",
            "EXP01_reasonable_clusters": "ground_truth_count <= predicted_count <= 2*ground_truth_count; maximize ARI among eligible; no eligible means unavailable panel",
            "EXP01_baseline_k": "same Figure4 k as TANGO, shared weighted SNN and density from Section3",
            "EXP01_similarity_quantiles": [i/10 for i in range(11)],
            "EXP01_DPC_density_thresholds": [i/10 for i in range(11)],
            "EXP04_k": "Table2 TANGO k shared by all four variants",
            "TANGO-b": "Approximate: original strict-density forest roots, no typicality propagation/cuts",
            "spectral": {"affinity":"precomputed", "eigen_solver":"arpack", "assign_labels":"kmeans", "n_init":20},
        },
        "UNRESOLVED": ["Figure4 original baseline ranges and seeds", "TANGO-b original replacement rule",
            "CPF presets", "USPEC exact k domain and Leukemia representative bound", "manual cores per setting"],
        "nominal_TANGO_EXP02_grid_configurations": 1584,
        "unavailable_grid_cardinality_per_dataset": {"LDP-SC":99,"DCDP-ASC":201,
            "LDP-MST":1,"NDP-Kmeans":201,"DEMOS":99,"QKSPP":1089,"DPC-DBFN":99,
            "CPF":None,"USPEC":None},
    }


def _csv(output, records):
    """Write a readable flattened checkpoint summary without losing nested values."""
    fields = sorted(set().union(*(record.keys() for record in records))) if records else ["status"]
    temporary = output / "results.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value,(dict,list)) else value
                             for key,value in record.items()})
    os.replace(temporary, output / "results.csv")


def _cache_index(output):
    """Index verified completed configurations from other reproduction runs."""
    index = {}
    cache_root = Path(os.environ.get("TANGO_REPRODUCTION_CACHE_ROOT", ROOT / "results" / "reproduction"))
    for path in cache_root.glob("*/configurations/*.json"):
        if path.parent.parent.resolve() == output.resolve():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("status") == "completed":
                index.setdefault(record["computation_id"], []).append((record,path.parent.parent))
        except (ValueError,KeyError,OSError):
            continue
    return index


def _save_predictions(output, record, X, y, labels, diagnostics):
    """Persist labels and diagnostics before the checkpoint can become completed."""
    config_id = record["config_id"]
    label_path = output / "predictions" / f"{config_id}.npy"
    diagnostic_path = output / "diagnostics" / f"{config_id}.npz"
    label_path.parent.mkdir(exist_ok=True)
    diagnostic_path.parent.mkdir(exist_ok=True)
    with label_path.with_suffix(".npy.tmp").open("wb") as stream:
        np.save(stream, labels, allow_pickle=False)
    os.replace(label_path.with_suffix(".npy.tmp"), label_path)
    arrays = {key:value for key,value in diagnostics.items() if isinstance(value,np.ndarray)}
    # Only EXP01 needs coordinate arrays per panel; benchmark uses verified assets.
    if record["experiment"] == "EXP01":
        arrays.update(X=X, y=y)
    arrays["labels"] = labels
    with diagnostic_path.with_suffix(".npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(diagnostic_path.with_suffix(".npz.tmp"), diagnostic_path)
    record.update(labels_path=label_path.relative_to(output).as_posix(),
                  diagnostics_path=diagnostic_path.relative_to(output).as_posix())
    record["output_hashes"] = {path.relative_to(output).as_posix(): digest_file(path)
                               for path in (label_path,diagnostic_path)}


def _reuse_predictions(output, record, cached, cached_output):
    """Copy verified outputs for ``cached`` from ``cached_output`` to ``output``.

    Update the destination ``record`` in place with the copied metrics,
    paths, checksums, and producer metadata, then mark it completed.
    Return None.
    """
    for key in ("ARI","NMI","ACC","runtime_seconds","stage_timings","n_modes",
                "n_subclusters","n_broken_dependencies","n_predicted_clusters",
                "n_connected_components","warnings","actual_similarity_threshold"):
        if key in cached:
            record[key] = cached[key]
    record["output_hashes"] = {}
    for key in ("labels_path","diagnostics_path"):
        source = artifact_path(cached_output, cached[key])
        target = output / ("predictions" if key == "labels_path" else "diagnostics") / (record["config_id"] + source.suffix)
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        record[key] = target.relative_to(output).as_posix()
        record["output_hashes"][record[key]] = digest_file(target)
    producer = cached_output.relative_to(ROOT) if cached_output.is_relative_to(ROOT) else cached_output.resolve()
    record["reused_from"] = producer.as_posix() + "/" + cached["config_id"]
    record["runtime_source"] = "original computation; no rerun"
    record["status"] = "completed"


def run(experiment, argv=None):
    """Execute or resume the EXP01-04 protocol identified by ``experiment``.

    Parse command-line options from ``argv`` or the current process. Write
    checkpoints, results, and enabled tracking metadata to the selected
    output directory. Return the CLI exit code for the completed invocation.
    """
    parser = argparse.ArgumentParser(description=f"{experiment} paper reproduction")
    parser.add_argument("--mode", choices=["smoke","full","resume"], default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=["reported","grid"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--wandb", choices=["disabled","offline","online"], default="disabled")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--max-configurations", type=int, help="Stop after this many attempted fits, leaving remaining settings pending")
    parser.add_argument("--time-budget-seconds", type=float, help="Stop before starting another fit after this wall time")
    parser.add_argument("--max-memory-gb", type=float, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    output = args.output or ROOT / "results" / "reproduction" / (experiment.lower()+"_"+args.mode+"_"+time.strftime("%Y%m%d_%H%M%S"))
    if not output.is_absolute():
        output = ROOT / output
    if args.validate_only:
        result = validate_run(output)
        print(json.dumps(result,indent=2),flush=True)
        return 0 if result["valid"] else 1
    if args.max_configurations is not None and args.max_configurations < 0:
        parser.error("--max-configurations must be nonnegative")
    if (args.time_budget_seconds is not None
            and (not np.isfinite(args.time_budget_seconds) or args.time_budget_seconds < 0)):
        parser.error("--time-budget-seconds must be finite and nonnegative")
    if (args.max_memory_gb is not None
            and (not np.isfinite(args.max_memory_gb) or args.max_memory_gb <= 0)):
        parser.error("--max-memory-gb must be finite and positive")
    with run_directory_lock(output):
        return _run_locked(experiment, args, parser, output)


def _run_locked(experiment, args, parser, output):
    """Execute only while holding the output directory's exclusive writer lock."""
    previous = None
    if (output / "manifest.json").is_file():
        if args.mode != "resume":
            parser.error("Output already contains a run. Use --mode resume or a new --output.")
        previous = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if previous["experiment"] != experiment:
            parser.error("Resume experiment does not match the saved run")
        scope, stage = previous["execution_mode"], previous["stage"]
        if args.stage and args.stage != stage:
            parser.error("Resume --stage differs from saved run")
        if args.seed is not None and args.seed != previous["seed"]:
            parser.error("Resume --seed differs from saved run")
        args.seed = previous["seed"]
        saved_memory = previous.get("execution_settings", {}).get("max_memory_gb", 2.0)
        if args.max_memory_gb is not None and args.max_memory_gb != saved_memory:
            parser.error("Resume --max-memory-gb differs from saved run; preserve this run and use a new --output")
        args.max_memory_gb = saved_memory
    elif args.mode == "resume":
        parser.error("Resume requires an existing manifest.json")
    else:
        scope, stage = args.mode, args.stage or "reported"
        if any(path.name != ".run.lock" for path in output.iterdir()):
            parser.error("Output directory is nonempty without a run manifest. Use a new --output.")
        args.seed = 42 if args.seed is None else args.seed
        args.max_memory_gb = 2.0 if args.max_memory_gb is None else args.max_memory_gb
    output.mkdir(parents=True,exist_ok=True)
    version = implementation_version()
    if previous and previous["implementation"]["sha256"] != version["sha256"]:
        parser.error("Computation sources/packages changed. Preserve this run and start a new --output.")
    specs = list(configurations(experiment,scope,stage))
    if previous:
        validate_layered(previous, experiment, {"scope": scope, "stage": stage, "seed": args.seed,
            "specs": specs, "max_memory_gb": args.max_memory_gb})
    environment = environment_metadata()
    tracker = WandbTracker(args.wandb,args.wandb_project,args.wandb_entity,scope=scope,stage=stage)
    from src.datasets import load_dataset, DatasetUnavailable
    from src.baselines import fit_predict as baseline_predict
    loaded = {}
    records, active_ids, prepared_toys = [], [], {}
    cache = {} if args.no_cache else _cache_index(output)
    clock_start, fitted = time.perf_counter(), 0
    manifest = {"experiment":experiment,"execution_mode":scope,"stage":stage,
        "seed":args.seed,"start_timestamp":previous["start_timestamp"] if previous else utc_now(),
        "resume_timestamp":utc_now() if previous else None,"implementation":version,
        "environment":environment,"requested_configuration_count":len(specs),
        "execution_settings": {"max_memory_gb": args.max_memory_gb},
        "output_path":output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else str(output)}
    manifest["provenance"] = layered_identity(experiment, {"scope": scope, "stage": stage,
        "seed": args.seed, "specs": specs, "max_memory_gb": args.max_memory_gb}, version)
    # A pending record exists for every enumerated configuration before any fit.
    for spec in specs:
        name = spec["dataset"]
        if name not in loaded:
            try:
                X,y,metadata = load_dataset(name)
                loaded[name] = (X,y,metadata,None)
            except Exception as error:
                loaded[name] = (None,None,{},error)
        X,y,metadata,data_error = loaded[name]
        checksum = metadata.get("representation_sha256",metadata.get("dataset_checksum",
            metadata.get("sha256",metadata.get("file_sha256"))))
        if X is not None and checksum is None:
            checksum = stable_digest({"X":__import__("hashlib").sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),
                                      "y":__import__("hashlib").sha256(np.ascontiguousarray(y).tobytes()).hexdigest()})
        computation = {"dataset":name,"dataset_checksum":checksum,
            "preprocessing":metadata.get("preprocessing"),"algorithm":spec["algorithm"],
            "variant":spec["variant"],"parameters":spec["parameters"],"seed":args.seed,
            "implementation":version["sha256"], "native_thread_limit":1}
        computation_id = stable_digest(computation)
        config_id = stable_digest({"experiment":experiment,"scope":scope,"stage":stage,
                                   "computation":computation,
                                   "execution_settings": {"max_memory_gb": args.max_memory_gb}})
        path = output / "configurations" / f"{config_id}.json"
        record = {**spec,"experiment":experiment,"config_id":config_id,
                  "computation_id":computation_id,"seed":args.seed,"status":"pending",
                  "dataset_checksum":checksum,"dataset_metadata":metadata,
                  "implementation_version":version["sha256"],"execution_mode":scope}
        record["numerical_environment_identity"] = manifest["provenance"]["numerical_environment"]["sha256"]
        if path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            if any(old.get(key) != value for key, value in spec.items()) or old.get("computation_id") != computation_id:
                parser.error("Saved configuration identity changed; preserve the run for inspection.")
            if old.get("status") == "completed" and not valid_record(old, output):
                parser.error("Completed output hash mismatch; preserve the run instead of repairing it in place.")
            recorded_hash = (previous or {}).get("artifact_hashes", {}).get(path.relative_to(output).as_posix())
            if old.get("status") == "completed" and recorded_hash and digest_file(path) != recorded_hash:
                parser.error("Completed configuration checkpoint hash mismatch")
            if valid_record(old,output) or (old["status"] in ("invalid","unavailable")
                or old["status"] == "failed" and not args.retry_failed):
                record = old
        records.append(record)
        active_ids.append(config_id)
    if previous and previous.get("active_configuration_ids") != active_ids:
        parser.error("Resume dataset/protocol scope differs from the saved run. Preserve this run and use a new --output.")
    save_json(output / "protocol.json",paper_protocol())
    save_json(output / "environment.json",environment)
    for record in records:
        save_json(output / "configurations" / (record["config_id"] + ".json"), record)
    manifest["active_configuration_ids"] = active_ids
    save_json(output / "manifest.json",manifest)
    for index,record in enumerate(records):
        path = output / "configurations" / (record["config_id"]+".json")
        if record["status"] in ("completed","invalid","unavailable","failed"):
            # Retry missing tracking only for a current-revision execution.
            # The ledger skips finished observations without using display names.
            if record["status"] in ("completed", "failed"):
                tracker.log(record,environment,output)
            continue
        X,y,metadata,data_error = loaded[record["dataset"]]
        params,algorithm,variant = record["parameters"],record["algorithm"],record["variant"]
        try:
            if data_error:
                raise data_error
            record["n_samples"],record["n_features"] = X.shape
            record["n_ground_truth_clusters"] = n_clusters = len(np.unique(y))
            if "k" in params and not 2 <= params["k"] < len(X):
                record.update(status="invalid",error_type="InvalidNeighborhood",
                              error_message=f"Requires 2<=k<n; k={params['k']}, n={len(X)}")
                save_json(path,record)
                continue
            if record.get("unavailable_scope"):
                raise DatasetUnavailable(f"{algorithm}: adapter unavailable; original search scope retained in protocol.json")
            if algorithm not in ("TANGO","Quick Shift","DPC","KNN-SC"):
                raise DatasetUnavailable(f"{algorithm}: verified runnable original baseline adapter unavailable")
            if algorithm == "KNN-SC" and "k" not in params:
                raise DatasetUnavailable("KNN-SC reported neighborhood could not be resolved")
            reused = False
            for cached,cached_output in cache.get(record["computation_id"],[]):
                if (cached.get("numerical_environment_identity") == record["numerical_environment_identity"]
                        and valid_record(cached,cached_output)):
                    _reuse_predictions(output,record,cached,cached_output)
                    reused = True
                    break
            if reused:
                record["end_timestamp"] = utc_now()
                save_json(path,record)
                tracker.log(record,environment,output)
                continue
            if ((args.max_configurations is not None and fitted >= args.max_configurations)
                or (args.time_budget_seconds is not None and time.perf_counter()-clock_start >= args.time_budget_seconds)):
                # Continue checking scope/data availability; leave feasible fits pending.
                continue
            record.update(status="running",start_timestamp=utc_now())
            save_json(path,record)
            fitted += 1
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=1):
                warnings.simplefilter("always")
                if algorithm == "TANGO":
                    labels,diagnostics = fit_variant(X,k=params["k"],n_clusters=n_clusters,
                        variant=variant,seed=args.seed,max_memory_gb=args.max_memory_gb)
                elif algorithm in ("Quick Shift","DPC"):
                    from src.experiment_variants import prepare_toy_stage
                    key = (record["dataset_checksum"],params["k"])
                    if key not in prepared_toys:
                        prepared_toys[key] = prepare_toy_stage(X,params["k"])
                    labels,diagnostics = toy_threshold_clustering(X,params["k"],algorithm,params,
                                                                  prepared=prepared_toys[key])
                else:
                    predicted = baseline_predict(algorithm,X,n_clusters,params,args.seed)
                    labels = predicted[0] if isinstance(predicted,tuple) else predicted
                    diagnostics = {}
            runtime = time.perf_counter()-started
            record.update(evaluate_clustering(y,labels))
            record.update(runtime_seconds=runtime,n_predicted_clusters=len(np.unique(labels)),
                stage_timings=diagnostics.get("stage_timings",{"total":runtime}),
                warnings=[f"{item.category.__name__}: {item.message}" for item in captured])
            if "modes" in diagnostics:
                record.update(n_modes=len(diagnostics["modes"]),n_subclusters=len(diagnostics["modes"]),
                    n_broken_dependencies=int(np.sum((diagnostics["leaders"]>=0)&(diagnostics["parents"]<0))))
            for key in ("n_connected_components","actual_similarity_threshold"):
                if key in diagnostics:
                    record[key] = diagnostics[key]
            if variant == "TANGO-b":
                record["reproduction_note"] = "APPROXIMATE_REPRODUCTION: original density-forest roots; paper replacement rule unspecified"
            _save_predictions(output,record,X,y,labels,diagnostics)
            record["status"] = "completed"
        except (DatasetUnavailable, ResourceUnavailable) as error:
            record.update(status="unavailable",error_type=type(error).__name__,error_message=str(error))
        except Exception as error:
            record.update(status="failed",error_type=type(error).__name__,error_message=str(error))
        record["end_timestamp"] = utc_now()
        save_json(path,record)
        if record["status"] in ("completed","failed"):
            tracker.log(record,environment,output)
        if record["status"] == "completed":
            print(f"{experiment} {index+1}/{len(records)} {record['dataset']} {variant} {params}: "
                  f"ARI={record['ARI']:.6f} NMI={record['NMI']:.6f} ACC={record['ACC']:.6f} "
                  f"({record['runtime_seconds']:.2f}s)",flush=True)
        elif record["status"] == "failed":
            print(f"{experiment} FAILED {record['dataset']} {variant} {params}: {record['error_message']}",flush=True)
        # Lightweight progress survives forced process termination.
        manifest.update(status_counts=dict(Counter(row["status"] for row in records)),
                        updated_timestamp=utc_now())
        save_json(output / "manifest.json",manifest)
    _csv(output,records)
    counts = dict(Counter(row["status"] for row in records))
    complete_datasets = sorted({r["dataset"] for r in records if r["status"]=="completed"})
    if scope == "smoke":
        reproduction = "SMOKE_TEST_ONLY"
    elif not counts.get("completed"):
        reproduction = "NOT_COMPLETED"
    elif experiment == "EXP04" and not any(counts.get(s,0) for s in ("pending","failed","unavailable")):
        reproduction = "APPROXIMATE_REPRODUCTION"
    elif experiment == "EXP01" and not any(counts.get(s,0) for s in ("pending","failed","unavailable")):
        reproduction = "APPROXIMATE_REPRODUCTION"  # Figure4 baseline tuning unspecified.
    else:
        reproduction = "PARTIAL_REPRODUCTION"
    manifest.update(end_timestamp=utc_now(),status_counts=counts,
        completed_configuration_count=counts.get("completed",0),
        failed_configuration_count=counts.get("failed",0),
        missing_configuration_count=sum(counts.get(s,0) for s in ("pending","unavailable")),
        enumerated_configuration_record_count=len(records),
        pending_configuration_count=counts.get("pending",0),
        invalid_configuration_count=counts.get("invalid",0),
        unavailable_configuration_record_count=counts.get("unavailable",0),
        completed_datasets=complete_datasets,reproduction_status=reproduction,
        wandb_mode=args.wandb,wandb_errors=tracker.errors)
    save_json(output / "manifest.json",manifest)
    try:
        from src.experiment_artifacts import generate_artifacts
        generate_artifacts(experiment,output,records)
    except Exception as error:
        manifest["artifact_generation_error"] = f"{type(error).__name__}: {error}"
        print(manifest["artifact_generation_error"],flush=True)
    manifest["artifact_hashes"] = {p.relative_to(output).as_posix():digest_file(p)
        for p in output.rglob("*") if p.is_file() and p.name not in ("manifest.json", ".run.lock")
        and "wandb" not in p.relative_to(output).parts and not p.name.endswith(".tmp")}
    save_json(output / "manifest.json",manifest)
    print(json.dumps({"output":str(output),"status_counts":counts,"reproduction_status":reproduction}),flush=True)
    return 0
