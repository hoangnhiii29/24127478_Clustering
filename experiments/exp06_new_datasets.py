"""EXP06: feature-only candidates, locked B selection, then external evaluation.

No algorithm is reimplemented here. All checkpoints are atomic, content hashed,
and tied to computation sources, numerical versions, data and the frozen grid.
Rendering code is deliberately excluded from the computation fingerprint.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
from time import perf_counter
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from src.baselines import fit_predict as baseline_fit_predict
from src.experiment_store import (ROOT, digest_file, environment_metadata,
    run_directory_lock, save_json, stable_digest, utc_now, valid_record)
from src.model import TANGO
from src.exp06.datasets import load_dataset, preprocess
from src.exp06.evaluation import (external_metrics, internal_metrics,
    select_label_free, select_oracle)
from src.portable_paths import artifact_path
from src.provenance import layered_identity, validate_layered
from src.wandb_tracking import historical_review, tracking_destination, tracking_metadata

ALGORITHMS = ("TANGO", "KNN-SC", "K-means", "DBSCAN", "Agglomerative")
STOCHASTIC = {"TANGO", "KNN-SC", "K-means"}


def computation_version():
    """Hash scientific code and numerical packages, independent of plot edits."""
    paths = [p for p in (ROOT / "src").glob("*.py")
             if p.name != "experiment_artifacts.py"]
    paths += [Path(__file__), ROOT / "src/exp06/datasets.py",
              ROOT / "src/exp06/evaluation.py"]
    sources = {p.relative_to(ROOT).as_posix(): digest_file(p) for p in sorted(paths)}
    packages = {p: importlib.metadata.version(p)
                for p in ("numpy", "scipy", "scikit-learn")}
    return {"sha256": stable_digest({"sources": sources, "packages": packages}),
            "sources": sources, "numerical_packages": packages}


def _read(path):
    """Return the JSON data stored at `path`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_record(output, record):
    """Update the checksum in ``record`` and save the configuration under ``output``.

    The configuration ID determines the file name. Return None.
    """
    payload = {k: v for k, v in record.items() if k != "record_checksum"}
    record["record_checksum"] = stable_digest(payload)
    save_json(output / "configurations" / f"{record['config_id']}.json", record)


def _npz(path, **arrays):
    """Atomically save portable arrays with no pickled Python objects."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _values(value):
    """Return `value` as grid values, expanding an inclusive range specification when supplied."""
    return value if isinstance(value, list) else list(range(
        value["start"], value["stop_inclusive"] + 1, value["step"]))


def build_plan(config, mode, datasets, version):
    """Build and return the ordered EXP06 search configurations.

    Read the grid for ``mode`` from ``config``. ``datasets`` maps names to
    dataset records, scaled features, and evaluation indices. DBSCAN uses
    feature distances to compute epsilon. ``version`` supplies the producer
    fingerprint used in each configuration's ID.
    """
    grid = config[mode]
    plan = []
    for name, (data, X, _) in datasets.items():
        candidates = []
        candidates += [("TANGO", {"k": k}) for k in _values(grid["tango_k"])]
        candidates += [("KNN-SC", {"k": k}) for k in _values(grid["knn_sc_k"])]
        candidates += [("K-means", {"n_init": grid["kmeans_n_init"], "init": "k-means++"})]
        candidates += [("Agglomerative", {"linkage": v, "metric": "euclidean"})
                       for v in grid["agglomerative_linkages"]]
        for m in grid["dbscan_min_samples"]:
            distances = NearestNeighbors(n_neighbors=m, metric="euclidean",
                                         n_jobs=1).fit(X).kneighbors(X)[0][:, -1]
            for q in grid["dbscan_eps_quantiles"]:
                eps = float(np.quantile(distances, q))
                if eps <= 0:
                    raise ValueError(f"{name}: nonpositive DBSCAN eps quantile {q}")
                candidates.append(("DBSCAN", {"min_samples": m, "eps": eps,
                                               "eps_quantile": q}))
        for algorithm, parameters in candidates:
            entry = {"experiment": "EXP06", "dataset": name, "algorithm": algorithm,
                     "parameters": parameters, "seed": config["selection_seed"],
                     "stage": "search", "order": len(plan),
                     "dataset_fingerprint": data.metadata["fingerprint"],
                     "source_version": version["sha256"],
                     "config_hash": stable_digest(config),
                     "preprocessing": config["preprocessing"],
                     "target_n_clusters": data.n_clusters}
            entry["config_id"] = stable_digest(entry)
            plan.append(entry)
    return plan


def fit_candidate(X, algorithm, parameters, seed, n_clusters):
    """Fit ``algorithm`` on the feature matrix ``X`` with the supplied ``parameters``.

    ``seed`` controls the random generators. ``n_clusters`` is the target
    count for algorithms that require it. Return ``(labels, model)``, with a
    fitted TANGO estimator only when TANGO was selected and None otherwise.
    """
    random.seed(seed)
    np.random.seed(seed)
    model = None
    if algorithm == "TANGO":
        model = TANGO(k=parameters["k"], n_clusters=n_clusters, random_state=seed)
        labels = model.fit_predict(X)
    elif algorithm == "KNN-SC":
        labels = baseline_fit_predict(algorithm, X, n_clusters, parameters, seed)
    elif algorithm == "K-means":
        labels = KMeans(n_clusters=n_clusters, random_state=seed,
                        **parameters).fit_predict(X)
    elif algorithm == "Agglomerative":
        labels = AgglomerativeClustering(n_clusters=n_clusters,
                                         **parameters).fit_predict(X)
    elif algorithm == "DBSCAN":
        labels = DBSCAN(eps=parameters["eps"], min_samples=parameters["min_samples"],
                         metric="euclidean", n_jobs=1).fit_predict(X)
    else:
        raise ValueError(f"Unknown algorithm {algorithm}")
    return np.asarray(labels, dtype=np.int64), model


def tango_diagnostics(model):
    """Summarize dependency, mode, and affinity statistics from fitted TANGO ``model``.

    Return a mapping of counts, compression and connectivity measures, and
    summaries of density and typicality.
    """
    n, q = model.n_samples_, model.n_modes_
    original = int(np.sum(model.leaders_ >= 0))
    retained = int(np.sum(model.parents_ >= 0))
    def stats(x):
        x = np.asarray(x)
        return {"min": float(x.min()), "max": float(x.max()),
                "mean": float(x.mean()), "std": float(x.std())}
    graph = csr_matrix(model.pbsim_)
    return {"n_modes": q, "n_subclusters": q,
            "similarity_edges": int(model.A_.nnz // 2),
            "original_dependencies": original, "retained_dependencies": retained,
            "removed_dependencies": original - retained,
            "dependency_breaking_ratio": (original-retained)/original if original else None,
            "compression_ratio": q/n, "vertex_reduction": 1-q/n,
            "subcluster_sizes": np.bincount(model.sub_labels_).tolist(),
            "density": stats(model.rho_), "typicality": stats(model.typicality_),
            "pbsim": stats(model.pbsim_),
            "connected_components": int(connected_components(graph, directed=False)[0]),
            "zero_degree_vertices": int(np.sum(np.asarray(graph.sum(axis=1)).ravel() == 0)),
            "n_final_clusters": int(len(np.unique(model.labels_))),
            "knn_distance_tie_rows": int(np.sum(np.any(np.diff(model.knn_distances_, axis=1) == 0, axis=1))),
            "aggregation_normalization": "none", "aggregation_scale": model.aggregation_scale_}


def _execute(entry, data, X, indices, output, environment_id, min_coverage):
    """Fit one configuration ``entry`` on scaled features ``X`` from ``data``.

    ``indices`` select samples for silhouette evaluation and ``min_coverage``
    sets the required non-noise coverage. Use ``output`` for artifacts and
    record ``environment_id`` with the timing. Return the saved checkpoint
    record, including scores or failure details.
    """
    record = {**entry, "status": "failed", "environment_id": environment_id,
              "execution_timestamp": utc_now(), "warnings": [], "metrics": {},
              "internal": {}, "diagnostics": {}, "stage_timings": {}, "output_hashes": {}}
    captured = []
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            start = perf_counter()
            try:
                labels, model = fit_candidate(X, entry["algorithm"], entry["parameters"],
                                              entry["seed"], data.n_clusters)
            finally:
                record["runtime_seconds"] = perf_counter() - start
            if labels.shape != (len(X),):
                raise RuntimeError("Estimator did not assign every sample")
            record["internal"] = internal_metrics(X, labels, indices,
                                                   min_coverage=min_coverage)
            record["n_predicted_clusters"] = int(len(np.unique(labels[labels != -1])))
            arrays = {"labels": labels, "sample_ids": data.sample_ids}
            if model is not None:
                record["diagnostics"] = tango_diagnostics(model)
                record["stage_timings"] = model.stage_timings_
                arrays.update({key: getattr(model, key + "_") for key in
                    ("leaders", "parents", "modes", "sub_labels", "rho", "typicality")})
            relative = f"predictions/{entry['config_id']}.npz"
            _npz(output / relative, **arrays)
            record["output_hashes"] = {relative: digest_file(output / relative)}
            record["status"] = "completed"
    except ValueError as error:
        message = str(error)
        mathematical = entry["algorithm"] == "TANGO" and any(s in message for s in
            (" modes for ", "all zero affinities", "d_max is zero", "density"))
        record.update(status="invalid" if mathematical else "failed",
                      error_message=f"{type(error).__name__}: {error}")
        match = re.search(r"Only (\d+) modes for (\d+) clusters", message)
        if match:
            q = int(match[1])
            record["diagnostics"] = {"n_modes": q, "n_subclusters": q,
                "compression_ratio": q / len(X), "vertex_reduction": 1-q/len(X),
                "partial_diagnostics": "mode count from mathematical rejection; fitted intermediate arrays unavailable"}
    except Exception as error:
        record["error_message"] = f"{type(error).__name__}: {error}"
    record["warnings"] = [str(w.message) for w in captured]
    _save_record(output, record)
    print(f"{entry['dataset']} {entry['algorithm']} {entry['parameters']} seed={entry['seed']} "
          f"{record['status']} ({record.get('runtime_seconds', 0):.2f}s)", flush=True)
    return record


def _records(output, plan):
    """Read checkpoints under ``output`` for configuration IDs in ``plan``.

    Return a mapping keyed by configuration ID, omitting missing files.
    """
    return {e["config_id"]: _read(output / "configurations" / f"{e['config_id']}.json")
            for e in plan if (output / "configurations" / f"{e['config_id']}.json").is_file()}


def _verify(output, manifest, current=True):
    """Reject stale scientific code, changed datasets and damaged checkpoints."""
    if current and manifest["implementation"]["sha256"] != computation_version()["sha256"]:
        raise RuntimeError("Computation source/package fingerprint changed; use original source or a new output directory")
    if stable_digest(_read(ROOT / "configs/exp06.json")) != manifest["config_hash"]:
        raise RuntimeError("Frozen EXP06 configuration changed; use a new output directory")
    if manifest.get("provenance"):
        validate_layered(manifest, "EXP06", manifest["config"])
    for relative, checksum in manifest.get("dataset_hashes", {}).items():
        if not artifact_path(output, relative).is_file() or digest_file(artifact_path(output, relative)) != checksum:
            raise RuntimeError(f"Dataset artifact changed/missing: {relative}")
    for entry in manifest["plan"]:
        path = output / "configurations" / f"{entry['config_id']}.json"
        if path.is_file():
            row = _read(path)
            checksum = row.get("record_checksum")
            if not checksum or checksum != stable_digest({k: v for k, v in row.items() if k != "record_checksum"}):
                raise RuntimeError(f"Checkpoint content hash failed: {entry['config_id']}")
            if any(row.get(k) != v for k, v in entry.items()):
                raise RuntimeError(f"Checkpoint identity differs: {entry['config_id']}")
            if row["status"] == "completed" and not valid_record(row, output):
                raise RuntimeError(f"Prediction checkpoint hash failed: {entry['config_id']}")
    for relative, checksum in manifest.get("artifact_hashes", {}).items():
        if not artifact_path(output, relative).is_file() or digest_file(artifact_path(output, relative)) != checksum:
            raise RuntimeError(f"Generated artifact changed/missing: {relative}")
    if manifest.get("selections_hash"):
        if digest_file(output / "selections.json") != manifest["selections_hash"]:
            raise RuntimeError("Locked protocol selections changed")


def _select_and_score(output, manifest, data_map):
    """Persist B's feature-only choice before reading labels for external scores."""
    records = _records(output, manifest["plan"])
    path = output / "selections.json"
    selection = _read(path) if path.is_file() else {"B": {}, "A": {}, "locked_groups": []}
    groups = sorted({e["dataset"] + "/" + e["algorithm"]
                     for e in manifest["plan"] if e["stage"] == "search"})
    for group in groups:
        dataset, algorithm = group.split("/", 1)
        entries = [e for e in manifest["plan"] if e["stage"] == "search"
                   and e["dataset"] == dataset and e["algorithm"] == algorithm]
        if any(e["config_id"] not in records or records[e["config_id"]]["status"] == "failed"
               for e in entries):
            continue
        rows = [records[e["config_id"]] for e in entries]
        internal_view = [{"config_id": r["config_id"], "order": r["order"],
                          **r["internal"]} for r in rows if r["status"] == "completed"]
        chosen = select_label_free(internal_view)
        chosen_id = chosen["config_id"] if chosen else None
        if group in selection["locked_groups"] and selection["B"].get(group) != chosen_id:
            raise RuntimeError(f"Protocol B lock differs for {group}")
        selection["B"][group] = chosen_id
        if group not in selection["locked_groups"]:
            selection["locked_groups"].append(group)
        selection["B_locked_before_external_evaluation"] = True
        save_json(path, selection)
        # Only now enter the label-aware evaluation stage.
        for row in rows:
            if row["status"] == "completed" and not row.get("metrics"):
                prediction = artifact_path(output, next(iter(row["output_hashes"])))
                with np.load(prediction, allow_pickle=False) as arrays:
                    row["metrics"] = external_metrics(data_map[dataset][0].y, arrays["labels"])
                row["B_lock_timestamp"] = utc_now()
                _save_record(output, row)
        oracle_rows = [{**r, **r["internal"], **r["metrics"]}
                       for r in rows if r["status"] == "completed"]
        oracle = select_oracle(oracle_rows)
        selection["A"][group] = oracle["config_id"] if oracle else None
        save_json(path, selection)
    selection["complete_search"] = all(e["config_id"] in records and
        records[e["config_id"]]["status"] in {"completed", "invalid"}
        for e in manifest["plan"] if e["stage"] == "search")
    save_json(path, selection)
    return selection


def _repeat_plan(manifest, selection):
    """Add missing repeat seeds for selected stochastic configurations.

    Use the Protocol A and B choices in ``selection`` and append repeats to
    ``manifest`` in place. The search run supplies its own seed observation,
    and existing repeat IDs are preserved. Return None.
    """
    existing = {e["config_id"] for e in manifest["plan"]}
    search = {e["config_id"]: e for e in manifest["plan"] if e["stage"] == "search"}
    for selected_id in sorted(set(v for p in ("A", "B") for v in selection[p].values() if v)):
        base = search[selected_id]
        if base["algorithm"] not in STOCHASTIC:
            continue
        for seed in manifest["config"]["repeat_seeds"]:
            if seed == base["seed"]:
                continue  # The actual Stage 1 observation is the seed=42 repeat.
            entry = {k: v for k, v in base.items() if k not in {"config_id", "order"}}
            entry.update(seed=seed, stage="repeat", selection_config_id=selected_id)
            identifier = stable_digest(entry)
            if identifier not in existing:
                entry.update(order=len(manifest["plan"]), config_id=identifier)
                manifest["plan"].append(entry)
                existing.add(identifier)


def _track(output, manifest, mode, project, entity):
    """Track batches in the existing project; ledger prevents normal resume duplicates."""
    status_path = output / "wandb_status.json"
    ledger = _read(status_path) if status_path.is_file() else {"logged_signatures": [], "runs": []}
    if historical_review():
        return
    if mode == "disabled":
        ledger["status"] = "disabled; no W&B evidence for this invocation"
        save_json(status_path, ledger)
        return
    rows = list(_records(output, manifest["plan"]).values())
    pending = [r for r in rows if stable_digest(r) not in ledger["logged_signatures"]]
    if not pending:
        return
    try:
        import wandb
        from src.wandb_tracking import init_wandb_run, run_mode
        project, entity = tracking_destination(project, entity, ledger["runs"])
        cache = output / "tracking_cache"
        cache.mkdir(exist_ok=True)
        os.environ.setdefault("WANDB_CACHE_DIR", str(cache))
        os.environ.setdefault("WANDB_CONFIG_DIR", str(cache / "config"))
        os.environ.setdefault("WANDB_DATA_DIR", str(cache / "data"))
        identity = stable_digest([stable_digest(r) for r in pending])[:16]
        metadata = tracking_metadata("EXP06", manifest["mode"], identity=identity,
                                     run_label=output.name)
        with init_wandb_run(project=project, entity=entity,
            id=identity, **metadata.init_kwargs(), mode=mode, dir=str(output),
            config={"experiment_id": "EXP06", "mode": manifest["mode"],
                    "source_version": manifest["implementation"]["sha256"],
                    "config": manifest["config"]}, settings=wandb.Settings(init_timeout=30)) as run:
            columns = ["configuration_id", "dataset", "algorithm", "evaluation_stage", "seed",
                       "status", "parameters", "ari", "nmi", "acc", "silhouette",
                       "runtime_seconds", "environment_id", "diagnostics", "error_message"]
            values = [[r["config_id"], r["dataset"], r["algorithm"], r["stage"], r["seed"],
                r["status"], json.dumps(r["parameters"]), r["metrics"].get("ARI"),
                r["metrics"].get("NMI"), r["metrics"].get("ACC"), r["internal"].get("Silhouette"),
                r.get("runtime_seconds"), r["environment_id"], json.dumps(r["diagnostics"]),
                r.get("error_message")] for r in pending]
            run.log({"configurations": wandb.Table(columns=columns, data=values)})
            artifact = wandb.Artifact(f"exp06-{identity}", type="evaluation")
            for p in sorted(output.glob("*.csv")) + [output / "manifest.json", output / "selections.json", output / "summary.md"]:
                if p.is_file():
                    artifact.add_file(str(p), name=p.name)
            for p in sorted((output / "figures").glob("*.png")):
                artifact.add_file(str(p), name="figures/" + p.name)
            run.log_artifact(artifact)
            run.summary["search_status"] = dict(Counter(r["status"] for r in rows if r["stage"] == "search"))
            run.summary["selections"] = _read(output / "selections.json")
            run.summary["environment_ids"] = list(manifest["environments"])
            run_path = str(Path(run.dir).parent)
            actual_mode = run_mode(run, mode)
            run_url = run.url if actual_mode == "online" else None
        ledger["logged_signatures"] += [stable_digest(r) for r in pending]
        ledger["runs"].append({"id": identity, "directory": run_path, "mode": actual_mode, "url": run_url,
                               "project": project, "entity": entity,
                               "metadata": metadata.init_kwargs()})
        ledger["status"] = "offline; pending sync" if actual_mode == "offline" else "online logged; public visibility not verified"
    except Exception as error:
        ledger["status"] = "tracking failed; checkpoints preserved"
        ledger["error"] = type(error).__name__
    save_json(status_path, ledger)


def run_experiment(mode="smoke", output=None, datasets=("wine", "optdigits"),
                   algorithms=None, cache_dir=None, manual_path=None, resume=True,
                   retry_failed=False, only_config=None, max_runs=None,
                   wandb_mode="offline", wandb_project=None,
                   wandb_entity=None, download=True):
    """Run/resume EXP06, or review saved evidence without writing any artifacts.

    Dataset/algorithm filters limit execution, never alter the frozen full plan.
    ``max_runs`` is an explicit resource cap, leaving unattempted entries pending.
    Full and smoke outputs must use different directories.
    ``load_results`` verifies current outputs with the resume guards; historical
    outputs additionally require the exact producer source and the official
    manifest trust anchor through family-aware strict provenance review. It
    never renders/replaces reports, fits models or appends tracking records.
    """
    if mode not in {"smoke", "full", "load_results"}:
        raise ValueError("mode must be smoke, full or load_results")
    datasets = tuple(datasets)
    algorithms = tuple(algorithms or ALGORITHMS)
    if set(datasets) - {"wine", "optdigits"} or set(algorithms) - set(ALGORITHMS):
        raise ValueError("Unknown dataset or algorithm filter")
    output = Path(output or ROOT / "results/exp06" / mode).resolve()
    config = _read(ROOT / "configs/exp06.json")
    if mode == "load_results":
        # Review never acquires a writer lock, creates outputs, renders figures,
        # refreshes manifests or logs a new experiment.
        manifest = _read(output / "manifest.json")
        validation = None
        try:
            _verify(output, manifest)
        except RuntimeError:
            if manifest["implementation"]["sha256"] == computation_version()["sha256"]:
                raise  # A current-run config/data/checkpoint failure is not historical evidence.
            from src.provenance import discover_historical_source, review_run
            producer = discover_historical_source(ROOT, manifest["implementation"])
            if producer is None:
                raise RuntimeError("Historical EXP06 review requires the verified exact producer source")
            validation = review_run(output, producer, ROOT)
        return {"output": str(output), "mode": manifest["mode"], "review_only": True,
                "source_version": manifest["implementation"]["sha256"],
                "artifact_hashes": manifest.get("artifact_hashes", {}),
                "counts": validation["status_counts"] if validation else manifest.get("counts", {}),
                "historical_validation": validation}
    with run_directory_lock(output), threadpool_limits(limits=1):
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            if not resume and mode != "load_results":
                raise RuntimeError("Output already exists; resume or choose a new directory")
            manifest = _read(manifest_path)
            if mode != "load_results" and manifest["mode"] != mode:
                raise RuntimeError("Smoke and full evidence require separate output directories")
            _verify(output, manifest)
        elif mode == "load_results":
            raise FileNotFoundError(f"No EXP06 manifest in {output}")
        else:
            manifest = {"experiment": "EXP06", "mode": mode, "config": config,
                "config_hash": stable_digest(config), "implementation": computation_version(),
                "created_timestamp": utc_now(), "environments": {}, "datasets": {},
                "dataset_hashes": {}, "artifact_hashes": {}, "plan": []}
            manifest["provenance"] = layered_identity("EXP06", config, manifest["implementation"])
        data_map = {}
        if mode != "load_results":
            for name in config["datasets"]:
                data = load_dataset(name, cache_dir=cache_dir or ROOT / "data/exp06",
                                    manual_path=manual_path if name == "optdigits" else None,
                                    download=download)
                X = preprocess(data)
                indices = np.sort(np.random.default_rng(config["silhouette"]["seed"]).choice(
                    len(X), min(len(X), config["silhouette"]["max_samples"]), replace=False))
                data_map[name] = (data, X, indices)
                if manifest["datasets"].get(name) and manifest["datasets"][name]["fingerprint"] != data.metadata["fingerprint"]:
                    raise RuntimeError(f"Dataset fingerprint changed: {name}")
                manifest["datasets"][name] = data.metadata
                relative = f"datasets/{name}.npz"
                if not (output / relative).is_file():
                    _npz(output / relative, X=data.X, X_scaled=X, y=data.y,
                         sample_ids=data.sample_ids, sampled_indices=indices)
                manifest["dataset_hashes"][relative] = digest_file(output / relative)
            if not manifest["plan"]:
                manifest["plan"] = build_plan(config, mode, data_map, manifest["implementation"])
            environment = {**environment_metadata(), "device": "CPU", "workers": 1,
                           "colab_runtime": "CPU" if "COLAB_RELEASE_TAG" in os.environ else "local",
                           "execution_timestamp": utc_now()}
            # Timestamp does not create a new hardware identity on each resume.
            environment_id = stable_digest({k: v for k, v in environment.items() if k != "execution_timestamp"})[:16]
            manifest["environments"][environment_id] = environment
            # Clear derived hashes before mutation; checkpoints remain independently verified.
            manifest["artifact_hashes"] = {}
            manifest.pop("selections_hash", None)
            save_json(manifest_path, manifest)
            attempts = 0
            def execute_plan(stage):
                """Run eligible configurations for ``stage`` and return None.

                Apply the run's filters, retry policy, and remaining attempt
                budget. Score completed repeat predictions against ground truth.
                """
                nonlocal attempts
                for entry in list(manifest["plan"]):
                    if entry["stage"] != stage or entry["dataset"] not in datasets or entry["algorithm"] not in algorithms:
                        continue
                    if only_config and entry["config_id"] != only_config:
                        continue
                    path = output / "configurations" / f"{entry['config_id']}.json"
                    if path.is_file():
                        previous = _read(path)
                        if previous["status"] in {"completed", "invalid"} or not retry_failed:
                            continue
                    if max_runs is not None and attempts >= max_runs:
                        break
                    data, X, indices = data_map[entry["dataset"]]
                    row = _execute(entry, data, X, indices, output, environment_id,
                                   config["silhouette"]["dbscan_min_coverage"])
                    attempts += 1
                    if stage == "repeat" and row["status"] == "completed":
                        with np.load(artifact_path(output, next(iter(row["output_hashes"]))), allow_pickle=False) as arrays:
                            row["metrics"] = external_metrics(data.y, arrays["labels"])
                        _save_record(output, row)
            execute_plan("search")
            selection = _select_and_score(output, manifest, data_map)
            if mode == "full":
                _repeat_plan(manifest, selection)
                save_json(manifest_path, manifest)
                execute_plan("repeat")
            manifest["active_configuration_ids"] = [e["config_id"] for e in manifest["plan"]]
            save_json(manifest_path, manifest)
        from src.exp06.artifacts import generate_artifacts
        result = generate_artifacts(output)
        manifest["artifact_hashes"] = result.get("artifact_hashes", {})
        manifest["selections_hash"] = digest_file(output / "selections.json")
        manifest["updated_timestamp"] = utc_now()
        save_json(manifest_path, manifest)
        if mode != "load_results":
            _track(output, manifest, wandb_mode, wandb_project, wandb_entity)
        result.update(output=str(output), mode=manifest["mode"],
                      source_version=manifest["implementation"]["sha256"])
        return result


def main():
    """Parse EXP06 CLI options, call the runner, and print a compact JSON summary.

    Read arguments from the process. The entry point returns None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full", "load_results"), default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("wine", "optdigits"), default=["wine", "optdigits"])
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--manual-path", type=Path)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--only-config")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--wandb", choices=("offline", "online", "disabled"), default="offline")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    args = parser.parse_args()
    result = run_experiment(mode=args.mode, output=args.output, datasets=args.datasets,
        algorithms=args.algorithms, cache_dir=args.cache_dir, manual_path=args.manual_path,
        resume=not args.no_resume, retry_failed=args.retry_failed, only_config=args.only_config,
        max_runs=args.max_runs, wandb_mode=args.wandb, wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity, download=not args.no_download)
    print(json.dumps({k: v for k, v in result.items() if k not in {"artifact_hashes", "files", "figures"}}, indent=2))


if __name__ == "__main__":
    main()
