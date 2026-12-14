"""Independently validate EXP06 hashes, selections and external scores."""
from src.portable_paths import artifact_path
import argparse
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.exp06_new_datasets import STOCHASTIC, _read, _records, _verify
from experiments import exp06_new_datasets as exp06
from src.exp06.datasets import _fingerprint, preprocess
from src.exp06.evaluation import (external_metrics, internal_metrics,
                                  select_label_free, select_oracle)
from src.experiment_store import run_directory_lock, save_json, stable_digest, utc_now


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _compare_internal(actual, saved, config_id):
    for key in ("Silhouette", "coverage", "noise_ratio", "n_nonnoise_clusters",
                "n_silhouette_samples", "silhouette_estimated", "selection_eligible"):
        expected, observed = actual[key], saved.get(key)
        if expected is None or isinstance(expected, (bool, int)):
            _require(expected == observed, f"Internal metric differs: {config_id}/{key}")
        else:
            _require(isinstance(observed, (int, float)) and
                     np.isfinite(observed) and abs(expected-observed) < 1e-12,
                     f"Internal metric differs: {config_id}/{key}")


def _repeat_cohorts(manifest, records, selections):
    """Describe completeness separately from validity of existing evidence."""
    cohorts = []
    for config_id in sorted({v for protocol in ("A", "B")
                             for v in selections[protocol].values() if v}):
        selected = records[config_id]
        stochastic = selected["algorithm"] in STOCHASTIC
        expected = manifest["config"]["repeat_seeds"] if stochastic else [selected["seed"]]
        members = [r for r in records.values() if r["config_id"] == config_id or
                   (r["stage"] == "repeat" and r.get("selection_config_id") == config_id)]
        seeds = [r["seed"] for r in members]
        _require(len(seeds) == len(set(seeds)), f"Duplicate selected repeat seed: {config_id}")
        completed = sorted(r["seed"] for r in members if r["status"] == "completed")
        cohorts.append({"selection_config_id": config_id, "dataset": selected["dataset"],
            "algorithm": selected["algorithm"], "expected_seeds": list(expected),
            "completed_seeds": completed,
            "missing_or_unsuccessful_seeds": sorted(set(expected)-set(completed)),
            "complete": set(completed) == set(expected)})
    return cohorts


def _verify_plan(manifest, datasets, selections):
    """Rebuild grids from saved features and frozen policy, without true labels.

    Search order is exact because it controls selection ties. Repeat append
    order may depend on when groups finish across filtered resumptions; repeat
    identities and every scientific descriptor are independently reconstructed.
    Their saved order must still equal their contiguous position in the plan.
    """
    _require(stable_digest(manifest["config"]) == manifest["config_hash"],
             "Saved experimental configuration differs from its hash")
    mapping = {}
    for name in manifest["config"]["datasets"]:
        _require(name in datasets and name in manifest["datasets"],
                 f"Planned dataset missing: {name}")
        metadata = manifest["datasets"][name]
        feature_data = SimpleNamespace(metadata=metadata, n_clusters=metadata["n_clusters"])
        arrays = datasets[name]
        mapping[name] = (feature_data, arrays["X_scaled"], arrays["sampled_indices"])
    expected_search = exp06.build_plan(manifest["config"], manifest["mode"],
                                       mapping, manifest["implementation"])
    saved_search = [e for e in manifest["plan"] if e["stage"] == "search"]
    _require(saved_search == expected_search,
             "Saved search plan differs from independently rebuilt frozen feature-only grid")
    rebuilt = {"plan": copy.deepcopy(expected_search), "config": manifest["config"]}
    if manifest["mode"] == "full":
        exp06._repeat_plan(rebuilt, selections)
    expected_by_id = {e["config_id"]: e for e in rebuilt["plan"]}
    saved_ids = [e["config_id"] for e in manifest["plan"]]
    _require(len(saved_ids) == len(set(saved_ids)) and set(saved_ids) == set(expected_by_id),
             "Saved plan has missing, duplicated or unexpected repeat configurations")
    reconstructed = []
    for position, saved in enumerate(manifest["plan"]):
        expected = copy.deepcopy(expected_by_id[saved["config_id"]])
        if expected["stage"] == "repeat":
            expected["order"] = position
        reconstructed.append(expected)
    _require(manifest["plan"] == reconstructed,
             "Saved repeat descriptors or configuration order differ from rebuilt plan")


def verify(output, check_all_internal=True):
    """Independently check saved evidence without fitting or changing checkpoints.

    All internal metrics are recomputed by default, on the persisted common
    sample. Set ``check_all_internal=False`` to check selected partitions only;
    this scope is explicit in the returned report. Repeat-cohort completeness
    is separate from artifact validity, so partial evidence can still validate.
    """
    output = Path(output)
    with run_directory_lock(output), threadpool_limits(limits=1):
        manifest = _read(output / "manifest.json")
        _verify(output, manifest)
        records = _records(output, manifest["plan"])
        selections = _read(output / "selections.json")
        selected_ids = {v for protocol in ("A", "B") for v in selections[protocol].values() if v}
        for identifier in selected_ids:
            _require(identifier in records and records[identifier]["status"] == "completed",
                     f"Selected prediction is missing or unsuccessful: {identifier}")
        datasets = {}
        for name in manifest["datasets"]:
            with np.load(output / "datasets" / f"{name}.npz", allow_pickle=False) as arrays:
                datasets[name] = {key: arrays[key] for key in arrays.files}
            data, metadata = datasets[name], manifest["datasets"][name]
            _require(data["X"].shape == (metadata["n_samples"], metadata["n_features"]),
                     f"Raw dataset dimensions differ: {name}")
            scaled = preprocess(data["X"])
            _require(data["X_scaled"].shape == scaled.shape and
                     np.allclose(data["X_scaled"], scaled, rtol=0, atol=1e-12),
                     f"Full-dimensional Min-Max preprocessing differs: {name}")
            _require(_fingerprint(data["X"], data["y"]) == metadata["fingerprint"],
                     f"Dataset numeric fingerprint differs: {name}")
            policy = manifest["config"]["silhouette"]
            expected = np.sort(np.random.default_rng(policy["seed"]).choice(
                len(scaled), min(len(scaled), policy["max_samples"]), replace=False))
            _require(np.array_equal(expected, data["sampled_indices"]),
                     f"Shared label-independent silhouette sample differs: {name}")
        _verify_plan(manifest, datasets, selections)
        internal_checked = 0
        for row in records.values():
            if row["status"] != "completed":
                _require(not row["metrics"] and not row["output_hashes"],
                         f"Unsuccessful run has scores/predictions: {row['config_id']}")
                continue
            data = datasets[row["dataset"]]
            with np.load(artifact_path(output, next(iter(row["output_hashes"]))), allow_pickle=False) as arrays:
                _require(np.array_equal(arrays["sample_ids"], data["sample_ids"]),
                         f"Prediction sample order differs: {row['config_id']}")
                _require(arrays["labels"].shape == data["y"].shape,
                         f"Prediction sample count differs: {row['config_id']}")
                if check_all_internal or row["config_id"] in selected_ids:
                    actual_internal = internal_metrics(data["X_scaled"], arrays["labels"],
                        data["sampled_indices"],
                        min_coverage=manifest["config"]["silhouette"]["dbscan_min_coverage"])
                    _compare_internal(actual_internal, row["internal"], row["config_id"])
                    internal_checked += 1
                if row.get("metrics"):
                    actual = external_metrics(data["y"], arrays["labels"])
                    for key, value in actual.items():
                        _require(abs(value-row["metrics"][key]) < 1e-12,
                                 f"External metric differs: {row['config_id']}/{key}")
                if row["algorithm"] == "TANGO":
                    _require(len(arrays["modes"]) == row["diagnostics"]["n_modes"], "Mode count differs")
                    _require(len(np.unique(arrays["sub_labels"])) == len(arrays["modes"]), "Subcluster count differs")
                    _require(len(np.unique(arrays["labels"])) == row["target_n_clusters"], "Final cluster count differs")
                    leaders = arrays["leaders"]
                    mask = leaders >= 0
                    _require(np.all(arrays["rho"][leaders[mask]] > arrays["rho"][mask]), "Leader density is not strictly higher")
        for group in selections["locked_groups"]:
            dataset, algorithm = group.split("/", 1)
            rows = [r for r in records.values() if r["dataset"] == dataset and
                    r["algorithm"] == algorithm and r["stage"] == "search" and r["status"] == "completed"]
            chosen = select_label_free([{**r["internal"], "config_id": r["config_id"], "order": r["order"]} for r in rows])
            _require(selections["B"][group] == (chosen["config_id"] if chosen else None), f"B selection differs: {group}")
            oracle = select_oracle([{**r, **r["internal"], **r["metrics"]} for r in rows])
            _require(selections["A"][group] == (oracle["config_id"] if oracle else None), f"A selection differs: {group}")
        actual_complete_search = all(e["config_id"] in records and
            records[e["config_id"]]["status"] in {"completed", "invalid"}
            for e in manifest["plan"] if e["stage"] == "search")
        _require(selections["complete_search"] == actual_complete_search,
                 "Search completeness flag differs from configuration statuses")
        pending = len(manifest["plan"])-len(records)
        cohorts = _repeat_cohorts(manifest, records, selections)
        full_repeats_complete = manifest["mode"] == "full" and selections["complete_search"] and all(c["complete"] for c in cohorts)
        return {"valid": True, "checked_configurations": len(records), "pending": pending,
                "mode": manifest["mode"], "complete_search": selections["complete_search"],
                "internal_metric_scope": "all_completed" if check_all_internal else "selected_only",
                "internal_metrics_checked": internal_checked,
                "complete_repeated_evaluation": bool(full_repeats_complete),
                "repeat_cohorts": cohorts,
                "local_validation_only": True, "timestamp": utc_now()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--selected-internal-only", action="store_true",
                        help="Recompute internal scores only for selected candidates (default: all completed)")
    args = parser.parse_args()
    result = verify(args.output, check_all_internal=not args.selected_internal_only)
    if args.report:
        save_json(args.report, result)
    print(result)
