"""Additive provenance identities and strict historical review, without imports
from historical algorithm trees or changes to their byte-exact identities.
"""
import ast
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys

from .portable_paths import artifact_path, dataset_path, relative_posix

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    """Return the canonical SHA256 of a JSON-compatible value.

    ``value`` must contain finite JSON scalars/containers. Keys are sorted and
    whitespace removed; this is the historical identity serialization policy.
    The returned hexadecimal digest is intrinsic integrity, not a trust anchor.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def file_digest(path):
    """Return a file's byte-exact SHA256; ``path`` must name a readable file.

    No parsing, newline conversion or source execution occurs. A caller must
    independently establish trust in the expected digest before comparing it.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity(root, packages, *, exp06=False):
    """Describe the legacy producer's source inventory and numerical packages.

    Parameters are the source-tree ``root``, recorded package-version mapping
    ``packages``, and ``exp06`` selecting EXP06's historical inventory scope.
    Return ``sha256``, relative-path ``sources`` hashes and
    ``numerical_packages``. The fingerprint covers top-level src Python files
    except experiment_artifacts.py and either every experiment runner or the
    EXP06 runner plus its data/evaluation modules. It intentionally preserves
    the legacy scope, even when infrastructure edits change this fingerprint;
    it is not a replacement for the additive transitive identity below.
    """
    root = Path(root).resolve()
    paths = [p for p in (root / "src").glob("*.py") if p.name != "experiment_artifacts.py"]
    paths += ([root / "experiments/exp06_new_datasets.py", root / "src/exp06/datasets.py",
               root / "src/exp06/evaluation.py"] if exp06 else list((root / "experiments").glob("*.py")))
    sources = {p.relative_to(root).as_posix(): file_digest(p) for p in sorted(paths)}
    return {"sha256": digest({"sources": sources, "packages": packages}),
            "sources": sources, "numerical_packages": packages}


def verify_source(recorded, root):
    """Validate ``recorded`` legacy identity against every source under ``root``.

    Return historical producer metadata; raise ValueError for missing inventory,
    incompatible legacy scope, changed bytes or a mismatched canonical digest.
    Numerical versions are verified as recorded fingerprint inputs, not asserted
    to match the reader's installed environment. No producer code is executed.
    The identity must already be bound to an independently trusted manifest.
    """
    if set(recorded) != {"sha256", "sources", "numerical_packages"}:
        raise ValueError("Missing historical source inventory/packages")
    expected = source_identity(root, recorded["numerical_packages"],
                               exp06="src/exp06/datasets.py" in recorded["sources"])
    if expected != recorded:
        raise ValueError("Historical source snapshot inventory/fingerprint mismatch")
    return {"source_kind": "historical", "producer_fingerprint": recorded["sha256"],
            "verified_source_root": str(Path(root).resolve()),
            "equivalence_evidence": "supplementary only; never replaces this source identity"}


def import_closure(experiment, root=ROOT):
    """Conservative static closure including deferred imports and package init.

    Whole imported modules and all branches are hashed. If dynamic loading is
    present, include every local module rather than silently omitting its target.
    This additive identity never relaxes the legacy resume guard.
    """
    root = Path(root)
    entry = {"EXP01": "exp01_synthetic", "EXP02": "exp02_benchmark",
             "EXP03": "exp03_sensitivity", "EXP04": "exp04_ablation",
             "EXP05": "exp05_ablation", "EXP06": "exp06_new_datasets"}[experiment[:5]]
    pending, found = ["experiments." + entry], set()

    def locate(module):
        p = root.joinpath(*module.split("."))
        return p.with_suffix(".py") if p.with_suffix(".py").is_file() else p / "__init__.py"

    while pending:
        module = pending.pop()
        if module in found or module.split(".")[0] not in ("src", "experiments"):
            continue
        path = locate(module)
        if not path.is_file():
            continue  # Imported class/function, rather than a local module.
        found.add(module)
        parts = module.split(".")
        pending += [".".join(parts[:i]) for i in range(1, len(parts))]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                pending += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                package = parts if path.name == "__init__.py" else parts[:-1]
                base = package[:len(package)-node.level+1] if node.level else []
                target = ".".join(base + ([node.module] if node.module else []))
                pending.append(target)
                pending += [target + "." + a.name for a in node.names]
            elif isinstance(node, ast.Call) and (
                    isinstance(node.func, ast.Name) and node.func.id == "__import__"
                    or isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    pending.append(node.args[0].value)
                else:
                    pending += [p.relative_to(root).with_suffix("").as_posix().replace("/", ".")
                                for directory in ("src", "experiments") for p in (root / directory).rglob("*.py")]
    return {locate(m).relative_to(root).as_posix(): file_digest(locate(m)) for m in sorted(found)}


def layered_identity(experiment, config, implementation, root=ROOT):
    """Return additive source/configuration/environment provenance for a new run.

    ``experiment`` selects the runner's static import closure, ``config`` is the
    scientific configuration, ``implementation`` supplies its legacy sha256 and
    ``root`` locates the current source tree. The result contains separate
    global-source, transitive-computation, canonical-configuration and numerical
    environment identities, plus dataset/artifact identity policies. Installed
    numpy/scipy/scikit-learn and native libraries are recorded. These identities
    never authorize reuse across a failed legacy resume fingerprint or replace
    historical producer identity with the reader's current source revision.
    """
    packages = {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "scikit-learn")}
    sources = import_closure(experiment, root)
    global_sources = {p.relative_to(root).as_posix(): file_digest(p)
                      for directory in ("src", "experiments") for p in (Path(root) / directory).rglob("*.py")}
    from threadpoolctl import threadpool_info
    environment = {"python": sys.version, "platform": platform.platform(), "packages": packages,
                   "native_libraries": sorted([{k: p.get(k) for k in ("internal_api", "version", "architecture")}
                                        for p in threadpool_info()], key=lambda p: json.dumps(p, sort_keys=True)),
                   "native_thread_policy": 1}
    return {"schema": "TANGO-provenance-2", "legacy_implementation_sha256": implementation["sha256"],
            "global_source": {"sha256": digest(global_sources), "sources": global_sources},
            "experiment_computation": {"policy": "conservative-transitive-import-closure-v1",
                "sha256": digest({"sources": sources, "packages": packages}), "sources": sources,
                "packages": packages},
            "configuration_sha256": digest(config),
            "numerical_environment": {"sha256": digest(environment), **environment},
            "dataset_identity": "per-record dataset checksum or manifest datasets/dataset_hashes",
            "artifact_integrity": "per-record output_hashes and manifest artifact_hashes"}


def validate_layered(manifest, experiment, config, root=ROOT):
    """Validate additive identities for resuming a current-source run.

    Compare ``manifest`` provenance with identities for ``experiment``,
    ``config`` and source ``root``; return None or raise ValueError. A legacy
    manifest without additive provenance retains its separate legacy guard.
    Historical review must use verify_source/review_run rather than this check,
    since the historical producer may differ from the reader's current source.
    """
    recorded = manifest.get("provenance")
    if recorded is None:
        return  # Legacy manifests retain their existing strict identity guards.
    expected = layered_identity(experiment, config, manifest["implementation"], root)
    for key in ("schema", "legacy_implementation_sha256", "global_source", "experiment_computation", "configuration_sha256"):
        if recorded.get(key) != expected[key]:
            raise ValueError(f"Layered provenance mismatch: {key}")
    env = recorded["numerical_environment"]
    if env["sha256"] != digest({k: v for k, v in env.items() if k != "sha256"}):
        raise ValueError("Numerical environment identity checksum mismatch")
    if env["sha256"] != expected["numerical_environment"]["sha256"]:
        raise ValueError("Numerical environment changed; preserve this run and start a new output")


def discover_historical_source(repository, implementation):
    """Find and verify a producer snapshot without downloading or executing it.

    Search recognized snapshot directories below ``repository`` using the legacy
    ``implementation`` sha256; return its Path or None. A present but mismatched
    snapshot raises ValueError. Presence alone never establishes source trust:
    all legacy inventory bytes are checked, then review_run checks the manifest.
    """
    repository = Path(repository)
    for kind in ("frozen_reproduction", "source_snapshots", "historical_sources"):
        candidate = repository / "results" / kind / implementation["sha256"]
        if candidate.is_dir():
            verify_source(implementation, candidate)
            return candidate
    return None


def review_run(output, source_root, repository=ROOT):
    """Strictly review a historical artifact bundle without fitting any model.

    ``output`` locates the bundle, ``source_root`` its exact historical producer,
    and ``repository`` the trust registry and raw dataset root. Return validation
    metadata only after manifest trust, producer bytes, configuration identities,
    datasets and artifacts pass; otherwise raise. Generic families require raw
    record/prediction membership in the manifest inventory. Legacy EXP06 instead
    binds canonical record contents through the manifest-hashed all_runs.csv
    checksum column, then binds predictions through those verified records.
    Intrinsic record checksums alone are never accepted. No files are changed.
    """
    output, repository = Path(output).resolve(), Path(repository).resolve()
    manifest_hash = file_digest(output / "manifest.json")
    registry = json.loads((repository / "references/historical_runs.json").read_text(encoding="utf-8"))
    anchor = registry["runs"].get(manifest_hash)
    return _review_anchored_run(output, source_root, repository, anchor)


def validate_historical_candidate(output, source_root, repository=ROOT, *, proposed_anchor):
    """Check an explicitly proposed anchor without granting historical trust.

    Arguments locate the same bundle/source/repository as review_run, while
    ``proposed_anchor`` must include manifest_sha256 and the ordinary registry
    entry fields. Run the identical structural, source, data and artifact
    checks, but return valid=False, candidate_checks_passed=True and an explicit
    approval requirement. This read-only preparation API never edits or supplies
    an override registry to review_run. Passing checks does not prove execution
    history or authorize notebook result display under the official trust policy.
    """
    output, repository = Path(output).resolve(), Path(repository).resolve()
    if proposed_anchor.get("manifest_sha256") != file_digest(output / "manifest.json"):
        raise ValueError("Proposed anchor manifest SHA256 mismatch")
    checked = _review_anchored_run(output, source_root, repository, proposed_anchor)
    return {**checked, "valid": False, "mode": "historical_candidate_validation",
            "candidate_checks_passed": True, "approval_required": True,
            "trust_status": "PROPOSED_NOT_APPROVED"}


def _artifact_digest(output, relative):
    """Hash a confined artifact, raising ValueError if its file is missing."""
    path = artifact_path(output, relative)
    if not path.is_file():
        raise ValueError(f"Missing historical artifact: {relative}")
    return file_digest(path)


def _review_anchored_run(output, source_root, repository, anchor):
    """Apply the common strict checks after a caller supplies its trust policy."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    manifest_hash = file_digest(output / "manifest.json")
    if not anchor or anchor["implementation_sha256"] != manifest["implementation"]["sha256"]:
        raise ValueError("Historical manifest lacks a matching Git-versioned trust anchor")
    # EXP05's original manifest names its family in schema_version, whereas
    # reproduction/EXP06 manifests use experiment. Recognize only that exact
    # historical schema, without treating a missing/unknown name as a match.
    family = manifest.get("experiment")
    if family is None and manifest.get("schema_version") == "EXP05-1":
        family = "EXP05"
    if anchor.get("experiment") and anchor["experiment"] != family:
        raise ValueError("Historical manifest experiment differs from its trust anchor")
    producer = verify_source(manifest["implementation"], source_root)
    inventory = manifest.get("artifact_hashes", {})
    if not inventory:
        raise ValueError("Missing finalized artifact hash inventory; historical review refused")
    normalized = {relative_posix(k): v for k, v in inventory.items()}
    if len(normalized) != len(inventory):
        raise ValueError("Duplicate normalized artifact inventory path")
    for relative, checksum in normalized.items():
        if _artifact_digest(output, relative) != checksum:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    if "config_hash" in manifest and digest(manifest["config"]) != manifest["config_hash"]:
        raise ValueError("Historical configuration hash mismatch")
    if manifest.get("experiment") == "EXP06":
        details = _review_exp06(output, manifest, normalized)
        return {"valid": True, "mode": "historical_review", **producer,
                "current_source_fingerprint": source_identity(repository, manifest["implementation"]["numerical_packages"], exp06=True)["sha256"],
                "historical_manifest_sha256": manifest_hash,
                "producer_git_revision": anchor.get("source_revision"),
                "checked_artifacts": len(normalized), **details, "errors": []}
    records = []
    ids = manifest.get("active_configuration_ids", [p["config_id"] for p in manifest.get("plan", [])])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate historical configuration ID")
    expected_files = {relative_posix(f"configurations/{cid}.json") for cid in ids}
    actual_files = {p.relative_to(output).as_posix() for p in (output / "configurations").glob("*.json")}
    if expected_files != actual_files:
        raise ValueError("Missing or unexpected historical configuration files")
    # Large raw datasets recur across hundreds of records. Cache observed bytes
    # only within this read-only review invocation, and compare every expected
    # checksum separately. Never retain a cross-call cache that can hide edits.
    checked_dataset_assets = {}
    for cid in ids:
        path = artifact_path(output, f"configurations/{cid}.json")
        if normalized.get(f"configurations/{cid}.json") != file_digest(path):
            raise ValueError(f"Unhashed/changed configuration: {cid}")
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["config_id"] != cid:
            raise ValueError("Configuration identifier mismatch")
        if manifest.get("experiment") in ("EXP01", "EXP02", "EXP03", "EXP04"):
            comp = {"dataset": row["dataset"], "dataset_checksum": row["dataset_checksum"],
                    "preprocessing": row["dataset_metadata"].get("preprocessing"), "algorithm": row["algorithm"],
                    "variant": row["variant"], "parameters": row["parameters"], "seed": manifest["seed"],
                    "implementation": manifest["implementation"]["sha256"], "native_thread_limit": 1}
            expected = digest({"experiment": manifest["experiment"], "scope": manifest["execution_mode"],
                "stage": manifest["stage"], "computation": comp,
                "execution_settings": manifest.get("execution_settings", {"max_memory_gb": 2.0})})
            if expected != cid or digest(comp) != row["computation_id"] or row["seed"] != manifest["seed"]:
                raise ValueError("Configuration computation identity mismatch")
        if row.get("record_checksum") and row["record_checksum"] != digest({k: v for k, v in row.items() if k != "record_checksum"}):
            raise ValueError("Checkpoint record checksum mismatch")
        for relative, checksum in row.get("output_hashes", {}).items():
            # The complete manifest inventory was already hashed above.
            if normalized.get(relative_posix(relative)) != checksum:
                raise ValueError("Raw prediction/diagnostic hash mismatch")
        metadata = row.get("dataset_metadata", {})
        if metadata.get("file_path"):
            asset = dataset_path(repository, metadata["file_path"])
            key = asset.resolve()
            if key not in checked_dataset_assets:
                checked_dataset_assets[key] = file_digest(asset)
            if checked_dataset_assets[key] != metadata.get("file_sha256", metadata.get("sha256")):
                raise ValueError("Historical dataset asset mismatch")
        records.append(row)
    for relative, checksum in manifest.get("dataset_hashes", {}).items():
        if file_digest(artifact_path(output, relative)) != checksum:
            raise ValueError("Dataset artifact hash mismatch")
    return {"valid": True, "mode": "historical_review", **producer,
            "current_source_fingerprint": source_identity(repository, manifest["implementation"]["numerical_packages"],
                exp06="src/exp06/datasets.py" in manifest["implementation"]["sources"])["sha256"],
            "historical_manifest_sha256": manifest_hash, "producer_git_revision": anchor.get("source_revision"),
            "checked_configurations": len(records), "checked_artifacts": len(inventory),
            "checked_dataset_assets": len(checked_dataset_assets),
            "status_counts": dict(Counter(row.get("status", "unknown") for row in records)), "errors": []}


def _exp06_record_bindings(output, inventory):
    """Read canonical record hashes from the independently manifest-bound CSV.

    Legacy EXP06 excludes records and predictions from artifact_hashes, but its
    all_runs.csv contains each canonical record_checksum. Only a CSV whose
    bytes were checked against the trusted manifest may supply this binding.
    Missing/duplicate IDs or checksums fail closed; a record's own checksum is
    never used as its independent expected value.
    """
    if "all_runs.csv" not in inventory:
        raise ValueError("EXP06 trust gap: manifest does not bind all_runs.csv record checksums")
    with artifact_path(output, "all_runs.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"config_id", "record_checksum", "status"}.issubset(reader.fieldnames or []):
            raise ValueError("EXP06 trust gap: anchored all_runs.csv lacks canonical record checksums")
        rows = list(reader)
    bindings = {}
    for row in rows:
        cid, checksum = row["config_id"], row["record_checksum"]
        if cid in bindings:
            raise ValueError("Duplicate configuration ID in anchored EXP06 all_runs.csv")
        if not _is_sha256(cid) or not _is_sha256(checksum):
            raise ValueError("Invalid EXP06 record identity/checksum in anchored all_runs.csv")
        bindings[cid] = row
    return bindings


def _is_sha256(value):
    """Return whether `value` is a lowercase 64-digit hexadecimal SHA-256 string."""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _review_exp06(output, manifest, inventory):
    """Verify the legacy EXP06 family via its manifest-CSV-record trust chain."""
    import numpy as np
    from src.exp06.evaluation import external_metrics

    bindings = _exp06_record_bindings(output, inventory)
    plan = manifest.get("plan", [])
    ids = [entry.get("config_id") for entry in plan]
    if not ids or len(ids) != len(set(ids)) or any(not _is_sha256(cid) for cid in ids):
        raise ValueError("Missing/duplicate/invalid EXP06 configuration IDs in plan")
    if manifest.get("active_configuration_ids") != ids or set(bindings) != set(ids):
        raise ValueError("EXP06 expected configuration set differs from plan/anchored all_runs.csv")
    actual = {path.name for path in artifact_path(output, "configurations").glob("*.json")}
    if actual != {cid + ".json" for cid in ids}:
        raise ValueError("Missing or unexpected EXP06 configuration record files")

    datasets = {}
    for name, metadata in manifest.get("datasets", {}).items():
        relative = f"datasets/{name}.npz"
        if relative not in manifest.get("dataset_hashes", {}):
            raise ValueError("EXP06 dataset lacks independent manifest hash")
        if _artifact_digest(output, relative) != manifest["dataset_hashes"][relative]:
            raise ValueError(f"Dataset artifact hash mismatch: {relative}")
        with np.load(artifact_path(output, relative), allow_pickle=False) as saved:
            required = {"X", "X_scaled", "y", "sample_ids"}
            if not required.issubset(saved.files):
                raise ValueError("EXP06 dataset arrays are incomplete")
            X, y, sample_ids = saved["X"], saved["y"], saved["sample_ids"]
            if (X.shape != (metadata["n_samples"], metadata["n_features"])
                    or y.shape != (len(X),) or sample_ids.shape != y.shape
                    or saved["X_scaled"].shape != X.shape):
                raise ValueError("EXP06 dataset dimensions disagree with manifest")
            identity = digest({"shape": list(X.shape),
                "features_float64_sha256": hashlib.sha256(np.ascontiguousarray(X, dtype="<f8").tobytes()).hexdigest(),
                "labels_int64_sha256": hashlib.sha256(np.ascontiguousarray(y, dtype="<i8").tobytes()).hexdigest()})
            if identity != metadata.get("fingerprint"):
                raise ValueError("EXP06 dataset identity mismatch")
            datasets[name] = (y, sample_ids)
    if not datasets or set(datasets) != {entry["dataset"] for entry in plan}:
        raise ValueError("EXP06 plan/dataset inventory mismatch")

    records, prediction_paths, counts = {}, set(), Counter()
    for order, entry in enumerate(plan):
        cid = entry["config_id"]
        payload = {k: v for k, v in entry.items() if k != "config_id" and
                   not (entry.get("stage") == "repeat" and k == "order")}
        if digest(payload) != cid or entry.get("order") != order:
            raise ValueError("EXP06 configuration plan identity/order mismatch")
        dataset = entry["dataset"]
        metadata = manifest["datasets"][dataset]
        if (entry.get("experiment") != "EXP06"
                or entry.get("source_version") != manifest["implementation"]["sha256"]
                or entry.get("config_hash") != manifest["config_hash"]
                or entry.get("dataset_fingerprint") != metadata["fingerprint"]
                or entry.get("target_n_clusters") != metadata["n_clusters"]
                or entry.get("preprocessing") != manifest["config"]["preprocessing"]
                or entry.get("stage") not in {"search", "repeat"}):
            raise ValueError("EXP06 configuration plan source/config/dataset identity mismatch")
        if entry["stage"] == "search" and entry.get("seed") != manifest["config"]["selection_seed"]:
            raise ValueError("EXP06 search seed differs from frozen configuration")
        if entry["stage"] == "repeat" and entry.get("seed") not in manifest["config"]["repeat_seeds"]:
            raise ValueError("EXP06 repeat seed differs from frozen configuration")
        row = json.loads(artifact_path(output, f"configurations/{cid}.json").read_text(encoding="utf-8"))
        checksum = digest({k: v for k, v in row.items() if k != "record_checksum"})
        if row.get("record_checksum") != checksum:
            raise ValueError(f"EXP06 canonical record checksum mismatch: {cid}")
        if bindings[cid]["record_checksum"] != checksum:
            raise ValueError(f"EXP06 record differs from independently anchored CSV checksum: {cid}")
        if any(row.get(k) != value for k, value in entry.items()):
            raise ValueError("EXP06 record differs from trusted configuration plan")
        status = row.get("status")
        if status not in {"completed", "invalid", "failed", "unavailable"} or status != bindings[cid]["status"]:
            raise ValueError("EXP06 record status disagrees with anchored table")
        counts[status] += 1
        outputs, metrics = row.get("output_hashes", {}), row.get("metrics", {})
        if status != "completed":
            if outputs or metrics:
                raise ValueError("Unsuccessful EXP06 configuration carries prediction/metric outputs")
        else:
            relative = f"predictions/{cid}.npz"
            if set(outputs) != {relative}:
                raise ValueError("Completed EXP06 configuration lacks its unique prediction")
            if _artifact_digest(output, relative) != outputs[relative]:
                raise ValueError(f"EXP06 prediction hash mismatch: {cid}")
            prediction_paths.add(cid + ".npz")
            y, sample_ids = datasets[dataset]
            with np.load(artifact_path(output, relative), allow_pickle=False) as saved:
                if not {"labels", "sample_ids"}.issubset(saved.files):
                    raise ValueError("EXP06 prediction arrays are incomplete")
                labels = saved["labels"]
                if labels.shape != y.shape or labels.dtype.kind not in "iu" or not np.array_equal(saved["sample_ids"], sample_ids):
                    raise ValueError("EXP06 prediction/sample identity mismatch")
                observed = external_metrics(y, labels)
                if set(metrics) != set(observed) or any(
                        not isinstance(metrics[key], (float, int)) or not math.isfinite(metrics[key])
                        or not math.isclose(metrics[key], value, rel_tol=0, abs_tol=1e-12)
                        for key, value in observed.items()):
                    raise ValueError("EXP06 saved metrics disagree with prediction")
                internal = row.get("internal", {})
                coverage = float(np.mean(labels != -1))
                clusters = int(len(np.unique(labels[labels != -1])))
                if (not math.isclose(internal.get("coverage", -1), coverage, abs_tol=1e-12)
                        or not math.isclose(internal.get("noise_ratio", -1), 1-coverage, abs_tol=1e-12)
                        or row.get("n_predicted_clusters") != clusters
                        or internal.get("n_nonnoise_clusters") != clusters):
                    raise ValueError("EXP06 internal accounting disagrees with prediction")
        records[cid] = row
    if {p.name for p in artifact_path(output, "predictions").glob("*.npz")} != prediction_paths:
        raise ValueError("Missing or unexpected EXP06 prediction files")
    if not manifest.get("selections_hash") or _artifact_digest(output, "selections.json") != manifest["selections_hash"]:
        raise ValueError("EXP06 locked selection hash mismatch")
    selections = json.loads(artifact_path(output, "selections.json").read_text(encoding="utf-8"))
    for protocol in ("A", "B"):
        for group, cid in selections.get(protocol, {}).items():
            if cid is None:
                continue
            selected = records.get(cid)
            if not selected or selected["status"] != "completed" or group != selected["dataset"] + "/" + selected["algorithm"]:
                raise ValueError("EXP06 selection does not identify a completed group member")
    for entry in plan:
        if entry["stage"] == "repeat":
            base = records.get(entry.get("selection_config_id"))
            if not base or base["stage"] != "search" or any(entry[k] != base[k] for k in ("dataset", "algorithm", "parameters")):
                raise ValueError("EXP06 repeat configuration differs from its selected search observation")
    return {"family": "EXP06", "checked_configurations": len(records),
            "checked_predictions": len(prediction_paths), "checked_datasets": len(datasets),
            "status_counts": dict(counts),
            "record_integrity": "canonical JSON, independently bound by manifest-hashed all_runs.csv record_checksum",
            "prediction_integrity": "output_hashes inside independently bound canonical records",
            "trust_chain": ["registry manifest SHA256", "manifest artifact_hashes[all_runs.csv]",
                            "CSV config_id + record_checksum", "canonical record output_hashes", "prediction bytes"],
            "retrospective_inventory_used": False,
            "limitations": ["Hash-chain validation does not prove the complete historical execution chronology.",
                            "All external metrics checked; historical internal Silhouettes retained without full recomputation."]}
