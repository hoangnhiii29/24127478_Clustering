"""EXP07 data-only access to the independent and official experiment assets.

No algorithm is imported from the reference repository. Controlled comparisons
use the project's existing Min-Max protocol; optional native reproduction uses
the raw float32 convention in the *committed* upstream demo, kept distinct from
the paper's stated normalization. Array fingerprints bind order and dtype.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .datasets import (DATA_ROOT, REAL_DATASETS, REPORTED_K, ROOT, SPECS,
                       DatasetMismatch, DatasetUnavailable, canonical_name,
                       load_dataset)
from .provenance import digest, file_digest


CONTROLLED_PREPROCESSING = (
    "sklearn.preprocessing.MinMaxScaler(feature_range=(0,1)); constant features mapped to 0"
)
NATIVE_PREPROCESSING = "none; raw features cast to float32 as in committed official main.py"
CORE_FILES = ["model.py", "similarity.py", "dependency.py", "typicality.py",
              "path_similarity.py", "utils.py", "metrics.py", "resources.py"]


def array_fingerprint(X, y):
    """Hash finite numeric features, ordered labels, shapes and actual dtypes.

    The canonical bytes are little-endian, C ordered; converting float64 input
    to float32 changes this identity even when the displayed values agree.
    Ground-truth labels remain unchanged and bind sample alignment.
    """
    X, y = np.asarray(X), np.asarray(y)
    if (X.ndim != 2 or y.shape != (len(X),) or X.size == 0
            or X.dtype.kind not in "iuf" or y.dtype.kind not in "iuf"
            or not np.isfinite(X).all() or not np.isfinite(y).all()):
        raise ValueError("Fingerprint requires aligned, nonempty finite numeric X/y")
    pieces = {}
    for name, values in (("X", X), ("y", y)):
        ordered = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
        pieces[name] = {"shape": list(values.shape), "dtype": ordered.dtype.str,
                        "sha256": hashlib.sha256(ordered.tobytes()).hexdigest()}
    return digest(pieces)


def paper_results(root=ROOT):
    """Return the 16 TANGO Table 2 rows in raw metric units, never run results.

    All 48 scores and k values were independently checked against the supplied
    PDF's page 14; shapes come from Table 1, page 8. Figure 5's banknote scores
    are deliberately not substituted for Table 2.
    """
    reference = Path(root) / "references" / "paper_table_2.csv"
    frame = pd.read_csv(reference)
    frame = frame.loc[frame["algorithm"] == "TANGO"].set_index("dataset")
    if len(frame) != 16 or set(frame.index) != set(REAL_DATASETS):
        raise ValueError("Table 2 must contain exactly the 16 distinct TANGO rows")
    rows = []
    for name in REAL_DATASETS:
        item = frame.loc[name]
        k = json.loads(item["parameters_json"])["k"]
        scores = {key: float(item["paper_" + key.lower()]) for key in ("ARI", "NMI", "ACC")}
        if k != REPORTED_K[name] or not all(0 <= v <= 1 for v in scores.values()):
            raise ValueError(f"Invalid Table 2 TANGO configuration/scale for {name}")
        n, d, c = SPECS[name]
        rows.append({"dataset": name, "k": k, "n_samples": n, "n_features": d,
                     "n_clusters": c, **scores, "source": "paper_reference",
                     "reference_location": "Table 2 p.14; shapes Table 1 p.8",
                     "score_units": "raw score; paper displayed percent",
                     "aggregation": "published reported configuration; original seeds unspecified",
                     "reference_file_sha256": file_digest(reference)})
    return pd.DataFrame(rows)


def load_comparison_dataset(name, official_repo, *, source="official",
                            protocol="controlled", project_data_root=None):
    """Return (X, y, metadata) with exact shapes, order and provenance checked.

    ``source`` chooses official text assets or the existing verified project
    loader. No downloads or file writes occur. ``native`` uses upstream raw
    float32; it is a separate official-only protocol, not normalized-paper
    equivalence. Arrays are read-only; callers must copy for mutable APIs.
    """
    name = canonical_name(name)
    if name not in REAL_DATASETS:
        raise ValueError("EXP07 uses only the 16 Table 1 real-world datasets")
    if source not in {"official", "project"} or protocol not in {"controlled", "native"}:
        raise ValueError("source must be official/project and protocol controlled/native")
    if protocol == "native" and source != "official":
        raise ValueError("Native reproduction reads the official asset only")
    if source == "project":
        X, y, metadata = load_dataset(name, data_root=project_data_root)
        metadata = dict(metadata)
        path = Path(project_data_root or DATA_ROOT) / "Real-world" / (name.replace(" (AE)", "(AE)") + ".txt")
    else:
        path = Path(official_repo) / "Datasets" / "Real-world" / (name.replace(" (AE)", "(AE)") + ".txt")
        if not path.is_file():
            raise DatasetUnavailable(f"Missing official data asset: {path}")
        manifest = pd.read_csv(ROOT / "references" / "dataset_manifest.csv").set_index("dataset")
        checksum = file_digest(path)
        if name not in manifest.index or checksum != manifest.loc[name, "file_sha256"]:
            raise DatasetMismatch(f"Official asset differs from the pinned author data: {name}")
        matrix = np.loadtxt(path, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
            raise DatasetMismatch(f"Malformed/nonfinite official asset: {name}")
        raw_X, y = matrix[:, :-1], matrix[:, -1].copy()
        X = (MinMaxScaler().fit_transform(raw_X) if protocol == "controlled"
             else raw_X.astype(np.float32))
        metadata = {"file_sha256": checksum, "source": "official data asset",
                    "asset_revision": str(manifest.loc[name, "version"]),
                    "label_column": "last", "missing_values": "none; non-finite values rejected"}
    X = np.ascontiguousarray(X, dtype=np.float64 if protocol == "controlled" else np.float32)
    y = np.ascontiguousarray(y)
    actual = (len(X), X.shape[1], len(np.unique(y)))
    if actual != SPECS[name]:
        raise DatasetMismatch(f"Table 1 mismatch for {name}: {actual} != {SPECS[name]}")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise DatasetMismatch(f"Nonfinite data for {name}")
    preprocessing = CONTROLLED_PREPROCESSING if protocol == "controlled" else NATIVE_PREPROCESSING
    metadata.update({"dataset": name, "n_samples": actual[0], "n_features": actual[1],
                     "n_clusters": actual[2], "k": REPORTED_K[name], "protocol": protocol,
                     "data_source": source, "file_path": str(path.resolve()),
                     "dtype": X.dtype.str, "preprocessing": preprocessing,
                     "dataset_fingerprint": array_fingerprint(X, y),
                     "sample_order_sha256": array_fingerprint(X, y),
                     "sample_order_policy": "unchanged file row order; identity binds ordered features and labels",
                     "labels_sha256": hashlib.sha256(np.ascontiguousarray(y, dtype="<f8").tobytes()).hexdigest(),
                     "representation_sha256": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
                     "minimum": float(X.min()), "maximum": float(X.max()),
                     "constant_features": int(np.sum(np.ptp(X, axis=0) == 0)),
                     "duplicate_samples": int(len(X) - len(np.unique(X, axis=0))),
                     "shape_verified": True,
                     "representation": ("published author 64-dimensional AE asset; encoder training provenance unpublished"
                                        if "(AE)" in name else "author numeric features")})
    X.setflags(write=False)
    y.setflags(write=False)
    return X, y, metadata


def audit_datasets(names, official_repo, project_data_root=None):
    """Compare both data sources, retaining failures and unavailable datasets.

    Identical filenames never establish equivalence. The table records byte
    identity, normalized array/label identity and order-sensitive fingerprints.
    """
    rows = []
    for name in names:
        name = canonical_name(name)
        row = {"dataset": name, "expected_n_samples": SPECS[name][0],
               "expected_n_features": SPECS[name][1], "expected_n_clusters": SPECS[name][2]}
        loaded = {}
        for source in ("official", "project"):
            try:
                X, y, metadata = load_comparison_dataset(name, official_repo, source=source,
                                                        project_data_root=project_data_root)
                loaded[source] = (X, y, metadata)
                row.update({source + "_" + key: metadata[key] for key in (
                    "file_sha256", "dataset_fingerprint", "dtype", "n_samples", "n_features",
                    "n_clusters", "preprocessing", "duplicate_samples", "constant_features",
                    "minimum", "maximum", "representation")})
                row[source + "_status"] = "available"
            except (OSError, ValueError) as error:
                row.update({source + "_status": "unavailable", source + "_error": str(error)})
        if len(loaded) == 2:
            ox, oy, om = loaded["official"]
            px, py, pm = loaded["project"]
            row.update({"identical_file_bytes": om["file_sha256"] == pm["file_sha256"],
                        "identical_normalized_features": np.array_equal(ox, px),
                        "identical_ordered_labels": np.array_equal(oy, py),
                        "controlled_fingerprint_match": om["dataset_fingerprint"] == pm["dataset_fingerprint"],
                        "protocol_equivalence": "controlled official and project assets match; native has different dtype/preprocessing"})
        rows.append(row)
    return pd.DataFrame(rows)


def audit_previous_results(root=ROOT):
    """Audit EXP02 reported reuse without changing or trusting its outputs.

    Completed predictions are candidates only. Exact core source mismatch
    withholds reuse until reviewed equivalence evidence is supplied; no old
    timing is eligible for direct EXP07 speed comparisons.
    """
    root = Path(root)
    output = root / "results" / "reproduction" / "exp02_reported"
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        return pd.DataFrame([{"dataset": name, "reuse_eligible": False,
                              "reason": "EXP02 reported manifest unavailable"} for name in REAL_DATASETS])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("implementation", {}).get("sources", {})
    different = ["src/" + name for name in CORE_FILES
                 if sources.get("src/" + name) != file_digest(root / "src" / name)]
    records = {}
    for path in (output / "configurations").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("algorithm") == "TANGO":
            records[record["dataset"]] = record
    rows = []
    for name in REAL_DATASETS:
        row = records.get(name, {})
        relative = str(row.get("labels_path", "")).replace("\\", "/")
        predictions = output / relative if relative else None
        present = bool(predictions and predictions.is_file())
        reasons = []
        if different:
            reasons.append("core source differs; reviewed logic-equivalence evidence required")
        if row.get("status") != "completed" or not present:
            reasons.append("complete prediction artifact unavailable")
        if row.get("parameters", {}).get("k") != REPORTED_K[name] or row.get("seed") != 42:
            reasons.append("configuration/seed mismatch")
        # Even byte-identical source must pass the existing anchored historical
        # review and data/metric rescore before an execution runner can reuse it.
        reasons.append("anchored historical validation and normalized-input rescore required before reuse")
        rows.append({"dataset": name, "historical_status": row.get("status", "unavailable"),
                     "historical_seed": row.get("seed"), "historical_k": row.get("parameters", {}).get("k"),
                     "prediction_available": present, "prediction_path": str(predictions) if present else "",
                     "historical_representation_sha256": row.get("dataset_metadata", {}).get("representation_sha256"),
                     "historical_implementation": manifest.get("implementation", {}).get("sha256"),
                     "core_source_byte_equivalent": not different, "changed_core_files": ";".join(different),
                     "reuse_eligible": False, "runtime_reuse_eligible": False, "reason": "; ".join(reasons)})
    return pd.DataFrame(rows)
