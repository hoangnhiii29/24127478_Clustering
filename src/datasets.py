"""Verified author-provided datasets with unchanged labels and Min-Max features.

Only data assets are read. Every real-world dataset must agree with paper
Table 1; synthetic rows are preserved without coordinate transformations.
"""

from functools import lru_cache
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from .portable_paths import dataset_path


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "official"
REVISION = "8ce4d380293b29853f4e4cbb13679e8e1f6722aa"
REAL_DATASETS = ["wdbc", "heartEW", "segmentation", "semeion", "semeionEW", "ver2", "synthetic-control", "waveform", "CongressEW", "mfeat-zer", "ionosphereEW", "banknote", "isolet1234", "Leukemia", "MNIST (AE)", "Umist (AE)"]
SYNTHETIC_DATASETS = [f"synthetic_{i}" for i in range(1, 5)]
SENSITIVITY_DATASETS = ["wdbc", "CongressEW", "heartEW", "isolet1234", "mfeat-zer", "MNIST (AE)"]
ABLATION_DATASETS = ["heartEW", "segmentation", "semeion", "semeionEW", "waveform", "ionosphereEW", "isolet1234", "Umist (AE)"]
SPECS = dict(zip(REAL_DATASETS, [(569,30,2),(270,13,2),(2100,19,7),(1593,256,10),(1593,256,10),(310,6,3),(600,60,6),(5000,21,3),(435,16,2),(2000,47,10),(351,34,2),(1372,4,2),(6238,617,26),(72,3571,2),(10000,64,10),(575,64,20)]))
REPORTED_K = dict(zip(REAL_DATASETS, [86,35,98,19,21,13,18,50,9,40,15,66,48,10,33,6]))
SYNTHETIC_K = dict(zip(SYNTHETIC_DATASETS, [20,30,70,30]))


class DatasetUnavailable(FileNotFoundError):
    """The exact author asset has not yet been downloaded."""


class DatasetMismatch(ValueError):
    """The data asset differs from recorded provenance or paper dimensions."""


def canonical_name(name):
    """Return the exact displayed dataset name, accepting common AE aliases."""
    aliases = {"MNIST(AE)": "MNIST (AE)", "Umist(AE)": "Umist (AE)"}
    aliases.update({f"DS{i}": f"synthetic_{i}" for i in range(1,5)})
    result = aliases.get(name, name)
    if result not in REAL_DATASETS + SYNTHETIC_DATASETS:
        raise ValueError(f"Unknown paper dataset: {name!r}")
    return result


@lru_cache(maxsize=24)
def _load(name, root):
    """Load and cache the verified author asset ``name`` below ``root``.

    Return read-only features, read-only labels, and provenance metadata as
    ``(X, y, metadata)``. Preserve synthetic coordinates and Min-Max scale
    benchmark features after validating the file hash, shape, and labels.
    """
    folder = Path(root)
    synthetic = name in SYNTHETIC_DATASETS
    relative = f"Synthetic/DS{name.rsplit('_', 1)[-1]}.txt" if synthetic else f"Real-world/{name.replace(' (AE)', '(AE)')}.txt"
    path = folder / relative
    if not path.is_file():
        raise DatasetUnavailable(f"Missing exact asset {relative}; run python -m scripts.prepare_datasets")
    manifest_path = folder / "download_manifest.json"
    if not manifest_path.exists():
        raise DatasetUnavailable("Download provenance missing; run python -m scripts.prepare_datasets")
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = next((r for r in records if r["path"] == relative), None)
    if record is None:
        raise DatasetMismatch(f"No verified download record for {relative}")
    raw_bytes = path.read_bytes()
    checksum = hashlib.sha256(raw_bytes).hexdigest()
    if checksum != record["sha256"]:
        raise DatasetMismatch(f"SHA256 mismatch for {relative}")
    matrix = np.loadtxt(path)
    if matrix.ndim != 2 or matrix.shape[1] < 3 or not np.isfinite(matrix).all():
        raise DatasetMismatch(f"Non-finite or malformed numeric data: {relative}")
    # Author assets are numeric, with ground-truth labels in the last column.
    X, y = matrix[:, :-1], matrix[:, -1].copy()
    labels, counts = np.unique(y, return_counts=True)
    actual = (len(X), X.shape[1], len(labels))
    if not synthetic and actual != SPECS[name]:
        raise DatasetMismatch(f"Table 1 mismatch for {name}: observed {actual}, expected {SPECS[name]}")
    if synthetic and X.shape[1] != 2:
        raise DatasetMismatch(f"Synthetic asset must have 2 features: {name}")
    preprocessing = "none; original coordinates preserved" if synthetic else "sklearn.preprocessing.MinMaxScaler(feature_range=(0,1)); constant features mapped to 0"
    if not synthetic:
        X = MinMaxScaler().fit_transform(X)
    representation = "author-provided 64-dimensional autoencoder embedding" if "(AE)" in name else "author-provided numeric features"
    metadata = {"dataset": name, "n_samples": actual[0], "n_features": actual[1], "n_clusters": actual[2], "shape_verified": True, "sha256": checksum, "file_sha256": checksum, "dataset_checksum": checksum, "source": "SWJTU-ML/TANGO_code data assets only", "download_url": record["url"], "version": record["revision"], "file_path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path), "label_column": "last", "label_distribution": {str(k): int(v) for k,v in zip(labels,counts)}, "preprocessing": preprocessing, "missing_values": "none; non-finite input rejected without imputation", "representation": representation, "provenance_category": "PAPER_EXPLICIT", "layout_category": "IMPLEMENTATION_DECISION; numeric last-column labels validated against Table 1", "noise_policy": "labels unchanged; all distinct labels including -1 included as ground-truth categories in metrics and target count", "target_count_category": "IMPLEMENTATION_DECISION; Figure4 does not state target/noise policy" if synthetic else "PAPER_EXPLICIT; Table1 ground-truth count"}
    metadata["representation_sha256"] = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(y).tobytes()).hexdigest()
    X.setflags(write=False)
    y.setflags(write=False)
    return X, y, metadata


def load_dataset(name, data_root=None):
    """Return ``(X, y, metadata)`` after checksum, shape and label validation.

    Benchmark features receive the paper's Min-Max normalization; synthetic
    coordinates and all labels are unchanged. Returned arrays are read-only,
    preventing accidental cross-algorithm mutation of cached representations.
    """
    name = canonical_name(name)
    X, y, metadata = _load(name, str(Path(data_root or DATA_ROOT).resolve()))
    path = dataset_path(ROOT, metadata["file_path"])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["file_sha256"]:
        _load.cache_clear()
        raise DatasetMismatch(f"Asset changed after verification: {name}")
    return X, y, deepcopy(metadata)


def dataset_manifest():
    """Build provenance records for all 20 assets, retaining unavailable rows."""
    records = []
    for name in SYNTHETIC_DATASETS + REAL_DATASETS:
        try:
            _, _, metadata = load_dataset(name)
            records.append({**metadata, "status": "available"})
        except (DatasetUnavailable, DatasetMismatch) as error:
            records.append({"dataset": name, "status": "unavailable", "reason": str(error)})
    return records
