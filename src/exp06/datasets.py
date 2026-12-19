"""Validated full Wine and UCI Optdigits data, without label-derived features.

Optdigits concatenates the original 3,823 training and 1,797 testing rows for
transductive clustering. Original split and zero-based row remain in sample IDs;
neither is supplied as a feature. No sample or constant feature is removed.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import urllib.error
import urllib.request
import zipfile

import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import MinMaxScaler

from src.experiment_store import digest_file, save_json, stable_digest


ROOT = Path(__file__).resolve().parents[2]
OPTDIGITS_URL = (
    "https://archive.ics.uci.edu/static/public/80/"
    "optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits.zip"
)
_OPTDIGITS_SPLIT_SHA256 = {
    "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
}
SOURCE_URLS = {
    "wine": "https://archive.ics.uci.edu/dataset/109/wine",
    "optdigits": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
}
_OPT_COUNTS = {
    "tra": [376, 389, 380, 389, 387, 376, 377, 387, 380, 382],
    "tes": [178, 182, 177, 183, 181, 182, 181, 179, 174, 180],
}


class DatasetUnavailable(RuntimeError):
    """The complete specified external dataset cannot be obtained."""


class DatasetMismatch(ValueError):
    """A supplied or cached asset violates the specified dataset schema."""


@dataclass(frozen=True)
class DatasetData:
    """Full raw feature matrix, separate labels, stable IDs and provenance."""

    X: np.ndarray
    y: np.ndarray
    sample_ids: np.ndarray
    metadata: dict
    n_clusters: int


def _fingerprint(X, y):
    """Hash dimensions and canonical raw numeric arrays, independent of paths."""
    return stable_digest({
        "shape": list(X.shape),
        "features_float64_sha256": hashlib.sha256(
            np.ascontiguousarray(X, dtype="<f8").tobytes()).hexdigest(),
        "labels_int64_sha256": hashlib.sha256(
            np.ascontiguousarray(y, dtype="<i8").tobytes()).hexdigest(),
    })


def _finish(name, X, y, ids, source_hashes, source_details, feature_names):
    """Validate the full ``name`` dataset and construct its DatasetData record.

    ``X`` and ``y`` are the original features and labels, ``ids`` identify rows,
    and ``feature_names`` label columns. Include ``source_hashes`` and
    ``source_details`` in the returned metadata. Arrays are read-only and
    retain the original feature values and row order.
    """
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)
    expected_shape = (178, 13) if name == "wine" else (5620, 64)
    if X.shape != expected_shape or y.shape != (expected_shape[0],):
        raise DatasetMismatch(f"{name}: expected X{expected_shape} and matching y; got {X.shape}, {y.shape}")
    if not np.isfinite(X).all():
        raise DatasetMismatch(f"{name}: features contain missing, NaN or infinite values")
    classes, counts = np.unique(y, return_counts=True)
    expected_counts = [59, 71, 48] if name == "wine" else np.add(_OPT_COUNTS["tra"], _OPT_COUNTS["tes"]).tolist()
    n_clusters = 3 if name == "wine" else 10
    if not np.array_equal(classes, np.arange(n_clusters)) or counts.tolist() != expected_counts:
        raise DatasetMismatch(f"{name}: unexpected label values/distribution: {dict(zip(classes.tolist(), counts.tolist()))}")
    if name == "optdigits" and (np.any(X < 0) or np.any(X > 16) or np.any(X != np.floor(X))):
        raise DatasetMismatch("Optdigits features must be integer values in [0,16]")
    metadata = {
        "dataset": name, "n_samples": len(X), "n_features": X.shape[1],
        "n_clusters": n_clusters, "class_distribution": {str(c): int(n) for c, n in zip(classes, counts)},
        "n_missing": 0, "n_nan": 0, "n_inf": 0, "dtype": str(X.dtype),
        "duplicate_samples": int(len(X) - len(np.unique(X, axis=0))),
        "constant_features": np.flatnonzero(np.ptp(X, axis=0) == 0).tolist(),
        "feature_min": np.min(X, axis=0).tolist(), "feature_max": np.max(X, axis=0).tolist(),
        "feature_names": list(feature_names), "fingerprint": _fingerprint(X, y),
        "source_hashes": source_hashes, "source_details": source_details,
        "source_url": SOURCE_URLS[name], "representation": "original numerical features",
        "preprocessing": "MinMaxScaler(feature_range=(0,1)), fit on all X; all features retained",
        "sample_id_policy": "zero-based original split:row" if name == "optdigits" else "wine:zero-based-row",
        "duplicates_policy": "retained; constant columns retained; no imputation or resampling",
        "distance_ties": "not perturbed; existing deterministic core tie policy retained",
    }
    X.setflags(write=False)
    y.setflags(write=False)
    ids = np.asarray(ids, dtype=str)
    ids.setflags(write=False)
    return DatasetData(X, y, ids, metadata, n_clusters)


def _parse_optdigits(raw_by_split):
    """Validate each source split before concatenation, preventing subset reuse."""
    parts, labels, ids = [], [], []
    for split, rows in (("tra", 3823), ("tes", 1797)):
        try:
            matrix = np.loadtxt(io.BytesIO(raw_by_split[split]), delimiter=",")
        except (ValueError, TypeError) as error:
            raise DatasetMismatch(f"Cannot parse optdigits.{split}: {error}") from error
        if matrix.shape != (rows, 65) or not np.isfinite(matrix).all():
            raise DatasetMismatch(f"optdigits.{split}: expected {rows} rows x 65 finite values; observed {matrix.shape}")
        X, raw_y = matrix[:, :64], matrix[:, 64]
        if np.any(raw_y != np.floor(raw_y)):
            raise DatasetMismatch(f"optdigits.{split}: class labels must be integers 0–9")
        y = raw_y.astype(np.int64)
        classes, counts = np.unique(y, return_counts=True)
        if not np.array_equal(classes, np.arange(10)) or counts.tolist() != _OPT_COUNTS[split]:
            raise DatasetMismatch(f"optdigits.{split}: unexpected class distribution")
        parts.append(X)
        labels.append(y)
        ids.extend(f"{split}:{row}" for row in range(rows))
    return np.vstack(parts), np.concatenate(labels), ids


def _read_archive(content):
    """Read Optdigits ZIP bytes from ``content`` and return the tra/tes file bytes.

    Require exactly one member for each split, without extracting to disk.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            raw = {}
            for split in ("tra", "tes"):
                names = [name for name in archive.namelist() if Path(name).name == f"optdigits.{split}"]
                if len(names) != 1:
                    raise DatasetMismatch(f"Archive must contain one optdigits.{split}, found {len(names)}")
                raw[split] = archive.read(names[0])
            return raw
    except zipfile.BadZipFile as error:
        raise DatasetMismatch("Optdigits source is not a valid ZIP archive") from error


def _optdigits_hashes(raw):
    """Return the SHA-256 of each Optdigits split payload."""
    return {f"optdigits.{split}": hashlib.sha256(content).hexdigest()
            for split, content in raw.items()}


def _verify_optdigits_source(hashes):
    """Reject automatically managed split bytes that differ from the UCI source."""
    for filename, expected in _OPTDIGITS_SPLIT_SHA256.items():
        if hashes.get(filename) != expected:
            raise DatasetMismatch(f"{filename} SHA256 differs from the verified UCI source")


def load_dataset(name, cache_dir=None, manual_path=None, download=True):
    """Load raw Wine or full Optdigits, validating schema and source provenance.

    ``cache_dir`` may be a persistent Google Drive directory. ``manual_path``
    accepts a directory containing both Optdigits files, or the official ZIP.
    Automatic downloads and caches must match the two verified UCI split hashes.
    Raises DatasetUnavailable for missing/download failures and DatasetMismatch
    for malformed assets. Wine uses sklearn's bundled UCI Wine representation.
    """
    name = str(name).lower()
    if name not in SOURCE_URLS:
        raise ValueError(f"Unknown EXP06 dataset: {name!r}; expected wine or optdigits")
    if name == "wine":
        if manual_path is not None:
            raise ValueError("Wine uses sklearn's bundled UCI Wine; manual_path is for Optdigits only")
        bunch = load_wine()
        import sklearn.datasets
        asset = Path(sklearn.datasets.__file__).parent / "data" / "wine_data.csv"
        hashes = {"sklearn/data/wine_data.csv": digest_file(asset)} if asset.is_file() else {}
        return _finish(name, bunch.data, bunch.target, [f"wine:{i}" for i in range(178)],
                       hashes, {"loader": "sklearn.datasets.load_wine", "version": "UCI Wine recognition; bundled 178-row dataset"}, bunch.feature_names)
    folder = Path(cache_dir or ROOT / "data" / "exp06").expanduser()
    if manual_path is not None:
        manual = Path(manual_path).expanduser()
        if manual.is_dir():
            try:
                raw = {split: (manual / f"optdigits.{split}").read_bytes() for split in ("tra", "tes")}
            except OSError as error:
                raise DatasetUnavailable(f"Manual Optdigits directory requires optdigits.tra and optdigits.tes: {error}") from error
            details = {"loader": "manual directory", "files": ["optdigits.tra", "optdigits.tes"]}
        elif manual.is_file():
            raw = _read_archive(manual.read_bytes())
            details = {"loader": "manual ZIP", "archive_sha256": digest_file(manual)}
        else:
            raise DatasetUnavailable(f"Manual Optdigits path does not exist: {manual}")
        source_hashes = _optdigits_hashes(raw)
        X, y, ids = _parse_optdigits(raw)
    elif all((folder / f"optdigits.{split}").is_file() for split in ("tra", "tes")):
        raw = {split: (folder / f"optdigits.{split}").read_bytes() for split in ("tra", "tes")}
        source_hashes = _optdigits_hashes(raw)
        details = {"loader": "local cache", "download_url": OPTDIGITS_URL}
        cache_manifest = folder / "optdigits_source.json"
        if cache_manifest.is_file():
            import json
            saved = json.loads(cache_manifest.read_text(encoding="utf-8"))
            for filename, checksum in source_hashes.items():
                if saved["source_hashes"].get(filename) != checksum:
                    raise DatasetMismatch(f"Cached {filename} SHA256 differs from its download manifest")
        X, y, ids = _parse_optdigits(raw)
        _verify_optdigits_source(source_hashes)
    else:
        if not download:
            raise DatasetUnavailable(f"Full Optdigits cache is absent in {folder}; enable download or set manual_path to the official ZIP/directory")
        try:
            request = urllib.request.Request(OPTDIGITS_URL, headers={"User-Agent": "TANGO-EXP06/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                content = response.read()
            raw = _read_archive(content)
        except (OSError, urllib.error.URLError) as error:
            raise DatasetUnavailable(f"Could not download full Optdigits from {OPTDIGITS_URL}: {type(error).__name__}: {error}. Supply manual_path to the official ZIP or directory with both files.") from error
        source_hashes = _optdigits_hashes(raw)
        _verify_optdigits_source(source_hashes)
        X, y, ids = _parse_optdigits(raw)  # Reject malformed data before caching.
        folder.mkdir(parents=True, exist_ok=True)
        import os
        for split, contents in raw.items():
            target = folder / f"optdigits.{split}"
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_bytes(contents)
            os.replace(temporary, target)
        details = {"loader": "official UCI ZIP download", "download_url": OPTDIGITS_URL,
                   "archive_sha256": hashlib.sha256(content).hexdigest()}
        save_json(folder / "optdigits_source.json", {
            **details, "source_hashes": source_hashes})
    return _finish(name, X, y, ids, source_hashes,
                   {**details, "splits": {"tra": 3823, "tes": 1797}}, [f"pixel_{i}" for i in range(64)])


def preprocess(data_or_X):
    """Return full-dimensional Min-Max features, fitting on X without labels."""
    X = data_or_X.X if isinstance(data_or_X, DatasetData) else np.asarray(data_or_X)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Preprocessing requires a finite two-dimensional feature matrix")
    return MinMaxScaler(feature_range=(0, 1)).fit_transform(X)
