"""Data integrity and published-protocol checks, without downloading in tests."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.baselines import BaselineUnavailable, baseline_manifest, fit_predict
from src.datasets import DATA_ROOT, REAL_DATASETS, REPORTED_K, SPECS, DatasetMismatch, DatasetUnavailable, load_dataset


@pytest.mark.parametrize("name", REAL_DATASETS)
def test_official_asset_matches_table1_and_minmax(name):
    if not (DATA_ROOT / "download_manifest.json").exists():
        pytest.skip("exact assets not downloaded")
    X, y, metadata = load_dataset(name)
    assert (len(X), X.shape[1], len(np.unique(y))) == SPECS[name]
    assert np.min(X) >= 0 and np.max(X) <= 1 + 1e-12
    assert not X.flags.writeable and not y.flags.writeable
    assert metadata["file_sha256"] == metadata["sha256"]


def test_synthetic_coordinates_and_noise_labels_are_unchanged():
    if not (DATA_ROOT / "download_manifest.json").exists():
        pytest.skip("exact assets not downloaded")
    X, y, metadata = load_dataset("synthetic_3")
    original = np.loadtxt(DATA_ROOT / "Synthetic" / "DS3.txt")
    np.testing.assert_array_equal(X, original[:, :-1])
    np.testing.assert_array_equal(y, original[:, -1])
    assert np.count_nonzero(y == -1) == 47
    assert metadata["n_clusters"] == 8
    assert "IMPLEMENTATION_DECISION" in metadata["target_count_category"]


def test_missing_asset_is_not_replaced(tmp_path):
    with pytest.raises(DatasetUnavailable):
        load_dataset("wdbc", tmp_path)


def test_corrupted_asset_is_rejected_before_reading(tmp_path):
    file = tmp_path / "Real-world" / "wdbc.txt"
    file.parent.mkdir()
    file.write_text("1 2 0\n3 4 1\n", encoding="utf-8")
    (tmp_path / "download_manifest.json").write_text(json.dumps([{"path": "Real-world/wdbc.txt", "sha256": "incorrect"}]), encoding="utf-8")
    with pytest.raises(DatasetMismatch, match="SHA256"):
        load_dataset("wdbc", tmp_path)


def test_cached_dataset_is_revalidated_on_each_load(tmp_path):
    file = tmp_path / "Synthetic" / "DS1.txt"
    file.parent.mkdir()
    payload = b"1 2 0\n3 4 1\n"
    file.write_bytes(payload)
    (tmp_path / "download_manifest.json").write_text(json.dumps([{"path": "Synthetic/DS1.txt", "sha256": hashlib.sha256(payload).hexdigest(), "url": "test fixture", "revision": "fixture"}]), encoding="utf-8")
    load_dataset("synthetic_1", tmp_path)
    file.write_bytes(b"1 3 0\n3 4 1\n")
    with pytest.raises(DatasetMismatch, match="changed after verification"):
        load_dataset("synthetic_1", tmp_path)


def test_references_preserve_all_metrics_na_discrepancies_and_reported_k():
    root = Path(__file__).resolve().parents[1]
    with (root / "references" / "paper_table_2.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 176
    assert sum(not r["paper_ari"] for r in rows) == 2
    assert {(r["dataset"],r["algorithm"]) for r in rows if not r["paper_ari"]} == {("isolet1234","LDP-MST"),("ionosphereEW","NDP-Kmeans")}
    for r in rows:
        if r["algorithm"] == "TANGO":
            assert int(r["reported_parameters"]) == REPORTED_K[r["dataset"]]
    bank = next(r for r in rows if r["dataset"] == "banknote" and r["algorithm"] == "TANGO")
    assert float(bank["paper_ari"]) == 0.9653
    assert next(r for r in rows if r["dataset"] == "wdbc" and r["algorithm"] == "DPC-DBFN")["reported_parameters"] == "198"
    assert next(r for r in rows if r["dataset"] == "ver2" and r["algorithm"] == "KNN-SC")["reported_parameters"] == "190"


def test_unavailable_baselines_are_explicit():
    manifest = baseline_manifest()
    assert len(manifest) == 10
    assert next(r for r in manifest if r["algorithm"] == "KNN-SC")["status"] == "available"
    with pytest.raises(BaselineUnavailable):
        fit_predict("CPF", np.zeros((10,2)), 2, {"k": 2}, 42)
