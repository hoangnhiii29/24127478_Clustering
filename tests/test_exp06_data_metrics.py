"""EXP06 data identity, label boundaries, noise scoring and fixed selection."""

import inspect
from pathlib import Path
import zipfile

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from src.exp06.datasets import (DatasetMismatch, DatasetUnavailable, load_dataset,
                                preprocess)
from src.exp06.evaluation import (external_metrics, internal_metrics,
                                  select_label_free, select_oracle)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "exp06"


def _has_optdigits():
    return all((CACHE / f"optdigits.{split}").is_file() for split in ("tra", "tes"))


def test_wine_identity_features_and_fingerprint():
    data = load_dataset("wine", download=False)
    assert data.X.shape == (178, 13)
    assert data.y.shape == data.sample_ids.shape == (178,)
    assert data.n_clusters == 3
    assert data.metadata["class_distribution"] == {"0": 59, "1": 71, "2": 48}
    assert data.metadata["fingerprint"] == load_dataset("wine").metadata["fingerprint"]
    assert data.metadata["n_nan"] == data.metadata["n_inf"] == 0
    assert len(set(data.sample_ids)) == 178
    assert data.sample_ids[0] == "wine:0"
    assert not data.X.flags.writeable and not data.y.flags.writeable
    scaled = preprocess(data)
    assert scaled.shape == data.X.shape
    assert np.isfinite(scaled).all()
    assert np.min(scaled) >= -1e-12 and np.max(scaled) <= 1 + 1e-12
    assert np.allclose(scaled.min(axis=0), 0)
    assert np.allclose(scaled.max(axis=0), 1)


@pytest.mark.skipif(not _has_optdigits(), reason="Official full UCI Optdigits cache unavailable; no network in unit tests")
def test_full_optdigits_identity_split_ids_and_checksums():
    data = load_dataset("optdigits", cache_dir=CACHE, download=False)
    assert data.X.shape == (5620, 64)
    assert data.y.shape == data.sample_ids.shape == (5620,)
    assert data.n_clusters == 10
    assert data.sample_ids[0] == "tra:0"
    assert data.sample_ids[3822] == "tra:3822"
    assert data.sample_ids[3823] == "tes:0"
    assert data.sample_ids[-1] == "tes:1796"
    assert len(set(data.sample_ids)) == 5620
    assert np.array_equal(np.unique(data.y), np.arange(10))
    assert sum(data.metadata["class_distribution"].values()) == 5620
    assert data.metadata["source_hashes"] == {
        "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
        "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
    }
    assert np.all(data.X >= 0) and np.all(data.X <= 16)
    assert np.array_equal(data.X, data.X.astype(int))
    scaled = preprocess(data)
    assert scaled.shape == (5620, 64)
    assert np.isfinite(scaled).all()
    assert scaled.min() >= -1e-12 and scaled.max() <= 1 + 1e-12
    assert np.all(scaled[:, data.metadata["constant_features"]] == 0)


@pytest.mark.skipif(not _has_optdigits(), reason="Official full UCI cache required for manual-path equivalence")
def test_optdigits_manual_directory_and_zip_are_same_data(tmp_path):
    cached = load_dataset("optdigits", cache_dir=CACHE, download=False)
    manual = load_dataset("optdigits", manual_path=CACHE, download=False)
    archive = tmp_path / "optdigits.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for split in ("tra", "tes"):
            handle.write(CACHE / f"optdigits.{split}", arcname=f"nested/optdigits.{split}")
    zipped = load_dataset("optdigits", manual_path=archive, download=False)
    for other in (manual, zipped):
        assert other.metadata["fingerprint"] == cached.metadata["fingerprint"]
        assert np.array_equal(other.X, cached.X)
        assert np.array_equal(other.y, cached.y)
        assert np.array_equal(other.sample_ids, cached.sample_ids)


def test_missing_optdigits_fails_without_subset_fallback(tmp_path):
    with pytest.raises(DatasetUnavailable, match="Full Optdigits cache is absent"):
        load_dataset("optdigits", cache_dir=tmp_path, download=False)
    with pytest.raises(ValueError, match="Unknown EXP06 dataset"):
        load_dataset("digits")
    with pytest.raises(DatasetUnavailable, match="requires optdigits.tra and optdigits.tes"):
        load_dataset("optdigits", manual_path=tmp_path, download=False)


def test_malformed_optdigits_and_ambiguous_zip_rejected(tmp_path):
    for split in ("tra", "tes"):
        (tmp_path / f"optdigits.{split}").write_text("0,1,2\n", encoding="utf-8")
    with pytest.raises(DatasetMismatch, match="expected 3823 rows"):
        load_dataset("optdigits", cache_dir=tmp_path, download=False)
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("one/optdigits.tra", "0,1,2")
        handle.writestr("two/optdigits.tra", "0,1,2")
    with pytest.raises(DatasetMismatch, match="must contain one optdigits.tra"):
        load_dataset("optdigits", manual_path=archive, download=False)


def test_preprocessing_retains_duplicates_and_constant_columns():
    X = np.array([[1, 5, 9], [1, 5, 9], [3, 5, 4]], dtype=float)
    scaled = preprocess(X)
    assert scaled.shape == X.shape
    assert np.array_equal(scaled[0], scaled[1])
    assert np.array_equal(scaled[:, 1], [0, 0, 0])
    with pytest.raises(ValueError, match="finite two-dimensional"):
        preprocess(np.array([[np.nan, 1]]))


def test_external_metrics_permutation_rectangular_matching_and_negative_ari():
    y = np.array([0, 0, 1, 1, 2, 2])
    perfect = external_metrics(y, [4, 4, 9, 9, 8, 8])
    assert perfect == {"ARI": 1.0, "NMI": 1.0, "ACC": 1.0}
    assert external_metrics(y, [0, 0, 1, 1, 2, 3])["ACC"] == 5 / 6
    negative = external_metrics([0, 0, 1, 1], [0, 1, 0, 1])
    assert negative["ARI"] == -.5


def test_external_noise_is_in_ari_nmi_and_acc_denominator():
    y = np.array([0, 0, 1, 1, 2, 2])
    labels = np.array([7, 7, 8, 8, -1, -1])
    result = external_metrics(y, labels)
    assert result["ARI"] == adjusted_rand_score(y, labels)
    assert result["NMI"] == normalized_mutual_info_score(y, labels, average_method="arithmetic")
    assert result["ACC"] == 4 / 6
    assert external_metrics(y, np.full(6, -1))["ACC"] == 0


def test_internal_metrics_use_fixed_feature_indices_and_no_true_labels():
    X = np.array([[0., 0], [.1, 0], [.2, 0], [4., 0], [4.1, 0], [4.2, 0]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    indices = np.array([0, 2, 3, 5])
    score = internal_metrics(X, labels, indices)
    assert score["Silhouette"] == silhouette_score(X[indices], labels[indices])
    assert score["n_silhouette_samples"] == 4
    assert score["silhouette_estimated"] is True
    assert score["selection_eligible"] is True
    assert "y_true" not in inspect.signature(internal_metrics).parameters
    assert "y_true" not in inspect.signature(select_label_free).parameters
    with pytest.raises(ValueError, match="unique valid integer"):
        internal_metrics(X, labels, np.array([0, 0, 3]))


def test_noise_coverage_and_invalid_silhouette_have_no_fabricated_score():
    X = np.arange(40, dtype=float).reshape(20, 2)
    labels = np.repeat([0, 1], 10)
    labels[-2:] = -1
    boundary = internal_metrics(X, labels, min_coverage=.9)
    assert boundary["selection_eligible"] is True
    assert boundary["coverage"] == .9
    assert boundary["n_nonnoise_clusters"] == 2
    assert boundary["n_silhouette_samples"] == 18
    labels[-3] = -1
    rejected = internal_metrics(X, labels, min_coverage=.9)
    assert rejected["selection_eligible"] is False
    assert "below required" in rejected["selection_ineligible_reason"]
    for invalid in (np.zeros(20, dtype=int), np.arange(20), np.full(20, -1)):
        result = internal_metrics(X, invalid)
        assert result["Silhouette"] is None
        assert result["selection_eligible"] is False


def test_label_free_selection_uses_fixed_ties_and_rejects_external_data():
    rows = [
        {"config_id": "later", "order": 2, "Silhouette": .7, "selection_eligible": True},
        {"config_id": "first", "order": 1, "Silhouette": .7, "selection_eligible": True},
        {"config_id": "invalid", "order": 0, "Silhouette": .9, "selection_eligible": False},
    ]
    assert select_label_free(rows)["config_id"] == "first"
    assert select_label_free(list(reversed(rows)))["config_id"] == "first"
    assert select_label_free([]) is None
    assert select_label_free([{"selection_eligible": True, "Silhouette": np.nan}]) is None
    for key in ("ARI", "NMI", "ACC", "y_true"):
        with pytest.raises(ValueError, match="internal-only"):
            select_label_free([{**rows[0], key: .99}])


def test_oracle_selects_one_whole_candidate_and_same_eligibility():
    rows = [
        {"config_id": "a", "order": 0, "ARI": .8, "NMI": .8, "ACC": .7, "selection_eligible": True},
        {"config_id": "b", "order": 1, "ARI": .8, "NMI": .8, "ACC": .9, "selection_eligible": True},
        {"config_id": "c", "order": 2, "ARI": .7, "NMI": .99, "ACC": .99, "selection_eligible": True},
        {"config_id": "invalid", "order": 3, "ARI": 1, "NMI": 1, "ACC": 1, "selection_eligible": False},
    ]
    chosen = select_oracle(rows)
    assert chosen is rows[1]
    assert (chosen["ARI"], chosen["NMI"], chosen["ACC"]) == (.8, .8, .9)
    assert select_oracle([]) is None
