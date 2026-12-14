"""Scientific boundaries and corruption handling of the EXP06 orchestration."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import exp06_new_datasets as runner
from src.experiment_store import digest_file, save_json, stable_digest


def test_full_grid_frozen_from_features_without_reading_labels():
    class FeaturesOnly:
        metadata = {"fingerprint": "fixture-data"}
        n_clusters = 3
        @property
        def y(self):
            raise AssertionError("Grid construction may not inspect ground truth")
    config = runner._read(runner.ROOT / "configs/exp06.json")
    X = np.random.default_rng(42).random((178, 13))
    mapping = {n: (FeaturesOnly(), X, np.arange(178)) for n in config["datasets"]}
    plan = runner.build_plan(config, "full", mapping, {"sha256": "fixture-source"})
    assert len(plan) == 434
    for name in mapping:
        for algorithm in ("TANGO", "KNN-SC"):
            assert [r["parameters"]["k"] for r in plan if r["dataset"] == name
                    and r["algorithm"] == algorithm] == list(range(2, 101))
    assert len({r["config_id"] for r in plan}) == 434
    assert plan == runner.build_plan(config, "full", mapping, {"sha256": "fixture-source"})
    changed = copy.deepcopy(config)
    changed["selection_seed"] = 123
    assert plan[0]["config_id"] != runner.build_plan(changed, "full", mapping, {"sha256": "fixture-source"})[0]["config_id"]


def test_B_lock_saved_before_external_evaluation_and_repeats_do_not_reselect(tmp_path, monkeypatch):
    # Synthetic fixture partitions are never written into delivered experiment evidence.
    entries = []
    for order, (identifier, score, labels) in enumerate([
        ("a", .5, [0, 0, 1, 1]), ("b", .7, [0, 1, 0, 1])]):
        entry = dict(config_id=identifier, dataset="wine", algorithm="TANGO",
                     parameters={"k": order + 5}, stage="search", seed=42, order=order)
        entries.append(entry)
        relative = f"predictions/{identifier}.npz"
        runner._npz(tmp_path / relative, labels=np.array(labels), sample_ids=np.arange(4))
        runner._save_record(tmp_path, {**entry, "status": "completed",
            "internal": {"Silhouette": score, "selection_eligible": True},
            "metrics": {}, "output_hashes": {relative: digest_file(tmp_path / relative)}})
    manifest = {"plan": entries, "config": {"repeat_seeds": [42, 123, 2025, 2026, 3407]}}
    def evaluate(y, labels):
        lock = runner._read(tmp_path / "selections.json")
        assert lock["B"]["wine/TANGO"] == "b"
        assert "wine/TANGO" not in lock["A"]
        return {"ARI": float(np.array_equal(y, labels)), "NMI": .5, "ACC": .5}
    monkeypatch.setattr(runner, "external_metrics", evaluate)
    selection = runner._select_and_score(tmp_path, manifest,
        {"wine": (SimpleNamespace(y=np.array([0, 0, 1, 1])), None, None)})
    assert selection["A"]["wine/TANGO"] == "a"
    assert selection["B"]["wine/TANGO"] == "b"
    runner._repeat_plan(manifest, selection)
    repeats = [r for r in manifest["plan"] if r["stage"] == "repeat"]
    assert len(repeats) == 8
    assert all(r["seed"] != 42 for r in repeats)
    assert {r["parameters"]["k"] for r in repeats} == {5, 6}
    before = copy.deepcopy(manifest["plan"])
    runner._repeat_plan(manifest, selection)
    assert manifest["plan"] == before


def test_incomplete_search_does_not_lock_partial_winner(tmp_path):
    manifest = {"plan": [dict(config_id="not-attempted", dataset="wine",
                             algorithm="TANGO", stage="search")]}
    selection = runner._select_and_score(tmp_path, manifest, {})
    assert selection["B"] == selection["A"] == {}
    assert not selection["complete_search"]


def test_mathematical_rejection_is_invalid_and_no_prediction(tmp_path, monkeypatch):
    def reject(*args):
        raise ValueError("Only 2 modes for 3 clusters; aggregation cannot split sub-clusters")
    monkeypatch.setattr(runner, "fit_candidate", reject)
    entry = dict(config_id="invalid-fixture", dataset="wine", algorithm="TANGO",
                 parameters={"k": 100}, seed=42, stage="search", order=0)
    row = runner._execute(entry, SimpleNamespace(n_clusters=3), np.zeros((8, 2)),
                          np.arange(8), tmp_path, "fixture-env", .9)
    assert row["status"] == "invalid"
    assert row["diagnostics"]["n_modes"] == 2
    assert not row["metrics"] and not row["output_hashes"]


def test_checkpoint_and_source_changes_are_rejected(tmp_path, monkeypatch):
    config = runner._read(runner.ROOT / "configs/exp06.json")
    manifest = dict(implementation={"sha256": "source"}, config_hash=stable_digest(config),
                    plan=[dict(config_id="r", stage="search")])
    monkeypatch.setattr(runner, "computation_version", lambda: {"sha256": "source"})
    row = {"config_id": "r", "stage": "search", "status": "invalid", "error_message": "fixture"}
    runner._save_record(tmp_path, row)
    runner._verify(tmp_path, manifest)
    row["error_message"] = "tampered"
    save_json(tmp_path / "configurations/r.json", row)
    with pytest.raises(RuntimeError, match="content hash"):
        runner._verify(tmp_path, manifest)
    manifest["implementation"]["sha256"] = "older-source"
    with pytest.raises(RuntimeError, match="source/package fingerprint"):
        runner._verify(tmp_path, manifest)
