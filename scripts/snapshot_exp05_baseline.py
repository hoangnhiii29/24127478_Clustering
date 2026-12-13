"""Capture or compare the pre-EXP05 default estimator on fixed small datasets."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.experiment_store import digest_file, environment_metadata, save_json
from src.metrics import evaluate_clustering
from src.model import TANGO

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/exp05_custom_ablation/baseline"


def capture_or_compare(compare=False):
    """Preserve arrays before refactor; compare all stages and label partitions."""
    DEST.mkdir(parents=True, exist_ok=True)
    datasets = {
        "blobs": make_blobs(n_samples=160, centers=[[-2, 0], [2, 0]],
                            cluster_std=.6, random_state=73),
        "moons": make_moons(n_samples=180, noise=.06, random_state=91),
    }
    report = {"comparison": compare, "datasets": {}}
    for name, (X, y) in datasets.items():
        with threadpool_limits(limits=1):
            model = TANGO(k=12, n_clusters=2, random_state=42).fit(X)
        arrays = {key: getattr(model, key + "_") for key in
                  ("rho", "leaders", "ranks", "weights", "typicality", "parents",
                   "roots", "modes", "sub_labels", "pbsim", "labels")}
        arrays.update(A_data=model.A_.data, A_indices=model.A_.indices,
                      A_indptr=model.A_.indptr, X=X, y=y)
        target = DEST / f"{name}.npz"
        if compare:
            original = np.load(target, allow_pickle=False)
            checks = {key: bool(np.allclose(value, original[key], rtol=1e-12, atol=1e-12))
                      for key, value in arrays.items() if key not in ("labels", "sub_labels")}
            for key in ("labels", "sub_labels"):
                checks[key] = adjusted_rand_score(original[key], arrays[key]) == 1
            if not all(checks.values()):
                raise AssertionError(checks)
        else:
            if target.exists():
                raise FileExistsError(f"Preserve existing snapshot: {target}")
            np.savez_compressed(target, **arrays)
            checks = {}
        report["datasets"][name] = {"k": 12, "K": 2, "seed": 42,
            "metrics": evaluate_clustering(y, model.labels_), "q": model.n_modes_,
            "raw_A_max": float(model.A_.max()), "checks": checks,
            "snapshot_sha256": digest_file(target)}
    report["sources"] = {str(p.relative_to(ROOT)): digest_file(p)
                         for p in sorted((ROOT / "src").glob("*.py"))}
    report["environment"] = environment_metadata()
    save_json(DEST / ("comparison.json" if compare else "before.json"), report)
    print(json.dumps({"comparison": compare, "datasets": report["datasets"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    capture_or_compare(parser.parse_args().compare)
