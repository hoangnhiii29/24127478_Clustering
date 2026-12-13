"""Shared datasets, diagnostics and metadata for validation and the notebook."""

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import warnings

import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

from src.dependency import build_dependency_matrix
from src.metrics import evaluate_clustering
from src.model import TANGO


def make_validation_dataset(name, n_samples=300, random_state=42, noise=.05):
    """Generate an explicitly configured smoke dataset, not Figure 4 replication.

    Parameters
    ----------
    name : {'blobs', 'moons', 'circles', 'uneven_density'}
        Dataset family. Circles use factor=0.5, blobs use std=1, and uneven
        density uses three centers with std=[0.25, 0.8, 1.3].
    n_samples : int, default=300
        Number of observations.
    random_state : int, default=42
        Dataset seed.
    noise : float, default=0.05
        Noise for moons and circles; ignored for Gaussian datasets.

    Returns
    -------
    X : ndarray of shape (n_samples, 2)
        Raw observations, before preprocessing.
    y : ndarray of shape (n_samples,)
        Ground truth for external evaluation only.
    n_clusters : int
        Target count, three for Gaussian data and two for manifolds.

    Raises
    ------
    ValueError
        If name is unknown; scikit-learn validates generation parameters.
    """
    if name == "blobs":
        X, y = make_blobs(n_samples=n_samples, centers=3, cluster_std=1.,
                          random_state=random_state)
    elif name == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    elif name == "circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=.5,
                            random_state=random_state)
    elif name == "uneven_density":
        X, y = make_blobs(n_samples=n_samples,
                          centers=[[-4., -2.], [0., 4.], [4., -1.]],
                          cluster_std=[.25, .8, 1.3], random_state=random_state)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return X, y, 3 if name in ("blobs", "uneven_density") else 2


def environment_metadata():
    """Return actual runtime/package versions and interpreter provenance.

    Returns
    -------
    dict
        JSON-serializable environment metadata, timestamp in UTC.
    """
    packages = ["numpy", "scipy", "scikit-learn", "pytest", "pandas", "matplotlib",
                "nbformat", "nbclient", "threadpoolctl"]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "threads": "threadpool_limits(limits=1) during validation fits",
        "colab_tested": False,
        "reference_implementation_verified": False,
    }


def mathematical_invariants(model):
    """Evaluate invariants from fitted intermediates, without expected outputs.

    Parameters
    ----------
    model : TANGO
        Successfully fitted model.

    Returns
    -------
    dict
        Computed booleans and maximum typicality-equation residual.
    """
    A, rho = model.A_, model.rho_
    n, q = model.n_samples_, model.n_modes_
    children = np.flatnonzero(model.leaders_ >= 0)
    kept = np.flatnonzero(model.parents_ >= 0)
    difference = A - A.T
    B = build_dependency_matrix(model.leaders_, model.weights_)
    residual = model.typicality_ - (B.T @ model.typicality_ + rho)
    # Independent Kahn traversal checks acyclicity, instead of assuming it.
    indegrees = np.bincount(model.leaders_[children], minlength=n)
    queue = list(np.flatnonzero(indegrees == 0))
    visited = 0
    while queue:
        point = queue.pop()
        visited += 1
        parent = model.leaders_[point]
        if parent >= 0:
            indegrees[parent] -= 1
            if indegrees[parent] == 0:
                queue.append(int(parent))
    checks = {
        "similarity_symmetric": difference.nnz == 0 or np.max(np.abs(difference.data)) <= 1e-12,
        "similarity_nonnegative": np.all(A.data >= 0),
        "similarity_zero_diagonal": np.all(A.diagonal() == 0),
        "density_in_unit_interval": np.all((rho >= 0) & (rho <= 1)),
        "density_maximum_one": np.isclose(rho.max(), 1),
        "dependency_strict_density": np.all(rho[model.leaders_[children]] > rho[children]),
        "dependency_acyclic": visited == n,
        "typicality_equation": np.allclose(model.typicality_, B.T @ model.typicality_ + rho),
        "kept_edges_strict_typicality": np.all(
            model.typicality_[kept] < model.typicality_[model.parents_[kept]]),
        "roots_are_modes": np.all(np.isin(model.roots_, model.modes_)),
        "roots_consistent_with_parents": np.all(model.roots_[kept] == model.roots_[model.parents_[kept]]),
        "one_mode_per_subcluster": np.array_equal(model.sub_labels_[model.modes_], np.arange(q)),
        "sub_labels_contiguous": np.array_equal(np.unique(model.sub_labels_), np.arange(q)),
        "pbsim_symmetric_nonnegative": np.allclose(model.pbsim_, model.pbsim_.T) and np.all(model.pbsim_ >= 0),
        "pbsim_zero_diagonal": np.all(np.diag(model.pbsim_) == 0),
        "final_labels_complete": model.labels_.shape == (n,),
        "final_label_assignment": np.array_equal(model.labels_, model.mode_labels_[model.sub_labels_]),
        "final_cluster_count": len(np.unique(model.labels_)) == model.n_clusters,
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {"checks": checks, "all_passed": all(checks.values()),
            "typicality_max_residual": float(np.max(np.abs(residual)))}


def run_validation(X, y, k, n_clusters, random_state=42):
    """Fit twice with external MinMax scaling and record metrics/invariants.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Raw observations.
    y : ndarray of shape (n_samples,)
        Labels for evaluation; never passed to the model.
    k, n_clusters, random_state : int
        Fixed algorithm configuration, without tuning.

    Returns
    -------
    dict
        Actual results, both warning lists and permutation-invariant repeat
        comparison. Failures retain error text and status='failed'.
    """
    result = {"n_samples": len(X), "n_features": X.shape[1], "k": k,
              "target_clusters": n_clusters, "random_state": random_state,
              "preprocessing": "MinMaxScaler", "status": "failed"}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            normalized = MinMaxScaler().fit_transform(X)
            with threadpool_limits(limits=1):
                model = TANGO(k=k, n_clusters=n_clusters, random_state=random_state).fit(normalized)
                repeat = TANGO(k=k, n_clusters=n_clusters, random_state=random_state).fit(normalized)
            result.update(evaluate_clustering(y, model.labels_))
            result.update({
                "status": "passed", "n_modes": model.n_modes_,
                "final_clusters": len(np.unique(model.labels_)),
                "runtime_seconds": model.stage_timings_["total"],
                "stage_timings": model.stage_timings_,
                "invariants": mathematical_invariants(model),
                "repeat_ARI": float(adjusted_rand_score(model.labels_, repeat.labels_)),
                "repeat_intermediates_equal": bool(
                    np.array_equal(model.leaders_, repeat.leaders_)
                    and np.allclose(model.typicality_, repeat.typicality_)
                    and np.allclose(model.pbsim_, repeat.pbsim_)),
            })
            if not result["invariants"]["all_passed"] or result["repeat_ARI"] != 1:
                result["status"] = "failed"
                result["error"] = "Mathematical invariants or repeat comparison failed"
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
    result["warnings"] = [f"{item.category.__name__}: {item.message}" for item in captured]
    return result


def save_json(path, value):
    """Write a UTF-8 validation artifact, creating its parent directory.

    Parameters
    ----------
    path : str or Path
        Destination.
    value : JSON-serializable object
        Actual metadata/results.

    Returns
    -------
    None
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
