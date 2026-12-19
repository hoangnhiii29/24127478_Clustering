"""Label-free internal selection and subsequent external evaluation for EXP06."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score
from sklearn.metrics.cluster import contingency_matrix

from src.metrics import evaluate_clustering


def internal_metrics(X, labels, sample_indices=None, min_coverage=0.9):
    """Score a partition without labels, using fixed shared Euclidean samples.

    Noise is -1. Silhouette uses only non-noise rows intersecting the shared
    ``sample_indices``. Candidates need coverage >= min_coverage, at least two
    non-noise clusters and a valid sampled silhouette to enter either protocol.
    No missing score is replaced with zero. Supply the identical indices for
    every algorithm to avoid mixing full and estimated selection scores.
    """
    X, labels = np.asarray(X), np.asarray(labels)
    if X.ndim != 2 or labels.ndim != 1 or len(X) != len(labels) or len(X) == 0:
        raise ValueError("X and labels must have matching nonempty rows")
    if not np.isfinite(X).all():
        raise ValueError("Internal metrics require finite features")
    if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
        raise ValueError("Labels contain nonfinite values")
    if not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage must lie in [0,1]")
    if sample_indices is None:
        indices = np.arange(len(X))
    else:
        indices = np.asarray(sample_indices)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or
                np.any(indices < 0) or np.any(indices >= len(X)) or len(np.unique(indices)) != len(indices)):
            raise ValueError("sample_indices must be unique valid integer row indices")
    mask = labels != -1
    coverage = float(mask.mean())
    n_clusters = len(np.unique(labels[mask]))
    scoring_indices = indices[mask[indices]]
    score_labels = labels[scoring_indices]
    sampled_clusters = len(np.unique(score_labels))
    valid = 2 <= n_clusters < int(mask.sum()) and 2 <= sampled_clusters < len(scoring_indices)
    score, reason = None, None
    if valid:
        score = float(silhouette_score(X[scoring_indices], score_labels, metric="euclidean"))
    else:
        reason = "Silhouette requires 2 <= sampled non-noise clusters < sampled non-noise samples"
    if coverage < min_coverage:
        reason = f"Coverage {coverage:.6f} is below required {min_coverage:.6f}"
    return {
        "Silhouette": score, "coverage": coverage, "noise_ratio": float(1 - coverage),
        "n_nonnoise_clusters": int(n_clusters), "n_predicted_clusters": int(n_clusters),
        "n_silhouette_samples": int(len(scoring_indices)),
        "silhouette_estimated": len(indices) < len(X),
        "selection_eligible": bool(valid and coverage >= min_coverage and score is not None and math.isfinite(score)),
        "selection_ineligible_reason": reason,
    }


def external_metrics(y_true, labels):
    """ARI/NMI on all rows; Hungarian ACC excludes noise from correct matches.

    All samples, including noise, remain in ACC's denominator. Non-noise cluster
    count may differ from true class count; rectangular matching is supported.
    NMI retains the shared implementation's arithmetic normalization.
    """
    y_true, labels = np.asarray(y_true), np.asarray(labels)
    metrics = evaluate_clustering(y_true, labels)
    if np.any(labels == -1):
        mask = labels != -1
        correct = 0
        if np.any(mask):
            table = contingency_matrix(y_true[mask], labels[mask])
            rows, columns = linear_sum_assignment(table, maximize=True)
            correct = table[rows, columns].sum()
        metrics["ACC"] = float(correct / len(y_true))
    return metrics


def _finite(row, key):
    """Return whether the field `key` in `row` contains a finite numeric value."""
    value = row.get(key)
    return isinstance(value, (int, float, np.number)) and math.isfinite(value)


def _order(row):
    """Return the documented order and configuration ID from `row` as a tie-break key."""
    return (row.get("order", row.get("configuration_order", 0)), str(row.get("config_id", "")))


def select_label_free(candidates):
    """Select highest finite Silhouette from eligible internal-only row views.

    The function never accepts y_true or external scores. Explicitly reject
    external fields to catch accidental label leakage at the call boundary.
    Ties follow predefined order then configuration ID. Return None if empty.
    """
    rows = list(candidates)
    forbidden = {"ARI", "NMI", "ACC", "y_true", "y", "labels_true", "ground_truth"}
    if any(forbidden.intersection(row) for row in rows):
        raise ValueError("Protocol B accepts internal-only rows, without labels or external metrics")
    eligible = [row for row in rows if row.get("selection_eligible", False) and _finite(row, "Silhouette")]
    return min(eligible, key=lambda row: (-row["Silhouette"], *_order(row))) if eligible else None


def select_oracle(rows):
    """Select eligible ARI, NMI, ACC lexicographic maximum, then fixed order.

    Use the identical eligibility rule as label-free selection. Metrics in the
    selected row all refer to that single executed candidate partition.
    """
    eligible = [row for row in rows if row.get("selection_eligible", False) and
                all(_finite(row, key) for key in ("ARI", "NMI", "ACC"))]
    return min(eligible, key=lambda row: (-row["ARI"], -row["NMI"], -row["ACC"], *_order(row))) if eligible else None
