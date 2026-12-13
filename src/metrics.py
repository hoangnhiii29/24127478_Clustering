"""Permutation-invariant external clustering metrics."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix


def _validate_labels(y_true, y_pred):
    """Check nonempty one-dimensional, equally sized discrete label arrays."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.size == 0:
        raise ValueError("Labels must be nonempty one-dimensional arrays")
    if y_true.shape != y_pred.shape:
        raise ValueError("True and predicted labels must have the same length")
    for labels in (y_true, y_pred):
        if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
            raise ValueError("Labels must not contain NaN or infinity")
    return y_true, y_pred


def clustering_accuracy(y_true, y_pred):
    """Compute ACC with optimal one-to-one Hungarian label matching.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
        Ground-truth and predicted discrete labels. Label values need not be
        consecutive or numeric; the numbers of classes and clusters may differ.

    Returns
    -------
    float
        Matched fraction in [0, 1]. Unmatched clusters count as incorrect.

    Raises
    ------
    ValueError
        For empty, nonvector, nonfinite or differently sized labels.
    """
    y_true, y_pred = _validate_labels(y_true, y_pred)
    contingency = contingency_matrix(y_true, y_pred)
    rows, columns = linear_sum_assignment(contingency, maximize=True)
    return float(contingency[rows, columns].sum() / len(y_true))


def evaluate_clustering(y_true, y_pred):
    """Evaluate ARI, arithmetic-mean-normalized NMI and Hungarian ACC.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
        True and predicted labels, used only for external evaluation.

    Returns
    -------
    dict[str, float]
        Raw ARI, NMI, ACC under those keys. ARI may be negative. NMI uses
        average_method='arithmetic', a documented implementation choice.

    Raises
    ------
    ValueError
        If labels are invalid or have different lengths.
    """
    y_true, y_pred = _validate_labels(y_true, y_pred)
    return {
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "NMI": float(normalized_mutual_info_score(
            y_true, y_pred, average_method="arithmetic"
        )),
        "ACC": clustering_accuracy(y_true, y_pred),
    }
