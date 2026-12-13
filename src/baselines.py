"""Uniform adapters for paper baselines, with explicit availability records.

KNN-SC uses scikit-learn, as cited by the paper. Specialized baselines are
never substituted with unrelated clustering algorithms.
"""

from importlib.metadata import version

from sklearn.cluster import SpectralClustering


BASELINES = ["LDP-SC", "DCDP-ASC", "LDP-MST", "NDP-Kmeans", "DEMOS", "CPF", "QKSPP", "DPC-DBFN", "USPEC", "KNN-SC"]


class BaselineUnavailable(RuntimeError):
    """A named paper method has no validated executable adapter."""


def baseline_manifest():
    """Report actual availability, provenance and unresolved method details."""
    rows = []
    for name in BASELINES:
        available = name == "KNN-SC"
        reason = "" if available else "No validated official implementation integrated; original TANGO repository publishes data and TANGO only. No surrogate algorithm used."
        if name in {"DCDP-ASC", "DEMOS"}:
            reason += " Paper additionally requires undocumented best-performing manual core-point selection."
        if name == "CPF":
            reason += " Appendix C.1 preset (k,beta) combinations are not listed in the paper; exact preset grid unresolved."
        if name == "USPEC":
            reason += " Exact representative selection, small-n upper bound (Leukemia reported p=70), and k endpoint need validated source."
        rows.append({"algorithm": name, "status": "available" if available else "unavailable", "reason": reason, "source": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html" if available else "paper/TANGO.pdf Appendix C.1 and bibliography", "version": version("scikit-learn") if available else None, "license": "BSD-3-Clause" if available else "not_verified", "implementation_category": "external_library" if available else "unavailable", "parameters": "affinity=nearest_neighbors; n_neighbors=k (sklearn includes self); eigen_solver=arpack; assign_labels=kmeans; n_init=20; random_state=seed" if available else None})
    return rows


def fit_predict(name, X, n_clusters, parameters, seed=42):
    """Fit one paper baseline, returning predicted labels (or availability error).

    KNN-SC ``k`` is passed unchanged to sklearn's documented n_neighbors.
    The library includes the self-neighbor when building its graph; this is
    recorded as an implementation decision because the paper does not specify
    this convention. Invalid k is rejected, never silently clipped.
    """
    if name != "KNN-SC":
        row = next((r for r in baseline_manifest() if r["algorithm"] == name), None)
        raise BaselineUnavailable(row["reason"] if row else f"Unknown paper baseline {name}")
    k = parameters.get("k")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k < len(X):
        raise ValueError(f"KNN-SC requires integer 1 <= k < n; received {k}")
    return SpectralClustering(n_clusters=n_clusters, affinity="nearest_neighbors", n_neighbors=k, eigen_solver="arpack", assign_labels="kmeans", n_init=20, random_state=seed, n_jobs=1).fit_predict(X)
