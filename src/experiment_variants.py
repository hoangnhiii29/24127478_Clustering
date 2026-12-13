"""Paper-derived stages shared by the original ablation and toy experiments."""

from time import perf_counter
from hashlib import sha256

import numpy as np
from scipy.sparse.csgraph import connected_components

from .dependency import build_dependency, compute_density
from .model import TANGO, aggregate_subclusters
from .path_similarity import build_intercluster_edges, kruskal_path_similarity
from .resources import ResourceUnavailable, check_affinity_memory
from .similarity import build_similarity
from .typicality import compute_typicality, find_modes
from .utils import validate_data, validate_integer


def _forest(rho, parents):
    """Assign a strict-density forest to roots without introducing any cuts."""
    roots = np.full(len(rho), -1, dtype=np.intp)
    for point in np.argsort(rho, kind="stable")[::-1]:
        roots[point] = point if parents[point] < 0 else roots[parents[point]]
    modes = np.flatnonzero(parents < 0)
    lookup = np.full(len(rho), -1, dtype=np.intp)
    lookup[modes] = np.arange(len(modes))
    return roots, modes, lookup[roots]


def fit_variant(X, *, k, n_clusters, variant="TANGO", seed=42,
                max_memory_gb=2.0):
    """Execute full TANGO or C.6 components, returning labels and diagnostics.

    TANGO-b is explicitly an approximate protocol: keep every original
    strict-density leader edge and select the forest roots as modes. No
    additional density threshold or target-count cuts are introduced.
    TANGO-c never performs path or spectral aggregation.
    """
    start = perf_counter()
    if variant not in ("TANGO", "TANGO-a", "TANGO-b", "TANGO-c", "TANGO (typicality)"):
        raise ValueError(f"Unknown variant: {variant}")
    X = validate_data(X)
    k = validate_integer(k, "k", minimum=2, maximum=len(X) - 1)
    n_clusters = validate_integer(n_clusters, "n_clusters", maximum=len(X))
    if variant == "TANGO":
        model = TANGO(k=k, n_clusters=n_clusters, random_state=seed,
                      max_memory_gb=max_memory_gb).fit(X)
        return model.labels_, {
            "leaders": model.leaders_, "parents": model.parents_,
            "modes": model.modes_, "sub_labels": model.sub_labels_,
            "rho": model.rho_, "typicality": model.typicality_,
            "stage_timings": model.stage_timings_,
            "n_connected_components": int(connected_components(model.A_, directed=False)[0]),
        }
    timings = {}
    stage = perf_counter()
    A = build_similarity(X, k)
    timings["similarity"] = perf_counter() - stage
    stage = perf_counter()
    rho = compute_density(A, k)
    timings["density"] = perf_counter() - stage
    if variant == "TANGO-a":
        # Singleton vertices: no mode-seeking or dependency construction.
        leaders = parents = np.full(len(X), -1, dtype=np.intp)
        modes = np.arange(len(X), dtype=np.intp)
        sub_labels = modes.copy()
        typicality = np.array([], dtype=float)
    elif variant in ("TANGO-b", "TANGO-c", "TANGO (typicality)"):
        stage = perf_counter()
        leaders, _, weights = build_dependency(A, rho)
        timings["dependency"] = perf_counter() - stage
        stage = perf_counter()
        if variant == "TANGO-b":
            typicality = np.array([], dtype=float)
            parents = leaders.copy()
            _, modes, sub_labels = _forest(rho, parents)
        else:
            typicality = compute_typicality(rho, leaders, weights)
            parents, _, modes, sub_labels = find_modes(rho, leaders, typicality)
        timings["typicality_modes"] = perf_counter() - stage
    else:
        raise ValueError(f"Unknown variant: {variant}")
    if variant in ("TANGO-c", "TANGO (typicality)"):
        labels = sub_labels.copy()
    else:
        check_affinity_memory(len(modes), max_memory_gb)
        stage = perf_counter()
        edges = build_intercluster_edges(A, rho, sub_labels)
        affinity = kruskal_path_similarity(edges, len(modes))
        timings["path_similarity"] = perf_counter() - stage
        stage = perf_counter()
        labels = aggregate_subclusters(affinity, n_clusters, seed)[sub_labels]
        timings["spectral"] = perf_counter() - stage
    timings["total"] = perf_counter() - start
    return labels, {
        "leaders": leaders, "parents": parents, "modes": modes,
        "sub_labels": sub_labels, "rho": rho, "typicality": typicality,
        "stage_timings": timings,
        "n_connected_components": int(connected_components(A, directed=False)[0]),
    }


def _feature_checksum(X):
    """Identify a fixed float64 observation matrix for safe in-process reuse."""
    digest = sha256()
    digest.update(str(X.shape).encode("ascii"))
    digest.update(np.ascontiguousarray(X).tobytes())
    return digest.hexdigest()


def prepare_toy_stage(X, k):
    """Prepare the threshold-independent stage for one exact toy X and k.

    Returns a dictionary containing ``A``, ``rho``, ``leaders``, ``k``, the
    feature checksum and ``preparation_runtime``. No threshold or ground-truth
    labels influence these quantities. Reuse is therefore equivalent to
    recomputing this deterministic stage for every Quick Shift / DPC setting.
    """
    started = perf_counter()
    X = validate_data(X)
    k = validate_integer(k, "k", minimum=2, maximum=len(X) - 1)
    A = build_similarity(X, k)
    rho = compute_density(A, k)
    leaders, _, _ = build_dependency(A, rho)
    return {
        "A": A, "rho": rho, "leaders": leaders, "k": k,
        "feature_checksum": _feature_checksum(X),
        "preparation_runtime": perf_counter() - started,
    }


def toy_threshold_clustering(X, k, algorithm, parameters, prepared=None):
    """Quick Shift / DPC from §3 and Algorithm1 on the shared A and rho.

    A similarity threshold is supplied as a quantile of actual leader-edge
    similarities. DPC additionally requires a minimum normalized density.
    Published Figure4 search ranges are unspecified; these are transparent
    implementation decisions, not claims about the authors' original tuning.

    ``prepared`` may be a dictionary from ``prepare_toy_stage(X, k)``. Its
    feature checksum and k must match exactly. ``stage_timings.total`` reports
    actual elapsed time in this call; ``shared_preparation`` separately records
    the reusable stage cost, and ``shared_stage_reused`` records reuse. This
    avoids pretending that cached configurations recomputed the shared stage.
    """
    start = perf_counter()
    X = validate_data(X)
    k = validate_integer(k, "k", minimum=2, maximum=len(X) - 1)
    reused = prepared is not None
    if prepared is None:
        prepared = prepare_toy_stage(X, k)
    if (prepared["k"] != k
            or prepared["feature_checksum"] != _feature_checksum(X)):
        raise ValueError("Prepared toy stage does not match X and k")
    A, rho, leaders = prepared["A"], prepared["rho"], prepared["leaders"]
    application_start = perf_counter()
    parents = leaders.copy()
    children = np.flatnonzero(leaders >= 0)
    strengths = np.asarray(A[children, leaders[children]]).ravel()
    quantile = parameters.get("similarity_quantile", 0.)
    threshold = float(np.quantile(strengths, quantile)) if len(strengths) else 0.
    cut = strengths < threshold
    if algorithm == "DPC":
        cut &= rho[children] > parameters["density_threshold"]
    elif algorithm != "Quick Shift":
        raise ValueError(algorithm)
    parents[children[cut]] = -1
    _, modes, sub_labels = _forest(rho, parents)
    return sub_labels, {
        "leaders": leaders, "parents": parents, "modes": modes,
        "sub_labels": sub_labels, "rho": rho,
        "actual_similarity_threshold": threshold,
        "stage_timings": {"total": perf_counter() - start,
                          "shared_preparation": prepared["preparation_runtime"],
                          "parameter_application": perf_counter() - application_start},
        "shared_stage_reused": reused,
        "n_connected_components": int(connected_components(A, directed=False)[0]),
    }
