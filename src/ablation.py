"""Reusable stage boundaries for controlled EXP05 ablations.

Only feature observations enter the algorithm. EXP05A shares ``Upstream`` but
recomputes typicality and all downstream stages for each strategy. EXP05B
shares a complete mode-seeking result and varies only endpoint density weights.
The original TANGO estimator still defaults to raw contracted aggregation;
these experiment helpers explicitly default to the normalized formulation.
"""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from .dependency import build_dependency, compute_density, dependency_weights
from .path_similarity import aggregation_scale, build_intercluster_edges, kruskal_path_similarity
from .resources import ResourceUnavailable, check_affinity_memory
from .similarity import build_similarity
from .typicality import compute_typicality, find_modes
from .utils import validate_data, validate_integer


@dataclass(frozen=True)
class Upstream:
    """Label-free SNN, density and initial forest shared by EXP05A variants."""

    A: csr_matrix
    rho: np.ndarray
    leaders: np.ndarray
    ranks: np.ndarray
    rank_weights: np.ndarray
    knn_indices: np.ndarray
    knn_distances: np.ndarray
    d_max: float
    stage_timings: dict


@dataclass
class AblationResult:
    """Inspectable mode-seeking/aggregation output, including infeasible runs.

    ``labels`` is absent when final aggregation is infeasible or fails. Raw
    typicality and sub-cluster diagnostics remain available in those cases.
    ``pbsim`` is the final affinity W (zero diagonal), not the raw SNN A.
    Arrays from a shared upstream/stage are reused without modification.
    """

    A: csr_matrix
    rho: np.ndarray
    leaders: np.ndarray
    ranks: np.ndarray
    weights: np.ndarray
    typicality: np.ndarray
    parents: np.ndarray
    roots: np.ndarray
    modes: np.ndarray
    sub_labels: np.ndarray
    dependency_weighting: str = "rank"
    density_weighted: bool = True
    aggregation_scale: float = 1.
    pbsim: np.ndarray | None = None
    labels: np.ndarray | None = None
    mode_labels: np.ndarray | None = None
    edges: list = field(default_factory=list)
    status: str = "mode_seeking_complete"
    error: str | None = None
    error_type: str | None = None
    stage_timings: dict = field(default_factory=dict)
    runtime_seconds: float = 0.


def prepare_upstream(X, k):
    """Compute Definition 1, Equation (3) and the initial forest exactly once.

    Equal-density neighbors cannot become leaders. Duplicate observations are
    allowed by the existing KNN code; an entirely zero-distance graph or zero
    density denominator raises its documented undefined-estimator error.
    """
    X = validate_data(X)
    k = validate_integer(k, "k", minimum=2, maximum=len(X) - 1)
    started = perf_counter()
    similarity = build_similarity(X, k, return_details=True)
    similarity_seconds = perf_counter() - started
    started = perf_counter()
    rho = compute_density(similarity.A, k)
    leaders, ranks, rank_weights = build_dependency(similarity.A, rho)
    timings = {"similarity": similarity_seconds,
               "dependency": perf_counter() - started}
    return Upstream(similarity.A, rho, leaders, ranks, rank_weights,
                    similarity.indices, similarity.distances, similarity.d_max,
                    timings)


def seek_modes(upstream, dependency_weighting="rank"):
    """Compute natural downstream typicality and cuts for one weighting.

    A zero-attenuation Uniform forest has no typicality-induced cuts in exact
    arithmetic; no special threshold or forced split is introduced here.
    """
    started = perf_counter()
    weights = dependency_weights(upstream.A, upstream.leaders, upstream.ranks,
                                 dependency_weighting)
    typicality = compute_typicality(upstream.rho, upstream.leaders, weights,
        allow_unit=dependency_weighting in ("similarity", "uniform"))
    parents, roots, modes, sub_labels = find_modes(
        upstream.rho, upstream.leaders, typicality)
    timings = dict(upstream.stage_timings)
    timings["typicality_modes"] = perf_counter() - started
    return AblationResult(upstream.A, upstream.rho, upstream.leaders,
        upstream.ranks, weights, typicality, parents, roots, modes, sub_labels,
        dependency_weighting=dependency_weighting, stage_timings=timings,
        runtime_seconds=sum(timings.values()))


def finish_aggregation(stage, n_clusters, random_state=42, density_weighted=True,
                       aggregation_normalization="global_max", max_memory_gb=2.):
    """Aggregate a shared mode stage, returning explicit feasibility status.

    Common scaling s=max(1,max(A)) affects only inter-sub-cluster aggregation
    weights. With normalized rho this makes intra unit paths maximal and the
    contracted max-min computation equivalent to literal Definition 5 paths.
    Final labels are never fabricated for q<K or a failed eigendecomposition.
    Resource and numerical failures retain the already computed intermediates.
    """
    from .model import aggregate_subclusters

    n_clusters = validate_integer(n_clusters, "n_clusters", maximum=len(stage.rho))
    result = replace(stage, pbsim=None, labels=None, mode_labels=None, edges=[],
        density_weighted=density_weighted, error=None, error_type=None,
        stage_timings=dict(stage.stage_timings), status="running")
    started = perf_counter()
    try:
        result.aggregation_scale = aggregation_scale(stage.A, aggregation_normalization)
        check_affinity_memory(len(stage.modes), max_memory_gb)
        result.edges = build_intercluster_edges(stage.A, stage.rho, stage.sub_labels,
            density_weighted=density_weighted, normalization=aggregation_normalization)
        result.pbsim = kruskal_path_similarity(result.edges, len(stage.modes))
        result.stage_timings["path_similarity"] = perf_counter() - started
        if len(stage.modes) < n_clusters:
            result.status = "insufficient_subclusters"
            result.error = (f"Only {len(stage.modes)} modes for {n_clusters} clusters; "
                            "aggregation cannot split sub-clusters")
            result.error_type = "InsufficientSubclusters"
        else:
            started = perf_counter()
            result.mode_labels = aggregate_subclusters(result.pbsim, n_clusters,
                                                       random_state)
            result.labels = result.mode_labels[result.sub_labels]
            result.stage_timings["spectral"] = perf_counter() - started
            result.status = "completed"
    except (ValueError, RuntimeError, ResourceUnavailable, np.linalg.LinAlgError) as error:
        result.status = "failed"
        result.error, result.error_type = str(error), type(error).__name__
        result.stage_timings["failed_aggregation"] = perf_counter() - started
    result.runtime_seconds = sum(result.stage_timings.values())
    result.stage_timings["total"] = result.runtime_seconds
    return result
