"""TANGO orchestration and spectral aggregation (Algorithm 3)."""

from time import perf_counter
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import SpectralClustering

from .dependency import build_dependency, compute_density, dependency_weights
from .path_similarity import aggregation_scale, build_intercluster_edges, kruskal_path_similarity
from .resources import check_affinity_memory
from .similarity import build_similarity
from .typicality import compute_typicality, find_modes
from .utils import validate_data, validate_integer


class TANGOGraphWarning(UserWarning):
    """Disconnected affinity can make the spectral partition nonunique."""


def aggregate_subclusters(pbsim, n_clusters, random_state=42):
    """Aggregate mode vertices with a precomputed normalized-cut affinity.

    Parameters
    ----------
    pbsim : ndarray of shape (n_modes, n_modes)
        Symmetric nonnegative max-min connectivity, zero diagonal.
    n_clusters : int
        Desired number of final clusters, at most n_modes.
    random_state : int or None, default=42
        Seed passed to scikit-learn SpectralClustering.

    Returns
    -------
    ndarray of shape (n_modes,)
        Cluster label of each sub-cluster. q=c gives one label per vertex;
        c=1 gives a single label without an eigendecomposition.

    Raises
    ------
    ValueError
        If q<c, the affinity is invalid, or all weights are zero when a
        nontrivial spectral aggregation is requested.

    Warns
    -----
    TANGOGraphWarning
        If a nontrivial spectral graph is disconnected. No edges are added.

    Notes
    -----
    Section 4.4 / Algorithm 3. n_init=20 and random_state=42 are implementation
    decisions, not experimentally verified settings of the paper's software.
    """
    pbsim = np.asarray(pbsim)
    if np.iscomplexobj(pbsim):
        raise ValueError("PBSim must contain real affinities")
    pbsim = np.asarray(pbsim, dtype=float)
    if (pbsim.ndim != 2 or pbsim.shape[0] == 0
            or pbsim.shape[0] != pbsim.shape[1]):
        raise ValueError("PBSim must be a nonempty square affinity matrix")
    if (not np.isfinite(pbsim).all() or np.any(pbsim < 0)
            or not np.allclose(pbsim, pbsim.T, rtol=0, atol=1e-12)
            or np.any(np.diag(pbsim) != 0)):
        raise ValueError("PBSim must be finite, symmetric, nonnegative with zero diagonal")
    q = len(pbsim)
    n_clusters = validate_integer(n_clusters, "n_clusters")
    if q < n_clusters:
        raise ValueError(
            f"Only {q} modes for {n_clusters} clusters; aggregation cannot split sub-clusters"
        )
    if n_clusters == 1:
        return np.zeros(q, dtype=np.intp)
    if q == n_clusters:
        return np.arange(q, dtype=np.intp)
    if not np.any(pbsim > 0):
        raise ValueError("PBSim has all zero affinities; spectral aggregation is undefined")
    component_count = connected_components(csr_matrix(pbsim), directed=False)[0]
    if component_count > 1:
        warnings.warn(
            f"PBSim has {component_count} connected components; the spectral partition "
            "can be nonunique, especially if their count exceeds n_clusters",
            TANGOGraphWarning, stacklevel=2,
        )
    labels = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",
        assign_labels="kmeans",
        n_init=20,
        random_state=random_state,
        eigen_solver="arpack",
    ).fit_predict(pbsim)
    if len(np.unique(labels)) != n_clusters:
        raise ValueError("Spectral aggregation did not produce the requested cluster count")
    return labels


class TANGO(ClusterMixin, BaseEstimator):
    """Typicality-aware nonlocal mode seeking and graph-cut clustering.

    Parameters
    ----------
    k : int, default=20
        KNN and density neighborhood size, 2 <= k < n_samples. The lower bound
        follows the paper's search range and avoids the empty-SNN k=1 case.
    n_clusters : int, default=2
        Final cluster count; cannot exceed the detected number of modes.
    random_state : int or None, default=42
        Seed of spectral embedding and K-means aggregation.
    max_memory_gb : float, default=2.0
        Positive dense affinity and spectral workspace budget in GiB, also
        limited to 60 percent of currently available physical memory. Memory
        preflight raises before allocating PBSim; no approximation is used.
    dependency_weighting : str, default="rank"
        Equation (6), or EXP05 controls: similarity, uniform_matched, uniform,
        similarity_scale_matched. Only dependency edge weights change.
    density_weighted_path_similarity : bool, default=True
        Weight inter-sub-cluster similarities by endpoint density products.
    aggregation_normalization : {"none", "global_max"}, default="none"
        Preserve raw contracted baseline, or divide inter similarities by
        max(1,max(A)) for the explicitly normalized EXP05 formulation.

    Attributes
    ----------
    A_ : csr_matrix of shape (n_samples, n_samples)
        Unnormalized weighted SNN similarity.
    rho_, typicality_ : ndarray of shape (n_samples,)
        Normalized density and unnormalized typicality.
    leaders_, ranks_, weights_ : ndarray of shape (n_samples,)
        Original hierarchical dependency representation.
    parents_, roots_, sub_labels_, labels_ : ndarray of shape (n_samples,)
        Pruned dependency, mode indices, sub-cluster labels and final labels.
    modes_, mode_labels_ : ndarray of shape (n_modes_,)
        Mode indices and final label of each mode-centered sub-cluster.
    pbsim_ : ndarray of shape (n_modes_, n_modes_)
        Contracted max-min affinity, with zero diagonal.
    knn_indices_, knn_distances_ : ndarray of shape (n_samples, k)
        Reusable diagnostics, without retaining a copy of X.
    d_max_ : float
        Global maximum KNN distance.
    n_modes_, n_samples_, n_features_in_ : int
        Fitted dimensions.
    intercluster_edges_ : list of tuples
        (weight, u, v) maximum density-weighted edge per sub-cluster pair.
    stage_timings_ : dict[str, float]
        Wall-clock seconds per stage, including total.

    Notes
    -----
    This estimator is transductive; no predict(X_new) is supplied. Preprocessing,
    ground truth, evaluation and visualization remain outside the core model.
    """

    def __init__(self, k=20, n_clusters=2, random_state=42, max_memory_gb=2.0,
                 *, dependency_weighting="rank", density_weighted_path_similarity=True,
                 aggregation_normalization="none"):
        """Store the estimator settings for validation and use during fitting.

        ``k`` is the neighbor count, ``n_clusters`` the target cluster count, and
        ``random_state`` the spectral aggregation seed. ``max_memory_gb`` limits the
        dense affinity workspace. The three keyword-only options control dependency
        weights, endpoint density weighting, and affinity normalization as documented
        on the class. The constructor returns None.
        """
        self.k = k
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_memory_gb = max_memory_gb
        self.dependency_weighting = dependency_weighting
        self.density_weighted_path_similarity = density_weighted_path_similarity
        self.aggregation_normalization = aggregation_normalization

    def fit(self, X):
        """Fit Algorithm 3 using only feature observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric features, preprocessed externally if needed.

        Returns
        -------
        TANGO
            Fitted estimator with intermediate attributes for inspection.

        Raises
        ------
        ValueError
            For invalid data/parameters, undefined similarity/density, too few
            modes, or an undefined nontrivial spectral aggregation.
        """
        start = perf_counter()
        X = validate_data(X)
        n = len(X)
        k = validate_integer(self.k, "k", minimum=2, maximum=n - 1)
        n_clusters = validate_integer(self.n_clusters, "n_clusters", maximum=n)
        timings = {}
        stage_start = perf_counter()
        similarity = build_similarity(X, k, return_details=True)
        timings["similarity"] = perf_counter() - stage_start
        stage_start = perf_counter()
        rho = compute_density(similarity.A, k)
        leaders, ranks, weights = build_dependency(similarity.A, rho)
        if self.dependency_weighting != "rank":
            weights = dependency_weights(similarity.A, leaders, ranks,
                                         self.dependency_weighting)
        timings["dependency"] = perf_counter() - stage_start
        stage_start = perf_counter()
        typicality = compute_typicality(rho, leaders, weights,
            allow_unit=self.dependency_weighting in ("similarity", "uniform"))
        parents, roots, modes, sub_labels = find_modes(rho, leaders, typicality)
        timings["typicality_modes"] = perf_counter() - stage_start
        stage_start = perf_counter()
        check_affinity_memory(len(modes), self.max_memory_gb)
        scale = aggregation_scale(similarity.A, self.aggregation_normalization)
        edges = build_intercluster_edges(similarity.A, rho, sub_labels,
            density_weighted=self.density_weighted_path_similarity,
            normalization=self.aggregation_normalization)
        pbsim = kruskal_path_similarity(edges, len(modes))
        timings["path_similarity"] = perf_counter() - stage_start
        stage_start = perf_counter()
        mode_labels = aggregate_subclusters(pbsim, n_clusters, self.random_state)
        labels = mode_labels[sub_labels]
        timings["spectral"] = perf_counter() - stage_start
        timings["total"] = perf_counter() - start
        # Publish diagnostics together only after all stages succeed.
        self.A_, self.rho_ = similarity.A, rho
        self.knn_indices_, self.knn_distances_ = similarity.indices, similarity.distances
        self.d_max_ = similarity.d_max
        self.leaders_, self.ranks_, self.weights_ = leaders, ranks, weights
        self.typicality_ = typicality
        self.parents_, self.roots_ = parents, roots
        self.modes_, self.sub_labels_ = modes, sub_labels
        self.n_modes_, self.n_samples_, self.n_features_in_ = len(modes), n, X.shape[1]
        self.intercluster_edges_, self.pbsim_ = edges, pbsim
        self.aggregation_scale_ = scale
        self.mode_labels_, self.labels_ = mode_labels, labels
        self.stage_timings_ = timings
        return self

    def fit_predict(self, X):
        """Fit TANGO and return one final label per input sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite real observations.

        Returns
        -------
        ndarray of shape (n_samples,)
            Final labels from mode_labels_[sub_labels_].

        Raises
        ------
        ValueError
            See fit for input and algorithm degeneracies.
        """
        return self.fit(X).labels_
