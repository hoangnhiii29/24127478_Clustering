"""Supplementary Stage A diagnostics without modifying the reproduction algorithm.

Run with ``python -m scripts.diagnose_reproduction_discrepancies``. Every seed
and alternate affinity/embedding result is retained. None replaces the fixed
paper-reproduction result. No original TANGO implementation is accessed.
"""

import argparse
import csv
import json
from pathlib import Path
import time
import warnings

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

from src.datasets import load_dataset, REPORTED_K
from src.dependency import build_dependency_matrix
from src.experiment_store import (ROOT, digest_file, environment_metadata,
                                  implementation_version, save_json, utc_now)
from src.metrics import evaluate_clustering
from src.model import TANGO, aggregate_subclusters


DATASETS = ["ionosphereEW", "CongressEW", "waveform", "ver2"]
SEEDS = [0, 1, 2, 42]


def literal_point_affinity(A, rho, sub_labels, modes):
    """Independent literal Definition 5 max-min closure for small point graphs.

    Paths run over actual positive-A edges. Edges inside one sub-cluster have
    C=1; inter-sub-cluster edges retain Aij*rhoi*rhoj with no extra scaling.
    Unlike Algorithm 3 contraction, this oracle retains internal unit bottlenecks.
    """
    original = A.toarray()
    values = original * np.outer(rho, rho)
    intra = sub_labels[:, None] == sub_labels[None, :]
    values[intra & (original > 0)] = 1.0
    np.fill_diagonal(values, np.inf)
    for pivot in range(len(values)):
        values = np.maximum(values, np.minimum(values[:, pivot, None],
                                               values[pivot, None, :]))
    result = values[np.ix_(modes, modes)]
    np.fill_diagonal(result, 0)
    return result


def njw_embedding(affinity, n_clusters):
    """Ng–Jordan–Weiss alternative: row-normalize leading normalized-adjacency eigenvectors.

    This diagnostic uses the same affinity, dimension and KMeans n_init=20.
    It probes an unspecified spectral implementation detail; it does not
    establish which spectral routine the authors actually used.
    """
    degree = affinity.sum(axis=1)
    inverse_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inverse_sqrt[positive] = 1 / np.sqrt(degree[positive])
    normalized = affinity * np.outer(inverse_sqrt, inverse_sqrt)
    _, vectors = linalg.eigh(normalized, subset_by_index=[len(affinity) - n_clusters,
                                                       len(affinity) - 1])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def input_and_graph_checks(X, y, metadata, model, k):
    """Measure preprocessing, graph, rank, dependency and numerical invariants."""
    path = Path(metadata["file_path"])
    if not path.is_absolute():
        path = ROOT / path
    raw = np.loadtxt(path)
    recalculated = MinMaxScaler().fit_transform(raw[:, :-1])
    B = build_dependency_matrix(model.leaders_, model.weights_)
    residual = model.typicality_ - B.T @ model.typicality_ - model.rho_
    children = np.flatnonzero(model.leaders_ >= 0)
    kept = np.flatnonzero(model.parents_ >= 0)
    broken = children[model.parents_[children] < 0]
    # Query one additional nonself neighbor to detect ties at the k boundary.
    distances, indices = NearestNeighbors(algorithm="kd_tree", metric="euclidean").fit(X).kneighbors(
        X, n_neighbors=k + 2)
    boundary_ties = 0
    for index in range(len(X)):
        nonself = np.sort(distances[index, indices[index] != index])
        boundary_ties += int(nonself[k - 1] == nonself[k])
    _, density_counts = np.unique(model.rho_, return_counts=True)
    density_tied_points = int(density_counts[density_counts > 1].sum())
    leaders_mismatched = ranks_mismatched = similarity_tied_rows = 0
    raw_density = np.zeros(len(X))
    for index in range(len(X)):
        start, stop = model.A_.indptr[index:index + 2]
        neighbors, strengths = model.A_.indices[start:stop], model.A_.data[start:stop]
        raw_density[index] = np.sort(strengths)[-k:].sum()
        order = sorted(range(len(neighbors)), key=lambda j: (-strengths[j], neighbors[j]))
        eligible = [position for position, j in enumerate(order)
                    if model.rho_[neighbors[j]] > model.rho_[index]]
        leader = int(neighbors[order[eligible[0]]]) if eligible else -1
        rank = eligible[0] + 1 if eligible else 0
        leaders_mismatched += int(leader != model.leaders_[index])
        ranks_mismatched += int(rank != model.ranks_[index])
        if eligible:
            selected_strength = strengths[order[eligible[0]]]
            similarity_tied_rows += int(np.sum(strengths == selected_strength) > 1)
    density_reference = raw_density / raw_density.max()
    weights_reference = np.zeros(len(X))
    if len(children):
        weights_reference[children] = np.exp(-(model.ranks_[children] / model.ranks_.max()) ** 2)
    upper = sparse.triu(model.A_, k=1, format="coo")
    inter = model.sub_labels_[upper.row] != model.sub_labels_[upper.col]
    weighted = upper.data[inter] * model.rho_[upper.row[inter]] * model.rho_[upper.col[inter]]
    delta = model.A_ - model.A_.T
    return {
        "shape": list(X.shape), "ground_truth_clusters": int(np.unique(y).size),
        "file_path": str(path), "file_sha256": digest_file(path),
        "recorded_file_sha256": metadata.get("file_sha256", metadata.get("sha256")),
        "file_checksum_matches": digest_file(path) == metadata.get("file_sha256", metadata.get("sha256")),
        "minmax_maximum_absolute_delta": float(np.max(np.abs(X - recalculated))),
        "labels_identical_to_last_raw_column": bool(np.array_equal(y, raw[:, -1])),
        "constant_raw_feature_count": int(np.sum(np.ptp(raw[:, :-1], axis=0) == 0)),
        "duplicate_observation_count": int(len(X) - len(np.unique(X, axis=0))),
        "knn_kth_boundary_exact_tie_count": boundary_ties,
        "equal_density_point_count": density_tied_points,
        "leader_similarity_tied_row_count": similarity_tied_rows,
        "A_nonnegative_finite": bool(np.isfinite(model.A_.data).all() and (model.A_.data >= 0).all()),
        "A_symmetry_maximum_absolute_delta": float(np.max(np.abs(delta.data))) if delta.nnz else 0.0,
        "A_zero_diagonal": bool(np.all(model.A_.diagonal() == 0)),
        "density_reference_maximum_absolute_delta": float(np.max(np.abs(model.rho_ - density_reference))),
        "leader_reference_mismatch_count": leaders_mismatched,
        "rank_reference_mismatch_count": ranks_mismatched,
        "dependency_weight_reference_maximum_absolute_delta": float(np.max(np.abs(model.weights_ - weights_reference))),
        "strict_density_ascent": bool(np.all(model.rho_[model.leaders_[children]] > model.rho_[children])),
        "typicality_equation_maximum_absolute_residual": float(np.max(np.abs(residual))),
        "kept_typicality_edges_strictly_ascending": bool(np.all(model.typicality_[kept] < model.typicality_[model.parents_[kept]])),
        "broken_typicality_edges_nonascending": bool(np.all(model.typicality_[broken] >= model.typicality_[model.leaders_[broken]])),
        "root_mapping_consistent": bool(np.array_equal(model.roots_, model.modes_[model.sub_labels_])),
        "A_connected_components": int(connected_components(model.A_, directed=False)[0]),
        "n_modes": model.n_modes_, "broken_dependency_count": len(broken),
        "density_weighted_inter_edge_count": int(len(weighted)),
        "density_weighted_inter_edges_above_one": int(np.sum(weighted > 1)),
        "maximum_density_weighted_inter_edge": float(weighted.max()) if len(weighted) else 0.0,
        "contracted_affinity_pairs_above_one": int(np.sum(np.triu(model.pbsim_, 1) > 1)),
    }


def paper_reference():
    """Read published TANGO scores without treating them as measured results."""
    with (ROOT / "references" / "paper_table_2.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {row["dataset"]: {metric: float(row[f"paper_{metric.lower()}"])
                                  for metric in ("ARI", "NMI", "ACC")}
                for row in csv.DictReader(stream) if row["algorithm"] == "TANGO"}


def main(argv=None):
    """Run all preregistered diagnostic probes, retaining every actual result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "reproduction_diagnostics" / "stage_a_001")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Preserve prior diagnostics; choose a new --output")
    output.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    references = paper_reference()
    rows, checks, affinity_checks = [], {}, {}

    def record(dataset, affinity_kind, embedding_kind, seed, labels, y, arrays, warning_messages=None):
        metrics = evaluate_clustering(y, labels)
        rows.append({"dataset": dataset, "k": REPORTED_K[dataset],
            "affinity": affinity_kind, "spectral_embedding": embedding_kind,
            "seed": seed, **metrics,
            "ARI_minus_paper": metrics["ARI"] - references[dataset]["ARI"],
            "n_predicted_clusters": int(np.unique(labels).size),
            "warnings": warning_messages or []})
        arrays[f"labels_{affinity_kind}_{embedding_kind}_{seed}"] = labels
        print(json.dumps(rows[-1]), flush=True)

    with threadpool_limits(limits=1):
        for dataset in DATASETS:
            X, y, metadata = load_dataset(dataset)
            k, n_clusters = REPORTED_K[dataset], int(np.unique(y).size)
            fit_start = time.perf_counter()
            model = TANGO(k=k, n_clusters=n_clusters, random_state=42).fit(X)
            checks[dataset] = {"dataset_metadata": metadata,
                               "core_fit_runtime_seconds": time.perf_counter() - fit_start,
                               **input_and_graph_checks(X, y, metadata, model, k)}
            arrays = {"contracted_affinity": model.pbsim_, "modes": model.modes_,
                      "sub_labels": model.sub_labels_, "rho": model.rho_,
                      "leaders": model.leaders_, "parents": model.parents_}
            affinities = {"contracted": model.pbsim_}
            if dataset in ("ionosphereEW", "CongressEW"):
                oracle_start = time.perf_counter()
                literal = literal_point_affinity(model.A_, model.rho_, model.sub_labels_, model.modes_)
                affinities["literal_definition5"] = literal
                arrays["literal_affinity"] = literal
                affinity_checks[dataset] = {
                    "literal_oracle_runtime_seconds": time.perf_counter() - oracle_start,
                    "different_offdiagonal_pairs": int(np.sum(np.triu(np.abs(literal-model.pbsim_) > 1e-12, 1))),
                    "maximum_affinity_absolute_difference": float(np.max(np.abs(literal-model.pbsim_))),
                    "literal_maximum": float(literal.max()),
                    "contracted_maximum": float(model.pbsim_.max()),
                }
            for affinity_kind, affinity in affinities.items():
                for seed in SEEDS:
                    with warnings.catch_warnings(record=True) as captured:
                        warnings.simplefilter("always")
                        labels = aggregate_subclusters(affinity, n_clusters, seed)[model.sub_labels_]
                    record(dataset, affinity_kind, "sklearn_normalized_cut", seed, labels, y, arrays,
                           [str(item.message) for item in captured])
                embedding = njw_embedding(affinity, n_clusters)
                for seed in SEEDS:
                    labels = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit_predict(embedding)[model.sub_labels_]
                    record(dataset, affinity_kind, "NJW_row_normalized", seed, labels, y, arrays)
            np.savez_compressed(output / f"{dataset}_diagnostics.npz", **arrays)
            save_json(output / "invariants.json", checks)
            save_json(output / "spectral_diagnostics.json", rows)
            save_json(output / "literal_vs_contraction.json", affinity_checks)

        # One fixed permutation of Congress probes index tie-breaking without
        # selecting favorable orders or changing the main dataset ordering.
        dataset = "CongressEW"
        X, y, _ = load_dataset(dataset)
        permutation = np.random.default_rng(0).permutation(len(X))
        permuted = TANGO(k=REPORTED_K[dataset], n_clusters=int(np.unique(y).size), random_state=42).fit(X[permutation])
        restored = np.empty_like(permuted.labels_)
        restored[permutation] = permuted.labels_
        original = next(row for row in rows if row["dataset"] == dataset
                        and row["affinity"] == "contracted" and row["spectral_embedding"] == "sklearn_normalized_cut"
                        and row["seed"] == 42)
        with np.load(output / f"{dataset}_diagnostics.npz") as arrays:
            original_labels = arrays["labels_contracted_sklearn_normalized_cut_42"]
        permutation_result = {"dataset": dataset, "permutation_seed": 0, "spectral_seed": 42,
            "metrics": evaluate_clustering(y, restored),
            "ARI_between_original_and_permuted_predictions": float(adjusted_rand_score(original_labels, restored)),
            "original_metrics": {metric: original[metric] for metric in ("ARI", "NMI", "ACC")},
            "permuted_n_modes": permuted.n_modes_}
        np.savez_compressed(output / "CongressEW_permutation_probe.npz", permutation=permutation, labels_restored=restored)
        save_json(output / "permutation_probe.json", permutation_result)

    keys = [key for key in rows[0] if key != "warnings"]
    with (output / "spectral_diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({key: row[key] for key in keys} for row in rows)
    manifest = {"experiment": "SUPPLEMENTARY_STAGE_A_DIAGNOSTICS", "start_timestamp": started,
        "end_timestamp": utc_now(), "datasets": DATASETS, "seeds": SEEDS,
        "implementation": implementation_version(), "environment": environment_metadata(),
        "diagnostic_script_sha256": digest_file(__file__), "main_reproduction_outputs_modified": False,
        "original_TANGO_source_accessed": False, "paper_reference": references,
        "artifact_hashes": {str(path.relative_to(output)): digest_file(path)
                            for path in output.iterdir() if path.is_file()}}
    save_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "diagnostic_rows": len(rows), "permutation_probe": permutation_result}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
