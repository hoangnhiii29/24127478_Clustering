"""Evaluation-only mechanism diagnostics and dataset-level EXP05 inference.

Undefined quantities are ``None`` (never an invented zero). Ground truth and
evaluation masks enter only this module, after the feature-only core has run.
Relative dependency margin uses epsilon=1e-12 without altering the actual
Algorithm 2 comparison. Statistics treat dataset realizations, not points,
edges or repeated spectral seeds, as independent experimental units.
"""

from collections import Counter, defaultdict
import itertools
import json

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics.cluster import contingency_matrix

from .metrics import evaluate_clustering
from .path_similarity import DisjointSetUnion


EPSILON = 1e-12
METRICS = ("ARI", "NMI", "ACC")


def distribution(values):
    """Summarize a finite vector; return missing summaries for an empty set."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(count=0, min=None, max=None, mean=None, median=None, std=None)
    return dict(count=int(len(values)), min=float(values.min()), max=float(values.max()),
                mean=float(values.mean()), median=float(np.median(values)), std=float(values.std()))


def _ratio(numerator, denominator):
    """Return `numerator / denominator` as a float, or None for a zero denominator."""
    return float(numerator / denominator) if denominator else None


def _spearman(left, right):
    """Return Spearman's rank correlation for the paired vectors ``left`` and ``right``.

    Return None if either vector is constant, fewer than two pairs are supplied,
    or the computed coefficient is nonfinite.
    """
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    value = float(spearmanr(left, right).statistic)
    return value if np.isfinite(value) else None


def pair_error_rates(y_true, y_pred):
    """Return false merge/split rates via contingency counts, with O(n) input.

    False merge = FP/(FP+TN); false split = FN/(TP+FN), counting unordered
    distinct point pairs once. A missing denominator gives None.
    """
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Pair metrics require equally sized nonempty label vectors")
    table = contingency_matrix(actual, predicted).astype(np.int64)
    choose2 = lambda counts: int(np.sum(counts * (counts - 1) // 2))
    tp = choose2(table)
    actual_same, predicted_same = choose2(table.sum(axis=1)), choose2(table.sum(axis=0))
    fp, fn = predicted_same - tp, actual_same - tp
    tn = len(actual) * (len(actual) - 1) // 2 - tp - fp - fn
    return {"false_merge_rate": _ratio(fp, fp + tn), "false_split_rate": _ratio(fn, tp + fn),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def subcluster_quality(y, sub_labels, evaluation_mask):
    """Evaluate indivisible sub-clusters and majority-assignment ACC ceiling.

    ACC_upper is purity, an upper bound under independently chosen majority
    labels. It differs from one-to-one Hungarian ACC. Coverage excludes
    nuisance-only sub-clusters, which have no ground-truth class assignment.
    """
    y, sub_labels, mask = np.asarray(y), np.asarray(sub_labels), np.asarray(evaluation_mask, dtype=bool)
    if y.shape != sub_labels.shape or y.shape != mask.shape or y.ndim != 1:
        raise ValueError("Labels and mask must be equal-length vectors")
    all_sub = np.unique(sub_labels)
    if not mask.any():
        return {"purity": None, "ACC_upper": None, "mixed_subclusters": 0,
                "mixed_point_fraction": None, "evaluated_subcluster_coverage": 0.,
                "pure_subcluster_coverage": 0., "pure_point_coverage": 0.,
                "majority_labels": {}, "pure_labels": {}, "per_cluster": {}}
    observed, true = np.unique(sub_labels[mask]), np.unique(y[mask])
    table = contingency_matrix(sub_labels[mask], y[mask])
    totals = table.sum(axis=1)
    maxima = table.max(axis=1)
    mixed = np.count_nonzero(table, axis=1) > 1
    majority = {int(s): int(true[c]) for s, c in zip(observed, table.argmax(axis=1))}
    pure = {int(s): majority[int(s)] for s, is_mixed in zip(observed, mixed) if not is_mixed}
    per_cluster = {}
    for column, label in enumerate(true):
        counts = table[:, column]
        size = int(counts.sum())
        same_pairs = int(np.sum(counts * (counts - 1) // 2))
        per_cluster[str(int(label))] = {"n_points": size,
            "fragmentation": int(np.count_nonzero(counts)),
            "pairwise_recall": _ratio(same_pairs, size * (size - 1) // 2)}
    return {"purity": float(maxima.sum() / mask.sum()),
            "ACC_upper": float(maxima.sum() / mask.sum()),
            "mixed_subclusters": int(mixed.sum()),
            "mixed_point_fraction": float(totals[mixed].sum() / mask.sum()),
            "evaluated_subcluster_coverage": float(len(observed) / len(all_sub)),
            "pure_subcluster_coverage": float(len(pure) / len(all_sub)),
            "pure_point_coverage": float(totals[~mixed].sum() / mask.sum()),
            "majority_labels": majority, "pure_labels": pure, "per_cluster": per_cluster}


def _field(result, name, default=None):
    """Read `name` from the result mapping or object `result`, falling back to `default`."""
    return result.get(name, default) if isinstance(result, dict) else getattr(result, name, default)


def point_edge_table(data, result):
    """List original positive undirected inter-sub-cluster edges exactly once.

    Both candidate adjusted weights are retained for direct mechanism checks.
    Actual C uses result.density_weighted (default True).
    Edges are identified by support and membership, never by C != 1.
    """
    A, rho, sub = _field(result, "A"), _field(result, "rho"), _field(result, "sub_labels")
    if A is None or rho is None or sub is None:
        return []
    scale = float(_field(result, "aggregation_scale", 1.))
    density_on = _field(result, "density_weighted", True)
    records = []
    upper = sparse.triu(A, k=1, format="coo")
    for i, j, raw in zip(upper.row, upper.col, upper.data):
        if raw <= 0 or sub[i] == sub[j]:
            continue
        labeled = bool(data.evaluation_mask[i] and data.evaluation_mask[j])
        product = float(rho[i] * rho[j])
        base = float(raw / scale)
        records.append({"i": int(i), "j": int(j), "u": int(sub[i]), "v": int(sub[j]),
            "A": float(raw), "A_agg": base, "rho_i": float(rho[i]), "rho_j": float(rho[j]),
            "density_product": product, "C_density": base * product, "C_no_density": base,
            "C": base * product if density_on else base,
            "evaluated_endpoints": labeled,
            "cross_ground_truth": bool(data.y[i] != data.y[j]) if labeled else None,
            "role_i": str(data.roles[i]), "role_j": str(data.roles[j]),
            "bridge_related": bool(data.roles[i] == "bridge" or data.roles[j] == "bridge"),
            "noise_related": bool(data.roles[i] == "noise" or data.roles[j] == "noise"),
            "legitimate_related": bool(data.roles[i] == "legitimate" or data.roles[j] == "legitimate")})
    return records


def _pbsim_quality(pbsim, quality):
    """Summarize the sub-cluster affinity matrix ``pbsim`` by ground-truth agreement.

    ``quality`` maps pure and majority-labeled sub-clusters to classes. Return
    the disconnected-pair count and within-class and cross-class distributions
    for both policies, or an unavailable marker when the matrix is absent.
    """
    if pbsim is None:
        return {"available": False}
    matrix = np.asarray(pbsim)
    report = {"available": True, "shape": list(matrix.shape),
              "disconnected_pair_count": int(np.sum(np.triu(matrix == 0, k=1)))}
    for policy in ("pure", "majority"):
        mapping = quality[f"{policy}_labels"]
        inside, cross = [], []
        for u, v in itertools.combinations(sorted(mapping), 2):
            if u >= len(matrix) or v >= len(matrix):
                continue
            (inside if mapping[u] == mapping[v] else cross).append(float(matrix[u, v]))
        report[policy] = {"within": distribution(inside), "cross": distribution(cross),
                          "subcluster_count": len(mapping)}
    return report


def _forest_diagnostics(point_edges, n_subclusters):
    """Select one deterministic maximum spanning forest for interpretation.

    Sorting uses (-C, contracted endpoints, point endpoints) to resolve ties.
    These are representative edges, not a claim of a unique optimal path.
    Low-density endpoints and bridge membership are reported directly.
    """
    if not n_subclusters:
        return {"edges": [], "n_components": 0}
    components = DisjointSetUnion(n_subclusters)
    selected = []
    ordered = sorted(point_edges, key=lambda row: (-row["C"], min(row["u"], row["v"]),
                       max(row["u"], row["v"]), row["i"], row["j"]))
    for edge in ordered:
        if edge["C"] <= 0 or components.find(edge["u"]) == components.find(edge["v"]):
            continue
        components.union(edge["u"], edge["v"])
        selected.append({key: edge[key] for key in ("i", "j", "u", "v", "C", "A_agg", "rho_i", "rho_j",
                            "bridge_related", "noise_related", "legitimate_related", "cross_ground_truth")})
    return {"edges": selected, "n_components": n_subclusters - len(selected),
            "edge_weights": distribution([edge["C"] for edge in selected]),
            "endpoint_density_min": distribution([min(edge["rho_i"], edge["rho_j"]) for edge in selected]),
            "bridge_edge_count": sum(edge["bridge_related"] for edge in selected),
            "tie_policy": "descending C, then contracted endpoints, then point endpoints; representative forest only"}


def analyze_result(data, result):
    """Collect feature-only intermediates and post-hoc labeled diagnostics.

    Analysis can run on an insufficient_subclusters result: final metrics
    remain None while upstream evidence is preserved. Per-cluster density
    ratios are estimated statistics; they are not theoretical peak ratios.
    """
    labels = _field(result, "labels")
    n_eval = int(np.sum(data.evaluation_mask))
    report = {"n_evaluated": n_eval, "n_samples": len(data.X),
              "evaluation_coverage": n_eval / len(data.X),
              "margin_epsilon": EPSILON, "margin_cut_rule": "T_source >= T_leader; no diagnostic tolerance",
              "ARI": None, "NMI": None, "ACC": None}
    if labels is not None and n_eval:
        report.update(evaluate_clustering(data.y[data.evaluation_mask], np.asarray(labels)[data.evaluation_mask]))
        report.update(pair_error_rates(data.y[data.evaluation_mask], np.asarray(labels)[data.evaluation_mask]))
    else:
        report.update(false_merge_rate=None, false_split_rate=None)
    sub = _field(result, "sub_labels")
    if sub is None:
        return report
    quality = subcluster_quality(data.y, sub, data.evaluation_mask)
    report["subclusters"] = quality
    report["n_subclusters"] = len(np.unique(sub))
    rho, leaders, weights = [_field(result, name) for name in ("rho", "leaders", "weights")]
    typicality, parents, modes = [_field(result, name) for name in ("typicality", "parents", "modes")]
    if leaders is not None:
        children = np.flatnonzero(leaders >= 0)
        destinations = leaders[children]
        broken = parents[children] < 0
        labeled = data.evaluation_mask[children] & data.evaluation_mask[destinations]
        cross = labeled & (data.y[children] != data.y[destinations])
        within = labeled & ~cross
        margin = typicality[children] - typicality[destinations]
        relative = margin / (typicality[children] + typicality[destinations] + EPSILON)
        incoming = np.bincount(destinations, weights=weights[children], minlength=len(rho))
        report.update(n_initial_roots=int(np.sum(leaders < 0)), n_modes=int(len(modes)),
                      n_dependency_edges=int(len(children)), n_broken_dependencies=int(broken.sum()),
                      n_cross_cluster_dependencies=int(cross.sum()),
                      cross_dependency_break_rate=_ratio(int(np.sum(broken & cross)), int(cross.sum())),
                      within_dependency_break_rate=_ratio(int(np.sum(broken & within)), int(within.sum())),
                      cross_dependency_retention_rate=_ratio(int(np.sum(~broken & cross)), int(cross.sum())))
        report["dependency"] = {"weights": distribution(weights[children]),
            "source_density_spearman": _spearman(weights[children], rho[children]),
            "leader_density_spearman": _spearman(weights[children], rho[destinations]),
            "incoming_weight": distribution(incoming), "outgoing_weight": distribution(weights),
            "margin": distribution(margin), "relative_margin": distribution(relative),
            "cross_margin": distribution(margin[cross]), "within_margin": distribution(margin[within]),
            "source_typicality": distribution(typicality[children]),
            "leader_typicality": distribution(typicality[destinations]),
            "transmitted_typicality": distribution(weights[children] * typicality[children]),
            "attenuated_typicality": distribution((1 - weights[children]) * typicality[children])}
        report["density_quantiles"] = []
        order = np.argsort(rho, kind="stable")
        for quantile, indices in enumerate(np.array_split(order, 4)):
            selected = indices[leaders[indices] >= 0]
            report["density_quantiles"].append({"quantile": quantile, "n_points": len(indices),
                "density": distribution(rho[indices]), "typicality": distribution(typicality[indices]),
                "dependency_weights": distribution(weights[selected])})
        per_cluster = {}
        means = []
        for label in np.unique(data.y[data.evaluation_mask]):
            region = data.evaluation_mask & (data.y == label)
            source = children[region[children]]
            selected_modes = modes[region[modes]]
            info = {"density": distribution(rho[region]), "typicality": distribution(typicality[region]),
                    "dependency_weights": distribution(weights[source]), "n_modes": len(selected_modes),
                    "mode_selection_rate": float(len(selected_modes) / region.sum()),
                    "subcluster_pairwise_recall": quality["per_cluster"][str(int(label))]["pairwise_recall"]}
            if labels is not None:
                _, counts = np.unique(np.asarray(labels)[region], return_counts=True)
                info["final_pairwise_recall"] = _ratio(int(np.sum(counts * (counts - 1) // 2)), int(region.sum()) * (int(region.sum()) - 1) // 2)
            per_cluster[str(int(label))] = info
            means.append(float(rho[region].mean()))
        report["per_cluster"] = per_cluster
        report["estimated_density_mean_ratio"] = _ratio(max(means), min(means)) if means else None
        report["roles"] = {str(role): {"n_points": int(np.sum(data.roles == role)),
            "density": distribution(rho[data.roles == role]),
            "typicality": distribution(typicality[data.roles == role]),
            "subcluster_membership": {str(int(s)): int(c) for s, c in zip(*np.unique(sub[data.roles == role], return_counts=True))}}
            for role in np.unique(data.roles)}
    rows = point_edge_table(data, result)
    valid = [row for row in rows if row["evaluated_endpoints"]]
    cross = [row for row in valid if row["cross_ground_truth"]]
    report["point_edges"] = {"n_inter_subcluster_edges": len(rows), "n_evaluated_edges": len(valid),
        "n_cross_edges": len(cross), "n_bridge_edges": sum(row["bridge_related"] for row in rows),
        "n_noise_edges": sum(row["noise_related"] for row in rows),
        "n_legitimate_edges": sum(row["legitimate_related"] for row in rows),
        "cross_affinity_ratio": _ratio(sum(row["C"] for row in cross), sum(row["C"] for row in valid))}
    for group, selected in (("all", rows), ("cross", cross), ("within", [row for row in valid if not row["cross_ground_truth"]]),
                            ("bridge", [row for row in rows if row["bridge_related"]]),
                            ("noise", [row for row in rows if row["noise_related"]]),
                            ("legitimate", [row for row in rows if row["legitimate_related"]])):
        report["point_edges"][group] = {key: distribution([row[key] for row in selected])
            for key in ("A", "A_agg", "C", "density_product", "rho_i", "rho_j")}
    report["pbsim"] = _pbsim_quality(_field(result, "pbsim"), quality)
    report["maximum_spanning_forest"] = _forest_diagnostics(rows, report["n_subclusters"])
    return report


def _setting(record):
    """Return the setting ID for ``record``, deriving it when absent.

    The fallback groups matched runs by experiment, dataset family and
    parameters, neighborhood size, and target cluster count.
    """
    if record.get("setting_id") is not None:
        return str(record["setting_id"])
    parameters = record.get("dataset_parameters", record.get("dataset_config", {}))
    return json.dumps({"experiment": record.get("experiment"), "family": record.get("family"),
                       "parameters": parameters, "k": record.get("k"), "K": record.get("K", record.get("n_clusters"))},
                      sort_keys=True, separators=(",", ":"))


def _metric(record, name):
    """Read metric `name` from `record` or its nested metrics, returning None if absent."""
    return record.get(name, record.get("metrics", {}).get(name))


def summarize_records(records, bootstrap_seed=90210, n_bootstrap=2000):
    """Summarize all statuses and dataset-level successful means per setting.

    Repeated algorithm seeds are averaged inside each dataset seed before
    mean/std/median across realizations. Run counts and feasibility include
    every status. CIs bootstrap dataset means; paired_statistics handles
    comparisons. A lone replicate never receives an uncertainty interval.
    """
    groups = defaultdict(list)
    for record in records:
        groups[(_setting(record), record["variant"])].append(record)
    rng = np.random.default_rng(bootstrap_seed)
    output = []
    for (setting, variant), rows in sorted(groups.items()):
        counts = Counter(row["status"] for row in rows)
        entry = {"setting_id": setting, "variant": variant, "n_runs": len(rows),
                 "n_valid_runs": counts["completed"], "n_failed_runs": len(rows) - counts["completed"],
                 "success_rate": counts["completed"] / len(rows), "status_counts": dict(counts),
                 "experiment": rows[0].get("experiment"), "family": rows[0].get("family"),
                 "k": rows[0].get("k"), "dataset_parameters": rows[0].get("dataset_parameters", {})}
        for metric in METRICS:
            seeds = defaultdict(list)
            for row in rows:
                value = _metric(row, metric)
                if row["status"] == "completed" and value is not None and np.isfinite(value):
                    seeds[row.get("dataset_seed", row.get("seed", 0))].append(float(value))
            values = np.array([np.mean(items) for items in seeds.values()])
            entry[f"{metric}_n_datasets"] = len(values)
            entry[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            entry[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            entry[f"{metric}_median"] = float(np.median(values)) if len(values) else None
            low, high = _bootstrap_ci(values, rng, n_bootstrap)
            entry[f"{metric}_ci95_low"], entry[f"{metric}_ci95_high"] = low, high
        output.append(entry)
    return output


def _bootstrap_ci(values, rng, n_bootstrap):
    """Return the 95% percentile interval for the mean of paired ``values``.

    Draw ``n_bootstrap`` resamples with replacement using ``rng``. Return
    ``(None, None)`` when there are fewer than two values.
    """
    if len(values) < 2:
        return None, None
    sampled = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(sampled, [.025, .975])
    return float(low), float(high)


def _sign_flip_p(values, rng, n_permutations):
    """Return a two-sided sign-flip p-value for the mean of the paired ``values``.

    Enumerate all sign assignments for up to 15 values. For larger samples,
    draw ``n_permutations`` assignments with ``rng`` and apply the plus-one
    correction. Return None when there are fewer than two values.
    """
    if len(values) < 2:
        return None
    observed = abs(float(np.mean(values)))
    if len(values) <= 15:
        signs = np.array(list(itertools.product((-1., 1.), repeat=len(values))))
        null = np.abs((signs * values).mean(axis=1))
        return float(np.mean(null >= observed - 1e-14))
    signs = rng.choice([-1., 1.], size=(n_permutations, len(values)))
    null = np.abs((signs * values).mean(axis=1))
    return float((1 + np.sum(null >= observed - 1e-14)) / (n_permutations + 1))


def paired_statistics(records, bootstrap_seed=2026, n_bootstrap=2000, n_permutations=10000):
    """Paired metric differences with bootstrap CIs, effect size and Holm p.

    Variants are matched first on dataset AND algorithm seed. Within a
    realization only common valid algorithm seeds contribute, so asymmetric
    failure cannot produce an unpaired comparison. Inference then averages
    these differences per dataset seed. Holm correction covers every finite
    p-value in this output (all settings, comparisons and three metrics).
    """
    if n_bootstrap < 1 or n_permutations < 1:
        raise ValueError("Resampling counts must be positive")
    rng = np.random.default_rng(bootstrap_seed)
    groups = defaultdict(list)
    for row in records:
        groups[_setting(row)].append(row)
    output = []
    for setting, rows in sorted(groups.items()):
        variants = sorted({row["variant"] for row in rows})
        base = "TANGO-Rank" if "TANGO-Rank" in variants else "TANGO-Density" if "TANGO-Density" in variants else variants[0]
        candidates = [variant for variant in variants if variant != base]
        by_variant = defaultdict(dict)
        for row in rows:
            key = (row.get("dataset_seed", row.get("seed", 0)), row.get("algorithm_seed", 42))
            if key in by_variant[row["variant"]]:
                raise ValueError("Duplicate setting/variant/dataset_seed/algorithm_seed record")
            by_variant[row["variant"]][key] = row
        for alternative in candidates:
            left, right = by_variant[base], by_variant[alternative]
            all_keys = set(left) | set(right)
            for metric in METRICS:
                by_dataset = defaultdict(list)
                for key in sorted(set(left) & set(right)):
                    a, b = left[key], right[key]
                    av, bv = _metric(a, metric), _metric(b, metric)
                    if a["status"] == b["status"] == "completed" and av is not None and bv is not None:
                        by_dataset[key[0]].append(float(av - bv))
                values = np.array([np.mean(items) for items in by_dataset.values()], dtype=float)
                low, high = _bootstrap_ci(values, rng, n_bootstrap)
                sd = float(values.std(ddof=1)) if len(values) > 1 else None
                mean = float(values.mean()) if len(values) else None
                output.append({"setting_id": setting, "baseline": base, "alternative": alternative,
                    "experiment": rows[0].get("experiment"), "family": rows[0].get("family"),
                    "k": rows[0].get("k"), "dataset_parameters": rows[0].get("dataset_parameters", {}),
                    "metric": metric, "difference_direction": "baseline minus alternative",
                    "n_dataset_realizations_total": len({key[0] for key in all_keys}),
                    "n_paired_datasets": len(values), "n_paired_algorithm_runs": sum(map(len, by_dataset.values())),
                    "baseline_success_rate": _ratio(sum(row["status"] == "completed" for row in left.values()), len(left)),
                    "alternative_success_rate": _ratio(sum(row["status"] == "completed" for row in right.values()), len(right)),
                    "mean_difference": mean, "std_difference": sd,
                    "median_difference": float(np.median(values)) if len(values) else None,
                    "ci95_low": low, "ci95_high": high,
                    "cohen_dz": float(mean / sd) if sd else None,
                    "probability_baseline_better": float(np.mean(values > 0)) if len(values) else None,
                    "paired_permutation_p": _sign_flip_p(values, rng, n_permutations),
                    "holm_p": None, "bootstrap_seed": int(bootstrap_seed),
                    "n_bootstrap": n_bootstrap,
                    "inference_unit": "dataset generation seed; paired spectral seeds averaged within realization",
                    "inference_status": "estimated" if len(values) >= 2 else "insufficient_replicates"})
    finite = sorted([(row["paired_permutation_p"], i) for i, row in enumerate(output) if row["paired_permutation_p"] is not None])
    running = 0.
    for rank, (pvalue, index) in enumerate(finite):
        running = max(running, min(1., (len(finite) - rank) * pvalue))
        output[index]["holm_p"] = running
    return output
