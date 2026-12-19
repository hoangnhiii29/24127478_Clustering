"""EXP06 tables, figures and discussion derived only from real checkpoints.

Rendering never selects hyperparameters, edits checkpoints, or substitutes a
score for a pending/invalid run. Raw metrics remain decimals; presentation
tables additionally provide percentages. Runtime summaries retain hardware
environment identifiers rather than pooling sessions with different hardware.
"""

from __future__ import annotations
from src.portable_paths import artifact_path

from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics.cluster import contingency_matrix

from src.experiment_store import digest_file, save_json


METRICS = ("ARI", "NMI", "ACC")
COLORS = {"ARI": "#2078b4", "NMI": "#e47c24", "ACC": "#238948"}
BASE_COLUMNS = ["config_id", "dataset", "algorithm", "parameters", "stage", "seed",
                "status", "environment_id", "runtime_seconds", *METRICS,
                "Silhouette", "coverage", "noise_ratio", "k"]


def _read(path, default=None):
    """Return parsed JSON from `path`, or `default` when the file is missing."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _flatten(record):
    """Return a table row for the EXP06 checkpoint ``record``.

    Promote internal scores, external scores, and diagnostics to columns and
    extract k from the stored parameters.
    """
    row = {k: v for k, v in record.items()
           if k not in {"internal", "metrics", "diagnostics", "output_hashes", "stage_timings"}}
    for group in ("internal", "metrics", "diagnostics"):
        for key, value in record.get(group, {}).items():
            row[key] = value
    row["k"] = record.get("parameters", {}).get("k")
    return row


def _write_frame(output, filename, rows, columns=None):
    """Write ``rows`` to the CSV ``filename`` under ``output`` and return its path.

    ``rows`` may be a DataFrame or row records. Use ``columns`` when empty
    without a schema, serialize nested values as JSON, and write missing values as NA.
    """
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty and not len(frame.columns):
        frame = pd.DataFrame(columns=columns or BASE_COLUMNS)
    for column in frame:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(
                lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True)
                if isinstance(item, (dict, list, tuple)) else item)
    path = output / filename
    frame.to_csv(path, index=False, encoding="utf-8", na_rep="NA")
    return path


def _table(frame, columns=None, percent=False):
    """Render a small Markdown table without the optional tabulate package."""
    if frame.empty:
        return "No selected configuration or valid result is available."
    frame = frame[[name for name in (columns or frame.columns) if name in frame]]
    maxima = {name: pd.to_numeric(frame[name], errors="coerce").max()
              for name in METRICS if name in frame}
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for _, row in frame.iterrows():
        values = []
        for key, value in row.items():
            if isinstance(value, (dict, list)):
                cell = json.dumps(value, ensure_ascii=False)
            elif pd.isna(value):
                cell = "NA"
            elif isinstance(value, (float, np.floating)):
                cell = f"{100 * value:.2f}" if percent and key in METRICS else f"{value:.5g}"
                if key in maxima and value == maxima[key]:
                    cell = f"**{cell}**"
            else:
                cell = str(value)
            values.append(cell.replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _save(figure, output, name, caption, figures):
    """Save ``figure`` as PNG and PDF under ``output/figures`` and return None.

    Use ``name`` as the file stem and append the paths and ``caption`` to the
    ``figures`` inventory before returning.
    """
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output / "figures" / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)
    figures.append({"name": name, "png": f"figures/{name}.png",
                    "pdf": f"figures/{name}.pdf", "caption": caption})


def _prediction(output, record):
    """Load the checked prediction artifact for ``record`` below ``output``.

    Return a mapping of saved arrays, or None if no prediction was recorded.
    Raise ValueError if a recorded prediction is missing or its hash differs.
    """
    for relative, checksum in record.get("output_hashes", {}).items():
        if str(relative).endswith(".npz") and "predictions" in str(relative):
            path = artifact_path(output, relative)
            if not path.is_file() or digest_file(path) != checksum:
                raise ValueError(f"Invalid prediction artifact: {relative}")
            with np.load(path, allow_pickle=False) as arrays:
                return {name: arrays[name] for name in arrays.files}
    return None


def _selected(selections, records, protocol):
    """Return the completed selection rows for one ``protocol`` as a DataFrame.

    Join ``selections`` to checkpoint ``records`` by configuration ID and keep
    each selection's key and protocol in the returned rows.
    """
    index = {record["config_id"]: record for record in records}
    selected = []
    for key, identifier in selections.get(protocol, {}).items():
        if isinstance(identifier, dict):
            identifier = identifier.get("config_id")
        if identifier in index and index[identifier].get("status") == "completed":
            row = _flatten(index[identifier])
            row["protocol"] = protocol
            row["selection_key"] = key
            selected.append(row)
    return pd.DataFrame(selected)


def _search_completion(plan, records):
    """Count search outcomes by dataset and algorithm and return a DataFrame.

    Use IDs from the frozen ``plan`` and states from ``records``. Planned
    configurations with no record are pending.
    """
    planned = defaultdict(list)
    actual = {record["config_id"]: record for record in records}
    for item in plan:
        if item.get("stage", "search") == "search":
            planned[(item["dataset"], item["algorithm"])].append(item)
    rows = []
    for (dataset, algorithm), items in sorted(planned.items()):
        states = Counter(actual.get(item.get("config_id"), {}).get("status", "pending") for item in items)
        rows.append({"dataset": dataset, "algorithm": algorithm, "planned": len(items),
                     "attempted": sum(states[state] for state in ("completed", "invalid", "failed")),
                     "successful": states["completed"], "invalid": states["invalid"],
                     "failed": states["failed"], "pending": states["pending"]})
    return pd.DataFrame(rows, columns=["dataset", "algorithm", "planned", "attempted", "successful",
                                       "invalid", "failed", "pending"])


def _repeated(records, selections, manifest):
    """Summarize full-run seed repeats around each selected configuration.

    Use ``selections`` for Protocols A and B, ``records`` for observed scores,
    and the ``manifest`` for the planned repeat seeds and mode. Return a
    DataFrame of completion counts and score summaries by selection.
    """
    if manifest.get("mode") != "full":
        return pd.DataFrame(columns=["dataset", "algorithm", "protocol", "planned_seed_count",
                                     "completed_seed_count", "pending_seed_count", "completion_status"])
    repeats = [record for record in records if record.get("stage") == "repeat"]
    index = {record["config_id"]: record for record in records}
    rows = []
    for protocol in ("B", "A"):
        for key, identifier in selections.get(protocol, {}).items():
            identifier = identifier.get("config_id") if isinstance(identifier, dict) else identifier
            selected = index.get(identifier)
            if not selected:
                continue
            cohort = [selected] + [r for r in repeats if r["dataset"] == selected["dataset"]
                      and r["algorithm"] == selected["algorithm"]
                      and r["parameters"] == selected["parameters"]]
            expected = (manifest["config"]["repeat_seeds"] if selected["algorithm"] in
                        {"TANGO", "KNN-SC", "K-means"} else [selected["seed"]])
            attempted_seeds = {r["seed"] for r in cohort}
            completed_seeds = {r["seed"] for r in cohort if r.get("status") == "completed"}
            # Session-specific runtime summaries avoid invalid hardware pooling.
            environments = sorted({r.get("environment_id", "unknown") for r in cohort})
            for environment in environments:
                matching = [r for r in cohort if r.get("environment_id", "unknown") == environment]
                successful = [r for r in matching if r.get("status") == "completed"]
                row = {"dataset": selected["dataset"], "algorithm": selected["algorithm"],
                       "protocol": protocol, "selection_key": key,
                       "selected_config_id": identifier, "parameters": selected["parameters"],
                       "environment_id": environment, "attempted": len(matching),
                       "successful": len(successful), "seeds": [r["seed"] for r in successful],
                       "runtime_comparable_observations": sum(r.get("runtime_comparable", True) for r in successful),
                       "runtime_excluded_observations": sum(not r.get("runtime_comparable", True) for r in successful),
                       "planned_seed_count": len(expected),
                       "completed_seed_count": len(completed_seeds),
                       "completed_seeds_in_environment": len(successful),
                       "pending_seed_count": len(set(expected) - attempted_seeds),
                       "failed_or_invalid_seed_count": len(attempted_seeds - completed_seeds),
                       "completion_status": "complete" if completed_seeds == set(expected) else "partial"}
                for metric in (*METRICS, "Silhouette", "runtime_seconds"):
                    measured = [r for r in successful if metric != "runtime_seconds" or r.get("runtime_comparable", True)]
                    values = [r.get("metrics", {}).get(metric) if metric in METRICS else
                              r.get("internal", {}).get(metric) if metric == "Silhouette" else r.get(metric)
                              for r in measured]
                    values = np.asarray([v for v in values if v is not None], dtype=float)
                    row[f"{metric}_mean"] = float(values.mean()) if len(values) else None
                    row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
                rows.append(row)
    return pd.DataFrame(rows)


def _repeated_table(frame, protocol=None):
    """Format external-score means and sample SD without pooling environments."""
    if frame.empty:
        return "No repeated evaluation is available. Smoke mode does not create a multi-seed cohort."
    chosen = frame.loc[frame["protocol"] == protocol] if protocol else frame
    rows = []
    for _, row in chosen.iterrows():
        presented = {"dataset": row["dataset"], "algorithm": row["algorithm"],
                     "protocol": row["protocol"], "parameters": row["parameters"],
                     "n / expected": f"{row['successful']} / {row['planned_seed_count']}",
                     "environment_id": row["environment_id"],
                     "cohort_status": row["completion_status"]}
        for metric in METRICS:
            mean, std = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
            presented[f"{metric} (%) mean ± SD"] = (
                "NA" if pd.isna(mean) else f"{100*mean:.2f} ± {100*std:.2f}"
                if pd.notna(std) else f"{100*mean:.2f} ± NA (n=1)")
        rows.append(presented)
    return _table(pd.DataFrame(rows))


def _embedding(output, dataset, arrays):
    """Compute a visualization-only PCA embedding from ``arrays["X_scaled"]``.

    Save the embedding and explained-variance ratios for ``dataset`` under
    ``output/embeddings`` and return the two-column embedding.
    """
    path = output / "embeddings" / f"{dataset}_pca.npz"
    X = arrays["X_scaled"]
    # Deterministic full SVD; the visualization never changes clustering input.
    fitted = PCA(n_components=2, svd_solver="full").fit(X)
    embedding = fitted.transform(X)
    np.savez_compressed(path, embedding=embedding, explained_variance_ratio=fitted.explained_variance_ratio_)
    return embedding


def _eda(output, dataset, arrays, embedding, figures):
    """Write exploratory figures for ``dataset`` and return None.

    Use raw features and labels from ``arrays`` and the shared PCA ``embedding``.
    Save to ``output`` and append the figure metadata to ``figures``.
    """
    X, y = arrays["X"], arrays["y"]
    classes, counts = np.unique(y, return_counts=True)
    if dataset == "wine":
        figure, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        axes[0].bar(classes.astype(str), counts, color="#2078b4")
        axes[0].set(title="Wine class distribution", xlabel="Class", ylabel="Samples")
        axes[1].vlines(np.arange(X.shape[1]), X.min(axis=0), X.max(axis=0), color="#e47c24")
        axes[1].set(yscale="log", title="Raw feature ranges (log scale)", xlabel="Feature index", ylabel="Raw value")
        image = axes[2].imshow(np.nan_to_num(np.corrcoef(X, rowvar=False)), vmin=-1, vmax=1, cmap="coolwarm")
        axes[2].set(title="Wine feature correlations", xlabel="Feature index", ylabel="Feature index")
        figure.colorbar(image, ax=axes[2], label="Pearson correlation")
        caption = "Wine: class counts, raw chemical-feature scales and correlations; scaling uses all 13 features."
    else:
        figure, axes = plt.subplots(2, 6, figsize=(14, 4.8))
        digit_axes = [axes[row, column] for row in range(2) for column in range(5)]
        for digit, ax in zip(classes, digit_axes):
            sample = X[np.flatnonzero(y == digit)[0]].reshape(8, 8)
            ax.imshow(sample, cmap="gray_r", vmin=0, vmax=16)
            ax.set_title(f"Digit {digit}")
            ax.axis("off")
        axes[0, 5].bar(classes.astype(str), counts, color="#2078b4")
        axes[0, 5].set(title="Class counts", xlabel="Digit", ylabel="Samples")
        axes[1, 5].hist(X.ravel(), bins=np.arange(18) - .5, color="#e47c24")
        axes[1, 5].set(title="Pixel values", xlabel="Value", ylabel="Frequency")
        caption = "Full UCI Optdigits: first source-order sample per class, class distribution and raw pixel histogram."
    _save(figure, output, f"01_{dataset}_overview", caption, figures)
    figure, ax = plt.subplots(figsize=(5.4, 4.4))
    points = ax.scatter(*embedding.T, c=y, cmap="tab10", s=7, alpha=.7)
    ax.set(title=f"{dataset}: ground truth on shared PCA", xlabel="PC1", ylabel="PC2")
    figure.colorbar(points, ax=ax, label="Class")
    _save(figure, output, f"01_{dataset}_pca", "PCA fitted to Min-Max features for visualization only; 2D overlap does not establish high-dimensional overlap.", figures)


def _performance(output, dataset, selected, figures):
    """Write external score plots for one ``dataset`` and return None.

    ``selected`` maps protocols to selected configurations with all three
    scores. Save the plots under ``output`` and register them in ``figures``.
    """
    for protocol, frame in selected.items():
        if frame.empty:
            continue
        frame = frame.loc[frame["dataset"] == dataset]
        if frame.empty:
            continue
        figure, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(frame))
        for i, metric in enumerate(METRICS):
            values = pd.to_numeric(frame.get(metric, pd.Series(np.nan, index=frame.index)), errors="coerce")
            ax.bar(x + (i - 1) * .25, 100 * values, width=.25, label=metric, color=COLORS[metric])
        ax.set(xticks=x, xticklabels=frame["algorithm"], ylabel="External score (%)",
               title=f"{dataset} — Protocol {protocol}, selection seed")
        ax.legend()
        _save(figure, output, f"02_{dataset}_protocol_{protocol}",
              "Selection-stage scores from each protocol's same selected configuration; ARI/NMI/ACC are not selected independently.", figures)


def _curves(output, dataset, frame, selections, figures):
    """Plot TANGO sensitivity and compression against k for ``dataset``.

    Use search rows from ``frame`` and mark candidates identified by
    ``selections``. Save generated figures under ``output``, append their
    metadata to ``figures``, and return None.
    """
    if frame.empty or not {"algorithm", "dataset", "stage"}.issubset(frame):
        return
    tango = frame.loc[(frame["dataset"] == dataset) & (frame["algorithm"] == "TANGO") &
                      (frame["stage"] == "search")].sort_values("k")
    if tango.empty:
        return
    figure, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, metric in zip(axes.flat, (*METRICS, "Silhouette")):
        values = pd.to_numeric(tango.get(metric, pd.Series(np.nan, index=tango.index)), errors="coerce")
        ax.plot(tango["k"], values * (100 if metric in METRICS else 1), ".-", color=COLORS.get(metric, "#8055a5"))
        estimated = metric == "Silhouette" and tango.get("silhouette_estimated", pd.Series(False, index=tango.index)).fillna(False).any()
        ax.set(title=f"{metric} (fixed-sample estimate)" if estimated else metric,
               xlabel="Neighborhood size k", ylabel="Score (%)" if metric in METRICS else "Silhouette")
        if tango["k"].max() > tango["k"].min():
            ax.set_xlim(tango["k"].min(), tango["k"].max())
        for protocol, color in (("A", "#c33138"), ("B", "#222222")):
            identifier = selections.get(protocol, {}).get(f"{dataset}/TANGO")
            match = tango.loc[tango["config_id"] == identifier]
            if len(match):
                ax.axvline(match.iloc[0]["k"], label=f"Protocol {protocol}", color=color, ls="--", lw=1)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    _save(figure, output, f"03_{dataset}_sensitivity", "Single-seed k sweep; failed/invalid scores remain missing, with no uncertainty bands. See search_completion.csv for pending k values.", figures)
    figure, axes = plt.subplots(2, 2, figsize=(10, 6))
    candidates = [("n_modes", "Modes / sub-clusters"), ("dependency_breaking_ratio", "Removed / original dependencies"),
                  ("compression_ratio", "q / n"), ("runtime_seconds", "Clustering runtime (s)")]
    for ax, (field, label) in zip(axes.flat, candidates):
        alternatives = {"n_modes": ("number_of_modes", "n_subclusters"),
                        "dependency_breaking_ratio": (), "compression_ratio": ()}
        source = next((name for name in (field, *alternatives.get(field, ())) if name in tango), None)
        if source:
            values = pd.to_numeric(tango[source], errors="coerce")
            if field == "runtime_seconds" and "runtime_comparable" in tango:
                values = values.where(tango["runtime_comparable"].fillna(True))
            ax.plot(tango["k"], values, ".-", color="#2078b4")
        ax.set(xlabel="Neighborhood size k", ylabel=label, title=label)
        if tango["k"].max() > tango["k"].min():
            ax.set_xlim(tango["k"].min(), tango["k"].max())
    _save(figure, output, f"06_{dataset}_compression", "Measured mode counts, dependency cuts, vertex compression and clustering runtime; explicitly documented interrupted-runtime IDs are omitted only from the runtime curve. Associations are descriptive, not causal.", figures)


def _matched_labels(y, labels):
    """Align predicted ``labels`` to the classes in ``y`` for visualization.

    Return integer color labels using Hungarian matching on non-noise samples.
    Keep noise at -1 and give unmatched clusters distinct labels above the
    ground-truth class range.
    """
    mask = labels != -1
    result = np.full(labels.shape, -1, dtype=int)
    if mask.any():
        true, predicted = np.unique(y[mask]), np.unique(labels[mask])
        table = contingency_matrix(y[mask], labels[mask])
        rows, columns = linear_sum_assignment(table, maximize=True)
        for row, column in zip(rows, columns):
            result[labels == predicted[column]] = true[row]
        # Unmatched predicted groups get distinct colors beyond class labels.
        for offset, label in enumerate(predicted):
            if not np.any(result[labels == label] >= 0):
                result[labels == label] = int(np.max(y)) + 1 + offset
    return result


def _class_diagnostics(y, labels, sub_labels=None):
    """Describe class mixing and indivisible sub-clusters after selection only.

    Cross-class co-cluster pairs count unordered point pairs with different true
    classes sharing a non-noise predicted cluster. The normalized rate divides
    by every possible pair between the two true classes. Mode-subcluster purity
    is the independently assigned majority-label accuracy ceiling: it is an
    upper bound for aggregation without splitting, not Hungarian ACC itself.
    """
    y, labels = np.asarray(y), np.asarray(labels)
    if y.ndim != 1 or y.shape != labels.shape or not len(y):
        raise ValueError("Class diagnostics require matching nonempty label vectors")
    classes = np.unique(y)
    predicted = np.unique(labels)
    table = contingency_matrix(y, labels)
    matched = _matched_labels(y, labels)
    nonnoise = predicted != -1
    class_rows, mixing_rows, contingency_rows = [], [], []
    sub_table = None
    quality = None
    if sub_labels is not None:
        sub_labels = np.asarray(sub_labels)
        if sub_labels.shape != y.shape:
            raise ValueError("Sub-cluster labels must cover every evaluated sample")
        sub_table = contingency_matrix(y, sub_labels)
        nonzero_classes = (sub_table > 0).sum(axis=0)
        mixed = nonzero_classes > 1
        quality = {"n_subclusters": int(sub_table.shape[1]),
                   "subcluster_purity": float(sub_table.max(axis=0).sum() / len(y)),
                   "subcluster_majority_accuracy_upper_bound": float(sub_table.max(axis=0).sum() / len(y)),
                   "n_mixed_subclusters": int(mixed.sum()),
                   "mixed_subcluster_fraction": float(mixed.mean()),
                   "mixed_subcluster_point_fraction": float(sub_table[:, mixed].sum() / len(y))}
    for row, actual_class in enumerate(classes):
        counts = table[row, nonnoise]
        total = int((y == actual_class).sum())
        correct = int(np.sum((y == actual_class) & (matched == actual_class)))
        class_rows.append({"true_class": int(actual_class), "n_samples": total,
                           "hungarian_matched_correct": correct,
                           "matched_class_accuracy": float(correct / total),
                           "n_noise_samples": int(np.sum((y == actual_class) & (labels == -1))),
                           "n_final_nonnoise_clusters_containing_class": int(np.count_nonzero(counts)),
                           "largest_final_cluster_class_share": float(counts.max() / total) if len(counts) else 0.,
                           "n_subclusters_containing_class": int(np.count_nonzero(sub_table[row])) if sub_table is not None else None})
        for column, predicted_cluster in enumerate(predicted):
            if not table[row, column]:
                continue
            matched_value = int(matched[np.flatnonzero(labels == predicted_cluster)[0]])
            contingency_rows.append({"true_class": int(actual_class),
                                     "predicted_cluster": int(predicted_cluster),
                                     "hungarian_matched_class": matched_value,
                                     "n_samples": int(table[row, column])})
        for other in range(row + 1, len(classes)):
            pair_count = int(np.dot(table[row, nonnoise], table[other, nonnoise]))
            if not pair_count:
                continue
            possible = int((y == actual_class).sum() * (y == classes[other]).sum())
            mixing_rows.append({"class_a": int(actual_class), "class_b": int(classes[other]),
                                "co_cluster_cross_class_pairs": pair_count,
                                "possible_cross_class_pairs": possible,
                                "co_cluster_cross_class_pair_rate": float(pair_count / possible)})
    return class_rows, mixing_rows, contingency_rows, quality


def _write_class_analysis(output, selected_records):
    """Create selected-partition diagnostics; no class information tunes a run."""
    rows = {"class_analysis": [], "class_mixing": [], "matched_contingency": [], "subcluster_quality": []}
    observations = []
    for protocol, records in selected_records.items():
        for record in records:
            dataset_path = output / "datasets" / f"{record['dataset']}.npz"
            if not dataset_path.is_file():
                continue
            with np.load(dataset_path, allow_pickle=False) as arrays:
                y = arrays["y"]
            prediction = _prediction(output, record)
            if prediction is None:
                continue
            classes, mixing, contingency, quality = _class_diagnostics(
                y, prediction["labels"], prediction.get("sub_labels"))
            identity = {"dataset": record["dataset"], "protocol": protocol,
                        "algorithm": record["algorithm"], "config_id": record["config_id"]}
            for name, values in (("class_analysis", classes), ("class_mixing", mixing),
                                 ("matched_contingency", contingency)):
                rows[name].extend({**identity, **row} for row in values)
            if quality is not None:
                rows["subcluster_quality"].append({**identity, **quality,
                    "final_hungarian_ACC": record.get("metrics", {}).get("ACC")})
            if record["algorithm"] != "TANGO":
                continue
            text = f"- {record['dataset']}, Protocol {protocol}, TANGO: "
            if mixing:
                most = max(mixing, key=lambda row: row["co_cluster_cross_class_pairs"])
                text += (f"classes {most['class_a']} and {most['class_b']} have the largest observed cross-class "
                         f"co-cluster pair count ({most['co_cluster_cross_class_pairs']:,} pairs, "
                         f"{100*most['co_cluster_cross_class_pair_rate']:.2f}% of all possible pairs between those classes). ")
            else:
                text += "No different-class point pair shares a final cluster. "
            fragmented = sorted(classes, key=lambda row: (-row["n_final_nonnoise_clusters_containing_class"], row["true_class"]))
            split = fragmented[0]
            text += (f"Class {split['true_class']} occupies {split['n_final_nonnoise_clusters_containing_class']} final "
                     f"clusters, with {100*split['largest_final_cluster_class_share']:.2f}% of that class in its largest cluster; "
                     f"its matched correct count is {split['hungarian_matched_correct']}/{split['n_samples']}. ")
            if quality is not None:
                text += (f"Before aggregation, {quality['n_mixed_subclusters']}/{quality['n_subclusters']} mode-centered "
                         f"sub-clusters mix classes; {100*quality['mixed_subcluster_point_fraction']:.2f}% of points lie in them. "
                         f"Independent majority labels give an ACC ceiling of {100*quality['subcluster_majority_accuracy_upper_bound']:.2f}%, "
                         f"compared with final Hungarian ACC {100*record['metrics']['ACC']:.2f}%. "
                         "This ceiling allows a separate class assignment per sub-cluster and is not Hungarian accuracy. ")
            text += "These post-hoc counts describe partition disagreements and do not identify their cause."
            observations.append(text)
    identity_columns = ["dataset", "protocol", "algorithm", "config_id"]
    empty_columns = {
        "class_analysis": ["true_class", "n_samples", "hungarian_matched_correct", "matched_class_accuracy",
                           "n_noise_samples", "n_final_nonnoise_clusters_containing_class",
                           "largest_final_cluster_class_share", "n_subclusters_containing_class"],
        "class_mixing": ["class_a", "class_b", "co_cluster_cross_class_pairs", "possible_cross_class_pairs",
                         "co_cluster_cross_class_pair_rate"],
        "matched_contingency": ["true_class", "predicted_cluster", "hungarian_matched_class", "n_samples"],
        "subcluster_quality": ["n_subclusters", "subcluster_purity", "subcluster_majority_accuracy_upper_bound",
                               "n_mixed_subclusters", "mixed_subcluster_fraction", "mixed_subcluster_point_fraction",
                               "final_hungarian_ACC"],
    }
    files = [_write_frame(output, f"{name}.csv", values, columns=identity_columns + empty_columns[name])
             for name, values in rows.items()]
    return files, observations


def _partitions(output, dataset, arrays, embedding, selected_records, figures):
    """Write PCA views of saved partitions for ``dataset`` and return None.

    ``arrays`` supplies the ground truth, ``embedding`` the shared positions,
    and ``selected_records`` the protocol-to-checkpoint mapping. Read predictions
    from ``output`` and register generated figures in ``figures``.
    """
    y = arrays["y"]
    for protocol, records in selected_records.items():
        records = [record for record in records if record["dataset"] == dataset]
        if not records:
            continue
        figure, axes = plt.subplots(1, len(records) + 1, figsize=(3.3 * (len(records) + 1), 3.5), squeeze=False)
        panels = [("Ground truth", y)]
        for record in records:
            prediction = _prediction(output, record)
            if prediction is not None:
                panels.append((record["algorithm"], _matched_labels(y, prediction["labels"])))
        for ax, (name, labels) in zip(axes.flat, panels):
            ax.scatter(*embedding.T, c=labels, cmap="tab20", vmin=-1, vmax=max(19, int(np.max(y))), s=5, alpha=.65)
            ax.set(title=name, xlabel="PC1", ylabel="PC2")
        for ax in list(axes.flat)[len(panels):]:
            ax.axis("off")
        _save(figure, output, f"04_{dataset}_protocol_{protocol}_partitions", "One shared PCA embedding for all partitions. Hungarian color matching is evaluation only; clustering uses every original feature.", figures)
        tango = next((r for r in records if r["algorithm"] == "TANGO"), None)
        if tango is None:
            continue
        prediction = _prediction(output, tango)
        if prediction is None:
            continue
        labels = prediction["labels"]
        table = contingency_matrix(y, labels)
        figure, ax = plt.subplots(figsize=(5.6, 4.5))
        image = ax.imshow(table, cmap="Blues", aspect="auto")
        ax.set(title=f"{dataset} TANGO Protocol {protocol}", xlabel="Predicted cluster ID", ylabel="Ground-truth class")
        ax.set_xticks(range(len(np.unique(labels))), np.unique(labels))
        ax.set_yticks(range(len(np.unique(y))), np.unique(y))
        figure.colorbar(image, ax=ax, label="Samples")
        _save(figure, output, f"07_{dataset}_protocol_{protocol}_contingency", "Cluster-class contingency counts. Splits and merges describe partition disagreement, not supervised classification errors.", figures)
        if dataset == "optdigits":
            disagreement = np.flatnonzero(_matched_labels(y, labels) != y)[:12]
            if len(disagreement):
                figure, axes = plt.subplots(2, 6, figsize=(10, 3.6))
                for ax, index in zip(axes.flat, disagreement):
                    ax.imshow(arrays["X"][index].reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
                    ax.set_title(f"Class {y[index]}, cluster {labels[index]}", fontsize=8)
                    ax.axis("off")
                for ax in list(axes.flat)[len(disagreement):]:
                    ax.axis("off")
                _save(figure, output, f"07_{dataset}_protocol_{protocol}_disagreements", "First source-order digits whose Hungarian-matched cluster differs from class; examples were selected after clustering and do not tune parameters.", figures)
        if not {"leaders", "parents", "modes", "sub_labels"}.issubset(prediction):
            continue
        leaders, parents = prediction["leaders"], prediction["parents"]
        indices = np.flatnonzero((leaders >= 0) & (leaders != np.arange(len(leaders))))
        limit = 700 if dataset == "optdigits" else len(indices)
        shown = indices[np.linspace(0, len(indices) - 1, min(limit, len(indices)), dtype=int)] if len(indices) else indices
        removed = shown[parents[shown] != leaders[shown]]
        figure, axes = plt.subplots(1, 5, figsize=(17, 3.4))
        for ax in axes:
            ax.set(xlabel="PC1", ylabel="PC2")
        for ax, edges, title, color in ((axes[0], shown, "Initial dependencies", "#777777"),
                                      (axes[1], removed, "Removed dependencies", "#c33138")):
            ax.scatter(*embedding.T, c="#bbbbbb", s=3, alpha=.5)
            if len(edges):
                ax.add_collection(LineCollection(np.stack((embedding[edges], embedding[leaders[edges]]), axis=1), colors=color, linewidths=.6, alpha=.7))
            ax.set_title(title)
        modes = np.asarray(prediction["modes"], dtype=int)
        axes[2].scatter(*embedding.T, c="#bbbbbb", s=3)
        axes[2].scatter(*embedding[modes].T, marker="*", c="#c33138", s=65, label="Detected modes")
        axes[2].set_title(f"Detected modes (q={len(modes)})")
        axes[2].legend(fontsize=7)
        axes[3].scatter(*embedding.T, c=prediction["sub_labels"], cmap="tab20", s=4)
        axes[3].set_title("Mode-centered sub-clusters")
        axes[4].scatter(*embedding.T, c=_matched_labels(y, labels), cmap="tab20", s=4)
        axes[4].set_title("Final partition")
        _save(figure, output, f"05_{dataset}_protocol_{protocol}_modes", f"TANGO stages on shared PCA; graph shows {len(shown)} of {len(indices)} original dependencies (deterministic edge subsample for readability).", figures)


def _runtime(output, records, figures):
    """Plot eligible search timings and measured TANGO stage breakdowns.

    Group completed ``records`` by dataset and recorded environment. Store
    plots under ``output``, update the ``figures`` inventory, and return None.
    """
    actual = [r for r in records if r.get("stage") == "search" and r.get("status") == "completed"
              and r.get("runtime_comparable", True)]
    groups = defaultdict(list)
    for record in actual:
        groups[(record["dataset"], record.get("environment_id", "unknown"))].append(record)
    for (dataset, environment), cohort in groups.items():
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        algorithms = sorted({r["algorithm"] for r in cohort})
        means = [np.mean([r["runtime_seconds"] for r in cohort if r["algorithm"] == algorithm]) for algorithm in algorithms]
        axes[0].bar(algorithms, means, color="#2078b4")
        axes[0].set(title="Mean candidate clustering runtime", ylabel="Seconds")
        axes[0].tick_params(axis="x", rotation=20)
        stages = defaultdict(list)
        for record in cohort:
            if record["algorithm"] == "TANGO":
                for stage, seconds in record.get("stage_timings", {}).items():
                    if stage != "total":
                        stages[stage].append(seconds)
        names = sorted(stages)
        axes[1].bar(names, [np.mean(stages[name]) for name in names], color="#e47c24")
        axes[1].set(title="TANGO measured stage means", ylabel="Seconds")
        axes[1].tick_params(axis="x", rotation=30)
        _save(figure, output, f"08_{dataset}_{environment[:10]}_runtime", "Algorithm time excludes loading, metrics, visualization and tracking. Explicit interrupted-runtime IDs in runtime_events.json are excluded; raw wall times remain saved. Candidate means use different parameter grids; hardware environments are shown separately.", figures)


def generate_artifacts(output):
    """Generate auditable EXP06 artifacts from an existing output directory.

    Parameters
    ----------
    output : str or pathlib.Path
        Directory containing manifest, checkpoints, datasets and selections.

    Returns
    -------
    dict
        Relative file list, figure captions, observed state counts and SHA256
        hashes. The caller controls the enclosing provenance manifest.
    """
    output = Path(output)
    manifest = _read(output / "manifest.json")
    if not manifest:
        raise FileNotFoundError(f"Missing EXP06 manifest: {output / 'manifest.json'}")
    for directory in ("figures", "tables", "embeddings"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    records = []
    runtime_events = _read(output / "runtime_events.json", {})
    runtime_exclusions = {event["config_id"]: event.get("reason", "Declared runtime interruption")
                          for event in runtime_events.get("exclude_from_runtime_comparison", [])}
    identifiers = manifest.get("active_configuration_ids", [])
    if not identifiers:
        identifiers = [path.stem for path in sorted((output / "configurations").glob("*.json"))]
    for identifier in identifiers:
        record = _read(output / "configurations" / f"{identifier}.json")
        if record is not None:
            if record.get("status") == "completed":
                for relative, checksum in record.get("output_hashes", {}).items():
                    path = artifact_path(output, relative)
                    if not path.is_file() or digest_file(path) != checksum:
                        raise ValueError(f"Corrupt completed artifact: {relative}")
            record["runtime_comparable"] = identifier not in runtime_exclusions
            record["runtime_exclusion_reason"] = runtime_exclusions.get(identifier)
            records.append(record)
    selections = _read(output / "selections.json", {"A": {}, "B": {}})
    frame = pd.DataFrame([_flatten(record) for record in records])
    selected = {protocol: _selected(selections, records, protocol) for protocol in ("A", "B")}
    files = [_write_frame(output, "all_runs.csv", frame)]
    selection_states = []
    for item in manifest.get("plan", []):
        if item.get("stage", "search") != "search":
            continue
        group = f"{item['dataset']}/{item['algorithm']}"
        if any(row["selection_key"] == group for row in selection_states):
            continue
        locked = group in selections.get("locked_groups", [])
        selection_states.append({"selection_key": group, "dataset": item["dataset"],
                                 "algorithm": item["algorithm"],
                                 "protocol_A_config_id": selections.get("A", {}).get(group),
                                 "protocol_B_config_id": selections.get("B", {}).get(group),
                                 "selection_status": "pending_search" if not locked else
                                     "selected" if selections.get("B", {}).get(group) else "no_eligible_candidate"})
    files.append(_write_frame(output, "selection_status.csv", selection_states))
    for protocol, name in (("A", "best_case_results.csv"), ("B", "label_free_results.csv")):
        presented = selected[protocol].copy()
        for metric in METRICS:
            if metric in presented:
                presented[f"{metric}_percent"] = pd.to_numeric(presented[metric], errors="coerce") * 100
        files.append(_write_frame(output, name, presented))
    gaps = []
    if not selected["A"].empty and not selected["B"].empty:
        for _, left in selected["A"].iterrows():
            matches = selected["B"].loc[(selected["B"]["dataset"] == left["dataset"]) & (selected["B"]["algorithm"] == left["algorithm"])]
            if matches.empty:
                continue
            right = matches.iloc[0]
            gap = {"dataset": left["dataset"], "algorithm": left["algorithm"], "stage": "search",
                   "oracle_config_id": left["config_id"], "label_free_config_id": right["config_id"],
                   "oracle_parameters": left["parameters"], "label_free_parameters": right["parameters"]}
            for metric in METRICS:
                gap[f"oracle_{metric}"] = left.get(metric)
                gap[f"label_free_{metric}"] = right.get(metric)
                gap[f"{metric}_gap"] = left.get(metric, np.nan) - right.get(metric, np.nan)
                gap[f"{metric}_gap_percentage_points"] = 100 * gap[f"{metric}_gap"]
            gaps.append(gap)
    diagnostic_rows = [{"config_id": r["config_id"], "dataset": r["dataset"], "stage": r.get("stage"),
                        "parameters": r["parameters"], "seed": r["seed"], "status": r["status"], **r.get("diagnostics", {})}
                       for r in records if r["algorithm"] == "TANGO"]
    files.append(_write_frame(output, "tango_diagnostics.csv", diagnostic_rows))
    runtimes = [{"config_id": r["config_id"], "dataset": r["dataset"], "algorithm": r["algorithm"],
                 "environment_id": r.get("environment_id"), "stage": r.get("stage"),
                 "runtime_seconds": r.get("runtime_seconds"),
                 "runtime_comparable": r["runtime_comparable"],
                 "runtime_exclusion_reason": r["runtime_exclusion_reason"],
                 **r.get("stage_timings", {})} for r in records]
    files.append(_write_frame(output, "runtime_breakdown.csv", runtimes))
    efficiency = []
    tuning = defaultdict(list)
    for record in records:
        if record.get("stage") == "search":
            tuning[(record["dataset"], record["algorithm"], record.get("environment_id"))].append(record)
    for (dataset, algorithm, environment), cohort in sorted(tuning.items()):
        values = [r["runtime_seconds"] for r in cohort if r.get("runtime_seconds") is not None]
        comparable = [r["runtime_seconds"] for r in cohort if r.get("runtime_seconds") is not None
                      and r.get("runtime_comparable", True)]
        efficiency.append({"dataset": dataset, "algorithm": algorithm, "environment_id": environment,
                           "attempted_candidates": len(cohort),
                           "successful_candidates": sum(r.get("status") == "completed" for r in cohort),
                           "algorithm_search_seconds": float(sum(values)) if values else None,
                           "raw_wall_time_sum_seconds": float(sum(values)) if values else None,
                           "raw_candidate_runtime_mean_seconds": float(np.mean(values)) if values else None,
                           "comparable_search_seconds": float(sum(comparable)) if comparable else None,
                           "candidate_runtime_mean_seconds": float(np.mean(comparable)) if comparable else None,
                           "comparable_candidate_runtime_mean_seconds": float(np.mean(comparable)) if comparable else None,
                           "excluded_runtime_count": sum(not r.get("runtime_comparable", True) for r in cohort),
                           "peak_memory_bytes": None,
                           "runtime_scope": "clustering only; excludes data, metrics, rendering, tracking"})
    files.append(_write_frame(output, "computational_efficiency.csv", efficiency))
    failures = [_flatten(r) for r in records if r.get("status") in {"invalid", "failed"}]
    files.append(_write_frame(output, "failed_configurations.csv", failures))
    completion = _search_completion(manifest.get("plan", []), records)
    files.append(_write_frame(output, "search_completion.csv", completion))
    repeated = _repeated(records, selections, manifest)
    files.append(_write_frame(output, "repeated_results.csv", repeated))
    if not repeated.empty:
        for _, left in repeated.loc[repeated["protocol"] == "A"].iterrows():
            matches = repeated.loc[(repeated["protocol"] == "B") &
                (repeated["dataset"] == left["dataset"]) &
                (repeated["algorithm"] == left["algorithm"]) &
                (repeated["environment_id"] == left["environment_id"])]
            if matches.empty:
                continue
            right = matches.iloc[0]
            gap = {"dataset": left["dataset"], "algorithm": left["algorithm"],
                   "stage": "repeat", "environment_id": left["environment_id"],
                   "oracle_config_id": left["selected_config_id"],
                   "label_free_config_id": right["selected_config_id"],
                   "oracle_parameters": left["parameters"],
                   "label_free_parameters": right["parameters"],
                   "oracle_successful_seeds": left["successful"],
                   "label_free_successful_seeds": right["successful"],
                   "complete_repeated_evaluation": left["completion_status"] == right["completion_status"] == "complete"}
            for metric in METRICS:
                first, second = left[f"{metric}_mean"], right[f"{metric}_mean"]
                gap[f"oracle_{metric}"] = first
                gap[f"label_free_{metric}"] = second
                gap[f"{metric}_gap"] = first - second if pd.notna(first) and pd.notna(second) else None
                gap[f"{metric}_gap_percentage_points"] = (100 * gap[f"{metric}_gap"]
                                                          if gap[f"{metric}_gap"] is not None else None)
            gaps.append(gap)
    files.append(_write_frame(output, "parameter_selection_gap.csv", gaps))
    figures = []
    characteristics = []
    selected_records = {protocol: [r for r in records if r["config_id"] in set(selected[protocol].get("config_id", []))]
                        for protocol in ("A", "B")}
    class_files, class_observations = _write_class_analysis(output, selected_records)
    files.extend(class_files)
    for path in sorted((output / "datasets").glob("*.npz")):
        dataset = path.stem
        with np.load(path, allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        if not {"X", "X_scaled", "y"}.issubset(arrays):
            continue
        X, y = arrays["X"], arrays["y"]
        characteristics.append({"dataset": dataset, "samples": len(X), "features": X.shape[1],
                                "classes": len(np.unique(y)), "preprocessing": "Min-Max [0,1]",
                                "duplicate_samples": len(X) - len(np.unique(X, axis=0)),
                                "constant_features": int(np.count_nonzero(np.ptp(X, axis=0) == 0))})
        embedding = _embedding(output, dataset, arrays)
        _eda(output, dataset, arrays, embedding, figures)
        _performance(output, dataset, selected, figures)
        _curves(output, dataset, frame, selections, figures)
        _partitions(output, dataset, arrays, embedding, selected_records, figures)
    files.append(_write_frame(output, "dataset_characteristics.csv", characteristics))
    _runtime(output, records, figures)
    save_json(output / "figures" / "captions.json", figures)
    counts = Counter(r.get("status", "unknown") for r in records)
    record_ids = {r["config_id"] for r in records}
    counts["search_pending"] = sum(item.get("stage", "search") == "search" and item.get("config_id") not in record_ids
                                   for item in manifest.get("plan", []))
    counts["repeat_pending"] = sum(item.get("stage") == "repeat" and item.get("config_id") not in record_ids
                                   for item in manifest.get("plan", []))
    counts["pending"] = counts["search_pending"] + counts["repeat_pending"]
    for stage in ("search", "repeat"):
        for status in ("completed", "invalid", "failed"):
            counts[f"{stage}_{status}"] = sum(r.get("stage") == stage and r.get("status") == status for r in records)
    _summary(output, manifest, records, selected, repeated, completion, figures, counts, class_observations)
    _ieee_report(output, manifest, selected, completion, repeated)
    files.extend([output / "summary.md", output / "ieee_summary.md", output / "figures" / "captions.json"])
    if (output / "runtime_events.json").is_file():
        files.append(output / "runtime_events.json")
    files.extend(path for directory in ("figures", "embeddings", "tables") for path in (output / directory).glob("*") if path.is_file())
    files = sorted(set(files))
    relative = [path.relative_to(output).as_posix() for path in files]
    return {"files": relative, "figures": figures, "counts": dict(counts),
            "artifact_hashes": {name: digest_file(output / name) for name in relative}}


def _summary(output, manifest, records, selected, repeated, completion, figures, counts, class_observations):
    """Write the EXP06 summary Markdown to ``output`` and return None.

    Use the ``manifest`` and ``records`` for run context, ``selected`` and
    ``repeated`` for results, and ``completion`` and ``counts`` for execution
    coverage. Include ``class_observations`` and reference the saved ``figures``.
    """
    mode = manifest.get("mode", "unknown")
    complete = bool(_read(output / "selections.json", {}).get("complete_search", False))
    full_complete = (mode == "full" and complete and counts.get("repeat_pending", 0) == 0
                     and counts.get("repeat_failed", 0) == 0 and counts.get("repeat_invalid", 0) == 0)
    lines = ["# EXP06 — Evaluation on New Real-World Datasets", "",
             f"Execution mode: **{mode}**. Search status: **{'complete' if complete else 'partial / pending'}**. "
             "Smoke outputs are pipeline evidence and are not final benchmark conclusions.", "",
             f"Full experiment status: **{'complete; any mathematically invalid search cases remain reported' if full_complete else 'not completed / partial evidence'}**. "
             "A completed smoke grid does not satisfy the full benchmark requirement.", "",
             "Wine and full UCI Optdigits extend the original paper benchmark; these are not supervised held-out test sets. "
             "All clustering uses full featurewise Min-Max representations (13 and 64 dimensions), with known C=3 and C=10. "
             "PCA is visualization only.", "", "## Search completion", "", _table(completion), "",
             f"Recorded states (search and repeat): {json.dumps(dict(counts), sort_keys=True)}.", "",
             "## Protocol B — Label-free Hyperparameter Selection with Known Cluster Count", "",
             "Selection uses Silhouette and fixed configuration order; DBSCAN requires at least 90% non-noise coverage. "
             "Optdigits Silhouette is an estimate using up to 2,000 fixed, unlabelled sampled indices shared by all methods; "
             "Wine uses all 178 samples. Noise removal intersects the same fixed indices for DBSCAN. "
             "The selection is persisted before external labels are scored. ARI/NMI include all noise samples as a group; "
             "Hungarian ACC excludes noise from matching and divides by the full sample count.", ""]
    columns = ["dataset", "algorithm", "parameters", *METRICS, "Silhouette", "silhouette_estimated",
               "n_silhouette_samples", "coverage", "runtime_seconds", "runtime_comparable"]
    for dataset in sorted({r["dataset"] for r in records}):
        subset = selected["B"]
        lines += [f"### {dataset}", "", "Table: selected B scores; external metrics shown as percentages.", "",
                  _table(subset.loc[subset["dataset"] == dataset] if not subset.empty else subset, columns, percent=True), ""]
    lines += ["## Protocol A — Best observed / oracle", "",
              "Selection uses ARI, then NMI, ACC and fixed order, on the same eligible candidate pool as B. "
              "This label-informed selection is not held-out evaluation or a global optimum.", ""]
    for dataset in sorted({r["dataset"] for r in records}):
        subset = selected["A"]
        lines += [f"### {dataset}", "", "Table: selected A scores; external metrics shown as percentages.", "",
                  _table(subset.loc[subset["dataset"] == dataset] if not subset.empty else subset, columns, percent=True), ""]
    lines += ["## Repeated evaluation", "",
              "Configurations are locked at selection seed 42, then evaluated over the predeclared seeds. "
              "Repeated scores do not reselect hyperparameters. One observed value has no estimated standard deviation. "
              "Means and sample standard deviations retain environment IDs; n counts successful observations "
              "within that environment, while expected is the predeclared cohort size. Deterministic methods have "
              "one observation and no estimated standard deviation.", "", _repeated_table(repeated), "",
              "## Observations supported by recorded runs", ""]
    if mode != "full":
        lines += ["Repeated evaluation is not planned in smoke mode; the empty repeated table does not count as completed multi-seed evidence.", ""]
    missing = [key for key in _read(output / "selections.json", {}).get("locked_groups", [])
               if not _read(output / "selections.json", {}).get("B", {}).get(key)]
    if missing:
        lines += [f"No eligible candidate exists in the executed grid for: {', '.join(missing)}. "
                  "These methods have no selected score row; successful estimator execution is distinct from selection eligibility.", ""]
    for dataset in sorted({r["dataset"] for r in records}):
        for protocol in ("A", "B"):
            subset = selected[protocol]
            subset = subset.loc[subset["dataset"] == dataset] if not subset.empty else subset
            if subset.empty or "ARI" not in subset:
                lines += [f"- {dataset}, protocol {protocol}: selection/results pending."]
                continue
            scored = subset.loc[pd.to_numeric(subset["ARI"], errors="coerce").notna()]
            if scored.empty:
                continue
            best = scored.loc[pd.to_numeric(scored["ARI"]).idxmax()]
            tango = scored.loc[scored["algorithm"] == "TANGO"]
            text = f"- {dataset}, protocol {protocol}: highest observed selected ARI is {best['algorithm']} ({100 * best['ARI']:.2f}%)."
            if not tango.empty:
                row = tango.iloc[0]
                text += f" TANGO obtains ARI {100 * row['ARI']:.2f}%, k={row.get('k')}, Silhouette={row.get('Silhouette'):.5g}."
                text += " This describes the executed scope; it does not prove universal superiority."
            lines.append(text)
        tango_search = [r for r in records if r["dataset"] == dataset and r["algorithm"] == "TANGO"
                        and r.get("stage") == "search" and r.get("metrics", {}).get("ARI") is not None]
        if tango_search:
            best_ari = max(r["metrics"]["ARI"] for r in tango_search)
            stable = sorted(r["parameters"]["k"] for r in tango_search if r["metrics"]["ARI"] >= best_ari - .02)
            lines += [f"- {dataset}: evaluated k values within 2 percentage points of its best observed TANGO ARI: {stable}. "
                      "This post-hoc descriptive region does not tune Protocol B and does not establish C.5 stability outside the executed grid."]
    lines += ["", "## Research questions — observed evidence", ""]
    lines += _research_findings(output, manifest, records, selected, completion)
    runtime_events = _read(output / "runtime_events.json", {})
    excluded = runtime_events.get("exclude_from_runtime_comparison", [])
    if excluded:
        lines += ["## Recorded runtime interruption", "",
                  "A documented tool-host interruption made wall-clock fit times span environment unavailability. "
                  "The exclusion list was declared before external protocol selection. Raw times, valid partitions, "
                  "metrics and scientific checkpoints remain unchanged. Only the explicitly listed configuration IDs "
                  "are omitted from runtime comparisons, stage means and runtime curves; no score is excluded. "
                  "computational_efficiency.csv reports both raw wall-time sums and comparable sums/means, plus excluded counts. "
                  "runtime_events.json is included in artifact hashes.", ""]
        lines.extend(f"- `{event['config_id']}` ({event.get('dataset')}, "
                     f"{event.get('parameters')}): raw wall time {event.get('raw_runtime_seconds')} s; {event.get('reason')}"
                     for event in excluded)
        lines.append("")
    lines += ["## Class mixing and fragmentation after locked selection", "",
              "Tables class_analysis.csv, class_mixing.csv, matched_contingency.csv and subcluster_quality.csv "
              "retain per-class counts and the selected configuration identities. A class can occur in many sub-clusters "
              "before aggregation without implying an error; mixed-class sub-clusters constrain what aggregation can recover.", ""]
    lines += class_observations or ["Selected TANGO predictions and dataset labels are not yet available for class analysis."]
    lines += ["", "## Interpretation and limitations", "",
              "RQ1–RQ2 can be assessed only within the completed grid and available baselines. RQ3 cannot attribute dataset differences "
              "solely to sample count or dimension because distributions and class structure differ. RQ4 uses sensitivity curves and "
              "the descriptive 2-point region; increasing k need not monotonically improve ARI. RQ5 compares the locked A/B selections "
              "in parameter_selection_gap.csv; Silhouette favors compact separation and may disagree with external labels. "
              "RQ6 uses measured mode, dependency, compression and stage timings; correlations do not establish causality.", "",
              "Only two datasets are assessed. Known cluster count, label-informed oracle selection, different baseline search spaces, "
              "the finite k=2..100 grid, and feature-based Optdigits representations constrain generalization. Ground-truth classes need "
              "not equal natural clusters. Seed variation does not represent population uncertainty; no Friedman/Nemenyi superiority "
              "test is justified on two datasets. Extreme density disparity is one possible failure mechanism from C.7.2, not an "
              "automatic explanation of every disagreement.", "",
              "The shared TANGO implementation retains contracted Algorithm 3/A.2 aggregation. Its documented raw SNN scale ambiguity "
              "relative to literal Definition 5 remains; EXP06 does not silently adopt the separate EXP05 normalized variant. "
              "Measured stage groups reflect existing instrumentation; unmeasured sub-stages and peak memory remain unavailable. "
              "Paper C.4 uses different hardware, implementation and 20-thread similarity, so these timings do not establish a speedup "
              "against the paper or verify asymptotic complexity.", "",
              "Google Colab compatibility is implemented separately from hosted execution evidence. Local execution does not verify "
              "Colab. W&B offline tracking does not imply synchronized public results; inspect wandb_status.json and environment metadata.", "",
              "## Figure captions", ""]
    lines.extend(f"- `{item['png']}`: {item['caption']}" for item in figures)
    lines += ["", "## References", "",
              "- Ma, Long and Meng. TANGO, ICML 2025, Sections 4–6 and Appendices C.1/C.2/C.4/C.5/C.7.2; local paper/TANGO.pdf.",
              "- [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine).",
              "- [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).",
              "- configs and dataset/source/package SHA256 identities in manifest.json and individual checkpoints.", ""]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _research_findings(output, manifest, records, selected, completion):
    """Answer RQ1–RQ6 descriptively while preserving partial-scope qualifiers."""
    lines = []
    datasets = sorted({r["dataset"] for r in records})
    for dataset in datasets:
        lines += [f"### {dataset}", ""]
        for protocol in ("A", "B"):
            chosen = selected[protocol]
            chosen = chosen.loc[chosen["dataset"] == dataset] if not chosen.empty else chosen
            tango = chosen.loc[chosen["algorithm"] == "TANGO"] if not chosen.empty else chosen
            if tango.empty:
                lines += [f"- RQ1/RQ2, protocol {protocol}: TANGO selection is pending or no eligible candidate exists."]
                continue
            row = tango.iloc[0]
            lines += [f"- RQ1, protocol {protocol}: TANGO k={row['k']} produces ARI/NMI/ACC "
                      f"{100*row['ARI']:.2f}/{100*row['NMI']:.2f}/{100*row['ACC']:.2f}%. "
                      "These observations quantify applicability on this dataset; no universal performance threshold is assumed."]
            winners = []
            for metric in METRICS:
                eligible = chosen.loc[pd.to_numeric(chosen[metric], errors="coerce").notna()]
                if not eligible.empty:
                    best = eligible.loc[pd.to_numeric(eligible[metric]).idxmax()]
                    winners.append(f"{metric}: {best['algorithm']} ({100*best[metric]:.2f}%, "
                                   f"{100*(best[metric]-row[metric]):.2f} points above TANGO)")
            lines += [f"- RQ2, protocol {protocol}: " + "; ".join(winners) + ". "
                      "Comparison covers available methods and the executed grid, with different tuning budgets."]
        a, b = selected["A"], selected["B"]
        if not a.empty and not b.empty:
            aa = a.loc[(a["dataset"] == dataset) & (a["algorithm"] == "TANGO")]
            bb = b.loc[(b["dataset"] == dataset) & (b["algorithm"] == "TANGO")]
            if not aa.empty and not bb.empty:
                left, right = aa.iloc[0], bb.iloc[0]
                lines += [f"- RQ5: oracle k={left['k']} and Silhouette-selected k={right['k']}; "
                          f"selection-stage ARI gap A−B is {100*(left['ARI']-right['ARI']):.2f} percentage points. "
                          f"Selected Silhouette values are {left['Silhouette']:.5f} (A) and {right['Silhouette']:.5f} (B). "
                          "The repeated-evaluation gap is reported separately and may reverse direction."]
        search = [r for r in records if r["dataset"] == dataset and r["algorithm"] == "TANGO"
                  and r.get("stage") == "search"]
        scored = [r for r in search if r.get("metrics", {}).get("ARI") is not None]
        if scored:
            ordered = sorted(scored, key=lambda r: r["parameters"]["k"])
            ari = np.asarray([r["metrics"]["ARI"] for r in ordered])
            high = [r for r in ordered if r["parameters"]["k"] >= 50]
            high_text = (f" For evaluated k≥50, ARI ranges {100*min(r['metrics']['ARI'] for r in high):.2f}–"
                         f"{100*max(r['metrics']['ARI'] for r in high):.2f}%." if high else " No k≥50 score has been evaluated.")
            lines += [f"- RQ4: {len(ordered)} scored k values have an ARI range of {100*ari.min():.2f}–{100*ari.max():.2f}%."
                      + high_text + " Stability is descriptive; a reduced or partial grid cannot establish the full k=2..100 trend."]
        diagnostics = [r for r in search if r.get("diagnostics", {}).get("n_modes") is not None]
        if diagnostics:
            modes = [r["diagnostics"]["n_modes"] for r in diagnostics]
            compression = [r["diagnostics"]["compression_ratio"] for r in diagnostics
                           if r["diagnostics"].get("compression_ratio") is not None]
            lines += [f"- RQ6: observed mode counts span {min(modes)}–{max(modes)}; "
                      f"q/n spans {min(compression):.5g}–{max(compression):.5g}. "
                      "Invalid q<C cases cannot be repaired by aggregation and remain without final scores."]
        per_environment = defaultdict(list)
        for record in search:
            if record.get("status") == "completed" and record.get("runtime_comparable", True):
                per_environment[record.get("environment_id", "unknown")].append(record)
        for environment, cohort in per_environment.items():
            stages = defaultdict(list)
            for record in cohort:
                for name, value in record.get("stage_timings", {}).items():
                    if name != "total":
                        stages[name].append(value)
            if stages:
                largest = max(stages, key=lambda name: np.mean(stages[name]))
                total = sum(np.mean(v) for v in stages.values())
                share = np.mean(stages[largest]) / total if total else 0
                lines += [f"- RQ6, environment {environment}: {largest} is the largest measured stage "
                          f"({100*share:.1f}% of summed stage means); mean candidate clustering runtime is "
                          f"{np.mean([r['runtime_seconds'] for r in cohort]):.3f} s. "
                          "This is an implementation measurement, not proof of asymptotic complexity or a paper-relative speedup."]
        lines.append("")
    lines += ["RQ3: Wine and Optdigits differ in feature type, sample count, dimensionality, number of classes, "
              "density and distribution. Compare the dataset-specific results above and the raw/scaled EDA figures. "
              "The two-dataset design does not isolate any one factor, and PCA overlap is not evidence that original-space "
              "clusters overlap to the same degree. Hypotheses about handwriting styles or density require separate controlled tests.", ""]
    return lines


def _ieee_report(output, manifest, selected, completion, repeated):
    """Create a compact report subsection with actual scope and selected scores."""
    mode = manifest.get("mode", "unknown")
    lines = ["## Evaluation on New Real-World Datasets", "",
             f"**Evidence scope: {mode}; consult Table 1 for search completion.** "
             "We evaluate Wine (178 observations, 13 chemical features, three classes) and full UCI Optdigits "
             "(5,620 observations, 64 pixel features, ten classes), which are absent from the paper's 16-dataset "
             "benchmark. These are new benchmark datasets, rather than supervised held-out test sets. Optdigits "
             "combines its original 3,823/1,797 source partitions while retaining sample provenance. We apply "
             "featurewise Min-Max normalization without supervised selection, resampling, feature reduction, "
             "or duplicate removal. All methods receive the same full-dimensional features.", "",
             "The independently implemented shared TANGO pipeline is compared with KNN-SC, K-means, DBSCAN "
             "and Agglomerative clustering. Advanced paper baselines without validated adapters are omitted "
             "rather than approximated. TANGO and KNN-SC use a full target grid k=2,...,100; smoke evidence "
             "uses its separately declared reduced grid. Known cluster counts are supplied where required. "
             "Frozen configurations and exact attempted scope appear in the manifest and completion table.", "",
             "Table 1. Search completion; invalid denotes mathematical infeasibility, failed denotes runtime "
             "or implementation failure, and pending means unattempted.", "", _table(completion), "",
             "Protocol B selects the largest Silhouette on normalized features with fixed, label-independent "
             "tie-breaking. It is label-free hyperparameter selection with known cluster count. DBSCAN "
             "requires at least 90% coverage and two non-noise clusters. After saving B's selection, we compute "
             "external metrics and choose Protocol A by descending ARI, NMI and ACC, followed by fixed order. "
             "A is a label-informed best-observed evaluation on the same eligible candidates. Stage 1 uses seed "
             "42; selected stochastic configurations are subsequently evaluated using the predeclared seeds "
             "without reselection. NMI uses arithmetic normalization; ACC uses Hungarian matching. Noise is "
             "included as a group in ARI/NMI, excluded from ACC matching, and retained in ACC's denominator.", ""]
    for number, protocol in ((2, "A"), (3, "B")):
        lines += [f"Table {number}. Protocol {protocol} selection-stage scores; ARI/NMI/ACC are percentages "
                  "from a single selected configuration per method and dataset.", ""]
        for dataset in sorted(selected[protocol].get("dataset", pd.Series(dtype=str)).unique()):
            frame = selected[protocol].loc[selected[protocol]["dataset"] == dataset]
            lines += [f"{dataset}:", "", _table(frame, ["algorithm", "parameters", *METRICS, "Silhouette"], percent=True), ""]
    lines += ["The following repeated-evaluation tables keep the selected configurations fixed. Each row reports "
              "mean ± sample standard deviation in percent, using successful observations from one hardware "
              "environment only. `n / expected` states that environment's observed count and the predeclared cohort "
              "size (five for stochastic methods, one for deterministic methods). A single observation has SD=NA. "
              "Different environments are not pooled, even when their rows belong to the same complete seed cohort.", ""]
    for number, protocol in ((4, "A"), (5, "B")):
        lines += [f"Table {number}. Protocol {protocol} repeated evaluation of locked configurations; "
                  "ARI/NMI/ACC are mean ± sample SD (%), separate from selection-stage Tables 2–3.", "",
                  _repeated_table(repeated, protocol), ""]
    lines += ["Raw per-seed scores and cohort completion are retained in repeated_results.csv and all_runs.csv. "
              "Do not interpret partial or smoke tables as the final benchmark. "
              "The generated sensitivity curves show observed k dependence, and the A/B parameter gap quantifies "
              "how well Silhouette agrees with external evaluation. Shared PCA figures are qualitative only. "
              "Mode counts, dependency cuts, q/n compression and measured stage times provide mechanism diagnostics "
              "without establishing causal explanations or asymptotic complexity.", "",
              "Only two datasets are considered; known cluster counts, finite and unequal search spaces, "
              "oracle label use and seed variation limit generalization. TANGO retains the repository's "
              "contracted Algorithm 3/A.2 aggregation and its documented raw-SNN/Definition-5 scale ambiguity. "
              "Optdigits uses existing pixel features, so this evaluation does not test representation learning. "
              "Runtime comparisons are grouped by environment and do not establish a speedup over the paper's "
              "different hardware and parallel implementation. No broad statistical-superiority claim follows "
              "from this two-dataset study.", "",
              "Suggested main-report figures: 03_*_sensitivity, one 04_*_partitions panel and "
              "06_*_compression; other figures and diagnostics can remain supplementary. Captions are in "
              "figures/captions.json. Actual RQ observations and partial-status qualifications are recorded in summary.md.", ""]
    if (output / "runtime_events.json").is_file():
        lines += ["A recorded tool-host interruption affected the wall times of explicitly listed configurations in "
                  "runtime_events.json. Raw times and all clustering scores remain preserved; only those declared "
                  "IDs are excluded from runtime comparisons and stage-time averages. The efficiency table includes "
                  "raw and comparable time totals, with an exclusion count.", ""]
    (output / "ieee_summary.md").write_text("\n".join(lines), encoding="utf-8")
