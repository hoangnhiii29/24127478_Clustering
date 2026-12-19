"""Figures and supplementary analyses derived exclusively from recorded executions.

The plotting axes retain the paper's full dataset/method scope. Missing executions
remain NA, including in smoke runs; reference scores are never used as imputation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .portable_paths import artifact_path

DATASETS = ["wdbc", "heartEW", "segmentation", "semeion", "semeionEW", "ver2",
            "synthetic-control", "waveform", "CongressEW", "mfeat-zer",
            "ionosphereEW", "banknote", "isolet1234", "Leukemia", "MNIST (AE)",
            "Umist (AE)"]
ALGORITHMS = ["LDP-SC", "DCDP-ASC", "LDP-MST", "NDP-Kmeans", "DEMOS", "CPF",
              "QKSPP", "DPC-DBFN", "USPEC", "KNN-SC", "TANGO"]
SENSITIVITY_DATASETS = ["wdbc", "CongressEW", "heartEW", "isolet1234",
                        "mfeat-zer", "MNIST (AE)"]
SENSITIVITY_ALGORITHMS = ["DPC-DBFN", "QKSPP", "CPF", "TANGO"]
ABLATION_DATASETS = ["heartEW", "segmentation", "semeion", "semeionEW", "waveform",
                     "ionosphereEW", "isolet1234", "Umist (AE)"]
VARIANTS = ["TANGO-a", "TANGO-b", "TANGO-c", "TANGO"]
METRICS = ["ARI", "NMI", "ACC"]
COLORS = {"ARI": "#2078b4", "NMI": "#e47c24", "ACC": "#238948"}


def _canonical_dataset(value):
    """Return the display name for dataset `value`, normalizing the two AE aliases."""
    return {"MNIST(AE)": "MNIST (AE)", "Umist(AE)": "Umist (AE)"}.get(str(value), str(value))


def _parameters(value):
    """Read parameters from a mapping or JSON `value`, with an empty mapping for missing or unreadable input."""
    if isinstance(value, dict):
        return value
    try:
        return json.loads(value) if pd.notna(value) else {}
    except (TypeError, ValueError):
        return {}


def _frame(records):
    """Convert checkpoint ``records`` into a DataFrame for result exports.

    Normalize dataset names and numeric columns, add missing schema fields,
    and expose the neighborhood size k as a separate column.
    """
    frame = pd.DataFrame(records).copy()
    columns = ["dataset", "algorithm", "variant", "parameters", "status", *METRICS,
               "runtime_seconds", "n_modes", "n_subclusters", "n_broken_dependencies",
               "n_predicted_clusters", "diagnostics_path", "config_id"]
    for column in columns:
        if column not in frame:
            frame[column] = np.nan if column in METRICS else None
    if "stage" not in frame and "protocol_stage" in frame:
        frame["stage"] = frame["protocol_stage"]
    frame["dataset"] = frame["dataset"].map(_canonical_dataset)
    for column in [*METRICS, "runtime_seconds", "n_modes", "n_subclusters",
                   "n_broken_dependencies", "n_predicted_clusters"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["k"] = frame["parameters"].map(lambda value: _parameters(value).get("k"))
    return frame


def _write_csv(frame, output, name):
    """Write ``frame`` to the CSV ``name`` under ``output`` and return its path.

    Encode nested dictionaries and lists as JSON and missing values as NA.
    """
    saved = frame.copy()
    for column in saved:
        if saved[column].dtype == object:
            saved[column] = saved[column].map(
                lambda value: json.dumps(value, sort_keys=True, ensure_ascii=False)
                if isinstance(value, (dict, list)) else value)
    path = output / name
    saved.to_csv(path, index=False, encoding="utf-8", na_rep="NA")
    return path


def _save_figure(figure, output, basename, scope):
    """Save and close ``figure`` with ``scope`` in its title.

    Write files named ``basename`` under ``output`` and return their PNG and PDF paths.
    """
    figure.suptitle(f"{basename.replace('_', ' ')} — {scope}", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, .98))
    paths = []
    for suffix in ["png", "pdf"]:
        path = output / f"{basename}.{suffix}"
        figure.savefig(path, dpi=160, bbox_inches="tight")
        paths.append(path)
    plt.close(figure)
    return paths


def _selected(frame, distinguish_variants=False):
    """Select one actual configuration by ARI, then k and identifier deterministically."""
    completed = frame.loc[(frame["status"] == "completed") & frame["ARI"].notna()].copy()
    if completed.empty:
        return completed
    completed["_parameter_order"] = completed["parameters"].map(
        lambda value: json.dumps(_parameters(value), sort_keys=True))
    completed = completed.sort_values(["ARI", "k", "_parameter_order", "config_id"],
                                      ascending=[False, True, True, True], na_position="last")
    groups = ["dataset", "algorithm"]
    if distinguish_variants:
        groups.append("variant")
    return completed.drop_duplicates(groups).drop(columns="_parameter_order")


def _resolve_path(value, output):
    """Return the existing artifact path for `value` under `output`, or None for an invalid or absent file."""
    if value is None or not isinstance(value, (str, Path)):
        return None
    try:
        candidate = artifact_path(output, value)
    except ValueError:
        return None
    if candidate.is_file():
        return candidate
    return None


def _scope_label(output, records):
    """Return a plot label from the manifest in `output`, or infer the scope from `records` if absent."""
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mode = manifest.get("execution_mode", manifest.get("mode", "unclassified"))
        status = manifest.get("reproduction_status", "partial results; check manifest")
        return f"{str(mode).upper()} / {status}"
    modes = {str(row.get("execution_mode", row.get("mode", "unclassified"))) for row in records}
    return f"{', '.join(sorted(modes)).upper()} / recorded executions; check manifest"


def _synthetic(frame, output, scope, allow_fallback=False):
    """Build the EXP01 synthetic partition comparison from recorded ``frame`` rows.

    Write figures and tables under ``output``, label them with ``scope``, and
    return their paths. ``allow_fallback`` permits supplementary panels to
    show baseline runs outside the primary cluster-count criterion.
    """
    paths = [] if allow_fallback else [_write_csv(frame, output, "synthetic_metrics.csv"),
             _write_csv(frame[["dataset", "algorithm", "variant", "parameters", "status"]],
                        output, "synthetic_parameters.csv")]
    figure, axes = plt.subplots(4, 4, figsize=(14, 13), squeeze=False)
    datasets = list(frame["dataset"].dropna().unique())[:4]
    datasets += [f"Dataset {index + 1}" for index in range(len(datasets), 4)]
    titles = ["Quick Shift", "DPC", "TANGO (typicality)", "TANGO (final)"]
    edges = []
    eligible = frame.copy()
    baseline = eligible["algorithm"].isin(["Quick Shift", "QuickShift", "DPC"])
    truth = pd.to_numeric(eligible.get("n_ground_truth_clusters", pd.Series(np.nan, index=eligible.index)),
                          errors="coerce")
    # This is the runner's disclosed interpretation of Figure 4's "reasonable".
    reasonable = (eligible["n_predicted_clusters"] >= truth) & (eligible["n_predicted_clusters"] <= 2 * truth)
    eligible = eligible[~baseline | reasonable]
    selected = _selected(eligible, distinguish_variants=True)
    selected["selection_eligible"] = True
    selected["selection_rule"] = "highest ARI within declared cluster range; deterministic ties"
    selected.loc[selected["algorithm"] == "TANGO", "selection_rule"] = "fixed Figure 4 k; no parameter selection"
    if allow_fallback:
        unconstrained = _selected(frame, distinguish_variants=True)
        fallback_rows = unconstrained[unconstrained["algorithm"].isin(["Quick Shift", "QuickShift", "DPC"])].copy()
        keys = set(zip(selected["dataset"], selected["algorithm"]))
        fallback_rows = fallback_rows.loc[[key not in keys for key in zip(fallback_rows["dataset"], fallback_rows["algorithm"])]]
        fallback_rows["selection_eligible"] = False
        fallback_rows["selection_rule"] = "SUPPLEMENTARY highest ARI outside declared cluster range; no eligible primary result"
        selected = pd.concat([selected, fallback_rows], ignore_index=True)
    selected["display_scope"] = "supplementary" if allow_fallback else "primary"
    for row_index, dataset in enumerate(datasets):
        dataset_rows = selected[selected["dataset"] == dataset]
        loaded = []
        for _, row in dataset_rows.iterrows():
            diagnostic = _resolve_path(row["diagnostics_path"], output)
            if diagnostic:
                with np.load(diagnostic, allow_pickle=False) as arrays:
                    loaded.append((row, {key: arrays[key] for key in arrays.files}))
        coordinates = next((data["X"] for _, data in loaded if "X" in data), None)
        forest_floor = next((int(np.sum(data["leaders"] < 0)) for _, data in loaded if "leaders" in data), None)
        selected.loc[selected["dataset"] == dataset, "forest_floor"] = forest_floor
        for column, title in enumerate(titles):
            axis = axes[row_index, column]
            if row_index == 0:
                axis.set_title(title)
            if column == 0:
                axis.set_ylabel(dataset)
            matches = []
            for row, data in loaded:
                algorithm = str(row["algorithm"])
                variant = str(row["variant"])
                if column == 0 and algorithm.replace(" ", "").lower() in {"quickshift", "qs"}:
                    matches.append((row, data))
                elif column == 1 and algorithm == "DPC":
                    matches.append((row, data))
                elif algorithm.startswith("TANGO") or variant.startswith("TANGO"):
                    is_typicality = "typicality" in (algorithm + " " + variant).lower() or variant == "TANGO-c"
                    if column == 2 and is_typicality:
                        matches.append((row, data))
                    elif column == 3 and not is_typicality:
                        matches.append((row, data))
            # A complete fitted TANGO diagnostic also contains its typicality stage.
            if column == 2 and not matches:
                matches = [(row, data) for row, data in loaded
                           if str(row["algorithm"]).startswith("TANGO") and "sub_labels" in data]
            if not matches:
                missing_label = "NA — no eligible completed configuration" if column < 2 else "NA — no successful execution"
                if column < 2 and forest_floor is not None:
                    target_rows = frame[(frame["dataset"] == dataset) & frame["n_ground_truth_clusters"].notna()]
                    if len(target_rows):
                        target = int(target_rows["n_ground_truth_clusters"].iloc[0])
                        missing_label += f"\nforest floor={forest_floor}; allowed q={target}..{2 * target}"
                axis.text(.5, .5, missing_label, ha="center", va="center",
                          transform=axis.transAxes, fontsize=8)
            else:
                row, data = matches[-1]
                if column < 2 and not row.get("selection_eligible", True):
                    axis.text(.5, .02, f"outside declared range; q={int(row['n_predicted_clusters'])}; forest floor={forest_floor}",
                              transform=axis.transAxes, ha="center", va="bottom", fontsize=7,
                              color="#b02424", bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"}, zorder=5)
                X = data.get("X", coordinates)
                key = "sub_labels" if column == 2 else "labels"
                labels = data.get(key)
                if X is not None and labels is not None:
                    axis.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=8, zorder=2)
                if column == 2 and X is not None and "leaders" in data and "parents" in data:
                    leaders, parents = data["leaders"], data["parents"]
                    for index, leader in enumerate(leaders):
                        if leader < 0:
                            continue
                        broken = bool(parents[index] < 0)
                        axis.annotate("", xy=X[int(leader), :2], xytext=X[index, :2],
                                      arrowprops={"arrowstyle": "->", "color": "#dd2929" if broken else "#777777",
                                                  "lw": .8 if broken else .25, "alpha": .85 if broken else .35}, zorder=1)
                        edges.append({"dataset": dataset, "source": index, "target": int(leader),
                                      "broken": broken, "config_id": row["config_id"]})
                    modes = data.get("modes", np.flatnonzero(parents < 0)).astype(int)
                    axis.scatter(X[modes, 0], X[modes, 1], marker="*", s=60,
                                 c="black", edgecolors="white", linewidths=.3, zorder=3)
            if coordinates is not None:
                spread = np.ptp(coordinates[:, :2], axis=0)
                padding = np.maximum(spread * .05, .01)
                axis.set_xlim(coordinates[:, 0].min() - padding[0], coordinates[:, 0].max() + padding[0])
                axis.set_ylim(coordinates[:, 1].min() - padding[1], coordinates[:, 1].max() + padding[1])
            axis.set_aspect("equal", adjustable="box")
            axis.tick_params(labelsize=7)
    basename = "supplementary_figure_04_unconstrained" if allow_fallback else "figure_04_reproduction"
    paths += _save_figure(figure, output, basename,
                         scope + (" / SUPPLEMENTARY fallback outside primary criterion" if allow_fallback else ""))
    if allow_fallback:
        primary = _selected(eligible, distinguish_variants=True)
        primary["selection_eligible"] = True
        primary["selection_rule"] = "highest ARI within declared cluster range; deterministic ties"
        primary.loc[primary["algorithm"] == "TANGO", "selection_rule"] = "fixed Figure 4 k; no parameter selection"
        primary["display_scope"] = "primary"
        floors = selected[["dataset", "forest_floor"]].drop_duplicates("dataset").set_index("dataset")["forest_floor"]
        primary["forest_floor"] = primary["dataset"].map(floors)
        paths.append(_write_csv(pd.concat([primary, selected], ignore_index=True), output,
                                "synthetic_selected_configurations.csv"))
    else:
        paths.append(_write_csv(pd.DataFrame(edges, columns=["dataset", "source", "target", "broken", "config_id"]),
                                output, "synthetic_dependency_edges.csv"))
        paths += _synthetic(frame, output, scope, allow_fallback=True)
    return paths


def _matrix_figure(frame, output, basename, scope, value_columns=METRICS, absolute=False):
    """Plot a benchmark heatmap for each metric in ``value_columns``.

    Use dataset and algorithm rows in ``frame``. If ``absolute`` is false, scale
    the values by 100. Save with ``basename`` and ``scope`` under ``output`` and
    return the PNG and PDF paths.
    """
    figure, axes = plt.subplots(1, 3, figsize=(23, 10), squeeze=False)
    for metric_index, metric in enumerate(value_columns):
        axis = axes[0, metric_index]
        values = np.full((len(DATASETS), len(ALGORITHMS)), np.nan)
        for _, row in frame.iterrows():
            if row["dataset"] in DATASETS and row["algorithm"] in ALGORITHMS:
                values[DATASETS.index(row["dataset"]), ALGORITHMS.index(row["algorithm"])] = row.get(metric, np.nan)
        display = values if absolute else values * 100
        masked = np.ma.masked_invalid(display)
        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad("#eeeeee")
        image = axis.imshow(masked, cmap=cmap, aspect="auto")
        for i in range(len(DATASETS)):
            finite = display[i][np.isfinite(display[i])]
            maximum = np.max(finite) if len(finite) else np.nan
            for j in range(len(ALGORITHMS)):
                value = display[i, j]
                axis.text(j, i, "NA" if not np.isfinite(value) else f"{value:.2f}",
                          ha="center", va="center", fontsize=6,
                          color="white" if np.isfinite(value) and image.norm(value) > .55 else "black",
                          fontweight="bold" if np.isfinite(value) and value == maximum and not absolute else "normal")
        axis.set_xticks(range(len(ALGORITHMS)), ALGORITHMS, rotation=70, ha="right", fontsize=8)
        axis.set_yticks(range(len(DATASETS)), DATASETS, fontsize=8)
        axis.set_title(metric if absolute else metric + " (%)")
        figure.colorbar(image, ax=axis, fraction=.04, pad=.02)
    return _save_figure(figure, output, basename, scope)


def _paper_comparison(selected, output):
    """Join ``selected`` run records to the reference values from paper Table 2.

    Return percentage scores, signed and absolute differences in percentage
    points, and relative errors where the reference is nonzero. The caller
    supplies ``output`` as its artifact directory; this helper only returns a table.
    """
    root = Path(__file__).resolve().parents[1]
    reference_path = root / "references" / "paper_table_2.csv"
    if not reference_path.exists():
        return pd.DataFrame(columns=["dataset", "algorithm", "status", "reference_status"])
    reference = pd.read_csv(reference_path)
    reference.columns = [column.lower().replace(" ", "_") for column in reference.columns]
    reference["dataset"] = reference["dataset"].map(_canonical_dataset)
    reference = reference.rename(columns={
        f"paper_{metric.lower()}": f"paper_{metric}" for metric in METRICS})
    for metric in METRICS:
        if f"paper_{metric}" not in reference and metric.lower() in reference:
            reference[f"paper_{metric}"] = reference[metric.lower()]
        # Structured references store raw scores; conversion is presentation only.
        reference[f"paper_{metric}"] = pd.to_numeric(reference.get(f"paper_{metric}"), errors="coerce") * 100
    comparison = reference.merge(selected, on=["dataset", "algorithm"], how="left", suffixes=("_reference", ""))
    for metric in METRICS:
        paper = comparison[f"paper_{metric}"]
        reproduced = comparison[metric] * 100
        comparison[f"reproduced_{metric}_percent"] = reproduced
        comparison[f"{metric}_signed_difference_pp"] = reproduced - paper
        comparison[f"{metric}_absolute_difference_pp"] = (reproduced - paper).abs()
        comparison[f"{metric}_relative_error_percent"] = np.where(
            paper.abs() > 0, (reproduced - paper).abs() / paper.abs() * 100, np.nan)
    comparison["status"] = comparison["status"].fillna("unavailable")
    return comparison


def _benchmark(frame, output, scope):
    # Stage A is an independent diagnostic; Stage B determines the search result.
    # Never let row iteration choose between duplicate A/B entries in a figure.
    """Export EXP02 benchmark tables, comparison figures, and timing summaries.

    Use the grid stage in ``frame`` when present. Write under ``output``, use
    ``scope`` in figure titles, and return the generated file paths.
    """
    if "stage" in frame and frame["stage"].isin(["grid", "B", "stage_b"]).any():
        selected = _selected(frame[frame["stage"].isin(["grid", "B", "stage_b"])])
    else:
        selected = _selected(frame)
    table = pd.MultiIndex.from_product([DATASETS, ALGORITHMS], names=["dataset", "algorithm"]).to_frame(index=False)
    table = table.merge(selected, on=["dataset", "algorithm"], how="left")
    for index in table.index[table["status"].isna()]:
        row = table.loc[index]
        observed = frame[(frame["dataset"] == row["dataset"]) & (frame["algorithm"] == row["algorithm"])]
        states = set(observed["status"])
        table.at[index, "status"] = next((state for state in ["pending", "running", "failed", "invalid", "unavailable"]
                                           if state in states), "unavailable")
    paths = [_write_csv(selected, output, "best_configurations.csv"),
             _write_csv(table, output, "table_02_reproduction.csv")]
    if "stage" in frame:
        reported = frame[frame["stage"].isin(["reported", "A", "stage_a"])]
        grid = frame[frame["stage"].isin(["grid", "B", "stage_b"])]
    else:
        reported, grid = frame, frame.iloc[:0]
    paths.extend([_write_csv(reported, output, "reported_parameter_results.csv"),
                  _write_csv(grid, output, "full_grid_search_results.csv")])
    # Comparison retains the actual unexecuted/failed state as well as missing
    # scores. Joining completed selections alone would mislabel pending or
    # invalid configurations as an unavailable method.
    comparison = _paper_comparison(table, output)
    paths.append(_write_csv(comparison, output, "paper_vs_reproduction.csv"))
    paths += _matrix_figure(selected, output, "figure_05_reproduction", scope)
    if not comparison.empty:
        paths += _matrix_figure(comparison, output, "absolute_deviation_heatmap", scope,
                                [f"{metric}_absolute_difference_pp" for metric in METRICS], absolute=True)
        paths += _matrix_figure(comparison, output, "relative_deviation_heatmap", scope,
                                [f"{metric}_relative_error_percent" for metric in METRICS], absolute=True)
    runtime = frame.groupby(["dataset", "algorithm", "status"], dropna=False)["runtime_seconds"].agg(
        ["count", "sum", "mean", "min", "max"]).reset_index()
    paths.append(_write_csv(runtime, output, "runtime_summary.csv"))
    # Ranks require a complete set of methods on the same datasets.
    paired = selected.pivot_table(index="dataset", columns="algorithm", values="ARI", aggfunc="first")
    complete = paired.reindex(columns=ALGORITHMS).dropna()
    if not complete.empty:
        ranking = complete.rank(axis=1, ascending=False, method="average").mean().rename("mean_ARI_rank").reset_index()
        ranking["n_complete_datasets"] = len(complete)
        paths.append(_write_csv(ranking, output, "average_algorithm_ranking.csv"))
    else:
        paths.append(_write_csv(pd.DataFrame(columns=["algorithm", "mean_ARI_rank", "n_complete_datasets"]),
                                output, "average_algorithm_ranking.csv"))
    root = Path(__file__).resolve().parents[1]
    for filename in ["dataset_manifest.csv", "baseline_manifest.csv"]:
        source = root / "references" / filename
        if source.is_file():
            target = output / filename
            shutil.copyfile(source, target)
            paths.append(target)
    discrepancy_path = output / "paper_discrepancies.md"
    discrepancy_path.write_text(
        "# Paper discrepancies\n\n"
        "PAPER_EXPLICIT: Figure 5 gives TANGO banknote ARI/NMI/ACC 96.24/93.17/99.05%; "
        "Table 2 gives 96.53/93.59/99.13%. Both references are retained separately.\n\n"
        "IMPLEMENTATION_DECISION: use Table 2 for the reported-parameter comparison because it lists parameters. "
        "This does not establish which publication value is correct.\n\n"
        "UNRESOLVED: Table 2 DPC-DBFN on wdbc parameter 198 and KNN-SC on ver2 parameter 190 exceed "
        "the C.1 neighbourhood range 2..100. Do not clip these reported settings into the search range.\n\n"
        "UNRESOLVED: CPF presets, manual best-performing core selections for DCDP-ASC/DEMOS, "
        "and USPEC's complete feasible k domain are not fully specified by the paper.\n\n"
        "UNRESOLVED: weighted SNN A may exceed one, while Definition 5 calls intra-sub-cluster C=1 "
        "maximal. Algorithm 3 contraction can differ from literal point-graph max-min paths. "
        "The implementation follows the documented Algorithm 3/Appendix A.2 interpretation without "
        "an undocumented normalization.\n", encoding="utf-8")
    paths.append(discrepancy_path)
    return paths


def _sensitivity(frame, output, scope):
    """Export EXP03 score, stability, mode-count, and runtime summaries versus k.

    Use observations in ``frame``, label figures with ``scope``, and return the
    paths of artifacts written under ``output``.
    """
    paths = [_write_csv(frame, output, "parameter_sensitivity_results.csv")]
    figure, axes = plt.subplots(6, 4, figsize=(17, 19), squeeze=False, sharex=True)
    summaries = []
    for i, dataset in enumerate(SENSITIVITY_DATASETS):
        for j, algorithm in enumerate(SENSITIVITY_ALGORITHMS):
            axis = axes[i, j]
            subset = frame[(frame["dataset"] == dataset) & (frame["algorithm"] == algorithm)].copy()
            subset = subset[subset["k"].notna()]
            subset = subset.drop_duplicates("k", keep="last").set_index("k").reindex(range(2, 101))
            valid = subset["status"] == "completed"
            for metric in METRICS:
                values = pd.to_numeric(subset[metric], errors="coerce").where(valid)
                axis.plot(values.index, values * 100, lw=1, label=metric, color=COLORS[metric])
                observed = values.dropna()
                adjacent = values.diff().abs().dropna()
                summaries.append({"dataset": dataset, "algorithm": algorithm, "metric": metric,
                                  "completed_k_count": int(len(observed)), "nominal_k_count": 99,
                                  "mean": observed.mean(), "std_population": observed.std(ddof=0),
                                  "best_k": observed.idxmax() if len(observed) else np.nan,
                                  "worst_k": observed.idxmin() if len(observed) else np.nan,
                                  "performance_range": observed.max() - observed.min(),
                                  "mean_absolute_adjacent_difference": adjacent.mean(),
                                  "adjacent_pair_count": len(adjacent),
                                  "fraction_of_nominal_k_at_least_95pct_best":
                                  float((observed >= .95 * observed.max()).sum() / 99)
                                  if metric == "ARI" and len(observed) and observed.max() > 0 else np.nan})
            if not valid.any():
                axis.text(.5, .5, "NA — no successful execution", transform=axis.transAxes,
                          ha="center", va="center", fontsize=8)
            if i == 0:
                axis.set_title(algorithm)
            if j == 0:
                axis.set_ylabel(f"{dataset}\nscore (%)")
            if i == 5:
                axis.set_xlabel("k")
            axis.set_xlim(2, 100)
            axis.set_ylim(min(-10, float(np.nanmin(subset["ARI"] * 100)) - 2)
                          if subset["ARI"].notna().any() else -10, 102)
            axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    paths += _save_figure(figure, output, "figure_09_reproduction", scope)
    paths.extend([_write_csv(pd.DataFrame(summaries), output, "parameter_stability_summary.csv"),
                  _write_csv(frame[["dataset", "algorithm", "k", "n_modes", "n_subclusters",
                                    "n_broken_dependencies", "status"]], output, "mode_count_vs_k.csv"),
                  _write_csv(frame[["dataset", "algorithm", "k", "runtime_seconds", "status"]],
                             output, "runtime_vs_k.csv")])
    return paths


def _ablation(frame, output, scope):
    """Export EXP04 variant comparisons, timing, and affinity-vertex counts.

    Use the observed runs in ``frame`` and label figures with ``scope``. Return
    the paths of the tables and figures written under ``output``.
    """
    frame = frame.copy()
    frame["variant"] = frame["variant"].fillna(frame["algorithm"])
    frame.loc[~frame["variant"].isin(VARIANTS), "variant"] = frame["algorithm"]
    # The a variant represents all observations as affinity vertices. Its
    # diagnostic `modes` array is only a vertex index mapping: no mode-seeking
    # occurred, so do not describe its n entries as detected modes.
    frame["n_affinity_vertices"] = frame["n_modes"]
    frame["n_detected_modes"] = frame["n_modes"].where(frame["variant"] != "TANGO-a")
    frame["mode_count_interpretation"] = np.where(
        frame["variant"] == "TANGO-a",
        "n_modes is the singleton affinity-vertex count; detected modes not applicable",
        "n_modes is the detected mode-centered sub-cluster count")
    paths = [_write_csv(frame, output, "ablation_results.csv"),
             _write_csv(frame[["dataset", "variant", "n_modes", "n_affinity_vertices", "n_detected_modes",
                               "mode_count_interpretation", "n_predicted_clusters", "status"]],
                        output, "ablation_cluster_counts.csv"),
             _write_csv(frame[["dataset", "variant", "runtime_seconds", "status"]], output, "ablation_runtime.csv")]
    figure, axes = plt.subplots(1, 3, figsize=(21, 6), squeeze=False)
    completed = frame[frame["status"] == "completed"]
    for metric_index, metric in enumerate(METRICS):
        axis = axes[0, metric_index]
        x = np.arange(len(ABLATION_DATASETS))
        width = .2
        for variant_index, variant in enumerate(VARIANTS):
            lookup = completed[completed["variant"] == variant].drop_duplicates("dataset", keep="last").set_index("dataset")
            values = lookup[metric].reindex(ABLATION_DATASETS).to_numpy(dtype=float)
            positions = x + (variant_index - 1.5) * width
            axis.bar(positions, values * 100, width=width, label=variant,
                     color=plt.get_cmap("tab10")(variant_index))
            for position, value in zip(positions, values):
                if not np.isfinite(value):
                    axis.text(position, 1, "NA", rotation=90, ha="center", va="bottom", fontsize=6)
        axis.set_title(metric)
        axis.set_ylabel("score (%)")
        axis.set_xticks(x, ABLATION_DATASETS, rotation=65, ha="right", fontsize=8)
        axis.set_xlim(-.6, len(ABLATION_DATASETS) - .4)
        finite = completed[metric].dropna()
        axis.set_ylim(min(-10, finite.min() * 100 - 3) if len(finite) else -10, 103)
        axis.grid(axis="y", alpha=.2)
    axes[0, 0].legend(fontsize=8)
    paths += _save_figure(figure, output, "figure_10_reproduction", scope)
    full = completed[completed["variant"] == "TANGO"].drop_duplicates("dataset", keep="last")
    drops = completed.merge(full[["dataset", *METRICS]], on="dataset", suffixes=("", "_full"))
    for metric in METRICS:
        drops[f"{metric}_absolute_drop"] = drops[f"{metric}_full"] - drops[metric]
        drops[f"{metric}_relative_drop_percent"] = np.where(
            drops[f"{metric}_full"].abs() > 0,
            drops[f"{metric}_absolute_drop"] / drops[f"{metric}_full"].abs() * 100, np.nan)
    paths.append(_write_csv(drops, output, "ablation_performance_drop.csv"))
    configuration = output / "ablation_configuration.json"
    configuration.write_text(json.dumps({"classification": "IMPLEMENTATION_DECISION",
        "protocol": "Controlled ablation: same Table 2 TANGO k for all variants; not asserted to be Figure 10 settings",
        "TANGO-b": "Approximate non-typicality protocol; inspect each recorded configuration for the actual rule",
        "configurations": frame[["dataset", "variant", "parameters", "status"]].to_dict("records")},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    paths.append(configuration)
    return paths


def _analysis(experiment, frame, output, scope):
    """Summarize recorded ``frame`` outcomes for ``experiment`` at the given ``scope``.

    Write the observations and their limits to Markdown under ``output`` and
    return the report path.
    """
    counts = frame["status"].value_counts().to_dict()
    completed = frame[frame["status"] == "completed"]
    text = [f"# {experiment} — analysis of recorded executions", "", f"Scope: **{scope}**.", "",
            f"Execution counts: `{json.dumps(counts, sort_keys=True)}`.", "",
            "ARI/NMI/ACC are raw scores in CSV; figures use percentages. Missing cells are NA. "
            "This report does not certify completion; use the manifest and provenance validator.", "",
            "## Observations supported by this run", ""]
    for _, row in _selected(completed, distinguish_variants=experiment in ["EXP01", "EXP04"]).iterrows():
        method = row["algorithm"]
        if pd.notna(row["variant"]) and row["variant"] != row["algorithm"]:
            method += f" / {row['variant']}"
        count_description = (f"singleton affinity vertices={row['n_modes']}; detected modes not applicable"
                             if row["variant"] == "TANGO-a" else f"modes={row['n_modes']}")
        text.append(f"- {row['dataset']} / {method}: ARI={row['ARI']:.6f}, "
                    f"NMI={row['NMI']:.6f}, ACC={row['ACC']:.6f}; "
                    f"predicted clusters={row['n_predicted_clusters']}, {count_description}, "
                    f"broken dependencies={row['n_broken_dependencies']}, runtime={row['runtime_seconds']:.3f}s.")
    if completed.empty:
        text.append("No successful configuration was available. No performance conclusion is supported.")
    if experiment == "EXP01":
        text += ["", "The quantitative table is supplementary: Figure 4 does not provide these scores. "
                 "Retained arrows are grey, broken arrows red, and modes black stars. "
                 "Dataset correspondence to Figure 4 must be established in the dataset manifest."]
        for dataset, subset in completed.groupby("dataset", sort=False):
            tango = subset[subset["algorithm"] == "TANGO"]
            stage = tango[tango["variant"] == "TANGO (typicality)"]
            final = tango[tango["variant"] == "TANGO"]
            if len(stage) and len(final):
                before, after = stage.iloc[-1], final.iloc[-1]
                text.append(f"- {dataset}: typicality stage produced {before['n_predicted_clusters']} sub-clusters "
                            f"and cut {before['n_broken_dependencies']} dependencies; aggregation produced "
                            f"{after['n_predicted_clusters']} clusters. ARI changed by "
                            f"{after['ARI'] - before['ARI']:+.6f}; this quantifies aggregation for this run only.")
            for algorithm in ["Quick Shift", "DPC"]:
                candidates = subset[subset["algorithm"] == algorithm]
                if len(candidates) and "n_ground_truth_clusters" in candidates:
                    target = int(candidates["n_ground_truth_clusters"].iloc[0])
                    eligible = candidates[candidates["n_predicted_clusters"].between(target, 2 * target)]
                    if eligible.empty:
                        text.append(f"- {dataset}/{algorithm}: {len(candidates)} completed search configurations, "
                                    f"none within the predeclared q={target}..{2 * target}; "
                                    f"minimum observed q={candidates['n_predicted_clusters'].min():.0f}. "
                                    "The primary Figure 4 panel is NA. The supplementary unconstrained figure "
                                    "shows the best-ARI observed result outside the criterion, explicitly labelled. "
                                    "Thus primary visual reproduction remains incomplete despite processing all configurations.")
    elif experiment == "EXP02":
        text += ["", "Selection uses maximum ARI, with deterministic parameter/identifier tie breaking; "
                 "NMI and ACC come from the same configuration. This is an oracle benchmark using ground truth. "
                 "Table 2 is the primary reported-parameter reference; Figure 5 is kept separately. "
                 "Relative error is undefined at a zero paper score and can be misleading near zero. "
                 "Missing baselines prevent claims about complete algorithm rankings."]
        comparison_path = output / "paper_vs_reproduction.csv"
        if comparison_path.exists():
            comparison = pd.read_csv(comparison_path)
            for algorithm, subset in comparison.groupby("algorithm", sort=False):
                if "ARI_absolute_difference_pp" not in subset:
                    continue
                observed = subset["ARI_absolute_difference_pp"].dropna()
                if len(observed):
                    text.append(f"- {algorithm}: {len(observed)} matched dataset/reference rows; "
                                f"mean absolute ARI deviation={observed.mean():.6f} percentage points; "
                                f"{int((observed > 5).sum())} rows differ by more than 5 points. "
                                "A difference alone does not identify its cause.")
    elif experiment == "EXP03":
        text += ["", "Stability statistics are supplementary and apply only to observed k values. "
                 "The 95% fraction uses the full 99-value denominator. Adjacent differences require both "
                 "neighbouring k values; gaps are not interpolated. Sparse or smoke results cannot establish "
                 "full-range stability or superiority to unexecuted baselines."]
        summary_path = output / "parameter_stability_summary.csv"
        if summary_path.exists():
            summary = pd.read_csv(summary_path)
            observed = summary[(summary["algorithm"] == "TANGO") & (summary["metric"] == "ARI")
                               & (summary["completed_k_count"] > 0)]
            if len(observed):
                highest = observed.loc[observed["performance_range"].idxmax()]
                text.append(f"- Largest observed TANGO ARI range: {highest['dataset']} "
                            f"({highest['performance_range']:.6f}, {int(highest['completed_k_count'])}/99 k values). "
                            "Comparability requires the same k coverage across datasets.")
            for dataset, subset in completed[completed["algorithm"] == "TANGO"].groupby("dataset", sort=False):
                ordered = subset.sort_values("k")
                early, late = ordered[ordered["k"] <= 50], ordered[ordered["k"] > 50]
                if len(early) and len(late):
                    text.append(f"- {dataset}: observed mean ARI k<=50 is {early['ARI'].mean():.6f}, "
                                f"k>50 is {late['ARI'].mean():.6f}; corresponding mean runtimes "
                                f"{early['runtime_seconds'].mean():.3f}s and {late['runtime_seconds'].mean():.3f}s. "
                                "Higher mean performance does not by itself prove lower sensitivity.")
                if ordered["n_modes"].notna().any():
                    text.append(f"- {dataset}: observed modes range "
                                f"{ordered['n_modes'].min():.0f}..{ordered['n_modes'].max():.0f}; "
                                f"broken dependencies range {ordered['n_broken_dependencies'].min():.0f}.."
                                f"{ordered['n_broken_dependencies'].max():.0f}.")
    elif experiment == "EXP04":
        text += ["", "Negative performance drops mean a variant outperformed full TANGO and are retained. "
                 "TANGO-c is evaluated directly on its sub-clusters without forcing the target count. "
                 "Figure 10 does not fully specify TANGO-b mode selection or ablation k; controlled "
                 "Table 2 k and the documented non-typicality rule are reproduction decisions. "
                 "Missing cells and failed configurations preclude a complete component contribution claim."]
        drop_path = output / "ablation_performance_drop.csv"
        if drop_path.exists():
            drops = pd.read_csv(drop_path)
            for variant in ["TANGO-a", "TANGO-b", "TANGO-c"]:
                subset = drops[drops["variant"] == variant]
                if len(subset):
                    greatest = subset.loc[subset["ARI_absolute_drop"].idxmax()]
                    text.append(f"- {variant}: mean observed ARI drop={subset['ARI_absolute_drop'].mean():+.6f} "
                                f"across {len(subset)} paired datasets; largest drop is {greatest['dataset']} "
                                f"({greatest['ARI_absolute_drop']:+.6f}).")
                    for _, row in subset[subset["ARI_absolute_drop"] < 0].iterrows():
                        text.append(f"- {row['dataset']}: {variant} exceeded full TANGO ARI by "
                                    f"{-row['ARI_absolute_drop']:.6f}; this result is retained.")
        direct = completed[completed["variant"] == "TANGO-c"]
        if len(direct) and "n_ground_truth_clusters" in direct:
            oversized = pd.to_numeric(direct["n_predicted_clusters"], errors="coerce") > pd.to_numeric(
                direct["n_ground_truth_clusters"], errors="coerce")
            text.append(f"- TANGO-c produced more clusters than ground truth on {int(oversized.sum())}/{len(direct)} "
                        "observed datasets. These labels were evaluated without forcing the target count.")
    text += ["", "## Limitations and unresolved explanations", "",
             "Dataset versions, preprocessing/representation, ties, spectral solver/initialization and unspecified "
             "hyperparameters are possible explanations for differences, not verified causes unless isolated "
             "by a controlled check. The contracted Algorithm 3 interpretation and literal Definition 5 can "
             "differ when inter-sub-cluster weights exceed one; no extra normalization is introduced by plotting.", ""]
    path = output / "analysis_report.md"
    path.write_text("\n".join(text), encoding="utf-8")
    return path


def generate_artifacts(experiment, output_dir, records):
    """Write figures, tables and factual analysis for an experiment's execution records.

    Parameters are an EXP01..EXP04 identifier, run directory, and iterable of
    per-configuration dictionaries. Returns generated paths. Existing raw run
    records are never changed; derived files are regenerated in this run only.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = list(records)
    frame = _frame(records)
    scope = _scope_label(output, records)
    functions = {"EXP01": _synthetic, "EXP02": _benchmark, "EXP03": _sensitivity, "EXP04": _ablation}
    if experiment not in functions:
        raise ValueError(f"Unknown experiment: {experiment}")
    paths = functions[experiment](frame, output, scope)
    paths.append(_analysis(experiment, frame, output, scope))
    return paths


def load_artifact_bundle(output_dir, expected_experiment=None, *, historical_source=None):
    """Load a run's manifest/results and check any recorded artifact SHA256 hashes.

    A missing hash inventory is reported as unverified rather than treated as a
    successful provenance check. ``expected_experiment`` additionally prevents
    an explicitly selected valid run from another experiment being interpreted
    under the current notebook's title.
    """
    output = Path(output_dir)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    csv_path = output / "results.csv"
    frame = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    hashes = manifest.get("artifact_hashes", manifest.get("generated_artifact_hashes", {}))
    checks = []
    if isinstance(hashes, dict):
        for name, expected in hashes.items():
            path = _resolve_path(name, output)
            actual = hashlib.sha256(path.read_bytes()).hexdigest() if path else None
            checks.append({"artifact": name, "exists": path is not None,
                           "sha256_matches": actual == expected})
    provenance = {"valid": False, "errors": ["No manifest available"]}
    if manifest_path.exists():
        try:
            from src.experiment_store import validate_run
            provenance = validate_run(output, check_current_source=True, historical_source=historical_source)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
            provenance = {"valid": False, "errors": [f"Provenance validation unavailable: {error}"]}
    observed_experiment = manifest.get("experiment", manifest.get("experiment_id"))
    if expected_experiment is not None and observed_experiment != expected_experiment:
        provenance = {**provenance, "valid": False,
                      "errors": [*provenance.get("errors", []),
                                 f"Experiment mismatch: expected {expected_experiment}, observed {observed_experiment}"]}
    return {"manifest": manifest, "results": frame, "integrity_checks": checks,
            "provenance": provenance,
            "integrity_status": "verified" if checks and all(row["sha256_matches"] for row in checks)
            else "mismatch" if checks else "unverified: no artifact hash inventory",
            "output_dir": output}
