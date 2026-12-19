"""Evidence-derived EXP07 comparison tables and publication-size figures.

Metric CSVs use raw scores. Percentage-point differences are separately named;
relative deviations are percentages relative to the absolute reference. Paper
reported values remain static references, never experimental observations.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

from .metrics import _validate_labels
from .portable_paths import artifact_path


METRICS = ("ARI", "NMI", "ACC")
COLORS = {"paper": "#777777", "official": "#2078b4", "ours": "#e47c24"}
DEFAULT_THRESHOLDS = {"metric_threshold": 0.05, "agreement_threshold": 0.95,
                      "zero_tolerance": 1e-12}
DIAGNOSTIC_CHECKLIST = (
    "dataset version/sample alignment; normalization; AE provenance; k/cluster count; "
    "randomness; numerical library versions; precision; metric definitions; neighbor ties; "
    "similarity; density; leaders; dependency weights; typicality; modes; subcluster count; "
    "path similarity; spectral settings"
)


def relative_deviation(reference, observed, zero_tolerance=1e-12):
    """Return absolute/raw, percentage-point and relative-percent differences.

    Near-zero or missing references have undefined relative deviation. Their
    absolute difference remains available when both inputs are finite. Negative
    references (valid for ARI) use abs(reference) in the denominator.
    """
    if not math.isfinite(float(zero_tolerance)) or zero_tolerance < 0:
        raise ValueError("zero_tolerance must be finite and nonnegative")
    reference = float(reference) if reference is not None else np.nan
    observed = float(observed) if observed is not None else np.nan
    if not math.isfinite(reference) or not math.isfinite(observed):
        return {"absolute_difference": np.nan, "percentage_point_difference": np.nan,
                "relative_deviation_percent": np.nan, "relative_status": "unavailable"}
    absolute = abs(reference - observed)
    undefined = abs(reference) <= zero_tolerance
    return {"absolute_difference": absolute, "percentage_point_difference": 100 * absolute,
            "relative_deviation_percent": np.nan if undefined else 100 * absolute / abs(reference),
            "relative_status": "undefined_near_zero_reference" if undefined else "defined"}


def clustering_agreement(official_labels, our_labels, *, official_fingerprint,
                         our_fingerprint, official_sample_ids=None, our_sample_ids=None):
    """Compute permutation-invariant agreement only for verified aligned inputs.

    A matching ordered X/y fingerprint is mandatory. If either prediction saves
    sample IDs, both must supply the same full ordered vector. Labels may use
    any integer names; equality of label IDs is never used as agreement.
    """
    if not official_fingerprint or official_fingerprint != our_fingerprint:
        raise ValueError("Cannot compare predictions with different/missing input fingerprints")
    first, second = _validate_labels(official_labels, our_labels)
    if official_sample_ids is not None or our_sample_ids is not None:
        a, b = np.asarray(official_sample_ids), np.asarray(our_sample_ids)
        if a.shape != first.shape or b.shape != first.shape or not np.array_equal(a, b):
            raise ValueError("Prediction sample IDs are absent, misaligned or incomplete")
    return {"agreement_ari": float(adjusted_rand_score(first, second)),
            "agreement_nmi": float(normalized_mutual_info_score(first, second,
                                                                 average_method="arithmetic")),
            "n_samples": len(first), "sample_alignment": "ordered dataset fingerprint verified"}


def _slug(value):
    """Return a file-name component by replacing unsupported characters in ``value``."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")


def _prediction(record, output):
    """Read prediction labels and optional sample IDs for ``record`` under ``output``.

    Return ``(labels, sample_ids)``. Legacy .npy artifacts and .npz artifacts
    without sample IDs return None as the second item.
    """
    relative = record.get("prediction_path", record.get("labels_path"))
    if not relative:
        raise ValueError("Completed record has no prediction_path")
    path = artifact_path(output, str(relative))
    if not path.is_file():
        raise ValueError(f"Prediction artifact missing: {relative}")
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False), None
    with np.load(path, allow_pickle=False) as arrays:
        labels = arrays["labels"].copy()
        ids = arrays["sample_ids"].copy() if "sample_ids" in arrays.files else None
    return labels, ids


def _frame(rows, columns):
    """Convert `rows` to a DataFrame, using `columns` as the schema when empty."""
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)


def _status(items):
    """Summarize execution states for the configuration records in ``items``.

    Return completed, partial, the sorted list of outstanding states as a
    semicolon-delimited string, or not_selected for an empty cohort.
    """
    if not items:
        return "not_selected"
    states = {r.get("status", "pending") for r in items}
    if states == {"completed"}:
        return "completed"
    if "completed" in states:
        return "partial"
    return ";".join(sorted(states))


def _metric_summary(items, metric):
    """Return the mean, sample standard deviation, and finite count for ``metric``.

    Use only completed configuration records in ``items``. Undefined statistics
    are NaN so missing observations remain visible.
    """
    values = [float(row[metric]) for row in items if row.get("status") == "completed"
              and row.get(metric) is not None and math.isfinite(float(row[metric]))]
    return {"mean": float(np.mean(values)) if values else np.nan,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "n": len(values)}


def _runtime_summary(items):
    """Return the median, quartiles, and count of positive finite run times.

    Use completed configuration records in ``items``. Empty cohorts have NaN
    quartiles and median.
    """
    values = [float(row["runtime_seconds"]) for row in items if row.get("status") == "completed"
              and row.get("runtime_seconds") is not None and float(row["runtime_seconds"]) > 0
              and math.isfinite(float(row["runtime_seconds"]))]
    return {"median": float(np.median(values)) if values else np.nan,
            "p25": float(np.percentile(values, 25)) if values else np.nan,
            "p75": float(np.percentile(values, 75)) if values else np.nan,
            "n": len(values)}


def _runtime_eligibility(official, ours):
    """Check whether the timing cohorts ``official`` and ``ours`` are comparable.

    Require verified eligibility, matching seeds and clustering configurations,
    and the same recorded input, environment, timing boundary, and thread
    configuration. Return ``(eligible, reason)``.
    """
    if not official or not ours:
        return False, "one or both implementations lack completed timing observations"
    if not all(row.get("runtime_eligible") is True for row in official + ours):
        return False, "measurement conditions not verified equivalent; official fixed multiprocessing differs"
    cohorts = [{(row.get("seed"), row.get("repeat", 0), row.get("k"), row.get("n_clusters"))
                for row in items} for items in (official, ours)]
    if cohorts[0] != cohorts[1] or len(official) != len(ours):
        return False, "different seed, repeat or clustering-configuration timing cohorts"
    keys = ("dataset_fingerprint", "environment_id", "measurement_boundary", "thread_configuration")
    for key in keys:
        encoded = {json.dumps(row.get(key, row.get("runtime_boundary") if key == "measurement_boundary" else None),
                              sort_keys=True) for row in official + ours}
        if len(encoded) != 1 or encoded == {"null"}:
            return False, f"different or missing {key}"
    return True, "verified common input, hardware, boundary and thread configuration"


def build_comparison_tables(records, paper, output_dir, thresholds=None):
    """Export all EXP07 comparisons and four figure groups from real records.

    Records use flat metrics and explicit implementation='official'/'ours'.
    Each dataset/protocol cohort must have one input fingerprint and matching
    successful seed/repeat sets; otherwise cross-implementation inference is
    withheld. Means/SD retain all successful
    seeds and timing repeats; raw attempts and failures remain separate CSVs.
    Runtime statistics separate hardware environment IDs and gate any ratio.
    Return a mapping of table names to DataFrames for notebook inspection.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "diagnostics").mkdir(exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    settings = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if settings["metric_threshold"] < 0 or not -1 <= settings["agreement_threshold"] <= 1:
        raise ValueError("Invalid heuristic diagnostic thresholds")
    records = [dict(record) for record in records]
    for row in records:
        row.update(row.get("metrics", {}))
        if row.get("implementation") not in {"official", "ours"}:
            raise ValueError("Unknown implementation in EXP07 record")
    protocols = list(dict.fromkeys(r.get("protocol", "controlled") for r in records)) or ["controlled"]
    comparison, deviations, agreement, runtimes, diagnostic = [], [], [], [], []
    for protocol in protocols:
        for _, reference in paper.iterrows():
            name = reference["dataset"]
            cohort = [r for r in records if r["dataset"] == name and r.get("protocol", "controlled") == protocol]
            parts = {impl: [r for r in cohort if r["implementation"] == impl] for impl in ("official", "ours")}
            # Scientific controls may not be pooled just because names match.
            completed = [r for r in cohort if r.get("status") == "completed"]
            fingerprints = {r.get("dataset_fingerprint") for r in completed}
            controls = {(r.get("k"), r.get("n_clusters")) for r in completed}
            successful_sets = {impl: {(r.get("seed"), r.get("repeat", 0))
                                      for r in parts[impl] if r.get("status") == "completed"}
                               for impl in parts}
            incompatibilities = []
            if len(fingerprints) > 1 or None in fingerprints or len(controls) > 1:
                incompatibilities.append("different or missing input fingerprint or clustering configuration")
            if not successful_sets["official"] or not successful_sets["ours"]:
                incompatibilities.append("one or both implementations lack successful seed/repeat observations")
            elif successful_sets["official"] != successful_sets["ours"]:
                incompatibilities.append("successful seed/repeat cohorts differ across implementations")
            compatible = not incompatibilities
            incompatibility_reason = "; ".join(incompatibilities)
            for metric in METRICS:
                sums = {impl: _metric_summary(parts[impl], metric) for impl in parts}
                row = {"dataset": name, "protocol": protocol, "metric": metric, "k": reference["k"],
                       "n_clusters": reference["n_clusters"], "paper": reference[metric],
                       "paper_aggregation": reference.get("aggregation", "published reported configuration"),
                       "observed_aggregation": "mean of successful seed/repeat observations; sample SD; no best-seed selection",
                       "cohort_compatible": compatible,
                       "cohort_incompatibility_reason": incompatibility_reason}
                for impl in parts:
                    row.update({impl + "_" + key: value for key, value in sums[impl].items()})
                    row[impl + "_status"] = _status(parts[impl])
                comparison.append(row)
                for label, first, second in (("paper_vs_official", reference[metric], sums["official"]["mean"]),
                                             ("paper_vs_ours", reference[metric], sums["ours"]["mean"]),
                                             ("official_vs_ours", sums["official"]["mean"], sums["ours"]["mean"])):
                    calculated = relative_deviation(first, second, settings["zero_tolerance"])
                    if label == "official_vs_ours" and not compatible:
                        calculated = relative_deviation(None, None, settings["zero_tolerance"])
                        calculated["relative_status"] = "incompatible_inputs_or_configuration"
                    deviations.append({"dataset": name, "protocol": protocol, "metric": metric,
                                       "comparison": label, "reference": first, "observed": second,
                                       **calculated,
                                       "cohort_incompatibility_reason": incompatibility_reason if label == "official_vs_ours" else "",
                                       "aggregation": "published reference versus observed mean" if label.startswith("paper") else "observed means"})
            # Compare matched seed/repeat observations only, not cross-products.
            ours_index = {(r.get("seed"), r.get("repeat", 0)): r for r in parts["ours"]}
            if not any(r.get("status") == "completed" for r in parts["official"]):
                agreement.append({"dataset": name, "protocol": protocol,
                                  "status": "unavailable" if cohort else "not_selected",
                                  "reason": "no successful Official prediction" if cohort else "dataset outside selected scope"})
            for official in parts["official"]:
                if official.get("status") != "completed":
                    continue
                ours = ours_index.get((official.get("seed"), official.get("repeat", 0)))
                base = {"dataset": name, "protocol": protocol, "seed": official.get("seed"),
                        "repeat": official.get("repeat", 0), "dataset_fingerprint": official.get("dataset_fingerprint")}
                if not ours or ours.get("status") != "completed":
                    agreement.append({**base, "status": "unavailable", "reason": "matching successful Our prediction unavailable"})
                    continue
                try:
                    if official.get("k") != ours.get("k") or official.get("n_clusters") != ours.get("n_clusters"):
                        raise ValueError("Different k or cluster count")
                    ol, oi = _prediction(official, output)
                    ul, ui = _prediction(ours, output)
                    values = clustering_agreement(ol, ul,
                        official_fingerprint=official.get("dataset_fingerprint"),
                        our_fingerprint=ours.get("dataset_fingerprint"),
                        official_sample_ids=oi, our_sample_ids=ui)
                    agreement.append({**base, **values, "status": "completed"})
                    if min(values["agreement_ari"], values["agreement_nmi"]) < settings["agreement_threshold"]:
                        filename = f"contingency_{_slug(name)}_{_slug(protocol)}_{official.get('seed')}_{official.get('repeat', 0)}.csv"
                        pd.DataFrame(contingency_matrix(ol, ul)).to_csv(output / "diagnostics" / filename, index_label="official_cluster")
                except (OSError, ValueError, KeyError) as error:
                    agreement.append({**base, "status": "unavailable", "reason": str(error)})
            environments = list(dict.fromkeys(r.get("environment_id", "unknown") for r in cohort)) or ["unknown"]
            for environment in environments:
                timed = {impl: [r for r in parts[impl] if r.get("status") == "completed"
                               and r.get("environment_id", "unknown") == environment] for impl in parts}
                eligible, reason = _runtime_eligibility(timed["official"], timed["ours"])
                stats = {impl: _runtime_summary(timed[impl]) for impl in timed}
                denominator = stats["ours"]["median"]
                ratio = stats["official"]["median"] / denominator if eligible and denominator > 0 else np.nan
                runtimes.append({"dataset": name, "protocol": protocol, "environment_id": environment,
                                 **{impl + "_seconds_" + key: value for impl in stats for key, value in stats[impl].items()},
                                 "runtime_ratio": ratio, "speedup_eligible": eligible, "reason": reason,
                                 "ratio_definition": "official median / ours median; >1 means longer official wall time under comparable conditions"})
            ds_deviations = [r for r in deviations if r["dataset"] == name and r["protocol"] == protocol]
            gaps = {pair: max((r["absolute_difference"] for r in ds_deviations if r["comparison"] == pair
                             and math.isfinite(r["absolute_difference"])), default=np.nan)
                    for pair in ("paper_vs_official", "paper_vs_ours", "official_vs_ours")}
            ag = [r for r in agreement if r["dataset"] == name and r["protocol"] == protocol and r["status"] == "completed"]
            min_agreement = min((r["agreement_ari"] for r in ag), default=np.nan)
            large = any(math.isfinite(v) and v > settings["metric_threshold"] for v in gaps.values())
            low = math.isfinite(min_agreement) and min_agreement < settings["agreement_threshold"]
            po, oo = gaps["paper_vs_official"], gaps["official_vs_ours"]
            if not math.isfinite(po) or not math.isfinite(oo):
                hypothesis = "insufficient paired observations; discrepancy unresolved"
            elif oo <= settings["metric_threshold"] and po <= settings["metric_threshold"]:
                hypothesis = "observed consistency at this configuration; does not establish general algorithm equivalence"
            elif oo <= settings["metric_threshold"]:
                hypothesis = "investigate dataset, environment and paper aggregation/protocol differences"
            elif po <= settings["metric_threshold"]:
                hypothesis = "investigate independent implementation details after data and protocol controls"
            else:
                hypothesis = "multiple potential factors; controlled follow-up needed"
            if low and math.isfinite(oo) and oo <= settings["metric_threshold"]:
                hypothesis += "; different partitions can have similar external scores"
            diagnostic.append({"dataset": name, "protocol": protocol, **{key + "_max_absolute": v for key, v in gaps.items()},
                               "minimum_agreement_ari": min_agreement, "requires_investigation": large or low,
                               "cohort_compatible": compatible,
                               "cohort_incompatibility_reason": incompatibility_reason,
                               "observation_category": "confirmed observation" if completed else "unresolved discrepancy",
                               "interpretation_category": "plausible hypothesis", "interpretation": hypothesis,
                               "metric_threshold": settings["metric_threshold"], "agreement_threshold": settings["agreement_threshold"],
                               "threshold_provenance": "EXP07 heuristic; not a paper/instructor requirement",
                               "next_checks": DIAGNOSTIC_CHECKLIST, "causal_explanation_verified": False})
    raw_columns = ["dataset", "protocol", "implementation", "seed", "repeat", "status", "ARI", "NMI", "ACC", "runtime_seconds"]
    tables = {"paper_results": paper.copy(),
              "official_results": _frame([r for r in records if r["implementation"] == "official"], raw_columns),
              "our_results": _frame([r for r in records if r["implementation"] == "ours"], raw_columns),
              "comparison_results": pd.DataFrame(comparison), "relative_deviation": pd.DataFrame(deviations),
              "clustering_agreement": _frame(agreement, ["dataset", "protocol", "seed", "repeat", "status", "agreement_ari", "agreement_nmi", "reason"]),
              "runtime_comparison": pd.DataFrame(runtimes), "diagnostic_summary": pd.DataFrame(diagnostic),
              "result_provenance": _frame([{key: r.get(key) for key in (
                  "config_id", "dataset", "protocol", "implementation", "dataset_fingerprint", "official_commit",
                  "implementation_version", "seed", "repeat", "status", "execution_status", "provenance",
                  "prediction_path", "error_message")} for r in records], raw_columns)}
    for name, frame in tables.items():
        export = frame.copy()
        for column in export:
            if export[column].dtype == object:
                export[column] = export[column].map(lambda v: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
        export.to_csv(output / (name + ".csv"), index=False, na_rep="NA")
    generate_figures(tables, output)
    return tables


def generate_figures(tables, output_dir):
    """Export PNG/PDF figures at 300 dpi using observed values and explicit NA.

    Agreement ARI always shows [-1,1]. Runtime ratios remain absent whenever
    matched measurement conditions are unverified, including fixed upstream
    multiprocessing versus the independent sequential implementation.
    """
    output = Path(output_dir)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    manifest = []

    def save(fig, name, caption):
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(figures / (name + "." + suffix), dpi=300, bbox_inches="tight")
        plt.close(fig)
        manifest.append({"name": name, "png": "figures/" + name + ".png",
                         "pdf": "figures/" + name + ".pdf", "caption": caption})

    comparison = tables["comparison_results"]
    for protocol in comparison["protocol"].unique():
        slug = _slug(protocol)
        selected = comparison[comparison["protocol"] == protocol]
        for metric in METRICS:
            panel = selected[selected["metric"] == metric]
            names = panel["dataset"].tolist()
            x = np.arange(len(names))
            fig, ax = plt.subplots(figsize=(max(6.5, len(names) * .48), 3.5))
            for i, (key, label) in enumerate((("paper", "Paper Table 2"), ("official", "Official"), ("ours", "Ours"))):
                values = panel["paper" if key == "paper" else key + "_mean"].to_numpy(dtype=float)
                ax.bar(x + (i - 1) * .25, values, .25, color=COLORS[key], label=label)
            ax.set_xticks(x, names, rotation=60, ha="right", fontsize=8)
            ax.set_ylim((-1, 1.02) if metric == "ARI" else (0, 1.02))
            ax.set_ylabel(metric + " (raw score)")
            ax.legend(loc="best", fontsize=8)
            ax.set_title(f"{protocol}: published reference and observed means; missing bars = NA", fontsize=9)
            save(fig, f"performance_{slug}_{metric}", f"{metric}: paper Table 2 reference versus successful-run means. Paper seeds/aggregation unspecified; no best-seed selection. Missing bars denote unavailable or unselected cases.")
        deviations = tables["relative_deviation"]
        for pair in ("paper_vs_official", "paper_vs_ours", "official_vs_ours"):
            frame = deviations[(deviations["protocol"] == protocol) & (deviations["comparison"] == pair)]
            pivot = frame.pivot(index="dataset", columns="metric", values="relative_deviation_percent")
            pivot = pivot.reindex(index=list(dict.fromkeys(selected["dataset"])), columns=METRICS)
            values = pivot.to_numpy(dtype=float)
            fig, ax = plt.subplots(figsize=(5, max(3, len(pivot) * .28)))
            cmap = plt.get_cmap("YlOrRd").with_extremes(bad="#dddddd")
            plotted = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, vmin=0,
                                vmax=max(1, float(np.nanmax(values))) if np.isfinite(values).any() else 1)
            ax.set_xticks(range(3), METRICS)
            ax.set_yticks(range(len(pivot)), pivot.index, fontsize=8)
            for i in range(values.shape[0]):
                for j in range(3):
                    ax.text(j, i, f"{values[i,j]:.1f}" if np.isfinite(values[i,j]) else "NA", ha="center", va="center", fontsize=7)
            fig.colorbar(plotted, ax=ax, label="Relative deviation (%)")
            ax.set_title(pair.replace("_", " ") + " / " + protocol, fontsize=9)
            save(fig, f"relative_deviation_{slug}_{pair}", "Relative deviation = |reference-observed|/|reference| ×100. Gray NA includes missing observations and near-zero references. All observed values are cohort means.")
        agreement = tables["clustering_agreement"]
        valid = agreement[(agreement["protocol"] == protocol) & (agreement["status"] == "completed")]
        names = list(dict.fromkeys(selected["dataset"]))
        fig, axes = plt.subplots(2, 1, figsize=(max(6.5, len(names) * .48), 5), sharex=True)
        for ax, metric, color in zip(axes, ("agreement_ari", "agreement_nmi"), (COLORS["official"], COLORS["ours"])):
            summary = valid.groupby("dataset")[metric].mean().reindex(names) if metric in valid else pd.Series(np.nan, index=names)
            ax.bar(np.arange(len(names)), summary.to_numpy(), color=color)
            ax.set_ylim((-1, 1.02) if metric.endswith("ari") else (0, 1.02))
            ax.set_ylabel(metric.replace("agreement_", "Agreement ").upper(), fontsize=8)
        axes[-1].set_xticks(np.arange(len(names)), names, rotation=60, ha="right", fontsize=8)
        axes[0].set_title(f"{protocol}: aligned partition agreement; missing bars = NA", fontsize=9)
        save(fig, f"clustering_agreement_{slug}", "Mean paired-seed agreement on identical ordered feature/label inputs. ARI=1 denotes the same partition up to label permutation. High agreement does not prove general equivalence.")
        runtime = tables["runtime_comparison"]
        runtime = runtime[runtime["protocol"] == protocol]
        fig, axes = plt.subplots(2, 1, figsize=(max(6.5, len(runtime) * .48), 5), sharex=True)
        x = np.arange(len(runtime))
        for i, impl in enumerate(("official", "ours")):
            values = runtime[impl + "_seconds_median"].to_numpy(dtype=float)
            axes[0].bar(x + (i - .5) * .35, values, .35, color=COLORS[impl], label=impl.title())
        axes[0].set_ylabel("Median wall time (s)")
        axes[0].legend(fontsize=8)
        axes[0].set_title(f"{protocol}: individual wall times; equivalence required for ratios", fontsize=9)
        ratios = runtime["runtime_ratio"].to_numpy(dtype=float)
        axes[1].bar(x, ratios, color="#238948")
        axes[1].axhline(1, color="gray", lw=.8, linestyle="--")
        axes[1].set_ylabel("Official / Ours")
        if not np.isfinite(ratios).any():
            axes[1].text(.5, .6, "NA: equivalent measurement conditions unverified", ha="center", transform=axes[1].transAxes, fontsize=8)
        labels = runtime["dataset"].tolist()
        if runtime["dataset"].duplicated().any():
            labels = [str(r["dataset"]) + " / " + str(r["environment_id"])[:8] for _, r in runtime.iterrows()]
        axes[1].set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
        save(fig, f"runtime_comparison_{slug}", "Algorithm-call wall times exclude loading, imports, process startup, normalization, evaluation and tracking. Medians/IQR and sample counts are exported; separate hardware environments are not pooled. Ratio is undefined unless hardware, boundary and thread conditions are verified equivalent.")
    (figures / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
