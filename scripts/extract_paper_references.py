"""Extract Table 2 and preserve Figure 5's separate banknote reference.

Input is pdftotext -layout extraction of the supplied paper, not author code.
The extraction asserts all 16 x 11 rows and all reported TANGO k values.
"""

import csv
import json
from pathlib import Path
import re

from src.baselines import BASELINES, baseline_manifest
from src.datasets import ABLATION_DATASETS, REAL_DATASETS, REPORTED_K, SENSITIVITY_DATASETS, SPECS, SYNTHETIC_K, dataset_manifest


ROOT = Path(__file__).resolve().parents[1]


def parameters(algorithm, value):
    """Decode published parameter columns without filling unspecified settings."""
    if value == "/":
        return {"minimum_proportion": 0.018} if algorithm == "LDP-MST" else {}
    bits = value.split(" / ")
    if algorithm in {"DCDP-ASC", "NDP-Kmeans"}:
        return {"noise_ratio": float(bits[0])}
    if algorithm in {"CPF", "QKSPP"}:
        return {"k": int(bits[0]), "beta": float(bits[1])}
    if algorithm == "USPEC":
        return {"k": int(bits[0]), "n_representatives": int(bits[1])}
    return {"k": int(bits[0])}


def write_csv(path, rows):
    """Write named records using UTF8 and explicit schema."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Create structured paper facts, protocol grids and verified manifests."""
    ref = ROOT / "references"
    config = ROOT / "configs"
    ref.mkdir(exist_ok=True)
    config.mkdir(exist_ok=True)
    text = (ROOT / "data" / "paper_extracted.txt").read_text(encoding="utf-8")
    start = text.index("Dataset    Metric   LDP-SC")
    end = text.index("Table 2. Results", start)
    segment = text[start:end]
    metric_lines = {metric: re.findall(r"^\s*" + re.escape(metric) + r"\s+(.+)$", segment, re.MULTILINE) for metric in ("ARI", "NMI", "ACC", "Par.")}
    assert all(len(lines) == 16 for lines in metric_lines.values())
    algorithms = BASELINES + ["TANGO"]
    rows = []
    for index, dataset in enumerate(REAL_DATASETS):
        values = {metric: line[index].split() for metric, line in metric_lines.items() if metric != "Par."}
        param_values = re.split(r"\s{2,}", metric_lines["Par."][index].strip())
        assert len(param_values) == 11, (dataset, param_values)
        assert all(len(v) == 11 for v in values.values())
        assert int(param_values[-1]) == REPORTED_K[dataset]
        for column, algorithm in enumerate(algorithms):
            row = {"dataset": dataset, "algorithm": algorithm}
            for metric in ("ARI", "NMI", "ACC"):
                val = values[metric][column]
                row[f"paper_{metric.lower()}"] = None if val == "/" else float(val) / 100
            row.update(reported_parameters=param_values[column], parameters_json=json.dumps(parameters(algorithm,param_values[column]), sort_keys=True), reference_location="Table 2, p.14", score_units="raw score; paper displayed percent", provenance_category="PAPER_EXPLICIT", paper_status="not_produced" if row["paper_ari"] is None else "reported")
            rows.append(row)
    write_csv(ref / "paper_table_2.csv", rows)
    figure = [{**r, "reference_location": "Figure 5, p.9"} for r in rows]
    banknote = next(r for r in figure if r["dataset"] == "banknote" and r["algorithm"] == "TANGO")
    banknote.update(paper_ari=0.9624, paper_nmi=0.9317, paper_acc=0.9905)
    write_csv(ref / "paper_figure_5.csv", figure)
    write_csv(ref / "dataset_manifest.csv", [{**m, "label_distribution": json.dumps(m.get("label_distribution", {}), sort_keys=True)} for m in dataset_manifest()])
    write_csv(ref / "baseline_manifest.csv", baseline_manifest())
    grid = {
        "provenance_category": "PAPER_EXPLICIT except fields explicitly tagged",
        "reference": "TANGO.pdf Section 5.2, Appendix C.1/C.5/C.6 and Figures 4/9/10",
        "seed": {"value": 42, "category": "IMPLEMENTATION_DECISION; paper does not report seed"},
        "selection_metric": {"value": "ARI", "category": "IMPLEMENTATION_DECISION; NMI and ACC from same winning configuration; oracle-style benchmark"},
        "EXP01": {"datasets": list(SYNTHETIC_K), "tango_k": SYNTHETIC_K, "baseline_grid_category": "IMPLEMENTATION_DECISION; Figure4 does not publish grid"},
        "EXP02": {"datasets": REAL_DATASETS, "table1_specs": SPECS, "reported_tango_k": REPORTED_K, "algorithms": algorithms, "stage_a": "Table2 reported parameters including out-of-C1-range settings, kept separate", "stage_b": {
            "TANGO": {"k": list(range(2,101))}, "LDP-SC": {"k": list(range(2,101))}, "DEMOS": {"k": list(range(2,101)), "core_selection": "UNRESOLVED; best-performing manual selection in paper"}, "QKSPP": {"k": list(range(2,101)), "beta": [i/10 for i in range(11)]}, "DPC-DBFN": {"k": list(range(2,101))}, "KNN-SC": {"k": list(range(2,101))}, "DCDP-ASC": {"noise_ratio": [i/1000 for i in range(201)], "core_selection": "UNRESOLVED; best-performing manual selection in paper"}, "NDP-Kmeans": {"noise_ratio": [i/1000 for i in range(201)]}, "LDP-MST": {"minimum_proportion": [0.018]}, "CPF": {"presets": None, "status": "UNRESOLVED; exact k,beta presets not enumerated in paper; do not invent a Cartesian grid"}, "USPEC": {"n_representatives_min": 100, "n_representatives_max": 1000, "step": 100, "small_dataset_upper": "nearest multiple of 100 below n; n<100 unresolved; Table2 Leukemia reports 70", "k": "all possible values under representative count; endpoints unresolved"}}, "nominal_tango_stage_b_configurations": 1584},
        "EXP03": {"datasets": SENSITIVITY_DATASETS, "algorithms": ["DPC-DBFN", "QKSPP", "CPF", "TANGO"], "k": list(range(2,101)), "fixed_beta": {"QKSPP": 0.7, "CPF": 0.5}},
        "EXP04": {"datasets": ABLATION_DATASETS, "variants": ["TANGO-a", "TANGO-b", "TANGO-c", "TANGO"], "k": {n: REPORTED_K[n] for n in ABLATION_DATASETS}, "k_category": "IMPLEMENTATION_DECISION; controlled-ablation Table2 k, C6 does not publish k", "tango_b": "UNRESOLVED; exact replacement mode-selection rule not published"},
    }
    (config / "paper_protocol.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")
    print(f"Extracted {len(rows)} dataset/algorithm reference rows; 528 score cells; retained two paper NA rows.")


if __name__ == "__main__":
    main()
