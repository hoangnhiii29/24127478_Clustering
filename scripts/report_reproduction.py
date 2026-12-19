"""Create the EXP01–04 reproduction report from saved experiment checkpoints."""

from collections import Counter
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from src.experiment_store import ROOT, save_json, utc_now, validate_run


RUN_NAMES = ["exp01_full", "exp02_reported", "exp02_grid", "exp03_full", "exp04_full"]


def main():
    """Summarize actual configurations; never infer performance for missing runs."""
    bundles = {}
    summary = []
    for name in RUN_NAMES:
        output = ROOT / "results" / "reproduction" / name
        if not (output / "manifest.json").is_file():
            continue
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        records = [json.loads((output / "configurations" / (cid + ".json")).read_text(encoding="utf-8"))
                   for cid in manifest["active_configuration_ids"]]
        validation = validate_run(output)
        completed = [r for r in records if r["status"] == "completed"]
        counts = dict(Counter(r["status"] for r in records))
        row = {"run": name, "experiment": manifest["experiment"], "stage": manifest["stage"],
            "reproduction_status": manifest.get("reproduction_status", "PARTIAL_REPRODUCTION" if completed else "NOT_COMPLETED"), "status_counts": counts,
            "datasets_with_results": len({r["dataset"] for r in completed}),
            "completed_methods_or_variants": sorted({r["variant"] for r in completed}),
            "configuration_records": len(records), "provenance": validation,
            "artifact_inventory_present": bool(manifest.get("artifact_hashes")),
            "reused_completions": sum(bool(r.get("reused_from")) for r in completed),
            "figures": [p.name for p in output.glob("*.png")],
            "tables": [p.name for p in output.glob("*.csv")]}
        if name in ("exp02_grid", "exp03_full"):
            tango = [r for r in records if r["algorithm"] == "TANGO"]
            row["TANGO_status_counts"] = dict(Counter(r["status"] for r in tango))
            row["datasets_with_all_99_TANGO_k_processed"] = sum(
                sum(r["status"] not in ("pending", "running") for r in tango if r["dataset"] == dataset) == 99
                for dataset in {r["dataset"] for r in tango})
        bundles[name] = (output, manifest, records)
        summary.append(row)
    evidence = ROOT / "results" / "reproduction_validation"
    evidence.mkdir(parents=True, exist_ok=True)
    save_json(evidence / "experiment_status.json", {"created_at": utc_now(), "runs": summary})
    tests = "See JUnit in results/reproduction_validation/pytest_results.xml."
    junit = evidence / "pytest_results.xml"
    if junit.is_file():
        suites = ET.parse(junit).getroot()
        suites = list(suites) if suites.tag == "testsuites" else [suites]
        totals = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
        tests = f"{totals['tests']} tests, {totals['failures']} failures, {totals['errors']} errors, and {totals['skipped']} skipped."
    lines = ["# TANGO reproduction report — EXP01–04", "",
        "Work began on 13 December 2026 (Asia/Saigon). This report uses recorded experiment checkpoints. "
        "Unexecuted settings have no measured scores.", "",
        f"Snapshot time `{utc_now()}`. The manifests and `state.json` contain the latest counts while "
        "continuation is running. The report can be regenerated after the sequence completes.", "",
        "## A. Implementation and verification", "",
        "EXP01–04 reuse the independent core based on the 19-page paper and the project requirements. "
        "The 20 data assets come from commit `8ce4d380293b29853f4e4cbb13679e8e1f6722aa`. "
        "All 16 benchmark datasets match the shapes and class counts in Table 1, including the original "
        "64-dimensional autoencoder features.", "",
        "The core adds a memory preflight and optional budget in `src/model.py` and reports overflow in "
        "`src/typicality.py`. This stage introduced `datasets.py`, `baselines.py`, `resources.py`, "
        "`experiment_variants.py`, `experiment_store.py`, `experiment_artifacts.py`. "
        "It also added the four runners and shared protocol in `experiments/`, data and reference preparation, "
        "offline tracking, notebook validation, four Jupyter notebooks, configurations, references, manifests, "
        "and tests. The instructor approved Google Colab and Jupyter for the project.", "",
        "The README and ignore rules were updated at this stage. The existing requirements covered the environment, "
        "and the earlier debug notebook and validation results were preserved.", "",
        tests, "",
        "The checks cover typicality against a linear solve, widest paths against a max–min oracle, "
        "normalized cut, duplicates, ties, zero graphs, ablation components, checksum tampering, "
        "interruption and resume, stale source rejection, corrupted output recovery, and concurrent write locks. "
        "Disconnected graphs retain their original edges and warnings.", "",
        "## B. Experiment status", "",
        "`full` describes the requested execution scope. The dataset count includes every dataset "
        "with at least one completed method.", "",
        "| Run | Classification | Datasets with results | Methods or variants | Completed | Failed | Invalid | Unavailable records | Pending |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        counts = row["status_counts"]
        lines.append(f"| {row['run']} | {row['reproduction_status']} | {row['datasets_with_results']} | "
            f"{len(row['completed_methods_or_variants'])} | {counts.get('completed',0)} | {counts.get('failed',0)} | "
            f"{counts.get('invalid',0)} | {counts.get('unavailable',0)} | {counts.get('pending',0)} |")
    lines += ["", "An unavailable scope record represents the entire grid for its method and dataset. "
        "The Appendix C.1 grid is recorded in `protocol.json` and `configs/paper_protocol.json`. "
        "QKSPP has 99 × 11 = 1,089 settings per dataset. CPF presets and USPEC grid endpoints remain unresolved.", ""]
    for row in summary:
        if "TANGO_status_counts" in row:
            lines += [f"- {row['run']} reports TANGO counts `{json.dumps(row['TANGO_status_counts'])}`. "
                f"Datasets with all 99 k values processed total {row['datasets_with_all_99_TANGO_k_processed']}. "
                f"The run reused {row['reused_completions']} completed configurations with matching hashes."]
    lines += ["", "### Artifact index", ""]
    for row in summary:
        lines.append(f"- `{row['run']}` has figures `{', '.join(row['figures']) or 'not generated'}` "
                     f"and tables `{', '.join(row['tables']) or 'not generated'}`.")
    lines += ["", "### EXP01", "",
        "The saved run processed 536 configurations across all four original datasets with k values 20, 30, 70, and 30. "
        "Figure 4 does not publish the full metrics, so the metric table supplements it. "
        "`figure_04_reproduction.png/.pdf` visualizes stages, modes, and observed retained and cut edges.", "",
        "Quick Shift and DPC use the paper's A and ρ with a project-defined threshold grid. "
        "The primary criterion is c ≤ q ≤ 2c. DS1 and DS4 start with 8 and 10 forest roots, respectively, "
        "above the maximum of 6. Cutting can only increase the number of sub-clusters. The corresponding "
        "primary panels therefore report NA. `supplementary_figure_04_unconstrained.png/.pdf` shows the observed "
        "best-ARI fallback, and `synthetic_selected_configurations.csv` records selection and eligibility. "
        "The Figure 4 reproduction remains incomplete despite processing every planned setting.", ""]
    if "exp01_full" in bundles:
        full = [r for r in bundles["exp01_full"][2] if r["status"] == "completed" and r["variant"] == "TANGO"]
        lines += ["| Dataset | ARI (%) | NMI (%) | ACC (%) | Modes |", "|---|---:|---:|---:|---:|"]
        for r in sorted(full,key=lambda r:r["dataset"]):
            lines.append(f"| {r['dataset']} | {r['ARI']*100:.4f} | {r['NMI']*100:.4f} | {r['ACC']*100:.4f} | {r.get('n_modes')} |")
    lines += ["", "### EXP02", "",
        "Stage A runs TANGO and KNN-SC on all 16 datasets with the Table 2 settings. "
        "Nine specialized baselines lack verified executable adapters. The tables and figures retain "
        "all 16 × 11 cells with NA for unavailable results. [Dataset and baseline provenance](dataset_and_baseline_provenance.md)", "",
        "Several Stage A results differed substantially from the paper. The pre-grid investigation "
        "documents supplementary tests alongside the main results, with seed 42 fixed. "
        "[Stage A diagnostics](stage_a_diagnostics.md)", ""]
    if "exp02_reported" in bundles:
        reference = {}
        with (ROOT / "references" / "paper_table_2.csv").open(encoding="utf-8") as stream:
            reference = {(r["dataset"],r["algorithm"]):r for r in csv.DictReader(stream)}
        lines += ["| Dataset | Paper ARI (%) | Reproduced ARI (%) | Difference (pp) | NMI (%) | ACC (%) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in bundles["exp02_reported"][2]:
            if r["algorithm"] != "TANGO" or r["status"] != "completed":
                continue
            p = float(reference[(r["dataset"],"TANGO")]["paper_ari"])*100
            lines.append(f"| {r['dataset']} | {p:.2f} | {r['ARI']*100:.4f} | {r['ARI']*100-p:+.4f} | {r['NMI']*100:.4f} | {r['ACC']*100:.4f} |")
        for method in ("TANGO", "KNN-SC"):
            actual = [r for r in bundles["exp02_reported"][2] if r["algorithm"] == method and r["status"] == "completed"]
            differences, matched = [], []
            for r in actual:
                p = reference[(r["dataset"], method)]
                differences.append(abs(r["ARI"]-float(p["paper_ari"]))*100)
                if all(round(r[m]*100, 2) == round(float(p["paper_"+m.lower()])*100, 2)
                       for m in ("ARI", "NMI", "ACC")):
                    matched.append(r["dataset"])
            if actual:
                lines += ["", f"{method} matches all three metrics to two decimal places on {len(matched)}/{len(actual)} "
                    f"datasets ({', '.join(matched)}). Mean absolute ARI deviation is "
                    f"{sum(differences)/len(differences):.5f} pp and the maximum is {max(differences):.5f} pp."]
    lines += ["", "`paper_vs_reproduction.csv` reports signed and absolute differences in percentage points "
        "and relative error in percent. Relative error is undefined at a zero reference and can be large "
        "near zero. The Figure 5 reproduction, Table 2 reproduction, deviation heatmaps, and runtime tables "
        "use observed results. The subset of executed baselines leaves the overall ranking unresolved.", "",
        "### EXP03", "",
        "The planned scope covers six datasets, four algorithms, and k = 2 through 100, with beta 0.7 "
        "for QKSPP and 0.5 for CPF. An unavailable baseline record covers all 99 values of k for the "
        "corresponding dataset. Reuse requires matching checksums, preprocessing, parameters, seed, and "
        "source and package fingerprints. Figure 9 retains gaps between observations. The stability "
        "summary covers observed results only.", "",
        "### EXP04", "",
        "EXP04 covers eight datasets and four variants. TANGO-a applies point-level PBSim and spectral "
        "clustering. TANGO-b uses the roots of the strict-density dependency forest. TANGO-c directly "
        "uses the sub-cluster labels. Full TANGO uses the same core as EXP02 and EXP03. The TANGO-b rule "
        "and shared Table 2 k values are project choices. Runs with q < c or insufficient memory retain "
        "their recorded status. A negative drop records an ablated variant outperforming the full method. "
        "Figure 10 lacks numerical bar values for an exact comparison.", "",
        "## C. Deviations, unknowns and paper discrepancies", "",
        "- `PAPER_EXPLICIT` covers the data assets, Table 1 shapes and class counts, Min–Max scaling, known "
        "cluster counts, reported TANGO k values, and all 176 Table 2 rows with 528 metric cells. Two paper rows retain NA.",
        "- `IMPLEMENTATION_DECISION` covers seed 42, arithmetic-mean NMI, Hungarian ACC, deterministic ties, "
        "and scikit-learn spectral clustering with precomputed affinity, ARPACK, K-means, and n_init=20. "
        "The oracle selection uses ground-truth labels to rank by ARI and reports NMI and ACC from the same configuration.",
        "- `UNRESOLVED` covers the difference between C = 1 within a sub-cluster and cross-edge Aρᵢρⱼ, "
        "which can exceed 1. The implementation retains Algorithm 3's contraction and raw weights. "
        "Endpoint membership identifies cross-edges, including those with weight 1.",
        "- `UNRESOLVED` covers the Table 2 settings k = 198 for DPC-DBFN on wdbc and k = 190 for KNN-SC "
        "on ver2, both above Appendix C.1's upper bound of 100. Banknote TANGO scores are "
        "96.24/93.17/99.05 in Figure 5 and 96.53/93.59/99.13 in Table 2. Table 2 is the primary reference "
        "for the reported-settings protocol.",
        "- `IMPLEMENTATION_DECISION` and `UNRESOLVED` cover the decision to keep the 47 DS3 noise labels "
        "at −1 as a category and use eight target clusters. The paper leaves the Figure 4 noise policy, "
        "original TANGO-b rule, Figure 10 k values, manual core selections, and CPF presets unspecified.",
        "- `DEVIATION` covers the project-defined Figure 4 threshold search. Ineligible primary panels "
        "retain NA and fallback results are supplementary. Nine unavailable baselines and pending grid "
        "settings limit the reproduced scope.", "",
        "## D. Reproduction, tracking and validation", "",
        "Four Jupyter notebooks verify artifacts and call the independent runners when configured. "
        "`python -m scripts.validate_reproduction_notebooks` runs all cells in a clean local kernel "
        "and records the execution scope. The offline W&B evidence in `results/reproduction_tracking/` "
        "records configurations, status, metrics, parameters, seed, runtime, modes, versions, and environment. "
        "The README documents hosted Colab and public W&B evidence. "
        "[PowerShell commands](reproduction_execution.md) · [Colab and W&B verification](../README.md#colab-and-wb-verification)", "",
        "| Run | Provenance is valid | Configurations checked | Artifacts examined |", "|---|---|---:|---:|"]
    for row in summary:
        v=row["provenance"]
        validation_label = str(v["valid"])
        if v["valid"] and not row["artifact_inventory_present"]:
            validation_label = "Checkpoint valid. Artifact inventory pending."
        lines.append(f"| {row['run']} | {validation_label} | {v['checked_configurations']} | {v['checked_artifacts']} |")
    lines += ["", "Unit and integration test evidence is saved in `results/reproduction_validation/`. "
        "Local Jupyter evidence consists of the executed notebook and `validation.json` in the selected output. "
        "The memory preflight estimates six q × q float64 matrices. Timing records are single-threaded "
        "measurements from one run and depend on the machine load.", "",
        "## E. Pending work and checkpoint continuation", "",
        "The initialized grid includes pending configurations. Unavailable scopes require compatible "
        "algorithm adapters, runtimes, and licenses. Missing manual core choices and presets remain unresolved.", "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -m experiments.exp02_benchmark --mode resume --output results/reproduction/exp02_grid",
        ".\\.venv\\Scripts\\python.exe -m experiments.exp03_sensitivity --mode resume --output results/reproduction/exp03_full",
        ".\\.venv\\Scripts\\python.exe -m experiments.exp04_ablation --mode resume --output results/reproduction/exp04_full --retry-failed",
        "```", "",
        "Changes to the implementation, protocol, data, or package versions require a new output directory. "
        "The runner rejects stale results. This report covers the four reproduction experiments and their planned analyses.", ""]
    continuation_states = sorted((ROOT / "results" / "reproduction_continuation").glob("*/state.json"),
                                 key=lambda path: path.stat().st_mtime)
    if continuation_states:
        state_path = continuation_states[-1]
        state = json.loads(state_path.read_text(encoding="utf-8"))
        lines += [f"Continuation recorded PID `{state.get('pid')}` with status `{state.get('status')}`. "
            f"The state and logs are under `{state_path.relative_to(ROOT).as_posix()}`. "
            "Check the PID and state file for current status.", ""]
    lines += ["## Files added for the reproduction", ""]
    legacy = {
        "src/__init__.py", "src/utils.py", "src/typicality.py", "src/similarity.py",
        "src/path_similarity.py", "src/model.py", "src/metrics.py", "src/dependency.py",
        "tests/test_typicality.py", "tests/test_similarity.py", "tests/test_path_similarity.py",
        "tests/test_model.py", "tests/test_metrics.py", "tests/test_dependency.py",
        "scripts/__init__.py", "scripts/validation_common.py", "scripts/validate_wdbc.py",
        "scripts/validate_tango.py", "scripts/record_independent_state.py",
        "scripts/execute_debug_notebook.py", "scripts/build_debug_notebook.py",
        "docs/validation_report.md", "docs/python_crash_diagnostic.md", "docs/implementation_plan.md",
        "docs/implementation_notes.md", "docs/algorithm_design.md", "notebooks/00_algorithm_debug.ipynb",
    }
    new_files = set()
    for directory in ("src", "tests", "scripts", "docs", "notebooks", "experiments", "configs", "references"):
        for path in (ROOT / directory).rglob("*"):
            relative = path.relative_to(ROOT).as_posix()
            if (path.is_file() and path.suffix in (".py", ".ipynb", ".md", ".json", ".csv")
                    and relative not in legacy
                    and "__pycache__" not in path.parts
                    and ".ipynb_checkpoints" not in path.parts):
                new_files.add(relative)
    new_files.add("docs/experimental_reproduction_report.md")
    lines += [f"- `{name}`" for name in sorted(new_files)]
    lines += ["", "Dataset and experiment manifests list the full paths and hashes for generated "
        "datasets and individual configuration artifacts.", ""]
    destination = ROOT / "docs" / "experimental_reproduction_report.md"
    destination.write_text("\n".join(lines),encoding="utf-8")
    print(destination)
    print(json.dumps({"runs":summary},ensure_ascii=False,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
