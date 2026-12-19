"""Build the four Jupyter/Colab artifact-review notebooks without running benchmarks."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from scripts.notebook_common import environment_cells, write_notebook
from scripts.notebook_control_cells import with_controls


ROOT = Path(__file__).resolve().parents[1]

SPECS = [
    {
        "id": "EXP01", "file": "01_synthetic_datasets.ipynb", "runner": "exp01_synthetic",
        "title": "Visualization on Synthetic Datasets", "reference": "Section 5.1, Figure 4 (page 8)",
        "objective": "Observe modes, held/cut dependencies, sub-clusters and final clustering; compare Quick Shift and DPC.",
        "datasets": "Four rows of corresponding data Figure 4; see manifest dataset to distinguish between original data, unverified correspondence and approximate data. Not substituted by make_moons/make_circles implicitly.",
        "algorithms": "Quick Shift and DPC according to Section 3; TANGO typicality according to Algorithm 2; final TANGO according to Algorithm 3. The color represents the actual labels from each run, the red arrow is the dependency cut, the black star is the modes.",
        "parameters": "PAPER_EXPLICIT: TANGOk 20, 30, 70, 30. Target clusters are from ground truth. Quick Shift/DPC's search space and logical cluster number criteria must be saved in the configuration; they are not fully captioned.",
        "figure": "figure_04_reproduction.png", "table": "synthetic_metrics.csv",
        "limitation": "Figure 4 does not fully publish the metric; synthetic_metrics.csv is supplementary quantitative evaluation. Correspondence shapes, sample counts and coordinates must be checked separately. Smoke execution does not prove to have reconstructed the original four rows.",
        "extra": "",
    },
    {
        "id": "EXP02", "file": "02_real_world_benchmark.ipynb", "runner": "exp02_benchmark",
        "title": "Clustering on Real-World Datasets", "reference": "Section 5.2; Figure 5; Tables 1–2; Appendix C.1–C.2",
        "objective": "Refer the previous reported parameters, then search for the full Appendix C.1, keep all completed/failed/invalid/unavailable configurations.",
        "datasets": "16 datasets according to Table 1: wdbc, heartEW, segmentation, semeion, semeionEW, ver2, synthetic-control, waveform, CongressEW, mfeat-zer, ionosphereEW, banknote, isolet1234, Leukemia, MNIST (AE), Umist (AE). Min-Max normalization; it uses the correct 64-dimensional AE data asset if any. Check checksum and shape before running.",
        "algorithms": "LDP-SC, DCDP-ASC, LDP-MST, NDP-Kmeans, DEMOS, CPF, QKSPP, DPC-DBFN, USPEC, KNN-SC and TANGO. Baselines not yet validly implemented must display unavailable/NA. TANGO is a paper-independent implementation; it does not take author results as group results.",
        "parameters": "PAPER_EXPLICIT: k=2..100 for TANGO/LDP-SC/DEMOS/QKSPP/DPC-DBFN/KNN-SC; noise ratio=0..0.2 step 0.001; QKSPP beta=0..1 step 0.1; LDP-MST proportion=0.018; CPF presets; USPEC representative counts as C.1. Stage reported and grid separated. ARI is the primary selection metric selected by the group; NMI/ACC is taken from the same configuration. Ground truth tuning is an oracle-style benchmark.",
        "figure": "figure_05_reproduction.png", "table": "paper_vs_reproduction.csv",
        "limitation": "The discrepancy between Figure 5 and Table 2 for banknote is documented separately. Table 2 is the primary reference for reported parameters. DPC-DBFN wdbc=198 and KNN-SCver2=190 are outside the description of k<=100. Manual core selection and CPF presets have not been published enough to speculate on themselves. NA does not convert to zero; relative error undefined at paper score=0.",
        "extra": " --stage reported",
    },
    {
        "id": "EXP03", "file": "03_parameter_sensitivity.ipynb", "runner": "exp03_sensitivity",
        "title": "Effects of the Hyperparameter k", "reference": "Appendix C.5; Figure 9 (page 18)",
        "objective": "Assess the ARI/NMI/ACC path, modes and runtime by k; determine sensitivity from the data that has been run, not intrinsically failures.",
        "datasets": "The correct order: wdbc, CongressEW, heartEW, isolet1234, mfeat-zer, MNIST (AE). Dataset representation, checksum and Min-Max preprocessing must be the same as EXP02.",
        "algorithms": "Right order DPC-DBFN, QKSPP, CPF, TANGO. Only reuse EXP02 when the dataset, preprocessing, implementation, entire parameters, seed and provenance are compatible.",
        "parameters": "PAPER_EXPLICIT: k=2,3,...,100; QKSPPbeta=0.7; CPFbeta=0.5 is fixed. Do not use the best-over-beta from EXP02 as a fixed-beta line. Seed, solver and parameters not specified on paper must be marked IMPLEMENTATION_DECISION.",
        "figure": "figure_09_reproduction.png", "table": "parameter_stability_summary.csv",
        "limitation": "Mean/std/range, adjacent differences and k ratios reaching 95% of the best ARI are supplementary analysis. Adjacent differences are calculated only when two consecutive ks have a result; they do not connect through gaps. Lack of baseline or lack of k does not support the most stable TANGO conclusion.",
        "extra": "",
    },
    {
        "id": "EXP04", "file": "04_original_ablation.ipynb", "runner": "exp04_ablation",
        "title": "Original Ablation Study", "reference": "Appendix C.6; Figure 10 (page 18)",
        "objective": "Measuring the contribution of mode-seeking, typicality and spectral aggregation by controlled ablation, keeps both variants better case full TANGO.",
        "datasets": "True order: heartEW, segmentation, semeion, semeionEW, waveform, ionosphereEW, isolet1234, Umist (AE). Representation and preprocessing are similar to EXP02.",
        "algorithms": "TANGO-a: Each point is vertex, path-based spectral direct, no mode-seeking. TANGO-b: mode-seeking is not typical and then aggregation; alternative rules must be recorded separately and marked approximate if not specified from paper. TANGO-c: typicality sub-cluster labels directly, not clustering numbers. TANGO: full pipeline, same core EXP02/EXP03.",
        "parameters": "IMPLEMENTATION_DECISION: controlled ablation using Table 2 TANGO k: heartEW=35, segmentation=98, semeion=19, semeionEW=21, waveform=50, ionosphereEW=15, isolet1234=48, Umist (AE)=6. Let's add k to the four variants. Paper does not confirm that it is the settings Figure 10; rule TANGO-b see ablation_configuration.json and protocol.json. Check the memory before dense n×n affinity of TANGO-a.",
        "figure": "figure_10_reproduction.png", "table": "ablation_performance_drop.csv",
        "limitation": "Details TANGO-b and ablation k of the author have not been fully disclosed. Do not declare exact Figure 10 reproduction when using the substitute rule. Relative drop undefined when full score=0; negative drop is kept. The number of modes/predicted clusters and runtime are supplementary metrics.",
        "extra": "",
    },
]


def build(spec):
    """Write a sequential notebook; keep protocols and verification in shared modules."""
    cells = []

    def markdown(text):
        cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(dedent(text).strip()))

    identifier, module = spec["id"], spec["runner"]
    markdown(f"# 1. {identifier} — {spec['title']}\n\nJupyter notebook to run back the process or read provenance artifacts. Calculations use a common runner/module; keep the seed, protocol and old results.")
    cells.extend(environment_cells())
    code('''
        import json
        import pandas as pd
        from IPython.display import Markdown, Image, display
        from src.experiment_artifacts import load_artifact_bundle
    ''')
    markdown(f"## 2. Paper reference\n\n{spec['reference']}. Source of truth: `paper/TANGO.pdf`; platform override: `AGENTS.md`. The difference between PAPER_EXPLICIT, PAPER_INFERRED, IMPLEMENTATION_DECISION, UNRESOLVED and DEVIATION.")
    markdown(f"## 3. Research objective\n\n{spec['objective']}")
    markdown("## 4. Experimental settings\n\nDefault Seed 42 is IMPLEMENTATION_DECISION. Raw metrics: ARI, NMI arithmetic averaging and ACC with Hungarian matching. Just multiply 100 when presenting. Environment, thread settings, source/dataset hashes and warnings are stored in manifest/records. Runner manages scientific configuration; notebook does not change seed, k or solver.")
    markdown(f"## 5. Dataset description\n\n{spec['datasets']}")
    markdown(f"## 6. Algorithm description\n\n{spec['algorithms']}")
    markdown(f"## 7. Hyperparameter configuration\n\n{spec['parameters']}")
    markdown(f'''## 8. Execution or artifact-loading workflow

    By default, only read artifacts. At the bottom of the cell is Run All to run a
    new run. `smoke` only checks pipeline; `full` keeps configured range; `resume`
    continues correct output directory and checks source/data hashes. Lack of
    artefacts showing pending; notebooks do not generate metrics themselves.

    Review select public scope: `TANGO_RUN_DIR` specifies specific run;
    `TANGO_REVIEW_SCOPE=full` selects full EXP03/EXP04;
    `TANGO_BENCHMARK_STAGE=grid` selects grid EXP02 (definition `reported`).
    Although EXP03 remains a checkpoint, EXP04 remains smoke until full anchors
    are browsed by the user. Choose full no self-confidence or run scientific
    fits.

    Before the new experiment, prepare fixed data assets with `python -m scripts.prepare_datasets`
    from project root (network requirements). In Colab:
    `subprocess.run([sys.executable, "-m", "scripts.prepare_datasets"], check=True)`. No loading
    of the TANGO algorithm code. W&B uses the mode/project/entity selected in Cell A.
    Corresponding CLI: `python -m experiments.{module}` with the flags in the lower cell.
    ''')
    code(f'''
        RUN_DIRECTORY = os.environ.get("TANGO_RUN_DIR", "")
        EXECUTE_EXPERIMENT = WORKFLOW_MODE in ("fresh", "resume") or os.environ.get("TANGO_EXECUTE_EXPERIMENT") == "1"
        EXECUTION_MODE = "resume" if WORKFLOW_MODE == "resume" else os.environ.get("TANGO_EXECUTION_MODE", "smoke")
        OUTPUT_DIRECTORY = os.environ.get(
            "TANGO_EXPERIMENT_OUTPUT", f"results/reproduction/{identifier.lower()}_notebook_{{__import__('time').time_ns()}}")
        WANDB_MODE = os.environ.get("TANGO_WANDB_MODE", "offline")
        STAGE = os.environ.get("TANGO_BENCHMARK_STAGE", "reported")
        if EXECUTE_EXPERIMENT:
            if EXECUTION_MODE == "resume" and not os.environ.get("TANGO_EXPERIMENT_OUTPUT"):
                raise ValueError("Resume requires explicit TANGO_EXPERIMENT_OUTPUT")
            if EXECUTION_MODE not in ("smoke", "full", "resume"):
                raise ValueError("EXECUTION_MODE must be smoke, full or resume")
            _command = [sys.executable, "-m", "experiments.{module}",
                        "--mode", EXECUTION_MODE, "--output", OUTPUT_DIRECTORY,
                        "--wandb", WANDB_MODE]
            _command += wandb_cli_args()
            if "{identifier}" == "EXP02":
                _command += ["--stage", STAGE]
            subprocess.run(_command, cwd=project_root, check=True)
            RUN_DIRECTORY = OUTPUT_DIRECTORY
    ''')
    code(f'''
        _run_root = project_root / "results" / "reproduction"
        run_options = []
        for _manifest_path in sorted(_run_root.glob("**/manifest.json"),
                                     key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if _manifest.get("experiment", _manifest.get("experiment_id")) == "{identifier}":
                run_options.append(str(_manifest_path.parent.relative_to(project_root)))
        from scripts.notebook_runtime import select_historical_run
        selected_run = select_historical_run(project_root, "{identifier}", RUN_DIRECTORY)
        run_directory = project_root / selected_run
        from scripts.notebook_runtime import historical_source_for
        producer_source = historical_source_for(project_root, run_directory, execute=EXECUTE_EXPERIMENT)
        bundle = load_artifact_bundle(run_directory, expected_experiment="{identifier}", historical_source=producer_source)
        print("Producer source identity:", bundle["manifest"].get("implementation", {{}}).get("sha256"))
        print("Selected run:", selected_run)
        print("Requested review scope:", os.environ.get("TANGO_REVIEW_SCOPE", "default"),
              "benchmark stage:", os.environ.get("TANGO_BENCHMARK_STAGE", "reported"))
        print("Available runs:", run_options)
        _metadata = bundle["manifest"]
        _mode = _metadata.get("execution_mode", _metadata.get("mode", "NO ARTIFACTS"))
        _scope = _metadata.get("reproduction_status", "UNVERIFIED / inspect manifest")
        _provenance = bundle["provenance"]
        _provenance_label = "valid" if _provenance.get("valid") else "INVALID / unavailable"
        display(Markdown(
            f"Manifest experiment: **{{_metadata.get('experiment', _metadata.get('experiment_id', 'NO ARTIFACTS'))}}**. "
            f"Execution mode: **{{_mode}}**. Reproduction status: **{{_scope}}**. "
            f"Artifact integrity: **{{bundle['integrity_status']}}**. "
            f"Verified producer source/dataset provenance: **{{_provenance_label}}**. "
            f"Validation errors: {{_provenance.get('errors', [])}}. "
            "Smoke results must not be interpreted as full reproduction. "
            "Artifact hash checks do not replace current source/dataset provenance validation."))
    ''')
    markdown("## 9. Evaluation results\n\nLive reading `results.csv`, keep all the status. Best selection according to private storage protocol. Source/dataset provenance is invalid if the result is not presented as verified evidence.")
    code('''
        if not bundle["provenance"].get("valid"):
            display(Markdown("**Results withheld:** current source/dataset provenance is invalid or unavailable. Validate or regenerate the run before interpretation."))
        elif bundle["results"].empty:
            display(Markdown("**results.csv is missing.** Run the experiment in Section 8 to produce results."))
        else:
            display(bundle["results"])
            display(bundle["results"].groupby("status", dropna=False).size().rename("count").reset_index())
    ''')
    markdown("## 10. Visualization\n\nIt's from real predictions/metrics. Keep the paper range; lack of NA display, sensitivity keeps gaps, no smoothing. Title record scope; smoke figure is not full reproduction.")
    code(f'''
        _figure_path = run_directory / "{spec['figure']}"
        if not bundle["provenance"].get("valid"):
            display(Markdown("Figure withheld until current source/dataset provenance validates."))
        elif _figure_path.is_file():
            display(Image(filename=str(_figure_path)))
        else:
            display(Markdown("This run has no figure yet. Complete the runner to render the raw results."))
    ''')
    if identifier == "EXP01":
        markdown("### Supplementary selections outside the primary cluster-count criterion\n\nPrimary Figure 4 panels remain NA when no completed baseline satisfies the predeclared cluster range. Supplementary unconstrained best-ARI results remain outside that criterion; eligibility, selection rule, cluster count and original forest floor are preserved.")
        code('''
            _supplementary_path = run_directory / "supplementary_figure_04_unconstrained.png"
            _selection_path = run_directory / "synthetic_selected_configurations.csv"
            if not bundle["provenance"].get("valid"):
                display(Markdown("Supplementary display withheld until experiment identity and provenance validate."))
            else:
                if _supplementary_path.is_file():
                    display(Image(filename=str(_supplementary_path)))
                if _selection_path.is_file():
                    display(pd.read_csv(_selection_path))
                if not _supplementary_path.is_file() and not _selection_path.is_file():
                    display(Markdown("Supplementary selection artifacts are not available yet."))
        ''')
    markdown("## 11. Paper comparison\n\nJust matched dataset/algorithm/protocol. Published reference scores remain separate from reproduced results. Percentage-point differences and relative errors are reported separately. Relative error is undefined for a zero reference score. Do not consider Figure 9/10 pixel heights to be exact raw references.")
    code(f'''
        _comparison_path = run_directory / "{spec['table']}"
        if not bundle["provenance"].get("valid"):
            display(Markdown("Comparison withheld until current source/dataset provenance validates."))
        elif _comparison_path.is_file():
            display(pd.read_csv(_comparison_path))
        else:
            display(Markdown("The comparison table is missing. Agreement with the paper remains unevaluated for this run."))
    ''')
    markdown("## 12. Analysis\n\nComments from execution records. Observational differences were measured with the dataset version, representation, ties and spectral initialization hypotheses. No default TANGO is above the baseline.")
    code('''
        _report_path = run_directory / "analysis_report.md"
        display(Markdown(_report_path.read_text(encoding="utf-8")
            if _report_path.is_file() and bundle["provenance"].get("valid")
            else "A valid analysis_report.md is required before interpreting this run."))
    ''')
    markdown(f"## 13. Limitations\n\n{spec['limitation']}\n\nConflicts Definition 5 and Algorithm 3 are recorded in the implementation notes. Provenance must match the current source. Offline W&B records require a separate sync; do not record public unverified URLs.")
    markdown("## 14. Conclusion\n\nOnly conclusions for dataset/algorithms/configurations are actually completed. FULL_REPRODUCTION requires sufficient scope, protocols, tests, valid provenance and clean running notebooks. Maintain PARTIAL_REPRODUCTION, APPROXIMATE_REPRODUCTION, SMOKE_TEST_ONLY, NOT_COMPLETED as applicable. Open `.ipynb` with Jupyter/Colab; local validation does not prove hosted Colab execution.")
    return write_notebook(with_controls(cells, identifier), ROOT / "notebooks" / spec["file"])


if __name__ == "__main__":
    for specification in SPECS:
        print(build(specification).relative_to(ROOT))
