"""Build EXP07's explained, portable notebook; never execute an experiment."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from scripts.notebook_common import environment_cells, write_notebook


ROOT = Path(__file__).resolve().parents[1]


def markdown(source):
    """Create an explanatory Markdown cell."""
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source, label=None):
    """Keep orchestration in the notebook and reusable logic in src/."""
    metadata = {"tags": ["tango-control-" + label]} if label else {}
    return nbf.v4.new_code_cell(dedent(source).strip(), metadata=metadata)


def build():
    """Write the 17 requested sections with a fresh smoke default."""
    bootstrap = environment_cells()[1]
    bootstrap.metadata["tags"] = ["tango-control-B"]
    cells = [markdown(r"""
        # EXP07 — Official Implementation Comparison

        ## 1. Introduction

        Compare **Paper Results**, the **Official Implementation** and **Our
        Implementation** to answer RQ1 (paper reproducibility), RQ2 (implementation
        consistency), RQ3 (discrepancy evidence) and RQ4 (computational efficiency).
        Table 2's 16 real-world datasets and reported k values define the full
        scope. Default **fresh smoke** uses wdbc/heartEW and seed 42; it validates
        the workflow and does not establish a full-paper conclusion.

        Our TANGO remains the independent estimator in `src/model.py`. An isolated
        adapter calls the authors' public API from a pinned Git snapshot. It never
        replaces our algorithm or changes the official checkout. Published scores
        are static references, never experimental runs. Negative results and
        failures remain visible. Students must review and defend interpretations.

        ### Controls — edit before Run All

        Local: use the project's `.venv` kernel. Colab: enter the **published SHA40
        containing EXP07**, then Run All. Keep the same label, source, scope,
        settings and storage to resume. A fresh run requires a new output label.
        `USE_DRIVE=True` persists outputs and offline W&B through Colab resets.
        Save the executed notebook separately; runtime files are not embedded in it.
        """), code(r'''
        import json
        import os
        import time

        SOURCE_REF = ""  # Colab: actual published SHA40 containing EXP07.
        REPO_URL = "https://github.com/hoangnhiii29/24127478_Clustering.git"
        WORKFLOW = "fresh"  # fresh | resume
        RUN_SCOPE = "smoke"  # smoke | full; full never starts by default.
        RUN_LABEL = "exp07_smoke_a"
        OUTPUT_ROOT = ""  # Empty: results/exp07, /content/tango_runs, or Drive.
        USE_DRIVE = False

        DATASETS = []  # Empty: smoke=wdbc,heartEW; full=all 16 Table 2 datasets.
        SEEDS = [42]
        PROTOCOLS = ["controlled"]  # Optional: add "native"; see Section 3.
        THREADS = 1
        REPEATS = 1
        TIMEOUT = 600
        METRIC_THRESHOLD = 0.05  # Heuristic absolute difference, raw metric units.
        AGREEMENT_THRESHOLD = 0.95  # EXP07 heuristic, not a paper requirement.
        OFFICIAL_REPO = ""  # Empty: D:\TANGO_code locally; external /content on Colab.
        OFFICIAL_COMMIT = "8ce4d380293b29853f4e4cbb13679e8e1f6722aa"

        WANDB_MODE = "auto"  # auto | offline | online | disabled
        WANDB_PROJECT = ""  # Empty: the shared fresh project default.
        WANDB_ENTITY = ""  # Empty: the shared fresh entity default.

        # Noninteractive validators can set this JSON; interactive use edits above.
        _keys = ("SOURCE_REF", "REPO_URL", "WORKFLOW", "RUN_SCOPE", "RUN_LABEL",
                 "OUTPUT_ROOT", "USE_DRIVE", "DATASETS", "SEEDS", "PROTOCOLS",
                 "THREADS", "REPEATS", "TIMEOUT", "METRIC_THRESHOLD",
                 "AGREEMENT_THRESHOLD", "OFFICIAL_REPO", "OFFICIAL_COMMIT",
                 "WANDB_MODE", "WANDB_PROJECT", "WANDB_ENTITY")
        _overrides = json.loads(os.environ.get("TANGO_EXP07_NOTEBOOK_CONFIG", "{}"))
        if not isinstance(_overrides, dict) or set(_overrides) - set(_keys):
            raise ValueError("Unknown EXP07 notebook control override")
        globals().update(_overrides)
        if WORKFLOW not in {"fresh", "resume"} or RUN_SCOPE not in {"smoke", "full"}:
            raise ValueError("Choose fresh/resume and smoke/full")
        os.environ.update(TANGO_SOURCE_REF=SOURCE_REF, TANGO_REPO_URL=REPO_URL,
                          TANGO_WORKFLOW_MODE=WORKFLOW, TANGO_PREPARE_DATA="0")
        ''', "A"), markdown(r"""
        ## 2. Environment Setup

        Reuse the shared project bootstrap and dependency checker. Colab clones
        only a missing checkout and requires its HEAD to match `SOURCE_REF`;
        it installs `requirements-colab.txt`. Local execution checks the selected
        environment without installing packages. Do not install the authors'
        older requirements into this kernel. After an imported/installed mismatch,
        use **Restart session → Run all**. CPU is sufficient; no GPU is used.

        The runner records Python/library versions, hardware, source hashes and
        thread settings. Seeds, timeout and repeat count are explicit. A local
        clean-kernel run does not certify Google Colab execution.
        """), bootstrap, code(r'''
        import re
        from pathlib import Path

        if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_LABEL):
            raise ValueError("RUN_LABEL accepts letters, digits, _ and -")
        if USE_DRIVE:
            if not IN_COLAB:
                raise ValueError("USE_DRIVE requires Google Colab")
            from google.colab import drive
            drive.mount("/content/drive")
        _default_storage = (
            "/content/drive/MyDrive/TANGO/colab_runs" if USE_DRIVE else "/content/tango_runs"
        ) if IN_COLAB else project_root / "results" / "exp07"
        STORAGE_ROOT = Path(OUTPUT_ROOT or _default_storage).expanduser().resolve()
        OUTPUT_DIR = STORAGE_ROOT / RUN_LABEL
        if WORKFLOW == "fresh" and OUTPUT_DIR.exists():
            raise FileExistsError("Fresh output exists; use a new RUN_LABEL or compatible resume")
        if WORKFLOW == "resume" and not (OUTPUT_DIR / "execution_manifest.json").is_file():
            raise FileNotFoundError("Resume requires the original EXP07 execution_manifest.json")
        os.environ["TANGO_EXECUTION_PLATFORM"] = "colab" if IN_COLAB else "local"
        TRACKING_ROOT = STORAGE_ROOT / "_tracking" / RUN_LABEL
        for _key, _subdir in (("WANDB_CONFIG_DIR", "config"),
                              ("WANDB_CACHE_DIR", "cache"), ("WANDB_DATA_DIR", "data")):
            os.environ[_key] = str(TRACKING_ROOT / _subdir)
        from src.wandb_tracking import configure_tracking, FRESH_PROJECT, DEFAULT_ENTITY
        WANDB_PROJECT = WANDB_PROJECT or FRESH_PROJECT
        WANDB_ENTITY = WANDB_ENTITY or DEFAULT_ENTITY
        os.environ["WANDB_PROJECT"] = WANDB_PROJECT
        if WANDB_ENTITY:
            os.environ["WANDB_ENTITY"] = WANDB_ENTITY
        else:
            os.environ.pop("WANDB_ENTITY", None)
        _tango_control = {"WANDB_MODE": WANDB_MODE, "WORKFLOW": WORKFLOW,
                           "IN_COLAB": IN_COLAB, "project_root": project_root,
                           "TRACKING_ROOT": TRACKING_ROOT}
        tracking_setup = configure_tracking(_tango_control)
        EFFECTIVE_WANDB_MODE = tracking_setup["effective_mode"]
        print({"output": str(OUTPUT_DIR), "workflow": WORKFLOW, "scope": RUN_SCOPE,
               "temporary_colab_storage": IN_COLAB and not USE_DRIVE})
        ''', "D"), markdown(r"""
        ## 3. Experiment Configuration

        **Protocol B — controlled** is primary: featurewise Min-Max scaled
        float64 inputs from the pinned official data, identical sample/feature
        order and labels for both implementations; Table 2 k and known C.
        Both workers receive identical input fingerprints and use the common
        `src.metrics.evaluate_clustering` (ARI, arithmetic NMI, Hungarian ACC).

        **Protocol A — native**, when explicitly selected, runs the committed
        official demonstration's **raw float32** input policy, official only.
        The committed demo leaves normalization commented out, whereas paper
        Section 5.2 states Min-Max normalization. The local modified demo is not
        the committed protocol. Native results cannot establish reproduction of
        the paper's preprocessing. The current shared numerical stack differs
        from authors' older pins; this difference is documented, never hidden.

        Full mode uses all 16 datasets at reported k, without a k sweep. Extra
        seeds are opt-in. The official API has no seed argument and its spectral
        call uses `random_state=None`; the adapter seeds Python/NumPy in the worker.
        This controls the process-global generator, while library/platform/tie
        behavior can still differ. Means/std and paper best scores use different
        aggregation protocols.
        """), code(r'''
        EXPERIMENT_CONFIG = {
            "mode": RUN_SCOPE, "workflow": WORKFLOW, "datasets": DATASETS,
            "seeds": SEEDS, "protocols": PROTOCOLS, "threads": THREADS,
            "repeats": REPEATS, "timeout": TIMEOUT,
            "metric_threshold": METRIC_THRESHOLD,
            "agreement_threshold": AGREEMENT_THRESHOLD,
            "official_commit": OFFICIAL_COMMIT,
            "output": str(OUTPUT_DIR), "wandb": EFFECTIVE_WANDB_MODE,
        }
        print(json.dumps(EXPERIMENT_CONFIG, indent=2))
        '''), markdown(r"""
        ## 4. Official Implementation Setup

        Local Windows reuses `D:\TANGO_code` as a read-only Git object source.
        Colab clones the repository into an external `/content` directory only
        when missing, at the audited commit below. Existing checkouts are never
        switched or repaired automatically. No official source is vendored into
        this project. The adapter executes committed bytes in an isolated worker
        workspace, avoids imports from the dirty working tree and suppresses
        bytecode writes. Before/after source audits verify the original remains
        unchanged. Dirty status is evidence and does not change the pinned source.
        """), code(r'''
        OFFICIAL_URL = "https://github.com/SWJTU-ML/TANGO_code.git"
        OFFICIAL_PATH = Path(OFFICIAL_REPO or (
            "/content/TANGO_code_exp07" if IN_COLAB else r"D:\TANGO_code"
        )).expanduser().resolve()
        if IN_COLAB and not OFFICIAL_PATH.exists():
            if OFFICIAL_PATH.is_relative_to(project_root):
                raise ValueError("Official checkout must be outside the project repository")
            subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--no-checkout",
                            OFFICIAL_URL, str(OFFICIAL_PATH)], check=True)
            subprocess.run(["git", "-C", str(OFFICIAL_PATH), "checkout", "--detach",
                            OFFICIAL_COMMIT], check=True)
        if not OFFICIAL_PATH.is_dir():
            raise FileNotFoundError("Set OFFICIAL_REPO to the existing external official repository")
        _official_head = subprocess.check_output([
            "git", "-c", "safe.directory=" + str(OFFICIAL_PATH), "-C", str(OFFICIAL_PATH),
            "rev-parse", "HEAD"], text=True).strip()
        if _official_head != OFFICIAL_COMMIT:
            raise ValueError("Official HEAD differs from audited commit; use a separate pinned checkout")
        _official_dirty = subprocess.check_output([
            "git", "-c", "safe.directory=" + str(OFFICIAL_PATH), "-C", str(OFFICIAL_PATH),
            "status", "--porcelain=v1"], text=True)
        print({"official_repository": str(OFFICIAL_PATH), "commit": _official_head,
               "working_tree_status": _official_dirty or "clean",
               "execution_source": "pinned committed Git objects; isolated subprocess"})
        '''), markdown(r"""
        ## 5. Load Our Implementation

        Use the existing estimator and inspect its actual API. No second TANGO
        implementation is created. Our spectral settings and author settings
        remain distinct and documented rather than changed to force agreement.
        """), code(r'''
        import inspect
        import src.model
        from src.model import TANGO

        assert Path(src.model.__file__).resolve().is_relative_to(project_root)
        print("Our module:", src.model.__file__)
        print("Estimator API:", inspect.signature(TANGO))
        '''), markdown(r"""
        ## 6. Dataset Preparation

        The runner validates all selected datasets before fitting: Table 1 shape,
        C, finite values, dtype, labels, normalization, duplicate samples and
        ordered feature/label hashes. It compares pinned official assets to the
        project's existing datasets. Same names alone never justify reuse or
        alignment. `dataset_validation.csv` retains unavailable/error states.

        MNIST(AE)/Umist(AE) are the authors' 64-dimensional supplied embeddings;
        the snapshot identifies their exact bytes. The AE training recipe,
        weights and seed are not supplied, so embedding-generation reproducibility
        remains unresolved. We do not retrain or substitute embeddings. Preparation
        runs inside the orchestration in Section 8, once per selected dataset.
        """), markdown(r"""
        ## 7. Paper Benchmark Results

        `references/paper_table_2.csv` is the primary static reference, checked
        against PDF Table 2 (page 14). Values below are raw fractions, converted
        from the published percentages exactly once. Table 1 and reported k were
        checked separately. Banknote Table 2 is ARI=96.53%, NMI=93.59%, ACC=99.13%;
        Figure 5 is 96.24%, 93.17%, 99.05%. Both sources are preserved; no silent
        reconciliation. Static reference scores have no experimental run ID.
        """), code(r'''
        import pandas as pd
        from IPython.display import display, Image, Markdown

        _paper = pd.read_csv(project_root / "references" / "paper_table_2.csv")
        display(_paper.loc[_paper["algorithm"] == "TANGO"])
        '''), markdown(r"""
        ## 8. Run Official Implementation

        One standalone runner orchestrates both implementations and exports the
        following sections' evidence. Each dataset/protocol/seed/repeat is saved
        independently. Missing datasets and failed runs remain recorded; a failure
        never silently becomes score zero. The official worker calls public APIs
        only. Download/setup/process launch, common preprocessing, evaluation and
        W&B logging are outside measured clustering time.

        Resume verifies config/source/environment/data identity, prediction hashes
        and artifact completeness before skipping a completed configuration. An
        existing output file alone is insufficient. Keep the same persistent
        output when resuming across compatible Colab sessions.
        """), code(r'''
        command = [sys.executable, "-B", "-m",
                   "experiments.exp07_official_implementation_comparison",
                   "--mode", RUN_SCOPE, "--output", str(OUTPUT_DIR),
                   "--official-repo", str(OFFICIAL_PATH),
                   "--seeds", *map(str, SEEDS), "--protocols", *PROTOCOLS,
                   "--threads", str(THREADS), "--repeats", str(REPEATS),
                   "--timeout", str(TIMEOUT), "--wandb", EFFECTIVE_WANDB_MODE,
                   "--wandb-project", WANDB_PROJECT,
                   "--metric-threshold", str(METRIC_THRESHOLD),
                   "--agreement-threshold", str(AGREEMENT_THRESHOLD)]
        if DATASETS:
            command += ["--datasets", *DATASETS]
        if WORKFLOW == "resume":
            command += ["--resume"]
        if WANDB_ENTITY:
            command += ["--wandb-entity", WANDB_ENTITY]
        _runner = subprocess.run(command, cwd=project_root, env=dict(os.environ))
        if _runner.returncode and not (OUTPUT_DIR / "comparison_results.csv").is_file():
            raise subprocess.CalledProcessError(_runner.returncode, command)
        if _runner.returncode:
            print("Runner retained failed configurations; inspect their statuses below.")
        manifest = json.loads((OUTPUT_DIR / "execution_manifest.json").read_text(encoding="utf-8"))
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        '''), markdown(r"""
        ## 9. Run or Reuse Our Implementation

        Our estimator ran on the identical controlled feature/label arrays in
        Section 8. Reuse is permitted only when ordered data fingerprint,
        preprocessing, k/C/seed, implementation logic/version and metric definitions
        match and verified predictions exist. Historical runtimes are excluded
        from direct speed comparisons across hardware/protocols. The audit explains
        why prior records were accepted or rejected without editing old outputs.
        """), code(r'''
        def show_table(name):
            """Display one exported table, including an explicitly empty schema."""
            _path = OUTPUT_DIR / name
            if not _path.is_file():
                raise FileNotFoundError(_path)
            try:
                _table = pd.read_csv(_path)
            except pd.errors.EmptyDataError:
                _table = pd.DataFrame()
            print(name, "rows:", len(_table))
            display(_table)
            return _table

        dataset_validation = show_table("dataset_validation.csv")
        official_results = show_table("official_results.csv")
        our_results = show_table("our_results.csv")
        result_provenance = show_table("result_provenance.csv")
        '''), markdown(r"""
        ## 10. Three-way Quantitative Comparison

        Compare Paper→Official, Paper→Ours, and Official→Ours separately per dataset,
        protocol and metric. Raw scores use ARI∈[-1,1] and NMI/ACC∈[0,1].
        Absolute difference is in raw metric units; multiply by 100 for percentage
        points. Relative deviation is `abs(reference-observed)/abs(reference)*100`.
        A zero or near-zero reference yields undefined relative deviation and an
        explicit status; the absolute difference remains reported. Report the
        configured repeat/seed aggregation alongside comparisons to paper scores.
        """), code(r'''
        comparison_results = show_table("comparison_results.csv")
        relative_deviation = show_table("relative_deviation.csv")
        '''), markdown(r"""
        ## 11. Clustering Agreement Analysis

        Agreement ARI/NMI compares predicted partitions directly after verifying
        ordered input fingerprints. It is invariant to renumbering cluster IDs.
        ARI=1 identifies the same partition; high agreement supports consistency
        for these inputs and does not prove universal algorithm equivalence.
        Comparable external scores can coexist with different partitions.
        Native-only results have no paired agreement. Inspect exported contingency
        diagnostics for low-agreement cases; missing predictions cannot be inferred.
        """), code(r'''
        clustering_agreement = show_table("clustering_agreement.csv")
        '''), markdown(r"""
        ## 12. Runtime Comparison

        `perf_counter()` brackets complete clustering calls in isolated workers.
        It excludes imports/process startup/setup, shared preprocessing, evaluation,
        artifact I/O and tracking. Record fixed native thread limits and the
        official implementation's internal multiprocessing policy. Report median
        and spread when repeats are requested. Different internal concurrency or
        incompatible hardware/environment makes a speedup conclusion ineligible.

        `runtime_ratio = official_runtime / our_runtime`: above 1 means official
        took longer for an otherwise eligible pair; below 1 means ours took longer.
        Native and controlled runs measure different input protocols, so never mix
        them into a ratio. Previously stored runtime alone is not a fair pair.
        """), code(r'''
        runtime_comparison = show_table("runtime_comparison.csv")
        '''), markdown(r"""
        ## 13. Visualization

        Export original plots as high-resolution PNG and vector PDF: three-way
        performance by metric, all three relative-deviation heatmaps, clustering
        agreement, and runtime/ratio. Colors are consistent across groups. ARI axes
        retain negative values; undefined deviations/failures remain missing, not
        fabricated zeros. Log runtime scales, if used, are labeled explicitly.
        Smoke figures visualize smoke observations only.
        """), code(r'''
        _figures = sorted((OUTPUT_DIR / "figures").glob("*.png"))
        print("Figure files:", [p.name for p in _figures])
        for _figure in _figures:
            display(Image(filename=str(_figure)))
        '''), markdown(r"""
        ## 14. Discrepancy Analysis

        Thresholds are configurable **EXP07 heuristics**, not paper or instructor
        rules. A large metric gap or low agreement prompts investigation, not an
        automatic causal conclusion. Audit in order: data/sample alignment,
        normalization/AE provenance, k/C/seeds, library versions/precision/metrics,
        then neighbor ties, similarities/densities/leaders/ranks/typicality/modes,
        path similarity and spectral configuration. Inspect only public official
        API outputs; never copy internals or modify author code for diagnostics.

        Distinguish **confirmed observation**, **evidence-supported explanation**,
        **plausible hypothesis**, and **unresolved discrepancy**. Similarity to
        paper is not proof of correctness. A raw-vs-scaled or float32-vs-float64
        protocol difference is confirmed; attributing a specific score gap to it
        requires an additional controlled test. Targeted k diagnostics, if needed,
        must use a separate explicitly documented configuration, not tune the
        primary run after seeing scores.
        """), code(r'''
        diagnostic_summary = show_table("diagnostic_summary.csv")
        _diagnostic_files = [p.relative_to(OUTPUT_DIR).as_posix()
                             for p in sorted((OUTPUT_DIR / "diagnostics").rglob("*"))
                             if p.is_file()]
        print("Additional diagnostic artifacts:", _diagnostic_files)
        '''), markdown(r"""
        ## 15. W&B Tracking

        EXP07 uses the configured existing project, with EXP07 scope/group/tags
        distinguishing it from previous studies. Dataset fingerprints, protocol,
        implementation/source identities, parameters, metrics, runtime, deviations,
        agreement, status, provenance and environment accompany Tables/Artifacts.
        Authentication uses environment or Colab Secrets `WANDB_API_KEY`; no key
        belongs in cells or outputs. Auto mode falls back offline when unavailable.

        Preserve actual offline directories. Resume must not duplicate already
        completed tracking observations. SDK-generated IDs/URLs are evidence of
        tracking, not proof of public visibility. This notebook does not sync
        historical runs automatically.
        """), code(r'''
        print("Tracking setup:", json.dumps(tracking_setup, indent=2))
        for _name in ("tracking.json", "wandb_status.json", "tracking_complete.json"):
            _path = OUTPUT_DIR / _name
            if _path.is_file():
                print(_name, _path.read_text(encoding="utf-8"))
        _offline_binaries = [str(p) for _base in (OUTPUT_DIR, TRACKING_ROOT)
                             if _base.is_dir() for p in _base.rglob("*.wandb")]
        print("Actual W&B binaries:", _offline_binaries)
        '''), markdown(r"""
        ## 16. Export Results

        Machine-readable CSVs plus config/environment/execution manifests bind
        predictions and checkpoints to the run. New fresh labels preserve old
        results. Resume accepts only complete compatible artifacts; failures
        remain explicit and recoverable per configuration. The persistent output
        contains predictions, checkpoints, diagnostics and PNG/PDF figures.
        Archive the entire directory and matching source before ending a Colab VM.
        """), code(r'''
        for _name in ("experiment_config.json", "environment.json"):
            _payload = json.loads((OUTPUT_DIR / _name).read_text(encoding="utf-8"))
            print(_name, json.dumps(_payload, indent=2, ensure_ascii=False))
        print("Export root:", OUTPUT_DIR)
        print("Files:", [p.relative_to(OUTPUT_DIR).as_posix()
                         for p in sorted(OUTPUT_DIR.rglob("*")) if p.is_file()])
        '''), markdown(r"""
        ## 17. Discussion and Conclusion

        Complete these prompts from the displayed evidence before writing the report:

        - **RQ1:** Which official scores approach Table 2 under which normalization,
          precision, dependency versions and aggregation? What remains unverified?
        - **RQ2:** Where do controlled partitions agree, and where do metrics hide
          a different partition? Are failed/missing configurations represented?
        - **RQ3:** Which statements are observations, tested explanations, hypotheses
          or unresolved differences? What single controlled follow-up distinguishes
          competing explanations without changing the independent algorithm?
        - **RQ4:** Which runtime pairs meet the eligibility conditions? How do
          process counts, thread limits and repeats constrain the interpretation?

        No positive or negative conclusion is prewritten. Smoke is pipeline
        evidence; full-scope scientific conclusions require the actual full runs.
        Local fresh-kernel Run All and hosted Google Colab execution are separate
        evidence categories. Public Colab/W&B links must be verified after execution.
        See `docs/exp07_reproducibility.md` for CLI, resume, audit and limitations.
        """)]
    return write_notebook(cells, ROOT / "notebooks" / "07_official_implementation_comparison.ipynb")


if __name__ == "__main__":
    print(build())
