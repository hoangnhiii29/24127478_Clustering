"""Build the explained, portable EXP06 Jupyter notebook without executing it."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from scripts.notebook_common import write_notebook, environment_cells
from scripts.notebook_control_cells import with_controls


ROOT = Path(__file__).resolve().parents[1]


def markdown(source):
    """Create one consistently indented explanatory Markdown cell."""
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source):
    """Create one Python cell; scientific implementation stays in src/."""
    return nbf.v4.new_code_cell(dedent(source).strip())


def build():
    """Write all 27 sections with explicit workflow controls and fresh smoke."""
    cells = [markdown(r"""
        # EXP06 — New Dataset Evaluation: Wine and Opstat Digits

        ## 1. Introduction to the experiment

        Review implementation TANGO independently on Wine and **full UCI Optdigits**,
        two datasets that do not appear in Table 1 of the paper. This is an external
        dataset evaluation by the design team, not a reconfiguration of Figure
        5/Table 2. Notebooks use Jupyter and Google Colab; the algorithm is in
        `src/`. Default fresh `smoke` checks pipeline with new output; smoke is not
        the final benchmark. Select `WORKFLOW="historical_review"` in Cell A to read
        full historical artifacts after strict source/config/data/output validation.
        """), markdown("""
        ## 2. Objectives of the study

        RQ1: quality on the new dataset; RQ2: comparison of baseline with data;
        RQ3: influence of Wine/Optdigits characteristics; RQ4: sensitivity to k;
        RQ5: select k by Silhouette when knowing cluster numbers in advance; RQ6:
        modes, graphical abstraction level and time. The differences between the
        two datasets do not determine individual causes from model numbers or
        dimensional numbers. All the conclusions are based on actual runs.
        """), markdown(r"""
        ## 3. Comparison of original paper

        Read `paper/TANGO.pdf`: Sections 4.1–4.5, Definitions 1–5, Equations (1)–7,
        Algorithms 2–3; Section 5.2, Table 1, Figure 5/Table 2; Appendices
        C.1/C.2/C.4/C.5/@C.7.2; Section 6. Detailed mapping at
        `docs/exp06_paper_audit.md`. Keeping the default contracted Algorithm 3/A.2:
        raw SNN A can exceed 1 so it does not always confirm the literal point-level
        definition 5 with intra weight equal to 1. Don't change the core to force the
        score.
        """), markdown("""
        ## 4. Experimental design

        Wine: 178 × 13, C=3. Optdigits: 3.823 train + 1.797 test = 5.620 × 64,
        C=10; combine the two parts to cluster the entire dataset, not supervised
        train/test. Do not use `load_digits()` instead of full Optdigits. Keep
        duplicates, constant features and entire observations. Featurewise Min-Max
        [0,1] is similar to Section 5.2; PCA is only intuitive, not clustering.

        Minimum benchmark: TANGO, KNN-SC, K-means, DBSCAN, Agglomerative. Search
        a fixed seed; lock option B before A and then repeated evaluation on the
        predetermined seeds. The grid does not replace the EDA with labels or
        results.
        """), markdown("""
        ## 5. Set up the environment

        Local: select the `.venv` kernel of the repository. Colab: Select the CPU
        runtime. If you have uploaded/clone the entire repository, set
        `TANGO_PROJECT_ROOT` or move the working directory to root. If you open/upload
        a notebook, fill `REPO_URL` and `SOURCE_REF` in Cell A with the real URL and
        commit containing the source/controls that have been pushed. On Colab still
        have SHA batteries even though the checkout is already there; local can leave
        empty. Cell only clones to the new folder; existing checkout must be source
        battery, not branch itself.

        Dependency Colab uses `requirements-colab.txt`; local does not reinstall
        itself. Colab keeps the Jupyter/kernel available; only installs
        battery-powered experimental dependencies. If the imported/installed message
        is different, select Runtime → Restart session and then Runtime → Run all
        from Cell A; only run cell setup without reloading library. Do not enter
        tokens or API keys into cells/outputs.
        """), environment_cells()[1], markdown("""
        ## 6. Formatting

        Select workflow, scope and storage in Cell A before Run All. Default fresh smoke;
        `WORKFLOW="historical_review"` select `EXECUTION_MODE="load_results"` and full
        historical bundle. The values below are taken from those controls. Fresh smoke/full:
        select `WORKFLOW="fresh"`, `RUN_SCOPE="smoke"` or `"full"` and new label. Compatible
        resume: set policy `resume`, original mode and explicit output; only accept the same
        source/config/data/environment. `load_results` points to the correct artifacts folder
        to view; does not start sweep. `DATASETS=("optdigits",)` just run/continue Optdigits.
        `ONLY_CONFIG` is configuration ID in checkpoint; used with `RETRY_FAILED=True` to
        retry a failed run. `MAX_RUNS=None` unlimited; set small numbers to check
        progress/resume. W&B use auto in Cell A, the same project of the project; change the
        project/entity to the actual group configuration. Seeds/grids are in the frozen
        experiment configuration.
        """), code("""
        EXECUTION_MODE = os.environ.get("TANGO_EXP06_MODE", "load_results" if WORKFLOW_MODE == "historical_review" else os.environ.get("TANGO_EXECUTION_SCOPE", "smoke"))
        if "TANGO_WORKFLOW_MODE" not in os.environ and EXECUTION_MODE != "load_results":
            WORKFLOW_MODE = "fresh"
        DATASETS = tuple(os.environ.get("TANGO_EXP06_DATASETS", "wine,optdigits").split(","))
        ALGORITHMS = None
        USE_GOOGLE_DRIVE = os.environ.get("TANGO_EXP06_USE_DRIVE", "0") == "1"
        RESUME = WORKFLOW_MODE == "resume"
        RETRY_FAILED = False
        ONLY_CONFIG = None
        MAX_RUNS = None
        DOWNLOAD_DATA = True
        MANUAL_DATASET_PATH = os.environ.get("TANGO_EXP06_MANUAL_PATH") or None
        WANDB_MODE = os.environ.get("TANGO_EXP06_WANDB_MODE", "offline")
        WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "tango-reproduction")
        WANDB_ENTITY = os.environ.get("WANDB_ENTITY") or None
        DRIVE_EXPERIMENT_ROOT = os.environ.get("TANGO_EXP06_DRIVE_ROOT", "/content/drive/MyDrive/TANGO/EXP06")
        _scope = "smoke" if EXECUTION_MODE == "smoke" else "full"
        _storage_root = Path(DRIVE_EXPERIMENT_ROOT) if USE_GOOGLE_DRIVE else project_root / "results" / "exp06"
        OUTPUT_DIR = Path(os.environ.get("TANGO_EXP06_OUTPUT_DIR", str(_storage_root / (_scope if EXECUTION_MODE == "load_results" else f"notebook_{_scope}_{__import__('time').time_ns()}")))).expanduser()
        CACHE_DIR = Path(os.environ.get("TANGO_EXP06_CACHE_DIR", str(_storage_root / "data_cache"))).expanduser()
        if EXECUTION_MODE not in {"smoke", "full", "load_results"}:
            raise ValueError("EXECUTION_MODE must be smoke, full or load_results")
        frozen_config = __import__("json").loads((project_root / "configs" / "exp06.json").read_text(encoding="utf-8"))
        print({"mode": EXECUTION_MODE, "datasets": DATASETS, "output_scope": OUTPUT_DIR.name,
               "resume": RESUME, "retry_failed": RETRY_FAILED, "wandb": WANDB_MODE})
        print("Frozen config:", frozen_config)
        """), markdown("""
        ## 7. Google Collaboration and Storage

        When `USE_GOOGLE_DRIVE=True`, cell mount Drive in Colab and check the small
        write/read in selected output/cache. Use the same path when the runtime is
        reset. Without mount Drive, `/content/` is only temporary storage; upload
        artifacts to or configure Drive before full mode. Local continues to run
        with the output in repo. Select `WANDB_MODE="online"` after being
        authenticated with `wandb.login()` or environment/Colab Secrets modifier.
        Cell doesn't print or record API keys.
        """), code("""
        import tempfile
        import shutil

        if USE_GOOGLE_DRIVE:
            if not IN_COLAB:
                raise RuntimeError("USE_GOOGLE_DRIVE requires Colab; use OUTPUT_DIR/CACHE_DIR locally.")
            from google.colab import drive
            drive.mount("/content/drive")
        elif IN_COLAB:
            print("Colab local storage is temporary; persist output/cache before runtime reset.")
        for _directory in (() if EXECUTION_MODE == "load_results" else (OUTPUT_DIR, CACHE_DIR)):
            _directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(mode="w+t", dir=_directory) as _probe:
                _probe.write("exp06-storage-check")
                _probe.seek(0)
                assert _probe.read() == "exp06-storage-check"
            print(_directory.name, "available storage (GiB):",
                  round(shutil.disk_usage(_directory).free / 2**30, 2))
        if WANDB_MODE == "online":
            import wandb
            wandb.login()
        """), markdown("""
        ## 8. Download the data

        The general loader uses Wine recognition, not Wine Quality; full UCI
        Optdigits combines `.tra` with `.tes`, keeping the sample ID tracking
        each section. Local/Drive or manual path caches are supported; the
        download error is clearly reported and not replaced by subset/false
        data. `load_results`Reads verified artifacts should ignore data
        reloading in the EDA cells below.
        """), code("""
        import json
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display, Image, Markdown
        from src.exp06.datasets import load_dataset, preprocess

        loaded_data = {}
        if EXECUTION_MODE != "load_results":
            for _name in DATASETS:
                loaded_data[_name] = load_dataset(_name, cache_dir=CACHE_DIR,
                    manual_path=MANUAL_DATASET_PATH if _name == "optdigits" else None,
                    download=DOWNLOAD_DATA)
            print({name: data.X.shape for name, data in loaded_data.items()})
        else:
            print("load_results: datasets and figures are reviewed from verified artifacts.")
        """), markdown("""
        ## 9. Check the dataset

        Check sample numbers/features/class, class distribution,
        missing/NaN/Inf, duplicates, constant features, dtype, ranges and
        fingerprint. Keeping duplicates for deletion can change density;
        constant features and distance ties are recorded. Ground-truth y and
        identifying metadata are not included in feature X.
        """), code("""
        if loaded_data:
            _overview = []
            for _name, _data in loaded_data.items():
                _row = {key: _data.metadata.get(key) for key in (
                    "dataset", "n_samples", "n_features", "n_clusters", "class_distribution",
                    "duplicate_samples", "constant_features", "n_missing", "n_nan", "n_inf", "dtype", "fingerprint")}
                _overview.append(_row)
            display(pd.DataFrame(_overview))
        """), markdown("""
        ## 10. Analysis of discoveries

        The labeled image only describes the data, not deciding on grid or option
        B. Wine: class distribution, feature ranges, correlation; Optdigits: class
        distribution, pixel values and image representation 0–9. PCA on scaled
        data is only intuitive. Overlap, different typefaces and densities are
        theories that need to compare results.
        """), code("""
        for _name, _data in loaded_data.items():
            _labels, _counts = np.unique(_data.y, return_counts=True)
            _figure, _axes = plt.subplots(1, 2, figsize=(11, 3))
            _axes[0].bar(_labels.astype(str), _counts)
            _axes[0].set(title=f"{_name}: class distribution (description only)", xlabel="Class", ylabel="Samples")
            if _name == "wine":
                _axes[1].plot(np.ptp(_data.X, axis=0), marker="o")
                _axes[1].set(title="Wine: raw feature ranges", xlabel="Feature index", ylabel="Max - min")
                _corr_figure, _corr_axis = plt.subplots(figsize=(5, 4))
                _corr = _corr_axis.imshow(np.corrcoef(_data.X, rowvar=False), vmin=-1, vmax=1, cmap="coolwarm")
                _corr_axis.set(title="Wine: feature correlation", xlabel="Feature", ylabel="Feature")
                _corr_figure.colorbar(_corr, ax=_corr_axis)
            else:
                _axes[1].hist(_data.X.ravel(), bins=np.arange(-0.5, 17.5), edgecolor="white")
                _axes[1].set(title="Optdigits: pixel value distribution", xlabel="Pixel value", ylabel="Frequency")
                _digit_figure, _digit_axes = plt.subplots(1, 10, figsize=(12, 2))
                for _digit, _digit_axis in enumerate(_digit_axes):
                    _sample = _data.X[np.flatnonzero(_data.y == _digit)[0]]
                    _digit_axis.imshow(_sample.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
                    _digit_axis.set_title(str(_digit))
                    _digit_axis.axis("off")
                _digit_figure.suptitle("Optdigits: representative observed samples")
            _figure.tight_layout()
            plt.show()
        """), markdown("""
        ## 11. Treatment

        Fit MinMaxScaler across the feature matrix of each dataset follows a
        transductive clustering design; all algorithms receive the same X scaled. Keep
        13 Wine features and 64 Optdigits features; no AE, feature selection or
        resampling. No labels used in preprocessing. The 2D PCA below does not change
        the input.
        """), code("""
        from sklearn.decomposition import PCA

        for _name, _data in loaded_data.items():
            _scaled = preprocess(_data)
            print(_name, "scaled shape:", _scaled.shape, "range:", (float(_scaled.min()), float(_scaled.max())))
            _embedding = PCA(n_components=2, svd_solver="full", random_state=42).fit_transform(_scaled)
            _fig, _ax = plt.subplots(figsize=(5, 4))
            _scatter = _ax.scatter(_embedding[:, 0], _embedding[:, 1], c=_data.y, s=8, cmap="tab10")
            _ax.set(title=f"{_name}: ground truth in PCA (visualization only)", xlabel="PC1", ylabel="PC2")
            _fig.colorbar(_scatter, ax=_ax, label="Ground-truth class")
            plt.show()
        del loaded_data
        """), markdown("""
        ## 12. TANGO and baseline

        TANGO reuse `src/model.py`: Euclidean KNN → weighted SNN → density →
        strict higher-density leaders → rank weights → typicality → dependency
        cutting → mode-centered sub-clusters → density-weighted PBSim → spectral
        Normalized Cut → point labels. No fallback when q<C. q=C uses straight
        sub-clusters. The disconnected graph retains and saves warnings.

        KNN-SC uses the existing scikit-learn adapter; K-means, DBSCAN and
        Agglomerative are standard library baselines, not self-proclaimed as
        independent implementations. Specialized paper baselines not yet available
        are not substituted for surrogate. C=3/10 is the benchmark information
        provided, not proof of self-search clusters.
        """), markdown("""
        ## 13. Measurement of the evaluation

        External: ARI holds the sound value, NMI `average_method="arithmetic"`,
        ACC Hungarian one-on-one. DBSCAN: ARI/NMI keeps noise as a group; ACC
        does not match noise and divides the number correctly for all n.
        Internal: Euclidean Silhouette on X scaled, not on embedding. Fixed
        policy sampling does not use y and saves indices; if sampling, it is
        called estimated silhouette. DBSCAN is only eligible when coverage≥90%
        and has at least two non-noise clusters. Equal eligibility for two
        protocols; keeping the noise ratio/coverage real.
        """), markdown("""
        ## 14. Hyperparameter search and checkpointing

        Full TANGO evaluates k=2,…,100 on both datasets (198 dataset–k combinations
        before repeats). The runner records the grids, seeds, preprocessing, and
        source fingerprint. Smoke uses a smaller grid. Each configuration saves
        its status and predictions. Resume verifies provenance and hashes and
        rejects stale artifacts. This cell calls the shared runner for search,
        selection, repeated evaluation, and artifact generation. The load_results
        mode verifies saved artifacts without rerunning the sweep.
        """), code("""
        from experiments.exp06_new_datasets import run_experiment

        if EXECUTION_MODE == "load_results":
            from scripts.notebook_runtime import review_status
            summary = review_status(project_root, OUTPUT_DIR)
            provenance_valid = summary["valid"]
        else:
            if WORKFLOW_MODE == "resume" and not os.environ.get("TANGO_EXP06_OUTPUT_DIR"):
                raise ValueError("Resume requires explicit TANGO_EXP06_OUTPUT_DIR")
            summary = run_experiment(mode=EXECUTION_MODE, output=OUTPUT_DIR,
                datasets=DATASETS, algorithms=ALGORITHMS, cache_dir=CACHE_DIR,
                manual_path=MANUAL_DATASET_PATH, resume=RESUME, retry_failed=RETRY_FAILED,
                only_config=ONLY_CONFIG, max_runs=MAX_RUNS, wandb_mode=WANDB_MODE,
                wandb_project=WANDB_PROJECT, wandb_entity=WANDB_ENTITY, download=DOWNLOAD_DATA)
            from experiments.exp06_new_datasets import _verify, _read
            _verify(OUTPUT_DIR, _read(OUTPUT_DIR / "manifest.json"))
            provenance_valid = True

        display(summary)
        """), markdown("""
        ## 15. Protocol B—Select the parameters without each point label

        **Label-free Hyperparameter Selection with Known Cluster Count.** Choose
        the highest Silhouette, tie by fixed configuration order. Selection B does
        not receive y_true, ARI/NMI/ACC; lock configuration/predictions and save
        selection B before oracle A. Known C is still provided for the algorithm
        that needs C. Group search insufficient candidates or failed not selected;
        no partial winner as final result.
        """), code("""
        def show_table(filename, dataset=None, limit=30):
            if not provenance_valid:
                print("Results withheld: producer provenance unavailable or invalid")
                return
            path = OUTPUT_DIR / filename
            if not path.is_file() or path.stat().st_size == 0:
                print(filename, ": pending / no artifact yet")
                return
            try:
                frame = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                print(filename, ": no rows")
                return
            if dataset is not None and "dataset" in frame:
                frame = frame[frame["dataset"] == dataset]
            display(frame.head(limit))
            if len(frame) > limit:
                print("Showing", limit, "of", len(frame), "rows; full CSV saved.")

        show_table("label_free_results.csv")
        """), markdown("""
        ## 16. Protocol A — Best-case / oracle

        Select the largest ARI; tie back to NMI, ACC, fixed configuration order.
        Three metrics reported from the same candidate. This is a label-informed
        benchmark on the same dataset, not a held-out test or global optimum.
        ARI selection is the decision EXP06, not assigning to paper a tie rule
        that isn't stated.
        """), code("""
        show_table("best_case_results.csv")
        show_table("parameter_selection_gap.csv")
        """), markdown("""
        ## 17. Repeated evaluation

        Stage 1 uses a fixed search seed; Stage 2 runs selected configurations
        that are locked on the pre-defined seed list. Do not select the best seed
        or re-select k from Stage 2. Mean/std describes the algorithmic
        variability over the same dataset, not the uncertainty of the entire
        population. Deterministic algorithms do not need to copy runs to create
        false std; gap Stage 2 can be negative.
        """), code("""
        show_table("repeated_results.csv")
        show_table("search_completion.csv", limit=50)
        """), markdown("""
        ## 18. Wine results

        Read each protocol along with selected parameters, candidate numbers and
        completion. Small wines and features have different scales;
        normalization keeps every feature. Do not score low/high for a single
        attribute without testing. Smoke/partial is not used as a final
        benchmark conclusion.
        """), code("""
        show_table("label_free_results.csv", dataset="wine")
        show_table("best_case_results.csv", dataset="wine")
        """), markdown("""
        ## 19. Optical Digits results

        Only records full 5.620 observations × 64 features belong to the main
        benchmark. False numerical objections, variations in writing and
        embedding as descriptive proofs; not confirming causal mechanisms from
        the 2D plot.
        """), code("""
        show_table("label_free_results.csv", dataset="optdigits")
        show_table("best_case_results.csv", dataset="optdigits")
        """), markdown("""
        ## 20. Sensitivity of the hyperparameter

        Reference ARI/NMI/ACC/Silhouette to k, marking selected A/B and invalid
        configurations; do not connect through failures as already scored. C.5
        observed a steady trend on the original benchmark, uncertain on
        Wine/Optdigits.
        """), code("""
        def show_figures(tokens, limit=8):
            import io
            from PIL import Image as PlotImage

            if not provenance_valid:
                print("Figures withheld: producer provenance unavailable or invalid")
                return
            directory = OUTPUT_DIR / "figures"
            paths = sorted(p for p in directory.glob("*.png")
                           if p.stem.startswith(tokens))
            _captions = {item["name"]: item["caption"] for item in
                json.loads((directory / "captions.json").read_text(encoding="utf-8"))}
            if not paths:
                print("Figures pending for:", ", ".join(tokens))
            for path in paths[:limit]:
                display(Markdown("**" + path.name + "** — " + _captions.get(path.stem, "EXP06 actual artifacts.")))
                _buffer = io.BytesIO()
                with PlotImage.open(path) as _picture:
                    _picture.thumbnail((1400, 900))
                    _picture.save(_buffer, format="PNG", optimize=True)
                display(Image(data=_buffer.getvalue()))
            print("Original 300-DPI PNG/PDF and captions:", directory.name)

        show_figures(("03_",))
        """), markdown(r"""
        ## 21. Diagnostics Inside TANGO

        See original/removed/retained dependencies, modes, sub-cluster sizes,
        density/typicality/PBSim, connected components and zero-degree vertices.
        Breaking ratio = removed/original (NA when original=0); compression=q/n;
        vertex reduction=1−q/n. q<C is true invalid, with no false metrics. The
        relationship between k, q, compression and score is an association, not a
        causal relationship. Sparse surrounding structure at C.7.2 is the
        reference limitation; by default Wine/Optdigits reproduces that exact
        shape.
        """), code("""
        show_table("tango_diagnostics.csv")
        show_table("failed_configurations.csv")
        show_figures(("05_", "06_"))
        """), markdown("""
        ## 22. Clustering theory

        Figures selected A/B uses the same embedding between algorithms for each
        dataset. Predictions are not corrected in Hungarian; matching only
        serves ACC or the displayed color is noted. PCA/t-SNE is not an input
        feature. Matrix confusion and sample error are added to the aggregate
        metrics.
        """), code("""
        show_figures(("01_", "02_", "04_", "07_"), limit=20)
        """), markdown("""
        ## 23. Runtime and resources

        Fit time, per-stage TANGO time, metric time, tuning cost, and repeated
        evaluation measure different operations. Timings from perf_counter
        depend on the CPU, thread count, library versions, implementation, and
        Colab session. Dense PBSim needs O(q²) memory. A 5,620² float64 matrix
        requires about 241 MiB. Interpret timings in their recorded environment.
        Section C.4 uses different hardware, so this comparison does not
        establish a speedup over its results.
        """), code("""
        show_table("runtime_breakdown.csv")
        show_figures(("08_",))
        """), markdown("""
        ## 24. Discussion

        Compare the two protocols and baselines with
        successful/invalid/failed/pending numbers. Silhouette may prefer compact
        clusters other than natural classes; choose B better/worse than A based
        on artifacts. Read the autobiographical summary to distinguish observed
        results from hypotheses; sections that do not have enough runs must be
        written partially. Not changing the methodology after seeing the results.
        """), code("""
        _summary_path = OUTPUT_DIR / "summary.md"
        if provenance_valid and _summary_path.is_file():
            display(Markdown(_summary_path.read_text(encoding="utf-8")))
        else:
            print("summary.md pending; inspect runner summary above.")
        """), markdown("""
        ## 25. Restrictions

        Only two datasets; known C; oracle using labels; B still knowing C; finite
        k grid; different baseline search spaces/tuning budgets; features Optdigits
        available, not evaluating representation learning; classes not necessarily
        natural clusters; sampled silhouette if applicable; stage-2 variability
        over the same data. Do not use Friedman/Nemenyi with two datasets to claim
        superiority. Keep negative results, failures and qualification on
        contracted PBSim.
        """), markdown("""
        ## 26. Conclusions and state of evidence

        Reply RQ1–RQ6 from actual summary/tables. Distinguish implementation, smoke
        passed, full completed, artifacts generated, local notebook verified,
        hosted Colab verified, W&B synced and final results validated. Notebooks
        running local do not verify hosted Colab; W&B offline does not mean synced.
        Do not conclude that TANGO is always better than any baseline or infinite
        general.
        """), markdown("""
        ## 27. Reproducibility and references

        Keep the output/cache and source fingerprint correct when resume. After
        resetting Colab: clone the same commit, install portable dependencies, mount
        the same Drive, reset the configuration cell with
        `TANGO_WORKFLOW_MODE="resume"`, original mode and explicit
        `TANGO_EXP06_OUTPUT_DIR`, Run All. Do not connect cross-platform checkpoints by
        fingerprinting. Select `historical_review` / `load_results` to read verified
        output after completion. See `docs/exp06_reproducibility.md` for specific
        commands, retry configuration, W&B sync and how to check source/artifact
        hashes.

        - Ma, Long and Meng, TANGO, ICML/PMLR 267 (2025), `paper/TANGO.pdf`.
        - UCI Wine: https://archive.ics.uci.edu/dataset/109/wine
        - UCI Optdigits: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
        - scikit-learn Wine: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
        - Project: `clustering-paper.md`, `docs/exp06_paper_audit.md`.
        """)]
    return write_notebook(with_controls(cells, "EXP06"), ROOT / "notebooks" / "06_new_dataset_evaluation.ipynb")


if __name__ == "__main__":
    print(build())
