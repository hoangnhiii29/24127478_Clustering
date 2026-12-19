"""Embed workflow controls in generated notebooks without changing science cells."""

from textwrap import dedent

import nbformat as nbf


def _markdown(source):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def _code(source, label):
    return nbf.v4.new_code_cell(dedent(source).strip(), metadata={"tags": ["tango-control-" + label]})


def with_controls(cells, experiment):
    """Add A/B before dependency setup, C/D after it, and E at the end.

    Bootstrap must precede the first project import because an uploaded Colab
    notebook initially has no src/ tree. It uses the existing immutable checkout
    code, followed by stdlib-only storage controls, then the original dependency
    and environment checks. Rebuilding cannot silently drop the controls.
    """
    cells = list(cells)
    setup_index = next(i for i, cell in enumerate(cells) if cell.cell_type == "code"
                       and "WORKFLOW_MODE = check_environment(project_root)" in cell.source)
    bootstrap, runtime = cells[setup_index].source.split('for _thread in ("OMP_NUM_THREADS"', 1)
    runtime = 'for _thread in ("OMP_NUM_THREADS"' + runtime
    configuration = _code(f'''
        # Cell A: edit these controls; scientific grids/seeds stay in configs/.
        import json
        import os

        SOURCE_REF = ""  # Colab: full SHA40 of the published commit containing this notebook/helper.
        REPO_URL = "https://github.com/hoangnhiii29/24127478_Clustering.git"
        EXPERIMENT = "{experiment}"  # Fixed identity of this notebook.
        WORKFLOW = "fresh"          # fresh | resume | historical_review
        RUN_SCOPE = "smoke"         # DEBUG: smoke; EXP05: smoke/core/extended; others: smoke/full
        BENCHMARK_STAGE = "reported"  # EXP02 only: reported | grid
        RUN_LABEL = "{experiment.lower()}_smoke_colab_a"  # Stable name; retain it when resuming.
        USE_DRIVE = False
        OUTPUT_ROOT = ""            # Empty: /content/tango_runs, Drive, or local results/colab_runs.

        WANDB_MODE = "auto"         # auto | online | offline | disabled
        WANDB_PROJECT = ""          # Fresh: tango_reproduction_final; resume: saved destination.
        WANDB_ENTITY = ""           # Fresh: project team; resume: saved entity. Explicit override allowed.

        # Historical review only. Upload the archive before Run All when using file.
        BUNDLE_ID = ""              # Empty: full bundle for this experiment; EXP05 defaults to Core.
        BUNDLE_SOURCE = "file"      # file | url
        BUNDLE_LOCATION = ""        # Uploaded file, Drive path, local archive, or direct HTTPS URL.

        _control_keys = ("SOURCE_REF", "REPO_URL", "EXPERIMENT", "WORKFLOW", "RUN_SCOPE",
                         "BENCHMARK_STAGE", "RUN_LABEL", "USE_DRIVE", "OUTPUT_ROOT",
                         "BUNDLE_ID", "BUNDLE_SOURCE", "BUNDLE_LOCATION",
                         "WANDB_MODE", "WANDB_PROJECT", "WANDB_ENTITY")
        _control_settings = {{key: globals()[key] for key in _control_keys}}
        # Used by local validation tools; normal interactive use edits the fields above.
        _control_overrides = json.loads(os.environ.get("TANGO_NOTEBOOK_CONFIG", "{{}}"))
        if not isinstance(_control_overrides, dict) or set(_control_overrides) - set(_control_keys) - {{
                "DATA_CACHE", "REVIEW_RUN_DIRECTORY", "HISTORICAL_SOURCE",
                "EXP06_DATASETS", "EXP06_WANDB_MODE", "WANDB_PROJECT"}}:
            raise ValueError("Unknown notebook control override")
        _control_settings.update(_control_overrides)
        os.environ["TANGO_SOURCE_REF"] = _control_settings["SOURCE_REF"]
        os.environ["TANGO_REPO_URL"] = _control_settings["REPO_URL"]
    ''', "A")
    controls = [
        _markdown('''
            ### Cell B—source checkout, storage and pre-run testing

            Get the source revision right before importing the helper. Mount Drive if
            selected; fresh requires new output, resume retains the original
            scope/stage. No scientific output at this stage. W&B is automatically
            configured after dependencies are installed.
        '''),
        _code(bootstrap + f'''
from src.notebook_controls import configure_run, prepare_storage
_tango_control = configure_run(project_root, IN_COLAB, _control_settings,
                               expected_experiment="{experiment}")
globals().update(_tango_control)
prepare_storage(_tango_control)
''', "B"),
        _markdown('''
            ### Shared setup—dependencies and data

            Colab installs experimental dependencies from `requirements-colab.txt`,
            keeps Jupyter/kernel available, checks Python >=3.11 and pinned versions.
            EXP01–04 prepared exact data assets; EXP05 generated data from frozen
            config; EXP06 kept Wine and full UCI Optdigits. If the imported/installed
            message is different, select **Runtime → Restart session**, and then
            **Runtime → Run all** from Cell A. Just run back the cell setup without
            reloading old libraries in RAM.
        '''),
        _code(runtime, "setup"),
        _markdown('''
            ### Cell C—historical bundle or fresh/resume

            Fresh/resume skipped the bundle. Historical review check the archive SHA256,
            manifest anchor and producer/config/data/artifact chain. The producer is
            read only to check identity; the algorithm is always imported from current
            checkout.
        '''),
        _code('''
            from src.notebook_controls import prepare_artifacts
            ACTIVE_RUN = prepare_artifacts(project_root, _tango_control)
            BUNDLE_ID = _tango_control["BUNDLE_ID"]
        ''', "C"),
        _markdown('''
            ### Cell D—source/environment and session receipt

            Write real source, dirty local status, packages, config hashes and paths.
            Receipt only proves session setup; local Run All and hosted Colab execution
            require separate evidence. Source on the Colab must be battery clean.
        '''),
        _code('''
            from src.notebook_controls import record_session
            from src.wandb_tracking import configure_tracking, wandb_cli_args
            wandb_setup = configure_tracking(_tango_control)
            session_file = record_session(project_root, _tango_control)
        ''', "D"),
    ]
    cells[setup_index:setup_index + 1] = controls
    cells[1:1] = [
        _markdown('''
            ## Run controls configured before Run All

            The A–E cells are available; no copy cell from the instruction manual is
            required. I'm supposed to be running fresh smoke. Colab: fill `SOURCE_REF`
            with SHA40 has pushed containing the current notebook and helper. Local:
            select kernel `.venv`, which may leave the battery source blank. Just
            select workflow/scope/storage in Cell A; keep the scientific settings.

            Change `RUN_LABEL` for each fresh run. Resume keeps the label, output
            root, source, scope/stage and only changes to `WORKFLOW="resume"`. Debug
            only supports fresh smoke. To empty project/entity: fresh use the focused
            defaults for the new campaign, resume restore the saved destination.
            Legacy resume lacks destination must be completed by the original
            project/entity; does not automatically move to a new project.
            Full/Core/Extended must be clearly selected. W&B`auto` read
            `WANDB_API_KEY` from Colab Secrets or environment. Real success is
            online; lack of keys is offline. Project/entity in Cell A. Historical
            review not verified or uploaded. No API key is entered into the cell.
        '''), configuration,
    ]
    cells += [
        _markdown('''
            ## Cell E—status and W&B tracking records

            Displays counts, actual tracking mode, receipts and `.wandb` binaries. Online
            sends results from the runner; this cell does not re-upload old runes. Historical
            bundles do not include raw W&B directories. Smoke doesn't replace full scientific
            evidence. Secure outputs, receipts and tracking before leaving runtime.
        '''),
        _code('''
            from src.notebook_controls import summarize_run
            run_status = summarize_run(_tango_control)
        ''', "E"),
    ]
    return cells
