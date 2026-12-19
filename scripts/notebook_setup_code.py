"""Shared self-contained setup, embedded before any project/numerical import."""
from textwrap import dedent
import nbformat as nbf


def environment_cells():
    """Return the shared Markdown and code cells for local or Colab setup.

    The code cell verifies the project checkout, prepares dependencies, and
    loads the environment checks when the notebook runs.
    """
    return [nbf.v4.new_markdown_cell(dedent('''
        ## Environment—a source revision for local and Google Colab

        On Colab, set `TANGO_SOURCE_REF` to **commit full SHA pushed** before Run
        All. `TANGO_REPO_URL` is the default official origin below. Cell setup only
        clones when there is no checkout and rejects the wrong checkout revision.
        Source, runners, configs and metrics are common; notebooks do not contain
        algorithms.

        CPU is enough for EXP01–EXP06; no GPU required. Use requirements-colab.txt, Python
        >=3.11, seed by protocol, a native thread and runner's memory policy.
        Colab keeps the Jupyter/kernel available; only installs battery-powered
        experimental dependencies. If the imported/installed message is different,
        select Runtime → Restart session and then Runtime → Run all from Cell A;
        only run cell setup without reloading library.

        Cell A selects `fresh` (defining smoke), `historical_review` (reading only), or
        `resume` (compatible checkpoint only). Full grid needs to select a clear scope;
        smoke and historical results have their own output. W&B is self-configured at
        Cell D. If you want to download EXP01–EXP04, set `TANGO_PREPARE_DATA=1` ahead
        of Run All or run `python -m scripts.prepare_datasets`. EXP05 generates data
        from config; EXP06 uses Wine with sklearn and full UCI Optdigits. Look at the
        two instructions in the docs. Local checks don't confirm the hosted Colab
        execution.
        ''').strip()), nbf.v4.new_code_cell(dedent('''
        import importlib.util
        import os
        from pathlib import Path
        import re
        import subprocess
        import sys

        REPO_URL = os.environ.get("TANGO_REPO_URL", "https://github.com/hoangnhiii29/24127478_Clustering.git")
        SOURCE_REF = os.environ.get("TANGO_SOURCE_REF", "")
        try:
            IN_COLAB = importlib.util.find_spec("google.colab") is not None
        except (ImportError, ModuleNotFoundError):
            IN_COLAB = False
        if SOURCE_REF and not re.fullmatch(r"[0-9a-fA-F]{40}", SOURCE_REF):
            raise ValueError("SOURCE_REF must be a full immutable Git commit SHA")
        if IN_COLAB and not SOURCE_REF:
            raise RuntimeError("Set TANGO_SOURCE_REF to the official published commit before Run All")
        _override = os.environ.get("TANGO_PROJECT_ROOT")
        _checkout = Path(os.environ.get("TANGO_CHECKOUT_DIR", "/content/TANGO_Project")).expanduser()
        _candidates = ([Path(_override).expanduser()] if _override else []) + [Path.cwd(), *Path.cwd().parents]
        if IN_COLAB:
            _candidates.append(_checkout)
        project_root = next((p.resolve() for p in _candidates if (p / "src/model.py").is_file()
                             and (p / "requirements-colab.txt").is_file()), None)
        if project_root is None and IN_COLAB:
            if _checkout.exists():
                raise RuntimeError(f"Checkout directory exists but is missing src/model.py or requirements-colab.txt: {_checkout}. "
                                   "Set TANGO_PROJECT_ROOT to a valid project or TANGO_CHECKOUT_DIR to a new directory")
            subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--no-checkout", REPO_URL, str(_checkout)], check=True)
            subprocess.run(["git", "-C", str(_checkout), "checkout", "--detach", SOURCE_REF], check=True)
            project_root = _checkout.resolve()
        if project_root is None:
            raise RuntimeError("Clone the repository and set TANGO_PROJECT_ROOT")
        if SOURCE_REF:
            _head = subprocess.check_output(["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True).strip()
            if _head.lower() != SOURCE_REF.lower():
                raise RuntimeError("Checkout differs from SOURCE_REF; no automatic branch switch")
        os.chdir(project_root)
        sys.path.insert(0, str(project_root))
        for _thread in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[_thread] = "1"
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        if IN_COLAB:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(project_root / "requirements-colab.txt")], check=True)
        from scripts.notebook_runtime import check_environment
        WORKFLOW_MODE = check_environment(project_root)
        if os.environ.get("TANGO_PREPARE_DATA") == "1":
            subprocess.run([sys.executable, "-m", "scripts.prepare_datasets"], cwd=project_root, check=True)
        print({"project_root": str(project_root), "source_ref": SOURCE_REF or "local working tree; actual source hashes recorded",
               "workflow": WORKFLOW_MODE, "python": sys.version.split()[0], "hosted_colab": IN_COLAB})
        ''').strip())]
