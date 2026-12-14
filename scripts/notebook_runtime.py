"""One environment/review policy for every notebook; no algorithm branches."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from src.provenance import discover_historical_source, review_run


def check_environment(root):
    """Check installed pins and loaded modules without reloading live packages."""
    if sys.version_info < (3, 11):
        raise RuntimeError("Use Python >=3.11 for the pinned numerical environment")
    installation_errors, loaded_errors = [], []
    for line in (Path(root) / "requirements-colab.txt").read_text(encoding="utf-8").splitlines():
        if "==" not in line or line.lstrip().startswith("#"):
            continue
        name, required = line.strip().split("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installation_errors.append(f"{name}: require {required}, not installed")
            continue
        if actual != required:
            installation_errors.append(f"{name}: require {required}, installed {actual}")
        module = sys.modules.get({"scikit-learn": "sklearn"}.get(name, name))
        loaded = getattr(module, "__version__", None)
        if loaded is not None and loaded != actual:
            loaded_errors.append(f"{name}: imported {loaded}, installed {actual}, require {required}")
    if installation_errors or loaded_errors:
        messages = []
        if installation_errors:
            messages.append("Install requirements-colab.txt with this kernel's Python:\n- "
                            + "\n- ".join(installation_errors))
        if loaded_errors:
            messages.append("Restart runtime: imported packages differ from the installed packages:\n- "
                            + "\n- ".join(loaded_errors))
        messages.append("Google Colab: after installation, choose Runtime > Restart session, "
                        "then Runtime > Run all from Cell A. Local Jupyter: restart the kernel, "
                        "then Run All. Rerunning only the setup cell does not unload old modules.")
        raise RuntimeError("\n".join(messages))
    mode = os.environ.get("TANGO_WORKFLOW_MODE", "historical_review")
    if mode not in ("historical_review", "fresh", "resume"):
        raise ValueError("TANGO_WORKFLOW_MODE must be historical_review, fresh or resume")
    return mode


def historical_source_for(root, output, *, execute=False):
    """Locate exact producer bytes for read-only review; never execute that tree.

    ``root`` is the current checkout and ``output`` the selected run. Explicit
    TANGO_HISTORICAL_SOURCE takes precedence over verified local snapshots.
    Fresh execution (``execute=True``) and missing manifests return None.
    """
    if execute or not (Path(output) / "manifest.json").exists():
        return None
    manifest = json.loads((Path(output) / "manifest.json").read_text(encoding="utf-8"))
    explicit = os.environ.get("TANGO_HISTORICAL_SOURCE")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return discover_historical_source(root, manifest["implementation"])


def review_status(root, output):
    """Return strict review status, retaining distinct current/historical modes.

    Historical review always requires a trusted manifest and verified producer
    source, including when current source bytes happen to match. Only explicitly
    selected fresh/resume workflows may validate their new current-source run
    without pretending it has a historical trust anchor. Failures return errors
    and ``valid=False`` so notebooks can visibly withhold scientific outputs.
    """
    try:
        manifest = json.loads((Path(output) / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("experiment") == "EXP06"
                and os.environ.get("TANGO_WORKFLOW_MODE", "historical_review") in ("fresh", "resume")):
            from experiments.exp06_new_datasets import computation_version, _verify
            if manifest["implementation"]["sha256"] == computation_version()["sha256"]:
                _verify(Path(output), manifest)
                return {"valid": True, "mode": "current_artifact_review", "source_kind": "current",
                        "producer_fingerprint": manifest["implementation"]["sha256"], "errors": []}
        source = historical_source_for(root, output)
        if source is None:
            raise ValueError("Missing verified producer source. Run scripts.prepare_historical_source --run RUN_DIRECTORY")
        return review_run(output, source, root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"valid": False, "mode": "historical_review", "errors": [str(error)]}


def select_historical_run(root, experiment, requested="", *, scope=None, stage=None):
    """Select a declared review scope without executing or granting artifact trust.

    ``requested`` (TANGO_RUN_DIR) overrides scope selection. ``scope`` accepts
    default/full, from TANGO_REVIEW_SCOPE when omitted. EXP02 ``stage`` accepts
    reported/grid (TANGO_BENCHMARK_STAGE). Returns a project-relative path or the
    explicit requested path. Approval remains the strict reviewer's decision.
    Defaults retain the previously reviewed partial scopes for EXP02--EXP04.
    """
    if experiment not in ("EXP01", "EXP02", "EXP03", "EXP04"):
        raise ValueError("Review selection supports EXP01--EXP04")
    if requested:
        return str(requested)
    scope = scope or os.environ.get("TANGO_REVIEW_SCOPE", "default")
    stage = stage or os.environ.get("TANGO_BENCHMARK_STAGE", "reported")
    if scope not in ("default", "full"):
        raise ValueError("TANGO_REVIEW_SCOPE must be default or full")
    if stage not in ("reported", "grid"):
        raise ValueError("TANGO_BENCHMARK_STAGE must be reported or grid")
    name = {"EXP01": "exp01_full", "EXP02": "exp02_" + stage,
            "EXP03": "exp03_full" if scope == "full" else "exp03_checkpoint",
            "EXP04": "exp04_full" if scope == "full" else "exp04_smoke"}[experiment]
    return "results/reproduction/" + name
