"""Portable Jupyter setup and fresh-kernel validation, independent of algorithms."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def environment_cells():
    """Return the shared setup cells used by the notebook builders."""
    from scripts.notebook_setup_code import environment_cells as shared_setup
    return shared_setup()


def write_notebook(cells, target):
    """Write deterministic, portable nbformat4 notebooks without executing them."""
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "colab": {"provenance": []},
    })
    for index, cell in enumerate(notebook.cells):
        cell.id = hashlib.sha256(f"{index}:{cell.source}".encode()).hexdigest()[:12]
    nbf.validate(notebook)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(nbf.writes(notebook), encoding="utf-8", newline="\n")
    return target


def _worker(notebook_path, destination, timeout):
    """Execute with this interpreter and a temporary kernelspec inside the workspace."""
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    notebook_path, destination = Path(notebook_path), Path(destination)
    notebook = nbf.read(notebook_path, as_version=4)
    nbf.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            compile(cell.source, str(notebook_path), "exec")
    executed_path = destination / (notebook_path.stem + ".executed.ipynb")
    with tempfile.TemporaryDirectory(prefix="kernel-", dir=destination) as temporary:
        kernel_root = Path(temporary)
        spec_dir = kernel_root / "tango_project"
        spec_dir.mkdir()
        (kernel_root / "ipython").mkdir()
        (kernel_root / "runtime").mkdir()
        spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "TANGO validation interpreter", "language": "python",
                "env": {"IPYTHONDIR": str(kernel_root / "ipython"),
                        "JUPYTER_RUNTIME_DIR": str(kernel_root / "runtime")}}
        (spec_dir / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
        manager = KernelManager(kernel_name="tango_project",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
        client = NotebookClient(notebook, km=manager, timeout=timeout,
            resources={"metadata": {"path": str(notebook_path.parent)}}, record_timing=True)
        try:
            client.execute(cleanup_kc=True)
        finally:
            nbf.write(notebook, executed_path)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    (destination / (notebook_path.stem + ".html")).write_text(html, encoding="utf-8")


def validate_notebooks(notebook_paths, destination, *, environment=None, timeout=240):
    """Save real clean-execution evidence; never overwrite source notebook outputs."""
    destination = (ROOT / destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ if environment is None else environment)
    environment["PYTHONUTF8"] = "1"
    environment.setdefault("TANGO_PROJECT_ROOT", str(ROOT))
    records = []
    for source in notebook_paths:
        source = (ROOT / source).resolve()
        worker_environment = dict(environment)
        if "TANGO_NOTEBOOK_CONFIG" not in worker_environment:
            # Keep existing CLI validators usable with their explicit env selectors.
            # Interactive notebooks use the fields in Cell A instead.
            identifier = source.name.split("_")[0]
            debug = identifier == "00"
            requested_mode = environment.get("TANGO_EXP06_MODE") if identifier == "06" else None
            execute = (environment.get("TANGO_EXECUTE_EXPERIMENT") == "1"
                       or environment.get("TANGO_EXP05_EXECUTE_SMOKE") == "1"
                       or requested_mode in ("smoke", "full"))
            # Execution flags describe a requested fit/scope, not permission to
            # replace an explicitly selected workflow (especially resume).
            # DEBUG supports fresh demonstrations only; legacy all-notebook
            # review validators still execute that demonstration as before.
            workflow = "fresh" if debug else environment.get("TANGO_WORKFLOW_MODE")
            if workflow is None:
                workflow = "fresh" if debug or execute else "historical_review"
            override = {"WORKFLOW": workflow, "SOURCE_REF": environment.get("TANGO_SOURCE_REF", ""),
                        "WANDB_MODE": environment.get("TANGO_WANDB_MODE", "offline"),
                        "BENCHMARK_STAGE": environment.get("TANGO_BENCHMARK_STAGE", "reported"),
                        "RUN_SCOPE": requested_mode if requested_mode in ("smoke", "full") else
                                     environment.get("TANGO_EXECUTION_SCOPE", environment.get("TANGO_EXECUTION_MODE", "smoke"))}
            if workflow == "historical_review":
                defaults = {"01": "results/reproduction/exp01_full", "02": "results/reproduction/exp02_reported",
                            "03": "results/reproduction/exp03_checkpoint", "04": "results/reproduction/exp04_smoke",
                            "05a": "results/exp05_custom_ablation/core", "05b": "results/exp05_custom_ablation/core",
                            "06": "results/exp06/full"}
                variable = "TANGO_EXP06_OUTPUT_DIR" if identifier == "06" else (
                    "TANGO_EXP05_OUTPUT" if identifier.startswith("05") else "TANGO_RUN_DIR")
                override["REVIEW_RUN_DIRECTORY"] = str((ROOT / environment.get(variable, defaults[identifier])).resolve())
                if environment.get("TANGO_HISTORICAL_SOURCE"):
                    override["HISTORICAL_SOURCE"] = environment["TANGO_HISTORICAL_SOURCE"]
            else:
                variable = "TANGO_DEBUG_OUTPUT" if debug else (
                    "TANGO_EXP06_OUTPUT_DIR" if identifier == "06" else "TANGO_EXPERIMENT_OUTPUT")
                run_output = Path(environment.get(variable, str(destination / "runs" / source.stem))).resolve()
                override.update(OUTPUT_ROOT=str(run_output.parent), RUN_LABEL=run_output.name)
            if environment.get("TANGO_EXP06_CACHE_DIR"):
                override["DATA_CACHE"] = environment["TANGO_EXP06_CACHE_DIR"]
            for variable in ("WANDB_PROJECT", "WANDB_ENTITY"):
                if environment.get(variable):
                    override[variable] = environment[variable]
            if identifier == "06":
                for variable, key in (("TANGO_EXP06_DATASETS", "EXP06_DATASETS"),
                                      ("TANGO_EXP06_WANDB_MODE", "EXP06_WANDB_MODE")):
                    if environment.get(variable):
                        override[key] = environment[variable]
                if environment.get("TANGO_EXP06_WANDB_MODE"):
                    override["WANDB_MODE"] = environment["TANGO_EXP06_WANDB_MODE"]
            worker_environment["TANGO_NOTEBOOK_CONFIG"] = json.dumps(override)
        command = [sys.executable, "-m", "scripts.notebook_common", "--worker", str(source),
                   "--destination", str(destination), "--timeout", str(timeout)]
        log = destination / (source.stem + ".execute.log")
        started = datetime.now(timezone.utc).isoformat()
        with log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(command, cwd=ROOT, env=worker_environment, stdout=handle,
                                       stderr=subprocess.STDOUT)
        record = {"notebook": source.name, "operation": "execute", "command": command,
                  "started_at": started, "ended_at": datetime.now(timezone.utc).isoformat(),
                  "exit_code": completed.returncode, "log": str(log.relative_to(ROOT)),
                  "platform": "local_jupyter_fresh_kernel", "hosted_colab_verified": False,
                  "notebook_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "explicit_run_directory": environment.get("TANGO_RUN_DIR",
                      environment.get("TANGO_EXP05_OUTPUT"))}
        for label, suffix in [("executed_notebook", ".executed.ipynb"), ("html", ".html")]:
            artifact = destination / (source.stem + suffix)
            record[label + "_sha256"] = (hashlib.sha256(artifact.read_bytes()).hexdigest()
                                          if artifact.is_file() else None)
        records.append(record)
        (destination / "validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"{source.name}: fresh-kernel execution: exit={completed.returncode}", flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--timeout", type=int, default=240)
    arguments = parser.parse_args()
    _worker(arguments.worker, arguments.destination, arguments.timeout)
