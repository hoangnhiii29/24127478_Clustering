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
        command = [sys.executable, "-m", "scripts.notebook_common", "--worker", str(source),
                   "--destination", str(destination), "--timeout", str(timeout)]
        log = destination / (source.stem + ".execute.log")
        started = datetime.now(timezone.utc).isoformat()
        with log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=handle,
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
