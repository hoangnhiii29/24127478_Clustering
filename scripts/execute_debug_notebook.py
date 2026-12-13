"""Cleanly execute the debug notebook using this process's Python interpreter."""

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


def execute_notebook(runs=2):
    """Execute fresh kernels and save actual outputs plus execution evidence.

    Parameters
    ----------
    runs : int, default=2
        Number of independent clean executions, each with a new kernel.

    Returns
    -------
    dict
        Latest validation report, including clean-run comparison.

    Raises
    ------
    RuntimeError
        If the notebook has an invariant failure or clean runs disagree.
    Exception
        Any notebook execution error; failing outputs are saved for diagnosis.
    """
    if runs < 1:
        raise ValueError("runs must be a positive integer")
    root = Path(__file__).resolve().parents[1]
    notebook_path = root / "notebooks" / "00_algorithm_debug.ipynb"
    results_dir = root / "results" / "validation"
    report_path = results_dir / "notebook_validation.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    original_notebook = nbformat.read(notebook_path, as_version=4)
    # An isolated local kernelspec avoids global/user kernel registration and
    # ensures that nbclient launches the requested project interpreter.
    with tempfile.TemporaryDirectory(prefix="tango-kernels-", dir=results_dir) as kernel_root:
        spec_directory = Path(kernel_root) / "tango_project"
        spec_directory.mkdir()
        ipython_directory = Path(kernel_root) / "ipython"
        runtime_directory = Path(kernel_root) / "runtime"
        ipython_directory.mkdir()
        runtime_directory.mkdir()
        spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "TANGO project interpreter", "language": "python",
                "env": {"IPYTHONDIR": str(ipython_directory),
                        "JUPYTER_RUNTIME_DIR": str(runtime_directory)}}
        (spec_directory / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
        for run in range(1, runs + 1):
            notebook = nbformat.reads(nbformat.writes(original_notebook), as_version=4)
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    cell.outputs = []
                    cell.execution_count = None
            manager = KernelManager(
                kernel_name="tango_project",
                kernel_spec_manager=KernelSpecManager(kernel_dirs=[kernel_root]),
            )
            client = NotebookClient(
                notebook, km=manager, timeout=600,
                resources={"metadata": {"path": str(root)}},
                record_timing=True,
            )
            print(f"Clean notebook execution {run}/{runs}: {sys.executable}", flush=True)
            try:
                with (results_dir / "notebook_kernel.log").open("w", encoding="utf-8") as kernel_log:
                    client.execute(cleanup_kc=True, stdout=kernel_log, stderr=kernel_log)
            except Exception:
                failure_path = results_dir / "00_algorithm_debug.failed.ipynb"
                nbformat.write(notebook, failure_path)
                raise
            nbformat.write(notebook, notebook_path)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            kernel_messages = (results_dir / "notebook_kernel.log").read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            report["kernel_runtime_messages"] = kernel_messages
            if Path(report["environment"]["interpreter"]).resolve() != Path(sys.executable).resolve():
                raise RuntimeError("Notebook used an unexpected interpreter")
            reports.append(report)
            if report["execution_status"] != "success":
                raise RuntimeError("Notebook mathematical validation failed")
    first = reports[0]
    latest = reports[-1]
    runs_agree = all(
        report["metrics"] == first["metrics"]
        and report["number_of_modes"] == first["number_of_modes"]
        and report["mathematical_validation"] == first["mathematical_validation"]
        for report in reports
    )
    latest["clean_execution_runs"] = runs
    latest["clean_execution_runs_agree"] = runs_agree
    latest["clean_execution_python"] = platform.python_version()
    latest["clean_run_evidence"] = [
        {"run": index + 1, "timestamp_utc": report["timestamp_utc"],
         "metrics": report["metrics"], "number_of_modes": report["number_of_modes"],
         "runtime_seconds": report["runtime_seconds"], "warnings": report["warnings"],
         "kernel_runtime_messages": report["kernel_runtime_messages"]}
        for index, report in enumerate(reports)
    ]
    report_path.write_text(json.dumps(latest, indent=2, ensure_ascii=False), encoding="utf-8")
    if not runs_agree:
        raise RuntimeError("Independent clean notebook executions disagree; inspect saved evidence")
    print(json.dumps({"runs": runs, "status": latest["execution_status"],
                      "runs_agree": runs_agree, "metrics": latest["metrics"],
                      "warnings": latest["warnings"]}, indent=2))
    return latest


def main():
    """Parse the clean-run count and execute the notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=2)
    arguments = parser.parse_args()
    execute_notebook(arguments.runs)


if __name__ == "__main__":
    main()
