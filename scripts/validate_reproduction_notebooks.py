"""Lint and clean-execute each marimo notebook through HTML export.

Run once without artifacts to verify the documented missing-artifact workflow,
and again after experiment execution to verify actual artifact loading. The
exports are local evidence and do not publish notebooks to Molab.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["01_synthetic_datasets.py", "02_real_world_benchmark.py",
             "03_parameter_sensitivity.py", "04_original_ablation.py"]


def main():
    """Save command logs and machine-readable clean-execution evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/reproduction_notebook_validation")
    parser.add_argument("--run-dir", help="Optional explicit artifact run for one notebook")
    parser.add_argument("--notebook", choices=NOTEBOOKS)
    args = parser.parse_args()
    destination = ROOT / args.output
    destination.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    if args.run_dir:
        environment["TANGO_RUN_DIR"] = args.run_dir
    results = []
    for notebook in [args.notebook] if args.notebook else NOTEBOOKS:
        stem = Path(notebook).stem
        for operation, command in [
            ("check", [sys.executable, "-m", "marimo", "check", str(ROOT / "notebooks" / notebook)]),
            ("export_html", [sys.executable, "-m", "marimo", "export", "html", "--no-sandbox",
                             str(ROOT / "notebooks" / notebook), "-o", str(destination / f"{stem}.html"), "--force"]),
        ]:
            log = destination / f"{stem}.{operation}.log"
            started = datetime.now(timezone.utc).isoformat()
            with log.open("w", encoding="utf-8") as handle:
                completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=handle,
                                           stderr=subprocess.STDOUT, timeout=240)
            result = {"notebook": notebook, "operation": operation, "command": command,
                      "started_at": started, "ended_at": datetime.now(timezone.utc).isoformat(),
                      "exit_code": completed.returncode, "log": str(log.relative_to(ROOT)),
                      "explicit_run_directory": args.run_dir}
            results.append(result)
            (destination / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"{notebook}: {operation}: exit={completed.returncode}", flush=True)
    return 0 if all(result["exit_code"] == 0 for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
