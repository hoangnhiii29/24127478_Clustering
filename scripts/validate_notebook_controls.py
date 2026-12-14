"""Check scientific-cell equivalence and fresh local Run All with embedded controls.

Executed notebooks and outputs go in a new evidence directory. Source notebooks,
historical results and offline W&B records are never overwritten or published.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

import nbformat

from scripts.notebook_common import ROOT, validate_notebooks


def validate_structure():
    """Validate schema/order, scope identity and original scientific code cells."""
    records = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        code = [cell for cell in nb.cells if cell.cell_type == "code"]
        for cell in code:
            compile(cell.source, str(path), "exec")
        labels = [tag.removeprefix("tango-control-") for cell in code
                  for tag in cell.metadata.get("tags", []) if tag.startswith("tango-control-")]
        if labels != ["A", "B", "setup", "C", "D", "E"]:
            raise ValueError(f"Incorrect control order: {path}: {labels}")
        original = json.loads(subprocess.check_output(
            ["git", "show", "HEAD:" + path.relative_to(ROOT).as_posix()], cwd=ROOT, encoding="utf-8"))
        old_science = ["".join(cell["source"]) for cell in original["cells"]
                       if cell["cell_type"] == "code" and not cell.get("metadata", {}).get("tags")
                       and "WORKFLOW_MODE = check_environment(project_root)" not in "".join(cell["source"])]
        new_science = [cell.source for cell in code if not any(
            tag.startswith("tango-control-") for tag in cell.metadata.get("tags", []))]
        if old_science != new_science:
            raise ValueError(f"Scientific code cells changed: {path}")
        records.append({"notebook": path.name, "control_order": labels,
                        "scientific_code_cells_unchanged": True, "science_cells": len(new_science),
                        "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--output", default="results/notebook_controls_validation/" +
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    destination = (ROOT / args.output).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    structure = validate_structure()
    (destination / "structure.json").write_text(json.dumps(structure, indent=2), encoding="utf-8")
    print("Schema, syntax, A-E order and scientific-cell equivalence: all eight notebooks passed", flush=True)
    if args.structure_only:
        return 0
    records = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        environment = dict(os.environ)
        for key in list(environment):
            if key.startswith("TANGO_"):
                del environment[key]
        environment.update(TANGO_PROJECT_ROOT=str(ROOT),
                           TANGO_NOTEBOOK_CONFIG=json.dumps({"OUTPUT_ROOT": str(destination / "runs")}),
                           PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(destination / "matplotlib_cache"))
        records += validate_notebooks([path], destination / path.stem, environment=environment, timeout=900)
        (destination / "validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Local evidence:", destination, flush=True)
    return int(any(record["exit_code"] for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
