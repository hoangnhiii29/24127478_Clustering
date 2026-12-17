"""Validate EXP07 and save fresh-kernel local execution evidence separately."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import nbformat

from scripts.notebook_common import ROOT, validate_notebooks


NOTEBOOK = Path("notebooks/07_official_implementation_comparison.ipynb")


def validate_structure():
    """Validate notebook format, standalone cell syntax and 17 explained steps."""
    path = ROOT / NOTEBOOK
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    sections = []
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(path), "exec")
        elif cell.cell_type == "markdown":
            sections.extend(int(value) for value in re.findall(
                r"^## (\d+)\.", cell.source, re.MULTILINE))
    if sections != list(range(1, 18)):
        raise ValueError(f"EXP07 needs sections 1..17 in order; found {sections}")
    return {"notebook": NOTEBOOK.as_posix(), "sections": sections,
            "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
            "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "structure_valid": True, "hosted_colab_verified": False}


def main(argv=None):
    """Use the shared isolated-kernel executor, never alter the source notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New evidence directory inside this project workspace")
    parser.add_argument("--datasets", nargs="+", default=["wdbc", "heartEW"])
    parser.add_argument("--official-repo", type=Path, default=Path(
        os.environ.get("TANGO_OFFICIAL_REPO", "D:/TANGO_code" if os.name == "nt"
                       else "/content/TANGO_code_exp07")))
    parser.add_argument("--wandb", choices=("offline", "online", "auto", "disabled"),
                        default="offline")
    parser.add_argument("--timeout", type=int, default=900,
                        help="Shared executor's per-cell timeout in seconds")
    parser.add_argument("--structure-only", action="store_true")
    args = parser.parse_args(argv)
    destination = (ROOT / args.output).resolve()
    # The shared executor expresses logs relative to ROOT. Keep evidence in the
    # workspace rather than weakening its existing path contract for other studies.
    if not destination.is_relative_to(ROOT):
        parser.error("--output must be inside the project workspace")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if destination.exists():
        raise FileExistsError("Choose a new evidence output; previous validation is preserved")
    structure = validate_structure()
    destination.mkdir(parents=True)
    (destination / "structure_validation.json").write_text(
        json.dumps(structure, indent=2), encoding="utf-8")
    print(json.dumps(structure, indent=2), flush=True)
    if args.structure_only:
        return 0

    run_output = destination / "runs" / "exp07_smoke"
    settings = {"SOURCE_REF": "", "WORKFLOW": "fresh", "RUN_SCOPE": "smoke",
                "OUTPUT_ROOT": str(run_output.parent), "RUN_LABEL": run_output.name,
                "USE_DRIVE": False, "DATASETS": args.datasets,
                "OFFICIAL_REPO": str(args.official_repo.resolve()), "WANDB_MODE": args.wandb}
    environment = dict(os.environ)
    environment.update({"TANGO_PROJECT_ROOT": str(ROOT),
                        # Skip legacy EXP01–06 control inference in the shared
                        # validator; EXP07 has its own explicit controls.
                        "TANGO_NOTEBOOK_CONFIG": "{}",
                        "TANGO_EXP07_NOTEBOOK_CONFIG": json.dumps(settings),
                        "PYTHONDONTWRITEBYTECODE": "1"})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    records = validate_notebooks([NOTEBOOK], destination, environment=environment,
                                 timeout=args.timeout)
    for record in records:
        record.update(experiment="EXP07", experiment_mode="smoke",
                      datasets=args.datasets, explicit_run_directory=str(run_output),
                      wandb_requested_mode=args.wandb)
        manifest_path = run_output / "execution_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            record.update(scientific_status=manifest.get("status"),
                          scientific_status_counts=manifest.get("status_counts"),
                          official_repository_unchanged=manifest.get("official_repository_unchanged"),
                          manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
        record["source_notebook_unchanged"] = (
            hashlib.sha256((ROOT / NOTEBOOK).read_bytes()).hexdigest()
            == structure["notebook_sha256"])
    (destination / "validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return 1 if any(record["exit_code"] or not record["source_notebook_unchanged"]
                    or record.get("scientific_status") != "completed" for record in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
