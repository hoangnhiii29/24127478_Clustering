"""Check EXP06 structure and optionally execute it with a fresh local kernel."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import nbformat

from scripts.notebook_common import ROOT, validate_notebooks


NOTEBOOK = Path("notebooks/06_new_dataset_evaluation.ipynb")


def validate_structure():
    """Validate schema, Python syntax, and the 27 explained experimental steps."""
    path = ROOT / NOTEBOOK
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    sections = []
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(path), "exec")
        elif cell.cell_type == "markdown":
            sections.extend(int(value) for value in re.findall(r"^## (\d+)\.", cell.source, re.MULTILINE))
    if sections != list(range(1, 28)):
        raise ValueError(f"EXP06 sections must explain steps 1..27; found {sections}")
    return {"notebook": NOTEBOOK.as_posix(), "sections": len(sections),
            "code_cells": sum(cell.cell_type == "code" for cell in notebook.cells),
            "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "structure_valid": True, "hosted_colab_verified": False}


def main():
    """Write honest local validation evidence, with execution output kept separate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "load_results"), default="smoke")
    parser.add_argument("--output", default="results/exp06/notebook_smoke")
    parser.add_argument("--cache-dir", default="data/exp06")
    parser.add_argument("--datasets", nargs="+", default=["wine", "optdigits"])
    parser.add_argument("--wandb", choices=("offline", "online", "disabled"), default="offline")
    parser.add_argument("--destination", default="results/exp06/notebook_validation")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    report = validate_structure()
    destination = (ROOT / args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "structure_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.structure_only:
        return
    environment = dict(os.environ)
    environment.update({"TANGO_EXP06_MODE": args.mode,
                        "TANGO_EXP06_OUTPUT_DIR": str((ROOT / args.output).resolve()),
                        "TANGO_EXP06_CACHE_DIR": str((ROOT / args.cache_dir).resolve()),
                        "TANGO_EXP06_DATASETS": ",".join(args.datasets),
                        "TANGO_EXP06_WANDB_MODE": args.wandb,
                        "TANGO_EXP06_USE_DRIVE": "0",
                        "TANGO_EXP06_SOURCE_REF": "",
                        "TANGO_EXP06_REPO_URL": ""})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    records = validate_notebooks([NOTEBOOK], destination, environment=environment, timeout=args.timeout)
    for record in records:
        record["explicit_run_directory"] = environment["TANGO_EXP06_OUTPUT_DIR"]
        record["experiment_mode"] = args.mode
        record["wandb_requested_mode"] = args.wandb
    (destination / "validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if any(record["exit_code"] for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
