"""Check scientific-cell equivalence and fresh local Run All with embedded controls.

Executed notebooks and outputs go in a new evidence directory. Source notebooks,
historical results and offline W&B records are never overwritten or published.
"""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

import nbformat

from scripts.notebook_common import ROOT, validate_notebooks


def tracking_update(source):
    """Allow only the explicit W&B wiring migration in otherwise exact cells.

    Every replacement below is limited to authentication-independent tracking
    arguments/receipts. All metric calculations, fits, grids and seeds must still
    match HEAD byte for byte. This is also idempotent after the migration.
    """
    replacements = [
        ('"--wandb", WANDB_MODE]\n', '"--wandb", WANDB_MODE]\n    _command += wandb_cli_args()\n'),
        ('"--mode", _execution_mode, "--output", str(output_directory), "--wandb", "offline"],',
         '"--mode", _execution_mode, "--output", str(output_directory),\n'
         '         "--wandb", os.environ.get("TANGO_WANDB_MODE", "offline")] + wandb_cli_args(),'),
        ('import hashlib\nimport wandb\n',
         'import hashlib\nimport wandb\nfrom src.wandb_tracking import init_wandb_run, run_mode\n'),
        ('with wandb.init(\n    project="tango-reproduction", group="DEBUG", name="algorithm-debug",\n'
         '    mode="offline", dir=str(RESULTS_DIR),',
         'with init_wandb_run(\n    project=os.environ["WANDB_PROJECT"], entity=os.environ.get("WANDB_ENTITY") or None,\n'
         '    group="DEBUG", name="algorithm-debug",\n    mode=os.environ["TANGO_WANDB_MODE"], dir=str(RESULTS_DIR),'),
        ('    debug_run_id = debug_run.id\n',
         '    debug_run_id = debug_run.id\n'
         '    debug_tracking_mode = run_mode(debug_run, os.environ["TANGO_WANDB_MODE"])\n'
         '    debug_run_url = debug_run.url if debug_tracking_mode == "online" else None\n'),
        ('assert offline_records, "W&B did not create the required offline tracking record"\n'
         'tracking_receipt = {"mode": "offline", "run_id": debug_run_id,\n'
         '                    "offline_records": offline_records, "synchronized": False,',
         'if debug_tracking_mode == "offline":\n'
         '    assert offline_records, "W&B did not create the required offline tracking record"\n'
         'tracking_receipt = {"mode": debug_tracking_mode, "run_id": debug_run_id,\n'
         '                    "offline_records": offline_records, "synchronized": debug_tracking_mode == "online",\n'
         '                    "url": debug_run_url, "public_visibility_verified": False,'),
        ('print("Offline W&B evidence:", tracking_receipt)', 'print("W&B evidence:", tracking_receipt)'),
        ('from src.wandb_tracking import init_wandb_run, run_mode\n',
         'from src.wandb_tracking import init_wandb_run, run_mode, tracking_metadata\n'),
        ('    group="DEBUG", name="algorithm-debug",\n',
         '    **tracking_metadata("DEBUG", "smoke", record={\n'
         '        "dataset": DATASET_NAME, "algorithm": "TANGO", "seed": RANDOM_STATE,\n'
         '        "parameters": CONFIG}, identity=debug_source_identity["sha256"],\n'
         '        run_label=RESULTS_DIR.name).init_kwargs(),\n'),
    ]
    for old, new in replacements:
        # Some old fragments are prefixes of the replacements.
        if new not in source:
            source = source.replace(old, new)
    return source


def _without_markdown_text(expression):
    """Ignore prose labels while retaining values interpolated into them."""
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        expression.value = ""
    elif isinstance(expression, ast.JoinedStr):
        for part in expression.values:
            if isinstance(part, ast.Constant):
                _without_markdown_text(part)
    elif isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Add):
        _without_markdown_text(expression.left)
        _without_markdown_text(expression.right)
    elif isinstance(expression, ast.IfExp):
        _without_markdown_text(expression.body)
        _without_markdown_text(expression.orelse)


def _scientific_structure(source):
    """Normalize the prose passed directly to display(Markdown(...))."""
    tree = ast.parse(source)
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        if call.func.id != "display" or len(call.args) != 1:
            continue
        markdown = call.args[0]
        if (isinstance(markdown, ast.Call) and isinstance(markdown.func, ast.Name)
                and markdown.func.id == "Markdown" and len(markdown.args) == 1):
            _without_markdown_text(markdown.args[0])
    return ast.dump(tree)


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
        official_comparison = path.name == "07_official_implementation_comparison.ipynb"
        expected_labels = ["A", "B", "D"] if official_comparison else ["A", "B", "setup", "C", "D", "E"]
        if labels != expected_labels:
            raise ValueError(f"Incorrect control order: {path}: {labels}")
        original = json.loads(subprocess.check_output(
            ["git", "show", "HEAD:" + path.relative_to(ROOT).as_posix()], cwd=ROOT, encoding="utf-8"))
        old_science = ["".join(cell["source"]) for cell in original["cells"]
                       if cell["cell_type"] == "code" and not cell.get("metadata", {}).get("tags")
                       and "WORKFLOW_MODE = check_environment(project_root)" not in "".join(cell["source"])]
        new_science = [cell.source for cell in code if not any(
            tag.startswith("tango-control-") for tag in cell.metadata.get("tags", []))]
        original_structure = list(map(_scientific_structure, old_science))
        migrated_structure = original_structure if official_comparison else [
            _scientific_structure(tracking_update(source)) for source in old_science
        ]
        actual_structure = list(map(_scientific_structure, new_science))
        if len(original_structure) != len(actual_structure) or any(
            actual not in (original, migrated)
            for original, migrated, actual in zip(original_structure, migrated_structure, actual_structure)
        ):
            raise ValueError(f"Scientific code cells changed: {path}")
        records.append({"notebook": path.name, "control_order": labels,
                        "scientific_code_cells_unchanged": old_science == new_science,
                        "scientific_logic_preserved": True,
                        "tracking_cells_updated": sum(a != b for a, b in zip(original_structure, actual_structure)),
                        "science_cells": len(new_science),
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
    print("Notebook schema, syntax, control order, and scientific logic passed", flush=True)
    if args.structure_only:
        return 0
    records = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        environment = dict(os.environ)
        for key in list(environment):
            if key.startswith("TANGO_"):
                del environment[key]
        environment.update(TANGO_PROJECT_ROOT=str(ROOT),
                           TANGO_NOTEBOOK_CONFIG=json.dumps({"OUTPUT_ROOT": str(destination / "runs"),
                                                             "WANDB_MODE": "offline"}),
                           PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(destination / "matplotlib_cache"))
        records += validate_notebooks([path], destination / path.stem, environment=environment, timeout=900)
        (destination / "validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Local evidence:", destination, flush=True)
    return int(any(record["exit_code"] for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
