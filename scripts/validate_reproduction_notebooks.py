"""Validate and execute Jupyter EXP01?EXP04 with independent fresh kernels."""

import argparse
import json
import os

from scripts.notebook_common import ROOT, validate_notebooks

NOTEBOOKS = ["01_synthetic_datasets.ipynb", "02_real_world_benchmark.ipynb",
             "03_parameter_sensitivity.ipynb", "04_original_ablation.ipynb"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/reproduction_notebook_validation")
    parser.add_argument("--run-dir", help="Explicit artifact run or absent path to check pending")
    parser.add_argument("--notebook", choices=NOTEBOOKS)
    parser.add_argument("--execute-smoke", action="store_true")
    args = parser.parse_args()
    environment = os.environ.copy()
    environment.pop("TANGO_EXECUTE_EXPERIMENT", None)
    if args.run_dir is not None:
        environment["TANGO_RUN_DIR"] = args.run_dir
    if args.execute_smoke:
        environment["TANGO_EXECUTE_EXPERIMENT"] = "1"
        environment["TANGO_EXECUTION_MODE"] = "smoke"
    records = []
    for name in [args.notebook] if args.notebook else NOTEBOOKS:
        if args.execute_smoke:
            environment["TANGO_EXPERIMENT_OUTPUT"] = str(
                ROOT / args.output / (name.split("_")[0] + "_smoke"))
        records.extend(validate_notebooks([ROOT / "notebooks" / name],
            ROOT / args.output / name.removesuffix(".ipynb"), environment=environment,
            timeout=900 if args.execute_smoke else 240))
    destination = ROOT / args.output
    (destination / "validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return 0 if all(row["exit_code"] == 0 for row in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
