"""Clean-execute the two EXP05 Jupyter notebooks in fresh project kernels.

Default execution reviews frozen Core artifacts. Use --run-dir for another
recorded run or an absent directory to exercise truthful missing-artifact output.
--execute-smoke also exercises the optional reproducible W&B offline runner.
This script never publishes a notebook or syncs W&B.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from scripts.notebook_common import validate_notebooks


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["05a_dependency_weighting.ipynb", "05b_density_weighting.ipynb"]


def validate(output, *, run_dir=None, notebook=None, execute_smoke=False):
    """Save executed notebooks, HTML, logs, hashes and actual execution status."""
    destination = ROOT / output
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    # Review must not inherit an accidental execution request.
    environment.pop("TANGO_EXP05_EXECUTE_SMOKE", None)
    if run_dir is not None:
        environment["TANGO_EXP05_OUTPUT"] = str(run_dir)
    if execute_smoke:
        environment["TANGO_EXP05_EXECUTE_SMOKE"] = "1"
    selected = [notebook] if notebook else NOTEBOOKS
    if any(filename not in NOTEBOOKS for filename in selected):
        raise ValueError("Select one of the EXP05 .ipynb notebooks")
    paths = [ROOT / "notebooks" / filename for filename in selected]
    return validate_notebooks(paths, destination, environment=environment,
                              timeout=900 if execute_smoke else 240)


def main():
    """Validate notebooks and return failure if an actual execution fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/exp05_custom_ablation/jupyter_notebook_validation")
    parser.add_argument("--run-dir", help="Artifact root or an intentionally absent path")
    parser.add_argument("--notebook", choices=NOTEBOOKS)
    parser.add_argument("--execute-smoke", action="store_true")
    arguments = parser.parse_args()
    records = validate(arguments.output, run_dir=arguments.run_dir,
                       notebook=arguments.notebook, execute_smoke=arguments.execute_smoke)
    return 0 if all(record["exit_code"] == 0 for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
