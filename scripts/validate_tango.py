"""Run four fixed synthetic sanity checks; preserve warnings and failures."""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validation_common import (  # noqa: E402
    environment_metadata, make_validation_dataset, run_validation, save_json,
)


def main():
    """Save real synthetic results as CSV plus detailed JSON; return exit status."""
    results = []
    for name, k in [("blobs", 20), ("moons", 15), ("circles", 20), ("uneven_density", 20)]:
        X, y, count = make_validation_dataset(name, n_samples=300, random_state=42, noise=.05)
        row = {"dataset": name, **run_validation(X, y, k=k, n_clusters=count)}
        row["dataset_configuration"] = {
            "n_samples": 300, "random_state": 42,
            "noise": .05 if name in ("moons", "circles") else None,
            "factor": .5 if name == "circles" else None,
            "cluster_std": [.25, .8, 1.3] if name == "uneven_density" else (1. if name == "blobs" else None),
            "centers": [[-4., -2.], [0., 4.], [4., -1.]] if name == "uneven_density" else None,
        }
        results.append(row)
    output = ROOT / "results" / "validation"
    save_json(output / "synthetic_validation.json", {"environment": environment_metadata(), "results": results})
    flat = [{key: value for key, value in row.items()
             if key not in ("stage_timings", "invariants", "dataset_configuration")}
            for row in results]
    frame = pd.DataFrame(flat)
    frame.to_csv(output / "synthetic_validation.csv", index=False)
    print(frame.to_string(index=False))
    return 0 if all(row["status"] == "passed" for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
