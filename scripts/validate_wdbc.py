"""WDBC k=86 sanity check against Table 2, without parameter tuning."""

from pathlib import Path
import sys

import pandas as pd
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validation_common import environment_metadata, run_validation, save_json  # noqa: E402


def main():
    """Save measured WDBC metrics and paper differences; return success status."""
    data = load_breast_cancer()
    result = {"dataset": "WDBC", **run_validation(data.data, data.target, k=86, n_clusters=2)}
    paper = {"ARI": .8501, "NMI": .7735, "ACC": .9613}
    comparison = []
    for metric, reference in paper.items():
        actual = result.get(metric)
        comparison.append({
            "metric": metric, "paper": reference, "implementation": actual,
            "absolute_difference_pp": 100 * abs(actual - reference) if actual is not None else None,
            "relative_deviation_percent": 100 * abs(actual - reference) / abs(reference) if actual is not None and reference else None,
        })
    output = ROOT / "results" / "validation"
    save_json(output / "wdbc_validation.json", {
        "environment": environment_metadata(), "result": result, "comparison": comparison,
        "dataset_source": "sklearn.datasets.load_breast_cancer (built-in WDBC)",
        "dataset_shape": list(data.data.shape), "feature_names": data.feature_names.tolist(),
        "paper_source": "paper/TANGO.pdf, Table 2, p.14; min-max in Section 5.2",
    })
    frame = pd.DataFrame(comparison)
    frame.to_csv(output / "wdbc_validation.csv", index=False)
    print(frame.to_string(index=False))
    print({key: result.get(key) for key in ["status", "n_modes", "final_clusters", "runtime_seconds", "repeat_ARI", "warnings", "error"]})
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
