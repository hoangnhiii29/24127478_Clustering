"""Re-evaluate persisted predictions against unchanged dataset labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.datasets import load_dataset
from src.experiment_store import ROOT, digest_file, save_json, utc_now, validate_run
from src.metrics import evaluate_clustering


def validate_predictions(output):
    """Verify provenance and every completed row's metrics from its saved labels.

    This is an artifact consistency check; it does not establish equivalence to
    the paper or replace independent tests of the metric definitions.
    """
    output = Path(output)
    if not output.is_absolute():
        output = ROOT / output
    result = {"output":str(output.relative_to(ROOT)), "timestamp_utc":utc_now(),
              "provenance":validate_run(output), "checked_completed_predictions":0,
              "metric_max_absolute_errors":{"ARI":0., "NMI":0., "ACC":0.},
              "errors":[]}
    if not result["provenance"]["valid"]:
        result["valid"] = False
        return result
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result["manifest_sha256"] = digest_file(manifest_path)
    labels = {}
    for config_id in manifest["active_configuration_ids"]:
        record = json.loads((output/"configurations"/(config_id+".json")).read_text(encoding="utf-8"))
        if record["status"] != "completed":
            continue
        dataset = record["dataset"]
        if dataset not in labels:
            _, labels[dataset], _ = load_dataset(dataset)
        path = Path(record["labels_path"])
        if not path.is_absolute():
            path = output / path
        predictions = np.load(path, allow_pickle=False)
        try:
            observed = evaluate_clustering(labels[dataset], predictions)
            for metric, value in observed.items():
                difference = abs(value-record[metric])
                result["metric_max_absolute_errors"][metric] = max(
                    result["metric_max_absolute_errors"][metric], difference)
                if difference > 1e-12:
                    result["errors"].append(f"{config_id}: stored {metric} differs by {difference}")
            if len(np.unique(predictions)) != record["n_predicted_clusters"]:
                result["errors"].append(f"{config_id}: predicted cluster count differs")
        except (ValueError, KeyError, TypeError) as error:
            result["errors"].append(f"{config_id}: {type(error).__name__}: {error}")
        result["checked_completed_predictions"] += 1
    result["valid"] = not result["errors"]
    return result


def main(argv=None):
    """Validate specified run directories and write isolated evidence files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--evidence", type=Path, default=ROOT/"results"/"reproduction_output_validation")
    args = parser.parse_args(argv)
    valid = True
    for output in args.outputs:
        result = validate_predictions(output)
        save_json(args.evidence/(output.name+".json"),result)
        valid &= result["valid"]
        print(json.dumps(result),flush=True)
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
