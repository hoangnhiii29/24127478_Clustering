"""Record EXP06 delivery status from verified evidence, with frozen sources."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from experiments.exp06_new_datasets import ROOT, _read, _records
from scripts.verify_exp06_outputs import verify
from src.experiment_store import digest_file, save_json, stable_digest, utc_now


def build(output, destination):
    """Verify real results and archive computation inputs without rewriting runs."""
    output, destination = Path(output).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    verification = verify(output)
    manifest = _read(output / "manifest.json")
    records = _records(output, manifest["plan"])
    source_files = dict(manifest["implementation"]["sources"])
    for name in ("requirements-colab.txt", "configs/exp06.json",
                 "src/exp06/__init__.py", "src/exp06/artifacts.py",
                 "experiments/__init__.py", "scripts/__init__.py",
                 "scripts/notebook_common.py", "scripts/build_exp06_notebook.py",
                 "scripts/validate_exp06_notebook.py", "scripts/build_exp06_delivery.py",
                 "notebooks/06_new_dataset_evaluation.ipynb"):
        source_files[name] = digest_file(ROOT / name)
    source_files["scripts/verify_exp06_outputs.py"] = digest_file(ROOT / "scripts/verify_exp06_outputs.py")
    archive = destination / "exp06_computation_source.zip"
    if archive.exists():
        # Same immutable source archive may be reused across status refreshes.
        with zipfile.ZipFile(archive) as saved:
            saved_manifest = json.loads(saved.read("snapshot_manifest.json"))
        if saved_manifest["files"] != source_files:
            raise RuntimeError("Existing delivery source snapshot differs; choose a new destination")
    else:
        for name, checksum in source_files.items():
            if digest_file(ROOT / name) != checksum:
                raise RuntimeError(f"Source changed before snapshot: {name}")
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as saved:
            for name in sorted(source_files):
                saved.write(ROOT / name, arcname=name)
            saved.writestr("snapshot_manifest.json", json.dumps({"files": source_files,
                "source_version": manifest["implementation"]["sha256"]}, indent=2))
    test_file = ROOT / "results/exp06/verification/pytest.xml"
    tests = None
    if test_file.is_file():
        suites = ET.parse(test_file).getroot()
        items = list(suites) if suites.tag == "testsuites" else [suites]
        tests = {key: sum(int(s.get(key, 0)) for s in items)
                 for key in ("tests", "failures", "errors", "skipped")}
    selections = _read(output / "selections.json")
    tracking = _read(output / "wandb_status.json") if (output / "wandb_status.json").is_file() else {}
    planned = manifest["plan"]
    counts = {state: sum(r["status"] == state for r in records.values())
              for state in ("completed", "invalid", "failed")}
    counts["pending"] = len(planned)-len(records)
    artifact_archive = destination / "exp06_full_artifacts.zip"
    with zipfile.ZipFile(artifact_archive, "w", compression=zipfile.ZIP_DEFLATED) as saved:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path.name != ".run.lock":
                saved.write(path, arcname="full/" + path.relative_to(output).as_posix())
    status = {"timestamp": utc_now(), "experiment": "EXP06", "mode": manifest["mode"],
        "output": str(output), "source_version": manifest["implementation"]["sha256"],
        "source_archive": archive.name, "source_archive_sha256": digest_file(archive),
        "artifact_archive": artifact_archive.name,
        "artifact_archive_sha256": digest_file(artifact_archive),
        "counts": counts, "search_complete": selections["complete_search"],
        "verification": verification, "tests": tests,
        "hosted_colab_execution_verified": False,
        "wandb_status": tracking.get("status", "not recorded"),
        "wandb_synced_verified": False,
        "full_experiment_complete": manifest["mode"] == "full" and
            selections["complete_search"] and counts["pending"] == 0 and counts["failed"] == 0
            and verification.get("complete_repeated_evaluation", False)}
    save_json(destination / "delivery_status.json", status)
    save_json(destination / "artifact_index.json", {
        "dataset_hashes": manifest["dataset_hashes"],
        "artifact_hashes": manifest["artifact_hashes"],
        "checkpoint_hashes": {identifier: digest_file(output / "configurations" / f"{identifier}.json")
                              for identifier in records},
        "source_version": manifest["implementation"]["sha256"]})
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/exp06/full")
    parser.add_argument("--destination", type=Path, default=ROOT / "results/exp06/delivery")
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.destination), indent=2))
