"""Capture completed checkpoints from an active run without modifying its files."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

from src.experiment_artifacts import generate_artifacts
from src.experiment_store import (ROOT, digest_file, implementation_version,
                                  save_json, utc_now, valid_record, validate_run)


def _location(path):
    """Use a portable repository-relative path where possible."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _copy_completed(record, source, output):
    """Copy and independently rehash all completed outputs before accepting them."""
    if not valid_record(record, source):
        return False
    copied = {}
    translated = {}
    for name, expected in record["output_hashes"].items():
        path = Path(name)
        path = path.resolve() if path.is_absolute() else (source/path).resolve()
        relative = (path.relative_to(source) if path.is_relative_to(source)
                    else Path("captured_outputs")/record["config_id"]/path.name)
        destination = output/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        if digest_file(destination) != expected:
            return False
        copied[str(relative)] = expected
        translated[path] = str(relative)
    for field in ("labels_path", "diagnostics_path"):
        if field in record:
            original = Path(record[field])
            original = original.resolve() if original.is_absolute() else (source/original).resolve()
            if original not in translated:
                return False
            record[field] = translated[original]
    record["output_hashes"] = copied
    return True


def capture_snapshot(source, output):
    """Create a self-contained, validated partial artifact snapshot.

    The source manifest is read once, then its atomic configuration JSON files
    are observed individually. This is an interval capture, not a transactional
    snapshot of all records at a single instant. No source lock is acquired and
    no source file is written. No fitting or metric generation occurs here.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("Snapshot output must be outside the read-only source directory")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Snapshot output must be new or empty; existing files are preserved")
    started = utc_now()
    manifest_payload = (source/"manifest.json").read_bytes()
    original = json.loads(manifest_payload)
    if original["implementation"]["sha256"] != implementation_version()["sha256"]:
        raise ValueError("Source computation fingerprint differs from current code; snapshot refused")
    active_ids = original["active_configuration_ids"]
    output.mkdir(parents=True, exist_ok=True)
    records, warnings = [], []
    for config_id in active_ids:
        path = source/"configurations"/(config_id+".json")
        payload = path.read_bytes()
        record = json.loads(payload)
        if record.get("config_id") != config_id:
            raise ValueError(f"Configuration identity mismatch: {config_id}")
        record["snapshot_observed_timestamp"] = utc_now()
        record["snapshot_source_record_sha256"] = hashlib.sha256(payload).hexdigest()
        if record["status"] == "completed":
            try:
                accepted = _copy_completed(record, source, output)
            except OSError as error:
                accepted = False
                warnings.append(f"{config_id}: output copy failed: {error}")
            if not accepted:
                record.update(status="pending", snapshot_source_status="completed",
                    snapshot_issue="Completed output failed integrity/copy verification; no completed snapshot result accepted")
                warnings.append(f"{config_id}: completed output was not accepted")
        save_json(output/"configurations"/(config_id+".json"), record)
        records.append(record)
    observed_end = utc_now()
    for name in ("protocol.json", "environment.json"):
        path = source/name
        if path.is_file():
            (output/name).write_bytes(path.read_bytes())
    fields = sorted(set().union(*(record.keys() for record in records)))
    with (output/"results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key:json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in record.items()})
    counts = dict(Counter(record["status"] for record in records))
    mode = original["execution_mode"]
    status = ("SMOKE_TEST_ONLY" if mode == "smoke" else "PARTIAL_REPRODUCTION"
              if counts.get("completed") else "NOT_COMPLETED")
    manifest = {**original,
        "snapshot_of":_location(source), "snapshot_time":started,
        "snapshot_capture_interval":{"started":started, "records_observed_until":observed_end},
        "snapshot_source_manifest_sha256":hashlib.sha256(manifest_payload).hexdigest(),
        "snapshot_note":"Read-only interval capture of atomic checkpoints; source may keep running. No new fits or fabricated completions.",
        "new_algorithm_fits":0, "snapshot_warnings":warnings,
        "output_path":_location(output), "status_counts":counts,
        "completed_configuration_count":counts.get("completed", 0),
        "failed_configuration_count":counts.get("failed", 0),
        "invalid_configuration_count":counts.get("invalid", 0),
        "pending_configuration_count":counts.get("pending", 0),
        "running_configuration_count":counts.get("running", 0),
        "unavailable_configuration_record_count":counts.get("unavailable", 0),
        "missing_configuration_count":sum(counts.get(key, 0) for key in ("pending", "running", "unavailable")),
        "enumerated_configuration_record_count":len(records),
        "completed_datasets":sorted({r["dataset"] for r in records if r["status"] == "completed"}),
        "reproduction_status":status,
        "end_timestamp":observed_end, "artifact_hashes":{},
    }
    save_json(output/"manifest.json", manifest)
    (output/"snapshot_notes.md").write_text(
        f"# Read-only checkpoint snapshot\n\nSource: `{_location(source)}`.\n\n"
        f"Records observed from {started} through {observed_end}. The source can continue changing; "
        "these records were not all observed at one instant. Completed predictions were copied only "
        "after checksum validation and rehashed after copying. Other statuses remain as observed. "
        "This directory contains zero new algorithm fits and is not a full reproduction.\n",
        encoding="utf-8")
    generate_artifacts(original["experiment"], output, records)
    manifest["snapshot_artifacts_completed_timestamp"] = utc_now()
    manifest["artifact_hashes"] = {str(path.relative_to(output)):digest_file(path)
        for path in output.rglob("*") if path.is_file() and path.name != "manifest.json"}
    save_json(output/"manifest.json", manifest)
    validation = validate_run(output)
    if not validation["valid"]:
        raise ValueError(f"Snapshot validation failed: {validation['errors']}")
    return {"output":_location(output), "snapshot_of":_location(source),
            "status_counts":counts, "new_algorithm_fits":0, "validation":validation}


def main(argv=None):
    """Capture one active experiment into a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(capture_snapshot(args.source, args.output)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
