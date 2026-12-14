"""Package strictly approved historical runs for read-only Colab review.

Archives contain exact historical artifact bytes and a minimal, verified producer
source tree, under project-relative paths. They contain no current checkout,
virtualenv, credentials, W&B binaries or caches. Every archive is extracted with
the production safe extractor and independently reviewed again without fitting.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile

import psutil

from scripts.fetch_artifact_bundle import extract_verified
from src.portable_paths import artifact_path, relative_posix
from src.provenance import discover_historical_source, review_run, verify_source

ROOT = Path(__file__).resolve().parents[1]
SCOPES = {
    "exp01_full": "results/reproduction/exp01_full",
    "exp02_reported": "results/reproduction/exp02_reported",
    "exp02_grid": "results/reproduction/exp02_grid",
    "exp03_full": "results/reproduction/exp03_full",
    "exp04_full": "results/reproduction/exp04_full",
    "exp05_core": "results/exp05_custom_ablation/core",
    "exp05_extended": "results/exp05_custom_ablation/extended",
    "exp06_full": "results/exp06/full",
}
EXCLUDED_PARTS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".cache",
                  "wandb", "tracking_cache", "matplotlib_cache", ".ipynb_checkpoints"}
EXCLUDED_NAMES = {".env", ".run.lock", "credentials.json", "service-account.json"}


def checksum(path):
    """Return a streaming byte hash without parsing or modifying the source file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def regular_files(base):
    """List confined regular files without following links or Windows junctions."""
    base = Path(base).resolve()
    files = []
    for folder, dirs, names in os.walk(base, followlinks=False):
        for name in list(dirs):
            path = Path(folder) / name
            if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError(f"Bundle scope contains a link/junction: {path}")
        for name in names:
            path = Path(folder) / name
            if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError(f"Bundle scope contains a nonregular file: {path}")
            artifact_path(base, path.relative_to(base).as_posix())
            files.append(path)
    return sorted(files)


def collect_run_files(run, manifest):
    """Select review artifacts, refusing to silently omit an inventoried file."""
    run = Path(run).resolve()
    all_files = regular_files(run)
    selected, excluded = [], []
    anchored = {relative_posix(name) for name in manifest.get("artifact_hashes", {})}
    for path in all_files:
        relative = path.relative_to(run)
        skip = bool(EXCLUDED_PARTS.intersection(relative.parts)) or path.name in EXCLUDED_NAMES or path.suffix in {".pyc", ".pyo"}
        if skip:
            if relative.as_posix() in anchored:
                raise ValueError(f"Policy-excluded file is required by trusted manifest: {relative}")
            excluded.append(relative.as_posix())
        else:
            selected.append(path)
    actual = {p.relative_to(run).as_posix() for p in selected}
    if not anchored.issubset(actual):
        raise ValueError("Not all manifest-inventoried artifacts are selected")
    return selected, excluded, all_files


def collect_source_files(source, implementation):
    """Copy exact producer inventory and its recorded support files, not outputs.

    Frozen producer roots also contain data/output pointers or old run trees.
    Only the legacy fingerprint scope and files explicitly named in source
    preparation/snapshot metadata are included. Producer code is never imported.
    """
    source = Path(source).resolve()
    verify_source(implementation, source)
    expected = dict(implementation["sources"])
    metadata_names = []
    for name in ("preparation.json", "snapshot_manifest.json"):
        path = source / name
        if not path.is_file():
            continue
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata_names.append(name)
        for key in ("files_sha256", "reference_files_sha256", "support_files_sha256"):
            for relative, sha in metadata.get(key, {}).items():
                if relative in expected and expected[relative] != sha:
                    raise ValueError("Source support metadata conflicts with producer identity")
                expected[relative] = sha
        if metadata.get("excluded_artifact_source_sha256"):
            expected["src/experiment_artifacts.py"] = metadata["excluded_artifact_source_sha256"]
    files = []
    for relative, sha in sorted(expected.items()):
        path = artifact_path(source, relative)
        if checksum(path) != sha:
            raise ValueError(f"Producer support/source bytes differ: {relative}")
        files.append(path)
    files.extend(source / name for name in metadata_names)
    return sorted(set(files))


def snapshot(paths):
    """Hash unique existing files concurrently, retaining exact original bytes."""
    paths = sorted(set(Path(p) for p in paths))
    with ThreadPoolExecutor(max_workers=8) as workers:
        hashes = list(workers.map(checksum, paths))
    return dict(zip(paths, hashes))


def write_archive(files, destination, expected_hashes):
    """Write a deterministic TAR.GZ from an archive-name → original-file map.

    Refuse existing archives, unsafe names and any source changed since its
    baseline hash. Archive metadata uses constant ownership/mode/mtime so file
    timestamps and input ordering cannot change the bundle checksum.
    """
    destination = Path(destination)
    normalized = {relative_posix(name): Path(path) for name, path in files.items()}
    if len(normalized) != len(files):
        raise ValueError("Duplicate normalized archive path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=1, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for name, path in sorted(normalized.items()):
                    payload = path.read_bytes()
                    if hashlib.sha256(payload).hexdigest() != expected_hashes[path]:
                        raise ValueError(f"Original changed while packaging: {path}")
                    info = tarfile.TarInfo(name)
                    info.size, info.mtime, info.mode = len(payload), 0, 0o644
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    archive.addfile(info, io.BytesIO(payload))
    return checksum(destination)


def assert_no_writers(runs):
    """Check scientific command lines and writer locks without deleting anything."""
    inaccessible, writers, locks = [], [], []
    for process in psutil.process_iter(["pid", "name"]):
        if "python" not in (process.info["name"] or "").lower():
            continue
        try:
            command = process.cmdline()
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            inaccessible.append(process.pid)
            continue
        if any("experiments.exp0" in arg or "reproduction_continuation" in arg or "run_exp05_windows" in arg for arg in command):
            writers.append({"pid": process.pid, "command": command})
    for run in runs:
        path = Path(run) / ".run.lock"
        if path.exists():
            locks.append(str(path))
    if inaccessible or writers or locks:
        raise RuntimeError(f"Cannot package with unresolved writer state: inaccessible={inaccessible}, writers={writers}, locks={locks}")
    return {"no_active_scientific_writers": True, "inaccessible_python_processes": inaccessible,
            "scientific_writers": writers, "run_locks": locks,
            "observed_utc": datetime.now(timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="New ignored archive/roundtrip directory; existing paths refused")
    parser.add_argument("--metadata-output", default="reports/release_preparation")
    args = parser.parse_args()
    output = (ROOT / (args.output or ("results/release_preparation/" + datetime.now(timezone.utc).strftime("release_%Y%m%dT%H%M%S%fZ")))).resolve()
    metadata_output = (ROOT / args.metadata_output).resolve()
    if not output.is_relative_to(ROOT / "results/release_preparation"):
        raise ValueError("Bundle output must stay inside ignored results/release_preparation")
    if output.exists():
        raise ValueError("Use a new output directory; existing bundles are never overwritten")
    index_path = metadata_output / "ARTIFACT_BUNDLE_INDEX.json"
    if index_path.exists():
        raise ValueError("Release index exists; use a new metadata directory rather than replace evidence")
    output.mkdir(parents=True)
    metadata_output.mkdir(parents=True, exist_ok=True)
    writer_before = assert_no_writers([ROOT / p for p in SCOPES.values()])
    registry_sha = checksum(ROOT / "references/historical_runs.json")
    plans, protected_files = [], []
    for bundle_id, relative in SCOPES.items():
        run = ROOT / relative
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        source = discover_historical_source(ROOT, manifest["implementation"])
        if source is None:
            raise ValueError(f"No exact producer source for {bundle_id}")
        validation = review_run(run, source, ROOT)
        if not validation["valid"]:
            raise ValueError(f"Strict historical review failed: {bundle_id}")
        selected, excluded, all_files = collect_run_files(run, manifest)
        source_files = collect_source_files(source, manifest["implementation"])
        members = {p.relative_to(ROOT).as_posix(): p for p in selected + source_files}
        protected_files.extend(all_files + source_files)
        plans.append({"bundle_id": bundle_id, "run": run, "source": source,
                      "manifest": manifest, "strict_validation": validation, "members": members,
                      "excluded": excluded, "source_files": source_files, "selected_run_files": selected})
        print(f"Strict review passed: {bundle_id} ({validation['checked_configurations']} records)", flush=True)
    before = snapshot(protected_files)
    save(metadata_output / "bundle_preservation_before.json", {p.relative_to(ROOT).as_posix(): sha for p, sha in before.items()})
    bundles = []
    for plan in plans:
        bundle_id, run, source = plan["bundle_id"], plan["run"], plan["source"]
        filename = f"tango_{bundle_id}.tar.gz"
        archive = output / filename
        sha = write_archive(plan["members"], archive, before)
        file_inventory = [{"path": name, "bytes": path.stat().st_size, "sha256": before[path]}
                          for name, path in sorted(plan["members"].items())]
        inventory_path = metadata_output / "bundle_inventories" / f"{bundle_id}.json"
        save(inventory_path, {"schema": "TANGO-bundle-inventory-1", "bundle_id": bundle_id,
             "archive_sha256": sha, "files": file_inventory,
             "trust_statement": "Retrospective packaging inventory; original scientific trust comes from the approved registry/manifest/producer chain."})
        destination = output / "roundtrip_validation" / bundle_id
        extracted = extract_verified(archive, sha, destination)
        extracted_files = [p for p in regular_files(extracted)]
        extracted_hashes = snapshot(extracted_files)
        expected = {row["path"]: row["sha256"] for row in file_inventory}
        actual = {p.relative_to(extracted).as_posix(): value for p, value in extracted_hashes.items()}
        if actual != expected:
            raise ValueError(f"Archive roundtrip bytes differ: {bundle_id}")
        run_relative = run.relative_to(ROOT).as_posix()
        source_relative = source.relative_to(ROOT).as_posix()
        validation = review_run(extracted / run_relative, extracted / source_relative, ROOT)
        manifest = plan["manifest"]
        if manifest.get("experiment") == "EXP06":
            datasets = sorted(manifest["datasets"])
        else:
            datasets = sorted({json.loads(path.read_text(encoding="utf-8")).get("dataset", "generated synthetic")
                               for path in (run / "configurations").glob("*.json")})
        entry = {"bundle_id": bundle_id, "filename": filename,
            "local_archive_path": archive.relative_to(ROOT).as_posix(), "sha256": sha,
            "bytes": archive.stat().st_size, "download_url": None,
            "run_root_relative": run_relative, "source_root_relative": source_relative,
            "manifest_sha256": before[run / "manifest.json"],
            "producer_fingerprint": manifest["implementation"]["sha256"],
            "file_count": len(file_inventory), "run_file_count": len(plan["selected_run_files"]),
            "source_and_support_file_count": len(plan["source_files"]),
            "uncompressed_bytes": sum(row["bytes"] for row in file_inventory),
            "inventory_path": inventory_path.relative_to(ROOT).as_posix(),
            "inventory_sha256": checksum(inventory_path), "strict_validation": plan["strict_validation"],
            "archive_roundtrip_validation": {"safe_extraction": True, "all_member_hashes_match": True,
                "strict_historical_review": validation, "dataset_repository": "Current checkout data/official prepared separately where required; no producer imports."},
            "dataset_preparation_required": bundle_id.startswith(("exp01", "exp02", "exp03", "exp04")),
            "dataset_names": datasets, "unbundled_original_files": plan["excluded"],
            "unbundled_policy": "Unanchored W&B binary/log/cache directories stay untouched locally; small tracking status receipts retained. No credentials, virtualenv or unrelated repository files included."}
        bundles.append(entry)
        save(metadata_output / "bundle_build_progress.json", {"output": output.relative_to(ROOT).as_posix(), "completed": bundles})
        print(f"Built and strict-reviewed extracted bundle: {bundle_id}, {entry['bytes']} bytes, {sha}", flush=True)
    after = snapshot(protected_files)
    changed = [p.relative_to(ROOT).as_posix() for p in before if before[p] != after[p]]
    for plan in plans:
        _, excluded, all_files = collect_run_files(plan["run"], plan["manifest"])
        expected_set = {p for p in before if p.is_relative_to(plan["run"])}
        if set(all_files) != expected_set or excluded != plan["excluded"]:
            raise ValueError("Original run file inventory changed during packaging")
    writer_after = assert_no_writers([ROOT / p for p in SCOPES.values()])
    if changed or checksum(ROOT / "references/historical_runs.json") != registry_sha:
        raise ValueError(f"Original artifacts or registry changed during packaging: {changed}")
    preservation = {"protected_original_files": len(before), "changed": changed, "missing": [],
                    "preserved": not changed, "includes_unbundled_wandb_and_tracking_caches": True,
                    "source_scope": "Exact producer inventory and explicitly recorded source preparation/support files only; no traversal of linked data/results trees."}
    save(metadata_output / "bundle_preservation.json", preservation)
    index = {"schema": "TANGO-artifact-release-index-1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "prepared_local_date": "2026-12-15", "prepared_timezone": "Asia/Saigon", "bundle_format": "deterministic tar.gz; gzip mtime=0; original payload bytes preserved",
        "official_registry_sha256": registry_sha, "bundles": bundles,
        "bundle_count": len(bundles), "total_archive_bytes": sum(row["bytes"] for row in bundles),
        "uploaded": False, "published_urls_verified": False, "hosted_colab_verified": False,
        "extraction_policy": "Extract each archive into a distinct new root with scripts.fetch_artifact_bundle; set notebook run/source overrides from the indexed relative paths. Do not overwrite a checkout or existing run.",
        "index_trust": "Publish this index/its commit SHA independently of bundle hosting. New bundle/inventory checksums describe packaging, not producer-time execution evidence.",
        "preservation": preservation, "writer_check_before": writer_before, "writer_check_after": writer_after,
        "scientific_fits_executed": 0}
    save(index_path, index)
    print(json.dumps({"bundles": len(bundles), "total_archive_bytes": index["total_archive_bytes"], "preserved": preservation["preserved"],
                      "index": str(index_path.relative_to(ROOT))}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
