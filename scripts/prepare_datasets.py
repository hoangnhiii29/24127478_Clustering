"""Verify cached official TANGO data before fetching missing data assets.

Run from the repository: ``python -m scripts.prepare_datasets``. Files are
validated against the repository's SHA256 registry and pinned Git blob hashes.
Valid caches and provenance files are not rewritten. Existing differing files
are preserved and cause an error; successful downloads are resumable.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import quote
import urllib.request

from src.portable_paths import artifact_path, relative_posix


ROOT = Path(__file__).resolve().parents[1]
REVISION = "8ce4d380293b29853f4e4cbb13679e8e1f6722aa"
API = f"https://api.github.com/repos/SWJTU-ML/TANGO_code/git/trees/{REVISION}?recursive=1"


def fetch(url):
    """Read a public URL without credentials, with a finite timeout."""
    req = urllib.request.Request(url, headers={"User-Agent": "TANGO-independent-reproduction-data-only"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.read()


def blob_hash(payload):
    """Compute the exact Git blob SHA1 to compare with repository metadata."""
    return hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()


def _fetch_missing(url, resource):
    try:
        return fetch(url)
    except OSError as error:
        raise RuntimeError(
            f"Missing {resource}; network unavailable or download failed: {url}. "
            "Restore the exact verified cache or retry when connected. Existing files were preserved."
        ) from error


def _write_json(path, value):
    """Publish completed provenance atomically, preserving it on failures."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure_datasets(root=ROOT, *, datasets=None):
    """Validate selected caches without network; download only missing resources.

    The checked-in SHA256 registry independently binds payloads, so modifying
    cached files and their local receipts together cannot bless different data.
    Missing receipts can be rebuilt from verified bytes and pinned metadata.
    Present but invalid data/provenance is never replaced or silently repaired.
    """
    root = Path(root).resolve()
    dest = root / "data/official"
    with (root / "references/dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        registry = {}
        for row in csv.DictReader(stream):
            relative = relative_posix(row["file_path"]).removeprefix("data/official/")
            if row["version"] != REVISION or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
                raise ValueError("Invalid pinned dataset registry; restore the source checkout")
            if row["dataset"] in registry or relative in {r["relative"] for r in registry.values()}:
                raise ValueError("Duplicate dataset registry identity")
            expected_url = f"https://raw.githubusercontent.com/SWJTU-ML/TANGO_code/{REVISION}/" + quote("Datasets/" + relative)
            if row["download_url"] != expected_url:
                raise ValueError(f"Dataset registry source URL mismatch: {relative}")
            registry[row["dataset"]] = {**row, "relative": relative}
    selected = sorted(registry if datasets is None else set(datasets))
    if set(selected) - registry.keys():
        raise ValueError(f"Unknown required datasets: {sorted(set(selected) - registry.keys())}")
    if not selected:
        return []

    tree_path = dest / "source_tree.json"
    if tree_path.is_file():
        tree = json.loads(tree_path.read_text(encoding="utf-8"))
    else:
        response = json.loads(_fetch_missing(API, "pinned dataset source provenance (source_tree.json)"))
        if response.get("truncated"):
            raise ValueError("Incomplete pinned dataset source tree")
        tree = {"revision": REVISION, "api": API, "assets": [entry for entry in response["tree"]
                if entry["type"] == "blob" and entry["path"].startswith("Datasets/")]}
    if tree.get("revision") != REVISION or tree.get("api") != API:
        raise ValueError("Cached dataset source identity mismatch; existing provenance preserved")
    entries = {}
    for entry in tree["assets"]:
        if (entry.get("type") != "blob" or not entry["path"].startswith("Datasets/")
                or not re.fullmatch(r"[0-9a-f]{40}", entry.get("sha", ""))
                or not isinstance(entry.get("size"), int) or entry["size"] < 0):
            raise ValueError("Invalid cached dataset source provenance")
        relative = relative_posix(entry["path"].removeprefix("Datasets/"))
        if relative in entries:
            raise ValueError("Duplicate dataset source provenance")
        entries[relative] = entry

    manifest_path = dest / "download_manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    records = {record["path"]: record for record in original}
    if len(records) != len(original):
        raise ValueError("Duplicate dataset download provenance")
    missing, verified = [], []

    def verify(name, payload):
        row = registry[name]
        relative = row["relative"]
        entry = entries[relative]
        if (hashlib.sha256(payload).hexdigest() != row["sha256"]
                or len(payload) != entry["size"] or blob_hash(payload) != entry["sha"]):
            raise ValueError(f"Dataset checksum mismatch: {relative}; existing file preserved")
        return {"path": relative, "url": row["download_url"], "revision": REVISION,
                "git_blob_sha1": entry["sha"], "sha256": row["sha256"], "bytes": len(payload)}

    # Verify every present selected asset and receipt before any download/write.
    for name in selected:
        row = registry[name]
        relative = row["relative"]
        if relative not in entries:
            raise ValueError(f"Missing pinned source entry for {relative}; existing provenance preserved")
        record = records.get(relative)
        expected = {"path": relative, "url": row["download_url"], "revision": REVISION,
                    "git_blob_sha1": entries[relative]["sha"], "sha256": row["sha256"],
                    "bytes": entries[relative]["size"]}
        if record is not None and any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Cached download provenance mismatch: {relative}; existing provenance preserved")
        path = artifact_path(dest, relative)
        if path.exists():
            checked = verify(name, path.read_bytes())
            verified.append(record if record is not None else {
                **checked, "verified_at_utc": datetime.now(timezone.utc).isoformat()})
        else:
            missing.append(name)

    def download(name):
        row = registry[name]
        payload = _fetch_missing(row["download_url"], f"dataset {row['relative']}")
        record = verify(name, payload)
        path = artifact_path(dest, row["relative"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
        return {**record, "verified_at_utc": datetime.now(timezone.utc).isoformat()}

    if missing:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in as_completed([pool.submit(download, name) for name in missing]):
                verified.append(future.result())
    for record in verified:
        records[record["path"]] = record
    result = sorted(records.values(), key=lambda record: record["path"])
    dest.mkdir(parents=True, exist_ok=True)
    if not tree_path.exists():
        _write_json(tree_path, tree)
    if not manifest_path.exists() or result != sorted(original, key=lambda record: record["path"]):
        _write_json(manifest_path, result)
    print(f"Verified {len(verified)} data assets; downloaded {len(missing)} missing assets.", flush=True)
    return verified


def main():
    """Prepare the author-provided datasets requested on the command line.

    If the process arguments omit a dataset list, prepare all registered assets.
    The entry point returns None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", help="Prepare only these registered dataset names")
    args = parser.parse_args()
    ensure_datasets(datasets=args.datasets)


if __name__ == "__main__":
    main()
