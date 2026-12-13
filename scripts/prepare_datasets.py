"""Fetch only immutable official TANGO data assets, never algorithm sources.

Run from the repository: ``python -m scripts.prepare_datasets``. Files are
validated against Git's blob hashes before installation. Existing differing
files are preserved and cause an error; successful downloads are resumable.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
import urllib.request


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


def main():
    """Download only the Datasets/ subtree and write verified provenance."""
    dest = ROOT / "data" / "official"
    dest.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(fetch(API))
    entries = [x for x in metadata["tree"] if x["type"] == "blob" and x["path"].startswith("Datasets/")]
    (dest / "source_tree.json").write_text(json.dumps({"revision": REVISION, "api": API, "assets": entries}, indent=2), encoding="utf-8")

    def download(entry):
        relative = entry["path"].removeprefix("Datasets/")
        path = dest / relative
        url = f"https://raw.githubusercontent.com/SWJTU-ML/TANGO_code/{REVISION}/" + quote(entry["path"])
        data = path.read_bytes() if path.exists() else fetch(url)
        if len(data) != entry["size"] or blob_hash(data) != entry["sha"]:
            raise ValueError(f"Asset integrity mismatch, existing file preserved: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temp = path.with_suffix(".download")
            temp.write_bytes(data)
            temp.replace(path)
        return {"path": relative, "url": url, "revision": REVISION, "git_blob_sha1": entry["sha"], "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "verified_at_utc": datetime.now(timezone.utc).isoformat()}

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download, e): e for e in entries}
        for future in as_completed(futures):
            record = future.result()
            results.append(record)
            print(f"verified {record['path']} ({record['bytes']} bytes)", flush=True)
    manifest = dest / "download_manifest.json"
    manifest.write_text(json.dumps(sorted(results, key=lambda r: r["path"]), indent=2), encoding="utf-8")
    print(f"Verified {len(results)} data assets; no algorithm source downloaded.")


if __name__ == "__main__":
    main()
