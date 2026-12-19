"""Materialize verified producer files from local official Git history, no ZIP/network."""
import argparse
import json
from pathlib import Path
import subprocess

from src.provenance import ROOT, file_digest, verify_source
from src.portable_paths import artifact_path


def prepare(output):
    """Restore the trusted producer source for the run directory ``output``.

    Read each recorded source file from the manifest's independently anchored
    local Git revision and verify it before writing. Return the path of the
    verified producer snapshot.
    """
    manifest_path = Path(output).resolve() / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    registry = json.loads((ROOT / "references/historical_runs.json").read_text(encoding="utf-8"))
    anchor = registry["runs"].get(file_digest(manifest_path))
    if not anchor or not anchor.get("source_revision"):
        raise ValueError("No trusted historical manifest/Git revision; preparation refused")
    implementation = manifest["implementation"]
    target = ROOT / "results/historical_sources" / implementation["sha256"]
    for relative, expected in implementation["sources"].items():
        payload = subprocess.check_output(["git", "show", anchor["source_revision"] + ":" + relative], cwd=ROOT)
        import hashlib
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Git source differs: {relative}")
        path = artifact_path(target, relative)
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Existing source snapshot differs; preserved: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(payload)
    verify_source(implementation, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run", required=True)
    print(prepare(parser.parse_args().run))
