"""Record a reviewable independent implementation before reference verification."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile


def record_independent_state():
    """Archive task code/documents and their SHA256 fingerprints.

    Returns
    -------
    dict
        Manifest including archive hash and source fingerprints. No Git history
        is changed and no reference implementation is fetched or inspected.
    """
    root = Path(__file__).resolve().parents[1]
    output = root / "results" / "validation"
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for directory in ("src", "tests", "scripts", "docs", "notebooks"):
        files.extend(path for path in (root / directory).rglob("*")
                     if path.is_file() and path.suffix in (".py", ".md", ".ipynb"))
    files.extend(root / name for name in ("README.md", "requirements.txt", ".gitignore"))
    files = sorted(set(files))
    archive_path = output / "independent_implementation.zip"
    fingerprints = {}
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(root).as_posix()
            fingerprints[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            archive.write(path, arcname=relative)
    evidence_names = ["pytest_results.xml", "synthetic_validation.json",
                      "wdbc_validation.json", "notebook_validation.json"]
    evidence_hashes = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in evidence_names if (output / name).exists()
    }
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Independent implementation complete; reference verification not performed",
        "design_sources": ["paper/TANGO.pdf", "clustering-paper.md", "user task attachment"],
        "official_or_third_party_tango_source_read": False,
        "official_implementation_imported_or_executed": False,
        "preexisting_user_change_preserved": "requirements.txt",
        "git_commit_or_push_performed": False,
        "archive": archive_path.relative_to(root).as_posix(),
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "files_sha256": fingerprints,
        "validation_evidence_sha256": evidence_hashes,
        "paper_sha256": hashlib.sha256((root / "paper" / "TANGO.pdf").read_bytes()).hexdigest(),
        "note": "Self-recorded provenance and byte fingerprints, not external authorship certification",
    }
    manifest_path = output / "independent_implementation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Archived {len(files)} files: {archive_path}")
    print(f"Manifest: {manifest_path}")
    return manifest


if __name__ == "__main__":
    record_independent_state()
