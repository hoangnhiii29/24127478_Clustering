"""Download an explicitly supplied immutable bundle; verify before safe extraction.

No hosting URL is assumed, no credentials are read, and existing destinations
are refused. This tool only reads ZIP/TAR archives; it never creates bundles.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from src.portable_paths import artifact_path


def extract_verified(archive, expected_sha256, destination):
    """Verify the ZIP or TAR ``archive`` against ``expected_sha256`` and extract it.

    ``destination`` must be a new path. Reject unsafe paths and unsupported
    archive members before writing. Return the destination as a Path.
    """
    archive, destination = Path(archive), Path(destination)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Require an independently published SHA256")
    with archive.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    if checksum != expected_sha256:
        raise ValueError("Bundle checksum mismatch; extraction refused")
    if destination.exists():
        raise ValueError("Destination already exists; original files will not be overwritten")
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.infolist()
            for member in members:
                artifact_path(destination, member.filename.rstrip("/"))
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Archive symlinks forbidden")
            destination.mkdir(parents=True)
            for member in members:
                target = artifact_path(destination, member.filename.rstrip("/"))
                if member.is_dir(): target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as source, target.open("xb") as sink:
                        shutil.copyfileobj(source, sink)
    else:
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            for member in members:
                artifact_path(destination, member.name.rstrip("/"))
                if not (member.isdir() or member.isfile()):
                    raise ValueError("Archive links/devices forbidden")
            destination.mkdir(parents=True)
            for member in members:
                target = artifact_path(destination, member.name.rstrip("/"))
                if member.isdir(): target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.extractfile(member) as source, target.open("xb") as sink:
                        shutil.copyfileobj(source, sink)
    return destination


def main():
    """Download the HTTPS URL supplied on the CLI and verify and extract the bundle.

    Read the expected hash and destination from the process arguments. Print
    the extracted directory and return None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True); parser.add_argument("--sha256", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    url = urllib.parse.urlsplit(args.url)
    if url.scheme != "https" or url.username or url.password:
        raise ValueError("Use an explicit public HTTPS URL without credentials")
    with tempfile.TemporaryDirectory(prefix="tango-bundle-") as temporary:
        archive = Path(temporary) / "download"
        with urllib.request.urlopen(args.url, timeout=120) as response, archive.open("wb") as sink:
            shutil.copyfileobj(response, sink)
        print(extract_verified(archive, args.sha256, args.destination))


if __name__ == "__main__":
    main()
