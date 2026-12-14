"""Packaging retains exact bytes and never silently omits anchored artifacts."""
import hashlib
from pathlib import Path

import pytest

from scripts.build_release_bundles import collect_run_files, write_archive
from scripts.fetch_artifact_bundle import extract_verified


def test_archive_is_deterministic_and_roundtrips_original_bytes(tmp_path):
    first, second = tmp_path / "one.txt", tmp_path / "two.bin"
    first.write_bytes(b"historical\r\nbytes\n")
    second.write_bytes(bytes(range(256)))
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (first, second)}
    one, two = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    sha1 = write_archive({"run/one.txt": first, "run/two.bin": second}, one, hashes)
    sha2 = write_archive({"run/two.bin": second, "run/one.txt": first}, two, hashes)
    assert sha1 == sha2
    extracted = extract_verified(one, sha1, tmp_path / "extracted")
    assert (extracted / "run/one.txt").read_bytes() == first.read_bytes()
    assert (extracted / "run/two.bin").read_bytes() == second.read_bytes()
    with pytest.raises(FileExistsError):
        write_archive({"run/one.txt": first}, one, hashes)


def test_original_change_is_rejected_before_packaging(tmp_path):
    original = tmp_path / "record.json"
    original.write_bytes(b"original")
    before = hashlib.sha256(original.read_bytes()).hexdigest()
    original.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Original changed"):
        write_archive({"run/record.json": original}, tmp_path / "new.tar.gz", {original: before})


def test_manifest_anchored_cache_cannot_be_silently_omitted(tmp_path):
    (tmp_path / "wandb").mkdir()
    file = tmp_path / "wandb" / "record.bin"
    file.write_bytes(b"local tracking")
    manifest = {"artifact_hashes": {"wandb/record.bin": hashlib.sha256(file.read_bytes()).hexdigest()}}
    with pytest.raises(ValueError, match="required by trusted manifest"):
        collect_run_files(tmp_path, manifest)
    included, omitted, originals = collect_run_files(tmp_path, {"artifact_hashes": {}})
    assert included == [] and omitted == ["wandb/record.bin"] and originals == [file]
