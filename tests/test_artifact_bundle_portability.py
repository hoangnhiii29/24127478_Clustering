"""Untrusted bundles must not overwrite existing evidence or escape their root."""
import hashlib
import zipfile
import pytest
from scripts.fetch_artifact_bundle import extract_verified


def archive(tmp_path, name):
    path = tmp_path / "incoming.zip"
    with zipfile.ZipFile(path, "w") as bundle: bundle.writestr(name, b"payload")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_bundle_checksum_verified_before_any_extraction(tmp_path):
    path, _ = archive(tmp_path, "run/manifest.json")
    with pytest.raises(ValueError): extract_verified(path, "0"*64, tmp_path / "new")
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("name", ["../escape", r"..\escape", "/absolute", "C:/drive"])
def test_bundle_escape_is_rejected(tmp_path, name):
    path, checksum = archive(tmp_path, name)
    with pytest.raises(ValueError): extract_verified(path, checksum, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_bundle_extracts_and_never_overwrites_destination(tmp_path):
    path, checksum = archive(tmp_path, "run/manifest.json")
    result = extract_verified(path, checksum, tmp_path / "new")
    assert (result / "run/manifest.json").read_bytes() == b"payload"
    with pytest.raises(ValueError): extract_verified(path, checksum, result)
