"""Security/compatibility of serialized paths, on either native OS."""
from pathlib import Path
import pytest
from src.portable_paths import artifact_path, relative_posix


@pytest.mark.parametrize("name", ["predictions/a.npy", r"predictions\a.npy", r"tables\nested\x.csv"])
def test_legacy_and_posix_paths_resolve_to_same_native_location(tmp_path, name):
    normalized = name.replace("\\", "/")
    assert relative_posix(name) == normalized
    assert artifact_path(tmp_path, name) == tmp_path.joinpath(*normalized.split("/"))


@pytest.mark.parametrize("name", ["", ".", "..", "a/../x", r"a\..\x", "/etc/passwd",
    r"C:\data\x", "C:relative", r"\\host\share\x", r"\rooted", "a//x", "a/./x",
    "a\x00b", "a:x", "a/CON.txt", "a/trailing.", "a/trailing ", "http://host/x"])
def test_invalid_or_escaping_artifact_paths_are_rejected(tmp_path, name):
    with pytest.raises(ValueError):
        artifact_path(tmp_path, name)


def test_symlink_escape_is_rejected(tmp_path):
    outside = tmp_path / "outside"; outside.mkdir()
    base = tmp_path / "run"; base.mkdir()
    try:
        (base / "escape").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Native Windows symlink privilege unavailable")
    with pytest.raises(ValueError):
        artifact_path(base, "escape/x.npy")
