"""Confined artifact paths shared by Windows, Linux, runners and reviewers."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import re


def relative_posix(value):
    """Accept legacy relative separators, reject ambiguous/escaping names."""
    raw = str(value)
    if not raw or any(ord(c) < 32 for c in raw):
        raise ValueError("Empty/control-character artifact path")
    if PureWindowsPath(raw).drive or raw.startswith(("/", "\\")):
        raise ValueError("Artifact paths must be relative; absolute/drive/UNC paths are forbidden")
    raw = raw.replace("\\", "/")
    parts = raw.split("/")
    if any(p in ("", ".", "..") or p.endswith((".", " "))
           or re.search(r'[<>:"|?*]', p)
           or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", p)
           for p in parts):
        raise ValueError(f"Invalid or traversing artifact path: {value!r}")
    return PurePosixPath(*parts).as_posix()


def artifact_path(base, value):
    """Resolve below base, including checking symlink/junction escapes."""
    base = Path(base).resolve()
    result = base.joinpath(*relative_posix(value).split("/"))
    if not result.resolve().is_relative_to(base):
        raise ValueError("Artifact path escapes its root through a symlink/junction")
    return result


def dataset_path(root, value):
    """Legacy native absolute dataset locations are local-only, never remapped."""
    path = Path(value)
    if path.is_absolute():
        return path
    return artifact_path(root, value)
