"""Preserve exact computation sources and select verified historical review roots.

This helper never changes result manifests or weakens their byte-exact source
checks. Execution always uses the caller's root; historical artifact review may
use a separately verified source snapshot in a fresh kernel.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
NUMERICAL_PACKAGES = ("numpy", "scipy", "scikit-learn")
EXCLUDED_SOURCE = "src/experiment_artifacts.py"


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _stable_digest(value):
    return _digest(json.dumps(value, sort_keys=True, separators=(",", ":"),
                              allow_nan=False).encode("utf-8"))


def _source_paths(root):
    paths = sorted((root / "src").glob("*.py"))
    paths += sorted((root / "experiments").glob("*.py"))
    return [path for path in paths if path.name != Path(EXCLUDED_SOURCE).name]


def implementation_identity(root):
    """Reproduce the existing raw identity without importing project sources."""
    root = Path(root).resolve()
    sources = {path.relative_to(root).as_posix(): _digest(path.read_bytes())
               for path in _source_paths(root)}
    packages = {name: metadata.version(name) for name in NUMERICAL_PACKAGES}
    return {"sha256": _stable_digest({"sources": sources, "packages": packages}),
            "sources": sources, "numerical_packages": packages}


def _check_identity(root, expected):
    """Reject changed, missing or unexpected computation files and packages."""
    observed = implementation_identity(root)
    if observed != expected:
        raise ValueError(f"Source snapshot does not match the recorded implementation: {root}")
    return observed


def _safe_relative(relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe snapshot file path: {relative}")
    return path


def _write_verified(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing snapshot differs; preserve it: {path}")
    else:
        path.write_bytes(payload)


def _link_directory(link, target, workspace):
    """Create one guarded junction/symlink without deleting existing paths."""
    workspace = workspace.resolve(strict=True)
    target = target.resolve(strict=True)
    if not link.absolute().is_relative_to(workspace) or not target.is_relative_to(workspace):
        raise ValueError("Snapshot links must stay inside the repository workspace")
    if os.path.lexists(link):
        if link.resolve(strict=True) != target:
            raise ValueError(f"Existing snapshot link has a different target: {link}")
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        def quote(value):
            return "'" + str(value).replace("'", "''") + "'"
        command = ("New-Item -ItemType Junction -Path " + quote(link)
                   + " -Target " + quote(target) + " -ErrorAction Stop | Out-Null")
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                       check=True)
    else:
        link.symlink_to(target, target_is_directory=True)
    if link.resolve(strict=True) != target:
        raise ValueError(f"Snapshot link verification failed: {link}")


def prepare_snapshot(root=ROOT, manifest=None):
    """Capture an exact, reusable review snapshot before computation sources change."""
    root = Path(root).resolve(strict=True)
    manifest = Path(manifest) if manifest is not None else root / "results/exp05_custom_ablation/core/manifest.json"
    if not manifest.is_absolute():
        manifest = root / manifest
    manifest = manifest.resolve(strict=True)
    original_bytes = manifest.read_bytes()
    recorded = json.loads(original_bytes)["implementation"]
    _check_identity(root, recorded)
    if not re.fullmatch(r"[0-9a-f]{64}", recorded["sha256"]):
        raise ValueError("Unexpected implementation digest")
    snapshot = root / "results/source_snapshots" / recorded["sha256"]
    snapshot.mkdir(parents=True, exist_ok=True)
    files = {}
    for relative, checksum in recorded["sources"].items():
        parts = _safe_relative(relative).parts
        if len(parts) != 2 or parts[0] not in ("src", "experiments") or not relative.endswith(".py"):
            raise ValueError(f"Unexpected computation source path: {relative}")
        payload = (root / relative).read_bytes()
        if _digest(payload) != checksum:
            raise ValueError(f"Source changed while snapshot was prepared: {relative}")
        _write_verified(snapshot / relative, payload)
        files[relative] = checksum
    support = [root / EXCLUDED_SOURCE, root / "requirements-colab.txt"]
    support += sorted((root / "configs").glob("*.json"))
    for path in support:
        relative = path.relative_to(root).as_posix()
        payload = path.read_bytes()
        _write_verified(snapshot / relative, payload)
        files[relative] = _digest(payload)
    output_root = root / "results/exp05_custom_ablation"
    _link_directory(snapshot / "results/exp05_custom_ablation", output_root, root)
    _check_identity(snapshot, recorded)
    environment = os.environ.copy()
    environment.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(snapshot))
    command = [sys.executable, "-B", "-c",
               "import json; from src.experiment_store import implementation_version; "
               "print(json.dumps(implementation_version()))"]
    actual = subprocess.check_output(command, cwd=snapshot, env=environment,
                                     text=True, encoding="utf-8")
    if json.loads(actual) != recorded:
        raise ValueError("Project code inside the snapshot returned a different raw identity")
    manifest_hashes = {path.relative_to(root).as_posix(): _digest(path.read_bytes())
                       for path in sorted(output_root.glob("*/manifest.json"))}
    if manifest.read_bytes() != original_bytes:
        raise ValueError("Result manifest changed during snapshot preparation")
    report = {"schema_version": 1, "prepared_at": datetime.now(timezone.utc).isoformat(),
              "snapshot": str(snapshot), "implementation": recorded, "files_sha256": files,
              "reference_manifest": manifest.relative_to(root).as_posix(),
              "reference_manifest_sha256": _digest(original_bytes),
              "result_manifest_sha256": manifest_hashes,
              "result_link": "results/exp05_custom_ablation", "result_target": str(output_root),
              "policy": "Exact historical source for review; executions use the requested current root"}
    report_path = snapshot / "snapshot_manifest.json"
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous["implementation"] != recorded or previous["files_sha256"] != files:
            raise ValueError("Existing snapshot inventory differs")
    else:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return snapshot


def _check_loaded_sources(selected):
    for name, module in tuple(sys.modules.items()):
        if name != "src" and not name.startswith("src."):
            continue
        origin = getattr(module, "__file__", None)
        if origin and not Path(origin).resolve().is_relative_to(selected / "src"):
            raise RuntimeError("Restart the kernel before selecting a different historical source root")


def choose_review_source(root, output, execute=False):
    """Select a strictly verified historical source root for artifact review only.

    Missing/unknown snapshots fall back to the requested root, so existing strict
    artifact loaders report any source mismatch normally. Corrupt snapshots fail
    explicitly; no result manifest or fingerprint is rewritten.
    """
    root = Path(root).resolve()

    def current_source():
        _check_loaded_sources(root)
        return root

    if execute:
        return current_source()
    output = Path(output)
    if not output.is_absolute():
        output = root / output
    manifest = output / "manifest.json"
    try:
        recorded = json.loads(manifest.read_text(encoding="utf-8"))["implementation"]
        identity = recorded["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return current_source()
    if implementation_identity(root)["sha256"] == identity:
        return current_source()
    if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
        return current_source()
    snapshot = root / "results/source_snapshots" / identity
    inventory_path = snapshot / "snapshot_manifest.json"
    if not inventory_path.is_file():
        return current_source()
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory.get("implementation") != recorded:
        raise ValueError("Historical review inventory differs from the selected run")
    _check_identity(snapshot, recorded)
    for relative, checksum in inventory["files_sha256"].items():
        path = snapshot / str(_safe_relative(relative))
        if not path.is_file() or _digest(path.read_bytes()) != checksum:
            raise ValueError(f"Historical review file changed: {relative}")
    _check_loaded_sources(snapshot)
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    snapshot = prepare_snapshot(args.root, args.manifest)
    print(json.dumps({"snapshot": str(snapshot), "verified": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
