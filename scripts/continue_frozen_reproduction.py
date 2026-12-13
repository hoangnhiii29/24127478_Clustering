"""Prepare an exact historical source snapshot and optionally resume its grids.

Preparation is the default. ``--run`` waits for the original continuation and
writer locks before resuming EXP03/EXP04 in the verified historical environment.
No working-tree algorithm file or historical source fingerprint is rewritten.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import psutil


REPOSITORY = Path(__file__).resolve().parents[1]
RUN_NAMES = ("exp01_full", "exp02_reported", "exp02_grid", "exp03_full", "exp04_full")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def git_bytes(revision, relative):
    return subprocess.check_output(["git", "show", f"{revision}:{relative}"], cwd=REPOSITORY)


def write_verified(path, payload):
    """Never replace a different snapshot file, even if a rerun is requested."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing snapshot differs; preserve it: {path}")
    else:
        path.write_bytes(payload)


def snapshot_inventory(repository, frozen, paths, recorded=None):
    """Verify immutable support bytes, or copy them when preparing a new snapshot."""
    if recorded is not None:
        for relative, expected in recorded.items():
            parts = PurePosixPath(relative).parts
            if (PurePosixPath(relative).is_absolute() or ".." in parts
                    or "\\" in relative or ":" in relative):
                raise ValueError(f"Unsafe recorded support path: {relative}")
            path = frozen / relative
            if not path.is_file() or digest(path.read_bytes()) != expected:
                raise ValueError(f"Frozen support file differs from its recorded inventory: {relative}")
        return dict(recorded)
    inventory = {}
    for relative in paths:
        payload = (repository / relative).read_bytes()
        write_verified(frozen / relative, payload)
        inventory[relative] = digest(payload)
    return inventory


def link_directory(link, target):
    """Create one verified directory junction/symlink; never remove a path."""
    target = target.resolve(strict=True)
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
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command], check=True)
    else:
        link.symlink_to(target, target_is_directory=True)
    if link.resolve(strict=True) != target:
        raise ValueError(f"Snapshot link verification failed: {link}")


def live_original_writers():
    """Return live known wrappers/lock owners; PID reuse alone is insufficient."""
    writers = []
    for state_path in (REPOSITORY / "results/reproduction_continuation").glob("*/state.json"):
        state = json.loads(state_path.read_text(encoding="utf-8"))
        try:
            process = psutil.Process(state["pid"])
            if "scripts.continue_reproduction" in process.cmdline():
                writers.append({"pid": process.pid, "created": process.create_time(),
                                "kind": "original continuation", "path": str(state_path)})
        except psutil.NoSuchProcess:
            pass
    for name in ("exp02_grid", "exp03_full", "exp04_full"):
        lock = REPOSITORY / "results/reproduction" / name / ".run.lock"
        if not lock.exists():
            continue
        identity = json.loads(lock.read_text(encoding="utf-8"))
        try:
            process = psutil.Process(identity["pid"])
            if process.create_time() == identity["process_created"]:
                writers.append({"pid": process.pid, "created": process.create_time(),
                                "kind": "run directory writer", "path": str(lock)})
        except psutil.NoSuchProcess:
            pass
    return writers


def prepare(revision="HEAD"):
    """Verify all historical sources/packages before constructing a snapshot."""
    original = REPOSITORY / "results/reproduction"
    manifests = {name: json.loads((original / name / "manifest.json").read_text(encoding="utf-8"))
                 for name in RUN_NAMES}
    implementation = manifests["exp03_full"]["implementation"]
    if any(manifest["implementation"] != implementation for manifest in manifests.values()):
        raise ValueError("Historical scopes do not share one exact implementation")
    installed = {name: importlib.metadata.version(name)
                 for name in implementation["numerical_packages"]}
    if installed != implementation["numerical_packages"]:
        raise ValueError(f"Numerical packages differ: {installed}")
    revision = subprocess.check_output(["git", "rev-parse", revision], cwd=REPOSITORY, text=True).strip()
    payloads = {}
    for relative, expected in implementation["sources"].items():
        parts = PurePosixPath(relative).parts
        if len(parts) != 2 or parts[0] not in ("src", "experiments") or not relative.endswith(".py"):
            raise ValueError(f"Unsafe historical source path: {relative}")
        payloads[relative] = git_bytes(revision, relative)
        if digest(payloads[relative]) != expected:
            raise ValueError(f"Git revision does not reproduce historical bytes: {relative}")
    frozen = REPOSITORY / "results/frozen_reproduction" / implementation["sha256"]
    frozen.mkdir(parents=True, exist_ok=True)
    preparation_path = frozen / "preparation.json"
    previous_preparation = (json.loads(preparation_path.read_text(encoding="utf-8"))
                            if preparation_path.is_file() else None)
    if (previous_preparation is not None
            and previous_preparation.get("implementation") != implementation):
        raise ValueError("Existing preparation records a different computation source")
    for relative, payload in payloads.items():
        write_verified(frozen / relative, payload)
    # This plotting module is explicitly excluded from computation fingerprints.
    artifact_source = git_bytes(revision, "src/experiment_artifacts.py")
    write_verified(frozen / "src/experiment_artifacts.py", artifact_source)
    expected_sources = set(payloads) | {"src/experiment_artifacts.py"}
    observed_sources = {path.relative_to(frozen).as_posix() for directory in ("src", "experiments")
                        for path in (frozen / directory).glob("*.py")}
    if observed_sources != expected_sources:
        raise ValueError("Unexpected computational files exist in the frozen snapshot")
    reference_paths = ["references/" + path.relative_to(REPOSITORY / "references").as_posix()
                       for path in (REPOSITORY / "references").rglob("*") if path.is_file()]
    reference_hashes = snapshot_inventory(REPOSITORY, frozen, reference_paths,
        previous_preparation.get("reference_files_sha256") if previous_preparation else None)
    support_files = ["scripts/" + name for name in (
        "__init__.py", "validate_reproduction_outputs.py", "log_reproduction_wandb.py",
        "notebook_common.py", "validate_reproduction_notebooks.py", "report_reproduction.py")]
    support_files += ["notebooks/" + name for name in (
        "01_synthetic_datasets.ipynb", "02_real_world_benchmark.ipynb",
        "03_parameter_sensitivity.ipynb", "04_original_ablation.ipynb")]
    support_files += ["requirements-colab.txt", "requirements.txt"]
    support_hashes = snapshot_inventory(REPOSITORY, frozen, support_files,
        previous_preparation.get("support_files_sha256") if previous_preparation else None)
    (frozen / "docs").mkdir(exist_ok=True)
    link_directory(frozen / "data", REPOSITORY / "data")
    link_directory(frozen / "results/reproduction", original)
    environment = os.environ.copy()
    environment.update(PYTHONUTF8="1", PYTHONPATH=str(frozen), TANGO_PROJECT_ROOT=str(frozen))
    for name in ("TANGO_RUN_DIR", "TANGO_EXECUTE_EXPERIMENT", "TANGO_EXECUTION_MODE",
                 "TANGO_EXPERIMENT_OUTPUT", "TANGO_EXP05_OUTPUT"):
        environment.pop(name, None)
    verification = subprocess.check_output([sys.executable, "-c",
        "import json; from src.experiment_store import implementation_version; "
        "print(json.dumps(implementation_version()))"], cwd=frozen, env=environment, text=True)
    if json.loads(verification) != implementation:
        raise ValueError("The reconstructed snapshot fingerprint differs")
    if previous_preparation is not None:
        # Preparation records are historical evidence too. Reusing a snapshot
        # validates its own support inventory without rewriting it from current files.
        return frozen, environment, previous_preparation
    plan = {"prepared_at": timestamp(), "source_revision": revision,
            "snapshot": str(frozen), "implementation": implementation,
            "source_files_verified": len(payloads),
            "excluded_artifact_source_sha256": digest(artifact_source),
            "reference_files_sha256": reference_hashes,
            "support_files_sha256": support_hashes,
            "shared_data": str(REPOSITORY / "data"), "shared_outputs": str(original),
            "final_report": str(frozen / "docs/experimental_reproduction_report.md"),
            "notebook_validation": str(frozen / "results/notebook_validation"),
            "live_original_writers": live_original_writers(),
            "policy": "wait for original continuation and writer locks; same seeds, saved RAM policy and protocol"}
    save_json(preparation_path, plan)
    return frozen, environment, plan


def continue_runs(frozen, environment, plan, include_exp02=False):
    """Supervise sequential owned children, preserving exact historical checks."""
    lock_path = frozen / ".continuation.lock"
    descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "created": psutil.Process().create_time()}, stream)
    state_path = frozen / "continuation_state.json"
    state = {"pid": os.getpid(), "started_at": timestamp(), "status": "waiting", "steps": [],
             "implementation_sha256": plan["implementation"]["sha256"],
             "state_path": str(state_path), "final_report": plan["final_report"],
             "notebook_validation": plan["notebook_validation"],
             "saved_prediction_validation": str(frozen / "results/saved_prediction_validation"),
             "wandb_tracking": str(frozen / "results/reproduction_tracking")}
    child = None
    try:
        while True:
            writers = live_original_writers()
            state["waiting_for"] = writers
            save_json(state_path, state)
            if not writers:
                break
            time.sleep(30)
        grid = json.loads((REPOSITORY / "results/reproduction/exp02_grid/manifest.json").read_text(encoding="utf-8"))
        if any(grid.get("status_counts", {}).get(status, 0) for status in ("pending", "running")) and not include_exp02:
            raise ValueError("EXP02 still has pending work; rerun explicitly with --include-exp02")
        scopes = [("EXP03", "exp03_sensitivity", "exp03_full"),
                  ("EXP04", "exp04_ablation", "exp04_full")]
        if include_exp02:
            scopes.insert(0, ("EXP02", "exp02_benchmark", "exp02_grid"))
        steps = [(label, ["-m", "experiments." + module, "--mode", "resume", "--output",
                          str(frozen / "results/reproduction" / output)])
                 for label, module, output in scopes]
        validations = [("EXP01", "exp01_synthetic", "exp01_full"),
                       ("EXP02_reported", "exp02_benchmark", "exp02_reported"),
                       ("EXP02_grid", "exp02_benchmark", "exp02_grid"),
                       ("EXP03", "exp03_sensitivity", "exp03_full"),
                       ("EXP04", "exp04_ablation", "exp04_full")]
        for label, module, output in validations:
            steps.append(("validate_" + label, ["-m", "experiments." + module, "--validate-only",
                          "--output", str(frozen / "results/reproduction" / output)]))
        outputs = [str(frozen / "results/reproduction" / name) for name in RUN_NAMES]
        steps.append(("saved_predictions", ["-m", "scripts.validate_reproduction_outputs", *outputs,
                      "--evidence", str(frozen / "results/saved_prediction_validation")]))
        for label, notebook, output in (
                ("EXP01", "01_synthetic_datasets.ipynb", "exp01_full"),
                ("EXP02", "02_real_world_benchmark.ipynb", "exp02_grid"),
                ("EXP03", "03_parameter_sensitivity.ipynb", "exp03_full"),
                ("EXP04", "04_original_ablation.ipynb", "exp04_full")):
            steps.append(("notebook_" + label, ["-m", "scripts.validate_reproduction_notebooks",
                "--notebook", notebook, "--run-dir", "results/reproduction/" + output,
                "--output", "results/notebook_validation/" + label]))
        steps += [("wandb_offline", ["-m", "scripts.log_reproduction_wandb", *outputs, "--mode", "offline"]),
                  ("report", ["-m", "scripts.report_reproduction"])]
        for label, arguments in steps:
            step = {"name": label, "command": [sys.executable, *arguments], "started_at": timestamp(),
                    "log": str(frozen / "results" / (label + ".log")), "status": "running"}
            state.update(status="running", waiting_for=[])
            state["steps"].append(step)
            save_json(state_path, state)
            with Path(step["log"]).open("w", encoding="utf-8") as stream:
                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                child = subprocess.Popen(step["command"], cwd=frozen, env=environment,
                    stdout=stream, stderr=subprocess.STDOUT, creationflags=flags)
                step["child_pid"] = child.pid
                save_json(state_path, state)
                code = child.wait()
                child = None
            step.update(exit_code=code, ended_at=timestamp(), status="completed" if code == 0 else "failed")
            save_json(state_path, state)
            if code:
                raise RuntimeError(f"Frozen continuation step failed: {label}; see {step['log']}")
        state.update(status="completed", ended_at=timestamp())
        save_json(state_path, state)
    except (Exception, KeyboardInterrupt) as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=f"{type(error).__name__}: {error}", ended_at=timestamp())
        save_json(state_path, state)
        raise
    finally:
        lock_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD", help="Git revision whose exact source bytes must match the historical manifests")
    parser.add_argument("--run", action="store_true", help="Wait for original writers, then resume frozen EXP03/EXP04; otherwise prepare only")
    parser.add_argument("--include-exp02", action="store_true", help="Also finish EXP02 first if its original wrapper ends with pending work")
    args = parser.parse_args()
    frozen, environment, plan = prepare(args.revision)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.run:
        continue_runs(frozen, environment, plan, args.include_exp02)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
