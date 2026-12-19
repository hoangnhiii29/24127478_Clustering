"""Read-only bridge to the authors' pinned, external TANGO implementation.

Only committed public modules are exported to a disposable OS temporary
directory. The independently implemented :mod:`src.model` never imports the
authors' code. Clustering runs in a separate Python process; its measured
interval contains only the public ``tango(X, n_clusters, k)`` call. Export,
process startup, imports, common preprocessing, evaluation and tracking are
outside that interval. No algorithm logic is reproduced in this adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


OFFICIAL_URL = "https://github.com/SWJTU-ML/TANGO_code.git"
OFFICIAL_COMMIT = "8ce4d380293b29853f4e4cbb13679e8e1f6722aa"
PUBLIC_MODULES = ("TANGO.py", "evaluation.py")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "BLIS_NUM_THREADS")


class OfficialExecutionError(RuntimeError):
    """A failed isolated call, with captured diagnostics for its failed record."""

    def __init__(self, message, *, diagnostics=None):
        """Attach ``message`` and optional worker ``diagnostics`` to the exception.

        Missing diagnostics become an empty mapping. The constructor returns None.
        """
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def _git(repo, *arguments):
    """Read Git metadata/blobs without changing Git configuration or the index."""
    root = Path(repo).resolve()
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-c", "core.fsmonitor=false",
         "-C", str(root), *arguments], capture_output=True, env=environment, check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def _content_hashes(repo):
    """Inventory every regular non-Git file, including ignored bytecode files."""
    root = Path(repo).resolve()
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }


def audit_repository(repo, commit=OFFICIAL_COMMIT):
    """Describe the original working tree and the separately selected commit.

    Parameters are an existing external Git repository and a full 40-character
    commit SHA. Returns JSON-compatible metadata: origin, HEAD, selected commit,
    working status, exact committed public-source hashes, every working file's
    SHA256, and dataset availability. Dirty working files are reported but never
    executed; they are not attributed to the selected official commit.
    """
    root = Path(repo).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Official repository is unavailable: {root}")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", str(commit)):
        raise ValueError("Official commit must be a full 40-character Git SHA")
    selected = _git(root, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all").decode(
        "utf-8", errors="replace")
    sources = {name: hashlib.sha256(_git(root, "show", f"{selected}:{name}")).hexdigest()
               for name in PUBLIC_MODULES}
    content = _content_hashes(root)
    return {
        "repository": str(root), "origin": _git(root, "remote", "get-url", "origin").decode().strip(),
        "head": _git(root, "rev-parse", "HEAD").decode().strip(),
        "commit": selected, "dirty": bool(status), "working_tree_status": status,
        "committed_source_sha256": sources, "content_hashes": content,
        "datasets": sorted(name for name in content if name.startswith("Datasets/") and name.endswith(".txt")),
        "execution_strategy": "unaltered committed public modules exported to external temporary directory",
        "public_api": "TANGO.tango(data, cluster_num, k)",
        "native_evaluation_api": "evaluation.compute_score(predicted_labels, ground_truth_labels)",
        "native_metric_units": "percent; converted to raw scores for common comparison",
        "randomness": "no seed argument; worker seeds NumPy global RNG and Python random; not a proof of complete determinism",
        "parallel_policy": "unmodified official Pool(cpu_count()-1); per-process native thread limit is explicit",
        "readme_requirements": {"python": "3.11", "numpy": "1.26.1", "scikit-learn": "1.3.2",
                                "matplotlib": "3.8.0", "scipy": "1.13.1"},
    }


def assert_repository_unchanged(repo, before):
    """Raise if any original non-Git bytes, HEAD or working status changed."""
    after = audit_repository(repo, before["commit"])
    for key in ("head", "working_tree_status", "content_hashes"):
        if after[key] != before[key]:
            raise OfficialExecutionError(f"Official repository changed during execution: {key}")
    return after


def _terminate_process_tree(process):
    """Terminate only the worker and its descendants after its timeout."""
    import psutil

    try:
        parent = psutil.Process(process.pid)
        descendants = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    for child in reversed(descendants):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.kill()
    process.communicate()


def run_official(X, y, k, n_clusters, seed, repo, workdir, *, threads=1, timeout=600,
                 commit=OFFICIAL_COMMIT, python_executable=None):
    """Run the pinned official public API in isolation, preserving input values.

    ``X`` must be finite, C-compatible float32/float64 observations; preprocessing
    is the caller's responsibility. ``y`` is the aligned label vector used only
    after clustering. ``workdir`` stores temporary transport files, never source
    code. An optional Python executable supports a separately prepared official
    environment. Return labels, algorithm wall time, native metrics in both
    scales, captured diagnostics and exact source/environment identities. Raise
    :class:`OfficialExecutionError` on algorithm failure or timeout.
    """
    import numpy as np

    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or not all(X.shape) or X.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Official input X must be a nonempty float32/float64 matrix")
    if not np.isfinite(X).all() or y.ndim != 1 or len(y) != len(X):
        raise ValueError("Official X must be finite and y must align with its samples")
    for value, name, minimum, maximum in ((k, "k", 2, len(X) - 1),
                                            (n_clusters, "n_clusters", 1, len(X)),
                                            (threads, "threads", 1, None),
                                            (seed, "seed", 0, 2**32 - 1)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
        if value < minimum or maximum is not None and value > maximum:
            raise ValueError(f"{name} is outside the supported range")
    if not isinstance(timeout, (float, int)) or timeout <= 0:
        raise ValueError("timeout must be positive")
    root = Path(repo).resolve()
    transport_root = Path(workdir).resolve()
    if transport_root == root or root in transport_root.parents:
        raise ValueError("Transport output must not be inside the official repository")
    transport_root.mkdir(parents=True, exist_ok=True)
    before = audit_repository(root, commit)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                       PYTHONHASHSEED=str(seed))
    environment.update({name: str(threads) for name in THREAD_VARIABLES})
    try:
        with tempfile.TemporaryDirectory(prefix="tango_official_source_") as source_tmp, \
                tempfile.TemporaryDirectory(prefix="official_io_", dir=transport_root) as io_tmp:
            source = Path(source_tmp)
            # Source bytes remain external and unaltered; no author source is
            # copied into the student's Git tree or reusable implementation.
            for name in PUBLIC_MODULES:
                data = _git(root, "show", f"{before['commit']}:{name}")
                if hashlib.sha256(data).hexdigest() != before["committed_source_sha256"][name]:
                    raise OfficialExecutionError("Committed source changed while exporting")
                (source / name).write_bytes(data)
            io = Path(io_tmp)
            np.savez(io / "input.npz", X=X, y=y)
            request = {"source": str(source), "input": str(io / "input.npz"),
                       "output": str(io / "output.npz"), "metadata": str(io / "metadata.json"),
                       "k": int(k), "n_clusters": int(n_clusters), "seed": int(seed),
                       "threads": int(threads)}
            request_path = io / "request.json"
            request_path.write_text(json.dumps(request), encoding="utf-8")
            command = [str(python_executable or sys.executable), "-B", str(Path(__file__).resolve()),
                       "--worker", str(request_path)]
            process = subprocess.Popen(command, cwd=io, env=environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _terminate_process_tree(process)
                raise OfficialExecutionError(f"Official clustering exceeded {timeout} seconds",
                                             diagnostics={"status": "timeout", "timeout_seconds": timeout})
            diagnostics = {"stdout": stdout[-12000:], "stderr": stderr[-12000:],
                           "returncode": process.returncode}
            metadata_path = io / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
            if process.returncode or not (io / "output.npz").is_file():
                raise OfficialExecutionError(metadata.get("error", "Official subprocess failed"),
                                             diagnostics={**diagnostics, **metadata})
            with np.load(io / "output.npz", allow_pickle=False) as saved:
                labels = saved["labels"].copy()
            if labels.shape != y.shape or labels.dtype.kind not in "iu":
                raise OfficialExecutionError("Official API returned invalid labels", diagnostics=diagnostics)
            return {**metadata, "labels": labels, "diagnostics": diagnostics,
                    "source_identity": {"commit": before["commit"],
                                        "sources": before["committed_source_sha256"],
                                        "execution_strategy": before["execution_strategy"]},
                    "original_working_tree_dirty": before["dirty"],
                    "original_working_tree_status": before["working_tree_status"]}
    finally:
        assert_repository_unchanged(root, before)


def _worker(request_path):
    """Import external public modules only inside this disposable child."""
    import importlib
    import importlib.metadata
    import random
    from time import perf_counter
    import traceback
    import warnings

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    metadata = {}
    try:
        import numpy as np
        from threadpoolctl import threadpool_info, threadpool_limits

        source = Path(request["source"]).resolve()
        sys.path.insert(0, str(source))
        author = importlib.import_module("TANGO")
        evaluation = importlib.import_module("evaluation")
        for module in (author, evaluation):
            if Path(module.__file__).resolve().parent != source:
                raise ImportError("Official module isolation failed")
        with np.load(request["input"], allow_pickle=False) as saved:
            X, y = saved["X"], saved["y"]
        random.seed(request["seed"])
        np.random.seed(request["seed"])
        with threadpool_limits(limits=request["threads"]), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = perf_counter()
            labels = np.asarray(author.tango(X, request["n_clusters"], request["k"]))
            elapsed = perf_counter() - started
            native_libraries = threadpool_info()
        metadata = {
            "status": "completed", "runtime_seconds": elapsed,
            "timing_boundary": "perf_counter around public tango(X,n_clusters,k); excludes imports/startup/preprocessing/evaluation/I-O/tracking",
            "native_metrics": {}, "native_metrics_percent": {},
            "warnings": [str(item.message) for item in caught],
            "seed_control": "Python random and NumPy global RNG seeded; official API has no random_state argument",
            "official_processes": max(0, os.cpu_count() - 1),
            "thread_configuration": {"native_threads_per_process": request["threads"],
                                     "environment": {key: os.environ.get(key) for key in THREAD_VARIABLES},
                                     "native_libraries": native_libraries},
            "environment": {"python": sys.version, "executable": sys.executable,
                            "packages": {name: importlib.metadata.version(name) for name in
                                         ("numpy", "scipy", "scikit-learn", "matplotlib", "threadpoolctl")}},
            "intermediate_access": "Public compute_similarity and compute_threshold_matrix exist; no extra diagnostic pass executed",
            "input_dtype": X.dtype.str, "input_shape": list(X.shape),
            "input_feature_sha256": hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),
        }
        try:
            valid = y != -1
            native = evaluation.compute_score(labels[valid], y[valid])
            metadata["native_metrics_percent"] = dict(zip(("ARI", "NMI", "ACC"), map(float, native)))
            metadata["native_metrics"] = {name: value / 100 for name, value in metadata["native_metrics_percent"].items()}
        except Exception as error:
            metadata["native_metric_error"] = f"{type(error).__name__}: {error}"
        np.savez(request["output"], labels=labels)
        returncode = 0
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        returncode = 1
    Path(request["metadata"]).write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    raise SystemExit(_worker(parser.parse_args().worker))
