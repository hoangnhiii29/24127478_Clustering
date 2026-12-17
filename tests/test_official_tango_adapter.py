"""Adapter contracts with a disposable API fixture, never modified author code."""

import hashlib
import subprocess

import numpy as np
import pytest

from src.official_tango_adapter import (
    OfficialExecutionError, assert_repository_unchanged, audit_repository, run_official,
)


@pytest.fixture
def public_api_repository(tmp_path):
    """Create a tiny external Git repository exposing the documented public API."""
    repo = tmp_path / "author_fixture"
    repo.mkdir()
    (repo / "TANGO.py").write_text(
        "import numpy as np\n"
        "def tango(data, cluster_num, k):\n"
        "    return np.arange(len(data), dtype=int) % cluster_num\n", encoding="utf-8")
    (repo / "evaluation.py").write_text(
        "def compute_score(predicted, true):\n"
        "    return 50., 60., 70.\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin",
                    "https://example.invalid/author_fixture.git"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Adapter Test",
                    "-c", "user.email=test@example.invalid", "commit", "-m", "Public fixture API"],
                   check=True, capture_output=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    return repo, commit


def test_pinned_snapshot_ignores_dirty_working_source(public_api_repository, tmp_path):
    repo, commit = public_api_repository
    (repo / "TANGO.py").write_text("raise RuntimeError('dirty code must not execute')\n", encoding="utf-8")
    before = audit_repository(repo, commit)
    assert before["dirty"]
    X = np.arange(12, dtype=np.float64).reshape(6, 2)
    y = np.arange(6) % 2
    result = run_official(X, y, 2, 2, 42, repo, tmp_path / "transport", commit=commit)
    np.testing.assert_array_equal(result["labels"], y)
    assert result["native_metrics"] == {"ARI": .5, "NMI": .6, "ACC": .7}
    assert result["native_metrics_percent"] == {"ARI": 50., "NMI": 60., "ACC": 70.}
    assert result["source_identity"]["commit"] == commit
    assert result["runtime_seconds"] > 0
    assert result["input_dtype"] == X.dtype.str
    assert result["input_shape"] == list(X.shape)
    assert result["input_feature_sha256"] == hashlib.sha256(X.tobytes()).hexdigest()
    assert result["original_working_tree_dirty"]
    assert_repository_unchanged(repo, before)
    assert list((tmp_path / "transport").iterdir()) == []
    assert not list(repo.rglob("__pycache__"))


def test_audit_detects_changed_ignored_file(public_api_repository):
    repo, commit = public_api_repository
    (repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    before = audit_repository(repo, commit)
    (repo / "ignored.txt").write_bytes(b"untracked byte changes still matter")
    with pytest.raises(OfficialExecutionError, match="changed"):
        assert_repository_unchanged(repo, before)


def test_subprocess_failure_is_reported_without_predictions(public_api_repository, tmp_path):
    repo, _ = public_api_repository
    (repo / "TANGO.py").write_text(
        "def tango(data, cluster_num, k):\n"
        "    raise ValueError('fixture algorithm failure')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "TANGO.py"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Adapter Test",
                    "-c", "user.email=test@example.invalid", "commit", "-m", "Failure fixture"],
                   check=True, capture_output=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    with pytest.raises(OfficialExecutionError, match="fixture algorithm failure") as error:
        run_official(np.ones((6, 2)), np.arange(6) % 2, 2, 2, 42,
                     repo, tmp_path / "transport", commit=commit)
    assert error.value.diagnostics["status"] == "failed"
    assert list((tmp_path / "transport").iterdir()) == []


def test_rejects_transport_inside_official_repository(public_api_repository):
    repo, commit = public_api_repository
    with pytest.raises(ValueError, match="inside the official repository"):
        run_official(np.ones((6, 2)), np.arange(6) % 2, 2, 2, 42,
                     repo, repo / "do_not_create", commit=commit)
    assert not (repo / "do_not_create").exists()


@pytest.mark.parametrize("data", [np.ones((6, 2), dtype=int), np.array([[np.nan, 1.]])])
def test_rejects_invalid_input_without_accessing_repo(tmp_path, data):
    with pytest.raises(ValueError, match="input X|finite"):
        run_official(data, np.arange(len(data)), 2, 2, 42,
                     tmp_path / "nonexistent", tmp_path / "transport")
