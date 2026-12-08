"""Candidate snapshots reject filesystem tricks before the protected verifier reads them."""

import hashlib
import os

import pytest

from competition.rlvr.submissions import capture_submission


@pytest.fixture
def paths(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace, tmp_path / "captured.py"


def test_valid_snapshot_is_exact_and_does_not_execute_candidate(paths):
    workspace, destination = paths
    content = b'raise RuntimeError("must never execute here")\ndef solve(x):\n    return x\n'
    (workspace / "submission.py").write_bytes(content)
    result = capture_submission(workspace, destination, "solve")
    assert result == {
        "status": "eligible",
        "path": str(destination),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "entrypoint": "solve",
    }
    assert destination.read_bytes() == content
    assert destination.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("kind", ["missing", "symlink", "hardlink", "fifo", "directory"])
def test_nonregular_candidate_is_failure_without_following_or_blocking(paths, kind):
    workspace, destination = paths
    path = workspace / "submission.py"
    if kind in ("symlink", "hardlink"):
        target = workspace.parent / "secret.py"
        target.write_text("def solve(x): return x\n")
        if kind == "symlink":
            path.symlink_to(target)
        else:
            os.link(target, path)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "directory":
        path.mkdir()
    result = capture_submission(workspace, destination, "solve")
    assert result["status"] == "policy_failure"
    assert not destination.exists()


@pytest.mark.parametrize(
    "content,reason",
    [
        (b"\xff", "submission_is_not_valid_python"),
        (b"def solve(:", "submission_is_not_valid_python"),
        (b"def another(x): return x", "missing_entrypoint"),
        (b"async def solve(x): return x", "missing_entrypoint"),
        (b"class Hidden:\n    def solve(self): pass", "missing_entrypoint"),
        (b"x" * 65, "submission_exceeds_size_limit"),
    ],
)
def test_malformed_candidate_reasons_are_explicit(paths, content, reason):
    workspace, destination = paths
    (workspace / "submission.py").write_bytes(content)
    assert capture_submission(workspace, destination, "solve", max_bytes=64) == {
        "status": "policy_failure",
        "reason": reason,
    }
    assert not destination.exists()


def test_existing_snapshot_is_not_overwritten(paths):
    workspace, destination = paths
    (workspace / "submission.py").write_text("def solve(x): return x")
    destination.write_text("original")
    with pytest.raises(FileExistsError):
        capture_submission(workspace, destination, "solve")
    assert destination.read_text() == "original"


def test_snapshot_inside_candidate_workspace_is_refused(paths):
    workspace, _ = paths
    with pytest.raises(ValueError, match="outside"):
        capture_submission(workspace, workspace / "capture.py", "solve")


def test_unexpected_filesystem_errors_remain_infrastructure_failures(paths, monkeypatch):
    workspace, destination = paths
    (workspace / "submission.py").write_text("def solve(x): return x")

    def broken_stat(*args):
        raise OSError("filesystem unavailable")

    monkeypatch.setattr(os, "fstat", broken_stat)
    with pytest.raises(OSError, match="filesystem unavailable"):
        capture_submission(workspace, destination, "solve")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
