"""Filesystem, credential, network, and descendant-isolation probes for the root image."""

import os
import shlex
import tempfile
from pathlib import Path

import pytest
from minisweagent.exceptions import Submitted

from competition.rlvr.sandbox import CommandEnvironment, build_runtime_environment, validate_workspace


@pytest.fixture
def environment():
    if os.environ.get("RLVR_SANDBOX_TESTS") != "1":
        pytest.skip("Run explicitly in the root Linux image with RLVR_SANDBOX_TESTS=1")
    assert os.geteuid() == 0
    with tempfile.TemporaryDirectory(prefix="halo-confinement-", dir="/tmp") as temporary:
        root = Path(temporary)
        root.chmod(0o755)
        instance = CommandEnvironment(root / "candidate", command_timeout=10)
        try:
            yield instance
        finally:
            instance.cleanup()


def test_workspace_rejects_existing_directory(tmp_path):
    with pytest.raises(ValueError, match="new absolute"):
        validate_workspace(tmp_path)


def test_workspace_rejects_symlink_ancestor(tmp_path):
    (tmp_path / "actual").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "actual", target_is_directory=True)
    with pytest.raises(ValueError, match="without symlinks"):
        validate_workspace(tmp_path / "alias" / "candidate")


def test_production_environment_still_requires_landlock_before_uid_allocation(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 0)

    def unavailable():
        raise RuntimeError("Landlock unavailable")

    def unexpected():
        pytest.fail("Production construction must stop before allocating a UID")

    monkeypatch.setattr("competition.rlvr.sandbox.require_landlock_abi", unavailable)
    monkeypatch.setattr("competition.rlvr.sandbox.reserve_candidate_uid", unexpected)
    with pytest.raises(RuntimeError, match="Landlock unavailable"):
        CommandEnvironment(tmp_path / "candidate")


def test_runtime_environment_does_not_forward_host_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-sentinel-not-a-credential")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-sentinel-not-a-credential")
    child = build_runtime_environment(tmp_path)
    assert "HF_TOKEN" not in child
    assert "AWS_SECRET_ACCESS_KEY" not in child
    assert child["HOME"] == str(tmp_path / ".home")
    assert child["TMPDIR"] == str(tmp_path / ".tmp")


def test_workspace_files_persist_but_commands_cannot_write_outside(environment):
    first = environment.execute({"command": "printf complete > submission.py"})
    assert first["returncode"] == 0, first
    second = environment.execute({"command": "cat submission.py"})
    assert second == {"output": "complete", "returncode": 0}
    shared = environment.workspace.parent / "world-writable"
    shared.mkdir()
    shared.chmod(0o777)
    forbidden = shared / "outside"
    result = environment.execute({"command": f"printf bad > {shlex.quote(str(forbidden))}"})
    assert result["returncode"] != 0
    assert not forbidden.exists()


def test_read_and_symlink_escape_are_denied(environment):
    secret = environment.workspace.parent / "supervisor-secret"
    secret.write_text("must-not-be-readable")
    secret.chmod(0o644)
    result = environment.execute({"command": f"cat {shlex.quote(str(secret))}"})
    assert result["returncode"] != 0
    assert "must-not-be-readable" not in result["output"]
    result = environment.execute({"command": f"ln -s {shlex.quote(str(secret))} alias && cat alias"})
    assert result["returncode"] != 0
    assert "must-not-be-readable" not in result["output"]


def test_environment_and_supervisor_process_are_private(environment, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-sentinel-not-a-credential")
    code = (
        "import os; assert 'HF_TOKEN' not in os.environ; assert os.getuid() != 0; "
        "assert os.geteuid() == os.getuid(); print('clean')"
    )
    result = environment.execute({"command": "python -c " + shlex.quote(code)})
    assert result == {"output": "clean\n", "returncode": 0}
    result = environment.execute({"command": f"cat /proc/{os.getpid()}/environ"})
    assert result["returncode"] != 0
    assert "test-sentinel-not-a-credential" not in result["output"]


@pytest.mark.parametrize("family", ["AF_INET", "AF_INET6"])
def test_network_sockets_are_denied(environment, family):
    code = f"import socket; socket.socket(socket.{family}, socket.SOCK_STREAM)"
    result = environment.execute({"command": "python -c " + shlex.quote(code)})
    assert result["returncode"] != 0
    assert "PermissionError" in result["output"]


def test_unix_connections_and_namespace_escape_are_denied(environment):
    code = "import socket; socket.socket(socket.AF_UNIX).connect('/tmp/nonexistent-parent-socket')"
    result = environment.execute({"command": "python -c " + shlex.quote(code)})
    assert result["returncode"] != 0
    assert "PermissionError" in result["output"]
    result = environment.execute({"command": "unshare --user --map-root-user true"})
    assert result["returncode"] != 0


@pytest.mark.parametrize("timeout", [False, True])
def test_detached_grandchildren_are_killed_and_reaped(environment, timeout):
    code = """import os, time
r, w = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r)
    os.setsid()
    with open('descendant.pid', 'w') as stream:
        stream.write(str(os.getpid()))
    os.write(w, b'1')
    os.close(w)
    time.sleep(3600)
else:
    os.close(w)
    os.read(r, 1)
    os.close(r)
"""
    if timeout:
        code += "    time.sleep(3600)\n"
    result = environment.execute({"command": "python -c " + shlex.quote(code)}, timeout=2)
    assert result["returncode"] == (124 if timeout else 0), result
    pid = int((environment.workspace / "descendant.pid").read_text())
    assert not Path(f"/proc/{pid}").exists()


def test_submission_uses_the_upstream_exit_protocol(environment):
    with pytest.raises(Submitted) as result:
        environment.execute({"command": "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nfinished\\n'"})
    assert result.value.messages == (
        {"role": "exit", "content": "finished\n", "extra": {"exit_status": "Submitted", "submission": "finished\n"}},
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
