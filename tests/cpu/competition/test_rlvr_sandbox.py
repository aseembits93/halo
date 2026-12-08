"""Filesystem, credential, network, and descendant-isolation probes for the root image."""

import os
import shlex
import tempfile
from pathlib import Path

import pytest
from minisweagent.exceptions import Submitted

from competition.rlvr.candidate_processes import build_runtime_environment, uid_processes, validate_workspace
from competition.rlvr.sandbox import CommandEnvironment


@pytest.fixture(scope="module")
def environment():
    if os.environ.get("RLVR_SANDBOX_TESTS") != "1":
        pytest.skip("Run explicitly in the root Linux image with RLVR_SANDBOX_TESTS=1")
    assert os.geteuid() == 0
    with tempfile.TemporaryDirectory(prefix="halo-confinement-", dir="/tmp") as temporary:
        root = Path(temporary)
        root.chmod(0o755)
        private_source, private_output = root / "private-source", root / "private-output"
        for directory in (private_source, private_output):
            directory.mkdir(mode=0o700)
            secret = directory / "supervisor-secret"
            secret.write_text("must-not-be-readable")
            secret.chmod(0o644)
        instance = CommandEnvironment(
            root / "candidate",
            command_timeout=10,
            protected_roots=(
                Path(__file__).resolve().parents[3],
                Path(os.environ["RLVR_OUTPUT_DIR"]).resolve(),
                private_source,
                private_output,
            ),
        )
        try:
            yield instance
        finally:
            instance.cleanup()
            instance.cleanup()
            assert instance.closed and not uid_processes(instance.uid)
            assert not instance.owner.filesystem_boundary.acl.entries


def test_workspace_rejects_existing_directory(tmp_path):
    with pytest.raises(ValueError, match="new absolute"):
        validate_workspace(tmp_path)


def test_workspace_rejects_symlink_ancestor(tmp_path):
    (tmp_path / "actual").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "actual", target_is_directory=True)
    with pytest.raises(ValueError, match="without symlinks"):
        validate_workspace(tmp_path / "alias" / "candidate")


def test_portable_preflight_refuses_a_public_protected_root(environment):
    workspace = environment.workspace.parent / "refused-candidate"
    with pytest.raises(RuntimeError, match="requires a root-owned mode-0700 ancestor"):
        CommandEnvironment(workspace, protected_roots=(Path("/usr"),))
    assert not workspace.exists()


def test_runtime_environment_does_not_forward_host_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-sentinel-not-a-credential")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-sentinel-not-a-credential")
    child = build_runtime_environment(tmp_path)
    assert "HF_TOKEN" not in child
    assert "AWS_SECRET_ACCESS_KEY" not in child
    assert child["HOME"] == str(tmp_path / ".home")
    assert child["TMPDIR"] == str(tmp_path / ".tmp")


def test_workspace_files_persist_but_commands_cannot_write_outside(environment):
    owner = environment.owner
    uid = environment.uid
    lease = owner.filesystem_boundary
    first = environment.execute({"command": "printf complete > submission.py"})
    assert first["returncode"] == 0, first
    assert owner.process is owner.guard is None and not uid_processes(uid)
    assert not owner.closed and lease.acl.entries
    second = environment.execute({"command": "cat submission.py"})
    assert second == {"output": "complete", "returncode": 0}
    assert owner.filesystem_boundary is lease and environment.uid == uid
    forbidden = Path("/tmp") / f"halo-forbidden-command-{uid}"
    assert not forbidden.exists()
    result = environment.execute({"command": f"printf bad > {shlex.quote(str(forbidden))}"})
    assert result["returncode"] != 0
    assert not forbidden.exists()


@pytest.mark.parametrize("directory", ["private-source", "private-output"])
def test_read_and_symlink_escape_are_denied(environment, directory):
    secret = environment.workspace.parent / directory / "supervisor-secret"
    result = environment.execute({"command": f"cat {shlex.quote(str(secret))}"})
    assert result["returncode"] != 0
    assert "must-not-be-readable" not in result["output"]
    result = environment.execute({"command": f"ln -sf {shlex.quote(str(secret))} alias && cat alias"})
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
    assert not uid_processes(environment.uid)


def test_output_overflow_is_bounded_and_next_command_reuses_the_lease(environment):
    result = environment.execute({"command": "python -c " + shlex.quote("print('x' * 100000)")})
    assert result["returncode"] == 124
    assert "Command output limit exceeded" in result["output"]
    assert len(result["output"]) < environment.output_limit_bytes + 200
    assert not uid_processes(environment.uid)
    assert environment.execute({"command": "printf next"}) == {"output": "next", "returncode": 0}


def test_short_command_workspace_overflow_is_reported_after_process_cleanup(environment):
    previous = environment.workspace_limit_bytes
    environment.workspace_limit_bytes = 1
    try:
        result = environment.execute({"command": "printf more > over-quota"})
    finally:
        environment.workspace_limit_bytes = previous
    assert result["returncode"] == 124
    assert "Sandbox workspace limit exceeded" in result["output"]
    assert not uid_processes(environment.uid)


@pytest.mark.parametrize("action", ["echo wrong", {}, {"command": "true", "other": 1}, {"command": "a\x00b"}])
def test_command_shape_is_strict(environment, action):
    with pytest.raises(ValueError):
        environment.execute(action)


def test_cwd_cannot_escape_by_parent_or_symlink(environment):
    outside = environment.workspace / "outside-directory"
    outside.symlink_to(environment.workspace.parent, target_is_directory=True)
    for cwd in ("..", str(environment.workspace.parent), "outside-directory"):
        with pytest.raises(ValueError, match="inside the workspace"):
            environment.execute({"command": "true"}, cwd=cwd)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
