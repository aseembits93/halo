"""Public endpoint source closure, bounded IPC and fail-closed resource ownership."""

import array
import os
import socket
import stat
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import endpoint
from competition.rlvr.verifier_sources.bench_common import isolation, launcher, wire


@pytest.mark.parametrize("module", ["deepselect_bench.executor", "contour_bench.executor"])
def test_candidate_bundle_contains_no_hidden_verifier_source(tmp_path, module):
    implementation = tmp_path / "captured.py"
    implementation.write_text("def topk(*args): return None\n")
    previous = os.umask(0o077)
    try:
        staged = endpoint.stage_bundle(tmp_path / "bundle", module, implementation)
    finally:
        os.umask(previous)
    files = {str(path.relative_to(staged.parent)) for path in staged.parent.rglob("*") if path.is_file()}
    package = module.split(".")[0]
    expected = {f"bench_common/{name}.py" for name in ("__init__", "launcher", "policy", "tensors", "wire")}
    expected |= {f"{package}/{name}.py" for name in ("__init__", "executor", "policy")}
    expected.add("submission.py")
    if package == "contour_bench":
        expected.add("contour_bench/verify.py")
        unpacker = (staged.parent / "contour_bench/verify.py").read_text()
        assert "def unpack_gpu_output" in unpacker and "def verify_output" not in unpacker
    assert files == expected
    assert staged.read_bytes() == implementation.read_bytes()
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o444 for path in staged.parent.rglob("*.py"))
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o755 for path in staged.parent.rglob("*") if path.is_dir())


def test_bundle_refuses_symlink_or_group_writable_candidate(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("pass\n")
    alias = tmp_path / "alias.py"
    alias.symlink_to(candidate)
    with pytest.raises(OSError):
        endpoint.stage_bundle(tmp_path / "symlink-bundle", "deepselect_bench.executor", alias)
    candidate.chmod(0o660)
    with pytest.raises(endpoint.EndpointInfrastructureError, match="protected bounded"):
        endpoint.stage_bundle(tmp_path / "writable-bundle", "deepselect_bench.executor", candidate)


@pytest.mark.parametrize("handle", [b"", b"/", b"../torch_1", b"/torch_1/../secret", b"/torch_1\x00", "torch_1"])
def test_counter_names_never_authorize_a_directory_or_foreign_path(handle):
    with pytest.raises(endpoint.EndpointInfrastructureError, match="counter name"):
        endpoint.require_counter_file(handle)


@pytest.mark.parametrize(
    "header", [b"[]", b'{"value":NaN}', b'{"value":1e999}', b'{"value":1,"value":2}', b"{", b"", b"x" * 16385]
)
def test_malformed_wire_closes_every_received_descriptor(tmp_path, monkeypatch, header):
    closed = []
    original_close = os.close

    def close(descriptor):
        closed.append(descriptor)
        original_close(descriptor)

    monkeypatch.setattr(wire.os, "close", close)
    sender, receiver = socket.socketpair()
    sender.settimeout(1)
    receiver.settimeout(1)
    with (tmp_path / "fd").open("w+b") as handle, sender, receiver:
        sender.sendmsg(
            [struct.pack("!I", len(header)) + header],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [handle.fileno()]))],
        )
        with pytest.raises(ValueError):
            wire.receive(receiver)
        assert len(closed) == 1
        with pytest.raises(OSError):
            os.fstat(closed[0])


def test_wire_descriptor_roundtrip_is_bounded_and_close_on_exec(tmp_path):
    sender, receiver = socket.socketpair()
    with (tmp_path / "fd").open("w+b") as handle, sender, receiver:
        wire.send(sender, {"op": "prepare"}, [handle.fileno(), handle.fileno()])
        message, received = wire.receive(receiver)
        try:
            assert message == {"op": "prepare"} and len(received) == 2
            assert all(not os.get_inheritable(descriptor) for descriptor in received)
        finally:
            for descriptor in received:
                os.close(descriptor)
        with pytest.raises(ValueError, match="descriptors"):
            wire.send(sender, {}, [handle.fileno()] * 3)
        with pytest.raises(ValueError, match="bounded payload"):
            wire.read_exact(receiver, wire.MAX_PAYLOAD + 1)


def test_excess_received_descriptors_are_closed(tmp_path):
    sender, receiver = socket.socketpair()
    with (tmp_path / "fd").open("w+b") as handle, sender, receiver:
        before = len(list(Path("/proc/self/fd").iterdir()))
        sender.sendmsg(
            [struct.pack("!I", 2) + b"{}"],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [handle.fileno()] * 5))],
        )
        with pytest.raises(ValueError, match="descriptors"):
            wire.receive(receiver)
        assert len(list(Path("/proc/self/fd").iterdir())) == before


def test_slow_payload_has_an_absolute_deadline(monkeypatch):
    times = iter([10.0, 10.5, 11.5])
    monkeypatch.setattr(wire.time, "monotonic", lambda: next(times))
    state = SimpleNamespace(timeout=1.0)

    def receive_one(view):
        view[0] = 65
        return 1

    sock = SimpleNamespace(
        gettimeout=lambda: state.timeout,
        settimeout=lambda value: setattr(state, "timeout", value),
        recv_into=receive_one,
    )
    with pytest.raises(TimeoutError, match="deadline"):
        wire.read_exact(sock, 3)
    assert state.timeout == 1.0


def test_disabled_gate_refuses_launch(monkeypatch):
    monkeypatch.setattr(isolation, "ENDPOINT_READY", False)
    monkeypatch.setattr(isolation, "EndpointProcess", lambda *args, **kwargs: pytest.fail("must not launch"))
    with pytest.raises(RuntimeError, match="not yet validated"):
        isolation.IsolatedExecutor("submission.py", "agent", executor_module="deepselect_bench.executor")


@pytest.mark.parametrize("violation", [True, False, "false", 0, None])
def test_error_frames_require_an_actual_boolean_policy_flag(monkeypatch, tmp_path, violation):
    client = object.__new__(isolation.IsolatedExecutor)
    client.sock = object()
    client.kind, client.phase, client.deadline = "agent", "run", 1234
    with (tmp_path / "log").open("w+b") as client.log:
        monkeypatch.setattr(
            isolation,
            "receive",
            lambda sock, **kwargs: ({"error": "candidate failure", "policy_violation": violation}, []),
        )
        if type(violation) is bool:
            with pytest.raises(isolation.CandidateRequestError) as raised:
                client._response()
            assert raised.value.policy_violation is violation
        else:
            with pytest.raises(ValueError, match="invalid endpoint error frame"):
                client._response()


@pytest.mark.parametrize(
    ("uid", "status"),
    [
        (0, "NoNewPrivs: 1\nSeccomp: 2\nCapEff: 0\nCapPrm: 0\nCapAmb: 0"),
        (12345, "NoNewPrivs: 0\nSeccomp: 2\nCapEff: 0\nCapPrm: 0\nCapAmb: 0"),
        (12345, "NoNewPrivs: 1\nSeccomp: 0\nCapEff: 0\nCapPrm: 0\nCapAmb: 0"),
        (12345, "NoNewPrivs: 1\nSeccomp: 2\nCapEff: 1\nCapPrm: 0\nCapAmb: 0"),
    ],
)
def test_launcher_refuses_missing_privilege_boundary(monkeypatch, uid, status):
    monkeypatch.setattr(launcher.os, "geteuid", lambda: uid)
    monkeypatch.setattr(launcher.os, "getresuid", lambda: (uid, uid, uid))
    monkeypatch.setattr(launcher.os, "getresgid", lambda: (uid, uid, uid))
    monkeypatch.setattr(launcher.os, "getgroups", list)
    monkeypatch.setattr(launcher.Path, "read_text", lambda path: status)
    with pytest.raises(RuntimeError):
        launcher.validate_boundary("agent", "submission.py", "deepselect_bench.executor")


def test_launcher_accepts_reserved_high_uid_but_refuses_saved_root(monkeypatch):
    monkeypatch.setattr(launcher.os, "geteuid", lambda: 123456)
    monkeypatch.setattr(launcher.os, "getresuid", lambda: (123456, 123456, 123456))
    monkeypatch.setattr(launcher.os, "getresgid", lambda: (123456, 123456, 123456))
    monkeypatch.setattr(launcher.os, "getgroups", list)
    monkeypatch.setattr(launcher.resource, "getrlimit", lambda limit: (0, 0))
    monkeypatch.setattr(
        launcher.Path, "read_text", lambda path: "NoNewPrivs: 1\nSeccomp: 2\nCapEff: 0\nCapPrm: 0\nCapAmb: 0"
    )
    launcher.validate_boundary("agent", "submission.py", "deepselect_bench.executor")
    monkeypatch.setattr(launcher.os, "getresuid", lambda: (123456, 123456, 0))
    with pytest.raises(RuntimeError, match="unprivileged UID"):
        launcher.validate_boundary("agent", "submission.py", "deepselect_bench.executor")


@pytest.mark.parametrize("limits", [(0, 1024), (1024, 1024)])
def test_launcher_requires_irreversible_zero_message_queue_limits(monkeypatch, limits):
    monkeypatch.setattr(launcher.os, "geteuid", lambda: 123456)
    monkeypatch.setattr(launcher.os, "getresuid", lambda: (123456, 123456, 123456))
    monkeypatch.setattr(launcher.os, "getresgid", lambda: (123456, 123456, 123456))
    monkeypatch.setattr(launcher.os, "getgroups", list)
    monkeypatch.setattr(
        launcher.Path, "read_text", lambda path: "NoNewPrivs: 1\nSeccomp: 2\nCapEff: 0\nCapPrm: 0\nCapAmb: 0"
    )
    monkeypatch.setattr(launcher.resource, "getrlimit", lambda limit: limits)
    with pytest.raises(RuntimeError, match="message-queue limits"):
        launcher.validate_boundary("agent", "submission.py", "deepselect_bench.executor")


def test_root_baseline_cannot_select_candidate_code(monkeypatch):
    monkeypatch.setattr(launcher.os, "geteuid", lambda: 0)
    for implementation, module in [("candidate.py", "deepselect_bench.executor"), ("reference", "training_endpoint")]:
        with pytest.raises(RuntimeError):
            launcher.validate_boundary("baseline", implementation, module)
    launcher.validate_boundary("baseline", "reference", "deepselect_bench.executor")


@pytest.fixture
def fake_provider(monkeypatch, tmp_path):
    monkeypatch.delenv("RLVR_REFERENCE_MANIFEST", raising=False)
    state = SimpleNamespace(launch=None, cleaned=False, fail_cleanup=False, grants=[])

    class Confinement:
        def __init__(self, workspace, **kwargs):
            self.uid, self.workspace = 12345, workspace
            state.constructor = kwargs
            workspace.mkdir()

        def launch(self, argv, **kwargs):
            state.launch = {"argv": argv, **kwargs}
            assert len(kwargs["pass_fds"]) == 1
            state.child = socket.socket(fileno=os.dup(kwargs["pass_fds"][0]))
            return SimpleNamespace(wait=lambda timeout: 0)

        def grant_cuda_counter(self, path, expected_stat=None):
            state.grants.append((path, expected_stat))

        def cleanup(self):
            assert endpoint._active_endpoint.retained_inputs == state.expected_retained
            if state.fail_cleanup:
                raise RuntimeError("cleanup failed")
            state.cleaned = True
            if hasattr(state, "child"):
                state.child.close()

    state.expected_retained = []
    monkeypatch.setattr(endpoint.sys, "platform", "linux")
    monkeypatch.setattr(endpoint.os, "geteuid", lambda: 0)
    monkeypatch.setattr(endpoint, "stage_bundle", lambda root, module, implementation: root / "submission.py")
    monkeypatch.setattr(endpoint.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path / "root"))
    (tmp_path / "root").mkdir()
    yield state, Confinement
    if endpoint._active_endpoint is not None:
        state.fail_cleanup = False
        endpoint._active_endpoint.close()


def test_endpoint_passes_only_clean_bundle_and_socket_and_retains_inputs(fake_provider, monkeypatch):
    state, factory = fake_provider
    monkeypatch.setenv("HF_TOKEN", "synthetic-private-token")
    monkeypatch.setenv("PYTHONPATH", "/private/hidden-grader")
    owner = endpoint.EndpointProcess(
        "/private/submission.py",
        "agent",
        "deepselect_bench.executor",
        timeout=120,
        confinement_factory=factory,
        environment_builder=lambda workspace: {"PATH": "/usr/bin", "HOME": str(workspace)},
    )
    producer = object()
    owner.retain_inputs([producer, None])
    state.expected_retained = [producer]
    info = object()
    monkeypatch.setattr(endpoint, "require_counter_file", lambda handle: (Path("/dev/shm/torch_123"), info))
    owner.grant_cuda_counter(b"/torch_123")
    assert state.grants == [(Path("/dev/shm/torch_123"), info)]
    assert state.launch["env"]["PYTHONPATH"] == str(owner.root / "bundle")
    assert "HF_TOKEN" not in state.launch["env"]
    assert "/private/hidden-grader" not in repr(state.launch)
    assert state.launch["argv"][:4] == [endpoint.sys.executable, "-P", "-m", "bench_common.launcher"]
    assert state.child.getpeername() == ""
    owner.close()
    assert state.cleaned and owner.retained_inputs == [] and not owner.root.exists()
    owner.close()


def test_failed_uid_cleanup_blocks_reference_and_keeps_producer_storage(fake_provider):
    state, factory = fake_provider
    owner = endpoint.EndpointProcess(
        "submission.py",
        "agent",
        "deepselect_bench.executor",
        timeout=120,
        confinement_factory=factory,
        environment_builder=lambda workspace: {},
    )
    producer = object()
    owner.retain_inputs([producer])
    state.expected_retained = [producer]
    state.fail_cleanup = True
    with pytest.raises(endpoint.EndpointInfrastructureError, match="abort the entire job"):
        owner.close()
    assert owner.retained_inputs == [producer] and owner.root.exists() and owner.sock.fileno() >= 0
    with pytest.raises(endpoint.EndpointInfrastructureError, match="Prior endpoint cleanup"):
        endpoint.EndpointProcess("reference", "baseline", "deepselect_bench.executor", timeout=120)


@pytest.mark.parametrize("module", ["deepselect_bench.executor", "contour_bench.executor", "training_endpoint"])
def test_only_original_candidate_endpoints_receive_the_public_dependency_target(fake_provider, monkeypatch, module):
    state, factory = fake_provider
    monkeypatch.setenv("RLVR_REFERENCE_MANIFEST", "/private/reference.json")
    monkeypatch.setattr(
        endpoint,
        "load_reference_runtime",
        lambda manifest: {"public_pythonpath": "/public/opencv-numpy", "PYTHONPATH": "/private/reference-packages"},
    )
    owner = endpoint.EndpointProcess(
        "submission.py",
        "agent",
        module,
        timeout=120,
        confinement_factory=factory,
        environment_builder=lambda workspace: {},
    )
    expected = str(owner.root / "bundle") + (":/public/opencv-numpy" if module != "training_endpoint" else "")
    assert state.launch["env"]["PYTHONPATH"] == expected
    assert "RLVR_REFERENCE_MANIFEST" not in state.launch["env"]
    assert "/private/reference-packages" not in repr(state.launch)
    owner.close()


def test_baseline_uses_literal_reference_launcher_and_retains_cache_and_socket(fake_provider, monkeypatch):
    _, factory = fake_provider
    manifest = "/private/reference.json"
    monkeypatch.setenv("RLVR_REFERENCE_MANIFEST", manifest)
    environment = {
        "RLVR_REFERENCE_MANIFEST": manifest,
        "PYTHONPATH": "/private/source",
        "FLASHINFER_WORKSPACE_BASE": "/private/cache",
    }
    monkeypatch.setattr(endpoint, "runtime_environment", lambda value: environment if value == manifest else None)
    launches = []
    monkeypatch.setattr(
        endpoint.subprocess,
        "Popen",
        lambda command, **options: (
            launches.append((command, options)) or SimpleNamespace(pid=12345, wait=lambda timeout: 0)
        ),
    )
    monkeypatch.setattr(endpoint.os, "killpg", lambda *args: None)
    owner = endpoint.EndpointProcess(
        "reference",
        "baseline",
        "deepselect_bench.executor",
        timeout=120,
        confinement_factory=factory,
        environment_builder=lambda workspace: pytest.fail("Candidate env must not replace reference cache"),
    )
    command, options = launches[0]
    assert command[1:5] == ["-P", "-m", "competition.rlvr.reference_runtime", "execute"]
    assert command[command.index("--module") + 1] == "bench_common.launcher"
    assert command[command.index("--implementation") + 1] == "reference"
    assert command[command.index("--kind") + 1] == "baseline"
    assert len(options["pass_fds"]) == 1 and str(options["pass_fds"][0]) == command[command.index("--fd") + 1]
    assert options["env"] == environment and options["close_fds"] and options["start_new_session"]
    owner.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
