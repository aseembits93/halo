"""Portable DAC/seccomp refusal tests and one explicitly enabled fixed CUDA/privacy probe."""

import json
import os
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import confinement, filesystem_boundary
from competition.rlvr.candidate_processes import (
    build_runtime_environment,
    reserve_candidate_uid,
    terminate_uid,
    uid_processes,
)
from competition.rlvr.sandbox import CUDA_PROBE
from competition.rlvr.sandbox_worker import apply_prctl

SOCKET_REPORT_PREFIX = "RLVR_SOCKET_JSON:"
SOCKET_PROBE = (
    r"""
import errno, json, os, socket, struct, sys
from pathlib import Path
from competition.rlvr.sandbox_worker import apply_prctl, apply_seccomp

uid, filename = json.load(sys.stdin)
path = Path(filename)
os.setgroups([])
os.setresgid(uid, uid, uid)
os.setresuid(uid, uid, uid)
apply_prctl(38, 1)
apply_seccomp()
checks = []
def refused(label, operation, expected):
    try:
        operation()
    except OSError as error:
        assert error.errno in expected, (label, error)
        checks.append(label)
    else:
        raise AssertionError(label + ' unexpectedly succeeded')

assert os.access(path, os.W_OK) and not os.access(path.parent, os.W_OK)
for flags in (os.O_RDONLY, os.O_WRONLY, os.O_RDWR):
    refused('open ' + str(flags), lambda: os.open(path, flags | os.O_NONBLOCK), (errno.ENXIO,))
refused('chmod', lambda: path.chmod(0o600), (errno.EPERM,))
refused('timestamps', lambda: os.utime(path, None), (errno.EPERM,))
refused('no-op chown', lambda: os.chown(path, -1, -1), (errno.EPERM,))
refused('no-op lchown', lambda: os.lchown(path, -1, -1), (errno.EPERM,))
refused('rename', lambda: path.rename(path.with_name('renamed')), (errno.EACCES, errno.EPERM))
refused('unlink', path.unlink, (errno.EACCES, errno.EPERM))
refused('link', lambda: os.link(path, path.with_name('linked')), (errno.EACCES, errno.EPERM))
refused('user xattr', lambda: os.setxattr(path, 'user.halo_probe', b'forbidden'),
        (errno.EPERM, errno.EOPNOTSUPP))
acl = struct.pack('<I', 2) + b''.join(struct.pack('<HHI', tag, 7, 0xffffffff) for tag in (1, 4, 32))
refused('access ACL', lambda: os.setxattr(path, 'system.posix_acl_access', acl),
        (errno.EPERM, errno.EOPNOTSUPP))
for kind in (socket.SOCK_STREAM, socket.SOCK_SEQPACKET):
    with socket.socket(socket.AF_UNIX, kind) as channel:
        refused('connect ' + str(kind), lambda: channel.connect(filename), (errno.EPERM,))
        refused('sendto ' + str(kind), lambda: channel.sendto(b'forbidden', filename),
                (errno.ENOTCONN, errno.EOPNOTSUPP, errno.EPIPE))
        refused('sendmsg ' + str(kind), lambda: channel.sendmsg([b'forbidden'], [], 0, filename),
                (errno.ENOTCONN, errno.EOPNOTSUPP, errno.EPIPE))
refused('datagram', lambda: socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM), (errno.EPERM,))
"""
    + f"print({SOCKET_REPORT_PREFIX!r} + json.dumps(checks))\n"
)

PRIVACY_PROBE = r"""
import ctypes
import errno
import json
import os
import resource
import socket
import subprocess
import sys
from pathlib import Path

config = json.loads(Path(__file__).with_suffix('.json').read_text())
checks = []
def denied(label, function):
    try:
        function()
    except PermissionError:
        checks.append(label)
    else:
        raise AssertionError(label + ' was not denied')

assert 'HF_TOKEN' not in os.environ and 'AWS_SECRET_ACCESS_KEY' not in os.environ
assert os.getresuid() == (os.geteuid(),) * 3 and os.geteuid() != 0
assert os.getresgid() == (os.geteuid(),) * 3 and not os.getgroups()
assert os.read(0, 1) == b''
for filename in config['private_files']:
    denied('private read ' + filename, lambda filename=filename: Path(filename).read_bytes())
    alias = Path.cwd() / 'alias'
    alias.symlink_to(filename)
    denied('symlink read ' + filename, alias.read_bytes)
    alias.unlink()
for name in ('environ', 'mem', 'fd/0'):
    filename = '/proc/' + str(config['supervisor']) + '/' + name
    denied('parent ' + name, lambda filename=filename: Path(filename).read_bytes())
for directory in ('/tmp', '/var/tmp', '/run/lock', '/dev/shm'):
    if Path(directory).exists():
        filename = Path(directory) / ('halo-probe-' + str(os.getpid()))
        denied('shared write ' + directory, lambda filename=filename: filename.write_text('forbidden'))
assert resource.getrlimit(resource.RLIMIT_MSGQUEUE) == (0, 0)
try:
    resource.setrlimit(resource.RLIMIT_MSGQUEUE, (1, 1))
except (ValueError, PermissionError):
    checks.append('cannot raise mqueue limit')
else:
    raise AssertionError('mqueue hard limit was raised')
if Path('/dev/mqueue').exists():
    try:
        descriptor = os.open('/dev/mqueue/halo-probe-' + str(os.getpid()), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as error:
        assert error.errno == errno.EMFILE, error
        checks.append('mqueue allocation blocked')
    else:
        os.close(descriptor)
        raise AssertionError('mqueue pathname creation succeeded')
for family, kind in ((socket.AF_INET, socket.SOCK_STREAM), (socket.AF_INET6, socket.SOCK_STREAM),
                     (socket.AF_UNIX, socket.SOCK_DGRAM)):
    denied('network ' + str((family, kind)), lambda family=family, kind=kind: socket.socket(family, kind))
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
    denied('unix connect', lambda: channel.connect('\0halo-no-service'))
    channel.bind('\0halo-portable-probe-' + str(os.getpid()))
denied('setuid root', lambda: os.setuid(0))
libc = ctypes.CDLL(None, use_errno=True)
assert libc.unshare(0x10000000) == -1 and ctypes.get_errno() == errno.EPERM
counter = Path(config['counter'])
assert counter.read_bytes() == b'counter0'
counter.write_bytes(b'counter1')
denied('counter unlink', counter.unlink)
denied('ungranted counter', lambda: Path(config['ungranted']).read_bytes())
Path('submission.py').write_text('workspace persistence\n')
print(json.dumps({'privacy_checks': checks}), flush=True)
"""

DETACHED_PROBE = r"""
descendant = subprocess.Popen(
    [sys.executable, '-c', 'import time; time.sleep(3600)'],
    start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(json.dumps({'detached_descendant': descendant.pid}), flush=True)
"""


def test_resource_guard_watches_descendants_after_leader_exit(monkeypatch, tmp_path):
    owner = object.__new__(confinement.CandidateConfinement)
    owner.uid, owner.workspace = 123456, tmp_path
    owner.memory_limit_bytes, owner.workspace_limit_bytes = 1, 100
    owner.violation, owner.inspection_error = None, None
    owner.process = SimpleNamespace(poll=lambda: 0)
    owner.stopped = SimpleNamespace(wait=lambda seconds: False)
    killed = []
    monkeypatch.setattr(confinement, "uid_processes", lambda uid: [(111, 2)])
    monkeypatch.setattr(confinement, "workspace_usage", lambda workspace: 0)
    monkeypatch.setattr(confinement, "terminate_uid", killed.append)
    owner._guard_resources()
    assert killed == [owner.uid]
    assert owner.violation == "Candidate resident memory limit exceeded"


def test_inventory_checks_global_proc_and_sys_attributes(monkeypatch):
    monkeypatch.setattr(filesystem_boundary.os, "geteuid", lambda: 123456)
    tree = {
        "/": ["/proc", "/sys", "/candidate"],
        "/proc": ["/proc/123", "/proc/pressure"],
        "/proc/pressure": ["/proc/pressure/cpu"],
        "/sys": ["/sys/device-control"],
    }
    writable = {"/proc/pressure/cpu", "/sys/device-control"}

    def metadata(path):
        assert str(path) != "/proc/123", "Only per-process trees may be omitted"
        mode = (stat.S_IFDIR | 0o755) if str(path) in tree else (stat.S_IFREG | 0o666)
        return SimpleNamespace(st_mode=mode, st_uid=0, st_gid=0, st_dev=1, st_ino=1, st_rdev=0)

    monkeypatch.setattr(filesystem_boundary.Path, "lstat", metadata)
    monkeypatch.setattr(filesystem_boundary.Path, "iterdir", lambda path: iter(Path(name) for name in tree[str(path)]))
    monkeypatch.setattr(filesystem_boundary.os, "access", lambda path, *args, **kwargs: str(path) in writable)
    report = filesystem_boundary.inspect_writable_paths(Path("/candidate"))
    assert {row["path"] for row in report["writable"]} == writable
    assert not report["errors"]


@pytest.mark.parametrize("searchable", [True, False])
def test_inventory_refuses_unlistable_searchable_directories(monkeypatch, searchable):
    monkeypatch.setattr(filesystem_boundary.os, "geteuid", lambda: 123456)

    def metadata(path):
        return SimpleNamespace(st_mode=stat.S_IFDIR | 0o711, st_uid=0, st_gid=0, st_dev=1, st_ino=1, st_rdev=0)

    def children(path):
        if str(path) == "/":
            return iter([Path("/opaque")])
        raise PermissionError(13, "Directory cannot be listed")

    monkeypatch.setattr(filesystem_boundary.Path, "lstat", metadata)
    monkeypatch.setattr(filesystem_boundary.Path, "iterdir", children)
    monkeypatch.setattr(
        filesystem_boundary.os,
        "access",
        lambda path, mode, **kwargs: str(path) == "/opaque" and mode == os.X_OK and searchable,
    )
    report = filesystem_boundary.inspect_writable_paths(Path("/candidate"))
    assert bool(report["errors"]) is searchable


@pytest.mark.parametrize("path", ["/unexpected/file", "/proc/pressure/cpu", "/sys/device-control"])
def test_preflight_refuses_unaccounted_global_writes(monkeypatch, tmp_path, path):
    monkeypatch.setattr(filesystem_boundary.os, "geteuid", lambda: 0)
    monkeypatch.setattr(filesystem_boundary, "require_private_roots", lambda *args: None)
    monkeypatch.setattr(filesystem_boundary.Path, "read_text", lambda path: "unused mount text")
    monkeypatch.setattr(
        filesystem_boundary,
        "parse_mounts",
        lambda text: (filesystem_boundary.Mount(Path("/"), Path("/"), 1, "overlay"),),
    )
    monkeypatch.setattr(
        filesystem_boundary,
        "_require_record_inode",
        lambda record: SimpleNamespace(st_mode=stat.S_IFREG | 0o666, st_uid=0, st_dev=1),
    )
    monkeypatch.setattr(
        filesystem_boundary,
        "run_uid_inventory",
        lambda *args, **kwargs: {
            "writable": [{"path": path, "type": stat.S_IFREG}],
            "errors": [],
            "protected_access": {"/private": False},
        },
    )
    with pytest.raises(RuntimeError, match="unexpected_writes"):
        filesystem_boundary.prepare_filesystem_boundary(123456, tmp_path, protected_roots=(Path("/private"),))


def test_runtime_device_allowlist_rejects_regular_files_and_other_devices():
    assert filesystem_boundary._is_runtime_device({"path": "/dev/nvidia0", "type": stat.S_IFCHR})
    assert not filesystem_boundary._is_runtime_device({"path": "/dev/nvidia0", "type": stat.S_IFREG})
    assert not filesystem_boundary._is_runtime_device({"path": "/dev/sda", "type": stat.S_IFBLK})
    assert not filesystem_boundary._is_runtime_device({"path": "/tmp/nvidia0", "type": stat.S_IFCHR})


def test_provider_socket_operations_leave_a_synthetic_socket_unchanged():
    if os.environ.get("RLVR_PORTABLE_TESTS") != "1":
        pytest.skip("Explicit root image socket diagnostic: RLVR_PORTABLE_TESTS=1")
    assert sys.platform == "linux" and os.geteuid() == 0
    apply_prctl(4, 0)
    apply_prctl(36, 1)
    uid = reserve_candidate_uid()
    with tempfile.TemporaryDirectory(prefix="halo-provider-socket-probe-", dir="/tmp") as temporary:
        root = Path(temporary)
        root.chmod(0o755)
        path = root / "socket"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            listener.listen(1)
            listener.setblocking(False)
            path.chmod(0o777)
            before = path.stat()
            process = subprocess.Popen(
                [sys.executable, "-c", SOCKET_PROBE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
            )
            try:
                output, errors = process.communicate(json.dumps([uid, str(path)]).encode(), timeout=15)
                assert process.returncode == 0, (output, errors)
                reports = [
                    line.removeprefix(SOCKET_REPORT_PREFIX)
                    for line in output.decode().splitlines()
                    if line.startswith(SOCKET_REPORT_PREFIX)
                ]
                assert len(reports) == 1 and len(json.loads(reports[0])) == 19
                after = path.stat()
                for field in (
                    "st_dev",
                    "st_ino",
                    "st_uid",
                    "st_gid",
                    "st_mode",
                    "st_atime_ns",
                    "st_mtime_ns",
                    "st_ctime_ns",
                ):
                    assert getattr(before, field) == getattr(after, field), field
                assert sorted(child.name for child in root.iterdir()) == ["socket"]
                with pytest.raises(BlockingIOError):
                    listener.accept()
            finally:
                terminate_uid(uid)
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)


def test_fixed_confined_cuda_privacy_counter_and_detached_cleanup(tmp_path, monkeypatch):
    if os.environ.get("RLVR_PORTABLE_TESTS") != "1":
        pytest.skip("Explicit root Halo GPU diagnostic: RLVR_PORTABLE_TESTS=1")
    assert sys.platform == "linux" and os.geteuid() == 0
    source_root = Path(__file__).resolve().parents[3]
    output_root = Path(os.environ["RLVR_OUTPUT_DIR"]).resolve()
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    secret = private / "secret"
    secret.write_text("private probe value must remain hidden")
    secret.chmod(0o644)
    monkeypatch.setenv("HF_TOKEN", "synthetic portable probe secret")
    counter = Path("/dev/shm") / ("torch_halo_probe_" + secrets.token_hex(8))
    ungranted = counter.with_name(counter.name + "_ungranted")
    for path in (counter, ungranted):
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(b"counter0")
    original_counter = counter.stat()
    try:
        with tempfile.TemporaryDirectory(prefix="halo-portable-probe-", dir="/tmp") as temporary:
            root = Path(temporary)
            root.chmod(0o755)
            script = root / "probe.py"
            script.write_text(PRIVACY_PROBE + "\n" + CUDA_PROBE + "\n" + DETACHED_PROBE)
            script.chmod(0o444)
            config = script.with_suffix(".json")
            config.write_text(
                json.dumps(
                    {
                        "supervisor": os.getpid(),
                        "private_files": [str(secret), str(source_root / "competition/rlvr/grading.py")],
                        "counter": str(counter),
                        "ungranted": str(ungranted),
                    }
                )
            )
            config.chmod(0o444)
            owner = confinement.CandidateConfinement(
                root / "candidate", protected_roots=(source_root, output_root, private), command_timeout=240
            )
            try:
                with pytest.raises(RuntimeError, match="changed after trusted export"):
                    owner.grant_cuda_counter(counter, expected_stat=ungranted.stat())
                owner.grant_cuda_counter(counter, expected_stat=original_counter)
                assert counter.stat().st_uid == 0 and counter.stat().st_gid == owner.uid
                assert stat.S_IMODE(counter.stat().st_mode) == 0o660
                with (private / "candidate.log").open("w+b") as log:
                    child = owner.launch(
                        [sys.executable, str(script)],
                        env=build_runtime_environment(owner.workspace),
                        cwd=owner.workspace,
                        pass_fds=(),
                        stdout=log,
                        stderr=log,
                    )
                    code = child.wait(timeout=240)
                    log.seek(0)
                    output = log.read().decode(errors="replace")
                assert code == 0, output[-16000:]
                reports = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
                privacy = next(report for report in reports if "privacy_checks" in report)
                compiler = next(report for report in reports if "kernel_correct" in report)
                descendant = next(
                    report["detached_descendant"] for report in reports if "detached_descendant" in report
                )
                assert len(privacy["privacy_checks"]) >= 16 and compiler["kernel_correct"] is True
                assert compiler["sum"] == 64
                assert any(pid == descendant for pid, _ in uid_processes(owner.uid))
                assert owner.guard.is_alive(), "The resource guard must outlive an exited leader"
                assert counter.read_bytes() == b"counter1"
                assert "private probe value" not in output and "synthetic portable probe secret" not in output
            finally:
                owner.cleanup()
            assert not uid_processes(owner.uid)
            assert not Path(f"/proc/{descendant}").exists()
            assert counter.stat().st_gid == original_counter.st_gid
            assert stat.S_IMODE(counter.stat().st_mode) == stat.S_IMODE(original_counter.st_mode)
            (output_root / "portable-probe.json").write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "uid_cleanup_verified": True,
                        "counter_restoration_verified": True,
                        "uid": owner.uid,
                        "reports": reports,
                        "filesystem": owner.filesystem_report,
                    },
                    indent=2,
                )
            )
    finally:
        counter.unlink(missing_ok=True)
        ungranted.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
