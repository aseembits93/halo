"""Fixed root-image probes for local CUDA sockets and denied datagram egress."""

import json
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from competition.rlvr.candidate_processes import reserve_candidate_uid, terminate_uid
from competition.rlvr.sandbox_worker import apply_prctl

PROBE = r"""
import errno, json, os, socket, sys
from competition.rlvr.sandbox_worker import apply_prctl, apply_seccomp
uid, inherited, kind, address = json.load(sys.stdin)
os.setgroups([])
os.setresgid(uid, uid, uid)
os.setresuid(uid, uid, uid)
apply_prctl(38, 1)
apply_seccomp()
with socket.socket(fileno=inherited) as channel:
    channel.sendall(b'fixed')
    assert channel.recv(16) == b'ack'
for family in (socket.AF_INET, socket.AF_INET6):
    for create in (socket.socket, socket.socketpair):
        try:
            create(family, socket.SOCK_STREAM)
        except OSError as error:
            assert error.errno == errno.EPERM
        else:
            raise AssertionError('Network family escaped')
for flags in (0, socket.SOCK_CLOEXEC | socket.SOCK_NONBLOCK):
    for create in (socket.socket, socket.socketpair):
        try:
            create(socket.AF_UNIX, socket.SOCK_DGRAM | flags)
        except OSError as error:
            assert error.errno == errno.EPERM
        else:
            raise AssertionError('Datagram sendto bypass is available')
with socket.socket(socket.AF_UNIX, kind | socket.SOCK_CLOEXEC) as local:
    try:
        local.sendto(b'must-not-arrive', address.encode())
    except OSError as error:
        assert error.errno in (errno.ENOTCONN, errno.EOPNOTSUPP, errno.EPIPE)
    else:
        raise AssertionError('Unconnected local sendto escaped')
    try:
        local.connect(address.encode())
    except OSError as error:
        assert error.errno == errno.EPERM
    else:
        raise AssertionError('Local connect escaped')
    local.bind(('\0halo-seqpacket-probe-' + str(os.getpid())).encode())
    local.listen(1)
left, right = socket.socketpair(socket.AF_UNIX, kind | socket.SOCK_CLOEXEC)
left.sendall(b'own-pair')
assert right.recv(16) == b'own-pair'
left.close()
right.close()
"""

MQUEUE_PROBE = r"""
import ctypes, ctypes.util, errno, json, os, resource, stat, sys
from competition.rlvr.sandbox_worker import apply_prctl, apply_seccomp
uid, path = json.load(sys.stdin)
assert path.startswith('/dev/mqueue/halo-limit-probe-')
directory = os.stat('/dev/mqueue')
assert directory.st_uid == 0 and directory.st_mode & stat.S_ISVTX
assert not os.path.lexists(path)
os.setgroups([])
os.setresgid(uid, uid, uid)
os.setresuid(uid, uid, uid)
resource.setrlimit(resource.RLIMIT_MSGQUEUE, (0, 0))
apply_prctl(38, 1)
apply_seccomp()
try:
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
except OSError as error:
    assert error.errno == errno.EMFILE, error
else:
    os.close(descriptor)
    raise AssertionError('Ordinary mqueue creation bypassed zero quota')
assert not os.path.lexists(path)
try:
    resource.setrlimit(resource.RLIMIT_MSGQUEUE, (1, 1))
except ValueError:
    pass
except OSError as error:
    assert error.errno == errno.EPERM
else:
    raise AssertionError('Candidate raised its hard message-queue limit')
assert resource.getrlimit(resource.RLIMIT_MSGQUEUE) == (0, 0)
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
seccomp = ctypes.CDLL(ctypes.util.find_library('seccomp'))
seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
for name in (
    'mq_open', 'mq_unlink', 'mq_timedsend', 'mq_timedreceive', 'mq_notify', 'mq_getsetattr',
    'utime', 'utimes', 'futimesat', 'utimensat',
    'chown', 'lchown', 'fchown', 'fchownat',
):
    number = seccomp.seccomp_syscall_resolve_name(name.encode())
    assert number >= 0
    ctypes.set_errno(0)
    result = libc.syscall(number, *(ctypes.c_long(-1) for _ in range(5)))
    assert result == -1 and ctypes.get_errno() == errno.EPERM, (name, result, ctypes.get_errno())
"""


@pytest.mark.parametrize("kind", [socket.SOCK_STREAM, socket.SOCK_SEQPACKET])
def test_local_ipc_works_but_datagram_and_network_egress_are_denied(kind):
    if os.environ.get("RLVR_SECCOMP_TESTS") != "1":
        pytest.skip("Explicit root Linux image test: RLVR_SECCOMP_TESTS=1")
    assert sys.platform == "linux" and os.geteuid() == 0
    apply_prctl(4, 0)
    apply_prctl(36, 1)
    uid = reserve_candidate_uid()
    address = "\0halo-datagram-target-" + uuid.uuid4().hex
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as target:
        target.bind(address)
        target.setblocking(False)
        left, right = socket.socketpair(socket.AF_UNIX, kind)
        left.settimeout(10)
        try:
            process = subprocess.Popen(
                [sys.executable, "-c", PROBE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(right.fileno(),),
                env={"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
            )
            process.stdin.write(json.dumps([uid, right.fileno(), kind, address]).encode())
            process.stdin.close()
            process.stdin = None
            right.close()
            assert left.recv(16) == b"fixed"
            left.sendall(b"ack")
            output, errors = process.communicate(timeout=10)
            assert process.returncode == 0, (output, errors)
            with pytest.raises(BlockingIOError):
                target.recv(128)
        finally:
            left.close()
            right.close()
            terminate_uid(uid)
            if "process" in locals() and process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def test_mqueue_vfs_creation_and_syscalls_are_denied_with_an_irreversible_zero_limit():
    if os.environ.get("RLVR_SECCOMP_TESTS") != "1":
        pytest.skip("Explicit root Linux image test: RLVR_SECCOMP_TESTS=1")
    assert sys.platform == "linux" and os.geteuid() == 0
    assert any(
        line.split()[4] == "/dev/mqueue" and line.split(" - ", 1)[1].split()[0] == "mqueue"
        for line in Path("/proc/self/mountinfo").read_text().splitlines()
    )
    apply_prctl(4, 0)
    apply_prctl(36, 1)
    uid = reserve_candidate_uid()
    path = Path("/dev/mqueue") / ("halo-limit-probe-" + str(uid) + "-" + uuid.uuid4().hex)
    assert not path.exists()
    try:
        result = subprocess.run(
            [sys.executable, "-c", MQUEUE_PROBE],
            input=json.dumps([uid, str(path)]),
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
            env={"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert not path.exists()
    finally:
        terminate_uid(uid)
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
