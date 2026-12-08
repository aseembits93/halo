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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
