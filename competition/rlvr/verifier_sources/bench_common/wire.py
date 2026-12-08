"""Bounded JSON/raw-byte transport. Never unpickle a submission's response."""

import array
import json
import math
import os
import socket
import struct
import time

MAX_HEADER = 16384
MAX_PAYLOAD = 2**31
MAX_DESCRIPTORS = 2


def _remaining_timeout(sock, deadline):
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("submission transport exceeded its absolute deadline")
        sock.settimeout(remaining)


def read_exact(sock, size, *, deadline=None):
    if type(size) is not int or not 0 <= size <= MAX_PAYLOAD:
        raise ValueError("invalid bounded payload size")
    timeout = sock.gettimeout()
    if deadline is None and timeout is not None:
        deadline = time.monotonic() + timeout
    try:
        data = bytearray(size)
        view = memoryview(data)
        while view:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("submission response timed out at its deadline")
                sock.settimeout(remaining)
            count = sock.recv_into(view)
            if not count:
                raise ValueError("submission connection closed before a complete response")
            view = view[count:]
        return data
    finally:
        sock.settimeout(timeout)


def send(sock, message, fds=(), *, deadline=None):
    if not isinstance(message, dict):
        raise ValueError("protocol message must be an object")
    fds = tuple(fds)
    if len(fds) > MAX_DESCRIPTORS or any(type(fd) is not int or fd < 0 for fd in fds):
        raise ValueError("invalid protocol descriptors")
    header = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("protocol header too large")
    prefix = struct.pack("!I", len(header))
    rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))] if fds else []
    timeout = sock.gettimeout()
    try:
        _remaining_timeout(sock, deadline)
        sent = sock.sendmsg([prefix], rights)
        if not sent:
            raise ValueError("submission connection closed while sending a frame")
        _remaining_timeout(sock, deadline)
        sock.sendall(prefix[sent:] + header)
    finally:
        sock.settimeout(timeout)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate protocol field")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("non-finite protocol number")


def _finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite protocol number")
    return number


def receive(sock, *, deadline=None):
    timeout = sock.gettimeout()
    if deadline is None and timeout is not None:
        deadline = time.monotonic() + timeout
    descriptors = []
    try:
        _remaining_timeout(sock, deadline)
        prefix, ancillary, flags, _ = sock.recvmsg(
            4, socket.CMSG_SPACE(MAX_DESCRIPTORS * array.array("i").itemsize), getattr(socket, "MSG_CMSG_CLOEXEC", 0)
        )
        invalid_ancillary = False
        for level, kind, data in ancillary:
            if level != socket.SOL_SOCKET or kind != socket.SCM_RIGHTS:
                invalid_ancillary = True
                continue
            values = array.array("i")
            remainder = len(data) % values.itemsize
            values.frombytes(data[: len(data) - remainder])
            descriptors.extend(values)
            invalid_ancillary |= bool(remainder)
        for descriptor in descriptors:
            os.set_inheritable(descriptor, False)
        if invalid_ancillary or len(descriptors) > MAX_DESCRIPTORS or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
            raise ValueError("invalid protocol descriptors")
        if not prefix:
            raise ValueError("submission connection closed")
        if len(prefix) < 4:
            prefix += read_exact(sock, 4 - len(prefix), deadline=deadline)
        size = struct.unpack("!I", prefix)[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("invalid protocol header")
        message = json.loads(
            read_exact(sock, size, deadline=deadline),
            object_pairs_hook=_object,
            parse_constant=_reject_constant,
            parse_float=_finite_number,
        )
        if not isinstance(message, dict):
            raise ValueError("protocol message must be an object")
        return message, descriptors
    except BaseException:
        for descriptor in descriptors:
            os.close(descriptor)
        raise
    finally:
        sock.settimeout(timeout)
