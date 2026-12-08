"""Bounded JSON/raw-byte transport. Never unpickle a submission's response."""

import array
import json
import socket
import struct

MAX_HEADER = 16384


def read_exact(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise ValueError("submission connection closed before a complete response")
        view = view[count:]
    return data


def send(sock, message, fds=()):
    header = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("protocol header too large")
    prefix = struct.pack("!I", len(header))
    rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))] if fds else []
    sent = sock.sendmsg([prefix], rights)
    sock.sendall(prefix[sent:] + header)


def receive(sock):
    prefix, ancillary, flags, _ = sock.recvmsg(4, socket.CMSG_SPACE(8))
    if not prefix:
        raise ValueError("submission connection closed")
    if len(prefix) < 4:
        prefix += read_exact(sock, 4 - len(prefix))
    size = struct.unpack("!I", prefix)[0]
    if size > MAX_HEADER or flags & socket.MSG_CTRUNC:
        raise ValueError("invalid protocol header")
    descriptors = []
    for level, kind, data in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            descriptors.extend(array.array("i", data))
    message = json.loads(read_exact(sock, size))
    if not isinstance(message, dict):
        raise ValueError("protocol message must be an object")
    return message, descriptors
