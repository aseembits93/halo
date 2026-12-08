"""Enter the public endpoint only after the fresh confinement exec has completed."""

import argparse
import os
import resource
import socket
import sys
from importlib import import_module
from pathlib import Path

import torch

from .wire import send

EXECUTOR_MODULES = ("deepselect_bench.executor", "contour_bench.executor", "training_endpoint")


def announce_runtime(sock):
    """Establish the fixed CUDA runtime before any submitted module is imported."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The trusted endpoint runtime requires exactly one available CUDA GPU")
    torch.cuda.init()
    torch.cuda.synchronize()
    send(sock, {"runtime_ready": True})


def validate_boundary(kind, implementation, executor_module):
    """Refuse privileged candidate imports and arbitrary trusted-baseline implementations."""
    if executor_module not in EXECUTOR_MODULES:
        raise RuntimeError("Unsupported verifier endpoint")
    if kind == "baseline":
        if os.geteuid() != 0 or implementation != "reference" or executor_module == "training_endpoint":
            raise RuntimeError("Trusted baseline requires root and one literal packaged reference")
        return
    uid = os.geteuid()
    if (
        kind != "agent"
        or implementation == "reference"
        or uid == 0
        or os.getresuid() != (uid, uid, uid)
        or os.getresgid() != (uid, uid, uid)
        or os.getgroups()
    ):
        raise RuntimeError("Candidate endpoint requires a dedicated unprivileged UID")
    fields = {
        key: value.strip()
        for key, value in (
            line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line
        )
    }
    if fields.get("NoNewPrivs") != "1" or fields.get("Seccomp") != "2":
        raise RuntimeError("Candidate endpoint requires no-new-privileges and an installed seccomp filter")
    if any(int(fields.get(key, "1"), 16) for key in ("CapEff", "CapPrm", "CapAmb")):
        raise RuntimeError("Candidate endpoint must have no process capabilities")
    if resource.getrlimit(resource.RLIMIT_MSGQUEUE) != (0, 0):
        raise RuntimeError("Candidate endpoint requires zero soft and hard POSIX message-queue limits")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executor-module", required=True, choices=EXECUTOR_MODULES)
    parser.add_argument("--kind", required=True, choices=("agent", "baseline"))
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args()
    validate_boundary(args.kind, args.implementation, args.executor_module)
    if args.fd < 3:
        raise RuntimeError("Endpoint requires one explicitly inherited socket descriptor")
    channel = socket.socket(fileno=args.fd)
    try:
        if (
            channel.family != socket.AF_UNIX
            or channel.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM
        ):
            raise RuntimeError("Endpoint transport must be a connected Unix stream")
        channel.getpeername()
        os.set_inheritable(args.fd, False)
    finally:
        channel.detach()
    sys.argv = [
        args.executor_module,
        "--fd",
        str(args.fd),
        "--implementation",
        args.implementation,
        "--kind",
        args.kind,
    ]
    import_module(args.executor_module).main()


if __name__ == "__main__":
    main()
