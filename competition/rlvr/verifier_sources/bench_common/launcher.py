"""Trusted Linux launcher: drop privileges before importing any candidate code."""

import argparse
import ctypes
import ctypes.util
import errno
import os
import resource
import signal
import sys
from importlib import import_module


def main():
    if os.geteuid() != 0:
        raise SystemExit("isolated evaluation requires a root supervisor inside the GPU container")
    libc = ctypes.CDLL(None, use_errno=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--uid", type=int, required=True)
    parser.add_argument(
        "--executor-module", required=True, choices=["deepselect_bench.executor", "contour_bench.executor"]
    )
    args, executor_args = parser.parse_known_args()
    if not 10000 <= args.uid < 60000:
        raise SystemExit("invalid isolated UID")
    parent = os.getppid()
    os.setgroups([])
    os.setgid(args.uid)
    os.setuid(args.uid)
    # No setuid binary, file capability, or child can regain the supervisor's UID.
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(1, signal.SIGKILL, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "cannot establish privilege boundary")
    if os.getppid() != parent:
        raise SystemExit("supervisor exited")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**3, 1024**3))

    # Ninja needs process groups. The supervisor reaps the entire unique UID,
    # including descendants that create new groups or sessions.
    library = ctypes.util.find_library("seccomp")
    if not library:
        raise SystemExit("libseccomp is required; refusing unconfined execution")
    seccomp = ctypes.CDLL(library)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]

    class Compare(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]

    seccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(Compare),
    ]
    context = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("cannot allocate seccomp filter")
    try:
        for name in (
            "ptrace",
            "process_vm_writev",
            "process_vm_readv",
            "mount",
            "umount2",
            "unshare",
            "setns",
            "bpf",
            "reboot",
            "kexec_load",
        ):
            syscall = seccomp.seccomp_syscall_resolve_name(name.encode())
            if syscall >= 0 and seccomp.seccomp_rule_add(context, 0x00050000 | errno.EPERM, syscall, 0):
                raise RuntimeError("cannot install seccomp rule")
        for family in (2, 10):  # AF_INET, AF_INET6; existing local IPC stays usable.
            comparison = Compare(0, 4, family, 0)  # SCMP_CMP_EQ
            syscall = seccomp.seccomp_syscall_resolve_name(b"socket")
            if seccomp.seccomp_rule_add_array(context, 0x00050000 | errno.EPERM, syscall, 1, ctypes.byref(comparison)):
                raise RuntimeError("cannot restrict network access")
        if seccomp.seccomp_load(context):
            raise RuntimeError("cannot enable seccomp")
    finally:
        seccomp.seccomp_release(context)
    # Stay in the already instrumented process. An exec would make Nsight open
    # a new collector connection after the network seccomp filter is active.
    # Both privilege drop and seccomp precede every executor/candidate import.
    # The already loaded profiler remains active; compiler subprocesses must
    # not inherit its preload and attempt a fresh collector connection.
    os.environ.pop("LD_PRELOAD", None)
    sys.argv = [args.executor_module, *executor_args]
    executor_main = import_module(args.executor_module).main
    executor_main()


if __name__ == "__main__":
    main()
