"""Drop privilege and confine one command with Landlock and seccomp."""

import ctypes
import ctypes.util
import errno
import json
import os
import platform
import resource
import sys
from pathlib import Path

READ_EXECUTE = (1 << 0) | (1 << 2) | (1 << 3)
WRITE_FILE = 1 << 1
IOCTL_DEVICE = 1 << 15
RUNTIME_READ_PATHS = (
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/opt",
    "/proc",
    "/sys",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/alternatives",
    "/etc/localtime",
    "/etc/passwd",
    "/etc/group",
)


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class ArgumentComparison(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_uint),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


def require_landlock_abi():
    """Return a Landlock ABI with truncate restrictions, or refuse the host."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The command sandbox requires Linux x86_64")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(444, None, 0, 1)
    if abi < 3:
        raise RuntimeError(f"Landlock ABI >= 3 is required; query returned {abi}, errno={ctypes.get_errno()}")
    return abi


def apply_prctl(option, value):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(option, ctypes.c_ulong(value), 0, 0, 0):
        raise OSError(ctypes.get_errno(), f"prctl({option}) failed")


def apply_landlock(workspace):
    abi = require_landlock_abi()
    handled = (1 << (16 if abi >= 5 else 15)) - 1
    writable = handled & ~((1 << 6) | (1 << 11) | IOCTL_DEVICE)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    ruleset = libc.syscall(444, ctypes.byref(RulesetAttr(handled)), ctypes.sizeof(RulesetAttr), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    rules = [(Path(path), READ_EXECUTE) for path in RUNTIME_READ_PATHS if Path(path).exists()]
    rules += [(Path("/dev") / name, (1 << 2) | WRITE_FILE) for name in ("null", "zero", "random", "urandom")]
    rules += [
        (path, (1 << 2) | WRITE_FILE | ((1 << 3) if path.is_dir() else 0) | (IOCTL_DEVICE if abi >= 5 else 0))
        for path in Path("/dev").glob("nvidia*")
    ]
    rules.append((workspace, writable))
    try:
        for path, rights in rules:
            path = path.resolve(strict=True)
            if not path.is_dir():
                rights &= ~(1 << 3)
            descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                attr = PathBeneathAttr(rights, descriptor)
                if libc.syscall(445, ruleset, 1, ctypes.byref(attr), 0):
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path}")
            finally:
                os.close(descriptor)
        if libc.syscall(446, ruleset, 0):
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(ruleset)


def apply_seccomp(*, _diagnostic_deny_bind=False):
    library = ctypes.util.find_library("seccomp")
    if library is None:
        raise RuntimeError("libseccomp is required; the command cannot run unconfined")
    seccomp = ctypes.CDLL(library, use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError("seccomp_init failed")
    denied = (
        "connect",
        "utime",
        "utimes",
        "futimesat",
        "utimensat",
        "chown",
        "lchown",
        "fchown",
        "fchownat",
        "ptrace",
        "process_vm_readv",
        "process_vm_writev",
        "pidfd_getfd",
        "open_by_handle_at",
        "name_to_handle_at",
        "mount",
        "umount2",
        "pivot_root",
        "chroot",
        "unshare",
        "setns",
        "add_key",
        "request_key",
        "keyctl",
        "bpf",
        "perf_event_open",
        "userfaultfd",
        "io_uring_setup",
        "io_uring_register",
        "io_uring_enter",
        "kexec_load",
        "init_module",
        "finit_module",
        "delete_module",
        "reboot",
        "swapon",
        "swapoff",
        "setuid",
        "setgid",
        "setresuid",
        "setresgid",
        "setreuid",
        "setregid",
        "setfsuid",
        "setfsgid",
        "setgroups",
        "capset",
        "shmget",
        "shmat",
        "shmctl",
        "shmdt",
        "msgget",
        "msgsnd",
        "msgrcv",
        "msgctl",
        "mq_open",
        "mq_unlink",
        "mq_timedsend",
        "mq_timedreceive",
        "mq_notify",
        "mq_getsetattr",
        "semget",
        "semop",
        "semtimedop",
        "semctl",
    )
    try:
        # Preserve the old refusal only as a fixed diagnostic control. CUDA
        # requires its local SEQPACKET listener; candidate workers use default.
        for name in denied + (("bind",) if _diagnostic_deny_bind else ()):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or seccomp.seccomp_rule_add(context, 0x00050000 | errno.EPERM, number, 0):
                raise RuntimeError(f"Cannot install seccomp refusal for {name}")
        number = seccomp.seccomp_syscall_resolve_name(b"clone3")
        if number < 0 or seccomp.seccomp_rule_add(context, 0x00050000 | errno.ENOSYS, number, 0):
            raise RuntimeError("Cannot disable clone3; libc must fall back to filtered clone")
        for name in (b"socket", b"socketpair"):
            number = seccomp.seccomp_syscall_resolve_name(name)
            if number < 0 or seccomp.seccomp_rule_add(
                context, 0x00050000 | errno.EPERM, number, 1, ArgumentComparison(0, 1, 1, 0)
            ):
                raise RuntimeError("Cannot restrict socket families")
            # Strip CLOEXEC/NONBLOCK with SOCK_TYPE_MASK. STREAM and SEQPACKET
            # require connect, which remains denied. DGRAM could bypass that
            # denial using sendto/sendmsg to a named or abstract local socket.
            for kind in set(range(16)) - {1, 5}:
                if seccomp.seccomp_rule_add(
                    context, 0x00050000 | errno.EPERM, number, 1, ArgumentComparison(1, 7, 0xF, kind)
                ):
                    raise RuntimeError("Cannot restrict socket types")
        clone = seccomp.seccomp_syscall_resolve_name(b"clone")
        for flag in (0x00020000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000):
            if seccomp.seccomp_rule_add(
                context, 0x00050000 | errno.EPERM, clone, 1, ArgumentComparison(0, 7, flag, flag)
            ):
                raise RuntimeError("Cannot refuse namespace creation through clone")
        if seccomp.seccomp_load(context):
            raise RuntimeError("seccomp_load failed")
    finally:
        seccomp.seccomp_release(context)


def main():
    if sys.argv[1:] == ["--probe"]:
        sys.stdout.write(
            json.dumps({"landlock_abi": require_landlock_abi(), "libseccomp": ctypes.util.find_library("seccomp")})
            + "\n"
        )
        return 0
    spec = json.load(sys.stdin)
    workspace = Path(spec["workspace"]).resolve(strict=True)
    os.umask(0o077)
    os.setgroups([])
    os.setresgid(spec["uid"], spec["uid"], spec["uid"])
    os.setresuid(spec["uid"], spec["uid"], spec["uid"])
    apply_prctl(38, 1)  # PR_SET_NO_NEW_PRIVS survives exec and every descendant.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (spec["process_limit"], spec["process_limit"]))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_FSIZE, (spec["file_limit_bytes"], spec["file_limit_bytes"]))
    resource.setrlimit(resource.RLIMIT_MSGQUEUE, (0, 0))
    apply_seccomp()
    apply_landlock(workspace)
    os.chdir(spec["cwd"])
    with open("/dev/null", "rb") as feed:
        os.dup2(feed.fileno(), 0)
    os.write(spec["ready_fd"], b"1")
    os.close(spec["ready_fd"])
    os.execve("/bin/bash", ["bash", "--noprofile", "--norc", "-c", spec["action"]], spec["environment"])


if __name__ == "__main__":
    raise SystemExit(main())
