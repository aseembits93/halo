"""Candidate UID leases, workspace paths, runtime environments, and descendant cleanup."""

import contextlib
import errno
import os
import secrets
import signal
import stat
import time
from pathlib import Path

from competition.rlvr.policy_config import CUDA_COMPILER_INCLUDE_PATH


def validate_workspace(path):
    """Reject existing workspaces, symlink ancestors, and inaccessible or unsafe parents."""
    if not path.is_absolute() or path == Path("/") or path.exists() or path.is_symlink():
        raise ValueError("Workspace must be a new absolute directory")
    for ancestor in path.parents:
        if ancestor.is_symlink() or not ancestor.is_dir():
            raise ValueError("Workspace ancestors must be existing directories without symlinks")
        info = ancestor.stat()
        if not info.st_mode & stat.S_IXOTH:
            raise ValueError("Workspace ancestors must be searchable by the sandbox UID")
        if info.st_uid != 0 or (info.st_mode & stat.S_IWOTH and not info.st_mode & stat.S_ISVTX):
            raise ValueError("Workspace ancestors must be root-owned, with sticky protection if world-writable")


def _process_status(pid):
    try:
        return dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":" in line)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ESRCH):
            return None
        raise RuntimeError(f"Cannot inspect process {pid}; UID-based cleanup cannot be guaranteed") from error


def uid_processes(uid):
    processes = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        values = _process_status(directory.name)
        if values is not None and int(values["Uid"].split()[0]) == uid:
            processes.append((int(directory.name), int(values.get("VmRSS", "0 kB").split()[0]) * 1024))
    return processes


def _signal_uid(pid, uid, number):
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        values = _process_status(pid)
        if values is not None and int(values["Uid"].split()[0]) == uid:
            signal.pidfd_send_signal(descriptor, number)
    except (FileNotFoundError, ProcessLookupError):
        pass
    finally:
        os.close(descriptor)


def terminate_uid(uid, timeout=5.0):
    """Stop, kill, and reap all processes of a reserved UID, including detached descendants."""
    deadline = time.monotonic() + timeout
    while True:
        processes = uid_processes(uid)
        if not processes:
            return
        for pid, _ in processes:
            _signal_uid(pid, uid, signal.SIGSTOP)
        for pid, _ in uid_processes(uid):
            _signal_uid(pid, uid, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Sandbox UID {uid} still owns processes after SIGKILL; stop the run")
        time.sleep(0.02)


def workspace_usage(workspace, entry_limit=100000):
    size = 0
    count = 0
    for _, directories, files, descriptor in os.fwalk(workspace, follow_symlinks=False):
        for name in directories + files:
            count += 1
            if count > entry_limit:
                raise RuntimeError("Sandbox exceeded its workspace entry limit")
            try:
                size += os.stat(name, dir_fd=descriptor, follow_symlinks=False).st_size
            except FileNotFoundError:
                continue
    return size


def reserve_candidate_uid():
    """Reserve a process-free UID for this container; reservations are never reused."""
    leases = Path("/run/halo-rlvr-uid-leases")
    leases.mkdir(mode=0o700, exist_ok=True)
    if leases.is_symlink() or leases.stat().st_uid != 0 or stat.S_IMODE(leases.stat().st_mode) != 0o700:
        raise RuntimeError("The sandbox UID lease directory must be root-owned with mode 0700")
    for _ in range(100):
        uid = 100000 + secrets.randbelow(900000)
        try:
            descriptor = os.open(leases / str(uid), os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC, 0o600)
        except FileExistsError:
            continue
        os.close(descriptor)
        if not uid_processes(uid):
            return uid
    raise RuntimeError("Could not reserve an unused sandbox UID")


def create_candidate_workspace(workspace, uid):
    """Create a new workspace and its private caches owned by an already reserved UID."""
    validate_workspace(workspace)
    workspace.mkdir(mode=0o700)
    os.chown(workspace, uid, uid)
    for name in (".home", ".cache", ".tmp"):
        path = workspace / name
        path.mkdir(mode=0o700)
        os.chown(path, uid, uid)


def build_runtime_environment(workspace):
    """Build the fixed CUDA runtime environment without forwarding process secrets."""
    return {
        "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(workspace / ".home"),
        "TMPDIR": str(workspace / ".tmp"),
        "XDG_CACHE_HOME": str(workspace / ".cache"),
        "TORCH_EXTENSIONS_DIR": str(workspace / ".cache" / "torch_extensions"),
        "CUDA_CACHE_PATH": str(workspace / ".cache" / "cuda"),
        "CUDA_HOME": "/usr/local/cuda",
        "CPATH": CUDA_COMPILER_INCLUDE_PATH,
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/lib",
        "TORCH_CUDA_ARCH_LIST": "9.0",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MAX_JOBS": "2",
        "LANG": "C.UTF-8",
        "USER": "candidate",
        "LOGNAME": "candidate",
    }
