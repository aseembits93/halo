"""Dedicated-UID persistent processes after filesystem and syscall preflight."""

import json
import math
import os
import selectors
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from competition.rlvr.candidate_processes import build_runtime_environment as build_runtime_environment
from competition.rlvr.candidate_processes import (
    create_candidate_workspace,
    reserve_candidate_uid,
    terminate_uid,
    uid_processes,
    validate_workspace,
    workspace_usage,
)
from competition.rlvr.filesystem_boundary import prepare_filesystem_boundary
from competition.rlvr.sandbox_worker import apply_prctl


class CandidateConfinement:
    def __init__(
        self,
        workspace: Path,
        *,
        protected_roots: tuple[Path, ...],
        command_timeout=180,
        process_limit=64,
        memory_limit_bytes=16 * 1024**3,
        workspace_limit_bytes=4 * 1024**3,
        file_limit_bytes=512 * 1024**2,
    ):
        if sys.platform != "linux" or os.geteuid() != 0:
            raise RuntimeError("Candidate confinement requires Linux root in the Halo image")
        self.workspace = Path(workspace)
        validate_workspace(self.workspace)
        if not protected_roots:
            raise ValueError("Candidate confinement requires explicit hidden source and artifact roots")
        if not math.isfinite(command_timeout) or command_timeout <= 0:
            raise ValueError("Confinement timeout must be finite and positive")
        for value in (process_limit, memory_limit_bytes, workspace_limit_bytes, file_limit_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("Confinement limits must be positive integers")
        self.command_timeout = command_timeout
        self.process_limit = process_limit
        self.memory_limit_bytes = memory_limit_bytes
        self.workspace_limit_bytes = workspace_limit_bytes
        self.file_limit_bytes = file_limit_bytes
        self.protected_roots = tuple(Path(path) for path in protected_roots)
        self.process = None
        self.closed = False
        self.grants = {}
        self.violation = None
        self.inspection_error = None
        self.stopped = threading.Event()
        self.guard = None
        apply_prctl(4, 0)
        apply_prctl(36, 1)
        os.close(os.pidfd_open(os.getpid()))
        self.uid = reserve_candidate_uid()
        create_candidate_workspace(self.workspace, self.uid)
        try:
            self.filesystem_boundary = prepare_filesystem_boundary(
                self.uid, self.workspace, protected_roots=protected_roots
            )
            self.filesystem_report = self.filesystem_boundary.report
        except BaseException:
            terminate_uid(self.uid)
            if not shutil.rmtree.avoids_symlink_attacks:
                raise RuntimeError("Candidate cleanup requires fd-based symlink-safe rmtree") from None
            shutil.rmtree(self.workspace)
            self.closed = True
            raise

    def launch(self, argv, *, env, cwd, pass_fds, stdout, stderr, setup_timeout=None):
        if self.closed or self.process is not None:
            raise RuntimeError("Stop the prior candidate process before launching another")
        if uid_processes(self.uid):
            raise RuntimeError("Candidate UID still has processes before a fresh launch")
        if setup_timeout is not None and (not math.isfinite(setup_timeout) or setup_timeout <= 0):
            raise ValueError("Setup timeout must be finite and positive")
        self.stopped.clear()
        self.violation = None
        if not argv or not all(isinstance(arg, str) and "\x00" not in arg for arg in argv):
            raise ValueError("Expected an explicit executable and string argument list")
        if not Path(argv[0]).is_absolute() or not Path(cwd).resolve().is_relative_to(self.workspace):
            raise ValueError("Executable must be absolute and cwd must remain within the workspace")
        if any(not isinstance(value, str) or "\x00" in value for value in (*env.keys(), *env.values())):
            raise ValueError("Candidate environment entries must be strings without NUL bytes")
        expected_environment = build_runtime_environment(self.workspace)
        if any(env.get(name) != value for name, value in expected_environment.items()):
            raise ValueError("Candidate runtime environment differs from the fixed credential-free values")
        if set(env) - set(expected_environment) - {"PYTHONPATH", "PYTHONUNBUFFERED", "FLASHINFER_CUDA_ARCH_LIST"}:
            raise ValueError("Candidate runtime environment contains an undeclared variable")
        for path in env.get("PYTHONPATH", "").split(os.pathsep):
            if path and any(Path(path).resolve().is_relative_to(root) for root in self.protected_roots):
                raise ValueError("Candidate Python imports cannot expose protected roots")
        for fd in pass_fds:
            with socket.socket(fileno=os.dup(fd)) as connection:
                if connection.getsockopt(socket.SOL_SOCKET, socket.SO_DOMAIN) != socket.AF_UNIX:
                    raise ValueError("Only connected Unix sockets may enter a verifier endpoint")
                if connection.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) not in (
                    socket.SOCK_STREAM,
                    socket.SOCK_SEQPACKET,
                ):
                    raise ValueError("Verifier channels must use connection-oriented sockets")
                connection.getpeername()
        ready_read, ready_write = os.pipe()
        request = {
            "uid": self.uid,
            "argv": list(argv),
            "cwd": str(cwd),
            "environment": env,
            "ready_fd": ready_write,
            "process_limit": self.process_limit,
            "file_limit_bytes": self.file_limit_bytes,
        }
        try:
            with tempfile.TemporaryFile() as feed:
                feed.write(json.dumps(request).encode())
                feed.seek(0)
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "competition.rlvr.confinement_worker"],
                    stdin=feed,
                    stdout=stdout,
                    stderr=stderr,
                    cwd=Path(__file__).resolve().parents[2],
                    close_fds=True,
                    pass_fds=(*pass_fds, ready_write),
                    start_new_session=True,
                    env={"PATH": env["PATH"], "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
                )
            os.close(ready_write)
            ready_write = None
            with selectors.DefaultSelector() as selector:
                selector.register(ready_read, selectors.EVENT_READ)
                setup_limit = min(30, self.command_timeout, setup_timeout if setup_timeout is not None else math.inf)
                deadline = time.monotonic() + setup_limit
                ready = b""
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        if setup_timeout is not None and setup_limit == setup_timeout:
                            raise TimeoutError("Candidate command budget expired during setup")
                        raise RuntimeError("Candidate privilege-drop/exec setup did not complete")
                    chunk = os.read(ready_read, 2)
                    if not chunk:
                        if ready != b"1":
                            raise RuntimeError("Candidate privilege-drop/exec setup failed")
                        break
                    ready += chunk
                    if ready != b"1":
                        raise RuntimeError("Candidate executable failed after privilege drop")
            self.guard = threading.Thread(target=self._guard_resources, daemon=True)
            self.guard.start()
            return self.process
        except BaseException:
            self.cleanup()
            raise
        finally:
            os.close(ready_read)
            if ready_write is not None:
                os.close(ready_write)

    def grant_cuda_counter(self, path, expected_stat=None):
        if self.closed:
            raise RuntimeError("Cannot grant a counter to a closed endpoint")
        path = Path(path)
        if path.parent != Path("/dev/shm") or not path.name.startswith("torch_"):
            raise ValueError("Only explicit Torch CUDA input counter files may be granted")
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            info = os.fstat(descriptor)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != 0
                or info.st_nlink != 1
                or not 0 < info.st_size <= 1024**2
            ):
                raise RuntimeError("CUDA input counter has unsafe ownership, type, links, or size")
            if expected_stat is not None and info != expected_stat:
                raise RuntimeError("CUDA input counter changed after trusted export")
            identity = (info.st_dev, info.st_ino)
            if identity not in self.grants:
                self.grants[identity] = (descriptor, info.st_gid, stat.S_IMODE(info.st_mode))
                descriptor = None
                os.fchown(self.grants[identity][0], 0, self.uid)
                os.fchmod(self.grants[identity][0], 0o660)
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def stop_process(self):
        """Reap every UID process while retaining the workspace and filesystem lease."""
        self.stopped.set()
        if self.guard is not None:
            self.guard.join(timeout=10)
            if self.guard.is_alive():
                raise RuntimeError("Candidate resource inspection did not stop; abort this job")
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
        if self.process is not None:
            self.process.wait(timeout=5)
        terminate_uid(self.uid)
        self.process = None
        self.guard = None
        if self.inspection_error is not None:
            raise RuntimeError("Candidate resource inspection failed; abort this job") from self.inspection_error

    def cleanup(self):
        if self.closed:
            return
        self.stop_process()
        for descriptor, gid, mode in self.grants.values():
            os.fchown(descriptor, 0, gid)
            os.fchmod(descriptor, mode)
            os.close(descriptor)
        self.grants.clear()
        self.filesystem_boundary.restore()
        self.closed = True

    def _guard_resources(self):
        try:
            while not self.stopped.wait(0.05):
                if sum(size for _, size in uid_processes(self.uid)) > self.memory_limit_bytes:
                    self.violation = "Candidate resident memory limit exceeded"
                if workspace_usage(self.workspace) > self.workspace_limit_bytes:
                    self.violation = "Candidate workspace limit exceeded"
                if self.violation is not None:
                    terminate_uid(self.uid)
                    return
        except BaseException as error:
            self.inspection_error = error
            terminate_uid(self.uid)
