"""Supervisor-owned IPC, input storage, process cleanup, and artifact protection."""

import contextlib
import ctypes
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from .wire import receive, send

ISOLATION_VERSION = "uid-supervisor-v1"
ENDPOINT_READY = False


def processes():
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = dict(line.split(":", 1) for line in (path / "status").read_text().splitlines() if ":" in line)
            yield int(path.name), int(fields["Uid"].split()[0]), fields["State"].strip()[0]
        except (OSError, KeyError, ValueError):
            continue


class CandidateRequestError(ValueError):
    def __init__(self, message, policy_violation=False):
        super().__init__(message)
        self.policy_violation = policy_violation


class IsolatedExecutor:
    def __init__(self, implementation, kind, timeout=None, profile_prefix=None, nsys="nsys", *, executor_module):
        if not ENDPOINT_READY:
            raise RuntimeError("HF Jobs endpoint boundary is not yet integrated; no insecure fallback is available")
        if sys.platform != "linux" or os.geteuid() != 0:
            raise RuntimeError(
                "isolated evaluation requires Linux root inside the provided GPU container; no insecure fallback is available"
            )
        if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0):  # PR_SET_DUMPABLE
            raise RuntimeError("cannot protect supervisor memory")
        if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
            raise RuntimeError("cannot establish descendant cleanup")
        used = {uid for _, uid, _ in processes()}
        self.uid = secrets.randbelow(50000) + 10000
        while self.uid in used:
            self.uid = secrets.randbelow(50000) + 10000
        self.directory = tempfile.TemporaryDirectory(prefix="dsbench-isolated-")
        root = Path(self.directory.name)
        root.chmod(0o711)
        cache = root / "cache"
        cache.mkdir(mode=0o700)
        os.chown(cache, self.uid, self.uid)
        if kind != "baseline":
            staged = root / "submission.py"
            shutil.copyfile(implementation, staged)
            staged.chmod(0o444)
            implementation = str(staged)
        self.log = (root / "executor.log").open("w+b")
        os.chmod(root / "executor.log", 0o600)
        self.sock, child = socket.socketpair()
        # FlashInfer's first-use JIT can take several minutes. Compilation stays
        # outside measured samples; candidate call limits remain unchanged.
        self.sock.settimeout(timeout if timeout is not None else (600 if kind == "baseline" else 120))
        env = {
            key: os.environ[key]
            for key in (
                "PATH",
                "LD_LIBRARY_PATH",
                "CUDA_HOME",
                "CUDA_VISIBLE_DEVICES",
                "TORCH_CUDA_ARCH_LIST",
            )
            if key in os.environ
        }
        env.update(
            PYTHONPATH=str(Path(__file__).resolve().parent.parent),
            PYTHONNOUSERSITE="1",
            TORCH_EXTENSIONS_DIR=str(cache / "extensions"),
            CUDA_CACHE_PATH=str(cache / "cuda"),
            TMPDIR=str(cache),
            MAX_JOBS="2",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        # The synthetic UID has no passwd entry. Give libraries a private home
        # for their JIT caches instead of inheriting the supervisor's home.
        env["HOME"] = str(cache)
        command = [
            sys.executable,
            "-m",
            "bench_common.launcher",
            "--uid",
            str(self.uid),
            "--fd",
            str(child.fileno()),
            "--implementation",
            implementation,
            "--kind",
            kind,
            "--executor-module",
            executor_module,
        ]
        self.profiling = profile_prefix is not None
        if self.profiling:
            command = [
                nsys,
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "--cuda-event-trace=false",
                "--force-overwrite=true",
                "--output",
                str(profile_prefix),
                *command,
            ]
        self.process = subprocess.Popen(
            command,
            pass_fds=(child.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=self.log,
            cwd=cache,
            env=env,
            start_new_session=True,
        )
        child.close()
        self.inputs = ()
        try:
            if self._response() != {"ready": True}:
                raise ValueError("invalid executor handshake")
        except Exception:
            self.close()
            raise

    def _response(self):
        try:
            response, fds = receive(self.sock)
            if fds:
                for fd in fds:
                    os.close(fd)
                raise ValueError("submission may not send file descriptors")
            if "error" in response:
                raise CandidateRequestError(
                    str(response["error"])[:2000],
                    response.get("policy_violation", "SubmissionPolicyError" in str(response["error"])),
                )
            return response
        except CandidateRequestError:
            raise
        except (OSError, ValueError) as exc:
            self.log.flush()
            self.log.seek(0)
            diagnostic = self.log.read(4000).decode(errors="replace")
            raise ValueError(f"isolated execution failed: {exc}\n{diagnostic}") from exc

    def prepare_tensors(self, tensors, **parameters):
        fds = []

        def describe(tensor):
            if tensor is None:
                return None
            result = {
                "shape": list(tensor.shape),
                "stride": list(tensor.stride()),
                "offset": tensor.storage_offset(),
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "device": tensor.device.type,
            }
            if tensor.is_cuda:
                storage = list(tensor.untyped_storage()._share_cuda_())
                # Only input-storage lifetime counters are shared across UIDs;
                # oracle tensors and supervisor state never leave this process.
                counter = Path("/dev/shm") / storage[4].decode().lstrip("/")
                # PyTorch's last mapper unlinks its counter file, so the reader
                # must own that input-lifetime file in sticky /dev/shm.
                os.chown(counter, self.uid, self.uid)
                counter.chmod(0o600)
                for i in (1, 4, 6):
                    storage[i] = storage[i].hex()
                # The supervisor synchronizes before sending this descriptor;
                # no cross-process CUDA event is needed for readiness.
                storage[7] = False
                result["storage"] = storage
            else:
                fd, size = tensor.untyped_storage()._share_fd_cpu_()
                fds.append(fd)
                result["storage_bytes"] = size
            return result

        request = {"op": "prepare", **parameters, **{name: describe(tensor) for name, tensor in tensors.items()}}
        for device in {tensor.device for tensor in tensors.values() if tensor is not None and tensor.is_cuda}:
            torch.cuda.synchronize(device)
        send(self.sock, request, fds)
        response = self._response()
        if response != {"ready": True}:
            raise ValueError("invalid preparation response")
        # Keep the preceding inputs alive until the executor has released its old
        # views and acknowledged the replacement (including CUDA IPC counters).
        self.inputs = tuple(tensors.values())

    def close(self):
        # Kill the whole group even when the main executor has already exited.
        if getattr(self, "process", None) is not None:
            try:
                self.sock.settimeout(1)
                send(self.sock, {"op": "close"})
                self.process.wait(timeout=45 if self.profiling else 2)
            except (OSError, subprocess.TimeoutExpired):
                pass
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=10)
            for _ in range(100):
                remaining = [(pid, state) for pid, uid, state in processes() if uid == self.uid]
                for pid, state in remaining:
                    if state != "Z":
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(pid, signal.SIGKILL)
                    with contextlib.suppress(ChildProcessError):
                        os.waitpid(pid, os.WNOHANG)
                if not any(state != "Z" for _, state in remaining):
                    break
                time.sleep(0.01)
            else:
                raise RuntimeError("failed to reap isolated UID; refusing to continue evaluation")
        self.sock.close()
        self.log.close()
        self.inputs = ()
        self.directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
