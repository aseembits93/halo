"""Fresh verifier endpoints with public source bundles and leased-UID ownership."""

import ast
import contextlib
import importlib
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Protocol

from competition.rlvr.reference_runtime import load_reference_runtime, runtime_environment
from competition.rlvr.verifier_sources.bench_common.launcher import EXECUTOR_MODULES

VERIFIER_ROOT = Path(__file__).with_name("verifier_sources")
MAX_SOURCE_BYTES = 262144
_active_endpoint = None


class EndpointConfinement(Protocol):
    uid: int
    workspace: Path

    def launch(self, argv, *, env, cwd, pass_fds, stdout, stderr): ...

    def grant_cuda_counter(self, path, expected_stat=None): ...

    def cleanup(self): ...


class EndpointInfrastructureError(RuntimeError):
    """The protected endpoint boundary could not be established or cleaned up."""


def _read_source(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_uid != os.geteuid()
            or before.st_mode & 0o022
            or before.st_size > MAX_SOURCE_BYTES
        ):
            raise EndpointInfrastructureError("Endpoint source must be a protected bounded regular file")
        content = os.read(descriptor, MAX_SOURCE_BYTES + 1)
        after = os.fstat(descriptor)
        fields = (
            "st_dev",
            "st_ino",
            "st_mode",
            "st_nlink",
            "st_uid",
            "st_gid",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
        )
        if len(content) != before.st_size or any(getattr(before, key) != getattr(after, key) for key in fields):
            raise EndpointInfrastructureError("Endpoint source changed while staging")
        content.decode("utf-8")
        return content
    finally:
        os.close(descriptor)


def stage_bundle(destination, executor_module, implementation):
    """Copy only public endpoint code; no cases, generators, references or scorers enter this bundle."""
    if executor_module not in EXECUTOR_MODULES:
        raise ValueError("Unsupported endpoint module")
    destination.mkdir(mode=0o755)
    destination.chmod(0o755)
    common = ["__init__.py", "launcher.py", "policy.py", "tensors.py", "wire.py"]
    files = {f"bench_common/{name}": _read_source(VERIFIER_ROOT / "bench_common" / name) for name in common}
    if executor_module == "training_endpoint":
        files["training_endpoint.py"] = _read_source(Path(__file__).with_name("training_endpoint.py"))
    else:
        package = executor_module.split(".")[0]
        for name in ("__init__.py", "executor.py", "policy.py"):
            files[f"{package}/{name}"] = _read_source(VERIFIER_ROOT / package / name)
        if package == "contour_bench":
            source = _read_source(VERIFIER_ROOT / package / "verify.py").decode()
            nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
            unpack = [node for node in nodes if node.name == "unpack_gpu_output"]
            if len(unpack) != 1:
                raise EndpointInfrastructureError("Missing original contour output unpacker")
            files[f"{package}/verify.py"] = (
                "import torch\n\n\n" + ast.get_source_segment(source, unpack[0]) + "\n"
            ).encode()
    files["submission.py"] = _read_source(implementation)
    for relative, content in files.items():
        target = destination / relative
        target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        target.parent.chmod(0o755)
        target.write_bytes(content)
        target.chmod(0o444)
    return destination / "submission.py"


def require_counter_file(handle):
    """Return the root-owned exact CUDA counter inode exported by PyTorch, rejecting path substitution."""
    if not isinstance(handle, bytes) or not re.fullmatch(rb"/?torch_[A-Za-z0-9_]+", handle):
        raise EndpointInfrastructureError("Invalid exported CUDA counter name")
    path = Path("/dev/shm") / handle.decode("ascii").removeprefix("/")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or info.st_nlink != 1
            or not 0 < info.st_size <= 1024**2
            or info.st_mode & 0o007
        ):
            raise EndpointInfrastructureError("CUDA counter must be a private root-owned regular file")
        if path.lstat() != info:
            raise EndpointInfrastructureError("CUDA counter changed during export")
        return path, info
    finally:
        os.close(descriptor)


class EndpointProcess:
    def __init__(
        self,
        implementation,
        kind,
        executor_module,
        *,
        timeout,
        confinement_factory=None,
        environment_builder=None,
    ):
        global _active_endpoint
        if _active_endpoint is not None:
            raise EndpointInfrastructureError("Prior endpoint cleanup is incomplete; no new endpoint may start")
        if executor_module not in EXECUTOR_MODULES or kind not in {"agent", "baseline"}:
            raise ValueError("Unsupported verifier endpoint")
        if kind == "baseline" and (implementation != "reference" or executor_module == "training_endpoint"):
            raise ValueError("Trusted baseline accepts only the two literal packaged references")
        if sys.platform != "linux" or os.geteuid() != 0:
            raise EndpointInfrastructureError("Verifier endpoints require Linux root in the Halo image")
        if confinement_factory is None or environment_builder is None:
            provider = importlib.import_module("competition.rlvr.confinement")
            confinement_factory = confinement_factory or provider.CandidateConfinement
            environment_builder = environment_builder or provider.build_runtime_environment
        self.kind, self.process, self.confinement = kind, None, None
        self.sock, self.log = None, None
        self.retained_inputs = []
        self.root = Path(tempfile.mkdtemp(prefix="halo-verifier-endpoint-", dir="/tmp"))
        self.root.chmod(0o755)
        _active_endpoint = self
        child = None
        try:
            self.log = (self.root / "executor.log").open("x+b")
            os.chmod(self.root / "executor.log", 0o600)
            workspace = self.root / "cache"
            if kind == "agent":
                implementation = str(stage_bundle(self.root / "bundle", executor_module, implementation))
                self.confinement = confinement_factory(
                    workspace,
                    protected_roots=(Path(__file__).resolve().parents[2], Path.cwd().resolve()),
                    command_timeout=timeout,
                )
                self.uid = self.confinement.uid
                pythonpath = str(self.root / "bundle")
                if executor_module != "training_endpoint" and (manifest := os.environ.get("RLVR_REFERENCE_MANIFEST")):
                    public = load_reference_runtime(manifest)["public_pythonpath"]
                    if not public:
                        raise EndpointInfrastructureError("Original-task endpoints require public OpenCV and NumPy")
                    pythonpath += os.pathsep + public
                environment = environment_builder(workspace)
                environment.update(PYTHONPATH=pythonpath, FLASHINFER_CUDA_ARCH_LIST="9.0", PYTHONUNBUFFERED="1")
            else:
                self.uid = 0
                workspace.mkdir(mode=0o700)
                for name in (".home", ".cache", ".tmp"):
                    (workspace / name).mkdir(mode=0o700)
                manifest = os.environ.get("RLVR_REFERENCE_MANIFEST")
                if not manifest:
                    raise EndpointInfrastructureError("Trusted baseline requires RLVR_REFERENCE_MANIFEST")
                environment = runtime_environment(manifest)
            self.sock, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(timeout)
            command = [
                sys.executable,
                "-P",
                "-m",
                "bench_common.launcher",
                "--fd",
                str(child.fileno()),
                "--implementation",
                str(implementation),
                "--kind",
                kind,
                "--executor-module",
                executor_module,
            ]
            if kind == "baseline":
                command = [
                    sys.executable,
                    "-P",
                    "-m",
                    "competition.rlvr.reference_runtime",
                    "execute",
                    "--manifest",
                    environment["RLVR_REFERENCE_MANIFEST"],
                    "--module",
                    "bench_common.launcher",
                    "--",
                    *command[4:],
                ]
            options = {
                "env": environment,
                "cwd": workspace,
                "pass_fds": (child.fileno(),),
                "stdout": self.log,
                "stderr": self.log,
            }
            if self.confinement is not None:
                self.process = self.confinement.launch(command, **options)
            else:
                self.process = subprocess.Popen(
                    command, **options, stdin=subprocess.DEVNULL, close_fds=True, start_new_session=True
                )
        except BaseException as error:
            self.close()
            if isinstance(error, Exception):
                raise EndpointInfrastructureError(f"Cannot establish protected endpoint: {error}") from error
            raise
        finally:
            if child is not None:
                child.close()

    def retain_inputs(self, tensors):
        self.retained_inputs.extend(tensor for tensor in tensors if tensor is not None)

    def grant_cuda_counter(self, handle):
        if self.confinement is None:
            return
        try:
            path, info = require_counter_file(handle)
            self.confinement.grant_cuda_counter(path, expected_stat=info)
        except Exception as error:
            raise EndpointInfrastructureError(f"Cannot grant exact CUDA input counter: {error}") from error

    def close(self):
        global _active_endpoint
        if _active_endpoint is not self:
            return
        try:
            if self.confinement is not None:
                self.confinement.cleanup()
            elif self.process is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=10)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
        except BaseException as error:
            # The active owner retains producer allocations and prevents a subsequent launch.
            raise EndpointInfrastructureError("Endpoint UID cleanup failed; abort the entire job") from error
        if self.sock is not None:
            self.sock.close()
        if self.log is not None:
            self.log.close()
        self.retained_inputs.clear()
        shutil.rmtree(self.root)
        _active_endpoint = None
