"""Persistent coding workspaces with confined commands and per-UID process cleanup."""

import argparse
import json
import math
import os
import shlex
import stat
import sys
import tempfile
import time
from pathlib import Path

from minisweagent.exceptions import Submitted

from competition.rlvr.candidate_processes import (
    build_runtime_environment,
    workspace_usage,
)
from competition.rlvr.confinement import CandidateConfinement

CUDA_PROBE = r'''
import json
import torch
from torch.utils.cpp_extension import load_inline

cpp = "torch::Tensor increment(torch::Tensor input);"
cuda = """
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
__global__ void increment_kernel(const float* input, float* output) {
    output[threadIdx.x] = input[threadIdx.x] + 1.0f;
}
torch::Tensor increment(torch::Tensor input) {
    auto output = torch::empty_like(input);
    increment_kernel<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), output.data_ptr<float>());
    return output;
}
"""
module = load_inline(name="rlvr_sandbox_probe", cpp_sources=cpp, cuda_sources=cuda,
    functions=["increment"], extra_cuda_cflags=["-O0"], verbose=False)
values = torch.ones(32, device="cuda")
result = module.increment(values)
torch.cuda.synchronize()
assert torch.equal(result, torch.full_like(values, 2.0))
print(json.dumps({"device": torch.cuda.get_device_name(0), "sum": result.sum().item(),
    "torch": torch.__version__, "cuda": torch.version.cuda, "kernel_correct": True}))
'''


class CommandEnvironment:
    def __init__(
        self,
        workspace: Path,
        *,
        command_timeout: float = 180,
        process_limit: int = 64,
        memory_limit_bytes: int = 16 * 1024**3,
        workspace_limit_bytes: int = 4 * 1024**3,
        file_limit_bytes: int = 512 * 1024**2,
        output_limit_bytes: int = 65536,
        protected_roots: tuple[Path, ...] | None = None,
        public_pythonpath: str | None = None,
    ):
        if type(output_limit_bytes) is not int or output_limit_bytes <= 0:
            raise ValueError("Sandbox output limit must be a positive integer")
        if public_pythonpath is not None:
            path = Path(public_pythonpath)
            if (
                not path.is_absolute()
                or path != path.resolve()
                or not path.is_dir()
                or path.stat().st_uid != 0
                or stat.S_IMODE(path.stat().st_mode) != 0o555
                or os.pathsep in public_pythonpath
            ):
                raise ValueError("Public Python packages require a canonical root-owned read-only directory")
        if protected_roots is None:
            protected_roots = (Path(__file__).resolve().parents[2], Path.home()) + tuple(
                Path(os.environ[name]).resolve() for name in ("RLVR_OUTPUT_DIR", "HF_HOME") if os.environ.get(name)
            )
        if public_pythonpath is not None and any(
            Path(public_pythonpath).is_relative_to(root) for root in protected_roots
        ):
            raise ValueError("Public Python packages cannot expose protected roots")
        self.owner = CandidateConfinement(
            workspace,
            protected_roots=protected_roots,
            command_timeout=command_timeout,
            process_limit=process_limit,
            memory_limit_bytes=memory_limit_bytes,
            workspace_limit_bytes=workspace_limit_bytes,
            file_limit_bytes=file_limit_bytes,
        )
        self.workspace, self.uid = self.owner.workspace, self.owner.uid
        self.command_timeout = command_timeout
        self.process_limit = process_limit
        self.memory_limit_bytes = memory_limit_bytes
        self.workspace_limit_bytes = workspace_limit_bytes
        self.file_limit_bytes = file_limit_bytes
        self.output_limit_bytes = output_limit_bytes
        self.closed = False
        self.environment = build_runtime_environment(self.workspace)
        if public_pythonpath is not None:
            self.environment["PYTHONPATH"] = public_pythonpath

    def get_template_vars(self, **kwargs):
        return {"cwd": str(self.workspace), "working_dir": str(self.workspace), **kwargs}

    def serialize(self):
        return {
            "type": "uid-acl-seccomp",
            "workspace": str(self.workspace),
            "command_timeout": self.command_timeout,
            "process_limit": self.process_limit,
            "memory_limit_bytes": self.memory_limit_bytes,
            "workspace_limit_bytes": self.workspace_limit_bytes,
        }

    def execute(self, action, cwd="", timeout=None):
        if self.closed:
            raise RuntimeError("Sandbox environment is closed")
        if not isinstance(action, dict) or set(action) != {"command"}:
            raise ValueError("Action must contain exactly one command field")
        action = action["command"]
        if not isinstance(action, str) or "\x00" in action:
            raise ValueError("Command must be a string without NUL bytes")
        if timeout is not None and (type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Command timeout must be finite and positive")
        limit = self.command_timeout if timeout is None else min(self.command_timeout, timeout)
        if not isinstance(cwd, str) or "\x00" in cwd:
            raise ValueError("Command cwd must be a string without NUL bytes")
        directory = (self.workspace / cwd).resolve(strict=True) if cwd else self.workspace
        if not directory.is_relative_to(self.workspace) or not directory.is_dir():
            raise ValueError("Command cwd must be a directory inside the workspace")
        reason = None
        child = None
        with tempfile.TemporaryFile() as log:
            deadline = time.monotonic() + limit
            try:
                child = self.owner.launch(
                    ["/bin/bash", "-c", action],
                    env=self.environment,
                    cwd=directory,
                    pass_fds=(),
                    stdout=log,
                    stderr=log,
                    setup_timeout=limit,
                )
                while child.poll() is None:
                    if time.monotonic() >= deadline:
                        reason = "Command timed out"
                        break
                    if os.fstat(log.fileno()).st_size > self.output_limit_bytes:
                        reason = "Command output limit exceeded"
                        break
                    if self.owner.violation:
                        break
                    time.sleep(0.05)
            except TimeoutError:
                reason = "Command timed out during sandbox setup"
            except BaseException:
                self.closed = True
                raise
            finally:
                try:
                    self.owner.stop_process()
                except BaseException:
                    self.closed = True
                    raise
                self.closed = self.closed or self.owner.closed
            reason = self.owner.violation or reason
            try:
                if workspace_usage(self.workspace) > self.workspace_limit_bytes:
                    reason = "Sandbox workspace limit exceeded"
            except RuntimeError as error:
                reason = str(error)
            length = os.fstat(log.fileno()).st_size
            log.seek(0)
            output = log.read(self.output_limit_bytes).decode("utf-8", errors="replace")
            if length > self.output_limit_bytes:
                reason = reason or "Command output limit exceeded"
                output += "\n[command output truncated]"
            if reason:
                output += f"\n{reason}"
            result = {"output": output, "returncode": 124 if reason else child.returncode}
            lines = output.lstrip().splitlines(keepends=True)
            if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and result["returncode"] == 0:
                submission = "".join(lines[1:])
                raise Submitted(
                    {
                        "role": "exit",
                        "content": submission,
                        "extra": {"exit_status": "Submitted", "submission": submission},
                    }
                )
            return result

    def cleanup(self):
        self.closed = True
        self.owner.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Probe the confined PyTorch CUDA compiler and runtime")
    parser.add_argument("--gpu-probe", action="store_true", required=True)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="halo-sandbox-gpu-", dir="/tmp") as temporary:
        parent = Path(temporary)
        parent.chmod(0o755)
        environment = CommandEnvironment(parent / "candidate", command_timeout=args.timeout)
        try:
            result = environment.execute({"command": "python -c " + shlex.quote(CUDA_PROBE)})
        finally:
            environment.cleanup()
        sys.stdout.write(json.dumps(result) + "\n")
        return 0 if result["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
