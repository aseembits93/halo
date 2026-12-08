"""Persistent coding workspaces with confined commands and per-UID process cleanup."""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from minisweagent.exceptions import Submitted

from competition.rlvr.candidate_processes import (
    build_runtime_environment,
    create_candidate_workspace,
    reserve_candidate_uid,
    terminate_uid,
    uid_processes,
    validate_workspace,
    workspace_usage,
)
from competition.rlvr.sandbox_worker import RUNTIME_READ_PATHS, apply_prctl, require_landlock_abi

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
    ):
        if os.geteuid() != 0:
            raise RuntimeError("The command sandbox requires root to allocate and drop a dedicated UID")
        self.landlock_abi = require_landlock_abi()
        self.workspace = Path(workspace)
        validate_workspace(self.workspace)
        protected = [Path(__file__).resolve().parents[2], Path.home()]
        protected += [
            Path(os.environ[name]).resolve() for name in ("RLVR_OUTPUT_DIR", "HF_HOME") if os.environ.get(name)
        ]
        readable = [Path(path).resolve() for path in RUNTIME_READ_PATHS if Path(path).exists()]
        for private in protected:
            if private.is_relative_to(self.workspace) or any(private.is_relative_to(path) for path in readable):
                raise ValueError(
                    f"Protected path {private} would be readable; move source, outputs, and credentials outside runtime roots"
                )
        if not math.isfinite(command_timeout) or command_timeout <= 0:
            raise ValueError("Command timeout must be finite and positive")
        for value in (process_limit, memory_limit_bytes, workspace_limit_bytes, file_limit_bytes, output_limit_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("Sandbox resource limits must be positive integers")
        self.command_timeout = command_timeout
        self.process_limit = process_limit
        self.memory_limit_bytes = memory_limit_bytes
        self.workspace_limit_bytes = workspace_limit_bytes
        self.file_limit_bytes = file_limit_bytes
        self.output_limit_bytes = output_limit_bytes
        self.closed = False
        apply_prctl(4, 0)  # PR_SET_DUMPABLE: the supervisor may hold private verifier state.
        apply_prctl(36, 1)  # PR_SET_CHILD_SUBREAPER: adopt detached grandchildren for reaping.
        os.close(os.pidfd_open(os.getpid()))
        self.uid = reserve_candidate_uid()
        create_candidate_workspace(self.workspace, self.uid)
        self.environment = build_runtime_environment(self.workspace)

    def get_template_vars(self, **kwargs):
        return {"cwd": str(self.workspace), "working_dir": str(self.workspace), **kwargs}

    def serialize(self):
        return {
            "type": "landlock-seccomp",
            "landlock_abi": self.landlock_abi,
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
        limit = self.command_timeout if timeout is None else min(self.command_timeout, timeout)
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Command timeout must be finite and positive")
        directory = (self.workspace / cwd).resolve(strict=True) if cwd else self.workspace
        if not directory.is_relative_to(self.workspace):
            raise ValueError("Command cwd must remain inside the workspace")
        ready_read, ready_write = os.pipe()
        spec = {
            "uid": self.uid,
            "workspace": str(self.workspace),
            "cwd": str(directory),
            "action": action,
            "environment": self.environment,
            "process_limit": self.process_limit,
            "file_limit_bytes": self.file_limit_bytes,
            "ready_fd": ready_write,
        }
        reason = None
        child = None
        try:
            with tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as feed:
                feed.write(json.dumps(spec).encode())
                feed.seek(0)
                child = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("sandbox_worker.py"))],
                    stdin=feed,
                    stdout=log,
                    stderr=log,
                    close_fds=True,
                    pass_fds=(ready_write,),
                    start_new_session=True,
                    env={"PATH": self.environment["PATH"], "LANG": "C.UTF-8"},
                )
                os.close(ready_write)
                ready_write = None
                deadline = time.monotonic() + limit
                while child.poll() is None:
                    if time.monotonic() >= deadline:
                        reason = "Command timed out"
                        break
                    if sum(size for _, size in uid_processes(self.uid)) > self.memory_limit_bytes:
                        reason = "Sandbox memory limit exceeded"
                        break
                    try:
                        if workspace_usage(self.workspace) > self.workspace_limit_bytes:
                            reason = "Sandbox workspace limit exceeded"
                            break
                    except RuntimeError as error:
                        reason = str(error)
                        break
                    time.sleep(0.05)
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
                terminate_uid(self.uid)
                marker = os.read(ready_read, 1)
                log.seek(0, os.SEEK_END)
                length = log.tell()
                log.seek(0)
                output = log.read(self.output_limit_bytes).decode("utf-8", errors="replace")
                if length > self.output_limit_bytes:
                    output += "\n[command output truncated]"
                if marker != b"1":
                    raise RuntimeError(f"Sandbox setup failed before command execution: {output}")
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
        finally:
            if ready_write is not None:
                os.close(ready_write)
            os.close(ready_read)
            if child is not None and child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            terminate_uid(self.uid)

    def cleanup(self):
        terminate_uid(self.uid)
        self.closed = True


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
