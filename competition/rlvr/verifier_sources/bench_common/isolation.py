"""Supervisor-owned input IPC over a separately confined persistent endpoint."""

import contextlib
import errno
import math
import os
import subprocess
from pathlib import Path

import torch

from competition.rlvr.endpoint import EndpointInfrastructureError, EndpointProcess

from .wire import receive, send

ISOLATION_VERSION = "fresh-exec-leased-uid-v2"
ENDPOINT_READY = False


def processes():
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = dict(line.split(":", 1) for line in (path / "status").read_text().splitlines() if ":" in line)
            yield int(path.name), int(fields["Uid"].split()[0]), fields["State"].strip()[0]
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ESRCH):
                raise EndpointInfrastructureError("Cannot inspect endpoint process ownership") from error
        except (KeyError, ValueError) as error:
            raise EndpointInfrastructureError("Invalid endpoint process ownership record") from error


class CandidateRequestError(ValueError):
    def __init__(self, message, policy_violation=False):
        super().__init__(message)
        self.policy_violation = policy_violation


class IsolatedExecutor:
    def __init__(self, implementation, kind, timeout=None, profile_prefix=None, nsys="nsys", *, executor_module):
        if not ENDPOINT_READY:
            raise RuntimeError("HF Jobs endpoint boundary is not yet validated; no insecure fallback is available")
        if profile_prefix is not None:
            raise ValueError("Endpoint profiling is unavailable until its confinement is separately validated")
        timeout = timeout if timeout is not None else (600 if kind == "baseline" else 120)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Endpoint timeout must be finite and positive")
        self.endpoint = EndpointProcess(implementation, kind, executor_module, timeout=timeout)
        self.sock, self.log = self.endpoint.sock, self.endpoint.log
        self.process, self.uid = self.endpoint.process, self.endpoint.uid
        self.inputs = ()
        self.closed = False
        try:
            if self._response() != {"ready": True}:
                raise ValueError("invalid executor handshake")
        except BaseException:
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
                if (
                    set(response) - {"error", "policy_violation"}
                    or not isinstance(response["error"], str)
                    or ("policy_violation" in response and type(response["policy_violation"]) is not bool)
                ):
                    raise ValueError("invalid endpoint error frame")
                raise CandidateRequestError(
                    response["error"][:2000],
                    response.get("policy_violation", "SubmissionPolicyError" in response["error"]),
                )
            return response
        except CandidateRequestError:
            raise
        except (OSError, ValueError, RecursionError) as exc:
            self.log.flush()
            diagnostic = os.pread(self.log.fileno(), 4000, 0).decode(errors="replace")
            raise ValueError(f"isolated execution failed: {exc}\n{diagnostic}") from exc

    def prepare_tensors(self, tensors, **parameters):
        if self.closed:
            raise EndpointInfrastructureError("Endpoint is closed")
        if not tensors or set(tensors) & (set(parameters) | {"op"}) or "op" in parameters:
            raise EndpointInfrastructureError("Invalid trusted tensor request fields")
        self.endpoint.retain_inputs(tensors.values())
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
                if storage[1] is not None and storage[2] > 0:
                    self.endpoint.grant_cuda_counter(storage[4])
                elif storage[1] is not None or storage[2] != 0 or tensor.numel() != 0:
                    raise EndpointInfrastructureError("Invalid zero-byte CUDA input storage")
                for index in (1, 4, 6):
                    storage[index] = storage[index].hex() if storage[index] is not None else None
                storage[7] = False  # Producer synchronization replaces the readiness event.
                result["storage"] = storage
            elif tensor.device.type == "cpu":
                fd, size = tensor.untyped_storage()._share_fd_cpu_()
                fds.append(fd)
                result["storage_bytes"] = size
            else:
                raise EndpointInfrastructureError("Unsupported trusted input device")
            return result

        request = {"op": "prepare", **parameters, **{name: describe(tensor) for name, tensor in tensors.items()}}
        for device in {tensor.device for tensor in tensors.values() if tensor is not None and tensor.is_cuda}:
            torch.cuda.synchronize(device)
        send(self.sock, request, fds)
        if self._response() != {"ready": True}:
            raise ValueError("invalid preparation response")
        self.inputs = tuple(tensors.values())

    def close(self):
        if self.closed:
            return
        try:
            self.sock.settimeout(1)
            with contextlib.suppress(OSError, ValueError, subprocess.TimeoutExpired):
                send(self.sock, {"op": "close"})
                self.process.wait(timeout=2)
        finally:
            self.endpoint.close()
        self.inputs = ()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
