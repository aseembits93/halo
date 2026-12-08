"""Fixed trusted cross-UID CUDA IPC diagnostic; never execute submitted code."""

import argparse
import importlib
import json
import os
import re
import resource
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from competition.rlvr.candidate_processes import (
    build_runtime_environment,
    create_candidate_workspace,
    reserve_candidate_uid,
    terminate_uid,
)
from competition.rlvr.sandbox_worker import apply_prctl, apply_seccomp

FRAME_LIMIT = 16384
FIXED_CHILD = r"""
import json, socket, struct, sys
def receive(channel, count):
    data = b''
    while len(data) < count:
        part = channel.recv(count - len(data))
        if not part:
            raise EOFError('Closed fixed diagnostic channel')
        data += part
    return data
with socket.socket(fileno=int(sys.argv[1])) as channel:
    channel.settimeout(60)
    size = struct.unpack('!I', receive(channel, 4))[0]
    if not 0 < size <= 16384:
        raise ValueError('Invalid fixed diagnostic frame')
    request = json.loads(receive(channel, size))
    result = {}
    try:
        import torch
        result['device_count'] = torch.cuda.device_count()
        storage = request['storage']
        torch.cuda.set_device(storage[0])
        result['allocator_initialized_before_ipc'] = torch.cuda.is_initialized()
        for index in (1, 4, 6):
            if storage[index] is not None:
                storage[index] = bytes.fromhex(storage[index])
        shared = torch.UntypedStorage._new_shared_cuda(*storage)
        tensor = torch.empty(0, dtype=torch.int64, device='cuda').set_(shared, 0, (32,), (1,))
        torch.cuda.synchronize()
        result['values'] = tensor.cpu().tolist()
        result['mapped'] = True
        del tensor, shared
        torch.cuda.synchronize()
    except Exception as error:
        result['mapped'] = False
        result['error'] = {'type': type(error).__name__, 'message': str(error)[:2000]}
    body = json.dumps(result).encode()
    if len(body) > 16384:
        raise ValueError('Oversized fixed diagnostic response')
    channel.sendall(struct.pack('!I', len(body)) + body)
"""


def storage_summary(storage):
    """Expose metadata types and sizes, never opaque CUDA allocation handles."""
    return [
        {"type": type(value).__name__, "bytes": len(value)}
        if isinstance(value, bytes)
        else {"type": type(value).__name__, "value": value}
        for value in storage
    ]


def counter_path(counter):
    if not isinstance(counter, bytes):
        raise ValueError("A nonempty CUDA allocation must supply a counter filename")
    name = counter.decode("ascii").removeprefix("/")
    if not re.fullmatch(r"torch_[a-zA-Z0-9_-]+", name):
        raise ValueError("Unexpected CUDA counter basename")
    return Path("/dev/shm") / name


def read_frame(channel):
    def receive(count):
        data = bytearray()
        while len(data) < count:
            part = channel.recv(count - len(data))
            if not part:
                raise EOFError("Closed fixed diagnostic channel")
            data.extend(part)
        return data

    size = struct.unpack("!I", receive(4))[0]
    if not 0 < size <= FRAME_LIMIT:
        raise ValueError("Invalid fixed diagnostic frame length")
    return json.loads(receive(size))


def run_worker():
    spec = json.load(sys.stdin)
    os.umask(0o077)
    os.setgroups([])
    os.setresgid(spec["uid"], spec["uid"], spec["uid"])
    os.setresuid(spec["uid"], spec["uid"], spec["uid"])
    apply_prctl(38, 1)
    apply_prctl(1, signal.SIGKILL)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    resource.setrlimit(resource.RLIMIT_MSGQUEUE, (0, 0))
    apply_seccomp()
    os.chdir(spec["workspace"])
    os.set_inheritable(spec["fd"], True)
    with open("/dev/null", "rb") as feed:
        os.dup2(feed.fileno(), 0)
    os.execve(sys.executable, [sys.executable, "-c", FIXED_CHILD, str(spec["fd"])], spec["environment"])


def run_probe(directory):
    # The fresh worker must apply its boundary before importing any GPU runtime.
    torch = importlib.import_module("torch")

    report = {
        "schema": 1,
        "fixed_trusted_probe": True,
        "connect_denied": True,
        "mapped": False,
        "kernel": os.uname().release,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    apply_prctl(4, 0)
    apply_prctl(36, 1)
    uid = reserve_candidate_uid()
    # No hidden reference data exists in this process. Keep exported storage
    # and its producer counter mapping alive until every reader has terminated.
    tensor = torch.arange(32, dtype=torch.int64, device="cuda") + 7
    torch.cuda.synchronize()
    storage = list(tensor.untyped_storage()._share_cuda_())
    report["storage"] = storage_summary(storage)
    report["empty_storage"] = []
    for shape in ((0, 3), (2, 0)):
        empty = torch.empty(shape, device="cuda")
        report["empty_storage"].append(
            {"shape": list(shape), "fields": storage_summary(empty.untyped_storage()._share_cuda_())}
        )
    counter = os.open(counter_path(storage[4]), os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    original = os.fstat(counter)
    if not stat.S_ISREG(original.st_mode) or original.st_uid != 0 or original.st_nlink != 1:
        os.close(counter)
        raise RuntimeError("CUDA counter must be one root-owned regular file")
    child = None
    try:
        os.fchown(counter, 0, uid)
        os.fchmod(counter, 0o660)
        report["counter_grant"] = {"owner": 0, "group": uid, "mode": "0o660", "files": 1}
        with tempfile.TemporaryDirectory(prefix="halo-cuda-ipc-", dir="/tmp") as temporary:
            parent = Path(temporary)
            parent.chmod(0o755)
            workspace = parent / "candidate"
            create_candidate_workspace(workspace, uid)
            left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            left.settimeout(60)
            try:
                command = [sys.executable, "-m", "competition.rlvr.cuda_ipc_probe", "--worker"]
                trace = shutil.which("strace")
                if trace is None:
                    raise RuntimeError("The CUDA IPC diagnostic requires a complete network syscall trace")
                command = [
                    trace,
                    "-f",
                    "-qq",
                    "-s",
                    "160",
                    "-e",
                    "trace=%network",
                    "-o",
                    str(directory / "cuda-ipc-probe.strace"),
                    *command,
                ]
                spec = {
                    "uid": uid,
                    "workspace": str(workspace),
                    "fd": right.fileno(),
                    "environment": build_runtime_environment(workspace),
                }
                with tempfile.TemporaryFile() as feed, (directory / "cuda-ipc-probe.log").open("xb") as log:
                    feed.write(json.dumps(spec).encode())
                    feed.seek(0)
                    child = subprocess.Popen(
                        command,
                        stdin=feed,
                        stdout=log,
                        stderr=log,
                        close_fds=True,
                        pass_fds=(right.fileno(),),
                        start_new_session=True,
                        env={
                            "PATH": spec["environment"]["PATH"],
                            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                        },
                    )
                    right.close()
                    for index in (1, 4, 6):
                        storage[index] = storage[index].hex() if storage[index] is not None else None
                    storage[7] = False
                    body = json.dumps({"storage": storage}).encode()
                    if len(body) > FRAME_LIMIT:
                        raise RuntimeError("Oversized CUDA metadata")
                    left.sendall(struct.pack("!I", len(body)) + body)
                    try:
                        response = read_frame(left)
                        report.update(response)
                        report["returncode"] = child.wait(timeout=5)
                    except (OSError, ValueError, EOFError, subprocess.TimeoutExpired) as error:
                        report["error"] = {"type": type(error).__name__, "message": str(error)[:2000]}
                    finally:
                        if child.poll() is None:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait(timeout=10)
                        terminate_uid(uid)
            finally:
                left.close()
                right.close()
        report["values_correct"] = report.get("values") == list(range(7, 39))
        report["input_unchanged"] = tensor.cpu().tolist() == list(range(7, 39))
        report["status"] = (
            "passed"
            if report.get("mapped")
            and report.get("returncode") == 0
            and report["values_correct"]
            and report["input_unchanged"]
            else "failed"
        )
        return report
    finally:
        if child is not None:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
        terminate_uid(uid)
        os.fchown(counter, original.st_uid, original.st_gid)
        os.fchmod(counter, stat.S_IMODE(original.st_mode))
        os.close(counter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker()
        return 0
    if os.geteuid() != 0:
        raise RuntimeError("The fixed CUDA IPC diagnostic requires root")
    directory = Path(os.environ["RLVR_OUTPUT_DIR"])
    report = run_probe(directory)
    (directory / "cuda-ipc-probe.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report) + "\n")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
