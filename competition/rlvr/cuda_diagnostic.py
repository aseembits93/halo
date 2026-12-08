"""Fixed CUDA probes that isolate UID, environment, seccomp, and Landlock failures."""

import argparse
import json
import math
import os
import resource
import shutil
import signal
import stat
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
from competition.rlvr.sandbox_worker import apply_landlock, apply_prctl, apply_seccomp, require_landlock_abi

MODES = ("root-image", "root-fixed", "uid", "uid-seccomp", "uid-landlock", "uid-both")
BIND_MODE = "uid-seccomp-bind"
RUNTIME_ENVIRONMENT = (
    "PATH",
    "LD_LIBRARY_PATH",
    "CUDA_HOME",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "TORCH_CUDA_ARCH_LIST",
)
FIXED_PROBE = r"""
import ctypes
import glob
import json
import os
import stat

devices = []
for path in sorted(glob.glob('/dev/nvidia*') + glob.glob('/dev/nvidia-caps/*') + glob.glob('/dev/dri/*')):
    info = os.stat(path)
    item = {'path': path, 'uid': info.st_uid, 'gid': info.st_gid, 'mode': oct(stat.S_IMODE(info.st_mode))}
    if stat.S_ISCHR(info.st_mode):
        try:
            descriptor = os.open(path, os.O_RDWR | os.O_CLOEXEC)
            os.close(descriptor)
            item['open_readwrite'] = True
        except OSError as error:
            item['open_errno'] = error.errno
    devices.append(item)
print(json.dumps({'uid': os.getuid(), 'gid': os.getgid(), 'devices': devices}), flush=True)
driver = ctypes.CDLL('libcuda.so.1')
with open('/proc/self/maps') as mappings:
    driver_paths = sorted({line.split(maxsplit=5)[-1].strip() for line in mappings if '/libcuda.so' in line})
print(json.dumps({'libcuda_paths': driver_paths}), flush=True)
driver.cuInit.argtypes = [ctypes.c_uint]
driver.cuInit.restype = ctypes.c_int
code = driver.cuInit(0)
name = ctypes.c_char_p()
driver.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
driver.cuGetErrorName(code, ctypes.byref(name))
print(json.dumps({'cuInit': code, 'error_name': name.value.decode() if name.value else None}), flush=True)
import torch
count = torch.cuda.device_count()
print(json.dumps({'device_count': count, 'torch': torch.__version__, 'cuda': torch.version.cuda}), flush=True)
value = torch.ones(32, device='cuda')
torch.cuda.synchronize()
print(json.dumps({'allocation_ok': True, 'sum': value.sum().item(), 'device': torch.cuda.get_device_name(0)}), flush=True)
"""


def run_worker(args):
    spec = json.load(sys.stdin)
    if args.worker.startswith("uid"):
        os.setgroups([])
        os.setresgid(spec["uid"], spec["uid"], spec["uid"])
        os.setresuid(spec["uid"], spec["uid"], spec["uid"])
    apply_prctl(38, 1)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    if args.worker in {"uid-seccomp", "uid-both", BIND_MODE}:
        apply_seccomp(_diagnostic_deny_bind=args.worker != BIND_MODE)
    if args.worker in {"uid-landlock", "uid-both"}:
        apply_landlock(Path(spec["workspace"]))
    os.chdir(spec["workspace"])
    with open("/dev/null", "rb") as feed:
        os.dup2(feed.fileno(), 0)
    os.execve(sys.executable, [sys.executable, "-c", FIXED_PROBE], spec["environment"])


def device_inventory():
    records = []
    for root in (Path("/dev"), Path("/dev/nvidia-caps"), Path("/dev/dri")):
        if not root.exists():
            continue
        for path in sorted(root.iterdir()):
            if root == Path("/dev") and not path.name.startswith("nvidia"):
                continue
            info = path.stat()
            records.append(
                {
                    "path": str(path),
                    "uid": info.st_uid,
                    "gid": info.st_gid,
                    "mode": oct(stat.S_IMODE(info.st_mode)),
                    "device": os.major(info.st_rdev) if info.st_rdev else None,
                }
            )
    return records


def run_mode(mode, directory, timeout, trace, *, trace_network=False):
    with tempfile.TemporaryDirectory(prefix="halo-cuda-diagnostic-", dir="/tmp") as temporary:
        parent = Path(temporary)
        parent.chmod(0o755)
        apply_prctl(4, 0)
        apply_prctl(36, 1)
        os.close(os.pidfd_open(os.getpid()))
        uid = reserve_candidate_uid()
        workspace = parent / "runtime"
        create_candidate_workspace(workspace, uid)
        child_env = build_runtime_environment(workspace)
        if mode == "root-image":
            child_env.update({key: os.environ[key] for key in RUNTIME_ENVIRONMENT if key in os.environ})
        spec = {"uid": uid, "workspace": str(workspace), "environment": child_env}
        name = mode + (("-network-strace" if trace_network else "-strace") if trace else "")
        command = [sys.executable, "-m", "competition.rlvr.cuda_diagnostic", "--worker", mode]
        if trace:
            command = [
                trace,
                "-f",
                "-qq",
                "-s",
                "160",
                "-e",
                "trace=%network" if trace_network else "status=failed",
                "-o",
                str(directory / f"{name}.strace"),
                *command,
            ]
        result = {
            "mode": mode,
            "trace": bool(trace),
            "trace_kind": ("network" if trace_network else "failed") if trace else None,
        }
        try:
            with (directory / f"{name}.log").open("w+b") as log, tempfile.TemporaryFile() as feed:
                feed.write(json.dumps(spec).encode())
                feed.seek(0)
                child = subprocess.Popen(
                    command,
                    stdin=feed,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                    env={
                        "PATH": child_env["PATH"],
                        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                        "LANG": "C.UTF-8",
                    },
                )
                try:
                    result["returncode"] = child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
                    result["returncode"] = 124
                log.seek(0)
                result["output"] = log.read(65536).decode("utf-8", errors="replace")
        finally:
            terminate_uid(uid)
    return result


def record_result(report, result, destination):
    report["results"].append(result)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    summary = {key: result[key] for key in ("mode", "trace", "returncode")}
    for line in result["output"].splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            summary.update(
                {key: value[key] for key in ("cuInit", "error_name", "device_count", "allocation_ok") if key in value}
            )
    if result["returncode"] and result["output"].strip():
        summary["last_error"] = result["output"].strip().splitlines()[-1][-300:]
    sys.stdout.write(json.dumps(summary) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=(*MODES, BIND_MODE), help=argparse.SUPPRESS)
    parser.add_argument(
        "--bind-diagnostic",
        action="store_true",
        help="Compare fixed UID, seccomp, and seccomp-with-bind probes under a complete network syscall trace",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if args.worker:
        run_worker(args)
        return 0
    if os.geteuid() != 0:
        raise RuntimeError("This fixed diagnostic requires root in the GPU image")
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 60:
        raise ValueError("Each fixed comparison must have a positive timeout of at most 60 seconds")
    destination = args.output or Path(os.environ["RLVR_OUTPUT_DIR"]) / "cuda-diagnostic.json"
    directory = destination.with_suffix("")
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "diagnostic": "unix-bind" if args.bind_diagnostic else "isolation-matrix",
        "uname": dict(zip(("sysname", "nodename", "release", "version", "machine"), os.uname(), strict=True)),
        "landlock_abi": None,
        "capability_failure": None,
        "comparisons_not_run": True,
        "skipped_modes": [],
        "devices": [],
        "environment_variable_names": sorted(os.environ),
        "root_image_omitted_environment_names": sorted(set(os.environ) - set(RUNTIME_ENVIRONMENT)),
        "runtime_environment": {key: os.environ[key] for key in RUNTIME_ENVIRONMENT if key in os.environ},
        "strace": shutil.which("strace"),
        "results": [],
    }
    destination.write_text(json.dumps(report, indent=2) + "\n")
    if args.bind_diagnostic and report["strace"] is None:
        raise RuntimeError("The fixed bind diagnostic requires strace to capture successful network syscalls")
    try:
        report["landlock_abi"] = require_landlock_abi()
    except (RuntimeError, OSError) as error:
        report["capability_failure"] = {"type": type(error).__name__, "message": str(error)}
        report["skipped_modes"] = ["uid-landlock", "uid-both"]
        destination.write_text(json.dumps(report, indent=2) + "\n")
        sys.stdout.write(
            json.dumps({key: report[key] for key in ("uname", "capability_failure", "skipped_modes")}) + "\n"
        )
    report["devices"] = device_inventory()
    report["comparisons_not_run"] = False
    destination.write_text(json.dumps(report, indent=2) + "\n")
    for mode in ("uid", "uid-seccomp", BIND_MODE) if args.bind_diagnostic else MODES:
        if mode in report["skipped_modes"]:
            continue
        options = {"trace": report["strace"], "trace_network": True} if args.bind_diagnostic else {"trace": None}
        result = run_mode(mode, directory, args.timeout, **options)
        record_result(report, result, destination)
    if report["strace"] and not args.bind_diagnostic:
        for result in tuple(report["results"]):
            if result["returncode"] != 0 or result["mode"] == "uid":
                traced = run_mode(result["mode"], directory, args.timeout, trace=report["strace"])
                record_result(report, traced, destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
