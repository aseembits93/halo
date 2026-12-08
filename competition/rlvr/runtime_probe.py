"""Record the HF container's GPU, storage, compiler, and sandbox capabilities."""

import argparse
import ctypes.util
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run_probe(command, timeout=20):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout[-8000:], "stderr": result.stderr[-2000:]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": type(error).__name__}


def build_report(scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(scratch)
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable", "SwapFree"}:
            memory[key] = int(value.split()[0]) * 1024
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup / "memory.max").is_file():
        maximum = (cgroup / "memory.max").read_text().strip()
        if maximum != "max":
            memory["cgroup_limit"] = int(maximum)
            memory["cgroup_current"] = int((cgroup / "memory.current").read_text())
    elif (cgroup / "memory/memory.limit_in_bytes").is_file():
        memory["cgroup_limit"] = int((cgroup / "memory/memory.limit_in_bytes").read_text())
        memory["cgroup_current"] = int((cgroup / "memory/memory.usage_in_bytes").read_text())
    memory["available_for_job"] = min(
        memory.get("MemAvailable", 0),
        max(0, memory.get("cgroup_limit", memory.get("MemTotal", 0)) - memory.get("cgroup_current", 0)),
    )
    status = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"Uid", "Gid", "CapEff", "CapBnd", "Seccomp"}:
            status[key] = value.strip()
    packages = {}
    for name in (
        "torch",
        "transformers",
        "peft",
        "huggingface-hub",
        "mini-swe-agent",
        "harbor",
        "flashinfer-python",
        "opencv-python",
        "python-dotenv",
        "platformdirs",
        "rich",
        "jinja2",
        "pydantic",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    tools = {
        name: shutil.which(name) for name in ("nvcc", "docker", "unshare", "chroot", "bwrap", "setpriv", "findmnt")
    }
    commands = {
        "gpu": [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        "gpu_processes": ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        "mount": ["findmnt", "-T", str(scratch), "-o", "TARGET,SOURCE,FSTYPE,AVAIL", "--noheadings"],
        "namespaces": ["unshare", "--user", "--map-root-user", "--mount", "--net", "true"],
        "chroot": ["chroot", "/", "/bin/true"],
        "docker": ["docker", "info", "--format", "{{.ServerVersion}}"],
        "nvcc": ["nvcc", "--version"],
        "uid_drop": [
            "python",
            "-c",
            "import os; os.setgroups([]); os.setgid(65534); os.setuid(65534); print(os.getuid(), os.getgid())",
        ],
        "torch_cuda": [
            "python",
            "-c",
            "import json,torch; print(json.dumps({'cuda':torch.version.cuda,'device_count':torch.cuda.device_count(),'name':torch.cuda.get_device_name(0)}))",
        ],
    }
    checks = {name: run_probe(command) for name, command in commands.items()}
    with tempfile.TemporaryDirectory(prefix="compiler-probe-", dir=scratch) as temporary:
        source = Path(temporary) / "probe.cu"
        source.write_text('extern "C" __global__ void halo_probe(float *x) { x[threadIdx.x] += 1.0f; }\n')
        checks["compile_sm90"] = run_probe(
            ["nvcc", "-arch=sm_90", "-c", str(source), "-o", str(source.with_suffix(".o"))], timeout=60
        )
    halo = importlib.util.find_spec("halo")
    gpu_rows = checks["gpu"].get("stdout", "").strip().splitlines()
    idle = checks["gpu_processes"].get("returncode") == 0 and not checks["gpu_processes"].get("stdout", "").strip()
    failures = []
    if disk.free < 50 * 1024**3:
        failures.append("less than 50 GiB free scratch")
    if memory["available_for_job"] < 64 * 1024**3:
        failures.append("less than 64 GiB available RAM")
    if checks["gpu"].get("returncode") != 0 or len(gpu_rows) != 1 or "H200" not in gpu_rows[0]:
        failures.append("expected exactly one H200")
    elif float(gpu_rows[0].split(",")[2].strip()) < 64 * 1024:
        failures.append("less than 64 GiB free GPU memory")
    if not idle:
        failures.append("GPU has an active compute process or could not be inspected")
    if checks["compile_sm90"].get("returncode") != 0:
        failures.append("NVCC cannot compile an SM90 kernel")
    if checks["torch_cuda"].get("returncode") != 0:
        failures.append("PyTorch cannot initialize CUDA")
    return {
        "uname": dict(zip(("sysname", "nodename", "release", "version", "machine"), os.uname(), strict=True)),
        "uid": os.getuid(),
        "gid": os.getgid(),
        "scratch": str(scratch.resolve()),
        "disk_free_bytes": disk.free,
        "disk_total_bytes": disk.total,
        "memory_bytes": memory,
        "process_status": status,
        "packages": packages,
        "tools": tools,
        "libseccomp": ctypes.util.find_library("seccomp"),
        "checks": checks,
        "halo_source": halo.origin if halo is not None else None,
        "preflight_failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report(args.scratch)
    rendered = json.dumps(report, indent=2) + "\n"
    sys.stdout.write(rendered)
    output = args.output
    if output is None and os.environ.get("RLVR_OUTPUT_DIR"):
        output = Path(os.environ["RLVR_OUTPUT_DIR"]) / "runtime-probe.json"
    if output is not None:
        output.write_text(rendered)
    return 1 if report["preflight_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
