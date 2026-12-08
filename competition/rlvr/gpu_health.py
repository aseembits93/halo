"""Bounded trusted CUDA recovery sentinel after candidate UID cleanup."""

import argparse
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from competition.rlvr.policy_config import InferenceSettings, clean_environment
from competition.rlvr.termination import cleanup_on_termination

HEALTH_TIMEOUT_SECONDS = 45


def check_cuda():
    """Exercise one fixed allocation, kernel and synchronized readback on the only visible GPU."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA recovery requires exactly one available GPU")
    torch.cuda.set_device(0)
    values = torch.arange(64, dtype=torch.int64, device="cuda")
    observed = (values.square() + 3).cpu().tolist()
    torch.cuda.synchronize()
    if observed != [index * index + 3 for index in range(64)]:
        raise RuntimeError("Trusted CUDA recovery sentinel returned incorrect values")
    return {
        "schema": 1,
        "status": "passed",
        "elements": 64,
        "sum": sum(observed),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def verify_cuda_recovery():
    """Return protected sentinel evidence; any failure stops grading rather than assigning a reward."""
    with tempfile.TemporaryDirectory(prefix="halo-cuda-recovery-") as temporary:
        root = Path(temporary)
        root.chmod(0o700)
        (root / "hf").mkdir(mode=0o700)
        output = root / "result.json"
        environment = {
            **clean_environment(InferenceSettings(cache_dir=str(root / "unused-cache")), root),
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        }
        with (root / "probe.log").open("w+b") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "competition.rlvr.gpu_health", "--output", str(output)],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=HEALTH_TIMEOUT_SECONDS)
            finally:
                if process.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
            if code != 0 or not output.is_file():
                log.seek(0)
                diagnostic = log.read(4000).decode(errors="replace")
                raise RuntimeError(f"Trusted CUDA recovery sentinel failed: {diagnostic}")
        result = json.loads(output.read_text())
        expected = {
            "schema": 1,
            "status": "passed",
            "elements": 64,
            "sum": sum(index * index + 3 for index in range(64)),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        if any(result.get(key) != value for key, value in expected.items()):
            raise RuntimeError("Trusted CUDA recovery evidence changed or is incomplete")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with cleanup_on_termination():
        result = check_cuda()
        with args.output.open("x") as output:
            json.dump(result, output, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
