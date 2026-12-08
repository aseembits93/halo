"""Exercise confined deadline cleanup with one fixed finite sleep fixture and CUDA IPC input."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from competition.rlvr.grading import _read_regular
from competition.rlvr.termination import cleanup_on_termination
from competition.rlvr.training_grading import TrainingClient
from competition.rlvr.training_probe import verify_prerequisites
from competition.rlvr.verifier_sources.bench_common import isolation
from competition.rlvr.verifier_sources.bench_common.reporting import write_report

FIXTURE = Path(__file__).with_name("validation_fixtures") / "deadline.py.txt"
FIXTURE_SHA256 = "ea878122011fd4d1db45edb4e3e7f095a8b2df2476f3aa484016e8117e235e09"


def fixture_source():
    content = _read_regular(FIXTURE, 4096)
    if hashlib.sha256(content).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Fixed finite-sleep deadline fixture changed")
    return content


def run(directory):
    prerequisites = verify_prerequisites(directory)
    source = fixture_source()
    if isolation.ENDPOINT_READY:
        raise RuntimeError("This validator requires the disabled production gate")
    output = directory / "deadline-probe"
    output.mkdir(mode=0o700, exist_ok=False)
    implementation = output / "fixed-sleep.py"
    implementation.write_bytes(source)
    implementation.chmod(0o600)
    report = {
        "schema": 1,
        "status": "running",
        "fixture_sha256": FIXTURE_SHA256,
        "prerequisites": prerequisites,
        "request_timeout_seconds": 0.5,
        "production_endpoint_enabled": False,
    }
    client = None
    try:
        # This gate admits only the literal verified fixture in this validator process.
        isolation.ENDPOINT_READY = True
        client = TrainingClient(implementation)
        inputs = torch.arange(8, dtype=torch.int32, device="cuda").reshape(2, 4)
        client.prepare(inputs, "row_sum")
        client.timeout = 0.5
        started = time.monotonic()
        try:
            client.run(
                {"shape": [2], "dtype": "int64", "device": "cuda", "device_index": 0, "contiguous": True, "bytes": 16}
            )
        except isolation.CandidateDeadlineExceeded as error:
            report["execution_budget"] = error.evidence
        else:
            raise ValueError("The finite sleep fixture did not hit the trusted request deadline")
        report["elapsed_seconds"] = time.monotonic() - started
        if not client.closed or client.endpoint.retained_inputs or client.process.poll() is None:
            raise RuntimeError("Endpoint cleanup was not complete before the model failure reached its caller")
        if any(uid == client.uid and state != "Z" for _, uid, state in isolation.processes()):
            raise RuntimeError("A live process remains under the leased candidate UID")
        if inputs.cpu().tolist() != [[0, 1, 2, 3], [4, 5, 6, 7]]:
            raise RuntimeError("Producer CUDA input changed during the fixed deadline probe")
        report.update(status="passed", producer_input_unchanged=True, uid_cleanup_verified=True)
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        isolation.ENDPOINT_READY = False
        try:
            if client is not None:
                client.close()
        except BaseException as error:
            report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
            raise
        finally:
            report["production_endpoint_enabled"] = isolation.ENDPOINT_READY
            write_report(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if os.geteuid() != 0:
        raise RuntimeError("The fixed deadline validator requires the trusted root supervisor")
    os.umask(0o077)
    with cleanup_on_termination():
        report = run(Path(os.environ["RLVR_OUTPUT_DIR"]))
    sys.stdout.write(
        json.dumps({"status": report["status"], "production_endpoint_enabled": isolation.ENDPOINT_READY}) + "\n"
    )


if __name__ == "__main__":
    main()
