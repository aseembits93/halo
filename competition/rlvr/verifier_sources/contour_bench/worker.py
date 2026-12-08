"""Protected supervisor: private oracle, fresh inputs, wall timing, exact outputs."""

import argparse
import contextlib
import hashlib
import logging
import math
import os
import signal
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from bench_common.isolation import ISOLATION_VERSION, CandidateDeadlineExceeded, EndpointInfrastructureError
from bench_common.reporting import write_report

from . import (
    APPROXIMATION_MODE,
    INPUT_VERSION,
    OPENCV_WHEEL_VERSION,
    REFERENCE_VERSION,
    RETRIEVAL_MODE,
    SUITE_VERSION,
)
from .cases import DIAGNOSTIC_CASES, correctness_cases, make_input, performance_cases
from .isolation import ContourClient
from .policy import POLICY_VERSION, check_source
from .reference import backend, find_contours
from .reward import TIMER, performance_gate
from .verify import verify_output


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hardware():
    cpu = "unknown"
    with contextlib.suppress(OSError, StopIteration):
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    cv2 = backend()
    info = {
        "cpu": cpu,
        "cpu_threads": 1,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "opencv": cv2.__version__,
        "opencv_wheel": OPENCV_WHEEL_VERSION,
        "opencv_optimized": cv2.useOptimized(),
        "opencv_threads": cv2.getNumThreads(),
        "opencv_build_sha256": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, capability=f"{p.major}.{p.minor}", memory_bytes=p.total_memory)
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).splitlines()[0]
        except (OSError, subprocess.CalledProcessError):
            info["driver"] = "unknown"
    return info


def prepare(client, case, kind):
    stride = (case.width + 63) // 64 * 64
    cpu = torch.full((case.height, stride), 255, dtype=torch.uint8)[:, : case.width]
    if kind == "baseline":
        exposed = cpu
    else:
        exposed = torch.full((case.height, stride), 255, dtype=torch.uint8, device="cuda")[:, : case.width]
    client.prepare_mask(exposed)
    return cpu, exposed


def checked_request(client, case, seed, cpu, exposed, profile_label=None):
    private = make_input(case, seed)
    expected = find_contours(private)
    started = time.perf_counter_ns()
    cpu.copy_(private)
    if exposed.is_cuda:
        exposed.copy_(cpu)
        torch.cuda.synchronize()
    request_error = None
    try:
        result = client.run([t.shape for t in expected], profile_label=profile_label)
    except (CandidateDeadlineExceeded, EndpointInfrastructureError):
        raise
    except Exception as exc:
        request_error = exc
    elapsed = (time.perf_counter_ns() - started) / 1000
    if not torch.equal(cpu, private) or (exposed.is_cuda and not torch.equal(exposed.cpu(), private)):
        raise ValueError("input mutated")
    if request_error is not None:
        raise request_error
    verify_output(result, expected)
    return elapsed


def timed_cases(client, args, kind, cases):
    rows = []
    for index, case in enumerate(cases):
        cpu, exposed = prepare(client, case, kind)
        samples = []
        for rep in range(args.warmup + args.repeats):
            us = checked_request(client, case, args.seed + 200003 + index * 100003 + rep, cpu, exposed)
            if rep >= args.warmup:
                samples.append(us)
        ordered = sorted(samples)
        rows.append(
            dict(
                **case.to_dict(),
                median_us=statistics.median(samples),
                min_us=min(samples),
                p95_us=ordered[math.ceil(0.95 * len(samples)) - 1],
                samples_us=samples,
            )
        )
        logging.info(f"time {kind} {case.id}: {statistics.median(samples):.2f} us")
    return rows


def evaluate(args):
    kind = "baseline" if args.implementation == "reference" else "agent"
    source = Path(__file__).with_name("reference.py") if kind == "baseline" else Path(args.implementation)
    deck = correctness_cases(args.smoke)
    report = {
        "schema_version": 1,
        "suite": SUITE_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "implementation": args.implementation,
        "name": args.name or args.implementation,
        "kind": kind,
        "profile": "smoke" if args.smoke else "full",
        "seed": args.seed,
        "hardware": hardware(),
        "protocol": {
            "timer": TIMER,
            "reference": REFERENCE_VERSION,
            "correctness_deck": INPUT_VERSION,
            "retrieval_mode": RETRIEVAL_MODE,
            "approximation_mode": APPROXIMATION_MODE,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "opencv_threads": 1,
        },
        "source_code": source.read_text(),
        "source_sha256": digest(source),
        "isolation": ISOLATION_VERSION,
        "pair_order": "baseline-first" if args.baseline_first else "candidate-first",
        "submission_policy": {"version": POLICY_VERSION, "status": "exempt" if kind == "baseline" else "pending"},
        "correctness": {"passed": 0, "total": 2 * len(deck)},
        "cases": [],
        "diagnostics": [],
        "performance_gate": None,
        "reward": 0 if args.require_performance else None,
        "status": "failed",
        "error": None,
    }
    try:
        if args.require_performance and (
            kind != "agent" or args.smoke or args.check_only or args.warmup < 10 or args.repeats < 30
        ):
            raise ValueError("reward requires a full GPU agent run with 10 warmups and 30 repeats")
        if kind == "agent":
            report["cuda_evidence"] = check_source(source.read_text())
            if not torch.cuda.is_available():
                raise ValueError("GPU submissions require CUDA")
        anchor = None
        if args.require_performance and args.baseline_first:
            with ContourClient("reference", "baseline") as client:
                anchor = timed_cases(client, args, "baseline", performance_cases())
        with torch.inference_mode(), ContourClient(args.implementation, kind) as client:
            for index, case in enumerate(deck):
                cpu, exposed = prepare(client, case, kind)
                for seed in (args.seed + index, args.seed + 104729 + index):
                    checked_request(client, case, seed, cpu, exposed)
                    report["correctness"]["passed"] += 1
                if index % 100 == 0 or case.height > 100:
                    logging.info(f"check {case.id}: pass")
            if not args.check_only:
                report["cases"] = timed_cases(client, args, kind, performance_cases(args.smoke))
                report["diagnostics"] = timed_cases(client, args, kind, DIAGNOSTIC_CASES)
        if args.require_performance:
            if anchor is None:
                with ContourClient("reference", "baseline") as client:
                    anchor = timed_cases(client, args, "baseline", performance_cases())
            gate = performance_gate(report["cases"], anchor)
            gate.update(
                baseline_version=REFERENCE_VERSION,
                baseline_source_sha256=digest(Path(__file__).with_name("reference.py")),
            )
            report["performance_gate"] = gate
            report["reward"] = int(gate["passed"])
        report["status"] = "passed"
        if kind == "agent":
            report["submission_policy"]["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        if kind == "agent":
            report["submission_policy"]["status"] = (
                "failed" if "SubmissionPolicyError" in report["error"] else "incomplete"
            )
        logging.info(report["error"])
    return report


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--name")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    for flag in ("smoke", "check-only", "require-performance", "baseline-first"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("positive warmup/repeats required")

    def terminate(*_):
        raise SystemExit("evaluation terminated")

    signal.signal(signal.SIGTERM, terminate)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    report = evaluate(args)
    write_report(args.output, report)
    raise SystemExit(
        0 if report["status"] == "passed" and (not args.require_performance or report["reward"] == 1) else 1
    )


if __name__ == "__main__":
    main()
