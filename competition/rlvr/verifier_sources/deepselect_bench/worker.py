"""Authoritative supervisor. Submission code is never imported in this process."""

import argparse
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
from bench_common.isolation import CandidateDeadlineExceeded, EndpointInfrastructureError
from bench_common.reporting import write_report

from . import DEEPSELECT_REVISION, SUITE_VERSION
from .cases import INPUT_VERSION, correctness_cases, performance_cases
from .inputs import kwargs_for, make_input
from .isolation import ISOLATION_VERSION, IsolatedSubmission
from .policy import POLICY_VERSION, SubmissionPolicyError, check_source
from .reference import REFERENCE_VERSION
from .reward import TIMER, performance_gate
from .verify import require, verify_output


def hardware(device):
    if device == "cpu":
        return {
            "name": "CPU · correctness only",
            "capability": None,
            "memory_gb": None,
            "torch": torch.__version__,
            "cuda": None,
            "driver": None,
        }
    props = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0]
    except (FileNotFoundError, subprocess.CalledProcessError):
        driver = "unknown"
    return {
        "name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "memory_gb": round(props.total_memory / 2**30, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver": driver,
    }


def _call(client, x, end, case, seed, private_pool, profile_label=None):
    # The immutable CPU oracle and private GPU staging pool are never shared.
    expected, expected_end = make_input(case, seed, "cpu")
    if x.is_cuda:
        with torch.cuda.use_mem_pool(private_pool):
            fresh = expected.to(x.device)
            fresh_end = expected_end.to(x.device) if expected_end is not None else None
        torch.cuda.synchronize()
    else:
        fresh, fresh_end = expected, expected_end
    started = time.perf_counter_ns()
    x.copy_(fresh)
    if end is not None:
        end.copy_(fresh_end)
    if x.is_cuda:
        torch.cuda.synchronize()
    # Timing includes input delivery, IPC, execution and returned tensor bytes.
    # Neither a candidate timer nor a candidate verdict is ever consumed.
    request_error = None
    try:
        output = client.run(profile_label=profile_label) if profile_label else client.run()
    except (CandidateDeadlineExceeded, EndpointInfrastructureError):
        raise
    except Exception as exc:
        request_error = exc
    elapsed = (time.perf_counter_ns() - started) / 1000
    require(torch.equal(x.cpu(), expected), "input mutated")
    if end is not None:
        require(torch.equal(end.cpu(), expected_end), "end mutated")
    if request_error is not None:
        raise request_error
    verify_output(expected, case.k, output, **kwargs_for(case, expected_end))
    return elapsed


def timed_cases(client, args, private_pool):
    results = []
    for i, case in enumerate(performance_cases(args.workload, args.smoke)):
        x, end = make_input(case, args.seed + i, args.device)
        client.prepare(x, case.k, kwargs_for(case, end))
        samples = []
        for repeat in range(args.warmup + args.repeats):
            elapsed = _call(client, x, end, case, args.seed + 200003 + i * 100003 + repeat, private_pool)
            if repeat >= args.warmup:
                samples.append(elapsed)
        require(all(math.isfinite(s) and s > 0 for s in samples), "invalid timing")
        ordered = sorted(samples)
        median = statistics.median(samples)
        logical_bytes = (int(end.sum()) if end is not None else x.numel()) * x.element_size()
        logical_bytes += (
            case.batch
            * case.k
            * (getattr(torch, case.indices_type).itemsize + (x.element_size() if case.return_value else 0))
        )
        results.append(
            {
                **case.to_dict(),
                "median_us": median,
                "min_us": min(samples),
                "p95_us": ordered[math.ceil(0.95 * len(samples)) - 1],
                "samples_us": samples,
                "effective_gbps": logical_bytes / median / 1000,
            }
        )
        logging.info(f"time {case.id}: {median:.2f} us")
    return results


def evaluate(args):
    reward_required = getattr(args, "require_performance", False)
    report = {
        "schema_version": 1,
        "suite": SUITE_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "implementation": args.implementation,
        "name": args.name,
        "kind": args.kind,
        "hardware": hardware(args.device),
        "device": args.device,
        "workload": args.workload,
        "profile": "smoke" if args.smoke else "full",
        "seed": args.seed,
        "protocol": {
            "timer": TIMER,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "inputs": "fresh-private-staging-v1",
            "reference": REFERENCE_VERSION,
            "correctness_deck": INPUT_VERSION,
        },
        "pair_order": "baseline-first" if getattr(args, "baseline_first", False) else "candidate-first",
        "isolation": ISOLATION_VERSION,
        "deepselect_revision": DEEPSELECT_REVISION,
        "source_sha256": None,
        "source_code": None,
        "correctness": {"passed": 0, "total": 0},
        "submission_policy": {"version": POLICY_VERSION, "status": "pending" if args.kind == "agent" else "exempt"},
        "performance_gate": None,
        "reward": 0 if reward_required else None,
        "status": "failed",
        "cases": [],
        "error": None,
    }
    try:
        if reward_required and (
            args.kind != "agent"
            or args.device != "cuda"
            or args.check_only
            or args.smoke
            or args.workload != "all"
            or args.warmup < 10
            or args.repeats < 30
        ):
            raise ValueError(
                "performance reward requires a full CUDA agent run with at least 10 warmups and 30 samples"
            )
        if (args.implementation == "reference") != (args.kind == "baseline"):
            raise ValueError("baseline kind is reserved for reference")
        if args.kind != "baseline":
            report["source_code"] = Path(args.implementation).read_text()
            report["source_sha256"] = hashlib.sha256(Path(args.implementation).read_bytes()).hexdigest()
            if args.kind == "agent":
                report["cuda_evidence"] = check_source(report["source_code"])
        else:
            report["source_code"] = Path(__file__).with_name("reference.py").read_text()
            report["source_sha256"] = hashlib.sha256(report["source_code"].encode()).hexdigest()
        private_pool = torch.cuda.MemPool() if args.device == "cuda" else None
        cases = correctness_cases(args.workload, args.smoke)
        seeds = [args.seed, args.seed + 104729]
        report["correctness"]["total"] = len(cases) * len(seeds)
        anchor = None
        if reward_required and getattr(args, "baseline_first", False):
            with torch.inference_mode(), IsolatedSubmission("reference", "baseline") as baseline:
                anchor = timed_cases(baseline, args, private_pool)
        with torch.inference_mode(), IsolatedSubmission(args.implementation, args.kind) as client:
            for i, case in enumerate(cases):
                x, end = make_input(case, seeds[0] + i, args.device)
                client.prepare(x, case.k, kwargs_for(case, end))
                for seed in seeds:
                    _call(client, x, end, case, seed + i, private_pool)
                    report["correctness"]["passed"] += 1
                logging.info(f"check {case.id}: pass")
            if args.device == "cuda" and not args.check_only:
                report["cases"] = timed_cases(client, args, private_pool)
        # All candidate descendants have been killed before any baseline starts.
        if reward_required:
            if anchor is None:
                with torch.inference_mode(), IsolatedSubmission("reference", "baseline") as baseline:
                    anchor = timed_cases(baseline, args, private_pool)
            report["performance_gate"] = performance_gate(report["cases"], anchor)
            baseline_source = Path(__file__).with_name("reference.py").read_text()
            report["performance_gate"].update(
                baseline_version=REFERENCE_VERSION,
                baseline_source_code=baseline_source,
                baseline_source_sha256=hashlib.sha256(baseline_source.encode()).hexdigest(),
            )
            report["reward"] = int(report["performance_gate"]["passed"])
        report["status"] = "passed"
        if args.kind == "agent":
            report["submission_policy"]["status"] = "passed"
    except Exception as exc:
        if args.kind == "agent":
            report["submission_policy"]["status"] = (
                "failed"
                if isinstance(exc, SubmissionPolicyError) or "SubmissionPolicyError:" in str(exc)
                else "incomplete"
            )
        report["error"] = f"{type(exc).__name__}: {exc}"
        logging.info(report["error"])
    return report


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--kind", choices=["agent", "baseline"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--workload", choices=["all", "sampler"], default="all")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--require-performance", action="store_true")
    parser.add_argument("--baseline-first", action="store_true")
    args = parser.parse_args()

    def terminate(*_):
        raise SystemExit("evaluation terminated")

    signal.signal(signal.SIGTERM, terminate)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    report = evaluate(args)
    write_report(args.output, report)
    success = report["status"] == "passed" and (not args.require_performance or report["reward"] == 1)
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
