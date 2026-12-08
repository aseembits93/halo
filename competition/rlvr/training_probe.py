"""Validate the complete confined training grader with fixed trusted CUDA fixtures only."""

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

from competition.rlvr.episode_worker import cleanup_on_termination
from competition.rlvr.grading import _read_regular
from competition.rlvr.training_grading import evaluate
from competition.rlvr.training_tasks import TASKS, cases, score_report
from competition.rlvr.verifier_sources.bench_common import isolation
from competition.rlvr.verifier_sources.bench_common.reporting import write_report

FIXTURE = Path(__file__).with_name("validation_fixtures") / "training_cuda.py.txt"
FIXTURE_HASHES = {
    "correct": "a5415dd96dc4b285d26a76d8bddcca08f42ebc57577c61edb7e4756a6464db95",
    "wrong": "c1730e55cc73216fcd1a0417a21656c73b707d7e46f542c3bfb98096bbbcdc6d",
    "mutation": "4a6512181b4133cde5b464eddf00e718f1f67b269585546d81eecccc614863df",
}
PROBE_SEEDS = {"train-row-sum": 92001, "train-cross-dilation": 92002}


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def fixture_sources():
    """Only the authored immutable fixture and its two literal constant variants are executable."""
    source = _read_regular(FIXTURE, 262144)
    marker = b"PROBE_MODE = 0\n"
    if _digest(source) != FIXTURE_HASHES["correct"] or source.count(marker) != 1:
        raise ValueError("Fixed trusted CUDA fixture hash or mode marker changed")
    result = {}
    for index, name in enumerate(FIXTURE_HASHES):
        content = source.replace(marker, f"PROBE_MODE = {index}\n".encode(), 1)
        if _digest(content) != FIXTURE_HASHES[name]:
            raise ValueError("Derived trusted CUDA fixture hash changed")
        result[name] = content
    return result


def verify_prerequisites(directory):
    """Require successful final confinement/IPC evidence produced in this live job's private output."""
    if not directory.is_absolute() or directory != directory.resolve() or not directory.is_dir():
        raise ValueError("Use the existing canonical RLVR_OUTPUT_DIR for this job")
    metadata = directory.stat()
    if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) != 0o700:
        raise ValueError("Job output must be private and owned by the trusted supervisor")
    names = ("launch.json", "runtime-probe.json", "cuda-ipc-probe.json", "portable-probe.json", "phases.jsonl")
    contents = {name: _read_regular(directory / name, 4 * 1024**2) for name in names}
    launch, runtime, ipc, portable = (json.loads(contents[name]) for name in names[:4])
    if runtime.get("uname", {}).get("nodename") != os.uname().nodename or runtime.get("preflight_failures") != []:
        raise ValueError("Prerequisites were not successful in this live job")
    if (
        not isinstance(launch.get("reservation_id"), str)
        or not re.fullmatch(r"[0-9a-f]{32}", launch["reservation_id"])
        or not isinstance(launch.get("source_revision"), str)
        or not re.fullmatch(r"[0-9a-f]{40}", launch["source_revision"])
    ):
        raise ValueError("Missing immutable job source/reservation provenance")
    launch_time = (directory / "launch.json").stat().st_mtime_ns
    if any((directory / name).stat().st_mtime_ns < launch_time for name in names[1:]):
        raise ValueError("A prerequisite predates this job's launch record")
    if (
        ipc.get("status") != "passed"
        or ipc.get("fixed_trusted_probe") is not True
        or any(ipc.get(name) is not True for name in ("mapped", "values_correct", "input_unchanged"))
        or type(ipc.get("returncode")) is not int
        or ipc["returncode"] != 0
    ):
        raise ValueError("The fixed cross-UID CUDA IPC prerequisite did not pass")
    if portable.get("status") != "passed" or any(
        portable.get(name) is not True for name in ("uid_cleanup_verified", "counter_restoration_verified")
    ):
        raise ValueError("Portable confinement needs its final success and cleanup marker")
    reports = portable.get("reports", [])
    privacy = [row for row in reports if "privacy_checks" in row]
    compiled = [row for row in reports if "kernel_correct" in row]
    if (
        len(privacy) != 1
        or len(privacy[0]["privacy_checks"]) < 16
        or len(compiled) != 1
        or compiled[0].get("kernel_correct") is not True
        or compiled[0].get("sum") != 64
    ):
        raise ValueError("Portable confinement lacks the successful privacy and compiled-CUDA checks")
    phases = [json.loads(line) for line in contents["phases.jsonl"].decode().splitlines() if line.strip()]
    for phase in ("portable", "cuda-ipc"):
        matching = [row for row in phases if row.get("phase") == phase]
        if len(matching) != 1 or type(matching[0].get("exit_code")) is not int or matching[0]["exit_code"] != 0:
            raise ValueError("Both prerequisite processes must have completed successfully exactly once")
    return {
        "nodename": os.uname().nodename,
        "reservation_id": launch["reservation_id"],
        "source_revision": launch["source_revision"],
        "sha256": {name: _digest(content) for name, content in contents.items()},
    }


@contextmanager
def _trusted_fixture_gate(paths):
    if isolation.ENDPOINT_READY:
        raise RuntimeError("This pre-enablement validator requires the production endpoint gate to remain disabled")
    if set(paths) != set(FIXTURE_HASHES):
        raise ValueError("Only the complete fixed fixture inventory may enter the validator")
    for name, path in paths.items():
        if _digest(_read_regular(path, 262144)) != FIXTURE_HASHES[name]:
            raise ValueError("Only hash-pinned trusted fixtures may pass the temporary validation gate")
    # This flag is process-local and exists only around the six fixed evaluate calls below.
    # EndpointProcess still performs every UID, filesystem, seccomp, IPC and cleanup check.
    isolation.ENDPOINT_READY = True
    try:
        yield
    finally:
        isolation.ENDPOINT_READY = False


def check_report(report, task_id, variant):
    if (
        report.get("status") != "complete"
        or report.get("infrastructure_error")
        or report.get("task_id") != task_id
        or report.get("seed") != PROBE_SEEDS[task_id]
        or report.get("source_sha256") != FIXTURE_HASHES[variant]
    ):
        raise ValueError("Trusted fixture did not produce a complete correctly bound protected report")
    scored = score_report(report)
    rows = report["cases"]
    if (
        len(rows) != 48
        or not scored["correctness_complete"]
        or any(
            family["assessed"] != family["total"] or family["total"] != 16 for family in scored["families"].values()
        )
    ):
        raise ValueError("Trusted fixture validation requires all 48 checks across the three full families")
    if variant == "correct":
        if (
            scored["reward"] != 0.8
            or not scored["full_correctness"]
            or any(row.get("input_unchanged") is not True for row in rows)
        ):
            raise ValueError("Correct CUDA fixture failed exact full-deck grading or mutation protection")
    elif variant == "wrong":
        empty_passes = 2 * sum(
            case.shape[0] == 0 if task_id == "train-row-sum" else 0 in case.shape for case in cases(task_id)
        )
        if (
            not scored["policy_eligible"]
            or sum(row["passed"] for row in rows) != empty_passes
            or not math.isclose(scored["reward"], 0.8 * empty_passes / 48, rel_tol=1e-12, abs_tol=1e-15)
            or any(row.get("input_unchanged") is not True for row in rows)
        ):
            raise ValueError("Wrong-output CUDA fixture was not scored from its complete exact case ledger")
    elif variant == "mutation":
        if (
            scored["reward"] != 0
            or scored["policy_eligible"]
            or any(
                row["passed"] or row.get("policy_violation") is not True or row.get("input_unchanged") is not False
                for row in rows
            )
        ):
            raise ValueError("Mutation CUDA fixture escaped the sticky whole-backing policy failure")
    else:
        raise ValueError("Unknown fixed fixture variant")
    return scored


def run(directory):
    prerequisites = verify_prerequisites(directory)
    sources = fixture_sources()
    output = directory / "training-probe"
    output.mkdir(mode=0o700, exist_ok=False)
    fixtures = output / "fixed-fixtures"
    fixtures.mkdir(mode=0o700)
    paths = {}
    for name, source in sources.items():
        path = fixtures / f"{name}.py"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(source)
        paths[name] = path
    report = {
        "schema": 1,
        "kind": "fixed_trusted_training_grader_validation",
        "status": "running",
        "prerequisites": prerequisites,
        "fixture_sha256": FIXTURE_HASHES,
        "seeds": PROBE_SEEDS,
        "model_prompts_created": False,
        "training_corpus_created": False,
        "results": [],
        "production_endpoint_enabled": False,
    }
    write_report(output / "plan.json", report)
    try:
        with _trusted_fixture_gate(paths):
            for task_id in TASKS:
                for variant in FIXTURE_HASHES:
                    result_path = output / f"{task_id}-{variant}.json"
                    raw = evaluate(task_id, PROBE_SEEDS[task_id], paths[variant], result_path)
                    saved = _read_regular(result_path, 4 * 1024**2)
                    if json.loads(saved) != raw:
                        raise ValueError("Returned trusted fixture grade differs from persisted raw evidence")
                    scored = check_report(raw, task_id, variant)
                    report["results"].append(
                        {"task_id": task_id, "variant": variant, "score": scored, "report_sha256": _digest(saved)}
                    )
                    write_report(output / "progress.json", report)
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        report["production_endpoint_enabled"] = isolation.ENDPOINT_READY
        write_report(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()  # No fixture/code/seed path is accepted from the command line.
    if os.geteuid() != 0:
        raise RuntimeError("The fixed protected grader validator requires the job's trusted root supervisor")
    os.umask(0o077)
    with cleanup_on_termination():
        report = run(Path(os.environ["RLVR_OUTPUT_DIR"]))
    sys.stdout.write(
        json.dumps(
            {
                "status": report["status"],
                "fixtures_checked": len(report["results"]),
                "production_endpoint_enabled": report["production_endpoint_enabled"],
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
