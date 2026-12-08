"""Grade only trusted captured submissions with the original full-deck family score."""

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from competition.rlvr.staging import TASKS
from competition.rlvr.verifier_sources.bench_common.family_rewards import score
from competition.rlvr.verifier_sources.bench_common.reporting import write_report
from competition.rlvr.verifier_sources.bench_common.rlvr_rewards import TOTALS, components

GRADER_TIMEOUT_SECONDS = 1800
GRADER_CLEANUP_SECONDS = 15
MAX_SUBMISSION_BYTES = 262144


class UnverifiedGraderCleanup(RuntimeError):
    """Stop the job: a forced grader kill cannot attest that its endpoint descendants are gone."""


def _read_regular(path, limit):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > limit:
            raise ValueError("Trusted grading input must be one bounded regular file")
        if before.st_uid != os.geteuid() or before.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ValueError("Trusted grading input has unsafe ownership or write permissions")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            content = stream.read(limit + 1)
        after = os.fstat(descriptor)
        if len(content) > limit or (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("Trusted grading input changed during verification")
        return content
    finally:
        os.close(descriptor)


def invalid_artifact(task, seed, reason):
    """The original full-deck invalid-artifact sentinel, with no fabricated case outcomes."""
    report = {
        "task": task,
        "seed": seed,
        "schema_version": 2,
        "grading_protocol": "full-deck-v1",
        "reward_version": "graded-v1",
        "profile": "full",
        "source_code": "",
        "source_sha256": hashlib.sha256(b"").hexdigest(),
        "source_is_sentinel": True,
        "artifact_valid": False,
        "status": "failed",
        "reward": 0,
        "error": reason,
        "submission_policy": {"status": "not_established"},
        "correctness": {"passed": 0, "total": TOTALS[task], "attempted": 0, "complete": False},
        "correctness_cases": [],
        "timing_complete": False,
        "performance_gate": None,
    }
    report["reward_components"] = components(report, task)
    report["rlvr_reward"] = report["reward_components"]["R"]
    return report


def _run_grader(task, seed, submission, directory):
    sources = Path(__file__).with_name("verifier_sources").resolve()
    allowed = ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "LANG", "LC_ALL")
    environment = {name: os.environ[name] for name in allowed if name in os.environ}
    environment.update(
        PYTHONPATH=os.pathsep.join((str(sources), str(Path(__file__).resolve().parents[2]))),
        HOME=str(directory),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TORCH_CUDA_ARCH_LIST="9.0",
        FLASHINFER_CUDA_ARCH_LIST="9.0",
        MAX_JOBS="2",
    )
    # /proc/<pid>/cmdline is readable across UIDs. Keep hidden seeds out of argv.
    private_request = directory / "request.json"
    descriptor = os.open(private_request, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as request:
        json.dump(
            {
                "task": task,
                "implementation": str(submission),
                "seed": seed,
                "transport": "cuda-ipc",
                "output": str(directory / "result.json"),
            },
            request,
        )
    command = [sys.executable, "-u", "-m", "bench_common.graded_worker", "--request", str(private_request)]
    with (directory / "grader.log").open("xb") as log:
        process = subprocess.Popen(
            command, env=environment, cwd=directory, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            code = process.wait(timeout=GRADER_TIMEOUT_SECONDS)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=GRADER_CLEANUP_SECONDS)
                except subprocess.TimeoutExpired as error:
                    process.kill()
                    process.wait(timeout=5)
                    raise UnverifiedGraderCleanup(
                        "Grader needed SIGKILL; stop this job and preserve diagnostics"
                    ) from error
    if code not in (0, 1):
        raise RuntimeError(f"Protected grader exited {code}; inspect grader.log")


def grade_submission(request) -> dict:
    """Recheck the episode worker's capture, preserving invalid artifacts and refusing infrastructure errors."""
    task, seed = request["task_id"], request["seed"]
    if request.get("schema") != 1 or request.get("operation") != "grade" or task not in TASKS:
        raise ValueError("Expected a schema-1 grade request for an original task")
    if type(seed) is not int or seed < 0:
        raise ValueError("Grading requires an explicit nonnegative integer seed")
    output = Path(request["output_directory"])
    if not output.is_absolute() or output != output.resolve() or not output.is_dir():
        raise ValueError("Grading requires the existing canonical trusted episode directory")
    info = output.stat()
    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("Episode output must be owned by the verifier with mode 0700")
    capture = json.loads(_read_regular(output / "captured.json", MAX_SUBMISSION_BYTES))
    submission = output / "submission.py"
    source = None
    if capture.get("status") == "eligible":
        if capture.get("path") != str(submission) or capture.get("entrypoint") != TASKS[task]:
            raise ValueError("Capture path or entrypoint differs from the original task")
        source = _read_regular(submission, MAX_SUBMISSION_BYTES)
        if type(capture.get("bytes")) is not int or len(source) != capture["bytes"]:
            raise ValueError("Captured submission size changed")
        if hashlib.sha256(source).hexdigest() != capture.get("sha256"):
            raise ValueError("Captured submission hash changed")
    elif capture.get("status") != "policy_failure" or not isinstance(capture.get("reason"), str):
        raise ValueError("Capture did not establish a model outcome")
    directory = output / "grading"
    directory.mkdir(mode=0o700, exist_ok=False)
    try:
        if source is None:
            report = invalid_artifact(task, seed, capture["reason"])
            write_report(directory / "result.json", report)
        else:
            _run_grader(task, seed, submission, directory)
            report = json.loads(_read_regular(directory / "result.json", 16 * 1024**2))
            if report.get("source_sha256") != capture["sha256"]:
                raise ValueError("Protected grader reported a different submitted artifact")
        if report.get("seed") != seed:
            raise ValueError("Protected grader changed the planned input seed")
        result = score(report, task)
        result["protected_report_sha256"] = hashlib.sha256((directory / "result.json").read_bytes()).hexdigest()
        write_report(directory / "family-score.json", result)
        response = {"rewards": {"reward": result["score"]}, "graded_result": report, "family_score": result}
        write_report(directory / "response.json", response)
        return response
    except BaseException as error:
        write_report(
            directory / "infrastructure.json", {"status": "unresolved", "error": f"{type(error).__name__}: {error}"}
        )
        raise
