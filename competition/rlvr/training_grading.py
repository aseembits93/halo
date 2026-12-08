"""Protected full-deck correctness grading for the separate CUDA training contracts."""

import argparse
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from competition.rlvr.grading import (
    GRADER_CLEANUP_SECONDS,
    GRADER_TIMEOUT_SECONDS,
    MAX_SUBMISSION_BYTES,
    UnverifiedGraderCleanup,
    _read_regular,
)
from competition.rlvr.policy_config import InferenceSettings, clean_environment
from competition.rlvr.training_tasks import SEED_OFFSETS, TASKS, VERSION, cases, prepare_case, score_report
from competition.rlvr.verifier_sources.bench_common import isolation
from competition.rlvr.verifier_sources.bench_common.policy import SubmissionPolicyError, check_source
from competition.rlvr.verifier_sources.bench_common.reporting import write_report

POLICY_VERSION = "training-cuda-only-v1"
MAX_OUTPUT_BYTES = 4 * 1024**2


class CaseFailure(ValueError):
    """A completely received candidate result violates its tensor contract."""


class ProtocolFailure(ValueError):
    """Restart the candidate endpoint before another independent check."""


class InfrastructureFailure(RuntimeError):
    """An unresolved verifier/runtime failure must never become a model reward."""


def receive_output(client, expected):
    try:
        response = client._response()
    except isolation.CandidateRequestError:
        raise
    except (ValueError, OSError) as error:
        raise ProtocolFailure(str(error)) from error
    if set(response) != {"outputs"} or not isinstance(response["outputs"], list) or len(response["outputs"]) != 1:
        raise ProtocolFailure("Expected one tensor frame, never a candidate verdict or reward")
    description = response["outputs"][0]
    size = description.get("bytes") if isinstance(description, dict) else None
    if type(size) is not int or not 0 <= size <= MAX_OUTPUT_BYTES:
        raise ProtocolFailure("Invalid bounded output byte count")
    valid = (
        description == expected
        and isinstance(description.get("shape"), list)
        and all(type(dimension) is int for dimension in description["shape"])
        and type(description.get("contiguous")) is bool
        and (description.get("device_index") is None or type(description["device_index"]) is int)
    )
    try:
        if not valid:
            remaining = size
            while remaining:
                chunk = min(remaining, 65536)
                client.read_payload(chunk)
                remaining -= chunk
            raise CaseFailure("Output shape, dtype, device, contiguity or byte count differs from the contract")
        raw = client.read_payload(size) if size else None
    except CaseFailure:
        raise
    except (ValueError, OSError) as error:
        raise ProtocolFailure(str(error)) from error
    dtype = getattr(torch, expected["dtype"])
    if raw is None:
        return torch.empty(expected["shape"], dtype=dtype)
    return torch.frombuffer(raw, dtype=dtype).reshape(expected["shape"])


class TrainingClient(isolation.IsolatedExecutor):
    def __init__(self, implementation):
        try:
            super().__init__(implementation, "agent", timeout=120, executor_module="training_endpoint")
        except isolation.CandidateRequestError:
            raise
        except (ValueError, OSError) as error:
            raise ProtocolFailure(str(error)) from error

    def prepare(self, x, entrypoint):
        try:
            self.prepare_tensors({"x": x}, entrypoint=entrypoint)
        except isolation.CandidateRequestError:
            raise
        except (ValueError, OSError) as error:
            raise ProtocolFailure(str(error)) from error

    def run(self, expected):
        try:
            self.start_request({"op": "run"})
        except (ValueError, OSError) as error:
            raise ProtocolFailure(str(error)) from error
        return receive_output(self, expected)


def _validate_identity(task_id, seed):
    if (
        task_id not in TASKS
        or type(seed) is not int
        or not 0 <= seed < 2**63 - max(SEED_OFFSETS) - len(cases(task_id))
    ):
        raise ValueError("Expected a known training task and an integer seed within the full-deck range")


def _report(task_id, seed, source):
    return {
        "schema": 1,
        "version": VERSION,
        "task_id": task_id,
        "seed": seed,
        "created_at": datetime.now(UTC).isoformat(),
        "source_sha256": hashlib.sha256(source).hexdigest() if source is not None else None,
        "source_bytes": len(source) if source is not None else None,
        "generator_sha256": hashlib.sha256(Path(__file__).with_name("training_tasks.py").read_bytes()).hexdigest(),
        "endpoint_sha256": hashlib.sha256(Path(__file__).with_name("training_endpoint.py").read_bytes()).hexdigest(),
        "status": "pending",
        "policy_eligible": False,
        "policy": {
            "version": POLICY_VERSION,
            "scope": "automated CUDA source/runtime tripwires; independent source review remains required",
        },
        "cases": [],
        "checks_total": len(cases(task_id)) * len(SEED_OFFSETS),
        "timing_complete": False,
        "speed_bonus": 0.0,
        "isolation": isolation.ISOLATION_VERSION,
    }


def _classify(error):
    message = f"{type(error).__name__}: {error}"
    violation = isinstance(error, SubmissionPolicyError) or bool(getattr(error, "policy_violation", False))
    return message[:4000], violation


def _unmutated(backing, original):
    # This comparison runs in the trusted supervisor, including after candidate errors.
    if backing.is_cuda:
        torch.cuda.synchronize(backing.device)
    return torch.equal(backing.detach().cpu(), original)


def _tensor_digest(tensor):
    if tensor.device.type != "cpu":
        raise InfrastructureFailure("Protected evidence hashing requires CPU tensors")
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _evaluate_deck(task_id, seed, implementation, source, *, device, client_factory, persist):
    """The production caller fixes CUDA/client; CPU fakes exercise the entire ledger in tests."""
    _validate_identity(task_id, seed)
    report = _report(task_id, seed, source)
    client = None
    try:
        try:
            report["policy"]["cuda_source_evidence"] = check_source(
                source.decode(),
                forbidden_modules=("competition", "training_tasks", "numpy", "cv2", "PIL", "skimage", "scipy"),
            )
        except (SubmissionPolicyError, SyntaxError, UnicodeError) as error:
            report["policy"]["error"] = f"{type(error).__name__}: {error}"
            report["status"] = "complete"
            return report
        report["policy_eligible"] = True
        for index, case in enumerate(cases(task_id)):
            backing = x = prepared_client = None
            for offset in SEED_OFFSETS:
                input_seed = seed + index + offset
                private = prepare_case(task_id, case, input_seed, device="cpu")
                if backing is None:
                    backing = private.backing.to(device, copy=True)
                    x = backing.as_strided(case.shape, private.input.stride(), private.input.storage_offset())
                else:
                    # Both seed checks overwrite the same exported input allocation.
                    backing.copy_(private.backing)
                expected = {
                    "shape": list(private.expected.shape),
                    "dtype": str(private.expected.dtype).removeprefix("torch."),
                    "device": x.device.type,
                    "device_index": x.device.index,
                    "contiguous": True,
                    "bytes": private.expected.numel() * private.expected.element_size(),
                }
                row = {
                    "id": case.id,
                    "seed": input_seed,
                    "passed": False,
                    "policy_violation": False,
                    "input_backing_sha256": _tensor_digest(private.original_backing),
                    "expected_sha256": _tensor_digest(private.expected),
                    "actual_sha256": None,
                }
                report["active_case"] = {"id": case.id, "seed": input_seed}
                restart = False
                skipped_readback = False
                operational_failure = None
                try:
                    if client is None:
                        client = client_factory(implementation)
                    if prepared_client is not client:
                        client.prepare(x, TASKS[task_id])
                        prepared_client = client
                    if x.is_cuda:
                        torch.cuda.synchronize(x.device)
                    output = client.run(expected)
                    row["actual_sha256"] = _tensor_digest(output)
                    if not torch.equal(output, private.expected):
                        raise CaseFailure("Output differs from the exact private CPU reference")
                    row["passed"] = True
                except isolation.CandidateDeadlineExceeded as error:
                    skipped_readback = True
                    operational_failure = error
                    row.update(error=str(error), error_origin="candidate")
                    report["policy_eligible"] = False
                    report["policy"]["error"] = str(error)
                    report["policy"]["reason"] = "candidate_execution_budget"
                    report["execution_budget"] = error.evidence
                except (isolation.CandidateRequestError, CaseFailure, ProtocolFailure) as error:
                    row["error"], row["policy_violation"] = _classify(error)
                    row["error_origin"] = "candidate"
                    restart = isinstance(error, ProtocolFailure)
                    if client is None:
                        # Candidate import/callable initialization failed independently of inputs.
                        report["policy_eligible"] = False
                        report["policy"]["error"] = "Candidate initialization failed: " + row["error"]
                except BaseException:
                    skipped_readback = True
                    raise
                finally:
                    row["input_unchanged"] = (
                        None if skipped_readback else _unmutated(backing, private.original_backing)
                    )
                    if row["input_unchanged"] is False:
                        row["passed"] = False
                        row["policy_violation"] = True
                        row["error"] = "Input backing storage mutated, including logical values or padding"
                if row["policy_violation"]:
                    report["policy_eligible"] = False
                report["cases"].append(row)
                report.pop("active_case")
                persist(report)
                if operational_failure is not None:
                    report["status"] = "complete"
                    return report
                if restart and client is not None:
                    client.close()
                    client = None
                if client is None and not report["policy_eligible"]:
                    report["status"] = "complete"
                    return report
        report["status"] = "complete"
        return report
    except BaseException as error:
        report["status"] = "infrastructure_error"
        report["infrastructure_error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if client is not None:
                client.close()
        except BaseException as error:
            report["status"] = "infrastructure_error"
            report["infrastructure_error"] = f"Endpoint cleanup failed: {type(error).__name__}: {error}"
            raise
        finally:
            persist(report)


def evaluate(task_id, seed, implementation, result_path):
    """Production grading admits only the validated endpoint provider and one visible CUDA GPU."""
    _validate_identity(task_id, seed)
    if not isolation.ENDPOINT_READY:
        raise InfrastructureFailure("Protected endpoint is not validated; training grading remains disabled")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise InfrastructureFailure("Protected training grading requires exactly one visible CUDA GPU")
    torch.cuda.set_device(0)
    source = _read_regular(Path(implementation), MAX_SUBMISSION_BYTES)
    return _evaluate_deck(
        task_id,
        seed,
        implementation,
        source,
        device="cuda:0",
        client_factory=TrainingClient,
        persist=lambda report: write_report(result_path, report),
    )


def _run_grader(task_id, seed, submission, directory):
    root = Path(__file__).resolve().parents[2]
    environment = clean_environment(InferenceSettings(cache_dir=str(directory / "unused-hf")), directory)
    environment.update(
        PYTHONPATH=os.pathsep.join((str(root), str(Path(__file__).with_name("verifier_sources")))),
        PYTHONUNBUFFERED="1",
        TORCH_CUDA_ARCH_LIST="9.0",
        MAX_JOBS="2",
    )
    request_path = directory / "request.json"
    descriptor = os.open(request_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as destination:
        json.dump(
            {
                "task_id": task_id,
                "seed": seed,
                "implementation": str(submission),
                "output": str(directory / "result.json"),
            },
            destination,
        )
    with (directory / "grader.log").open("xb") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "competition.rlvr.training_grading", "--request", str(request_path)],
            cwd=directory,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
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
                    raise UnverifiedGraderCleanup("Training grader needed SIGKILL; stop the job") from error
    if code != 0:
        raise InfrastructureFailure(f"Protected training grader exited {code}; inspect grader.log")


def grade_training_submission(request: dict) -> dict:
    """Bind the captured artifact to protected raw evidence and the exact correctness-only reward."""
    task_id, seed = request["task_id"], request["seed"]
    if request.get("schema") != 1 or request.get("operation") != "grade":
        raise ValueError("Expected a schema-1 training grade request")
    _validate_identity(task_id, seed)
    location = request.get("episode_directory", request.get("output_directory"))
    if location is None or ("output_directory" in request and request["output_directory"] != location):
        raise ValueError("Expected one unambiguous trusted episode directory")
    output = Path(location)
    if not output.is_absolute() or output != output.resolve() or not output.is_dir():
        raise ValueError("Episode directory must be existing, absolute and canonical")
    metadata = output.stat()
    if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) != 0o700:
        raise ValueError("Episode directory must be verifier-owned with mode 0700")
    capture = json.loads(_read_regular(output / "captured.json", MAX_SUBMISSION_BYTES))
    submission, source = output / "submission.py", None
    if capture.get("status") == "eligible":
        if capture.get("path") != str(submission) or capture.get("entrypoint") != TASKS[task_id]:
            raise ValueError("Capture path or entrypoint differs from the training task")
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
            report = _report(task_id, seed, None)
            report.update(status="complete", artifact_valid=False)
            report["policy"]["error"] = capture["reason"]
            write_report(directory / "result.json", report)
        else:
            _run_grader(task_id, seed, submission, directory)
            report = json.loads(_read_regular(directory / "result.json", 4 * 1024**2))
            if report.get("source_sha256") != capture["sha256"] or report.get("source_bytes") != capture["bytes"]:
                raise ValueError("Protected report differs from the exact captured artifact")
        if report.get("task_id") != task_id or report.get("seed") != seed:
            raise ValueError("Protected report changed the planned task or hidden input seed")
        scored = score_report(report)
        scored["protected_report_sha256"] = hashlib.sha256((directory / "result.json").read_bytes()).hexdigest()
        response = {
            "rewards": {"reward": scored["reward"]},
            "graded_result": report,
            "family_score": scored,
            "captured_sha256": capture.get("sha256"),
        }
        write_report(directory / "family-score.json", scored)
        write_report(directory / "response.json", response)
        return response
    except BaseException as error:
        write_report(
            directory / "infrastructure.json", {"status": "unresolved", "error": f"{type(error).__name__}: {error}"}
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    info = args.request.stat()
    if stat.S_IMODE(info.st_mode) != 0o600:
        raise ValueError("Hidden grader request must have mode 0600")
    request = json.loads(_read_regular(args.request, 16384))
    if set(request) != {"task_id", "seed", "implementation", "output"}:
        raise ValueError("Unexpected hidden training grader request fields")

    def terminate(number, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + number)

    signal.signal(signal.SIGTERM, terminate)
    evaluate(request["task_id"], request["seed"], request["implementation"], Path(request["output"]))


if __name__ == "__main__":
    main()
