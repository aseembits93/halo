"""Protected complete-deck supervisor. Staged as bench_common.graded_worker."""

import argparse
import hashlib
import importlib
import logging
import math
import signal
from datetime import UTC, datetime
from pathlib import Path

import torch

from bench_common.isolation import ISOLATION_VERSION, CandidateDeadlineExceeded, CandidateRequestError
from bench_common.policy import SubmissionPolicyError
from bench_common.reporting import write_report
from bench_common.request import load_request
from bench_common.rlvr_rewards import TOTALS, VERSION, components


class InfrastructureFailure(RuntimeError):
    pass


class CaseFailure(ValueError):
    pass


class ProtocolFailure(ValueError):
    """The endpoint must be restarted before another independent case."""


class CompleteDeckClient:
    def prepare_tensors(self, *args, **kwargs):
        try:
            return super().prepare_tensors(*args, **kwargs)
        except CandidateRequestError:
            raise
        except (OSError, ValueError) as error:
            raise ProtocolFailure(str(error)) from error

    def send_run(self, profile_label):
        try:
            self.start_request({"op": "run", "profile_label": profile_label})
        except (OSError, ValueError) as error:
            raise ProtocolFailure(str(error)) from error


def receive_outputs(client, expected, limit):
    try:
        response = client._response()
    except CandidateRequestError:
        raise  # Fully framed per-call error; the endpoint stays usable.
    except (ValueError, OSError) as error:
        raise ProtocolFailure(str(error)) from error
    descriptions = response.get("outputs")
    if not isinstance(descriptions, list) or len(descriptions) > 8:
        raise ProtocolFailure("Invalid tensor output frame")
    sizes = []
    for description in descriptions:
        size = 0 if description is None else description.get("bytes") if isinstance(description, dict) else None
        if type(size) is not int or size < 0:
            raise ProtocolFailure("Invalid output byte count")
        sizes.append(size)
    if sum(sizes) > limit:
        raise ProtocolFailure("Output exceeds the bounded transport envelope")
    valid = descriptions == expected
    result = []
    try:
        for size, description in zip(sizes, descriptions, strict=False):
            if not valid:
                # Consume malformed-shape payloads completely, then test the next case.
                while size:
                    chunk = min(size, 65536)
                    client.read_payload(chunk)
                    size -= chunk
            elif description is None:
                result.append(None)
            elif size:
                raw = client.read_payload(size)
                result.append(
                    torch.frombuffer(raw, dtype=getattr(torch, description["dtype"])).reshape(description["shape"])
                )
            else:
                result.append(torch.empty(description["shape"], dtype=getattr(torch, description["dtype"])))
    except (ValueError, OSError) as error:
        raise ProtocolFailure(str(error)) from error
    if not valid:
        raise CaseFailure("Invalid output shape, dtype, device, or byte count")
    return tuple(result)


def client_types(task):
    if task == "deepselect-topk":
        IsolatedSubmission = importlib.import_module("deepselect_bench.isolation").IsolatedSubmission

        class Client(CompleteDeckClient, IsolatedSubmission):
            def run(self, profile_label=None):
                self.send_run(profile_label)
                expected = [
                    {
                        "shape": self.shape,
                        "dtype": dtype,
                        "device": self.device,
                        "bytes": math.prod(self.shape) * getattr(torch, dtype).itemsize,
                    }
                    for dtype in self.dtypes
                ]
                if not self.values_required:
                    expected[0] = None
                return receive_outputs(self, expected, 128 * 1024**2)
    else:
        ContourClient = importlib.import_module("contour_bench.isolation").ContourClient

        class Client(CompleteDeckClient, ContourClient):
            def run(self, expected_shapes, profile_label=None):
                self.send_run(profile_label)
                expected = [
                    {"shape": list(shape), "dtype": "int32", "device": self.device, "bytes": math.prod(shape) * 4}
                    for shape in expected_shapes
                ]
                return receive_outputs(self, expected, max(128 * 1024**2, self.area * 84 + 4))

    return Client


def classify(error):
    text = f"{type(error).__name__}: {error}"
    violation = (
        isinstance(error, SubmissionPolicyError)
        or getattr(error, "policy_violation", False)
        or "input mutated" in text
        or "end mutated" in text
    )
    return text[:2000], violation


def execution_budget_failure(report, error):
    report["submission_policy"]["status"] = "failed"
    report["submission_policy"]["reason"] = "candidate_execution_budget"
    report["error"] = str(error)
    report["error_origin"] = "candidate"
    report["execution_budget"] = error.evidence
    report["timing_complete"] = False
    report["performance_gate"] = None
    report["reward"] = 0


def evaluate(args):
    task = args.task
    package = "deepselect_bench" if task == "deepselect-topk" else "contour_bench"
    original = importlib.import_module(package + ".worker")
    policy = importlib.import_module(package + ".policy")
    Client = client_types(task)
    source = Path(args.implementation).read_bytes()
    report = {
        "schema_version": 2,
        "grading_protocol": "full-deck-v1",
        "reward_version": VERSION,
        "profile": "full",
        "task": task,
        "created_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_code": source.decode(),
        "isolation": ISOLATION_VERSION,
        "hardware": original.hardware("cuda") if task == "deepselect-topk" else original.hardware(),
        "protocol": {
            "timer": original.TIMER,
            "warmup": 10,
            "repeats": 30,
            "correctness_deck": original.INPUT_VERSION,
            "reference": original.REFERENCE_VERSION,
        },
        "submission_policy": {
            "version": policy.POLICY_VERSION,
            "status": "pending",
            "scope": "original automated source and runtime guards",
        },
        "correctness": {"passed": 0, "total": TOTALS[task], "attempted": 0, "complete": False},
        "correctness_cases": [],
        "cases": [],
        "diagnostics": [],
        "timing_complete": False,
        "performance_gate": None,
        "reward": 0,
        "status": "failed",
        "error": None,
    }
    client = None
    try:
        try:
            report["cuda_evidence"] = policy.check_source(source.decode())
        except (SubmissionPolicyError, SyntaxError) as error:
            report["submission_policy"]["status"] = "failed"
            report["error"] = str(error)
            report["error_origin"] = "candidate"
            return finish(report, task)
        deck = (
            original.correctness_cases("all", False)
            if task == "deepselect-topk"
            else original.correctness_cases(False)
        )
        assert len(deck) * 2 == TOTALS[task]
        private_pool = torch.cuda.MemPool() if task == "deepselect-topk" and args.transport == "cuda-ipc" else None
        report["submission_policy"]["status"] = "passed"
        for index, case in enumerate(deck):
            prepared_client = None
            for seed in (args.seed + index, args.seed + 104729 + index):
                row = {"id": case.id, "seed": seed, "passed": False, "policy_violation": False}
                report["correctness"]["attempted"] += 1
                initializing = client is None
                try:
                    if client is None:
                        client = Client(args.implementation, "agent")
                    if prepared_client is not client:
                        # Preserve the original repeated-call contract: two fresh
                        # seeds overwrite the same exposed input buffers per case.
                        if task == "deepselect-topk":
                            x, end = original.make_input(
                                case, args.seed + index, "cpu" if args.transport == "host-mapped" else "cuda"
                            )
                            client.prepare(x, case.k, original.kwargs_for(case, end))
                        else:
                            cpu, exposed = original.prepare(client, case, "agent")
                        prepared_client = client
                    if task == "deepselect-topk":
                        original._call(client, x, end, case, seed, private_pool)
                    else:
                        original.checked_request(client, case, seed, cpu, exposed)
                    row["passed"] = True
                    report["correctness"]["passed"] += 1
                except CandidateDeadlineExceeded as error:
                    row.update(error=str(error), error_origin="candidate", input_unchanged=None)
                    report["correctness_cases"].append(row)
                    execution_budget_failure(report, error)
                    return finish(report, task)
                except (CandidateRequestError, ValueError, AssertionError) as error:
                    row["error"], row["policy_violation"] = classify(error)
                    row["error_origin"] = "candidate"
                    if row["policy_violation"]:
                        report["submission_policy"]["status"] = "failed"
                    if initializing and client is None:
                        # No callable artifact was loaded, independent of any case input.
                        report["submission_policy"]["status"] = (
                            "failed" if row["policy_violation"] else "not_established"
                        )
                        report["error"] = "Candidate initialization failed: " + row["error"]
                        report["error_origin"] = "candidate"
                        report["correctness_cases"].append(row)
                        return finish(report, task)
                    if isinstance(error, ProtocolFailure):
                        if client is not None:
                            client.close()
                        client = None
                report["correctness_cases"].append(row)
            if index % 50 == 0:
                logging.info(f"checked {2 * (index + 1)}/{TOTALS[task]}, passed {report['correctness']['passed']}")
        report["correctness"]["complete"] = True
        if report["correctness"]["passed"] != TOTALS[task] or report["submission_policy"]["status"] != "passed":
            return finish(report, task)
        # Original timing functions, case decks, warmups/repeats, diagnostics and gates.
        try:
            if task == "deepselect-topk":
                report["cases"] = original.timed_cases(client, args, private_pool)
            else:
                report["cases"] = original.timed_cases(client, args, "agent", original.performance_cases())
                report["diagnostics"] = original.timed_cases(client, args, "agent", original.DIAGNOSTIC_CASES)
        except CandidateDeadlineExceeded as error:
            execution_budget_failure(report, error)
            return finish(report, task)
        except (CandidateRequestError, ValueError, AssertionError) as error:
            report["error"], violation = classify(error)
            report["error_origin"] = "candidate"
            if violation:
                report["submission_policy"]["status"] = "failed"
            return finish(report, task)
        client.close()
        client = None
        try:
            with Client("reference", "baseline") as baseline:
                anchor = (
                    original.timed_cases(baseline, args, private_pool)
                    if task == "deepselect-topk"
                    else original.timed_cases(baseline, args, "baseline", original.performance_cases())
                )
            report["performance_gate"] = original.performance_gate(report["cases"], anchor)
        except Exception as error:
            raise InfrastructureFailure(f"Trusted timing baseline failed: {error}") from error
        report["timing_complete"] = True
        report["reward"] = int(report["performance_gate"]["passed"])
        report["status"] = "passed"
        return finish(report, task)
    except Exception as error:
        report.update(
            status="infrastructure_error",
            error=f"{type(error).__name__}: {error}",
            error_origin="verifier",
            reward=None,
            rlvr_reward=None,
        )
        return report
    finally:
        if client is not None:
            client.close()


def finish(report, task):
    report["reward_components"] = components(report, task)
    report["rlvr_reward"] = report["reward_components"]["R"]
    return report


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    args = load_request(parser.parse_args().request, TOTALS)
    args.warmup, args.repeats, args.workload, args.smoke, args.device = 10, 30, "all", False, "cuda"

    def terminate(*_):
        raise SystemExit("evaluation terminated")

    signal.signal(signal.SIGTERM, terminate)
    torch.set_num_threads(4)
    report = evaluate(args)
    write_report(args.output, report)
    logging.info({k: report[k] for k in ("status", "correctness", "submission_policy", "reward", "rlvr_reward")})
    raise SystemExit(2 if report["status"] == "infrastructure_error" else int(not report["reward"]))


if __name__ == "__main__":
    main()
