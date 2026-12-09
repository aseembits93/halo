"""Protected training grades retain full decks, mutation failures, and exact capture binding."""

import copy
import hashlib
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from competition.rlvr import training_grading as grading
from competition.rlvr.training_tasks import (
    CURRICULUM_TASKS,
    SEED_OFFSETS,
    TASKS,
    VERSION,
    cases,
    entrypoint,
    reference,
    score_report,
)
from competition.rlvr.verifier_sources.bench_common.reporting import write_report
from competition.rlvr.verifier_sources.bench_common.wire import read_exact

SOURCE = b'kernel_source = "__global__ void unfinished() {}"\ndef row_sum(x):\n    raise NotImplementedError\n'


class FakeClients:
    def __init__(self, task_id, mode="correct"):
        self.task_id, self.mode = task_id, mode
        self.calls, self.preparations, self.closed, self.pointers = 0, [], 0, []

    def __call__(self, implementation):
        owner = self

        class Client:
            def prepare(self, x, entrypoint):
                assert entrypoint == {**TASKS, **CURRICULUM_TASKS}[owner.task_id]
                self.x = x
                owner.preparations.append((tuple(x.shape), entrypoint))

            def run(self, expected):
                position = owner.calls
                owner.calls += 1
                owner.pointers.append(self.x.untyped_storage().data_ptr())
                if owner.mode == "one-family-fails" and position < 16:
                    raise grading.CaseFailure("wrong answer")
                if position == 0:
                    if owner.mode == "protocol":
                        raise grading.ProtocolFailure("broken result frame")
                    if owner.mode == "infrastructure":
                        raise RuntimeError("trusted runtime unavailable")
                    if owner.mode == "policy":
                        raise grading.isolation.CandidateRequestError("framework arithmetic", policy_violation=True)
                    if owner.mode == "mutation-and-error":
                        storage = self.x.untyped_storage()
                        backing = torch.empty(0, dtype=self.x.dtype).set_(
                            storage, 0, (storage.nbytes() // self.x.element_size(),), (1,)
                        )
                        backing[0] += 1
                        raise grading.isolation.CandidateRequestError("candidate raised after writing input")
                result = reference(owner.task_id, self.x)
                assert expected["shape"] == list(result.shape)
                return result

            def close(self):
                owner.closed += 1

        return Client()


def evaluate_cpu(task_id, mode="correct"):
    clients = FakeClients(task_id, mode)
    persisted = []
    report = grading._evaluate_deck(
        task_id,
        31001,
        Path("never-executed.py"),
        SOURCE,
        device="cpu",
        client_factory=clients,
        persist=lambda row: persisted.append(copy.deepcopy(row)),
    )
    return report, clients, persisted


@pytest.mark.parametrize("task_id", {**TASKS, **CURRICULUM_TASKS})
def test_protected_deck_checks_all_seeds_and_reuses_inputs_without_exposing_references(task_id):
    report, clients, persisted = evaluate_cpu(task_id)
    expected = [
        (case.id, 31001 + index + offset) for index, case in enumerate(cases(task_id)) for offset in SEED_OFFSETS
    ]
    assert [(row["id"], row["seed"]) for row in report["cases"]] == expected
    assert clients.calls == 48 and len(clients.preparations) == 24 and clients.closed == 1
    assert all(left == right for left, right in zip(clients.pointers[::2], clients.pointers[1::2], strict=True))
    assert report["timing_complete"] is False and report["speed_bonus"] == 0
    assert score_report(report)["reward"] == 0.8
    assert persisted[-1]["status"] == "complete"
    assert all(family["total"] == family["passed"] == 16 for family in score_report(report)["families"].values())


def test_case_errors_do_not_short_circuit_or_drop_a_family():
    report, clients, _ = evaluate_cpu("train-row-sum", "one-family-fails")
    score = score_report(report)
    assert clients.calls == 48 and score["correctness_complete"]
    assert score["reward"] == pytest.approx(0.8 * 2 / 3)
    assert score["families"]["shape_edges"]["passed"] == 0


@pytest.mark.parametrize("mode", ["policy", "mutation-and-error"])
def test_policy_failure_is_sticky_and_mutation_checked_even_after_candidate_error(mode):
    report, clients, _ = evaluate_cpu("train-row-sum", mode)
    assert clients.calls == 48
    assert report["cases"][0]["policy_violation"]
    assert not report["cases"][0]["passed"]
    assert score_report(report)["reward"] == 0
    assert not score_report(report)["policy_eligible"]
    if mode == "mutation-and-error":
        assert "backing storage mutated" in report["cases"][0]["error"]


def test_protocol_failure_restarts_candidate_and_preserves_failed_case_in_denominator():
    report, clients, _ = evaluate_cpu("train-row-sum", "protocol")
    assert clients.calls == 48 and clients.closed == 2 and len(clients.preparations) == 25
    assert not report["cases"][0]["passed"]
    assert score_report(report)["reward"] == pytest.approx(0.8 * 47 / 48)


def test_infrastructure_failure_is_preserved_and_never_scored():
    clients, persisted = FakeClients("train-row-sum", "infrastructure"), []
    with pytest.raises(RuntimeError, match="trusted runtime unavailable"):
        grading._evaluate_deck(
            "train-row-sum",
            42,
            Path("unused.py"),
            SOURCE,
            device="cpu",
            client_factory=clients,
            persist=persisted.append,
        )
    assert clients.closed == 1
    assert persisted[-1]["active_case"] == {"id": cases("train-row-sum")[0].id, "seed": 42}
    with pytest.raises(ValueError, match="Unresolved"):
        score_report(persisted[-1])


def test_source_policy_failure_never_launches_endpoint():
    def refuse_launch(_):
        raise AssertionError("source-rejected candidate must not execute")

    report = grading._evaluate_deck(
        "train-row-sum",
        3,
        Path("unused.py"),
        b"import triton\n",
        device="cpu",
        client_factory=refuse_launch,
        persist=lambda _: None,
    )
    score = score_report(report)
    assert score["reward"] == 0 and not score["correctness_complete"]
    assert score["C_family"] is None and report["cases"] == []


def test_production_grader_remains_disabled_before_endpoint_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(grading.isolation, "ENDPOINT_READY", False)
    with pytest.raises(grading.InfrastructureFailure, match="not validated"):
        grading.evaluate("train-row-sum", 4, tmp_path / "submission.py", tmp_path / "result.json")


def expected_frame():
    return {"shape": [2], "dtype": "int64", "device": "cuda", "device_index": 0, "contiguous": True, "bytes": 16}


@pytest.mark.parametrize("change", ["contiguity", "dtype", "wrong-device", "integer-bool", "verdict", "oversize"])
def test_output_transport_rejects_candidate_verdicts_and_invalid_tensor_contracts(change):
    expected = expected_frame()
    description = dict(expected)
    if change == "contiguity":
        description["contiguous"] = False
    elif change == "dtype":
        description["dtype"] = "float64"
    elif change == "wrong-device":
        description["device_index"] = 1
    elif change == "integer-bool":
        description["contiguous"] = 1
    elif change == "oversize":
        description["bytes"] = grading.MAX_OUTPUT_BYTES + 1
    response = {"outputs": [description]}
    if change == "verdict":
        response["reward"] = 1.0
    sender, receiver = socket.socketpair()
    try:
        sender.sendall(bytes(16))
        client = SimpleNamespace(
            sock=receiver, _response=lambda: response, read_payload=lambda size: read_exact(receiver, size)
        )
        with pytest.raises((grading.CaseFailure, grading.ProtocolFailure)):
            grading.receive_output(client, expected)
        if change not in ("oversize", "verdict"):
            # A complete malformed tensor payload was consumed; the next frame stays aligned.
            sender.sendall(b"next")
            assert receiver.recv(4) == b"next"
    finally:
        sender.close()
        receiver.close()


def test_output_transport_compares_bytes_and_handles_empty_tensors():
    sender, receiver = socket.socketpair()
    try:
        expected = expected_frame()
        values = torch.tensor([2**40, -(2**40)], dtype=torch.int64)
        sender.sendall(values.numpy().tobytes())
        client = SimpleNamespace(
            sock=receiver,
            _response=lambda: {"outputs": [expected]},
            read_payload=lambda size: read_exact(receiver, size),
        )
        assert torch.equal(grading.receive_output(client, expected), values)
        expected.update(shape=[0], bytes=0)
        assert grading.receive_output(client, expected).shape == (0,)
    finally:
        sender.close()
        receiver.close()


def captured_episode(tmp_path, task_id="train-row-sum"):
    episode = tmp_path / "episode"
    episode.mkdir(mode=0o700)
    submission = episode / "submission.py"
    submission.write_bytes(SOURCE)
    captured = {
        "status": "eligible",
        "path": str(submission),
        "entrypoint": entrypoint(task_id),
        "bytes": len(SOURCE),
        "sha256": hashlib.sha256(SOURCE).hexdigest(),
    }
    (episode / "captured.json").write_text(json.dumps(captured))
    return episode, {
        "schema": 1,
        "operation": "grade",
        "task_id": task_id,
        "episode_directory": str(episode),
        "seed": 71,
    }


def complete_report(seed, task_id="train-row-sum"):
    report = grading._report(task_id, seed, SOURCE)
    report.update(version=VERSION, status="complete", policy_eligible=True)
    report["cases"] = [
        {"id": case.id, "seed": seed + index + offset, "passed": True, "policy_violation": False}
        for index, case in enumerate(cases(task_id))
        for offset in SEED_OFFSETS
    ]
    return report


@pytest.mark.parametrize("task", {**TASKS, **CURRICULUM_TASKS})
def test_grade_response_binds_complete_raw_report_to_exact_captured_digest(monkeypatch, tmp_path, task):
    episode, request = captured_episode(tmp_path, task)

    def grader(task_id, seed, submission, directory):
        assert task_id == task and submission == episode / "submission.py"
        write_report(directory / "result.json", complete_report(seed, task))

    monkeypatch.setattr(grading, "_run_grader", grader)
    response = grading.grade_training_submission(request)
    assert response["rewards"] == {"reward": 0.8}
    assert (
        response["captured_sha256"] == response["graded_result"]["source_sha256"] == hashlib.sha256(SOURCE).hexdigest()
    )
    assert len(response["graded_result"]["cases"]) == 48
    assert (
        response["family_score"]["protected_report_sha256"]
        == hashlib.sha256((episode / "grading/result.json").read_bytes()).hexdigest()
    )


def test_capture_tampering_is_refused_before_worker_launch(tmp_path):
    episode, request = captured_episode(tmp_path)
    (episode / "submission.py").write_bytes(SOURCE + b"# changed\n")
    with pytest.raises(ValueError, match="size changed"):
        grading.grade_training_submission(request)
    assert not (episode / "grading").exists()


def test_invalid_capture_preserves_zero_and_unassessed_cases(tmp_path):
    episode, request = captured_episode(tmp_path)
    (episode / "captured.json").write_text(json.dumps({"status": "policy_failure", "reason": "missing entrypoint"}))
    result = grading.grade_training_submission(request)
    assert result["rewards"] == {"reward": 0.0}
    assert result["graded_result"]["cases"] == [] and result["family_score"]["C_family"] is None


def test_worker_infrastructure_failure_produces_no_reward(monkeypatch, tmp_path):
    episode, request = captured_episode(tmp_path)

    def failed(*_):
        raise grading.InfrastructureFailure("confinement provider unavailable")

    monkeypatch.setattr(grading, "_run_grader", failed)
    with pytest.raises(grading.InfrastructureFailure, match="confinement"):
        grading.grade_training_submission(request)
    assert json.loads((episode / "grading/infrastructure.json").read_text())["status"] == "unresolved"
    assert not (episode / "grading/response.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
