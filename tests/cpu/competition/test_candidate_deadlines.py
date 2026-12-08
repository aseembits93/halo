"""Only supervisor deadlines with verified cleanup and CUDA health become zero model outcomes."""

import copy
import hashlib
import io
import json
import signal
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import deadline_probe, gpu_health, training_grading
from competition.rlvr.training_tasks import reference, score_report
from competition.rlvr.verifier_sources.bench_common import isolation, wire
from competition.rlvr.verifier_sources.bench_common.family_rewards import catalog, score
from competition.rlvr.verifier_sources.bench_common.rlvr_rewards import TOTALS, components, infrastructure_error

HEALTH = {"schema": 1, "status": "passed", "elements": 64, "sum": 85536}
SOURCE = b'cuda_source = "__global__ void unused() {}"\ndef row_sum(x): raise NotImplementedError\n'


@pytest.fixture
def client(monkeypatch):
    value = object.__new__(isolation.IsolatedExecutor)
    events = []
    value.kind, value.phase, value.timeout, value.deadline = "agent", "run", 120, 1000
    value.closed, value.inputs = False, ("producer-storage",)
    value.sock = SimpleNamespace(settimeout=lambda _: None)
    value.process = SimpleNamespace(wait=lambda timeout: events.append("endpoint-exit"))
    value.log = io.BytesIO()

    def close():
        assert value.inputs == ("producer-storage",)
        events.extend(("uid-reaped", "grants-restored", "exports-released"))

    def health():
        assert value.closed and value.inputs == ()
        assert events[-3:] == ["uid-reaped", "grants-restored", "exports-released"]
        events.append("trusted-health")
        return copy.deepcopy(HEALTH)

    value.endpoint = SimpleNamespace(close=close)
    monkeypatch.setattr(isolation, "send", lambda *args, **kwargs: None)
    monkeypatch.setattr(isolation, "verify_cuda_recovery", health)
    return value, events


def test_supervisor_deadline_reaps_uid_before_recovery_and_typed_model_failure(client):
    value, events = client
    with pytest.raises(isolation.CandidateDeadlineExceeded) as raised:
        value._expired(TimeoutError("timed out"))
    assert events == ["endpoint-exit", "uid-reaped", "grants-restored", "exports-released", "trusted-health"]
    evidence = raised.value.evidence
    assert evidence["uid_cleanup_verified"] and evidence["cuda_health"] == HEALTH
    assert evidence["phase"] == "run" and evidence["limit_seconds"] == 120
    assert evidence["transport_diagnostic"] == "timed out"


@pytest.mark.parametrize(("kind", "phase"), [("baseline", "run"), ("agent", "runtime_ready")])
def test_readiness_and_baseline_deadlines_never_become_model_rewards(client, kind, phase):
    value, events = client
    value.kind, value.phase = kind, phase
    with pytest.raises(isolation.EndpointInfrastructureError, match="Trusted"):
        value._expired(TimeoutError("timed out"))
    assert "trusted-health" not in events


@pytest.mark.parametrize("failure", ["cleanup", "health"])
def test_cleanup_or_health_failure_remains_infrastructure(monkeypatch, client, failure):
    value, events = client

    def fail():
        raise isolation.EndpointInfrastructureError("injected trusted failure")

    if failure == "cleanup":
        value.endpoint.close = fail
    else:
        monkeypatch.setattr(isolation, "verify_cuda_recovery", fail)
    with pytest.raises(isolation.EndpointInfrastructureError):
        value._expired(TimeoutError("timed out"))
    assert "trusted-health" not in events


def test_framed_candidate_error_text_cannot_forge_a_deadline_or_infrastructure(monkeypatch, client):
    value, events = client
    text = "timed out; out of memory; no kernel image; no module named 'torch'"
    monkeypatch.setattr(isolation, "receive", lambda *args, **kwargs: ({"error": text}, []))
    with pytest.raises(isolation.CandidateRequestError) as raised:
        value._response()
    assert str(raised.value) == text and events == []
    assert infrastructure_error(text) and not infrastructure_error(text, origin="candidate")
    assert infrastructure_error("ordinary text", origin="verifier")


def test_candidate_cannot_supply_a_protected_error_origin(monkeypatch, client):
    value, _ = client
    value.log = SimpleNamespace(flush=lambda: None, fileno=lambda: 1)
    monkeypatch.setattr(isolation.os, "pread", lambda *args: b"")
    monkeypatch.setattr(
        isolation, "receive", lambda *args, **kwargs: ({"error": "text", "error_origin": "verifier"}, [])
    )
    with pytest.raises(ValueError, match="invalid endpoint error frame"):
        value._response()


def test_header_and_multiple_payload_chunks_share_one_absolute_deadline(monkeypatch):
    state = SimpleNamespace(now=10.0, timeout=120, body=bytearray(b"{}abc"))
    monkeypatch.setattr(wire.time, "monotonic", lambda: state.now)

    def prefix(*args):
        state.now += 0.4
        return struct.pack("!I", 2), [], 0, None

    def next_byte(view):
        view[0] = state.body.pop(0)
        state.now += 0.5
        return 1

    channel = SimpleNamespace(
        gettimeout=lambda: state.timeout,
        settimeout=lambda value: setattr(state, "timeout", value),
        recvmsg=prefix,
        recv_into=next_byte,
    )
    assert wire.receive(channel, deadline=12)[0] == {}
    assert wire.read_exact(channel, 1, deadline=12) == b"a"
    assert wire.read_exact(channel, 1, deadline=12) == b"b"
    with pytest.raises(TimeoutError, match="deadline"):
        wire.read_exact(channel, 1, deadline=12)
    assert state.body == b"c" and state.timeout == 120


@pytest.mark.parametrize("operation", ["header", "payload", "send"])
def test_every_transport_timeout_uses_the_same_cleanup_path(monkeypatch, client, operation):
    value, events = client

    def fail(*args, **kwargs):
        raise TimeoutError("timed out")

    if operation == "header":
        monkeypatch.setattr(isolation, "receive", fail)
        call = value._response
    elif operation == "payload":
        monkeypatch.setattr(isolation, "read_exact", fail)

        def call():
            return value.read_payload(4)
    else:
        original = isolation.send
        monkeypatch.setattr(
            isolation,
            "send",
            lambda sock, message, *args, **kwargs: original(sock, message) if message["op"] == "close" else fail(),
        )

        def call():
            return value.start_request({"op": "run"})

    with pytest.raises(isolation.CandidateDeadlineExceeded):
        call()
    assert events[-1] == "trusted-health"


@pytest.mark.parametrize("failure", ["deadline", "infrastructure"])
def test_training_skips_backing_reads_after_deadline_or_trusted_failure(monkeypatch, failure):
    evidence = {
        "origin": "supervisor",
        "phase": "run",
        "limit_seconds": 120,
        "uid_cleanup_verified": True,
        "cuda_health": HEALTH,
    }
    error = (
        isolation.CandidateDeadlineExceeded(evidence)
        if failure == "deadline"
        else isolation.EndpointInfrastructureError("lost device")
    )
    calls, persisted = [], []

    class Client:
        def prepare(self, x, entrypoint):
            pass

        def run(self, expected):
            calls.append("attempted")
            raise error

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(training_grading, "_unmutated", lambda *args: pytest.fail("must not inspect GPU backing"))
    arguments = {
        "task_id": "train-row-sum",
        "seed": 12,
        "implementation": Path("unused.py"),
        "source": SOURCE,
        "device": "cpu",
        "client_factory": lambda _: Client(),
        "persist": lambda report: persisted.append(copy.deepcopy(report)),
    }
    if failure == "infrastructure":
        with pytest.raises(isolation.EndpointInfrastructureError):
            training_grading._evaluate_deck(**arguments)
        assert persisted[-1]["status"] == "infrastructure_error"
    else:
        report = training_grading._evaluate_deck(**arguments)
        assert report["status"] == "complete" and len(report["cases"]) == 1
        assert report["cases"][0]["input_unchanged"] is None
        scored = score_report(report)
        assert scored["reward"] == 0 and scored["C_family"] is None and not scored["correctness_complete"]
        assert report["execution_budget"] == evidence
    assert calls == ["attempted", "closed"]


def test_ordinary_candidate_exception_preserves_full_ledger_and_partial_credit():
    calls = []

    class Client:
        def prepare(self, x, entrypoint):
            self.x = x

        def run(self, expected):
            calls.append(1)
            if len(calls) == 1:
                raise isolation.CandidateRequestError("out of memory; timed out; candidate-authored text")
            return reference("train-row-sum", self.x)

        def close(self):
            pass

    report = training_grading._evaluate_deck(
        "train-row-sum",
        2,
        Path("unused.py"),
        SOURCE,
        device="cpu",
        client_factory=lambda _: Client(),
        persist=lambda _: None,
    )
    assert len(report["cases"]) == 48 and len(calls) == 48
    assert report["cases"][0]["error_origin"] == "candidate"
    assert score_report(report)["reward"] == pytest.approx(0.8 * 47 / 48)


@pytest.mark.parametrize("task", TOTALS)
def test_original_family_score_preserves_operational_failure_prefix_as_zero(task):
    source, seed = "fixed synthetic source", 123
    case = next(iter(catalog(task)))
    report = {
        "grading_protocol": "full-deck-v1",
        "reward_version": "graded-v1",
        "profile": "full",
        "task": task,
        "source_code": source,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "seed": seed,
        "status": "failed",
        "error": "Candidate execution budget exceeded",
        "error_origin": "candidate",
        "submission_policy": {"status": "failed", "reason": "candidate_execution_budget"},
        "correctness": {"passed": 0, "total": TOTALS[task], "attempted": 1, "complete": False},
        "correctness_cases": [
            {
                "id": case,
                "seed": seed,
                "passed": False,
                "policy_violation": False,
                "input_unchanged": None,
                "error": "timed out",
                "error_origin": "candidate",
            }
        ],
        "cases": [],
        "diagnostics": [],
        "timing_complete": False,
        "performance_gate": None,
        "reward": 0,
    }
    report["reward_components"] = components(report, task)
    report["rlvr_reward"] = report["reward_components"]["R"]
    result = score(report, task)
    assert result["score"] == 0 and result["C_family"] is None
    assert sum(row["assessed"] for row in result["families"].values()) == 1
    assert sum(row["total"] for row in result["families"].values()) == TOTALS[task]


def test_fixed_deadline_probe_source_is_finite_and_immutable():
    source = deadline_probe.fixture_source()
    assert hashlib.sha256(source).hexdigest() == deadline_probe.FIXTURE_SHA256
    assert b"time.sleep(5)" in source and b"while" not in source


def test_changed_probe_source_cannot_open_even_the_process_local_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(deadline_probe, "verify_prerequisites", lambda _: {})
    monkeypatch.setattr(deadline_probe, "FIXTURE", tmp_path / "changed.txt")
    (tmp_path / "changed.txt").write_text("raise RuntimeError('changed')\n")
    monkeypatch.setattr(isolation, "ENDPOINT_READY", False)
    monkeypatch.setattr(deadline_probe, "TrainingClient", lambda _: pytest.fail("must not execute changed fixture"))
    with pytest.raises(ValueError, match="fixture changed"):
        deadline_probe.run(tmp_path)
    assert isolation.ENDPOINT_READY is False


def test_recovery_probe_is_bounded_and_killed_on_timeout(monkeypatch):
    events, launched = [], []

    class Process:
        pid = 12345
        returncode = None

        def wait(self, timeout):
            events.append(("wait", timeout))
            if len(events) == 1:
                raise subprocess.TimeoutExpired("fixed CUDA health", timeout)
            self.returncode = -signal.SIGKILL
            return self.returncode

        def poll(self):
            return self.returncode

    def launch(command, **options):
        launched.append((command, options))
        return Process()

    monkeypatch.setenv("HF_TOKEN", "synthetic-not-a-credential")
    monkeypatch.setattr(gpu_health.subprocess, "Popen", launch)
    monkeypatch.setattr(gpu_health.os, "killpg", lambda pid, number: events.append(("killpg", pid, number)))
    with pytest.raises(subprocess.TimeoutExpired):
        gpu_health.verify_cuda_recovery()
    assert events == [("wait", 45), ("killpg", 12345, signal.SIGKILL), ("wait", 10)]
    assert launched[0][0][1:4] == ["-m", "competition.rlvr.gpu_health", "--output"]
    assert "HF_TOKEN" not in launched[0][1]["env"]


def test_wrong_trusted_recovery_result_cannot_attest_device_health(monkeypatch):
    def launch(command, **options):
        output = Path(command[-1])
        result = {
            **HEALTH,
            "sum": -1,
            "source_sha256": hashlib.sha256(Path(gpu_health.__file__).read_bytes()).hexdigest(),
        }
        output.write_text(json.dumps(result))
        return SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0)

    monkeypatch.setattr(gpu_health.subprocess, "Popen", launch)
    with pytest.raises(RuntimeError, match="evidence changed"):
        gpu_health.verify_cuda_recovery()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
