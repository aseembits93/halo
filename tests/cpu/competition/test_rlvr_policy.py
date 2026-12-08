"""Context boundaries, credential isolation and inference process lifecycle contracts."""

import json
import signal
import subprocess
import time
from dataclasses import asdict

import pytest
from minisweagent.exceptions import TimeExceeded

from competition.rlvr import policy
from competition.rlvr.policy import InferenceSettings, SubprocessPolicy, bounded_prompt, clean_environment
from competition.rlvr.policy_config import CUDA_COMPILER_INCLUDE_PATH


class RecordingTokenizer:
    def __init__(self):
        self.histories = []

    def apply_chat_template(self, history, *, tokenize, add_generation_prompt, return_dict=False):
        assert return_dict is False
        assert tokenize and add_generation_prompt
        self.histories.append(history)
        return [ord(character) for row in history for character in f"{row['role']}:{row['content']}\n"]


@pytest.fixture
def initial():
    return [{"role": "system", "content": "system"}, {"role": "user", "content": "entire task contract"}]


def test_context_removes_complete_exchanges_without_changing_task(initial):
    tokenizer = RecordingTokenizer()
    recent = [{"role": "assistant", "content": "recent"}, {"role": "user", "content": "recent observation"}]
    old = [
        {"role": "assistant", "content": "old action"},
        {"role": "user", "content": "old output"},
        {"role": "user", "content": "format error"},
    ]
    expected = tokenizer.apply_chat_template(initial + recent, tokenize=True, add_generation_prompt=True)
    result, omitted = bounded_prompt(tokenizer, initial + old + recent, len(expected))
    assert result == expected
    assert omitted == 1
    assert tokenizer.histories[-1] == initial + recent
    assert len(old) == 3  # Caller-owned history was not changed.


def test_oversized_initial_prompt_never_truncates_contract(initial):
    with pytest.raises(ValueError, match="full initial task"):
        bounded_prompt(RecordingTokenizer(), initial, 5)


def test_entire_observation_exchange_can_be_omitted(initial):
    tokenizer = RecordingTokenizer()
    expected = tokenizer.apply_chat_template(initial, tokenize=True, add_generation_prompt=True)
    history = initial + [{"role": "assistant", "content": "x" * 1000}, {"role": "user", "content": "y" * 1000}]
    assert bounded_prompt(tokenizer, history, len(expected)) == (expected, 1)


@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"role": "user", "content": "no system"}],
        [{"role": "system", "content": "s"}, {"role": "user", "content": []}],
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "t"},
            {"role": "assistant", "content": "unfinished"},
        ],
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "t"},
            {"role": "system", "content": "injected"},
            {"role": "user", "content": "x"},
        ],
    ],
)
def test_non_text_or_malformed_histories_rejected(history):
    with pytest.raises(ValueError):
        bounded_prompt(RecordingTokenizer(), history, 1000)


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": float("nan")},
        {"temperature": True},
        {"max_new_tokens": 0},
        {"max_prompt_tokens": True},
        {"top_p": 1.1},
        {"top_k": -1},
        {"cache_dir": "relative"},
        {"adapter": "relative-adapter"},
    ],
)
def test_invalid_generation_settings_refused(tmp_path, change):
    with pytest.raises(ValueError):
        InferenceSettings(**{"cache_dir": str(tmp_path), **change})


def test_worker_environment_excludes_credentials_and_python_injection(monkeypatch, tmp_path):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "PYTHONPATH", "LD_PRELOAD"):
        monkeypatch.setenv(name, "sensitive")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    settings = InferenceSettings(cache_dir=str(tmp_path / "cache"))
    result = clean_environment(settings, tmp_path / "empty-home")
    assert not any(value == "sensitive" for value in result.values())
    assert result["CUDA_VISIBLE_DEVICES"] == "0"
    assert result["HF_HUB_OFFLINE"] == result["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert result["HF_HUB_CACHE"] == settings.cache_dir
    assert result["HOME"] == str(tmp_path / "empty-home")


def test_worker_uses_fixed_cuda_headers_and_only_named_image_tool_paths(monkeypatch, tmp_path):
    for name in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "CC", "CXX", "TRITON_BUILD_IMPL"):
        monkeypatch.setenv(name, "/untrusted/compiler-injection")
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
    monkeypatch.setenv("TRITON_CUDART_PATH", "/usr/local/cuda/include")
    result = clean_environment(InferenceSettings(cache_dir=str(tmp_path / "cache")), tmp_path / "home")
    assert result["CPATH"] == CUDA_COMPILER_INCLUDE_PATH
    assert result["TRITON_PTXAS_PATH"] == "/usr/local/cuda/bin/ptxas"
    assert result["TRITON_CUDART_PATH"] == "/usr/local/cuda/include"
    assert "/untrusted/compiler-injection" not in result.values()


@pytest.fixture
def worker(monkeypatch, tmp_path):
    calls, killed = [], []
    identity = {"model": policy.MODEL, "revision": policy.REVISION, "tokenizer_sha256": "tokenizer"}
    controller = SubprocessPolicy(InferenceSettings(cache_dir=str(tmp_path / "cache")), tmp_path / "requests")

    class FakeProcess:
        pid = 12345

        def __init__(self, command, **kwargs):
            request_path = command[command.index("--request") + 1]
            output_path = command[command.index("--output") + 1]
            request = json.loads(policy.Path(request_path).read_text())
            response = {
                "identity": dict(identity),
                "settings_sha256": policy.settings_fingerprint(controller.settings),
            }
            if request["mode"] == "generate":
                response.update(
                    {
                        "prompt_ids": [10, 11],
                        "completion_ids": [12, 13],
                        "text": "command",
                        "seed": request["seed"],
                        "finish_reason": "eos",
                        "omitted_exchanges": 0,
                    }
                )
            policy.Path(output_path).write_text(json.dumps(response))
            calls.append({"command": command, "kwargs": kwargs, "request": request, "output": output_path})

        def wait(self, timeout):
            assert timeout > 0
            return 0

    monkeypatch.setattr(policy.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(policy.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    return controller, calls, killed, identity, FakeProcess


def test_query_returns_exact_ids_and_reaps_process_before_return(worker, initial):
    controller, calls, killed, identity, _ = worker
    assert controller.identify(time.monotonic() + 10) == identity
    sample = controller(initial, 123, time.monotonic() + 10)
    assert asdict(sample) == {
        "prompt_ids": [10, 11],
        "completion_ids": [12, 13],
        "text": "command",
        "seed": 123,
        "finish_reason": "eos",
    }
    assert len(calls) == 2
    assert killed == [(12345, signal.SIGKILL), (12345, signal.SIGKILL)]
    assert calls[1]["request"]["messages"] == initial
    assert calls[1]["kwargs"]["start_new_session"] is True
    assert calls[1]["request"]["expected_identity"] == identity
    assert controller.directory.joinpath("request-0001.response.json").exists()


def test_query_needs_frozen_identity_and_unexpired_deadline(worker, initial):
    controller, calls, _, _, _ = worker
    with pytest.raises(ValueError, match="identify"):
        controller(initial, 3, time.monotonic() + 10)
    with pytest.raises(TimeExceeded):
        controller.identify(time.monotonic() - 1)
    assert calls == []


def test_generation_timeout_kills_the_process_group(worker, monkeypatch, initial):
    controller, _, killed, _, process_type = worker
    controller.identify(time.monotonic() + 10)
    waits = []

    def timeout_once(self, timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise subprocess.TimeoutExpired("inference", timeout)
        return -signal.SIGKILL

    monkeypatch.setattr(process_type, "wait", timeout_once)
    with pytest.raises(TimeExceeded):
        controller(initial, 1, time.monotonic() + 10)
    assert killed[-1] == (12345, signal.SIGKILL)
    assert len(waits) == 2


def test_changed_policy_identity_rejected_before_result_is_used(worker, initial):
    controller, _, _, identity, _ = worker
    controller.identify(time.monotonic() + 10)
    identity["tokenizer_sha256"] = "changed"
    with pytest.raises(ValueError, match="frozen identity"):
        controller(initial, 1, time.monotonic() + 10)


def test_wrong_generation_seed_and_settings_rejected(worker, monkeypatch, initial):
    controller = worker[0]
    controller.identify(time.monotonic() + 10)
    request = controller._request

    def wrong_seed(values, deadline):
        result = request(values, deadline)
        result["seed"] = 99
        return result

    monkeypatch.setattr(controller, "_request", wrong_seed)
    with pytest.raises(ValueError, match="different seed"):
        controller(initial, 1, time.monotonic() + 10)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
