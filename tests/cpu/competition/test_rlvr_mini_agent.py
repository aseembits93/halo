"""Exact sampled-token evidence from the real mini-swe-agent controller."""

import json

import pytest
from minisweagent.exceptions import TimeExceeded

from competition.rlvr import mini_agent
from competition.rlvr.mini_agent import ActionSample, EpisodeBudget, run_episode


class RecordingEnvironment:
    def __init__(self):
        self.commands = []
        self.timeouts = []
        self.cleaned = False

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {"info": {"environment": "test-double-no-execution"}}

    def execute(self, action, cwd="", *, timeout):
        self.commands.append(action["command"])
        self.timeouts.append(timeout)
        return {"returncode": 0, "output": "tool observation " * 100}

    def cleanup(self):
        self.cleaned = True


def test_real_controller_preserves_invalid_action_tokens_and_observations(tmp_path):
    environment = RecordingEnvironment()
    histories = []

    def generate(history, seed, deadline):
        histories.append(history)
        text = "invalid action" if len(histories) == 1 else "```bash\necho ready\n```"
        return ActionSample([11, 12 + len(histories)], [70 + len(histories)], text, seed, "length")

    result = run_episode(
        instruction="Task with literal {{ braces }}",
        system_prompt="Write CUDA.",
        environment=environment,
        generate=generate,
        budget=EpisodeBudget(actions=3, observation_chars=80),
        seed=42,
        identity={"model": "test-model", "revision": "test-revision", "tokenizer_sha256": "test-only"},
        output=tmp_path / "episode",
    )
    assert result["exit_status"] == "LimitsExceeded"
    assert environment.commands == ["echo ready", "echo ready"]
    assert all(0 < timeout <= 1800 for timeout in environment.timeouts)
    assert environment.cleaned
    assert [turn["completion_ids"] for turn in result["turns"]] == [[71], [72], [73]]
    assert [turn["seed"] for turn in result["turns"]] == [42, 43, 44]
    assert histories[0][1]["content"] == "Task with literal {{ braces }}"
    assert any(message["content"] == "invalid action" for message in histories[1])
    assert "[observation truncated]" in histories[2][-1]["content"]
    stored = json.loads((tmp_path / "episode" / "trajectory.json").read_text())
    assert stored["info"]["config"]["agent_type"] == "minisweagent.agents.default.DefaultAgent"
    assert stored["info"]["model_stats"]["api_calls"] == 3


def test_late_generation_retains_tokens_but_executes_no_command(tmp_path, monkeypatch):
    environment = RecordingEnvironment()
    clock = [0.0]
    monkeypatch.setattr(mini_agent.time, "monotonic", lambda: clock[0])

    def generate(history, seed, deadline):
        clock[0] = deadline + 1
        return ActionSample([1], [2], "```bash\necho late\n```", seed, "eos")

    result = run_episode(
        instruction="Task",
        system_prompt="System",
        environment=environment,
        generate=generate,
        budget=EpisodeBudget(wall_seconds=1),
        seed=2,
        identity={"model": "test", "revision": "test", "tokenizer_sha256": "test"},
        output=tmp_path / "episode",
    )
    assert result["exit_status"] == "TimeExceeded"
    assert result["turns"][0]["completion_ids"] == [2]
    assert environment.commands == []
    assert environment.cleaned


def test_no_action_budget_outcome_remains_an_evaluable_episode(tmp_path):
    environment = RecordingEnvironment()

    def generate(history, seed, deadline):
        raise TimeExceeded({"role": "exit", "content": "TimeExceeded", "extra": {"exit_status": "TimeExceeded"}})

    result = run_episode(
        instruction="Task",
        system_prompt="System",
        environment=environment,
        generate=generate,
        budget=EpisodeBudget(),
        seed=2,
        identity={"model": "test", "revision": "test", "tokenizer_sha256": "test"},
        output=tmp_path / "episode",
    )
    assert result["turns"] == []
    assert result["exit_status"] == "TimeExceeded"
    assert environment.commands == []
    assert environment.cleaned


@pytest.mark.parametrize("ids", [[], [True], [-1], [1.5], [1, 2, 3]])
def test_action_sample_refuses_invalid_tokens_without_truncation(ids):
    sample = ActionSample([1], ids, "text", 3, "length")
    with pytest.raises(ValueError, match="completion_ids"):
        sample.validate(EpisodeBudget(action_tokens=2), 3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
