"""Real mini-swe-agent episodes with exact sampled-action records for Halo."""

import copy
import importlib.metadata
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import FormatError, TimeExceeded
from minisweagent.models.utils.actions_text import format_observation_messages, parse_regex_actions

MINI_VERSION = "2.4.6"


@dataclass(frozen=True)
class EpisodeBudget:
    actions: int = 6
    prompt_tokens: int = 8192
    action_tokens: int = 4096
    wall_seconds: int = 1800
    observation_chars: int = 4000

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in asdict(self).values()):
            raise ValueError("Episode budgets must be positive integers")


@dataclass(frozen=True)
class ActionSample:
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    seed: int
    finish_reason: str

    def validate(self, budget: EpisodeBudget, expected_seed: int) -> None:
        """Raise on invalid samples without changing, truncating or retokenizing them."""
        for name, cap in (("prompt_ids", budget.prompt_tokens), ("completion_ids", budget.action_tokens)):
            values = getattr(self, name)
            if not values or len(values) > cap or any(type(item) is not int or item < 0 for item in values):
                raise ValueError(f"Invalid {name}: expected 1..{cap} nonnegative integer token IDs")
        if type(self.seed) is not int or self.seed != expected_seed:
            raise ValueError("Generation used a different seed from the planned action")
        if not isinstance(self.text, str) or self.finish_reason not in ("eos", "length"):
            raise ValueError("Generation must record decoded text and an eos/length finish reason")


def _clip_observation(text: str, limit: int) -> str:
    marker = "\n[observation truncated]\n"
    if len(text) <= limit:
        return text
    if limit <= len(marker):
        return text[:limit]
    left = (limit - len(marker)) // 2
    right = limit - len(marker) - left
    return text[:left] + marker + text[-right:]


def _timeout_message() -> dict:
    return {"role": "exit", "content": "TimeExceeded", "extra": {"exit_status": "TimeExceeded"}}


class DeadlineEnvironment:
    def __init__(self, environment: Any, deadline: float):
        self.environment = environment
        self.deadline = deadline

    def get_template_vars(self, **kwargs):
        return self.environment.get_template_vars(**kwargs)

    def serialize(self):
        return self.environment.serialize()

    def execute(self, action, cwd=""):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeExceeded(_timeout_message())
        result = self.environment.execute(action, cwd=cwd, timeout=remaining)
        if time.monotonic() >= self.deadline:
            raise TimeExceeded(_timeout_message())
        return result


class RecordedPolicy:
    def __init__(
        self,
        generate: Callable[[list[dict], int, float], ActionSample],
        budget: EpisodeBudget,
        seed: int,
        identity: dict[str, Any],
        directory: Path,
        deadline: float,
    ):
        self.generate = generate
        self.budget = budget
        self.seed = seed
        self.identity = copy.deepcopy(identity)
        self.directory = directory
        self.deadline = deadline
        self.turns: list[dict] = []

    def get_template_vars(self, **kwargs):
        return {"model_name": self.identity["model"], **kwargs}

    def serialize(self):
        return {"info": {"config": {"model": self.identity}}}

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        bounded = [
            {**output, "output": _clip_observation(str(output.get("output", "")), self.budget.observation_chars)}
            for output in outputs
        ]
        return format_observation_messages(
            bounded,
            observation_template="Exit code: {{ output.returncode }}\n{{ output.output }}",
        )

    def query(self, history, **kwargs):
        if time.monotonic() >= self.deadline:
            raise TimeExceeded(_timeout_message())
        action_index = len(self.turns)
        sample = self.generate(copy.deepcopy(history), self.seed + action_index, self.deadline)
        sample.validate(self.budget, self.seed + action_index)
        record = asdict(sample)
        self.turns.append(record)
        path = self.directory / f"action-{action_index:03d}.json"
        path.write_text(json.dumps({**record, "messages": history}, ensure_ascii=False) + "\n")
        message = self.format_message(role="assistant", content=sample.text, extra={"cost": 0.0})
        if time.monotonic() >= self.deadline:
            raise TimeExceeded(message, _timeout_message())
        try:
            message["extra"]["actions"] = parse_regex_actions(
                sample.text,
                action_regex=r"```(?:bash|mswea_bash_command)[ \t]*\n(.*?)\n```",
                format_error_template="{{ error }} Return exactly one complete bash code block.",
            )
        except FormatError as error:
            # A malformed sampled answer still belongs to the episode's policy gradient.
            raise FormatError(message, *error.messages) from error
        return message


def run_episode(
    *,
    instruction: str,
    system_prompt: str,
    environment: Any,
    generate: Callable[[list[dict], int, float], ActionSample],
    budget: EpisodeBudget,
    seed: int,
    identity: dict[str, Any],
    output: Path,
) -> dict:
    """Run the pinned controller; the environment must enforce execute(timeout=) and reap children in cleanup()."""
    if importlib.metadata.version("mini-swe-agent") != MINI_VERSION:
        raise ValueError(f"This protocol requires mini-swe-agent=={MINI_VERSION}")
    if type(seed) is not int or seed < 0:
        raise ValueError("An explicit nonnegative generation seed is required")
    for key in ("model", "revision", "tokenizer_sha256"):
        if not isinstance(identity.get(key), str) or not identity[key]:
            raise ValueError(f"Missing frozen policy identity: {key}")
    output.mkdir(parents=True, exist_ok=False)
    policy = RecordedPolicy(generate, budget, seed, identity, output, time.monotonic() + budget.wall_seconds)
    agent = DefaultAgent(
        policy,
        DeadlineEnvironment(environment, policy.deadline),
        system_template="{{ system_prompt }}",
        instance_template="{{ task }}",
        step_limit=budget.actions,
        cost_limit=0,
        wall_time_limit_seconds=budget.wall_seconds,
        max_consecutive_format_errors=3,
        output_path=output / "trajectory.json",
    )
    try:
        result = agent.run(task=instruction, system_prompt=system_prompt)
    finally:
        environment.cleanup()
    if not policy.turns and result["exit_status"] not in ("TimeExceeded", "LimitsExceeded"):
        raise RuntimeError("Episode ended without a sampled action or a recorded budget limit")
    record = {
        "harness": "mini-swe-agent",
        "mini_version": MINI_VERSION,
        "policy": identity,
        "budget": asdict(budget),
        "seed": seed,
        "exit_status": result["exit_status"],
        "turns": policy.turns,
    }
    (output / "episode.json").write_text(json.dumps(record, ensure_ascii=False) + "\n")
    return record
