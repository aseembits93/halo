"""Bounded text contexts and a process-per-query mini-swe policy interface."""

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path

from minisweagent.exceptions import TimeExceeded

from competition.rlvr.mini_agent import ActionSample, EpisodeBudget

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"


@dataclass(frozen=True)
class InferenceSettings:
    cache_dir: str
    adapter: str | None = None
    template_path: str = str(Path(__file__).with_name("qwen_action.jinja"))
    max_prompt_tokens: int = 8192
    max_new_tokens: int = 4096
    temperature: float = 0.8
    top_p: float = 1.0
    top_k: int = 0

    def __post_init__(self):
        if not isinstance(self.cache_dir, str) or not Path(self.cache_dir).is_absolute():
            raise ValueError("cache_dir must identify an absolute, predownloaded Hugging Face cache")
        for name in ("max_prompt_tokens", "max_new_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("temperature", "top_p"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.top_p > 1 or type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_p must be at most one and top_k a nonnegative integer")
        if self.adapter is not None and not Path(self.adapter).is_absolute():
            raise ValueError("adapter must be an absolute checkpoint directory")


def settings_fingerprint(settings: InferenceSettings) -> str:
    return hashlib.sha256(json.dumps(asdict(settings), sort_keys=True, allow_nan=False).encode()).hexdigest()


def adapter_fingerprints(adapter: str | None) -> dict[str, str]:
    """Hash the exact safe PEFT files that inference will load."""
    if adapter is None:
        return {}
    result = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with (Path(adapter) / name).open("rb") as source:
            result[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return result


def bounded_prompt(tokenizer, history: list[dict], limit: int) -> tuple[list[int], int]:
    """Keep the system and full task; remove only complete oldest assistant exchanges."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("Prompt cap must be a positive integer")
    if len(history) < 2 or [row.get("role") for row in history[:2]] != ["system", "user"]:
        raise ValueError("History must begin with the system prompt and full task")
    if history[-1].get("role") != "user":
        raise ValueError("Generation history must end with a user observation")
    clean = []
    for index, row in enumerate(history):
        if row.get("role") not in (("system",) if index == 0 else ("user", "assistant")):
            raise ValueError("Only text system/user/assistant histories are supported")
        if not isinstance(row.get("content"), str):
            raise ValueError("Message content must be text")
        clean.append({"role": row["role"], "content": row["content"]})
    initial = clean[:2]
    if (
        len(tokenizer.apply_chat_template(initial, tokenize=True, add_generation_prompt=True, return_dict=False))
        > limit
    ):
        raise ValueError("The full initial task exceeds max_prompt_tokens")
    tail, omitted = clean[2:], 0
    if tail and tail[0]["role"] != "assistant":
        raise ValueError("Post-task history must start with an assistant exchange")
    while True:
        tokens = tokenizer.apply_chat_template(
            initial + tail, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if len(tokens) <= limit:
            return tokens, omitted
        boundary = next((index for index in range(1, len(tail)) if tail[index]["role"] == "assistant"), len(tail))
        tail = tail[boundary:]
        omitted += 1


def clean_environment(settings: InferenceSettings, home: Path) -> dict[str, str]:
    """Allow only runtime variables and use offline, credential-free model loading."""
    names = (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "LANG",
        "LC_ALL",
    )
    result = {name: os.environ[name] for name in names if name in os.environ}
    result.update(
        {
            "HOME": str(home),
            "HF_HOME": str(home / "hf"),
            "HF_HUB_CACHE": settings.cache_dir,
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    return result


def _deadline_error():
    return TimeExceeded({"role": "exit", "content": "TimeExceeded", "extra": {"exit_status": "TimeExceeded"}})


def _kill_process_group(process):
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


class SubprocessPolicy:
    def __init__(self, settings: InferenceSettings, directory: Path):
        self.settings = settings
        self.directory = Path(directory).resolve()
        self.identity = None
        self.requests = 0

    def identify(self, deadline: float) -> dict:
        """Freeze tokenizer, template, generation settings and adapter identity before episodes."""
        response = self._request({"mode": "identity"}, deadline)
        if self.identity is not None and response["identity"] != self.identity:
            raise ValueError("Policy identity changed")
        self.identity = response["identity"]
        return json.loads(json.dumps(self.identity))

    def __call__(self, history: list[dict], seed: int, deadline: float) -> ActionSample:
        if self.identity is None:
            raise ValueError("Call identify before starting the mini-swe episode")
        if type(seed) is not int or seed < 0:
            raise ValueError("Generation seed must be a nonnegative integer")
        response = self._request({"mode": "generate", "messages": history, "seed": seed}, deadline)
        if response["identity"] != self.identity:
            raise ValueError("Generation policy differs from the frozen identity")
        sample = ActionSample(**{name: response[name] for name in ActionSample.__dataclass_fields__})
        sample.validate(
            EpisodeBudget(prompt_tokens=self.settings.max_prompt_tokens, action_tokens=self.settings.max_new_tokens),
            seed,
        )
        if sample.finish_reason == "length" and len(sample.completion_ids) != self.settings.max_new_tokens:
            raise ValueError("Length-stopped completion did not exhaust the declared action cap")
        return sample

    def _request(self, request: dict, deadline: float) -> dict:
        remaining = deadline - time.monotonic()
        if not math.isfinite(remaining) or remaining <= 0:
            raise _deadline_error()
        self.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        home = self.directory / "worker-home"
        home.mkdir(mode=0o700, exist_ok=True)
        prefix = self.directory / f"request-{self.requests:04d}"
        self.requests += 1
        request_path, output_path = prefix.with_suffix(".json"), prefix.with_suffix(".response.json")
        request = {**request, "settings": asdict(self.settings), "expected_identity": self.identity}
        with request_path.open("x") as source:
            json.dump(request, source, ensure_ascii=False, allow_nan=False)
        command = [
            sys.executable,
            "-m",
            "competition.rlvr.inference",
            "--request",
            str(request_path),
            "--output",
            str(output_path),
        ]
        with prefix.with_suffix(".log").open("x") as log:
            process = subprocess.Popen(
                command,
                cwd=Path(__file__).resolve().parents[2],
                env=clean_environment(self.settings, home),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _deadline_error()
                code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired as error:
                raise _deadline_error() from error
            finally:
                _kill_process_group(process)
        if code:
            raise RuntimeError(f"Inference process exited {code}; inspect {prefix.with_suffix('.log')}")
        response = json.loads(output_path.read_text())
        if response.get("settings_sha256") != settings_fingerprint(self.settings):
            raise ValueError("Worker used different inference settings")
        return response
