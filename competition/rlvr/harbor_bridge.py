"""Native Harbor trials delegating isolated episodes and protected grading to Halo Python.

Uses Harbor 0.27.0's public import-path interfaces (Apache-2.0); no upstream code copied.
Harbor dependencies belong in a separate import target, never the Halo interpreter stack.
"""

import argparse
import asyncio
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import re
import signal
import tomllib
from dataclasses import asdict
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.models.task.config import NetworkMode
from harbor.models.task.task import strip_canary
from harbor.models.trial.config import TrialConfig
from harbor.models.verifier.result import VerifierResult
from harbor.trial.trial import Trial
from harbor.verifier.base import BaseVerifier

from competition.rlvr.policy_config import (
    IDENTITY_TIMEOUT_SECONDS,
    InferenceSettings,
    clean_environment,
    settings_fingerprint,
)
from competition.rlvr.reference_runtime import load_reference_runtime

HARBOR_VERSION = "0.27.0"
TERMINATION_GRACE_SECONDS = 20
SETUP_ALLOWANCE_SECONDS = IDENTITY_TIMEOUT_SECONDS + 60


class UnsafeWorkerTermination(RuntimeError):
    """Abort the entire job: a forcibly killed worker cannot attest sandbox cleanup."""


def validate_request(request: dict) -> dict:
    """Fill inference defaults in a detached request; reject unsafe paths or differing token budgets."""
    expected = {
        "schema",
        "operation",
        "task_id",
        "task_directory",
        "output_directory",
        "workspace",
        "budget",
        "seed",
        "policy",
    }
    if set(request) != expected or type(request["schema"]) is not int or request["schema"] != 1:
        raise ValueError("Expected the complete episode worker schema 1 request")
    if request["operation"] != "episode" or not re.fullmatch(r"[a-zA-Z0-9_-]+", request["task_id"]):
        raise ValueError("A named task and initial episode operation are required")
    if type(request["seed"]) is not int or request["seed"] < 0:
        raise ValueError("An explicit nonnegative integer seed is required")
    budget = request["budget"]
    if set(budget) != {"actions", "prompt_tokens", "action_tokens", "wall_seconds", "observation_chars"} or any(
        type(value) is not int or value < 1 for value in budget.values()
    ):
        raise ValueError("Expected complete positive integer EpisodeBudget fields")
    policy = asdict(InferenceSettings(**request["policy"]))
    if (policy.get("max_prompt_tokens"), policy.get("max_new_tokens")) != (
        budget["prompt_tokens"],
        budget["action_tokens"],
    ):
        raise ValueError("Episode and inference token budgets must match")
    paths = [Path(request[key]) for key in ("task_directory", "output_directory", "workspace")]
    paths.append(Path(policy["cache_dir"]))
    if any(not path.is_absolute() or path != path.resolve() for path in paths):
        raise ValueError("Worker paths must be absolute and canonical")
    workspace = paths[2]
    if any(
        path.is_relative_to(workspace) or workspace.is_relative_to(path) for path in (paths[0], paths[1], paths[3])
    ):
        raise ValueError("The candidate workspace must be separate from task, output and model storage")
    return json.loads(json.dumps({**request, "policy": policy}, sort_keys=True, allow_nan=False))


class HaloEnvironment(BaseEnvironment):
    def __init__(self, *args, worker_request: dict, halo_python: str, **kwargs):
        self.request = validate_request(worker_request)
        self.halo_python = halo_python
        self.responses: dict[str, dict] = {}
        self.process = None
        self.started = False
        super().__init__(*args, **kwargs)
        self.control = self.trial_paths.trial_dir / "bridge"
        self.forced_kill = self.trial_paths.trial_dir / "forced-worker-kill.json"

    @staticmethod
    def type() -> str:
        return "halo-landlock"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(gpus=True, disable_internet=True)

    def validate_network_policy_support(self, network_policy=None) -> None:
        policy = network_policy or self._network_policy
        if policy.network_mode != NetworkMode.NO_NETWORK or policy.allowed_hosts:
            raise ValueError("The Halo worker supports only static no-network trials")

    def _validate_definition(self):
        if not self.environment_dir.is_dir():
            raise FileNotFoundError("A staged Harbor environment directory is required")
        config = self.task_env_config
        if config.gpus != 1 or self._override_gpus not in (None, 1):
            raise ValueError("Each trial requires exactly one already allocated GPU")
        if config.healthcheck or config.mcp_servers or config.env or config.skills_dir or self._host_mounts:
            raise ValueError("Worker trials do not accept healthchecks, MCP, environment overlays, skills or mounts")
        if self._persistent_env:
            raise ValueError("Worker trials do not accept persistent environment overlays")
        if not Path(self.halo_python).is_absolute():
            raise ValueError("halo_python must identify the original system interpreter by absolute path")

    async def start(self, force_build: bool) -> None:
        if force_build or self.started or Path(self.request["workspace"]).exists():
            raise ValueError("Worker trials require a new workspace and cannot build an image")
        self.control.mkdir(mode=0o700, exist_ok=False)
        (self.control / "home").mkdir(mode=0o700)
        (self.control / "home" / "hf").mkdir(mode=0o700)
        self.started = True

    async def stop(self, delete: bool):
        if self.process is not None:
            await self._stop_worker(self.process)
        self.started = False

    async def run_worker(self, operation: str) -> dict:
        if (
            not self.started
            or self.process is not None
            or operation not in ("episode", "grade")
            or operation in self.responses
        ):
            raise RuntimeError("Invalid or repeated worker phase")
        if operation == "grade" and "episode" not in self.responses:
            raise RuntimeError("Grading cannot precede the completed episode")
        request_path, output_path = (self.control / f"{operation}-{name}.json" for name in ("request", "response"))
        request_path.write_text(json.dumps({**self.request, "operation": operation}, allow_nan=False) + "\n")
        environment = {
            **clean_environment(InferenceSettings(**self.request["policy"]), self.control / "home"),
            "RLVR_OUTPUT_DIR": self.request["output_directory"],
        }
        if manifest := os.environ.get("RLVR_REFERENCE_MANIFEST"):
            environment["RLVR_REFERENCE_MANIFEST"] = load_reference_runtime(manifest)["RLVR_REFERENCE_MANIFEST"]
        with (self.control / f"{operation}.log").open("wb") as log:
            self.process = await asyncio.create_subprocess_exec(
                self.halo_python,
                "-m",
                "competition.rlvr.episode_worker",
                "--request",
                str(request_path),
                "--output",
                str(output_path),
                cwd=Path(__file__).resolve().parents[2],
                env=environment,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
            process = self.process
            try:
                await process.wait()
            finally:
                await asyncio.shield(self._stop_worker(process))
                self.process = None
        if process.returncode != 0:
            raise RuntimeError(f"{operation} worker failed; inspect {operation}.log")
        response = json.loads(output_path.read_text())
        if not isinstance(response, dict):
            raise ValueError("The worker must return a JSON object")
        json.dumps(response, allow_nan=False)
        self.responses[operation] = response
        return response

    async def _stop_worker(self, process) -> None:
        if process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=TERMINATION_GRACE_SECONDS)
        except TimeoutError:
            self.forced_kill.write_text(json.dumps({"pid": process.pid, "cleanup_unverified": True}) + "\n")
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None) -> ExecResult:
        raise NotImplementedError("Generic shell execution is unavailable; use the isolated episode worker")

    async def is_dir(self, path, user=None) -> bool:
        if str(path) not in ("/logs/agent", "/logs/artifacts", "/app/submission.py"):
            raise ValueError("Unrecognized worker artifact path")
        return str(path) != "/app/submission.py"

    async def upload_file(self, source_path, target_path):
        raise NotImplementedError("Arbitrary file upload is unavailable in worker trials")

    async def upload_dir(self, source_dir, target_dir):
        if str(target_dir) != "/logs/agent" or Path(source_dir) != self.trial_paths.agent_dir:
            raise ValueError("Only trusted Harbor agent log synchronization is supported")

    async def download_dir(self, source_dir, target_dir):
        if str(source_dir) == "/logs/agent" and Path(target_dir) == self.trial_paths.agent_dir:
            return
        if str(source_dir) != "/logs/artifacts":
            raise ValueError("Only trusted Harbor agent logs and declared artifacts can be downloaded")
        Path(target_dir).mkdir(parents=True, exist_ok=True)

    async def download_file(self, source_path, target_path):
        if str(source_path) != "/app/submission.py":
            raise ValueError("Only the captured submission can be downloaded")
        report = self.responses.get("episode", {}).get("submission", {})
        if report.get("status") != "eligible":
            raise FileNotFoundError("The episode did not produce an eligible submission")
        source = Path(report["path"])
        output = Path(self.request["output_directory"])
        if source.is_symlink() or not source.resolve().is_relative_to(output):
            raise ValueError("Captured submission must remain in trusted worker output storage")
        content = source.read_bytes()
        if len(content) != report["bytes"] or hashlib.sha256(content).hexdigest() != report["sha256"]:
            raise ValueError("Captured submission changed after worker cleanup")
        Path(target_path).write_bytes(content)


class MiniEpisodeAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "halo-mini-swe-agent"

    def version(self):
        return None

    async def setup(self, environment) -> None:
        if not isinstance(environment, HaloEnvironment):
            raise TypeError("MiniEpisodeAgent requires HaloEnvironment")

    async def run(self, instruction, environment, context) -> None:
        request = environment.request
        if instruction != strip_canary((Path(request["task_directory"]) / "instruction.md").read_text()):
            raise ValueError("Harbor supplied a different task instruction")
        response = await environment.run_worker("episode")
        episode = response["episode"]
        if response["submission"].get("status") not in ("eligible", "policy_failure"):
            raise ValueError("Episode worker returned an invalid submission capture verdict")
        if episode["seed"] != request["seed"] or episode["budget"] != request["budget"]:
            raise ValueError("Episode worker changed the frozen seed or budget")
        expected = settings_fingerprint(InferenceSettings(**request["policy"]))
        if episode["policy"]["settings_sha256"] != expected:
            raise ValueError("Episode worker changed the frozen inference settings")
        context.n_input_tokens = sum(len(turn["prompt_ids"]) for turn in episode["turns"])
        context.n_output_tokens = sum(len(turn["completion_ids"]) for turn in episode["turns"])
        context.n_cache_tokens = 0
        context.metadata = {"task_id": request["task_id"], "seed": request["seed"], "policy": episode["policy"]}
        (self.logs_dir / "episode.json").write_text(json.dumps(response, allow_nan=False) + "\n")


class ProtectedVerifier(BaseVerifier):
    async def verify(self) -> VerifierResult:
        if not isinstance(self.environment, HaloEnvironment) or "episode" not in self.environment.responses:
            raise RuntimeError("Protected grading requires a completed isolated episode")
        response = await self.environment.run_worker("grade")
        rewards = response["rewards"]
        reward = rewards.get("reward")
        if (
            set(rewards) != {"reward"}
            or type(reward) not in (float, int)
            or not math.isfinite(reward)
            or not 0 <= reward <= 1
        ):
            raise ValueError("Protected grading must return one finite reward in [0, 1]")
        if not isinstance(response.get("graded_result"), dict) or not response["graded_result"]:
            raise ValueError("Protected grading must retain its independent evidence")
        (self.trial_paths.verifier_dir / "graded-result.json").write_text(json.dumps(response, allow_nan=False) + "\n")
        return VerifierResult(rewards=rewards)


def build_trial_config(
    request: dict, *, halo_python: str, trials_dir: Path, trial_name: str, grade_timeout_seconds: int
) -> TrialConfig:
    request = validate_request(request)
    if type(grade_timeout_seconds) is not int or grade_timeout_seconds < 1:
        raise ValueError("A positive protected grading timeout is required")
    if not Path(trials_dir).is_absolute() or not re.fullmatch(r"[a-zA-Z0-9_-]+", trial_name):
        raise ValueError("An absolute trial output directory and safe trial name are required")
    task = tomllib.loads((Path(request["task_directory"]) / "task.toml").read_text())
    if task.get("steps") or task.get("verifier", {}).get("environment_mode", "shared") != "shared":
        raise ValueError("The bridge accepts only single-step tasks with the protected custom verifier")
    if task.get("artifacts", []) not in ([], ["/app/submission.py"]):
        raise ValueError("The only allowed candidate artifact is /app/submission.py")
    return TrialConfig.model_validate(
        {
            "task": {"path": request["task_directory"]},
            "trial_name": trial_name,
            "trials_dir": trials_dir,
            "agent": {
                "import_path": "competition.rlvr.harbor_bridge:MiniEpisodeAgent",
                "skip_model_parsing": True,
                "override_timeout_sec": request["budget"]["wall_seconds"]
                + SETUP_ALLOWANCE_SECONDS
                + TERMINATION_GRACE_SECONDS,
            },
            "environment": {
                "import_path": "competition.rlvr.harbor_bridge:HaloEnvironment",
                "kwargs": {"worker_request": request, "halo_python": halo_python},
            },
            "verifier": {
                "import_path": "competition.rlvr.harbor_bridge:ProtectedVerifier",
                "override_timeout_sec": grade_timeout_seconds,
            },
            "artifacts": [] if task.get("artifacts") else ["/app/submission.py"],
        }
    )


async def run_trial(request: dict, **kwargs) -> dict:
    """Run real Harbor orchestration; infrastructure errors never become scored zeroes."""
    if importlib.metadata.version("harbor") != HARBOR_VERSION:
        raise ValueError(f"This bridge requires harbor=={HARBOR_VERSION} in its isolated dependency target")
    trial = await Trial.create(build_trial_config(request, **kwargs))
    if (
        trial.task.config.verifier.environment is not None
        or trial.task.config.verifier.collect
        or trial.task.config.agent.user is not None
    ):
        raise ValueError("Task-side verifier environments, collect commands and agent users are unsupported")
    result = await trial.run()
    if trial.agent_environment.forced_kill.exists():
        raise UnsafeWorkerTermination("Worker cleanup is unverified; abort this job and tear down its container")
    if result.exception_info is not None or result.verifier_result is None:
        raise RuntimeError(f"Harbor trial is incomplete; inspect {trial.paths.trial_dir}")
    responses = trial.agent_environment.responses
    if result.verifier_result.rewards != responses["grade"]["rewards"]:
        raise RuntimeError("Harbor reward differs from the protected worker evidence")
    if responses["episode"]["submission"]["status"] == "eligible":
        manifest = json.loads((trial.paths.artifacts_dir / "manifest.json").read_text())
        submission = [entry for entry in manifest if entry["source"] == "/app/submission.py"]
        if len(submission) != 1 or submission[0]["status"] != "ok":
            raise RuntimeError("Harbor could not preserve the eligible submission artifact")
    return {
        "harbor": result.model_dump(mode="json"),
        **responses["episode"],
        "graded_result": responses["grade"]["graded_result"],
    }


async def _run_cli(request, options):
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, current.cancel)
    try:
        return await run_trial(request, **options)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--halo-python")
    parser.add_argument("--trials-dir", type=Path)
    parser.add_argument("--trial-name")
    parser.add_argument("--grade-timeout-seconds", type=int)
    args = parser.parse_args()
    options = {key: value for key, value in vars(args).items() if key != "config"}
    if args.config:
        if any(value is not None for value in options.values()):
            parser.error("--config cannot be combined with legacy launch arguments")
        document = json.loads(args.config.read_text())
        if set(document) != set(options):
            parser.error("Private launch config must contain the complete Harbor launch fields")
        options = document
    elif any(value is None for value in options.values()):
        parser.error("Provide --config or all legacy launch arguments")
    request = json.loads(Path(options.pop("request")).read_text())
    output = Path(options.pop("output"))
    options["trials_dir"] = Path(options["trials_dir"])
    result = asyncio.run(_run_cli(request, options))
    with output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
