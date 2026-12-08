"""Halo-side mini-swe episode and protected grading entry point for Harbor."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import time
from contextlib import contextmanager
from pathlib import Path

from competition.rlvr.grading import grade_submission
from competition.rlvr.mini_agent import EpisodeBudget, run_episode
from competition.rlvr.policy import InferenceSettings, SubprocessPolicy
from competition.rlvr.policy_config import COMMAND_TIMEOUT_SECONDS, IDENTITY_TIMEOUT_SECONDS
from competition.rlvr.reference_runtime import load_reference_runtime
from competition.rlvr.sandbox import CommandEnvironment
from competition.rlvr.sandbox_worker import RUNTIME_READ_PATHS
from competition.rlvr.submissions import capture_submission


def load_task(directory: Path, task_id: str) -> tuple[dict, str, bytes]:
    """Bind the complete instruction and starter bytes to the staged task record."""
    metadata = json.loads((directory / "rlvr.json").read_text())
    if metadata["schema"] != 1 or metadata["task_id"] != task_id or not metadata["entrypoint"].isidentifier():
        raise ValueError("Task identity or entrypoint differs from its staging record")
    instruction, starter = (directory / "instruction.md").read_bytes(), (directory / "starter.py").read_bytes()
    for name, content in (("instruction", instruction), ("starter", starter)):
        if hashlib.sha256(content).hexdigest() != metadata[f"{name}_sha256"]:
            raise ValueError(f"Staged {name} bytes differ from their frozen digest")
    return metadata, instruction.decode("utf-8"), starter


def system_prompt(workspace: Path, budget: EpisodeBudget, command_timeout: int) -> str:
    return (
        "You are a coding agent using mini-swe-agent. Implement the complete task by editing "
        f"{workspace}/submission.py. Every response must contain exactly one complete bash code block. "
        "Use noninteractive shell commands to edit code and run your own tests. Embed all CUDA source "
        "and bindings in submission.py; only this file is graded. The task contract is authoritative. "
        "The environment has one NVIDIA H200 (SM90), CUDA 13.2, Python 3.12 and PyTorch 2.11. "
        "Python, nvcc and torch.utils.cpp_extension are installed. Network access is disabled. "
        "The starter is unfinished; implement and test the actual callable. "
        "Files persist between actions, but processes do not. "
        f"Keep commands below {command_timeout} seconds. You have {budget.actions} shell actions. "
        "When finished, run: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    )


@contextmanager
def cleanup_on_termination():
    """Convert Harbor's graceful cancellation into normal Python finally-block cleanup."""

    def terminate(number, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + number)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def collect_episode(request: dict) -> dict:
    budget = EpisodeBudget(**request["budget"])
    settings = InferenceSettings(**request["policy"])
    if (settings.max_prompt_tokens, settings.max_new_tokens) != (budget.prompt_tokens, budget.action_tokens):
        raise ValueError("Inference and episode token budgets differ")
    if type(request["seed"]) is not int or request["seed"] < 0:
        raise ValueError("An explicit nonnegative episode seed is required")
    output, workspace, task = (Path(request[name]) for name in ("output_directory", "workspace", "task_directory"))
    if not all(path.is_absolute() for path in (output, workspace, task)):
        raise ValueError("Episode paths must be absolute")
    if output.resolve().is_relative_to(workspace.resolve()) or task.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("Task sources and episode records must remain outside the candidate workspace")
    if any(task.resolve().is_relative_to(Path(path).resolve()) for path in RUNTIME_READ_PATHS):
        raise ValueError("Task sources must be outside sandbox runtime-readable roots")
    metadata, instruction, starter = load_task(task, request["task_id"])
    public_pythonpath = None
    manifest = os.environ.get("RLVR_REFERENCE_MANIFEST")
    if request["task_id"] in {"deepselect-topk", "opencv-contours"} and not manifest:
        raise RuntimeError("Original evaluation tasks require a validated reference runtime manifest")
    if manifest:
        if request["task_id"] not in {"deepselect-topk", "opencv-contours"}:
            raise ValueError("Reference packages are reserved for the original evaluation tasks")
        public_pythonpath = load_reference_runtime(manifest)["public_pythonpath"]
        if public_pythonpath is None:
            raise RuntimeError("Original task self-tests require the pinned public OpenCV and NumPy target")
    # Keep this path constant across serial episodes so a task group's initial prompts are identical.
    instruction = instruction.replace("/app/submission.py", str(workspace / "submission.py"))
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    policy = SubprocessPolicy(settings, output / "policy")
    identity = policy.identify(time.monotonic() + IDENTITY_TIMEOUT_SECONDS)
    environment = CommandEnvironment(
        workspace,
        command_timeout=min(COMMAND_TIMEOUT_SECONDS, budget.wall_seconds),
        public_pythonpath=public_pythonpath,
    )
    cleaned = False
    try:
        submission = workspace / "submission.py"
        with submission.open("xb") as destination:
            destination.write(starter)
        submission.chmod(0o600)
        os.chown(submission, environment.uid, environment.uid)
        record = run_episode(
            instruction=instruction,
            system_prompt=system_prompt(workspace, budget, int(environment.command_timeout)),
            environment=environment,
            generate=policy,
            budget=budget,
            seed=request["seed"],
            identity=identity,
            output=output / "episode",
        )
        environment.cleanup()
        cleaned = True
        captured = capture_submission(workspace, output / "submission.py", metadata["entrypoint"])
        record["task"] = {
            **metadata,
            "mapped_instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
            "workspace": str(workspace),
        }
        (output / "episode/episode.json").write_text(json.dumps(record, ensure_ascii=False) + "\n")
        (output / "captured.json").write_text(json.dumps(captured, indent=2) + "\n")
        return {"episode": record, "submission": captured}
    finally:
        if not cleaned:
            environment.cleanup()
        if not shutil.rmtree.avoids_symlink_attacks:
            raise RuntimeError("Workspace cleanup requires fd-based symlink-safe rmtree")
        shutil.rmtree(workspace)


def run_request(request: dict) -> dict:
    if request.get("schema") != 1:
        raise ValueError("Unknown episode worker request schema")
    with cleanup_on_termination():
        if request["operation"] == "episode":
            return collect_episode(request)
        if request["operation"] == "grade":
            return grade_submission(request)
        raise ValueError("Unknown episode worker operation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    result = run_request(request)
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
