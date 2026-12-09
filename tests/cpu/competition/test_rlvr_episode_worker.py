"""Episode orchestration binds task bytes and cleans the candidate before preserving artifacts."""

import hashlib
import json
import os
from dataclasses import asdict

import pytest

from competition.rlvr import episode_worker as worker
from competition.rlvr.mini_agent import EpisodeBudget
from competition.rlvr.policy_config import InferenceSettings
from competition.rlvr.training_tasks import CURRICULUM_TASKS, stage_training_tasks


@pytest.fixture
def episode_request(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    instruction = b"Implement /app/submission.py. Keep the string /apple unchanged.\n"
    starter = b"def solve(x):\n    raise NotImplementedError\n"
    (task / "instruction.md").write_bytes(instruction)
    (task / "starter.py").write_bytes(starter)
    (task / "rlvr.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "task_id": "diagnostic",
                "entrypoint": "solve",
                "instruction_sha256": hashlib.sha256(instruction).hexdigest(),
                "starter_sha256": hashlib.sha256(starter).hexdigest(),
            }
        )
    )
    return {
        "schema": 1,
        "operation": "episode",
        "task_id": "diagnostic",
        "task_directory": str(task),
        "output_directory": str(tmp_path / "records"),
        "workspace": str(tmp_path / "candidate"),
        "budget": asdict(EpisodeBudget()),
        "seed": 17,
        "policy": asdict(InferenceSettings(cache_dir=str(tmp_path / "model-cache"))),
    }


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.delenv("RLVR_REFERENCE_MANIFEST", raising=False)
    state = {"cleaned": False, "identity_calls": 0}

    class Environment:
        def __init__(self, path, command_timeout, public_pythonpath=None):
            self.path, self.command_timeout, self.uid = path, command_timeout, os.geteuid()
            state["public_pythonpath"] = public_pythonpath
            path.mkdir(exist_ok=False)

        def cleanup(self):
            state["cleaned"] = True

    class Policy:
        def __init__(self, *args):
            pass

        def identify(self, deadline):
            state["identity_calls"] += 1
            return {"model": "synthetic-worker-test"}

    def episode(**kwargs):
        state["instruction"] = kwargs["instruction"]
        kwargs["output"].mkdir()
        (kwargs["environment"].path / "submission.py").write_text("def solve(x): return x\n")
        return {"seed": kwargs["seed"], "turns": [], "budget": asdict(kwargs["budget"])}

    capture = worker.capture_submission

    def checked_capture(*args):
        assert state["cleaned"], "Candidate processes must stop before capture"
        return capture(*args)

    monkeypatch.setattr(worker, "CommandEnvironment", Environment)
    monkeypatch.setattr(worker, "SubprocessPolicy", Policy)
    monkeypatch.setattr(worker, "run_episode", episode)
    monkeypatch.setattr(worker, "capture_submission", checked_capture)
    return state


def test_complete_artifact_is_captured_after_cleanup_and_workspace_is_removed(episode_request, runtime):
    result = worker.run_request(episode_request)
    workspace, output = worker.Path(episode_request["workspace"]), worker.Path(episode_request["output_directory"])
    assert result["submission"]["status"] == "eligible"
    assert (output / "submission.py").read_text() == "def solve(x): return x\n"
    assert not workspace.exists()
    assert runtime["cleaned"]
    assert str(workspace / "submission.py") in runtime["instruction"]
    assert "/apple" in runtime["instruction"]
    assert (
        result["episode"]["task"]["mapped_instruction_sha256"]
        == hashlib.sha256(runtime["instruction"].encode()).hexdigest()
    )


@pytest.mark.parametrize("task_id", CURRICULUM_TASKS)
def test_corrected_first_action_prompt_matches_the_actual_prefilled_workspace_file(
    episode_request, runtime, monkeypatch, tmp_path, task_id
):
    staged = tmp_path / "corrected-tasks"
    stage_training_tasks(staged, profile="scaffolded-v2")
    episode_request.update(task_id=task_id, task_directory=str(staged / task_id))
    starter = (staged / task_id / "starter.py").read_bytes()

    def inspect_initial_episode(**kwargs):
        workspace = worker.Path(episode_request["workspace"])
        assert (workspace / "submission.py").read_bytes() == starter
        instruction = kwargs["instruction"]
        assert f"already exists at `{workspace}/submission.py`" in instruction
        assert "/app/submission.py" not in instruction and "starter.py" not in instruction
        embedded = instruction.split("```python\n", 1)[1].split("```\n", 1)[0]
        assert embedded.encode() == starter
        assert str(workspace / "submission.py") in kwargs["system_prompt"]
        kwargs["output"].mkdir()
        return {"seed": kwargs["seed"], "turns": [], "budget": asdict(kwargs["budget"])}

    monkeypatch.setattr(worker, "run_episode", inspect_initial_episode)
    result = worker.collect_episode(episode_request)
    assert result["submission"]["status"] == "eligible"
    assert (worker.Path(episode_request["output_directory"]) / "submission.py").read_bytes() == starter
    assert runtime["cleaned"]


@pytest.mark.parametrize("filename", ["instruction.md", "starter.py"])
def test_changed_task_bytes_are_refused_before_model_initialization(episode_request, runtime, filename):
    (worker.Path(episode_request["task_directory"]) / filename).write_text("changed")
    with pytest.raises(ValueError, match="frozen digest"):
        worker.run_request(episode_request)
    assert runtime["identity_calls"] == 0


def test_inference_budget_mismatch_is_refused_before_model_initialization(episode_request, runtime):
    episode_request["policy"]["max_new_tokens"] -= 1
    with pytest.raises(ValueError, match="token budgets differ"):
        worker.run_request(episode_request)
    assert runtime["identity_calls"] == 0


def test_infrastructure_error_cleans_workspace_and_does_not_create_a_scored_episode(
    episode_request, runtime, monkeypatch
):
    def failed_episode(**kwargs):
        raise RuntimeError("inference infrastructure failed")

    monkeypatch.setattr(worker, "run_episode", failed_episode)
    with pytest.raises(RuntimeError, match="inference infrastructure"):
        worker.run_request(episode_request)
    assert runtime["cleaned"]
    assert not worker.Path(episode_request["workspace"]).exists()
    assert not (worker.Path(episode_request["output_directory"]) / "captured.json").exists()


def test_task_sources_in_runtime_readable_roots_are_refused(episode_request, runtime):
    episode_request["task_directory"] = "/usr/hidden-grader"
    with pytest.raises(ValueError, match="runtime-readable"):
        worker.run_request(episode_request)
    assert runtime["identity_calls"] == 0


@pytest.mark.parametrize("public", [None, "/tmp/pinned-public-opencv"])
def test_reference_handoff_exposes_only_public_self_test_packages(episode_request, runtime, monkeypatch, public):
    task = worker.Path(episode_request["task_directory"]) / "rlvr.json"
    metadata = json.loads(task.read_text())
    metadata["task_id"] = episode_request["task_id"] = "opencv-contours"
    task.write_text(json.dumps(metadata))
    monkeypatch.setenv("RLVR_REFERENCE_MANIFEST", "/private/reference-runtime.json")
    monkeypatch.setattr(
        worker,
        "load_reference_runtime",
        lambda path: {
            "public_pythonpath": public,
            "PYTHONPATH": "/private/grader-packages",
            "FLASHINFER_WORKSPACE_BASE": "/private/jit-cache",
        },
    )
    if public is None:
        with pytest.raises(RuntimeError, match="self-tests require"):
            worker.run_request(episode_request)
        assert runtime["identity_calls"] == 0
    else:
        worker.run_request(episode_request)
        assert runtime["public_pythonpath"] == public


def test_training_episodes_refuse_reference_package_handoff(episode_request, runtime, monkeypatch):
    monkeypatch.setenv("RLVR_REFERENCE_MANIFEST", "/private/reference-runtime.json")
    with pytest.raises(ValueError, match="reserved for the original"):
        worker.run_request(episode_request)
    assert runtime["identity_calls"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
