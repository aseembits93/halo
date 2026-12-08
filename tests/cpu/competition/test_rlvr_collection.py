"""Serial collection exports all frozen groups only when episode and grade evidence are complete."""

import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from competition.rlvr import collection
from competition.rlvr.mini_agent import MINI_VERSION, ActionSample, EpisodeBudget
from competition.rlvr.policy_config import MODEL, REVISION, settings_fingerprint
from competition.rlvr.training_tasks import SEED_OFFSETS, TASKS, VERSION, cases, score_report, stage_training_tasks
from competition.rlvr.verifier_sources.bench_common.reporting import write_report


@pytest.fixture
def collection_run(monkeypatch, tmp_path):
    tasks = tmp_path / "tasks"
    stage_training_tasks(tasks)
    cache = tmp_path / "cache"
    cache.mkdir()
    config = {
        "schema": 1,
        "cache_dir": str(cache),
        "tasks_directory": str(tasks),
        "output_directory": str(tmp_path / "collection"),
        "budget": asdict(EpisodeBudget(actions=2, action_tokens=128, wall_seconds=20)),
        "groups": [
            {"task_id": "train-row-sum", "seeds": [101, 201], "input_seed": 40101},
            {"task_id": "train-cross-dilation", "seeds": [301, 401], "input_seed": 50101},
        ],
    }
    state = {"episodes": [], "grades": [], "missing_action": None, "infra_at": None, "tamper_at": None}

    class Policy:
        def __init__(self, settings, directory):
            self.settings = settings

        def identify(self, deadline):
            identity = {
                "model": MODEL,
                "revision": REVISION,
                "precision": "bfloat16",
                "adapter": None,
                "adapter_files_sha256": {},
                "settings_sha256": settings_fingerprint(self.settings),
                "template_sha256": collection._digest(self.settings.template_path),
                "tokenizer_sha256": "a" * 64,
            }
            state["identity"] = identity
            return identity

    def collect(request):
        root = Path(config["output_directory"])
        assert (root / "plan.json").exists() and (root / "identity.json").exists()
        state["episodes"].append(copy.deepcopy(request))
        directory = Path(request["output_directory"])
        directory.mkdir(mode=0o700)
        (directory / "episode").mkdir()
        metadata, instruction, _ = collection.load_task(Path(request["task_directory"]), request["task_id"])
        mapped = instruction.replace("/app/submission.py", str(collection.WORKSPACE / "submission.py"))
        budget = EpisodeBudget(**request["budget"])
        messages = [
            {
                "role": "system",
                "content": collection.system_prompt(collection.WORKSPACE, budget, min(180, budget.wall_seconds)),
            },
            {"role": "user", "content": mapped},
        ]
        missing = len(state["episodes"]) == state["missing_action"]
        turns = (
            []
            if missing
            else [
                asdict(ActionSample([10], [11, 12], "malformed sampled action stays recorded", request["seed"], "eos"))
            ]
        )
        episode = {
            "harness": "mini-swe-agent",
            "mini_version": MINI_VERSION,
            "policy": state["identity"],
            "budget": request["budget"],
            "seed": request["seed"],
            "turns": turns,
            "exit_status": "TimeExceeded" if missing else "FormatError",
            "task": {
                **metadata,
                "mapped_instruction_sha256": hashlib.sha256(mapped.encode()).hexdigest(),
                "workspace": str(collection.WORKSPACE),
            },
        }
        if turns:
            write_report(directory / "episode/action-000.json", {**turns[0], "messages": messages})
        write_report(directory / "episode/episode.json", episode)
        write_report(directory / "episode/trajectory.json", {"diagnostic_fake_controller": True})
        source = b"# captured unfinished test artifact\n"
        (directory / "submission.py").write_bytes(source)
        captured = {
            "status": "eligible",
            "path": str(directory / "submission.py"),
            "entrypoint": TASKS[request["task_id"]],
            "bytes": len(source),
            "sha256": hashlib.sha256(source).hexdigest(),
        }
        write_report(directory / "captured.json", captured)
        if len(state["episodes"]) == state["tamper_at"]:
            with (Path(request["task_directory"]) / "instruction.md").open("a") as destination:
                destination.write("\nchanged frozen task\n")
        return {"episode": episode, "submission": captured}

    def grade(request):
        state["grades"].append(copy.deepcopy(request))
        if len(state["grades"]) == state["infra_at"]:
            raise RuntimeError("protected grader infrastructure failed")
        directory = Path(request["episode_directory"])
        captured = json.loads((directory / "captured.json").read_text())
        task, seed = request["task_id"], request["seed"]
        passed = len(state["grades"]) % 2 == 0
        raw = {
            "version": VERSION,
            "task_id": task,
            "seed": seed,
            "status": "complete",
            "policy_eligible": True,
            "timing_complete": False,
            "speed_bonus": 0.0,
            "source_sha256": captured["sha256"],
            "cases": [
                {"id": case.id, "seed": seed + index + offset, "passed": passed, "policy_violation": False}
                for index, case in enumerate(cases(task))
                for offset in SEED_OFFSETS
            ],
        }
        (directory / "grading").mkdir(mode=0o700)
        write_report(directory / "grading/result.json", raw)
        scored = score_report(raw)
        scored["protected_report_sha256"] = collection._digest(directory / "grading/result.json")
        response = {
            "rewards": {"reward": scored["reward"]},
            "graded_result": raw,
            "family_score": scored,
            "captured_sha256": captured["sha256"],
        }
        write_report(directory / "grading/family-score.json", scored)
        write_report(directory / "grading/response.json", response)
        return response

    monkeypatch.setattr(collection, "SubprocessPolicy", Policy)
    monkeypatch.setattr(collection, "pinned_snapshot", lambda *args, **kwargs: str(cache))
    monkeypatch.setattr(collection, "_packages", lambda: {"mini-swe-agent": MINI_VERSION})
    monkeypatch.setattr(collection.isolation, "ENDPOINT_READY", True)
    monkeypatch.setattr(collection, "collect_episode", collect)
    monkeypatch.setattr(collection, "grade_training_submission", grade)
    return config, state


def test_serial_collection_keeps_every_frozen_group_and_all_rewards(collection_run):
    config, state = collection_run
    result = collection.run(config)
    root = Path(config["output_directory"])
    manifest = json.loads((root / "manifest.json").read_text())
    assert result["status"] == "complete" and result["episodes"] == 4 and result["groups"] == 2
    assert result["training_performed"] is False
    assert [request["seed"] for request in state["episodes"]] == [101, 201, 301, 401]
    assert [request["seed"] for request in state["grades"]] == [40101, 40101, 50101, 50101]
    assert all(request["workspace"] == str(collection.WORKSPACE) for request in state["episodes"])
    assert all(request["policy"]["adapter"] is None for request in state["episodes"])
    assert set(manifest) == {"schema", "split", "groups"} and manifest["split"] == "train"
    for group in manifest["groups"]:
        assert [entry["reward"] for entry in group["episodes"]] == [0.0, 0.8]
        assert all(set(entry) == {"path", "reward"} for entry in group["episodes"])
    evidence = json.loads((root / "evidence.json").read_text())
    assert evidence["plan_sha256"] == result["plan_sha256"] == collection._digest(root / "plan.json")
    for record in evidence["episodes"]:
        assert record["has_first_action"]
        assert any(name.endswith("captured.json") for name in record["files"])
        assert any(name.endswith("grading/result.json") for name in record["files"])
        assert all(collection._digest(root / name) == digest for name, digest in record["files"].items())


def test_missing_action_is_never_dropped_and_all_planned_episodes_are_completed(collection_run):
    config, state = collection_run
    state["missing_action"] = 1
    with pytest.raises(collection.IncompleteCorpus, match="missing first actions"):
        collection.run(config)
    root = Path(config["output_directory"])
    report = json.loads((root / "incomplete.json").read_text())
    assert len(state["episodes"]) == len(state["grades"]) == len(report["completed_episodes"]) == 4
    assert report["completed_episodes"][0]["has_first_action"] is False
    assert not (root / "manifest.json").exists()


def test_infrastructure_aborts_and_preserves_attempted_episode_without_a_partial_corpus(collection_run):
    config, state = collection_run
    state["infra_at"] = 2
    with pytest.raises(RuntimeError, match="infrastructure failed"):
        collection.run(config)
    root = Path(config["output_directory"])
    report = json.loads((root / "incomplete.json").read_text())
    assert len(state["episodes"]) == 2 and len(report["completed_episodes"]) == 1
    assert report["active_episode"]["seed"] == 201
    assert (root / "group-000/episode-001/episode/episode.json").exists()
    assert not (root / "manifest.json").exists()


def test_frozen_task_change_stops_before_another_episode(collection_run):
    config, state = collection_run
    state["tamper_at"] = 1
    with pytest.raises(ValueError, match="Frozen collection input changed"):
        collection.run(config)
    assert len(state["episodes"]) == 1


def test_reward_is_recomputed_from_raw_case_evidence(monkeypatch, collection_run):
    config, state = collection_run
    original = collection.grade_training_submission

    def changed_reward(request):
        response = original(request)
        response["rewards"]["reward"] = 1.0
        write_report(Path(request["episode_directory"]) / "grading/response.json", response)
        return response

    monkeypatch.setattr(collection, "grade_training_submission", changed_reward)
    with pytest.raises(ValueError, match="complete private case ledger"):
        collection.run(config)
    assert len(state["episodes"]) == 1
    assert not (Path(config["output_directory"]) / "manifest.json").exists()


def test_changed_episode_policy_cannot_enter_fixed_base_corpus(monkeypatch, collection_run):
    config, _ = collection_run
    original = collection.collect_episode

    def changed_policy(request):
        response = original(request)
        response["episode"]["policy"] = {**response["episode"]["policy"], "revision": "different-revision"}
        write_report(Path(request["output_directory"]) / "episode/episode.json", response["episode"])
        return response

    monkeypatch.setattr(collection, "collect_episode", changed_policy)
    with pytest.raises(ValueError, match="frozen policy"):
        collection.run(config)
    assert not (Path(config["output_directory"]) / "manifest.json").exists()


@pytest.mark.parametrize("change", ["duplicate-seed", "one-task", "evaluation-task", "boolean-seed", "extra-adapter"])
def test_plan_rejects_ambiguous_groups_or_unapproved_policy_changes(collection_run, change):
    config, state = collection_run
    if change == "duplicate-seed":
        config["groups"][1]["seeds"][0] = config["groups"][0]["seeds"][0]
    elif change == "one-task":
        config["groups"].pop()
    elif change == "evaluation-task":
        config["groups"][0]["task_id"] = "deepselect-topk"
    elif change == "boolean-seed":
        config["groups"][0]["seeds"][0] = True
    else:
        config["adapter"] = "/some/checkpoint"
    with pytest.raises(ValueError):
        collection.run(config)
    assert state["episodes"] == []


def test_collection_refuses_generation_until_protected_grader_provider_validates(monkeypatch, collection_run):
    config, state = collection_run
    monkeypatch.setattr(collection.isolation, "ENDPOINT_READY", False)
    with pytest.raises(RuntimeError, match="remains disabled"):
        collection.run(config)
    assert state["episodes"] == []
    assert (Path(config["output_directory"]) / "incomplete.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
