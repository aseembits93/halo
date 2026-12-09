"""Fixed-pilot orchestration stops on incomplete evidence, deadlines and uncertain cleanup."""

import copy
import json
import signal
import subprocess
from pathlib import Path

import pytest

from competition.rlvr import training_pipeline as pipeline


@pytest.fixture
def plan():
    return json.loads((pipeline.ROOT / "competition/rlvr/training_plan.json").read_text())


@pytest.fixture
def scaffolded_plan():
    return json.loads((pipeline.ROOT / "competition/rlvr/training_plan_scaffolded.json").read_text())


@pytest.fixture
def configured(monkeypatch, tmp_path, plan, request):
    profile = getattr(request, "param", "original-v1")
    if profile in ("scaffolded-v1", "scaffolded-v2"):
        filename = "training_plan_corrected.json" if profile == "scaffolded-v2" else "training_plan_scaffolded.json"
        plan = json.loads((pipeline.ROOT / "competition/rlvr" / filename).read_text())
    job = tmp_path / "job"
    job.mkdir(mode=0o700)
    launch = {
        "reservation_id": "a" * 32,
        "source_revision": "b" * 40,
        "halo_source": str(pipeline.ROOT / "halo/__init__.py"),
        "cancel_at_unix": 15400,
    }
    pipeline._write(job / "launch.json", launch)
    frozen = tmp_path / "plan.json"
    pipeline._write(frozen, plan)
    monkeypatch.setattr(pipeline.time, "time", lambda: 1000)
    monkeypatch.setattr(pipeline.isolation, "ENDPOINT_READY", True)
    monkeypatch.delenv("RLVR_REFERENCE_MANIFEST", raising=False)
    return {
        "schema": 1,
        "plan": str(frozen),
        "cache_dir": str(tmp_path / "cache"),
        "output_directory": str(job / "pilot"),
        "launch_record": str(job / "launch.json"),
    }


def complete_corpus(config):
    root = Path(config["output_directory"])
    root.mkdir(mode=0o700)
    pipeline._write(root / "plan.json", {"config": config})
    entries, groups = [], []
    for group in config["groups"]:
        rows = []
        for seed in group["seeds"]:
            name = f"episode-{seed}.json"
            pipeline._write(root / name, {"synthetic_unit_fixture": True})
            reward = float(len(entries) % 2) * 0.8
            entries.append(
                {
                    "task_id": group["task_id"],
                    "seed": seed,
                    "input_seed": group["input_seed"],
                    "path": name,
                    "reward": reward,
                    "has_first_action": True,
                    "files": {name: pipeline._digest(root / name)},
                }
            )
            rows.append({"path": name, "reward": reward})
        groups.append({"task_id": group["task_id"], "episodes": rows})
    pipeline._write(root / "manifest.json", {"schema": 1, "split": "train", "groups": groups})
    pipeline._write(root / "evidence.json", {"plan_sha256": pipeline._digest(root / "plan.json"), "episodes": entries})
    pipeline._write(
        root / "completed.json",
        {
            "schema": 1,
            "status": "complete",
            "training_performed": False,
            "episodes": len(entries),
            "groups": len(groups),
            **{f"{name}_sha256": pipeline._digest(root / f"{name}.json") for name in ("manifest", "plan", "evidence")},
        },
    )


def fake_runner(calls, *, fail_at=None, mutate=None):
    def execute(command, output, phase, environment, timeout, cleanup_seconds):
        assert (output / "protocol.json").exists() or (phase == "prepare" and (output / "declaration.json").exists())
        calls.append({"command": command, "phase": phase, "environment": environment, "timeout": timeout})
        assert command[-2] == ("--prepare" if phase == "prepare" else "--config")
        config = json.loads(Path(command[-1]).read_text())
        if phase == fail_at:
            raise TimeoutError("injected phase deadline")
        if phase == "prepare" and config.get("task_profile") in ("scaffolded-v1", "scaffolded-v2"):
            pipeline.stage_training_tasks(Path(config["tasks_directory"]), profile=config["task_profile"])
        elif phase == "collection":
            complete_corpus(config)
            if mutate == "missing-episode":
                (Path(config["output_directory"]) / "episode-310001.json").unlink()
            elif mutate == "frozen-plan":
                (output / "training-config.json").write_text("{}")
        elif phase == "training":
            root = Path(config["output_directory"])
            root.mkdir(mode=0o700)
            pipeline._write(
                root / "completed.json",
                {
                    "status": "complete",
                    "selected_adapter": str(root / "prepared/checkpoints/checkpoint-3"),
                },
            )

    return execute


def test_committed_plan_is_sixteen_episodes_with_disjoint_action_and_case_seeds(plan):
    assert pipeline.validate_plan(plan) == 19_999_920
    assert [group["task_id"] for group in plan["groups"]] == ["train-row-sum", "train-cross-dilation"] * 2
    assert sum(len(group["seeds"]) for group in plan["groups"]) == 16
    assert plan["budget"]["wall_seconds"] == 600
    assert plan["limits"]["evaluation_reserve_micro_usd"] == 40_000_000


@pytest.mark.parametrize(
    "change", ["one-task", "missing-sample", "overlapping-action-seeds", "reused-hidden-deck", "recipe", "cost"]
)
def test_fixed_plan_rejects_changed_scope_or_budget(plan, change):
    if change == "one-task":
        plan["groups"][1]["task_id"] = "train-row-sum"
    elif change == "missing-sample":
        plan["groups"][0]["seeds"].pop()
    elif change == "overlapping-action-seeds":
        plan["groups"][1]["seeds"][0] = plan["groups"][0]["seeds"][0] + 5
    elif change == "reused-hidden-deck":
        plan["groups"][1]["input_seed"] = plan["groups"][0]["input_seed"] + 1
    elif change == "recipe":
        plan["recipe_sha256"] = "0" * 64
    else:
        plan["limits"]["rate_micro_usd_per_minute"] += 1
    with pytest.raises(ValueError):
        pipeline.validate_plan(plan)


def test_pipeline_runs_only_complete_frozen_corpus_then_stock_runner(monkeypatch, configured):
    monkeypatch.setenv("HF_TOKEN", "synthetic-not-a-credential")
    calls = []
    original = copy.deepcopy(configured)
    report = pipeline.run(configured, phase_runner=fake_runner(calls))
    assert configured == original
    assert [call["phase"] for call in calls] == ["prepare", "collection", "training"]
    assert [call["timeout"] for call in calls] == [600, 10800, 2400]
    assert [call["command"][2] for call in calls] == [
        "competition.rlvr.training_pipeline",
        "competition.rlvr.collection",
        "competition.rlvr.train_corpus",
    ]
    assert all("HF_TOKEN" not in call["environment"] for call in calls)
    assert all(Path(call["environment"]["HF_HOME"]).is_dir() for call in calls)
    assert all(Path(call["environment"]["HF_HOME"]).stat().st_mode & 0o777 == 0o700 for call in calls)
    assert "HF_HUB_OFFLINE" not in calls[0]["environment"]
    assert all(call["environment"]["HF_HUB_OFFLINE"] == "1" for call in calls[1:])
    assert report["planned_episodes"] == 16 and report["evaluation_performed"] is False
    assert report["selected_adapter"].endswith("checkpoint-3")
    frozen = json.loads((Path(configured["output_directory"]) / "protocol.json").read_text())
    observed = json.loads((Path(configured["output_directory"]) / "collection/plan.json").read_text())
    assert observed["config"]["groups"] == frozen["plan"]["groups"]
    assert observed["config"]["budget"] == frozen["plan"]["budget"]


@pytest.mark.parametrize("fail_at", ["prepare", "collection", "training"])
def test_pipeline_never_continues_or_replaces_samples_after_a_phase_timeout(configured, fail_at):
    calls = []
    with pytest.raises(TimeoutError, match="injected"):
        pipeline.run(configured, phase_runner=fake_runner(calls, fail_at=fail_at))
    assert calls[-1]["phase"] == fail_at
    output = Path(configured["output_directory"])
    assert not (output / "completed.json").exists()
    incomplete = json.loads((output / "incomplete.json").read_text())
    assert incomplete["phase"] == fail_at and incomplete["replacement_sampling"] is False


@pytest.mark.parametrize("mutate", ["missing-episode", "frozen-plan"])
def test_changed_corpus_or_frozen_config_cannot_start_training(configured, mutate):
    calls = []
    with pytest.raises(ValueError):
        pipeline.run(configured, phase_runner=fake_runner(calls, mutate=mutate))
    assert [call["phase"] for call in calls] == ["prepare", "collection"]


@pytest.mark.parametrize("blocked", ["endpoint", "eval-reference"])
def test_no_model_download_or_sampling_before_required_boundary(monkeypatch, configured, blocked):
    if blocked == "endpoint":
        monkeypatch.setattr(pipeline.isolation, "ENDPOINT_READY", False)
    else:
        monkeypatch.setenv("RLVR_REFERENCE_MANIFEST", "/private/evaluation-runtime.json")
    calls = []
    with pytest.raises((RuntimeError, ValueError)):
        pipeline.run(configured, phase_runner=fake_runner(calls))
    assert not calls


def test_absolute_reservation_deadline_preserves_finalization_after_slow_start(monkeypatch, plan):
    monkeypatch.setattr(pipeline.time, "time", lambda: 1000)
    assert pipeline.phase_timeout(2000, plan["limits"], "collection") == 400
    with pytest.raises(TimeoutError, match="cleanup/artifact"):
        pipeline.phase_timeout(1600, plan["limits"], "training")


@pytest.mark.parametrize("mutation", ["wrong-source", "missing-deadline", "expired-deadline"])
def test_launch_record_binds_source_and_real_future_deadline(configured, mutation):
    path = Path(configured["launch_record"])
    launch = json.loads(path.read_text())
    if mutation == "wrong-source":
        launch["halo_source"] = "/another/halo/__init__.py"
    elif mutation == "missing-deadline":
        del launch["cancel_at_unix"]
    else:
        launch["cancel_at_unix"] = 999
    path.write_text(json.dumps(launch))
    with pytest.raises(ValueError):
        pipeline.verify_launch(path)


@pytest.mark.parametrize("force_kill", [False, True])
def test_timeout_terms_only_supervisor_then_refuses_unverified_forced_cleanup(monkeypatch, tmp_path, force_kill):
    events = []

    class Process:
        pid = 31415
        returncode = None

        def wait(self, timeout):
            events.append(("wait", timeout))
            count = len([event for event in events if event[0] == "wait"])
            if count == 1 or (force_kill and count == 2):
                raise subprocess.TimeoutExpired("phase", timeout)
            self.returncode = -signal.SIGKILL if force_kill else -signal.SIGTERM
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            events.append(("supervisor-sigterm", self.pid))

    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(pipeline.os, "killpg", lambda pid, sig: events.append(("killpg", pid, sig)))
    expected = pipeline.UnverifiedPhaseCleanup if force_kill else subprocess.TimeoutExpired
    with pytest.raises(expected):
        pipeline.launch_phase(
            ["python", "-m", "competition.rlvr.collection", "--config", "/private/config.json"],
            tmp_path,
            "collection",
            {},
            30,
            120,
        )
    assert events[:3] == [("wait", 30), ("supervisor-sigterm", 31415), ("wait", 120)]
    assert [event for event in events if event[0] == "killpg"] == (
        [("killpg", 31415, signal.SIGKILL)] if force_kill else []
    )
    status = json.loads((tmp_path / "collection-status.json").read_text())
    assert status["forced_kill"] is force_kill


def test_forced_cleanup_error_aborts_before_next_candidate_or_training(configured):
    calls = []

    def forced(command, output, phase, *args):
        calls.append(phase)
        raise pipeline.UnverifiedPhaseCleanup("injected forced cleanup")

    with pytest.raises(pipeline.UnverifiedPhaseCleanup):
        pipeline.run(configured, phase_runner=forced)
    assert calls == ["prepare"]


def test_scaffolded_plan_preserves_original_study_and_binds_the_stopped_archive(plan, scaffolded_plan):
    assert pipeline.validate_plan(scaffolded_plan) == 19_999_920
    assert scaffolded_plan["schema"] == 2 and scaffolded_plan["task_profile"] == "scaffolded-v1"
    assert [group["task_id"] for group in scaffolded_plan["groups"]] == ["train-affine-int", "train-row-total"] * 2
    assert sum(len(group["seeds"]) for group in scaffolded_plan["groups"]) == 16
    for name in ("recipe", "recipe_sha256", "method", "limits", "budget"):
        assert scaffolded_plan[name] == plan[name]
    predecessor = scaffolded_plan["predecessor"]
    assert predecessor["plan_sha256"] == pipeline._digest(pipeline.ROOT / predecessor["plan"])
    assert predecessor["evidence_sha256"] == pipeline._digest(pipeline.ROOT / predecessor["evidence"])
    assert pipeline._digest(pipeline.ROOT / "competition/rlvr/training_plan.json") == (
        "b025d173274de96ed1d6bf56f488c156fa4caeecb4507a4a5eb587a4919d7bb7"
    )
    assert pipeline._digest(pipeline.ROOT / "competition/rlvr/eval_plan.json") == (
        "38ba60abdb9f4d5adf1b8b7b3977e14355fbddf050dc7d99f11c9208e2cda1fc"
    )


@pytest.mark.parametrize(
    "change",
    [
        "profile",
        "predecessor-path",
        "predecessor-digest",
        "predecessor-source",
        "predecessor-revision",
        "order",
        "old-action",
        "eval-action",
        "old-hidden",
        "missing-episode",
        "observation-cap",
    ],
)
def test_scaffolded_plan_refuses_profile_history_seed_or_scope_changes(scaffolded_plan, change):
    if change == "profile":
        scaffolded_plan["task_profile"] = "original-v1"
    elif change == "predecessor-path":
        scaffolded_plan["predecessor"]["plan"] = "competition/rlvr/training_plan_scaffolded.json"
    elif change == "predecessor-digest":
        scaffolded_plan["predecessor"]["evidence_sha256"] = "0" * 64
    elif change == "predecessor-source":
        scaffolded_plan["predecessor"]["source_revision"] = "0" * 40
    elif change == "predecessor-revision":
        scaffolded_plan["predecessor"]["artifact_revision"] = "0" * 40
    elif change == "order":
        scaffolded_plan["groups"][0], scaffolded_plan["groups"][1] = (
            scaffolded_plan["groups"][1],
            scaffolded_plan["groups"][0],
        )
    elif change == "old-action":
        scaffolded_plan["groups"][0]["seeds"][0] = 310005
    elif change == "eval-action":
        scaffolded_plan["groups"][0]["seeds"][0] = 420005
    elif change == "old-hidden":
        scaffolded_plan["groups"][0]["input_seed"] = 610001 + 7919
    elif change == "missing-episode":
        scaffolded_plan["groups"][0]["seeds"].pop()
    else:
        scaffolded_plan["budget"]["observation_chars"] = 3999
    with pytest.raises(ValueError):
        pipeline.validate_plan(scaffolded_plan)


@pytest.mark.parametrize("configured", ["scaffolded-v1", "scaffolded-v2"], indirect=True)
def test_scaffolded_pipeline_seals_canonical_staging_before_collection(configured):
    calls = []
    result = pipeline.run(configured, phase_runner=fake_runner(calls))
    output = Path(configured["output_directory"])
    protocol = json.loads((output / "protocol.json").read_text())
    declaration = json.loads((output / "declaration.json").read_text())
    staged = output / "tasks/training-plan.json"
    collection_config = json.loads((output / "collection-config.json").read_text())
    assert [call["phase"] for call in calls] == ["prepare", "collection", "training"]
    assert protocol["schema"] == 2 and protocol["task_profile"] == protocol["plan"]["task_profile"]
    assert protocol["plan"] == declaration["plan"]
    assert protocol["task_manifest_sha256"] == pipeline._digest(staged)
    assert protocol["artifacts"][str(staged)] == pipeline._digest(staged)
    assert protocol["artifacts"][str(output / "declaration.json")] == pipeline._digest(output / "declaration.json")
    assert "task_manifest_sha256" not in declaration
    for name, digest in pipeline.collection._task_artifacts(output / "tasks", protocol["task_profile"]).items():
        assert protocol["artifacts"][name] == digest
    assert collection_config["schema"] == 2 and collection_config["task_profile"] == protocol["task_profile"]
    assert result["planned_episodes"] == 16 and result["selected_adapter"].endswith("checkpoint-3")


@pytest.mark.parametrize("configured", ["scaffolded-v1", "scaffolded-v2"], indirect=True)
def test_scaffolded_pipeline_requires_valid_staging_before_sampling(configured):
    calls = []

    def missing_stage(command, output, phase, *args):
        calls.append(phase)

    with pytest.raises(FileNotFoundError):
        pipeline.run(configured, phase_runner=missing_stage)
    output = Path(configured["output_directory"])
    assert calls == ["prepare"]
    assert (output / "declaration.json").exists() and not (output / "protocol.json").exists()
    assert json.loads((output / "incomplete.json").read_text())["replacement_sampling"] is False


def test_prepare_uses_only_the_explicit_scaffolded_task_profile(monkeypatch, tmp_path):
    cache, tasks = tmp_path / "cache", tmp_path / "tasks"
    monkeypatch.setattr(pipeline, "pinned_snapshot", lambda *args, **kwargs: "pinned-snapshot")
    result = pipeline.prepare(
        {"cache_dir": str(cache), "tasks_directory": str(tasks), "task_profile": "scaffolded-v1"}
    )
    manifest = json.loads((tasks / "training-plan.json").read_text())
    assert manifest["schema"] == 2 and manifest["task_profile"] == "scaffolded-v1"
    assert result["task_fingerprint"] == manifest["fingerprint"] and result["snapshot"] == "pinned-snapshot"


@pytest.fixture
def corrected_plan():
    return json.loads((pipeline.ROOT / "competition/rlvr/training_plan_corrected.json").read_text())


def test_corrected_plan_binds_setup_defect_and_preserves_both_previous_studies(corrected_plan, scaffolded_plan):
    assert pipeline.validate_plan(corrected_plan) == 19_999_920
    assert corrected_plan["task_profile"] == "scaffolded-v2"
    for name in ("budget", "recipe", "recipe_sha256", "limits", "method", "predecessor"):
        assert corrected_plan[name] == scaffolded_plan[name]
    previous = corrected_plan["supersedes"]
    assert previous["plan_sha256"] == pipeline._digest(pipeline.ROOT / previous["plan"])
    assert previous["evidence_sha256"] == pipeline._digest(pipeline.ROOT / previous["evidence"])
    evidence = json.loads((pipeline.ROOT / previous["evidence"]).read_text())
    assert evidence["run_status"] == "stopped_by_agent_for_setup_defect"
    assert evidence["terminal_stage"] == "CANCELED" and evidence["training_completed"] is False
    assert sum(len(group["seeds"]) for group in corrected_plan["groups"]) == 16
    assert corrected_plan["groups"][0]["seeds"] == [610001, 610101, 610201, 610301]


@pytest.mark.parametrize(
    "mutation", ["missing", "path", "digest", "source", "revision", "generation-seed", "hidden-seed"]
)
def test_corrected_plan_refuses_lost_history_or_reused_attempt_seeds(corrected_plan, mutation):
    if mutation == "missing":
        del corrected_plan["supersedes"]
    elif mutation in ("path", "digest", "source", "revision"):
        field = {
            "path": "evidence",
            "digest": "evidence_sha256",
            "source": "source_revision",
            "revision": "artifact_revision",
        }[mutation]
        corrected_plan["supersedes"][field] = "changed"
    elif mutation == "generation-seed":
        corrected_plan["groups"][0]["seeds"][0] = 510005
    else:
        corrected_plan["groups"][0]["input_seed"] = 710001 + 7919
    with pytest.raises(ValueError):
        pipeline.validate_plan(corrected_plan)


@pytest.fixture
def corrected_prompt_audit(monkeypatch, tmp_path):
    tasks = tmp_path / "corrected-tasks"
    cache = tmp_path / "cache"
    pipeline.stage_training_tasks(tasks, profile="scaffolded-v2")
    calls = []

    class Tokenizer:
        chat_template = None
        size = 123

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": True, "add_generation_prompt": True, "return_dict": False}
            calls.append(copy.deepcopy(messages))
            return list(range(self.size))

    tokenizer = Tokenizer()

    def load(snapshot, **kwargs):
        assert snapshot == "pinned-offline-snapshot"
        assert kwargs == {"local_files_only": True, "trust_remote_code": False}
        return tokenizer

    def snapshot(path, *, local_files_only):
        assert Path(path) == cache and local_files_only is True
        return "pinned-offline-snapshot"

    monkeypatch.setattr(pipeline, "pinned_snapshot", snapshot)
    monkeypatch.setattr(pipeline.AutoTokenizer, "from_pretrained", load)
    monkeypatch.setattr(pipeline, "tokenizer_fingerprint", lambda value: "f" * 64)
    return tasks, cache, tokenizer, calls


def test_corrected_prompt_audit_preserves_the_entire_starter_and_exact_initial_context(corrected_prompt_audit):
    tasks, cache, tokenizer, calls = corrected_prompt_audit
    report = pipeline.audit_corrected_prompts(tasks, cache)
    assert report["status"] == "passed" and report["generation_performed"] is False
    assert report["task_profile"] == "scaffolded-v2" and report["prompt_tokens_cap"] == 8192
    assert report["tokenizer_sha256"] == "f" * 64
    assert report["task_manifest_sha256"] == pipeline._digest(tasks / "training-plan.json")
    assert report["template_sha256"] == pipeline._digest(pipeline.ROOT / "competition/rlvr/qwen_action.jinja")
    assert {row["task_id"] for row in report["tasks"]} == {"train-affine-int", "train-row-total"}
    for row in report["tasks"]:
        starter = (tasks / row["task_id"] / "starter.py").read_text()
        assert starter in row["messages"][1]["content"]
        assert "/app/submission.py" not in row["messages"][1]["content"]
        assert str(pipeline.collection.WORKSPACE / "submission.py") in row["messages"][1]["content"]
        assert "starter.py" not in row["messages"][1]["content"]
        assert row["messages"] in calls and row["prompt_ids"] == list(range(tokenizer.size))
        assert row["token_count"] == tokenizer.size and row["omitted_exchanges"] == 0 and row["truncated"] is False


def test_corrected_prompt_audit_refuses_a_full_task_over_the_cap(corrected_prompt_audit):
    tasks, cache, tokenizer, _ = corrected_prompt_audit
    tokenizer.size = 8193
    with pytest.raises(ValueError, match="8193 tokens; cap is 8192"):
        pipeline.audit_corrected_prompts(tasks, cache)


def test_corrected_prepare_requires_prompt_audit_and_keeps_old_profile_unchanged(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "pinned_snapshot", lambda *args, **kwargs: "pinned-snapshot")

    def refuse(tasks, cache):
        assert (tasks / "training-plan.json").exists()
        calls.append((tasks, cache))
        raise ValueError("injected prompt audit failure")

    monkeypatch.setattr(pipeline, "audit_corrected_prompts", refuse)
    with pytest.raises(ValueError, match="prompt audit failure"):
        pipeline.prepare(
            {
                "cache_dir": str(tmp_path / "cache"),
                "tasks_directory": str(tmp_path / "v2"),
                "task_profile": "scaffolded-v2",
            }
        )
    old = pipeline.prepare(
        {
            "cache_dir": str(tmp_path / "cache"),
            "tasks_directory": str(tmp_path / "v1"),
            "task_profile": "scaffolded-v1",
        }
    )
    assert len(calls) == 1 and "prompt_audit" not in old


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
