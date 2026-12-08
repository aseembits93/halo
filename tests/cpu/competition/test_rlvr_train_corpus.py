"""Stock training orchestration must preserve full-corpus updates and fixed final selection."""

import copy
import json
import signal
import subprocess

import pytest
import torch
from ruamel.yaml import YAML
from safetensors.torch import save_file

from competition.rlvr import train_corpus as runner


@pytest.fixture
def recipe():
    return YAML(typ="safe").load(runner.ROOT / "examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml")


def collection_plan(recipe):
    return {
        "config": {
            "budget": {"prompt_tokens": recipe["max_prompt_length"], "action_tokens": recipe["max_completion_length"]}
        },
        "identity": {"template_sha256": runner._digest(runner.ROOT / recipe["chat_template"])},
    }


@pytest.mark.parametrize(
    "change", ["best-checkpoint", "extra-step", "resume", "subsample", "eval", "different-token-cap"]
)
def test_predeclared_recipe_refuses_selection_feedback_or_changed_collection_contract(recipe, change):
    plan = collection_plan(recipe)
    runner.validate_recipe(recipe, plan)
    updates = {
        "best-checkpoint": {"load_best_model_at_end": True},
        "extra-step": {"max_steps": 4},
        "resume": {"resume_from_checkpoint": True},
        "subsample": {"dataset_ratio": 0.5},
        "eval": {"eval_strategy": "steps"},
        "different-token-cap": {"max_completion_length": recipe["max_completion_length"] - 1},
    }
    recipe.update(updates[change])
    with pytest.raises(ValueError):
        runner.validate_recipe(recipe, plan)


def test_resolved_recipe_has_exactly_one_full_corpus_update_per_epoch(recipe, tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "groups.jsonl").write_text("synthetic unit-test fixture, never passed to training\n")
    resolved = {
        **recipe,
        "dataset": [str(prepared / "groups.jsonl")],
        "output_dir": str(prepared / "checkpoints"),
        "gradient_accumulation_steps": 8,
        "chat_template": str((runner.ROOT / recipe["chat_template"]).resolve()),
    }
    audit = {
        "retained_rows": 8,
        "dataset_sha256": runner._digest(prepared / "groups.jsonl"),
        "groups": [{"stock_token_arrays_equal": True}],
    }
    selected = runner.validate_resolved(recipe, resolved, audit, prepared)
    assert selected["updates_per_epoch"] == 1 and selected["epochs"] == selected["final_step"] == 3
    resolved["gradient_accumulation_steps"] = 4
    with pytest.raises(ValueError, match="full-corpus"):
        runner.validate_resolved(recipe, resolved, audit, prepared)


def checkpoints(directory, *, changed=True):
    directory.mkdir()
    for step in (1, 2, 3):
        checkpoint = directory / f"checkpoint-{step}"
        checkpoint.mkdir()
        state = {
            "global_step": step,
            "max_steps": 3,
            "epoch": float(step),
            "log_history": [{"step": index, "grad_norm": 0.25} for index in range(1, step + 1)],
        }
        (checkpoint / "trainer_state.json").write_text(json.dumps(state))
        (checkpoint / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "init_lora_weights": True}))
        save_file(
            {
                "layer.lora_A.weight": torch.ones(2, 2),
                "layer.lora_B.weight": torch.full((2, 2), float(step if changed else 1)),
            },
            checkpoint / "adapter_model.safetensors",
        )


def test_final_selection_records_actual_gradients_inventory_and_adapter_changes(tmp_path):
    directory = tmp_path / "checkpoints"
    checkpoints(directory)
    result = runner.checkpoint_evidence(directory)
    assert result["selected_adapter"] == str(directory / "checkpoint-3")
    assert result["final"]["gradient_norms"] == [0.25, 0.25, 0.25]
    assert result["changed_tensors_after_first_step"] == ["layer.lora_B.weight"]
    assert len(result["checkpoint_files"]) == 9


def test_unchanged_adapter_is_not_reported_as_real_training(tmp_path):
    directory = tmp_path / "checkpoints"
    checkpoints(directory, changed=False)
    with pytest.raises(ValueError, match="no adapter updates"):
        runner.checkpoint_evidence(directory)


@pytest.mark.parametrize("change", ["missing-checkpoint", "nonfinite-gradient", "nonfinite-weight", "early-epoch"])
def test_incomplete_or_invalid_training_never_supplies_a_selected_adapter(tmp_path, change):
    directory = tmp_path / "checkpoints"
    checkpoints(directory)
    final = directory / "checkpoint-3"
    if change == "missing-checkpoint":
        final.rename(directory / "unfinished-checkpoint")
    elif change == "nonfinite-weight":
        save_file({"layer.lora_B.weight": torch.tensor([float("nan")])}, final / "adapter_model.safetensors")
    else:
        state = json.loads((final / "trainer_state.json").read_text())
        if change == "nonfinite-gradient":
            state["log_history"][-1]["grad_norm"] = float("nan")
        else:
            state["epoch"] = 2.0
        (final / "trainer_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError):
        runner.checkpoint_evidence(directory)


def complete_collection(directory):
    directory.mkdir()
    plan = {"config": {"groups": [{"task_id": "train-row-sum", "seeds": [1, 2], "input_seed": 9001}]}}
    entries = []
    for seed in (1, 2):
        name = f"episode-{seed}.json"
        (directory / name).write_text(json.dumps({"synthetic_unit_test": True}))
        entries.append(
            {
                "task_id": "train-row-sum",
                "seed": seed,
                "input_seed": 9001,
                "path": name,
                "reward": float(seed - 1) * 0.8,
                "has_first_action": True,
                "files": {name: runner._digest(directory / name)},
            }
        )
    runner._write(directory / "plan.json", plan)
    manifest = {
        "schema": 1,
        "split": "train",
        "groups": [
            {
                "task_id": "train-row-sum",
                "episodes": [{"path": row["path"], "reward": row["reward"]} for row in entries],
            }
        ],
    }
    runner._write(directory / "manifest.json", manifest)
    runner._write(
        directory / "evidence.json", {"plan_sha256": runner._digest(directory / "plan.json"), "episodes": entries}
    )
    completed = {
        "schema": 1,
        "status": "complete",
        "training_performed": False,
        "episodes": 2,
        "groups": 1,
        **{f"{name}_sha256": runner._digest(directory / f"{name}.json") for name in ("manifest", "plan", "evidence")},
    }
    runner._write(directory / "completed.json", completed)
    return completed


def test_completed_collection_binds_manifest_and_every_episode_digest(tmp_path):
    directory = tmp_path / "collection"
    expected = complete_collection(directory)
    assert runner.validate_collection(directory)[0] == expected
    (directory / "episode-1.json").write_text("changed")
    with pytest.raises(ValueError, match="evidence changed"):
        runner.validate_collection(directory)


def test_collection_flagged_incomplete_is_never_used_even_with_a_manifest(tmp_path):
    directory = tmp_path / "collection"
    complete_collection(directory)
    (directory / "incomplete.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete collection"):
        runner.validate_collection(directory)


def test_timeout_preserves_command_and_terminates_stock_process_group(monkeypatch, tmp_path):
    signals, waits = [], []

    class Process:
        pid = 54321

        def wait(self, timeout):
            waits.append(timeout)
            if len(waits) == 1:
                raise subprocess.TimeoutExpired("stock trainer", timeout)
            return -signal.SIGTERM

        def poll(self):
            return None

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    command = ["python", "scripts/training/grpo/offline.py", "/private/training.yaml"]
    original = copy.deepcopy(command)
    with pytest.raises(subprocess.TimeoutExpired):
        runner._launch(command, tmp_path, "train", {}, 1)
    assert signals == [(54321, signal.SIGTERM)] and command == original
    assert json.loads((tmp_path / "train-command.json").read_text())["command"] == command
    assert (tmp_path / "train.log").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
