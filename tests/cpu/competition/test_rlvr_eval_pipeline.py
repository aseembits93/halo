"""Evaluation accepts only fixed paired scope and hash-bound final training artifacts."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from competition.rlvr import eval_inputs, eval_pipeline
from competition.rlvr.collection import _digest, _write
from competition.rlvr.policy_config import MODEL, REVISION


@pytest.fixture
def plans():
    root = eval_pipeline.ROOT / "competition/rlvr"
    return json.loads((root / "eval_plan.json").read_text()), json.loads((root / "training_plan.json").read_text())


def write_private(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    path.chmod(0o600)


@pytest.fixture
def input_record(tmp_path, plans):
    _, training_plan = plans
    root = tmp_path / "private-inputs"
    root.mkdir(mode=0o700)
    training = root / "training"
    prepared = training / "prepared"
    original = Path("/previous-job/training/prepared")
    collection = root / "collection"
    original_collection = original.parent.parent / "collection"
    write_private(
        collection / "plan.json",
        {
            "schema": 1,
            "split": "train",
            "config": {
                "groups": training_plan["groups"],
                "budget": training_plan["budget"],
                "output_directory": str(original_collection),
            },
        },
    )
    entries, sources = [], []
    for group_index, group in enumerate(training_plan["groups"]):
        group_sources = []
        for index, seed in enumerate(group["seeds"]):
            relative = Path(f"group-{group_index:03d}/episode-{index:03d}/episode/episode.json")
            episode_hash = hashlib.sha256(f"episode-{seed}".encode()).hexdigest()
            action_hash = hashlib.sha256(f"action-{seed}".encode()).hexdigest()
            entries.append(
                {
                    "task_id": group["task_id"],
                    "seed": seed,
                    "input_seed": group["input_seed"],
                    "path": str(relative),
                    "has_first_action": True,
                    "files": {str(relative): episode_hash, str(relative.with_name("action-000.json")): action_hash},
                }
            )
            group_sources.append(
                {
                    "path": str(original_collection / relative),
                    "episode_sha256": episode_hash,
                    "action_sha256": action_hash,
                }
            )
        sources.append(group_sources)
    write_private(
        collection / "evidence.json",
        {"schema": 1, "plan_sha256": _digest(collection / "plan.json"), "episodes": entries},
    )
    write_private(
        training / "plan.json",
        {
            "config": {"collection_directory": str(original_collection)},
            "collection": {
                "schema": 1,
                "status": "complete",
                "training_performed": False,
                "episodes": 16,
                "groups": 4,
                "manifest": str(original_collection / "manifest.json"),
                "manifest_sha256": "c" * 64,
                "plan_sha256": _digest(collection / "plan.json"),
                "evidence_sha256": _digest(collection / "evidence.json"),
            },
            "recipe_sha256": training_plan["recipe_sha256"],
            "final_step": 3,
        },
    )
    adapter = prepared / "checkpoints/checkpoint-3"
    write_private(adapter / "adapter_config.json", {"peft_type": "LORA", "init_lora_weights": True})
    write_private(adapter / "adapter_model.safetensors", b"synthetic unit-test weights, never loaded by inference")
    hashes = {name: _digest(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    recipe_path = eval_pipeline.ROOT / training_plan["recipe"]
    write_private(training / "predeclared.yaml", recipe_path.read_bytes())
    recipe = YAML(typ="safe").load(recipe_path)
    resolved = {
        **recipe,
        "dataset": [str(original / "groups.jsonl")],
        "output_dir": str(original / "checkpoints"),
        "chat_template": "/previous-source/competition/rlvr/qwen_action.jinja",
        "gradient_accumulation_steps": 16,
    }
    with (prepared / "training.yaml").open("w") as output:
        YAML().dump(resolved, output)
    (prepared / "training.yaml").chmod(0o600)
    write_private(prepared / "groups.jsonl", b'{"synthetic_unit_test":true}\n')
    selection = {
        "epochs": 3,
        "updates_per_epoch": 1,
        "final_step": 3,
        "retained_rows": 16,
        "selection": "fixed final checkpoint",
    }
    write_private(training / "selection-plan.json", selection)
    audit = {
        "method": "first-action-only-stock-offline-grpo",
        "retained_rows": 16,
        "dataset_sha256": _digest(prepared / "groups.jsonl"),
        "manifest_sha256": "c" * 64,
        "training_config": str(original / "training.yaml"),
        "groups": [
            {
                "task_id": group["task_id"],
                "episodes": 4,
                "retained_rows": 4,
                "stock_token_arrays_equal": True,
                "sources": sources[index],
            }
            for index, group in enumerate(training_plan["groups"])
        ],
    }
    write_private(prepared / "validation.json", audit)
    write_private(
        training / "completed.json",
        {
            "schema": 1,
            "status": "complete",
            "task_evaluation_performed": False,
            "trainer": "halo.trainers.grpo.offline.trainer.OfflineGRPOTrainer",
            "selected_adapter": str(original / "checkpoints/checkpoint-3"),
            "selection": selection,
            "dataset_sha256": audit["dataset_sha256"],
            "manifest_sha256": audit["manifest_sha256"],
            "resolved_recipe_sha256": _digest(prepared / "training.yaml"),
            "adapter_files_sha256": hashes,
            "reload": {
                "finite_logits": True,
                "identity": {
                    "model": MODEL,
                    "revision": REVISION,
                    "precision": "bfloat16",
                    "adapter_files_sha256": hashes,
                },
            },
        },
    )
    record = {
        "schema": 1,
        "repo_id": "codecodes123/halo-rlvr-private",
        "revision": "a" * 40,
        "input_root": str(root),
        "files": [],
    }
    files = [f"training/{name}" for name in eval_inputs.REQUIRED_FILES]
    files += [f"collection/{name}" for name in eval_inputs.COLLECTION_FILES]
    for relative in files:
        path = root / relative
        record["files"].append(
            {
                "path": f"runs/{'b' * 32}/training-pilot/{relative}",
                "destination": relative,
                "sha256": _digest(path),
                "bytes": path.stat().st_size,
            }
        )
    target = tmp_path / "inputs.json"
    _write(target, record)
    return target


def mutate_input(record_path, relative, edit):
    record = json.loads(record_path.read_text())
    if not relative.startswith(("training/", "collection/")):
        relative = "training/" + relative
    path = Path(record["input_root"]) / relative
    value = json.loads(path.read_text())
    edit(value)
    write_private(path, value)
    row = next(row for row in record["files"] if row["destination"] == relative)
    row.update(sha256=_digest(path), bytes=path.stat().st_size)
    write_private(record_path, record)


def test_bootstrap_input_mapping_accepts_relocated_checkpoint_without_old_absolute_paths(input_record, plans):
    _, training = plans
    result = eval_inputs.verify_training_inputs(input_record, training)
    assert result["adapter"].startswith(str(input_record.parent))
    assert result["adapter"].endswith("training/prepared/checkpoints/checkpoint-3")
    assert result["remote_training_root"] == f"runs/{'b' * 32}/training-pilot/training/"
    assert result["remote_collection_root"] == f"runs/{'b' * 32}/training-pilot/collection/"
    assert result["retained_rows"] == 16 and result["revision"] == "a" * 40


@pytest.mark.parametrize(
    "mutation",
    [
        "bytes",
        "mixed-run",
        "partial",
        "checkpoint",
        "feedback",
        "token-audit",
        "partial-group",
        "nonfinite-reload",
        "wrong-policy",
    ],
)
def test_inconsistent_training_inputs_never_select_an_adapter(input_record, plans, mutation):
    if mutation == "bytes":
        record = json.loads(input_record.read_text())
        (Path(record["input_root"]) / "training/prepared/groups.jsonl").write_text("changed")
    elif mutation in ("mixed-run", "partial"):
        record = json.loads(input_record.read_text())
        if mutation == "mixed-run":
            record["files"][0]["path"] = record["files"][0]["path"].replace("b" * 32, "d" * 32)
        else:
            record["files"].pop()
        write_private(input_record, record)
    elif mutation == "token-audit":
        mutate_input(
            input_record,
            "prepared/validation.json",
            lambda value: value["groups"][0].update(stock_token_arrays_equal=False),
        )
    elif mutation == "partial-group":
        mutate_input(
            input_record, "prepared/validation.json", lambda value: value["groups"][0].update(retained_rows=3)
        )
    elif mutation == "nonfinite-reload":
        mutate_input(input_record, "completed.json", lambda value: value["reload"].update(finite_logits=False))
    elif mutation == "wrong-policy":
        mutate_input(
            input_record, "completed.json", lambda value: value["reload"]["identity"].update(revision="different")
        )
    else:
        field = {"checkpoint": "selected_adapter", "feedback": "task_evaluation_performed"}[mutation]
        changed = "/previous-job/training/prepared/checkpoints/checkpoint-2" if mutation == "checkpoint" else True
        mutate_input(input_record, "completed.json", lambda value: value.update({field: changed}))
    with pytest.raises(ValueError):
        eval_inputs.verify_training_inputs(input_record, plans[1])


@pytest.mark.parametrize(
    "mutation",
    [
        "generation-seed",
        "input-seed",
        "evidence-seed",
        "evidence-input-seed",
        "budget",
        "order",
        "missing-episode",
        "missing-action",
        "plan-link",
    ],
)
def test_collection_provenance_refuses_changed_scope_even_with_rebound_file_hashes(input_record, plans, mutation):
    record = json.loads(input_record.read_text())
    collection = Path(record["input_root"]) / "collection"
    if mutation == "generation-seed":

        def replace_seed(value):
            value["config"]["groups"][0]["seeds"][0] = 410001

        mutate_input(input_record, "collection/plan.json", replace_seed)
        mutate_input(input_record, "collection/evidence.json", lambda value: value["episodes"][0].update(seed=410001))
    elif mutation == "input-seed":
        mutate_input(
            input_record, "collection/plan.json", lambda value: value["config"]["groups"][0].update(input_seed=410001)
        )
        mutate_input(
            input_record, "collection/evidence.json", lambda value: value["episodes"][0].update(input_seed=410001)
        )
    elif mutation in ("evidence-seed", "evidence-input-seed"):
        key = "seed" if mutation == "evidence-seed" else "input_seed"
        mutate_input(
            input_record, "collection/evidence.json", lambda value: value["episodes"][0].update({key: 410001})
        )
    elif mutation == "budget":
        mutate_input(input_record, "collection/plan.json", lambda value: value["config"]["budget"].update(actions=5))
    elif mutation == "order":
        mutate_input(input_record, "collection/evidence.json", lambda value: value["episodes"].reverse())
    elif mutation == "missing-episode":
        mutate_input(input_record, "collection/evidence.json", lambda value: value["episodes"].pop())
    elif mutation == "missing-action":

        def remove_action(value):
            row = value["episodes"][0]
            del row["files"][str(Path(row["path"]).with_name("action-000.json"))]

        mutate_input(input_record, "collection/evidence.json", remove_action)
    mutate_input(
        input_record,
        "collection/evidence.json",
        lambda value: value.update(
            plan_sha256="0" * 64 if mutation == "plan-link" else _digest(collection / "plan.json")
        ),
    )
    mutate_input(
        input_record,
        "training/plan.json",
        lambda value: value["collection"].update(
            plan_sha256=_digest(collection / "plan.json"), evidence_sha256=_digest(collection / "evidence.json")
        ),
    )
    with pytest.raises(ValueError):
        eval_inputs.verify_training_inputs(input_record, plans[1])


@pytest.mark.parametrize("field", ["path", "episode_sha256", "action_sha256"])
def test_training_audit_must_use_the_bound_episode_and_first_action(input_record, plans, field):
    mutate_input(
        input_record,
        "prepared/validation.json",
        lambda value: value["groups"][0]["sources"][0].update({field: "different"}),
    )
    with pytest.raises(ValueError, match="audit source hashes"):
        eval_inputs.verify_training_inputs(input_record, plans[1])


@pytest.mark.parametrize("change", ["reservation", "pilot"])
def test_collection_and_training_must_be_remote_siblings(input_record, plans, change):
    record = json.loads(input_record.read_text())
    for row in record["files"]:
        if row["destination"].startswith("collection/"):
            row["path"] = (
                row["path"].replace("b" * 32, "d" * 32)
                if change == "reservation"
                else row["path"].replace("training-pilot", "other-pilot")
            )
    write_private(input_record, record)
    with pytest.raises(ValueError, match="remote pilot roots"):
        eval_inputs.verify_training_inputs(input_record, plans[1])


@pytest.mark.parametrize("relative", ["training/plan.json", "collection/plan.json", "collection/evidence.json"])
def test_seed_provenance_documents_are_required(input_record, plans, relative):
    record = json.loads(input_record.read_text())
    record["files"] = [row for row in record["files"] if row["destination"] != relative]
    write_private(input_record, record)
    with pytest.raises(ValueError, match="complete fixed-checkpoint"):
        eval_inputs.verify_training_inputs(input_record, plans[1])


def test_committed_evaluation_scope_uses_training_budget_and_three_frozen_pairs(plans):
    plan, training = plans
    observed, cost = eval_pipeline.validate_plan(plan)
    assert observed == training and cost == 24_999_900
    assert plan["budget"] == training["budget"]
    assert plan["seeds"] == [410001, 420001, 430001]
    assert plan["tasks"] == ["deepselect-topk", "opencv-contours"]


@pytest.mark.parametrize(
    "mutation", ["budget", "training-task", "two-seeds", "training-seed", "checkpoint", "price", "manifest"]
)
def test_evaluation_scope_cannot_change_after_freeze(plans, mutation):
    plan, training = plans
    if mutation == "budget":
        plan["budget"]["actions"] -= 1
    elif mutation == "training-task":
        plan["tasks"][0] = "train-row-sum"
    elif mutation == "two-seeds":
        plan["seeds"].pop()
    elif mutation == "training-seed":
        plan["seeds"][0] = training["groups"][0]["seeds"][0]
    elif mutation == "checkpoint":
        plan["checkpoint"] = "checkpoint-2"
    elif mutation == "price":
        plan["limits"]["rate_micro_usd_per_minute"] += 1
    else:
        plan["grader_sources_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        eval_pipeline.validate_plan(plan)


@pytest.fixture
def configured(tmp_path, monkeypatch, plans, input_record):
    job = tmp_path / "job"
    job.mkdir(mode=0o700)
    (job / "inputs.json").write_bytes(input_record.read_bytes())
    (job / "inputs.json").chmod(0o600)
    _write(
        job / "launch.json",
        {
            "reservation_id": "e" * 32,
            "source_revision": "f" * 40,
            "halo_source": str(eval_pipeline.ROOT / "halo/__init__.py"),
            "cancel_at_unix": 19000,
            "repo": "codecodes123/halo-rlvr-private",
        },
    )
    _write(tmp_path / "plan.json", plans[0])
    monkeypatch.setattr(eval_pipeline.time, "time", lambda: 1000)
    monkeypatch.setattr(eval_pipeline.isolation, "ENDPOINT_READY", True)
    return {
        "schema": 1,
        "plan": str(tmp_path / "plan.json"),
        "input_record": str(job / "inputs.json"),
        "cache_dir": str(tmp_path / "cache"),
        "output_directory": str(job / "evaluation-pilot"),
        "launch_record": str(job / "launch.json"),
        "runtime_directory": str(tmp_path / "runtime"),
        "public_python_target": str(tmp_path / "public-opencv"),
    }


def fake_phases(calls, fail_at=None):
    def run(command, output, phase, environment, timeout, cleanup_seconds):
        assert (output / "protocol.json").exists()
        assert Path(environment["HF_HOME"]).is_dir()
        assert "HF_TOKEN" not in environment
        calls.append((phase, command, timeout))
        if phase == fail_at:
            raise TimeoutError("injected phase deadline")
        if phase == "preflight":
            directory = output / "reference-preflight"
            directory.mkdir()
            _write(
                directory / "phases.json",
                [
                    {"phase": name, "returncode": 0}
                    for name in ("topk-smoke", "contours-smoke", "public-smoke", "topk-full", "contours-full")
                ],
            )
            _write(directory / "topk-full.json", {"synthetic_unit_test": True})
            _write(directory / "contours-full.json", {"synthetic_unit_test": True})
        elif phase == "evaluation":
            directory = output / "evaluation"
            directory.mkdir()
            _write(directory / "summary.json", {"synthetic_unit_test": True})
            _write(directory / "plan.json", {"synthetic_unit_test": True})

    return run


def test_pipeline_freezes_inputs_before_reference_preflight_and_native_pairs(monkeypatch, configured):
    calls = []
    original = copy.deepcopy(configured)
    monkeypatch.setenv("HF_TOKEN", "synthetic-not-a-credential")
    monkeypatch.setattr(eval_pipeline, "verify_summary", lambda *args: {"episodes": 12, "pairs_per_task": 3})
    result = eval_pipeline.run(configured, phase_runner=fake_phases(calls))
    assert configured == original
    assert [entry[0] for entry in calls] == ["prepare", "preflight", "evaluation"]
    assert [entry[2] for entry in calls] == [1500, 1800, 14100]
    assert calls[-1][1][2] == "competition.rlvr.paired_evaluation"
    assert "--smoke-only" not in calls[1][1]
    assert result["checkpoint_selection"] == "predeclared final checkpoint-3" and result["replacement_trials"] is False
    paired = json.loads((Path(configured["output_directory"]) / "paired-config.json").read_text())
    assert paired["seeds"] == [410001, 420001, 430001] and paired["budget"]["wall_seconds"] == 600


@pytest.mark.parametrize("phase", ["prepare", "preflight", "evaluation"])
def test_pipeline_aborts_all_later_pairs_on_any_phase_timeout(configured, phase):
    calls = []
    with pytest.raises(TimeoutError):
        eval_pipeline.run(configured, phase_runner=fake_phases(calls, fail_at=phase))
    assert calls[-1][0] == phase
    output = Path(configured["output_directory"])
    assert not (output / "completed.json").exists()
    assert json.loads((output / "incomplete.json").read_text())["replacement_trials"] is False


def test_endpoint_gate_prevents_reference_or_policy_execution(monkeypatch, configured):
    monkeypatch.setattr(eval_pipeline.isolation, "ENDPOINT_READY", False)
    calls = []
    with pytest.raises(RuntimeError, match="endpoint validation"):
        eval_pipeline.run(configured, phase_runner=fake_phases(calls))
    assert not calls


def test_smoke_only_reference_evidence_cannot_start_model_evaluation(tmp_path):
    _write(
        tmp_path / "phases.json",
        [{"phase": name, "returncode": 0} for name in ("topk-smoke", "contours-smoke", "public-smoke")],
    )
    with pytest.raises(ValueError, match="complete trusted reference"):
        eval_pipeline.verify_preflight(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
