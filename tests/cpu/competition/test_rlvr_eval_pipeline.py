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
def plans(request):
    root = eval_pipeline.ROOT / "competition/rlvr"
    name = {"scaffolded": "training_plan_scaffolded.json", "corrected": "training_plan_corrected.json"}.get(
        getattr(request, "param", None), "training_plan.json"
    )
    return json.loads((root / "eval_plan.json").read_text()), json.loads((root / name).read_text())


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
    collection_plan = {
        "schema": 1,
        "split": "train",
        "config": {
            "groups": training_plan["groups"],
            "budget": training_plan["budget"],
            "output_directory": str(original_collection),
        },
    }
    if training_plan["schema"] == 2:
        profile = training_plan["task_profile"]
        filename = "training_plan_corrected.json" if profile == "scaffolded-v2" else "training_plan_scaffolded.json"
        manifest = eval_inputs.training_manifest(profile)
        write_private(root / "tasks/training-plan.json", manifest)
        artifacts = {f"/previous-job/tasks/{name}": value for name, value in manifest["files"].items()}
        artifacts["/previous-job/tasks/training-plan.json"] = _digest(root / "tasks/training-plan.json")
        artifacts["/previous-source/competition/rlvr/training_tasks.py"] = manifest["generator_sha256"]
        collection_plan["artifacts"] = artifacts.copy()
        collection_plan["config"].update(
            schema=2, task_profile=profile, cache_dir="/previous-cache", tasks_directory="/previous-job/tasks"
        )
        declarations = [
            f"competition/rlvr/{filename}",
            "competition/rlvr/eval_plan.json",
            training_plan["predecessor"]["plan"],
            training_plan["predecessor"]["evidence"],
            training_plan["recipe"],
        ]
        if profile == "scaffolded-v2":
            declarations.extend(training_plan["supersedes"][key] for key in ("plan", "evidence"))
        for relative in declarations:
            artifacts[f"/previous-source/{relative}"] = _digest(eval_pipeline.ROOT / relative)
        write_private(
            root / "protocol.json",
            {
                "schema": 2,
                "task_profile": profile,
                "task_manifest_sha256": _digest(root / "tasks/training-plan.json"),
                "config": {
                    "schema": 1,
                    "plan": f"/previous-source/competition/rlvr/{filename}",
                    "cache_dir": "/previous-cache",
                    "output_directory": "/previous-job",
                    "launch_record": "/launch.json",
                },
                "plan": training_plan,
                "launch": {
                    "reservation_id": "b" * 32,
                    "source_revision": "f" * 40,
                    "repo": "codecodes123/halo-rlvr-private",
                },
                "maximum_cost_micro_usd": 19_999_920,
                "artifacts": artifacts,
            },
        )
    write_private(collection / "plan.json", collection_plan)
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
                    "reward": 0.4,
                    "files": {str(relative): episode_hash, str(relative.with_name("action-000.json")): action_hash},
                }
            )
            if training_plan["schema"] == 2:
                write_private(collection / relative.parent.parent / "binding.json", entries[-1])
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
    if training_plan["schema"] == 2:
        files += list(eval_inputs.SCAFFOLDED_FILES)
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
    if not relative.startswith(("training/", "collection/")) and relative not in eval_inputs.SCAFFOLDED_FILES:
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
    (tmp_path / "plan.json").write_bytes((eval_pipeline.ROOT / "competition/rlvr/eval_plan.json").read_bytes())
    monkeypatch.setattr(eval_pipeline.time, "time", lambda: 1000)
    monkeypatch.setattr(eval_pipeline.isolation, "ENDPOINT_READY", True)
    config = {
        "schema": 1,
        "plan": str(tmp_path / "plan.json"),
        "input_record": str(job / "inputs.json"),
        "cache_dir": str(tmp_path / "cache"),
        "output_directory": str(job / "evaluation-pilot"),
        "launch_record": str(job / "launch.json"),
        "runtime_directory": str(tmp_path / "runtime"),
        "public_python_target": str(tmp_path / "public-opencv"),
    }
    if plans[1]["schema"] == 2:
        filename = (
            "eval_training_selection_corrected.json"
            if plans[1]["task_profile"] == "scaffolded-v2"
            else "eval_training_selection.json"
        )
        config["training_selection"] = str(eval_pipeline.ROOT / "competition/rlvr" / filename)
    return config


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


def test_preparation_keeps_all_install_caches_outside_uploaded_outputs(monkeypatch, tmp_path):
    output, runtime, cache = (tmp_path / name for name in ("outputs", "runtime", "cache"))
    output.mkdir()
    home = output / "worker-home"
    (home / "hf").mkdir(parents=True)
    monkeypatch.setenv("UV_CACHE_DIR", str(output / "ambient-cache"))
    monkeypatch.setenv("HF_TOKEN", "synthetic-not-a-credential")
    monkeypatch.setattr(eval_pipeline, "pinned_snapshot", lambda *args, **kwargs: "/synthetic-snapshot")
    monkeypatch.setattr(eval_pipeline, "stage_tasks", lambda *args, **kwargs: {"synthetic_task_manifest": True})
    phases = []

    def phase(command, directory, name, environment, timeout, cleanup):
        phases.append(name)
        assert directory == output and timeout > 0
        assert environment["HOME"] == str(home) and "HF_TOKEN" not in environment
        assert environment["UV_CACHE_DIR"] == str(runtime / "uv-cache")
        assert not Path(environment["UV_CACHE_DIR"]).is_relative_to(output)
        if name == "reference-install":
            (output / "reference-runtime.json").write_text("{}")

    monkeypatch.setattr(eval_pipeline, "launch_phase", phase)
    eval_pipeline.prepare(
        {
            "output_directory": str(output),
            "runtime_directory": str(runtime),
            "cache_dir": str(cache),
            "home": str(home),
            "timeout_seconds": 1500,
            "cleanup_grace_seconds": 30,
            "public_python_target": str(tmp_path / "public"),
        }
    )
    assert phases == ["harbor-install", "reference-install", "public-install"]
    assert json.loads((output / "preparation.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("plans", ["original", "scaffolded", "corrected"], indirect=True)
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


@pytest.mark.parametrize("plans", ["scaffolded", "corrected"], indirect=True)
def test_successor_sidecar_preserves_original_evaluation_and_stopped_predecessor(plans):
    directory = eval_pipeline.ROOT / "competition/rlvr"
    filename = (
        "eval_training_selection_corrected.json"
        if plans[1]["task_profile"] == "scaffolded-v2"
        else "eval_training_selection.json"
    )
    selection = json.loads((directory / filename).read_text())
    training, cost = eval_pipeline.validate_plan(plans[0], selection)
    assert training == plans[1] and cost == 24_999_900
    assert selection["evaluation_plan_sha256"] == "38ba60abdb9f4d5adf1b8b7b3977e14355fbddf050dc7d99f11c9208e2cda1fc"
    assert selection["predecessor_training_plan_sha256"] == plans[0]["training_plan_sha256"]
    evidence = json.loads((eval_pipeline.ROOT / training["predecessor"]["evidence"]).read_text())
    assert evidence["run_status"] == "incomplete_stopped_by_user"
    assert sum(name.endswith("/binding.json") for name in evidence["sha256"]) == 8


@pytest.mark.parametrize("plans", ["scaffolded", "corrected"], indirect=True)
@pytest.mark.parametrize("mutation", ["evaluation-seed", "sidecar-plan", "sidecar-checkpoint", "sidecar-eval"])
def test_successor_selection_cannot_retune_evaluation_or_checkpoint(plans, mutation):
    filename = (
        "eval_training_selection_corrected.json"
        if plans[1]["task_profile"] == "scaffolded-v2"
        else "eval_training_selection.json"
    )
    selection = json.loads((eval_pipeline.ROOT / "competition/rlvr" / filename).read_text())
    if mutation == "evaluation-seed":
        plans[0]["seeds"][0] += 1
    else:
        field = {
            "sidecar-plan": "training_plan_sha256",
            "sidecar-checkpoint": "checkpoint",
            "sidecar-eval": "evaluation_plan_sha256",
        }[mutation]
        selection[field] = "changed"
    with pytest.raises(ValueError):
        eval_pipeline.validate_plan(plans[0], selection)


@pytest.mark.parametrize("plans", ["scaffolded", "corrected"], indirect=True)
def test_scaffolded_inputs_require_all_29_bound_files(input_record, plans):
    record = json.loads(input_record.read_text())
    assert len(record["files"]) == 29
    result = eval_inputs.verify_training_inputs(input_record, plans[1])
    root = Path(record["input_root"])
    assert result["task_profile"] == plans[1]["task_profile"]
    assert result["pipeline_protocol_sha256"] == _digest(root / "protocol.json")
    assert result["task_manifest_sha256"] == _digest(root / "tasks/training-plan.json")


@pytest.mark.parametrize("plans", ["scaffolded", "corrected"], indirect=True)
@pytest.mark.parametrize("relative", eval_inputs.SCAFFOLDED_FILES)
def test_successor_provenance_cannot_omit_any_protocol_manifest_or_binding(input_record, plans, relative):
    record = json.loads(input_record.read_text())
    record["files"] = [row for row in record["files"] if row["destination"] != relative]
    write_private(input_record, record)
    with pytest.raises(ValueError, match="complete fixed-checkpoint"):
        eval_inputs.verify_training_inputs(input_record, plans[1])


@pytest.mark.parametrize("plans", ["scaffolded", "corrected"], indirect=True)
@pytest.mark.parametrize(
    "mutation",
    [
        "protocol-plan",
        "protocol-profile",
        "manifest",
        "generator",
        "pipeline-artifact",
        "collection-artifact",
        "recipe",
        "binding",
        "collection-profile",
        "pipeline-root",
        "reservation",
    ],
)
def test_successor_source_and_bindings_refuse_rebound_input_hashes(input_record, plans, mutation):
    record = json.loads(input_record.read_text())
    root = Path(record["input_root"])
    if mutation == "protocol-plan":
        mutate_input(input_record, "protocol.json", lambda value: value["plan"]["groups"][0]["seeds"].reverse())
    elif mutation == "protocol-profile":
        mutate_input(input_record, "protocol.json", lambda value: value.update(task_profile="original-v1"))
    elif mutation in ("manifest", "generator"):

        def change_manifest(value):
            if mutation == "manifest":
                value["tasks"]["train-affine-int"]["checks"] = 47
            else:
                value["generator_sha256"] = "0" * 64

        mutate_input(input_record, "tasks/training-plan.json", change_manifest)
        digest = _digest(root / "tasks/training-plan.json")
        for name in ("protocol.json", "collection/plan.json"):
            mutate_input(
                input_record,
                name,
                lambda value: value["artifacts"].update({"/previous-job/tasks/training-plan.json": digest}),
            )
        mutate_input(input_record, "protocol.json", lambda value: value.update(task_manifest_sha256=digest))
    elif mutation in ("pipeline-artifact", "collection-artifact", "recipe"):
        name = "collection/plan.json" if mutation == "collection-artifact" else "protocol.json"
        artifact = (
            f"/previous-source/{plans[1]['recipe']}"
            if mutation == "recipe"
            else "/previous-job/tasks/train-affine-int/starter.py"
        )
        mutate_input(input_record, name, lambda value: value["artifacts"].update({artifact: "0" * 64}))
    elif mutation == "binding":
        mutate_input(
            input_record, "collection/group-003/episode-003/binding.json", lambda value: value.update(reward=0.8)
        )
    elif mutation == "collection-profile":
        mutate_input(
            input_record, "collection/plan.json", lambda value: value["config"].update(task_profile="original-v1")
        )
    elif mutation == "pipeline-root":
        mutate_input(
            input_record, "protocol.json", lambda value: value["config"].update(output_directory="/different-job")
        )
    else:
        mutate_input(input_record, "protocol.json", lambda value: value["launch"].update(reservation_id="c" * 32))
    mutate_input(
        input_record,
        "collection/evidence.json",
        lambda value: value.update(plan_sha256=_digest(root / "collection/plan.json")),
    )
    mutate_input(
        input_record,
        "training/plan.json",
        lambda value: value["collection"].update(
            plan_sha256=_digest(root / "collection/plan.json"),
            evidence_sha256=_digest(root / "collection/evidence.json"),
        ),
    )
    with pytest.raises(ValueError):
        eval_inputs.verify_training_inputs(input_record, plans[1])


@pytest.mark.parametrize("plans", ["scaffolded", "corrected"], indirect=True)
@pytest.mark.parametrize("mutation", ["implicit-selection", "different-sidecar", "reformatted-eval"])
def test_successor_runtime_requires_explicit_sidecar_and_byte_identical_eval(configured, mutation, tmp_path):
    if mutation == "implicit-selection":
        configured.pop("training_selection")
    elif mutation == "different-sidecar":
        alternate = tmp_path / "selection.json"
        alternate.write_bytes(Path(configured["training_selection"]).read_bytes())
        configured["training_selection"] = str(alternate)
    else:
        path = Path(configured["plan"])
        path.write_text(json.dumps(json.loads(path.read_text())))
    calls = []
    with pytest.raises(ValueError):
        eval_pipeline.run(configured, phase_runner=fake_phases(calls))
    assert not calls


@pytest.mark.parametrize("plans", ["corrected"], indirect=True)
@pytest.mark.parametrize("mutation", ["profile", "plan-file", "superseded-evidence"])
def test_corrected_eval_rejects_v1_substitution_or_unbound_setup_defect(input_record, plans, mutation):
    if mutation == "profile":
        mutate_input(input_record, "protocol.json", lambda value: value.update(task_profile="scaffolded-v1"))
    elif mutation == "plan-file":
        mutate_input(
            input_record,
            "protocol.json",
            lambda value: value["config"].update(
                plan="/previous-source/competition/rlvr/training_plan_scaffolded.json"
            ),
        )
    else:
        key = "/previous-source/" + plans[1]["supersedes"]["evidence"]
        mutate_input(input_record, "protocol.json", lambda value: value["artifacts"].pop(key))
    with pytest.raises(ValueError):
        eval_inputs.verify_training_inputs(input_record, plans[1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
