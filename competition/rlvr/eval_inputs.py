"""Verify bootstrap-downloaded training provenance and the fixed final adapter before evaluation."""

import json
import math
import os
import re
import stat
from pathlib import Path, PurePosixPath

from ruamel.yaml import YAML

from competition.rlvr.collection import _digest
from competition.rlvr.grading import _read_regular
from competition.rlvr.job_inputs import validate_inputs
from competition.rlvr.policy_config import MODEL, REVISION
from competition.rlvr.training_tasks import training_manifest

REQUIRED_FILES = (
    "plan.json",
    "completed.json",
    "selection-plan.json",
    "predeclared.yaml",
    "prepared/validation.json",
    "prepared/training.yaml",
    "prepared/groups.jsonl",
    "prepared/checkpoints/checkpoint-3/adapter_config.json",
    "prepared/checkpoints/checkpoint-3/adapter_model.safetensors",
)
COLLECTION_FILES = ("plan.json", "evidence.json")
SCAFFOLDED_FILES = (
    "protocol.json",
    "tasks/training-plan.json",
    *(
        f"collection/group-{group:03d}/episode-{episode:03d}/binding.json"
        for group in range(4)
        for episode in range(4)
    ),
)


def _private_file(root, relative, expected):
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or name.as_posix() != relative:
        raise ValueError("Bootstrap input destinations must be canonical relative paths")
    path = root / relative
    if path != path.resolve() or not path.is_relative_to(root):
        raise ValueError("Bootstrap inputs cannot traverse symlinks or escape their private root")
    info = path.stat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
        or info.st_size != expected["bytes"]
        or _digest(path) != expected["sha256"]
    ):
        raise ValueError("A private input changed from the bootstrap's bound bytes or permissions")
    return path


def _verify_collection(root, training_plan, completed, audit):
    training = json.loads((root / "training/plan.json").read_text())
    plan = json.loads((root / "collection/plan.json").read_text())
    evidence = json.loads((root / "collection/evidence.json").read_text())
    collection = training.get("collection", {})
    if (
        collection.get("schema") != 1
        or collection.get("status") != "complete"
        or collection.get("training_performed") is not False
        or collection.get("episodes") != 16
        or collection.get("groups") != 4
        or collection.get("manifest_sha256") != completed["manifest_sha256"]
        or any(
            collection.get(f"{Path(name).stem}_sha256") != _digest(root / "collection" / name)
            for name in COLLECTION_FILES
        )
        or evidence.get("schema") != 1
        or evidence.get("plan_sha256") != collection.get("plan_sha256")
        or plan.get("schema") != 1
        or plan.get("split") != "train"
        or plan.get("config", {}).get("groups") != training_plan["groups"]
        or plan["config"].get("budget") != training_plan["budget"]
        or training.get("recipe_sha256") != training_plan["recipe_sha256"]
        or training.get("final_step") != 3
    ):
        raise ValueError("Training must bind the complete collection to the predeclared groups, budget and recipe")
    directory = PurePosixPath(plan["config"].get("output_directory", ""))
    if (
        not directory.is_absolute()
        or str(directory) != plan["config"]["output_directory"]
        or ".." in directory.parts
        or training.get("config", {}).get("collection_directory") != str(directory)
        or collection.get("manifest") != str(directory / "manifest.json")
    ):
        raise ValueError("Training and collection plans refer to different corpus roots")
    entries = evidence.get("episodes", [])
    planned = [
        (group["task_id"], seed, group["input_seed"]) for group in training_plan["groups"] for seed in group["seeds"]
    ]
    if (
        len(entries) != 16
        or [(row.get("task_id"), row.get("seed"), row.get("input_seed")) for row in entries] != planned
    ):
        raise ValueError("Collection evidence must contain all 16 predeclared episode and input seeds in order")
    paths, sources = set(), []
    for row in entries:
        relative = PurePosixPath(row.get("path", ""))
        files = row.get("files", {})
        names = (str(relative), str(relative.with_name("action-000.json"))) if relative.name else ()
        if (
            row.get("has_first_action") is not True
            or relative.is_absolute()
            or str(relative) != row.get("path")
            or ".." in relative.parts
            or relative.name != "episode.json"
            or str(relative) in paths
            or any(
                not isinstance(files.get(name), str) or not re.fullmatch(r"[0-9a-f]{64}", files[name])
                for name in names
            )
        ):
            raise ValueError("Every collected episode needs unique bound episode and first-action evidence")
        paths.add(str(relative))
        sources.append(
            {"path": str(directory / relative), "episode_sha256": files[names[0]], "action_sha256": files[names[1]]}
        )
    if any(group.get("sources") != sources[index * 4 : index * 4 + 4] for index, group in enumerate(audit["groups"])):
        raise ValueError("First-action audit source hashes differ from the complete collected evidence")
    return plan, entries, directory


def _verify_scaffolded(root, training_plan, collection_plan, entries, directory, remote_root, repo_id):
    """Bind the imported successor to canonical contracts and every protected episode binding."""
    local = Path(__file__).parent
    profile = training_plan.get("task_profile")
    filenames = {"scaffolded-v1": "training_plan_scaffolded.json", "scaffolded-v2": "training_plan_corrected.json"}
    if profile not in filenames:
        raise ValueError("Only explicitly declared scaffolded profiles can feed evaluation")
    filename = filenames[profile]
    if training_plan != json.loads((local / filename).read_text()):
        raise ValueError("Only the canonical predeclared scaffolded training plan can feed evaluation")
    manifest_path = root / "tasks/training-plan.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest != training_manifest(profile):
        raise ValueError("Staged training manifest differs from the canonical source, contracts or complete decks")
    protocol = json.loads((root / "protocol.json").read_text())
    config = protocol.get("config", {})
    config_keys = {"schema", "plan", "cache_dir", "output_directory", "launch_record"}
    if set(config) != config_keys or type(config["schema"]) is not int or config["schema"] != 1:
        raise ValueError("Expected the original path-only training pipeline configuration")
    for name in config_keys - {"schema"}:
        path = PurePosixPath(config[name])
        if not path.is_absolute() or str(path) != config[name] or ".." in path.parts:
            raise ValueError("Imported pipeline paths must remain canonical absolute paths")
    source_plan = PurePosixPath(config["plan"])
    if source_plan.parts[-3:] != ("competition", "rlvr", filename):
        raise ValueError("The training pipeline must use its canonical source plan")
    source = source_plan.parents[2]
    tasks = directory.parent / "tasks"
    expected_config = {
        "schema": 2,
        "task_profile": profile,
        "cache_dir": config["cache_dir"],
        "tasks_directory": str(tasks),
        "output_directory": str(directory),
        "budget": training_plan["budget"],
        "groups": training_plan["groups"],
    }
    launch = protocol.get("launch", {})
    if (
        set(protocol)
        != {
            "schema",
            "config",
            "plan",
            "launch",
            "maximum_cost_micro_usd",
            "artifacts",
            "task_profile",
            "task_manifest_sha256",
        }
        or type(protocol["schema"]) is not int
        or protocol["schema"] != 2
        or protocol["plan"] != training_plan
        or protocol["task_profile"] != profile
        or protocol["task_manifest_sha256"] != _digest(manifest_path)
        or protocol["maximum_cost_micro_usd"]
        != training_plan["limits"]["job_timeout_minutes"] * training_plan["limits"]["rate_micro_usd_per_minute"]
        or config["output_directory"] != str(directory.parent)
        or collection_plan["config"] != expected_config
        or launch.get("reservation_id") != PurePosixPath(remote_root).parts[1]
        or launch.get("repo") != repo_id
        or not re.fullmatch(r"[0-9a-f]{40}", launch.get("source_revision", ""))
    ):
        raise ValueError("The pipeline protocol differs from the complete frozen successor collection")
    expected = {str(tasks / name): digest for name, digest in manifest["files"].items()}
    expected[str(tasks / "training-plan.json")] = _digest(manifest_path)
    expected[str(source / "competition/rlvr/training_tasks.py")] = manifest["generator_sha256"]
    if any(
        document.get("artifacts", {}).get(name) != digest
        for document in (protocol, collection_plan)
        for name, digest in expected.items()
    ):
        raise ValueError("Pipeline and collection must freeze every canonical staged task artifact")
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
        if protocol["artifacts"].get(str(source / relative)) != _digest(local.parents[1] / relative):
            raise ValueError("Pipeline provenance changed its recipe, predecessor or original evaluation declaration")
    for index, row in enumerate(entries):
        relative = f"group-{index // 4:03d}/episode-{index % 4:03d}"
        binding = json.loads((root / "collection" / relative / "binding.json").read_text())
        reward = row.get("reward")
        if (
            binding != row
            or row["path"] != f"{relative}/episode/episode.json"
            or type(reward) not in (int, float)
            or not math.isfinite(reward)
            or not 0 <= reward <= 0.8
        ):
            raise ValueError("Every one of the 16 imported protected bindings must equal its complete evidence row")
    return {
        "task_profile": profile,
        "pipeline_protocol_sha256": _digest(root / "protocol.json"),
        "task_manifest_sha256": _digest(manifest_path),
    }


def verify_training_inputs(record_path, training_plan):
    """Return the relocated final adapter and immutable provenance after checking every supplied input."""
    record_path = Path(record_path)
    record = json.loads(_read_regular(record_path, 1024**2))
    if set(record) != {"schema", "repo_id", "revision", "files", "input_root"} or not record.get(
        "repo_id", ""
    ).startswith("codecodes123/"):
        raise ValueError("Evaluation requires the immutable private bootstrap input record")
    validate_inputs({key: value for key, value in record.items() if key != "input_root"}, record["repo_id"])
    root = Path(record["input_root"])
    if (
        not root.is_absolute()
        or root != root.resolve()
        or root.stat().st_uid != os.geteuid()
        or stat.S_IMODE(root.stat().st_mode) != 0o700
    ):
        raise ValueError("Bootstrap input_root must be a canonical private supervisor-owned directory")
    inventory = {}
    for item in record["files"]:
        destination = item["destination"]
        if destination in inventory:
            raise ValueError("Duplicate bootstrap input destination")
        inventory[destination] = item
        _private_file(root, destination, item)
    required = {f"training/{name}" for name in REQUIRED_FILES} | {f"collection/{name}" for name in COLLECTION_FILES}
    if training_plan.get("schema") == 2:
        required.update(SCAFFOLDED_FILES)
    if not required <= inventory.keys():
        raise ValueError("Evaluation needs the complete fixed-checkpoint training provenance file set")
    remote_roots = set()
    for relative in required:
        source = inventory[relative]["path"]
        if not re.fullmatch(r"runs/[0-9a-f]{32}/.+", source) or not source.endswith("/" + relative):
            raise ValueError("Required inputs must preserve sibling training and collection paths from one run")
        remote_roots.add(source[: -len(relative)])
    if len(remote_roots) != 1 or not re.fullmatch(r"runs/[0-9a-f]{32}/.+/", next(iter(remote_roots))):
        raise ValueError("Training and collection provenance cannot mix different remote pilot roots")
    training = root / "training"
    completed = json.loads((training / "completed.json").read_text())
    selected = json.loads((training / "selection-plan.json").read_text())
    audit = json.loads((training / "prepared/validation.json").read_text())
    if (
        completed.get("schema") != 1
        or completed.get("status") != "complete"
        or completed.get("task_evaluation_performed") is not False
        or completed.get("trainer") != "halo.trainers.grpo.offline.trainer.OfflineGRPOTrainer"
        or Path(completed.get("selected_adapter", "")).parts[-3:] != ("prepared", "checkpoints", "checkpoint-3")
        or completed.get("selection") != selected
        or [selected.get(name) for name in ("epochs", "updates_per_epoch", "final_step")] != [3, 1, 3]
    ):
        raise ValueError("Only the completed, predeclared third stock-Halo checkpoint is eligible for evaluation")
    retained = selected.get("retained_rows")
    if type(retained) is not int or not 4 <= retained <= 16 or retained % 4:
        raise ValueError("The pilot must retain complete four-episode reward groups")
    if (
        audit.get("method") != "first-action-only-stock-offline-grpo"
        or audit.get("retained_rows") != retained
        or len(audit.get("groups", [])) != 4
        or any(
            group.get("episodes") != 4 or group.get("stock_token_arrays_equal") is not True
            for group in audit["groups"]
        )
        or any(group.get("retained_rows") not in (0, 4) for group in audit["groups"])
        or sum(group["retained_rows"] for group in audit["groups"]) != retained
        or [group.get("task_id") for group in audit["groups"]]
        != [group["task_id"] for group in training_plan["groups"]]
    ):
        raise ValueError("Training must retain the complete 16-sample pilot and its exact-token audits")
    for filename, field in (("groups.jsonl", "dataset_sha256"), ("training.yaml", "resolved_recipe_sha256")):
        if _digest(training / "prepared" / filename) != completed.get(field):
            raise ValueError("Training data or resolved recipe differs from the completed training record")
    if audit.get("dataset_sha256") != completed["dataset_sha256"] or audit.get("manifest_sha256") != completed.get(
        "manifest_sha256"
    ):
        raise ValueError("Token audit and training completion refer to different complete corpora")
    collection_plan, entries, directory = _verify_collection(root, training_plan, completed, audit)
    successor = {}
    if training_plan.get("schema") == 2:
        successor = _verify_scaffolded(
            root, training_plan, collection_plan, entries, directory, next(iter(remote_roots)), record["repo_id"]
        )
    if _digest(training / "predeclared.yaml") != training_plan["recipe_sha256"]:
        raise ValueError("The trained adapter used a recipe different from the pre-outcome training plan")
    recipe = YAML(typ="safe").load(training / "predeclared.yaml")
    resolved = YAML(typ="safe").load(training / "prepared/training.yaml")
    filled = {"dataset", "output_dir", "chat_template", "gradient_accumulation_steps"}
    if (
        set(resolved) != set(recipe)
        or any(resolved[key] != value for key, value in recipe.items() if key not in filled)
        or resolved["gradient_accumulation_steps"] != retained
        or resolved["output_dir"] != str(Path(completed["selected_adapter"]).parent)
        or resolved["dataset"] != [str(Path(audit["training_config"]).parent / "groups.jsonl")]
        or not resolved["chat_template"].endswith("/competition/rlvr/qwen_action.jinja")
    ):
        raise ValueError("Training changed the stock recipe beyond declared corpus paths and full-corpus accumulation")
    adapter = training / "prepared/checkpoints/checkpoint-3"
    hashes = {name: _digest(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    if completed.get("adapter_files_sha256") != hashes:
        raise ValueError("Downloaded adapter differs from the final checkpoint reloaded by production inference")
    reload = completed.get("reload", {})
    identity = reload.get("identity", {})
    if reload.get("finite_logits") is not True or any(
        identity.get(key) != expected
        for key, expected in {
            "model": MODEL,
            "revision": REVISION,
            "precision": "bfloat16",
            "adapter_files_sha256": hashes,
        }.items()
    ):
        raise ValueError("The selected adapter lacks its finite pinned-BF16 production reload evidence")
    return {
        **successor,
        "adapter": str(adapter),
        "adapter_files_sha256": hashes,
        "input_record_sha256": _digest(record_path),
        "repo_id": record["repo_id"],
        "revision": record["revision"],
        "remote_training_root": next(iter(remote_roots)) + "training/",
        "remote_collection_root": next(iter(remote_roots)) + "collection/",
        "retained_rows": retained,
        "training_completed_sha256": _digest(training / "completed.json"),
    }
