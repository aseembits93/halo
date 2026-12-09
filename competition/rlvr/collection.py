"""Collect every frozen training episode serially; export a corpus only after complete evidence."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from competition.rlvr.episode_worker import collect_episode, load_task, system_prompt
from competition.rlvr.grading import _read_regular
from competition.rlvr.mini_agent import MINI_VERSION, ActionSample, EpisodeBudget
from competition.rlvr.model_cache import pinned_snapshot
from competition.rlvr.policy import SubprocessPolicy
from competition.rlvr.policy_config import (
    COMMAND_TIMEOUT_SECONDS,
    IDENTITY_TIMEOUT_SECONDS,
    MODEL,
    REVISION,
    InferenceSettings,
    settings_fingerprint,
)
from competition.rlvr.termination import cleanup_on_termination
from competition.rlvr.training_grading import grade_training_submission
from competition.rlvr.training_tasks import (
    SEED_OFFSETS,
    SOURCE_ROOT,
    VERSION,
    cases,
    score_report,
    task_set,
    training_manifest,
)
from competition.rlvr.verifier_sources.bench_common import isolation

WORKSPACE = Path("/tmp/halo-agent-workspace")


class IncompleteCorpus(RuntimeError):
    """All planned outcomes remain recorded; incomplete first-action groups cannot be exported."""


def _digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _write(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".pending")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_encoded(value) + b"\n")
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, path)


def validate_scaffolded_seeds(groups, budget, profile="scaffolded-v1"):
    """Reject reused action ranges or hidden input decks; preserve the original episode budget."""
    source = Path(__file__).resolve().parent
    original = json.loads(_read_regular(source / "training_plan.json", 65536))
    previous = [original]
    if profile == "scaffolded-v2":
        previous.append(json.loads(_read_regular(source / "training_plan_scaffolded.json", 65536)))
    elif profile != "scaffolded-v1":
        raise ValueError("Only the explicit scaffolded training profiles may use this seed protocol")
    evaluation = json.loads(_read_regular(source / "eval_plan.json", 65536))
    if budget != original["budget"] or budget != evaluation["budget"]:
        raise ValueError("The scaffolded study must preserve the original training and evaluation episode budget")
    previous_actions = {
        value
        for declaration in previous
        for group in declaration["groups"]
        for seed in group["seeds"]
        for value in range(seed, seed + budget["actions"])
    } | {value for seed in evaluation["seeds"] for value in range(seed, seed + budget["actions"])}
    previous_inputs = {
        group["input_seed"] + index + offset
        for declaration in previous
        for group in declaration["groups"]
        for index in range(len(cases(group["task_id"])))
        for offset in SEED_OFFSETS
    }
    action_seeds, input_seeds = set(), set()
    for group in groups:
        for seed in group["seeds"]:
            values = set(range(seed, seed + budget["actions"]))
            if values.intersection(action_seeds | previous_actions):
                raise ValueError("Scaffolded action seeds must be disjoint from each other and all earlier studies")
            action_seeds.update(values)
        values = {
            group["input_seed"] + index + offset
            for index in range(len(cases(group["task_id"])))
            for offset in SEED_OFFSETS
        }
        if values.intersection(input_seeds | previous_inputs):
            raise ValueError(
                "Scaffolded hidden decks must be disjoint from each other and all earlier training studies"
            )
        input_seeds.update(values)


def normalize_config(config):
    required = {"schema", "cache_dir", "tasks_directory", "output_directory", "budget", "groups"}
    if isinstance(config, dict) and config.get("schema") == 2:
        required.add("task_profile")
    if (
        not isinstance(config, dict)
        or set(config) != required
        or type(config["schema"]) is not int
        or config["schema"] not in (1, 2)
        or (config["schema"] == 2 and config["task_profile"] not in ("scaffolded-v1", "scaffolded-v2"))
    ):
        raise ValueError("Expected a schema-1 original or schema-2 scaffolded collection configuration")
    profile = config.get("task_profile", "original-v1")
    tasks = task_set(profile)
    budget = EpisodeBudget(**config["budget"])
    groups = config["groups"]
    if not isinstance(groups, list) or not groups:
        raise ValueError("Predeclare complete training groups")
    used, present = set(), set()
    for group in groups:
        if (
            not isinstance(group, dict)
            or set(group) != {"task_id", "seeds", "input_seed"}
            or group["task_id"] not in tasks
        ):
            raise ValueError("Groups must name only the separate training tasks, episode seeds and hidden input seed")
        seeds = group["seeds"]
        if (
            not isinstance(seeds, list)
            or len(seeds) < 2
            or any(type(seed) is not int or not 0 <= seed < 2**63 - budget.actions for seed in seeds)
            or len(set(seeds)) != len(seeds)
            or used.intersection(seeds)
        ):
            raise ValueError("Every group needs at least two explicit globally distinct episode seeds")
        input_seed = group["input_seed"]
        if type(input_seed) is not int or not 0 <= input_seed < 2**63 - max(SEED_OFFSETS) - len(
            cases(group["task_id"])
        ):
            raise ValueError("Hidden input seed exceeds the full training-deck range")
        used.update(seeds)
        present.add(group["task_id"])
    if present != set(tasks):
        raise ValueError("The frozen collection must include both separate training tasks")
    if config["schema"] == 2:
        if [group["task_id"] for group in groups] != list(tasks) * 2 or any(
            len(group["seeds"]) != 4 for group in groups
        ):
            raise ValueError("The scaffolded study requires four alternating complete groups of four episodes")
        validate_scaffolded_seeds(groups, asdict(budget), profile)
    paths = {name: Path(config[name]) for name in ("cache_dir", "tasks_directory", "output_directory")}
    if any(not path.is_absolute() or path != path.resolve() for path in paths.values()):
        raise ValueError("Collection paths must be absolute and canonical")
    output = paths["output_directory"]
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Use a new output directory outside the repository")
    for name, path in paths.items():
        if path.is_relative_to(WORKSPACE) or WORKSPACE.is_relative_to(path):
            raise ValueError("Collection paths must be separate from the fixed candidate workspace")
        if name != "output_directory" and (
            not path.is_dir() or path.is_relative_to(output) or output.is_relative_to(path)
        ):
            raise ValueError("Existing inputs and new output must occupy separate directories")
    return {**json.loads(json.dumps(config)), "budget": asdict(budget)}


def _task_artifacts(directory, profile="original-v1"):
    manifest_path = directory / "training-plan.json"
    manifest = json.loads(manifest_path.read_text())
    tasks = task_set(profile)
    schema = 1 if profile == "original-v1" else 2
    if (
        manifest.get("schema") != schema
        or manifest.get("version") != VERSION
        or manifest.get("split") != "train"
        or (schema == 1 and "task_profile" in manifest)
        or (schema == 2 and manifest.get("task_profile") != profile)
    ):
        raise ValueError("Expected the staged separate training-task manifest")
    if schema == 2 and manifest != training_manifest(profile):
        raise ValueError("Scaffolded task manifest differs from its canonical sources and case deck")
    if set(manifest["tasks"]) != set(tasks):
        raise ValueError("Staged tasks differ from the two training contracts")
    unsigned = {name: value for name, value in manifest.items() if name != "fingerprint"}
    if hashlib.sha256(_encoded(unsigned)).hexdigest() != manifest.get("fingerprint"):
        raise ValueError("Training-task manifest fingerprint changed")
    generator = Path(__file__).with_name("training_tasks.py")
    if manifest.get("generator_sha256") != _digest(generator):
        raise ValueError("Staged task generator differs from the current trusted grader")
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Staged task packages cannot contain symlinks")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = path
    if set(files) != {*manifest["files"], "training-plan.json"}:
        raise ValueError("Staged training-task file inventory changed")
    for name, digest in manifest["files"].items():
        if _digest(files[name]) != digest:
            raise ValueError("Staged training-task bytes changed")
    for task_id, entrypoint in tasks.items():
        metadata, _, _ = load_task(directory / task_id, task_id)
        item = manifest["tasks"][task_id]
        if metadata != {name: item[name] for name in metadata} or metadata["entrypoint"] != entrypoint:
            raise ValueError("Staged task identity changed")
        if item["cases"] != json.loads(_encoded([asdict(case) for case in cases(task_id)])):
            raise ValueError("Staged training case deck changed")
        if item["seed_offsets"] != list(SEED_OFFSETS) or item["checks"] != 48:
            raise ValueError("Staged training check denominator changed")
    return {str(path): _digest(path) for path in files.values()}


def _source_artifacts():
    source = Path(__file__).resolve().parent
    files = [*source.glob("*.py"), *source.glob("*.jinja"), *(source / "verifier_sources").rglob("*.py")]
    return {str(path): _digest(path) for path in sorted(files)}


def _verify_frozen(plan):
    for name, expected in plan["artifacts"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or _digest(path) != expected:
            raise ValueError(f"Frozen collection input changed: {name}")
    if plan["packages"] != _packages():
        raise ValueError("Collection runtime package versions changed")


def _packages():
    return {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "mini-swe-agent")}


def _validate_policy(identity, settings):
    expected = {
        "model": MODEL,
        "revision": REVISION,
        "precision": "bfloat16",
        "adapter": None,
        "adapter_files_sha256": {},
        "settings_sha256": settings_fingerprint(settings),
        "template_sha256": _digest(settings.template_path),
    }
    if any(identity.get(name) != value for name, value in expected.items()):
        raise ValueError("Training collection requires the frozen unadapted pinned BF16 policy")
    if not isinstance(identity.get("tokenizer_sha256"), str) or len(identity["tokenizer_sha256"]) != 64:
        raise ValueError("Policy lacks its exact tokenizer identity")


def _bind_episode(directory, returned, *, task_id, seed, input_seed, plan, task_metadata, initial_messages, grade):
    episode_path = directory / "episode/episode.json"
    episode = json.loads(_read_regular(episode_path, 16 * 1024**2))
    captured = json.loads(_read_regular(directory / "captured.json", 262144))
    if returned != {"episode": episode, "submission": captured}:
        raise ValueError("Returned episode differs from its persisted protected evidence")
    expected = {
        "harness": "mini-swe-agent",
        "mini_version": MINI_VERSION,
        "policy": plan["identity"],
        "budget": plan["config"]["budget"],
        "seed": seed,
        "task": {
            **task_metadata,
            "mapped_instruction_sha256": hashlib.sha256(initial_messages[1]["content"].encode()).hexdigest(),
            "workspace": str(WORKSPACE),
        },
    }
    if any(episode.get(name) != value for name, value in expected.items()) or not episode.get("exit_status"):
        raise ValueError("Episode differs from the frozen policy, task, budget, seed or termination contract")
    turns = episode["turns"]
    budget = EpisodeBudget(**plan["config"]["budget"])
    if not isinstance(turns, list) or len(turns) > budget.actions:
        raise ValueError("Episode exceeds its frozen action budget")
    action_paths = sorted((directory / "episode").glob("action-*.json"))
    if action_paths != [directory / "episode" / f"action-{index:03d}.json" for index in range(len(turns))]:
        raise ValueError("Persisted action inventory differs from the episode")
    for index, (turn, path) in enumerate(zip(turns, action_paths, strict=True)):
        ActionSample(**turn).validate(budget, seed + index)
        action = json.loads(_read_regular(path, 16 * 1024**2))
        if {name: action.get(name) for name in turn} != turn:
            raise ValueError("Sampled action differs between episode and separate action evidence")
        if index == 0 and action.get("messages") != initial_messages:
            raise ValueError("First-action context differs from the frozen full task and system prompt")
    if not turns and episode["exit_status"] not in ("TimeExceeded", "LimitsExceeded"):
        raise ValueError("Missing action is not an explicitly recorded budget-limit outcome")
    persisted_grade = json.loads(_read_regular(directory / "grading/response.json", 4 * 1024**2))
    raw = json.loads(_read_regular(directory / "grading/result.json", 4 * 1024**2))
    if grade != persisted_grade or grade["graded_result"] != raw:
        raise ValueError("Returned grade differs from its protected raw evidence")
    if raw.get("task_id") != task_id or raw.get("seed") != input_seed:
        raise ValueError("Grader used a different training task or hidden input seed")
    reward = score_report(raw)["reward"]
    observed = grade.get("rewards", {}).get("reward")
    if type(observed) not in (int, float) or not math.isfinite(observed) or observed != reward:
        raise ValueError("Reported reward differs from the complete private case ledger")
    digest = captured.get("sha256") if captured.get("status") == "eligible" else None
    if grade.get("captured_sha256") != digest or raw.get("source_sha256") != digest:
        raise ValueError("Graded artifact differs from the captured submission")
    files = [episode_path, directory / "captured.json", *action_paths]
    files.extend(path for path in sorted((directory / "grading").glob("*.json")) if path.is_file())
    if digest is not None:
        if _digest(directory / "submission.py") != digest:
            raise ValueError("Captured artifact changed after grading")
        files.append(directory / "submission.py")
    trajectory = directory / "episode/trajectory.json"
    if trajectory.exists():
        files.append(trajectory)
    root = Path(plan["config"]["output_directory"])
    return {
        "task_id": task_id,
        "seed": seed,
        "input_seed": input_seed,
        "path": episode_path.relative_to(root).as_posix(),
        "reward": reward,
        "has_first_action": bool(turns),
        "captured_sha256": digest,
        "files": {path.relative_to(root).as_posix(): _digest(path) for path in files},
    }


def run(config):
    config = normalize_config(config)
    output = Path(config["output_directory"])
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    evidence, plan, position = [], None, None
    try:
        if not isolation.ENDPOINT_READY:
            raise RuntimeError("Protected grading endpoint is not validated; training collection remains disabled")
        profile = config.get("task_profile", "original-v1")
        artifacts = {**_task_artifacts(Path(config["tasks_directory"]), profile), **_source_artifacts()}
        if config["schema"] == 2:
            declarations = ["training_plan.json", "eval_plan.json", "training_plan_scaffolded.json"]
            if profile == "scaffolded-v2":
                declarations.append("training_plan_corrected.json")
            for name in declarations:
                path = Path(__file__).with_name(name)
                artifacts[str(path)] = _digest(path)
            for task_id in task_set(profile):
                for path in sorted((SOURCE_ROOT / task_id).rglob("*")):
                    if path.is_symlink():
                        raise ValueError("Canonical training sources cannot contain symlinks")
                    if path.is_file():
                        artifacts[str(path)] = _digest(path)
        settings = InferenceSettings(
            cache_dir=config["cache_dir"],
            max_prompt_tokens=config["budget"]["prompt_tokens"],
            max_new_tokens=config["budget"]["action_tokens"],
        )
        pinned_snapshot(settings.cache_dir, local_files_only=False)
        identity = SubprocessPolicy(settings, output / "identity-policy").identify(
            time.monotonic() + IDENTITY_TIMEOUT_SECONDS
        )
        _validate_policy(identity, settings)
        budget = EpisodeBudget(**config["budget"])
        plan = {
            "schema": 1,
            "split": "train",
            "config": config,
            "identity": identity,
            "policy": asdict(settings),
            "workspace": str(WORKSPACE),
            "system_prompt": system_prompt(WORKSPACE, budget, min(COMMAND_TIMEOUT_SECONDS, budget.wall_seconds)),
            "artifacts": artifacts,
            "packages": _packages(),
        }
        _write(output / "config.json", config)
        _write(output / "identity.json", identity)
        _write(output / "plan.json", plan)
        plan_digest = _digest(output / "plan.json")
        manifest_groups = []
        for group_index, group in enumerate(config["groups"]):
            task_id = group["task_id"]
            task_directory = Path(config["tasks_directory"]) / task_id
            metadata, instruction, _ = load_task(task_directory, task_id)
            messages = [
                {"role": "system", "content": plan["system_prompt"]},
                {
                    "role": "user",
                    "content": instruction.replace("/app/submission.py", str(WORKSPACE / "submission.py")),
                },
            ]
            group_directory = output / f"group-{group_index:03d}"
            group_directory.mkdir(mode=0o700)
            entries = []
            for episode_index, seed in enumerate(group["seeds"]):
                position = {
                    "group_index": group_index,
                    "episode_index": episode_index,
                    "task_id": task_id,
                    "seed": seed,
                }
                _verify_frozen(plan)
                if _digest(output / "plan.json") != plan_digest:
                    raise ValueError("Frozen collection plan changed")
                directory = group_directory / f"episode-{episode_index:03d}"
                request = {
                    "schema": 1,
                    "operation": "episode",
                    "task_id": task_id,
                    "task_directory": str(task_directory),
                    "output_directory": str(directory),
                    "workspace": str(WORKSPACE),
                    "budget": config["budget"],
                    "seed": seed,
                    "policy": asdict(settings),
                }
                returned = collect_episode(request)
                grade = grade_training_submission(
                    {
                        "schema": 1,
                        "operation": "grade",
                        "task_id": task_id,
                        "episode_directory": str(directory),
                        "seed": group["input_seed"],
                    }
                )
                record = _bind_episode(
                    directory,
                    returned,
                    task_id=task_id,
                    seed=seed,
                    input_seed=group["input_seed"],
                    plan=plan,
                    task_metadata=metadata,
                    initial_messages=messages,
                    grade=grade,
                )
                _write(directory / "binding.json", record)
                evidence.append(record)
                entries.append({"path": record["path"], "reward": record["reward"]})
            manifest_groups.append({"task_id": task_id, "episodes": entries})
        _verify_frozen(plan)
        if _digest(output / "plan.json") != plan_digest:
            raise ValueError("Frozen collection plan changed before corpus export")
        if any(not row["has_first_action"] for row in evidence):
            raise IncompleteCorpus(
                "All planned episodes finished, but missing first actions prohibit a complete corpus"
            )
        for record in evidence:
            for name, expected in record["files"].items():
                if _digest(output / name) != expected:
                    raise ValueError("Previously bound episode evidence changed before corpus export")
        manifest = {"schema": 1, "split": "train", "groups": manifest_groups}
        _write(output / "evidence.json", {"schema": 1, "plan_sha256": plan_digest, "episodes": evidence})
        _write(output / "manifest.json", manifest)
        result = {
            "schema": 1,
            "status": "complete",
            "episodes": len(evidence),
            "groups": len(manifest_groups),
            "manifest": str(output / "manifest.json"),
            "manifest_sha256": _digest(output / "manifest.json"),
            "plan_sha256": plan_digest,
            "evidence_sha256": _digest(output / "evidence.json"),
            "training_performed": False,
        }
        _write(output / "completed.json", result)
        return result
    except BaseException as error:
        _write(
            output / "incomplete.json",
            {
                "schema": 1,
                "status": "incomplete",
                "error": f"{type(error).__name__}: {error}",
                "active_episode": position,
                "completed_episodes": evidence,
                "planned_groups": config["groups"],
                "plan_sha256": _digest(output / "plan.json") if (output / "plan.json").exists() else None,
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(_read_regular(args.config, 65536))
    with cleanup_on_termination():
        result = run(config)
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
