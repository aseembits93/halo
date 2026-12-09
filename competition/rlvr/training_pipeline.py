"""Execute one predeclared training pilot with bounded phases and no replacement sampling."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from transformers import AutoTokenizer

from competition.rlvr import collection, train_corpus
from competition.rlvr.collection import _digest, _write
from competition.rlvr.first_action import tokenizer_fingerprint
from competition.rlvr.grading import _read_regular
from competition.rlvr.mini_agent import EpisodeBudget
from competition.rlvr.model_cache import pinned_snapshot
from competition.rlvr.policy import bounded_prompt
from competition.rlvr.policy_config import (
    COMMAND_TIMEOUT_SECONDS,
    MODEL,
    REVISION,
    InferenceSettings,
    clean_environment,
)
from competition.rlvr.termination import cleanup_on_termination
from competition.rlvr.training_tasks import SEED_OFFSETS, SOURCE_ROOT, cases, stage_training_tasks, task_set
from competition.rlvr.verifier_sources.bench_common import isolation

ROOT = Path(__file__).resolve().parents[2]


class UnverifiedPhaseCleanup(RuntimeError):
    """Forced supervisor termination leaves candidate isolation unverified; stop the whole job."""


def verify_predecessor(plan):
    """Bind the successor to the unchanged original plan and immutable participant-stopped archive."""
    previous = plan["predecessor"]
    required = {"plan", "plan_sha256", "evidence", "evidence_sha256", "source_revision", "artifact_revision"}
    if (
        not isinstance(previous, dict)
        or set(previous) != required
        or previous["plan"] != "competition/rlvr/training_plan.json"
        or previous["evidence"] != "competition/rlvr/artifacts/training-pilot-1/source.json"
    ):
        raise ValueError("The scaffolded predecessor must name the original plan and stopped-pilot evidence")
    artifacts = {}
    for name in ("plan", "evidence"):
        path = ROOT / previous[name]
        if path.is_symlink() or _digest(path) != previous[f"{name}_sha256"]:
            raise ValueError("The scaffolded predecessor bytes differ from their recorded digest")
        artifacts[str(path)] = previous[f"{name}_sha256"]
    original = json.loads(_read_regular(ROOT / previous["plan"], 65536))
    evidence = json.loads(_read_regular(ROOT / previous["evidence"], 4 * 1024**2))
    if (
        evidence.get("run_status") != "incomplete_stopped_by_user"
        or evidence.get("terminal_stage") != "CANCELED"
        or evidence.get("planned_episodes") != 16
        or evidence.get("final_completion_present") is not False
        or evidence.get("source_revision") != previous["source_revision"]
        or evidence.get("revision") != previous["artifact_revision"]
        or any(plan[key] != original[key] for key in ("budget", "recipe", "recipe_sha256", "limits", "method"))
    ):
        raise ValueError("The new study must preserve its stopped predecessor, recipe and resource protocol")
    path = Path(__file__).with_name("eval_plan.json")
    evaluation = json.loads(_read_regular(path, 65536))
    if evaluation["training_plan_sha256"] != previous["plan_sha256"]:
        raise ValueError("Original evaluation no longer binds the predecessor training plan")
    artifacts[str(path)] = _digest(path)
    return artifacts


def verify_superseded(plan):
    """Bind the corrected study to the canceled scaffolded attempt without reusing its outcomes."""
    previous = plan["supersedes"]
    required = {"plan", "plan_sha256", "evidence", "evidence_sha256", "source_revision", "artifact_revision"}
    if (
        not isinstance(previous, dict)
        or set(previous) != required
        or previous["plan"] != "competition/rlvr/training_plan_scaffolded.json"
        or previous["evidence"] != "competition/rlvr/artifacts/scaffolded-attempt-1/source.json"
    ):
        raise ValueError("The corrected study must name the canceled scaffolded plan and setup-defect archive")
    artifacts = {}
    for name in ("plan", "evidence"):
        path = ROOT / previous[name]
        if path.is_symlink() or _digest(path) != previous[f"{name}_sha256"]:
            raise ValueError("Superseded study bytes differ from their immutable digest")
        artifacts[str(path)] = previous[f"{name}_sha256"]
    original = json.loads(_read_regular(ROOT / previous["plan"], 65536))
    evidence = json.loads(_read_regular(ROOT / previous["evidence"], 4 * 1024**2))
    if (
        evidence.get("run_status") != "stopped_by_agent_for_setup_defect"
        or evidence.get("terminal_stage") != "CANCELED"
        or evidence.get("planned_episodes") != 16
        or evidence.get("planned_groups") != 4
        or evidence.get("training_completed") is not False
        or evidence.get("final_completion_present") is not False
        or evidence.get("source_revision") != previous["source_revision"]
        or evidence.get("revision") != previous["artifact_revision"]
        or any(
            plan[key] != original[key]
            for key in ("budget", "recipe", "recipe_sha256", "limits", "method", "predecessor")
        )
        or [group["task_id"] for group in plan["groups"]] != [group["task_id"] for group in original["groups"]]
    ):
        raise ValueError("The corrected study must preserve its canceled attempt and complete training protocol")
    return artifacts


def validate_plan(plan):
    """Require the fixed 16-episode pilot and bounded budget; do not normalize its values."""
    required = {"schema", "method", "recipe", "recipe_sha256", "budget", "groups", "limits"}
    if isinstance(plan, dict) and plan.get("schema") == 2:
        required.update(("task_profile", "predecessor"))
        if plan.get("task_profile") == "scaffolded-v2":
            required.add("supersedes")
    if not isinstance(plan, dict) or set(plan) != required:
        raise ValueError("Expected the complete frozen training plan")
    if (
        type(plan["schema"]) is not int
        or plan["schema"] not in (1, 2)
        or plan["method"] != "first-action-only-stock-offline-grpo"
        or (plan["schema"] == 2 and plan["task_profile"] not in ("scaffolded-v1", "scaffolded-v2"))
    ):
        raise ValueError("Only the predeclared first-action stock Halo method is supported")
    tasks = task_set(plan.get("task_profile", "original-v1"))
    budget = EpisodeBudget(**plan["budget"])
    if asdict(budget) != plan["budget"] or (budget.actions, budget.prompt_tokens, budget.action_tokens) != (
        6,
        8192,
        4096,
    ):
        raise ValueError("Freeze all episode fields with six actions and the audited 8192/4096 token caps")
    if budget.wall_seconds != 600:
        raise ValueError("The fixed pilot uses a 600-second episode wall budget")
    groups = plan["groups"]
    if len(groups) != 4 or Counter(group["task_id"] for group in groups) != Counter(dict.fromkeys(tasks, 2)):
        raise ValueError("The pilot requires exactly two complete groups for each separate training task")
    action_seeds, input_seeds = set(), set()
    for group in groups:
        if set(group) != {"task_id", "seeds", "input_seed"} or len(group["seeds"]) != 4:
            raise ValueError("Every frozen group must contain exactly four explicit episode seeds")
        for seed in group["seeds"]:
            if type(seed) is not int or not 0 <= seed < 2**63 - budget.actions:
                raise ValueError("Episode seeds must fit the full action-seed range")
            turn_seeds = set(range(seed, seed + budget.actions))
            if action_seeds.intersection(turn_seeds):
                raise ValueError("Episode action-seed ranges must be disjoint")
            action_seeds.update(turn_seeds)
        seed = group["input_seed"]
        checks = len(cases(group["task_id"]))
        if type(seed) is not int or not 0 <= seed < 2**63 - max(SEED_OFFSETS) - checks:
            raise ValueError("Hidden seeds must fit the complete training case deck")
        deck_seeds = {seed + index + offset for index in range(checks) for offset in SEED_OFFSETS}
        if input_seeds.intersection(deck_seeds):
            raise ValueError("Different reward groups must have disjoint hidden input-seed decks")
        input_seeds.update(deck_seeds)
    if plan["schema"] == 2:
        if [group["task_id"] for group in groups] != list(tasks) * 2:
            raise ValueError("The scaffolded plan must alternate the two contracts in its four fixed groups")
        verify_predecessor(plan)
        if plan["task_profile"] == "scaffolded-v2":
            verify_superseded(plan)
        collection.validate_scaffolded_seeds(groups, plan["budget"], plan["task_profile"])
    limits = plan["limits"]
    expected = {
        "prepare_seconds",
        "collection_seconds",
        "training_seconds",
        "finalization_seconds",
        "cleanup_grace_seconds",
        "job_timeout_minutes",
        "rate_micro_usd_per_minute",
        "maximum_micro_usd",
        "evaluation_reserve_micro_usd",
    }
    if set(limits) != expected or any(type(value) is not int or value <= 0 for value in limits.values()):
        raise ValueError("Declare every phase and cost limit as a positive integer")
    if [
        limits[key] for key in ("prepare_seconds", "collection_seconds", "training_seconds", "finalization_seconds")
    ] != [600, 10800, 2400, 600]:
        raise ValueError("Keep the frozen 10/180/40/10-minute phase allocation")
    if limits["job_timeout_minutes"] != 240 or limits["cleanup_grace_seconds"] > limits["finalization_seconds"]:
        raise ValueError("The single H200 job needs a 240-minute hard cap and reserved cleanup time")
    if limits["maximum_micro_usd"] > 20_000_000 or limits["evaluation_reserve_micro_usd"] < 40_000_000:
        raise ValueError("Keep the collection/training allowance at most USD 20 and reserve at least USD 40 for eval")
    cost = limits["job_timeout_minutes"] * limits["rate_micro_usd_per_minute"]
    if cost > limits["maximum_micro_usd"]:
        raise ValueError("The full provider timeout exceeds the frozen training allowance")
    recipe = ROOT / plan["recipe"]
    if (
        Path(plan["recipe"]).is_absolute()
        or not recipe.resolve().is_relative_to(ROOT)
        or _digest(recipe) != plan["recipe_sha256"]
    ):
        raise ValueError("The committed stock recipe differs from its pre-outcome plan digest")
    return cost


def verify_launch(path):
    """Read the private bootstrap record and bind this source to its reservation deadline."""
    path = Path(path)
    info = path.parent.stat()
    if path.name != "launch.json" or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("Use the private HF bootstrap launch.json record")
    launch = json.loads(_read_regular(path, 65536))
    if (
        not re.fullmatch(r"[0-9a-f]{32}", launch.get("reservation_id", ""))
        or not re.fullmatch(r"[0-9a-f]{40}", launch.get("source_revision", ""))
        or launch.get("halo_source") != str(ROOT / "halo/__init__.py")
    ):
        raise ValueError("The launch record must bind this Halo source to one private reservation")
    deadline = launch.get("cancel_at_unix")
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= time.time():
        raise ValueError("The reservation must supply its future absolute cancellation deadline")
    return launch


def phase_timeout(deadline, limits, phase):
    remaining = deadline - time.time() - limits["finalization_seconds"]
    if remaining <= 0:
        raise TimeoutError("Reservation has reached its cleanup/artifact margin; start no further work")
    return min(limits[f"{phase}_seconds"], remaining)


def launch_phase(command, output, phase, environment, timeout, cleanup_seconds):
    """SIGTERM the supervisor first so its finally blocks clean candidate UIDs and CUDA exports."""
    _write(output / f"{phase}-command.json", {"command": command, "cwd": str(ROOT), "timeout_seconds": timeout})
    with (output / f"{phase}.log").open("xb") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            forced = False
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
                try:
                    process.wait(timeout=cleanup_seconds)
                except subprocess.TimeoutExpired:
                    forced = True
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=10)
            _write(
                output / f"{phase}-status.json",
                {"status": "interrupted", "returncode": process.returncode, "forced_kill": forced},
            )
            if forced:
                raise UnverifiedPhaseCleanup(
                    "Phase supervisor required SIGKILL; abort this job without further candidates or training"
                ) from None
            raise
    _write(output / f"{phase}-status.json", {"status": "exited", "returncode": code, "forced_kill": False})
    if code:
        raise RuntimeError(f"{phase} exited {code}; preserve incomplete evidence and start no later phase")


def audit_corrected_prompts(tasks_directory: Path, cache_dir: str | Path) -> dict:
    """Audit both canonical v2 first prompts with the pinned offline tokenizer, without generation."""
    tasks_directory = Path(tasks_directory).resolve(strict=True)
    collection._task_artifacts(tasks_directory, "scaffolded-v2")
    plan_path = Path(__file__).with_name("training_plan_corrected.json")
    plan = json.loads(_read_regular(plan_path, 65536))
    budget = EpisodeBudget(**plan["budget"])
    settings = InferenceSettings(
        cache_dir=str(cache_dir), max_prompt_tokens=budget.prompt_tokens, max_new_tokens=budget.action_tokens
    )
    snapshot = pinned_snapshot(settings.cache_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    template_path = Path(settings.template_path)
    tokenizer.chat_template = template_path.read_text()
    rows = []
    for task_id in task_set("scaffolded-v2"):
        metadata, instruction, _ = collection.load_task(tasks_directory / task_id, task_id)
        instruction = instruction.replace("/app/submission.py", str(collection.WORKSPACE / "submission.py"))
        messages = [
            {
                "role": "system",
                "content": collection.system_prompt(
                    collection.WORKSPACE, budget, min(COMMAND_TIMEOUT_SECONDS, budget.wall_seconds)
                ),
            },
            {"role": "user", "content": instruction},
        ]
        exact = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        if not exact or len(exact) > budget.prompt_tokens:
            raise ValueError(f"Complete {task_id} first prompt has {len(exact)} tokens; cap is {budget.prompt_tokens}")
        prompt_ids, omitted = bounded_prompt(tokenizer, messages, budget.prompt_tokens)
        if prompt_ids != exact or omitted != 0:
            raise ValueError("The complete initial instruction and starter must reach the policy without truncation")
        rows.append(
            {
                "task_id": task_id,
                "instruction_sha256": metadata["instruction_sha256"],
                "starter_sha256": metadata["starter_sha256"],
                "mapped_instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                "messages": messages,
                "prompt_ids": prompt_ids,
                "token_count": len(prompt_ids),
                "omitted_exchanges": omitted,
                "truncated": False,
            }
        )
    return {
        "schema": 1,
        "status": "passed",
        "task_profile": "scaffolded-v2",
        "model": MODEL,
        "revision": REVISION,
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "template_sha256": _digest(template_path),
        "training_plan_sha256": _digest(plan_path),
        "task_manifest_sha256": _digest(tasks_directory / "training-plan.json"),
        "prompt_builder_sha256": _digest(Path(__file__).with_name("episode_worker.py")),
        "prompt_tokens_cap": budget.prompt_tokens,
        "generation_performed": False,
        "tasks": rows,
    }


def prepare(config):
    required = {"cache_dir", "tasks_directory"}
    if "task_profile" in config:
        required.add("task_profile")
        if config["task_profile"] not in ("scaffolded-v1", "scaffolded-v2"):
            raise ValueError("Only the named scaffolded profile may extend original task preparation")
    if set(config) != required:
        raise ValueError("Task preparation requires cache and task paths plus an optional scaffolded profile")
    cache = Path(config["cache_dir"])
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    manifest = stage_training_tasks(Path(config["tasks_directory"]), profile=config.get("task_profile", "original-v1"))
    snapshot = pinned_snapshot(cache, local_files_only=False)
    report = {"schema": 1, "status": "complete", "task_fingerprint": manifest["fingerprint"], "snapshot": snapshot}
    if config.get("task_profile") == "scaffolded-v2":
        report["prompt_audit"] = audit_corrected_prompts(Path(config["tasks_directory"]), cache)
    return report


def _verify_inputs(artifacts):
    if any(Path(name).is_symlink() or _digest(name) != expected for name, expected in artifacts.items()):
        raise ValueError("A predeclared training pipeline source or configuration changed")


def run(config, *, phase_runner=launch_phase):
    keys = {"schema", "plan", "cache_dir", "output_directory", "launch_record"}
    if set(config) != keys or type(config["schema"]) is not int or config["schema"] != 1:
        raise ValueError("Expected the schema-1 path-only training pipeline configuration")
    paths = {key: Path(config[key]) for key in keys - {"schema"}}
    if any(not path.is_absolute() or path != path.resolve() for path in paths.values()):
        raise ValueError("Pipeline paths must be canonical and absolute")
    output = paths["output_directory"]
    if output.exists() or output.is_relative_to(ROOT) or not output.is_relative_to(paths["launch_record"].parent):
        raise ValueError("Use a new output directory inside this job's protected artifact directory")
    if output.is_relative_to(paths["cache_dir"]) or paths["cache_dir"].is_relative_to(output):
        raise ValueError("Model cache and pipeline output must occupy separate directories")
    plan = json.loads(_read_regular(paths["plan"], 65536))
    cost = validate_plan(plan)
    profile = plan.get("task_profile", "original-v1")
    launch = verify_launch(paths["launch_record"])
    output.mkdir(mode=0o700)
    phase = "preflight"
    try:
        if not isolation.ENDPOINT_READY:
            raise RuntimeError("Protected endpoint validation is required before this training pipeline can run")
        if os.environ.get("RLVR_REFERENCE_MANIFEST"):
            raise ValueError("Training tasks must not inherit the original-evaluation reference runtime")
        artifacts = {
            **collection._source_artifacts(),
            str(paths["plan"]): _digest(paths["plan"]),
            str(ROOT / plan["recipe"]): plan["recipe_sha256"],
        }
        if plan["schema"] == 2:
            artifacts.update(verify_predecessor(plan))
            if profile == "scaffolded-v2":
                artifacts.update(verify_superseded(plan))
        for task_id in task_set(profile):
            for path in sorted((SOURCE_ROOT / task_id).rglob("*")):
                if path.is_symlink():
                    raise ValueError("Canonical task sources cannot contain symlinks")
                if path.is_file():
                    artifacts[str(path)] = _digest(path)
        protocol = {
            "schema": plan["schema"],
            "config": config,
            "plan": plan,
            "launch": launch,
            "maximum_cost_micro_usd": cost,
            "artifacts": artifacts,
        }
        if plan["schema"] == 2:
            protocol["task_profile"] = profile
        declaration = output / ("declaration.json" if plan["schema"] == 2 else "protocol.json")
        _write(declaration, protocol)
        recipe = output / "predeclared.yaml"
        recipe.write_bytes((ROOT / plan["recipe"]).read_bytes())
        configurations = {
            "prepare": {"cache_dir": config["cache_dir"], "tasks_directory": str(output / "tasks")},
            "collection": {
                "schema": 1,
                "cache_dir": config["cache_dir"],
                "tasks_directory": str(output / "tasks"),
                "output_directory": str(output / "collection"),
                "budget": plan["budget"],
                "groups": plan["groups"],
            },
            "training": {
                "schema": 1,
                "cache_dir": config["cache_dir"],
                "collection_directory": str(output / "collection"),
                "output_directory": str(output / "training"),
                "recipe": str(recipe),
                "timeout_seconds": plan["limits"]["training_seconds"],
            },
        }
        if plan["schema"] == 2:
            configurations["prepare"]["task_profile"] = profile
            configurations["collection"].update(schema=2, task_profile=profile)
        for name, value in configurations.items():
            path = output / f"{name}-config.json"
            _write(path, value)
            artifacts[str(path)] = _digest(path)
        artifacts[str(recipe)] = _digest(recipe)
        home = output / "worker-home"
        home.mkdir(mode=0o700)
        (home / "hf").mkdir(mode=0o700)
        environment = {
            **clean_environment(InferenceSettings(cache_dir=config["cache_dir"]), home),
            "PYTHONPATH": str(ROOT),
            "RLVR_OUTPUT_DIR": str(paths["launch_record"].parent),
        }
        for phase, module in (
            ("prepare", "training_pipeline"),
            ("collection", "collection"),
            ("training", "train_corpus"),
        ):
            _verify_inputs(artifacts)
            phase_environment = dict(environment)
            if phase == "prepare":
                phase_environment.pop("HF_HUB_OFFLINE")
                phase_environment.pop("TRANSFORMERS_OFFLINE")
            command = [
                sys.executable,
                "-m",
                f"competition.rlvr.{module}",
                "--prepare" if phase == "prepare" else "--config",
                str(output / f"{phase}-config.json"),
            ]
            phase_runner(
                command,
                output,
                phase,
                phase_environment,
                phase_timeout(launch["cancel_at_unix"], plan["limits"], phase),
                plan["limits"]["cleanup_grace_seconds"],
            )
            if phase == "prepare" and plan["schema"] == 2:
                artifacts.update(collection._task_artifacts(output / "tasks", profile))
                artifacts[str(declaration)] = _digest(declaration)
                protocol["task_manifest_sha256"] = _digest(output / "tasks/training-plan.json")
                _write(output / "protocol.json", protocol)
                artifacts[str(output / "protocol.json")] = _digest(output / "protocol.json")
            if phase == "collection":
                _, observed = train_corpus.validate_collection(output / "collection")
                if observed["config"] != configurations["collection"]:
                    raise ValueError("Completed corpus differs from the frozen groups or episode budgets")
        _verify_inputs(artifacts)
        trained = json.loads(_read_regular(output / "training/completed.json", 4 * 1024**2))
        if trained.get("status") != "complete" or trained.get("selected_adapter") != str(
            output / "training/prepared/checkpoints/checkpoint-3"
        ):
            raise ValueError("Only the complete predeclared final stock checkpoint can finish this pipeline")
        report = {
            "schema": 1,
            "status": "complete",
            "planned_episodes": 16,
            "planned_groups": 4,
            "selected_adapter": trained["selected_adapter"],
            "plan_sha256": _digest(paths["plan"]),
            "collection_completed_sha256": _digest(output / "collection/completed.json"),
            "training_completed_sha256": _digest(output / "training/completed.json"),
            "evaluation_performed": False,
        }
        _write(output / "completed.json", report)
        return report
    except BaseException as error:
        _write(
            output / "incomplete.json",
            {
                "schema": 1,
                "status": "incomplete",
                "phase": phase,
                "error": f"{type(error).__name__}: {error}",
                "replacement_sampling": False,
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--prepare", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with cleanup_on_termination():
        config = json.loads(_read_regular(args.prepare or args.config, 65536))
        result = prepare(config) if args.prepare else run(config)
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
