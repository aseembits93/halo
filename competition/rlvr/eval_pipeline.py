"""Prepare isolated runtimes, verify references, and execute one fixed native-Harbor comparison."""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from competition.rlvr import collection
from competition.rlvr.collection import _digest, _write
from competition.rlvr.eval_inputs import verify_training_inputs
from competition.rlvr.evaluation import summarize
from competition.rlvr.grading import _read_regular
from competition.rlvr.mini_agent import EpisodeBudget
from competition.rlvr.model_cache import pinned_snapshot
from competition.rlvr.policy_config import InferenceSettings, clean_environment
from competition.rlvr.staging import TASKS, stage_tasks
from competition.rlvr.termination import cleanup_on_termination
from competition.rlvr.training_pipeline import launch_phase, phase_timeout, verify_launch
from competition.rlvr.training_pipeline import validate_plan as validate_training_plan
from competition.rlvr.verifier_sources.bench_common import isolation

ROOT = Path(__file__).resolve().parents[2]


def _selection_files(profile):
    declarations = {
        "scaffolded-v1": ("training_plan_scaffolded.json", "eval_training_selection.json"),
        "scaffolded-v2": ("training_plan_corrected.json", "eval_training_selection_corrected.json"),
    }
    if profile not in declarations:
        raise ValueError("Use one explicitly declared successor training profile")
    return declarations[profile]


def _selected_training(plan, selection):
    directory = Path(__file__).parent
    if selection is None:
        return json.loads((directory / "training_plan.json").read_text())
    training_file, selection_file = _selection_files(selection.get("task_profile"))
    canonical = json.loads((directory / selection_file).read_text())
    if selection != canonical or set(selection) != {
        "schema",
        "evaluation_plan_sha256",
        "predecessor_training_plan_sha256",
        "training_plan",
        "training_plan_sha256",
        "task_profile",
        "checkpoint",
    }:
        raise ValueError("Use the exact predeclared training-selection sidecar")
    if (
        type(selection["schema"]) is not int
        or selection["schema"] != 1
        or selection["training_plan"] != training_file
        or selection["checkpoint"] != "checkpoint-3"
        or selection["evaluation_plan_sha256"] != _digest(directory / "eval_plan.json")
        or plan != json.loads((directory / "eval_plan.json").read_text())
        or selection["predecessor_training_plan_sha256"] != plan["training_plan_sha256"]
        or selection["training_plan_sha256"] != _digest(directory / selection["training_plan"])
    ):
        raise ValueError("The sidecar must preserve original evaluation bytes and bind the declared successor")
    training = json.loads((directory / selection["training_plan"]).read_text())
    validate_training_plan(training)
    if (
        training["schema"] != 2
        or training["task_profile"] != selection["task_profile"]
        or training["predecessor"]["plan_sha256"] != selection["predecessor_training_plan_sha256"]
    ):
        raise ValueError("Selected training differs from the sidecar's source profile or predecessor")
    return training


def validate_plan(plan, selection=None):
    """Require three predeclared pairs per original task with the training budget and fixed final checkpoint."""
    required = {
        "schema",
        "metric",
        "tasks",
        "seeds",
        "budget",
        "training_plan_sha256",
        "harbor_requirements_sha256",
        "grader_sources_sha256",
        "checkpoint",
        "limits",
    }
    if set(plan) != required or type(plan["schema"]) is not int or plan["schema"] != 1:
        raise ValueError("Expected the complete frozen evaluation plan")
    if (
        plan["metric"] != "family-balanced-v1"
        or plan["checkpoint"] != "checkpoint-3"
        or plan["tasks"] != sorted(TASKS)
    ):
        raise ValueError("Use both complete original tasks, their fixed family metric and final checkpoint 3")
    for relative, field in (
        ("training_plan.json", "training_plan_sha256"),
        ("harbor-requirements.txt", "harbor_requirements_sha256"),
        ("grader_sources.json", "grader_sources_sha256"),
    ):
        if _digest(Path(__file__).with_name(relative)) != plan[field]:
            raise ValueError("Evaluation changed a predeclared training, dependency or original-deck manifest")
    training = _selected_training(plan, selection)
    if asdict(EpisodeBudget(**plan["budget"])) != plan["budget"] or plan["budget"] != training["budget"]:
        raise ValueError("Base and trained evaluation must use the exact predeclared training episode budget")
    seeds = plan["seeds"]
    if (
        len(seeds) != 3
        or seeds != sorted(set(seeds))
        or any(type(seed) is not int or not 0 <= seed < 2**63 - 100000 for seed in seeds)
    ):
        raise ValueError("Predeclare exactly three distinct bounded paired seeds")
    actions = plan["budget"]["actions"]
    turn_seeds = [value for seed in seeds for value in range(seed, seed + actions)]
    training_seeds = {
        value for group in training["groups"] for seed in group["seeds"] for value in range(seed, seed + actions)
    }
    if len(set(turn_seeds)) != len(turn_seeds) or training_seeds.intersection(turn_seeds):
        raise ValueError("Evaluation turn seeds must be disjoint from each other and training")
    limits = plan["limits"]
    keys = {
        "prepare_seconds",
        "preflight_seconds",
        "evaluation_seconds",
        "finalization_seconds",
        "cleanup_grace_seconds",
        "job_timeout_minutes",
        "rate_micro_usd_per_minute",
        "maximum_micro_usd",
    }
    if set(limits) != keys or any(type(value) is not int or value <= 0 for value in limits.values()):
        raise ValueError("Declare every phase and cost limit explicitly")
    if [
        limits[name] for name in ("prepare_seconds", "preflight_seconds", "evaluation_seconds", "finalization_seconds")
    ] != [1500, 1800, 14100, 600] or limits["job_timeout_minutes"] != 300:
        raise ValueError("Keep the fixed 25/30/235/10-minute allocation and 300-minute provider cap")
    if limits["cleanup_grace_seconds"] > limits["finalization_seconds"] or limits["maximum_micro_usd"] > 25_000_000:
        raise ValueError("Reserve cleanup time and keep the evaluation allowance at most USD 25")
    cost = limits["rate_micro_usd_per_minute"] * limits["job_timeout_minutes"]
    if cost > limits["maximum_micro_usd"]:
        raise ValueError("The full provider timeout exceeds the fixed evaluation allowance")
    return training, cost


def prepare(config):
    """Install dependencies in separate targets; only the approved mini package belongs to the image runtime."""
    output, runtime, home = (Path(config[name]) for name in ("output_directory", "runtime_directory", "home"))
    runtime.mkdir(mode=0o700)
    cache = Path(config["cache_dir"])
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    deadline = time.monotonic() + config["timeout_seconds"]
    snapshot = pinned_snapshot(cache, local_files_only=False)
    environment = {
        **clean_environment(InferenceSettings(cache_dir=str(cache)), home),
        "PYTHONPATH": str(ROOT),
        "UV_CACHE_DIR": str(runtime / "uv-cache"),
    }
    environment.pop("HF_HUB_OFFLINE")
    environment.pop("TRANSFORMERS_OFFLINE")
    manifest = output / "reference-runtime.json"
    commands = [
        (
            "harbor-install",
            [
                "uv",
                "--no-config",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--target",
                str(runtime / "harbor"),
                "--requirement",
                str(ROOT / "competition/rlvr/harbor-requirements.txt"),
            ],
        ),
        (
            "reference-install",
            [
                sys.executable,
                "-m",
                "competition.rlvr.reference_runtime",
                "install",
                "--target",
                str(runtime / "references"),
                "--manifest",
                str(manifest),
                "--output",
                str(output),
            ],
        ),
        (
            "public-install",
            [
                sys.executable,
                "-m",
                "competition.rlvr.reference_runtime",
                "install-public",
                "--target",
                config["public_python_target"],
                "--manifest",
                str(manifest),
                "--output",
                str(output),
            ],
        ),
    ]
    for phase, command in commands:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Evaluation dependency preparation exhausted its allowance")
        launch_phase(command, output, phase, environment, remaining, config["cleanup_grace_seconds"])
    tasks = stage_tasks(output / "tasks", reference_manifest=manifest)
    _write(
        output / "preparation.json",
        {
            "status": "complete",
            "snapshot": snapshot,
            "task_manifest": tasks,
            "reference_manifest_sha256": _digest(manifest),
        },
    )


def verify_preflight(output):
    phases = json.loads((output / "phases.json").read_text())
    expected = ["topk-smoke", "contours-smoke", "public-smoke", "topk-full", "contours-full"]
    if phases != [{"phase": name, "returncode": 0} for name in expected]:
        raise ValueError(
            "Both complete trusted reference decks and every runtime smoke check must pass before evaluation"
        )
    files = {path.name: _digest(path) for path in sorted(output.glob("*.json"))}
    if not {"topk-full.json", "contours-full.json"} <= files.keys():
        raise ValueError("Full trusted-reference reports are missing")
    return files


def verify_summary(output, plan):
    frozen = json.loads((output / "plan.json").read_text())
    if (
        frozen["seeds"] != plan["seeds"]
        or sorted(frozen["tasks"]) != plan["tasks"]
        or frozen["metric"] != plan["metric"]
    ):
        raise ValueError("Native evaluation changed the predeclared task, seed or metric scope")
    records = [json.loads((output / f"trial-{index:04d}/record.json").read_text()) for index in range(12)]
    summary = json.loads((output / "summary.json").read_text())
    if {key: value for key, value in summary.items() if key != "artifacts"} != summarize(frozen, records):
        raise ValueError("Native evaluation summary differs from all complete paired protected records")
    if summary["episodes"] != 12 or summary["pairs_per_task"] != 3 or (output / "incomplete.json").exists():
        raise ValueError("No partial or retried comparison can become the evaluation result")
    return summary


def _verify_inputs(artifacts):
    if any(Path(name).is_symlink() or _digest(name) != value for name, value in artifacts.items()):
        raise ValueError("A frozen evaluation pipeline input changed")


def run(config, *, phase_runner=launch_phase):
    keys = {
        "schema",
        "plan",
        "input_record",
        "cache_dir",
        "output_directory",
        "launch_record",
        "runtime_directory",
        "public_python_target",
    }
    if "training_selection" in config:
        keys.add("training_selection")
    if set(config) != keys or type(config["schema"]) is not int or config["schema"] != 1:
        raise ValueError("Expected the complete schema-1 path-only evaluation pipeline configuration")
    paths = {name: Path(config[name]) for name in keys - {"schema"}}
    if any(not path.is_absolute() or path != path.resolve() for path in paths.values()):
        raise ValueError("Evaluation pipeline paths must be absolute and canonical")
    output = paths["output_directory"]
    launch = verify_launch(paths["launch_record"])
    if output.exists() or output.is_relative_to(ROOT) or not output.is_relative_to(paths["launch_record"].parent):
        raise ValueError("Use a new evaluation directory inside this reservation's private artifacts")
    if paths["input_record"] != paths["launch_record"].parent / "inputs.json":
        raise ValueError("Use this reservation's protected bootstrap input record")
    protected = (ROOT, paths["launch_record"].parent, paths["cache_dir"], paths["runtime_directory"])
    public = paths["public_python_target"]
    if public.exists() or any(public.is_relative_to(path) or path.is_relative_to(public) for path in protected):
        raise ValueError("The new public OpenCV target must be separate from every protected directory")
    runtime = paths["runtime_directory"]
    if runtime.exists() or any(
        runtime.is_relative_to(path) or path.is_relative_to(runtime)
        for path in (ROOT, paths["launch_record"].parent, paths["cache_dir"])
    ):
        raise ValueError("Use a new private dependency directory separate from source, artifacts and model cache")
    plan = json.loads(_read_regular(paths["plan"], 65536))
    selection = None
    if "training_selection" in paths:
        if paths["training_selection"] not in {
            Path(__file__).with_name("eval_training_selection.json"),
            Path(__file__).with_name("eval_training_selection_corrected.json"),
        }:
            raise ValueError("Explicit successor evaluation requires the canonical training-selection sidecar")
        selection = json.loads(_read_regular(paths["training_selection"], 65536))
        if paths["training_selection"].name != _selection_files(selection.get("task_profile"))[1]:
            raise ValueError("Training profile differs from the explicit canonical sidecar path")
        if _digest(paths["plan"]) != selection.get("evaluation_plan_sha256"):
            raise ValueError("Successor evaluation must preserve the original evaluation plan byte for byte")
    training, cost = validate_plan(plan, selection)
    inputs = verify_training_inputs(paths["input_record"], training)
    if inputs["repo_id"] != launch.get("repo"):
        raise ValueError("Training inputs must use this reservation's authorized private artifact repository")
    output.mkdir(mode=0o700)
    phase = "preflight"
    try:
        if not isolation.ENDPOINT_READY:
            raise RuntimeError("Protected endpoint validation is required before evaluation")
        artifacts = {
            **collection._source_artifacts(),
            str(paths["plan"]): _digest(paths["plan"]),
            str(paths["input_record"]): _digest(paths["input_record"]),
        }
        for relative in ("harbor-requirements.txt", "grader_sources.json", "training_plan.json"):
            path = Path(__file__).with_name(relative)
            artifacts[str(path)] = _digest(path)
        if selection is not None:
            for relative in (paths["training_selection"].name, selection["training_plan"]):
                path = Path(__file__).with_name(relative)
                artifacts[str(path)] = _digest(path)
            for name in ("predecessor", "supersedes"):
                if name in training:
                    for key in ("plan", "evidence"):
                        path = ROOT / training[name][key]
                        artifacts[str(path)] = _digest(path)
        _write(
            output / "protocol.json",
            {
                "schema": 1 if selection is None else 2,
                **({"training_selection": selection} if selection is not None else {}),
                "config": config,
                "plan": plan,
                "launch": launch,
                "training_inputs": inputs,
                "maximum_cost_micro_usd": cost,
                "artifacts": artifacts,
            },
        )
        home = output / "worker-home"
        (home / "hf").mkdir(mode=0o700, parents=True)
        home.chmod(0o700)
        environment = {
            **clean_environment(InferenceSettings(cache_dir=config["cache_dir"]), home),
            "PYTHONPATH": str(ROOT),
            "RLVR_OUTPUT_DIR": str(paths["launch_record"].parent),
        }
        paired = {
            "schema": 1,
            "cache_dir": config["cache_dir"],
            "adapter": inputs["adapter"],
            "tasks_directory": str(output / "tasks"),
            "harbor_target": str(runtime / "harbor"),
            "reference_manifest": str(output / "reference-runtime.json"),
            "output_directory": str(output / "evaluation"),
            "seeds": plan["seeds"],
            "budget": plan["budget"],
        }
        preparation = {
            key: config[key] for key in ("output_directory", "runtime_directory", "cache_dir", "public_python_target")
        }
        preparation.update(
            home=str(home),
            timeout_seconds=plan["limits"]["prepare_seconds"],
            cleanup_grace_seconds=plan["limits"]["cleanup_grace_seconds"],
        )
        for name, value in (("prepare", preparation), ("paired", paired)):
            path = output / f"{name}-config.json"
            _write(path, value)
            artifacts[str(path)] = _digest(path)
        commands = (
            (
                "prepare",
                [
                    sys.executable,
                    "-m",
                    "competition.rlvr.eval_pipeline",
                    "--prepare",
                    str(output / "prepare-config.json"),
                ],
            ),
            (
                "preflight",
                [
                    sys.executable,
                    "-m",
                    "competition.rlvr.reference_runtime",
                    "preflight",
                    "--manifest",
                    paired["reference_manifest"],
                    "--output",
                    str(output / "reference-preflight"),
                    "--timeout",
                    str(plan["limits"]["preflight_seconds"]),
                ],
            ),
            (
                "evaluation",
                [
                    sys.executable,
                    "-m",
                    "competition.rlvr.paired_evaluation",
                    "--config",
                    str(output / "paired-config.json"),
                ],
            ),
        )
        for phase, command in commands:
            _verify_inputs(artifacts)
            if verify_training_inputs(paths["input_record"], training) != inputs:
                raise ValueError("Selected training inputs changed before evaluation")
            phase_environment = dict(environment)
            if phase == "prepare":
                phase_environment.pop("HF_HUB_OFFLINE")
                phase_environment.pop("TRANSFORMERS_OFFLINE")
            phase_runner(
                command,
                output,
                phase,
                phase_environment,
                phase_timeout(launch["cancel_at_unix"], plan["limits"], phase),
                plan["limits"]["cleanup_grace_seconds"],
            )
            if phase == "preflight":
                _write(output / "reference-evidence.json", verify_preflight(output / "reference-preflight"))
        _verify_inputs(artifacts)
        if verify_training_inputs(paths["input_record"], training) != inputs:
            raise ValueError("Selected adapter or its training provenance changed during evaluation")
        summary = verify_summary(output / "evaluation", plan)
        result = {
            "schema": 1,
            "status": "complete",
            "summary": summary,
            "summary_sha256": _digest(output / "evaluation/summary.json"),
            "paired_plan_sha256": _digest(output / "evaluation/plan.json"),
            "reference_evidence_sha256": _digest(output / "reference-evidence.json"),
            "selected_training_inputs": inputs,
            "checkpoint_selection": "predeclared final checkpoint-3",
            "replacement_trials": False,
        }
        _write(output / "completed.json", result)
        return result
    except BaseException as error:
        _write(
            output / "incomplete.json",
            {
                "schema": 1,
                "status": "incomplete",
                "phase": phase,
                "error": f"{type(error).__name__}: {error}",
                "replacement_trials": False,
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
